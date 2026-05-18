#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import socketserver
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

import mutil_track_low_latency as lowlat


DEFAULT_SERVICE_HOST = "127.0.0.1"
DEFAULT_SERVICE_PORT = 18999
DEFAULT_RECORD_OUTPUT_DIR = os.path.join(lowlat.CODE_DIR, "temp", "live_service_recordings")


@dataclass
class PoseSnapshot:
    timestamp_s: float
    frame_id: int
    frame_name: str
    tracked_count: int
    target_count: int
    state: str
    payload: dict[str, Any]
    xyz_mm: dict[str, dict[str, float]]


@dataclass
class RecordingStartRequest:
    basename: str
    output_dir: str
    video_fps: float
    record_stream: str


@dataclass
class ActiveRecordingInfo:
    basename: str
    output_dir: str
    video_path: str
    pose_jsonl_path: str
    meta_json_path: str
    video_fps: float
    record_stream: str
    started_at_s: float
    frame_count: int = 0


@dataclass
class PoseRequest:
    request_id: int
    part_names: tuple[str, ...]


def build_xyz_mm(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    xyz_mm: dict[str, dict[str, float]] = {}
    for part_name, matrix in payload.items():
        tf = np.asarray(matrix, dtype=np.float64)
        xyz_mm[part_name] = {
            "x": float(tf[0, 3] * 1000.0),
            "y": float(tf[1, 3] * 1000.0),
            "z": float(tf[2, 3] * 1000.0),
        }
    return xyz_mm


def packet_time_seconds(packet: lowlat.FramePacket) -> float:
    if int(packet.system_timestamp_ns) > 0:
        return float(packet.system_timestamp_ns) / 1e9
    return float(packet.timestamp_s)


def build_snapshot(
    *,
    frame_id: int,
    frame_name: str,
    pose_objects: dict[str, dict[str, Any]],
    target_part_names: list[str],
    base_camera_transform: np.ndarray | None,
    active_state: str,
    idle_state: str,
    timestamp_s: float | None = None,
) -> PoseSnapshot:
    payload = lowlat.build_pose_payload(
        {
            part_name: pose_objects[part_name]["center_pose"]
            for part_name in target_part_names
            if part_name in pose_objects
        },
        base_camera_transform=base_camera_transform,
        send_pose_frame=frame_name,
    )
    return PoseSnapshot(
        timestamp_s=float(time.time() if timestamp_s is None else timestamp_s),
        frame_id=int(frame_id),
        frame_name=frame_name,
        tracked_count=len(payload),
        target_count=len(target_part_names),
        state=active_state if payload else idle_state,
        xyz_mm=build_xyz_mm(payload),
        payload=payload,
    )


def build_idle_snapshot(frame_id: int, frame_name: str, target_part_names: list[str], timestamp_s: float) -> PoseSnapshot:
    return PoseSnapshot(
        timestamp_s=float(timestamp_s),
        frame_id=int(frame_id),
        frame_name=frame_name,
        tracked_count=0,
        target_count=len(target_part_names),
        state="IDLE",
        payload={},
        xyz_mm={},
    )


class ServiceState:
    def __init__(self, target_part_names: list[str]) -> None:
        self._cond = threading.Condition()
        self._target_part_names = tuple(target_part_names)
        self._latest_snapshot: PoseSnapshot | None = None
        self._pending_recording_request: RecordingStartRequest | None = None
        self._active_recording: ActiveRecordingInfo | None = None
        self._stop_recording_requested = False
        self._shutdown_requested = False
        self._last_error: str = ""
        self._pending_pose_request: PoseRequest | None = None
        self._pose_results: dict[int, tuple[PoseSnapshot | None, str | None]] = {}
        self._next_pose_request_id = 1

    def update_snapshot(self, snapshot: PoseSnapshot) -> None:
        with self._cond:
            self._latest_snapshot = copy.deepcopy(snapshot)
            self._cond.notify_all()

    def get_latest_snapshot(self) -> PoseSnapshot | None:
        with self._cond:
            return copy.deepcopy(self._latest_snapshot)

    def get_status(self) -> dict[str, Any]:
        with self._cond:
            snapshot = copy.deepcopy(self._latest_snapshot)
            recording = copy.deepcopy(self._active_recording)
            pending_recording = copy.deepcopy(self._pending_recording_request)
            pending_pose = copy.deepcopy(self._pending_pose_request)
            return {
                "ok": True,
                "configured_target_part_names": list(self._target_part_names),
                "snapshot": None if snapshot is None else asdict(snapshot),
                "recording_active": recording is not None,
                "recording": None if recording is None else asdict(recording),
                "recording_start_pending": pending_recording is not None,
                "pending_recording": None if pending_recording is None else asdict(pending_recording),
                "pose_request_pending": pending_pose is not None,
                "pending_pose_request": None if pending_pose is None else asdict(pending_pose),
                "shutdown_requested": bool(self._shutdown_requested),
                "last_error": self._last_error,
            }

    def request_fresh_pose(self, part_names: list[str]) -> tuple[int | None, str | None]:
        normalized = [str(name).strip() for name in part_names if str(name).strip()]
        if not normalized:
            return None, "missing_part_name"
        invalid = [name for name in normalized if name not in self._target_part_names]
        if invalid:
            return None, f"part_not_configured_in_service: {', '.join(invalid)}"
        with self._cond:
            if self._pending_pose_request is not None:
                return None, "pose_request_already_running"
            request_id = int(self._next_pose_request_id)
            self._next_pose_request_id += 1
            self._pending_pose_request = PoseRequest(
                request_id=request_id,
                part_names=tuple(normalized),
            )
            self._cond.notify_all()
            return request_id, None

    def wait_pose_result(self, request_id: int, timeout_sec: float) -> tuple[PoseSnapshot | None, str | None]:
        deadline = time.time() + max(float(timeout_sec), 0.0)
        with self._cond:
            while True:
                if request_id in self._pose_results:
                    snapshot, error = self._pose_results.pop(request_id)
                    return copy.deepcopy(snapshot), error
                if timeout_sec <= 0:
                    return None, "pose_request_timeout"
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None, "pose_request_timeout"
                self._cond.wait(timeout=min(remaining, 0.5))

    def consume_pose_request(self) -> PoseRequest | None:
        with self._cond:
            request = self._pending_pose_request
            self._pending_pose_request = None
            return request

    def complete_pose_request(self, request_id: int, snapshot: PoseSnapshot | None, error: str | None) -> None:
        with self._cond:
            if snapshot is not None:
                self._latest_snapshot = copy.deepcopy(snapshot)
            self._pose_results[int(request_id)] = (copy.deepcopy(snapshot), None if error is None else str(error))
            self._cond.notify_all()

    def request_start_recording(self, request: RecordingStartRequest) -> dict[str, Any]:
        with self._cond:
            if self._active_recording is not None or self._pending_recording_request is not None:
                return {
                    "ok": False,
                    "error": "recording_already_active_or_pending",
                    "recording": None if self._active_recording is None else asdict(self._active_recording),
                    "pending_recording": None if self._pending_recording_request is None else asdict(self._pending_recording_request),
                }
            self._pending_recording_request = request
            self._stop_recording_requested = False
            self._cond.notify_all()
            return {"ok": True, "status": "pending", "request": asdict(request)}

    def consume_recording_start_request(self) -> RecordingStartRequest | None:
        with self._cond:
            request = self._pending_recording_request
            self._pending_recording_request = None
            return request

    def mark_recording_active(self, info: ActiveRecordingInfo) -> None:
        with self._cond:
            self._active_recording = info
            self._stop_recording_requested = False
            self._cond.notify_all()

    def update_recording_frame_count(self, frame_count: int) -> None:
        with self._cond:
            if self._active_recording is not None:
                self._active_recording.frame_count = int(frame_count)

    def request_stop_recording(self) -> dict[str, Any]:
        with self._cond:
            if self._active_recording is None and self._pending_recording_request is None:
                return {"ok": False, "error": "recording_not_active"}
            self._pending_recording_request = None
            self._stop_recording_requested = True
            self._cond.notify_all()
            return {"ok": True, "status": "stop_requested"}

    def consume_stop_recording_requested(self) -> bool:
        with self._cond:
            requested = self._stop_recording_requested
            self._stop_recording_requested = False
            return bool(requested)

    def mark_recording_stopped(self) -> None:
        with self._cond:
            self._active_recording = None
            self._stop_recording_requested = False
            self._cond.notify_all()

    def request_shutdown(self) -> dict[str, Any]:
        with self._cond:
            self._shutdown_requested = True
            self._cond.notify_all()
            return {"ok": True, "status": "shutdown_requested"}

    def shutdown_requested(self) -> bool:
        with self._cond:
            return bool(self._shutdown_requested)

    def set_last_error(self, message: str) -> None:
        with self._cond:
            self._last_error = str(message)


class JsonCommandServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls, state: ServiceState):
        super().__init__(server_address, handler_cls)
        self.state = state


def dispatch_request(state: ServiceState, request: dict[str, Any]) -> dict[str, Any]:
    command = str(request.get("command", "")).strip().lower()
    if command == "ping":
        return {"ok": True, "pong": True, "timestamp_s": time.time()}
    if command == "status":
        return state.get_status()
    if command == "get_pose":
        part_name = str(request.get("part_name", "")).strip()
        request_id, error = state.request_fresh_pose([part_name])
        if request_id is None:
            return {"ok": False, "error": error}
        snapshot, wait_error = state.wait_pose_result(request_id, float(request.get("wait_timeout_sec", 0.0) or 0.0))
        if wait_error is not None:
            return {"ok": False, "error": wait_error, "part_name": part_name}
        if snapshot is None or part_name not in snapshot.payload:
            return {"ok": False, "error": "pose_not_available", "part_name": part_name}
        return {
            "ok": True,
            "part_name": part_name,
            "payload": {part_name: snapshot.payload[part_name]},
            "xyz_mm": {part_name: snapshot.xyz_mm[part_name]},
            "frame_id": snapshot.frame_id,
            "frame_name": snapshot.frame_name,
            "timestamp_s": snapshot.timestamp_s,
            "tracked_count": snapshot.tracked_count,
            "state": snapshot.state,
        }
    if command == "get_all_poses":
        request_id, error = state.request_fresh_pose(list(state._target_part_names))
        if request_id is None:
            return {"ok": False, "error": error}
        snapshot, wait_error = state.wait_pose_result(request_id, float(request.get("wait_timeout_sec", 0.0) or 0.0))
        if wait_error is not None:
            return {"ok": False, "error": wait_error}
        if snapshot is None:
            return {"ok": False, "error": "pose_not_available"}
        return {
            "ok": True,
            "payload": snapshot.payload,
            "xyz_mm": snapshot.xyz_mm,
            "frame_id": snapshot.frame_id,
            "frame_name": snapshot.frame_name,
            "timestamp_s": snapshot.timestamp_s,
            "tracked_count": snapshot.tracked_count,
            "target_count": snapshot.target_count,
            "state": snapshot.state,
        }
    if command == "start_recording":
        request_obj = RecordingStartRequest(
            basename=str(request.get("basename", "") or "").strip(),
            output_dir=str(request.get("output_dir", "") or "").strip(),
            video_fps=float(request.get("video_fps", 30.0) or 30.0),
            record_stream=str(request.get("record_stream", "raw") or "raw").strip().lower(),
        )
        return state.request_start_recording(request_obj)
    if command == "stop_recording":
        return state.request_stop_recording()
    if command == "shutdown":
        return state.request_shutdown()
    return {"ok": False, "error": f"unknown_command: {command}"}


class JsonCommandHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw_line = self.rfile.readline()
        if not raw_line:
            return
        try:
            request = json.loads(raw_line.decode("utf-8"))
        except Exception as exc:
            response = {"ok": False, "error": f"invalid_json: {exc}"}
        else:
            response = dispatch_request(self.server.state, request)
        self.wfile.write((json.dumps(response, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


class LiveRecorder:
    def __init__(self, state: ServiceState, default_output_dir: str):
        self.state = state
        self.default_output_dir = str(default_output_dir)
        self._writer: cv2.VideoWriter | None = None
        self._pose_file = None
        self._meta_path: Path | None = None
        self._info: ActiveRecordingInfo | None = None
        self._video_start_timestamp_s: float | None = None
        self._last_written_slot = -1

    def _open_video_writer(self, video_path: Path, frame_size: tuple[int, int], fps: float) -> cv2.VideoWriter:
        width, height = frame_size
        for code in ("mp4v", "avc1", "MJPG"):
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*code), float(fps), (width, height))
            if writer.isOpened():
                return writer
            writer.release()
        raise RuntimeError(f"无法创建视频写入器: {video_path} frame_size={frame_size} fps={fps}")

    def _start_if_requested(self, frame_shape: tuple[int, int, int], frame_timestamp_s: float) -> None:
        request = self.state.consume_recording_start_request()
        if request is None:
            return
        basename = request.basename or time.strftime("live_capture_%Y%m%d_%H%M%S")
        output_dir = Path(request.output_dir or self.default_output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / f"{basename}.mp4"
        pose_jsonl_path = output_dir / f"{basename}_poses.jsonl"
        meta_json_path = output_dir / f"{basename}_meta.json"
        for path in (video_path, pose_jsonl_path, meta_json_path):
            if path.exists():
                raise FileExistsError(f"录制输出已存在: {path}")
        height, width = frame_shape[:2]
        writer = self._open_video_writer(video_path, (width, height), request.video_fps)
        pose_file = pose_jsonl_path.open("w", encoding="utf-8", buffering=1)
        info = ActiveRecordingInfo(
            basename=basename,
            output_dir=str(output_dir),
            video_path=str(video_path),
            pose_jsonl_path=str(pose_jsonl_path),
            meta_json_path=str(meta_json_path),
            video_fps=float(request.video_fps),
            record_stream=request.record_stream,
            started_at_s=time.time(),
        )
        meta_json_path.write_text(
            json.dumps(
                {
                    "basename": basename,
                    "output_dir": str(output_dir),
                    "video_path": str(video_path),
                    "pose_jsonl_path": str(pose_jsonl_path),
                    "record_stream": request.record_stream,
                    "video_fps": float(request.video_fps),
                    "frame_width": int(width),
                    "frame_height": int(height),
                    "started_at_s": float(info.started_at_s),
                    "first_frame_timestamp_s": float(frame_timestamp_s),
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        self._writer = writer
        self._pose_file = pose_file
        self._meta_path = meta_json_path
        self._info = info
        self._video_start_timestamp_s = float(frame_timestamp_s)
        self._last_written_slot = -1
        self.state.mark_recording_active(info)
        print(f"[live_service] recording started: {video_path}")

    def _stop_active(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._pose_file is not None:
            self._pose_file.close()
            self._pose_file = None
        if self._meta_path is not None and self._meta_path.exists() and self._info is not None:
            self._meta_path.write_text(
                json.dumps(
                    {
                        "basename": self._info.basename,
                        "output_dir": self._info.output_dir,
                        "video_path": self._info.video_path,
                        "pose_jsonl_path": self._info.pose_jsonl_path,
                        "record_stream": self._info.record_stream,
                        "video_fps": float(self._info.video_fps),
                        "started_at_s": float(self._info.started_at_s),
                        "stopped_at_s": time.time(),
                        "frame_count": int(self._info.frame_count),
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ) + "\n",
                encoding="utf-8",
            )
        if self._info is not None:
            print(f"[live_service] recording stopped: {self._info.video_path}")
        self._info = None
        self._meta_path = None
        self._video_start_timestamp_s = None
        self._last_written_slot = -1
        self.state.mark_recording_stopped()

    def process_frame(
        self,
        *,
        raw_bgr: np.ndarray,
        display_bgr: np.ndarray,
        snapshot: PoseSnapshot,
        frame_timestamp_s: float,
    ) -> None:
        frame_shape = raw_bgr.shape if self._info is None else None
        if frame_shape is not None:
            self._start_if_requested(frame_shape, frame_timestamp_s)
        if self._info is None or self._writer is None or self._pose_file is None:
            if self.state.consume_stop_recording_requested():
                self._stop_active()
            return

        if self._video_start_timestamp_s is None:
            self._video_start_timestamp_s = float(frame_timestamp_s)
            self._last_written_slot = -1

        frame_bgr = display_bgr if self._info.record_stream == "display" else raw_bgr
        elapsed_s = max(float(frame_timestamp_s) - float(self._video_start_timestamp_s), 0.0)
        target_slot = max(int(np.floor(elapsed_s * float(self._info.video_fps) + 1e-6)), 0)
        while self._last_written_slot < target_slot:
            self._writer.write(frame_bgr)
            self._last_written_slot += 1
            self._info.frame_count += 1
        self.state.update_recording_frame_count(self._info.frame_count)
        self._pose_file.write(
            json.dumps(
                {
                    "timestamp_s": float(snapshot.timestamp_s),
                    "frame_id": int(snapshot.frame_id),
                    "frame_name": snapshot.frame_name,
                    "state": snapshot.state,
                    "tracked_count": int(snapshot.tracked_count),
                    "target_count": int(snapshot.target_count),
                    "payload": snapshot.payload,
                    "xyz_mm": snapshot.xyz_mm,
                },
                ensure_ascii=False,
                sort_keys=True,
            ) + "\n"
        )
        if self.state.consume_stop_recording_requested():
            self._stop_active()

    def close(self) -> None:
        if self._info is not None or self._writer is not None or self._pose_file is not None:
            self._stop_active()


def detect_pose_on_current_frame(
    *,
    packet: lowlat.FramePacket,
    requested_part_names: list[str],
    yolo_model,
    predictor,
    estimator_map: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    cam_K_runtime: np.ndarray,
    base_camera_transform: np.ndarray | None,
) -> tuple[PoseSnapshot, np.ndarray, dict[str, Any]]:
    bgr = packet.bgr
    rgb = packet.rgb
    depth_m = packet.depth_m
    frame_name = args.send_pose_frame
    display = bgr.copy()

    detect_start = time.perf_counter()
    detections = lowlat.pick_target_bboxes(
        yolo_model=yolo_model,
        image_bgr=bgr,
        target_part_names=requested_part_names,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        imgsz=args.yolo_imgsz,
    )
    detect_ms = (time.perf_counter() - detect_start) * 1000.0

    if args.init_mask_source == "sam" and detections and predictor is not None:
        predictor.set_image(rgb)

    detected_objects: dict[str, dict[str, Any]] = {}
    register_cost_ms: dict[str, float] = {}
    for part_name in requested_part_names:
        detection = detections.get(part_name)
        if detection is None:
            continue
        estimator_entry = estimator_map[part_name]
        estimator_entry["estimator"].pose_last = None
        try:
            if args.init_mask_source == "sam" and predictor is not None:
                masks, _, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=detection["bbox"][None, :],
                    multimask_output=False,
                )
                object_mask = masks[0]
            else:
                object_mask = lowlat.build_mask_from_bbox(rgb.shape, detection["bbox"])

            register_start = time.perf_counter()
            pose = estimator_entry["estimator"].register(
                K=cam_K_runtime,
                rgb=rgb,
                depth=depth_m,
                ob_mask=object_mask,
                iteration=args.est_refine_iter,
            )
            register_cost_ms[part_name] = (time.perf_counter() - register_start) * 1000.0
            center_pose = pose @ np.linalg.inv(estimator_entry["to_origin"])
            pose_bbox_xyxy = lowlat.compute_projected_bbox_xyxy(
                cam_K_runtime,
                center_pose,
                estimator_entry["bbox_3d"],
                bgr.shape,
                pad_px=4.0,
            )
            coarse_bbox_xyxy = lowlat.compute_center_diameter_bbox_xyxy(
                cam_K_runtime,
                center_pose,
                estimator_entry["estimator"].diameter,
                bgr.shape,
                scale=1.15,
                pad_px=4.0,
            )
            if not lowlat.is_pose_bbox_consistent(
                reference_bbox_xyxy=detection["bbox"],
                projected_bbox_xyxy=pose_bbox_xyxy,
                min_iou=lowlat.INIT_POSE_MIN_IOU,
                max_center_ratio=lowlat.INIT_POSE_MAX_CENTER_RATIO,
            ):
                estimator_entry["estimator"].pose_last = None
                continue
            detected_objects[part_name] = {
                "center_pose": center_pose,
                "bbox_xyxy": detection["bbox"] if pose_bbox_xyxy is None else pose_bbox_xyxy,
                "pose_bbox_xyxy": pose_bbox_xyxy,
                "coarse_bbox_xyxy": coarse_bbox_xyxy,
                "score": detection["score"],
            }
        except Exception as exc:
            estimator_entry["estimator"].pose_last = None
            print(f"[live_service] on-demand detect failed: {part_name}: {exc}")

    if args.show_detection_boxes:
        display = lowlat.draw_detection_boxes(display, detections, detected_objects)
    if args.draw_pose != "none":
        for part_name in requested_part_names:
            tracked = detected_objects.get(part_name)
            if tracked is None:
                continue
            estimator_entry = estimator_map[part_name]
            display, _, drawn_edges, _ = lowlat.draw_pose_overlay(
                display,
                cam_K_runtime,
                tracked["center_pose"],
                estimator_entry["bbox_3d"],
                args.draw_pose,
                line_color=lowlat.get_part_color(part_name),
            )
            if drawn_edges > 0:
                display = lowlat.draw_pose_name(display, cam_K_runtime, tracked["center_pose"], part_name)

    snapshot = build_snapshot(
        frame_id=packet.frame_id,
        frame_name=frame_name,
        pose_objects=detected_objects,
        target_part_names=requested_part_names,
        base_camera_transform=base_camera_transform,
        active_state="POSE_READY",
        idle_state="POSE_MISSING",
        timestamp_s=time.time(),
    )
    summary = {
        "detect_ms": float(detect_ms),
        "register_ms": register_cost_ms,
        "requested_parts": list(requested_part_names),
        "detected_parts": list(snapshot.payload.keys()),
    }
    return snapshot, display, summary


def build_parser() -> argparse.ArgumentParser:
    parser = lowlat.build_parser()
    parser.description = "FoundationPose live service: keeps the camera open, records raw video, and runs pose estimation on demand"
    parser.add_argument("--service_host", type=str, default=DEFAULT_SERVICE_HOST)
    parser.add_argument("--service_port", type=int, default=DEFAULT_SERVICE_PORT)
    parser.add_argument("--record_output_dir", type=str, default=DEFAULT_RECORD_OUTPUT_DIR)
    parser.add_argument("--record_stream", type=str, default="raw", choices=["display", "raw"])
    parser.add_argument("--record_video_fps", type=float, default=30.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.dump_pose_part_name = ""
    args.exit_after_pose_dump = False

    if not (0 < args.runtime_scale <= 1.0):
        raise ValueError("--runtime_scale must be in (0, 1]")
    if not (0 < args.preview_scale <= 1.0):
        raise ValueError("--preview_scale must be in (0, 1]")

    os.makedirs(args.debug_dir, exist_ok=True)
    lowlat.set_logging_format(level=30)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setUseOptimized(True)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    target_part_names = lowlat.parse_target_part_names(args.target_part_names, args.target_part_name)
    base_camera_transform = None
    if args.send_pose_frame == "base":
        base_camera_transform = lowlat.maybe_load_base_camera_transform(args.handeye_result)
        print(f"坐标输出: base ({os.path.abspath(args.handeye_result)})")
    else:
        print("坐标输出: camera")

    cam_K_file = np.loadtxt(args.cam_K).reshape(3, 3).astype(np.float32)
    if args.camera_profile == "720p":
        camera_resolution = lowlat.ColorResolution.RES_720P
        camera_profile_name = "720P"
        base_width, base_height = 1280.0, 720.0
    else:
        camera_resolution = lowlat.ColorResolution.RES_1536P
        camera_profile_name = "1536P"
        base_width, base_height = 2048.0, 1536.0

    print(f"服务管理零件: {', '.join(target_part_names)}")
    print(f"live service: {args.service_host}:{int(args.service_port)}")

    shared_runtime = lowlat.build_shared_runtime(
        refine_input_size=args.refine_input_size,
        score_input_size=args.score_input_size,
        refine_crop_ratio=args.refine_crop_ratio,
        score_crop_ratio=args.score_crop_ratio,
    )
    estimator_map = lowlat.load_estimators(target_part_names, args.debug_dir, args.debug, shared_runtime)

    print(f"加载 YOLO: {args.yolo_weights}")
    yolo_model = lowlat.YOLO(args.yolo_weights)
    print(f"YOLO 运行设备: {lowlat.YOLO_DEVICE_DEFAULT}, half={lowlat.YOLO_HALF_DEFAULT}")
    dummy_size = max(320, int(args.yolo_imgsz))
    dummy_frame = np.zeros((dummy_size, dummy_size, 3), dtype=np.uint8)
    try:
        yolo_model.predict(
            source=dummy_frame,
            imgsz=int(args.yolo_imgsz),
            conf=args.conf_thres,
            iou=args.iou_thres,
            device=lowlat.YOLO_DEVICE_DEFAULT,
            half=lowlat.YOLO_HALF_DEFAULT,
            max_det=1,
            verbose=False,
        )
        print("YOLO 预热完成")
    except Exception as exc:
        print(f"YOLO 预热失败，继续运行: {exc}")

    predictor = None
    if args.init_mask_source == "sam":
        print(f"加载 SAM: {args.sam_weights}")
        sam_model = lowlat.create_sam_model(args.sam_weights, use_gpu=True)
        predictor = lowlat.SamPredictor(sam_model)

    camera_config = lowlat.Config(
        color_format=lowlat.pyk4a.ImageFormat.COLOR_MJPG,
        camera_fps=lowlat.FPS.FPS_30,
        color_resolution=camera_resolution,
        depth_mode=lowlat.DepthMode.WFOV_2X2BINNED,
        synchronized_images_only=False,
    )
    k4a = lowlat.PyK4A(camera_config)
    lowlat.configure_kinect(k4a, args.exposure_usec, args.gain, args.whitebalance, camera_profile_name)
    time.sleep(1.5)

    color_K_device = np.asarray(k4a.calibration.get_camera_matrix(lowlat.CalibrationType.COLOR), dtype=np.float32)
    cam_K_base, cam_k_source = lowlat.choose_camera_matrix_base(
        camera_profile=args.camera_profile,
        cam_k_mode=args.cam_k_mode,
        cam_K_file=cam_K_file,
        color_K_device=color_K_device,
    )
    cam_K_runtime = lowlat.scale_camera_matrix(cam_K_base, args.runtime_scale)
    print(
        f"运行内参来源: {cam_k_source} "
        f"base=({lowlat.camera_matrix_summary(cam_K_base)}) "
        f"runtime=({lowlat.camera_matrix_summary(cam_K_runtime)})"
    )

    frame_grabber = None
    use_sdk_depth_alignment = args.depth_alignment == "sdk"
    depth_aligner = None
    if not use_sdk_depth_alignment:
        depth_aligner = lowlat.FastDepthAligner(
            k4a=k4a,
            color_K=cam_K_base,
            color_width=int(base_width),
            color_height=int(base_height),
        )
        print(
            "深度对齐: custom "
            f"output={int(round(base_width * args.runtime_scale))}x{int(round(base_height * args.runtime_scale))}"
        )
    else:
        print("深度对齐: sdk transformed_depth")

    capture_frame_id = 0
    if args.capture_mode == "latest_thread":
        frame_grabber = lowlat.LatestK4AFrameGrabber(
            k4a,
            runtime_scale=args.runtime_scale,
            depth_aligner=depth_aligner,
            use_sdk_depth_alignment=use_sdk_depth_alignment,
        )
        frame_grabber.start()
        print("取流模式: latest_thread")
    else:
        print("取流模式: direct")

    state = ServiceState(target_part_names)
    server = JsonCommandServer((args.service_host, int(args.service_port)), JsonCommandHandler, state)
    server_thread = threading.Thread(target=server.serve_forever, name="foundationpose-live-service", daemon=True)
    server_thread.start()
    print(f"[live_service] command server started at {args.service_host}:{int(args.service_port)}")

    recorder = LiveRecorder(state=state, default_output_dir=args.record_output_dir)
    last_processed_frame_id = -1
    last_console_time = 0.0
    last_profile_time = 0.0
    last_request_summary: dict[str, Any] | None = None
    last_request_snapshot: PoseSnapshot | None = None
    frame_name = args.send_pose_frame

    print("服务已进入空闲抓帧模式；只有收到 get_pose/get_all_poses 命令时才会执行识别。")
    print("按键说明: q=退出")
    try:
        while True:
            if state.shutdown_requested():
                print("[live_service] shutdown requested")
                break

            if args.capture_mode == "latest_thread":
                packet = frame_grabber.get_latest()
                if packet is None or packet.frame_id == last_processed_frame_id:
                    time.sleep(0.001)
                    continue
                last_processed_frame_id = packet.frame_id
            else:
                packet = lowlat.capture_packet_once(
                    k4a,
                    runtime_scale=args.runtime_scale,
                    frame_id=capture_frame_id,
                    depth_aligner=depth_aligner,
                    use_sdk_depth_alignment=use_sdk_depth_alignment,
                    drain_latest=True,
                    drain_max=args.capture_drain_max,
                )
                if packet is None:
                    continue
                capture_frame_id += 1
                last_processed_frame_id = packet.frame_id

            capture_timestamp_s = packet_time_seconds(packet)
            display = packet.bgr.copy()
            frame_snapshot = build_idle_snapshot(packet.frame_id, frame_name, target_part_names, time.time())
            request_summary = None

            pose_request = state.consume_pose_request()
            if pose_request is not None:
                request_start = time.perf_counter()
                try:
                    snapshot, detected_display, detect_summary = detect_pose_on_current_frame(
                        packet=packet,
                        requested_part_names=list(pose_request.part_names),
                        yolo_model=yolo_model,
                        predictor=predictor,
                        estimator_map=estimator_map,
                        args=args,
                        cam_K_runtime=cam_K_runtime,
                        base_camera_transform=base_camera_transform,
                    )
                except Exception as exc:
                    state.complete_pose_request(pose_request.request_id, None, f"pose_request_failed: {exc}")
                    print(f"[live_service] pose request failed: {exc}")
                else:
                    detect_summary["total_request_ms"] = (time.perf_counter() - request_start) * 1000.0
                    display = detected_display
                    frame_snapshot = snapshot
                    state.complete_pose_request(pose_request.request_id, snapshot, None)
                    last_request_summary = detect_summary
                    last_request_snapshot = snapshot
                    if snapshot.payload and time.time() - last_console_time >= args.console_interval_sec:
                        for part_name, xyz in snapshot.xyz_mm.items():
                            print(f"{part_name}: {xyz['x']:.3f}, {xyz['y']:.3f}, {xyz['z']:.3f}")
                        last_console_time = time.time()
                    request_summary = detect_summary

            recorder.process_frame(
                raw_bgr=packet.bgr,
                display_bgr=display,
                snapshot=frame_snapshot,
                frame_timestamp_s=capture_timestamp_s,
            )

            status_lines = [
                f"state={frame_snapshot.state} managed={len(target_part_names)} frame={frame_name} capture={args.capture_mode}",
            ]
            if last_request_snapshot is not None:
                status_lines.append(
                    f"last_pose frame={last_request_snapshot.frame_id} found={last_request_snapshot.tracked_count}/{last_request_snapshot.target_count}"
                )
                for part_name, xyz in last_request_snapshot.xyz_mm.items():
                    status_lines.append(f"{part_name}: {xyz['x']:.3f}, {xyz['y']:.3f}, {xyz['z']:.3f}")
            if request_summary is not None:
                register_text = ", ".join(
                    f"{name}:{cost:.1f}ms" for name, cost in sorted(request_summary["register_ms"].items())
                ) or "none"
                status_lines.append(
                    f"request detect={request_summary['detect_ms']:.1f}ms total={request_summary['total_request_ms']:.1f}ms reg={register_text}"
                )

            if args.profile_runtime and request_summary is not None and time.time() - last_profile_time >= 0.5:
                print(
                    "[profile] "
                    f"request_parts={','.join(request_summary['requested_parts'])} "
                    f"detected_parts={','.join(request_summary['detected_parts']) or 'none'} "
                    f"detect={request_summary['detect_ms']:.1f}ms "
                    f"total={request_summary['total_request_ms']:.1f}ms"
                )
                last_profile_time = time.time()

            if not args.no_window:
                vis = lowlat.overlay_status(display, status_lines)
                vis = lowlat.maybe_resize_preview(vis, args.preview_scale)
                cv2.imshow("FoundationPose Live Service", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    except Exception as exc:
        state.set_last_error(str(exc))
        raise
    finally:
        try:
            recorder.close()
        except Exception as exc:
            print(f"[live_service] recorder close failed: {exc}")
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        if frame_grabber is not None:
            frame_grabber.stop()
        try:
            k4a.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
