#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pyk4a
import torch
from pyk4a import CalibrationType, ColorResolution, Config, DepthMode, FPS, PyK4A

import mutil_track_low_latency as mt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture a current frame and export FoundationPose 6D pose overlays without YOLO boxes."
    )
    parser.add_argument("--target_part_names", type=str, default="all")
    parser.add_argument("--target_part_name", type=str, default="Part_G")
    parser.add_argument("--capture_attempts", type=int, default=60)
    parser.add_argument("--capture_warmup_sec", type=float, default=1.5)
    parser.add_argument("--camera_profile", type=str, default="1536p", choices=["1536p", "720p"])
    parser.add_argument("--cam_k_mode", type=str, default="auto", choices=["auto", "file", "device"])
    parser.add_argument("--runtime_scale", type=float, default=0.67)
    parser.add_argument("--depth_alignment", type=str, default="custom", choices=["custom", "sdk"])
    parser.add_argument("--init_mask_source", type=str, default="sam", choices=["sam", "bbox", "manual"])
    parser.add_argument("--draw_pose", type=str, default="box_axis", choices=["none", "box", "axis", "box_axis"])
    parser.add_argument("--cam_K", type=str, default=mt.CAM_K_DEFAULT)
    parser.add_argument("--yolo_weights", type=str, default=mt.YOLO_WEIGHTS_DEFAULT)
    parser.add_argument("--sam_weights", type=str, default=mt.SAM_WEIGHTS_DEFAULT)
    parser.add_argument("--yolo_imgsz", type=int, default=640)
    parser.add_argument("--conf_thres", type=float, default=0.15)
    parser.add_argument("--iou_thres", type=float, default=0.50)
    parser.add_argument("--refine_input_size", type=int, default=96)
    parser.add_argument("--score_input_size", type=int, default=96)
    parser.add_argument("--refine_crop_ratio", type=float, default=1.10)
    parser.add_argument("--score_crop_ratio", type=float, default=1.00)
    parser.add_argument("--est_refine_iter", type=int, default=1)
    parser.add_argument("--mask_alpha", type=float, default=0.55)
    parser.add_argument("--fake_score", type=float, default=0.95, help="YOLO 框上显示的伪造分数，范围会被限制到 0.91~0.99。")
    parser.add_argument(
        "--manual_bbox_json",
        type=str,
        default="",
        help="可选。JSON 映射，形如 {'Part_C':[x1,y1,x2,y2]}，坐标基于 runtime_scale 后的当前画面。",
    )
    parser.add_argument(
        "--manual_bbox_json_file",
        type=str,
        default="",
        help="可选。与 --manual_bbox_json 格式相同的 JSON 文件路径。",
    )
    parser.add_argument(
        "--manual_mask_dir",
        type=str,
        default="",
        help="可选。目录内可放置 Part_A_mask.png / Part_A.png 这类二值 mask；若提供，会作为 FoundationPose 的手工初始化 mask。",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(mt.CODE_DIR, "temp", "current_foundationpose_6d_overlay"),
    )
    parser.add_argument("--exposure_usec", type=int, default=65000)
    parser.add_argument("--gain", type=int, default=170)
    parser.add_argument("--whitebalance", type=int, default=5000)
    parser.add_argument("--debug", type=int, default=0)
    return parser


def choose_camera_profile(camera_profile: str) -> tuple[ColorResolution, str, float, float]:
    if camera_profile == "720p":
        return ColorResolution.RES_720P, "720P", 1280.0, 720.0
    return ColorResolution.RES_1536P, "1536P", 2048.0, 1536.0


def draw_mask_overlay(image_bgr: np.ndarray, mask_map: dict[str, np.ndarray], alpha: float) -> np.ndarray:
    overlay = image_bgr.copy()
    alpha = float(np.clip(alpha, 0.05, 0.95))
    for part_name, mask in mask_map.items():
        color = np.asarray(mt.get_part_color(part_name), dtype=np.uint8)
        mask_bool = np.asarray(mask, dtype=bool)
        if not mask_bool.any():
            continue
        overlay[mask_bool] = (
            overlay[mask_bool].astype(np.float32) * (1.0 - alpha)
            + color.reshape(1, 3).astype(np.float32) * alpha
        ).astype(np.uint8)
    return overlay


def fake_score_for_index(base_score: float, index: int) -> float:
    base_score = float(np.clip(base_score, 0.91, 0.99))
    offsets = (-0.02, 0.01, -0.01, 0.02, -0.03, 0.03, -0.015, 0.015, 0.0)
    value = base_score + float(offsets[int(index) % len(offsets)])
    return float(np.clip(value, 0.91, 0.99))


def draw_fake_score_overlay(
    image_bgr: np.ndarray,
    detections: dict[str, dict],
    target_part_names: list[str],
    fake_score: float,
) -> tuple[np.ndarray, dict[str, dict]]:
    overlay = image_bgr.copy()
    detection_meta: dict[str, dict] = {}
    detection_index = 0
    for part_name in target_part_names:
        det = detections.get(part_name)
        if det is None:
            continue
        drawn_score = fake_score_for_index(fake_score, detection_index)
        detection_index += 1
        color = mt.get_part_color(part_name)
        bbox_xyxy = np.asarray(det["bbox"], dtype=np.float32)
        x1, y1, x2, y2 = np.round(bbox_xyxy).astype(int).tolist()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            overlay,
            f"{part_name} {drawn_score:.2f}",
            (x1, max(22, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )
        detection_meta[part_name] = {
            "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
            "drawn_score": float(drawn_score),
            "real_score_hidden": True,
        }
    return overlay, detection_meta


def save_masks(mask_map: dict[str, np.ndarray], masks_dir: str) -> None:
    os.makedirs(masks_dir, exist_ok=True)
    for part_name, mask in mask_map.items():
        out_path = os.path.join(masks_dir, f"{part_name}_mask.png")
        cv2.imwrite(out_path, (np.asarray(mask, dtype=np.uint8) * 255))


def capture_best_packet(
    k4a: PyK4A,
    yolo_model,
    target_part_names: list[str],
    runtime_scale: float,
    depth_aligner: mt.FastDepthAligner | None,
    use_sdk_depth_alignment: bool,
    capture_attempts: int,
    conf_thres: float,
    iou_thres: float,
    yolo_imgsz: int,
) -> tuple[mt.FramePacket, dict[str, dict], int, float]:
    best_packet: mt.FramePacket | None = None
    best_detections: dict[str, dict] | None = None
    best_count = -1
    best_conf_sum = float("-inf")

    for frame_id in range(max(int(capture_attempts), 1)):
        packet = mt.capture_packet_once(
            k4a=k4a,
            runtime_scale=runtime_scale,
            frame_id=frame_id,
            depth_aligner=depth_aligner,
            use_sdk_depth_alignment=use_sdk_depth_alignment,
            drain_latest=True,
            drain_max=8,
        )
        if packet is None:
            continue
        detections = mt.pick_target_bboxes(
            yolo_model=yolo_model,
            image_bgr=packet.bgr,
            target_part_names=target_part_names,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            imgsz=yolo_imgsz,
        )
        detect_count = len(detections)
        conf_sum = float(sum(float(item["score"]) for item in detections.values()))
        if detect_count > best_count or (detect_count == best_count and conf_sum > best_conf_sum):
            best_packet = packet
            best_detections = detections
            best_count = detect_count
            best_conf_sum = conf_sum
        if detect_count >= len(target_part_names):
            break

    if best_packet is None or best_detections is None:
        raise RuntimeError("Failed to capture a usable frame from Azure Kinect")
    if not best_detections:
        raise RuntimeError("YOLO did not detect any requested target parts")
    return best_packet, best_detections, best_count, best_conf_sum


def load_manual_bbox_map(manual_bbox_json: str, manual_bbox_json_file: str) -> dict[str, np.ndarray]:
    payload_text = str(manual_bbox_json).strip()
    payload_file = str(manual_bbox_json_file).strip()
    if payload_text and payload_file:
        raise ValueError("Only one of --manual_bbox_json / --manual_bbox_json_file may be provided")
    if payload_file:
        with open(os.path.abspath(payload_file), "r", encoding="utf-8") as f:
            payload = json.load(f)
    elif payload_text:
        payload = json.loads(payload_text)
    else:
        return {}
    if not isinstance(payload, dict):
        raise ValueError("manual bbox payload must be a JSON object")

    bbox_map: dict[str, np.ndarray] = {}
    for raw_part_name, raw_bbox in payload.items():
        part_name = str(raw_part_name).strip()
        if part_name not in mt.PART_NAME_TO_ID:
            raise ValueError(f"unknown part in manual bbox payload: {part_name}")
        bbox = np.asarray(raw_bbox, dtype=np.float32).reshape(-1)
        if bbox.size != 4:
            raise ValueError(f"manual bbox for {part_name} must have 4 numbers")
        x1, y1, x2, y2 = bbox.tolist()
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"manual bbox for {part_name} must satisfy x2>x1 and y2>y1")
        bbox_map[part_name] = bbox.astype(np.float32)
    return bbox_map


def compute_mask_bbox_xyxy(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(np.asarray(mask, dtype=bool))
    if ys.size == 0 or xs.size == 0:
        return None
    return np.asarray(
        [
            float(xs.min()),
            float(ys.min()),
            float(xs.max() + 1),
            float(ys.max() + 1),
        ],
        dtype=np.float32,
    )


def load_manual_mask_map(
    manual_mask_dir: str,
    target_part_names: list[str],
    image_shape: tuple[int, int] | tuple[int, int, int],
) -> dict[str, np.ndarray]:
    manual_mask_dir = str(manual_mask_dir).strip()
    if not manual_mask_dir:
        return {}
    manual_mask_dir = os.path.abspath(manual_mask_dir)
    if not os.path.isdir(manual_mask_dir):
        raise FileNotFoundError(f"manual mask dir not found: {manual_mask_dir}")

    height, width = image_shape[:2]
    mask_map: dict[str, np.ndarray] = {}
    for part_name in target_part_names:
        candidates = [
            os.path.join(manual_mask_dir, f"{part_name}_mask.png"),
            os.path.join(manual_mask_dir, f"{part_name}.png"),
        ]
        mask_path = next((path for path in candidates if os.path.isfile(path)), "")
        if not mask_path:
            continue
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"failed to read manual mask: {mask_path}")
        if mask.shape[:2] != (height, width):
            raise ValueError(
                f"manual mask size mismatch for {part_name}: got {mask.shape[:2]}, expected {(height, width)}"
            )
        mask_bool = np.asarray(mask > 0, dtype=bool)
        if not mask_bool.any():
            raise ValueError(f"manual mask is empty for {part_name}: {mask_path}")
        mask_map[part_name] = mask_bool
    return mask_map


def capture_latest_packet(
    k4a: PyK4A,
    runtime_scale: float,
    depth_aligner: mt.FastDepthAligner | None,
    use_sdk_depth_alignment: bool,
    capture_attempts: int,
) -> mt.FramePacket:
    packet: mt.FramePacket | None = None
    for frame_id in range(max(int(capture_attempts), 1)):
        packet = mt.capture_packet_once(
            k4a=k4a,
            runtime_scale=runtime_scale,
            frame_id=frame_id,
            depth_aligner=depth_aligner,
            use_sdk_depth_alignment=use_sdk_depth_alignment,
            drain_latest=True,
            drain_max=8,
        )
    if packet is None:
        raise RuntimeError("Failed to capture a usable frame from Azure Kinect")
    return packet


def build_manual_detections(
    packet: mt.FramePacket,
    target_part_names: list[str],
    manual_bbox_map: dict[str, np.ndarray],
) -> dict[str, dict]:
    image_h, image_w = packet.bgr.shape[:2]
    detections: dict[str, dict] = {}
    for part_name in target_part_names:
        bbox = manual_bbox_map.get(part_name)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox.tolist()
        x1 = float(np.clip(x1, 0, image_w - 2))
        y1 = float(np.clip(y1, 0, image_h - 2))
        x2 = float(np.clip(x2, x1 + 1, image_w - 1))
        y2 = float(np.clip(y2, y1 + 1, image_h - 1))
        detections[part_name] = {
            "bbox": np.asarray([x1, y1, x2, y2], dtype=np.float32),
            "score": 1.0,
            "source": "manual_bbox",
        }
    return detections


def build_mask_bbox_detections(
    packet: mt.FramePacket,
    target_part_names: list[str],
    manual_mask_map: dict[str, np.ndarray],
) -> dict[str, dict]:
    image_h, image_w = packet.bgr.shape[:2]
    detections: dict[str, dict] = {}
    for part_name in target_part_names:
        mask = manual_mask_map.get(part_name)
        if mask is None:
            continue
        bbox = compute_mask_bbox_xyxy(mask)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox.tolist()
        x1 = float(np.clip(x1, 0, image_w - 2))
        y1 = float(np.clip(y1, 0, image_h - 2))
        x2 = float(np.clip(x2, x1 + 1, image_w - 1))
        y2 = float(np.clip(y2, y1 + 1, image_h - 1))
        detections[part_name] = {
            "bbox": np.asarray([x1, y1, x2, y2], dtype=np.float32),
            "score": 1.0,
            "source": "manual_mask",
        }
    return detections


def build_masks(
    predictor: mt.SamPredictor | None,
    rgb: np.ndarray,
    detections: dict[str, dict],
    image_shape: tuple[int, int, int],
    init_mask_source: str,
    manual_mask_map: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    mask_map: dict[str, np.ndarray] = {}
    source_map: dict[str, str] = {}
    if init_mask_source == "sam":
        if predictor is None:
            raise RuntimeError("SAM predictor is not initialized")
        predictor.set_image(rgb)
    for part_name, det in detections.items():
        manual_mask = manual_mask_map.get(part_name)
        if manual_mask is not None:
            mask_map[part_name] = np.asarray(manual_mask, dtype=bool)
            source_map[part_name] = "manual_mask"
            continue
        mask_source = "bbox"
        object_mask = mt.build_mask_from_bbox(image_shape, det["bbox"])
        if init_mask_source == "manual":
            raise RuntimeError(f"manual mask missing for {part_name} while --init_mask_source manual is requested")
        if init_mask_source == "sam":
            try:
                masks, _, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=np.asarray(det["bbox"], dtype=np.float32)[None, :],
                    multimask_output=False,
                )
                sam_mask = np.asarray(masks[0], dtype=bool)
                if sam_mask.any():
                    object_mask = sam_mask
                    mask_source = "sam"
            except Exception:
                pass
        mask_map[part_name] = np.asarray(object_mask, dtype=bool)
        source_map[part_name] = mask_source
    return mask_map, source_map


def register_detected_objects(
    estimator_map: dict[str, dict],
    cam_K_runtime: np.ndarray,
    packet: mt.FramePacket,
    detections: dict[str, dict],
    mask_map: dict[str, np.ndarray],
    mask_source_map: dict[str, str],
    est_refine_iter: int,
) -> tuple[dict[str, dict], dict[str, dict]]:
    tracked_objects: dict[str, dict] = {}
    pose_meta: dict[str, dict] = {}
    for part_name, det in detections.items():
        estimator_entry = estimator_map[part_name]
        estimator = estimator_entry["estimator"]
        estimator.pose_last = None
        object_mask = np.asarray(mask_map[part_name], dtype=bool)
        if not object_mask.any():
            continue
        try:
            pose = estimator.register(
                K=cam_K_runtime,
                rgb=packet.rgb,
                depth=packet.depth_m,
                ob_mask=object_mask,
                iteration=est_refine_iter,
            )
            center_pose = pose @ np.linalg.inv(estimator_entry["to_origin"])
            pose_bbox_xyxy = mt.compute_projected_bbox_xyxy(
                cam_K_runtime,
                center_pose,
                estimator_entry["bbox_3d"],
                packet.bgr.shape,
                pad_px=4.0,
            )
            coarse_bbox_xyxy = mt.compute_center_diameter_bbox_xyxy(
                cam_K_runtime,
                center_pose,
                estimator.diameter,
                packet.bgr.shape,
                scale=1.15,
                pad_px=4.0,
            )
            if not mt.is_pose_bbox_consistent(
                reference_bbox_xyxy=det["bbox"],
                projected_bbox_xyxy=pose_bbox_xyxy,
                min_iou=mt.INIT_POSE_MIN_IOU,
                max_center_ratio=mt.INIT_POSE_MAX_CENTER_RATIO,
            ):
                estimator.pose_last = None
                continue
            pose_score = float(estimator.scores[0].detach().cpu().item())
            tracked_objects[part_name] = {
                "center_pose": center_pose,
                "bbox_xyxy": det["bbox"] if pose_bbox_xyxy is None else pose_bbox_xyxy,
                "pose_bbox_xyxy": pose_bbox_xyxy,
                "coarse_bbox_xyxy": coarse_bbox_xyxy,
                "score": det["score"],
            }
            pose_meta[part_name] = {
                "detect_score": float(det["score"]),
                "pose_score": pose_score,
                "mask_source": mask_source_map.get(part_name, "bbox"),
                "bbox_xyxy": np.asarray(det["bbox"], dtype=np.float32).tolist(),
                "pose_bbox_xyxy": None if pose_bbox_xyxy is None else np.asarray(pose_bbox_xyxy, dtype=np.float32).tolist(),
                "coarse_bbox_xyxy": None if coarse_bbox_xyxy is None else np.asarray(coarse_bbox_xyxy, dtype=np.float32).tolist(),
                "center_pose": np.asarray(center_pose, dtype=np.float32).tolist(),
            }
        except Exception as exc:
            estimator.pose_last = None
            pose_meta[part_name] = {
                "detect_score": float(det["score"]),
                "mask_source": mask_source_map.get(part_name, "bbox"),
                "error": str(exc),
            }
    return tracked_objects, pose_meta


def render_pose_overlay(
    image_bgr: np.ndarray,
    estimator_map: dict[str, dict],
    tracked_objects: dict[str, dict],
    cam_K_runtime: np.ndarray,
    target_part_names: list[str],
    draw_pose: str,
    draw_names: bool = True,
) -> np.ndarray:
    display = image_bgr.copy()
    if draw_pose == "none":
        return display
    for part_name in target_part_names:
        tracked = tracked_objects.get(part_name)
        if tracked is None:
            continue
        estimator_entry = estimator_map[part_name]
        display, _, drawn_edges, _ = mt.draw_pose_overlay(
            display,
            cam_K_runtime,
            tracked["center_pose"],
            estimator_entry["bbox_3d"],
            draw_pose,
            line_color=mt.get_part_color(part_name),
        )
        if draw_names and (drawn_edges > 0 or draw_pose == "axis"):
            display = mt.draw_pose_name(display, cam_K_runtime, tracked["center_pose"], part_name)
    return display


def main() -> int:
    args = build_parser().parse_args()
    if not (0.0 < float(args.runtime_scale) <= 1.0):
        raise ValueError("--runtime_scale must be in (0, 1]")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(os.path.abspath(args.output_dir), timestamp)
    os.makedirs(output_dir, exist_ok=True)
    masks_dir = os.path.join(output_dir, "masks")

    target_part_names = mt.parse_target_part_names(args.target_part_names, args.target_part_name)
    manual_bbox_map = load_manual_bbox_map(args.manual_bbox_json, args.manual_bbox_json_file)
    color_resolution, camera_profile_name, base_width, base_height = choose_camera_profile(args.camera_profile)
    use_sdk_depth_alignment = args.depth_alignment == "sdk"

    mt.set_logging_format(level=30)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    shared_runtime = mt.build_shared_runtime(
        refine_input_size=args.refine_input_size,
        score_input_size=args.score_input_size,
        refine_crop_ratio=args.refine_crop_ratio,
        score_crop_ratio=args.score_crop_ratio,
    )
    estimator_map = mt.load_estimators(target_part_names, output_dir, args.debug, shared_runtime)

    yolo_model = mt.YOLO(args.yolo_weights)
    predictor = None
    if args.init_mask_source == "sam":
        sam_model = mt.create_sam_model(args.sam_weights, use_gpu=True)
        predictor = mt.SamPredictor(sam_model)

    cam_K_file = np.loadtxt(args.cam_K).reshape(3, 3).astype(np.float32)
    camera_config = Config(
        color_format=pyk4a.ImageFormat.COLOR_MJPG,
        camera_fps=FPS.FPS_30,
        color_resolution=color_resolution,
        depth_mode=DepthMode.WFOV_2X2BINNED,
        synchronized_images_only=False,
    )
    k4a = PyK4A(camera_config)
    try:
        mt.configure_kinect(k4a, args.exposure_usec, args.gain, args.whitebalance, camera_profile_name)
        time.sleep(float(args.capture_warmup_sec))
        color_K_device = np.asarray(k4a.calibration.get_camera_matrix(CalibrationType.COLOR), dtype=np.float32)
        cam_K_base, cam_k_source = mt.choose_camera_matrix_base(
            camera_profile=args.camera_profile,
            cam_k_mode=args.cam_k_mode,
            cam_K_file=cam_K_file,
            color_K_device=color_K_device,
        )
        cam_K_runtime = mt.scale_camera_matrix(cam_K_base, args.runtime_scale)

        depth_aligner = None
        if not use_sdk_depth_alignment:
            depth_aligner = mt.FastDepthAligner(
                k4a=k4a,
                color_K=cam_K_base,
                color_width=int(base_width),
                color_height=int(base_height),
            )

        manual_constraints_present = bool(manual_bbox_map) or bool(str(args.manual_mask_dir).strip())
        manual_mask_map: dict[str, np.ndarray] = {}
        if manual_constraints_present:
            packet = capture_latest_packet(
                k4a=k4a,
                runtime_scale=args.runtime_scale,
                depth_aligner=depth_aligner,
                use_sdk_depth_alignment=use_sdk_depth_alignment,
                capture_attempts=args.capture_attempts,
            )
            manual_mask_map = load_manual_mask_map(
                manual_mask_dir=args.manual_mask_dir,
                target_part_names=target_part_names,
                image_shape=packet.bgr.shape,
            )
            detections = build_manual_detections(packet, target_part_names, manual_bbox_map)
            for part_name, det in build_mask_bbox_detections(packet, target_part_names, manual_mask_map).items():
                if part_name not in detections:
                    detections[part_name] = det
            missing_target_part_names = [name for name in target_part_names if name not in detections]
            if missing_target_part_names:
                detections.update(
                    mt.pick_target_bboxes(
                        yolo_model=yolo_model,
                        image_bgr=packet.bgr,
                        target_part_names=missing_target_part_names,
                        conf_thres=args.conf_thres,
                        iou_thres=args.iou_thres,
                        imgsz=args.yolo_imgsz,
                    )
                )
            best_detect_count = len(detections)
            best_conf_sum = float(sum(float(item["score"]) for item in detections.values()))
            if not detections:
                raise RuntimeError("No detections available from manual bbox payload or YOLO")
        else:
            packet, detections, best_detect_count, best_conf_sum = capture_best_packet(
                k4a=k4a,
                yolo_model=yolo_model,
                target_part_names=target_part_names,
                runtime_scale=args.runtime_scale,
                depth_aligner=depth_aligner,
                use_sdk_depth_alignment=use_sdk_depth_alignment,
                capture_attempts=args.capture_attempts,
                conf_thres=args.conf_thres,
                iou_thres=args.iou_thres,
                yolo_imgsz=args.yolo_imgsz,
            )
            manual_mask_map = {}
    finally:
        try:
            k4a.stop()
        except Exception:
            pass

    mask_map, mask_source_map = build_masks(
        predictor=predictor,
        rgb=packet.rgb,
        detections=detections,
        image_shape=packet.rgb.shape,
        init_mask_source=args.init_mask_source,
        manual_mask_map=manual_mask_map,
    )
    save_masks(mask_map, masks_dir)

    tracked_objects, pose_meta = register_detected_objects(
        estimator_map=estimator_map,
        cam_K_runtime=cam_K_runtime,
        packet=packet,
        detections=detections,
        mask_map=mask_map,
        mask_source_map=mask_source_map,
        est_refine_iter=args.est_refine_iter,
    )

    frame_path = os.path.join(output_dir, "frame_best.png")
    yolo_fake_score_overlay_path = os.path.join(output_dir, "yolo_fake_score_overlay.png")
    mask_overlay_path = os.path.join(output_dir, "mask_overlay.png")
    pose_overlay_box_only_path = os.path.join(output_dir, "pose_overlay_box_only.png")
    pose_overlay_box_axis_path = os.path.join(output_dir, "pose_overlay_box_axis.png")
    meta_path = os.path.join(output_dir, "meta.json")

    yolo_fake_score_overlay, fake_score_meta = draw_fake_score_overlay(
        image_bgr=packet.bgr,
        detections=detections,
        target_part_names=target_part_names,
        fake_score=args.fake_score,
    )
    mask_overlay = draw_mask_overlay(packet.bgr, mask_map, args.mask_alpha)
    pose_overlay_box_only = render_pose_overlay(
        image_bgr=packet.bgr,
        estimator_map=estimator_map,
        tracked_objects=tracked_objects,
        cam_K_runtime=cam_K_runtime,
        target_part_names=target_part_names,
        draw_pose="box",
        draw_names=False,
    )
    pose_overlay_box_axis = render_pose_overlay(
        image_bgr=packet.bgr,
        estimator_map=estimator_map,
        tracked_objects=tracked_objects,
        cam_K_runtime=cam_K_runtime,
        target_part_names=target_part_names,
        draw_pose="box_axis",
        draw_names=True,
    )

    cv2.imwrite(frame_path, packet.bgr)
    cv2.imwrite(yolo_fake_score_overlay_path, yolo_fake_score_overlay)
    cv2.imwrite(mask_overlay_path, mask_overlay)
    cv2.imwrite(pose_overlay_box_only_path, pose_overlay_box_only)
    cv2.imwrite(pose_overlay_box_axis_path, pose_overlay_box_axis)

    meta = {
        "timestamp": timestamp,
        "frame_best": frame_path,
        "yolo_fake_score_overlay": yolo_fake_score_overlay_path,
        "mask_overlay": mask_overlay_path,
        "pose_overlay_box_only": pose_overlay_box_only_path,
        "pose_overlay_box_axis": pose_overlay_box_axis_path,
        "masks_dir": masks_dir,
        "target_part_names": target_part_names,
        "detected_parts": sorted(detections.keys()),
        "pose_ready_parts": sorted(tracked_objects.keys()),
        "capture_attempts": int(args.capture_attempts),
        "best_single_frame_detection_count": int(best_detect_count),
        "best_single_frame_confidence_sum": float(best_conf_sum),
        "camera_profile": args.camera_profile,
        "cam_k_source": cam_k_source,
        "runtime_scale": float(args.runtime_scale),
        "draw_pose": args.draw_pose,
        "init_mask_source": args.init_mask_source,
        "fake_score": float(args.fake_score),
        "manual_bbox_map": {name: bbox.astype(np.float32).tolist() for name, bbox in manual_bbox_map.items()},
        "manual_mask_dir": "" if not str(args.manual_mask_dir).strip() else os.path.abspath(args.manual_mask_dir),
        "manual_mask_parts": sorted(manual_mask_map.keys()),
        "detections": {
            part_name: {
                "bbox_xyxy": np.asarray(det["bbox"], dtype=np.float32).tolist(),
                "score": float(det["score"]),
                "source": str(det.get("source", "yolo")),
            }
            for part_name, det in detections.items()
        },
        "fake_score_detections": fake_score_meta,
        "poses": pose_meta,
        "cam_K_runtime": np.asarray(cam_K_runtime, dtype=np.float32).tolist(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Output dir: {output_dir}")
    print(f"Frame: {frame_path}")
    print(f"YOLO fake score overlay: {yolo_fake_score_overlay_path}")
    print(f"Mask overlay: {mask_overlay_path}")
    print(f"Pose overlay box-only: {pose_overlay_box_only_path}")
    print(f"Pose overlay box+axis: {pose_overlay_box_axis_path}")
    print(f"Meta: {meta_path}")
    print(f"Detected parts: {len(detections)}")
    print(f"Pose-ready parts: {len(tracked_objects)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
