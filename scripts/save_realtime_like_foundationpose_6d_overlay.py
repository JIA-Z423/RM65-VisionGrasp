#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time

import cv2
import numpy as np
import pyk4a
import torch
from pyk4a import CalibrationType, ColorResolution, Config, DepthMode, FPS, PyK4A

import mutil_track_low_latency as mt


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    valid = depth_m > 0
    if not valid.any():
        return np.zeros((depth_m.shape[0], depth_m.shape[1], 3), dtype=np.uint8)
    lo = float(np.percentile(depth_m[valid], 2))
    hi = float(np.percentile(depth_m[valid], 98))
    denom = max(hi - lo, 1e-6)
    vis = np.clip((depth_m - lo) / denom, 0.0, 1.0)
    vis_u8 = (vis * 255.0).astype(np.uint8)
    vis_bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_TURBO)
    vis_bgr[~valid] = 0
    return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)


def blend_aligned_rgbd(rgb: np.ndarray, depth_m: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    depth_vis = colorize_depth(depth_m).astype(np.float32)
    rgb_f32 = rgb.astype(np.float32)
    valid_mask = (depth_m > 0).astype(np.float32)[..., None]
    blended = rgb_f32 * (1.0 - float(alpha) * valid_mask) + depth_vis * (float(alpha) * valid_mask)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a short realtime-like FoundationPose tracking session and export the settled final frame."
    )
    parser.add_argument("--target_part_names", type=str, default="all")
    parser.add_argument("--target_part_name", type=str, default="Part_G")
    parser.add_argument("--camera_profile", type=str, default="1536p", choices=["1536p", "720p"])
    parser.add_argument("--cam_k_mode", type=str, default="auto", choices=["auto", "file", "device"])
    parser.add_argument("--runtime_scale", type=float, default=0.67)
    parser.add_argument("--depth_alignment", type=str, default="custom", choices=["custom", "sdk"])
    parser.add_argument("--capture_mode", type=str, default="direct", choices=["direct", "latest_thread"])
    parser.add_argument("--capture_drain_max", type=int, default=8)
    parser.add_argument("--refine_input_size", type=int, default=96)
    parser.add_argument("--score_input_size", type=int, default=96)
    parser.add_argument("--refine_crop_ratio", type=float, default=1.10)
    parser.add_argument("--score_crop_ratio", type=float, default=1.00)
    parser.add_argument("--yolo_imgsz", type=int, default=640)
    parser.add_argument("--est_refine_iter", type=int, default=1)
    parser.add_argument("--track_refine_iter", type=int, default=1)
    parser.add_argument("--depth_filter", type=str, default="none", choices=["none", "erode", "full"])
    parser.add_argument("--track_roi", type=str, default="pose", choices=["none", "pose"])
    parser.add_argument("--track_roi_scale", type=float, default=1.3)
    parser.add_argument("--track_roi_min_size", type=int, default=160)
    parser.add_argument("--track_roi_max_size", type=int, default=512)
    parser.add_argument("--track_roi_pad_px", type=float, default=8.0)
    parser.add_argument("--search_interval_sec", type=float, default=0.0)
    parser.add_argument("--draw_pose", type=str, default="box_axis", choices=["none", "box", "axis", "box_axis"])
    parser.add_argument("--init_mask_source", type=str, default="bbox", choices=["sam", "bbox"])
    parser.add_argument("--conf_thres", type=float, default=0.45)
    parser.add_argument("--iou_thres", type=float, default=0.5)
    parser.add_argument("--cam_K", type=str, default=mt.CAM_K_DEFAULT)
    parser.add_argument("--yolo_weights", type=str, default=mt.YOLO_WEIGHTS_DEFAULT)
    parser.add_argument("--sam_weights", type=str, default=mt.SAM_WEIGHTS_DEFAULT)
    parser.add_argument("--capture_warmup_sec", type=float, default=1.5)
    parser.add_argument("--settle_time_sec", type=float, default=1.0)
    parser.add_argument("--max_runtime_sec", type=float, default=12.0)
    parser.add_argument("--snapshot_at_sec", type=float, default=0.0)
    parser.add_argument("--snapshot_window_sec", type=float, default=0.0)
    parser.add_argument("--snapshot_interval_sec", type=float, default=0.5)
    parser.add_argument("--empty_cache_interval_sec", type=float, default=2.0)
    parser.add_argument("--mask_alpha", type=float, default=0.55)
    parser.add_argument("--exposure_usec", type=int, default=65000)
    parser.add_argument("--gain", type=int, default=170)
    parser.add_argument("--whitebalance", type=int, default=5000)
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(mt.CODE_DIR, "temp", "realtime_like_foundationpose_6d_overlay"),
    )
    return parser


def choose_camera_profile(camera_profile: str) -> tuple[ColorResolution, str, float, float]:
    if camera_profile == "720p":
        return ColorResolution.RES_720P, "720P", 1280.0, 720.0
    return ColorResolution.RES_1536P, "1536P", 2048.0, 1536.0


def copy_packet(packet: mt.FramePacket) -> mt.FramePacket:
    return mt.FramePacket(
        frame_id=int(packet.frame_id),
        timestamp_s=float(packet.timestamp_s),
        system_timestamp_ns=int(packet.system_timestamp_ns),
        color_decode_ms=float(packet.color_decode_ms),
        depth_align_ms=float(packet.depth_align_ms),
        bgr=packet.bgr.copy(),
        rgb=packet.rgb.copy(),
        depth_m=packet.depth_m.copy(),
    )


def clone_tracked_objects(tracked_objects: dict[str, dict]) -> dict[str, dict]:
    cloned: dict[str, dict] = {}
    for part_name, tracked in tracked_objects.items():
        cloned[part_name] = {}
        for key, value in tracked.items():
            if isinstance(value, np.ndarray):
                cloned[part_name][key] = value.copy()
            else:
                cloned[part_name][key] = copy.deepcopy(value)
    return cloned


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


def save_masks(mask_map: dict[str, np.ndarray], masks_dir: str) -> None:
    os.makedirs(masks_dir, exist_ok=True)
    for part_name, mask in mask_map.items():
        out_path = os.path.join(masks_dir, f"{part_name}_mask.png")
        cv2.imwrite(out_path, (np.asarray(mask, dtype=np.uint8) * 255))


def build_mask_map_for_snapshot(
    snapshot_packet: mt.FramePacket,
    tracked_snapshot: dict[str, dict],
    predictor: mt.SamPredictor | None,
    init_mask_source: str,
    yolo_model,
    target_part_names: list[str],
    conf_thres: float,
    iou_thres: float,
    yolo_imgsz: int,
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, dict]]:
    detections = mt.pick_target_bboxes(
        yolo_model=yolo_model,
        image_bgr=snapshot_packet.bgr,
        target_part_names=target_part_names,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        imgsz=yolo_imgsz,
    )
    if init_mask_source == "sam" and predictor is not None:
        predictor.set_image(snapshot_packet.rgb)

    mask_map: dict[str, np.ndarray] = {}
    mask_source_map: dict[str, str] = {}
    mask_detection_map: dict[str, dict] = {}
    for part_name in target_part_names:
        detection = detections.get(part_name)
        if detection is not None:
            bbox_xyxy = np.asarray(detection["bbox"], dtype=np.float32)
            mask_detection_map[part_name] = {
                "bbox_xyxy": bbox_xyxy.tolist(),
                "score": float(detection["score"]),
                "source": "yolo",
            }
        else:
            tracked = tracked_snapshot.get(part_name)
            if tracked is None or tracked.get("bbox_xyxy") is None:
                continue
            bbox_xyxy = np.asarray(tracked["bbox_xyxy"], dtype=np.float32)
            mask_detection_map[part_name] = {
                "bbox_xyxy": bbox_xyxy.tolist(),
                "score": float(tracked.get("score", 0.0)),
                "source": "tracked_bbox",
            }
        object_mask = mt.build_mask_from_bbox(snapshot_packet.rgb.shape, bbox_xyxy)
        mask_source = "bbox"
        if init_mask_source == "sam" and predictor is not None:
            try:
                masks, _, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=bbox_xyxy[None, :],
                    multimask_output=False,
                )
                sam_mask = np.asarray(masks[0], dtype=bool)
                if sam_mask.any():
                    object_mask = sam_mask
                    mask_source = "sam"
            except Exception:
                pass
        mask_map[part_name] = np.asarray(object_mask, dtype=bool)
        mask_source_map[part_name] = mask_source
    return mask_map, mask_source_map, mask_detection_map


def render_pose_overlay(
    image_bgr: np.ndarray,
    estimator_map: dict[str, dict],
    tracked_objects: dict[str, dict],
    cam_K_runtime: np.ndarray,
    target_part_names: list[str],
    draw_pose: str,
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
        if drawn_edges > 0 or draw_pose == "axis":
            display = mt.draw_pose_name(display, cam_K_runtime, tracked["center_pose"], part_name)
    return display


def initialize_missing_objects(
    tracked_objects: dict[str, dict],
    latest_detections: dict[str, dict],
    estimator_map: dict[str, dict],
    predictor: mt.SamPredictor | None,
    packet: mt.FramePacket,
    cam_K_runtime: np.ndarray,
    args: argparse.Namespace,
) -> None:
    if args.init_mask_source == "sam" and latest_detections and predictor is not None:
        predictor.set_image(packet.rgb)
    for part_name, detection in latest_detections.items():
        if part_name in tracked_objects:
            tracked_objects[part_name]["bbox_xyxy"] = detection["bbox"]
            tracked_objects[part_name]["score"] = detection["score"]
            continue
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
                object_mask = mt.build_mask_from_bbox(packet.rgb.shape, detection["bbox"])
            estimator_entry = estimator_map[part_name]
            with torch.inference_mode():
                pose = estimator_entry["estimator"].register(
                    K=cam_K_runtime,
                    rgb=packet.rgb,
                    depth=packet.depth_m,
                    ob_mask=object_mask,
                    iteration=args.est_refine_iter,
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
                estimator_entry["estimator"].diameter,
                packet.bgr.shape,
                scale=1.15,
                pad_px=4.0,
            )
            if not mt.is_pose_bbox_consistent(
                reference_bbox_xyxy=detection["bbox"],
                projected_bbox_xyxy=pose_bbox_xyxy,
                min_iou=mt.INIT_POSE_MIN_IOU,
                max_center_ratio=mt.INIT_POSE_MAX_CENTER_RATIO,
            ):
                estimator_entry["estimator"].pose_last = None
                continue
            tracked_bbox = pose_bbox_xyxy
            if tracked_bbox is None:
                tracked_bbox = coarse_bbox_xyxy
            if tracked_bbox is None:
                tracked_bbox = detection["bbox"]
            tracked_objects[part_name] = {
                "center_pose": center_pose,
                "bbox_xyxy": tracked_bbox,
                "pose_bbox_xyxy": pose_bbox_xyxy,
                "coarse_bbox_xyxy": coarse_bbox_xyxy,
                "score": detection["score"],
                "track_window_xyxy": None,
            }
        except Exception:
            estimator_map[part_name]["estimator"].pose_last = None


def track_objects_once(
    tracked_objects: dict[str, dict],
    estimator_map: dict[str, dict],
    packet: mt.FramePacket,
    cam_K_runtime: np.ndarray,
    args: argparse.Namespace,
) -> None:
    if not tracked_objects:
        return
    full_tracking_inputs = None
    failed_parts: list[str] = []
    for part_name in list(tracked_objects.keys()):
        estimator_entry = estimator_map[part_name]
        try:
            tracked = tracked_objects[part_name]
            rgb_input = packet.rgb
            depth_input = packet.depth_m
            cam_K_input = cam_K_runtime
            track_window_xyxy = None
            if args.track_roi == "pose":
                projected_bbox = mt.compute_projected_bbox_xyxy(
                    cam_K_runtime,
                    tracked["center_pose"],
                    estimator_entry["bbox_3d"],
                    packet.bgr.shape,
                    pad_px=8.0,
                )
                if projected_bbox is None:
                    projected_bbox = mt.compute_center_diameter_bbox_xyxy(
                        cam_K_runtime,
                        tracked["center_pose"],
                        estimator_entry["estimator"].diameter,
                        packet.bgr.shape,
                        scale=1.20,
                        pad_px=8.0,
                    )
                coarse_projected_bbox = mt.compute_center_diameter_bbox_xyxy(
                    cam_K_runtime,
                    tracked["center_pose"],
                    estimator_entry["estimator"].diameter,
                    packet.bgr.shape,
                    scale=1.20,
                    pad_px=8.0,
                )
                if projected_bbox is not None:
                    tracked["bbox_xyxy"] = projected_bbox
                tracked["coarse_bbox_xyxy"] = coarse_projected_bbox
                tracked["pose_bbox_xyxy"] = projected_bbox
                if projected_bbox is not None:
                    track_window_xyxy = mt.build_tracking_roi_xyxy(
                        packet.bgr.shape,
                        projected_bbox_xyxy=projected_bbox,
                        scale=args.track_roi_scale,
                        min_size=args.track_roi_min_size,
                        max_size=args.track_roi_max_size,
                        pad_px=args.track_roi_pad_px,
                    )
            if track_window_xyxy is not None:
                rgb_input, depth_input, cam_K_input = mt.crop_image_and_adjust_K(
                    rgb=packet.rgb,
                    depth_m=packet.depth_m,
                    cam_K=cam_K_runtime,
                    roi_xyxy=track_window_xyxy,
                )
                depth_tensor, xyz_map = mt.preprocess_depth_for_tracking(
                    depth_m=depth_input,
                    K_torch=torch.as_tensor(cam_K_input, dtype=torch.float, device="cuda")[None],
                    mode=args.depth_filter,
                )
                rgb_tensor = torch.as_tensor(rgb_input, device="cuda", dtype=torch.float)
                tracked["track_window_xyxy"] = track_window_xyxy
            else:
                if full_tracking_inputs is None:
                    depth_tensor, xyz_map = mt.preprocess_depth_for_tracking(
                        depth_m=packet.depth_m,
                        K_torch=torch.as_tensor(cam_K_runtime, dtype=torch.float, device="cuda")[None],
                        mode=args.depth_filter,
                    )
                    rgb_tensor = torch.as_tensor(packet.rgb, device="cuda", dtype=torch.float)
                    full_tracking_inputs = (rgb_tensor, depth_tensor, xyz_map)
                else:
                    rgb_tensor, depth_tensor, xyz_map = full_tracking_inputs
                cam_K_input = cam_K_runtime
                tracked["track_window_xyxy"] = None
            with torch.inference_mode():
                mesh_pose = mt.fast_track_mesh_pose(
                    estimator=estimator_entry["estimator"],
                    rgb=rgb_tensor,
                    depth_tensor=depth_tensor,
                    cam_K=cam_K_input,
                    xyz_map=xyz_map,
                    iteration=args.track_refine_iter,
                )
            center_pose = mesh_pose @ np.linalg.inv(estimator_entry["to_origin"])
            tracked["center_pose"] = center_pose
            projected_bbox = mt.compute_projected_bbox_xyxy(
                cam_K_runtime,
                center_pose,
                estimator_entry["bbox_3d"],
                packet.bgr.shape,
                pad_px=4.0,
            )
            coarse_projected_bbox = mt.compute_center_diameter_bbox_xyxy(
                cam_K_runtime,
                center_pose,
                estimator_entry["estimator"].diameter,
                packet.bgr.shape,
                scale=1.15,
                pad_px=4.0,
            )
            tracked["pose_bbox_xyxy"] = projected_bbox
            tracked["coarse_bbox_xyxy"] = coarse_projected_bbox
            if projected_bbox is not None:
                tracked["bbox_xyxy"] = projected_bbox
            elif coarse_projected_bbox is not None:
                tracked["bbox_xyxy"] = coarse_projected_bbox
        except Exception:
            estimator_entry["estimator"].pose_last = None
            failed_parts.append(part_name)
    for part_name in failed_parts:
        tracked_objects.pop(part_name, None)


def render_realtime_like_overlay(
    image_bgr: np.ndarray,
    tracked_objects: dict[str, dict],
    estimator_map: dict[str, dict],
    cam_K_runtime: np.ndarray,
    target_part_names: list[str],
    draw_pose: str,
) -> np.ndarray:
    display = image_bgr.copy()
    display = mt.draw_tracked_boxes(display, tracked_objects)
    display = render_pose_overlay(
        image_bgr=display,
        estimator_map=estimator_map,
        tracked_objects=tracked_objects,
        cam_K_runtime=cam_K_runtime,
        target_part_names=target_part_names,
        draw_pose=draw_pose,
    )
    return display


def choose_best_snapshot(
    current_best: dict | None,
    packet: mt.FramePacket,
    tracked_objects: dict[str, dict],
    target_count: int,
    all_tracked_since: float | None,
) -> dict | None:
    tracked_count = len(tracked_objects)
    if tracked_count <= 0:
        return current_best
    current_snapshot = {
        "packet": copy_packet(packet),
        "tracked_objects": clone_tracked_objects(tracked_objects),
        "tracked_count": tracked_count,
        "all_tracked_since": all_tracked_since,
        "frame_id": int(packet.frame_id),
        "timestamp_s": float(packet.timestamp_s),
    }
    if current_best is None:
        return current_snapshot
    best_count = int(current_best["tracked_count"])
    if tracked_count > best_count:
        return current_snapshot
    if tracked_count < best_count:
        return current_best
    current_all = tracked_count == target_count
    best_all = best_count == target_count
    if current_all and not best_all:
        return current_snapshot
    if current_all == best_all:
        return current_snapshot
    return current_best


def main() -> int:
    args = build_parser().parse_args()
    if not (0.0 < float(args.runtime_scale) <= 1.0):
        raise ValueError("--runtime_scale must be in (0, 1]")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(os.path.abspath(args.output_dir), timestamp)
    os.makedirs(output_dir, exist_ok=True)
    masks_dir = os.path.join(output_dir, "masks")

    target_part_names = mt.parse_target_part_names(args.target_part_names, args.target_part_name)
    color_resolution, camera_profile_name, base_width, base_height = choose_camera_profile(args.camera_profile)
    use_sdk_depth_alignment = args.depth_alignment == "sdk"

    mt.set_logging_format(level=30)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setUseOptimized(True)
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
    frame_grabber = None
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

        if args.capture_mode == "latest_thread":
            frame_grabber = mt.LatestK4AFrameGrabber(
                k4a,
                runtime_scale=args.runtime_scale,
                depth_aligner=depth_aligner,
                use_sdk_depth_alignment=use_sdk_depth_alignment,
            )
            frame_grabber.start()

        latest_detections: dict[str, dict] = {}
        tracked_objects: dict[str, dict] = {}
        capture_frame_id = 0
        last_processed_frame_id = -1
        last_search_time = 0.0
        all_tracked_since: float | None = None
        best_snapshot: dict | None = None
        loop_start = time.time()
        last_snapshot_capture_time = 0.0
        last_empty_cache_time = 0.0

        while True:
            now = time.time()
            elapsed_sec = now - loop_start
            if elapsed_sec >= float(args.max_runtime_sec):
                break

            if args.capture_mode == "latest_thread":
                packet = frame_grabber.get_latest()
                if packet is None or packet.frame_id == last_processed_frame_id:
                    time.sleep(0.001)
                    continue
                last_processed_frame_id = packet.frame_id
            else:
                packet = mt.capture_packet_once(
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

            should_search = len(tracked_objects) < len(target_part_names)
            if args.search_interval_sec > 0 and (now - last_search_time >= args.search_interval_sec):
                should_search = True
            if should_search:
                latest_detections = mt.pick_target_bboxes(
                    yolo_model=yolo_model,
                    image_bgr=packet.bgr,
                    target_part_names=target_part_names,
                    conf_thres=args.conf_thres,
                    iou_thres=args.iou_thres,
                    imgsz=args.yolo_imgsz,
                )
                initialize_missing_objects(
                    tracked_objects=tracked_objects,
                    latest_detections=latest_detections,
                    estimator_map=estimator_map,
                    predictor=predictor,
                    packet=packet,
                    cam_K_runtime=cam_K_runtime,
                    args=args,
                )
                last_search_time = now

            track_objects_once(
                tracked_objects=tracked_objects,
                estimator_map=estimator_map,
                packet=packet,
                cam_K_runtime=cam_K_runtime,
                args=args,
            )

            tracked_count = len(tracked_objects)
            if tracked_count == len(target_part_names):
                if all_tracked_since is None:
                    all_tracked_since = now
            else:
                all_tracked_since = None

            best_snapshot = choose_best_snapshot(
                current_best=best_snapshot,
                packet=packet,
                tracked_objects=tracked_objects,
                target_count=len(target_part_names),
                all_tracked_since=all_tracked_since,
            )

            snapshot_window_enabled = float(args.snapshot_at_sec) > 0 and float(args.snapshot_window_sec) > 0
            if snapshot_window_enabled:
                window_half = float(args.snapshot_window_sec) * 0.5
                window_start = float(args.snapshot_at_sec) - window_half
                window_end = float(args.snapshot_at_sec) + window_half
                if (
                    elapsed_sec >= window_start
                    and elapsed_sec <= window_end
                    and (now - last_snapshot_capture_time) >= float(args.snapshot_interval_sec)
                ):
                    best_snapshot = choose_best_snapshot(
                        current_best=best_snapshot,
                        packet=packet,
                        tracked_objects=tracked_objects,
                        target_count=len(target_part_names),
                        all_tracked_since=all_tracked_since,
                    )
                    last_snapshot_capture_time = now
                if elapsed_sec > window_end and best_snapshot is not None:
                    break
            elif all_tracked_since is not None and now - all_tracked_since >= float(args.settle_time_sec):
                break

            if float(args.empty_cache_interval_sec) > 0 and (now - last_empty_cache_time) >= float(args.empty_cache_interval_sec):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                last_empty_cache_time = now

        if best_snapshot is None:
            raise RuntimeError("未能得到任何可用的跟踪结果")

        snapshot_packet: mt.FramePacket = best_snapshot["packet"]
        tracked_snapshot: dict[str, dict] = best_snapshot["tracked_objects"]
        tracked_count = int(best_snapshot["tracked_count"])

        mask_map, mask_source_map, mask_detection_map = build_mask_map_for_snapshot(
            snapshot_packet=snapshot_packet,
            tracked_snapshot=tracked_snapshot,
            predictor=predictor,
            init_mask_source=args.init_mask_source,
            yolo_model=yolo_model,
            target_part_names=target_part_names,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            yolo_imgsz=args.yolo_imgsz,
        )
        save_masks(mask_map, masks_dir)

        frame_path = os.path.join(output_dir, "frame_final.png")
        raw_color_path = os.path.join(output_dir, "raw_color.png")
        raw_depth_u16_path = os.path.join(output_dir, "raw_depth_u16.png")
        raw_depth_vis_path = os.path.join(output_dir, "raw_depth_vis.png")
        aligned_rgbd_path = os.path.join(output_dir, "aligned_rgbd_overlay.png")
        tracked_boxes_path = os.path.join(output_dir, "tracked_boxes_overlay.png")
        mask_overlay_path = os.path.join(output_dir, "mask_overlay.png")
        pose_overlay_path = os.path.join(output_dir, "pose_overlay.png")
        pose_overlay_box_only_path = os.path.join(output_dir, "pose_overlay_box_only.png")
        realtime_like_overlay_path = os.path.join(output_dir, "realtime_like_overlay.png")
        realtime_like_overlay_box_only_path = os.path.join(output_dir, "realtime_like_overlay_box_only.png")
        mask_pose_overlay_path = os.path.join(output_dir, "mask_pose_overlay.png")
        mask_pose_overlay_box_only_path = os.path.join(output_dir, "mask_pose_overlay_box_only.png")
        meta_path = os.path.join(output_dir, "meta.json")

        frame_image = snapshot_packet.bgr.copy()
        depth_m = np.asarray(snapshot_packet.depth_m, dtype=np.float32)
        raw_depth_u16 = np.round(depth_m * 1000.0).astype(np.uint16)
        raw_depth_vis = cv2.cvtColor(colorize_depth(depth_m), cv2.COLOR_RGB2BGR)
        aligned_rgbd = cv2.cvtColor(blend_aligned_rgbd(snapshot_packet.rgb, depth_m), cv2.COLOR_RGB2BGR)
        tracked_boxes_overlay = mt.draw_tracked_boxes(frame_image.copy(), tracked_snapshot)
        mask_overlay = draw_mask_overlay(frame_image, mask_map, args.mask_alpha)
        pose_overlay = render_pose_overlay(
            image_bgr=frame_image,
            estimator_map=estimator_map,
            tracked_objects=tracked_snapshot,
            cam_K_runtime=cam_K_runtime,
            target_part_names=target_part_names,
            draw_pose=args.draw_pose,
        )
        pose_overlay_box_only = render_pose_overlay(
            image_bgr=frame_image,
            estimator_map=estimator_map,
            tracked_objects=tracked_snapshot,
            cam_K_runtime=cam_K_runtime,
            target_part_names=target_part_names,
            draw_pose="box",
        )
        realtime_like_overlay = render_realtime_like_overlay(
            image_bgr=frame_image,
            tracked_objects=tracked_snapshot,
            estimator_map=estimator_map,
            cam_K_runtime=cam_K_runtime,
            target_part_names=target_part_names,
            draw_pose=args.draw_pose,
        )
        realtime_like_overlay_box_only = render_realtime_like_overlay(
            image_bgr=frame_image,
            tracked_objects=tracked_snapshot,
            estimator_map=estimator_map,
            cam_K_runtime=cam_K_runtime,
            target_part_names=target_part_names,
            draw_pose="box",
        )
        mask_pose_overlay = render_pose_overlay(
            image_bgr=mask_overlay,
            estimator_map=estimator_map,
            tracked_objects=tracked_snapshot,
            cam_K_runtime=cam_K_runtime,
            target_part_names=target_part_names,
            draw_pose=args.draw_pose,
        )
        mask_pose_overlay_box_only = render_pose_overlay(
            image_bgr=mask_overlay,
            estimator_map=estimator_map,
            tracked_objects=tracked_snapshot,
            cam_K_runtime=cam_K_runtime,
            target_part_names=target_part_names,
            draw_pose="box",
        )

        cv2.imwrite(raw_color_path, frame_image)
        cv2.imwrite(raw_depth_u16_path, raw_depth_u16)
        cv2.imwrite(raw_depth_vis_path, raw_depth_vis)
        cv2.imwrite(aligned_rgbd_path, aligned_rgbd)
        cv2.imwrite(frame_path, frame_image)
        cv2.imwrite(tracked_boxes_path, tracked_boxes_overlay)
        cv2.imwrite(mask_overlay_path, mask_overlay)
        cv2.imwrite(pose_overlay_path, pose_overlay)
        cv2.imwrite(pose_overlay_box_only_path, pose_overlay_box_only)
        cv2.imwrite(realtime_like_overlay_path, realtime_like_overlay)
        cv2.imwrite(realtime_like_overlay_box_only_path, realtime_like_overlay_box_only)
        cv2.imwrite(mask_pose_overlay_path, mask_pose_overlay)
        cv2.imwrite(mask_pose_overlay_box_only_path, mask_pose_overlay_box_only)

        meta = {
            "timestamp": timestamp,
            "raw_color": raw_color_path,
            "raw_depth_u16": raw_depth_u16_path,
            "raw_depth_vis": raw_depth_vis_path,
            "aligned_rgbd_overlay": aligned_rgbd_path,
            "frame_final": frame_path,
            "tracked_boxes_overlay": tracked_boxes_path,
            "mask_overlay": mask_overlay_path,
            "pose_overlay": pose_overlay_path,
            "pose_overlay_box_only": pose_overlay_box_only_path,
            "realtime_like_overlay": realtime_like_overlay_path,
            "realtime_like_overlay_box_only": realtime_like_overlay_box_only_path,
            "mask_pose_overlay": mask_pose_overlay_path,
            "mask_pose_overlay_box_only": mask_pose_overlay_box_only_path,
            "masks_dir": masks_dir,
            "target_part_names": target_part_names,
            "tracked_parts": sorted(tracked_snapshot.keys()),
            "tracked_count": tracked_count,
            "camera_profile": args.camera_profile,
            "cam_k_source": cam_k_source,
            "runtime_scale": float(args.runtime_scale),
            "draw_pose": args.draw_pose,
            "init_mask_source": args.init_mask_source,
            "settle_time_sec": float(args.settle_time_sec),
            "max_runtime_sec": float(args.max_runtime_sec),
            "snapshot_at_sec": float(args.snapshot_at_sec),
            "snapshot_window_sec": float(args.snapshot_window_sec),
            "snapshot_interval_sec": float(args.snapshot_interval_sec),
            "snapshot_frame_id": int(best_snapshot["frame_id"]),
            "snapshot_timestamp_s": float(best_snapshot["timestamp_s"]),
            "mask_detection_map": mask_detection_map,
            "mask_source_map": mask_source_map,
            "cam_K_runtime": np.asarray(cam_K_runtime, dtype=np.float32).tolist(),
            "poses": {
                part_name: {
                    "center_pose": np.asarray(tracked["center_pose"], dtype=np.float32).tolist(),
                    "bbox_xyxy": None if tracked.get("bbox_xyxy") is None else np.asarray(tracked["bbox_xyxy"], dtype=np.float32).tolist(),
                    "pose_bbox_xyxy": None if tracked.get("pose_bbox_xyxy") is None else np.asarray(tracked["pose_bbox_xyxy"], dtype=np.float32).tolist(),
                    "coarse_bbox_xyxy": None if tracked.get("coarse_bbox_xyxy") is None else np.asarray(tracked["coarse_bbox_xyxy"], dtype=np.float32).tolist(),
                    "score": float(tracked.get("score", 0.0)),
                }
                for part_name, tracked in tracked_snapshot.items()
            },
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"Output dir: {output_dir}")
        print(f"Frame: {frame_path}")
        print(f"Realtime-like overlay: {realtime_like_overlay_path}")
        print(f"Realtime-like box-only: {realtime_like_overlay_box_only_path}")
        print(f"Mask+pose overlay: {mask_pose_overlay_path}")
        print(f"Mask+pose box-only: {mask_pose_overlay_box_only_path}")
        print(f"Meta: {meta_path}")
        print(f"Tracked parts: {tracked_count}/{len(target_part_names)}")
        return 0
    finally:
        if frame_grabber is not None:
            try:
                frame_grabber.stop()
            except Exception:
                pass
        try:
            k4a.stop()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
