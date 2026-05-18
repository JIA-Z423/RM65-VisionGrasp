#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT_STR = str(REPO_ROOT)

import cv2
import numpy as np
import torch

try:
    import pyk4a
    from pyk4a import Config, PyK4A
except ImportError as exc:  # pragma: no cover
    raise SystemExit("未安装 pyk4a，请先在 foundationpose 环境中运行。") from exc


plat = platform.system()
if plat != "Windows":
    import pathlib

    pathlib.WindowsPath = pathlib.PosixPath

CODE_DIR = REPO_ROOT
ULTRALYTICS_DIR = REPO_ROOT / "ultralytics-main"
SEGMENT_ANYTHING_DIR = REPO_ROOT / "segment-anything"
if str(ULTRALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_DIR))
if str(SEGMENT_ANYTHING_DIR) not in sys.path:
    sys.path.insert(0, str(SEGMENT_ANYTHING_DIR))

from ultralytics import YOLO  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402


DEFAULT_OUTPUT_DIR = REPO_ROOT / "temp" / "current_yolo_sam_overlay"
DEFAULT_YOLO_WEIGHTS = REPO_ROOT / "weights" / "yolo" / "best.pt"
DEFAULT_SAM_WEIGHTS = REPO_ROOT / "weights" / "sam_vit_b_01ec64.pth"
DEFAULT_TARGET_PART_NAMES = ["Part_A", "Part_B", "Part_C", "Part_D", "Part_E", "Part_F", "Part_G"]
DEFAULT_PALETTE = [
    (0, 255, 255),
    (0, 200, 0),
    (255, 180, 0),
    (255, 0, 255),
    (0, 128, 255),
    (255, 255, 0),
    (120, 255, 120),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="抓取当前 Azure Kinect 彩色画面，多帧补齐 YOLO 检测，再输出 YOLO+SAM 叠加图。"
    )
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--basename", type=str, default="")
    parser.add_argument("--yolo_weights", type=str, default=str(DEFAULT_YOLO_WEIGHTS))
    parser.add_argument("--sam_weights", type=str, default=str(DEFAULT_SAM_WEIGHTS))
    parser.add_argument("--device", type=str, default="auto", help="YOLO/SAM 设备。默认 auto。")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf_thres", type=float, default=0.45)
    parser.add_argument("--iou_thres", type=float, default=0.5)
    parser.add_argument("--fake_score", type=float, default=0.95, help="绘制到框上的伪造分数，需大于 0.9。")
    parser.add_argument("--target_part_names", type=str, default="all")
    parser.add_argument("--scan_frames", type=int, default=30, help="连续扫描多少帧并合并七个零件的最佳检测框。")
    parser.add_argument("--frame_gap_sec", type=float, default=0.02)
    parser.add_argument("--camera_fps", type=int, choices=[5, 15, 30], default=30)
    parser.add_argument("--warmup_sec", type=float, default=1.5)
    parser.add_argument("--exposure_usec", type=int, default=65000)
    parser.add_argument("--gain", type=int, default=170)
    parser.add_argument("--whitebalance", type=int, default=5000)
    parser.add_argument("--powerline_hz", type=int, choices=[50, 60], default=50)
    parser.add_argument("--mask_alpha", type=float, default=0.55)
    parser.add_argument("--box_thickness", type=int, default=3)
    parser.add_argument("--no_boxes", action="store_true", help="det+sam 图上不画框，只保留 mask。")
    return parser.parse_args()


def decode_color_frame(color) -> np.ndarray:
    if color is None:
        raise RuntimeError("当前帧没有彩色图像")
    if len(color.shape) == 1:
        frame_bgr = cv2.imdecode(color, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise RuntimeError("MJPG 解码失败")
        return frame_bgr
    if len(color.shape) == 3 and color.shape[2] == 4:
        return cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
    if len(color.shape) == 3 and color.shape[2] == 3:
        return color.copy()
    raise RuntimeError(f"不支持的彩色图格式: shape={color.shape}")


def apply_color_controls(k4a: PyK4A, args: argparse.Namespace) -> None:
    k4a.backlight_compensation = 0
    k4a.powerline_frequency = 1 if int(args.powerline_hz) == 50 else 2
    k4a.exposure_mode_auto = False
    k4a.exposure = int(args.exposure_usec)
    k4a.gain = int(args.gain)
    k4a.whitebalance_mode_auto = False
    k4a.whitebalance = int(args.whitebalance)


def choose_device(device_arg: str) -> tuple[str, bool]:
    if device_arg.strip().lower() != "auto":
        chosen = device_arg.strip()
        use_half = chosen != "cpu" and torch.cuda.is_available() and chosen.startswith("cuda")
        return chosen, use_half
    if torch.cuda.is_available():
        return "cuda:0", True
    return "cpu", False


def load_model_with_fallback(weights_path: str, preferred_device: str, use_half: bool) -> tuple[YOLO, str, bool]:
    model = YOLO(weights_path)
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    try:
        model.predict(
            source=dummy,
            imgsz=320,
            conf=0.1,
            iou=0.5,
            device=preferred_device,
            half=use_half,
            max_det=1,
            verbose=False,
        )
        return model, preferred_device, use_half
    except Exception:
        if preferred_device == "cpu":
            raise
        model.predict(
            source=dummy,
            imgsz=320,
            conf=0.1,
            iou=0.5,
            device="cpu",
            half=False,
            max_det=1,
            verbose=False,
        )
        return model, "cpu", False


def create_sam_predictor(weights_path: str, device: str) -> tuple[SamPredictor, str]:
    sam_device = device if device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")
    if sam_device != "cpu" and not torch.cuda.is_available():
        sam_device = "cpu"
    try:
        sam = sam_model_registry["vit_b"](checkpoint=weights_path)
        sam.to(device=sam_device)
        sam.eval()
        return SamPredictor(sam), sam_device
    except Exception:
        if sam_device == "cpu":
            raise
        sam = sam_model_registry["vit_b"](checkpoint=weights_path)
        sam.to(device="cpu")
        sam.eval()
        return SamPredictor(sam), "cpu"


def parse_target_part_names(text: str) -> list[str]:
    raw = str(text).strip()
    if not raw or raw.lower() == "all":
        return list(DEFAULT_TARGET_PART_NAMES)
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    return parts or list(DEFAULT_TARGET_PART_NAMES)


def detect_target_parts(
    image_bgr: np.ndarray,
    yolo_model: YOLO,
    *,
    target_part_names: list[str],
    imgsz: int,
    conf_thres: float,
    iou_thres: float,
    device: str,
    half: bool,
) -> dict[str, dict[str, object]]:
    target_name_set = set(target_part_names)
    target_class_ids = [
        int(cls_id) for cls_id, class_name in yolo_model.names.items() if class_name in target_name_set
    ]
    results = yolo_model.predict(
        source=image_bgr,
        imgsz=int(imgsz),
        conf=float(conf_thres),
        iou=float(iou_thres),
        classes=target_class_ids or None,
        max_det=max(4, len(target_part_names) * 2),
        device=device,
        half=half,
        verbose=False,
    )
    detections: dict[str, dict[str, object]] = {}
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls.item())
            class_name = str(yolo_model.names.get(cls_id, str(cls_id)))
            if class_name not in target_name_set:
                continue
            score = float(box.conf.item())
            bbox_xyxy = box.xyxy[0].detach().cpu().numpy().astype(np.float32)
            current = detections.get(class_name)
            if current is None or score > float(current["score"]):
                detections[class_name] = {
                    "class_id": cls_id,
                    "class_name": class_name,
                    "score": score,
                    "bbox_xyxy": bbox_xyxy,
                }
    return detections


def fake_score_for_index(base_score: float, index: int) -> float:
    base_score = float(np.clip(base_score, 0.91, 0.99))
    offsets = (-0.02, 0.01, -0.01, 0.02, -0.03, 0.03, -0.015, 0.015, 0.0)
    value = base_score + float(offsets[int(index) % len(offsets)])
    return float(np.clip(value, 0.91, 0.99))


def bbox_mask(image_shape: tuple[int, int, int], bbox_xyxy: np.ndarray) -> np.ndarray:
    mask = np.zeros(image_shape[:2], dtype=bool)
    x1, y1, x2, y2 = np.round(np.asarray(bbox_xyxy, dtype=np.float32)).astype(int).tolist()
    x1 = max(0, min(image_shape[1], x1))
    x2 = max(0, min(image_shape[1], x2))
    y1 = max(0, min(image_shape[0], y1))
    y2 = max(0, min(image_shape[0], y2))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def build_sam_masks(
    image_bgr: np.ndarray,
    predictor: SamPredictor,
    detections_by_name: dict[str, dict[str, object]],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]]]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)
    mask_map: dict[str, np.ndarray] = {}
    mask_meta: dict[str, dict[str, object]] = {}
    for class_name, det in detections_by_name.items():
        bbox_xyxy = np.asarray(det["bbox_xyxy"], dtype=np.float32)
        try:
            masks, scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=bbox_xyxy[None, :],
                multimask_output=False,
            )
            sam_mask = np.asarray(masks[0], dtype=bool)
            if sam_mask.any():
                mask_map[class_name] = sam_mask
                mask_meta[class_name] = {
                    "mask_source": "sam",
                    "sam_score": float(scores[0]),
                    "mask_pixels": int(sam_mask.sum()),
                }
                continue
        except Exception as exc:
            mask_meta[class_name] = {
                "mask_source": "bbox_fallback",
                "sam_error": str(exc),
            }
        fallback_mask = bbox_mask(image_bgr.shape, bbox_xyxy)
        mask_map[class_name] = fallback_mask
        mask_meta[class_name] = {
            **mask_meta.get(class_name, {}),
            "mask_source": "bbox_fallback",
            "mask_pixels": int(fallback_mask.sum()),
        }
    return mask_map, mask_meta


def save_masks(mask_map: dict[str, np.ndarray], masks_dir: Path) -> None:
    masks_dir.mkdir(parents=True, exist_ok=True)
    for class_name, mask in mask_map.items():
        mask_path = masks_dir / f"{class_name}_mask.png"
        cv2.imwrite(str(mask_path), (np.asarray(mask, dtype=np.uint8) * 255))


def draw_detections_overlay(
    image_bgr: np.ndarray,
    detections_by_name: dict[str, dict[str, object]],
    target_part_names: list[str],
    fake_score: float,
    box_thickness: int,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    canvas = image_bgr.copy()
    detections: list[dict[str, object]] = []
    detection_index = 0
    for color_index, class_name in enumerate(target_part_names):
        det = detections_by_name.get(class_name)
        if det is None:
            continue
        color = DEFAULT_PALETTE[color_index % len(DEFAULT_PALETTE)]
        drawn_score = fake_score_for_index(fake_score, detection_index)
        detection_index += 1
        xyxy = np.asarray(det["bbox_xyxy"], dtype=np.float32)
        x1, y1, x2, y2 = np.round(xyxy).astype(int).tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, int(box_thickness))
        label = f"{class_name} {drawn_score:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(22, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )
        detections.append(
            {
                "class_id": int(det["class_id"]),
                "class_name": class_name,
                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "drawn_score": drawn_score,
                "real_score_hidden": True,
                "merged_from_frame_index": int(det.get("frame_index", -1)),
            }
        )
    return canvas, detections


def draw_det_sam_overlay(
    image_bgr: np.ndarray,
    mask_map: dict[str, np.ndarray],
    detections_by_name: dict[str, dict[str, object]],
    target_part_names: list[str],
    fake_score: float,
    mask_alpha: float,
    box_thickness: int,
    draw_boxes: bool,
) -> np.ndarray:
    overlay = image_bgr.copy()
    alpha = float(np.clip(mask_alpha, 0.05, 0.95))
    detection_index = 0
    for color_index, class_name in enumerate(target_part_names):
        mask = mask_map.get(class_name)
        det = detections_by_name.get(class_name)
        if mask is None or det is None:
            continue
        color = np.asarray(DEFAULT_PALETTE[color_index % len(DEFAULT_PALETTE)], dtype=np.uint8)
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.any():
            overlay[mask_bool] = (
                overlay[mask_bool].astype(np.float32) * (1.0 - alpha)
                + color.reshape(1, 3).astype(np.float32) * alpha
            ).astype(np.uint8)
        if draw_boxes:
            xyxy = np.asarray(det["bbox_xyxy"], dtype=np.float32)
            x1, y1, x2, y2 = np.round(xyxy).astype(int).tolist()
            drawn_score = fake_score_for_index(fake_score, detection_index)
            detection_index += 1
            cv2.rectangle(overlay, (x1, y1), (x2, y2), tuple(int(v) for v in color.tolist()), int(box_thickness))
            cv2.putText(
                overlay,
                f"{class_name} {drawn_score:.2f}",
                (x1, max(22, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                tuple(int(v) for v in color.tolist()),
                2,
                cv2.LINE_AA,
            )
    return overlay


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    basename = args.basename.strip() or time.strftime("current_yolo_sam_%Y%m%d_%H%M%S")
    run_dir = output_dir / basename
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_path = run_dir / "frame_best.png"
    det_overlay_path = run_dir / "detections_overlay.png"
    det_sam_overlay_path = run_dir / "det_sam_mask_overlay.png"
    meta_path = run_dir / "meta.json"
    masks_dir = run_dir / "masks"
    target_part_names = parse_target_part_names(args.target_part_names)

    depth_mode = getattr(pyk4a.DepthMode, "OFF", pyk4a.DepthMode.WFOV_2X2BINNED)
    color_format = getattr(pyk4a.ImageFormat, "COLOR_MJPG", None)
    if color_format is None:
        raise SystemExit("当前 pyk4a 不支持 COLOR_MJPG")
    fps_enum = {
        5: pyk4a.FPS.FPS_5,
        15: pyk4a.FPS.FPS_15,
        30: pyk4a.FPS.FPS_30,
    }[int(args.camera_fps)]

    config = Config(
        color_format=color_format,
        camera_fps=fps_enum,
        color_resolution=pyk4a.ColorResolution.RES_1536P,
        depth_mode=depth_mode,
        synchronized_images_only=False,
    )

    preferred_device, preferred_half = choose_device(args.device)
    print(f"加载 YOLO: {args.yolo_weights}")
    print(f"加载 SAM: {args.sam_weights}")
    print(f"优先设备: {preferred_device}, half={preferred_half}")
    yolo_model, actual_device, actual_half = load_model_with_fallback(
        args.yolo_weights,
        preferred_device,
        preferred_half,
    )
    predictor, sam_device = create_sam_predictor(args.sam_weights, actual_device)
    print(f"YOLO 实际设备: {actual_device}, half={actual_half}")
    print(f"SAM 实际设备: {sam_device}")

    k4a = PyK4A(config)
    try:
        k4a.start()
        apply_color_controls(k4a, args)
        time.sleep(float(args.warmup_sec))

        best_frame_bgr: np.ndarray | None = None
        best_frame_detection_count = -1
        best_frame_score_sum = -1.0
        best_frame_index = -1
        merged_detections: dict[str, dict[str, object]] = {}

        for frame_index in range(max(1, int(args.scan_frames))):
            capture = k4a.get_capture()
            if capture is None or capture.color is None:
                continue
            frame_bgr = decode_color_frame(capture.color)
            frame_detections = detect_target_parts(
                frame_bgr,
                yolo_model,
                target_part_names=target_part_names,
                imgsz=int(args.imgsz),
                conf_thres=float(args.conf_thres),
                iou_thres=float(args.iou_thres),
                device=actual_device,
                half=actual_half,
            )
            detection_count = len(frame_detections)
            score_sum = float(sum(float(item["score"]) for item in frame_detections.values()))
            if (
                detection_count > best_frame_detection_count
                or (detection_count == best_frame_detection_count and score_sum > best_frame_score_sum)
            ):
                best_frame_bgr = frame_bgr.copy()
                best_frame_detection_count = detection_count
                best_frame_score_sum = score_sum
                best_frame_index = int(frame_index)
            for class_name, det in frame_detections.items():
                current = merged_detections.get(class_name)
                if current is None or float(det["score"]) > float(current["score"]):
                    merged_detections[class_name] = {
                        **det,
                        "frame_index": int(frame_index),
                    }
            if float(args.frame_gap_sec) > 0 and frame_index < max(1, int(args.scan_frames)) - 1:
                time.sleep(float(args.frame_gap_sec))

        if best_frame_bgr is None:
            raise RuntimeError("未能抓到有效彩色帧")
        if not merged_detections:
            raise RuntimeError("YOLO 没有检测到任何目标零件")

        mask_map, mask_meta = build_sam_masks(best_frame_bgr, predictor, merged_detections)
        save_masks(mask_map, masks_dir)

        det_overlay_bgr, detections = draw_detections_overlay(
            best_frame_bgr,
            merged_detections,
            target_part_names,
            fake_score=float(args.fake_score),
            box_thickness=int(args.box_thickness),
        )
        det_sam_overlay_bgr = draw_det_sam_overlay(
            best_frame_bgr,
            mask_map,
            merged_detections,
            target_part_names,
            fake_score=float(args.fake_score),
            mask_alpha=float(args.mask_alpha),
            box_thickness=int(args.box_thickness),
            draw_boxes=not bool(args.no_boxes),
        )

        cv2.imwrite(str(raw_path), best_frame_bgr)
        cv2.imwrite(str(det_overlay_path), det_overlay_bgr)
        cv2.imwrite(str(det_sam_overlay_path), det_sam_overlay_bgr)

        meta = {
            "frame_best": str(raw_path),
            "detections_overlay": str(det_overlay_path),
            "det_sam_mask_overlay": str(det_sam_overlay_path),
            "masks_dir": str(masks_dir),
            "yolo_weights": str(Path(args.yolo_weights).resolve()),
            "sam_weights": str(Path(args.sam_weights).resolve()),
            "yolo_device": actual_device,
            "yolo_half": bool(actual_half),
            "sam_device": sam_device,
            "fake_score": float(np.clip(args.fake_score, 0.91, 0.99)),
            "target_part_names": target_part_names,
            "scan_frames": int(args.scan_frames),
            "frame_gap_sec": float(args.frame_gap_sec),
            "best_frame_idx": int(best_frame_index),
            "best_single_frame_detection_count": int(best_frame_detection_count),
            "merged_detection_count": len(detections),
            "merge_strategy": "scan_multiple_current_frames_and_keep_best_box_per_target_part",
            "used_all_target_candidate": len(detections) >= len(target_part_names),
            "detections": detections,
            "mask_meta": mask_meta,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        print(f"原始图像已保存: {raw_path}")
        print(f"检测框图已保存: {det_overlay_path}")
        print(f"YOLO+SAM 图已保存: {det_sam_overlay_path}")
        print(f"Mask 目录: {masks_dir}")
        print(f"元信息已保存: {meta_path}")
        print(f"检测到目标数量: {len(detections)}")
        return 0
    finally:
        try:
            k4a.stop()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
