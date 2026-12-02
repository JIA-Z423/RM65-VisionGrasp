"""Produce SAM masks from pixel boxes supplied by YOLO or a VLM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import Frame


@dataclass(frozen=True)
class Segmentation:
    bbox_xyxy: np.ndarray
    mask: np.ndarray
    confidence: float | None = None


class Segmenter:
    def __init__(
        self, sam_weights: str | Path, *, sam_model_type: str = "vit_b", device: str = "cuda:0"
    ) -> None:
        from segment_anything import SamPredictor, sam_model_registry

        if not Path(sam_weights).is_file():
            raise FileNotFoundError(f"模型权重文件不存在: {sam_weights}")
        if sam_model_type not in sam_model_registry:
            raise ValueError(f"未知的 SAM 模型类型: {sam_model_type}")
        sam = sam_model_registry[sam_model_type](checkpoint=str(sam_weights))
        self._sam = SamPredictor(sam.to(device=device).eval())

    def segment(self, frame: Frame, bbox_xyxy, *, restrict_to_bbox=False, confidence=None) -> Segmentation | None:
        bbox = np.asarray(bbox_xyxy, dtype=np.float32)
        if bbox.shape != (4,) or not np.isfinite(bbox).all() or (bbox[2:] <= bbox[:2]).any():
            return None
        self._sam.set_image(frame.color_rgb)
        masks, _, _ = self._sam.predict(box=bbox, multimask_output=False)
        mask = masks[0].astype(bool, copy=False)
        if restrict_to_bbox:
            height, width = mask.shape
            x0, y0 = np.maximum(np.floor(bbox[:2]), 0).astype(int)
            x1, y1 = np.minimum(np.ceil(bbox[2:]), [width - 1, height - 1]).astype(int)
            restricted = np.zeros_like(mask)
            if x0 <= x1 and y0 <= y1:
                restricted[y0:y1 + 1, x0:x1 + 1] = mask[y0:y1 + 1, x0:x1 + 1]
            mask = restricted
        if not mask.any():
            return None
        return Segmentation(bbox, mask, confidence)


class DetectorSegmenter:
    def __init__(
        self,
        yolo_weights: str | Path,
        sam_weights: str | Path,
        *,
        sam_model_type: str = "vit_b",
        device: str = "cuda:0",
        confidence: float = 0.45,
        iou: float = 0.5,
        image_size: int = 640,
    ) -> None:
        from ultralytics import YOLO

        for weights in (yolo_weights, sam_weights):
            if not Path(weights).is_file():
                raise FileNotFoundError(f"模型权重文件不存在: {weights}")
        self._yolo = YOLO(str(yolo_weights))
        self._segmenter = Segmenter(sam_weights, sam_model_type=sam_model_type, device=device)
        self._device = device
        self._confidence = confidence
        self._iou = iou
        self._image_size = image_size

    def find(self, frame: Frame, class_id: int) -> Segmentation | None:
        if class_id not in self._yolo.names:
            raise ValueError(f"YOLO 权重中没有类别 ID {class_id}，可用类别: {self._yolo.names}")
        results = self._yolo.predict(
            source=frame.color_bgr,
            classes=[class_id],
            conf=self._confidence,
            iou=self._iou,
            imgsz=self._image_size,
            device=self._device,
            max_det=1,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None
        bbox = boxes.xyxy[0].detach().cpu().numpy().astype(np.float32)
        return self._segmenter.segment(frame, bbox, confidence=float(boxes.conf[0].item()))
