"""Detect the selected YOLO class and use its best box to prompt SAM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import Frame


@dataclass(frozen=True)
class Segmentation:
    bbox_xyxy: np.ndarray
    mask: np.ndarray
    confidence: float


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
        from segment_anything import SamPredictor, sam_model_registry
        from ultralytics import YOLO

        for weights in (yolo_weights, sam_weights):
            if not Path(weights).is_file():
                raise FileNotFoundError(f"模型权重文件不存在: {weights}")
        if sam_model_type not in sam_model_registry:
            raise ValueError(f"未知的 SAM 模型类型: {sam_model_type}")
        self._yolo = YOLO(str(yolo_weights))
        sam = sam_model_registry[sam_model_type](checkpoint=str(sam_weights))
        self._sam = SamPredictor(sam.to(device=device).eval())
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
        if not np.isfinite(bbox).all() or (bbox[2:] <= bbox[:2]).any():
            return None
        self._sam.set_image(frame.color_rgb)
        masks, _, _ = self._sam.predict(box=bbox, multimask_output=False)
        mask = masks[0].astype(bool, copy=False)
        if not mask.any():
            return None
        return Segmentation(bbox, mask, float(boxes.conf[0].item()))
