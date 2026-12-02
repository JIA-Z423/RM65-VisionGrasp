"""Select a configured part and manage its registration and tracking."""

from __future__ import annotations

import logging
import math
import time

from .detection import DetectorSegmenter, Segmenter
from .pose import PoseTracker
from .vlm import VLMAPIError, VLMClient, VLMResponseError


class YOLOTracking:
    def __init__(self, config, target_name, target):
        self.target_name = target_name
        self._class_id = target.class_id
        self._detector = DetectorSegmenter(**config["detection"])
        self._tracker = PoseTracker(target.mesh_path, mesh_scale=target.mesh_scale,
                                    symmetries=target.symmetries, **config["pose"])

    def update(self, frame, intrinsics):
        return self._tracker.update(frame, intrinsics, self._detector, self._class_id)

    def reset(self):
        self._tracker.reset()


class VLMTracking:
    def __init__(self, config):
        if "vlm" not in config or "tool_parts" not in config:
            raise ValueError("VLM 模式需要在 YAML 中配置 vlm 和 tool_parts")
        self._parts = config["tool_parts"]
        self._detection_options = config["detection"]
        self._pose_options = config["pose"]
        self._retry_interval = float(config["vlm"].get("retry_interval_s", 5))
        if not math.isfinite(self._retry_interval) or self._retry_interval <= 0:
            raise ValueError("vlm.retry_interval_s 必须是有限正数")
        self._client = VLMClient(config["vlm"])
        self._segmenter = None
        self._tracker = None
        self._tracker_model_id = None
        self._task = None
        self._retry_at = 0.0
        self.target_name = None

    def reset(self):
        if self._tracker is not None:
            self._tracker.reset()
        self.target_name = None
        self._retry_at = 0.0

    def update(self, frame, intrinsics, task):
        if task != self._task:
            self.reset()
            self._task = task
        if self.target_name is not None:
            estimate = self._tracker.track(frame, intrinsics)
            if estimate is None:
                self.reset()
            return estimate
        if time.monotonic() < self._retry_at or not frame.depth_m.any():
            return None

        try:
            return self._register(frame, intrinsics, task)
        except VLMAPIError as exc:
            status = exc.status_code
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                raise
            logging.warning("%s，稍后重新定位", exc)
            return None
        except VLMResponseError as exc:
            logging.warning("%s，稍后重新定位", exc)
            return None
        finally:
            self._retry_at = time.monotonic() + self._retry_interval

    def _register(self, frame, intrinsics, task):
        result = self._client.analyze(frame.color_rgb, task, self._parts)
        if not result.found:
            return None

        part = self._parts[result.model_id]
        if not part.mesh_path.is_file():
            raise FileNotFoundError(f"局部 CAD {result.model_id!r} 不存在: {part.mesh_path}")
        if self._segmenter is None:
            options = self._detection_options
            self._segmenter = Segmenter(options["sam_weights"], sam_model_type=options.get("sam_model_type", "vit_b"),
                                        device=options.get("device", "cuda:0"))
        detection = self._segmenter.segment(frame, result.bbox_xyxy, restrict_to_bbox=True)
        if detection is None:
            return None

        if result.model_id != self._tracker_model_id:
            self._tracker = None
            self._tracker_model_id = None
            self._tracker = PoseTracker(part.mesh_path, mesh_scale=part.mesh_scale,
                                        symmetries=part.symmetries, **self._pose_options)
            self._tracker_model_id = result.model_id
        estimate = self._tracker.register(frame, intrinsics, detection)
        if estimate is not None:
            self.target_name = result.model_id
        return estimate
