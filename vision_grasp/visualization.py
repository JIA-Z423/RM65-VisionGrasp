"""Draw the detected region, tracked CAD box, and coordinate axes in one view."""

from __future__ import annotations

import cv2
import numpy as np

from .camera import Frame
from .pose import PoseEstimate, project_points


_BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _draw_line(image: np.ndarray, endpoints: np.ndarray, color: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    if not np.isfinite(endpoints).all() or (np.abs(endpoints) > 8 * max(height, width, 512)).any():
        return
    start, end = np.rint(endpoints).astype(int).tolist()
    visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
    if visible:
        cv2.line(image, start, end, color, 2, cv2.LINE_AA)


def draw_pose(
    frame: Frame,
    intrinsics: np.ndarray,
    estimate: PoseEstimate | None,
    class_name: str,
) -> np.ndarray:
    image = frame.color_bgr.copy()
    label = "SEARCHING"
    if estimate is not None:
        label = "TRACKING"
        if estimate.detection is not None:
            label = "REGISTERED"
            start, end = np.rint(estimate.detection.bbox_xyxy).astype(int).reshape(2, 2).tolist()
            cv2.rectangle(image, start, end, (255, 200, 30), 1)
            contours, _ = cv2.findContours(
                estimate.detection.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(image, contours, -1, (255, 200, 30), 1)
        for start, end in _BOX_EDGES:
            _draw_line(image, estimate.bbox_pixels[[start, end]], (0, 230, 255))
        axis_points = np.vstack((np.zeros(3), np.eye(3) * 0.08))
        axes = project_points(axis_points, estimate.T_camera_bbox, intrinsics)
        if axes is not None:
            for axis, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), start=1):
                _draw_line(image, axes[[0, axis]], color)

    cv2.putText(image, f"{class_name}  {label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return image
