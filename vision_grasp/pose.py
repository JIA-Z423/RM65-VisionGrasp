"""FoundationPose registration and tracking for one selected CAD model."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .camera import Frame
from .detection import DetectorSegmenter, Segmentation


@dataclass(frozen=True)
class PoseEstimate:
    T_camera_object: np.ndarray
    T_camera_bbox: np.ndarray
    bbox_3d: np.ndarray
    bbox_pixels: np.ndarray
    detection: Segmentation | None


def project_points(points: np.ndarray, pose: np.ndarray, intrinsics: np.ndarray) -> np.ndarray | None:
    points_camera = points @ pose[:3, :3].T + pose[:3, 3]
    if not np.isfinite(points_camera).all() or (points_camera[:, 2] <= 1e-4).any():
        return None
    homogeneous_pixels = points_camera @ intrinsics.T
    return homogeneous_pixels[:, :2] / homogeneous_pixels[:, 2:]


def _clipped_bounds(pixels: np.ndarray, shape: tuple[int, int], padding: int = 0) -> np.ndarray:
    height, width = shape
    bounds = np.stack((np.floor(pixels.min(axis=0) - padding), np.ceil(pixels.max(axis=0) + padding)))
    return np.clip(bounds, 0, [width - 1, height - 1])


def _matches_detection(projected: np.ndarray, detection: np.ndarray) -> bool:
    # Same IoU and normalized center-distance limits as the previous registration gate.
    overlap = np.maximum(0, np.minimum(projected[1], detection[1]) - np.maximum(projected[0], detection[0]))
    intersection = overlap.prod()
    detection_size = detection[1] - detection[0]
    projected_size = projected[1] - projected[0]
    union = np.prod(projected_size) + np.prod(detection_size) - intersection
    if union <= 1e-6 or (detection_size <= 0).any():
        return False
    detection_diagonal = np.linalg.norm(np.maximum(detection_size, 1))
    projected_diagonal = np.linalg.norm(np.maximum(projected_size, 1))
    center_distance = np.linalg.norm(projected.mean(axis=0) - detection.mean(axis=0))
    mean_diagonal = (detection_diagonal + projected_diagonal) / 2
    return intersection / union >= 0.03 or center_distance / mean_diagonal <= 0.60


class PoseTracker:
    def __init__(
        self,
        mesh_path: str | Path,
        *,
        score_checkpoint: str | Path,
        score_config: str | Path,
        refine_checkpoint: str | Path,
        refine_config: str | Path,
        mesh_scale: float = 0.001,
        score_input_size: int = 96,
        refine_input_size: int = 96,
        score_crop_ratio: float = 1.00,
        refine_crop_ratio: float = 1.10,
        estimation_iterations: int = 1,
        tracking_iterations: int = 1,
        symmetries: list | np.ndarray | None = None,
    ) -> None:
        for path in (mesh_path, score_checkpoint, score_config, refine_checkpoint, refine_config):
            if not Path(path).is_file():
                raise FileNotFoundError(f"FoundationPose 模型或配置文件不存在: {path}")
        if not np.isfinite(mesh_scale) or mesh_scale <= 0:
            raise ValueError("CAD 文件的米制尺度必须为正数")
        if estimation_iterations < 1 or tracking_iterations < 1:
            raise ValueError("FoundationPose 注册和跟踪必须至少执行一次细化")
        if symmetries is not None:
            symmetries = np.asarray(symmetries, dtype=np.float32)
            if symmetries.ndim != 3 or symmetries.shape[1:] != (4, 4) or not len(symmetries):
                raise ValueError("symmetries 必须是非空的 4x4 变换矩阵列表")
            if not np.isfinite(symmetries).all():
                raise ValueError("symmetries 变换矩阵必须由有限数值构成")

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("FoundationPose 需要可用的 NVIDIA CUDA GPU")

        from Utils import dr, mycpp, trimesh, wp
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

        if mycpp is None or wp is None:
            raise RuntimeError("FoundationPose 需要编译 mycpp 扩展并安装可用的 Warp")

        mesh = trimesh.load(str(mesh_path), force="mesh")
        mesh.apply_scale(mesh_scale)
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        self._T_object_bbox = np.linalg.inv(to_origin)
        self._bbox_3d = np.stack((-extents / 2, extents / 2))
        self._corners = np.array(list(product(*self._bbox_3d.T)))

        scorer = ScorePredictor(checkpoint_path=str(score_checkpoint), config_path=str(score_config))
        refiner = PoseRefinePredictor(checkpoint_path=str(refine_checkpoint), config_path=str(refine_config))
        scorer.cfg["input_resize"] = [score_input_size, score_input_size]
        scorer.cfg["crop_ratio"] = score_crop_ratio
        refiner.cfg["input_resize"] = [refine_input_size, refine_input_size]
        refiner.cfg["crop_ratio"] = refine_crop_ratio
        self._estimator = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            symmetry_tfs=symmetries,
            scorer=scorer,
            refiner=refiner,
            glctx=dr.RasterizeCudaContext(),
        )
        self._estimation_iterations = estimation_iterations
        self._tracking_iterations = tracking_iterations

    def reset(self) -> None:
        self._estimator.pose_last = None

    def update(
        self, frame: Frame, intrinsics: np.ndarray, detector: DetectorSegmenter, class_id: int
    ) -> PoseEstimate | None:
        if self._estimator.pose_last is not None:
            return self.track(frame, intrinsics)
        if not frame.depth_m.any():
            return None
        detection = detector.find(frame, class_id)
        if detection is None:
            return None
        return self.register(frame, intrinsics, detection)

    def register(self, frame: Frame, intrinsics: np.ndarray, detection: Segmentation) -> PoseEstimate | None:
        if np.count_nonzero(detection.mask & (frame.depth_m >= 0.1)) < 4:
            return None
        pose = self._estimator.register(
            K=intrinsics,
            rgb=frame.color_rgb,
            depth=frame.depth_m,
            ob_mask=detection.mask,
            iteration=self._estimation_iterations,
        )
        # FoundationPose can return a translation-only fallback without initializing tracking.
        if self._estimator.pose_last is None:
            return None
        return self._make_estimate(frame, intrinsics, pose, detection)

    def track(self, frame: Frame, intrinsics: np.ndarray) -> PoseEstimate | None:
        if not frame.depth_m.any():
            self.reset()
            return None
        pose = self._estimator.track_one(
            rgb=frame.color_rgb, depth=frame.depth_m, K=intrinsics, iteration=self._tracking_iterations
        )
        return self._make_estimate(frame, intrinsics, pose, None)

    def _make_estimate(self, frame, intrinsics, pose, detection):
        bbox_pose = pose @ self._T_object_bbox
        pixels = project_points(self._corners, bbox_pose, intrinsics)
        if not np.isfinite(pose).all() or pixels is None or not np.isfinite(pixels).all():
            self.reset()
            return None

        bounds = _clipped_bounds(pixels, frame.depth_m.shape)
        if (bounds[1] - bounds[0] < 2).any():
            self.reset()
            return None
        if detection is not None:
            # The old runtime used four pixels of padding in the registration check.
            projected = _clipped_bounds(pixels, frame.depth_m.shape, padding=4)
            if not _matches_detection(projected, detection.bbox_xyxy.reshape(2, 2)):
                self.reset()
                return None
        return PoseEstimate(pose, bbox_pose, self._bbox_3d, pixels, detection)
