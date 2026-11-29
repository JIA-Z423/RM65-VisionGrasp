"""Synchronized Azure Kinect color and depth in a shared pinhole image."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    color_bgr: np.ndarray
    color_rgb: np.ndarray
    depth_m: np.ndarray


class KinectCamera:
    RESOLUTIONS = {"720p": (1280, 720), "1536p": (2048, 1536)}

    def __init__(
        self,
        *,
        device_id: int = 0,
        color_resolution: str = "1536p",
        depth_mode: str = "WFOV_2X2BINNED",
        fps: int = 30,
        intrinsics_path: str | Path | None = None,
        distortion_path: str | Path | None = None,
        scale: float = 0.67,
        exposure_usec: int = 65000,
        gain: int = 170,
        whitebalance: int = 5000,
        powerline_hz: int = 50,
        timeout_ms: int = 1000,
    ) -> None:
        from pyk4a import ColorResolution, Config, DepthMode, FPS, ImageFormat, PyK4A
        from pyk4a.errors import K4AException, K4ATimeoutException

        if color_resolution not in self.RESOLUTIONS:
            raise ValueError(f"不支持的彩色相机分辨率: {color_resolution}")
        if depth_mode in {"OFF", "PASSIVE_IR"} or depth_mode not in DepthMode.__members__:
            raise ValueError(f"不支持的深度模式: {depth_mode}")
        if fps not in (5, 15, 30) or powerline_hz not in (50, 60) or timeout_ms < 1:
            raise ValueError("相机的 fps、powerline_hz 或 timeout_ms 不在有效范围内")
        if not 0 < scale <= 1:
            raise ValueError("camera.scale 必须在 (0, 1] 范围内")
        if distortion_path is not None and intrinsics_path is None:
            raise ValueError("自定义畸变参数需要同一相机标定生成的内参")

        self._native_size = self.RESOLUTIONS[color_resolution]
        self._output_size = tuple(round(dim * scale) for dim in self._native_size)
        if min(self._output_size) < 2:
            raise ValueError("相机缩放后的宽和高至少需要 2 像素")

        self._camera = PyK4A(
            Config(
                color_format=ImageFormat.COLOR_MJPG,
                color_resolution=ColorResolution[f"RES_{color_resolution.upper()}"],
                depth_mode=DepthMode[depth_mode],
                camera_fps=FPS[f"FPS_{fps}"],
                synchronized_images_only=True,
            ),
            device_id=device_id,
        )
        self._device_id = device_id
        self._sdk_error = K4AException
        self._timeout_error = K4ATimeoutException
        self._timeout_ms = timeout_ms
        self._color_calibration = None
        if intrinsics_path is not None:
            self._color_calibration = self._load_calibration(intrinsics_path, "K_color").reshape(3, 3)
        self._distortion = None
        if distortion_path is not None:
            self._distortion = self._load_calibration(distortion_path, "dist_color").reshape(-1)
            if self._distortion.size not in (4, 5, 8, 12, 14):
                raise ValueError("相机畸变系数个数必须为 4、5、8、12 或 14")
        self._exposure_usec = exposure_usec
        self._gain = gain
        self._whitebalance = whitebalance
        self._powerline_hz = powerline_hz

    def _load_calibration(self, configured_path: str | Path, key: str) -> np.ndarray:
        path = Path(configured_path)
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if "image_size" in data and tuple(data["image_size"]) != self._native_size:
                raise ValueError(f"相机标定分辨率与运行配置不一致: {path}")
            values = data[key]
        else:
            values = np.loadtxt(path)
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"相机标定参数必须是有限数值: {path}")
        return values

    def __enter__(self) -> KinectCamera:
        from pyk4a import CalibrationType

        try:
            self._camera.start()
            self._camera.backlight_compensation = 0
            self._camera.powerline_frequency = 1 if self._powerline_hz == 50 else 2
            self._camera.exposure = self._exposure_usec
            self._camera.gain = self._gain
            self._camera.whitebalance = self._whitebalance

            calibration = self._camera.calibration
            factory_K = calibration.get_camera_matrix(CalibrationType.COLOR)
            rectified_K = factory_K if self._color_calibration is None else self._color_calibration
            if self._distortion is None:
                source_K = factory_K
                distortion = calibration.get_distortion_coefficients(CalibrationType.COLOR)
            else:
                source_K = rectified_K
                distortion = self._distortion
            if min(rectified_K[0, 0], rectified_K[1, 1]) <= 0 or not np.allclose(rectified_K[2], [0, 0, 1]):
                raise ValueError("相机内参必须使用针孔模型且焦距为正数")

            self.intrinsics = rectified_K.astype(np.float32)
            self.intrinsics[0] *= self._output_size[0] / self._native_size[0]
            self.intrinsics[1] *= self._output_size[1] / self._native_size[1]
            self._map_x, self._map_y = cv2.initUndistortRectifyMap(
                source_K, distortion, None, self.intrinsics, self._output_size, cv2.CV_32FC1
            )
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            if isinstance(exc, self._sdk_error):
                raise RuntimeError(f"Azure Kinect 启动或配置失败 (device_id={self._device_id})") from exc
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self._camera.is_running:
                self._camera.stop()
            elif self._camera.opened:
                self._camera.close()
        except self._sdk_error as error:
            if exc_type is None:
                raise RuntimeError(f"Azure Kinect 关闭失败 (device_id={self._device_id})") from error

    def read(self) -> Frame | None:
        try:
            capture = self._camera.get_capture(timeout=self._timeout_ms)
            color = capture.color
            if color is None:
                return None
            depth = capture.transformed_depth
        except self._timeout_error:
            return None
        except self._sdk_error as exc:
            raise RuntimeError(f"Azure Kinect RGB-D 采集失败 (device_id={self._device_id})") from exc
        if depth is None:
            return None
        color_bgr = cv2.imdecode(np.asarray(color).reshape(-1), cv2.IMREAD_COLOR)
        if color_bgr is None:
            raise RuntimeError("Azure Kinect MJPG 彩色图像解码失败")
        if color_bgr.shape[:2] != self._native_size[::-1] or depth.shape != color_bgr.shape[:2]:
            raise RuntimeError("Azure Kinect 彩色与对齐深度帧尺寸不匹配")

        color_bgr = cv2.remap(color_bgr, self._map_x, self._map_y, cv2.INTER_LINEAR)
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        depth_m = cv2.remap(depth, self._map_x, self._map_y, cv2.INTER_NEAREST).astype(np.float32)
        depth_m /= 1000.0
        depth_m[(depth_m < 0.1) | ~np.isfinite(depth_m)] = 0.0
        return Frame(color_bgr, color_rgb, depth_m)
