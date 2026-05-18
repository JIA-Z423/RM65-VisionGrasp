from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from dataclasses import dataclass
from itertools import product
from typing import Optional

import cv2
import numpy as np
import torch
import pyk4a
from pyk4a import CalibrationType, ColorResolution, Config, DepthMode, FPS, PyK4A
from pyk4a.errors import K4ATimeoutException

plat = platform.system()
if plat != 'Windows':
    import pathlib
    pathlib.WindowsPath = pathlib.PosixPath

CODE_DIR = os.path.dirname(os.path.realpath(__file__))
HAND_EYE_DIR = os.path.join(CODE_DIR, 'handeye_calibration')
ULTRALYTICS_DIR = os.path.join(CODE_DIR, 'ultralytics-main')
TORCH_EXTENSIONS_DIR_DEFAULT = os.path.join(CODE_DIR, 'temp', 'torch_extensions_runtime')
DEFAULT_GCC_PATH = '/usr/bin/gcc-11'
DEFAULT_GXX_PATH = '/usr/bin/g++-11'


def configure_local_cuda_toolchain() -> tuple[str, str]:
    cc = os.environ.get('CC', '').strip()
    cxx = os.environ.get('CXX', '').strip()
    if not cc and os.path.isfile(DEFAULT_GCC_PATH):
        cc = DEFAULT_GCC_PATH
        os.environ['CC'] = cc
    if not cxx and os.path.isfile(DEFAULT_GXX_PATH):
        cxx = DEFAULT_GXX_PATH
        os.environ['CXX'] = cxx
    if cxx and not os.environ.get('CUDAHOSTCXX', '').strip():
        os.environ['CUDAHOSTCXX'] = cxx
    return os.environ.get('CC', '').strip(), os.environ.get('CXX', '').strip()


def configure_local_torch_extensions_dir() -> str:
    configured = os.environ.get('TORCH_EXTENSIONS_DIR', '').strip()
    home_cache_dir = os.path.abspath(os.path.expanduser('~/.cache/torch_extensions'))
    if configured:
        resolved = os.path.abspath(configured)
        if not resolved.startswith(home_cache_dir):
            return resolved
    target_dir = os.path.abspath(TORCH_EXTENSIONS_DIR_DEFAULT)
    os.makedirs(target_dir, exist_ok=True)
    plugin_dir = os.path.join(target_dir, 'nvdiffrast_plugin')
    build_ninja_path = os.path.join(plugin_dir, 'build.ninja')
    plugin_so_path = os.path.join(plugin_dir, 'nvdiffrast_plugin.so')
    expected_cc = os.environ.get('CC', '').strip()
    expected_cxx = os.environ.get('CXX', '').strip()
    if os.path.isfile(build_ninja_path) and not os.path.isfile(plugin_so_path):
        with open(build_ninja_path, 'r', encoding='utf-8', errors='ignore') as f:
            build_ninja_text = f.read()
        cxx_ok = (not expected_cxx) or (expected_cxx in build_ninja_text)
        cc_ok = (not expected_cc) or (expected_cc in build_ninja_text)
        if not (cxx_ok and cc_ok):
            stale_dir = f'{plugin_dir}.stale.{time.strftime("%Y%m%d_%H%M%S")}'
            os.replace(plugin_dir, stale_dir)
            os.makedirs(plugin_dir, exist_ok=True)
    lock_path = os.path.join(plugin_dir, 'lock')
    if os.path.isfile(lock_path):
        lock_age_sec = max(time.time() - os.path.getmtime(lock_path), 0.0)
        if lock_age_sec >= 30.0:
            stale_name = f'lock.stale.{time.strftime("%Y%m%d_%H%M%S")}'
            os.replace(lock_path, os.path.join(os.path.dirname(lock_path), stale_name))
    os.environ['TORCH_EXTENSIONS_DIR'] = target_dir
    return target_dir


LOCAL_CC, LOCAL_CXX = configure_local_cuda_toolchain()
LOCAL_TORCH_EXTENSIONS_DIR = configure_local_torch_extensions_dir()
if HAND_EYE_DIR not in sys.path:
    sys.path.insert(0, HAND_EYE_DIR)
if ULTRALYTICS_DIR not in sys.path:
    sys.path.insert(0, ULTRALYTICS_DIR)

from Utils import (  # noqa: E402
    bilateral_filter_depth,
    depth2xyzmap_batch,
    draw_xyz_axis,
    dr,
    erode_depth,
    nvdiffrast_render,
    set_logging_format,
    trimesh,
)
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: E402
from handeye_runtime import build_pose_payload, load_base_camera_transform  # noqa: E402
from SAM import create_sam_model  # noqa: E402
from segment_anything import SamPredictor  # noqa: E402
from ultralytics import YOLO  # noqa: E402


PART_SPECS = [
    {"name": "combustion_and_hpt_casing", "id": 0, "file": "combustion_and_hpt_casing.obj"},
    {"name": "combustion_lining", "id": 1, "file": "combustion_lining.obj"},
    {"name": "lpt_casing", "id": 2, "file": "lpt_casing.obj"},
    {"name": "hp_core_casing", "id": 3, "file": "hp_core_casing.obj"},
]
PART_NAME_TO_ID = {item["name"]: item["id"] for item in PART_SPECS}
PART_ID_TO_NAME = {item["id"]: item["name"] for item in PART_SPECS}
PART_ID_TO_FILE = {
    item["id"]: os.path.join(CODE_DIR, 'model', item["file"]) for item in PART_SPECS
}
MODEL_SCALE_TO_METERS = 1e-3
YOLO_WEIGHTS_DEFAULT = os.path.join(CODE_DIR, 'weights', 'yolo', 'best_obj_zj.pt')
SAM_WEIGHTS_DEFAULT = os.path.join(CODE_DIR, 'weights', 'sam_vit_b_01ec64.pth')
CAM_K_DEFAULT = os.path.join(CODE_DIR, 'parameter', 'cam_K.txt')
HANDEYE_RESULT_DEFAULT = os.path.join(CODE_DIR, 'handeye_calibration', 'temp', 'handeye_result.json')
YOLO_DEVICE_DEFAULT = 'cuda:0' if torch.cuda.is_available() else 'cpu'
YOLO_HALF_DEFAULT = bool(torch.cuda.is_available())


PART_SYMMETRY_CONFIG = {}


INIT_POSE_MIN_IOU = 0.03
INIT_POSE_MAX_CENTER_RATIO = 0.60
DRAW_POSE_DEBUG = os.environ.get('FOUNDATIONPOSE_DRAW_DEBUG', '').strip().lower() not in {'', '0', 'false', 'no'}
DRAW_POSE_DEBUG_INTERVAL_SEC = 0.5
DRAW_POSE_MAX_COORD_FACTOR = 8.0
DRAW_POSE_MIN_COORD_LIMIT_PX = 4096.0


@dataclass
class FramePacket:
    frame_id: int
    timestamp_s: float
    system_timestamp_ns: int
    color_decode_ms: float
    depth_align_ms: float
    bgr: np.ndarray
    rgb: np.ndarray
    depth_m: np.ndarray


class FastDepthAligner:
    def __init__(self, k4a: PyK4A, color_K: np.ndarray, color_width: int, color_height: int):
        calibration = k4a.calibration
        depth_K = calibration.get_camera_matrix(CalibrationType.DEPTH).astype(np.float32)
        depth_to_color_R, depth_to_color_t = calibration.get_extrinsic_parameters(
            CalibrationType.DEPTH,
            CalibrationType.COLOR,
        )
        self.color_K = np.asarray(color_K, dtype=np.float32).copy()
        self.color_width = int(color_width)
        self.color_height = int(color_height)
        self.depth_K = depth_K
        self.depth_to_color_R = np.asarray(depth_to_color_R, dtype=np.float32)
        self.depth_to_color_t = np.asarray(depth_to_color_t, dtype=np.float32).reshape(3)
        self._depth_shape: Optional[tuple[int, int]] = None
        self._depth_x_dir: Optional[np.ndarray] = None
        self._depth_y_dir: Optional[np.ndarray] = None

    def _ensure_depth_dirs(self, depth_shape: tuple[int, int]) -> None:
        if self._depth_shape == tuple(depth_shape):
            return
        depth_h, depth_w = depth_shape
        us = np.arange(depth_w, dtype=np.float32)
        vs = np.arange(depth_h, dtype=np.float32)
        u_grid, v_grid = np.meshgrid(us, vs)
        self._depth_x_dir = (u_grid - float(self.depth_K[0, 2])) / float(self.depth_K[0, 0])
        self._depth_y_dir = (v_grid - float(self.depth_K[1, 2])) / float(self.depth_K[1, 1])
        self._depth_shape = tuple(depth_shape)

    def align_depth_to_color(self, depth_raw_mm: np.ndarray) -> np.ndarray:
        if depth_raw_mm is None:
            raise RuntimeError('当前帧没有深度图像')
        depth_mm = np.asarray(depth_raw_mm)
        if depth_mm.ndim != 2:
            raise RuntimeError(f'不支持的深度图格式: shape={depth_mm.shape}')
        self._ensure_depth_dirs(depth_mm.shape)
        depth_m = depth_mm.astype(np.float32) * 1e-3
        valid = np.isfinite(depth_m) & (depth_m >= 0.1)
        if not valid.any():
            return np.zeros((self.color_height, self.color_width), dtype=np.float32)

        z_depth = depth_m[valid]
        x_depth = self._depth_x_dir[valid] * z_depth
        y_depth = self._depth_y_dir[valid] * z_depth

        rot = self.depth_to_color_R
        trans = self.depth_to_color_t
        x_color = rot[0, 0] * x_depth + rot[0, 1] * y_depth + rot[0, 2] * z_depth + trans[0]
        y_color = rot[1, 0] * x_depth + rot[1, 1] * y_depth + rot[1, 2] * z_depth + trans[1]
        z_color = rot[2, 0] * x_depth + rot[2, 1] * y_depth + rot[2, 2] * z_depth + trans[2]
        valid = np.isfinite(z_color) & (z_color >= 0.1)
        if not valid.any():
            return np.zeros((self.color_height, self.color_width), dtype=np.float32)

        x_color = x_color[valid]
        y_color = y_color[valid]
        z_color = z_color[valid]

        fx = float(self.color_K[0, 0])
        fy = float(self.color_K[1, 1])
        cx = float(self.color_K[0, 2])
        cy = float(self.color_K[1, 2])
        u = fx * (x_color / z_color) + cx
        v = fy * (y_color / z_color) + cy

        flat = np.full(self.color_height * self.color_width, np.inf, dtype=np.float32)
        u_floor = np.floor(u).astype(np.int32)
        v_floor = np.floor(v).astype(np.int32)
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            u_int = u_floor + du
            v_int = v_floor + dv
            valid = (
                (u_int >= 0) & (u_int < self.color_width) &
                (v_int >= 0) & (v_int < self.color_height)
            )
            if not valid.any():
                continue
            flat_idx = v_int[valid] * self.color_width + u_int[valid]
            np.minimum.at(flat, flat_idx, z_color[valid])

        aligned = flat.reshape(self.color_height, self.color_width)
        aligned[~np.isfinite(aligned)] = 0.0
        aligned[(aligned < 0.1) | (~np.isfinite(aligned))] = 0.0
        return aligned


class LatestK4AFrameGrabber:
    def __init__(self, k4a: PyK4A, runtime_scale: float = 1.0, depth_aligner: Optional[FastDepthAligner] = None,
                 use_sdk_depth_alignment: bool = False):
        self.k4a = k4a
        self.runtime_scale = float(runtime_scale)
        self.depth_aligner = depth_aligner
        self.use_sdk_depth_alignment = bool(use_sdk_depth_alignment)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: Optional[FramePacket] = None
        self._frame_id = 0
        self.last_error: Optional[BaseException] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name='k4a-latest-grabber', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_latest(self) -> Optional[FramePacket]:
        with self._lock:
            return self._latest

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                capture = self.k4a.get_capture()
                if capture is None or capture.color is None:
                    continue
                if self.use_sdk_depth_alignment:
                    if capture.transformed_depth is None:
                        continue
                elif capture.depth is None:
                    continue
                packet = packet_from_k4a_capture(
                    capture=capture,
                    runtime_scale=self.runtime_scale,
                    frame_id=self._frame_id,
                    depth_aligner=self.depth_aligner,
                    use_sdk_depth_alignment=self.use_sdk_depth_alignment,
                )
                with self._lock:
                    self._latest = packet
                    self._frame_id += 1
                self.last_error = None
            except BaseException as exc:
                self.last_error = exc
                time.sleep(0.02)


def packet_from_k4a_capture(capture, runtime_scale: float, frame_id: int,
                            depth_aligner: Optional[FastDepthAligner] = None,
                            use_sdk_depth_alignment: bool = False) -> FramePacket:
    color = capture.color
    if color is None:
        raise RuntimeError('当前帧缺少彩色或深度图像')
    system_timestamp_ns = int(getattr(capture, 'color_system_timestamp_nsec', 0) or 0)
    decode_start = time.perf_counter()
    bgr = decode_k4a_color_frame(color)
    color_decode_ms = (time.perf_counter() - decode_start) * 1000.0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    align_start = time.perf_counter()
    if use_sdk_depth_alignment:
        if capture.transformed_depth is None:
            raise RuntimeError('当前帧缺少深度图像')
        depth_m = capture.transformed_depth.astype(np.float32) / 1e3
        depth_m[(depth_m < 0.1) | (~np.isfinite(depth_m))] = 0.0
    else:
        if capture.depth is None:
            raise RuntimeError('当前帧缺少深度图像')
        if depth_aligner is None:
            raise RuntimeError('custom depth alignment requires a depth aligner')
        depth_m = depth_aligner.align_depth_to_color(capture.depth)
    depth_align_ms = (time.perf_counter() - align_start) * 1000.0
    if abs(float(runtime_scale) - 1.0) > 1e-6:
        bgr = cv2.resize(bgr, None, fx=runtime_scale, fy=runtime_scale, interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(rgb, None, fx=runtime_scale, fy=runtime_scale, interpolation=cv2.INTER_AREA)
        depth_m = cv2.resize(depth_m, None, fx=runtime_scale, fy=runtime_scale, interpolation=cv2.INTER_NEAREST)
    return FramePacket(
        frame_id=int(frame_id),
        timestamp_s=time.time(),
        system_timestamp_ns=system_timestamp_ns,
        color_decode_ms=float(color_decode_ms),
        depth_align_ms=float(depth_align_ms),
        bgr=bgr,
        rgb=rgb,
        depth_m=depth_m,
    )


def capture_packet_once(k4a: PyK4A, runtime_scale: float, frame_id: int,
                        depth_aligner: Optional[FastDepthAligner] = None,
                        use_sdk_depth_alignment: bool = False, drain_latest: bool = True,
                        drain_max: int = 8) -> Optional[FramePacket]:
    capture = k4a.get_capture()
    if capture is None or capture.color is None:
        return None
    if use_sdk_depth_alignment:
        if capture.transformed_depth is None:
            return None
    elif capture.depth is None:
        return None
    if drain_latest:
        for _ in range(max(int(drain_max), 0)):
            try:
                newer_capture = k4a.get_capture(timeout=0)
            except K4ATimeoutException:
                break
            if newer_capture is None or newer_capture.color is None:
                continue
            if use_sdk_depth_alignment:
                if newer_capture.transformed_depth is None:
                    continue
            elif newer_capture.depth is None:
                continue
            capture = newer_capture
    return packet_from_k4a_capture(
        capture=capture,
        runtime_scale=runtime_scale,
        frame_id=frame_id,
        depth_aligner=depth_aligner,
        use_sdk_depth_alignment=use_sdk_depth_alignment,
    )


class PersistentSocketSender:
    def __init__(self, host: str, port: int, timeout_s: float = 0.2):
        import socket
        self.socket = socket
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._sock = None

    def connect(self) -> bool:
        if self._sock is not None:
            return True
        try:
            sock = self.socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            sock.settimeout(self.timeout_s)
            self._sock = sock
            print(f"[socket] connected to {self.host}:{self.port}")
            return True
        except Exception as exc:
            print(f"[socket] connect failed: {exc}")
            self._sock = None
            return False

    def send_text(self, text: str) -> bool:
        if self._sock is None and not self.connect():
            return False
        try:
            self._sock.sendall(text.encode('utf-8'))
            return True
        except Exception as exc:
            print(f"[socket] send failed: {exc}")
            self.close()
            return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


def decode_k4a_color_frame(color: np.ndarray) -> np.ndarray:
    if color is None:
        raise RuntimeError('当前帧没有彩色图像')
    if len(color.shape) == 1:
        frame_bgr = cv2.imdecode(color, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise RuntimeError('MJPG 解码失败')
        return frame_bgr
    if len(color.shape) == 3 and color.shape[2] == 4:
        return cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
    if len(color.shape) == 3 and color.shape[2] == 3:
        return color.copy()
    raise RuntimeError(f'不支持的彩色图格式: shape={color.shape}')


def maybe_resize_preview(image: np.ndarray, preview_scale: float) -> np.ndarray:
    if image is None:
        return image
    if abs(preview_scale - 1.0) < 1e-6:
        return image
    return cv2.resize(image, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)


def rotation_tf(axis: str, angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    tf = np.eye(4, dtype=np.float32)
    if axis == 'x':
        tf[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    elif axis == 'y':
        tf[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    elif axis == 'z':
        tf[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    else:
        raise ValueError(f'Unsupported symmetry axis: {axis}')
    return tf


def get_symmetry_tfs_for_part(part_name: str) -> np.ndarray:
    cfg = PART_SYMMETRY_CONFIG.get(part_name)
    if cfg is None:
        return np.eye(4, dtype=np.float32)[None]
    if cfg['type'] == 'discrete':
        return np.stack([rotation_tf(cfg['axis'], angle) for angle in cfg['angles_deg']], axis=0)
    if cfg['type'] == 'continuous':
        angles = np.arange(0, 360, cfg['step_deg'])
        return np.stack([rotation_tf(cfg['axis'], angle) for angle in angles], axis=0)
    raise ValueError(f"Unsupported symmetry type: {cfg['type']}")


def scale_camera_matrix(K: np.ndarray, scale_x: float, scale_y: float | None = None) -> np.ndarray:
    if scale_y is None:
        scale_y = scale_x
    scaled = np.asarray(K, dtype=np.float32).copy()
    scaled[0, 0] *= scale_x
    scaled[1, 1] *= scale_y
    scaled[0, 2] *= scale_x
    scaled[1, 2] *= scale_y
    return scaled


def camera_matrix_summary(K: np.ndarray) -> str:
    K = np.asarray(K, dtype=np.float32)
    return (
        f'fx={float(K[0, 0]):.3f} fy={float(K[1, 1]):.3f} '
        f'cx={float(K[0, 2]):.3f} cy={float(K[1, 2]):.3f}'
    )


def choose_camera_matrix_base(camera_profile: str, cam_k_mode: str, cam_K_file: np.ndarray,
                              color_K_device: np.ndarray) -> tuple[np.ndarray, str]:
    mode = str(cam_k_mode).strip().lower()
    if mode not in {'auto', 'file', 'device'}:
        raise ValueError(f'unsupported cam_k_mode: {cam_k_mode}')
    if mode == 'device':
        return np.asarray(color_K_device, dtype=np.float32).copy(), 'device'
    if mode == 'file':
        return np.asarray(cam_K_file, dtype=np.float32).copy(), 'file'

    if camera_profile == '720p':
        return np.asarray(color_K_device, dtype=np.float32).copy(), 'device(auto:720p)'
    return np.asarray(cam_K_file, dtype=np.float32).copy(), 'file(auto)'


def configure_predictor_runtime(refiner: PoseRefinePredictor, scorer: ScorePredictor, refine_input_size: int,
                                score_input_size: int, refine_crop_ratio: float, score_crop_ratio: float) -> None:
    refine_size = int(refine_input_size)
    score_size = int(score_input_size)
    refiner.cfg['input_resize'] = [refine_size, refine_size]
    scorer.cfg['input_resize'] = [score_size, score_size]
    refiner.cfg['crop_ratio'] = float(refine_crop_ratio)
    scorer.cfg['crop_ratio'] = float(score_crop_ratio)


def build_shared_runtime(refine_input_size: int, score_input_size: int, refine_crop_ratio: float,
                       score_crop_ratio: float) -> dict[str, object]:
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    configure_predictor_runtime(
        refiner=refiner,
        scorer=scorer,
        refine_input_size=refine_input_size,
        score_input_size=score_input_size,
        refine_crop_ratio=refine_crop_ratio,
        score_crop_ratio=score_crop_ratio,
    )
    glctx = dr.RasterizeCudaContext()
    return {'scorer': scorer, 'refiner': refiner, 'glctx': glctx}


def load_single_estimator(part_name: str, debug_dir: str, debug: int, scorer: ScorePredictor,
                          refiner: PoseRefinePredictor, glctx):
    part_id = PART_NAME_TO_ID[part_name]
    mesh_file = PART_ID_TO_FILE[part_id]
    mesh = trimesh.load(mesh_file)
    mesh.apply_scale(MODEL_SCALE_TO_METERS)
    symmetry_tfs = get_symmetry_tfs_for_part(part_name)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
    estimator = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        symmetry_tfs=symmetry_tfs,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=debug_dir,
        debug=debug,
        glctx=glctx,
    )
    return estimator, bbox, to_origin


def preprocess_depth_for_tracking(depth_m: np.ndarray, K_torch: torch.Tensor, mode: str):
    depth_tensor = torch.as_tensor(depth_m, device='cuda', dtype=torch.float)
    if mode in {'erode', 'full'}:
        depth_tensor = erode_depth(depth_tensor, radius=2, device='cuda')
    if mode == 'full':
        depth_tensor = bilateral_filter_depth(depth_tensor, radius=2, device='cuda')
    xyz_map = depth2xyzmap_batch(depth_tensor[None], K_torch, zfar=np.inf)[0]
    return depth_tensor, xyz_map


def fast_track_mesh_pose(estimator: FoundationPose, rgb: np.ndarray, depth_tensor: torch.Tensor, cam_K: np.ndarray,
                         xyz_map: torch.Tensor, iteration: int) -> np.ndarray:
    if estimator.pose_last is None:
        raise RuntimeError('pose_last is empty; initialize by register first')
    pose, _ = estimator.refiner.predict(
        mesh=estimator.mesh,
        mesh_tensors=estimator.mesh_tensors,
        rgb=rgb,
        depth=depth_tensor,
        K=cam_K,
        ob_in_cams=estimator.pose_last.reshape(1, 4, 4).data.cpu().numpy(),
        normal_map=None,
        xyz_map=xyz_map,
        mesh_diameter=estimator.diameter,
        glctx=estimator.glctx,
        iteration=iteration,
        get_vis=False,
    )
    estimator.pose_last = pose
    return (pose @ estimator.get_tf_to_centered_mesh()).data.cpu().numpy().reshape(4, 4)


def pick_target_bbox(yolo_model: YOLO, image_bgr: np.ndarray, target_part_name: str, conf_thres: float,
                     iou_thres: float):
    target_class_ids = [
        int(cls_id) for cls_id, class_name in yolo_model.names.items() if class_name == target_part_name
    ]
    results = yolo_model.predict(
        source=image_bgr,
        conf=conf_thres,
        iou=iou_thres,
        classes=target_class_ids or None,
        max_det=4,
        device=YOLO_DEVICE_DEFAULT,
        half=YOLO_HALF_DEFAULT,
        verbose=False,
    )
    best = None
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls.item())
            class_name = yolo_model.names[cls_id]
            if class_name != target_part_name:
                continue
            score = float(box.conf.item())
            bbox = box.xyxy[0].detach().cpu().numpy().astype(np.float32)
            if best is None or score > best['score']:
                best = {'bbox': bbox, 'score': score}
    return best


def build_mask_from_bbox(image_shape, bbox_xyxy: np.ndarray) -> np.ndarray:
    h, w = image_shape[:2]
    x1, y1, x2, y2 = np.round(bbox_xyxy).astype(np.int32)
    x1 = int(np.clip(x1, 0, w - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    y2 = int(np.clip(y2, 0, h - 1))
    mask = np.zeros((h, w), dtype=bool)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def format_xyz_line(part_name: str, transform: np.ndarray) -> str:
    x_mm = float(transform[0, 3] * 1000.0)
    y_mm = float(transform[1, 3] * 1000.0)
    z_mm = float(transform[2, 3] * 1000.0)
    return f'{part_name}: {x_mm:.3f}, {y_mm:.3f}, {z_mm:.3f}'


def compute_center_diameter_bbox_xyxy(cam_K: np.ndarray, center_pose: np.ndarray, mesh_diameter: float, image_shape,
                                      scale: float = 1.0, pad_px: float = 0.0) -> Optional[np.ndarray]:
    position = np.asarray(center_pose[:3, 3], dtype=np.float32)
    z = float(position[2])
    if (not np.isfinite(position).all()) or z <= 1e-5:
        return None
    projected = np.asarray(cam_K, dtype=np.float32) @ position.reshape(3, 1)
    u = float(projected[0, 0] / projected[2, 0])
    v = float(projected[1, 0] / projected[2, 0])
    if not np.isfinite([u, v]).all():
        return None
    radius_m = max(float(mesh_diameter) * 0.5 * float(scale), 1e-4)
    radius_u = abs(float(cam_K[0, 0]) * radius_m / z) + float(pad_px)
    radius_v = abs(float(cam_K[1, 1]) * radius_m / z) + float(pad_px)
    h, w = image_shape[:2]
    x1 = float(np.clip(np.floor(u - radius_u), 0, max(w - 1, 0)))
    y1 = float(np.clip(np.floor(v - radius_v), 0, max(h - 1, 0)))
    x2 = float(np.clip(np.ceil(u + radius_u), 0, max(w - 1, 0)))
    y2 = float(np.clip(np.ceil(v + radius_v), 0, max(h - 1, 0)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def build_bbox_3d_corners(bbox_3d: np.ndarray) -> np.ndarray:
    mins = np.asarray(bbox_3d[0], dtype=np.float32)
    maxs = np.asarray(bbox_3d[1], dtype=np.float32)
    corners = np.asarray(list(product(
        [mins[0], maxs[0]],
        [mins[1], maxs[1]],
        [mins[2], maxs[2]],
    )), dtype=np.float32)
    return corners


def compute_projected_bbox_xyxy(cam_K: np.ndarray, center_pose: np.ndarray, bbox_3d: np.ndarray, image_shape,
                                pad_px: float = 0.0) -> Optional[np.ndarray]:
    corners_obj = build_bbox_3d_corners(bbox_3d)
    rot = np.asarray(center_pose[:3, :3], dtype=np.float32)
    trans = np.asarray(center_pose[:3, 3], dtype=np.float32)
    corners_cam = corners_obj @ rot.T + trans.reshape(1, 3)
    valid = np.isfinite(corners_cam).all(axis=1) & (corners_cam[:, 2] > 1e-5)
    if valid.sum() < 4:
        return None
    projected = corners_cam[valid] @ np.asarray(cam_K, dtype=np.float32).T
    uvs = projected[:, :2] / projected[:, 2:3]
    if not np.isfinite(uvs).all():
        return None
    h, w = image_shape[:2]
    x1 = float(np.floor(uvs[:, 0].min() - pad_px))
    y1 = float(np.floor(uvs[:, 1].min() - pad_px))
    x2 = float(np.ceil(uvs[:, 0].max() + pad_px))
    y2 = float(np.ceil(uvs[:, 1].max() + pad_px))
    x1 = float(np.clip(x1, 0, max(w - 1, 0)))
    y1 = float(np.clip(y1, 0, max(h - 1, 0)))
    x2 = float(np.clip(x2, 0, max(w - 1, 0)))
    y2 = float(np.clip(y2, 0, max(h - 1, 0)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def compute_bbox_iou_xyxy(box_a: np.ndarray | None, box_b: np.ndarray | None) -> float:
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = np.asarray(box_a, dtype=np.float32)
    bx1, by1, bx2, by2 = np.asarray(box_b, dtype=np.float32)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(inter_x2 - inter_x1, 0.0)
    inter_h = max(inter_y2 - inter_y1, 0.0)
    inter_area = inter_w * inter_h
    area_a = max(ax2 - ax1, 0.0) * max(ay2 - ay1, 0.0)
    area_b = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    union = area_a + area_b - inter_area
    if union <= 1e-6:
        return 0.0
    return float(inter_area / union)


def compute_bbox_center_distance_ratio(box_a: np.ndarray | None, box_b: np.ndarray | None) -> float:
    if box_a is None or box_b is None:
        return np.inf
    ax1, ay1, ax2, ay2 = np.asarray(box_a, dtype=np.float32)
    bx1, by1, bx2, by2 = np.asarray(box_b, dtype=np.float32)
    a_center = np.asarray([(ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5], dtype=np.float32)
    b_center = np.asarray([(bx1 + bx2) * 0.5, (by1 + by2) * 0.5], dtype=np.float32)
    a_diag = np.hypot(max(ax2 - ax1, 1.0), max(ay2 - ay1, 1.0))
    b_diag = np.hypot(max(bx2 - bx1, 1.0), max(by2 - by1, 1.0))
    norm = max((a_diag + b_diag) * 0.5, 1.0)
    return float(np.linalg.norm(a_center - b_center) / norm)


def is_pose_bbox_consistent(reference_bbox_xyxy: np.ndarray | None, projected_bbox_xyxy: np.ndarray | None,
                            min_iou: float, max_center_ratio: float) -> bool:
    if reference_bbox_xyxy is None or projected_bbox_xyxy is None:
        return False
    iou = compute_bbox_iou_xyxy(reference_bbox_xyxy, projected_bbox_xyxy)
    center_ratio = compute_bbox_center_distance_ratio(reference_bbox_xyxy, projected_bbox_xyxy)
    return (iou >= float(min_iou)) or (center_ratio <= float(max_center_ratio))


def format_bbox_xyxy_debug(box_xyxy: np.ndarray | None) -> str:
    if box_xyxy is None:
        return 'none'
    box = np.asarray(box_xyxy, dtype=np.float32).reshape(-1)
    if box.size != 4 or not np.isfinite(box).all():
        return 'invalid'
    x1, y1, x2, y2 = box.tolist()
    return f'[{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}]'


def project_pose_box_corners(cam_K: np.ndarray, center_pose: np.ndarray, bbox_3d: np.ndarray):
    corners_obj = build_bbox_3d_corners(bbox_3d)
    rot = np.asarray(center_pose[:3, :3], dtype=np.float32)
    trans = np.asarray(center_pose[:3, 3], dtype=np.float32)
    corners_cam = corners_obj @ rot.T + trans.reshape(1, 3)
    depths = corners_cam[:, 2].copy()
    valid = np.isfinite(corners_cam).all(axis=1) & (depths > 1e-4)
    projected_uv = np.full((len(corners_cam), 2), np.nan, dtype=np.float32)
    if valid.any():
        projected = corners_cam[valid] @ np.asarray(cam_K, dtype=np.float32).T
        projected_uv[valid] = projected[:, :2] / projected[:, 2:3]
    return projected_uv, valid, depths


def draw_safe_pose_box(image_bgr: np.ndarray, cam_K: np.ndarray, center_pose: np.ndarray, bbox_3d: np.ndarray,
                       color: tuple[int, int, int], thickness: int = 2
                       ) -> tuple[np.ndarray, Optional[np.ndarray], int, str]:
    projected_uv, valid, _ = project_pose_box_corners(cam_K, center_pose, bbox_3d)
    valid_count = int(valid.sum())
    if valid_count < 8:
        return image_bgr, None, 0, f'invalid_depth valid={valid_count}/8'
    finite_mask = valid & np.isfinite(projected_uv).all(axis=1)
    finite_count = int(finite_mask.sum())
    if finite_count < 8:
        return image_bgr, None, 0, f'non_finite finite={finite_count}/8'
    h, w = image_bgr.shape[:2]
    bbox_xyxy = compute_projected_bbox_xyxy(cam_K, center_pose, bbox_3d, image_bgr.shape, pad_px=0.0)
    if bbox_xyxy is None:
        return image_bgr, None, 0, 'bbox_none'
    coord_limit = max(max(h, w) * DRAW_POSE_MAX_COORD_FACTOR, DRAW_POSE_MIN_COORD_LIMIT_PX)
    reasonable_mask = (
        finite_mask &
        (np.abs(projected_uv[:, 0]) <= coord_limit) &
        (np.abs(projected_uv[:, 1]) <= coord_limit)
    )
    reasonable_count = int(reasonable_mask.sum())
    if reasonable_count < 8:
        return image_bgr, None, 0, f'extreme_projection reasonable={reasonable_count}/8 limit={coord_limit:.0f}'
    near_view_margin = max(int(max(h, w) * 0.5), 128)
    near_view_mask = (
        reasonable_mask &
        (projected_uv[:, 0] >= -near_view_margin) &
        (projected_uv[:, 0] <= (w - 1 + near_view_margin)) &
        (projected_uv[:, 1] >= -near_view_margin) &
        (projected_uv[:, 1] <= (h - 1 + near_view_margin))
    )

    vis = image_bgr
    edges = (
        (0, 1), (1, 3), (3, 2), (2, 0),
        (4, 5), (5, 7), (7, 6), (6, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    drawn_edges = 0
    for start_idx, end_idx in edges:
        if not (reasonable_mask[start_idx] and reasonable_mask[end_idx]):
            continue
        pt1 = tuple(np.round(projected_uv[start_idx]).astype(np.int32).tolist())
        pt2 = tuple(np.round(projected_uv[end_idx]).astype(np.int32).tolist())
        clipped, clipped_pt1, clipped_pt2 = cv2.clipLine((0, 0, w, h), pt1, pt2)
        if not clipped:
            continue
        vis = cv2.line(vis, clipped_pt1, clipped_pt2, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        drawn_edges += 1
    if drawn_edges == 0:
        return image_bgr, None, 0, (
            f'clipped_out near={int(near_view_mask.sum())}/8 '
            f'bbox={format_bbox_xyxy_debug(bbox_xyxy)}'
        )
    return vis, bbox_xyxy, drawn_edges, (
        f'drawn edges={drawn_edges} near={int(near_view_mask.sum())}/8 '
        f'bbox={format_bbox_xyxy_debug(bbox_xyxy)}'
    )


def build_tracking_roi_xyxy(image_shape, projected_bbox_xyxy: np.ndarray, scale: float, min_size: int, max_size: int,
                            pad_px: float) -> Optional[np.ndarray]:
    if projected_bbox_xyxy is None:
        return None
    h, w = image_shape[:2]
    x1, y1, x2, y2 = np.asarray(projected_bbox_xyxy, dtype=np.float32)
    box_w = max(float(x2 - x1), 2.0)
    box_h = max(float(y2 - y1), 2.0)
    crop_w = max(box_w * float(scale) + 2.0 * float(pad_px), float(min_size))
    crop_h = max(box_h * float(scale) + 2.0 * float(pad_px), float(min_size))
    if max_size > 0:
        crop_w = min(crop_w, float(max_size))
        crop_h = min(crop_h, float(max_size))
    crop_w = min(crop_w, float(w))
    crop_h = min(crop_h, float(h))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    roi_x1 = int(np.floor(cx - crop_w * 0.5))
    roi_y1 = int(np.floor(cy - crop_h * 0.5))
    roi_x2 = int(np.ceil(cx + crop_w * 0.5))
    roi_y2 = int(np.ceil(cy + crop_h * 0.5))
    roi_x1 = max(0, roi_x1)
    roi_y1 = max(0, roi_y1)
    roi_x2 = min(w, roi_x2)
    roi_y2 = min(h, roi_y2)
    if roi_x2 - roi_x1 < 2 or roi_y2 - roi_y1 < 2:
        return None
    return np.asarray([roi_x1, roi_y1, roi_x2, roi_y2], dtype=np.int32)


def crop_image_and_adjust_K(rgb: np.ndarray, depth_m: np.ndarray, cam_K: np.ndarray, roi_xyxy: np.ndarray):
    x1, y1, x2, y2 = np.asarray(roi_xyxy, dtype=np.int32)
    rgb_crop = rgb[y1:y2, x1:x2]
    depth_crop = depth_m[y1:y2, x1:x2]
    crop_K = np.asarray(cam_K, dtype=np.float32).copy()
    crop_K[0, 2] -= float(x1)
    crop_K[1, 2] -= float(y1)
    return rgb_crop, depth_crop, crop_K


def overlay_status(image_bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = image_bgr
    for idx, line in enumerate(lines):
        y = 28 + idx * 26
        cv2.putText(canvas, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 255, 30), 2, cv2.LINE_AA)
    return canvas


def draw_pose_overlay(image_bgr: np.ndarray, cam_K: np.ndarray, center_pose: np.ndarray, bbox: np.ndarray,
                      draw_pose: str, line_color: tuple[int, int, int]
                      ) -> tuple[np.ndarray, Optional[np.ndarray], int, str]:
    vis = image_bgr
    pose_bbox_xyxy = None
    drawn_edges = 0
    pose_draw_reason = 'disabled'
    if draw_pose in {'box', 'box_axis'}:
        vis, pose_bbox_xyxy, drawn_edges, pose_draw_reason = draw_safe_pose_box(
            vis,
            cam_K=cam_K,
            center_pose=center_pose,
            bbox_3d=bbox,
            color=line_color,
            thickness=2,
        )
    if draw_pose in {'axis', 'box_axis'}:
        vis = draw_xyz_axis(
            vis,
            ob_in_cam=center_pose,
            scale=0.08,
            K=cam_K,
            thickness=2,
            transparency=0,
            is_input_rgb=False,
        )
        if draw_pose == 'axis':
            pose_draw_reason = 'axis_only'
    return vis, pose_bbox_xyxy, drawn_edges, pose_draw_reason


def maybe_load_base_camera_transform(path: str) -> Optional[np.ndarray]:
    path = str(path).strip()
    if not path:
        return None
    resolved = os.path.abspath(path)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f'handeye result not found: {resolved}')
    return load_base_camera_transform(resolved)


def configure_kinect(k4a: PyK4A, exposure_usec: int, gain: int, whitebalance: int, camera_profile_name: str,
                     start_retries: int = 3, retry_delay_sec: float = 1.0) -> None:
    last_exc = None
    for attempt in range(1, int(start_retries) + 1):
        try:
            k4a.start()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            try:
                k4a.stop()
            except Exception:
                pass
            print(f'Kinect 启动失败，第 {attempt}/{int(start_retries)} 次: {exc}')
            if attempt >= int(start_retries):
                raise
            time.sleep(float(retry_delay_sec))
    if last_exc is not None:
        raise last_exc
    k4a.backlight_compensation = 0
    k4a.powerline_frequency = 1
    k4a.exposure_mode_auto = False
    k4a.exposure = int(exposure_usec)
    k4a.gain = int(gain)
    k4a.whitebalance_mode_auto = False
    k4a.whitebalance = int(whitebalance)
    print(
        f'当前彩色配置: MJPG, {camera_profile_name}, 30 FPS\n'
        f'当前颜色控制: exposure={int(exposure_usec)}us, gain={int(gain)}, '
        f'whitebalance={int(whitebalance)}K, powerline=50Hz'
    )


def parse_target_part_names(target_part_names: str, target_part_name: str) -> list[str]:
    raw_names = str(target_part_names).strip()
    single_name = str(target_part_name).strip()
    if raw_names:
        if raw_names.lower() == 'all':
            names = [item['name'] for item in PART_SPECS]
        else:
            names = [name.strip() for name in raw_names.split(',') if name.strip()]
    elif single_name:
        names = [single_name]
    else:
        names = [PART_SPECS[0]['name']]

    deduped_names = []
    seen = set()
    for name in names:
        if name not in PART_NAME_TO_ID:
            raise ValueError(f'Unknown part name: {name}')
        if name not in seen:
            deduped_names.append(name)
            seen.add(name)
    if not deduped_names:
        raise ValueError('No valid target parts were provided')
    return deduped_names



def load_estimators(part_names: list[str], debug_dir: str, debug: int, shared_runtime: dict[str, object]) -> dict[str, dict]:
    estimator_map = {}
    for part_name in part_names:
        part_debug_dir = os.path.join(debug_dir, part_name)
        os.makedirs(part_debug_dir, exist_ok=True)
        estimator, bbox_3d, to_origin = load_single_estimator(
            part_name,
            part_debug_dir,
            debug,
            scorer=shared_runtime['scorer'],
            refiner=shared_runtime['refiner'],
            glctx=shared_runtime['glctx'],
        )
        estimator_map[part_name] = {
            'estimator': estimator,
            'bbox_3d': bbox_3d,
            'to_origin': to_origin,
        }
    return estimator_map



def pick_target_bboxes(yolo_model: YOLO, image_bgr: np.ndarray, target_part_names: list[str], conf_thres: float,
                      iou_thres: float, imgsz: int) -> dict[str, dict]:
    target_name_set = set(target_part_names)
    target_class_ids = [
        int(cls_id) for cls_id, class_name in yolo_model.names.items() if class_name in target_name_set
    ]
    detections: dict[str, dict] = {}
    results = yolo_model.predict(
        source=image_bgr,
        imgsz=int(imgsz),
        conf=conf_thres,
        iou=iou_thres,
        classes=target_class_ids or None,
        max_det=max(4, len(target_part_names) * 2),
        device=YOLO_DEVICE_DEFAULT,
        half=YOLO_HALF_DEFAULT,
        verbose=False,
    )
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls.item())
            class_name = yolo_model.names[cls_id]
            if class_name not in target_name_set:
                continue
            score = float(box.conf.item())
            bbox = box.xyxy[0].detach().cpu().numpy().astype(np.float32)
            current = detections.get(class_name)
            if current is None or score > current['score']:
                detections[class_name] = {'bbox': bbox, 'score': score}
    return detections



def get_part_color(part_name: str) -> tuple[int, int, int]:
    palette = [
        (0, 255, 255),
        (0, 200, 0),
        (255, 180, 0),
        (255, 0, 255),
        (0, 128, 255),
        (255, 255, 0),
        (120, 255, 120),
    ]
    part_id = PART_NAME_TO_ID[part_name]
    return palette[(part_id - min(PART_ID_TO_NAME.keys())) % len(palette)]



def draw_detection_boxes(image_bgr: np.ndarray, detections: dict[str, dict], tracked_objects: dict[str, dict]) -> np.ndarray:
    vis = image_bgr
    tracked_part_names = set(tracked_objects.keys())
    for part_name, det in detections.items():
        if part_name in tracked_part_names:
            continue
        color = get_part_color(part_name)
        x1, y1, x2, y2 = np.round(det['bbox']).astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f'{part_name} DET {det["score"]:.2f}'
        cv2.putText(vis, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return vis


def draw_mask_overlays(image_bgr: np.ndarray, tracked_objects: dict[str, dict], alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 1e-6:
        return image_bgr
    vis = image_bgr.copy()
    vis_float = vis.astype(np.float32)
    for part_name, tracked in tracked_objects.items():
        object_mask = tracked.get('object_mask')
        if object_mask is None:
            continue
        mask = np.asarray(object_mask, dtype=bool)
        if mask.ndim != 2 or mask.shape != vis.shape[:2]:
            continue
        color = np.asarray(get_part_color(part_name), dtype=np.float32)
        vis_float[mask] = vis_float[mask] * (1.0 - alpha) + color * alpha
    return vis_float.astype(np.uint8)


def draw_mask_contour(image_bgr: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int) -> np.ndarray:
    contour_mask = np.asarray(mask, dtype=np.uint8)
    if contour_mask.ndim != 2 or contour_mask.max() == 0:
        return image_bgr
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image_bgr
    return cv2.drawContours(image_bgr, contours, -1, color, thickness, lineType=cv2.LINE_AA)


def compute_binary_mask_iou(mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> float:
    if mask_a is None or mask_b is None:
        return 0.0
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 2:
        return 0.0
    union = np.logical_or(a, b).sum()
    if union <= 0:
        return 0.0
    inter = np.logical_and(a, b).sum()
    return float(inter / union)


def render_pose_visual(estimator: FoundationPose, cam_K: np.ndarray, pose_centered: np.ndarray,
                       image_shape: tuple[int, ...], part_name: str = '') -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    h, w = image_shape[:2]
    if pose_centered is None:
        return None, None
    try:
        render_h = int((int(h) + 7) // 8 * 8)
        render_w = int((int(w) + 7) // 8 * 8)
        if torch.is_tensor(pose_centered):
            pose_tensor = pose_centered.detach().to(device='cuda', dtype=torch.float).reshape(1, 4, 4)
        else:
            pose_tensor = torch.as_tensor(
                np.asarray(pose_centered, dtype=np.float32).reshape(1, 4, 4),
                device='cuda',
                dtype=torch.float,
            )
        with torch.no_grad():
            color, depth, _ = nvdiffrast_render(
                K=np.asarray(cam_K, dtype=np.float32),
                H=render_h,
                W=render_w,
                ob_in_cams=pose_tensor,
                glctx=estimator.glctx,
                context='cuda',
                mesh_tensors=estimator.mesh_tensors,
                use_light=True,
            )
        color_np = (color[0].detach().float().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
        depth_np = depth[0].detach().float().cpu().numpy()
        color_np = color_np[:h, :w]
        depth_np = depth_np[:h, :w]
        visible_mask = np.isfinite(depth_np) & (depth_np > 1e-6)
        if not visible_mask.any():
            return None, None
        return color_np, visible_mask
    except Exception as exc:
        if part_name:
            print(f'[pose_render] {part_name} render failed: {exc}')
        else:
            print(f'[pose_render] render failed: {exc}')
        return None, None


def render_pose_mask(estimator: FoundationPose, cam_K: np.ndarray, pose_centered: np.ndarray,
                     image_shape: tuple[int, ...]) -> Optional[np.ndarray]:
    _, visible_mask = render_pose_visual(
        estimator=estimator,
        cam_K=cam_K,
        pose_centered=pose_centered,
        image_shape=image_shape,
        part_name='mask_overlay',
    )
    return visible_mask


def draw_pose_render_overlay(image_bgr: np.ndarray, tracked_objects: dict[str, dict], estimator_map: dict[str, dict],
                             cam_K: np.ndarray, render_alpha: float, contour_thickness: int) -> np.ndarray:
    render_alpha = float(np.clip(render_alpha, 0.0, 1.0))
    contour_thickness = max(int(contour_thickness), 1)
    vis = image_bgr.copy()
    vis_float = vis.astype(np.float32)
    for part_name, tracked in tracked_objects.items():
        estimator_entry = estimator_map.get(part_name)
        if estimator_entry is None:
            continue
        estimator = estimator_entry['estimator']
        pose_centered = estimator.pose_last
        if pose_centered is None:
            continue
        render_rgb, visible_mask = render_pose_visual(
            estimator=estimator,
            cam_K=cam_K,
            pose_centered=pose_centered,
            image_shape=vis.shape,
            part_name=part_name,
        )
        if render_rgb is None or visible_mask is None:
            continue
        render_bgr = cv2.cvtColor(render_rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
        part_color = np.asarray(get_part_color(part_name), dtype=np.float32)
        render_bgr[visible_mask] = render_bgr[visible_mask] * 0.35 + part_color * 0.65
        tracked['pose_render_mask'] = visible_mask
        tracked['pose_render_pixels'] = int(visible_mask.sum())
        if render_alpha > 1e-6:
            vis_float[visible_mask] = vis_float[visible_mask] * (1.0 - render_alpha) + render_bgr[visible_mask] * render_alpha
        vis = vis_float.astype(np.uint8)
        vis = draw_mask_contour(vis, visible_mask, get_part_color(part_name), contour_thickness)
    return vis


def draw_pose_mask_overlay(image_bgr: np.ndarray, tracked_objects: dict[str, dict], estimator_map: dict[str, dict],
                           cam_K: np.ndarray, pose_fill_alpha: float, contour_thickness: int) -> np.ndarray:
    pose_fill_alpha = float(np.clip(pose_fill_alpha, 0.0, 1.0))
    contour_thickness = max(int(contour_thickness), 1)
    vis = image_bgr.copy()
    vis_float = vis.astype(np.float32)
    for part_name, tracked in tracked_objects.items():
        estimator_entry = estimator_map.get(part_name)
        if estimator_entry is None:
            continue
        estimator = estimator_entry['estimator']
        pose_centered = estimator.pose_last
        if pose_centered is None:
            continue
        pose_mask = render_pose_mask(
            estimator=estimator,
            cam_K=cam_K,
            pose_centered=pose_centered,
            image_shape=vis.shape,
        )
        if pose_mask is None:
            continue
        tracked['pose_mask'] = pose_mask
        object_mask = tracked.get('object_mask')
        if object_mask is not None:
            tracked['mask_pose_iou'] = compute_binary_mask_iou(object_mask, pose_mask)
        if pose_fill_alpha > 1e-6:
            part_color = np.asarray(get_part_color(part_name), dtype=np.float32)
            vis_float[pose_mask] = vis_float[pose_mask] * (1.0 - pose_fill_alpha) + part_color * pose_fill_alpha
        vis = vis_float.astype(np.uint8)
        vis = draw_mask_contour(vis, pose_mask, (0, 0, 255), contour_thickness)
        if object_mask is not None:
            vis = draw_mask_contour(vis, object_mask, (0, 255, 0), contour_thickness)
    return vis


def draw_tracked_boxes(image_bgr: np.ndarray, tracked_objects: dict[str, dict]) -> np.ndarray:
    vis = image_bgr
    for part_name, tracked in tracked_objects.items():
        bbox_xyxy = tracked.get('bbox_xyxy')
        if bbox_xyxy is None:
            continue
        color = get_part_color(part_name)
        x1, y1, x2, y2 = np.round(bbox_xyxy).astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f'{part_name} TRK'
        cv2.putText(vis, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return vis



def draw_pose_name(image_bgr: np.ndarray, cam_K: np.ndarray, center_pose: np.ndarray, part_name: str) -> np.ndarray:
    vis = image_bgr
    position = np.asarray(center_pose[:3, 3], dtype=np.float32)
    if position[2] <= 1e-6:
        return vis
    projected = cam_K @ position.reshape(3, 1)
    u = int(projected[0, 0] / projected[2, 0])
    v = int(projected[1, 0] / projected[2, 0])
    h, w = vis.shape[:2]
    if 0 <= u < w and 0 <= v < h:
        color = get_part_color(part_name)
        cv2.putText(vis, part_name, (u + 6, max(20, v - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return vis



def draw_pose_mask_iou_labels(image_bgr: np.ndarray, tracked_objects: dict[str, dict]) -> np.ndarray:
    vis = image_bgr
    for part_name, tracked in tracked_objects.items():
        mask_pose_iou = tracked.get('mask_pose_iou')
        bbox_xyxy = tracked.get('bbox_xyxy')
        if mask_pose_iou is None or bbox_xyxy is None:
            continue
        x1, y1, _, _ = np.round(bbox_xyxy).astype(int)
        text = f'IoU {float(mask_pose_iou):.2f}'
        cv2.putText(vis, text, (x1, max(36, y1 - 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
    return vis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Lowest-latency multi-object FoundationPose runtime')
    parser.add_argument('--target_part_names', type=str, default='all',
                        help='Comma-separated part names, or all; empty means use --target_part_name')
    parser.add_argument('--target_part_name', type=str, default='combustion_and_hpt_casing',
                        help='Single-part option when --target_part_names is empty')
    parser.add_argument('--device_id', type=int, default=0,
                        help='Azure Kinect device id. Use 1 for the second connected camera.')
    parser.add_argument('--cam_K', type=str, default=CAM_K_DEFAULT)
    parser.add_argument('--handeye_result', type=str, default=HANDEYE_RESULT_DEFAULT)
    parser.add_argument('--send_pose_frame', type=str, default='base', choices=['camera', 'base'])
    parser.add_argument('--yolo_weights', type=str, default=YOLO_WEIGHTS_DEFAULT)
    parser.add_argument('--sam_weights', type=str, default=SAM_WEIGHTS_DEFAULT)
    parser.add_argument('--debug', type=int, default=0)
    parser.add_argument('--debug_dir', type=str, default=os.path.join(CODE_DIR, 'temp', 'low_latency_runtime'))
    parser.add_argument('--camera_profile', type=str, default='1536p', choices=['1536p', '720p'],
                        help='1536p keeps current intrinsics path; 720p is the aggressive low-latency profile')
    parser.add_argument('--cam_k_mode', type=str, default='auto', choices=['auto', 'file', 'device'],
                        help='auto uses file K for 1536p and device K for 720p; file/device force a specific source')
    parser.add_argument('--runtime_scale', type=float, default=0.67,
                        help='1536p default uses 0.67 to keep calibrated geometry while avoiding 2048x1536 OOM')
    parser.add_argument('--preview_scale', type=float, default=1.0)
    parser.add_argument('--capture_mode', type=str, default='direct', choices=['direct', 'latest_thread'],
                        help='direct is now the default because the background latest-frame thread can severely slow inference')
    parser.add_argument('--capture_drain_max', type=int, default=8,
                        help='In direct mode, grab and discard queued captures before processing so the preview stays on the newest frame')
    parser.add_argument('--depth_alignment', type=str, default='custom', choices=['custom', 'sdk'],
                        help='custom replaces capture.transformed_depth with a fast NumPy projector to reduce end-to-end preview delay')
    parser.add_argument('--refine_input_size', type=int, default=96)
    parser.add_argument('--score_input_size', type=int, default=96)
    parser.add_argument('--refine_crop_ratio', type=float, default=1.10)
    parser.add_argument('--score_crop_ratio', type=float, default=1.00)
    parser.add_argument('--yolo_imgsz', type=int, default=640)
    parser.add_argument('--profile_runtime', action='store_true')
    parser.add_argument('--est_refine_iter', type=int, default=1)
    parser.add_argument('--track_refine_iter', type=int, default=1)
    parser.add_argument('--depth_filter', type=str, default='none', choices=['none', 'erode', 'full'])
    parser.add_argument('--track_roi', type=str, default='pose', choices=['none', 'pose'],
                        help='Use pose-projected ROI for tracking to avoid full-frame depth preprocessing each frame')
    parser.add_argument('--track_roi_scale', type=float, default=1.3)
    parser.add_argument('--track_roi_min_size', type=int, default=160)
    parser.add_argument('--track_roi_max_size', type=int, default=512)
    parser.add_argument('--track_roi_pad_px', type=float, default=8.0)
    parser.add_argument('--search_interval_sec', type=float, default=0.0,
                        help='Periodic re-detect interval in seconds; 0 means only re-detect when targets are lost')
    parser.add_argument('--console_interval_sec', type=float, default=0.2)
    parser.add_argument('--draw_pose', type=str, default='box', choices=['none', 'box', 'axis', 'box_axis'])
    parser.add_argument('--show_detection_boxes', dest='show_detection_boxes', action='store_true',
                        help='Draw YOLO 2D boxes in addition to 3D overlays')
    parser.add_argument('--hide_detection_boxes', dest='show_detection_boxes', action='store_false',
                        help='Disable YOLO 2D boxes and keep only tracked boxes / 3D overlays')
    parser.set_defaults(show_detection_boxes=True)
    parser.add_argument('--show_tracked_boxes', dest='show_tracked_boxes', action='store_true',
                        help='Draw tracked TRK boxes in addition to 3D overlays')
    parser.add_argument('--hide_tracked_boxes', dest='show_tracked_boxes', action='store_false',
                        help='Disable tracked TRK boxes and keep only 3D overlays')
    parser.set_defaults(show_tracked_boxes=True)
    parser.add_argument('--show_masks', action='store_true',
                        help='Overlay initialization masks on the RGB preview to inspect mask/object alignment')
    parser.add_argument('--mask_alpha', type=float, default=0.35,
                        help='Alpha for --show_masks, in [0, 1]')
    parser.add_argument('--show_pose_mask_overlay', action='store_true',
                        help='Overlay FoundationPose projected silhouette and contour against the initialization mask')
    parser.add_argument('--pose_fill_alpha', type=float, default=0.18,
                        help='Alpha for the projected pose silhouette fill, in [0, 1]')
    parser.add_argument('--pose_contour_thickness', type=int, default=2,
                        help='Contour thickness for mask/pose overlay diagnostics')
    parser.add_argument('--show_pose_render', action='store_true',
                        help='Render the current FoundationPose mesh back into the camera view and overlay it on RGB')
    parser.add_argument('--pose_render_alpha', type=float, default=0.45,
                        help='Alpha for the rendered mesh overlay, in [0, 1]')
    parser.add_argument('--init_mask_source', type=str, default='bbox', choices=['sam', 'bbox'])
    parser.add_argument('--conf_thres', type=float, default=0.45)
    parser.add_argument('--iou_thres', type=float, default=0.5)
    parser.add_argument('--exposure_usec', type=int, default=65000)
    parser.add_argument('--gain', type=int, default=170)
    parser.add_argument('--whitebalance', type=int, default=5000)
    parser.add_argument('--no_window', action='store_true')
    parser.add_argument('--socket_host', type=str, default='')
    parser.add_argument('--socket_port', type=int, default=12345)
    parser.add_argument('--socket_send_interval_sec', type=float, default=0.1)
    parser.add_argument('--dump_pose_part_name', type=str, default='',
                        help='If set, print the tracked pose payload for this part as JSON once it is available; use all to dump all tracked target parts')
    parser.add_argument('--dump_pose_require_all_targets', action='store_true',
                        help='When --dump_pose_part_name=all, wait until all target parts are tracked before dumping')
    parser.add_argument('--exit_after_pose_dump', action='store_true',
                        help='Exit immediately after dumping --dump_pose_part_name')
    parser.add_argument('--dump_pose_include_score', action='store_true',
                        help='Include YOLO detection confidence in the dumped pose JSON payload')
    parser.add_argument('--dump_pose_snapshot_path', type=str, default='',
                        help='If set, save the current visualization image when dumping pose JSON')
    return parser



def main() -> None:
    args = build_parser().parse_args()
    if not (0 < args.runtime_scale <= 1.0):
        raise ValueError('--runtime_scale must be in (0, 1]')
    if not (0 < args.preview_scale <= 1.0):
        raise ValueError('--preview_scale must be in (0, 1]')
    if args.camera_profile == '1536p' and args.runtime_scale >= 0.95:
        print('警告: 1536P + runtime_scale 接近 1.0 时，注册阶段可能触发显存不足；当前更稳的默认值是 0.67')

    os.makedirs(args.debug_dir, exist_ok=True)
    set_logging_format(level=30)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setUseOptimized(True)
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    target_part_names = parse_target_part_names(args.target_part_names, args.target_part_name)

    base_camera_transform = None
    if args.send_pose_frame == 'base':
        base_camera_transform = maybe_load_base_camera_transform(args.handeye_result)
        print(f'坐标输出: base ({os.path.abspath(args.handeye_result)})')
    else:
        print('坐标输出: camera')

    cam_K_file = np.loadtxt(args.cam_K).reshape(3, 3).astype(np.float32)
    if args.camera_profile == '720p':
        camera_resolution = ColorResolution.RES_720P
        camera_profile_name = '720P'
        base_width, base_height = 1280.0, 720.0
    else:
        camera_resolution = ColorResolution.RES_1536P
        camera_profile_name = '1536P'
        base_width, base_height = 2048.0, 1536.0

    print(f'实际跟踪零件: {", ".join(target_part_names)}')
    print(f'Torch extensions cache: {LOCAL_TORCH_EXTENSIONS_DIR}')
    print(f'CUDA host toolchain: CC={LOCAL_CC or "default"} CXX={LOCAL_CXX or "default"}')
    shared_runtime = build_shared_runtime(
        refine_input_size=args.refine_input_size,
        score_input_size=args.score_input_size,
        refine_crop_ratio=args.refine_crop_ratio,
        score_crop_ratio=args.score_crop_ratio,
    )
    print(
        '共享推理运行时: '
        f'refine_input={args.refine_input_size}, score_input={args.score_input_size}, '
        f'refine_crop={args.refine_crop_ratio:.2f}, score_crop={args.score_crop_ratio:.2f}, '
        f'yolo_imgsz={args.yolo_imgsz}'
    )
    estimator_map = load_estimators(target_part_names, args.debug_dir, args.debug, shared_runtime)

    print(f'加载 YOLO: {args.yolo_weights}')
    yolo_model = YOLO(args.yolo_weights)
    print(f'YOLO 运行设备: {YOLO_DEVICE_DEFAULT}, half={YOLO_HALF_DEFAULT}')
    dummy_size = max(320, int(args.yolo_imgsz))
    dummy_frame = np.zeros((dummy_size, dummy_size, 3), dtype=np.uint8)
    try:
        yolo_model.predict(
            source=dummy_frame,
            imgsz=int(args.yolo_imgsz),
            conf=args.conf_thres,
            iou=args.iou_thres,
            device=YOLO_DEVICE_DEFAULT,
            half=YOLO_HALF_DEFAULT,
            max_det=1,
            verbose=False,
        )
        print('YOLO 预热完成')
    except Exception as exc:
        print(f'YOLO 预热失败，继续运行: {exc}')
    predictor = None
    if args.init_mask_source == 'sam':
        print(f'加载 SAM: {args.sam_weights}')
        sam_model = create_sam_model(args.sam_weights, use_gpu=True)
        predictor = SamPredictor(sam_model)

    camera_config = Config(
        color_format=pyk4a.ImageFormat.COLOR_MJPG,
        camera_fps=FPS.FPS_30,
        color_resolution=camera_resolution,
        depth_mode=DepthMode.WFOV_2X2BINNED,
        synchronized_images_only=False,
    )
    k4a = PyK4A(camera_config, device_id=int(args.device_id))
    configure_kinect(k4a, args.exposure_usec, args.gain, args.whitebalance, camera_profile_name)
    print(f'使用 Azure Kinect device_id={int(args.device_id)}')
    time.sleep(1.5)
    color_K_device = np.asarray(k4a.calibration.get_camera_matrix(CalibrationType.COLOR), dtype=np.float32)
    cam_K_base, cam_k_source = choose_camera_matrix_base(
        camera_profile=args.camera_profile,
        cam_k_mode=args.cam_k_mode,
        cam_K_file=cam_K_file,
        color_K_device=color_K_device,
    )
    cam_K_runtime = scale_camera_matrix(cam_K_base, args.runtime_scale)
    print(
        f'运行内参来源: {cam_k_source} '
        f'base=({camera_matrix_summary(cam_K_base)}) '
        f'runtime=({camera_matrix_summary(cam_K_runtime)})'
    )
    if args.camera_profile == '720p':
        scaled_file_720p = scale_camera_matrix(cam_K_file, base_width / 2048.0, base_height / 1536.0)
        diff_norm = float(np.linalg.norm(scaled_file_720p - color_K_device))
        print(
            '720P 内参对比: '
            f'file_scaled=({camera_matrix_summary(scaled_file_720p)}) '
            f'device=({camera_matrix_summary(color_K_device)}) '
            f'diff_norm={diff_norm:.3f}'
        )

    frame_grabber = None
    runtime_width = int(round(base_width * args.runtime_scale))
    runtime_height = int(round(base_height * args.runtime_scale))
    use_sdk_depth_alignment = (args.depth_alignment == 'sdk')
    depth_aligner = None
    if not use_sdk_depth_alignment:
        depth_aligner = FastDepthAligner(
            k4a=k4a,
            color_K=cam_K_base,
            color_width=int(base_width),
            color_height=int(base_height),
        )
        print(
            '深度对齐: custom '
            f'output={runtime_width}x{runtime_height}'
        )
    else:
        print('深度对齐: sdk transformed_depth')
    capture_frame_id = 0
    if args.capture_mode == 'latest_thread':
        frame_grabber = LatestK4AFrameGrabber(
            k4a,
            runtime_scale=args.runtime_scale,
            depth_aligner=depth_aligner,
            use_sdk_depth_alignment=use_sdk_depth_alignment,
        )
        frame_grabber.start()
        print('取流模式: latest_thread')
    else:
        print('取流模式: direct')

    socket_sender = None
    if args.socket_host.strip():
        socket_sender = PersistentSocketSender(args.socket_host.strip(), args.socket_port)

    last_processed_frame_id = -1
    last_console_time = 0.0
    last_search_time = 0.0
    last_socket_send_time = 0.0
    last_profile_time = 0.0
    fps_ema = None
    draw_debug_last_log_time: dict[str, float] = {}
    latest_detections: dict[str, dict] = {}
    tracked_objects: dict[str, dict] = {}
    frame_name = args.send_pose_frame
    pose_dump_done = False

    print('按键说明: q=退出, r=重新检测并初始化')

    try:
        while True:
            if args.capture_mode == 'latest_thread':
                packet = frame_grabber.get_latest()
                if packet is None or packet.frame_id == last_processed_frame_id:
                    time.sleep(0.001)
                    continue
                last_processed_frame_id = packet.frame_id
            else:
                packet = capture_packet_once(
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

            bgr = packet.bgr
            rgb = packet.rgb
            depth_m = packet.depth_m
            now = time.time()
            display = bgr.copy()
            status_lines: list[str] = []
            detect_time = 0.0
            preprocess_time = 0.0
            draw_time = 0.0
            part_track_times: dict[str, float] = {}
            part_roi_sizes: dict[str, str] = {}

            should_search = len(tracked_objects) < len(target_part_names)
            if args.search_interval_sec > 0 and (now - last_search_time >= args.search_interval_sec):
                should_search = True
            if should_search:
                detect_start = time.perf_counter()
                latest_detections = pick_target_bboxes(
                    yolo_model=yolo_model,
                    image_bgr=bgr,
                    target_part_names=target_part_names,
                    conf_thres=args.conf_thres,
                    iou_thres=args.iou_thres,
                    imgsz=args.yolo_imgsz,
                )
                detect_time = time.perf_counter() - detect_start
                last_search_time = now
                if args.init_mask_source == 'sam' and latest_detections:
                    predictor.set_image(rgb)
                for part_name, detection in latest_detections.items():
                    if part_name in tracked_objects:
                        tracked_objects[part_name]['bbox_xyxy'] = detection['bbox']
                        tracked_objects[part_name]['score'] = detection['score']
                        continue
                    try:
                        if args.init_mask_source == 'sam':
                            masks, _, _ = predictor.predict(
                                point_coords=None,
                                point_labels=None,
                                box=detection['bbox'][None, :],
                                multimask_output=False,
                            )
                            object_mask = masks[0]
                        else:
                            object_mask = build_mask_from_bbox(rgb.shape, detection['bbox'])
                        estimator_entry = estimator_map[part_name]
                        pose = estimator_entry['estimator'].register(
                            K=cam_K_runtime,
                            rgb=rgb,
                            depth=depth_m,
                            ob_mask=object_mask,
                            iteration=args.est_refine_iter,
                        )
                        center_pose = pose @ np.linalg.inv(estimator_entry['to_origin'])
                        pose_bbox_xyxy = compute_projected_bbox_xyxy(
                            cam_K_runtime,
                            center_pose,
                            estimator_entry['bbox_3d'],
                            bgr.shape,
                            pad_px=4.0,
                        )
                        coarse_bbox_xyxy = compute_center_diameter_bbox_xyxy(
                            cam_K_runtime,
                            center_pose,
                            estimator_entry['estimator'].diameter,
                            bgr.shape,
                            scale=1.15,
                            pad_px=4.0,
                        )
                        if not is_pose_bbox_consistent(
                            reference_bbox_xyxy=detection['bbox'],
                            projected_bbox_xyxy=pose_bbox_xyxy,
                            min_iou=INIT_POSE_MIN_IOU,
                            max_center_ratio=INIT_POSE_MAX_CENTER_RATIO,
                        ):
                            estimator_entry['estimator'].pose_last = None
                            init_iou = compute_bbox_iou_xyxy(detection['bbox'], pose_bbox_xyxy)
                            init_center_ratio = compute_bbox_center_distance_ratio(detection['bbox'], pose_bbox_xyxy)
                            print(
                                f'初始化拒绝: {part_name} pose-box mismatch '
                                f'iou={init_iou:.3f} '
                                f'center_ratio={init_center_ratio:.3f}'
                            )
                            continue
                        tracked_bbox = pose_bbox_xyxy
                        if tracked_bbox is None:
                            tracked_bbox = coarse_bbox_xyxy
                        if tracked_bbox is None:
                            tracked_bbox = detection['bbox']
                        tracked_objects[part_name] = {
                            'center_pose': center_pose,
                            'bbox_xyxy': tracked_bbox,
                            'pose_bbox_xyxy': pose_bbox_xyxy,
                            'coarse_bbox_xyxy': coarse_bbox_xyxy,
                            'object_mask': np.asarray(object_mask, dtype=bool),
                            'score': detection['score'],
                            'track_window_xyxy': None,
                        }
                        print(f'初始化成功: {part_name} conf={detection["score"]:.3f}')
                    except Exception as exc:
                        estimator_map[part_name]['estimator'].pose_last = None
                        print(f'初始化失败: {part_name}: {exc}')

            track_time = 0.0
            if tracked_objects:
                track_start = time.perf_counter()
                full_tracking_inputs = None
                failed_parts = []
                for part_name in target_part_names:
                    if part_name not in tracked_objects:
                        continue
                    estimator_entry = estimator_map[part_name]
                    try:
                        preprocess_start = time.perf_counter()
                        tracked = tracked_objects[part_name]
                        rgb_input = rgb
                        depth_input = depth_m
                        cam_K_input = cam_K_runtime
                        track_window_xyxy = None
                        if args.track_roi == 'pose':
                            projected_bbox = compute_projected_bbox_xyxy(
                                cam_K_runtime,
                                tracked['center_pose'],
                                estimator_entry['bbox_3d'],
                                bgr.shape,
                                pad_px=8.0,
                            )
                            if projected_bbox is None:
                                projected_bbox = compute_center_diameter_bbox_xyxy(
                                    cam_K_runtime,
                                    tracked['center_pose'],
                                    estimator_entry['estimator'].diameter,
                                    bgr.shape,
                                    scale=1.20,
                                    pad_px=8.0,
                                )
                            coarse_projected_bbox = compute_center_diameter_bbox_xyxy(
                                cam_K_runtime,
                                tracked['center_pose'],
                                estimator_entry['estimator'].diameter,
                                bgr.shape,
                                scale=1.20,
                                pad_px=8.0,
                            )
                            if projected_bbox is not None:
                                tracked['bbox_xyxy'] = projected_bbox
                            tracked['coarse_bbox_xyxy'] = coarse_projected_bbox
                            tracked['pose_bbox_xyxy'] = projected_bbox
                            if projected_bbox is not None:
                                track_window_xyxy = build_tracking_roi_xyxy(
                                    bgr.shape,
                                    projected_bbox_xyxy=projected_bbox,
                                    scale=args.track_roi_scale,
                                    min_size=args.track_roi_min_size,
                                    max_size=args.track_roi_max_size,
                                    pad_px=args.track_roi_pad_px,
                                )
                        if track_window_xyxy is not None:
                            rgb_input, depth_input, cam_K_input = crop_image_and_adjust_K(
                                rgb=rgb,
                                depth_m=depth_m,
                                cam_K=cam_K_runtime,
                                roi_xyxy=track_window_xyxy,
                            )
                            depth_tensor, xyz_map = preprocess_depth_for_tracking(
                                depth_m=depth_input,
                                K_torch=torch.as_tensor(cam_K_input, dtype=torch.float, device='cuda')[None],
                                mode=args.depth_filter,
                            )
                            if args.profile_runtime and torch.cuda.is_available():
                                torch.cuda.synchronize()
                            rgb_tensor = torch.as_tensor(rgb_input, device='cuda', dtype=torch.float)
                            tracked['track_window_xyxy'] = track_window_xyxy
                            roi_h, roi_w = rgb_input.shape[:2]
                            part_roi_sizes[part_name] = f'{roi_w}x{roi_h}'
                        else:
                            if full_tracking_inputs is None:
                                depth_tensor, xyz_map = preprocess_depth_for_tracking(
                                    depth_m=depth_m,
                                    K_torch=torch.as_tensor(cam_K_runtime, dtype=torch.float, device='cuda')[None],
                                    mode=args.depth_filter,
                                )
                                if args.profile_runtime and torch.cuda.is_available():
                                    torch.cuda.synchronize()
                                rgb_tensor = torch.as_tensor(rgb, device='cuda', dtype=torch.float)
                                full_tracking_inputs = (rgb_tensor, depth_tensor, xyz_map)
                            else:
                                rgb_tensor, depth_tensor, xyz_map = full_tracking_inputs
                            cam_K_input = cam_K_runtime
                            tracked['track_window_xyxy'] = None
                            part_roi_sizes[part_name] = 'full'
                        preprocess_time += time.perf_counter() - preprocess_start
                        part_track_start = time.perf_counter()
                        mesh_pose = fast_track_mesh_pose(
                            estimator=estimator_entry['estimator'],
                            rgb=rgb_tensor,
                            depth_tensor=depth_tensor,
                            cam_K=cam_K_input,
                            xyz_map=xyz_map,
                            iteration=args.track_refine_iter,
                        )
                        center_pose = mesh_pose @ np.linalg.inv(estimator_entry['to_origin'])
                        if args.profile_runtime and torch.cuda.is_available():
                            torch.cuda.synchronize()
                        tracked['center_pose'] = center_pose
                        projected_bbox = compute_projected_bbox_xyxy(
                            cam_K_runtime,
                            center_pose,
                            estimator_entry['bbox_3d'],
                            bgr.shape,
                            pad_px=4.0,
                        )
                        coarse_projected_bbox = compute_center_diameter_bbox_xyxy(
                            cam_K_runtime,
                            center_pose,
                            estimator_entry['estimator'].diameter,
                            bgr.shape,
                            scale=1.15,
                            pad_px=4.0,
                        )
                        tracked['pose_bbox_xyxy'] = projected_bbox
                        tracked['coarse_bbox_xyxy'] = coarse_projected_bbox
                        if projected_bbox is not None:
                            tracked['bbox_xyxy'] = projected_bbox
                        elif coarse_projected_bbox is not None:
                            tracked['bbox_xyxy'] = coarse_projected_bbox
                        part_track_times[part_name] = time.perf_counter() - part_track_start
                    except Exception as exc:
                        estimator_entry['estimator'].pose_last = None
                        failed_parts.append(part_name)
                        print(f'跟踪失败: {part_name}: {exc}')
                for part_name in failed_parts:
                    tracked_objects.pop(part_name, None)
                track_time = time.perf_counter() - track_start
                instant_fps = 1.0 / max(track_time, 1e-6)
                fps_ema = instant_fps if fps_ema is None else (0.85 * fps_ema + 0.15 * instant_fps)

            draw_start = time.perf_counter()
            if args.show_masks:
                display = draw_mask_overlays(display, tracked_objects, args.mask_alpha)
            if args.show_pose_render:
                display = draw_pose_render_overlay(
                    display,
                    tracked_objects=tracked_objects,
                    estimator_map=estimator_map,
                    cam_K=cam_K_runtime,
                    render_alpha=args.pose_render_alpha,
                    contour_thickness=args.pose_contour_thickness,
                )
            if args.show_pose_mask_overlay:
                display = draw_pose_mask_overlay(
                    display,
                    tracked_objects=tracked_objects,
                    estimator_map=estimator_map,
                    cam_K=cam_K_runtime,
                    pose_fill_alpha=args.pose_fill_alpha,
                    contour_thickness=args.pose_contour_thickness,
                )
            if args.show_tracked_boxes:
                display = draw_tracked_boxes(display, tracked_objects)
            if args.show_detection_boxes:
                display = draw_detection_boxes(display, latest_detections, tracked_objects)
            if args.draw_pose != 'none':
                for part_name in target_part_names:
                    tracked = tracked_objects.get(part_name)
                    if tracked is None:
                        continue
                    estimator_entry = estimator_map[part_name]
                    part_color = get_part_color(part_name)
                    display, pose_bbox_xyxy_drawn, drawn_edges, pose_draw_reason = draw_pose_overlay(
                        display,
                        cam_K_runtime,
                        tracked['center_pose'],
                        estimator_entry['bbox_3d'],
                        args.draw_pose,
                        line_color=part_color,
                    )
                    if pose_bbox_xyxy_drawn is not None:
                        tracked['pose_bbox_xyxy'] = pose_bbox_xyxy_drawn
                        tracked['bbox_xyxy'] = pose_bbox_xyxy_drawn
                    elif DRAW_POSE_DEBUG and args.draw_pose in {'box', 'box_axis'}:
                        last_log_time = draw_debug_last_log_time.get(part_name, 0.0)
                        if now - last_log_time >= DRAW_POSE_DEBUG_INTERVAL_SEC:
                            print(
                                f'[draw_pose] skip {part_name} '
                                f'reason={pose_draw_reason} '
                                f'track_bbox={format_bbox_xyxy_debug(tracked.get("bbox_xyxy"))} '
                                f'pose_bbox={format_bbox_xyxy_debug(tracked.get("pose_bbox_xyxy"))} '
                                f'coarse_bbox={format_bbox_xyxy_debug(tracked.get("coarse_bbox_xyxy"))}'
                            )
                            draw_debug_last_log_time[part_name] = now
                    if drawn_edges > 0:
                        display = draw_pose_name(display, cam_K_runtime, tracked['center_pose'], part_name)
            if args.show_pose_mask_overlay:
                display = draw_pose_mask_iou_labels(display, tracked_objects)
            draw_time = time.perf_counter() - draw_start
            pipeline_total_ms = (
                packet.color_decode_ms +
                packet.depth_align_ms +
                detect_time * 1000.0 +
                preprocess_time * 1000.0 +
                track_time * 1000.0 +
                draw_time * 1000.0
            )

            pose_lines = []
            for part_name in target_part_names:
                tracked = tracked_objects.get(part_name)
                if tracked is None:
                    continue
                pose_to_print = tracked['center_pose']
                if frame_name == 'base' and base_camera_transform is not None:
                    pose_to_print = base_camera_transform @ pose_to_print
                pose_lines.append(format_xyz_line(part_name, pose_to_print))

            state = 'TRACKING' if tracked_objects else 'SEARCHING'
            status_lines.append(f'state={state} tracked={len(tracked_objects)}/{len(target_part_names)} frame={frame_name}')
            frame_age_ms = None
            if packet.system_timestamp_ns > 0:
                frame_age_ms = max((time.perf_counter_ns() - packet.system_timestamp_ns) / 1e6, 0.0)
            if fps_ema is not None:
                status_lines.append(
                    f'fps={fps_ema:.2f} track={track_time * 1000.0:.1f}ms pipe={pipeline_total_ms:.1f}ms frame_age={0.0 if frame_age_ms is None else frame_age_ms:.1f}ms filter={args.depth_filter} roi={args.track_roi}'
                )
            for line in pose_lines:
                status_lines.append(line)

            if pose_lines and now - last_console_time >= args.console_interval_sec:
                for line in pose_lines:
                    print(line)
                last_console_time = now
            if socket_sender is not None and pose_lines and now - last_socket_send_time >= args.socket_send_interval_sec:
                socket_sender.send_text('\n'.join(pose_lines) + '\n')
                last_socket_send_time = now

            if args.dump_pose_part_name.strip() and not pose_dump_done:
                dump_part_name = args.dump_pose_part_name.strip()
                if dump_part_name.casefold() == 'all':
                    should_dump_all = bool(tracked_objects)
                    if args.dump_pose_require_all_targets:
                        should_dump_all = len(tracked_objects) == len(target_part_names)
                    if should_dump_all:
                        pose_dump_payload = build_pose_payload(
                            {
                                part_name: tracked_objects[part_name]['center_pose']
                                for part_name in target_part_names
                                if part_name in tracked_objects
                            },
                            base_camera_transform=base_camera_transform,
                            send_pose_frame=frame_name,
                        )
                        if args.dump_pose_include_score:
                            pose_dump_payload = {
                                "poses": pose_dump_payload,
                                "scores": {
                                    part_name: float(tracked_objects[part_name].get('score', 0.0))
                                    for part_name in target_part_names
                                    if part_name in tracked_objects
                                },
                            }
                        if args.dump_pose_snapshot_path.strip():
                            vis_to_save = overlay_status(display, status_lines)
                            vis_to_save = maybe_resize_preview(vis_to_save, args.preview_scale)
                            os.makedirs(os.path.dirname(args.dump_pose_snapshot_path) or '.', exist_ok=True)
                            cv2.imwrite(args.dump_pose_snapshot_path, vis_to_save)
                        print('[pose_dump_json]')
                        print(json.dumps(pose_dump_payload, ensure_ascii=False, sort_keys=True))
                        pose_dump_done = True
                        if args.exit_after_pose_dump:
                            break
                else:
                    tracked = tracked_objects.get(dump_part_name)
                    if tracked is not None:
                        pose_dump_payload = build_pose_payload(
                            {dump_part_name: tracked['center_pose']},
                            base_camera_transform=base_camera_transform,
                            send_pose_frame=frame_name,
                        )
                        if args.dump_pose_include_score:
                            pose_dump_payload = {
                                "poses": pose_dump_payload,
                                "scores": {
                                    dump_part_name: float(tracked.get('score', 0.0))
                                },
                            }
                        if args.dump_pose_snapshot_path.strip():
                            vis_to_save = overlay_status(display, status_lines)
                            vis_to_save = maybe_resize_preview(vis_to_save, args.preview_scale)
                            os.makedirs(os.path.dirname(args.dump_pose_snapshot_path) or '.', exist_ok=True)
                            cv2.imwrite(args.dump_pose_snapshot_path, vis_to_save)
                        print('[pose_dump_json]')
                        print(json.dumps(pose_dump_payload, ensure_ascii=False, sort_keys=True))
                        pose_dump_done = True
                        if args.exit_after_pose_dump:
                            break

            if args.profile_runtime and now - last_profile_time >= 1.0:
                part_cost = ', '.join(
                    f'{name}:{cost * 1000.0:.1f}ms' for name, cost in sorted(part_track_times.items())
                ) or 'none'
                roi_cost = ', '.join(
                    f'{name}:{size}' for name, size in sorted(part_roi_sizes.items())
                ) or 'none'
                print(
                    '[profile] '
                    f'decode={packet.color_decode_ms:.1f}ms '
                    f'align={packet.depth_align_ms:.1f}ms '
                    f'detect={detect_time * 1000.0:.1f}ms '
                    f'preprocess={preprocess_time * 1000.0:.1f}ms '
                    f'track_total={track_time * 1000.0:.1f}ms '
                    f'draw={draw_time * 1000.0:.1f}ms '
                    f'pipe_total={pipeline_total_ms:.1f}ms '
                    f'frame_age={0.0 if frame_age_ms is None else frame_age_ms:.1f}ms '
                    f'parts={part_cost} '
                    f'roi={roi_cost}'
                )
                last_profile_time = now

            if not args.no_window:
                vis = overlay_status(display, status_lines)
                vis = maybe_resize_preview(vis, args.preview_scale)
                cv2.imshow('FoundationPose Low Latency', vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    latest_detections = {}
                    tracked_objects = {}
                    fps_ema = None
                    for estimator_entry in estimator_map.values():
                        estimator_entry['estimator'].pose_last = None
                    print('已清空跟踪状态，重新检测')
    finally:
        if socket_sender is not None:
            socket_sender.close()
        if frame_grabber is not None:
            frame_grabber.stop()
        try:
            k4a.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
