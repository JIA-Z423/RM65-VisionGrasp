from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _as_float_array(value: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if shape is not None and array.shape != shape:
        raise ValueError(f"期望形状为 {shape}，实际得到 {array.shape}")
    return array


def normalize_quaternion_wxyz(quaternion_wxyz: Any) -> np.ndarray:
    quaternion = _as_float_array(quaternion_wxyz, (4,))
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("四元数范数过小，无法归一化")
    return quaternion / norm


def quaternion_to_rotation_matrix(quaternion_wxyz: Any) -> np.ndarray:
    w, x, y, z = normalize_quaternion_wxyz(quaternion_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quaternion_wxyz(rotation: Any) -> np.ndarray:
    rotation = _as_float_array(rotation, (3, 3))
    trace = float(np.trace(rotation))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.array([w, x, y, z], dtype=np.float64)
    return normalize_quaternion_wxyz(quaternion)


def euler_xyz_to_rotation_matrix(euler_xyz_rad: Any) -> np.ndarray:
    rx, ry, rz = _as_float_array(euler_xyz_rad, (3,))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rotation_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rotation_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rotation_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rotation_z @ rotation_y @ rotation_x


def make_transform(rotation: Any, translation: Any) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _as_float_array(rotation, (3, 3))
    transform[:3, 3] = _as_float_array(translation, (3,))
    return transform


def invert_transform(transform: Any) -> np.ndarray:
    transform = _as_float_array(transform, (4, 4))
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def compose_transform(left: Any, right: Any) -> np.ndarray:
    return _as_float_array(left, (4, 4)) @ _as_float_array(right, (4, 4))


def transform_to_pose_dict(transform: Any) -> dict[str, Any]:
    transform = _as_float_array(transform, (4, 4))
    quaternion = rotation_matrix_to_quaternion_wxyz(transform[:3, :3])
    translation = transform[:3, 3]
    return {
        "matrix4x4": ndarray_to_builtin(transform),
        "position_m": {
            "x": float(translation[0]),
            "y": float(translation[1]),
            "z": float(translation[2]),
        },
        "quaternion_wxyz": {
            "w": float(quaternion[0]),
            "x": float(quaternion[1]),
            "y": float(quaternion[2]),
            "z": float(quaternion[3]),
        },
    }


def rm65_record_to_base_gripper(record: dict[str, Any]) -> np.ndarray:
    pose = record.get("pose")
    if not isinstance(pose, dict):
        raise ValueError("RM65 记录缺少 pose 字段")
    position = pose.get("position_m")
    if not isinstance(position, dict):
        raise ValueError("RM65 记录缺少 pose.position_m 字段")
    translation = np.array([position["x"], position["y"], position["z"]], dtype=np.float64)
    quaternion = pose.get("quaternion")
    if isinstance(quaternion, dict):
        rotation = quaternion_to_rotation_matrix(
            [quaternion["w"], quaternion["x"], quaternion["y"], quaternion["z"]]
        )
    else:
        euler = pose.get("euler_rad")
        if not isinstance(euler, dict):
            raise ValueError("RM65 记录既没有 quaternion，也没有 euler_rad")
        rotation = euler_xyz_to_rotation_matrix([euler["rx"], euler["ry"], euler["rz"]])
    return make_transform(rotation, translation)


def ndarray_to_builtin(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): ndarray_to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [ndarray_to_builtin(item) for item in value]
    return value


def _load_json_or_yaml(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("当前环境未安装 PyYAML，无法读取 YAML 文件")
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    raise ValueError(f"暂不支持读取 {path.suffix} 文件")


def ensure_transform4x4(value: Any) -> np.ndarray:
    if isinstance(value, dict):
        for key in ("matrix4x4", "T_base_camera", "base_from_camera", "camera_to_base"):
            if key in value:
                return ensure_transform4x4(value[key])
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4):
        raise ValueError(f"期望 4x4 齐次矩阵，实际得到 {array.shape}")
    return array


def load_base_camera_transform(path_like: str | Path) -> np.ndarray:
    path = Path(path_like)
    document = _load_json_or_yaml(path)
    if isinstance(document, dict):
        if "selected_result" in document:
            return ensure_transform4x4(document["selected_result"])
        for key in (
            "T_base_camera",
            "base_from_camera",
            "camera_to_base",
            "result",
            "transform",
        ):
            if key in document:
                return ensure_transform4x4(document[key])
    return ensure_transform4x4(document)


def apply_base_camera_transform(base_camera_transform: Any, camera_pose: Any) -> np.ndarray:
    return compose_transform(base_camera_transform, camera_pose)


def build_pose_payload(
    camera_pose_map: dict[Any, Any],
    base_camera_transform: Any | None = None,
    send_pose_frame: str = "camera",
) -> dict[str, Any]:
    send_pose_frame = send_pose_frame.lower()
    if send_pose_frame not in {"camera", "base", "both"}:
        raise ValueError("send_pose_frame 只支持 camera / base / both")
    camera_payload = {str(key): ensure_transform4x4(value) for key, value in camera_pose_map.items()}
    if send_pose_frame == "camera":
        return ndarray_to_builtin(camera_payload)
    if base_camera_transform is None:
        raise ValueError("send_pose_frame 需要 base 或 both 时，必须提供 base_camera_transform")
    base_camera_transform = ensure_transform4x4(base_camera_transform)
    base_payload = {
        str(key): apply_base_camera_transform(base_camera_transform, value)
        for key, value in camera_payload.items()
    }
    if send_pose_frame == "base":
        return ndarray_to_builtin(base_payload)
    return ndarray_to_builtin({"camera": camera_payload, "base": base_payload})

