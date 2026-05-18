from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


PART_LONG_AXIS_MODEL_AXIS = {
    "Part_A": "z",
    "Part_B": "z",
    "Part_D": "z",
}

# Based on the latest manual teach confirmation above Part_A, the gripper
# closing direction is closer to +31.3 deg in the tool XY plane, not +45 deg.
GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD = math.radians(31.321525451876802)
GRIPPER_CLOSING_DIRECTION_TOOL_XY = np.array(
    [
        math.cos(GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD),
        math.sin(GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD),
    ],
    dtype=np.float64,
)


def normalize_angle_rad(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def canonicalize_parallel_line_angle_rad(angle_rad: float) -> float:
    angle_rad = normalize_angle_rad(angle_rad)
    if angle_rad >= math.pi / 2.0:
        angle_rad -= math.pi
    if angle_rad < -math.pi / 2.0:
        angle_rad += math.pi
    return angle_rad


def _as_transform4x4(value: Any, *, field_name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4):
        raise ValueError(f"{field_name} 必须是 4x4 变换矩阵，实际得到 {array.shape}")
    return array


def parse_pose_payload_text(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"位姿 JSON 解析失败: {exc}") from exc


def load_pose_payload(
    *,
    pose_json_text: str | None = None,
    pose_json_file: str | None = None,
    stdin_text: str | None = None,
) -> Any | None:
    if pose_json_text:
        return parse_pose_payload_text(pose_json_text)
    if pose_json_file:
        return parse_pose_payload_text(Path(pose_json_file).read_text(encoding="utf-8"))
    if stdin_text and stdin_text.strip():
        return parse_pose_payload_text(stdin_text)
    return None


def extract_part_transform_from_payload(payload: Any, part_name: str) -> np.ndarray:
    if isinstance(payload, dict):
        if "base" in payload and isinstance(payload["base"], dict):
            payload = payload["base"]
        if part_name in payload:
            return _as_transform4x4(payload[part_name], field_name=f"{part_name} transform")
        available = sorted(str(key) for key in payload.keys())
        raise ValueError(f"位姿载荷里找不到 {part_name}，可用键: {available}")
    return _as_transform4x4(payload, field_name="pose payload")


def model_axis_name_to_index(axis_name: str) -> int:
    mapping = {"x": 0, "y": 1, "z": 2}
    try:
        return mapping[axis_name.lower()]
    except KeyError as exc:
        raise ValueError(f"不支持的模型轴: {axis_name}") from exc


def transform_translation_xy_mm(transform: Any) -> tuple[float, float]:
    matrix = _as_transform4x4(transform, field_name="transform")
    return float(matrix[0, 3] * 1000.0), float(matrix[1, 3] * 1000.0)


def project_model_axis_to_base_xy(transform: Any, axis_name: str) -> np.ndarray:
    matrix = _as_transform4x4(transform, field_name="transform")
    axis_index = model_axis_name_to_index(axis_name)
    direction_base = matrix[:3, axis_index]
    direction_xy = np.asarray(direction_base[:2], dtype=np.float64)
    norm = float(np.linalg.norm(direction_xy))
    if norm < 1e-6:
        raise ValueError(f"模型 {axis_name} 轴在 base 的 XY 投影过小，无法确定平面抓取方向")
    return direction_xy / norm


def compute_parallel_line_yaw_from_xy(direction_xy: Any) -> float:
    vector = np.asarray(direction_xy, dtype=np.float64).reshape(2)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        raise ValueError("direction_xy 过小，无法求平面角度")
    vector = vector / norm
    return canonicalize_parallel_line_angle_rad(math.atan2(float(vector[1]), float(vector[0])))


def compute_part_long_axis_yaw_rad(transform: Any, part_name: str) -> float:
    if part_name not in PART_LONG_AXIS_MODEL_AXIS:
        raise ValueError(f"当前未配置 {part_name} 的长边轴")
    direction_xy = project_model_axis_to_base_xy(transform, PART_LONG_AXIS_MODEL_AXIS[part_name])
    return compute_parallel_line_yaw_from_xy(direction_xy)


def compute_part_axis_yaw_rad(transform: Any, axis_name: str) -> float:
    direction_xy = project_model_axis_to_base_xy(transform, axis_name)
    return compute_parallel_line_yaw_from_xy(direction_xy)


def compute_perpendicular_line_yaw_rad(reference_yaw_rad: float) -> float:
    return canonicalize_parallel_line_angle_rad(float(reference_yaw_rad) + math.pi / 2.0)


def compute_tool_yaw_for_parallel_grasp_rad(part_long_axis_yaw_rad: float) -> float:
    return normalize_angle_rad(float(part_long_axis_yaw_rad) + GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD)


def compute_tool_yaw_for_perpendicular_grasp_rad(reference_yaw_rad: float) -> float:
    closing_direction_yaw_rad = compute_perpendicular_line_yaw_rad(reference_yaw_rad)
    return compute_tool_yaw_for_parallel_grasp_rad(closing_direction_yaw_rad)


def compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad: float) -> np.ndarray:
    angle = normalize_angle_rad(float(tool_yaw_rad) - GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD)
    return np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)


def build_vertical_down_pose(x_mm: float, y_mm: float, z_mm: float, tool_yaw_rad: float) -> list[float]:
    return [
        float(x_mm) / 1000.0,
        float(y_mm) / 1000.0,
        float(z_mm) / 1000.0,
        math.pi,
        0.0,
        normalize_angle_rad(float(tool_yaw_rad)),
    ]


def vector_xy_to_angle_deg(direction_xy: Any) -> float:
    return math.degrees(compute_parallel_line_yaw_from_xy(direction_xy))


def compute_centered_axis_coordinate_from_edge_inward_mm(
    extent_mm: float,
    inward_distance_mm: float,
    *,
    edge: str = "negative",
) -> float:
    extent_mm = float(extent_mm)
    inward_distance_mm = float(inward_distance_mm)
    if extent_mm <= 0:
        raise ValueError(f"extent_mm 必须为正数，当前得到 {extent_mm}")
    if not (0.0 <= inward_distance_mm <= extent_mm):
        raise ValueError(
            f"inward_distance_mm 必须落在 [0, extent_mm] 内，当前得到 {inward_distance_mm}，extent={extent_mm}"
        )
    half_extent_mm = extent_mm / 2.0
    edge_normalized = edge.strip().lower()
    if edge_normalized == "negative":
        return -half_extent_mm + inward_distance_mm
    if edge_normalized == "positive":
        return half_extent_mm - inward_distance_mm
    raise ValueError(f"edge 只支持 'negative' 或 'positive'，当前得到 {edge}")


def transform_point_from_part_frame_mm(transform: Any, point_xyz_mm: Any) -> np.ndarray:
    matrix = _as_transform4x4(transform, field_name="transform")
    point_xyz_mm = np.asarray(point_xyz_mm, dtype=np.float64).reshape(3)
    point_h = np.ones(4, dtype=np.float64)
    point_h[:3] = point_xyz_mm / 1000.0
    point_base = matrix @ point_h
    return np.asarray(point_base[:3] * 1000.0, dtype=np.float64)


def build_bbox_3d_from_obj(obj_path: str, *, scale_to_meters: float = 1e-3) -> np.ndarray:
    mesh = trimesh.load(obj_path, force="mesh")
    mesh.apply_scale(float(scale_to_meters))
    _, extents = trimesh.bounds.oriented_bounds(mesh)
    return np.stack([-extents / 2.0, extents / 2.0], axis=0).reshape(2, 3).astype(np.float64)


def build_bbox_3d_corners(bbox_3d: Any) -> np.ndarray:
    bbox_3d = np.asarray(bbox_3d, dtype=np.float64)
    if bbox_3d.shape != (2, 3):
        raise ValueError(f"bbox_3d 必须是 (2,3)，当前得到 {bbox_3d.shape}")
    mins = bbox_3d[0]
    maxs = bbox_3d[1]
    corners = np.asarray(
        [
            [mins[0], mins[1], mins[2]],
            [mins[0], mins[1], maxs[2]],
            [mins[0], maxs[1], mins[2]],
            [mins[0], maxs[1], maxs[2]],
            [maxs[0], mins[1], mins[2]],
            [maxs[0], mins[1], maxs[2]],
            [maxs[0], maxs[1], mins[2]],
            [maxs[0], maxs[1], maxs[2]],
        ],
        dtype=np.float64,
    )
    return corners


def compute_xy_major_axis_yaw_from_bbox(transform: Any, bbox_3d: Any) -> float:
    matrix = _as_transform4x4(transform, field_name="transform")
    corners_local = build_bbox_3d_corners(bbox_3d)
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    corners_base = corners_local @ rotation.T + translation.reshape(1, 3)
    xy = np.asarray(corners_base[:, :2], dtype=np.float64)
    xy_centered = xy - xy.mean(axis=0, keepdims=True)
    cov = xy_centered.T @ xy_centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_axis_xy = eigvecs[:, int(np.argmax(eigvals))]
    if float(np.linalg.norm(major_axis_xy)) < 1e-9:
        raise ValueError("bbox 在 XY 平面内退化，无法估计主轴方向")
    return compute_parallel_line_yaw_from_xy(major_axis_xy)


def compute_perpendicular_grasp_yaw_from_bbox(transform: Any, bbox_3d: Any) -> float:
    major_axis_yaw = compute_xy_major_axis_yaw_from_bbox(transform, bbox_3d)
    return compute_tool_yaw_for_perpendicular_grasp_rad(major_axis_yaw)
