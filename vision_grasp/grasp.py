"""Plan a top-down grasp from an oriented CAD box in the RM65 Base frame."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .geometry import (
    GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_DEG,
    build_vertical_down_pose,
    compute_closing_direction_xy_for_tool_yaw_rad,
    compute_tool_yaw_for_perpendicular_grasp_rad,
    compute_xy_major_axis_yaw_from_bbox,
    transform_translation_xy_mm,
)


@dataclass(frozen=True)
class GraspConfig:
    approach_z_mm: float = 130.0
    pick_z_mm: float = 20.0
    retreat_z_mm: float = 160.0
    offset_x_mm: float = 0.0
    offset_y_mm: float = -30.0
    closing_direction_tool_deg: float = GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_DEG

    def __post_init__(self) -> None:
        values = (
            self.approach_z_mm, self.pick_z_mm, self.retreat_z_mm,
            self.offset_x_mm, self.offset_y_mm, self.closing_direction_tool_deg,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("抓取参数必须是有限数值")
        if self.pick_z_mm >= min(self.approach_z_mm, self.retreat_z_mm):
            raise ValueError("pick_z_mm 必须低于 approach_z_mm 和 retreat_z_mm")


@dataclass(frozen=True)
class MotionStep:
    name: str
    motion: str
    speed: int
    pose: list[float]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "motion": self.motion,
            "speed": self.speed,
            "pose_m_rad": self.pose,
        }


@dataclass(frozen=True)
class GraspPlan:
    approach: MotionStep
    pick: MotionStep
    retreat: MotionStep
    bbox_3d: np.ndarray
    box_center_xy_mm: tuple[float, float]
    grasp_center_xy_mm: tuple[float, float]
    major_axis_yaw_rad: float
    closing_direction_xy: np.ndarray

    @property
    def target_pose(self) -> list[float]:
        return self.approach.pose

    def to_dict(self, *, approach_only: bool = False) -> dict:
        steps = [self.approach.to_dict()]
        if not approach_only:
            steps.extend([
                {"action": "open"},
                self.pick.to_dict(),
                {"action": "close_until_object_detected"},
                self.retreat.to_dict(),
                {
                    "action": "place_at_start_xy",
                    "release_z_mm": self.pick.pose[2] * 1000.0,
                    "retreat_z_mm": self.retreat.pose[2] * 1000.0,
                },
            ])
        return {
            "bbox_3d_local_m": self.bbox_3d.tolist(),
            "box_center_xy_mm": self.box_center_xy_mm,
            "grasp_center_xy_mm": self.grasp_center_xy_mm,
            "xy_major_axis_yaw_deg": math.degrees(self.major_axis_yaw_rad),
            "tool_yaw_deg": math.degrees(self.target_pose[5]),
            "gripper_closing_direction_base_xy": self.closing_direction_xy.tolist(),
            "sequence": steps,
        }

    def placeback(self, x_m: float, y_m: float) -> tuple[MotionStep, MotionStep, MotionStep]:
        """Resolve the release stages at the arm's XY recorded before motion."""
        if not math.isfinite(x_m) or not math.isfinite(y_m):
            raise ValueError("机械臂起始 XY 必须是有限数值")
        above_pose = [x_m, y_m, *self.retreat.pose[2:]]
        release_pose = [x_m, y_m, *self.pick.pose[2:]]
        return (
            replace(self.approach, name="step4_move_back_to_start_xy", pose=above_pose),
            replace(self.pick, name="step5_down_to_release_z", pose=release_pose),
            replace(self.retreat, name="step6_back_to_release_retreat_z", pose=above_pose),
        )


def plan_grasp(
    T_base_box: np.ndarray,
    bbox_3d: np.ndarray,
    config: GraspConfig,
    *,
    motion: str = "movej_p",
    speed: int = 30,
) -> GraspPlan:
    """Use the oriented box pose and its centered (min, max) corners in metres."""
    T_base_box = np.asarray(T_base_box, dtype=np.float64)
    if T_base_box.shape != (4, 4) or not np.isfinite(T_base_box).all():
        raise ValueError("T_base_box 必须是有限的 4×4 变换矩阵")
    rotation = T_base_box[:3, :3]
    if (
        not np.allclose(T_base_box[3], [0.0, 0.0, 0.0, 1.0])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)
    ):
        raise ValueError("T_base_box 必须是有效的刚体变换")
    bbox_3d = np.asarray(bbox_3d, dtype=np.float64)
    if bbox_3d.shape != (2, 3) or not np.isfinite(bbox_3d).all() or np.any(bbox_3d[0] >= bbox_3d[1]):
        raise ValueError("bbox_3d 必须包含有效的局部包围盒最小、最大坐标")
    if motion not in {"movej_p", "movel"} or not 1 <= speed <= 100:
        raise ValueError("抓取动作须为 movej_p 或 movel，速度范围为 1–100")

    raw_x, raw_y = transform_translation_xy_mm(T_base_box)
    x_mm = raw_x + config.offset_x_mm
    y_mm = raw_y + config.offset_y_mm
    major_axis_yaw = compute_xy_major_axis_yaw_from_bbox(T_base_box, bbox_3d)
    closing_offset = math.radians(config.closing_direction_tool_deg)
    tool_yaw = compute_tool_yaw_for_perpendicular_grasp_rad(major_axis_yaw, closing_offset)
    closing_direction = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw, closing_offset)

    approach_pose = build_vertical_down_pose(x_mm, y_mm, config.approach_z_mm, tool_yaw)
    pick_pose = build_vertical_down_pose(x_mm, y_mm, config.pick_z_mm, tool_yaw)
    retreat_pose = build_vertical_down_pose(x_mm, y_mm, config.retreat_z_mm, tool_yaw)
    linear_speed = max(5, min(speed, 20))
    return GraspPlan(
        approach=MotionStep("step1_above_target", motion, speed, approach_pose),
        pick=MotionStep("step2_down_to_pick_z", "movel", linear_speed, pick_pose),
        retreat=MotionStep("step3_back_to_retreat_z", "movel", linear_speed, retreat_pose),
        bbox_3d=bbox_3d,
        box_center_xy_mm=(raw_x, raw_y),
        grasp_center_xy_mm=(x_mm, y_mm),
        major_axis_yaw_rad=major_axis_yaw,
        closing_direction_xy=closing_direction,
    )
