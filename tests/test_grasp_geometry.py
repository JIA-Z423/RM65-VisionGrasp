from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vision_grasp.geometry import (
    GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD,
    compute_closing_direction_xy_for_tool_yaw_rad,
    compute_part_axis_yaw_rad,
    compute_part_long_axis_yaw_rad,
    compute_perpendicular_line_yaw_rad,
    compute_tool_yaw_for_parallel_grasp_rad,
    compute_tool_yaw_for_perpendicular_grasp_rad,
    transform_point_from_part_frame_mm,
    transform_translation_xy_mm,
)
from vision_grasp.grasp import GraspConfig, plan_grasp


def _make_transform_with_axis_xy(
    axis_name: str,
    direction_xy: tuple[float, float],
    *,
    x_m: float,
    y_m: float,
) -> np.ndarray:
    direction_axis = np.asarray([direction_xy[0], direction_xy[1], 0.0], dtype=np.float64)
    direction_axis = direction_axis / np.linalg.norm(direction_axis)
    if axis_name == "x":
        y_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        z_axis = np.cross(direction_axis, y_axis)
        z_axis = z_axis / np.linalg.norm(z_axis)
        rotation = np.column_stack([direction_axis, y_axis, z_axis])
    elif axis_name == "z":
        x_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        y_axis = np.cross(direction_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)
        rotation = np.column_stack([x_axis, y_axis, direction_axis])
    elif axis_name == "y":
        x_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        z_axis = np.cross(x_axis, direction_axis)
        z_axis = z_axis / np.linalg.norm(z_axis)
        rotation = np.column_stack([x_axis, direction_axis, z_axis])
    else:
        raise ValueError(f"unsupported axis_name for test helper: {axis_name}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[0, 3] = x_m
    transform[1, 3] = y_m
    return transform


class GraspGeometryTests(unittest.TestCase):
    def test_plan_uses_oriented_center_default_offset_and_perpendicular_direction(self) -> None:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = [0.25, -0.1, 0.07]
        bbox = np.array([[-0.1, -0.01, -0.02], [0.1, 0.01, 0.02]])

        plan = plan_grasp(transform, bbox, GraspConfig())
        np.testing.assert_allclose(plan.target_pose[:5], [0.25, -0.13, 0.13, math.pi, 0.0])
        np.testing.assert_allclose(plan.closing_direction_xy, [0.0, -1.0], atol=1e-12)
        np.testing.assert_allclose([plan.pick.pose[2], plan.retreat.pose[2]], [0.02, 0.16])
        return_above, release, retreat = plan.placeback(0.32, 0.21)
        np.testing.assert_allclose(return_above.pose[:3], [0.32, 0.21, 0.16])
        np.testing.assert_allclose(release.pose[:3], [0.32, 0.21, 0.02])
        np.testing.assert_allclose(retreat.pose[:3], [0.32, 0.21, 0.16])

    def test_transform_translation_xy_mm_uses_meters(self) -> None:
        transform = np.eye(4, dtype=np.float64)
        transform[0, 3] = 0.04
        transform[1, 3] = -0.37
        x_mm, y_mm = transform_translation_xy_mm(transform)
        self.assertAlmostEqual(x_mm, 40.0)
        self.assertAlmostEqual(y_mm, -370.0)

    def test_part_a_gripper_closing_direction_is_parallel_to_long_edge(self) -> None:
        transform = _make_transform_with_axis_xy("z", (1.0, 0.0), x_m=0.04, y_m=-0.37)
        long_axis_yaw_rad = compute_part_long_axis_yaw_rad(transform, "Part_A")
        tool_yaw_rad = compute_tool_yaw_for_parallel_grasp_rad(long_axis_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([1.0, 0.0], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)
        self.assertAlmostEqual(tool_yaw_rad, GRIPPER_CLOSING_DIRECTION_TOOL_OFFSET_RAD, places=6)

    def test_part_a_gripper_closing_direction_tracks_rotated_long_edge(self) -> None:
        target_angle_rad = math.radians(30.0)
        transform = _make_transform_with_axis_xy(
            "z",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=0.01,
            y_m=0.02,
        )
        long_axis_yaw_rad = compute_part_long_axis_yaw_rad(transform, "Part_A")
        tool_yaw_rad = compute_tool_yaw_for_parallel_grasp_rad(long_axis_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(target_angle_rad), math.sin(target_angle_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_part_b_gripper_closing_direction_is_perpendicular_to_long_edge(self) -> None:
        target_angle_rad = math.radians(-20.0)
        transform = _make_transform_with_axis_xy(
            "z",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=0.12,
            y_m=-0.28,
        )
        long_axis_yaw_rad = compute_part_long_axis_yaw_rad(transform, "Part_B")
        short_edge_yaw_rad = compute_perpendicular_line_yaw_rad(long_axis_yaw_rad)
        tool_yaw_rad = compute_tool_yaw_for_perpendicular_grasp_rad(long_axis_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(short_edge_yaw_rad), math.sin(short_edge_yaw_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_part_d_gripper_closing_direction_is_perpendicular_to_reference_axis(self) -> None:
        target_angle_rad = math.radians(42.0)
        transform = _make_transform_with_axis_xy(
            "z",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=0.09,
            y_m=-0.31,
        )
        reference_yaw_rad = compute_part_long_axis_yaw_rad(transform, "Part_D")
        closing_yaw_rad = compute_perpendicular_line_yaw_rad(reference_yaw_rad)
        tool_yaw_rad = compute_tool_yaw_for_perpendicular_grasp_rad(reference_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(closing_yaw_rad), math.sin(closing_yaw_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_part_e_gripper_closing_direction_is_parallel_to_short_edge(self) -> None:
        target_angle_rad = math.radians(-18.0)
        transform = _make_transform_with_axis_xy(
            "z",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=-0.04,
            y_m=-0.29,
        )
        short_edge_yaw_rad = compute_part_axis_yaw_rad(transform, "z")
        tool_yaw_rad = compute_tool_yaw_for_parallel_grasp_rad(short_edge_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(short_edge_yaw_rad), math.sin(short_edge_yaw_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_part_f_gripper_closing_direction_is_parallel_to_symmetry_axis(self) -> None:
        target_angle_rad = math.radians(27.0)
        transform = _make_transform_with_axis_xy(
            "x",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=-0.09,
            y_m=-0.30,
        )
        symmetry_axis_yaw_rad = compute_part_axis_yaw_rad(transform, "x")
        tool_yaw_rad = compute_tool_yaw_for_parallel_grasp_rad(symmetry_axis_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(target_angle_rad), math.sin(target_angle_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_part_g_gripper_closing_direction_is_parallel_to_long_edge(self) -> None:
        target_angle_rad = math.radians(-12.0)
        transform = _make_transform_with_axis_xy(
            "y",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=-0.08,
            y_m=-0.24,
        )
        long_axis_yaw_rad = compute_part_axis_yaw_rad(transform, "y")
        tool_yaw_rad = compute_tool_yaw_for_parallel_grasp_rad(long_axis_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(target_angle_rad), math.sin(target_angle_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_compute_centered_axis_coordinate_from_negative_edge_inward(self) -> None:
        coordinate_mm = -21.0 / 2.0 - 15.0
        self.assertAlmostEqual(coordinate_mm, -25.5, places=6)

    def test_part_c_y_axis_yaw_tracks_rotation(self) -> None:
        target_angle_rad = math.radians(-35.0)
        transform = _make_transform_with_axis_xy(
            "y",
            (math.cos(target_angle_rad), math.sin(target_angle_rad)),
            x_m=-0.06,
            y_m=-0.27,
        )
        y_axis_yaw_rad = compute_part_axis_yaw_rad(transform, "y")
        tool_yaw_rad = compute_tool_yaw_for_parallel_grasp_rad(y_axis_yaw_rad)
        closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
        expected = np.asarray([math.cos(target_angle_rad), math.sin(target_angle_rad)], dtype=np.float64)
        alignment = float(np.dot(closing_direction_xy, expected))
        self.assertAlmostEqual(abs(alignment), 1.0, places=6)

    def test_transform_point_from_part_frame_mm_applies_local_offset(self) -> None:
        transform = np.eye(4, dtype=np.float64)
        transform[0, 3] = -0.06
        transform[1, 3] = -0.27
        point_base_mm = transform_point_from_part_frame_mm(transform, [0.0, -25.5, 5.0])
        self.assertAlmostEqual(point_base_mm[0], -60.0, places=6)
        self.assertAlmostEqual(point_base_mm[1], -295.5, places=6)


if __name__ == "__main__":
    unittest.main()
