"""Pass a localized object to the future Revo1 grasp planner."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .revo1 import Revo1JointTargets
from .robot import CartesianPose


@dataclass(frozen=True)
class GraspObservation:
    """CAD and box poses in RM65 Base, with box-local bounds, all in metres."""

    target_name: str
    T_base_object: np.ndarray
    T_base_bbox: np.ndarray
    bbox_3d: np.ndarray


@dataclass(frozen=True)
class GraspPlan:
    observation: GraspObservation
    hand_joint_targets_deg: Revo1JointTargets = field(default_factory=Revo1JointTargets)
    tcp_pose_m_rad: CartesianPose | None = None
    arm_waypoints_m_rad: tuple[CartesianPose, ...] = ()


def plan_grasp(observation: GraspObservation) -> GraspPlan:
    """Keep the observation and leave the hand and arm targets unset."""
    return GraspPlan(observation)
