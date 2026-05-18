from __future__ import annotations

import importlib
from typing import Any, Iterable


def sdk_import_help_message() -> str:
    return (
        "未找到睿尔曼官方 Python SDK 绑定。"
        "请先在当前环境安装/配置官方二次开发包，并确保"
        " `from Robotic_Arm.rm_robot_interface import *` 可用。"
    )


def load_official_sdk_bindings() -> Any:
    try:
        return importlib.import_module("Robotic_Arm.rm_robot_interface")
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on deployment env
        raise RuntimeError(sdk_import_help_message()) from exc


def _enum_value(enum_owner: Any, member_name: str) -> Any:
    try:
        return getattr(enum_owner, member_name)
    except AttributeError as exc:
        raise ValueError(f"官方 SDK 中不存在枚举值 {member_name}") from exc


def _as_float_list(value: Any, *, field_name: str, allowed_lengths: set[int]) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} 必须是数组，当前得到 {type(value).__name__}")
    if len(value) not in allowed_lengths:
        raise ValueError(f"{field_name} 长度异常，期望 {sorted(allowed_lengths)}，实际 {len(value)}")
    result: list[float] = []
    for index, item in enumerate(value):
        if not isinstance(item, (int, float)):
            raise ValueError(f"{field_name}[{index}] 必须是数字")
        result.append(float(item))
    return result


def _mount_angle_document(mount_angle_deg: Iterable[float]) -> dict[str, float]:
    values = _as_float_list(mount_angle_deg, field_name="mount_angle_deg", allowed_lengths={3})
    return {
        "x": values[0],
        "y": values[1],
        "z": values[2],
    }


def _to_builtin_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _to_builtin_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _to_builtin_jsonable(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _to_builtin_jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


def resolve_pose_via_forward_kinematics(
    joint_deg: Iterable[float],
    *,
    arm_model_name: str = "RM_MODEL_RM_65_E",
    force_type_name: str = "RM_MODEL_RM_B_E",
    mount_angle_deg: Iterable[float] = (0.0, 0.0, 0.0),
    bindings: Any | None = None,
) -> dict[str, Any]:
    sdk = bindings or load_official_sdk_bindings()
    arm_model = _enum_value(sdk.rm_robot_arm_model_e, arm_model_name)
    force_type = _enum_value(sdk.rm_force_type_e, force_type_name)
    mount_angle = _mount_angle_document(mount_angle_deg)
    joint_deg_values = _as_float_list(joint_deg, field_name="joint_deg", allowed_lengths={6, 7})

    algo = sdk.Algo(arm_model, force_type)
    algo.rm_algo_set_angle(mount_angle["x"], mount_angle["y"], mount_angle["z"])

    pose_quat = _as_float_list(
        algo.rm_algo_forward_kinematics(joint_deg_values, 0),
        field_name="rm_algo_forward_kinematics(flag=0)",
        allowed_lengths={7},
    )
    pose_euler = _as_float_list(
        algo.rm_algo_forward_kinematics(joint_deg_values, 1),
        field_name="rm_algo_forward_kinematics(flag=1)",
        allowed_lengths={6},
    )

    algo_version = None
    if hasattr(algo, "rm_algo_version"):
        try:
            algo_version = _to_builtin_jsonable(algo.rm_algo_version())
        except Exception:  # pragma: no cover - best effort only
            algo_version = None

    return {
        "pose_source": "official_sdk_forward_kinematics",
        "pose": {
            "position_m": {
                "x": pose_quat[0],
                "y": pose_quat[1],
                "z": pose_quat[2],
            },
            "quaternion_wxyz": {
                "w": pose_quat[3],
                "x": pose_quat[4],
                "y": pose_quat[5],
                "z": pose_quat[6],
            },
            "euler_rad": {
                "rx": pose_euler[3],
                "ry": pose_euler[4],
                "rz": pose_euler[5],
            },
        },
        "robot_metadata": {
            "arm_model": arm_model_name,
            "force_type": force_type_name,
            "mount_angle_deg": mount_angle,
            "algo_version": algo_version,
        },
    }
