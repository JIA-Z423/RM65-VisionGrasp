"""RM65 SDK connection, state checks and inverse kinematics for proposed poses."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, cast

from handeye_calibration.rm65_official_sdk import load_official_sdk_bindings
from handeye_calibration.rm65_socket_client import (
    decode_current_arm_state,
    decode_current_tool_frame,
    decode_current_work_frame,
)


CartesianPose = tuple[float, float, float, float, float, float]
_THREAD_MODES = {
    "single": "RM_SINGLE_MODE_E",
    "dual": "RM_DUAL_MODE_E",
    "triple": "RM_TRIPLE_MODE_E",
}


@dataclass(frozen=True)
class RobotConfig:
    host: str | None = None
    port: int = 8080
    thread_mode: str = "triple"
    log_level: int = 3
    work_frame: str = "Base"
    tool_frame: str | None = None

    def __post_init__(self) -> None:
        if self.host is not None and (not isinstance(self.host, str) or not self.host.strip()):
            raise ValueError("robot.host 必须为控制器地址或 null")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("robot.port 必须在 1–65535 内")
        if not isinstance(self.thread_mode, str) or self.thread_mode not in _THREAD_MODES:
            raise ValueError("RM65 thread_mode 必须是 single、dual 或 triple")
        if type(self.log_level) is not int or not 0 <= self.log_level <= 3:
            raise ValueError("RM65 log_level 必须在 0–3 内")
        if not isinstance(self.work_frame, str) or not self.work_frame.strip():
            raise ValueError("robot.work_frame 必须是非空的坐标系名称")
        if self.tool_frame is not None and (not isinstance(self.tool_frame, str) or not self.tool_frame.strip()):
            raise ValueError("robot.tool_frame 必须是非空的坐标系名称或 null")


@dataclass(frozen=True)
class RobotState:
    work_frame: str
    tool_frame: str
    joint_deg: tuple[float, ...]
    tcp_pose_m_rad: CartesianPose


def _check_sdk_status(status: int, action: str) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{action}失败，SDK 返回码 {status}")


def _sdk_payload(reply: Any, action: str) -> Any:
    if not isinstance(reply, tuple) or len(reply) != 2:
        raise RuntimeError(f"{action}返回格式异常 {reply!r}")
    status, payload = reply
    _check_sdk_status(status, action)
    return payload


def _finite_vector(values: Sequence[float], length: int, field: str) -> tuple[float, ...]:
    if len(values) != length or not all(
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        for value in values
    ):
        raise ValueError(f"{field} 必须包含 {length} 个有限数值")
    return tuple(float(value) for value in values)


class RM65:
    """Open an SDK session for state queries and kinematic checks."""

    def __init__(self, config: RobotConfig):
        self._config = config
        self._sdk = None
        self._robot = None

    def __enter__(self) -> RM65:
        if self._robot is not None:
            raise RuntimeError("RM65 会话已连接")
        if self._config.host is None:
            raise ValueError("连接 RM65 需要配置 robot.host")
        sdk = load_official_sdk_bindings()
        mode = getattr(sdk.rm_thread_mode_e, _THREAD_MODES[self._config.thread_mode])
        robot = sdk.RoboticArm(mode)
        handle = robot.rm_create_robot_arm(self._config.host, self._config.port, self._config.log_level)
        if getattr(handle, "id", -1) < 0:
            raise RuntimeError("创建 RM65 连接句柄失败")
        self._sdk = sdk
        self._robot = robot
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        robot = self._robot
        self._robot = self._sdk = None
        if robot is not None:
            try:
                _check_sdk_status(robot.rm_delete_robot_arm(), "断开 RM65")
            except Exception:
                if exc_type is None:
                    raise

    def read_state(self) -> RobotState:
        robot = self._robot
        if robot is None:
            raise RuntimeError("读取 RM65 状态前需要打开 SDK 会话")
        work = decode_current_work_frame(_sdk_payload(robot.rm_get_current_work_frame(), "读取工作坐标系"))
        tool = decode_current_tool_frame(_sdk_payload(robot.rm_get_current_tool_frame(), "读取工具坐标系"))
        for active, expected, label in (
            (work["frame_name"], self._config.work_frame, "工作坐标系"),
            (tool["tool_name"], self._config.tool_frame, "工具坐标系"),
        ):
            if expected is not None and active.casefold() != expected.casefold():
                raise RuntimeError(f"{label}为 {active}，预期 {expected}")
        _finite_vector(work["raw_pose"], 6, "工作坐标系位姿")
        _finite_vector(tool["raw_pose"], 6, "工具坐标系位姿")

        state = decode_current_arm_state(_sdk_payload(robot.rm_get_current_arm_state(), "读取机械臂状态"))
        if any(state["err"]):
            raise RuntimeError(f"机械臂报告错误 {state['err']}")
        joints = state["joint_deg"]
        position = state["pose"]["position_m"]
        euler = state["pose"]["euler_rad"]
        pose = (position["x"], position["y"], position["z"], euler["rx"], euler["ry"], euler["rz"])
        return RobotState(
            work["frame_name"],
            tool["tool_name"],
            _finite_vector(joints, len(joints), "机械臂关节角"),
            cast(CartesianPose, _finite_vector(pose, 6, "机械臂 TCP 位姿")),
        )

    def precheck_ik(self, poses_m_rad: Sequence[CartesianPose]) -> tuple[tuple[float, ...], ...]:
        """Check TCP poses in the configured work frame, in meters and radians."""
        sdk, robot = self._sdk, self._robot
        if sdk is None or robot is None:
            raise RuntimeError("RM65 逆解预检查前需要打开 SDK 会话")
        if self._config.tool_frame is None:
            raise ValueError("RM65 逆解预检查前需要配置已标定的 robot.tool_frame")
        poses = tuple(_finite_vector(pose, 6, "RM65 目标位姿") for pose in poses_m_rad)
        if not poses:
            return ()

        seed = self.read_state().joint_deg
        solutions = []
        for index, pose in enumerate(poses, start=1):
            params = sdk.rm_inverse_kinematics_params_t(list(seed), list(pose), 1)
            solution = _sdk_payload(robot.rm_algo_inverse_kinematics(params), f"第 {index} 个目标位姿逆解")
            try:
                seed = _finite_vector(solution, len(seed), "逆解关节角")
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"第 {index} 个目标位姿的逆解数据无效") from exc
            solutions.append(seed)
        return tuple(solutions)
