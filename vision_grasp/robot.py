"""Execute grasp stages through the official RM65 SDK and the shared DH transport."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
import logging
import math
import time
from typing import Any

from gripper_control.dh_gripper import DHGripper, DHGripperConfig, RM65SDKGripperTransport, connect_rm65
from handeye_calibration.rm65_official_sdk import load_official_sdk_bindings
from handeye_calibration.rm65_socket_client import (
    decode_current_arm_state,
    decode_current_tool_frame,
    decode_current_work_frame,
)

from .geometry import normalize_angle_rad
from .grasp import GraspPlan, MotionStep


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobotConfig:
    host: str | None = None
    port: int = 8080
    thread_mode: str = "triple"
    log_level: int = 3
    work_frame: str = "Base"
    tool_frame: str = "Arm_Tip"
    motion: str = "movej_p"
    speed: int = 30
    blend: int = 0
    connect: int = 0
    block: int = 1

    def __post_init__(self) -> None:
        if self.thread_mode not in {"single", "dual", "triple"}:
            raise ValueError("RM65 thread_mode 必须是 single、dual 或 triple")
        if self.motion not in {"movej_p", "movel"} or not 1 <= self.speed <= 100:
            raise ValueError("RM65 motion 必须是 movej_p 或 movel，speed 必须在 1–100 内")
        if self.connect != 0 or self.block < 1 or (self.thread_mode != "single" and self.block != 1):
            raise ValueError("逐步抓取要求 connect=0，block=1（single 模式使用正整数秒数）")


@dataclass(frozen=True)
class GripperActionConfig:
    init_mode: str = "auto"
    motion_timeout_s: float = 3.0
    poll_interval_s: float = 0.05
    pre_descent_settle_s: float = 0.8
    grasp_settle_s: float = 0.8
    pre_release_settle_s: float = 0.5

    def __post_init__(self) -> None:
        if self.init_mode not in {"auto", "quick", "full", "skip"}:
            raise ValueError("夹爪 init_mode 必须是 auto、quick、full 或 skip")
        if not all(math.isfinite(value) and value > 0 for value in (self.motion_timeout_s, self.poll_interval_s)):
            raise ValueError("夹爪超时和轮询周期必须为正数")
        delays = (self.pre_descent_settle_s, self.grasp_settle_s, self.pre_release_settle_s)
        if not all(math.isfinite(value) and value >= 0 for value in delays):
            raise ValueError("夹爪等待时间必须为非负数")


def _check_sdk_status(status: int, action: str) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{action}失败，SDK 返回码 {status}")


def _sdk_payload(reply: Any, action: str) -> Any:
    if not isinstance(reply, tuple) or len(reply) != 2:
        raise RuntimeError(f"{action}返回格式异常 {reply!r}")
    status, payload = reply
    _check_sdk_status(status, action)
    return payload


def _prepare_robot(robot: Any, config: RobotConfig) -> tuple[list[float], dict[str, float]]:
    _check_sdk_status(robot.rm_change_work_frame(config.work_frame), "切换工作坐标系")
    _check_sdk_status(robot.rm_change_tool_frame(config.tool_frame), "切换工具坐标系")
    work = decode_current_work_frame(_sdk_payload(robot.rm_get_current_work_frame(), "读取工作坐标系"))
    tool = decode_current_tool_frame(_sdk_payload(robot.rm_get_current_tool_frame(), "读取工具坐标系"))
    if work["frame_name"].casefold() != config.work_frame.casefold():
        raise RuntimeError(f"工作坐标系为 {work['frame_name']}，预期 {config.work_frame}")
    if tool["tool_name"].casefold() != config.tool_frame.casefold():
        raise RuntimeError(f"工具坐标系为 {tool['tool_name']}，预期 {config.tool_frame}")

    state = decode_current_arm_state(_sdk_payload(robot.rm_get_current_arm_state(), "读取机械臂状态"))
    if any(state["err"]):
        raise RuntimeError(f"机械臂报告错误 {state['err']}")
    joints = state["joint_deg"]
    position = state["pose"]["position_m"]
    if not all(math.isfinite(value) for value in [*joints, *position.values()]):
        raise RuntimeError("机械臂初始关节角或位置包含非有限值")
    logger.info("工作坐标系 %s，工具坐标系 %s，起始位置 (m) %s", work["frame_name"], tool["tool_name"], position)
    return joints, position


def _precheck_ik(robot: Any, sdk: Any, seed: list[float], steps: list[MotionStep]) -> list[MotionStep]:
    resolved = []
    for step in steps:
        if len(step.pose) != 6 or not all(math.isfinite(value) for value in step.pose):
            raise ValueError(f"{step.name} 的目标位姿无效")
        fallback_pose = [*step.pose[:5], normalize_angle_rad(step.pose[5] + math.pi)]
        fallback = replace(step, name=f"{step.name}_yaw180", pose=fallback_pose)
        statuses = []
        for candidate in (step, fallback):
            params = sdk.rm_inverse_kinematics_params_t(seed, candidate.pose, 1)
            status, solution = robot.rm_algo_inverse_kinematics(params)
            statuses.append(status)
            if int(status) == 0:
                if not isinstance(solution, (list, tuple)) or len(solution) != len(seed):
                    raise RuntimeError(f"{candidate.name} 返回的逆解关节数量无效")
                seed = [float(value) for value in solution]
                if not all(math.isfinite(value) for value in seed):
                    raise RuntimeError(f"{candidate.name} 返回非有限关节角")
                resolved.append(candidate)
                break
        else:
            raise RuntimeError(f"{step.name} 的原始 yaw 和 yaw+180° 均无逆解，SDK 返回码 {statuses}")
    return resolved


def _move(robot: Any, step: MotionStep, config: RobotConfig) -> None:
    logger.info("执行 %s，目标位姿 (m/rad) %s", step.name, step.pose)
    move = getattr(robot, f"rm_{step.motion}")
    status = move(step.pose, int(step.speed), int(config.blend), int(config.connect), int(config.block))
    _check_sdk_status(status, step.name)


def _run_pick_and_place(
    robot: Any,
    sdk: Any,
    steps: list[MotionStep],
    config: RobotConfig,
    gripper_config: DHGripperConfig,
    actions: GripperActionConfig,
) -> None:
    approach, pick, retreat, return_above, release, release_retreat = steps
    transport = RM65SDKGripperTransport(gripper_config, robot=robot, sdk=sdk, write_attempts=5)
    gripper = DHGripper(transport, config=gripper_config)
    timing = {"timeout_s": actions.motion_timeout_s, "poll_interval_s": actions.poll_interval_s}
    try:
        initialized = gripper.initialize(init_mode=actions.init_mode)
        logger.info("夹爪初始化 %s", initialized.to_dict())
        _move(robot, approach, config)
        logger.info("抓取前打开夹爪 %s", gripper.open(**timing).to_dict())
        _move(robot, pick, config)
        time.sleep(actions.pre_descent_settle_s)

        result = gripper.close_until_object_detected(**timing, freeze_when_detected=True)
        logger.info("夹爪闭合 %s", result.to_dict())
        if result.outcome != "object_detected":
            raise RuntimeError(f"夹爪未检测到物体，已停止抬升，结果 {result.outcome}")
        time.sleep(actions.grasp_settle_s)
        _move(robot, retreat, config)
        _move(robot, return_above, config)
        _move(robot, release, config)
        time.sleep(actions.pre_release_settle_s)
        logger.info("释放时打开夹爪 %s", gripper.open(**timing).to_dict())
        time.sleep(actions.grasp_settle_s)
        _move(robot, release_retreat, config)
    finally:
        gripper.disconnect()


def execute_grasp(
    plan: GraspPlan,
    robot_config: RobotConfig,
    gripper_config: DHGripperConfig,
    gripper_actions: GripperActionConfig,
    *,
    approach_only: bool = False,
) -> None:
    """Connect only for execution. Precheck every target before motion or gripper initialization."""
    if not robot_config.host:
        raise ValueError("执行抓取需要配置 robot.host")
    sdk = load_official_sdk_bindings()
    robot = connect_rm65(sdk, robot_config.host, robot_config.port, robot_config.thread_mode, robot_config.log_level)
    try:
        joints, start = _prepare_robot(robot, robot_config)
        steps = [plan.approach]
        if not approach_only:
            steps.extend([plan.pick, plan.retreat, *plan.placeback(start["x"], start["y"])])
        verified = _precheck_ik(robot, sdk, joints, steps)
        logger.info("IK 预检查通过 %s", [step.name for step in verified])
        if approach_only:
            _move(robot, verified[0], robot_config)
        else:
            _run_pick_and_place(robot, sdk, verified, robot_config, gripper_config, gripper_actions)
    finally:
        with suppress(Exception):
            robot.rm_delete_robot_arm()
