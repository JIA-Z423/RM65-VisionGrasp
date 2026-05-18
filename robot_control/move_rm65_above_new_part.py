#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gripper_control.dh_gripper import DHGripper, DHGripperConfig
from handeye_calibration.rm65_official_sdk import load_official_sdk_bindings
from handeye_calibration.rm65_socket_client import (
    decode_current_arm_state,
    decode_current_tool_frame,
    decode_current_work_frame,
)
from robot_control.get_foundationpose_all_part_poses import (
    run_foundationpose_pose_dump,
    run_foundationpose_pose_dump_live,
    stop_foundationpose_process,
)
from robot_control.part_grasp_utils import (
    GRIPPER_CLOSING_DIRECTION_TOOL_XY,
    build_bbox_3d_from_obj,
    build_vertical_down_pose,
    compute_closing_direction_xy_for_tool_yaw_rad,
    compute_perpendicular_grasp_yaw_from_bbox,
    compute_xy_major_axis_yaw_from_bbox,
    extract_part_transform_from_payload,
    load_pose_payload,
    normalize_angle_rad,
    transform_translation_xy_mm,
)


PART_MODEL_FILES = {
    "combustion_and_hpt_casing": REPO_ROOT / "model" / "combustion_and_hpt_casing.obj",
    "combustion_lining": REPO_ROOT / "model" / "combustion_lining.obj",
    "lpt_casing": REPO_ROOT / "model" / "lpt_casing.obj",
    "hp_core_casing": REPO_ROOT / "model" / "hp_core_casing.obj",
}

PRE_GRASP_DESCENT_DELAY_S = 0.8
GRIPPER_ACTION_SETTLE_DELAY_S = 0.8
PRE_RELEASE_DELAY_S = 0.5
VISION_PROCESS: subprocess.Popen[str] | None = None


@dataclass(frozen=True)
class MotionStep:
    name: str
    motion: str
    speed: int
    pose: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "motion": self.motion,
            "speed": int(self.speed),
            "target_pose_m_rad": {
                "x": float(self.pose[0]),
                "y": float(self.pose[1]),
                "z": float(self.pose[2]),
                "rx": float(self.pose[3]),
                "ry": float(self.pose[4]),
                "rz": float(self.pose[5]),
            },
        }


class SharedRobotGripperTransport:
    def __init__(self, robot: Any, sdk: Any, config: DHGripperConfig):
        self.robot = robot
        self.sdk = sdk
        self.config = config
        self._modbus_ready = False

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        if self._modbus_ready:
            try:
                self.robot.rm_close_modbus_mode(int(self.config.modbus_port))
            except Exception:
                pass
            self._modbus_ready = False

    def configure_modbus(self, *, port_index: int, baudrate: int, timeout_tenths: int) -> None:
        if self._modbus_ready:
            return
        ensure_zero(
            self.robot.rm_set_modbus_mode(int(port_index), int(baudrate), int(timeout_tenths)),
            "配置夹爪 Modbus RTU 模式",
        )
        self._modbus_ready = True

    def _build_params(self, *, port_index: int, address: int, device_id: int, num: int) -> Any:
        return self.sdk.rm_peripheral_read_write_params_t(
            int(port_index),
            int(address),
            int(device_id),
            int(num),
        )

    def write_register(self, *, port_index: int, address: int, value: int, device_id: int) -> None:
        max_attempts = 5
        last_status = None
        for attempt in range(max_attempts):
            self.configure_modbus(
                port_index=int(port_index),
                baudrate=int(self.config.baudrate),
                timeout_tenths=int(self.config.timeout_tenths),
            )
            params = self._build_params(port_index=int(port_index), address=int(address), device_id=int(device_id), num=1)
            status = self.robot.rm_write_single_register(params, int(value))
            last_status = int(status)
            if last_status == 0:
                return
            if attempt < max_attempts - 1:
                try:
                    self.robot.rm_close_modbus_mode(int(self.config.modbus_port))
                except Exception:
                    pass
                self._modbus_ready = False
                time.sleep(0.05)
                continue
        ensure_zero(int(last_status), f"夹爪写寄存器 0x{int(address):04X}")

    def read_register(self, *, port_index: int, address: int, device_id: int) -> int:
        max_attempts = 5
        last_status = None
        last_reply = None
        for attempt in range(max_attempts):
            self.configure_modbus(
                port_index=int(port_index),
                baudrate=int(self.config.baudrate),
                timeout_tenths=int(self.config.timeout_tenths),
            )
            params = self._build_params(port_index=int(port_index), address=int(address), device_id=int(device_id), num=1)
            reply = self.robot.rm_read_holding_registers(params)
            last_reply = reply
            if not isinstance(reply, tuple) or len(reply) != 2:
                raise RuntimeError(f"夹爪读寄存器 0x{int(address):04X} 返回格式异常: {reply!r}")
            status, value = reply
            last_status = int(status)
            if last_status == 0:
                return int(value)
            if attempt < max_attempts - 1:
                try:
                    self.robot.rm_close_modbus_mode(int(self.config.modbus_port))
                except Exception:
                    pass
                self._modbus_ready = False
                time.sleep(0.05)
                continue
        ensure_zero(int(last_status), f"夹爪读寄存器 0x{int(address):04X}")
        raise RuntimeError(f"夹爪读寄存器 0x{int(address):04X} 最终失败，最后一次返回: {last_reply!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "根据 FoundationPose 的 base 位姿，控制 RM65 移动到新零件正上方。"
            "抓取朝向不再依赖预设模型轴，而是基于当前位姿下零件局部包围盒在 Base XY 平面的主轴，"
            "再取其垂直方向作为夹爪开合方向。默认只做 dry-run。"
        )
    )
    parser.add_argument("--part_name", required=True, choices=sorted(PART_MODEL_FILES.keys()), help="目标零件名称。")
    parser.add_argument("--rm_host", help="RM65 控制器 IP。仅在 --execute 时必填。")
    parser.add_argument("--rm_port", type=int, default=8080, help="RM65 控制器端口。默认 8080。")
    parser.add_argument("--thread_mode", choices=("single", "dual", "triple"), default="triple")
    parser.add_argument("--log_level", type=int, default=3)
    parser.add_argument("--motion", choices=("movej_p", "movel"), default="movej_p")
    parser.add_argument("--speed", type=int, default=30)
    parser.add_argument("--blend", type=int, default=0)
    parser.add_argument("--connect", type=int, default=0)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--work_frame", default="Base")
    parser.add_argument("--tool_frame", default="Arm_Tip")
    parser.add_argument("--approach_z_mm", type=float, default=130.0)
    parser.add_argument(
        "--pick_z_mm",
        type=float,
        default=20.0,
        help="最小抓取链下探高度，单位 mm。仅在启用抓取时生效。",
    )
    parser.add_argument(
        "--retreat_z_mm",
        type=float,
        default=160.0,
        help="抓取完成后回撤高度，单位 mm。仅在启用抓取时生效。",
    )
    parser.add_argument(
        "--grasp_offset_x_mm",
        type=float,
        default=0.0,
        help="基座坐标系下抓取点 X 方向补偿，单位 mm。默认 0。",
    )
    parser.add_argument(
        "--grasp_offset_y_mm",
        type=float,
        default=-30.0,
        help="基座坐标系下抓取点 Y 方向补偿，单位 mm。默认 -30，用于修正夹爪整体偏向 +Y 的系统误差。",
    )
    parser.add_argument(
        "--pose_json",
        help="FoundationPose base 位姿 JSON 文本。支持 {'part_name': [[...]]} 或 {'base': {'part_name': [[...]]}}。",
    )
    parser.add_argument("--pose_json_file", help="FoundationPose base 位姿 JSON 文件路径。")
    parser.add_argument(
        "--use_live_pose",
        action="store_true",
        help="直接调用视觉链路获取当前零件 base 位姿，不再手动传 pose_json_file。",
    )
    parser.add_argument(
        "--vision_timeout_sec",
        type=float,
        default=90.0,
        help="等待视觉链路导出位姿的超时时间，单位秒。默认 90。",
    )
    parser.add_argument(
        "--vision_allow_partial",
        action="store_true",
        help="视觉链路允许部分目标导出。当前单零件抓取通常不需要开启。",
    )
    parser.add_argument(
        "--vision_stream_logs",
        action="store_true",
        help="实时透传视觉链路日志到终端。",
    )
    parser.add_argument(
        "--vision_show_window",
        action="store_true",
        help="抓取过程中保持视觉可视化窗口打开，机械臂流程结束后自动关闭。",
    )
    parser.add_argument(
        "--vision_device_id",
        type=int,
        help="透传给视觉链路的相机 device_id。",
    )
    parser.add_argument(
        "--vision_init_mask_source",
        type=str,
        help="透传给视觉链路的初始化 mask 来源，例如 sam。",
    )
    parser.add_argument("--x_mm", type=float, help="手动指定零件中心的 base x，单位 mm。")
    parser.add_argument("--y_mm", type=float, help="手动指定零件中心的 base y，单位 mm。")
    parser.add_argument(
        "--xy_major_axis_yaw_deg",
        type=float,
        help="手动指定零件在 Base XY 平面内的主轴方向角，单位度。未提供时从 4x4 位姿 + bbox 自动估计。",
    )
    parser.add_argument(
        "--enable_grasp",
        action="store_true",
        help="启用最小抓取链：上方对位 -> 下探 -> 夹爪闭合 -> 回撤。未传入时仍只执行上方对位。",
    )
    parser.add_argument("--gripper_force", type=int, default=50, help="夹取时的夹爪力值百分比。默认 50。")
    parser.add_argument("--gripper_speed", type=int, default=30, help="夹取时的夹爪速度百分比。默认 30。")
    parser.add_argument(
        "--gripper_init_mode",
        choices=("auto", "quick", "full", "skip"),
        default="auto",
        help="夹爪初始化模式。默认 auto。",
    )
    parser.add_argument("--gripper_motion_timeout", type=float, default=3.0, help="夹爪动作超时，单位秒。默认 3.0。")
    parser.add_argument("--gripper_poll_interval", type=float, default=0.05, help="夹爪轮询间隔，单位秒。默认 0.05。")
    parser.add_argument("--execute", action="store_true", help="真正连接 RM65 并发送运动命令。")
    parser.add_argument("--run_mode", choices=("test", "experiment"), default="test",
                        help="test=单次测试；experiment=连续实验并人工记录成功/失败。")
    parser.add_argument("--grasp_trials", type=int, default=1,
                        help="抓取次数。test 模式通常为 1，experiment 模式可设为 20。")
    parser.add_argument("--experiment_id", type=str, default="",
                        help="可选实验编号前缀。未提供时自动按时间生成。")
    parser.add_argument("--experiment_output_dir", type=str, default="temp/experiment_logs",
                        help="实验记录输出目录。默认 temp/experiment_logs。")
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args()
    if args.execute and not args.rm_host:
        parser.error("使用 --execute 时必须同时提供 --rm_host")
    if args.use_live_pose and (args.pose_json or args.pose_json_file):
        parser.error("使用 --use_live_pose 时，不需要再传 --pose_json 或 --pose_json_file")
    if int(args.grasp_trials) < 1:
        parser.error("--grasp_trials 必须 >= 1")
    if args.run_mode == "test" and int(args.grasp_trials) != 1:
        parser.error("test 模式下 --grasp_trials 应为 1")
    return args


def get_thread_mode_value(sdk: Any, thread_mode_name: str) -> Any:
    mapping = {
        "single": "RM_SINGLE_MODE_E",
        "dual": "RM_DUAL_MODE_E",
        "triple": "RM_TRIPLE_MODE_E",
    }
    return getattr(sdk.rm_thread_mode_e, mapping[thread_mode_name])


def ensure_zero(code: int, action: str) -> None:
    if int(code) != 0:
        raise RuntimeError(f"{action} 失败，SDK 返回码: {code}")


def unwrap_status_payload(reply: Any, action: str) -> Any:
    if not isinstance(reply, tuple) or len(reply) != 2:
        raise RuntimeError(f"{action} 返回格式异常: {reply!r}")
    status, payload = reply
    ensure_zero(int(status), action)
    return payload


def print_json(title: str, payload: dict[str, Any]) -> None:
    print(title)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def now_local_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_output_dir(path_like: str) -> Path:
    path = Path(path_like)
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_experiment_trial_id(args: argparse.Namespace, attempt_index: int) -> str:
    prefix = args.experiment_id.strip() or f"{args.part_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return f"{prefix}_{attempt_index:02d}"


def build_snapshot_path(args: argparse.Namespace, trial_id: str) -> str:
    output_dir = ensure_output_dir(args.experiment_output_dir)
    return str((output_dir / f"{trial_id}_snapshot.png").resolve())


def append_experiment_record(args: argparse.Namespace, record: dict[str, Any]) -> None:
    output_dir = ensure_output_dir(args.experiment_output_dir)
    record_path = output_dir / f"{args.part_name}_records.jsonl"
    with record_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _read_stdin_if_available() -> str | None:
    if sys.stdin.isatty():
        return None
    data = sys.stdin.read()
    return data if data.strip() else None


def _build_live_pose_passthrough_args(args: argparse.Namespace) -> list[str]:
    passthrough_args: list[str] = []
    if args.vision_device_id is not None:
        passthrough_args.extend(["--device_id", str(int(args.vision_device_id))])
    if args.vision_init_mask_source:
        passthrough_args.extend(["--init_mask_source", str(args.vision_init_mask_source)])
    passthrough_args.append("--dump_pose_include_score")
    return passthrough_args


def _fetch_live_pose_payload(args: argparse.Namespace, *, snapshot_path: str = "") -> dict[str, Any]:
    global VISION_PROCESS
    if VISION_PROCESS is not None:
        stop_foundationpose_process(VISION_PROCESS)
        VISION_PROCESS = None
    passthrough_args = _build_live_pose_passthrough_args(args)
    if snapshot_path:
        passthrough_args.extend(["--dump_pose_snapshot_path", snapshot_path])
    if args.vision_show_window:
        payload, process = run_foundationpose_pose_dump_live(
            target_part_names=args.part_name,
            send_pose_frame="base",
            timeout_sec=float(args.vision_timeout_sec),
            allow_partial=bool(args.vision_allow_partial),
            stream_logs=bool(args.vision_stream_logs),
            passthrough_args=passthrough_args,
            log_consumer=(lambda line: print(line, flush=True)),
        )
        VISION_PROCESS = process
        return payload
    return run_foundationpose_pose_dump(
        target_part_names=args.part_name,
        send_pose_frame="base",
        timeout_sec=float(args.vision_timeout_sec),
        allow_partial=bool(args.vision_allow_partial),
        stream_logs=bool(args.vision_stream_logs),
        passthrough_args=passthrough_args,
        log_consumer=(lambda line: print(line, flush=True)),
    )


def resolve_input(args: argparse.Namespace, *, snapshot_path: str = "") -> dict[str, Any]:
    if args.use_live_pose:
        pose_payload = _fetch_live_pose_payload(args, snapshot_path=snapshot_path)
    else:
        pose_payload = load_pose_payload(
            pose_json_text=args.pose_json,
            pose_json_file=args.pose_json_file,
            stdin_text=_read_stdin_if_available(),
        )

    source = "manual"
    part_transform = None
    yolo_confidence = None
    if pose_payload is not None:
        pose_container = pose_payload.get("poses", pose_payload) if isinstance(pose_payload, dict) else pose_payload
        part_transform = extract_part_transform_from_payload(pose_container, args.part_name)
        source = "foundationpose_live_base_pose" if args.use_live_pose else "foundationpose_base_pose"
        if isinstance(pose_payload, dict):
            scores = pose_payload.get("scores")
            if isinstance(scores, dict) and args.part_name in scores:
                yolo_confidence = float(scores[args.part_name])

    if args.x_mm is not None:
        x_mm = float(args.x_mm)
    elif part_transform is not None:
        x_mm, _ = transform_translation_xy_mm(part_transform)
    else:
        raise ValueError("缺少 x_mm。请提供 --x_mm，或者通过 --pose_json / --pose_json_file / stdin 提供零件位姿")

    if args.y_mm is not None:
        y_mm = float(args.y_mm)
    elif part_transform is not None:
        _, y_mm = transform_translation_xy_mm(part_transform)
    else:
        raise ValueError("缺少 y_mm。请提供 --y_mm，或者通过 --pose_json / --pose_json_file / stdin 提供零件位姿")

    bbox_3d = build_bbox_3d_from_obj(str(PART_MODEL_FILES[args.part_name]))
    if args.xy_major_axis_yaw_deg is not None:
        xy_major_axis_yaw_rad = math.radians(float(args.xy_major_axis_yaw_deg))
        yaw_source = "manual_xy_major_axis"
    elif part_transform is not None:
        xy_major_axis_yaw_rad = compute_xy_major_axis_yaw_from_bbox(part_transform, bbox_3d)
        yaw_source = "foundationpose_bbox_major_axis"
    else:
        raise ValueError("缺少 XY 主轴方向角。请提供 --xy_major_axis_yaw_deg，或者通过位姿自动估计。")

    return {
        "source": source,
        "yaw_source": yaw_source,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "part_transform": part_transform,
        "bbox_3d": bbox_3d,
        "xy_major_axis_yaw_rad": xy_major_axis_yaw_rad,
        "yolo_confidence": yolo_confidence,
        "snapshot_path": snapshot_path if snapshot_path else None,
    }


def build_target_summary(args: argparse.Namespace, resolved_input: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
    raw_x_mm = float(resolved_input["x_mm"])
    raw_y_mm = float(resolved_input["y_mm"])
    x_mm = raw_x_mm + float(args.grasp_offset_x_mm)
    y_mm = raw_y_mm + float(args.grasp_offset_y_mm)
    part_transform = resolved_input["part_transform"]
    bbox_3d = resolved_input["bbox_3d"]
    xy_major_axis_yaw_rad = float(resolved_input["xy_major_axis_yaw_rad"])
    if part_transform is not None:
        tool_yaw_rad = compute_perpendicular_grasp_yaw_from_bbox(part_transform, bbox_3d)
    else:
        tool_yaw_rad = xy_major_axis_yaw_rad + math.pi / 2.0
    target_pose = build_vertical_down_pose(x_mm, y_mm, float(args.approach_z_mm), tool_yaw_rad)
    closing_direction_xy = compute_closing_direction_xy_for_tool_yaw_rad(tool_yaw_rad)
    summary = {
        "part_name": args.part_name,
        "input_source": resolved_input["source"],
        "yaw_source": resolved_input["yaw_source"],
        "yolo_confidence": resolved_input.get("yolo_confidence"),
        "snapshot_path": resolved_input.get("snapshot_path"),
        "grasp_rule": "closing_direction_perpendicular_to_xy_major_axis",
        "raw_part_center_xy_mm": {
            "x": raw_x_mm,
            "y": raw_y_mm,
        },
        "grasp_offset_xy_mm": {
            "x": float(args.grasp_offset_x_mm),
            "y": float(args.grasp_offset_y_mm),
        },
        "adjusted_grasp_center_xy_mm": {
            "x": x_mm,
            "y": y_mm,
        },
        "xy_major_axis_yaw_deg": math.degrees(xy_major_axis_yaw_rad),
        "gripper_closing_direction_in_tool_frame": {
            "x": float(GRIPPER_CLOSING_DIRECTION_TOOL_XY[0]),
            "y": float(GRIPPER_CLOSING_DIRECTION_TOOL_XY[1]),
        },
        "tool_yaw_deg": math.degrees(tool_yaw_rad),
        "tool_closing_direction_xy_in_base": {
            "x": float(closing_direction_xy[0]),
            "y": float(closing_direction_xy[1]),
        },
        "target_pose_m_rad": {
            "x": target_pose[0],
            "y": target_pose[1],
            "z": target_pose[2],
            "rx": target_pose[3],
            "ry": target_pose[4],
            "rz": target_pose[5],
        },
        "bbox_3d_local_m": np.asarray(bbox_3d, dtype=float).tolist(),
        "motion": args.motion,
        "speed": args.speed,
        "work_frame": args.work_frame,
        "tool_frame": args.tool_frame,
    }
    if part_transform is not None:
        summary["foundationpose_base_transform"] = np.asarray(part_transform, dtype=float).tolist()
    return target_pose, summary


def pose_with_new_z(pose: list[float], z_mm: float) -> list[float]:
    updated = list(pose)
    updated[2] = float(z_mm) / 1000.0
    return updated


def pose_with_new_xy_z(pose: list[float], x_mm: float, y_mm: float, z_mm: float) -> list[float]:
    updated = list(pose)
    updated[0] = float(x_mm) / 1000.0
    updated[1] = float(y_mm) / 1000.0
    updated[2] = float(z_mm) / 1000.0
    return updated


def build_minimal_grasp_sequence(args: argparse.Namespace, target_pose: list[float]) -> tuple[list[MotionStep], dict[str, Any]]:
    approach_step = MotionStep(
        name="step1_above_target",
        motion=args.motion,
        speed=int(args.speed),
        pose=list(target_pose),
    )
    pick_step = MotionStep(
        name="step2_down_to_pick_z",
        motion="movel",
        speed=max(5, min(int(args.speed), 20)),
        pose=pose_with_new_z(target_pose, float(args.pick_z_mm)),
    )
    retreat_step = MotionStep(
        name="step3_back_to_retreat_z",
        motion="movel",
        speed=max(5, min(int(args.speed), 20)),
        pose=pose_with_new_z(target_pose, float(args.retreat_z_mm)),
    )
    summary = {
        "mode": "minimal_grasp",
        "sequence": [
            approach_step.to_dict(),
            {
                "name": "gripper_open_before_descent",
                "action": "open",
            },
            pick_step.to_dict(),
            {
                "name": "gripper_close_after_step2",
                "action": "close_until_object_detected",
            },
            retreat_step.to_dict(),
        ],
        "gripper": {
            "init_mode": args.gripper_init_mode,
            "force_percent": int(args.gripper_force),
            "speed_percent": int(args.gripper_speed),
            "close_behavior": "close_until_object_detected_and_hold",
            "close_failure_behavior": "abort_if_no_object_detected",
        },
        "post_grasp_placeback": {
            "xy_target_source": "current_arm_state_xy_at_script_start",
            "release_z_mm": float(args.pick_z_mm),
            "retreat_after_release_z_mm": float(args.retreat_z_mm),
        },
    }
    return [approach_step, pick_step, retreat_step], summary


def build_placeback_steps(
    args: argparse.Namespace,
    *,
    current_arm_state: dict[str, Any],
    reference_pose: list[float],
) -> tuple[list[MotionStep], dict[str, Any]]:
    current_pose = current_arm_state["pose"]
    place_x_mm = float(current_pose["position_m"]["x"]) * 1000.0
    place_y_mm = float(current_pose["position_m"]["y"]) * 1000.0

    move_back_step = MotionStep(
        name="step4_move_back_to_start_xy",
        motion=args.motion,
        speed=int(args.speed),
        pose=pose_with_new_xy_z(reference_pose, place_x_mm, place_y_mm, float(args.retreat_z_mm)),
    )
    release_down_step = MotionStep(
        name="step5_down_to_release_z",
        motion="movel",
        speed=max(5, min(int(args.speed), 20)),
        pose=pose_with_new_xy_z(reference_pose, place_x_mm, place_y_mm, float(args.pick_z_mm)),
    )
    release_retreat_step = MotionStep(
        name="step6_back_to_release_retreat_z",
        motion="movel",
        speed=max(5, min(int(args.speed), 20)),
        pose=pose_with_new_xy_z(reference_pose, place_x_mm, place_y_mm, float(args.retreat_z_mm)),
    )
    summary = {
        "start_xy_mm": {
            "x": place_x_mm,
            "y": place_y_mm,
        },
        "release_pose_m_rad": {
            "x": release_down_step.pose[0],
            "y": release_down_step.pose[1],
            "z": release_down_step.pose[2],
            "rx": release_down_step.pose[3],
            "ry": release_down_step.pose[4],
            "rz": release_down_step.pose[5],
        },
    }
    return [move_back_step, release_down_step, release_retreat_step], summary


def execute_motion(robot: Any, step: MotionStep, *, blend: int = 0, connect: int = 0, block: int = 1) -> None:
    motion_fn = getattr(robot, f"rm_{step.motion}")
    ensure_zero(
        motion_fn(
            step.pose,
            int(step.speed),
            int(blend),
            int(connect),
            int(block),
        ),
        f"执行 {step.name} ({step.motion})",
    )


def ensure_gripper_catch(close_result: Any) -> None:
    if close_result.outcome != "object_detected":
        raise RuntimeError(
            "夹爪未检测到物体，已中止后续抬升流程。"
            f"当前结果: outcome={close_result.outcome}, "
            f"position={close_result.status.current_position}, "
            f"state={close_result.status.gripper_state_name}"
        )


def rotate_pose_yaw_180(pose: list[float]) -> list[float]:
    rotated = list(pose)
    rotated[5] = normalize_angle_rad(float(rotated[5]) + math.pi)
    return rotated


def apply_pose_fallback_rotation(step: MotionStep) -> MotionStep:
    return MotionStep(
        name=f"{step.name}_yaw180",
        motion=step.motion,
        speed=step.speed,
        pose=rotate_pose_yaw_180(step.pose),
    )


def solve_step_ik_with_yaw_fallback(
    robot: Any,
    sdk: Any,
    seed_joint_deg: list[float],
    step: MotionStep,
) -> tuple[MotionStep, list[float], dict[str, Any]]:
    candidate_steps = [step, apply_pose_fallback_rotation(step)]
    attempts: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidate_steps):
        params = sdk.rm_inverse_kinematics_params_t(seed_joint_deg, candidate.pose, 1)
        ik_status, solution_joint_deg = robot.rm_algo_inverse_kinematics(params)
        attempts.append(
            {
                "candidate_step": candidate.name,
                "ik_status": int(ik_status),
                "solution_joint_deg": [float(value) for value in solution_joint_deg],
                "fallback": bool(index == 1),
                "target_pose_m_rad": {
                    "x": float(candidate.pose[0]),
                    "y": float(candidate.pose[1]),
                    "z": float(candidate.pose[2]),
                    "rx": float(candidate.pose[3]),
                    "ry": float(candidate.pose[4]),
                    "rz": float(candidate.pose[5]),
                },
            }
        )
        if int(ik_status) == 0:
            return candidate, [float(value) for value in solution_joint_deg], {
                "step": step.name,
                "selected_candidate": candidate.name,
                "fallback_used": bool(index == 1),
                "attempts": attempts,
            }
    raise RuntimeError(
        f"{step.name} 逆解预检查失败，原始 yaw 和 yaw+180deg 都无解。"
        f"尝试详情: {json.dumps(attempts, ensure_ascii=False)}"
    )


def build_experiment_record(
    *,
    trial_id: str,
    args: argparse.Namespace,
    attempt_index: int,
    success: int,
    resolved_input: dict[str, Any],
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "trial_id": trial_id,
        "part_name": args.part_name,
        "attempt_index": int(attempt_index),
        "timestamp": now_local_timestamp(),
        "success": int(success),
        "T_base_obj": None,
        "snapshot_path": resolved_input.get("snapshot_path"),
        "yolo_confidence": resolved_input.get("yolo_confidence"),
    }
    part_transform = resolved_input.get("part_transform")
    if part_transform is not None:
        record["T_base_obj"] = np.asarray(part_transform, dtype=float).tolist()
    return record


def prompt_experiment_result(attempt_index: int, total_trials: int) -> int:
    while True:
        answer = input(
            f"第 {attempt_index}/{total_trials} 次抓取完成。请手动复位零件后输入结果：0=成功，1=失败："
        ).strip()
        if answer in {"0", "1"}:
            return int(answer)
        print("输入无效，请只输入 0 或 1。")


def run_single_attempt(
    args: argparse.Namespace,
    *,
    robot: Any,
    sdk: Any,
    snapshot_path: str = "",
) -> dict[str, Any]:
    gripper_transport: SharedRobotGripperTransport | None = None
    try:
        resolved_input = resolve_input(args, snapshot_path=snapshot_path)
        target_pose, summary = build_target_summary(args, resolved_input)
        minimal_grasp_steps: list[MotionStep] | None = None
        if args.enable_grasp:
            minimal_grasp_steps, minimal_grasp_summary = build_minimal_grasp_sequence(args, target_pose)
            summary["minimal_grasp_sequence"] = minimal_grasp_summary
        print_json(f"{args.part_name} 目标位姿预览：", summary)

        if not args.execute:
            print("当前为 dry-run，未连接机械臂，也未发送运动命令。")
            if args.enable_grasp:
                print("当前预览包含最小抓取链：上方对位 -> 下探 -> 夹爪闭合 -> 回撤。")
            else:
                print("当前仅预览上方对位动作。")
            print("确认零件主轴方向、夹爪朝向和目标姿态无误后，追加 --execute 再实际执行。")
            return {"resolved_input": resolved_input, "summary": summary}

        current_work_frame = decode_current_work_frame(
            unwrap_status_payload(robot.rm_get_current_work_frame(), "读取当前工作坐标系")
        )
        current_tool_frame = decode_current_tool_frame(
            unwrap_status_payload(robot.rm_get_current_tool_frame(), "读取当前工具坐标系")
        )
        current_arm_state = decode_current_arm_state(
            unwrap_status_payload(robot.rm_get_current_arm_state(), "读取当前机械臂状态")
        )

        if current_work_frame["frame_name"].casefold() != args.work_frame.casefold():
            raise RuntimeError(
                f"当前工作坐标系不是期望值 {args.work_frame}，实际为 {current_work_frame['frame_name']}"
            )
        if current_tool_frame["tool_name"].casefold() != args.tool_frame.casefold():
            raise RuntimeError(
                f"当前工具坐标系不是期望值 {args.tool_frame}，实际为 {current_tool_frame['tool_name']}"
            )

        print_json("当前工作坐标系：", current_work_frame)
        print_json("当前工具坐标系：", current_tool_frame)
        print_json("动作前机械臂状态：", current_arm_state)

        if not args.enable_grasp:
            resolved_step, _, ik_summary = solve_step_ik_with_yaw_fallback(
                robot,
                sdk,
                list(current_arm_state["joint_deg"]),
                MotionStep("above_target", args.motion, int(args.speed), target_pose),
            )
            print_json("IK 预检查：", ik_summary)
            execute_motion(
                robot,
                resolved_step,
                blend=int(args.blend),
                connect=int(args.connect),
                block=int(args.block),
            )
            print(f"{args.part_name} 上方到位动作执行完成。")
            return {"resolved_input": resolved_input, "summary": summary}

        assert minimal_grasp_steps is not None
        placeback_steps, placeback_summary = build_placeback_steps(
            args,
            current_arm_state=current_arm_state,
            reference_pose=target_pose,
        )
        summary["minimal_grasp_sequence"]["placeback_preview"] = placeback_summary
        print_json("更新后的抓取/回放预览：", summary)

        ik_results: list[dict[str, Any]] = []
        resolved_execution_steps: list[MotionStep] = []
        current_seed = list(current_arm_state["joint_deg"])
        for step in [*minimal_grasp_steps, *placeback_steps]:
            resolved_step, solution_joint_deg, ik_summary = solve_step_ik_with_yaw_fallback(
                robot,
                sdk,
                current_seed,
                step,
            )
            resolved_execution_steps.append(resolved_step)
            ik_results.append(ik_summary)
            current_seed = solution_joint_deg
        print_json("最小抓取链 IK 预检查：", {"results": ik_results})

        gripper_config = DHGripperConfig(
            rm_host=args.rm_host,
            rm_port=int(args.rm_port),
            thread_mode=args.thread_mode,
            log_level=int(args.log_level),
            default_force=int(args.gripper_force),
            default_speed=int(args.gripper_speed),
        )
        gripper_transport = SharedRobotGripperTransport(robot, sdk, gripper_config)
        gripper = DHGripper(gripper_transport, config=gripper_config)

        gripper_init_status = gripper.initialize(
            init_mode=args.gripper_init_mode,
            force_percent=int(args.gripper_force),
            speed_percent=int(args.gripper_speed),
        )
        print_json("夹爪初始化状态：", gripper_init_status.to_dict())

        execute_motion(robot, resolved_execution_steps[0], blend=int(args.blend), connect=int(args.connect), block=int(args.block))
        gripper_open_result = gripper.open(
            timeout_s=float(args.gripper_motion_timeout),
            poll_interval_s=float(args.gripper_poll_interval),
        )
        print_json("抓取前夹爪打开结果：", gripper_open_result.to_dict())
        execute_motion(robot, resolved_execution_steps[1], blend=int(args.blend), connect=int(args.connect), block=int(args.block))
        time.sleep(PRE_GRASP_DESCENT_DELAY_S)

        gripper_close_result = gripper.close_until_object_detected(
            timeout_s=float(args.gripper_motion_timeout),
            poll_interval_s=float(args.gripper_poll_interval),
            freeze_when_detected=True,
        )
        print_json("夹爪夹取结果：", gripper_close_result.to_dict())
        ensure_gripper_catch(gripper_close_result)
        time.sleep(GRIPPER_ACTION_SETTLE_DELAY_S)

        execute_motion(robot, resolved_execution_steps[2], blend=int(args.blend), connect=int(args.connect), block=int(args.block))
        execute_motion(robot, resolved_execution_steps[3], blend=int(args.blend), connect=int(args.connect), block=int(args.block))
        execute_motion(robot, resolved_execution_steps[4], blend=int(args.blend), connect=int(args.connect), block=int(args.block))
        time.sleep(PRE_RELEASE_DELAY_S)

        gripper_open_result = gripper.open(
            timeout_s=float(args.gripper_motion_timeout),
            poll_interval_s=float(args.gripper_poll_interval),
        )
        print_json("释放时夹爪打开结果：", gripper_open_result.to_dict())
        time.sleep(GRIPPER_ACTION_SETTLE_DELAY_S)

        execute_motion(robot, resolved_execution_steps[5], blend=int(args.blend), connect=int(args.connect), block=int(args.block))
        print(f"{args.part_name} 抓取并回到起始 XY 放置流程执行完成。")
        return {"resolved_input": resolved_input, "summary": summary}
    finally:
        global VISION_PROCESS
        if args.vision_show_window:
            stop_foundationpose_process(VISION_PROCESS)
            VISION_PROCESS = None
        if gripper_transport is not None:
            try:
                gripper_transport.disconnect()
            except Exception:
                pass


def main() -> int:
    args = parse_args()

    if not args.execute:
        preview_trial_id = build_experiment_trial_id(args, 1)
        snapshot_path = build_snapshot_path(args, preview_trial_id) if args.use_live_pose else ""
        result = run_single_attempt(args, robot=None, sdk=None, snapshot_path=snapshot_path)  # type: ignore[arg-type]
        return 0

    sdk = load_official_sdk_bindings()
    robot = sdk.RoboticArm(get_thread_mode_value(sdk, args.thread_mode))
    handle = None
    try:
        handle = robot.rm_create_robot_arm(args.rm_host, int(args.rm_port), int(args.log_level))
        if handle is None:
            raise RuntimeError("创建 RM65 连接句柄失败")

        ensure_zero(robot.rm_change_work_frame(args.work_frame), f"切换工作坐标系到 {args.work_frame}")
        ensure_zero(robot.rm_change_tool_frame(args.tool_frame), f"切换工具坐标系到 {args.tool_frame}")

        if args.run_mode == "test":
            snapshot_path = build_snapshot_path(args, build_experiment_trial_id(args, 1)) if args.use_live_pose else ""
            run_single_attempt(args, robot=robot, sdk=sdk, snapshot_path=snapshot_path)
            return 0

        total_trials = int(args.grasp_trials)
        for attempt_index in range(1, total_trials + 1):
            trial_id = build_experiment_trial_id(args, attempt_index)
            snapshot_path = build_snapshot_path(args, trial_id) if args.use_live_pose else ""
            success_flag = 1
            resolved_input_for_record: dict[str, Any] | None = None
            try:
                result = run_single_attempt(args, robot=robot, sdk=sdk, snapshot_path=snapshot_path)
                resolved_input_for_record = result["resolved_input"]
                success_flag = prompt_experiment_result(attempt_index, total_trials)
            except Exception:
                if resolved_input_for_record is None:
                    resolved_input_for_record = {
                        "part_transform": None,
                        "yolo_confidence": None,
                        "snapshot_path": snapshot_path if snapshot_path else None,
                    }
                record = build_experiment_record(
                    trial_id=trial_id,
                    args=args,
                    attempt_index=attempt_index,
                    success=1,
                    resolved_input=resolved_input_for_record,
                )
                append_experiment_record(args, record)
                raise

            record = build_experiment_record(
                trial_id=trial_id,
                args=args,
                attempt_index=attempt_index,
                success=success_flag,
                resolved_input=resolved_input_for_record,
            )
            append_experiment_record(args, record)
            print_json("本次实验记录：", record)
        return 0
    finally:
        global VISION_PROCESS
        stop_foundationpose_process(VISION_PROCESS)
        VISION_PROCESS = None
        if handle is not None:
            try:
                robot.rm_delete_robot_arm()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
