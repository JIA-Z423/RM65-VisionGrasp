#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gripper_control.dh_gripper import DHGripper, DHGripperConfig, RM65SDKGripperTransport


COMMAND_CHOICES = ("status", "open", "close", "close_until_object", "hold")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RM65 DH 夹爪控制入口。默认只做 dry-run 预览，"
            "只有显式追加 --execute 才会真的连接机械臂控制器。"
        )
    )
    parser.add_argument("command", choices=COMMAND_CHOICES, help="夹爪命令。")
    parser.add_argument("--rm_host", help="RM65 控制器 IP。仅在 --execute 时必填。")
    parser.add_argument("--rm_port", type=int, default=8080, help="RM65 控制器端口。默认 8080。")
    parser.add_argument(
        "--thread_mode",
        choices=("single", "dual", "triple"),
        default="triple",
        help="官方 SDK 线程模式。默认 triple。",
    )
    parser.add_argument("--log_level", type=int, default=3, help="官方 SDK 日志等级。默认 3。")
    parser.add_argument("--modbus_port", type=int, default=0, help="RM65 Modbus 端口编号。默认 0。")
    parser.add_argument("--baudrate", type=int, default=115200, help="Modbus 波特率。默认 115200。")
    parser.add_argument(
        "--timeout_tenths",
        type=int,
        default=5,
        help="Modbus 超时，单位 100ms。默认 5，即 500ms。",
    )
    parser.add_argument("--device_id", type=int, default=1, help="DH 夹爪 Modbus 设备号。默认 1。")
    parser.add_argument("--force", type=int, default=70, help="夹持力百分比。默认 70。")
    parser.add_argument("--speed", type=int, default=60, help="夹爪速度百分比。默认 60。")
    parser.add_argument("--open_position", type=int, default=1000, help="张开目标位置。默认 1000。")
    parser.add_argument("--close_position", type=int, default=0, help="夹紧目标位置。默认 0。")
    parser.add_argument(
        "--init_mode",
        choices=("auto", "quick", "full", "skip"),
        default="auto",
        help="初始化模式。默认 auto；quick=0x01 单方向初始化，full=0xA5 全量标定。",
    )
    parser.add_argument(
        "--initialization_direction",
        choices=("open", "close"),
        default="open",
        help="0x01 初始化时使用的初始化方向。默认 open，对应寄存器 0x0301=0。",
    )
    parser.add_argument(
        "--no_save_after_full_init",
        action="store_true",
        help="关闭 full 初始化后的自动保存。默认 full 初始化后会写 0x0300=1。",
    )
    parser.add_argument(
        "--motion_timeout",
        type=float,
        default=3.0,
        help="等待夹爪完成动作的超时，单位秒。默认 3.0。",
    )
    parser.add_argument(
        "--poll_interval",
        type=float,
        default=0.05,
        help="轮询状态间隔，单位秒。默认 0.05。",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="真正连接 RM65 并下发夹爪命令。未传入时只打印预览。",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.execute and not args.rm_host:
        parser.error("使用 --execute 时必须同时提供 --rm_host")
    return args


def print_json(title: str, payload: dict[str, Any]) -> None:
    print(title)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def build_config_from_args(args: argparse.Namespace) -> DHGripperConfig:
    return DHGripperConfig(
        rm_host=args.rm_host,
        rm_port=int(args.rm_port),
        thread_mode=args.thread_mode,
        log_level=int(args.log_level),
        modbus_port=int(args.modbus_port),
        baudrate=int(args.baudrate),
        timeout_tenths=int(args.timeout_tenths),
        device_id=int(args.device_id),
        default_force=int(args.force),
        default_speed=int(args.speed),
        open_position=int(args.open_position),
        close_position=int(args.close_position),
    )


def build_preview(args: argparse.Namespace, config: DHGripperConfig) -> dict[str, Any]:
    preview = {
        "command": args.command,
        "dry_run": not bool(args.execute),
        "init_mode": args.init_mode,
        "initialization_direction": args.initialization_direction,
        "save_after_full_init": not bool(args.no_save_after_full_init),
        "motion_timeout_s": float(args.motion_timeout),
        "poll_interval_s": float(args.poll_interval),
        "config": config.to_preview_dict(),
    }
    if args.command == "close_until_object":
        preview["object_detected_state"] = {
            "register": "0x0201",
            "value": 2,
            "meaning": "object_detected",
        }
    return preview


def run_command(args: argparse.Namespace) -> dict[str, Any]:
    config = build_config_from_args(args)
    preview = build_preview(args, config)
    print_json("夹爪命令预览：", preview)
    if not args.execute:
        print("当前为 dry-run，未连接机械臂，也未执行夹爪动作。")
        print("确认寄存器、位置、力度和速度无误后，再追加 --execute。")
        return {"preview_only": True}

    gripper = DHGripper(RM65SDKGripperTransport(config), config=config)
    try:
        if args.command == "status":
            return {
                "command": args.command,
                "status": gripper.read_status().to_dict(),
            }

        init_status = gripper.initialize(
            init_mode=args.init_mode,
            timeout_s=float(args.motion_timeout),
            poll_interval_s=float(args.poll_interval),
            force_percent=int(args.force),
            speed_percent=int(args.speed),
            initialization_direction=args.initialization_direction,
            save_after_full_init=not bool(args.no_save_after_full_init),
        )
        result: dict[str, Any] = {
            "command": args.command,
            "initialization_status": init_status.to_dict(),
        }

        if args.command == "open":
            result["result"] = gripper.open(
                timeout_s=float(args.motion_timeout),
                poll_interval_s=float(args.poll_interval),
            ).to_dict()
        elif args.command == "close":
            result["result"] = gripper.close(
                timeout_s=float(args.motion_timeout),
                poll_interval_s=float(args.poll_interval),
            ).to_dict()
        elif args.command == "close_until_object":
            result["result"] = gripper.close_until_object_detected(
                timeout_s=float(args.motion_timeout),
                poll_interval_s=float(args.poll_interval),
            ).to_dict()
        elif args.command == "hold":
            result["result"] = {
                "outcome": "holding_current_position",
                "status": gripper.hold_current_position().to_dict(),
            }
        else:
            raise ValueError(f"未知命令: {args.command}")
        return result
    finally:
        gripper.disconnect()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    payload = run_command(args)
    if payload.get("preview_only"):
        return 0
    print_json("夹爪命令结果：", payload)
    return 0


def main_with_default_command(default_command: str, argv: Optional[Sequence[str]] = None) -> int:
    if default_command not in COMMAND_CHOICES:
        raise ValueError(f"未知默认命令: {default_command}")
    forwarded_argv = [default_command]
    if argv is None:
        forwarded_argv.extend(sys.argv[1:])
    else:
        forwarded_argv.extend(list(argv))
    return main(forwarded_argv)


if __name__ == "__main__":
    raise SystemExit(main())
