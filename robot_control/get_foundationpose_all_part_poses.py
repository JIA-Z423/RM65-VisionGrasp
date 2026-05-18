#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
LOW_LATENCY_SCRIPT = REPO_ROOT / "mutil_track_low_latency.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "调用 mutil_track_low_latency.py，一次性导出当前目标零件的 4x4 位姿 JSON。"
            "默认导出 Base 坐标系下的全部零件位姿，并在拿到结果后立即退出。"
        )
    )
    parser.add_argument(
        "--target_part_names",
        type=str,
        default="all",
        help="目标零件列表，逗号分隔；默认 all。",
    )
    parser.add_argument(
        "--send_pose_frame",
        type=str,
        default="base",
        choices=["camera", "base"],
        help="导出的位姿坐标系。默认 base。",
    )
    parser.add_argument(
        "--timeout_sec",
        type=float,
        default=90.0,
        help="等待 FoundationPose 导出位姿的最长时间，单位秒。默认 90。",
    )
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="允许只导出当前已跟踪到的子集；默认要求目标零件全部跟踪到后才导出。",
    )
    parser.add_argument(
        "--output_json_file",
        type=str,
        default="",
        help="可选，若提供则把导出的 JSON 同时写入该文件。",
    )
    parser.add_argument(
        "--stream_logs",
        action="store_true",
        help="把底层 FoundationPose 运行日志实时透传到 stderr。",
    )
    return parser


def build_command(
    args: argparse.Namespace,
    passthrough_args: list[str],
    *,
    show_window: bool = False,
    exit_after_pose_dump: bool = True,
) -> list[str]:
    command = [
        sys.executable,
        str(LOW_LATENCY_SCRIPT),
        "--target_part_names",
        args.target_part_names,
        "--send_pose_frame",
        args.send_pose_frame,
        "--dump_pose_part_name",
        "all",
    ]
    if not show_window:
        command.extend(
            [
                "--no_window",
                "--draw_pose",
                "none",
                "--hide_detection_boxes",
            ]
        )
    if exit_after_pose_dump:
        command.append("--exit_after_pose_dump")
    if not args.allow_partial:
        command.append("--dump_pose_require_all_targets")
    command.extend(passthrough_args)
    return command


def extract_pose_payload(output_text: str) -> dict[str, Any]:
    lines = output_text.splitlines()
    for index, line in enumerate(lines):
        if "[pose_dump_json]" not in line:
            continue
        marker_index = line.find("[pose_dump_json]")
        candidates: list[str] = []
        trailing = line[marker_index + len("[pose_dump_json]"):].strip()
        if trailing:
            candidates.append(trailing)
        for candidate_line in lines[index + 1:index + 6]:
            stripped = candidate_line.strip()
            if stripped:
                candidates.append(stripped)
        for candidate in candidates:
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                raise RuntimeError(f"位姿 JSON 顶层必须是对象，实际得到: {type(payload).__name__}")
            return payload
        raise RuntimeError("检测到 [pose_dump_json] 标记，但后续没有可解析的 JSON 内容")
    raise RuntimeError("子进程输出中没有找到 [pose_dump_json] 标记")


def tail_text(text: str, max_lines: int = 40) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-max_lines:])


def _stream_subprocess_output(
    process: subprocess.Popen[str],
    *,
    timeout_sec: float,
    log_consumer: Callable[[str], None] | None,
) -> tuple[int, str]:
    if process.stdout is None:
        raise RuntimeError("子进程 stdout 未开启，无法读取输出")

    lines: list[str] = []

    def reader() -> None:
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip("\n")
            lines.append(line)
            if log_consumer is not None:
                log_consumer(line)

    thread = threading.Thread(target=reader, name="foundationpose-pose-dump-reader", daemon=True)
    thread.start()

    try:
        return_code = process.wait(timeout=max(float(timeout_sec), 1.0))
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5.0)
        except Exception:
            pass
        thread.join(timeout=5.0)
        merged_output = "\n".join(lines)
        raise RuntimeError(
            f"等待全零件位姿超时：{timeout_sec:.1f}s。\n"
            f"执行命令：{' '.join(str(part) for part in process.args)}\n"
            f"最后输出：\n{tail_text(merged_output) or '<empty>'}"
        )

    thread.join(timeout=5.0)
    merged_output = "\n".join(lines)
    return return_code, merged_output


def _wait_for_pose_payload(
    process: subprocess.Popen[str],
    *,
    timeout_sec: float,
    log_consumer: Callable[[str], None] | None,
) -> tuple[dict[str, Any], list[str], threading.Thread]:
    if process.stdout is None:
        raise RuntimeError("子进程 stdout 未开启，无法读取输出")

    lines: list[str] = []
    payload_holder: dict[str, Any] = {}
    payload_ready = threading.Event()

    def reader() -> None:
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip("\n")
            lines.append(line)
            if log_consumer is not None:
                log_consumer(line)
            if not payload_ready.is_set():
                try:
                    payload = extract_pose_payload("\n".join(lines))
                except Exception:
                    continue
                payload_holder.update(payload)
                payload_ready.set()

    thread = threading.Thread(target=reader, name="foundationpose-live-pose-reader", daemon=True)
    thread.start()

    deadline = time.monotonic() + max(float(timeout_sec), 1.0)
    while not payload_ready.wait(timeout=0.1):
        if process.poll() is not None:
            merged_output = "\n".join(lines)
            raise RuntimeError(
                f"视觉子进程在导出位姿前已退出，退出码={process.returncode}\n"
                f"执行命令：{' '.join(str(part) for part in process.args)}\n"
                f"最后输出：\n{tail_text(merged_output)}"
            )
        if time.monotonic() >= deadline:
            process.kill()
            try:
                process.wait(timeout=5.0)
            except Exception:
                pass
            thread.join(timeout=5.0)
            merged_output = "\n".join(lines)
            raise RuntimeError(
                f"等待视觉链路导出位姿超时：{timeout_sec:.1f}s。\n"
                f"执行命令：{' '.join(str(part) for part in process.args)}\n"
                f"最后输出：\n{tail_text(merged_output) or '<empty>'}"
            )

    return dict(payload_holder), lines, thread


def run_foundationpose_pose_dump(
    *,
    target_part_names: str = "all",
    send_pose_frame: str = "base",
    timeout_sec: float = 90.0,
    allow_partial: bool = False,
    output_json_file: str = "",
    stream_logs: bool = False,
    passthrough_args: list[str] | None = None,
    log_consumer: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    args = argparse.Namespace(
        target_part_names=target_part_names,
        send_pose_frame=send_pose_frame,
        timeout_sec=float(timeout_sec),
        allow_partial=bool(allow_partial),
        output_json_file=output_json_file,
        stream_logs=bool(stream_logs),
    )
    command = build_command(args, passthrough_args or [])
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    return_code, merged_output = _stream_subprocess_output(
        process,
        timeout_sec=float(timeout_sec),
        log_consumer=log_consumer if stream_logs else None,
    )
    payload = extract_pose_payload(merged_output)
    if return_code != 0:
        raise RuntimeError(
            f"子进程退出码异常：{return_code}\n"
            f"执行命令：{' '.join(command)}\n"
            f"最后输出：\n{tail_text(merged_output)}"
        )

    if output_json_file:
        output_path = Path(output_json_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return payload


def run_foundationpose_pose_dump_live(
    *,
    target_part_names: str = "all",
    send_pose_frame: str = "base",
    timeout_sec: float = 90.0,
    allow_partial: bool = False,
    stream_logs: bool = False,
    passthrough_args: list[str] | None = None,
    log_consumer: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], subprocess.Popen[str]]:
    args = argparse.Namespace(
        target_part_names=target_part_names,
        send_pose_frame=send_pose_frame,
        timeout_sec=float(timeout_sec),
        allow_partial=bool(allow_partial),
        output_json_file="",
        stream_logs=bool(stream_logs),
    )
    command = build_command(
        args,
        passthrough_args or [],
        show_window=True,
        exit_after_pose_dump=False,
    )
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    try:
        payload, _, _ = _wait_for_pose_payload(
            process,
            timeout_sec=float(timeout_sec),
            log_consumer=log_consumer if stream_logs else None,
        )
    except Exception:
        try:
            process.kill()
        except Exception:
            pass
        raise
    return payload, process


def stop_foundationpose_process(process: subprocess.Popen[str] | None, *, timeout_sec: float = 5.0) -> None:
    if process is None:
        return
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=max(float(timeout_sec), 1.0))
    except Exception:
        try:
            process.kill()
            process.wait(timeout=2.0)
        except Exception:
            pass


def main() -> int:
    parser = build_parser()
    args, passthrough_args = parser.parse_known_args()
    payload = run_foundationpose_pose_dump(
        target_part_names=args.target_part_names,
        send_pose_frame=args.send_pose_frame,
        timeout_sec=float(args.timeout_sec),
        allow_partial=bool(args.allow_partial),
        output_json_file=args.output_json_file,
        stream_logs=bool(args.stream_logs),
        passthrough_args=passthrough_args,
        log_consumer=(lambda line: print(line, file=sys.stderr, flush=True)),
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
