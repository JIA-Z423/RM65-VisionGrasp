#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import socket
import sys
from typing import Any


DEFAULT_SERVICE_HOST = "127.0.0.1"
DEFAULT_SERVICE_PORT = 18999


def send_request(host: str, port: int, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    with socket.create_connection((host, int(port)), timeout=max(float(timeout_sec), 0.1)) as sock:
        sock.settimeout(max(float(timeout_sec), 0.1))
        sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    if not data:
        raise RuntimeError("服务端没有返回数据")
    return json.loads(data.decode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Client for foundationpose_live_service.py")
    parser.add_argument("--host", type=str, default=DEFAULT_SERVICE_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_SERVICE_PORT)
    parser.add_argument("--timeout_sec", type=float, default=30.0)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ping")
    subparsers.add_parser("status")

    get_pose_parser = subparsers.add_parser("get_pose")
    get_pose_parser.add_argument("--part_name", type=str, required=True)
    get_pose_parser.add_argument("--wait_timeout_sec", type=float, default=20.0)
    get_pose_parser.add_argument("--raw_response", action="store_true")

    get_all_parser = subparsers.add_parser("get_all_poses")
    get_all_parser.add_argument("--wait_timeout_sec", type=float, default=20.0)
    get_all_parser.add_argument("--raw_response", action="store_true")

    start_recording_parser = subparsers.add_parser("start_recording")
    start_recording_parser.add_argument("--basename", type=str, default="")
    start_recording_parser.add_argument("--output_dir", type=str, default="")
    start_recording_parser.add_argument("--video_fps", type=float, default=30.0)
    start_recording_parser.add_argument("--record_stream", type=str, default="raw", choices=["display", "raw"])

    subparsers.add_parser("stop_recording")
    subparsers.add_parser("shutdown")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    request: dict[str, Any] = {"command": args.command}
    if args.command == "get_pose":
        request["part_name"] = args.part_name
        request["wait_timeout_sec"] = float(args.wait_timeout_sec)
    elif args.command == "get_all_poses":
        request["wait_timeout_sec"] = float(args.wait_timeout_sec)
    elif args.command == "start_recording":
        request["basename"] = args.basename
        request["output_dir"] = args.output_dir
        request["video_fps"] = float(args.video_fps)
        request["record_stream"] = args.record_stream

    try:
        response = send_request(args.host, args.port, request, args.timeout_sec)
    except Exception as exc:
        print(f"请求失败: {exc}", file=sys.stderr)
        return 2

    if not response.get("ok", False):
        print(json.dumps(response, ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 1

    if args.command == "get_pose" and not args.raw_response:
        print(json.dumps(response["payload"], ensure_ascii=False, sort_keys=True))
        return 0
    if args.command == "get_all_poses" and not args.raw_response:
        print(json.dumps(response["payload"], ensure_ascii=False, sort_keys=True))
        return 0

    print(json.dumps(response, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
