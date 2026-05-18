from __future__ import annotations

import json
import select
import socket
import time
from datetime import datetime, timezone
from typing import Any


def _timestamp_utc_iso8601() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _ensure_mapping(reply: Any, name: str) -> dict[str, Any]:
    if not isinstance(reply, dict):
        raise RuntimeError(f"{name} 返回格式异常: {reply!r}")
    return reply


def _ensure_numeric_list(value: Any, *, field_name: str, allowed_lengths: set[int]) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} 必须是数组")
    if len(value) not in allowed_lengths:
        raise ValueError(f"{field_name} 长度异常，期望 {sorted(allowed_lengths)}，实际 {len(value)}")
    result: list[float] = []
    for index, item in enumerate(value):
        if not isinstance(item, (int, float)):
            raise ValueError(f"{field_name}[{index}] 必须是数值")
        result.append(float(item))
    return result


def _ensure_int_like_list(value: Any, *, field_name: str, allowed_lengths: set[int]) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} 必须是数组")
    if len(value) not in allowed_lengths:
        raise ValueError(f"{field_name} 长度异常，期望 {sorted(allowed_lengths)}，实际 {len(value)}")
    result: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool):
            raise ValueError(f"{field_name}[{index}] 必须是整数或整数字符串")
        if isinstance(item, str):
            text = item.strip()
            if not text:
                raise ValueError(f"{field_name}[{index}] 不能为空字符串")
            try:
                result.append(int(text, 10))
            except ValueError as exc:
                raise ValueError(f"{field_name}[{index}] 必须是整数或整数字符串") from exc
            continue
        if not isinstance(item, (int, float)):
            raise ValueError(f"{field_name}[{index}] 必须是整数或整数字符串")
        result.append(int(round(float(item))))
    return result


def _pose_values_are_metric(pose_values: list[float]) -> bool:
    position_values = pose_values[:3]
    euler_values = pose_values[3:]
    return all(abs(value) <= 10.0 for value in position_values) and all(abs(value) <= 8.0 for value in euler_values)


def decode_pose_vector(raw_pose: Any) -> dict[str, Any]:
    pose_values = _ensure_numeric_list(raw_pose, field_name="pose", allowed_lengths={6})
    if _pose_values_are_metric(pose_values):
        position_scale = 1.0
        euler_scale = 1.0
    else:
        position_scale = 1e-6
        euler_scale = 1e-3
    return {
        "position_m": {
            "x": float(pose_values[0] * position_scale),
            "y": float(pose_values[1] * position_scale),
            "z": float(pose_values[2] * position_scale),
        },
        "euler_rad": {
            "rx": float(pose_values[3] * euler_scale),
            "ry": float(pose_values[4] * euler_scale),
            "rz": float(pose_values[5] * euler_scale),
        },
        "raw_pose": pose_values,
    }


def decode_current_work_frame(reply: Any) -> dict[str, Any]:
    document = _ensure_mapping(reply, "get_current_work_frame")
    frame_name = document.get("frame_name", document.get("name"))
    if not isinstance(frame_name, str) or not frame_name.strip():
        available_fields = sorted(str(key) for key in document.keys())
        raise ValueError(f"当前工作坐标系返回缺少 frame_name/name，可用字段: {available_fields}，原始返回: {document!r}")
    decoded_pose = decode_pose_vector(document.get("pose"))
    return {
        "frame_name": frame_name.strip(),
        "pose": {
            "position_m": decoded_pose["position_m"],
            "euler_rad": decoded_pose["euler_rad"],
        },
        "raw_pose": decoded_pose["raw_pose"],
    }


def decode_current_tool_frame(reply: Any) -> dict[str, Any]:
    document = _ensure_mapping(reply, "get_current_tool_frame")
    tool_name = document.get("tool_name", document.get("name"))
    if not isinstance(tool_name, str) or not tool_name.strip():
        available_fields = sorted(str(key) for key in document.keys())
        raise ValueError(f"当前工具坐标系返回缺少 tool_name/name，可用字段: {available_fields}，原始返回: {document!r}")

    decoded_pose = decode_pose_vector(document.get("pose"))
    payload_raw = document.get("payload", 0)
    if not isinstance(payload_raw, (int, float)):
        raise ValueError("当前工具坐标系返回的 payload 不是数字")

    if all(key in document for key in ("x", "y", "z")):
        center_of_mass_m = {
            "x": float(document["x"]),
            "y": float(document["y"]),
            "z": float(document["z"]),
        }
        payload_kg = float(payload_raw)
        raw_center_of_mass = [center_of_mass_m["x"], center_of_mass_m["y"], center_of_mass_m["z"]]
    else:
        center_of_mass_raw = _ensure_numeric_list(
            document.get("position", [0, 0, 0]),
            field_name="current_tool_frame.position",
            allowed_lengths={3},
        )
        center_of_mass_m = {
            "x": float(center_of_mass_raw[0] * 1e-6),
            "y": float(center_of_mass_raw[1] * 1e-6),
            "z": float(center_of_mass_raw[2] * 1e-6),
        }
        payload_kg = float(payload_raw) * 1e-3
        raw_center_of_mass = center_of_mass_raw

    center_of_mass_mm = {
        "x": float(center_of_mass_m["x"] * 1e3),
        "y": float(center_of_mass_m["y"] * 1e3),
        "z": float(center_of_mass_m["z"] * 1e3),
    }
    return {
        "tool_name": tool_name.strip(),
        "pose": {
            "position_m": decoded_pose["position_m"],
            "euler_rad": decoded_pose["euler_rad"],
        },
        "payload_kg": payload_kg,
        "center_of_mass_mm": center_of_mass_mm,
        "raw_pose": decoded_pose["raw_pose"],
        "raw_payload": float(payload_raw),
        "raw_center_of_mass": raw_center_of_mass,
    }


def require_arm_tip_tool_frame(reply: Any) -> dict[str, Any]:
    decoded = decode_current_tool_frame(reply)
    tool_name = decoded["tool_name"]
    if tool_name.casefold() != "arm_tip":
        raise ValueError(f"当前工具坐标系不是 Arm_Tip，而是 {tool_name}")
    decoded["tool_name"] = "Arm_Tip"
    return decoded


def require_base_work_frame(reply: Any) -> dict[str, Any]:
    decoded = decode_current_work_frame(reply)
    frame_name = decoded["frame_name"]
    if frame_name.casefold() != "base":
        raise ValueError(f"当前工作坐标系不是 Base，而是 {frame_name}")
    decoded["frame_name"] = "Base"
    return decoded


def decode_current_arm_state(reply: Any) -> dict[str, Any]:
    document = _ensure_mapping(reply, "get_current_arm_state")
    arm_state = document.get("arm_state")
    if isinstance(arm_state, dict):
        payload = arm_state
        field_prefix = "arm_state"
        is_official_sdk = False
    else:
        payload = document
        field_prefix = "current_arm_state"
        if not all(key in payload for key in ("joint", "pose", "err")):
            available_fields = sorted(str(key) for key in document.keys())
            raise ValueError(f"当前机械臂状态返回缺少 joint/pose/err，可用字段: {available_fields}")
        is_official_sdk = isinstance(payload.get("err"), dict)

    joint_values = _ensure_numeric_list(payload.get("joint"), field_name=f"{field_prefix}.joint", allowed_lengths={6, 7})
    pose_values = decode_pose_vector(payload.get("pose"))
    err_payload = payload.get("err")
    if isinstance(err_payload, dict):
        err_values = _ensure_int_like_list(
            err_payload.get("err", []),
            field_name=f"{field_prefix}.err.err",
            allowed_lengths=set(range(0, 25)),
        )
    else:
        err_values = _ensure_int_like_list(
            err_payload,
            field_name=f"{field_prefix}.err",
            allowed_lengths=set(range(1, 25)),
        )

    return {
        "joint_deg": [float(value) for value in joint_values] if is_official_sdk else [float(value * 1e-3) for value in joint_values],
        "pose": {
            "position_m": pose_values["position_m"],
            "euler_rad": pose_values["euler_rad"],
        },
        "err": err_values,
        "raw_arm_state": {
            "joint": joint_values,
            "pose": pose_values["raw_pose"],
            "err": err_values,
        },
    }


def build_handeye_sample_document(
    sample_id: str,
    host: str,
    port: int,
    work_frame_name: str,
    arm_state_reply: Any,
    timestamp_utc: str | None = None,
    *,
    tool_frame_name: str | None = None,
    resolved_pose: dict[str, Any] | None = None,
    pose_source: str | None = None,
    work_frame_document: dict[str, Any] | None = None,
    tool_frame_document: dict[str, Any] | None = None,
    robot_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    decoded_arm_state = decode_current_arm_state(arm_state_reply)
    robot_document = {
        "host": host,
        "port": int(port),
        "work_frame": work_frame_name,
        "err": decoded_arm_state["err"],
    }
    if tool_frame_name is not None:
        robot_document["tool_frame"] = tool_frame_name
    if pose_source is not None:
        robot_document["pose_source"] = pose_source
    if robot_metadata:
        robot_document.update(robot_metadata)

    return {
        "sample_id": sample_id,
        "timestamp_utc": timestamp_utc or _timestamp_utc_iso8601(),
        "robot": robot_document,
        "frame_snapshot": {
            "work_frame": work_frame_document,
            "tool_frame": tool_frame_document,
        },
        "pose": resolved_pose or decoded_arm_state["pose"],
        "joint_deg": decoded_arm_state["joint_deg"],
        "raw_arm_state": decoded_arm_state["raw_arm_state"],
    }


class RM65SocketClient:
    def __init__(self, host: str, port: int, timeout_s: float = 2.0, buffer_size: int = 4096):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.buffer_size = buffer_size
        self._socket: socket.socket | None = None
        self._recv_buffer = b""

    def connect(self) -> "RM65SocketClient":
        self._socket = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        self._socket.settimeout(self.timeout_s)
        self._recv_buffer = b""
        return self

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
            self._recv_buffer = b""

    def __enter__(self) -> "RM65SocketClient":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_socket(self) -> socket.socket:
        if self._socket is None:
            raise RuntimeError("RM65 socket 尚未连接")
        return self._socket

    def _decode_message(self, decoded: str) -> Any:
        try:
            return json.loads(decoded)
        except json.JSONDecodeError:
            return decoded

    def _pop_buffered_line(self) -> str | None:
        if b"\n" not in self._recv_buffer:
            return None
        raw_line, self._recv_buffer = self._recv_buffer.split(b"\n", 1)
        line = raw_line.decode("utf-8", errors="replace").strip()
        return line or None

    def _recv_message(self) -> str:
        sock = self._require_socket()
        while True:
            buffered = self._pop_buffered_line()
            if buffered is not None:
                return buffered
            data = sock.recv(self.buffer_size)
            if not data:
                break
            self._recv_buffer += data
        if not self._recv_buffer:
            raise RuntimeError("RM65 ???????")
        decoded = self._recv_buffer.decode("utf-8", errors="replace")
        self._recv_buffer = b""
        for line in decoded.splitlines():
            line = line.strip()
            if line:
                return line
        raise RuntimeError(f"RM65 ???????: {decoded!r}")

    def _recv_available_messages(self, window_s: float) -> list[str]:
        sock = self._require_socket()
        messages: list[str] = []
        deadline = time.monotonic() + max(0.0, float(window_s))
        while True:
            buffered = self._pop_buffered_line()
            if buffered is not None:
                messages.append(buffered)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ready, _, _ = select.select([sock], [], [], remaining)
            except (TypeError, ValueError, OSError):
                break
            if not ready:
                break
            data = sock.recv(self.buffer_size)
            if not data:
                break
            self._recv_buffer += data
        return messages

    def send_command(
        self,
        payload: dict[str, Any],
        expect_reply: bool = True,
        *,
        expected_state: str | None = None,
        prefer_latest_match: bool = False,
        latest_window_s: float = 0.03,
    ) -> Any:
        sock = self._require_socket()
        message = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\r\n"
        sock.sendall(message.encode("utf-8"))
        if not expect_reply:
            return None
        if expected_state is None:
            return self._decode_message(self._recv_message())

        mismatched: list[Any] = []
        for _ in range(32):
            decoded = self._recv_message()
            parsed = self._decode_message(decoded)
            if isinstance(parsed, dict) and parsed.get("state") == expected_state:
                matched = parsed
                if prefer_latest_match:
                    for extra_decoded in self._recv_available_messages(latest_window_s):
                        extra_parsed = self._decode_message(extra_decoded)
                        if isinstance(extra_parsed, dict) and extra_parsed.get("state") == expected_state:
                            matched = extra_parsed
                        else:
                            mismatched.append(extra_parsed)
                return matched
            mismatched.append(parsed)
        raise RuntimeError(
            f"RM65 ??????????? state={expected_state}?????: {mismatched!r}"
        )

    def get_current_work_frame(self) -> dict[str, Any]:
        reply = self.send_command({"command": "get_current_work_frame"}, expected_state="current_work_frame")
        return _ensure_mapping(reply, "get_current_work_frame")

    def get_current_tool_frame(self) -> dict[str, Any]:
        reply = self.send_command({"command": "get_current_tool_frame"}, expected_state="current_tool_frame")
        return _ensure_mapping(reply, "get_current_tool_frame")

    def get_current_arm_state(self) -> dict[str, Any]:
        reply = self.send_command(
            {"command": "get_current_arm_state"},
            expected_state="current_arm_state",
            prefer_latest_match=True,
        )
        return _ensure_mapping(reply, "get_current_arm_state")
