from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Optional, Protocol

from handeye_calibration.rm65_official_sdk import load_official_sdk_bindings


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(value)))


def _get_thread_mode_value(sdk: Any, thread_mode_name: str) -> Any:
    mapping = {
        "single": "RM_SINGLE_MODE_E",
        "dual": "RM_DUAL_MODE_E",
        "triple": "RM_TRIPLE_MODE_E",
    }
    try:
        return getattr(sdk.rm_thread_mode_e, mapping[thread_mode_name])
    except KeyError as exc:
        raise ValueError(f"不支持的 thread_mode: {thread_mode_name}") from exc


def _ensure_zero(code: int, action: str) -> None:
    if int(code) != 0:
        raise RuntimeError(f"{action} 失败，SDK 返回码: {code}")


class InitState(IntEnum):
    NOT_INITIALIZED = 0
    INITIALIZED = 1
    INITIALIZING = 2
    UNKNOWN = 255


class InitializationDirection(IntEnum):
    OPEN = 0
    CLOSE = 1


class GripperState(IntEnum):
    MOVING = 0
    AT_TARGET = 1
    OBJECT_DETECTED = 2
    OBJECT_DROPPED = 3
    UNKNOWN = 255


INIT_STATE_NAMES = {
    int(InitState.NOT_INITIALIZED): "not_initialized",
    int(InitState.INITIALIZED): "initialized",
    int(InitState.INITIALIZING): "initializing",
}

INITIALIZATION_DIRECTION_NAMES = {
    int(InitializationDirection.OPEN): "open",
    int(InitializationDirection.CLOSE): "close",
}

GRIPPER_STATE_NAMES = {
    int(GripperState.MOVING): "moving",
    int(GripperState.AT_TARGET): "at_target",
    int(GripperState.OBJECT_DETECTED): "object_detected",
    int(GripperState.OBJECT_DROPPED): "object_dropped",
}


@dataclass(frozen=True)
class DHGripperRegisters:
    initialize_command_register: int = 0x0100
    force_register: int = 0x0101
    position_register: int = 0x0103
    speed_register: Optional[int] = 0x0104
    initialization_state_register: int = 0x0200
    gripper_state_register: int = 0x0201
    current_position_register: int = 0x0202
    save_configuration_register: int = 0x0300
    initialization_direction_register: int = 0x0301
    auto_initialize_register: int = 0x0504


@dataclass(frozen=True)
class DHGripperConfig:
    vendor_name: str = "DH-Robotics"
    series_name: str = "PGI"
    model_name: str = "PGI-140-80"
    manual_title: str = "工业平行电爪PGI系列_产品操作手册v3.0_大寰机器人.pdf"
    rm_host: Optional[str] = None
    rm_port: int = 8080
    thread_mode: str = "triple"
    log_level: int = 3
    modbus_port: int = 0
    baudrate: int = 115200
    timeout_tenths: int = 5
    device_id: int = 1
    default_force: int = 70
    default_speed: int = 60
    open_position: int = 1000
    close_position: int = 0
    default_initialization_direction: int = int(InitializationDirection.OPEN)
    save_after_full_init: bool = True
    registers: DHGripperRegisters = field(default_factory=DHGripperRegisters)

    def to_preview_dict(self) -> dict[str, Any]:
        return {
            "vendor_name": self.vendor_name,
            "series_name": self.series_name,
            "model_name": self.model_name,
            "manual_title": self.manual_title,
            "rm_host": self.rm_host,
            "rm_port": int(self.rm_port),
            "thread_mode": self.thread_mode,
            "log_level": int(self.log_level),
            "modbus": {
                "port_index": int(self.modbus_port),
                "baudrate": int(self.baudrate),
                "timeout_tenths": int(self.timeout_tenths),
                "device_id": int(self.device_id),
            },
            "defaults": {
                "force_percent": int(self.default_force),
                "speed_percent": int(self.default_speed),
                "open_position": int(self.open_position),
                "close_position": int(self.close_position),
                "initialization_direction": INITIALIZATION_DIRECTION_NAMES.get(
                    int(self.default_initialization_direction),
                    int(self.default_initialization_direction),
                ),
                "save_after_full_init": bool(self.save_after_full_init),
            },
            "registers": asdict(self.registers),
        }


@dataclass(frozen=True)
class DHGripperStatus:
    initialization_state: int
    gripper_state: int
    current_position: int

    @property
    def initialization_state_name(self) -> str:
        return INIT_STATE_NAMES.get(int(self.initialization_state), f"unknown({int(self.initialization_state)})")

    @property
    def gripper_state_name(self) -> str:
        return GRIPPER_STATE_NAMES.get(int(self.gripper_state), f"unknown({int(self.gripper_state)})")

    @property
    def is_initialized(self) -> bool:
        return int(self.initialization_state) == int(InitState.INITIALIZED)

    @property
    def object_detected(self) -> bool:
        return int(self.gripper_state) == int(GripperState.OBJECT_DETECTED)

    @property
    def at_target(self) -> bool:
        return int(self.gripper_state) == int(GripperState.AT_TARGET)

    def to_dict(self) -> dict[str, Any]:
        return {
            "initialization_state": int(self.initialization_state),
            "initialization_state_name": self.initialization_state_name,
            "gripper_state": int(self.gripper_state),
            "gripper_state_name": self.gripper_state_name,
            "current_position": int(self.current_position),
            "is_initialized": self.is_initialized,
            "object_detected": self.object_detected,
            "at_target": self.at_target,
        }


@dataclass(frozen=True)
class DHGripperCloseResult:
    outcome: str
    status: DHGripperStatus
    elapsed_s: float
    polls: int
    frozen_position: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "outcome": self.outcome,
            "elapsed_s": float(self.elapsed_s),
            "polls": int(self.polls),
            "status": self.status.to_dict(),
        }
        if self.frozen_position is not None:
            payload["frozen_position"] = int(self.frozen_position)
        return payload


class GripperTransportProtocol(Protocol):
    def connect(self) -> None:
        ...

    def disconnect(self) -> None:
        ...

    def configure_modbus(self, *, port_index: int, baudrate: int, timeout_tenths: int) -> None:
        ...

    def write_register(self, *, port_index: int, address: int, value: int, device_id: int) -> None:
        ...

    def read_register(self, *, port_index: int, address: int, device_id: int) -> int:
        ...


class RM65SDKGripperTransport:
    def __init__(self, config: DHGripperConfig):
        self.config = config
        self._sdk = None
        self._robot = None
        self._handle = None
        self._modbus_ready = False

    def connect(self) -> None:
        if self._robot is not None:
            return
        if not self.config.rm_host:
            raise ValueError("执行夹爪指令时必须提供 rm_host")
        self._sdk = load_official_sdk_bindings()
        self._robot = self._sdk.RoboticArm(_get_thread_mode_value(self._sdk, self.config.thread_mode))
        self._handle = self._robot.rm_create_robot_arm(
            self.config.rm_host,
            int(self.config.rm_port),
            int(self.config.log_level),
        )
        if self._handle is None:
            raise RuntimeError("创建 RM65 连接句柄失败")

    def disconnect(self) -> None:
        if self._robot is None:
            return
        if self._modbus_ready:
            try:
                self._robot.rm_close_modbus_mode(int(self.config.modbus_port))
            except Exception:
                pass
        try:
            self._robot.rm_delete_robot_arm()
        finally:
            self._robot = None
            self._sdk = None
            self._handle = None
            self._modbus_ready = False

    def configure_modbus(self, *, port_index: int, baudrate: int, timeout_tenths: int) -> None:
        self.connect()
        if self._modbus_ready:
            return
        _ensure_zero(
            self._robot.rm_set_modbus_mode(int(port_index), int(baudrate), int(timeout_tenths)),
            "配置 Modbus RTU 模式",
        )
        self._modbus_ready = True

    def _build_params(self, *, port_index: int, address: int, device_id: int, num: int) -> Any:
        return self._sdk.rm_peripheral_read_write_params_t(
            int(port_index),
            int(address),
            int(device_id),
            int(num),
        )

    def write_register(self, *, port_index: int, address: int, value: int, device_id: int) -> None:
        self.configure_modbus(
            port_index=int(port_index),
            baudrate=int(self.config.baudrate),
            timeout_tenths=int(self.config.timeout_tenths),
        )
        params = self._build_params(port_index=int(port_index), address=int(address), device_id=int(device_id), num=1)
        _ensure_zero(
            self._robot.rm_write_single_register(params, int(value)),
            f"写寄存器 0x{int(address):04X}",
        )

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
            reply = self._robot.rm_read_holding_registers(params)
            last_reply = reply
            if not isinstance(reply, tuple) or len(reply) != 2:
                raise RuntimeError(f"读寄存器 0x{int(address):04X} 返回格式异常: {reply!r}")
            status, value = reply
            last_status = int(status)
            if last_status == 0:
                return int(value)
            if attempt < max_attempts - 1:
                try:
                    self._robot.rm_close_modbus_mode(int(self.config.modbus_port))
                except Exception:
                    pass
                self._modbus_ready = False
                time.sleep(0.05)
                continue
        _ensure_zero(int(last_status), f"读寄存器 0x{int(address):04X}")
        raise RuntimeError(f"读寄存器 0x{int(address):04X} 最终失败，最后一次返回: {last_reply!r}")


class DHGripper:
    def __init__(self, transport: GripperTransportProtocol, config: Optional[DHGripperConfig] = None):
        self.transport = transport
        self.config = config or DHGripperConfig()

    def connect(self) -> None:
        self.transport.connect()
        self.transport.configure_modbus(
            port_index=int(self.config.modbus_port),
            baudrate=int(self.config.baudrate),
            timeout_tenths=int(self.config.timeout_tenths),
        )

    def disconnect(self) -> None:
        self.transport.disconnect()

    def _write_register(self, address: int, value: int) -> None:
        self.connect()
        self.transport.write_register(
            port_index=int(self.config.modbus_port),
            address=int(address),
            value=int(value),
            device_id=int(self.config.device_id),
        )

    def _read_register(self, address: int) -> int:
        self.connect()
        return self.transport.read_register(
            port_index=int(self.config.modbus_port),
            address=int(address),
            device_id=int(self.config.device_id),
        )

    def read_status(self) -> DHGripperStatus:
        registers = self.config.registers
        return DHGripperStatus(
            initialization_state=int(self._read_register(registers.initialization_state_register)),
            gripper_state=int(self._read_register(registers.gripper_state_register)),
            current_position=int(self._read_register(registers.current_position_register)),
        )

    def set_force(self, force_percent: int) -> int:
        force_percent = _clamp(force_percent, 20, 100)
        self._write_register(self.config.registers.force_register, force_percent)
        return force_percent

    def set_speed(self, speed_percent: int) -> Optional[int]:
        if self.config.registers.speed_register is None:
            return None
        speed_percent = _clamp(speed_percent, 1, 100)
        self._write_register(int(self.config.registers.speed_register), speed_percent)
        return speed_percent

    def set_position(self, position: int) -> int:
        position = _clamp(position, 0, 1000)
        self._write_register(self.config.registers.position_register, position)
        return position

    def save_configuration(self, *, settle_s: float = 1.2) -> None:
        self._write_register(self.config.registers.save_configuration_register, 0x0001)
        if settle_s > 0:
            time.sleep(float(settle_s))

    def set_initialization_direction(self, direction: int | str) -> int:
        if isinstance(direction, str):
            normalized = direction.strip().lower()
            if normalized in {"open", "opened", "max", "opening"}:
                direction_value = int(InitializationDirection.OPEN)
            elif normalized in {"close", "closed", "min", "closing"}:
                direction_value = int(InitializationDirection.CLOSE)
            else:
                raise ValueError(f"不支持的初始化方向: {direction}")
        else:
            direction_value = int(direction)
        if direction_value not in {int(InitializationDirection.OPEN), int(InitializationDirection.CLOSE)}:
            raise ValueError(f"初始化方向必须是 0(open) 或 1(close)，当前得到 {direction_value}")
        self._write_register(self.config.registers.initialization_direction_register, direction_value)
        return direction_value

    def set_auto_initialize(self, enabled: bool, *, save: bool = True) -> int:
        value = 0x0001 if bool(enabled) else 0x0000
        self._write_register(self.config.registers.auto_initialize_register, value)
        if save:
            self.save_configuration()
        return value

    def initialize(
        self,
        *,
        init_mode: str = "auto",
        timeout_s: float = 5.0,
        poll_interval_s: float = 0.1,
        force_percent: Optional[int] = None,
        speed_percent: Optional[int] = None,
        initialization_direction: int | str | None = None,
        save_after_full_init: Optional[bool] = None,
    ) -> DHGripperStatus:
        init_mode_normalized = init_mode.strip().lower()
        if init_mode_normalized not in {"auto", "quick", "full", "skip"}:
            raise ValueError(f"不支持的 init_mode: {init_mode}")

        if initialization_direction is None:
            initialization_direction = int(self.config.default_initialization_direction)
        save_after_full_init_value = (
            bool(self.config.save_after_full_init) if save_after_full_init is None else bool(save_after_full_init)
        )

        status = self.read_status()
        if init_mode_normalized == "skip":
            if not status.is_initialized:
                raise RuntimeError("当前夹爪未初始化，但 init_mode=skip 禁止自动初始化")
        else:
            should_send_init = False
            if init_mode_normalized == "auto":
                should_send_init = not status.is_initialized
                init_command = 0x0001
            elif init_mode_normalized == "quick":
                should_send_init = True
                init_command = 0x0001
            else:
                should_send_init = True
                init_command = 0x00A5

            if should_send_init and init_command == 0x0001:
                self.set_initialization_direction(initialization_direction)

            if should_send_init:
                self._write_register(self.config.registers.initialize_command_register, init_command)
                deadline = time.monotonic() + float(timeout_s)
                while True:
                    status = self.read_status()
                    if status.is_initialized:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("等待夹爪初始化完成超时")
                    time.sleep(float(poll_interval_s))
            if should_send_init and init_command == 0x00A5 and save_after_full_init_value:
                # PGI manual requires writing 0x0300 after 0xA5 full calibration
                # so subsequent 0x01 init can reuse the calibrated travel.
                self.save_configuration()

        self.set_force(self.config.default_force if force_percent is None else int(force_percent))
        self.set_speed(self.config.default_speed if speed_percent is None else int(speed_percent))
        return self.read_status()

    def hold_current_position(self) -> DHGripperStatus:
        status = self.read_status()
        self.set_position(status.current_position)
        return self.read_status()

    def open(self, *, timeout_s: float = 3.0, poll_interval_s: float = 0.05) -> DHGripperCloseResult:
        return self.move_to_position_and_wait(
            self.config.open_position,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            success_outcome="opened",
        )

    def close(self, *, timeout_s: float = 3.0, poll_interval_s: float = 0.05) -> DHGripperCloseResult:
        return self.move_to_position_and_wait(
            self.config.close_position,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            success_outcome="closed",
        )

    def move_to_position_and_wait(
        self,
        position: int,
        *,
        timeout_s: float = 3.0,
        poll_interval_s: float = 0.05,
        success_outcome: str = "completed",
    ) -> DHGripperCloseResult:
        commanded_position = self.set_position(position)
        start_time = time.monotonic()
        polls = 0
        while True:
            status = self.read_status()
            polls += 1
            if status.at_target:
                return DHGripperCloseResult(
                    outcome=success_outcome,
                    status=status,
                    elapsed_s=time.monotonic() - start_time,
                    polls=polls,
                    frozen_position=commanded_position,
                )
            if status.object_detected:
                return DHGripperCloseResult(
                    outcome="object_detected",
                    status=status,
                    elapsed_s=time.monotonic() - start_time,
                    polls=polls,
                    frozen_position=status.current_position,
                )
            if int(status.gripper_state) == int(GripperState.OBJECT_DROPPED):
                return DHGripperCloseResult(
                    outcome="object_dropped",
                    status=status,
                    elapsed_s=time.monotonic() - start_time,
                    polls=polls,
                    frozen_position=status.current_position,
                )
            if time.monotonic() - start_time >= float(timeout_s):
                raise TimeoutError(f"等待夹爪到位超时，目标位置 {commanded_position}")
            time.sleep(float(poll_interval_s))

    def close_until_object_detected(
        self,
        *,
        timeout_s: float = 3.0,
        poll_interval_s: float = 0.05,
        freeze_when_detected: bool = True,
    ) -> DHGripperCloseResult:
        commanded_position = self.set_position(self.config.close_position)
        start_time = time.monotonic()
        polls = 0
        while True:
            status = self.read_status()
            polls += 1
            if status.object_detected:
                frozen_position = None
                if freeze_when_detected:
                    frozen_position = int(status.current_position)
                    self.set_position(frozen_position)
                    status = self.read_status()
                return DHGripperCloseResult(
                    outcome="object_detected",
                    status=status,
                    elapsed_s=time.monotonic() - start_time,
                    polls=polls,
                    frozen_position=frozen_position,
                )
            if status.at_target:
                return DHGripperCloseResult(
                    outcome="closed_without_object",
                    status=status,
                    elapsed_s=time.monotonic() - start_time,
                    polls=polls,
                    frozen_position=commanded_position,
                )
            if int(status.gripper_state) == int(GripperState.OBJECT_DROPPED):
                return DHGripperCloseResult(
                    outcome="object_dropped",
                    status=status,
                    elapsed_s=time.monotonic() - start_time,
                    polls=polls,
                    frozen_position=status.current_position,
                )
            if time.monotonic() - start_time >= float(timeout_s):
                raise TimeoutError("等待夹爪检测到物体超时")
            time.sleep(float(poll_interval_s))
