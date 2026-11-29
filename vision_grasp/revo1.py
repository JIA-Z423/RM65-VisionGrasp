"""BrainCo Revo 1 Touch device interface over RS-485 Modbus RTU."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import NoReturn


@dataclass(frozen=True)
class Revo1Config:
    port: str | None = None
    baudrate: int = 115200
    slave_id: int = 1

    def __post_init__(self) -> None:
        if self.port is not None and (not isinstance(self.port, str) or not self.port.strip()):
            raise ValueError("revo1.port 必须是串口路径或 null")
        if type(self.baudrate) is not int or self.baudrate not in (19200, 57600, 115200, 460800):
            raise ValueError("Revo1 Touch Modbus 波特率须为 19200、57600、115200 或 460800")
        if type(self.slave_id) is not int or not 1 <= self.slave_id <= 254:
            raise ValueError("Revo1 Modbus 从站 ID 须为 1–254")


@dataclass(frozen=True)
class Revo1JointTargets:
    """Optional joint targets in degrees, in the Revo 1 motor order."""

    thumb_flex: float | None = None
    thumb_aux: float | None = None
    index_flex: float | None = None
    middle_flex: float | None = None
    ring_flex: float | None = None
    little_flex: float | None = None

    def __post_init__(self) -> None:
        limits = {
            "thumb_flex": 55,
            "thumb_aux": 90,
            "index_flex": 70,
            "middle_flex": 70,
            "ring_flex": 70,
            "little_flex": 70,
        }
        for joint, maximum in limits.items():
            value = getattr(self, joint)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= maximum
            ):
                raise ValueError(f"Revo1 {joint} 须在 0–{maximum}° 或保持未设置")


@dataclass(frozen=True)
class Revo1DeviceInfo:
    hardware_type: str
    serial_number: str | None
    firmware_version: str | None


class Revo1Hand:
    def __init__(self, config: Revo1Config) -> None:
        self.config = config

    async def read_device_info(self) -> Revo1DeviceInfo:
        """Read identity from the configured port, then release the connection."""
        if self.config.port is None:
            raise ValueError("读取 Revo1 信息前须配置 revo1.port")

        try:
            from bc_stark_sdk import main_mod as sdk
        except ImportError as exc:
            raise RuntimeError("读取 Revo1 信息需要安装 BrainCo 官方 bc-stark-sdk (2.x)") from exc

        baudrate = sdk.Baudrate.from_int(self.config.baudrate)
        handler = await sdk.modbus_open(self.config.port, baudrate)
        try:
            info = await handler.get_device_info(self.config.slave_id)
            if info.hardware_type != sdk.StarkHardwareType.Revo1Touch:
                raise RuntimeError(f"预期 Revo1Touch，实际设备类型为 {info.hardware_type}")
            return Revo1DeviceInfo(str(info.hardware_type), info.serial_number, info.firmware_version)
        finally:
            await sdk.modbus_close(handler)

    async def set_joint_targets(self, targets: Revo1JointTargets) -> None:
        """Reserve angle-based control until the motion strategy is implemented."""
        raise NotImplementedError("Revo1 六关节动作接口尚未启用")

    async def read_tactile(self) -> NoReturn:
        """Reserve the tactile interface until acquisition is implemented."""
        raise NotImplementedError("Revo1 触觉数据接口尚未启用")
