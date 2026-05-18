from __future__ import annotations

import io
import sys
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gripper_control.dh_gripper import DHGripper, DHGripperConfig
from gripper_control.gripper_cli import main


class FakeTransport:
    def __init__(self, sequences=None):
        self.sequences = {int(key): list(value) for key, value in (sequences or {}).items()}
        self.default_values = defaultdict(int)
        self.writes = []
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.configure_calls = []

    def connect(self) -> None:
        self.connect_calls += 1

    def disconnect(self) -> None:
        self.disconnect_calls += 1

    def configure_modbus(self, *, port_index: int, baudrate: int, timeout_tenths: int) -> None:
        self.configure_calls.append(
            {
                "port_index": int(port_index),
                "baudrate": int(baudrate),
                "timeout_tenths": int(timeout_tenths),
            }
        )

    def write_register(self, *, port_index: int, address: int, value: int, device_id: int) -> None:
        self.writes.append(
            {
                "port_index": int(port_index),
                "address": int(address),
                "value": int(value),
                "device_id": int(device_id),
            }
        )

    def read_register(self, *, port_index: int, address: int, device_id: int) -> int:
        sequence = self.sequences.get(int(address))
        if sequence:
            if len(sequence) > 1:
                return int(sequence.pop(0))
            return int(sequence[0])
        return int(self.default_values[int(address)])


class DHGripperTests(unittest.TestCase):
    def test_initialize_quick_mode_writes_direction_init_force_and_speed(self) -> None:
        config = DHGripperConfig(default_force=77, default_speed=66)
        registers = config.registers
        transport = FakeTransport(
            {
                registers.initialization_state_register: [0, 2, 1, 1],
                registers.gripper_state_register: [0, 0, 0, 0],
                registers.current_position_register: [1000, 1000, 1000, 1000],
            }
        )
        gripper = DHGripper(transport, config=config)

        status = gripper.initialize(init_mode="quick", timeout_s=0.5, poll_interval_s=0.0)

        self.assertTrue(status.is_initialized)
        self.assertEqual(transport.writes[0]["address"], registers.initialization_direction_register)
        self.assertEqual(transport.writes[0]["value"], config.default_initialization_direction)
        self.assertEqual(transport.writes[1]["address"], registers.initialize_command_register)
        self.assertEqual(transport.writes[1]["value"], 0x0001)
        self.assertEqual(transport.writes[2]["address"], registers.force_register)
        self.assertEqual(transport.writes[2]["value"], 77)
        self.assertEqual(transport.writes[3]["address"], registers.speed_register)
        self.assertEqual(transport.writes[3]["value"], 66)

    def test_initialize_full_mode_saves_after_a5_calibration(self) -> None:
        config = DHGripperConfig(default_force=60, default_speed=50)
        registers = config.registers
        transport = FakeTransport(
            {
                registers.initialization_state_register: [0, 2, 1, 1],
                registers.gripper_state_register: [0, 0, 0, 0],
                registers.current_position_register: [1000, 1000, 1000, 1000],
            }
        )
        gripper = DHGripper(transport, config=config)

        status = gripper.initialize(init_mode="full", timeout_s=0.5, poll_interval_s=0.0)

        self.assertTrue(status.is_initialized)
        self.assertEqual(transport.writes[0]["address"], registers.initialize_command_register)
        self.assertEqual(transport.writes[0]["value"], 0x00A5)
        self.assertEqual(transport.writes[1]["address"], registers.save_configuration_register)
        self.assertEqual(transport.writes[1]["value"], 0x0001)

    def test_initialize_quick_mode_writes_initialization_direction_first(self) -> None:
        config = DHGripperConfig(default_force=70, default_speed=55)
        registers = config.registers
        transport = FakeTransport(
            {
                registers.initialization_state_register: [0, 2, 1, 1],
                registers.gripper_state_register: [0, 0, 0, 0],
                registers.current_position_register: [0, 0, 0, 0],
            }
        )
        gripper = DHGripper(transport, config=config)

        gripper.initialize(
            init_mode="quick",
            initialization_direction="close",
            timeout_s=0.5,
            poll_interval_s=0.0,
        )

        self.assertEqual(transport.writes[0]["address"], registers.initialization_direction_register)
        self.assertEqual(transport.writes[0]["value"], 1)
        self.assertEqual(transport.writes[1]["address"], registers.initialize_command_register)
        self.assertEqual(transport.writes[1]["value"], 0x0001)

    def test_close_until_object_detected_freezes_current_position(self) -> None:
        config = DHGripperConfig()
        registers = config.registers
        transport = FakeTransport(
            {
                registers.initialization_state_register: [1, 1, 1],
                registers.gripper_state_register: [0, 2, 2],
                registers.current_position_register: [820, 342, 342],
            }
        )
        gripper = DHGripper(transport, config=config)

        result = gripper.close_until_object_detected(timeout_s=0.5, poll_interval_s=0.0)

        self.assertEqual(result.outcome, "object_detected")
        self.assertEqual(result.frozen_position, 342)
        self.assertEqual(transport.writes[0]["address"], registers.position_register)
        self.assertEqual(transport.writes[0]["value"], config.close_position)
        self.assertEqual(transport.writes[1]["address"], registers.position_register)
        self.assertEqual(transport.writes[1]["value"], 342)

    def test_close_until_object_detected_reports_empty_close(self) -> None:
        config = DHGripperConfig()
        registers = config.registers
        transport = FakeTransport(
            {
                registers.initialization_state_register: [1, 1],
                registers.gripper_state_register: [0, 1],
                registers.current_position_register: [400, 0],
            }
        )
        gripper = DHGripper(transport, config=config)

        result = gripper.close_until_object_detected(timeout_s=0.5, poll_interval_s=0.0)

        self.assertEqual(result.outcome, "closed_without_object")
        self.assertEqual(result.frozen_position, config.close_position)

    def test_cli_open_dry_run_does_not_require_sdk(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = main(["open"])
        output = buffer.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("dry-run", output)
        self.assertIn('"command": "open"', output)
        self.assertIn('"model_name": "PGI-140-80"', output)


if __name__ == "__main__":
    unittest.main()
