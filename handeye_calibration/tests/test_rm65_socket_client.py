from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
HAND_EYE_DIR = ROOT_DIR / "handeye_calibration"


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rm65_socket_client = _load_module("rm65_socket_client", HAND_EYE_DIR / "rm65_socket_client.py")
rm65_official_sdk = _load_module("rm65_official_sdk", HAND_EYE_DIR / "rm65_official_sdk.py")
try:
    handeye_runtime = _load_module("handeye_runtime", HAND_EYE_DIR / "handeye_runtime.py")
except ModuleNotFoundError:
    handeye_runtime = None


class RM65SocketClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.arm_state_reply = {
            "state": "current_arm_state",
            "arm_state": {
                "joint": [100, 200, 300, 400, 500, 600],
                "pose": [100000, 200000, 30000, 400, 500, 600],
                "err": [0],
            },
        }

    def test_decode_current_arm_state_scales_joint_position_and_euler(self) -> None:
        decoded = rm65_socket_client.decode_current_arm_state(self.arm_state_reply)
        self.assertEqual(decoded["joint_deg"], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertAlmostEqual(decoded["pose"]["position_m"]["x"], 0.1)
        self.assertAlmostEqual(decoded["pose"]["position_m"]["y"], 0.2)
        self.assertAlmostEqual(decoded["pose"]["position_m"]["z"], 0.03)
        self.assertAlmostEqual(decoded["pose"]["euler_rad"]["rx"], 0.4)
        self.assertAlmostEqual(decoded["pose"]["euler_rad"]["ry"], 0.5)
        self.assertAlmostEqual(decoded["pose"]["euler_rad"]["rz"], 0.6)

    def test_position_scaling_uses_meters_not_millimeters(self) -> None:
        decoded = rm65_socket_client.decode_current_arm_state(
            {
                "state": "current_arm_state",
                "arm_state": {
                    "joint": [0, 0, 0, 0, 0, 0],
                    "pose": [1234, 0, 0, 0, 0, 0],
                    "err": [0],
                },
            }
        )
        self.assertAlmostEqual(decoded["pose"]["position_m"]["x"], 0.001234)

    def test_require_base_work_frame_rejects_non_base(self) -> None:
        with self.assertRaisesRegex(ValueError, "不是 Base"):
            rm65_socket_client.require_base_work_frame(
                {
                    "state": "current_work_frame",
                    "frame_name": "work2_frame",
                    "pose": [0, 0, 0, 0, 0, 0],
                }
            )

    def test_decode_current_work_frame_accepts_official_sdk_shape(self) -> None:
        decoded = rm65_socket_client.decode_current_work_frame(
            {
                "name": "Base",
                "pose": [0.04, -0.37, 0.27, 3.141593, 0.0, 0.0],
                "payload": 0.0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
            }
        )
        self.assertEqual(decoded["frame_name"], "Base")
        self.assertAlmostEqual(decoded["pose"]["position_m"]["x"], 0.04)
        self.assertAlmostEqual(decoded["pose"]["position_m"]["y"], -0.37)
        self.assertAlmostEqual(decoded["pose"]["euler_rad"]["rx"], 3.141593)

    def test_decode_current_tool_frame_scales_payload_and_center_of_mass(self) -> None:
        decoded = rm65_socket_client.decode_current_tool_frame(
            {
                "state": "current_tool_frame",
                "tool_name": "Arm_Tip",
                "pose": [1000, 2000, 3000, 100, 200, 300],
                "payload": 2500,
                "position": [1000, 2000, 3000],
            }
        )
        self.assertEqual(decoded["tool_name"], "Arm_Tip")
        self.assertAlmostEqual(decoded["pose"]["position_m"]["x"], 0.001)
        self.assertAlmostEqual(decoded["payload_kg"], 2.5)
        self.assertAlmostEqual(decoded["center_of_mass_mm"]["x"], 1.0)
        self.assertAlmostEqual(decoded["center_of_mass_mm"]["y"], 2.0)
        self.assertAlmostEqual(decoded["center_of_mass_mm"]["z"], 3.0)

    def test_decode_current_tool_frame_accepts_official_sdk_shape(self) -> None:
        decoded = rm65_socket_client.decode_current_tool_frame(
            {
                "name": "Arm_Tip",
                "pose": [0.04, -0.37, 0.27, 3.141593, 0.0, 0.0],
                "payload": 2.5,
                "x": 0.001,
                "y": 0.002,
                "z": 0.003,
            }
        )
        self.assertEqual(decoded["tool_name"], "Arm_Tip")
        self.assertAlmostEqual(decoded["pose"]["position_m"]["x"], 0.04)
        self.assertAlmostEqual(decoded["payload_kg"], 2.5)
        self.assertAlmostEqual(decoded["center_of_mass_mm"]["x"], 1.0)
        self.assertAlmostEqual(decoded["center_of_mass_mm"]["y"], 2.0)
        self.assertAlmostEqual(decoded["center_of_mass_mm"]["z"], 3.0)

    def test_decode_current_arm_state_accepts_official_sdk_shape(self) -> None:
        decoded = rm65_socket_client.decode_current_arm_state(
            {
                "joint": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
                "pose": [0.04, -0.37, 0.27, 3.141593, 0.0, 0.0],
                "err": {"err_len": 0, "err": []},
            }
        )
        self.assertEqual(decoded["joint_deg"], [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        self.assertAlmostEqual(decoded["pose"]["position_m"]["z"], 0.27)
        self.assertAlmostEqual(decoded["pose"]["euler_rad"]["rx"], 3.141593)
        self.assertEqual(decoded["err"], [])

    def test_decode_current_arm_state_accepts_official_sdk_string_err_codes(self) -> None:
        decoded = rm65_socket_client.decode_current_arm_state(
            {
                "joint": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
                "pose": [0.04, -0.37, 0.27, 3.141593, 0.0, 0.0],
                "err": {"err_len": 2, "err": ["17", "-3"]},
            }
        )
        self.assertEqual(decoded["err"], [17, -3])

    def test_generated_sample_json_is_compatible_with_handeye_runtime(self) -> None:
        if handeye_runtime is None:
            self.skipTest("当前环境未安装 numpy，跳过 handeye_runtime 兼容性验证")
        sample_document = rm65_socket_client.build_handeye_sample_document(
            sample_id="sample_001",
            host="192.168.1.18",
            port=8080,
            work_frame_name="Base",
            arm_state_reply=self.arm_state_reply,
            timestamp_utc="2026-04-11T12:34:56.789Z",
        )
        transform = handeye_runtime.rm65_record_to_base_gripper(sample_document)
        expected_rotation = handeye_runtime.euler_xyz_to_rotation_matrix([0.4, 0.5, 0.6])
        expected_transform = handeye_runtime.make_transform(expected_rotation, [0.1, 0.2, 0.03])
        self.assertEqual(transform.shape, (4, 4))
        self.assertEqual(expected_transform.shape, (4, 4))
        for row_index in range(4):
            for col_index in range(4):
                self.assertAlmostEqual(transform[row_index, col_index], expected_transform[row_index, col_index])


class _FakeEnum:
    RM_MODEL_RM_65_E = "RM65"
    RM_MODEL_RM_B_E = "RM_B"


class _FakeAlgo:
    def __init__(self, arm_model, force_type):
        self.arm_model = arm_model
        self.force_type = force_type
        self.mount_angle = None

    def rm_algo_set_angle(self, x, y, z):
        self.mount_angle = (x, y, z)

    def rm_algo_forward_kinematics(self, joint_deg, flag):
        if flag == 0:
            return [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
        if flag == 1:
            return [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        raise AssertionError("unexpected flag")

    def rm_algo_version(self):
        return "fake-sdk-1.0"


class _FakeBindings:
    rm_robot_arm_model_e = _FakeEnum
    rm_force_type_e = _FakeEnum
    Algo = _FakeAlgo


class RM65OfficialSdkTests(unittest.TestCase):
    def test_forward_kinematics_prefers_official_quaternion_and_euler(self) -> None:
        resolved = rm65_official_sdk.resolve_pose_via_forward_kinematics(
            [1, 2, 3, 4, 5, 6],
            arm_model_name="RM_MODEL_RM_65_E",
            force_type_name="RM_MODEL_RM_B_E",
            mount_angle_deg=(10.0, 20.0, 30.0),
            bindings=_FakeBindings,
        )
        self.assertEqual(resolved["pose_source"], "official_sdk_forward_kinematics")
        self.assertAlmostEqual(resolved["pose"]["position_m"]["x"], 0.1)
        self.assertAlmostEqual(resolved["pose"]["quaternion_wxyz"]["w"], 1.0)
        self.assertAlmostEqual(resolved["pose"]["euler_rad"]["rz"], 0.6)
        self.assertEqual(resolved["robot_metadata"]["arm_model"], "RM_MODEL_RM_65_E")
        self.assertEqual(resolved["robot_metadata"]["force_type"], "RM_MODEL_RM_B_E")
        self.assertEqual(resolved["robot_metadata"]["mount_angle_deg"], {"x": 10.0, "y": 20.0, "z": 30.0})
        self.assertEqual(resolved["robot_metadata"]["algo_version"], "fake-sdk-1.0")


if __name__ == "__main__":
    unittest.main()
