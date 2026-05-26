from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
HAND_EYE_DIR = ROOT_DIR / "handeye_calibration"
sys.path.insert(0, str(HAND_EYE_DIR))
if "cv2" not in sys.modules:
    sys.modules["cv2"] = types.SimpleNamespace(
        CALIB_HAND_EYE_TSAI=0,
        CALIB_HAND_EYE_PARK=1,
        CALIB_HAND_EYE_HORAUD=2,
        CALIB_HAND_EYE_ANDREFF=3,
        CALIB_HAND_EYE_DANIILIDIS=4,
    )
handeye_calibrate = importlib.import_module("handeye_calibrate")


class ChessboardFlipSearchTest(unittest.TestCase):
    def test_chessboard_flip_transform_is_self_inverse(self) -> None:
        target_cfg = {"pattern_size": [11, 8], "square_size_m": 0.01}

        flip_transform = handeye_calibrate.build_chessboard_180_flip_transform(target_cfg)

        np.testing.assert_allclose(flip_transform[:3, 3], [0.10, 0.07, 0.0])
        np.testing.assert_allclose(flip_transform @ flip_transform, np.eye(4), atol=1e-12)

    def test_search_records_selected_flipped_samples(self) -> None:
        samples = [
            {"sample": "sample_001", "T_camera_target": np.eye(4), "T_base_gripper": np.eye(4)},
            {"sample": "sample_002", "T_camera_target": np.eye(4), "T_base_gripper": np.eye(4)},
            {"sample": "sample_003", "T_camera_target": np.eye(4), "T_base_gripper": np.eye(4)},
        ]
        target_cfg = {"pattern_size": [3, 3], "square_size_m": 0.02}
        expected_mask = [False, True, False]

        def fake_solve_requested_methods(candidate_samples, *_args, **_kwargs):
            mask = [bool(sample.get("chessboard_flipped_180")) for sample in candidate_samples]
            mismatch_count = sum(left != right for left, right in zip(mask, expected_mask))
            return (
                {
                    "FAKE": {
                        "T_base_camera": np.eye(4),
                        "consistency": {
                            "translation_std_mm": float(mismatch_count),
                            "rotation_std_deg": float(mismatch_count),
                            "T_gripper_target_first": np.eye(4),
                        },
                    }
                },
                {},
            )

        with mock.patch.object(handeye_calibrate, "solve_requested_methods", side_effect=fake_solve_requested_methods):
            corrected_samples, method_results, method_failures, search_document = (
                handeye_calibrate.search_chessboard_flip_solution(
                    samples,
                    target_cfg,
                    ["FAKE"],
                    {"chessboard_flip_search": {"exhaustive_variable_limit": 4}},
                    {},
                )
            )

        self.assertEqual([sample["chessboard_flipped_180"] for sample in corrected_samples], expected_mask)
        self.assertEqual(method_failures, {})
        self.assertEqual(method_results["FAKE"]["consistency"]["translation_std_mm"], 0.0)
        self.assertEqual(search_document["selected"]["flipped_samples"], ["sample_002"])
        self.assertEqual(
            search_document["per_sample"],
            [
                {"sample": "sample_001", "flipped_180": False},
                {"sample": "sample_002", "flipped_180": True},
                {"sample": "sample_003", "flipped_180": False},
            ],
        )


if __name__ == "__main__":
    unittest.main()
