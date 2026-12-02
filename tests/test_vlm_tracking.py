import io
import os
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vision_grasp.__main__ import main
from vision_grasp.camera import Frame
from vision_grasp.config import DEFAULT_CONFIG, load_config
from vision_grasp.detection import Segmentation, Segmenter
from vision_grasp.grasp import plan_grasp
from vision_grasp.perception import VLMTracking
from vision_grasp.pose import PoseEstimate
from vision_grasp.vlm import AffordanceResult


def make_frame(depth):
    image = np.zeros((16, 32, 3), dtype=np.uint8)
    return Frame(image.copy(), image, np.full(image.shape[:2], depth, dtype=np.float32))


class VLMEntrypointTests(unittest.TestCase):
    def test_example_config_initializes_runtime_before_loading_vision_models(self):
        config = load_config(DEFAULT_CONFIG)
        with patch.dict(os.environ, {config["vlm"]["api_key_env"]: "mock-key"}):
            runtime = VLMTracking(config)

        self.assertIsNone(runtime.target_name)

    def test_preview_discards_pose_if_task_changed_during_registration(self):
        task_path = Path("temp/mock-task.txt")
        first_task = "取锤子"
        next_task = "取十字螺丝刀"
        current_task = first_task
        original_read_text = Path.read_text

        def read_text(path, *args, **kwargs):
            if path == task_path:
                return current_task
            return original_read_text(path, *args, **kwargs)

        old_frame, new_frame = make_frame(0.3), make_frame(0.5)
        intrinsics = np.eye(3)
        base_camera = np.eye(4)
        base_camera[:3, 3] = [0.1, 0.2, 0.3]
        camera_object = np.eye(4)
        camera_object[2, 3] = 0.5
        camera_bbox = camera_object.copy()
        camera_bbox[0, 3] = 0.02
        bounds = np.array([[-0.02, -0.03, -0.04], [0.02, 0.03, 0.04]])
        detection = Segmentation(np.array([2, 3, 10, 12]), np.ones(new_frame.depth_m.shape, dtype=bool))
        pose = PoseEstimate(camera_object, camera_bbox, bounds, np.zeros((8, 2)), detection)
        runtime = Mock(target_name=None)

        def estimate(frame, camera_k, task):
            nonlocal current_task
            self.assertIs(camera_k, intrinsics)
            if task == first_task:
                self.assertIs(frame, old_frame)
                runtime.target_name = "hammer_handle"
                current_task = next_task
            else:
                self.assertEqual(task, next_task)
                self.assertIs(frame, new_frame)
                runtime.target_name = "screwdriver_handle"
            return pose

        runtime.update.side_effect = estimate
        stdout = io.StringIO()
        with (
            patch.object(Path, "read_text", autospec=True, side_effect=read_text),
            patch("vision_grasp.__main__.load_handeye", return_value=base_camera),
            patch("vision_grasp.perception.VLMTracking", return_value=runtime),
            patch("vision_grasp.camera.KinectCamera") as camera_factory,
            patch("vision_grasp.grasp.plan_grasp", wraps=plan_grasp) as planner,
            redirect_stdout(stdout),
        ):
            camera = camera_factory.return_value.__enter__.return_value
            camera.read.side_effect = [old_frame, new_frame]
            camera.intrinsics = intrinsics
            status = main(["preview", "--detector", "vlm", "--headless", "--task-file", str(task_path)])

        self.assertEqual(status, 0)
        runtime.reset.assert_called_once()
        planner.assert_called_once()
        observation = planner.call_args.args[0]
        self.assertEqual(observation.target_name, "screwdriver_handle")
        np.testing.assert_array_equal(observation.T_base_object, base_camera @ camera_object)
        np.testing.assert_array_equal(observation.T_base_bbox, base_camera @ camera_bbox)
        self.assertIs(observation.bbox_3d, bounds)
        self.assertNotIn("hammer_handle", stdout.getvalue())


class VLMTrackingTests(unittest.TestCase):
    def setUp(self):
        model_dir = Path(__file__).resolve().parents[1] / "model"
        self.parts = {
            "screwdriver_handle": SimpleNamespace(
                mesh_path=model_dir / "Part_A.obj", mesh_scale=0.001, symmetries=None,
            ),
            "wrench_handle": SimpleNamespace(
                mesh_path=model_dir / "Part_B.obj", mesh_scale=1.0, symmetries=[np.eye(4).tolist()],
            ),
        }
        self.config = {
            "tool_parts": self.parts,
            "vlm": {"retry_interval_s": 2.0},
            "detection": {"sam_weights": Path("weights/sam.pth")},
            "pose": {"tracking_iterations": 1},
        }
        self.bbox = (5.0, 3.0, 17.0, 11.0)
        self.screwdriver = AffordanceResult(
            found=True, tool_category="screwdriver", tool_function="拧十字螺钉",
            grasp_part="handle", model_id="screwdriver_handle", bbox_xyxy=self.bbox,
        )
        self.wrench = AffordanceResult(
            found=True, tool_category="wrench", tool_function="拧螺母",
            grasp_part="handle", model_id="wrench_handle", bbox_xyxy=self.bbox,
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.client = stack.enter_context(patch("vision_grasp.perception.VLMClient")).return_value
        self.segmenter = stack.enter_context(patch("vision_grasp.perception.Segmenter")).return_value
        self.tracker_factory = stack.enter_context(patch("vision_grasp.perception.PoseTracker"))
        self.clock = stack.enter_context(patch("vision_grasp.perception.time.monotonic", return_value=10.0))

    def test_same_frame_registration_and_no_api_calls_during_valid_tracking(self):
        capture = make_frame(0.35)
        intrinsics = np.eye(3)
        self.client.analyze.return_value = self.screwdriver
        tracker = self.tracker_factory.return_value
        runtime = VLMTracking(self.config)

        self.assertIs(runtime.update(capture, intrinsics, "取螺丝刀"), tracker.register.return_value)

        image, task, catalog = self.client.analyze.call_args.args
        self.assertIs(image, capture.color_rgb)
        self.assertEqual(task, "取螺丝刀")
        self.assertEqual(catalog, self.parts)
        segment_call = self.segmenter.segment.call_args
        self.assertIs(segment_call.args[0], capture)
        np.testing.assert_array_equal(segment_call.args[1], self.bbox)
        self.assertTrue(segment_call.kwargs["restrict_to_bbox"])
        reg_frame, reg_intrinsics, segmentation = tracker.register.call_args.args
        self.assertIs(reg_frame, capture)
        self.assertIs(reg_intrinsics, intrinsics)
        self.assertIs(segmentation, self.segmenter.segment.return_value)
        self.assertEqual(runtime.target_name, "screwdriver_handle")

        self.assertIs(runtime.update(make_frame(0.5), intrinsics, "取螺丝刀"), tracker.track.return_value)
        self.client.analyze.assert_called_once()
        self.segmenter.segment.assert_called_once()

    def test_lost_track_reregisters_and_task_change_selects_new_cad(self):
        self.client.analyze.side_effect = [self.screwdriver, self.screwdriver, self.wrench]
        first_tracker, second_tracker = Mock(), Mock()
        first_tracker.track.return_value = None
        self.tracker_factory.side_effect = [first_tracker, second_tracker]
        runtime = VLMTracking(self.config)
        intrinsics = np.eye(3)

        self.assertIsNotNone(runtime.update(make_frame(0.35), intrinsics, "取螺丝刀"))
        self.assertIsNone(runtime.update(make_frame(0.4), intrinsics, "取螺丝刀"))
        self.client.analyze.assert_called_once()
        self.assertIsNone(runtime.target_name)

        self.assertIsNotNone(runtime.update(make_frame(0.45), intrinsics, "取螺丝刀"))
        self.assertEqual(first_tracker.register.call_count, 2)
        self.tracker_factory.assert_called_once()

        self.assertIs(runtime.update(make_frame(0.5), intrinsics, "取扳手"), second_tracker.register.return_value)
        self.assertEqual(self.client.analyze.call_count, 3)
        self.assertEqual(runtime.target_name, "wrench_handle")
        part = self.parts["wrench_handle"]
        self.tracker_factory.assert_called_with(
            part.mesh_path, mesh_scale=part.mesh_scale, symmetries=part.symmetries, **self.config["pose"],
        )

    def test_no_match_obeys_retry_interval(self):
        self.client.analyze.return_value = AffordanceResult(found=False)
        runtime = VLMTracking(self.config)
        intrinsics = np.eye(3)
        capture = make_frame(0.4)

        self.assertIsNone(runtime.update(capture, intrinsics, "取螺丝刀"))
        self.clock.return_value = 11.0
        self.assertIsNone(runtime.update(capture, intrinsics, "取螺丝刀"))
        self.client.analyze.assert_called_once()

        self.clock.return_value = 12.0
        self.assertIsNone(runtime.update(capture, intrinsics, "取螺丝刀"))
        self.assertEqual(self.client.analyze.call_count, 2)
        self.segmenter.segment.assert_not_called()
        self.tracker_factory.assert_not_called()


class SegmenterTests(unittest.TestCase):
    def test_vlm_mask_is_confined_to_box(self):
        frame = make_frame(0.5)
        bbox = np.array([5, 3, 17, 11], dtype=np.float32)
        segmenter = Segmenter.__new__(Segmenter)
        full_mask = np.ones(frame.depth_m.shape, dtype=bool)
        segmenter._sam = Mock()
        segmenter._sam.predict.side_effect = lambda **kwargs: (full_mask[None].copy(), None, None)

        result = segmenter.segment(frame, bbox, restrict_to_bbox=True)

        self.assertIs(segmenter._sam.set_image.call_args.args[0], frame.color_rgb)
        self.assertTrue(result.mask[4:11, 6:17].all())
        self.assertFalse(result.mask[:3].any())
        self.assertFalse(result.mask[12:].any())
        self.assertFalse(result.mask[:, :5].any())
        self.assertFalse(result.mask[:, 18:].any())
        self.assertTrue(segmenter.segment(frame, bbox, confidence=0.9).mask.all())
