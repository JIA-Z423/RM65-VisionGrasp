import io
import json
import os
import traceback
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from requests.exceptions import InvalidHeader

from vision_grasp.config import DEFAULT_CONFIG, load_vlm_config
from vision_grasp.vlm import VLMAPIError, VLMClient, VLMResponseError, main


class VLMTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (200, 80))
        self.task = "抓取能够拧紧十字螺钉的工具"
        self.parts = {
            "screwdriver_handle": SimpleNamespace(
                tool_category="screwdriver",
                grasp_part="handle",
                description="十字螺丝刀手柄",
                mesh_path="model/tool_parts/screwdriver_handle.obj",
            ),
        }
        self.options = {
            "model": "qwen3-vl-plus",
            "base_url": "https://example.test/compatible-mode/v1",
            "api_key_env": "TEST_VLM_API_KEY",
            "system_prompt": "选择适合任务的工具和部件。",
            "timeout_s": 5,
            "temperature": 0,
            "max_tokens": 256,
            "bbox_coordinate_mode": "normalized_1000",
        }
        self.answer = {
            "found": True,
            "tool_category": "screwdriver",
            "tool_function": "拧紧十字螺钉",
            "grasp_part": "handle",
            "model_id": "screwdriver_handle",
            "bbox_xyxy": [250, 125, 1000, 750],
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {"TEST_VLM_API_KEY": "mock-key"}))
        self.post = stack.enter_context(patch("vision_grasp.vlm.requests.post"))

    def respond(self, answer):
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": json.dumps(answer)}}]}
        self.post.return_value = response

    def test_multimodal_request_and_non_square_image_conversion(self):
        self.respond(self.answer)

        result = VLMClient(self.options).analyze(self.image, self.task, self.parts)

        self.assertEqual(result.to_dict()["bbox_xyxy"], [50.0, 10.0, 199.0, 60.0])
        self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer mock-key")
        request = self.post.call_args.kwargs["json"]
        self.assertEqual(request["model"], "qwen3-vl-plus")
        content = request["messages"][-1]["content"]
        prompt = next(item["text"] for item in content if item["type"] == "text")
        self.assertIn(self.task, prompt)
        self.assertIn("screwdriver_handle", prompt)
        self.assertNotIn(self.parts["screwdriver_handle"].mesh_path, prompt)
        self.assertTrue(any(
            item["type"] == "image_url" and item["image_url"]["url"].startswith("data:image/")
            for item in content
        ))

    def test_unlisted_model_id_and_mismatched_part_are_rejected(self):
        client = VLMClient(self.options)
        for invalid in ({"model_id": "../model/Part_A.obj"}, {"grasp_part": "tip"}):
            with self.subTest(invalid=invalid):
                self.respond({**self.answer, **invalid})
                with self.assertRaises(VLMResponseError):
                    client.analyze(self.image, self.task, self.parts)

    def test_coordinate_conventions_and_degenerate_boxes(self):
        for mode, bbox in (("normalized_1", [0.25, 0.125, 1, 0.75]), ("pixels", [50, 10, 199, 60])):
            with self.subTest(mode=mode):
                self.respond({**self.answer, "bbox_xyxy": bbox})
                client = VLMClient({**self.options, "bbox_coordinate_mode": mode})
                result = client.analyze(self.image, self.task, self.parts)
                self.assertEqual(result.to_dict()["bbox_xyxy"], [50.0, 10.0, 199.0, 60.0])

        self.respond({**self.answer, "bbox_xyxy": [999, 125, 1000, 750]})
        with self.assertRaises(VLMResponseError):
            VLMClient(self.options).analyze(self.image, self.task, self.parts)

    def test_no_match_produces_no_box_or_model(self):
        self.respond({key: False if key == "found" else None for key in self.answer})

        result = VLMClient(self.options).analyze(self.image, self.task, self.parts)

        self.assertFalse(result.found)
        self.assertIsNone(result.model_id)
        self.assertIsNone(result.bbox_xyxy)

    def test_blank_local_key_falls_back_to_environment(self):
        self.respond(self.answer)
        for local_key in (None, "", "  "):
            with self.subTest(local_key=local_key):
                client = VLMClient({**self.options, "api_key": local_key})
                client.analyze(self.image, self.task, self.parts)
                self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer mock-key")

    def test_local_key_can_work_without_an_environment_setting(self):
        self.respond(self.answer)
        options = {**self.options, "api_key": "  local-test-key  "}
        del options["api_key_env"]

        VLMClient(options).analyze(self.image, self.task, self.parts)

        self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer local-test-key")

    def test_diagnostics_do_not_include_configured_key(self):
        key = "local-test-key"
        with patch.object(Path, "read_text", return_value=f"vlm:\n  api_key: @{key}\n"):
            with self.assertRaisesRegex(ValueError, r"Invalid YAML in .*config\.local\.yaml:2:\d+") as error:
                load_vlm_config("config.local.yaml")
        self.assertNotIn(key, "".join(traceback.format_exception(error.exception)))

        self.post.side_effect = InvalidHeader(f"Invalid Authorization header with {key}")
        client = VLMClient({**self.options, "api_key": key})
        with self.assertRaisesRegex(VLMAPIError, "InvalidHeader") as error:
            client.analyze(self.image, self.task, self.parts)
        self.assertNotIn(key, "".join(traceback.format_exception(error.exception)))

    def test_standalone_outputs_json_and_annotated_image(self):
        self.respond(self.answer)
        stdout = io.StringIO()
        rendered = []
        original_save = Image.Image.save
        local_config = DEFAULT_CONFIG.read_text(encoding="utf-8").replace(
            "  api_key_env:", "  api_key: local-test-key\n  api_key_env:", 1
        )

        def save_image(image, output, *args, **kwargs):
            if hasattr(output, "write"):
                return original_save(image, output, *args, **kwargs)
            rendered.append(image)

        with (
            patch.dict(os.environ, {"DASHSCOPE_API_KEY": "mock-key"}),
            patch.object(Path, "read_text", return_value=local_config),
            patch("PIL.Image.open", return_value=self.image.copy()),
            patch.object(Image.Image, "save", autospec=True, side_effect=save_image),
            redirect_stdout(stdout),
        ):
            status = main(["--config", "config.local.yaml", "--image", "temp/mock-input.png", "--task", self.task,
                           "--output", "temp/mock-output.png"])

        self.assertEqual(status, 0)
        self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer local-test-key")
        self.assertNotIn("local-test-key", stdout.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["bbox_xyxy"], [50.0, 10.0, 199.0, 60.0])
        self.assertEqual(len(rendered), 1)
        self.assertEqual(rendered[0].size, self.image.size)
        self.assertNotEqual(rendered[0].tobytes(), self.image.tobytes())
