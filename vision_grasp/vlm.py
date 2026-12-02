"""Analyze tool affordances with an OpenAI-compatible vision API."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageDraw, ImageOps

from .config import DEFAULT_CONFIG, ToolPart, load_vlm_config


_BOX_FORMATS = {
    "normalized_1000": "[0, 999] 的相对坐标，x = 1000 * 像素 x / 图像宽度，y 按图像高度计算",
    "normalized_1": "[0, 1] 的相对坐标，x = 像素 x / 图像宽度，y 按图像高度计算",
    "pixels": "输入图像原尺寸的像素坐标",
}


class VLMAPIError(RuntimeError):
    """The vision API could not complete the request."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class VLMResponseError(ValueError):
    """The vision API response cannot be used as an affordance result."""


@dataclass(frozen=True)
class AffordanceResult:
    found: bool
    tool_category: str | None = None
    tool_function: str | None = None
    grasp_part: str | None = None
    model_id: str | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict:
        return {
            "found": self.found,
            "tool_category": self.tool_category,
            "tool_function": self.tool_function,
            "grasp_part": self.grasp_part,
            "model_id": self.model_id,
            "bbox_xyxy": list(self.bbox_xyxy) if self.bbox_xyxy is not None else None,
        }


def _option_text(options: dict, key: str) -> str:
    value = options.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"vlm.{key} 必须是非空字符串")
    return value.strip()


def _finite_float(value) -> float:
    if type(value) not in (int, float):
        raise ValueError("需要数值")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("需要有限数值") from exc
    if not math.isfinite(number):
        raise ValueError("需要有限数值")
    return number


def _pixel_box(raw_box, size: tuple[int, int], mode: str) -> tuple[float, float, float, float]:
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        raise VLMResponseError("VLM bbox_xyxy 必须包含四个数值")
    try:
        x1, y1, x2, y2 = map(_finite_float, raw_box)
    except ValueError as exc:
        raise VLMResponseError("VLM bbox_xyxy 必须包含四个有限数值") from exc
    if x1 >= x2 or y1 >= y2:
        raise VLMResponseError("VLM bbox_xyxy 坐标顺序无效或面积为零")

    width, height = size
    scale_x, scale_y = {
        "normalized_1000": (width / 1000.0, height / 1000.0),
        "normalized_1": (float(width), float(height)),
        "pixels": (1.0, 1.0),
    }[mode]
    x1 = max(0.0, min(x1 * scale_x, width - 1.0))
    y1 = max(0.0, min(y1 * scale_y, height - 1.0))
    x2 = max(0.0, min(x2 * scale_x, width - 1.0))
    y2 = max(0.0, min(y2 * scale_y, height - 1.0))
    if x1 >= x2 or y1 >= y2:
        raise VLMResponseError("VLM bbox_xyxy 裁剪后没有有效面积")
    return x1, y1, x2, y2


def _parse_result(
    content: str, tool_parts: dict[str, ToolPart], size: tuple[int, int], mode: str
) -> AffordanceResult:
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, flags=re.IGNORECASE | re.DOTALL)
    try:
        data = json.loads(fenced.group(1) if fenced else content)
    except ValueError as exc:
        raise VLMResponseError("VLM 返回内容无法解析为 JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("found"), bool):
        raise VLMResponseError("VLM 必须返回含布尔字段 found 的 JSON 对象")
    if not data["found"]:
        return AffordanceResult(found=False)

    for key in ("tool_category", "tool_function", "grasp_part", "model_id"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise VLMResponseError(f"VLM 字段 {key} 必须是非空字符串")
    model_id = data["model_id"]
    part = tool_parts.get(model_id)
    if part is None:
        raise VLMResponseError(f"VLM model_id 未在 tool_parts 中配置: {model_id!r}")
    if (data["tool_category"], data["grasp_part"]) != (part.tool_category, part.grasp_part):
        raise VLMResponseError(f"VLM 的工具类别、部件名称与 model_id {model_id!r} 的本地配置不匹配")
    return AffordanceResult(
        found=True,
        tool_category=part.tool_category,
        tool_function=data["tool_function"].strip(),
        grasp_part=part.grasp_part,
        model_id=model_id,
        bbox_xyxy=_pixel_box(data.get("bbox_xyxy"), size, mode),
    )


class VLMClient:
    def __init__(self, options: dict) -> None:
        self._model = _option_text(options, "model")
        base_url = _option_text(options, "base_url").rstrip("/")
        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username is not None or url.query or url.fragment):
            raise ValueError("vlm.base_url 必须是 OpenAI 兼容的 HTTP(S) Base URL")
        self._url = f"{base_url}/chat/completions"
        configured_key = options.get("api_key")
        if configured_key is not None and not isinstance(configured_key, str):
            raise ValueError("vlm.api_key 必须是字符串或 null")
        self._api_key = (configured_key or "").strip()
        if not self._api_key:
            api_key_env = _option_text(options, "api_key_env")
            self._api_key = os.environ.get(api_key_env, "").strip()
            if not self._api_key:
                raise ValueError("请配置 vlm.api_key 或设置 vlm.api_key_env 指定的环境变量")
        self._system_prompt = _option_text(options, "system_prompt")
        self._box_mode = _option_text(options, "bbox_coordinate_mode")
        if self._box_mode not in _BOX_FORMATS:
            raise ValueError(f"vlm.bbox_coordinate_mode 必须是 {', '.join(_BOX_FORMATS)} 之一")

        try:
            self._timeout_s = _finite_float(options.get("timeout_s", 30))
            self._temperature = _finite_float(options.get("temperature", 0))
        except ValueError as exc:
            raise ValueError("vlm.timeout_s 和 vlm.temperature 必须是有限数值") from exc
        if self._timeout_s <= 0 or not 0 <= self._temperature < 2:
            raise ValueError("vlm.timeout_s 必须大于零，vlm.temperature 必须在 [0, 2) 内")
        self._max_tokens = options.get("max_tokens", 512)
        if type(self._max_tokens) is not int or self._max_tokens < 1:
            raise ValueError("vlm.max_tokens 必须是正整数")
        self._json_mode = options.get("json_mode", True)
        if not isinstance(self._json_mode, bool):
            raise ValueError("vlm.json_mode 必须是布尔值")

    def analyze(self, image_rgb, task: str, tool_parts: dict[str, ToolPart]) -> AffordanceResult:
        """Return the selected local tool part and its box in the input RGB image."""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("任务指令必须是非空字符串")
        if not tool_parts:
            raise ValueError("VLM 需要至少一个 tool_parts 配置项")
        if isinstance(image_rgb, Image.Image):
            image = image_rgb
        else:
            try:
                image = Image.fromarray(image_rgb)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError("VLM 需要 H×W×3 的 uint8 RGB 图像") from exc
        if image.mode != "RGB" or min(image.size) < 2:
            raise ValueError("VLM 需要宽度和高度至少为 2 的 RGB 图像")

        catalog = [
            {
                "model_id": model_id,
                "tool_category": part.tool_category,
                "grasp_part": part.grasp_part,
                "description": part.description,
            }
            for model_id, part in tool_parts.items()
        ]
        width, height = image.size
        prompt = (
            f"图像宽度 {width} 像素，高度 {height} 像素。\n"
            f"任务指令（JSON 字符串）：{json.dumps(task.strip(), ensure_ascii=False)}\n"
            f"可选工具部件目录：{json.dumps(catalog, ensure_ascii=False)}"
        )
        schema = (
            "始终只输出一个 JSON 对象，包含 found、tool_category、tool_function、grasp_part、"
            "model_id、bbox_xyxy 六个字段。\n"
            "找到一个可完成任务且图中部件可见的目录项时，found 为 true，"
            "tool_category、grasp_part 和 model_id 原样复制自同一个目录项，"
            "tool_function 用任务指令的语言简述该工具能完成的功能。\n"
            "bbox_xyxy 是指定部件的紧贴边界框，相对于整张图像，以左上角为原点，"
            "按 [x_min, y_min, x_max, y_max] 排列，使用"
            f"{_BOX_FORMATS[self._box_mode]}。\n"
            "无合适的可见目录项时，found 为 false，其余五个字段均为 null。"
        )
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            image_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": f"{self._system_prompt}\n\n{schema}"},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    {"type": "text", "text": prompt},
                ]},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": False,
        }
        if self._json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = requests.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
                timeout=self._timeout_s,
                allow_redirects=False,
            )
        except requests.Timeout:
            raise VLMAPIError(f"VLM API 请求超时（{self._timeout_s:g} 秒）") from None
        except requests.RequestException as exc:
            raise VLMAPIError(f"VLM API 请求失败（{type(exc).__name__}）") from None
        if not 200 <= response.status_code < 300:
            raise VLMAPIError(f"VLM API 返回 HTTP {response.status_code}", response.status_code)
        try:
            choice = response.json()["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise VLMResponseError("VLM API 响应缺少可解析的 choices[0].message.content") from exc
        if choice.get("finish_reason") == "length":
            raise VLMResponseError("VLM 输出达到长度限制，请调大 vlm.max_tokens")
        if not isinstance(content, str) or not content.strip():
            raise VLMResponseError("VLM API 响应没有文本内容")
        return _parse_result(content, tool_parts, image.size, self._box_mode)


def draw_affordance(image: Image.Image, result: AffordanceResult) -> Image.Image:
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    color = (25, 255, 100)
    bbox = None
    if result.bbox_xyxy is None:
        label = "No matching tool"
        x, y = 0, 0
    else:
        bbox = tuple(map(round, result.bbox_xyxy))
        x, y, _, _ = bbox
        label = result.model_id if result.model_id and result.model_id.isascii() else "Grasp part"
        y = max(0, y - 20)
    text_left, _, text_right, _ = draw.textbbox((0, 0), label)
    x = max(0, min(x, image.width - (text_right - text_left) - 6))
    left, top, right, bottom = draw.textbbox((x + 3, y + 3), label)
    draw.rectangle((left - 3, top - 3, right + 3, bottom + 3), fill=(0, 0, 0))
    draw.text((x + 3, y + 3), label, fill=color)
    if bbox is not None:
        draw.rectangle(bbox, outline=color, width=max(1, min(image.size) // 240))
    return overlay


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze tool affordances in a local RGB image.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML configuration file")
    parser.add_argument("--image", type=Path, required=True, help="Local RGB image")
    parser.add_argument("--task", required=True, help="Natural-language task instruction")
    parser.add_argument("--output", type=Path, required=True, help="Annotated output image path")
    args = parser.parse_args(argv)

    try:
        config = load_vlm_config(args.config)
        if args.output.resolve() == args.image.resolve():
            raise ValueError("标注图输出路径必须与输入图不同")
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        result = VLMClient(config["vlm"]).analyze(image, args.task, config["tool_parts"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        draw_affordance(image, result).save(args.output)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(f"VisionGrasp VLM: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
