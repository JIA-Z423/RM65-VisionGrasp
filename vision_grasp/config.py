"""Load runtime options and resolve resource paths relative to the YAML file."""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.yaml"


@dataclass(frozen=True)
class Target:
    class_id: int
    mesh_path: Path
    mesh_scale: float
    symmetries: list[list[list[float]]] | None = None


@dataclass(frozen=True)
class ToolPart:
    tool_category: str
    grasp_part: str
    mesh_path: Path
    mesh_scale: float
    description: str = ""
    symmetries: list[list[list[float]]] | None = None


def _resource_path(directory, value):
    return (directory / Path(value).expanduser()).resolve() if value is not None else None


def _read_yaml(path):
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        # PyYAML's diagnostic can quote a line containing credentials.
        mark = getattr(exc, "problem_mark", None)
        location = f":{mark.line + 1}:{mark.column + 1}" if mark is not None else ""
        raise ValueError(f"Invalid YAML in {path}{location}") from None
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def _load_tool_parts(config, directory):
    if not isinstance(config.get("vlm"), dict):
        raise ValueError("Configure the vlm settings in YAML")
    catalog = config.get("tool_parts")
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError("Configure at least one local CAD model in tool_parts")

    parts = {}
    for model_id, options in catalog.items():
        if not isinstance(model_id, str) or not model_id.strip() or not isinstance(options, dict):
            raise ValueError("Each tool_parts entry needs a non-empty string ID and a mapping")
        for key in ("tool_category", "grasp_part", "mesh_path"):
            if not isinstance(options.get(key), str) or not options[key].strip():
                raise ValueError(f"tool_parts.{model_id}.{key} must be a non-empty string")
        if not isinstance(options.get("description", ""), str):
            raise ValueError(f"tool_parts.{model_id}.description must be a string")
        mesh_scale = options.get("mesh_scale")
        if (isinstance(mesh_scale, bool) or not isinstance(mesh_scale, (int, float))
                or not math.isfinite(mesh_scale) or mesh_scale <= 0):
            raise ValueError(f"tool_parts.{model_id}.mesh_scale must be positive and finite")
        mesh_path = _resource_path(directory, options["mesh_path"])
        parts[model_id] = ToolPart(**{**options, "mesh_path": mesh_path})
    config["tool_parts"] = parts


def load_vlm_config(path):
    """Read the VLM catalog without requiring the camera or pose sections."""
    path = Path(path).expanduser().resolve()
    config = _read_yaml(path)
    _load_tool_parts(config, path.parent)
    return config


def load_config(path, *, include_vlm=True):
    path = Path(path).expanduser().resolve()
    config = _read_yaml(path)

    config["handeye_result"] = _resource_path(path.parent, config.get("handeye_result"))
    for section, keys in (
        ("camera", ("intrinsics_path", "distortion_path")),
        ("detection", ("yolo_weights", "sam_weights")),
        ("pose", ("score_config", "score_checkpoint", "refine_config", "refine_checkpoint")),
    ):
        for key in keys:
            if key in config[section]:
                config[section][key] = _resource_path(path.parent, config[section][key])

    targets = {}
    for name, options in config.get("targets", {}).items():
        mesh_path = _resource_path(path.parent, options["mesh_path"])
        targets[name] = Target(**{**options, "mesh_path": mesh_path})
    config["targets"] = targets
    if include_vlm and ("vlm" in config or "tool_parts" in config):
        _load_tool_parts(config, path.parent)
    return config
