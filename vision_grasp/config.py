"""Load runtime options and resolve resource paths relative to the YAML file."""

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


def _resource_path(directory, value):
    return (directory / Path(value).expanduser()).resolve() if value is not None else None


def load_config(path):
    path = Path(path).expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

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
    for name, options in config["targets"].items():
        mesh_path = _resource_path(path.parent, options["mesh_path"])
        targets[name] = Target(**{**options, "mesh_path": mesh_path})
    config["targets"] = targets
    return config
