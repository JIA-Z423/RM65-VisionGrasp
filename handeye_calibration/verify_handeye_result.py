from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from handeye_calibrate import (
    estimate_aruco_pose,
    estimate_chessboard_pose,
    load_camera_matrix,
    load_config,
    load_distortion,
    resolve_path,
    rotation_angle_deg,
    validate_rigid_transform,
)
from handeye_runtime import (
    apply_base_camera_transform,
    ensure_transform4x4,
    invert_transform,
    load_base_camera_transform,
    ndarray_to_builtin,
    rm65_record_to_base_gripper,
    transform_to_pose_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="?? handeye_result.json???????????????????????")
    parser.add_argument("--config", default="handeye_calibration/handeye_config.example.yaml", help="????????")
    parser.add_argument(
        "--handeye_result",
        default="handeye_calibration/temp/handeye_result.json",
        help="?????????Linux ???? handeye_result.json",
    )
    parser.add_argument("--image_dir", default="handeye_calibration/validation/images", help="??????")
    parser.add_argument("--robot_pose_dir", default="handeye_calibration/validation/robot_poses", help="??????? JSON ??")
    parser.add_argument("--image_glob", default="*.png", help="????????")
    parser.add_argument("--output", default="handeye_calibration/temp/handeye_validation_report.json", help="????????")
    parser.add_argument("--max_mean_translation_mm", type=float, default=5.0, help="????????????")
    parser.add_argument("--max_max_translation_mm", type=float, default=10.0, help="????????????")
    parser.add_argument("--max_mean_rotation_deg", type=float, default=1.0, help="???????????")
    parser.add_argument("--max_max_rotation_deg", type=float, default=2.0, help="???????????")
    return parser.parse_args()


def load_image_bgr(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def estimate_target_pose_from_path(
    image_path: Path,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    target_cfg: dict[str, Any],
) -> np.ndarray | None:
    image_bgr = load_image_bgr(image_path)
    if image_bgr is None:
        return None
    target_type = str(target_cfg["type"]).lower()
    if target_type == "chessboard":
        return estimate_chessboard_pose(image_bgr, camera_matrix, distortion, target_cfg, None)
    if target_type == "aruco_single":
        return estimate_aruco_pose(image_bgr, camera_matrix, distortion, target_cfg, None)
    raise ValueError(f"???? target.type: {target_cfg['type']}")


def extract_reference_gripper_target(handeye_document: dict[str, Any]) -> np.ndarray:
    selected_result = handeye_document.get("selected_result")
    if isinstance(selected_result, dict):
        consistency = selected_result.get("consistency")
        if isinstance(consistency, dict) and "T_gripper_target_first" in consistency:
            return ensure_transform4x4(consistency["T_gripper_target_first"])
    raise RuntimeError(
        "handeye_result ??? selected_result.consistency.T_gripper_target_first?"
        "??????????????????? handeye_calibrate.py ???"
    )


def compute_summary(errors: list[dict[str, Any]]) -> dict[str, Any]:
    translation_errors = np.array([item["translation_error_mm"] for item in errors], dtype=np.float64)
    rotation_errors = np.array([item["rotation_error_deg"] for item in errors], dtype=np.float64)
    return {
        "sample_count": int(len(errors)),
        "mean_translation_error_mm": float(translation_errors.mean()),
        "median_translation_error_mm": float(np.median(translation_errors)),
        "rms_translation_error_mm": float(np.sqrt(np.mean(np.square(translation_errors)))),
        "max_translation_error_mm": float(translation_errors.max()),
        "mean_rotation_error_deg": float(rotation_errors.mean()),
        "median_rotation_error_deg": float(np.median(rotation_errors)),
        "rms_rotation_error_deg": float(np.sqrt(np.mean(np.square(rotation_errors)))),
        "max_rotation_error_deg": float(rotation_errors.max()),
    }


def resolve_pairs(image_dir: Path, robot_pose_dir: Path, image_glob: str) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.glob(image_glob)):
        robot_path = robot_pose_dir / f"{image_path.stem}.json"
        pairs.append((image_path, robot_path))
    return pairs


def build_report_document(
    *,
    handeye_result_path: Path,
    base_camera_transform: np.ndarray,
    reference_gripper_target: np.ndarray,
    summary: dict[str, Any],
    thresholds: dict[str, Any],
    sample_reports: list[dict[str, Any]],
    skipped_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    mean_translation_ok = summary["mean_translation_error_mm"] <= thresholds["max_mean_translation_mm"]
    max_translation_ok = summary["max_translation_error_mm"] <= thresholds["max_max_translation_mm"]
    mean_rotation_ok = summary["mean_rotation_error_deg"] <= thresholds["max_mean_rotation_deg"]
    max_rotation_ok = summary["max_rotation_error_deg"] <= thresholds["max_max_rotation_deg"]
    suspicious_samples = sorted(
        sample_reports,
        key=lambda item: (item["translation_error_mm"], item["rotation_error_deg"]),
        reverse=True,
    )[:5]
    return {
        "handeye_result_path": str(handeye_result_path),
        "base_camera": transform_to_pose_dict(base_camera_transform),
        "reference_gripper_target": transform_to_pose_dict(reference_gripper_target),
        "summary": summary,
        "thresholds": thresholds,
        "quality_assessment": {
            "pass": bool(mean_translation_ok and max_translation_ok and mean_rotation_ok and max_rotation_ok),
            "mean_translation_ok": bool(mean_translation_ok),
            "max_translation_ok": bool(max_translation_ok),
            "mean_rotation_ok": bool(mean_rotation_ok),
            "max_rotation_ok": bool(max_rotation_ok),
        },
        "suspicious_samples": suspicious_samples,
        "samples": sample_reports,
        "skipped_samples": skipped_samples,
    }


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    output_path = Path(args.output)
    handeye_result_path = Path(args.handeye_result)
    image_dir = Path(args.image_dir)
    robot_pose_dir = Path(args.robot_pose_dir)

    config = load_config(config_path)
    config_dir = config_path.parent
    target_cfg = config["target"]
    camera_cfg = config["camera"]
    camera_matrix = load_camera_matrix(resolve_path(config_dir, camera_cfg.get("K_path")))
    distortion_path = camera_cfg.get("dist_path") or camera_cfg.get("distortion_path")
    distortion = load_distortion(resolve_path(config_dir, distortion_path))

    handeye_document = json.loads(handeye_result_path.read_text(encoding="utf-8"))
    base_camera_transform = validate_rigid_transform(
        "T_base_camera",
        load_base_camera_transform(handeye_result_path),
    )
    reference_gripper_target = validate_rigid_transform(
        "T_gripper_target_reference",
        extract_reference_gripper_target(handeye_document),
    )

    sample_reports: list[dict[str, Any]] = []
    skipped_samples: list[dict[str, Any]] = []
    pairs = resolve_pairs(image_dir, robot_pose_dir, args.image_glob)
    if not pairs:
        raise SystemExit(f"??????????: {image_dir} ({args.image_glob})")
    for image_path, robot_path in pairs:
        if not robot_path.exists():
            skipped_samples.append({"sample": image_path.stem, "reason": f"?????????: {robot_path}"})
            continue
        try:
            robot_record = json.loads(robot_path.read_text(encoding="utf-8"))
            base_gripper_transform = validate_rigid_transform(
                f"{robot_path.name}.T_base_gripper",
                rm65_record_to_base_gripper(robot_record),
            )
            camera_target_candidate = estimate_target_pose_from_path(image_path, camera_matrix, distortion, target_cfg)
            if camera_target_candidate is None:
                skipped_samples.append({"sample": image_path.stem, "reason": "???????"})
                continue
            camera_target_transform = validate_rigid_transform(
                f"{image_path.name}.T_camera_target",
                camera_target_candidate,
            )
        except Exception as exc:
            skipped_samples.append({"sample": image_path.stem, "reason": str(exc)})
            continue

        base_target_vision = validate_rigid_transform(
            f"{image_path.name}.T_base_target_vision",
            apply_base_camera_transform(base_camera_transform, camera_target_transform),
        )
        base_target_robot = validate_rigid_transform(
            f"{robot_path.name}.T_base_target_robot",
            base_gripper_transform @ reference_gripper_target,
        )
        delta_transform = validate_rigid_transform(
            f"{image_path.name}.delta_transform",
            invert_transform(base_target_robot) @ base_target_vision,
        )
        recovered_gripper_target = validate_rigid_transform(
            f"{image_path.name}.T_gripper_target_recovered",
            invert_transform(base_gripper_transform) @ base_camera_transform @ camera_target_transform,
        )
        delta_gripper_target = validate_rigid_transform(
            f"{image_path.name}.delta_gripper_target",
            invert_transform(reference_gripper_target) @ recovered_gripper_target,
        )

        sample_reports.append(
            {
                "sample": image_path.stem,
                "image_path": str(image_path),
                "robot_pose_path": str(robot_path),
                "translation_error_mm": float(np.linalg.norm(delta_transform[:3, 3]) * 1000.0),
                "rotation_error_deg": float(rotation_angle_deg(np.eye(3, dtype=np.float64), delta_transform[:3, :3])),
                "gripper_target_translation_error_mm": float(np.linalg.norm(delta_gripper_target[:3, 3]) * 1000.0),
                "gripper_target_rotation_error_deg": float(rotation_angle_deg(np.eye(3, dtype=np.float64), delta_gripper_target[:3, :3])),
                "T_base_target_vision": ndarray_to_builtin(base_target_vision),
                "T_base_target_robot": ndarray_to_builtin(base_target_robot),
                "delta_transform": ndarray_to_builtin(delta_transform),
                "T_gripper_target_recovered": ndarray_to_builtin(recovered_gripper_target),
            }
        )

    if not sample_reports:
        raise SystemExit(f"?????????????: {len(skipped_samples)}")

    summary = compute_summary(sample_reports)
    thresholds = {
        "max_mean_translation_mm": float(args.max_mean_translation_mm),
        "max_max_translation_mm": float(args.max_max_translation_mm),
        "max_mean_rotation_deg": float(args.max_mean_rotation_deg),
        "max_max_rotation_deg": float(args.max_max_rotation_deg),
    }
    report = build_report_document(
        handeye_result_path=handeye_result_path,
        base_camera_transform=base_camera_transform,
        reference_gripper_target=reference_gripper_target,
        summary=summary,
        thresholds=thresholds,
        sample_reports=sample_reports,
        skipped_samples=skipped_samples,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    qa = report["quality_assessment"]
    print(f"?????: {summary['sample_count']}")
    print(f"?????: {len(skipped_samples)}")
    print(
        "????(mm): "
        f"mean={summary['mean_translation_error_mm']:.3f}, "
        f"median={summary['median_translation_error_mm']:.3f}, "
        f"rms={summary['rms_translation_error_mm']:.3f}, "
        f"max={summary['max_translation_error_mm']:.3f}"
    )
    print(
        "????(deg): "
        f"mean={summary['mean_rotation_error_deg']:.3f}, "
        f"median={summary['median_rotation_error_deg']:.3f}, "
        f"rms={summary['rms_rotation_error_deg']:.3f}, "
        f"max={summary['max_rotation_error_deg']:.3f}"
    )
    print(f"????: {'PASS' if qa['pass'] else 'FAIL'}")
    print(f"????: {output_path}")
    print("??????:")
    for item in report["suspicious_samples"]:
        print(
            f"  {item['sample']}: "
            f"trans={item['translation_error_mm']:.3f} mm, "
            f"rot={item['rotation_error_deg']:.3f} deg"
        )


if __name__ == "__main__":
    main()
