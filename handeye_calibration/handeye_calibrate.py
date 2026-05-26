from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from handeye_runtime import (
    ensure_transform4x4,
    invert_transform,
    make_transform,
    ndarray_to_builtin,
    rm65_record_to_base_gripper,
    transform_to_pose_dict,
)


METHOD_NAME_TO_FLAG = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RM65 + Azure Kinect eye-to-hand 手眼标定")
    parser.add_argument("--config", required=True, help="YAML 配置文件路径")
    parser.add_argument("--output", default="", help="可选：覆盖配置里的 output_path")
    return parser.parse_args()


def resolve_path(base_dir: Path, path_value: str | None) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_structured_document(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    if suffix == ".npz":
        return dict(np.load(path, allow_pickle=True))
    if suffix == ".npy":
        return np.load(path, allow_pickle=True)
    if suffix == ".txt":
        return np.loadtxt(path)
    raise ValueError(f"不支持的参数文件格式: {path}")


def _extract_first_present(document: Any, keys: list[str]) -> Any:
    if isinstance(document, dict):
        for key in keys:
            if key in document:
                return document[key]
    return document


def load_camera_matrix(path: Path) -> np.ndarray:
    document = _load_structured_document(path)
    matrix = _extract_first_present(document, ["K_color", "camera_matrix", "K", "intrinsic_matrix"])
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape == (9,):
        matrix = matrix.reshape(3, 3)
    if matrix.shape != (3, 3):
        raise ValueError(f"相机内参必须是 3x3，当前为 {matrix.shape}")
    return matrix


def load_distortion(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros((5, 1), dtype=np.float64)
    document = _load_structured_document(path)
    dist = _extract_first_present(document, ["dist_color", "dist_coeffs", "dist", "distortion"])
    dist = np.asarray(dist, dtype=np.float64).reshape(-1, 1)
    if dist.size == 0:
        return np.zeros((5, 1), dtype=np.float64)
    return dist


def find_sample_pairs(dataset_cfg: dict[str, Any], config_dir: Path) -> list[tuple[Path, Path]]:
    image_dir = resolve_path(config_dir, dataset_cfg["image_dir"])
    robot_pose_dir = resolve_path(config_dir, dataset_cfg["robot_pose_dir"])
    image_glob = dataset_cfg.get("image_glob", "*.png")
    if image_dir is None or robot_pose_dir is None:
        raise ValueError("dataset.image_dir 和 dataset.robot_pose_dir 不能为空")
    robot_map = {path.stem: path for path in robot_pose_dir.glob("*.json")}
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.glob(image_glob)):
        robot_path = robot_map.get(image_path.stem)
        if robot_path is not None:
            pairs.append((image_path, robot_path))
    return pairs


def build_chessboard_object_points(pattern_size: tuple[int, int], square_size_m: float) -> np.ndarray:
    cols, rows = pattern_size
    object_points = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    object_points[:, :2] = grid * float(square_size_m)
    return object_points


def build_chessboard_180_flip_transform(target_cfg: dict[str, Any]) -> np.ndarray:
    pattern_size = tuple(int(v) for v in target_cfg["pattern_size"])
    square_size_m = float(target_cfg["square_size_m"])
    cols, rows = pattern_size
    return make_transform(
        np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        [(cols - 1) * square_size_m, (rows - 1) * square_size_m, 0.0],
    )


def _aruco_dictionary(dict_name: str) -> cv2.aruco.Dictionary:
    aruco_dict_id = getattr(cv2.aruco, dict_name, None)
    if aruco_dict_id is None:
        raise ValueError(f"不支持的 ArUco 字典: {dict_name}")
    return cv2.aruco.getPredefinedDictionary(aruco_dict_id)


def rvec_tvec_to_transform(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    translation = np.asarray(tvec, dtype=np.float64).reshape(3)
    return make_transform(rotation, translation)


def estimate_chessboard_pose(
    image_bgr: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    target_cfg: dict[str, Any],
    debug_image_path: Path | None,
) -> np.ndarray | None:
    pattern_size = tuple(int(v) for v in target_cfg["pattern_size"])
    square_size_m = float(target_cfg["square_size_m"])
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
    if not found:
        found, corners = cv2.findChessboardCorners(gray, pattern_size)
        if found:
            criteria = (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001,
            )
            cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    if not found:
        return None
    object_points = build_chessboard_object_points(pattern_size, square_size_m)
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    if debug_image_path is not None:
        debug_image = image_bgr.copy()
        cv2.drawChessboardCorners(debug_image, pattern_size, corners, found)
        cv2.imwrite(str(debug_image_path), debug_image)
    return rvec_tvec_to_transform(rvec, tvec)


def estimate_aruco_pose(
    image_bgr: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    target_cfg: dict[str, Any],
    debug_image_path: Path | None,
) -> np.ndarray | None:
    dictionary = _aruco_dictionary(target_cfg["dictionary"])
    marker_length_m = float(target_cfg["marker_length_m"])
    marker_id = int(target_cfg.get("marker_id", -1))
    detector_parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, detector_parameters)
    corners, ids, _ = detector.detectMarkers(image_bgr)
    if ids is None or len(ids) == 0:
        return None
    ids = ids.flatten()
    if marker_id >= 0:
        matched_index = next((idx for idx, value in enumerate(ids) if int(value) == marker_id), None)
        if matched_index is None:
            return None
        corners = [corners[matched_index]]
        ids = np.array([ids[matched_index]], dtype=np.int32)
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length_m, camera_matrix, distortion)
    if rvecs is None or len(rvecs) == 0:
        return None
    if debug_image_path is not None:
        debug_image = image_bgr.copy()
        cv2.aruco.drawDetectedMarkers(debug_image, corners, ids)
        cv2.imwrite(str(debug_image_path), debug_image)
    return rvec_tvec_to_transform(rvecs[0], tvecs[0])


def estimate_target_pose(
    image_path: Path,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    target_cfg: dict[str, Any],
    debug_dir: Path | None,
) -> np.ndarray | None:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return None
    debug_image_path = None if debug_dir is None else debug_dir / image_path.name
    target_type = str(target_cfg["type"]).lower()
    if target_type == "chessboard":
        return estimate_chessboard_pose(image_bgr, camera_matrix, distortion, target_cfg, debug_image_path)
    if target_type == "aruco_single":
        return estimate_aruco_pose(image_bgr, camera_matrix, distortion, target_cfg, debug_image_path)
    raise ValueError(f"不支持的 target.type: {target_cfg['type']}")


def rotation_angle_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    rotation_delta = rotation_a.T @ rotation_b
    trace = np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def validate_rigid_transform(name: str, transform: np.ndarray) -> np.ndarray:
    transform = ensure_transform4x4(transform)
    rotation = transform[:3, :3]
    determinant = float(np.linalg.det(rotation))
    orthogonality_error = float(np.linalg.norm(rotation.T @ rotation - np.eye(3, dtype=np.float64)))
    if not np.isfinite(determinant) or not np.isfinite(orthogonality_error):
        raise ValueError(f"{name} ???????????????")
    if abs(determinant - 1.0) > 1e-3 or orthogonality_error > 1e-3:
        raise ValueError(
            f"{name} ?????????????: det={determinant:.6f}, "
            f"orthogonality_error={orthogonality_error:.6e}"
        )
    return transform


def _pairwise_motion_statistics(transforms: list[np.ndarray]) -> dict[str, float]:
    if len(transforms) < 2:
        return {
            "pair_count": 0,
            "min_rotation_deg": 0.0,
            "median_rotation_deg": 0.0,
            "max_rotation_deg": 0.0,
            "min_translation_mm": 0.0,
            "median_translation_mm": 0.0,
            "max_translation_mm": 0.0,
        }
    identity_rotation = np.eye(3, dtype=np.float64)
    rotation_values: list[float] = []
    translation_values_mm: list[float] = []
    for left_index in range(len(transforms) - 1):
        left_inverse = invert_transform(transforms[left_index])
        for right_index in range(left_index + 1, len(transforms)):
            relative_transform = left_inverse @ transforms[right_index]
            rotation_values.append(rotation_angle_deg(identity_rotation, relative_transform[:3, :3]))
            translation_values_mm.append(float(np.linalg.norm(relative_transform[:3, 3]) * 1000.0))
    rotation_array = np.asarray(rotation_values, dtype=np.float64)
    translation_array = np.asarray(translation_values_mm, dtype=np.float64)
    return {
        "pair_count": int(rotation_array.size),
        "min_rotation_deg": float(rotation_array.min()),
        "median_rotation_deg": float(np.median(rotation_array)),
        "max_rotation_deg": float(rotation_array.max()),
        "min_translation_mm": float(translation_array.min()),
        "median_translation_mm": float(np.median(translation_array)),
        "max_translation_mm": float(translation_array.max()),
    }


def diagnose_sample_motion(samples: list[dict[str, Any]]) -> dict[str, Any]:
    gripper_transforms = [validate_rigid_transform(f"sample[{sample['sample']}].T_base_gripper", sample["T_base_gripper"]) for sample in samples]
    target_transforms = [validate_rigid_transform(f"sample[{sample['sample']}].T_camera_target", sample["T_camera_target"]) for sample in samples]
    gripper_motion = _pairwise_motion_statistics(gripper_transforms)
    target_motion = _pairwise_motion_statistics(target_transforms)
    static_target_likely = (
        target_motion["max_rotation_deg"] < 3.0
        and target_motion["max_translation_mm"] < 20.0
        and (gripper_motion["max_rotation_deg"] > 10.0 or gripper_motion["max_translation_mm"] > 50.0)
    )
    insufficient_robot_rotation = gripper_motion["max_rotation_deg"] < 15.0
    issues: list[str] = []
    if static_target_likely:
        issues.append(
            "The target board is almost static in camera view while the robot moved a lot; "
            "for eye-to-hand calibration the board must be rigidly attached to the gripper/end-effector."
        )
    if insufficient_robot_rotation:
        issues.append(
            "Robot orientation change is too small; add larger roll/pitch/yaw changes instead of pure translation."
        )
    return {
        "gripper_motion": gripper_motion,
        "target_motion": target_motion,
        "static_target_likely": static_target_likely,
        "insufficient_robot_rotation": insufficient_robot_rotation,
        "issues": issues,
    }


def format_motion_diagnostics(diagnostics: dict[str, Any]) -> str:
    gripper_motion = diagnostics["gripper_motion"]
    target_motion = diagnostics["target_motion"]
    lines = [
        (
            "Sample motion summary: "
            f"robot max_rot={gripper_motion['max_rotation_deg']:.2f} deg, "
            f"robot max_trans={gripper_motion['max_translation_mm']:.1f} mm; "
            f"target max_rot={target_motion['max_rotation_deg']:.2f} deg, "
            f"target max_trans={target_motion['max_translation_mm']:.1f} mm"
        )
    ]
    lines.extend(f"- {issue}" for issue in diagnostics.get("issues", []))
    return "\n".join(lines)


def evaluate_gripper_target_constancy(samples: list[dict[str, Any]], base_camera_transform: np.ndarray) -> dict[str, Any]:
    gripper_target_list: list[np.ndarray] = []
    for sample in samples:
        base_gripper = sample["T_base_gripper"]
        camera_target = sample["T_camera_target"]
        gripper_target = invert_transform(base_gripper) @ base_camera_transform @ camera_target
        gripper_target_list.append(gripper_target)
    translations = np.stack([transform[:3, 3] for transform in gripper_target_list], axis=0)
    reference_rotation = gripper_target_list[0][:3, :3]
    rotation_errors_deg = [
        rotation_angle_deg(reference_rotation, transform[:3, :3]) for transform in gripper_target_list
    ]
    return {
        "translation_mean_m": translations.mean(axis=0),
        "translation_std_m": translations.std(axis=0),
        "translation_std_mm": float(np.linalg.norm(translations.std(axis=0)) * 1000.0),
        "rotation_to_first_deg": rotation_errors_deg,
        "rotation_std_deg": float(np.std(rotation_errors_deg)),
        "T_gripper_target_first": gripper_target_list[0],
    }


def assess_consistency_quality(consistency: dict[str, Any]) -> dict[str, Any]:
    translation_std_mm = float(consistency["translation_std_mm"])
    rotation_std_deg = float(consistency["rotation_std_deg"])
    translation_threshold_mm = 20.0
    rotation_threshold_deg = 2.0
    return {
        "pass": translation_std_mm <= translation_threshold_mm and rotation_std_deg <= rotation_threshold_deg,
        "translation_threshold_mm": translation_threshold_mm,
        "rotation_threshold_deg": rotation_threshold_deg,
        "translation_std_mm": translation_std_mm,
        "rotation_std_deg": rotation_std_deg,
    }


def collect_valid_samples(
    pairs: list[tuple[Path, Path]],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    target_cfg: dict[str, Any],
    debug_dir: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    samples: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for image_path, robot_path in pairs:
        try:
            robot_record = json.loads(robot_path.read_text(encoding="utf-8"))
            base_gripper = validate_rigid_transform(
                f"{robot_path.name}.T_base_gripper",
                rm65_record_to_base_gripper(robot_record),
            )
        except Exception as exc:
            skipped.append({"sample": image_path.stem, "reason": f"机器人位姿读取失败: {exc}"})
            continue
        try:
            camera_target = estimate_target_pose(image_path, camera_matrix, distortion, target_cfg, debug_dir)
        except Exception as exc:
            skipped.append({"sample": image_path.stem, "reason": f"视觉标定板检测失败: {exc}"})
            continue
        if camera_target is None:
            skipped.append({"sample": image_path.stem, "reason": "未检测到标定板"})
            continue
        samples.append(
            {
                "sample": image_path.stem,
                "image_path": str(image_path),
                "robot_pose_path": str(robot_path),
                "T_base_gripper": base_gripper,
                "T_camera_target": camera_target,
            }
        )
    return samples, skipped


def solve_eye_to_hand(
    samples: list[dict[str, Any]],
    method_flag: int,
    motion_diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    base_to_gripper_rotations = []
    base_to_gripper_translations = []
    target_to_camera_rotations = []
    target_to_camera_translations = []
    for sample in samples:
        gripper_base = invert_transform(sample["T_base_gripper"])
        camera_target = sample["T_camera_target"]
        base_to_gripper_rotations.append(gripper_base[:3, :3])
        base_to_gripper_translations.append(gripper_base[:3, 3].reshape(3, 1))
        target_to_camera_rotations.append(camera_target[:3, :3])
        target_to_camera_translations.append(camera_target[:3, 3].reshape(3, 1))
    try:
        rotation, translation = cv2.calibrateHandEye(
            R_gripper2base=base_to_gripper_rotations,
            t_gripper2base=base_to_gripper_translations,
            R_target2cam=target_to_camera_rotations,
            t_target2cam=target_to_camera_translations,
            method=method_flag,
        )
    except cv2.error as exc:
        details = []
        if motion_diagnostics is not None:
            details.append(format_motion_diagnostics(motion_diagnostics))
        details.append(
            "OpenCV hand-eye solve failed. Common causes: "
            "1) the target board is not rigidly attached to the gripper; "
            "2) robot orientation change is too small; "
            "3) checkerboard detection is unstable or the board moved."
        )
        raise RuntimeError("\n".join(details)) from exc
    return validate_rigid_transform("T_base_camera", make_transform(rotation, np.asarray(translation).reshape(3)))


def solve_requested_methods(
    samples: list[dict[str, Any]],
    requested_methods: list[str],
    motion_diagnostics: dict[str, Any] | None = None,
    print_failures: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    method_results: dict[str, dict[str, Any]] = {}
    method_failures: dict[str, str] = {}
    for method_name in requested_methods:
        method_flag = METHOD_NAME_TO_FLAG[method_name]
        try:
            base_camera_transform = solve_eye_to_hand(samples, method_flag, motion_diagnostics)
            consistency = evaluate_gripper_target_constancy(samples, base_camera_transform)
        except Exception as exc:
            method_failures[method_name] = str(exc)
            if print_failures:
                print(f"WARNING: method {method_name} failed")
                print(exc)
            continue
        method_results[method_name] = {
            "T_base_camera": base_camera_transform,
            "consistency": consistency,
        }
    return method_results, method_failures


def select_best_method(method_results: dict[str, dict[str, Any]]) -> str:
    return min(
        method_results,
        key=lambda name: (
            method_results[name]["consistency"]["translation_std_mm"],
            method_results[name]["consistency"]["rotation_std_deg"],
        ),
    )


def _score_method_results(method_results: dict[str, dict[str, Any]]) -> tuple[float, float]:
    if not method_results:
        return (math.inf, math.inf)
    selected_method = select_best_method(method_results)
    consistency = method_results[selected_method]["consistency"]
    return (float(consistency["translation_std_mm"]), float(consistency["rotation_std_deg"]))


def _normalize_flip_mask(mask: list[bool]) -> list[bool]:
    if not mask or not mask[0]:
        return list(mask)
    return [not value for value in mask]


def apply_chessboard_flip_mask(
    samples: list[dict[str, Any]],
    flip_mask: list[bool],
    flip_transform: np.ndarray,
) -> list[dict[str, Any]]:
    if len(samples) != len(flip_mask):
        raise ValueError("flip_mask length must match samples length")
    corrected_samples: list[dict[str, Any]] = []
    for sample, should_flip in zip(samples, flip_mask):
        corrected_sample = dict(sample)
        corrected_sample["chessboard_flipped_180"] = bool(should_flip)
        if should_flip:
            corrected_sample["T_camera_target"] = validate_rigid_transform(
                f"sample[{sample['sample']}].T_camera_target_flipped_180",
                sample["T_camera_target"] @ flip_transform,
            )
        corrected_samples.append(corrected_sample)
    return corrected_samples


def _flip_search_candidate_summary(
    flip_mask: list[bool],
    method_results: dict[str, dict[str, Any]],
    method_failures: dict[str, str],
) -> dict[str, Any]:
    if method_results:
        selected_method = select_best_method(method_results)
        consistency = method_results[selected_method]["consistency"]
        score = {
            "translation_std_mm": float(consistency["translation_std_mm"]),
            "rotation_std_deg": float(consistency["rotation_std_deg"]),
            "selected_method": selected_method,
        }
    else:
        score = {
            "translation_std_mm": None,
            "rotation_std_deg": None,
            "selected_method": "",
        }
    return {
        "flip_mask": list(flip_mask),
        "score": score,
        "method_failures": dict(method_failures),
    }


def search_chessboard_flip_solution(
    samples: list[dict[str, Any]],
    target_cfg: dict[str, Any],
    requested_methods: list[str],
    handeye_cfg: dict[str, Any],
    motion_diagnostics: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
    raw_search_cfg = handeye_cfg.get("chessboard_flip_search", {})
    if isinstance(raw_search_cfg, bool):
        search_cfg = {"enabled": raw_search_cfg}
    elif isinstance(raw_search_cfg, dict):
        search_cfg = raw_search_cfg
    else:
        search_cfg = {}
    enabled = bool(search_cfg.get("enabled", True))
    flip_transform = build_chessboard_180_flip_transform(target_cfg)
    base_document = {
        "enabled": enabled,
        "reason": "",
        "search_strategy": "disabled",
        "global_flip_equivalence": (
            "sample[0] is fixed unflipped; flipping every sample is an equivalent target-frame convention"
        ),
        "flip_transform_target_frame": ndarray_to_builtin(flip_transform),
        "evaluated_candidates": 0,
        "baseline": {},
        "selected": {},
        "per_sample": [],
    }
    if not enabled:
        method_results, method_failures = solve_requested_methods(
            samples,
            requested_methods,
            motion_diagnostics,
            print_failures=True,
        )
        base_document["reason"] = "disabled by handeye.chessboard_flip_search.enabled"
        base_document["selected"] = _flip_search_candidate_summary(
            [False] * len(samples),
            method_results,
            method_failures,
        )
        return samples, method_results, method_failures, base_document

    cache: dict[tuple[bool, ...], tuple[dict[str, dict[str, Any]], dict[str, str]]] = {}

    def evaluate_mask(mask: list[bool]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        normalized_mask = tuple(_normalize_flip_mask(mask))
        if normalized_mask not in cache:
            candidate_samples = apply_chessboard_flip_mask(samples, list(normalized_mask), flip_transform)
            cache[normalized_mask] = solve_requested_methods(
                candidate_samples,
                requested_methods,
                motion_diagnostics,
                print_failures=False,
            )
        return cache[normalized_mask]

    sample_count = len(samples)
    baseline_mask = [False] * sample_count
    baseline_results, baseline_failures = evaluate_mask(baseline_mask)
    best_mask = baseline_mask
    best_results = baseline_results
    best_failures = baseline_failures
    best_score = _score_method_results(best_results)

    exhaustive_variable_limit = int(search_cfg.get("exhaustive_variable_limit", 12))
    if sample_count - 1 <= exhaustive_variable_limit:
        search_strategy = "exhaustive"
        for bits in range(1 << max(sample_count - 1, 0)):
            mask = [False] * sample_count
            for index in range(1, sample_count):
                mask[index] = bool(bits & (1 << (index - 1)))
            method_results, method_failures = evaluate_mask(mask)
            score = _score_method_results(method_results)
            if score < best_score:
                best_mask = list(mask)
                best_results = method_results
                best_failures = method_failures
                best_score = score
    else:
        search_strategy = "coordinate_descent"
        max_coordinate_passes = int(search_cfg.get("max_coordinate_passes", 6))
        seeds = [baseline_mask]
        seeds.extend(
            [[index == seed_index for index in range(sample_count)] for seed_index in range(1, sample_count)]
        )
        for seed in seeds:
            current_mask = _normalize_flip_mask(seed)
            current_results, _ = evaluate_mask(current_mask)
            current_score = _score_method_results(current_results)
            for _ in range(max_coordinate_passes):
                pass_best_mask = current_mask
                pass_best_score = current_score
                for index in range(1, sample_count):
                    trial_mask = list(current_mask)
                    trial_mask[index] = not trial_mask[index]
                    trial_results, _ = evaluate_mask(trial_mask)
                    trial_score = _score_method_results(trial_results)
                    if trial_score < pass_best_score:
                        pass_best_mask = _normalize_flip_mask(trial_mask)
                        pass_best_score = trial_score
                if pass_best_score >= current_score:
                    break
                current_mask = pass_best_mask
                current_score = pass_best_score
            current_results, current_failures = evaluate_mask(current_mask)
            current_score = _score_method_results(current_results)
            if current_score < best_score:
                best_mask = current_mask
                best_results = current_results
                best_failures = current_failures
                best_score = current_score

    corrected_samples = apply_chessboard_flip_mask(samples, best_mask, flip_transform)
    selected_summary = _flip_search_candidate_summary(best_mask, best_results, best_failures)
    selected_summary["flipped_samples"] = [
        sample["sample"] for sample, should_flip in zip(samples, best_mask) if should_flip
    ]
    search_document = {
        **base_document,
        "search_strategy": search_strategy,
        "evaluated_candidates": len(cache),
        "baseline": _flip_search_candidate_summary(baseline_mask, baseline_results, baseline_failures),
        "selected": selected_summary,
        "per_sample": [
            {"sample": sample["sample"], "flipped_180": bool(should_flip)}
            for sample, should_flip in zip(samples, best_mask)
        ],
    }
    return corrected_samples, best_results, best_failures, search_document


def build_result_document(
    config: dict[str, Any],
    selected_method: str,
    method_results: dict[str, dict[str, Any]],
    samples: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    motion_diagnostics: dict[str, Any] | None = None,
    method_failures: dict[str, str] | None = None,
    chessboard_flip_search: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = method_results[selected_method]
    selected_transform = ensure_transform4x4(selected["T_base_camera"])
    result = {
        "selected_method": selected_method,
        "selected_result": {
            "T_base_camera": ndarray_to_builtin(selected_transform),
            **transform_to_pose_dict(selected_transform),
            "consistency": ndarray_to_builtin(selected["consistency"]),
            "quality_assessment": assess_consistency_quality(selected["consistency"]),
        },
        "all_methods": {
            method_name: {
                "T_base_camera": ndarray_to_builtin(method_result["T_base_camera"]),
                **transform_to_pose_dict(method_result["T_base_camera"]),
                "consistency": ndarray_to_builtin(method_result["consistency"]),
                "quality_assessment": assess_consistency_quality(method_result["consistency"]),
            }
            for method_name, method_result in method_results.items()
        },
        "sample_count": len(samples),
        "used_samples": [sample["sample"] for sample in samples],
        "skipped_samples": skipped,
        "motion_diagnostics": ndarray_to_builtin(motion_diagnostics or {}),
        "method_failures": dict(method_failures or {}),
        "chessboard_flip_search": ndarray_to_builtin(chessboard_flip_search or {}),
        "assumptions": {
            "robot_pose_interpretation": "输入 RM65 pose 被视为 T_base_gripper（机器人报告坐标系到 base 的位姿）",
            "handeye_mode": "eye-to-hand",
            "camera_pose_output": "T_base_camera",
            "foundationpose_runtime_chain": "T_base_part = T_base_camera @ T_camera_part",
        },
        "config_snapshot": config,
    }
    return ndarray_to_builtin(result)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    config_dir = config_path.parent

    camera_cfg = config["camera"]
    dataset_cfg = config["dataset"]
    target_cfg = config["target"]
    handeye_cfg = config.get("handeye", {})

    camera_matrix = load_camera_matrix(resolve_path(config_dir, camera_cfg["K_path"]))
    distortion = load_distortion(resolve_path(config_dir, camera_cfg.get("dist_path")))
    pairs = find_sample_pairs(dataset_cfg, config_dir)
    if not pairs:
        raise RuntimeError("没有找到可配对的 image + robot_pose 样本")

    debug_dir = resolve_path(config_dir, dataset_cfg.get("debug_dir"))
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    samples, skipped = collect_valid_samples(pairs, camera_matrix, distortion, target_cfg, debug_dir)
    min_samples = int(handeye_cfg.get("min_samples", 8))
    if len(samples) < min_samples:
        raise RuntimeError(f"Valid samples only {len(samples)}, below minimum requirement {min_samples}")

    motion_diagnostics = diagnose_sample_motion(samples)
    print(format_motion_diagnostics(motion_diagnostics))
    if motion_diagnostics["static_target_likely"]:
        raise RuntimeError(
            "Hand-eye input is inconsistent: the target board is almost static in camera view.\n"
            f"{format_motion_diagnostics(motion_diagnostics)}\n"
            "For eye-to-hand capture, the board must be rigidly attached to the robot gripper/end-effector."
        )

    requested_methods = [
        str(name).upper()
        for name in handeye_cfg.get("methods", ["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"])
    ]
    target_type = str(target_cfg["type"]).lower()
    chessboard_flip_search: dict[str, Any] = {
        "enabled": False,
        "reason": f"target.type is {target_type}, not chessboard",
    }
    if target_type == "chessboard":
        samples, method_results, method_failures, chessboard_flip_search = search_chessboard_flip_solution(
            samples,
            target_cfg,
            requested_methods,
            handeye_cfg,
            motion_diagnostics,
        )
        motion_diagnostics = diagnose_sample_motion(samples)
        print("After chessboard flip search:")
        print(format_motion_diagnostics(motion_diagnostics))
        selected_flip = chessboard_flip_search.get("selected", {})
        flipped_samples = selected_flip.get("flipped_samples", [])
        print(f"Chessboard 180deg flipped samples: {flipped_samples}")
    else:
        method_results, method_failures = solve_requested_methods(
            samples,
            requested_methods,
            motion_diagnostics,
            print_failures=True,
        )

    if not method_results:
        details = [f"- {method}: {message}" for method, message in method_failures.items()]
        raise RuntimeError("All hand-eye methods failed:\n" + "\n".join(details))

    selected_method = select_best_method(method_results)

    result_document = build_result_document(
        config,
        selected_method,
        method_results,
        samples,
        skipped,
        motion_diagnostics=motion_diagnostics,
        method_failures=method_failures,
        chessboard_flip_search=chessboard_flip_search,
    )

    output_path = resolve_path(config_dir, args.output or handeye_cfg.get("output_path", "handeye_result.json"))
    if output_path is None:
        raise RuntimeError("输出路径为空")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result_document, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"有效样本: {len(samples)}")
    print(f"跳过样本: {len(skipped)}")
    print(f"最佳方法: {selected_method}")
    print(f"结果文件: {output_path}")
    quality = result_document["selected_result"]["quality_assessment"]
    if not quality["pass"]:
        print(
            "WARNING: selected_result consistency is poor. "
            f"translation_std_mm={quality['translation_std_mm']:.3f}, "
            f"rotation_std_deg={quality['rotation_std_deg']:.3f}. "
            "Please re-check robot pose semantics, target board rigidity, and sample quality."
        )
    print("T_base_camera:")
    print(np.array(result_document["selected_result"]["matrix4x4"], dtype=np.float64))


if __name__ == "__main__":
    main()
