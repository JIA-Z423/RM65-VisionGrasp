"""Track an object or preview its pose for Revo1 grasp planning."""

import argparse
import logging
import math
import sys
import time
from dataclasses import asdict
from pprint import pprint


WINDOW = "RM65 VisionGrasp (q: quit, r: re-register)"


def window_key(cv2, delay_ms):
    key = cv2.waitKey(delay_ms) & 0xFF
    try:
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")
    except cv2.error:
        return ord("q")
    return key


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m vision_grasp", description=__doc__)
    parser.add_argument("mode", choices=("track", "preview"))
    parser.add_argument("--config", help="YAML file (default: config.example.yaml)")
    parser.add_argument("--target", help="Target name from targets in the YAML file")
    parser.add_argument("--frame", choices=("camera", "base"), default="camera",
                        help="Coordinate frame printed by track (default: camera)")
    parser.add_argument("--headless", action="store_true", help="Omit the OpenCV window")
    return parser


def load_handeye(path):
    import numpy as np

    from handeye_calibration.handeye_runtime import load_base_camera_transform

    if path is None:
        raise ValueError("Set handeye_result to the eye-to-hand calibration file")
    transform = load_base_camera_transform(path)
    rotation = transform[:3, :3]
    if (not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        raise ValueError(f"Invalid T_base_camera in {path}")
    return transform


def poses_in_frame(estimate, T_base_camera):
    from handeye_calibration.handeye_runtime import apply_base_camera_transform

    poses = estimate.T_camera_object, estimate.T_camera_bbox
    if T_base_camera is None:
        return poses
    return tuple(apply_base_camera_transform(T_base_camera, pose) for pose in poses)


def print_poses(poses, reference):
    import numpy as np

    with np.printoptions(precision=5, suppress=True):
        for frame, transform in zip(("object", "bbox"), poses):
            print(f"T_{reference}_{frame} [m]\n{transform}", flush=True)


def run_vision(config, target_name, target, *, tracking, show_window, T_base_camera):
    from .camera import KinectCamera
    from .detection import DetectorSegmenter
    from .pose import PoseTracker

    reference = "camera" if T_base_camera is None else "base"
    if show_window:
        import cv2

        from .visualization import draw_pose

    timeout_s = float(config["pose_timeout_s"])
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("pose_timeout_s must be a positive, finite number")

    detector = DetectorSegmenter(**config["detection"])
    tracker = PoseTracker(target.mesh_path, mesh_scale=target.mesh_scale,
                          symmetries=target.symmetries, **config["pose"])
    with KinectCamera(**config["camera"]) as camera:
        if show_window:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if tracking:
            print(f"Tracking {target_name}. Press Ctrl+C to quit.", flush=True)
        else:
            print(f"Waiting for a fresh pose of {target_name} (up to {timeout_s:g} s)", flush=True)

        deadline = time.monotonic() + timeout_s if not tracking else math.inf
        next_print = 0.0
        while time.monotonic() < deadline:
            frame = camera.read()
            if frame is not None:
                estimate = tracker.update(frame, camera.intrinsics, detector, target.class_id)
                if show_window:
                    cv2.imshow(WINDOW, draw_pose(frame, camera.intrinsics, estimate, target_name))
                if estimate is not None:
                    now = time.monotonic()
                    if not tracking and now < deadline:
                        return estimate
                    if tracking and now >= next_print:
                        print_poses(poses_in_frame(estimate, T_base_camera), reference)
                        next_print = now + 1.0

            if show_window:
                key = window_key(cv2, 1)
                if key in (ord("q"), 27):
                    return None
                if key == ord("r"):
                    tracker.reset()
        raise TimeoutError(f"No usable pose for {target_name} within {timeout_s:g} seconds")


def run(args, config, target_name, target):
    tracking = args.mode == "track"
    show_window = not args.headless
    if show_window:
        import cv2

    T_base_camera = None
    if not tracking or args.frame == "base":
        T_base_camera = load_handeye(config["handeye_result"])
    try:
        estimate = run_vision(config, target_name, target, tracking=tracking,
                              show_window=show_window, T_base_camera=T_base_camera)
        if tracking or estimate is None:
            return 0

        from .grasp import GraspObservation, plan_grasp

        T_base_object, T_base_bbox = poses_in_frame(estimate, T_base_camera)
        print_poses((T_base_object, T_base_bbox), "base")
        plan = plan_grasp(GraspObservation(target_name, T_base_object, T_base_bbox, estimate.bbox_3d))
        print(f"{target_name} | grasp planning pending")
        if estimate.detection is not None:
            print(f"YOLO confidence: {estimate.detection.confidence:.3f}")
        pprint({
            "hand_joint_targets_deg": asdict(plan.hand_joint_targets_deg),
            "tcp_pose_m_rad": plan.tcp_pose_m_rad,
            "arm_waypoints_m_rad": plan.arm_waypoints_m_rad,
        }, sort_dicts=False)
        if show_window:
            key = window_key(cv2, 100)
            while key not in (ord("q"), 27):
                key = window_key(cv2, 100)
        return 0
    finally:
        if show_window:
            cv2.destroyAllWindows()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    try:
        from .config import DEFAULT_CONFIG, load_config

        config = load_config(args.config or DEFAULT_CONFIG)
        target_name = args.target or config["default_target"]
        if target_name not in config["targets"]:
            raise ValueError(f"Unknown target {target_name!r}. Available: {', '.join(config['targets'])}")
        return run(args, config, target_name, config["targets"][target_name])
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(f"VisionGrasp: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
