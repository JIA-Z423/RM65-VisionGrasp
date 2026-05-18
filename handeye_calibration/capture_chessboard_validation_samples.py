from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

try:
    import pyk4a
    from pyk4a import Config, PyK4A
except ImportError as exc:  # pragma: no cover
    raise SystemExit("??? pyk4a???? Linux ???? Azure Kinect SDK ? pyk4a") from exc

from capture_handeye_samples import (
    apply_color_controls,
    decode_color_frame,
    draw_preview_overlay,
    encode_png_bytes,
    format_raw_arm_pose,
    maybe_resize_preview,
    sample_name,
    write_sample_atomically,
)
from rm65_official_sdk import resolve_pose_via_forward_kinematics
from rm65_socket_client import (
    RM65SocketClient,
    build_handeye_sample_document,
    decode_current_arm_state,
    decode_current_tool_frame,
    require_base_work_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="??????????? RGB ??? RM65 ?? JSON????? handeye_result.json")
    parser.add_argument("--rm_host", required=True, help="RM65 ??? IP")
    parser.add_argument("--rm_port", type=int, default=8080, help="RM65 ?????")
    parser.add_argument("--rm_timeout_s", type=float, default=2.0, help="RM65 ??????")
    parser.add_argument("--rm_buffer_size", type=int, default=4096, help="RM65 ???????")
    parser.add_argument("--image_dir", default="handeye_calibration/validation/images", help="????????")
    parser.add_argument("--robot_pose_dir", default="handeye_calibration/validation/robot_poses", help="??????? JSON ????")
    parser.add_argument("--recovery_dir", default="temp/handeye_validation_capture_recovery", help="??????")
    parser.add_argument("--prefix", default="validation", help="?????")
    parser.add_argument("--start_index", type=int, default=1, help="????")
    parser.add_argument("--warmup_sec", type=float, default=2.0, help="??????")
    parser.add_argument("--window_name", default="RM65 Chessboard Validation Capture", help="OpenCV ??????")
    parser.add_argument("--camera_fps", type=int, choices=[5, 15, 30], default=30, help="?????Azure Kinect ??? 30")
    parser.add_argument("--preview_scale", type=float, default=0.5, help="????????????????????")
    parser.add_argument("--exposure_usec", type=int, default=65000, help="???????????")
    parser.add_argument("--gain", type=int, default=170, help="????????????????")
    parser.add_argument("--whitebalance", type=int, default=5000, help="???????????")
    parser.add_argument("--powerline_hz", type=int, choices=[50, 60], default=50, help="?????????? 50Hz")
    parser.add_argument("--auto_exposure", action="store_true", help="??????")
    parser.add_argument("--auto_whitebalance", action="store_true", help="???????")
    parser.add_argument(
        "--robot_pose_source",
        choices=["official_sdk_fk", "json_pose"],
        default="official_sdk_fk",
        help="?????????? official_sdk_fk???????????????",
    )
    parser.add_argument("--arm_model", default="RM_MODEL_RM_65_E", help="????? SDK ????????")
    parser.add_argument("--force_type", default="RM_MODEL_RM_B_E", help="????? SDK ?????????")
    parser.add_argument("--mount_angle_x_deg", type=float, default=0.0, help="?????? X????")
    parser.add_argument("--mount_angle_y_deg", type=float, default=0.0, help="?????? Y????")
    parser.add_argument("--mount_angle_z_deg", type=float, default=0.0, help="?????? Z????")
    parser.add_argument(
        "--allow_non_arm_tip",
        action="store_true",
        help="???????????? Arm_Tip???????????????",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    robot_pose_dir = Path(args.robot_pose_dir)
    recovery_dir = Path(args.recovery_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    robot_pose_dir.mkdir(parents=True, exist_ok=True)
    recovery_dir.mkdir(parents=True, exist_ok=True)

    if not (0 < args.preview_scale <= 1.0):
        raise SystemExit("--preview_scale ??? (0, 1] ???")

    depth_mode = getattr(pyk4a.DepthMode, "OFF", pyk4a.DepthMode.WFOV_2X2BINNED)
    color_format = getattr(pyk4a.ImageFormat, "COLOR_MJPG", None)
    if color_format is None:
        raise SystemExit("?? pyk4a ??? COLOR_MJPG???????? MJPG")

    fps_enum = {
        5: pyk4a.FPS.FPS_5,
        15: pyk4a.FPS.FPS_15,
        30: pyk4a.FPS.FPS_30,
    }[args.camera_fps]
    config = Config(
        color_format=color_format,
        camera_fps=fps_enum,
        color_resolution=pyk4a.ColorResolution.RES_1536P,
        depth_mode=depth_mode,
        synchronized_images_only=False,
    )
    k4a = PyK4A(config)
    k4a.start()
    apply_color_controls(k4a, args)
    time.sleep(args.warmup_sec)

    save_index = args.start_index
    print(f"??????: MJPG, 1536P, {args.camera_fps} FPS")
    print(
        "??????: "
        f"exposure={'auto' if args.auto_exposure else str(args.exposure_usec) + 'us'}, "
        f"gain={args.gain}, "
        f"whitebalance={'auto' if args.auto_whitebalance else str(args.whitebalance) + 'K'}, "
        f"powerline={args.powerline_hz}Hz, "
        f"preview_scale={args.preview_scale}"
    )
    print("????: ???????????? handeye_result.json")
    print("????: s=?????????????, q=??")

    status_message = ""
    try:
        with RM65SocketClient(
            args.rm_host,
            args.rm_port,
            timeout_s=args.rm_timeout_s,
            buffer_size=args.rm_buffer_size,
        ) as rm65:
            work_frame = require_base_work_frame(rm65.get_current_work_frame())
            tool_frame = decode_current_tool_frame(rm65.get_current_tool_frame())
            tool_name = tool_frame["tool_name"]
            if not args.allow_non_arm_tip and tool_name.casefold() != "arm_tip":
                raise SystemExit(
                    "????????? Arm_Tip??? "
                    f"{tool_name}????????????????????????? Arm_Tip?"
                    "????????? --allow_non_arm_tip?"
                )
            if tool_name.casefold() == "arm_tip":
                tool_name = "Arm_Tip"
            frame_name = work_frame["frame_name"]
            print(f"???????: {frame_name}")
            print(f"???????: {tool_name}")
            print(f"???????: {args.robot_pose_source}")

            while True:
                capture = k4a.get_capture()
                frame_bgr = decode_color_frame(capture.color)
                next_sample_id = sample_name(args.prefix, save_index)
                preview = frame_bgr.copy()
                draw_preview_overlay(
                    preview,
                    next_sample_id=next_sample_id,
                    rm_host=args.rm_host,
                    rm_port=args.rm_port,
                    frame_name=frame_name,
                    tool_name=tool_name,
                    pose_source=args.robot_pose_source,
                    status_message=status_message,
                )
                cv2.imshow(args.window_name, maybe_resize_preview(preview, args.preview_scale))
                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    frozen_frame = frame_bgr.copy()
                    image_path = image_dir / f"{next_sample_id}.png"
                    json_path = robot_pose_dir / f"{next_sample_id}.json"
                    try:
                        arm_state_reply = rm65.get_current_arm_state()
                        decoded_arm_state = decode_current_arm_state(arm_state_reply)
                        if decoded_arm_state["err"] != [0]:
                            raise RuntimeError(f"????? err={decoded_arm_state['err']}??????")
                        if args.robot_pose_source == "official_sdk_fk":
                            resolved = resolve_pose_via_forward_kinematics(
                                decoded_arm_state["joint_deg"],
                                arm_model_name=args.arm_model,
                                force_type_name=args.force_type,
                                mount_angle_deg=(
                                    args.mount_angle_x_deg,
                                    args.mount_angle_y_deg,
                                    args.mount_angle_z_deg,
                                ),
                            )
                        else:
                            resolved = {
                                "pose_source": "json_pose_local_euler_xyz",
                                "pose": decoded_arm_state["pose"],
                                "robot_metadata": {
                                    "pose_source_note": (
                                        "???????? get_current_arm_state.pose??????? XYZ ?????"
                                        "?????????????????"
                                    )
                                },
                            }

                        sample_document = build_handeye_sample_document(
                            sample_id=next_sample_id,
                            host=args.rm_host,
                            port=args.rm_port,
                            work_frame_name=frame_name,
                            arm_state_reply=arm_state_reply,
                        )
                        sample_document["robot"]["tool_frame"] = tool_name
                        sample_document["robot"]["pose_source"] = resolved["pose_source"]
                        sample_document["robot"].update(resolved["robot_metadata"])
                        sample_document["frame_snapshot"] = {
                            "work_frame": work_frame,
                            "tool_frame": tool_frame,
                        }
                        sample_document["pose"] = resolved["pose"]
                        sample_document["validation"] = {
                            "dataset_type": "handeye_result_verification",
                            "notes": "???????????????? handeye_result.json",
                        }
                        if sample_document["robot"]["err"] != [0]:
                            raise RuntimeError(f"????? err={sample_document['robot']['err']}??????")

                        image_bytes = encode_png_bytes(frozen_frame)
                        json_bytes = json.dumps(sample_document, ensure_ascii=False, indent=2).encode("utf-8")
                        write_sample_atomically(
                            sample_id=next_sample_id,
                            image_bytes=image_bytes,
                            json_bytes=json_bytes,
                            image_path=image_path,
                            json_path=json_path,
                            recovery_dir=recovery_dir,
                        )
                        print(f"???: {image_path}")
                        print(f"???: {json_path}")
                        print("raw_arm_state.pose:", format_raw_arm_pose(sample_document["raw_arm_state"].get("pose")))
                        status_message = f"saved {next_sample_id}"
                        save_index += 1
                    except Exception as exc:
                        status_message = f"save failed: {next_sample_id}"
                        print(f"????: {exc}")
                        print(f"????: {recovery_dir.resolve()}")
                elif key == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()
        k4a.stop()


if __name__ == "__main__":
    main()
