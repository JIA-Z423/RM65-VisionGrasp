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
    raise SystemExit("未安装 pyk4a，请先在 Linux 环境安装 Azure Kinect SDK 和 pyk4a") from exc

from rm65_official_sdk import resolve_pose_via_forward_kinematics
from rm65_socket_client import (
    RM65SocketClient,
    build_handeye_sample_document,
    decode_current_arm_state,
    decode_current_tool_frame,
    require_base_work_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键采集手眼标定样本：保存 RGB 图片与 RM65 位姿 JSON")
    parser.add_argument("--rm_host", required=True, help="RM65 控制器 IP")
    parser.add_argument("--rm_port", type=int, default=8080, help="RM65 控制器端口")
    parser.add_argument("--rm_timeout_s", type=float, default=2.0, help="RM65 通讯超时时间")
    parser.add_argument("--rm_buffer_size", type=int, default=4096, help="RM65 接收缓冲区大小")
    parser.add_argument("--image_dir", default="handeye_calibration/samples/images", help="图片输出目录")
    parser.add_argument("--robot_pose_dir", default="handeye_calibration/samples/robot_poses", help="机器人位姿 JSON 输出目录")
    parser.add_argument("--recovery_dir", default="temp/handeye_capture_recovery", help="异常恢复目录")
    parser.add_argument("--prefix", default="sample", help="样本名前缀")
    parser.add_argument("--start_index", type=int, default=1, help="起始编号")
    parser.add_argument("--warmup_sec", type=float, default=2.0, help="相机预热时间")
    parser.add_argument("--window_name", default="RM65 Hand-Eye Capture", help="OpenCV 预览窗口名称")
    parser.add_argument("--camera_fps", type=int, choices=[5, 15, 30], default=30, help="相机帧率；Azure Kinect 最大为 30")
    parser.add_argument("--preview_scale", type=float, default=0.5, help="预览缩放比例，只影响显示不影响保存分辨率")
    parser.add_argument("--exposure_usec", type=int, default=65000, help="手动曝光时间，单位微秒")
    parser.add_argument("--gain", type=int, default=170, help="手动增益，数值越大越亮但噪声越高")
    parser.add_argument("--whitebalance", type=int, default=5000, help="手动白平衡，单位开尔文")
    parser.add_argument("--powerline_hz", type=int, choices=[50, 60], default=50, help="工频抑制，国内通常为 50Hz")
    parser.add_argument("--auto_exposure", action="store_true", help="改用自动曝光")
    parser.add_argument("--auto_whitebalance", action="store_true", help="改用自动白平衡")
    parser.add_argument(
        "--robot_pose_source",
        choices=["official_sdk_fk", "json_pose"],
        default="official_sdk_fk",
        help="机器人位姿来源：推荐 official_sdk_fk，使用官方算法库按关节角做正解",
    )
    parser.add_argument("--arm_model", default="RM_MODEL_RM_65_E", help="睿尔曼官方 SDK 机械臂型号枚举名")
    parser.add_argument("--force_type", default="RM_MODEL_RM_B_E", help="睿尔曼官方 SDK 力传感器型号枚举名")
    parser.add_argument("--mount_angle_x_deg", type=float, default=0.0, help="机械臂安装角 X，单位度")
    parser.add_argument("--mount_angle_y_deg", type=float, default=0.0, help="机械臂安装角 Y，单位度")
    parser.add_argument("--mount_angle_z_deg", type=float, default=0.0, help="机械臂安装角 Z，单位度")
    parser.add_argument(
        "--allow_non_arm_tip",
        action="store_true",
        help="默认要求当前工具坐标系为 Arm_Tip；如已理解差异风险，可显式放宽",
    )
    return parser.parse_args()


def decode_color_frame(color):
    if color is None:
        raise RuntimeError("当前帧没有彩色图像")
    if len(color.shape) == 1:
        frame_bgr = cv2.imdecode(color, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise RuntimeError("MJPG 解码失败")
        return frame_bgr
    if len(color.shape) == 3 and color.shape[2] == 4:
        return cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
    if len(color.shape) == 3 and color.shape[2] == 3:
        return color.copy()
    raise RuntimeError(f"不支持的彩色图格式: shape={color.shape}")


def apply_color_controls(k4a: PyK4A, args: argparse.Namespace) -> None:
    k4a.backlight_compensation = 0
    k4a.powerline_frequency = 1 if args.powerline_hz == 50 else 2
    if args.auto_exposure:
        k4a.exposure_mode_auto = True
    else:
        k4a.exposure_mode_auto = False
        k4a.exposure = args.exposure_usec
    k4a.gain = args.gain
    if args.auto_whitebalance:
        k4a.whitebalance_mode_auto = True
    else:
        k4a.whitebalance_mode_auto = False
        k4a.whitebalance = args.whitebalance


def maybe_resize_preview(frame_bgr, preview_scale: float):
    if abs(preview_scale - 1.0) < 1e-6:
        return frame_bgr
    return cv2.resize(frame_bgr, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)


def encode_png_bytes(frame_bgr) -> bytes:
    ok, encoded = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return encoded.tobytes()


def sample_name(prefix: str, index: int) -> str:
    return f"{prefix}_{index:03d}"


def format_raw_arm_pose(raw_pose: list[int] | None) -> str:
    if not isinstance(raw_pose, list) or len(raw_pose) != 6:
        return repr(raw_pose)
    return (
        f"[{raw_pose[0]}, {raw_pose[1]}, {raw_pose[2]}, "
        f"{raw_pose[3]}, {raw_pose[4]}, {raw_pose[5]}]"
    )


def _recovery_path(base_dir: Path, sample_id: str, token: str, suffix: str) -> Path:
    return base_dir / f"{sample_id}.{token}{suffix}"


def write_sample_atomically(
    sample_id: str,
    image_bytes: bytes,
    json_bytes: bytes,
    image_path: Path,
    json_path: Path,
    recovery_dir: Path,
) -> None:
    if image_path.exists() or json_path.exists():
        raise FileExistsError(f"样本 {sample_id} 已存在，请调整 start_index 或 prefix")

    token = time.strftime("%Y%m%dT%H%M%S") + f"_{time.time_ns() % 1_000_000:06d}"
    staged_image_path = _recovery_path(recovery_dir, sample_id, token, image_path.suffix)
    staged_json_path = _recovery_path(recovery_dir, sample_id, token, ".json")

    staged_image_path.write_bytes(image_bytes)
    staged_json_path.write_bytes(json_bytes)

    moved_image = False
    moved_json = False
    try:
        staged_image_path.replace(image_path)
        moved_image = True
        staged_json_path.replace(json_path)
        moved_json = True
    except Exception:
        if moved_image and image_path.exists():
            image_path.replace(_recovery_path(recovery_dir, sample_id, token, f".partial{image_path.suffix}"))
        if moved_json and json_path.exists():
            json_path.replace(_recovery_path(recovery_dir, sample_id, token, ".partial.json"))
        raise


def draw_preview_overlay(
    preview,
    *,
    next_sample_id: str,
    rm_host: str,
    rm_port: int,
    frame_name: str,
    tool_name: str,
    pose_source: str,
    status_message: str,
) -> None:
    lines = [
        f"next_sample={next_sample_id}",
        f"robot={rm_host}:{rm_port}",
        f"work_frame={frame_name}",
        f"tool_frame={tool_name}",
        f"pose_source={pose_source}",
        "keys: s=save, q=quit",
    ]
    if status_message:
        lines.append(status_message)

    y = 30
    for line in lines:
        cv2.putText(preview, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        y += 30


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    robot_pose_dir = Path(args.robot_pose_dir)
    recovery_dir = Path(args.recovery_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    robot_pose_dir.mkdir(parents=True, exist_ok=True)
    recovery_dir.mkdir(parents=True, exist_ok=True)

    if not (0 < args.preview_scale <= 1.0):
        raise SystemExit("--preview_scale 必须在 (0, 1] 范围内")

    depth_mode = getattr(pyk4a.DepthMode, "OFF", pyk4a.DepthMode.WFOV_2X2BINNED)
    color_format = getattr(pyk4a.ImageFormat, "COLOR_MJPG", None)
    if color_format is None:
        raise SystemExit("当前 pyk4a 不支持 COLOR_MJPG，无法按要求切换 MJPG")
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
    save_index = args.start_index
    status_message = ""

    with RM65SocketClient(
        host=args.rm_host,
        port=args.rm_port,
        timeout_s=args.rm_timeout_s,
        buffer_size=args.rm_buffer_size,
    ) as rm65:
        work_frame = require_base_work_frame(rm65.get_current_work_frame())
        frame_name = work_frame["frame_name"]
        tool_frame = decode_current_tool_frame(rm65.get_current_tool_frame())
        tool_name = tool_frame["tool_name"]
        if tool_name.casefold() != "arm_tip" and not args.allow_non_arm_tip:
            raise ValueError(
                f"当前工具坐标系不是 Arm_Tip，而是 {tool_name}。"
                "为了让示教器显示位姿与保存的 base/末端位姿保持一致，请先切换到 Arm_Tip；"
                "如已理解风险，可显式加 --allow_non_arm_tip。"
            )

        k4a.start()
        apply_color_controls(k4a, args)
        time.sleep(args.warmup_sec)
        print(f"当前彩色配置: MJPG, 1536P, {args.camera_fps} FPS")
        print(
            "当前颜色控制: "
            f"exposure={'auto' if args.auto_exposure else str(args.exposure_usec) + 'us'}, "
            f"gain={args.gain}, "
            f"whitebalance={'auto' if args.auto_whitebalance else str(args.whitebalance) + 'K'}, "
            f"powerline={args.powerline_hz}Hz, "
            f"preview_scale={args.preview_scale}"
        )
        print(f"当前工具坐标系: {tool_name}")
        print(f"机器人位姿来源: {args.robot_pose_source}")
        print(f"当前工作坐标系: {frame_name}")
        print("按键说明: s=保存当前帧和机器人位姿, q=退出")
        try:
            while True:
                capture = k4a.get_capture()
                color = capture.color
                if color is None:
                    continue
                frame_bgr = decode_color_frame(color)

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
                            raise RuntimeError(f"机械臂当前 err={decoded_arm_state['err']}，已拒绝保存")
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
                                        "当前样本直接使用 get_current_arm_state.pose，"
                                        "欧拉角按本地 XYZ 顺序解析，仅用于兼容旧流程，不建议作为首选。"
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
                        if sample_document["robot"]["err"] != [0]:
                            raise RuntimeError(f"机械臂当前 err={sample_document['robot']['err']}，已拒绝保存")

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
                        print(f"已保存: {image_path}")
                        print(f"已保存: {json_path}")
                        print("raw_arm_state.pose:", format_raw_arm_pose(sample_document["raw_arm_state"].get("pose")))
                        status_message = f"saved {next_sample_id}"
                        save_index += 1
                    except Exception as exc:
                        status_message = f"save failed: {next_sample_id}"
                        print(f"保存失败: {exc}")
                        print(f"恢复目录: {recovery_dir.resolve()}")
                elif key == ord("q"):
                    break
        finally:
            cv2.destroyAllWindows()
            k4a.stop()


if __name__ == "__main__":
    main()
