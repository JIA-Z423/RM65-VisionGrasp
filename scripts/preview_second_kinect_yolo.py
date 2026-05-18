#!/usr/bin/env python3
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT_STR = str(REPO_ROOT)

import cv2
import numpy as np
import torch

try:
    import pyk4a
    from pyk4a import Config, PyK4A
except ImportError as exc:  # pragma: no cover
    raise SystemExit("未安装 pyk4a，请先进入 foundationpose 环境。") from exc


plat = platform.system()
if plat != "Windows":
    import pathlib

    pathlib.WindowsPath = pathlib.PosixPath


CODE_DIR = REPO_ROOT
ULTRALYTICS_DIR = REPO_ROOT / "ultralytics-main"
if str(ULTRALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_DIR))

from ultralytics import YOLO  # noqa: E402


DEFAULT_YOLO_WEIGHTS = REPO_ROOT / "weights" / "yolo" / "best.pt"
DEFAULT_CAMERA_PROFILE = "1536p"
DEFAULT_CAMERA_FPS = 30
DEFAULT_EXPOSURE_USEC = 7500
DEFAULT_GAIN = 0
DEFAULT_WHITEBALANCE = 5200
DEFAULT_POWERLINE_HZ = 60
DEFAULT_BRIGHTNESS = 104
DEFAULT_CONTRAST = 3
DEFAULT_SATURATION = 18
DEFAULT_SHARPNESS = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "第 2 个 Azure Kinect 实时 YOLO 预览。"
            "默认改为第 2 个相机在当前顶灯环境下的实拍收敛档，"
            "通过零增益、中等曝光和更低对比/饱和/锐度压住白件过曝、横纹和彩噪。"
            "按 d 可切换 raw / yolo，按 q 或 Esc 退出。"
        )
    )
    parser.add_argument("--device_id", type=int, default=1, help="Azure Kinect 设备号。第 2 个相机通常为 1。")
    parser.add_argument("--yolo_weights", type=str, default=str(DEFAULT_YOLO_WEIGHTS))
    parser.add_argument("--device", type=str, default="auto", help="YOLO 推理设备，默认 auto。")
    parser.add_argument("--camera_profile", type=str, default=DEFAULT_CAMERA_PROFILE, choices=["720p", "1536p"])
    parser.add_argument("--camera_fps", type=int, default=DEFAULT_CAMERA_FPS, choices=[5, 15, 30])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf_thres", type=float, default=0.20)
    parser.add_argument("--iou_thres", type=float, default=0.5)
    parser.add_argument("--max_det", type=int, default=30)
    parser.add_argument("--preview_scale", type=float, default=1.0)
    parser.add_argument("--warmup_sec", type=float, default=2.0)
    parser.add_argument(
        "--exposure_usec",
        type=int,
        default=DEFAULT_EXPOSURE_USEC,
        help=f"手动曝光时间，单位微秒。默认 {DEFAULT_EXPOSURE_USEC}。",
    )
    parser.add_argument(
        "--gain",
        type=int,
        default=DEFAULT_GAIN,
        help=f"彩色增益。自动曝光时也会下发该值。默认 {DEFAULT_GAIN}。",
    )
    parser.add_argument(
        "--whitebalance",
        type=int,
        default=DEFAULT_WHITEBALANCE,
        help=f"手动白平衡，单位开尔文。默认 {DEFAULT_WHITEBALANCE}。",
    )
    parser.add_argument("--brightness", type=int, default=DEFAULT_BRIGHTNESS, help=f"亮度。默认 {DEFAULT_BRIGHTNESS}。")
    parser.add_argument("--contrast", type=int, default=DEFAULT_CONTRAST, help=f"对比度。默认 {DEFAULT_CONTRAST}。")
    parser.add_argument("--saturation", type=int, default=DEFAULT_SATURATION, help=f"饱和度。默认 {DEFAULT_SATURATION}。")
    parser.add_argument("--sharpness", type=int, default=DEFAULT_SHARPNESS, help=f"锐度。默认 {DEFAULT_SHARPNESS}。")
    parser.add_argument("--powerline_hz", type=int, choices=[50, 60], default=DEFAULT_POWERLINE_HZ)
    parser.add_argument("--auto_exposure", dest="auto_exposure", action="store_true", help="使用自动曝光。默认关闭。")
    parser.add_argument("--manual_exposure", dest="auto_exposure", action="store_false", help="切回手动曝光。")
    parser.add_argument("--auto_whitebalance", dest="auto_whitebalance", action="store_true", help="使用自动白平衡。默认关闭。")
    parser.add_argument("--manual_whitebalance", dest="auto_whitebalance", action="store_false", help="切回手动白平衡。")
    parser.add_argument("--window_name", type=str, default="YOLO Realtime - Camera 2")
    parser.set_defaults(auto_exposure=False, auto_whitebalance=False)
    return parser.parse_args()


def decode_color_frame(color) -> np.ndarray:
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


def choose_yolo_device(device_arg: str) -> tuple[str, bool]:
    raw = str(device_arg).strip().lower()
    if raw != "auto":
        chosen = str(device_arg).strip()
        use_half = chosen.startswith("cuda") and torch.cuda.is_available()
        return chosen, use_half
    if torch.cuda.is_available():
        return "cuda:0", True
    return "cpu", False


def maybe_resize_preview(image_bgr: np.ndarray, preview_scale: float) -> np.ndarray:
    scale = float(preview_scale)
    if abs(scale - 1.0) < 1e-6:
        return image_bgr
    return cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def validate_args(args: argparse.Namespace) -> None:
    if float(args.preview_scale) <= 0.0:
        raise SystemExit("--preview_scale 必须大于 0")
    if not args.auto_exposure and int(args.exposure_usec) <= 0:
        raise SystemExit("--exposure_usec 必须大于 0")
    if not args.auto_exposure and int(args.camera_fps) == 30 and int(args.exposure_usec) < 6500:
        print("提示: 当前现场下曝光过短更容易重新放大顶灯频闪横纹；若画面偏暗，应优先柔化或抬高顶灯，再考虑微调曝光。")
    if int(args.gain) > 0:
        print("提示: 第 2 个相机在当前现场加 gain 很容易把黑布彩噪和横纹一起抬起来，建议优先保持 gain=0。")
    if args.auto_exposure:
        print("警告: 第 2 个相机在当前现场用自动曝光时，容易重新出现横纹和脏噪点。")
    if args.auto_whitebalance:
        print("提示: 自动白平衡会让第 2 个相机颜色漂移，不利于和第 1 个相机保持一致。")
    if str(args.camera_profile).lower() == "720p":
        print("警告: 720P 不是当前项目已验证的干净画质基线，若画面变脏请切回 1536P。")


def format_color_control_labels(args: argparse.Namespace) -> tuple[str, str, str]:
    exposure_label = "auto" if args.auto_exposure else f"{int(args.exposure_usec)}us"
    gain_label = str(int(args.gain))
    whitebalance_label = "auto" if args.auto_whitebalance else f"{int(args.whitebalance)}K"
    return exposure_label, gain_label, whitebalance_label


def apply_color_controls(k4a: PyK4A, args: argparse.Namespace) -> None:
    k4a.backlight_compensation = 0
    k4a.powerline_frequency = 1 if int(args.powerline_hz) == 50 else 2
    k4a.brightness = int(args.brightness)
    k4a.contrast = int(args.contrast)
    k4a.saturation = int(args.saturation)
    k4a.sharpness = int(args.sharpness)
    if args.auto_exposure:
        k4a.exposure_mode_auto = True
    else:
        k4a.exposure_mode_auto = False
        k4a.exposure = int(args.exposure_usec)
    k4a.gain = int(args.gain)
    if args.auto_whitebalance:
        k4a.whitebalance_mode_auto = True
    else:
        k4a.whitebalance_mode_auto = False
        k4a.whitebalance = int(args.whitebalance)


def build_camera_config(args: argparse.Namespace) -> Config:
    fps_enum = {
        5: pyk4a.FPS.FPS_5,
        15: pyk4a.FPS.FPS_15,
        30: pyk4a.FPS.FPS_30,
    }[int(args.camera_fps)]
    color_resolution = (
        pyk4a.ColorResolution.RES_720P
        if str(args.camera_profile).lower() == "720p"
        else pyk4a.ColorResolution.RES_1536P
    )
    return Config(
        color_format=pyk4a.ImageFormat.COLOR_MJPG,
        camera_fps=fps_enum,
        color_resolution=color_resolution,
        depth_mode=pyk4a.DepthMode.OFF,
        synchronized_images_only=False,
    )


def warmup_model(model: YOLO, imgsz: int, device: str, half: bool) -> None:
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    model.predict(
        source=dummy,
        imgsz=max(320, int(imgsz)),
        conf=0.1,
        iou=0.5,
        device=device,
        half=half,
        max_det=1,
        verbose=False,
    )


def draw_overlay_lines(image: np.ndarray, lines: list[str]) -> None:
    x = 18
    y0 = 34
    step = 28
    for idx, line in enumerate(lines):
        y = y0 + idx * step
        cv2.putText(
            image,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (32, 255, 32),
            2,
            cv2.LINE_AA,
        )


def main() -> int:
    args = parse_args()
    validate_args(args)

    yolo_device, yolo_half = choose_yolo_device(args.device)
    exposure_label, gain_label, whitebalance_label = format_color_control_labels(args)
    print(f"加载 YOLO: {args.yolo_weights}")
    print(f"YOLO 设备: {yolo_device}, half={yolo_half}")
    print(f"Azure Kinect device_id: {int(args.device_id)}")
    print(
        "当前预览默认值: "
        f"MJPG, {DEFAULT_CAMERA_PROFILE.upper()}, {DEFAULT_CAMERA_FPS} FPS, "
        f"exposure={DEFAULT_EXPOSURE_USEC}us, gain={DEFAULT_GAIN}, "
        f"whitebalance={DEFAULT_WHITEBALANCE}K, powerline={DEFAULT_POWERLINE_HZ}Hz, "
        f"brightness={DEFAULT_BRIGHTNESS}, contrast={DEFAULT_CONTRAST}, "
        f"saturation={DEFAULT_SATURATION}, sharpness={DEFAULT_SHARPNESS}"
    )
    print("原因: 当前顶灯变亮后，第二路在短曝光+正增益下会明显放大横纹和彩噪；当前默认值改为零增益、60Hz 抗频闪、中低曝光、低对比/低饱和并关闭额外锐化，进一步压住白件高光并减轻黑布脏噪点。")
    print(
        "Kinect color config: "
        f"{str(args.camera_profile).upper()}, {int(args.camera_fps)} FPS, "
        f"exposure={exposure_label}, gain={gain_label}, "
        f"whitebalance={whitebalance_label}, powerline={int(args.powerline_hz)}Hz, "
        f"brightness={int(args.brightness)}, contrast={int(args.contrast)}, "
        f"saturation={int(args.saturation)}, sharpness={int(args.sharpness)}, "
        f"preview_scale={float(args.preview_scale):.2f}, conf={float(args.conf_thres):.2f}, "
        f"iou={float(args.iou_thres):.2f}, imgsz={int(args.imgsz)}"
    )

    model = YOLO(args.yolo_weights)
    warmup_model(model, imgsz=int(args.imgsz), device=yolo_device, half=yolo_half)

    config = build_camera_config(args)
    k4a = PyK4A(config=config, device_id=int(args.device_id))

    cv2.setUseOptimized(True)
    cv2.namedWindow(str(args.window_name), cv2.WINDOW_NORMAL)

    frame_count = 0
    last_time = time.time()
    fps_ema = 0.0
    show_yolo = True

    try:
        k4a.start()
        apply_color_controls(k4a, args)
        time.sleep(float(args.warmup_sec))
        print("实时预览已启动，按 d 切换 raw / yolo，按 q 或 Esc 退出。")

        while True:
            capture = k4a.get_capture()
            if capture is None or capture.color is None:
                continue
            frame_bgr = decode_color_frame(capture.color)
            if show_yolo:
                results = model.predict(
                    source=frame_bgr,
                    imgsz=int(args.imgsz),
                    conf=float(args.conf_thres),
                    iou=float(args.iou_thres),
                    max_det=int(args.max_det),
                    device=yolo_device,
                    half=yolo_half,
                    verbose=False,
                )
                vis = results[0].plot()
            else:
                vis = frame_bgr.copy()

            frame_count += 1
            now = time.time()
            if now - last_time >= 0.5:
                fps_now = frame_count / max(now - last_time, 1e-6)
                fps_ema = fps_now if fps_ema <= 0.0 else (0.8 * fps_ema + 0.2 * fps_now)
                frame_count = 0
                last_time = now

            frame_mean = float(np.mean(frame_bgr))
            frame_std = float(np.std(frame_bgr))
            fps_label = f"{fps_ema:.1f}" if fps_ema > 0.0 else "--"
            draw_overlay_lines(
                vis,
                [
                    f"cam={int(args.device_id)} mode={'yolo' if show_yolo else 'raw'} fps={fps_label}",
                    f"exp={exposure_label} gain={gain_label} wb={whitebalance_label} line={int(args.powerline_hz)}Hz",
                    f"mean={frame_mean:.1f} std={frame_std:.1f} hotkey=d raw/yolo, q quit",
                ],
            )

            cv2.imshow(str(args.window_name), maybe_resize_preview(vis, float(args.preview_scale)))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("d"):
                show_yolo = not show_yolo
            elif key in (27, ord("q")):
                break
    finally:
        try:
            k4a.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
