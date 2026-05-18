from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

try:
    import pyk4a
    from pyk4a import Config, PyK4A
except ImportError as exc:  # pragma: no cover
    raise SystemExit('未安装 pyk4a，请先在 Linux 环境安装 Azure Kinect SDK 和 pyk4a') from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='采集 Azure Kinect 彩色相机标定图像')
    parser.add_argument('--output_dir', default='handeye_calibration/samples/camera_calib_images', help='图片输出目录')
    parser.add_argument('--prefix', default='calib', help='图片名前缀')
    parser.add_argument('--start_index', type=int, default=1, help='起始编号')
    parser.add_argument('--warmup_sec', type=float, default=2.0, help='相机预热时间')
    parser.add_argument('--camera_fps', type=int, choices=[5, 15, 30], default=30, help='相机帧率；Azure Kinect 最大为 30')
    parser.add_argument('--preview_scale', type=float, default=0.5, help='预览缩放比例，只影响显示不影响保存分辨率')
    parser.add_argument('--exposure_usec', type=int, default=65000, help='手动曝光时间，单位微秒')
    parser.add_argument('--gain', type=int, default=170, help='手动增益，数值越大越亮但噪声越高')
    parser.add_argument('--whitebalance', type=int, default=5000, help='手动白平衡，单位开尔文')
    parser.add_argument('--powerline_hz', type=int, choices=[50, 60], default=50, help='工频抑制，国内通常为 50Hz')
    parser.add_argument('--auto_exposure', action='store_true', help='改用自动曝光')
    parser.add_argument('--auto_whitebalance', action='store_true', help='改用自动白平衡')
    return parser.parse_args()


def decode_color_frame(color):
    if color is None:
        raise RuntimeError('当前帧没有彩色图像')
    if len(color.shape) == 1:
        frame_bgr = cv2.imdecode(color, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise RuntimeError('MJPG 解码失败')
        return frame_bgr
    if len(color.shape) == 3 and color.shape[2] == 4:
        return cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
    if len(color.shape) == 3 and color.shape[2] == 3:
        return color.copy()
    raise RuntimeError(f'不支持的彩色图格式: shape={color.shape}')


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


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (0 < args.preview_scale <= 1.0):
        raise SystemExit('--preview_scale 必须在 (0, 1] 范围内')

    depth_mode = getattr(pyk4a.DepthMode, 'OFF', pyk4a.DepthMode.WFOV_2X2BINNED)
    color_format = getattr(pyk4a.ImageFormat, 'COLOR_MJPG', None)
    if color_format is None:
        raise SystemExit('当前 pyk4a 不支持 COLOR_MJPG，无法按要求切换 MJPG')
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
    print(f'当前彩色配置: MJPG, 1536P, {args.camera_fps} FPS')
    print(
        '当前颜色控制: '
        f"exposure={'auto' if args.auto_exposure else str(args.exposure_usec) + 'us'}, "
        f'gain={args.gain}, '
        f"whitebalance={'auto' if args.auto_whitebalance else str(args.whitebalance) + 'K'}, "
        f'powerline={args.powerline_hz}Hz, '
        f'preview_scale={args.preview_scale}'
    )
    print('按键说明: s=保存当前帧, q=退出')
    try:
        while True:
            capture = k4a.get_capture()
            color = capture.color
            if color is None:
                continue
            frame_bgr = decode_color_frame(color)

            preview = frame_bgr.copy()
            cv2.putText(preview, f'save_index={save_index}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow('Azure Kinect Camera Calibration Capture', maybe_resize_preview(preview, args.preview_scale))
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                image_path = output_dir / f'{args.prefix}_{save_index:03d}.png'
                cv2.imwrite(str(image_path), frame_bgr)
                print(f'已保存: {image_path}')
                save_index += 1
            elif key == ord('q'):
                break
    finally:
        cv2.destroyAllWindows()
        k4a.stop()


if __name__ == '__main__':
    main()
