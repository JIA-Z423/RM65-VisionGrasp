#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT_STR = str(REPO_ROOT)
from typing import Any, Sequence


CODE_DIR = REPO_ROOT
DEFAULT_OUTPUT_DIR = CODE_DIR / "temp" / "recordings"
AZURE_KINECT_UVC_NAME = "Azure Kinect 4K Camera"
COLOR_MODE_TO_SIZE = {
    "3072p": "4096x3072",
    "2160p": "3840x2160",
    "1536p": "2048x1536",
    "1440p": "2560x1440",
    "1080p": "1920x1080",
    "720p": "1280x720",
    "720p_NV12": "1280x720",
    "720p_YUY2": "1280x720",
}
COLOR_MODE_TO_PYK4A_RESOLUTION = {
    "3072p": "RES_3072P",
    "2160p": "RES_2160P",
    "1536p": "RES_1536P",
    "1440p": "RES_1440P",
    "1080p": "RES_1080P",
    "720p": "RES_720P",
    "720p_NV12": "RES_720P",
    "720p_YUY2": "RES_720P",
}
COLOR_MODE_TO_PYK4A_FORMAT = {
    "3072p": "COLOR_MJPG",
    "2160p": "COLOR_MJPG",
    "1536p": "COLOR_MJPG",
    "1440p": "COLOR_MJPG",
    "1080p": "COLOR_MJPG",
    "720p": "COLOR_MJPG",
    "720p_NV12": "COLOR_NV12",
    "720p_YUY2": "COLOR_YUY2",
}
FPS_TO_PYK4A_ENUM = {
    5: "FPS_5",
    15: "FPS_15",
    30: "FPS_30",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "录制 Azure Kinect 官方 MKV，并自动生成对应的彩色 MP4。"
            "默认稳定模式是：先用 k4arecorder 录 MKV，停止后再从 MKV 的 COLOR 流转码出 MP4。"
            "如需实验性并发 UVC 录制，可显式切到 concurrent_uvc。"
        )
    )
    parser.add_argument("--device", type=int, default=0, help="k4arecorder 设备号。默认 0。")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="输出目录。默认 temp/recordings。")
    parser.add_argument("--basename", type=str, default="", help="输出文件名前缀。不传则自动生成时间戳。")
    parser.add_argument(
        "--record_length_sec",
        type=float,
        default=0.0,
        help="录制时长，单位秒。0 表示直到 Ctrl+C 手动停止。默认 0。",
    )
    parser.add_argument(
        "--color_mode",
        type=str,
        default="1536p",
        choices=sorted(COLOR_MODE_TO_SIZE.keys()),
        help="MKV 录制彩色模式。默认 1536p。",
    )
    parser.add_argument(
        "--depth_mode",
        type=str,
        default="WFOV_2X2BINNED",
        choices=["NFOV_2X2BINNED", "NFOV_UNBINNED", "WFOV_2X2BINNED", "WFOV_UNBINNED", "PASSIVE_IR", "OFF"],
        help="MKV 录制深度模式。默认 WFOV_2X2BINNED。",
    )
    parser.add_argument("--rate", type=int, default=30, choices=[5, 15, 30], help="录制帧率。默认 30。")
    parser.add_argument(
        "--auto_exposure",
        dest="auto_exposure",
        action="store_true",
        default=False,
        help="录制前显式切到自动曝光。默认关闭。",
    )
    parser.add_argument(
        "--manual_exposure",
        dest="auto_exposure",
        action="store_false",
        help="改回手动曝光；会使用 --exposure_usec 和 --gain。",
    )
    parser.add_argument(
        "--exposure_usec",
        type=int,
        default=78000,
        help="RGB 手动曝光，单位微秒；仅在手动曝光时使用。默认 78000。",
    )
    parser.add_argument("--gain", type=int, default=190, help="RGB 手动增益；仅在手动曝光时使用。默认 190。")
    parser.add_argument(
        "--auto_whitebalance",
        dest="auto_whitebalance",
        action="store_true",
        default=False,
        help="录制前显式切到自动白平衡。默认关闭。",
    )
    parser.add_argument(
        "--manual_whitebalance",
        dest="auto_whitebalance",
        action="store_false",
        help="改回手动白平衡；会使用 --whitebalance。",
    )
    parser.add_argument(
        "--whitebalance",
        type=int,
        default=5000,
        help="RGB 手动白平衡，单位开尔文；仅在手动白平衡时使用。默认 5000。",
    )
    parser.add_argument(
        "--powerline_hz",
        type=int,
        default=50,
        choices=[50, 60],
        help="电源频闪抑制频率。默认 50Hz。",
    )
    parser.add_argument(
        "--control_warmup_sec",
        type=float,
        default=1.0,
        help="预配置曝光/白平衡后的预热时间，单位秒。默认 1.0。",
    )
    parser.add_argument(
        "--mkv_imu",
        type=str,
        default="OFF",
        choices=["ON", "OFF"],
        help="MKV 是否录制 IMU。默认 OFF，避免不必要的数据量。",
    )
    parser.add_argument(
        "--video_device",
        type=str,
        default="",
        help="MP4 使用的 UVC 设备节点，例如 /dev/video0。不传则自动查找 Azure Kinect 4K Camera。",
    )
    parser.add_argument(
        "--mp4_size",
        type=str,
        default="",
        help="MP4 分辨率，格式如 2048x1536。不传则跟随 color_mode 自动推断。",
    )
    parser.add_argument(
        "--mp4_input_format",
        type=str,
        default="mjpeg",
        help="ffmpeg 采集输入格式。默认 mjpeg。",
    )
    parser.add_argument(
        "--mp4_mode",
        type=str,
        default="post_convert",
        choices=["post_convert", "concurrent_uvc"],
        help="MP4 生成模式。默认 post_convert；concurrent_uvc 为实验模式。",
    )
    parser.add_argument(
        "--mp4_codec",
        type=str,
        default="libx264",
        help="ffmpeg 输出编码器。默认 libx264。",
    )
    parser.add_argument(
        "--mp4_preset",
        type=str,
        default="veryfast",
        help="ffmpeg 编码 preset。默认 veryfast。",
    )
    parser.add_argument(
        "--mp4_crf",
        type=int,
        default=18,
        help="ffmpeg CRF。默认 18。",
    )
    parser.add_argument(
        "--mp4_pixel_format",
        type=str,
        default="yuv420p",
        help="MP4 像素格式。默认 yuv420p。",
    )
    parser.add_argument(
        "--print_commands",
        action="store_true",
        help="打印实际执行的 k4arecorder / ffmpeg 命令。",
    )
    return parser


def ensure_binary(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise RuntimeError(f"未找到可执行文件: {name}")
    return resolved


def discover_azure_kinect_video_devices() -> list[Path]:
    devices: list[Path] = []
    sys_class = Path("/sys/class/video4linux")
    if not sys_class.is_dir():
        return devices
    for name_path in sorted(sys_class.glob("video*/name")):
        try:
            camera_name = name_path.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if camera_name != AZURE_KINECT_UVC_NAME:
            continue
        device_name = name_path.parent.name
        device_path = Path("/dev") / device_name
        if device_path.exists():
            devices.append(device_path)
    return devices


def choose_video_device(explicit_device: str) -> Path:
    if explicit_device:
        path = Path(explicit_device)
        if not path.exists():
            raise FileNotFoundError(f"指定的视频设备不存在: {path}")
        return path
    devices = discover_azure_kinect_video_devices()
    if not devices:
        raise RuntimeError("未自动发现 Azure Kinect 的 UVC 彩色节点，请手动传 --video_device /dev/videoX")
    return devices[0]


def ensure_video_device_access(path: Path) -> None:
    if not os.access(path, os.R_OK):
        raise PermissionError(
            f"当前用户没有权限访问 {path}。\n"
            "请把当前用户加入 video 组后重新登录，或临时执行：\n"
            f"sudo setfacl -m u:{os.environ.get('USER', '$(whoami)')}:rw {path}"
        )


def timestamp_basename(explicit_name: str) -> str:
    if explicit_name.strip():
        return explicit_name.strip()
    return datetime.now().strftime("azure_kinect_%Y%m%d_%H%M%S")


def apply_pre_record_color_controls(args: argparse.Namespace) -> None:
    if not args.auto_exposure and not args.auto_whitebalance:
        return
    try:
        import pyk4a
        from pyk4a import Config, PyK4A
    except Exception as exc:
        print(
            "警告: 当前环境不可导入 pyk4a，无法在录制前显式设置自动曝光/自动白平衡。"
            "建议在 foundationpose 环境下运行该脚本。",
            file=sys.stderr,
        )
        print(f"详细原因: {exc}", file=sys.stderr)
        return

    color_resolution_name = COLOR_MODE_TO_PYK4A_RESOLUTION[args.color_mode]
    color_format_name = COLOR_MODE_TO_PYK4A_FORMAT[args.color_mode]
    fps_name = FPS_TO_PYK4A_ENUM[int(args.rate)]

    config = Config(
        color_format=getattr(pyk4a.ImageFormat, color_format_name),
        camera_fps=getattr(pyk4a.FPS, fps_name),
        color_resolution=getattr(pyk4a.ColorResolution, color_resolution_name),
        depth_mode=getattr(pyk4a.DepthMode, "OFF"),
        synchronized_images_only=False,
    )

    k4a = PyK4A(config)
    try:
        k4a.start()
        k4a.backlight_compensation = 0
        k4a.powerline_frequency = 1 if int(args.powerline_hz) == 50 else 2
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
        warmup_sec = max(float(args.control_warmup_sec), 0.0)
        if warmup_sec > 0:
            time.sleep(warmup_sec)
    finally:
        try:
            k4a.stop()
        except Exception:
            pass


def build_k4arecorder_command(args: argparse.Namespace, output_path: Path) -> list[str]:
    command = [
        ensure_binary("k4arecorder"),
        "--device",
        str(int(args.device)),
        "-c",
        str(args.color_mode),
        "-d",
        str(args.depth_mode),
        "-r",
        str(int(args.rate)),
        "--imu",
        str(args.mkv_imu),
    ]
    if not args.auto_exposure:
        command.extend([
            "-e",
            str(int(args.exposure_usec)),
            "-g",
            str(int(args.gain)),
        ])
    if float(args.record_length_sec) > 0:
        command.extend(["-l", str(float(args.record_length_sec))])
    command.append(str(output_path))
    return command


def build_ffmpeg_command(args: argparse.Namespace, video_device: Path, output_path: Path) -> list[str]:
    video_size = args.mp4_size.strip() or COLOR_MODE_TO_SIZE[args.color_mode]
    command = [
        ensure_binary("ffmpeg"),
        "-y",
        "-f",
        "v4l2",
        "-input_format",
        str(args.mp4_input_format),
        "-framerate",
        str(int(args.rate)),
        "-video_size",
        str(video_size),
        "-i",
        str(video_device),
        "-an",
        "-c:v",
        str(args.mp4_codec),
        "-preset",
        str(args.mp4_preset),
        "-crf",
        str(int(args.mp4_crf)),
        "-pix_fmt",
        str(args.mp4_pixel_format),
        str(output_path),
    ]
    if float(args.record_length_sec) > 0:
        command[1:1] = ["-t", str(float(args.record_length_sec))]
    return command


def build_ffmpeg_post_convert_command(args: argparse.Namespace, input_path: Path, output_path: Path, stream_index: int) -> list[str]:
    return [
        ensure_binary("ffmpeg"),
        "-y",
        "-i",
        str(input_path),
        "-map",
        f"0:{int(stream_index)}",
        "-an",
        "-c:v",
        str(args.mp4_codec),
        "-preset",
        str(args.mp4_preset),
        "-crf",
        str(int(args.mp4_crf)),
        "-pix_fmt",
        str(args.mp4_pixel_format),
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def run_command(command: Sequence[str], *, name: str) -> None:
    completed = subprocess.run(command, check=False)
    if int(completed.returncode) != 0:
        raise RuntimeError(f"{name} 失败，退出码: {completed.returncode}")


def probe_color_stream_index(mkv_path: Path) -> int:
    command = [
        ensure_binary("ffprobe"),
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        str(mkv_path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if int(completed.returncode) != 0:
        raise RuntimeError(f"ffprobe 解析 MKV 失败，退出码: {completed.returncode}\n{completed.stderr.strip()}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe 输出 JSON 解析失败: {exc}") from exc
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise RuntimeError("ffprobe 输出缺少 streams 列表")

    first_video_index: int | None = None
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        if stream.get("codec_type") != "video":
            continue
        stream_index = stream.get("index")
        if not isinstance(stream_index, int):
            continue
        if first_video_index is None:
            first_video_index = stream_index
        tags = stream.get("tags")
        if not isinstance(tags, dict):
            continue
        if str(tags.get("title", "")).strip().upper() == "COLOR":
            return stream_index
        if "K4A_COLOR_TRACK" in tags:
            return stream_index
    if first_video_index is not None:
        return first_video_index
    raise RuntimeError("在 MKV 中没有找到可用的视频流，无法生成 MP4")


def format_command(command: Sequence[str]) -> str:
    return " ".join(str(item) for item in command)


def terminate_process(proc: subprocess.Popen[str] | None, name: str, grace_sec: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=grace_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=grace_sec)
    except ProcessLookupError:
        return
    except Exception as exc:
        print(f"停止 {name} 时出现异常: {exc}", file=sys.stderr)


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    basename = timestamp_basename(args.basename)
    mkv_path = output_dir / f"{basename}.mkv"
    mp4_path = output_dir / f"{basename}.mp4"

    if mkv_path.exists() or mp4_path.exists():
        raise FileExistsError(f"输出文件已存在: {mkv_path} / {mp4_path}")

    apply_pre_record_color_controls(args)
    k4a_command = build_k4arecorder_command(args, mkv_path)
    print(f"MKV 输出: {mkv_path}")
    print(f"MP4 输出: {mp4_path}")
    print(f"MP4 模式: {args.mp4_mode}")
    print(
        "录制色彩控制: "
        f"exposure={'auto' if args.auto_exposure else str(int(args.exposure_usec)) + 'us'} "
        f"gain={'auto' if args.auto_exposure else str(int(args.gain))} "
        f"whitebalance={'auto' if args.auto_whitebalance else str(int(args.whitebalance)) + 'K'}"
    )

    ffmpeg_command: list[str] | None = None
    video_device: Path | None = None
    if args.mp4_mode == "concurrent_uvc":
        video_device = choose_video_device(args.video_device)
        ensure_video_device_access(video_device)
        ffmpeg_command = build_ffmpeg_command(args, video_device, mp4_path)
        print(f"MP4 彩色设备: {video_device}")

    if args.print_commands:
        print("k4arecorder 命令:")
        print(format_command(k4a_command))
        if ffmpeg_command is not None:
            print("ffmpeg 命令:")
            print(format_command(ffmpeg_command))

    ffmpeg_proc: subprocess.Popen[str] | None = None
    k4a_proc: subprocess.Popen[str] | None = None
    interrupted = False
    k4a_return_code: int | None = None
    try:
        if ffmpeg_command is not None:
            ffmpeg_proc = subprocess.Popen(ffmpeg_command)
            time.sleep(0.5)
            if ffmpeg_proc.poll() is not None:
                raise RuntimeError("ffmpeg 启动失败，请检查视频设备权限、分辨率或输入格式")

        k4a_proc = subprocess.Popen(k4a_command)
        time.sleep(0.5)
        if k4a_proc.poll() is not None:
            raise RuntimeError("k4arecorder 启动失败，请检查 Azure Kinect 是否已被占用")

        if args.mp4_mode == "concurrent_uvc":
            print("并发双录已开始。按 Ctrl+C 停止。")
        else:
            print("MKV 录制已开始。按 Ctrl+C 停止；停止后会自动转出 MP4。")
        if float(args.record_length_sec) > 0:
            print(f"计划录制时长: {float(args.record_length_sec):.1f}s")

        while True:
            ffmpeg_code = ffmpeg_proc.poll() if ffmpeg_proc is not None else None
            k4a_code = k4a_proc.poll()
            if k4a_code is not None:
                k4a_return_code = int(k4a_code)
                break
            if ffmpeg_proc is not None and ffmpeg_code is not None:
                raise RuntimeError(
                    "ffmpeg 并发录制提前退出。"
                    "Azure Kinect 在当前 Linux 环境下通常不支持 k4arecorder 与 UVC(/dev/videoX) 并发采集。"
                    "请改用默认的 --mp4_mode post_convert。"
                )
            time.sleep(0.2)
    except KeyboardInterrupt:
        interrupted = True
        print("\n收到 Ctrl+C，正在停止录制...")
    finally:
        terminate_process(k4a_proc, "k4arecorder")
        terminate_process(ffmpeg_proc, "ffmpeg")

    if k4a_return_code not in (None, 0):
        raise RuntimeError(f"k4arecorder 录制失败，退出码: {k4a_return_code}")

    if not mkv_path.exists() or mkv_path.stat().st_size <= 0:
        raise RuntimeError(f"MKV 文件不存在或为空: {mkv_path}")

    if args.mp4_mode == "post_convert":
        color_stream_index = probe_color_stream_index(mkv_path)
        ffmpeg_post_command = build_ffmpeg_post_convert_command(args, mkv_path, mp4_path, color_stream_index)
        if args.print_commands:
            print("ffmpeg 后处理命令:")
            print(format_command(ffmpeg_post_command))
        print(f"开始从 MKV 转出 MP4，COLOR 流索引: {color_stream_index}")
        run_command(ffmpeg_post_command, name="ffmpeg 后处理转码")
    else:
        if not mp4_path.exists() or mp4_path.stat().st_size <= 0:
            raise RuntimeError(f"并发模式没有生成有效 MP4 文件: {mp4_path}")

    print("录制已完成。")
    if interrupted:
        print("本次为手动停止，输出文件已正常收尾。")
    print(f"MKV: {mkv_path}")
    print(f"MP4: {mp4_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
