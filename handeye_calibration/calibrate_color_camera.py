from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='用棋盘格图像标定彩色相机，生成 cam_K.txt 和 dist_color.json')
    parser.add_argument('--images_dir', default='handeye_calibration/samples/camera_calib_images', help='标定图片目录')
    parser.add_argument('--image_glob', default='*.png', help='图片匹配模式')
    parser.add_argument('--pattern_cols', type=int, default=11, help='棋盘格横向内角点数')
    parser.add_argument('--pattern_rows', type=int, default=8, help='棋盘格纵向内角点数')
    parser.add_argument('--square_size_m', type=float, default=0.01, help='?????????????? 0.01')
    parser.add_argument('--output_dir', default='handeye_calibration/samples/camera', help='输出目录')
    parser.add_argument('--debug_dir', default='handeye_calibration/temp/camera_calibration', help='角点可视化输出目录')
    return parser.parse_args()


def build_object_points(pattern_size: tuple[int, int], square_size_m: float) -> np.ndarray:
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)
    return objp


def find_corners(gray: np.ndarray, pattern_size: tuple[int, int]):
    flags = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
    if found:
        return found, corners
    found, corners = cv2.findChessboardCorners(gray, pattern_size)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    return found, corners


def main() -> None:
    args = parse_args()
    pattern_size = (args.pattern_cols, args.pattern_rows)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    debug_dir = Path(args.debug_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.glob(args.image_glob))
    if not image_paths:
        raise SystemExit(f'未找到标定图像: {images_dir} / {args.image_glob}')

    obj_points_single = build_object_points(pattern_size, args.square_size_m)
    obj_points = []
    img_points = []
    image_size = None
    used_images = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = find_corners(gray, pattern_size)
        if not found:
            continue
        obj_points.append(obj_points_single)
        img_points.append(corners)
        used_images.append(image_path.name)
        image_size = (gray.shape[1], gray.shape[0])
        debug_image = image.copy()
        cv2.drawChessboardCorners(debug_image, pattern_size, corners, found)
        cv2.imwrite(str(debug_dir / image_path.name), debug_image)

    if len(obj_points) < 8:
        raise SystemExit(f'有效标定图像不足，当前只有 {len(obj_points)} 张，建议至少 12 张')

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        image_size,
        None,
        None,
    )

    reproj_errors = []
    for i in range(len(obj_points)):
        projected, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        error = cv2.norm(img_points[i], projected, cv2.NORM_L2) / len(projected)
        reproj_errors.append(float(error))

    cam_k_path = output_dir / 'cam_K.txt'
    np.savetxt(cam_k_path, camera_matrix, fmt='%.9f')

    dist_path = output_dir / 'dist_color.json'
    dist_doc = {
        'dist_color': dist_coeffs.reshape(-1).tolist(),
        'model': 'opencv_calibrateCamera',
        'pattern_size': [args.pattern_cols, args.pattern_rows],
        'square_size_m': args.square_size_m,
        'image_size': list(image_size),
        'num_images_used': len(used_images),
        'mean_reprojection_error_px': float(np.mean(reproj_errors)),
        'per_image_reprojection_error_px': reproj_errors,
        'used_images': used_images,
    }
    dist_path.write_text(json.dumps(dist_doc, ensure_ascii=False, indent=2), encoding='utf-8')

    intrinsics_doc = {
        'K_color': camera_matrix.tolist(),
        'dist_color': dist_coeffs.reshape(-1).tolist(),
        'image_size': list(image_size),
        'num_images_used': len(used_images),
        'mean_reprojection_error_px': float(np.mean(reproj_errors)),
    }
    (output_dir / 'camera_intrinsics_full.json').write_text(
        json.dumps(intrinsics_doc, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    print(f'有效图片数: {len(used_images)}')
    print(f'平均重投影误差: {np.mean(reproj_errors):.4f} px')
    print(f'已生成: {cam_k_path}')
    print(f'已生成: {dist_path}')
    print(f'已生成: {output_dir / "camera_intrinsics_full.json"}')


if __name__ == '__main__':
    main()
