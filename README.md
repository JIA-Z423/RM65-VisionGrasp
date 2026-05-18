# FoundationPose-ZJ 原型系统

本仓库已整理为一个面向实际抓取实验的最小原型系统，核心功能是：

```text
YOLO 目标识别 -> SAM 掩码分割 -> FoundationPose 6D 位姿估计
-> 手眼标定转换到 RM65 base 坐标系 -> RM65 + DH 夹爪抓取
```

多智能体、论文展示、历史后处理、历史训练产物和旧入口脚本均已移动到 `temp/archive_cleanup_20260517/` 下，未做硬删除。

## 当前目录结构

```text
.
├── mutil_track_low_latency.py        # 主视觉入口：YOLO + SAM + FoundationPose 实时位姿
├── estimater.py / Utils.py           # FoundationPose 核心代码
├── datareader.py / SAM.py            # 数据读取与 SAM 封装
├── learning/                         # FoundationPose scorer/refiner 网络定义
├── model/                            # 全部 OBJ 物体模型
├── weights/                          # SAM、YOLO、FoundationPose 权重
├── parameter/                        # 相机内参和 Azure Kinect 标定
├── handeye_calibration/              # 手眼标定代码与最终 handeye_result
├── robot_control/                    # 位姿导出与通用 RM65 抓取入口
├── gripper_control/                  # DH 夹爪控制入口
├── scripts/                          # 保留的运行辅助工具
├── segment-anything/                 # SAM 运行包
├── ultralytics-main/                 # 本地 Ultralytics 运行包
├── bundlesdf/                        # FoundationPose 兼容依赖源码
└── temp/                             # 运行输出和归档复审区
```

## 关键入口

### 实时位姿估计

```bash
python mutil_track_low_latency.py \
  --device_id 1 \
  --target_part_names all \
  --init_mask_source sam \
  --show_pose_render \
  --hide_detection_boxes \
  --hide_tracked_boxes \
  --draw_pose box
```

### 导出 base 坐标系位姿

```bash
python robot_control/get_foundationpose_all_part_poses.py \
  --target_part_names combustion_lining \
  --send_pose_frame base \
  --device_id 1 \
  --init_mask_source sam \
  --output_json_file temp/pose.json
```

### 根据导出位姿进行抓取

默认 dry-run，只打印动作计划：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --pose_json_file temp/pose.json \
  --rm_host 192.168.10.18 \
  --approach_z_mm 160 \
  --pick_z_mm 45 \
  --retreat_z_mm 180 \
  --grasp_offset_y_mm -30
```

确认安全后再执行真实硬件动作：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --pose_json_file temp/pose.json \
  --rm_host 192.168.10.18 \
  --approach_z_mm 160 \
  --pick_z_mm 45 \
  --retreat_z_mm 180 \
  --grasp_offset_y_mm -30 \
  --enable_grasp \
  --execute
```

### 一条命令完成识别到抓取

`move_rm65_above_new_part.py` 也支持直接调用实时视觉链路获取当前零件位姿，然后执行机械臂抓取。默认仍是 dry-run：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --use_live_pose \
  --vision_device_id 1 \
  --vision_init_mask_source sam \
  --rm_host 192.168.10.18 \
  --approach_z_mm 160 \
  --pick_z_mm 45 \
  --retreat_z_mm 180 \
  --grasp_offset_y_mm -30 \
  --enable_grasp
```

确认相机、手眼标定、机械臂工作空间和夹爪状态都安全后，再追加：

```bash
--execute
```

### 夹爪控制

```bash
python gripper_control/gripper_cli.py \
  --command close_until_object \
  --rm_host 192.168.10.18 \
  --execute
```

## 必要资源

- OBJ 模型：`model/*.obj`
- YOLO 权重：`weights/yolo/best_obj_zj.pt`
- SAM 权重：`weights/sam_vit_b_01ec64.pth`
- FoundationPose 权重：`weights/2023-10-28-18-33-37/`、`weights/2024-01-11-20-02-45/`
- 相机内参：`parameter/cam_K.txt`、`parameter/depth_cam_K.txt`
- Azure Kinect 标定：`parameter/azure_kinect_calibration.json`
- 手眼标定结果：`handeye_calibration/temp/handeye_result.json`

## 保留的辅助工具

`scripts/` 现在只保留和原型运行/调试直接相关的工具：

- 实时服务：`foundationpose_live_service.py`、`foundationpose_live_client.py`
- 相机和 YOLO 预览：`preview_second_kinect_yolo.py`
- Azure Kinect 录制：`record_azure_kinect_mkv_and_mp4.py`
- 当前帧导出：`save_current_yolo_sam_overlay.py`、`save_current_foundationpose_6d_overlay.py`、`save_realtime_like_foundationpose_6d_overlay.py`

## 安全约定

- 机械臂和夹爪脚本默认 dry-run。
- 只有显式传入 `--execute` 才连接真实 RM65 或写夹爪寄存器。
- 执行前确认 `rm_host`、急停、工作空间、夹爪初始化、手眼标定和抓取高度。
- 手眼标定结果变化后，必须重新验证 `T_base_obj` 再执行抓取。

## 归档说明

本次最终复审清理统一移动到：

```text
temp/archive_cleanup_20260517/prototype_final_review/
```

归档清单见：

```text
temp/archive_cleanup_20260517/prototype_final_review/MANIFEST.md
```

这些内容没有删除，后续确认不用后可由你手动处理。
