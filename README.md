# RM65-VisionGrasp 原型系统

这是一个面向实验室抓取实验的视觉伺服原型项目，核心链路是：

```text
Azure Kinect RGB-D
-> YOLO 目标检测
-> SAM 掩码分割
-> FoundationPose 6D 位姿估计/跟踪
-> 手眼标定变换到 RM65 Base 坐标系
-> RM65 + DH 夹爪 dry-run 或真实抓取
```

项目保留了一套实验室默认参数和标定结果，方便快速复现实验链路。换相机、换机械臂安装位姿、换末端、换零件或换工装后，必须按本文的“个性化配置替换清单”重新复核或替换对应文件。

## 当前目录结构

```text
.
├── mutil_track_low_latency.py        # 主视觉入口：YOLO + SAM + FoundationPose 实时位姿
├── estimater.py / Utils.py           # FoundationPose 核心代码
├── datareader.py / SAM.py            # 数据读取与 SAM 封装
├── learning/                         # FoundationPose scorer/refiner 网络定义
├── model/                            # OBJ 零件模型
├── weights/                          # 大模型权重放置目录；权重不提交到 Git
├── parameter/                        # 相机内参和 Azure Kinect 标定基线
├── handeye_calibration/              # 相机标定、手眼标定和运行时坐标变换
├── robot_control/                    # 位姿导出与 RM65 抓取入口
├── gripper_control/                  # DH 夹爪控制入口
├── scripts/                          # 运行、预览、录制和调试工具
├── segment-anything/                 # 本地 SAM 源码
├── ultralytics-main/                 # 本地 Ultralytics/YOLO 源码
└── bundlesdf/                        # FoundationPose 兼容依赖源码
```

## 快速开始

第一次拿到仓库后，推荐按下面顺序走一遍：

```bash
git clone https://github.com/JIA-Z423/RM65-VisionGrasp.git
cd RM65-VisionGrasp
```

1. 按“环境安装”创建 Conda 环境并安装依赖。
2. 按 `weights/README.md` 放置 YOLO、SAM、FoundationPose 权重。
3. 按“个性化配置替换清单”复核相机内参、手眼标定和机械臂/夹爪参数。
4. 先运行预览和 dry-run，确认输出合理后再连接真实硬件执行。

最小 dry-run 抓取检查：

```bash
python robot_control/get_foundationpose_all_part_poses.py \
  --target_part_names combustion_lining \
  --send_pose_frame base \
  --device_id 0 \
  --init_mask_source sam \
  --output_json_file temp/pose.json

python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --pose_json_file temp/pose.json \
  --rm_host <RM65_IP>
```

## 环境安装

推荐基线：

- Ubuntu 20.04/22.04
- NVIDIA GPU + CUDA 11.8 兼容驱动
- Python 3.10 Conda 环境
- Azure Kinect Sensor SDK / `libk4a`
- RM65 官方 Python SDK

当前项目按 CUDA 11.8 + PyTorch 2.0 系列固定版本记录。不要直接用当前系统 Python 3.13 作为运行基线；不少视觉/CUDA 依赖对 Python 和 CUDA 版本比较敏感。

### 1. 系统依赖

```bash
sudo apt update
sudo apt install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git \
  libboost-all-dev libeigen3-dev \
  libgl1 libglib2.0-0 libegl1-mesa libxrender1 libxext6
```

安装 Azure Kinect Sensor SDK 后，确认设备可见：

```bash
k4aviewer
```

如果没有图形界面，至少确认系统能找到设备并能被当前用户访问。Azure Kinect 相关脚本依赖 `pyk4a`，但底层仍需要系统里的 `libk4a` 和 udev 权限。

### 2. Conda 环境

```bash
conda create -n rm65-visiongrasp python=3.10 -y
conda activate rm65-visiongrasp
python -m pip install --upgrade pip setuptools wheel
```

### 3. Python 依赖

先安装项目固定依赖：

```bash
pip install -r requirements.txt
```

再安装本仓库携带的 SAM 和 Ultralytics 源码：

```bash
pip install -e segment-anything
pip install -e ultralytics-main
```

安装 FoundationPose 需要的 GPU 渲染/几何扩展：

```bash
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
```

如果编译失败，先确认：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvcc --version
```

### 4. 编译本地 C++ 扩展

`mycpp` 是 FoundationPose 的本地 pybind 扩展。若未编译，代码会尝试降级，但完整性能和功能建议编译：

```bash
cd mycpp
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
cd ../..
```

BundleSDF/NeRF 路径用到额外 CUDA 扩展，主实时抓取链路通常不需要。需要使用模型自由重建时再编译：

```bash
cd bundlesdf/mycuda
python setup.py build_ext --inplace
cd ../..
```

### 5. 硬件 SDK

RM65 真实执行需要睿尔曼官方 Python SDK 能被当前环境导入：

```bash
python -c "from Robotic_Arm.rm_robot_interface import *; print('rm sdk import ok')"
```

如果这条命令失败，视觉、标定、dry-run 仍可做，但 `--execute` 相关的机械臂和夹爪动作不能运行。

## 依赖分层

| 类型 | 依赖 | 用途 |
| --- | --- | --- |
| 必需视觉依赖 | PyTorch、torchvision、OpenCV、NumPy、trimesh、Open3D、pytorch3d、nvdiffrast | FoundationPose、渲染、6D 位姿估计 |
| 检测/分割依赖 | Ultralytics、Segment Anything、SAM checkpoint、YOLO checkpoint | 初始化目标框和 mask |
| 硬件依赖 | Azure Kinect SDK、pyk4a、RM65 官方 SDK | 实时 RGB-D、机械臂状态和真实执行 |
| 夹爪依赖 | RM65 末端 Modbus RTU、DH 夹爪参数 | 通过 RM65 控制器读写夹爪寄存器 |
| 可选依赖 | Jupyter、wandb、BundleSDF CUDA 扩展、训练相关包 | 调试、训练、NeRF/模型自由路径 |

## 必要资源与模型权重

大模型权重不提交到 Git。clone 后需要手动放到下面位置：

| 资源 | 目标路径 | 说明 |
| --- | --- | --- |
| YOLO 零件检测权重 | `weights/yolo/best_obj_zj.pt` | 主实时检测默认使用 |
| SAM ViT-B 权重 | `weights/sam_vit_b_01ec64.pth` | `--init_mask_source sam` 时使用 |
| FoundationPose scorer | `weights/2023-10-28-18-33-37/model_best.pth` | 与同目录 `config.yml` 配套 |
| FoundationPose refiner | `weights/2024-01-11-20-02-45/model_best.pth` | 与同目录 `config.yml` 配套 |
| 零件 OBJ 模型 | `model/*.obj` | 代码默认按毫米模型读入并乘 `1e-3` 转米 |

`weights/**/config.yml` 和 `weights/README.md` 会进入 Git，用来保留目录结构和资源说明；`*.pt`、`*.pth` 不进入 Git。

## 个性化配置替换清单

以下文件是实验室默认基线，不是通用配置。任何硬件、安装、镜头、分辨率、末端或零件变化后，都要复核。

| 配置项 | 路径/参数 | 何时必须替换 | 检查方法 |
| --- | --- | --- | --- |
| 彩色相机内参 | `parameter/cam_K.txt` | 换相机、换分辨率、重新标定后 | 运行手眼/相机标定流程，确认投影误差 |
| 深度相机内参 | `parameter/depth_cam_K.txt` | 换 Azure Kinect 或深度配置后 | 与设备标定或 SDK 输出比对 |
| Azure Kinect 标定 | `parameter/azure_kinect_calibration.json` | 换设备或标定文件后 | 确认 RGB-D 对齐质量 |
| 手眼标定结果 | `handeye_calibration/temp/handeye_result.json` | 相机、机械臂、支架、末端安装位姿变化后 | 用 `handeye_calibration/verify_handeye_result.py` 验证 |
| YOLO 权重 | `weights/yolo/*.pt` | 换零件类别、换数据集或重训检测器后 | 先跑 YOLO/SAM 叠图检查 |
| SAM 权重 | `weights/sam_vit_b_01ec64.pth` | 更换 SAM backbone 或 checkpoint 后 | 确认 `SAM.py` 中模型类型匹配 |
| FoundationPose 权重 | `weights/*/model_best.pth` | 更换 scorer/refiner 或训练配置后 | 确认同目录 `config.yml` 匹配 |
| 零件模型 | `model/*.obj`、`mutil_track_low_latency.py` 中 `PART_SPECS` | 新增/删除零件或模型坐标变化后 | 确认模型尺度、坐标轴、包围盒 |
| 相机编号 | `--device_id`、`--vision_device_id` | 多台 Azure Kinect 或 USB 枚举变化后 | 先运行预览脚本找设备 |
| RM65 地址 | `--rm_host <RM65_IP>` | 换机器人控制器或网络后 | dry-run 后再执行真实连接 |
| 抓取参数 | `--approach_z_mm`、`--pick_z_mm`、`--retreat_z_mm`、`--grasp_offset_*_mm` | 换夹爪、指尖、工装或零件后 | 从 dry-run 和低速单次实验开始 |
| 夹爪 Modbus | `gripper_control` 默认参数 | 换夹爪型号、ID、波特率或端口后 | 先运行 `gripper_cli.py --command status` |

相机和手眼标定的完整流程见 `handeye_calibration/手眼标定代码说明.md`。夹爪参数说明见 `gripper_control/README.md`。机械臂抓取输入约定见 `robot_control/README.md`。

## 常用运行流程

### 1. 相机和 YOLO 预览

```bash
python scripts/preview_second_kinect_yolo.py \
  --device_id 0 \
  --yolo_weights weights/yolo/best_obj_zj.pt
```

### 2. 保存 YOLO + SAM 当前帧叠图

```bash
python scripts/save_current_yolo_sam_overlay.py \
  --yolo_weights weights/yolo/best_obj_zj.pt \
  --sam_weights weights/sam_vit_b_01ec64.pth
```

输出默认写入 `temp/`，该目录不会进入 Git。部分辅助脚本历史默认路径是 `weights/yolo/best.pt`；如果你的检测权重文件名不同，优先显式传 `--yolo_weights`。

### 3. 实时位姿估计

```bash
python mutil_track_low_latency.py \
  --device_id 0 \
  --target_part_names all \
  --init_mask_source sam \
  --show_pose_render \
  --hide_detection_boxes \
  --hide_tracked_boxes \
  --draw_pose box
```

默认输出 `base` 坐标系位姿，需要 `handeye_calibration/temp/handeye_result.json` 有效。如果只想看相机坐标系结果，可加：

```bash
--send_pose_frame camera
```

### 4. 导出 base 坐标系位姿

```bash
python robot_control/get_foundationpose_all_part_poses.py \
  --target_part_names combustion_lining \
  --send_pose_frame base \
  --device_id 0 \
  --init_mask_source sam \
  --output_json_file temp/pose.json
```

### 5. 抓取 dry-run

dry-run 只打印动作计划，不连接真实 RM65：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --pose_json_file temp/pose.json \
  --rm_host <RM65_IP> \
  --approach_z_mm 160 \
  --pick_z_mm 45 \
  --retreat_z_mm 180 \
  --grasp_offset_y_mm -30
```

### 6. 真实执行

确认急停、工作空间、工具坐标系、手眼标定和抓取高度后，再加 `--enable_grasp --execute`：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --pose_json_file temp/pose.json \
  --rm_host <RM65_IP> \
  --approach_z_mm 160 \
  --pick_z_mm 45 \
  --retreat_z_mm 180 \
  --grasp_offset_y_mm -30 \
  --enable_grasp \
  --execute
```

### 7. 一条命令完成识别到抓取

默认仍是 dry-run：

```bash
python robot_control/move_rm65_above_new_part.py \
  --part_name combustion_lining \
  --use_live_pose \
  --vision_device_id 0 \
  --vision_init_mask_source sam \
  --rm_host <RM65_IP> \
  --approach_z_mm 160 \
  --pick_z_mm 45 \
  --retreat_z_mm 180 \
  --grasp_offset_y_mm -30 \
  --enable_grasp
```

确认安全后再追加：

```bash
--execute
```

### 8. 夹爪控制

```bash
python gripper_control/gripper_cli.py \
  --command status \
  --rm_host <RM65_IP>

python gripper_control/gripper_cli.py \
  --command close_until_object \
  --rm_host <RM65_IP> \
  --force 50 \
  --speed 30 \
  --execute
```

## 开发扩展指南

- 新增零件：把 OBJ 放到 `model/`，在 `mutil_track_low_latency.py` 的 `PART_SPECS` 中加入名称、类别 ID 和模型文件，并训练/替换 YOLO 权重。
- 更换检测器：优先保持 `weights/yolo/best_obj_zj.pt` 路径不变，或运行时传 `--yolo_weights`。
- 更换相机：先更新 `parameter/` 下的内参和标定，再重新做手眼标定。
- 扩展抓取策略：优先在 `robot_control/part_grasp_utils.py` 中增加可测试的几何函数，再接入 `move_rm65_above_new_part.py`。
- 输出或服务化：`scripts/foundationpose_live_service.py` 和 `scripts/foundationpose_live_client.py` 提供了实时服务入口。

运行基础测试：

```bash
python -m pytest gripper_control/tests handeye_calibration/tests
python -m pytest robot_control/tests
```

如果 `robot_control/tests` 因缺少 `trimesh` 等依赖失败，先确认已安装完整 `requirements.txt`。

## Git 与数据管理约定

- 不提交 `*.pt`、`*.pth`、录制视频、点云、实验输出和 `temp/`。
- 小型配置、README、示例 YAML、OBJ 模型可以提交。
- 新增个人配置时优先使用 `.example.yaml` 或 README 说明，不要把个人路径、真实 IP、临时实验结果写入 Git。
- 推送前建议检查：

```bash
git status --short --ignored
git ls-files -ci --exclude-standard
git ls-files -z | xargs -0 du -b | sort -nr | head -20
```

## 安全注意事项

- 机械臂和夹爪脚本默认 dry-run。
- 只有显式传入 `--execute` 才连接真实 RM65 或写夹爪寄存器。
- 执行前确认 `rm_host`、急停、工作空间、工具坐标系、夹爪初始化、手眼标定和抓取高度。
- 手眼标定结果变化后，必须重新验证 `T_base_obj` 再执行抓取。
- 第一次真实执行建议低速、单步、有人看护，并准备急停。

## 参考项目

- NVlabs FoundationPose: https://github.com/NVlabs/FoundationPose
- Meta Segment Anything: https://github.com/facebookresearch/segment-anything
- Ultralytics YOLO Quickstart: https://docs.ultralytics.com/quickstart/
