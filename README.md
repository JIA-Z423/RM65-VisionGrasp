# RM65 VisionGrasp

使用 Azure Kinect 的 RGB-D 图像，用 YOLO 检测指定零件、SAM 从检测框生成掩码，再由 FoundationPose 注册并逐帧跟踪 6D 位姿。抓取入口通过手眼标定将检测结果转换到 RM65 Base，按原有策略规划并控制 RM65 和 DH 夹爪。

```text
Azure Kinect RGB-D → YOLO → SAM → FoundationPose
        → T_base_camera → 抓取规划 → RM65 官方 SDK + DH Modbus RTU
```

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `vision_grasp/__main__.py` | 统一入口，提供 `track`、`preview`、`grasp` 三种模式 |
| `vision_grasp/config.py`、`config.example.yaml` | 加载和集中配置相机、模型、手眼、零件、抓取及两套执行硬件参数 |
| `vision_grasp/camera.py` | Azure Kinect 同步取帧，使用 SDK 将深度对齐到彩色图，统一校正、缩放和单位 |
| `vision_grasp/detection.py` | 按配置的类别 ID 选取 YOLO 框，调用 SAM 分割 |
| `vision_grasp/pose.py`、`vision_grasp/visualization.py` | FoundationPose 注册和基础追踪，在同一窗口绘制检测框、掩码及投影包围盒 |
| `vision_grasp/grasp.py`、`vision_grasp/geometry.py` | 计算包围盒 XY 主轴、夹爪方向、TCP 和各阶段目标 |
| `vision_grasp/robot.py`、`gripper_control/` | RM65 坐标系和 IK 预检查、运动执行、DH 寄存器控制及独立夹爪工具 |
| `handeye_calibration/` | 保留相机标定、手眼样本采集、计算和验证工具，以及运行时矩阵计算 |
| `estimater.py`、`Utils.py`、`datareader.py`、`learning/`、`mycpp/` | FoundationPose 估计器、网络、几何及原生扩展 |
| `segment-anything/`、`ultralytics-main/` | SAM 和 Ultralytics 8.3.218 源码 |
| `parameter/`、`model/`、`weights/` | 标定基线、CAD、权重目录和模型配置 |

## 安装环境

基线为 Linux、Python 3.10、NVIDIA GPU、CUDA Toolkit 11.8 和相应驱动。Azure Kinect 需要 Sensor SDK（`libk4a`）与 USB/udev 访问权限，可用 `k4aviewer` 检查取流。图形预览需要可用的 OpenCV GUI 会话。

```bash
git clone https://github.com/JIA-Z423/RM65-VisionGrasp.git
cd RM65-VisionGrasp

sudo apt install build-essential gcc-11 g++-11 cmake ninja-build \
  libboost-all-dev libeigen3-dev libgl1 libglib2.0-0 libegl1-mesa libxrender1 libxext6
conda create -n rm65-visiongrasp python=3.10
conda activate rm65-visiongrasp
python -m pip install setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e segment-anything -e ultralytics-main --no-deps
```

项目使用 OpenCV contrib 的 ArUco 接口。`requirements.txt` 已安装 `opencv-contrib-python` 并列出 YOLO 的运行依赖，安装 vendored 模型包时使用 `--no-deps` 以防另装一个提供同名 `cv2` 的 wheel。

FoundationPose 还需 CUDA 渲染及几何扩展。以下版本对应上面的 PyTorch/CUDA 基线。首次使用时 nvdiffrast 会编译 CUDA 扩展。如编译器版本不匹配，先设置 `CC`、`CXX`、`CUDAHOSTCXX` 指向与 CUDA 11.8 兼容的编译器，并确认 `nvcc` 可用。

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvcc --version
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.5"
python -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3"

cmake -S mycpp -B mycpp/build -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DPYTHON_EXECUTABLE="$(command -v python)"
cmake --build mycpp/build -j2
python -c "from mycpp.build.mycpp import cluster_poses"
```

FoundationPose 注册依赖 `mycpp.cluster_poses`。真实执行、夹爪操作和手眼采集还需安装与控制器匹配的睿尔曼官方 Python SDK。以下命令仅验证能否导入。

```bash
python -c "from Robotic_Arm.rm_robot_interface import RoboticArm"
```

## 配置现场参数

```bash
cp config.example.yaml config.local.yaml
```

相对路径以 YAML 文件所在目录为基准。`config.local.yaml` 不进入 Git。示例中的标定和抓取参数来自原实验场景，接入实机时要逐项核对。

| 配置 | 操作 |
| --- | --- |
| `camera` | 选择 Kinect `device_id`、分辨率、深度模式、帧率、曝光、增益和白平衡。默认 1536p、WFOV 2×2 binning、30 FPS，校正后的 RGB-D 和投影内参按 0.67 缩放。 |
| `camera.intrinsics_path`、`camera.distortion_path` | 自行标定时填写同一分辨率下的 `cam_K.txt` 与 `dist_color.json`。示例仅指定 K，使用设备的彩色畸变和源内参，将图像校正到指定 K。两个键均为 `null` 时使用设备标定。 |
| `handeye_result` | 指向固定相机到机械臂 Base 的标定结果，矩阵为 `T_base_camera`。换相机、安装位姿或末端后，重新采集并验证。 |
| `detection`、`pose` | 按 [权重说明](weights/README.md) 放置 YOLO、SAM、FoundationPose scorer/refiner 权重。权重路径、模型配置和推理参数均可在 YAML 中设置。 |
| `targets`、`default_target` | 每个零件填写 YOLO 的数字 `class_id`、CAD `mesh_path` 和转米比例 `mesh_scale`。仓库零件以毫米为单位，比例为 `0.001`。如果 CAD 有已知旋转对称性，可填写 `symmetries` 为一组 4×4 齐次矩阵。 |
| `grasp` | 设定 Base 下的 XY 补偿、三个 TCP 绝对高度（单位 mm）及工具坐标系内夹爪闭合角。默认 XY 补偿为 `(0, -30)`，上方、下探、回撤分别为 `130 / 20 / 160` mm。 |
| `robot` | 填写控制器 `host`，核对端口、工作坐标系 `Base`、工具坐标系 `Arm_Tip`、运动类型和速度。若更改工作坐标系名称，该坐标系的原点和轴向仍须与标定所用 Base 一致。运动按阻塞调用顺序执行。 |
| `gripper`、`gripper_actions` | 核对 Modbus 端口、波特率、设备地址、行程、夹持力、速度、初始化模式和超时。 |

彩色相机标定、手眼采集、求解与一致性验证见 [手眼标定操作说明](handeye_calibration/手眼标定代码说明.md) 和 [相机标定说明](handeye_calibration/相机标定说明.md)。更新配置后，先用标定工具确认 `T_base_camera`。独立标定采集工具沿用控制器状态读取接口。

## 运行流程

### 1. 实时追踪

```bash
python -m vision_grasp track --config config.local.yaml --target combustion_lining
python -m vision_grasp track --config config.local.yaml --target combustion_lining --frame base
```

每次运行选择一个配置内的零件。同类有多个检测时使用置信度最高的框。首次由 YOLO 和 SAM 提供掩码，随后调用 FoundationPose 的 `track_one`。位姿失效时重新检测，按 `r` 可主动重新注册。按 `q`、Esc 或 Ctrl+C 退出。无桌面可添加 `--headless`。预览和执行通过 `pose_timeout_s` 限制等待位姿的时间，默认 90 秒。

输出的 `T_camera_object` 表示 CAD 原点的位姿，`T_camera_bbox` 表示 CAD 有向包围盒的中心和坐标轴。带 `--frame base` 时，分别左乘 `T_base_camera` 得到 Base 下的位姿。矩阵平移分量单位为米。抓取使用 `T_base_bbox` 和对应包围盒角点。

### 2. 抓取预览

```bash
python -m vision_grasp preview --config config.local.yaml --target combustion_lining
```

预览重新采集并注册目标，冻结当前图像的 3D 框和初始化分割，打印主轴、夹爪朝向、补偿后中心和运动计划。该模式无需 RM65 连接，也无需填写 `robot.host`。回放位置来自实际执行前的 TCP XY，预览会说明位置来源。设定 `--headless` 后，打印计划即退出。可加 `--approach-only` 只预览上方到位。

### 3. 单次实际执行

执行前核对急停、工作空间、工装、目标稳定性、TCP、手眼标定和三个高度。先运行预览，第一次实机联调使用现场确认过的低速和上方到位模式。

```bash
python -m vision_grasp grasp --config config.local.yaml --target combustion_lining --execute --approach-only
python -m vision_grasp grasp --config config.local.yaml --target combustion_lining --execute
```

入口在本进程内取得新 RGB-D 位姿、完成计划，并在运动前释放相机。执行时切换并确认工作与工具坐标系，读取起始 TCP 和关节角，预检查各阶段 IK。原 yaw 无解时尝试 yaw + 180°。默认流程是上方到位、张开、直线下探、夹持并确认检测到物体、直线回撤，再移回起始 TCP 的 XY，下降、打开释放、回撤。控制器报告错误、IK 无解或夹持失败时停止后续动作。

夹爪可通过独立的 [夹爪工具](gripper_control/README.md) 读取状态或单独操作。

## 开发检查

```bash
python -m vision_grasp --help
python -m compileall -q vision_grasp handeye_calibration gripper_control learning estimater.py
python -m unittest discover -s tests
python -m unittest discover -s gripper_control/tests
python -m unittest discover -s handeye_calibration/tests
```

硬件无关的检查覆盖抓取几何、夹爪协议和手眼工具。Kinect 同步取流、光学对齐、实际模型推理、现场标定、RM65 可达性和夹持放置效果需结合设备验证。

上游项目：[FoundationPose](https://github.com/NVlabs/FoundationPose)、[Segment Anything](https://github.com/facebookresearch/segment-anything)、[Ultralytics](https://github.com/ultralytics/ultralytics)。
