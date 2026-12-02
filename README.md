# RM65 VisionGrasp · Revo1 Touch

`revo1` 分支面向 RM65 与 BrainCo Revo1 触觉版灵巧手。使用 Azure Kinect RGB-D、YOLO、SAM 和 FoundationPose 定位零件，并通过手眼标定将 6D 位姿转换到 RM65 `Base`。可切换到 VLM 模式，按自然语言任务选择工具并定位可握持部件。当前可实时追踪、预览和向后续抓取规划提供定位结果。抓取姿态、机械臂路径、六关节目标及触觉数据接口均处于预留阶段。

```text
Azure Kinect RGB-D → YOLO 或 VLM → SAM → FoundationPose
        → T_base_camera → Revo1 抓取规划输入
```

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `vision_grasp/__main__.py` | 统一入口，提供 `track` 和 `preview` |
| `vision_grasp/config.py`、`config.example.yaml` | 加载相机、模型、手眼、零件、RM65 和 Revo1 参数 |
| `vision_grasp/camera.py` | Azure Kinect 同步取帧，使用 SDK 将深度对齐到彩色图，统一校正、缩放和单位 |
| `vision_grasp/detection.py` | 按配置的类别 ID 选取 YOLO 框，供两种感知模式使用的 SAM 分割 |
| `vision_grasp/vlm.py`、`vision_grasp/perception.py` | VLM 工具选择及局部部件定位、独立图片测试、注册与追踪调度 |
| `vision_grasp/pose.py`、`vision_grasp/visualization.py` | FoundationPose 注册和基础追踪，在同一窗口绘制检测框、掩码及投影包围盒 |
| `vision_grasp/grasp.py` | 定位结果结构 `GraspObservation`，以及预留关节目标、TCP 和路径的 `GraspPlan` |
| `vision_grasp/robot.py` | RM65 官方 SDK 会话、状态读取、坐标系检查和候选位姿逆解预检查 |
| `vision_grasp/revo1.py` | Revo1 Touch 串口配置、只读设备识别、六个主动关节目标及预留触觉接口 |
| `handeye_calibration/` | 保留相机标定、手眼样本采集、计算和验证工具，以及运行时矩阵计算 |
| `estimater.py`、`Utils.py`、`datareader.py`、`learning/`、`mycpp/` | FoundationPose 估计器、网络、几何及原生扩展 |
| `segment-anything/`、`ultralytics-main/` | SAM 和 Ultralytics 8.3.218 源码 |
| `parameter/`、`model/`、`weights/` | 标定基线、CAD、权重目录和模型配置 |

## 安装环境

基线为 Linux、Python 3.10、NVIDIA GPU、CUDA Toolkit 11.8 和相应驱动。Azure Kinect 需要 Sensor SDK（`libk4a`）与 USB/udev 访问权限，可用 `k4aviewer` 检查取流。图形预览需要可用的 OpenCV GUI 会话。

```bash
git clone --branch revo1 https://github.com/JIA-Z423/RM65-VisionGrasp.git RM65-VisionGrasp-Revo1
cd RM65-VisionGrasp-Revo1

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

FoundationPose 注册依赖 `mycpp.cluster_poses`。已有 Git Worktree 可直接使用。权重、`config.local.yaml` 和 `mycpp/build/` 是各工作目录的本地文件。新 Worktree 可在配置中使用已有权重的绝对路径，并单独编译 `mycpp`。

RM65 状态查询、逆解预检查和手眼样本采集需要与现场控制器匹配的睿尔曼官方 Python SDK。以下命令仅验证能否导入。

```bash
python -c "from Robotic_Arm.rm_robot_interface import RoboticArm"
```

显式查询灵巧手身份时才需要 BrainCo 官方 Python SDK。适配器使用 2.x 接口，以下命令为官方文档给出的安装版本。 [BrainCo SDK 安装说明](https://www.brainco-hz.com/docs/revolimb-hand/revo1/get_sdk.html)

```bash
python -m pip install 'bc-stark-sdk==2.0.9'
```

## 配置现场参数

```bash
cp config.example.yaml config.local.yaml
```

视觉资源相对路径以 YAML 文件所在目录为基准。`config.local.yaml` 不进入 Git。示例中的标定参数沿用原实验场景。换装后复核手眼结果，并单独标定 Revo1 工具坐标系与 TCP。

| 配置 | 操作 |
| --- | --- |
| `camera` | 选择 Kinect `device_id`、分辨率、深度模式、帧率、曝光、增益和白平衡。默认 1536p、WFOV 2×2 binning、30 FPS，校正后的 RGB-D 和投影内参按 0.67 缩放。 |
| `camera.intrinsics_path`、`camera.distortion_path` | 自行标定时填写同一分辨率下的 `cam_K.txt` 与 `dist_color.json`。示例仅指定 K，使用设备的彩色畸变和源内参，将图像校正到指定 K。两个键均为 `null` 时使用设备标定。 |
| `handeye_result` | 指向固定相机到机械臂 Base 的标定结果，矩阵为 `T_base_camera`。换相机、安装位姿或末端后，重新采集并验证。 |
| `detection`、`pose` | 按 [权重说明](weights/README.md) 放置 YOLO、SAM、FoundationPose scorer/refiner 权重。权重路径、模型配置和推理参数均可在 YAML 中设置。 |
| `targets`、`default_target` | 每个零件填写 YOLO 的数字 `class_id`、CAD `mesh_path` 和转米比例 `mesh_scale`。仓库零件以毫米为单位，比例为 `0.001`。如果 CAD 有已知旋转对称性，可填写 `symmetries` 为一组 4×4 齐次矩阵。 |
| `robot` | 显式查询时填写 RM65 控制器 `host`，核对端口与当前工作坐标系 `Base`。`tool_frame: null` 可查看当前工具名称，使用逆解预检查前应填写已标定的 Revo1 工具坐标系。 |
| `revo1` | 触觉版通过本机 USB–RS-485 适配器使用 Modbus RTU。填写 `port`（例如 `/dev/serial/by-id/...`）、`baudrate` 和 `slave_id`。示例波特率为 `115200`，从站 ID 为 `1`，以设备实际配置为准。 |

更新配置后，可用现有标定工具验证 `T_base_camera`。 [相机与手眼标定原理及流程](doc/相机与手眼标定.md)

## 运行流程

以下为默认 YOLO 模式。VLM 配置、独立测试和工具部件追踪参见 [多模态大模型可供性感知与工具抓取使用说明](doc/多模态大模型可供性感知与工具抓取使用说明.md)。

### 1. 实时追踪

```bash
python -m vision_grasp track --config config.local.yaml --target combustion_lining
python -m vision_grasp track --config config.local.yaml --target combustion_lining --frame base
```

每次运行选择一个配置内的零件。同类有多个检测时使用置信度最高的框。首次由 YOLO 和 SAM 提供掩码，随后调用 FoundationPose 的 `track_one`。位姿失效时重新检测，按 `r` 可主动重新注册。按 `q`、Esc 或 Ctrl+C 退出。无桌面可添加 `--headless`。预览通过 `pose_timeout_s` 限制等待位姿的时间，默认 90 秒。

输出的 `T_camera_object` 表示 CAD 原点的位姿，`T_camera_bbox` 表示 CAD 有向包围盒的中心和坐标轴。带 `--frame base` 时，分别左乘 `T_base_camera` 得到 Base 下的位姿。矩阵平移分量单位为米。

### 2. 抓取预览

```bash
python -m vision_grasp preview --config config.local.yaml --target combustion_lining
```

预览重新采集并注册目标，冻结当前图像的 3D 框和初始化分割，输出 `T_base_object`、`T_base_bbox`。`GraspObservation` 将这两个位姿、目标名称和包围盒局部边界传给 `plan_grasp()`。当前六个角度和候选 TCP 均显示为 `None`，机械臂路径为空。`track` 和 `preview` 都可在 RM65 与灵巧手断开的状态下运行。加 `--headless` 后，预览打印数据即退出。

## 硬件 Python 接口

### Revo1 Touch

`Revo1Hand.read_device_info()` 使用配置的 RS-485 串口读取型号、序列号和固件版本，确认 SDK 识别为 `Revo1Touch` 后释放连接。配置 `revo1.port` 后可单独调用。

```python
import asyncio

from vision_grasp.config import load_config
from vision_grasp.revo1 import Revo1Config, Revo1Hand

config = load_config("config.local.yaml")
hand = Revo1Hand(Revo1Config(**config["revo1"]))
print(asyncio.run(hand.read_device_info()))
```

`Revo1JointTargets` 按拇指屈伸、拇指内收外展、食指、中指、无名指和小指的顺序保存六个主动关节的目标角，单位为度，默认均为 `None`。BrainCo Python SDK 的位置值使用 0–1000，触觉版 Modbus 位置值使用 0–100。当前代码只校验目标角的范围，角度到设备位置的转换待实机标定后实现。`set_joint_targets()` 和 `read_tactile()` 当前均抛出 `NotImplementedError`。 [BrainCo 产品参数](https://www.brainco-hz.com/docs/revolimb-hand/revo1/parameters.html) · [Python SDK](https://www.brainco-hz.com/docs/revolimb-hand/revo1/python_sdk.html) · [触觉版 Modbus 协议](https://www.brainco-hz.com/docs/revolimb-hand/revo1/modbus_touch.html)

### RM65

`RM65.read_state()` 验证控制器状态及配置的坐标系，并读取关节角和 TCP。`precheck_ik()` 接收调用方提供的 TCP 候选位姿，逐个求逆解。它使用当前关节角作为第一个种子，再用前一个解作为下一姿态的种子。TCP 格式为 `(x, y, z, rx, ry, rz)`，单位为米和弧度。控制接口当前用于读取和检查，运动执行尚未接入。

```python
from vision_grasp.config import load_config
from vision_grasp.robot import RM65, RobotConfig

config = load_config("config.local.yaml")
with RM65(RobotConfig(**config["robot"])) as arm:
    print(arm.read_state())
```

后续开发包括从 `GraspObservation` 生成候选手型和 TCP、校准角度与设备位置的对应关系、验证机械臂路径和运行条件，以及接入触觉采集与反馈。

## 开发检查

```bash
python -m vision_grasp --help
python -m compileall -q vision_grasp handeye_calibration learning estimater.py
python -m unittest discover -s handeye_calibration/tests
```

当前检查可使用相机与 SDK 替身验证位姿传递、端口释放、坐标系检查及运动接口的占位行为。现场需验证 Kinect 取流与对齐、模型推理、手眼结果、Revo1 型号与连接参数，以及 RM65 工具坐标系和 TCP。

上游项目：[FoundationPose](https://github.com/NVlabs/FoundationPose)、[Segment Anything](https://github.com/facebookresearch/segment-anything)、[Ultralytics](https://github.com/ultralytics/ultralytics)。
