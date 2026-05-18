<a href="https://www.ultralytics.com/" target="_blank"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# 使用 Ultralytics YOLO 进行多目标跟踪

<img width="1024" src="https://user-images.githubusercontent.com/26833433/243418637-1d6250fd-1515-4c10-a844-a32818ae6d46.png" alt="Ultralytics YOLO trackers visualization">

[目标跟踪](https://www.ultralytics.com/glossary/object-tracking) 是 [视频分析](https://en.wikipedia.org/wiki/Video_content_analysis) 中的重要组成部分，它不仅要识别每一帧中目标的位置和类别，还要为同一个目标在连续帧中分配稳定的 ID。该能力广泛适用于安防监控、实时体育分析、自动驾驶等场景。你也可以在官方的 [跟踪文档页面](https://docs.ultralytics.com/modes/track/) 中查看更多说明。

## 为什么用 Ultralytics YOLO 做目标跟踪？

Ultralytics YOLO 的跟踪结果与普通 [目标检测](https://docs.ultralytics.com/tasks/detect/) 输出保持一致，但额外提供持久化的目标 ID，因此更容易在视频流上完成连续分析。它的主要优势包括：

- **高效**：可在尽量不损失精度的前提下实现实时处理
- **灵活**：支持多种成熟的跟踪算法和配置方案
- **易用**：同时提供简洁的 [Python API](https://docs.ultralytics.com/usage/python/) 和 [CLI](https://docs.ultralytics.com/usage/cli/)
- **可定制**：可以与 [自训练 YOLO 模型](https://docs.ultralytics.com/modes/train/) 结合，用于行业定制场景

**视频演示：** 使用 Ultralytics YOLOv8 做检测与跟踪

[![Watch the video](https://user-images.githubusercontent.com/26833433/244171528-66a4a68d-cb85-466a-984a-34301616b7a3.png)](https://www.youtube.com/watch?v=hHyHmOtmEgs)

## 核心特性

Ultralytics YOLO 在继承原有检测能力的同时，也提供了实用的目标跟踪功能：

- **实时跟踪**：适合高帧率视频流
- **多种跟踪器支持**：可在多个成熟算法中选择
- **可调参数**：支持根据任务需求自定义跟踪参数

## 可用跟踪器

Ultralytics YOLO 当前支持以下跟踪算法。使用时通过传入对应的 YAML 配置文件即可启用，例如 `tracker=tracker_type.yaml`：

- **BoT-SORT**：配置文件为 [`botsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/botsort.yaml)，基于 [BoT-SORT 论文](https://arxiv.org/abs/2206.14651) 及其官方实现
- **ByteTrack**：配置文件为 [`bytetrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/bytetrack.yaml)，基于 [ByteTrack 论文](https://arxiv.org/abs/2110.06864) 及其官方实现

默认跟踪器是 **BoT-SORT**。

## 用法

在视频流上运行跟踪时，可以使用训练好的 Detect、Segment 或 Pose 模型，例如 [Ultralytics YOLO11n](https://docs.ultralytics.com/models/yolo11/)、YOLO11n-seg、YOLO11n-pose 等。

```python
# Python
from ultralytics import YOLO

# 加载官方模型或自定义模型
model = YOLO("yolo11n.pt")  # 官方 Detect 模型
# model = YOLO("yolo11n-seg.pt")   # 官方 Segment 模型
# model = YOLO("yolo11n-pose.pt")  # 官方 Pose 模型
# model = YOLO("path/to/best.pt")  # 自定义训练模型

# 使用默认跟踪器运行跟踪
results = model.track(source="https://youtu.be/LNwODJXcvt4", show=True)
# 使用 ByteTrack
# results = model.track(source="https://youtu.be/LNwODJXcvt4", show=True, tracker="bytetrack.yaml")
```

```bash
# CLI
yolo track model=yolo11n.pt source="https://youtu.be/LNwODJXcvt4"
# yolo track model=yolo11n-seg.pt source="https://youtu.be/LNwODJXcvt4"
# yolo track model=yolo11n-pose.pt source="https://youtu.be/LNwODJXcvt4"
# yolo track model=path/to/best.pt source="https://youtu.be/LNwODJXcvt4"
# yolo track model=path/to/best.pt tracker="bytetrack.yaml"
```

## 配置

### 跟踪参数

你可以像常规推理一样传入置信度、IoU 等参数：

```python
# Python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model.track(source="https://youtu.be/LNwODJXcvt4", conf=0.3, iou=0.5, show=True)
```

```bash
# CLI
yolo track model=yolo11n.pt source="https://youtu.be/LNwODJXcvt4" conf=0.3 iou=0.5 show
```

### 选择自定义跟踪器配置

Ultralytics 允许你使用修改后的跟踪器配置文件。你可以从 [ultralytics/cfg/trackers](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers) 复制一份 YAML（例如 `custom_tracker.yaml`），并根据需求调整其中的大部分参数（除了 `tracker_type`）。

```python
# Python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model.track(source="https://youtu.be/LNwODJXcvt4", tracker="custom_tracker.yaml")
```

```bash
# CLI
yolo track model=yolo11n.pt source="https://youtu.be/LNwODJXcvt4" tracker='custom_tracker.yaml'
```

完整参数请参考仓库中的 [Tracking Configuration files](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers)。

## Python 示例

### 连续保持轨迹的循环跟踪

下面的脚本使用 [OpenCV](https://opencv.org/) 和 Ultralytics YOLO11 对视频逐帧做目标跟踪。请确保你已经安装 `opencv-python` 和 `ultralytics`。其中 [`persist=True`](https://docs.ultralytics.com/modes/predict/#tracking) 表示当前帧是前一帧的后续，从而让跟踪器可以延续上一帧的轨迹。

```python
# Python
import cv2

from ultralytics import YOLO

# 加载 YOLO11 模型
model = YOLO("yolo11n.pt")

# 打开视频
video_path = "path/to/video.mp4"
cap = cv2.VideoCapture(video_path)

# 逐帧处理
while cap.isOpened():
    success, frame = cap.read()

    if success:
        # 对当前帧执行跟踪，并在帧间保持轨迹
        results = model.track(frame, persist=True)

        # 绘制结果
        annotated_frame = results[0].plot()

        # 显示结果
        cv2.imshow("YOLO11 Tracking", annotated_frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()
```

请注意，这里使用的是 `model.track(frame)` 而不是 `model(frame)`，因为前者会显式开启目标跟踪。

### 绘制目标轨迹历史

将连续帧中的目标运动轨迹画出来，有助于观察视频中的运动模式。下面的示例展示了如何用 YOLO11 跟踪目标，并把检测框中心点连成轨迹线。

```python
# Python
from collections import defaultdict

import cv2
import numpy as np

from ultralytics import YOLO

# 加载 YOLO11 模型
model = YOLO("yolo11n.pt")

# 打开视频
video_path = "path/to/video.mp4"
cap = cv2.VideoCapture(video_path)

# 保存每个目标的轨迹历史
track_history = defaultdict(lambda: [])

while cap.isOpened():
    success, frame = cap.read()

    if success:
        result = model.track(frame, persist=True)[0]

        if result.boxes and result.boxes.is_track:
            boxes = result.boxes.xywh.cpu()
            track_ids = result.boxes.id.int().cpu().tolist()

            frame = result.plot()

            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box
                track = track_history[track_id]
                track.append((float(x), float(y)))
                if len(track) > 30:
                    track.pop(0)

                points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)

        cv2.imshow("YOLO11 Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()
```

### 多线程跟踪

多线程跟踪允许你同时处理多个视频流，对于多摄像头系统尤其有用。下面的示例使用 Python 的 [`threading`](https://docs.python.org/3/library/threading.html) 模块，让每个线程负责一路视频。

```python
# Python
import threading

import cv2

from ultralytics import YOLO

MODEL_NAMES = ["yolo11n.pt", "yolo11n-seg.pt"]
SOURCES = ["path/to/video.mp4", "0"]  # 本地视频，或 0 表示摄像头


def run_tracker_in_thread(model_name, filename):
    """
    在独立线程中运行 YOLO 跟踪器

    Args:
        model_name (str): YOLO11 模型名称或路径
        filename (str): 视频路径，或摄像头源标识
    """
    model = YOLO(model_name)
    results = model.track(filename, save=True, stream=True)
    for r in results:
        pass


tracker_threads = []
for video_file, model_name in zip(SOURCES, MODEL_NAMES):
    thread = threading.Thread(target=run_tracker_in_thread, args=(model_name, video_file), daemon=True)
    tracker_threads.append(thread)
    thread.start()

for thread in tracker_threads:
    thread.join()

cv2.destroyAllWindows()
```

这种模式可以很方便地扩展到更多视频流。你也可以查看 Ultralytics 关于目标跟踪的博客文章，了解更多实际应用。

## 贡献新的跟踪器

如果你熟悉多目标跟踪，并已经基于 Ultralytics YOLO 实现或适配了新的跟踪算法，欢迎向 [ultralytics/cfg/trackers](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers) 提交贡献。你的工作将帮助整个 Ultralytics 生态扩展可用的跟踪方案。

提交前建议阅读 [Contributing Guide](https://docs.ultralytics.com/help/contributing/)，了解如何提交 [Pull Request (PR)](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests)。

欢迎一起完善 Ultralytics YOLO 的跟踪能力，为计算机视觉和深度学习社区提供更强大的工具。
