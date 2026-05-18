<a href="https://www.ultralytics.com/" target="_blank"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# Ultralytics 模型配置

欢迎来到 [Ultralytics](https://www.ultralytics.com/) 的模型配置目录。这里收录了大量预先配置好的模型文件（`*.yaml`），它们是创建自定义 [Ultralytics YOLO](https://docs.ultralytics.com/models/yolo11/) 模型的蓝图，由 Ultralytics 团队精心设计和调优。

这些配置旨在为多种 [计算机视觉](https://www.ultralytics.com/glossary/computer-vision-cv) 任务提供高性能，包括：

- [目标检测](https://docs.ultralytics.com/tasks/detect/)
- [图像分割](https://docs.ultralytics.com/tasks/segment/)
- 姿态估计
- [目标跟踪](https://docs.ultralytics.com/modes/track/)

它们同时兼顾了不同场景和硬件平台，从常规 [CPU](https://en.wikipedia.org/wiki/Central_processing_unit) 到高性能 [GPU](https://www.ultralytics.com/glossary/gpu-graphics-processing-unit) 都能较高效地运行。无论你是经验丰富的机器学习从业者，还是刚接触 YOLO 生态的新用户，这个目录都可以作为自定义模型开发的良好起点。

开始时，你可以先浏览本目录中的模型配置，选择最适合自己项目的一个。然后使用对应的 `*.yaml` 文件（可参考 [YAML 格式说明](https://www.ultralytics.com/glossary/yaml)）来完成 [训练](https://docs.ultralytics.com/modes/train/) 与部署。更多细节请查看 Ultralytics [官方文档](https://docs.ultralytics.com/)。如需帮助，也可以通过 [GitHub Issues](https://github.com/ultralytics/ultralytics/issues) 联系社区。

## 用法

模型配置文件 `*.yaml` 可以直接在 [命令行接口（CLI）](https://docs.ultralytics.com/usage/cli/) 中通过 `yolo` 命令使用：

```bash
# 使用 coco8 数据集训练一个 YOLO11n 检测模型，共 100 个 epoch
yolo task=detect mode=train model=yolo11n.yaml data=coco8.yaml epochs=100 imgsz=640
```

这些配置文件也可以直接在 [Python](https://www.python.org/) 中使用，并接受与 CLI 一致的 [配置参数](https://docs.ultralytics.com/usage/cfg/)：

```python
from ultralytics import YOLO

# 从 YAML 配置文件初始化一个 YOLO11n 模型
# 这一步只会构建模型结构，不会加载预训练权重
model = YOLO("yolo11n.yaml")

# 如果想直接加载带预训练权重的模型，可以改用：
# model = YOLO("yolo11n.pt")

# 查看模型信息（结构、层、参数量等）
model.info()

# 在 COCO8 数据集上训练 100 个 epoch
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# 对图片执行推理
results = model("path/to/image.jpg")
```

## 预训练模型架构

Ultralytics 支持多种先进模型架构。你可以访问 [Ultralytics Models](https://docs.ultralytics.com/models/) 页面查看每种模型的详细说明和示例，包括：

- [YOLO12](https://docs.ultralytics.com/models/yolo12/)
- [YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [YOLOv10](https://docs.ultralytics.com/models/yolov10/)
- [YOLOv9](https://docs.ultralytics.com/models/yolov9/)
- [YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [YOLOv5](https://docs.ultralytics.com/models/yolov5/)
- [更多模型](https://docs.ultralytics.com/models/)

你可以通过加载它们的配置文件（`.yaml`）或对应的预训练权重（`.pt`）来快速使用这些模型。

## 贡献新的模型

如果你开发了新的 YOLO 变体、尝试了新的结构，或通过特定调参方式取得了更好的效果，欢迎把这些成果贡献到 Models 部分。新的配置文件、结构优化和性能改进都很有价值，也能帮助整个 Ultralytics 生态变得更丰富。

如果你想参与贡献，请先阅读 [Contributing Guide](https://docs.ultralytics.com/help/contributing/)，按照说明提交 [Pull Request (PR)](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests)。

欢迎一起扩展 Ultralytics YOLO 的模型能力和多样性。
