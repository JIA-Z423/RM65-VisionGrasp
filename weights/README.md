# 模型权重

大模型权重需要在克隆后单独获取。默认位置与 `config.example.yaml` 一致。

| 路径 | 用途 |
| --- | --- |
| `weights/yolo/best_obj_zj.pt` | YOLO 零件检测，类别 ID 见运行配置 |
| `weights/sam_vit_b_01ec64.pth` | SAM ViT-B 掩码分割 |
| `weights/2024-01-11-20-02-45/model_best.pth` | FoundationPose scorer |
| `weights/2023-10-28-18-33-37/model_best.pth` | FoundationPose refiner |

FoundationPose 的 checkpoint 要与同目录的 `config.yml` 配套。替换模型时，在本地运行 YAML 中更新 `detection` 或 `pose` 的相应路径。更换 SAM 骨干时同时更新 `sam_model_type`，更换 YOLO 时核对 `targets.*.class_id`。
