# Model Weights

Large model weights are intentionally not tracked by Git. After cloning the
repository, place the required checkpoints in the paths below.

| File | Used by |
| --- | --- |
| `weights/yolo/best_obj_zj.pt` | YOLO part detector |
| `weights/sam_vit_b_01ec64.pth` | Segment Anything ViT-B mask predictor |
| `weights/2023-10-28-18-33-37/model_best.pth` | FoundationPose scorer |
| `weights/2024-01-11-20-02-45/model_best.pth` | FoundationPose refiner |

The lightweight `config.yml` files are tracked so the expected checkpoint
folders remain visible after cloning.

If you retrain any model, either replace the corresponding file in the same
path or pass the new path explicitly in the runtime command, for example
`--yolo_weights /path/to/best.pt` or `--sam_weights /path/to/sam.pth`.

Some older helper scripts use `weights/yolo/best.pt` as their default YOLO
path. Either place a copy/symlink there or pass `--yolo_weights` explicitly.
