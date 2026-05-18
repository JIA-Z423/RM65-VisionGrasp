# Model Weights

Large model weights are intentionally not tracked by Git. Keep the following
files in this directory when running the full vision pipeline:

- `weights/yolo/best_obj_zj.pt`
- `weights/sam_vit_b_01ec64.pth`
- `weights/2023-10-28-18-33-37/model_best.pth`
- `weights/2024-01-11-20-02-45/model_best.pth`

The lightweight `config.yml` files are tracked so the expected checkpoint
folders remain visible after cloning.
