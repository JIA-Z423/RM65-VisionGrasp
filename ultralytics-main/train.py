from ultralytics.models import YOLO
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

if __name__ == '__main__':
    model = YOLO(model='ultralytics/cfg/models/11/yolo11.yaml')# 加载框架
    # 加载预训练模型，如果没有则注释以下这行
    # model.load('/home/wj/FoundationPose/ultralytics-main/runs/train/yolo2025-12-18-1/weights/best.pt')
    model.train(data='/home/wj/FoundationPose/ultralytics-main/datasets/yolo-2025-12-18-plus-virtual/data.yaml',
                epochs=400, batch=9, device='0', imgsz=1280, workers=2, cache=False,
                amp=True, mosaic=False, project='runs/train', name='yolo2025-12-18-3')