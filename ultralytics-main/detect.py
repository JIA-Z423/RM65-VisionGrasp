
import os
import cv2
from ultralytics import YOLO




# 使用示例
if __name__ == "__main__":
    image_path = "/home/wj/FoundationPose/ultralytics-main/datasets/yolo3/images/test/44.jpg"  # 替换为实际路径
    # 模型路径
    model_path = "/home/wj/FoundationPose/ultralytics-main/runs/train/yolo/weights/best.pt"
    output_path = "/home/wj/FoundationPose/ultralytics-main/detect/detection_result.jpg"

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 加载模型
    model = YOLO(model_path)

    # 进行预测
    results = model.predict(
        source=image_path,# 这里不仅可以是路径，也可以改成相机拍摄获取到图像的numpy数组
        conf=0.65,# 置信度
        iou=0.05 # 非极大抑制
    )

    # 保存结果
    for r in results:
        im_array = r.plot()
        cv2.imwrite(output_path, im_array)
        print(f"检测结果已保存到: {output_path}")