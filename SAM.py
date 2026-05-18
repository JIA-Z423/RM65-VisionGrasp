import torch
from segment_anything import sam_model_registry
from segment_anything import SamPredictor
import cv2
import numpy as np
import os


def create_sam_model(weight_path, use_gpu=True):
    """
    创建SAM模型

    参数:
        weight_path: 权重文件路径
        use_gpu: 是否使用GPU (默认为True)

    返回:
        SAM模型实例
    """
    # 确定设备
    if use_gpu and torch.cuda.is_available():
        device = "cuda:0"  # 使用你的RTX 3090
        device_name = "NVIDIA GeForce RTX 3090 (GPU 0)"
    else:
        device = "cpu"
        device_name = "CPU"

    # 模型类型 (根据你的权重文件)
    model_type = "vit_b"
    print(f"正在加载SAM模型...")
    print(f"权重路径: {weight_path}")
    print(f"模型类型: {model_type}")
    print(f"使用设备: {device_name}")
    # 加载模型
    sam = sam_model_registry[model_type](checkpoint=weight_path)
    sam.to(device=device)
    sam.eval()
    print("SAM模型加载成功!")
    return sam


def quick_segment_masks(image_rgb, bbox_data, predictor, output_dir):
    """
    读取被处理成numpy数组的图像，
    包围框（字典，类别+xmin,ymin,xmax,ymax）
    创建好的SAM模型预测器predictor
    mask图输出路径"
     """
    # 初始化mask字典
    mask_dict = {}
    # 这里指定SAM要检测的图像
    predictor.set_image(image_rgb)
    # 分割每个物体
    for class_name, bbox in bbox_data.items():
        masks, scores, _ = predictor.predict(
            box=np.array(bbox)[None, :],
            multimask_output=False,
        )
        # 获取mask
        mask = masks[0]
        mask_dict[class_name] = mask
        #保存mask到指定路径
        mask_path = os.path.join(output_dir, f"{class_name}_mask.png")
        cv2.imwrite(mask_path, (masks[0] * 255).astype(np.uint8))
        print(f"{class_name}: 置信度 {scores[0]:.3f}, 保存至 {mask_path}")
    # 返回mask字典，名称和对应的mask图像
    return mask_dict

def mask_num(mask_dict):
    "输入mask的字典，查看每个mask的包含物体的像素及其所占百分比"
    for class_name, mask in mask_list.items():
        true_pixels = np.sum(mask)  # 计算True的数量
        total_pixels = mask.size  # 总像素数
        print(f"{class_name}: True像素 {true_pixels}/{total_pixels} ({true_pixels / total_pixels * 100:.2f}%)")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.realpath(__file__))
    weight_path = os.path.join(base_dir, 'weights', 'sam_vit_b_01ec64.pth')
    output_dir = os.path.join(base_dir, 'SAM-mask')  # 创建mask输出
    bbox_data = {'fan': [72, 107, 309, 333], 'hpc_spool': [840, 102, 966, 214], 'hpc_stage_5': [142, 429, 224, 514]}#包围盒数据
    image_path = os.path.join(base_dir, '0.jpg')# 图像数据
    os.makedirs(output_dir, exist_ok=True)
    # 方式: 使用GPU (默认)创建模型
    sam_model = create_sam_model(weight_path, use_gpu=True)
    #  强制使用CPU
    # sam_model = create_sam_model(weight_path, use_gpu=False)

    if sam_model is not None:
        print(f"模型已准备好，设备: {next(sam_model.parameters()).device}")
        # 创建预测器
        predictor = SamPredictor(sam_model)
        # 设置图像
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # 这里读取图片后，转化为了numpy的数组类型，数组形状为（高度, 宽度, 通道)，如(720, 1280, 3)
        # 以下代码可以详细查看
        # print(f"数据类型: {type(image_rgb)}")
        # print(f"数组形状: {image_rgb.shape}")  # 格式: (高度, 宽度, 通道数)
        # print(f"数据类型: {image_rgb.dtype}")
        # print(f"数组范围: {image_rgb.min()} ~ {image_rgb.max()}")
        # 输入前面处理后的图像数据，快速分隔
        mask_list=quick_segment_masks(image_rgb, bbox_data, predictor, output_dir)
        # print(mask_list)



