import os
import shutil
import random
from pathlib import Path
import xml.etree.ElementTree as ET


def convert_xml_to_yolo(xml_file, class_mapping):
    """
    将XML标注转换为YOLO格式

    Args:
        xml_file: XML文件路径
        class_mapping: 类别名称到ID的映射字典

    Returns:
        list: YOLO格式的标注行列表
    """
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # 获取图像尺寸
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)

        yolo_lines = []

        for obj in root.findall('object'):
            # 获取类别名称
            name = obj.find('name').text
            if name not in class_mapping:
                continue

            class_id = class_mapping[name]

            # 获取边界框坐标
            bndbox = obj.find('bndbox')
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)

            # 转换为YOLO格式（归一化的中心坐标和宽高）
            x_center = (xmin + xmax) / 2 / width
            y_center = (ymin + ymax) / 2 / height
            w = (xmax - xmin) / width
            h = (ymax - ymin) / height

            # 确保坐标在[0,1]范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w = max(0, min(1, w))
            h = max(0, min(1, h))

            yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"
            yolo_lines.append(yolo_line)

        return yolo_lines

    except Exception as e:
        print(f"转换XML文件 {xml_file} 时出错: {e}")
        return []


def process_dataset(jpeg_dir, xml_dir, output_base_dir, train_ratio=0.9):
    """
    读取JPEG图像和XML标注文件，按比例划分训练集和测试集

    Args:
        jpeg_dir: JPEG图像文件夹路径
        xml_dir: XML标注文件夹路径
        output_base_dir: 输出基础目录
        train_ratio: 训练集比例
    """

    # 创建输出目录
    images_train_dir = Path(output_base_dir) / "images" / "train"
    images_test_dir = Path(output_base_dir) / "images" / "test"
    labels_train_dir = Path(output_base_dir) / "labels" / "train"
    labels_test_dir = Path(output_base_dir) / "labels" / "test"

    for dir_path in [images_train_dir, images_test_dir, labels_train_dir, labels_test_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    # 获取所有JPEG文件
    jpeg_path = Path(jpeg_dir)
    jpeg_files = list(jpeg_path.glob("*.jpg")) + list(jpeg_path.glob("*.jpeg")) + \
                 list(jpeg_path.glob("*.JPG")) + list(jpeg_path.glob("*.JPEG")) + \
                 list(jpeg_path.glob("*.png")) + list(jpeg_path.glob("*.PNG"))

    print(f"找到 {len(jpeg_files)} 个图像文件")

    # 构建文件名映射（不含扩展名）
    file_pairs = []
    categories = set()

    for jpeg_file in jpeg_files:
        # 获取文件名（不含扩展名）
        stem = jpeg_file.stem
        xml_file = Path(xml_dir) / f"{stem}.xml"

        if xml_file.exists():
            file_pairs.append((jpeg_file, xml_file))

            # 读取XML文件获取类别信息
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()

                for obj in root.findall('object'):
                    name = obj.find('name').text
                    categories.add(name)
            except Exception as e:
                print(f"解析XML文件 {xml_file} 时出错: {e}")
        else:
            print(f"警告: 找不到对应的XML文件 {xml_file}")

    print(f"\n成功匹配 {len(file_pairs)} 对图像和标注文件")

    # 统计类别信息
    print(f"\n=== 类别统计 ===")
    print(f"共有 {len(categories)} 个类别:")
    category_list = sorted(list(categories))
    for i, category in enumerate(category_list):
        print(f"  {i}: {category}")

    # 创建类别映射字典
    class_mapping = {name: idx for idx, name in enumerate(category_list)}
    print(f"\n类别映射: {class_mapping}")

    # 随机打乱并划分数据集
    random.shuffle(file_pairs)
    split_idx = int(len(file_pairs) * train_ratio)
    train_files = file_pairs[:split_idx]
    test_files = file_pairs[split_idx:]

    print(f"\n=== 数据集划分 ===")
    print(f"训练集: {len(train_files)} 个样本")
    print(f"测试集: {len(test_files)} 个样本")
    print(f"划分比例: {train_ratio}:{1 - train_ratio}")

    # 处理训练集
    print("\n正在处理训练集...")
    train_count = 0
    for jpeg_file, xml_file in train_files:
        try:
            # 转换XML为YOLO格式
            yolo_labels = convert_xml_to_yolo(xml_file, class_mapping)

            if yolo_labels:
                # 复制图像文件
                dest_image = images_train_dir / jpeg_file.name
                shutil.copy2(jpeg_file, dest_image)

                # 保存YOLO格式标签
                label_file = labels_train_dir / f"{jpeg_file.stem}.txt"
                with open(label_file, 'w') as f:
                    f.write('\n'.join(yolo_labels))

                train_count += 1

        except Exception as e:
            print(f"处理训练文件 {jpeg_file} 时出错: {e}")

    # 处理测试集
    print("正在处理测试集...")
    test_count = 0
    for jpeg_file, xml_file in test_files:
        try:
            # 转换XML为YOLO格式
            yolo_labels = convert_xml_to_yolo(xml_file, class_mapping)

            if yolo_labels:
                # 复制图像文件
                dest_image = images_test_dir / jpeg_file.name
                shutil.copy2(jpeg_file, dest_image)

                # 保存YOLO格式标签
                label_file = labels_test_dir / f"{jpeg_file.stem}.txt"
                with open(label_file, 'w') as f:
                    f.write('\n'.join(yolo_labels))

                test_count += 1

        except Exception as e:
            print(f"处理测试文件 {jpeg_file} 时出错: {e}")

    # 保存类别映射文件
    classes_file = Path(output_base_dir) / "classes.txt"
    with open(classes_file, 'w') as f:
        for category in category_list:
            f.write(f"{category}\n")

    print(f"\n=== 处理完成 ===")
    print(f"训练集: {train_count} 个样本")
    print(f"测试集: {test_count} 个样本")
    print(f"图像保存路径:")
    print(f"  - 训练图像: {images_train_dir}")
    print(f"  - 测试图像: {images_test_dir}")
    print(f"标签保存路径:")
    print(f"  - 训练标签: {labels_train_dir}")
    print(f"  - 测试标签: {labels_test_dir}")
    print(f"类别文件: {classes_file}")


if __name__ == "__main__":
    # 设置路径
    jpeg_dir = "/home/wj/FoundationPose/ultralytics-main/datasets/2000real/JEPG"
    xml_dir = "/home/wj/FoundationPose/ultralytics-main/datasets/2000real/Annotations_manual"
    output_base_dir = "/home/wj/FoundationPose/ultralytics-main/datasets/2000real"

    # 检查输入目录是否存在
    if not os.path.exists(jpeg_dir):
        print(f"错误: JPEG目录不存在: {jpeg_dir}")
        exit(1)

    if not os.path.exists(xml_dir):
        print(f"错误: XML标注目录不存在: {xml_dir}")
        exit(1)

    # 处理数据集
    process_dataset(jpeg_dir, xml_dir, output_base_dir, train_ratio=0.9)