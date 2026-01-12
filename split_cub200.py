import os
import random
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split


def split_cub200_1_1_5(data_dir="CUB_200_2011", seed=42):
    """
    按 1:1:5 的比例划分 CUB-200 数据集

    参数:
        data_dir: 数据集根目录
        seed: 随机种子
    """

    print("=" * 60)
    print("CUB-200 数据集划分 (1:1:5 比例)")
    print("=" * 60)

    # 设置随机种子
    random.seed(seed)

    # 检查数据集是否存在
    if not os.path.exists(data_dir):
        print(f"错误: 数据集目录不存在: {data_dir}")
        return False

    # 图像目录
    images_dir = os.path.join(data_dir, "images")
    if not os.path.exists(images_dir):
        print(f"错误: 图像目录不存在: {images_dir}")
        return False

    # 创建输出目录
    output_dir = os.path.join(data_dir, "splits_1_1_5")
    os.makedirs(output_dir, exist_ok=True)

    # 收集所有图像信息
    all_images = []
    class_info = {}

    # 读取 classes.txt 获取类别名称
    classes_file = os.path.join(data_dir, "classes.txt")
    if os.path.exists(classes_file):
        with open(classes_file, 'r') as f:
            for line in f:
                parts = line.strip().split(' ')
                class_id = int(parts[0])
                class_name = ' '.join(parts[1:])
                class_info[class_id] = {
                    'id': class_id,
                    'name': class_name,
                    'clean_name': class_name.replace('_', ' ')
                }

    print("扫描图像文件...")

    # 遍历所有类别目录
    for class_dir in sorted(os.listdir(images_dir)):
        if not os.path.isdir(os.path.join(images_dir, class_dir)):
            continue

        # 解析类别ID和名称（例如: "001.Black_footed_Albatross"）
        try:
            class_id = int(class_dir.split('.')[0])
            class_name = '.'.join(class_dir.split('.')[1:])
        except:
            print(f"跳过无法解析的目录: {class_dir}")
            continue

        # 获取该类别的所有图像
        class_path = os.path.join(images_dir, class_dir)
        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        if not images:
            print(f"警告: 类别 {class_dir} 没有图像")
            continue

        # 为每个图像创建记录
        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            all_images.append({
                'image_id': len(all_images) + 1,
                'image_path': img_path,
                'class_id': class_id,
                'class_name': class_name,
                'full_path': os.path.join(images_dir, img_path)
            })

        print(f"类别 {class_dir}: {len(images)} 张图像")

    print(f"\n总计: {len(all_images)} 张图像")
    print(f"类别数: {len(set(img['class_id'] for img in all_images))}")

    # 转换为DataFrame
    df = pd.DataFrame(all_images)

    # 按类别分组
    grouped = df.groupby('class_id')

    # 创建划分
    train_data = []
    val_data = []
    test_data = []

    print("\n开始划分数据集 (1:1:5)...")

    for class_id, group in grouped:
        images_list = group.to_dict('records')
        n_images = len(images_list)

        if n_images < 7:
            print(f"警告: 类别 {class_id} 只有 {n_images} 张图像，少于7张，无法按1:1:5划分")
            # 对于少于7张的类别，全部放入训练集
            train_data.extend(images_list)
            continue

        # 随机打乱
        random.shuffle(images_list)

        # 计算划分数量
        # 总份数 = 1 + 1 + 5 = 7
        n_test = int(n_images * 5 / 7)
        n_val = int(n_images * 1 / 7)
        n_train = n_images - n_test - n_val

        # 确保至少有1张训练和验证图像
        if n_train == 0:
            n_train = 1
            n_test = n_images - n_val - n_train

        # 划分
        train_split = images_list[:n_train]
        val_split = images_list[n_train:n_train + n_val]
        test_split = images_list[n_train + n_val:]

        train_data.extend(train_split)
        val_data.extend(val_split)
        test_data.extend(test_split)

        if class_id <= 5:  # 显示前5个类别的划分详情
            print(f"类别 {class_id}: 总计={n_images}, 训练={n_train}, 验证={n_val}, 测试={n_test}")

    # 转换为DataFrame
    train_df = pd.DataFrame(train_data)
    val_df = pd.DataFrame(val_data)
    test_df = pd.DataFrame(test_data)

    print("\n划分结果:")
    print(f"训练集: {len(train_df)} 张图像 ({len(train_df) / len(df) * 100:.1f}%)")
    print(f"验证集: {len(val_df)} 张图像 ({len(val_df) / len(df) * 100:.1f}%)")
    print(f"测试集: {len(test_df)} 张图像 ({len(test_df) / len(df) * 100:.1f}%)")

    # 保存划分文件
    print("\n保存划分文件...")

    # CSV格式
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    # 文本格式（兼容原始格式）
    save_text_split(train_df, os.path.join(output_dir, "train.txt"))
    save_text_split(val_df, os.path.join(output_dir, "val.txt"))
    save_text_split(test_df, os.path.join(output_dir, "test.txt"))

    # 创建映射文件
    create_mapping_files(output_dir, class_info)

    # 创建统计报告
    create_statistics_report(output_dir, train_df, val_df, test_df, class_info)

    # 可选：创建ImageFolder格式
    create_imagefolder_format(data_dir, output_dir, train_df, val_df, test_df)

    print(f"\n划分完成！文件保存在: {output_dir}")
    return True


def save_text_split(df, filename):
    """保存为文本格式"""
    with open(filename, 'w') as f:
        for _, row in df.iterrows():
            f.write(f"{row['image_path']} {row['class_id']}\n")
    print(f"  已保存: {filename}")


def create_mapping_files(output_dir, class_info):
    """创建类别映射文件"""

    # 类别ID到名称的映射
    with open(os.path.join(output_dir, "class_names.txt"), 'w') as f:
        for class_id in sorted(class_info.keys()):
            info = class_info[class_id]
            f.write(f"{class_id} {info['name']}\n")

    # 类别统计
    with open(os.path.join(output_dir, "class_summary.txt"), 'w') as f:
        f.write("CUB-200 数据集类别汇总\n")
        f.write("=" * 50 + "\n")
        for class_id in sorted(class_info.keys()):
            info = class_info[class_id]
            f.write(f"{class_id:3d}. {info['clean_name']}\n")

    print("  已创建类别映射文件")


def create_statistics_report(output_dir, train_df, val_df, test_df, class_info):
    """创建统计报告"""

    report_file = os.path.join(output_dir, "split_statistics.txt")

    with open(report_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("CUB-200 数据集划分统计报告 (1:1:5)\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"训练集图像数量: {len(train_df)}\n")
        f.write(f"验证集图像数量: {len(val_df)}\n")
        f.write(f"测试集图像数量: {len(test_df)}\n")
        f.write(f"总计图像数量: {len(train_df) + len(val_df) + len(test_df)}\n\n")

        f.write(f"训练集比例: {len(train_df) / (len(train_df) + len(val_df) + len(test_df)) * 100:.1f}%\n")
        f.write(f"验证集比例: {len(val_df) / (len(train_df) + len(val_df) + len(test_df)) * 100:.1f}%\n")
        f.write(f"测试集比例: {len(test_df) / (len(train_df) + len(val_df) + len(test_df)) * 100:.1f}%\n\n")

        # 各类别分布
        f.write("各类别图像分布:\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'类别ID':<8} {'类别名称':<30} {'训练':<6} {'验证':<6} {'测试':<6} {'总计':<6}\n")
        f.write("-" * 60 + "\n")

        all_classes = set(train_df['class_id']) | set(val_df['class_id']) | set(test_df['class_id'])

        for class_id in sorted(all_classes):
            train_count = len(train_df[train_df['class_id'] == class_id])
            val_count = len(val_df[val_df['class_id'] == class_id])
            test_count = len(test_df[test_df['class_id'] == class_id])
            total = train_count + val_count + test_count

            class_name = class_info.get(class_id, {}).get('clean_name', f'Class_{class_id}')
            if len(class_name) > 28:
                class_name = class_name[:25] + "..."

            f.write(f"{class_id:<8} {class_name:<30} {train_count:<6} {val_count:<6} {test_count:<6} {total:<6}\n")

    print(f"  统计报告已保存: {report_file}")


def create_imagefolder_format(data_dir, output_dir, train_df, val_df, test_df):
    """创建ImageFolder格式的目录结构"""

    imagefolder_dir = os.path.join(output_dir, "imagefolder_format")

    print(f"\n创建 ImageFolder 格式目录结构...")
    print(f"目标目录: {imagefolder_dir}")

    # 询问是否继续
    response = input("这需要复制图像文件，可能占用额外空间。继续吗? (y/n): ")
    if response.lower() != 'y':
        print("跳过创建 ImageFolder 格式")
        return

    # 创建目录
    splits = {
        'train': train_df,
        'val': val_df,
        'test': test_df
    }

    total_files = len(train_df) + len(val_df) + len(test_df)
    print(f"需要复制 {total_files} 个文件...")

    for split_name, split_df in splits.items():
        split_target_dir = os.path.join(imagefolder_dir, split_name)
        print(f"\n处理 {split_name} 集...")

        processed = 0
        for _, row in split_df.iterrows():
            src_path = os.path.join(data_dir, "images", row['image_path'])

            # 目标目录（按类别组织）
            class_dir = os.path.join(split_target_dir, f"{row['class_id']:03d}")
            os.makedirs(class_dir, exist_ok=True)

            # 目标文件路径
            filename = os.path.basename(row['image_path'])
            dst_path = os.path.join(class_dir, filename)

            # 复制文件
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
                processed += 1

            # 显示进度
            if processed % 100 == 0:
                print(f"  已复制 {processed}/{len(split_df)} 个文件")

        print(f"  {split_name} 集完成: {processed}/{len(split_df)} 个文件")

    # 创建类别名称文件
    classes_file = os.path.join(imagefolder_dir, "classes.txt")
    with open(classes_file, 'w') as f:
        for class_id in sorted(set(train_df['class_id'])):
            f.write(f"{class_id:03d}\n")

    print(f"\nImageFolder 格式已创建到: {imagefolder_dir}")


def verify_splits(output_dir):
    """验证划分结果"""

    print("\n" + "=" * 60)
    print("验证划分结果...")
    print("=" * 60)

    # 检查文件
    for split_name in ['train', 'val', 'test']:
        csv_file = os.path.join(output_dir, f"{split_name}.csv")
        txt_file = os.path.join(output_dir, f"{split_name}.txt")

        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            print(f"{split_name}.csv: {len(df)} 行")

        if os.path.exists(txt_file):
            with open(txt_file, 'r') as f:
                lines = f.readlines()
            print(f"{split_name}.txt: {len(lines)} 行")

    # 检查是否有重复
    train_df = pd.read_csv(os.path.join(output_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(output_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(output_dir, "test.csv"))

    train_images = set(train_df['image_path'])
    val_images = set(val_df['image_path'])
    test_images = set(test_df['image_path'])

    # 检查交集
    train_val_intersect = train_images & val_images
    train_test_intersect = train_images & test_images
    val_test_intersect = val_images & test_images

    if train_val_intersect:
        print(f"警告: 训练集和验证集有 {len(train_val_intersect)} 个重复图像")
    if train_test_intersect:
        print(f"警告: 训练集和测试集有 {len(train_test_intersect)} 个重复图像")
    if val_test_intersect:
        print(f"警告: 验证集和测试集有 {len(val_test_intersect)} 个重复图像")

    if not (train_val_intersect or train_test_intersect or val_test_intersect):
        print("✓ 所有划分都没有重复图像")


if __name__ == "__main__":
    # 设置数据集路径
    data_dir = "CUB_200_2011"

    # 执行划分
    success = split_cub200_1_1_5(data_dir, seed=42)

    if success:
        # 验证划分
        output_dir = os.path.join(data_dir, "splits_1_1_5")
        verify_splits(output_dir)

        print("\n" + "=" * 60)
        print("数据集划分完成!")
        print("=" * 60)
        print("\n使用方式:")
        print(f"1. CSV格式: {output_dir}/train.csv, val.csv, test.csv")
        print(f"2. 文本格式: {output_dir}/train.txt, val.txt, test.txt")
        print(f"3. ImageFolder格式: {output_dir}/imagefolder_format/")
        print(f"4. 统计报告: {output_dir}/split_statistics.txt")
    else:
        print("数据集划分失败!")