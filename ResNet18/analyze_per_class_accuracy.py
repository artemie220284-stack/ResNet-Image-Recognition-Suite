import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# 从之前的代码中导入模型
from resnet18_model import create_resnet18_model
from resnet18_config_cub200 import MODEL_CONFIG, CLASS_NAMES, NUM_CLASSES

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False


def load_test_data(data_dir='../CUB_200_2011/splits_1_1_5/imagefolder_format', batch_size=32):
    """加载测试数据集"""
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 使用测试集的路径
    test_dir = f"{data_dir}/test"
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 测试时不打乱顺序
        num_workers=4,
        pin_memory=True
    )

    print(f"✅ 测试集加载成功！")
    print(f"测试集图片数量: {len(test_dataset)}")
    print(f"类别数量: {len(test_dataset.classes)}")

    return test_loader, test_dataset


def evaluate_model_per_class(model, test_loader, device, class_names, num_classes):
    """评估模型在每一类上的准确率"""
    model.eval()

    # 初始化统计变量
    class_correct = torch.zeros(num_classes)
    class_total = torch.zeros(num_classes)
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="评估每一类准确率", ncols=100):
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            # 保存预测结果和真实标签
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 统计每个类别的正确预测数
            for i in range(len(labels)):
                label = labels[i]
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1

    # 计算每个类别的准确率
    class_accuracy = {}
    for i in range(num_classes):
        if class_total[i] > 0:
            accuracy = 100 * class_correct[i] / class_total[i]
            class_accuracy[i] = {
                'accuracy': accuracy.item(),
                'correct': class_correct[i].item(),
                'total': class_total[i].item(),
                'class_name': class_names[i] if i < len(class_names) else f'Class_{i}'
            }
        else:
            class_accuracy[i] = {
                'accuracy': 0.0,
                'correct': 0,
                'total': 0,
                'class_name': class_names[i] if i < len(class_names) else f'Class_{i}'
            }

    # 计算总体准确率
    total_correct = class_correct.sum().item()
    total_samples = class_total.sum().item()
    overall_accuracy = 100 * total_correct / total_samples if total_samples > 0 else 0

    return class_accuracy, overall_accuracy, all_predictions, all_labels


def print_class_accuracy_report(class_accuracy, overall_accuracy, class_names):
    """打印类别准确率报告"""
    print("\n" + "=" * 80)
    print("📊 测试集每一类准确率报告")
    print("=" * 80)

    # 创建DataFrame以便排序
    accuracy_list = []
    for class_id, stats in class_accuracy.items():
        accuracy_list.append({
            '类别ID': class_id,
            '类别名称': stats['class_name'],
            '准确率(%)': stats['accuracy'],
            '正确数': stats['correct'],
            '总数': stats['total']
        })

    df = pd.DataFrame(accuracy_list)

    # 按准确率排序
    df_sorted = df.sort_values('准确率(%)', ascending=False)

    print(f"\n🏆 总体准确率: {overall_accuracy:.2f}%")
    print(f"📈 最高准确率: {df_sorted['准确率(%)'].iloc[0]:.2f}% (类别: {df_sorted['类别名称'].iloc[0]})")
    print(f"📉 最低准确率: {df_sorted['准确率(%)'].iloc[-1]:.2f}% (类别: {df_sorted['类别名称'].iloc[-1]})")
    print(f"📊 平均准确率: {df_sorted['准确率(%)'].mean():.2f}%")
    print(f"📊 中位数准确率: {df_sorted['准确率(%)'].median():.2f}%")

    return df_sorted


def plot_class_accuracy(class_accuracy, save_path=None):
    """绘制类别准确率分布图"""
    # 提取数据
    class_ids = list(class_accuracy.keys())
    accuracies = [class_accuracy[i]['accuracy'] for i in class_ids]
    class_names = [class_accuracy[i]['class_name'] for i in class_ids]

    # 创建图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # 1. 准确率分布直方图
    ax1.hist(accuracies, bins=20, edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(accuracies), color='red', linestyle='--', label=f'平均: {np.mean(accuracies):.2f}%')
    ax1.axvline(np.median(accuracies), color='green', linestyle='--', label=f'中位数: {np.median(accuracies):.2f}%')
    ax1.set_xlabel('准确率 (%)')
    ax1.set_ylabel('类别数量')
    ax1.set_title('类别准确率分布直方图')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 准确率排序条形图（只显示前20和后20个类别）
    sorted_indices = np.argsort(accuracies)

    # 获取最好和最差的20个类别
    worst_indices = sorted_indices[:20]
    best_indices = sorted_indices[-20:]

    worst_acc = [accuracies[i] for i in worst_indices]
    worst_names = [class_names[i] for i in worst_indices]

    best_acc = [accuracies[i] for i in best_indices]
    best_names = [class_names[i] for i in best_indices]

    # 最差20个类别
    y_pos = range(len(worst_acc))
    ax2.barh(y_pos, worst_acc, alpha=0.6, color='red')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(worst_names)
    ax2.set_xlabel('准确率 (%)')
    ax2.set_title('准确率最低的20个类别')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 类别准确率图表已保存为: {save_path}")

    plt.show()


def plot_confusion_matrix(all_labels, all_predictions, class_names, save_path=None):
    """绘制混淆矩阵（简化版，只显示前50个类别）"""
    if len(class_names) > 50:
        print(f"⚠️ 类别过多 ({len(class_names)})，只显示前50个类别的混淆矩阵")
        class_names = class_names[:50]
        # 过滤掉大于49的标签
        mask = np.array(all_labels) < 50
        all_labels = np.array(all_labels)[mask]
        all_predictions = np.array(all_predictions)[mask]

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)

    plt.figure(figsize=(12, 10))

    # 归一化混淆矩阵
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # 绘制热力图
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)

    plt.title('混淆矩阵 (归一化)')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 混淆矩阵已保存为: {save_path}")

    plt.show()


def save_accuracy_report(df, save_path):
    """保存准确率报告到CSV文件"""
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"✅ 详细准确率报告已保存为: {save_path}")


def main():
    """主函数"""
    print("=" * 80)
    print("🔍 测试模型每一类准确率")
    print("=" * 80)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")

    # 1. 加载测试数据
    print("\n📁 正在加载测试数据...")
    test_loader, test_dataset = load_test_data()

    # 获取类别名称（从数据集中）
    if hasattr(test_dataset, 'classes'):
        class_names = test_dataset.classes
    else:
        # 如果数据集中没有类别名称，使用配置中的名称
        class_names = CLASS_NAMES

    # 2. 创建模型
    print("\n🤖 正在创建模型...")
    model = create_resnet18_model(device)

    # 3. 加载最佳模型权重
    checkpoint_path = 'checkpoints/resnet18_cub200/best_model.pth'
    print(f"\n📂 正在加载最佳模型权重: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # 检查checkpoint中是否包含模型状态字典
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            # 如果checkpoint就是模型状态字典
            model.load_state_dict(checkpoint)

        print("✅ 模型权重加载成功！")

        # 如果有其他信息，也打印出来
        if 'epoch' in checkpoint:
            print(f"最佳模型训练轮数: {checkpoint['epoch']}")
        if 'val_accuracy' in checkpoint:
            print(f"最佳验证准确率: {checkpoint['val_accuracy']:.2f}%")

    except FileNotFoundError:
        print(f"❌ 找不到模型文件: {checkpoint_path}")
        return
    except Exception as e:
        print(f"❌ 加载模型时出错: {e}")
        return

    # 4. 评估每一类准确率
    print("\n📊 正在评估每一类准确率...")
    class_accuracy, overall_accuracy, all_predictions, all_labels = evaluate_model_per_class(
        model, test_loader, device, class_names, NUM_CLASSES
    )

    # 5. 打印报告
    df_sorted = print_class_accuracy_report(class_accuracy, overall_accuracy, class_names)

    # 6. 绘制图表
    print("\n📈 正在生成可视化图表...")

    # 类别准确率分布图
    plot_class_accuracy(class_accuracy, save_path='checkpoints/resnet18_cub200/class_accuracy.png')

    # 混淆矩阵（如果类别不多）
    if NUM_CLASSES <= 50:
        plot_confusion_matrix(all_labels, all_predictions, class_names,
                              save_path='checkpoints/resnet18_cub200/confusion_matrix.png')

    # 7. 保存详细报告
    save_accuracy_report(df_sorted, save_path='checkpoints/resnet18_cub200/class_accuracy_report.csv')

    # 8. 打印分类报告（精确率、召回率、F1分数）
    print("\n" + "=" * 80)
    print("📋 详细分类报告")
    print("=" * 80)

    # 使用sklearn的分类报告
    report = classification_report(all_labels, all_predictions,
                                   target_names=class_names[:NUM_CLASSES],
                                   digits=3)
    print(report)

    # 9. 打印最差和最好的5个类别
    print("\n" + "=" * 80)
    print("🏆 表现最好的5个类别")
    print("=" * 80)
    for i in range(5):
        row = df_sorted.iloc[i]
        print(f"{i + 1:2d}. {row['类别名称']:<30} 准确率: {row['准确率(%)']:.2f}% "
              f"({row['正确数']}/{row['总数']})")

    print("\n" + "=" * 80)
    print("⚠️  表现最差的5个类别")
    print("=" * 80)
    for i in range(1, 6):
        row = df_sorted.iloc[-i]
        print(f"{i:2d}. {row['类别名称']:<30} 准确率: {row['准确率(%)']:.2f}% "
              f"({row['正确数']}/{row['总数']})")

    print("\n" + "=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()