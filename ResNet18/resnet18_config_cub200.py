import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

# 从 cub200_config 导入分类信息
from cub200_config import CLASS_NAMES, NUM_CLASSES

# ========== 模型配置 ==========
MODEL_CONFIG = {
    'model_name': 'ResNet18',
    'pretrained': True,
    'num_classes': NUM_CLASSES,  # 从 102 改为 200
    'weights': ResNet18_Weights.IMAGENET1K_V1,
}

# ========== 训练配置 ==========
FOCAL_LOSS_CONFIG = {
    'use_focal_loss': True,           # 是否使用Focal Loss
    'gamma': 2.0,                    # Focal Loss的gamma参数（推荐2.0）
    'alpha_type': 'balanced',        # 类别权重类型：'balanced'（平衡权重）、'inverse'（逆频率）、None（不使用）
    'use_weighted_sampler': False,   # 是否使用加权采样器
    'class_balance_beta': 0.999,     # 类别平衡参数
    'track_class_acc': True,         # 是否跟踪每个类别的准确率
}
TRAIN_CONFIG = {
    'batch_size': 32,
    'num_workers': 4,
    'pin_memory': True,
    'shuffle': True,

    # 优化器配置
    'optimizer': 'Adam',
    'lr': 0.001,
    'weight_decay': 1e-4,
    'betas': (0.9, 0.999),
    'amsgrad': False,

    # 学习率调度器
    'scheduler': 'StepLR',
    'step_size': 10,
    'gamma': 0.5,

    # 训练参数
    'num_epochs': 50,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',

    # 早停配置
    'patience': 10,
    'min_delta': 0.001,

    # 梯度裁剪
    'grad_clip': 1.0,

    # 混合精度训练
    'use_amp': True,
    #facalloss
    'use_focal_loss': FOCAL_LOSS_CONFIG['use_focal_loss'],
    'gamma': FOCAL_LOSS_CONFIG['gamma'],
    'alpha_type': FOCAL_LOSS_CONFIG['alpha_type'],
    'use_weighted_sampler': FOCAL_LOSS_CONFIG['use_weighted_sampler'],
    'track_class_acc': FOCAL_LOSS_CONFIG['track_class_acc'],
}

# ========== 数据增强配置 ==========
TRANSFORM_CONFIG = {
    'train': {
        'resize': (256, 256),
        'crop_size': (224, 224),
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
        'horizontal_flip_prob': 0.5,
        'rotation_degrees': 15,  # 鸟类识别旋转角度不宜过大
        'brightness_jitter': 0.2,
        'contrast_jitter': 0.2,
        'saturation_jitter': 0.2,
        'hue_jitter': 0.1,
        'color_jitter_prob': 0.8,
        'random_erasing_prob': 0.3,  # 添加随机擦除以提升鲁棒性
    },
    'val': {
        'resize': (256, 256),
        'crop_size': (224, 224),
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    },
    'test': {
        'resize': (256, 256),
        'crop_size': (224, 224),
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    }
}

# ========== 数据路径配置 ==========
# 修改为 CUB-200 数据集路径
DATA_CONFIG = {
    'data_dir': '../CUB_200_2011/splits_1_1_5/imagefolder_format',  # 相对路径，相对于脚本运行位置
    'image_dir': '../images',  # 图像子目录

    # CUB-200 使用文本文件进行划分
    'train_test_split_file': 'train_test_split.txt',
    'classes_file': 'classes.txt',
    'images_file': 'images.txt',
    'bbox_file': 'bounding_boxes.txt',


    # 如果转换为 ImageFolder 格式后的目录
    'train_dir': 'train',
    'val_dir': 'val',
    'test_dir': 'test',
}

# ========== 日志和保存配置 ==========
SAVE_CONFIG = {
    'save_dir': 'checkpoints/resnet18_cub200',
    'best_model_name': 'best_resnet18_cub200.pth',
    'last_model_name': 'last_resnet18_cub200.pth',
    'log_file': 'training_log_cub200.csv',
    'results_file': 'training_results_cub200.png',
    'save_interval': 5,
}

# ========== 评估配置 ==========
EVAL_CONFIG = {
    'top_k': [1, 3, 5],
    'confusion_matrix': True,
    'classification_report': True,
    'roc_curve': False,
    'per_class_metrics': True,
}

VISUALIZATION_CONFIG = {
    'style': 'default',
    'figsize': (12, 8),
    'dpi': 100
}

