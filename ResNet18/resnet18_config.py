# resnet18_config.py
"""
ResNet18 模型配置
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

# 从 flowers102_config 导入分类信息
from flowers102_config import CLASS_NAMES, NUM_CLASSES

# ========== 模型配置 ==========
MODEL_CONFIG = {
    'model_name': 'ResNet18',
    'pretrained': True,
    'num_classes': NUM_CLASSES,
    'weights': ResNet18_Weights.IMAGENET1K_V1,
}

# ========== 训练配置 ==========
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
}

# ========== 数据增强配置 ==========
TRANSFORM_CONFIG = {
    'train': {
        'resize': (256, 256),
        'crop_size': (224, 224),
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
        'horizontal_flip_prob': 0.5,
        'rotation_degrees': 30,
        'brightness_jitter': 0.2,
        'contrast_jitter': 0.2,
        'saturation_jitter': 0.2,
        'hue_jitter': 0.1,
        'color_jitter_prob': 0.8,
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
DATA_CONFIG = {
    'data_dir': '../flowers102_data',
    'train_dir': 'train',
    'val_dir': 'val',
    'test_dir': 'test',

    # 如果使用ImageFolder格式
    'use_imagefolder': True,

    # 如果使用自定义数据集
    'train_csv': 'train.csv',
    'val_csv': 'val.csv',
    'test_csv': 'test.csv',
    'image_column': 'image_path',
    'label_column': 'label',
}

# ========== 日志和保存配置 ==========
SAVE_CONFIG = {
    'save_dir': 'checkpoints/resnet18',
    'best_model_name': 'best_resnet18.pth',
    'last_model_name': 'last_resnet18.pth',
    'log_file': 'training_log.csv',
    'results_file': 'training_results.png',
    'save_interval': 5,  # 每隔多少epoch保存一次
}

# ========== 评估配置 ==========
EVAL_CONFIG = {
    'top_k': [1, 3, 5],
    'confusion_matrix': True,
    'classification_report': True,
    'roc_curve': False,  # 多分类ROC曲线较复杂
    'per_class_metrics': True,
}
VISUALIZATION_CONFIG = {
    'style': 'default',
    'figsize': (12, 8),
    'dpi': 100
}