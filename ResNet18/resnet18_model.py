# resnet18_model.py
"""
ResNet18 模型定义
"""

import torch
import torch.nn as nn
import torchvision.models as models
from resnet18_config_cub200 import MODEL_CONFIG, CLASS_NAMES, NUM_CLASSES


class ResNet18Classifier(nn.Module):
    """ResNet18 分类器"""

    def __init__(self, pretrained=True, num_classes=NUM_CLASSES):
        super(ResNet18Classifier, self).__init__()

        # 加载预训练的ResNet18
        if pretrained:
            weights = MODEL_CONFIG['weights']
            self.resnet = models.resnet18(weights=weights)
        else:
            self.resnet = models.resnet18(weights=None)

        # 获取特征维度
        num_features = self.resnet.fc.in_features

        # 替换最后的全连接层
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        # 冻结早期层（可选）
        self._freeze_layers()

    def _freeze_layers(self):
        """冻结早期卷积层"""
        # 冻结前4个block（根据需求调整）
        for name, param in self.resnet.named_parameters():
            if 'layer1' in name or 'layer2' in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def unfreeze_all(self):
        """解冻所有层"""
        for param in self.resnet.parameters():
            param.requires_grad = True

    def forward(self, x):
        """前向传播"""
        return self.resnet(x)

    def get_features(self, x):
        """获取特征向量"""
        # 移除最后的分类层
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)

        return x


def create_resnet18_model(device=None):
    """创建ResNet18模型实例"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ResNet18Classifier(
        pretrained=MODEL_CONFIG['pretrained'],
        num_classes=MODEL_CONFIG['num_classes']
    )

    model = model.to(device)
    return model


def count_parameters(model):
    """计算模型参数数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': total_params - trainable_params
    }


if __name__ == '__main__':
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_resnet18_model(device)

    # 打印模型结构
    print("模型结构:")
    print(model)

    # 打印参数数量
    params = count_parameters(model)
    print(f"\n参数统计:")
    print(f"总参数: {params['total_params']:,}")
    print(f"可训练参数: {params['trainable_params']:,}")
    print(f"不可训练参数: {params['non_trainable_params']:,}")

    # 测试前向传播
    test_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(test_input)
    print(f"\n输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"类别数量: {output.shape[1]}")