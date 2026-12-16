import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes: int, pretrained: bool = True):
    """构建用于表面缺陷分类的 ResNet18。

    pretrained=True 时复用 ImageNet 学到的视觉特征（迁移学习）；
    将原有分类头替换为当前数据集类别数对应的新分类头。
    """
    # 使用 ImageNet 权重初始化卷积特征提取部分；推理时可关闭预训练下载。
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    # ResNet18 的 fc 是最终全连接分类层，in_features 是其输入特征维度。
    in_features = model.fc.in_features
    # Dropout 在训练时随机屏蔽部分特征以缓解过拟合；Linear 输出每类一个 logit。
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model
