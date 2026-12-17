import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

"""
没有手动写 `Conv2d(in_channels=..., out_channels=...)`，因为这个项目**直接调用了 torchvision 提供的 ResNet18**。网络的卷积层和通道配置由 `resnet18()` 创建；本项目只替换了最后的分类层，见 `model.py:11-19`。

以输入图片大小为 $224\times224$ 为例，ResNet18 的通道大致这样变化：

| 网络部分 | 输入通道 → 输出通道 | 说明 |
|---|---:|---|
| 第一层卷积 `conv1` | 3 → 64 | 提取基础图像特征 |
| `layer1` | 64 → 64 | 两个残差块，空间尺寸基本不变 |
| `layer2` | 64 → 128 | 两个残差块，首块通常会缩小空间尺寸 |
| `layer3` | 128 → 256 | 两个残差块 |
| `layer4` | 256 → 512 | 两个残差块 |
| 最终全连接层 `fc` | 512 → 类别数 | 输出每个类别的分数 |

这里的 `layer1` 到 `layer4` 指 ResNet 的**四个阶段**，不是说整个网络只有四层。
ResNet18 内部还有多个卷积层和残差连接；遇到通道数变化时，残差支路也会通过投影对齐维度。

另外，虽然 NEU 图片是灰度图，训练和推理预处理里会把它转换成 **3 通道**，
所以第一层卷积的输入通道数是 3。
最后这一层在本项目中会被换成 `Linear(512, num_classes)`：
这里 `in_features` 对应全连接层的输入特征数，作用类似于输出分类所需的通道数，
但它不是卷积层的 `out_channels`。

`pretrained=True` 只决定 ResNet18 初始权重是否使用 ImageNet 预训练权重，**不会改变这些通道结构**。
"""
def build_model(num_classes: int, pretrained: bool = True):
    """构建用于表面缺陷分类的 ResNet18。

    pretrained=True 时复用 ImageNet 学到的视觉特征（迁移学习）；
    将原有分类头替换为当前数据集类别数对应的新分类头。
    """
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
