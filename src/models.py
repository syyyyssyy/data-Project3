"""模型定义。

baseline 用自己搭的小型 VGG 风格 CNN；对照实验可以用 ImageNet 预训练的 ResNet-18
（32x32 输入要做 stem 适配）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """conv3x3 -> BN -> ReLU，pytorch 官方推荐的 bias=False 写法。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SmallCNN(nn.Module):
    """3 个 stage，每个 stage 两个 3x3 卷积再接 maxpool，最后全局平均池化。

    结构简单、参数少（约 0.289M），在 CPU 上也能跑得动，适合作为 baseline 和
    后续消融实验的公共骨架。
    """

    def __init__(self, num_classes: int = 10, channels=(32, 64, 128), dropout: float = 0.3):
        super().__init__()
        c1, c2, c3 = channels
        self.stage1 = nn.Sequential(ConvBlock(3, c1), ConvBlock(c1, c1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(ConvBlock(c1, c2), ConvBlock(c2, c2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(ConvBlock(c2, c3), ConvBlock(c3, c3), nn.MaxPool2d(2))
        self.pool = nn.AdaptiveAvgPool2d(1)  # 把 4x4 特征图压成 1x1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c3, num_classes)

        for m in self.modules():  # Kaiming 初始化，配合 ReLU
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(x)))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def build_resnet18(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """保留完整的预训练首层权重，移除 maxpool 以适配 32x32 输入。"""
    from torchvision import models

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    # 原始 7x7 卷积继续使用 ImageNet 权重；stride=1 让小图保留更多空间细节。
    model.conv1.stride = (1, 1)
    model.maxpool = nn.Identity()
    # 分类头对应 CIFAR-10，必须从零学习。
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(cfg) -> nn.Module:
    if cfg.arch == "smallcnn":
        return SmallCNN(num_classes=10, channels=cfg.channels, dropout=cfg.dropout)
    if cfg.arch == "resnet18":
        return build_resnet18(num_classes=10, pretrained=cfg.pretrained)
    raise ValueError(f"未知模型结构: {cfg.arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":  # 快速形状自检
    m = SmallCNN()
    x = torch.randn(2, 3, 32, 32)
    print("logits:", tuple(m(x).shape), "params:", count_parameters(m))
