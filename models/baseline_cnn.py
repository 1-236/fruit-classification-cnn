"""LeNet-5 风格小型卷积网络基线（自研，不依赖 torchvision.models）。

结构（输入 3×224×224）：
    Conv3×3(3→64) + BN + ReLU + MaxPool2×2   -> 64×112×112
    Conv3×3(64→128) + BN + ReLU + MaxPool2×2 -> 128×56×56
    Conv3×3(128→256) + BN + ReLU + MaxPool2×2 -> 256×28×28
    Flatten -> Dropout -> FC(200704→512) -> ReLU -> FC(512→num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """卷积—批归一化—激活—最大池化块。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, pool: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class BaselineCNN(nn.Module):
    """三层卷积池化块 + 两层全连接的对照基线网络。"""

    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.4,
        global_pool: bool = False,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.global_pool = global_pool
        self.block1 = ConvBlock(3, 64)
        self.block2 = ConvBlock(64, 128)
        self.block3 = ConvBlock(128, 256)
        self.dropout = nn.Dropout(p=dropout)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1) if global_pool else nn.Identity()
        flattened_dim = 256 if global_pool else 256 * (image_size // 8) * (image_size // 8)
        self.fc1 = nn.Linear(flattened_dim, 512)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block3(self.block2(self.block1(x)))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def build_baseline_cnn(
    num_classes: int = 10,
    dropout: float = 0.4,
    global_pool: bool = False,
    image_size: int = 224,
) -> BaselineCNN:
    """基线网络构建入口。"""
    return BaselineCNN(num_classes=num_classes, dropout=dropout, global_pool=global_pool, image_size=image_size)
