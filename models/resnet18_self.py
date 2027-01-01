"""手工实现的 ResNet18（残差块 + 四阶段堆叠），不使用高层建模接口。

参考：He K, Zhang X, Ren S, et al. Deep residual learning for image recognition. CVPR 2016.
预训练权重仅以 state_dict 形式下载并逐层映射到本模块定义的层名（conv1/bn1/layer1..4/fc）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from torch.hub import load_state_dict_from_url
except ImportError:  # pragma: no cover
    from torchvision.models.utils import load_state_dict_from_url


PRETRAINED_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


class BasicBlock(nn.Module):
    """两层 3×3 卷积 + 短路连接的残差块；下采样时短路分支用 1×1 步长 2 卷积。"""

    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


class ResNet18Self(nn.Module):
    """自研 ResNet18：7×7 入口 + [2,2,2,2] 残差阶段 + 全局平均池化 + 分类头。"""

    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.3,
        pretrained: bool = False,
        pretrained_url: str = PRETRAINED_URL,
        freeze_stages: int = 0,
    ) -> None:
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._init_weights()

        if pretrained:
            self.load_pretrained(pretrained_url)
        if freeze_stages > 0:
            self.freeze_backbone(freeze_stages)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_planes != planes * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * BasicBlock.expansion),
            )
        layers = [BasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def load_pretrained(self, url: str = PRETRAINED_URL, progress: bool = True) -> tuple[list[str], list[str]]:
        """把官方 ResNet18 的 ImageNet 权重逐层映射到自研结构，分类头单独重建。"""
        try:
            pretrained_sd = load_state_dict_from_url(url, progress=progress, map_location="cpu")
        except Exception as exc:  # 离线或下载失败时降级为从零训练
            print(f"[权重警告] 预训练权重下载失败（{exc}），改为从零初始化并继续训练。")
            return [], []

        model_sd = self.state_dict()
        filtered = {k: v for k, v in pretrained_sd.items() if k in model_sd and not k.startswith("fc.")}
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        missing = [k for k in missing if not k.startswith("fc.")]
        unexpected = [k for k in unexpected if not k.startswith("fc.")]
        print(f"[权重载入] 成功映射 {len(filtered)} 个张量；缺失键 {len(missing)} 个；多余键 {len(unexpected)} 个")
        if missing:
            print(f"[权重载入] 缺失键清单：{missing[:10]}")
        if unexpected:
            print(f"[权重载入] 多余键清单：{unexpected[:10]}")
        return missing, unexpected

    def freeze_backbone(self, stages: int = 2) -> None:
        """冻结入口卷积与指定阶段，只训练后续阶段和分类头。

        stages=2 表示冻结 conv1/bn1 + layer1 + layer2。
        """
        frozen = list(self.conv1.parameters()) + list(self.bn1.parameters())
        for i in range(min(stages, 4)):
            frozen.extend(getattr(self, f"layer{i + 1}").parameters())
        for p in frozen:
            p.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[冻结设置] 冻结前 {min(stages, 4)} 个阶段；可训练参数量 {trainable:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


def build_resnet18_self(
    num_classes: int = 10,
    dropout: float = 0.3,
    pretrained: bool = False,
    pretrained_url: str = PRETRAINED_URL,
    freeze_stages: int = 0,
) -> ResNet18Self:
    """自研 ResNet18 构建入口。"""
    return ResNet18Self(
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
        pretrained_url=pretrained_url,
        freeze_stages=freeze_stages,
    )
