"""数据增强与确定性预处理。

训练、验证、测试与推理共用同一套归一化参数，仅训练阶段引入随机增强。
"""

from __future__ import annotations

from typing import Any, Dict

from torchvision import transforms


def get_transforms(cfg: Dict[str, Any], split: str = "train") -> transforms.Compose:
    """按数据集用途返回对应的变换组合。

    Args:
        cfg: 统一配置字典。
        split: train / val / test / infer 之一；非 train 均使用确定性预处理。

    Returns:
        torchvision.transforms.Compose 实例。
    """
    data_cfg = cfg["data"]
    size = int(data_cfg["image_size"])
    short = int(data_cfg["resize_short"])
    mean = list(data_cfg["mean"])
    std = list(data_cfg["std"])

    base = [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]

    aug_cfg = data_cfg.get("augment", {})
    use_augment = split == "train" and bool(aug_cfg.get("enabled", True))

    if use_augment:
        scale = tuple(aug_cfg.get("random_crop_scale", [0.7, 1.0]))
        jitter = float(aug_cfg.get("color_jitter", 0.2))
        ops = [
            transforms.RandomResizedCrop(size, scale=scale),
            transforms.RandomHorizontalFlip(p=float(aug_cfg.get("flip_prob", 0.5))),
            transforms.RandomRotation(degrees=float(aug_cfg.get("rotation_deg", 15))),
            transforms.ColorJitter(
                brightness=jitter,
                contrast=jitter,
                saturation=jitter,
            ),
        ]
    else:
        # 短边缩放到 256，再中心裁剪 224×224；无随机操作
        ops = [
            transforms.Resize(short),
            transforms.CenterCrop(size),
        ]

    return transforms.Compose(ops + base)


def denormalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """将归一化后的张量还原到 [0, 1]，用于可视化。"""
    import torch

    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return tensor.cpu().mul(s).add(m).clamp(0, 1)
