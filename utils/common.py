"""通用工具：配置读取、随机种子、环境信息、模型复杂度统计。"""

from __future__ import annotations

import math
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml


def load_config(path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    """读取 YAML 配置，缺失字段使用内置默认值并给出警告。"""
    defaults: Dict[str, Any] = {
        "project": {"name": "fruit-classification-cnn", "seed": 42, "device": "auto"},
        "paths": {
            "raw_dir": "data/raw",
            "dataset_dir": "data/dataset",
            "weights_dir": "weights",
            "results_dir": "results",
            "class_map": "data/dataset/class_to_idx.json",
        },
        "data": {
            "split_ratios": [0.6, 0.2, 0.2],
            "image_size": 224,
            "resize_short": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "num_workers": 2,
        },
        "train": {"batch_size": 16, "max_epochs": 60, "early_stop_patience": 8},
    }
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    def merge(base: Dict[str, Any], user: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        for key, val in base.items():
            if key not in user:
                print(f"[配置警告] 缺少字段 '{prefix}{key}'，使用默认值：{val}")
                user[key] = val
            elif isinstance(val, dict) and isinstance(user[key], dict):
                merge(val, user[key], prefix=f"{prefix}{key}.")
        return user

    return merge(defaults, cfg)


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch / CUDA 的随机源，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: int) -> None:
    """DataLoader 多进程采样器的随机种子初始化。"""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(device: str = "auto") -> torch.device:
    """根据配置与本机环境选择计算设备。"""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[设备警告] 未检测到 CUDA，自动回退到 CPU。")
        return torch.device("cpu")
    return torch.device(device)


def env_info() -> Dict[str, Any]:
    """记录复现所需的环境版本信息。"""
    return {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "platform": platform.platform(),
    }


def count_parameters(model: torch.nn.Module) -> int:
    """统计可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def count_macs(model: torch.nn.Module, input_size: Tuple[int, int, int] = (3, 224, 224)) -> float:
    """通过前向 hook 估算乘加运算次数（MACs）。

    卷积：out_h * out_w * C_out * (C_in / groups) * K_h * K_w
    全连接：in_features * out_features
    """
    macs = {"total": 0}

    def conv_hook(module, inp, out):
        b, c_out, h, w = out.shape
        c_in = inp[0].shape[1]
        kh, kw = module.kernel_size
        groups = module.groups
        macs["total"] += b * h * w * c_out * (c_in // groups) * kh * kw

    def linear_hook(module, inp, out):
        macs["total"] += inp[0].numel() * module.out_features

    handles = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    dummy = torch.zeros(1, *input_size, device=next(model.parameters()).device)
    try:
        model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return macs["total"]


def format_number(value: float) -> str:
    """把大数格式化为易读的 M / G 形式。"""
    if value >= 1e9:
        return f"{value / 1e9:.2f} G"
    if value >= 1e6:
        return f"{value / 1e6:.2f} M"
    if value >= 1e3:
        return f"{value / 1e3:.2f} K"
    return f"{value:.0f}"


def build_model(cfg: Dict[str, Any], model_name: str, **overrides: Any) -> torch.nn.Module:
    """按配置与命令行覆盖项构建自研模型（不调用高层预训练主干接口）。"""
    from models import build_baseline_cnn, build_resnet18_self

    name = model_name.lower()
    if name == "baseline_cnn":
        mcfg = dict(cfg["models"]["baseline_cnn"])
        mcfg.update(overrides)
        return build_baseline_cnn(
            num_classes=len(cfg["data"]["classes"]),
            dropout=float(mcfg.get("dropout", 0.4)),
            global_pool=bool(mcfg.get("global_pool", False)),
            image_size=int(cfg["data"]["image_size"]),
        )
    if name == "resnet18_self":
        mcfg = dict(cfg["models"]["resnet18_self"])
        mcfg.update(overrides)
        return build_resnet18_self(
            num_classes=int(mcfg.get("num_classes", len(cfg["data"]["classes"]))),
            dropout=float(mcfg.get("dropout", 0.3)),
            pretrained=bool(mcfg.get("pretrained", False)),
            pretrained_url=str(mcfg.get("pretrained_url", "https://download.pytorch.org/models/resnet18-f37072fd.pth")),
            freeze_stages=int(mcfg.get("freeze_stages", 0)),
        )
    raise ValueError(f"未知模型：{model_name}；可选 baseline_cnn / resnet18_self")


def load_checkpoint(model: torch.nn.Module, ckpt_path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    """载入权重并打印缺失键/多余键清单，便于核对自研结构与权重一致性。"""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"权重文件不存在：{p}；请先运行 train.py 生成权重，或参考 weights/README.md")
    ckpt = torch.load(p, map_location=map_location, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[权重校验] 缺失键 {len(missing)} 个：{missing[:10]}")
    if unexpected:
        print(f"[权重校验] 多余键 {len(unexpected)} 个：{unexpected[:10]}")
    if not missing and not unexpected:
        print("[权重校验] 全部键名一一对应，载入成功。")
    return ckpt


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1,)) -> list[float]:
    """计算 Top-k 准确率（返回百分数）。"""
    maxk = min(max(topk), logits.size(1))
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        k = min(k, maxk)
        res.append(correct[:k].reshape(-1).float().sum().item() / targets.size(0) * 100.0)
    return res
