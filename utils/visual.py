"""结果可视化：训练曲线、类别分布、尺寸分布、增强对比、混淆矩阵、误判样本、置信度分布。

每张图均包含图题、坐标轴名称、图例与必要说明，满足课程设计报告的图表规范。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from .transforms import denormalize

# 中文字体回退：Windows 用微软雅黑/黑体，Linux 用 Noto Sans CJK / SimHei
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def _save(fig: plt.Figure, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: List[Dict[str, float]], out_path: str | Path, title: str = "训练与验证曲线") -> None:
    """绘制损失与准确率曲线（2×1 子图，含图例与网格）。"""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="训练集损失", linewidth=2)
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="验证集损失", linewidth=2)
    axes[0].set_title(f"{title} —— 损失")
    axes[0].set_xlabel("训练轮次 / epoch")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="训练集准确率", linewidth=2)
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="验证集准确率", linewidth=2)
    axes[1].set_title(f"{title} —— 准确率")
    axes[1].set_xlabel("训练轮次 / epoch")
    axes[1].set_ylabel("准确率 / %")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    _save(fig, out_path)


def plot_class_distribution(
    train_counts: Dict[str, int],
    val_counts: Dict[str, int],
    test_counts: Dict[str, int],
    out_path: str | Path,
) -> None:
    """按类别堆叠显示训练/验证/测试样本数量，虚线为类均样本数。"""
    classes = list(train_counts.keys())
    x = np.arange(len(classes))
    a = [train_counts[c] for c in classes]
    b = [val_counts[c] for c in classes]
    c = [test_counts[c] for c in classes]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x, a, label="训练集", color="#4C78A8")
    ax.bar(x, b, bottom=a, label="验证集", color="#F58518")
    ax.bar(x, c, bottom=[i + j for i, j in zip(a, b)], label="测试集", color="#54A24B")
    mean = sum(a + b + c) / max(len(classes), 1)
    ax.axhline(mean, linestyle="--", color="red", linewidth=1.5, label=f"类均样本数 {mean:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_xlabel("水果类别")
    ax.set_ylabel("样本数量 / 张")
    ax.set_title("各类别样本数量分布（6∶2∶2 分层划分）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_path)


def plot_size_distribution(widths: Sequence[int], heights: Sequence[int], out_path: str | Path) -> None:
    """绘制原始图像宽、高与宽高比分布。"""
    ratios = [w / max(h, 1) for w, h in zip(widths, heights)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, values, name, unit in zip(axes, [widths, heights, ratios], ["宽度", "高度", "宽高比"], ["px", "px", ""]):
        ax.hist(values, bins=25, color="#4C78A8", edgecolor="white", alpha=0.9)
        ax.set_title(f"原始图像{name}分布")
        ax.set_xlabel(f"{name}{(' / ' + unit) if unit else ''}")
        ax.set_ylabel("样本数 / 张")
        ax.grid(axis="y", alpha=0.3)
    _save(fig, out_path)


def plot_augmentation_comparison(
    original: torch.Tensor,
    augmented: Sequence[torch.Tensor],
    out_path: str | Path,
    titles: Sequence[str] | None = None,
) -> None:
    """并排展示原图与若干增强结果。"""
    images = [original] + list(augmented)
    names = list(titles) if titles else [f"增强样本 {i + 1}" for i in range(len(augmented))]
    names = ["原始图像"] + names
    fig, axes = plt.subplots(1, len(images), figsize=(3 * len(images), 3.2))
    if len(images) == 1:
        axes = [axes]
    for ax, img, name in zip(axes, images, names):
        arr = denormalize(img).permute(1, 2, 0).numpy() if img.dim() == 3 else np.asarray(img)
        ax.imshow(np.clip(arr, 0, 1))
        ax.set_title(name)
        ax.axis("off")
    _save(fig, out_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: str | Path,
    title: str = "测试集混淆矩阵",
) -> None:
    """绘制带数值标注的混淆矩阵热图。"""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        xlabel="预测类别",
        ylabel="真实类别",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=9)
    _save(fig, out_path)


def plot_error_samples(
    error_records: List[Dict[str, Any]],
    out_path: str | Path,
    max_samples: int = 5,
) -> None:
    """展示典型误判样本的缩略图与预测信息。"""
    items = [r for r in error_records if Path(r["path"]).is_file()][:max_samples]
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.8))
    if n == 1:
        axes = [axes]
    for ax, rec in zip(axes, items):
        with Image.open(rec["path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"真:{rec['true_name']} 预:{rec['pred_name']}\n置信度:{rec['confidence']:.3f}", fontsize=9)
        ax.set_xlabel(Path(rec["path"]).name, fontsize=8)
        ax.axis("off")
    _save(fig, out_path)


def plot_confidence_distribution(
    correct_conf: Sequence[float],
    wrong_conf: Sequence[float],
    out_path: str | Path,
) -> None:
    """对比正确与错误样本的 Top-1 置信度分布，辅助确定人工复核阈值。"""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(0, 1, 21)
    if correct_conf:
        ax.hist(correct_conf, bins=bins, alpha=0.65, label=f"正确样本 (n={len(correct_conf)})", color="#54A24B")
    if wrong_conf:
        ax.hist(wrong_conf, bins=bins, alpha=0.65, label=f"错误样本 (n={len(wrong_conf)})", color="#E45756")
    ax.axvline(0.65, linestyle="--", color="black", linewidth=1.5, label="建议人工复核阈值 0.65")
    ax.set_xlabel("Top-1 置信度")
    ax.set_ylabel("样本数 / 张")
    ax.set_title("正确与错误样本的 Top-1 置信度分布")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_path)


def make_confusion_matrix(targets: Sequence[int], preds: Sequence[int], num_classes: int) -> np.ndarray:
    """计算混淆矩阵。"""
    return confusion_matrix(targets, preds, labels=list(range(num_classes)))
