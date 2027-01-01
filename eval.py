"""测试集评估：总体准确率、分类报告、混淆矩阵、错误样本清单与置信度分布。

用法：
    python eval.py --config configs/config.yaml --model resnet18_self
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import classification_report, precision_recall_fscore_support
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:  # 无 tqdm 时静默降级
    def tqdm(iterable, desc="", leave=True):
        return iterable

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.common import build_model, load_checkpoint, load_config, resolve_device, seed_worker, set_seed  # noqa: E402
from utils.dataset import FruitDataset, load_class_map, validate_class_dirs  # noqa: E402
from utils.transforms import get_transforms  # noqa: E402
from utils.visual import (  # noqa: E402
    make_confusion_matrix,
    plot_confidence_distribution,
    plot_confusion_matrix,
    plot_error_samples,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="测试集性能评估与误差分析")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default="resnet18_self", choices=["baseline_cnn", "resnet18_self"])
    p.add_argument("--weights", default=None, help="权重路径，默认 weights/best_<model>.pt")
    p.add_argument("--tag", default="", help="输出文件名后缀")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(args.device or cfg["project"]["device"])
    results_dir = ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    ckpt_path = Path(args.weights) if args.weights else ROOT / cfg["paths"]["weights_dir"] / f"best_{args.model}{suffix}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.is_file() else {}
    class_to_idx = ckpt.get("class_to_idx") or load_class_map(ROOT / cfg["paths"]["class_map"])
    idx_to_name = {v: k for k, v in class_to_idx.items()}
    zh_names = cfg["data"].get("classes", {})

    model = build_model(cfg, args.model, pretrained=False, freeze_stages=0).to(device)
    load_checkpoint(model, ckpt_path)
    model.eval()

    dataset_dir = ROOT / cfg["paths"]["dataset_dir"]
    missing = validate_class_dirs(dataset_dir, class_to_idx)
    if missing:
        raise FileNotFoundError(f"类别目录缺失：{missing}")

    skip_log: List[Dict[str, str]] = []
    test_ds = FruitDataset(dataset_dir, class_to_idx, transform=get_transforms(cfg, "test"),
                           split="test", skip_log=skip_log)
    ecfg = cfg.get("eval", {})
    loader = DataLoader(
        test_ds,
        batch_size=int(ecfg.get("batch_size", 16)),
        shuffle=False,
        num_workers=int(ecfg.get("num_workers", 2)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)) and device.type == "cuda",
        worker_init_fn=seed_worker,
    )

    all_logits, all_targets, all_paths = [], [], []
    with torch.no_grad():
        for images, targets, paths in tqdm(loader, desc="Testing", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
            all_logits.append(logits.float().cpu())
            all_targets.append(targets)
            all_paths.extend(paths)

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    probs = torch.softmax(logits, dim=1)
    confs, preds = probs.max(dim=1)
    preds_np, targets_np = preds.numpy(), targets.numpy()
    num_classes = len(class_to_idx)
    class_names = [idx_to_name[i] for i in range(num_classes)]

    acc = float((preds_np == targets_np).mean() * 100.0)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets_np, preds_np, labels=list(range(num_classes)), zero_division=0
    )
    report = classification_report(
        targets_np, preds_np, labels=list(range(num_classes)),
        target_names=[f"{zh_names.get(n, n)}({n})" for n in class_names],
        digits=3, zero_division=0,
    )
    cm = make_confusion_matrix(targets_np, preds_np, num_classes)

    print(f"测试集样本数: {len(targets_np)} | 总体准确率: {acc:.2f}%")
    print("\n分类报告：\n" + report)
    print("混淆矩阵：\n" + str(cm))

    # 指标表格
    with (results_dir / f"{args.model}{suffix}_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["类别", "精确率", "召回率", "F1值", "测试样本数"])
        for i, name in enumerate(class_names):
            writer.writerow([zh_names.get(name, name), f"{precision[i]:.3f}", f"{recall[i]:.3f}",
                             f"{f1[i]:.3f}", int(support[i])])
        writer.writerow(["宏平均", f"{precision.mean():.3f}", f"{recall.mean():.3f}",
                         f"{f1.mean():.3f}", int(support.sum())])
        writer.writerow(["总体准确率", f"{acc / 100.0:.3f}", "", "", len(targets_np)])

    # 分类报告文本
    (results_dir / f"{args.model}{suffix}_classification_report.txt").write_text(
        f"总体准确率: {acc:.2f}%\n\n{report}\n混淆矩阵:\n{cm}\n", encoding="utf-8"
    )

    # 错误样本清单（含 Top-3 候选）
    top3 = probs.topk(min(3, num_classes), dim=1)
    error_records: List[Dict[str, Any]] = []
    correct_conf: List[float] = []
    wrong_conf: List[float] = []
    for i in range(len(targets_np)):
        conf = float(confs[i])
        if preds_np[i] == targets_np[i]:
            correct_conf.append(conf)
            continue
        wrong_conf.append(conf)
        candidates = [
            f"{idx_to_name[int(top3.indices[i, k])]}:{float(top3.values[i, k]):.3f}"
            for k in range(top3.indices.size(1))
        ]
        error_records.append({
            "path": all_paths[i],
            "file": Path(all_paths[i]).name,
            "true_label": int(targets_np[i]),
            "true_name": idx_to_name[int(targets_np[i])],
            "true_name_zh": zh_names.get(idx_to_name[int(targets_np[i])], ""),
            "pred_label": int(preds_np[i]),
            "pred_name": idx_to_name[int(preds_np[i])],
            "pred_name_zh": zh_names.get(idx_to_name[int(preds_np[i])], ""),
            "confidence": conf,
            "top3": " | ".join(candidates),
        })
    error_records.sort(key=lambda r: r["confidence"], reverse=True)
    with (results_dir / f"{args.model}{suffix}_error_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(error_records[0].keys()) if error_records else
                                ["path", "file", "true_name", "pred_name", "confidence", "top3"])
        writer.writeheader()
        writer.writerows(error_records[:max(20, int(ecfg.get("topk_errors", 20)))])

    plot_confusion_matrix(cm, class_names, results_dir / f"{args.model}{suffix}_confusion_matrix.png",
                          title=f"{args.model} 测试集混淆矩阵")
    plot_error_samples(error_records, results_dir / f"{args.model}{suffix}_error_samples.png", max_samples=5)
    plot_confidence_distribution(correct_conf, wrong_conf, results_dir / f"{args.model}{suffix}_confidence.png")

    summary = {
        "model": args.model, "weights": str(ckpt_path),
        "test_samples": int(len(targets_np)), "accuracy": acc,
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "error_count": len(error_records),
        "skipped_images": len(skip_log),
    }
    (results_dir / f"{args.model}{suffix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"评估结果与图表已写入：{results_dir}")


if __name__ == "__main__":
    main()
