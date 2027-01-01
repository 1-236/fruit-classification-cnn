"""端到端训练主流程：训练、验证、早停、最优权重保存与曲线记录。

用法：
    python train.py --config configs/config.yaml --model resnet18_self
    python train.py --config configs/config.yaml --model baseline_cnn --epochs 60
    python train.py --config configs/config.yaml --model resnet18_self --no-pretrained --no-augment
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:  # 无 tqdm 时静默降级，不增加额外依赖
    def tqdm(iterable, desc="", leave=True):
        return iterable

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.common import (  # noqa: E402
    accuracy_from_logits,
    build_model,
    count_macs,
    count_parameters,
    env_info,
    format_number,
    load_config,
    resolve_device,
    seed_worker,
    set_seed,
)
from utils.dataset import FruitDataset, load_class_map, validate_class_dirs  # noqa: E402
from utils.transforms import get_transforms  # noqa: E402
from utils.visual import plot_training_curves  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="水果分类模型训练")
    p.add_argument("--config", default="configs/config.yaml", help="配置文件路径")
    p.add_argument("--model", default="resnet18_self", choices=["baseline_cnn", "resnet18_self"])
    p.add_argument("--epochs", type=int, default=None, help="覆盖最大轮次")
    p.add_argument("--batch-size", type=int, default=None, help="覆盖批大小")
    p.add_argument("--lr", type=float, default=None, help="覆盖初始学习率")
    p.add_argument("--dropout", type=float, default=None, help="覆盖 Dropout 概率")
    p.add_argument("--patience", type=int, default=None, help="覆盖早停耐心值")
    p.add_argument("--no-pretrained", action="store_true", help="不加载 ImageNet 预训练权重，从零训练")
    p.add_argument("--no-augment", action="store_true", help="关闭全部训练集随机增强（消融实验）")
    p.add_argument("--no-amp", action="store_true", help="关闭自动混合精度")
    p.add_argument("--freeze-stages", type=int, default=None, help="覆盖冻结的 ResNet 阶段数")
    p.add_argument("--global-pool", action="store_true", help="基线网络改用全局平均池化")
    p.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    p.add_argument("--device", default=None, help="覆盖计算设备")
    p.add_argument("--tag", default="", help="输出文件名后缀，便于区分消融实验")
    return p.parse_args()


def build_optimizer(model: nn.Module, base_lr: float, weight_decay: float, head_lr_scale: float) -> torch.optim.Optimizer:
    """只为 requires_grad=True 的参数建立优化器分组；分类头使用更高学习率。"""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (head_params if name.startswith(("fc.", "classifier.")) else backbone_params).append(param)
    groups = [{"params": backbone_params, "lr": base_lr}]
    if head_params and head_lr_scale != 1.0:
        groups.append({"params": head_params, "lr": base_lr * head_lr_scale})
    return torch.optim.AdamW(groups, lr=base_lr, weight_decay=weight_decay)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
    skip_log: List[Dict[str, str]],
    pbar_desc: str,
) -> tuple[float, float]:
    """执行单轮训练或验证，返回 (平均损失, 准确率%)。"""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, total_correct, total_n = 0.0, 0, 0
    skipped = 0

    for images, targets, _paths in tqdm(loader, desc=pbar_desc, leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        if is_train:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        batch = targets.size(0)
        total_loss += loss.item() * batch
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_n += batch

    if skip_log:
        skipped = len(skip_log)
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1) * 100.0


def main() -> None:
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    seed = int(args.seed if args.seed is not None else cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(args.device or cfg["project"]["device"])

    model_name = args.model
    mcfg: Dict[str, Any] = dict(cfg["models"][model_name])
    tcfg: Dict[str, Any] = cfg["train"]
    dcfg: Dict[str, Any] = cfg["data"]

    epochs = args.epochs or int(tcfg["max_epochs"])
    batch_size = args.batch_size or int(tcfg["batch_size"])
    base_lr = args.lr if args.lr is not None else float(mcfg["lr"])
    dropout = args.dropout if args.dropout is not None else float(mcfg["dropout"])
    patience = args.patience or int(tcfg["early_stop_patience"])
    use_pretrained = bool(mcfg.get("pretrained", False)) and not args.no_pretrained
    use_amp = bool(mcfg.get("amp", True)) and not args.no_amp and device.type == "cuda"

    overrides: Dict[str, Any] = {"dropout": dropout}
    if args.freeze_stages is not None:
        overrides["freeze_stages"] = args.freeze_stages
    if model_name == "resnet18_self":
        overrides["pretrained"] = use_pretrained
    if args.global_pool:
        overrides["global_pool"] = True

    results_dir = ROOT / cfg["paths"]["results_dir"]
    weights_dir = ROOT / cfg["paths"]["weights_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    ckpt_path = weights_dir / f"best_{model_name}{suffix}.pt"

    print("=" * 70)
    print(f"模型: {model_name} | 设备: {device} | 种子: {seed} | 混合精度: {use_amp}")
    print(f"环境: {env_info()}")
    print("=" * 70)

    class_to_idx = load_class_map(ROOT / cfg["paths"]["class_map"])
    dataset_dir = ROOT / cfg["paths"]["dataset_dir"]
    missing_dirs = validate_class_dirs(dataset_dir, class_to_idx)
    if missing_dirs:
        raise FileNotFoundError(f"类别目录缺失：{missing_dirs}；请重新运行 data/split_dataset.py")

    skip_log: List[Dict[str, str]] = []
    augment_cfg = dict(dcfg.get("augment", {}))
    if args.no_augment:
        augment_cfg["enabled"] = False
    local_cfg = json.loads(json.dumps(cfg))
    local_cfg["data"]["augment"] = augment_cfg

    datasets = {
        split: FruitDataset(dataset_dir, class_to_idx, transform=get_transforms(local_cfg, split),
                            split=split, skip_log=skip_log)
        for split in ("train", "val")
    }
    num_workers = int(dcfg.get("num_workers", 2))
    loader_common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=bool(dcfg.get("pin_memory", True)) and device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=bool(dcfg.get("persistent_workers", False)) and num_workers > 0,
    )
    loaders = {
        "train": DataLoader(datasets["train"], shuffle=True, drop_last=False, **loader_common),
        "val": DataLoader(datasets["val"], shuffle=False, drop_last=False, **loader_common),
    }
    print(f"样本量：train={len(datasets['train'])}, val={len(datasets['val'])}；类别数={len(class_to_idx)}")

    model = build_model(cfg, model_name, **overrides).to(device)
    params = count_parameters(model)
    macs = count_macs(model, (3, int(dcfg["image_size"]), int(dcfg["image_size"])))
    print(f"参数量：{format_number(params)} ({params:,}) | 计算量：{macs / 1e9:.3f} GMACs ({2 * macs / 1e9:.3f} GFLOPs)")

    criterion = nn.CrossEntropyLoss()
    head_lr_scale = float(tcfg.get("head_lr_scale", 1.0)) if use_pretrained else 1.0
    optimizer = build_optimizer(model, base_lr, float(tcfg["weight_decay"]), head_lr_scale)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=base_lr * 1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    bad_epochs = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        try:
            train_loss, train_acc = run_epoch(
                model, loaders["train"], criterion, optimizer, device, use_amp, scaler, skip_log,
                f"Epoch {epoch}/{epochs} [train]",
            )
            val_loss, val_acc = run_epoch(
                model, loaders["val"], criterion, None, device, False, None, skip_log,
                f"Epoch {epoch}/{epochs} [val]",
            )
        except torch.cuda.OutOfMemoryError:
            print("[显存不足] 请调小 configs/config.yaml 中的 batch_size，或开启 amp 混合精度。")
            raise

        scheduler.step()
        row = {
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        }
        history.append(row)
        improved = val_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss, best_val_acc, best_epoch, bad_epochs = val_loss, val_acc, epoch, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "model_name": model_name,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "config": local_cfg,
                    "env": env_info(),
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        print(
            f"Epoch {epoch:03d}/{epochs} | lr={row['lr']:.2e} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc:.2f}% | "
            f"{'* BEST' if improved else ''} ({time.time() - ep_start:.1f}s)"
        )

        if bad_epochs >= patience:
            print(f"[早停] 验证损失连续 {patience} 轮未下降，终止训练并回滚第 {best_epoch} 轮最优权重。")
            break

    elapsed = (time.time() - start_time) / 60.0
    print(f"训练完成：耗时 {elapsed:.2f} min；最优轮次 {best_epoch}，"
          f"最优验证损失 {best_val_loss:.4f}，验证准确率 {best_val_acc:.2f}%")
    print(f"最优权重：{ckpt_path}")

    with (results_dir / f"{model_name}{suffix}_history.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_training_curves(history, results_dir / f"{model_name}{suffix}_curves.png",
                         title=f"{model_name} 训练与验证曲线")

    if skip_log:
        with (results_dir / "skipped_files.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "split", "reason"])
            writer.writeheader()
            writer.writerows(skip_log)
        print(f"[读取异常] 已跳过 {len(skip_log)} 张图像，清单见 results/skipped_files.csv")


if __name__ == "__main__":
    main()
