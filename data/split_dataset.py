"""数据清洗、去重与 6∶2∶2 分层划分。

流程：
    1. 扫描 data/raw/<类别>/*.jpg
    2. 逐张解码校验（通道、尺寸、短边、长宽比）
    3. 感知哈希（8×8 均值哈希）两两比对，剔除重复或近似重复图像
    4. 按类别分层、固定种子打乱，按 6∶2∶2 划分 train / val / test
    5. 写入 class_to_idx.json 与清洗/划分记录，保证全过程可追溯

用法：
    python data/split_dataset.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.common import load_config, set_seed  # noqa: E402
from utils.dataset import IMAGE_EXTENSIONS  # noqa: E402


def average_hash(path: Path, hash_size: int = 8) -> int | None:
    """计算 8×8 均值哈希；失败返回 None。"""
    try:
        with Image.open(path) as img:
            gray = ImageOps.grayscale(img).resize((hash_size, hash_size), Image.Resampling.LANCZOS)
            arr = np.asarray(gray, dtype=np.float32)
            bits = arr > arr.mean()
            value = 0
            for bit in bits.flatten():
                value = (value << 1) | int(bit)
            return value
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def hamming_distance(a: int, b: int) -> int:
    """计算两个哈希之间的汉明距离。"""
    return int(bin(a ^ b).count("1"))


def inspect_image(path: Path, min_short_side: int, max_aspect_ratio: float) -> Tuple[str | None, Tuple[int, int] | None]:
    """返回 (剔除原因, (宽, 高))；原图有效时剔除原因为 None。"""
    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            if width <= 0 or height <= 0:
                return "尺寸非法", None
            short_side = min(width, height)
            aspect = max(width, height) / short_side
            if short_side < min_short_side:
                return f"短边小于 {min_short_side}px", (width, height)
            if aspect > max_aspect_ratio:
                return f"长宽比超过 {max_aspect_ratio}", (width, height)
            # 校验能否转换为三通道 RGB（含 CMYK / RGBA / 灰度）
            img.convert("RGB")
            return None, (width, height)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return f"无法解码或损坏: {exc}", None


def deduplicate_by_hash(
    items: List[Dict], threshold: int
) -> Tuple[List[Dict], List[Dict]]:
    """按感知哈希去除重复/近似重复图像，保留同组中路径字典序最小的一张。"""
    kept: List[Dict] = []
    removed: List[Dict] = []
    # 按类别分组比较，避免不同类别的相似构图被误删
    by_class: Dict[str, List[Dict]] = {}
    for item in items:
        by_class.setdefault(item["class"], []).append(item)

    for cls, group in by_class.items():
        group.sort(key=lambda x: str(x["path"]))
        accepted: List[Tuple[int, Dict]] = []
        for item in group:
            h = item["hash"]
            dup_of = None
            for prev_hash, prev_item in accepted:
                if hamming_distance(h, prev_hash) <= threshold:
                    dup_of = Path(prev_item["path"]).name
                    break
            if dup_of is None:
                accepted.append((h, item))
                kept.append(item)
            else:
                removed.append({**item, "reason": f"重复或近似重复（与 {dup_of} 相同）"})
    return kept, removed


def stratified_split(
    items: List[Dict], ratios: List[float], seed: int
) -> Tuple[Dict[str, List[Dict]], Dict[str, Counter]]:
    """按类别分层 6∶2∶2 划分，返回各集合条目与每类计数。"""
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"划分比例必须有三项且和为 1，当前：{ratios}")
    rng = random.Random(seed)
    by_class: Dict[str, List[Dict]] = {}
    for item in items:
        by_class.setdefault(item["class"], []).append(item)

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    counts: Dict[str, Counter] = {s: Counter() for s in splits}
    for cls, group in sorted(by_class.items()):
        group = list(group)
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        # 保证三类均至少一个样本
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
        for split_name, chunk in zip(("train", "val", "test"),
                                     (group[:n_train], group[n_train:n_train + n_val], group[n_train + n_val:])):
            splits[split_name].extend(chunk)
            counts[split_name][cls] = len(chunk)
    return splits, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="水果数据集清洗、去重与 6∶2∶2 分层划分")
    parser.add_argument("--config", default="configs/config.yaml", help="配置文件路径")
    parser.add_argument("--raw-dir", default=None, help="覆盖原始图像目录")
    parser.add_argument("--out-dir", default=None, help="覆盖划分输出目录")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    set_seed(int(cfg["project"]["seed"]))
    data_cfg = cfg["data"]
    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT / cfg["paths"]["raw_dir"]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / cfg["paths"]["dataset_dir"]
    results_dir = ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    classes = list(data_cfg["classes"].keys())
    min_short = int(data_cfg.get("min_short_side", 100))
    max_aspect = float(data_cfg.get("max_aspect_ratio", 5.0))
    hash_threshold = int(data_cfg.get("phash_hamming_threshold", 5))

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"原始图像目录不存在：{raw_dir}；请先按 data/README.md 准备数据")

    # 1. 扫描与校验
    valid: List[Dict] = []
    removed: List[Dict] = []
    sizes: List[Tuple[int, int]] = []
    total_files = 0
    for cls in classes:
        cls_dir = raw_dir / cls
        if not cls_dir.is_dir():
            print(f"[目录警告] 缺少类别目录：{cls_dir}")
            continue
        for p in sorted(cls_dir.iterdir()):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            total_files += 1
            reason, size = inspect_image(p, min_short, max_aspect)
            if reason is not None:
                removed.append({"path": str(p), "class": cls, "reason": reason})
                continue
            h = average_hash(p)
            if h is None:
                removed.append({"path": str(p), "class": cls, "reason": "哈希计算失败"})
                continue
            sizes.append(size)
            valid.append({"path": str(p), "class": cls, "hash": h, "width": size[0], "height": size[1]})

    # 2. 去重
    valid, dup_removed = deduplicate_by_hash(valid, hash_threshold)
    removed.extend(dup_removed)

    # 3. 分层划分
    splits, counts = stratified_split(valid, data_cfg["split_ratios"], int(cfg["project"]["seed"]))
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    # 4. 写入输出目录（先清空旧集合，确保无残留图像）
    for split_name in ("train", "val", "test"):
        split_root = out_dir / split_name
        if split_root.exists():
            shutil.rmtree(split_root)
        for cls in classes:
            (split_root / cls).mkdir(parents=True, exist_ok=True)
        for item in splits[split_name]:
            src = Path(item["path"])
            dst = split_root / item["class"] / src.name
            shutil.copy2(src, dst)

    map_path = ROOT / cfg["paths"]["class_map"]
    map_path.parent.mkdir(parents=True, exist_ok=True)
    with map_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "class_to_idx": class_to_idx,
                "idx_to_class": {str(v): k for k, v in class_to_idx.items()},
                "class_names_zh": data_cfg["classes"],
                "seed": int(cfg["project"]["seed"]),
                "ratios": data_cfg["split_ratios"],
            },
            f, ensure_ascii=False, indent=2,
        )

    # 5. 记录清洗与划分结果
    with (results_dir / "removed_files.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "class", "reason"])
        writer.writeheader()
        writer.writerows([{k: r[k] for k in ("path", "class", "reason")} for r in removed])

    with (results_dir / "clean_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["类别", "训练集", "验证集", "测试集", "合计"])
        for cls in classes:
            row = [counts[s][cls] for s in ("train", "val", "test")]
            writer.writerow([cls, *row, sum(row)])
        writer.writerow(["合计", *(sum(counts[s].values()) for s in ("train", "val", "test")), len(valid)])

    print(f"原始图像 {total_files} 张；剔除 {len(removed)} 张（含损坏、尺寸异常、重复）；保留 {len(valid)} 张")
    print("划分结果：" + "，".join(f"{s}={len(splits[s])}" for s in ("train", "val", "test")))
    print(f"类别映射：{map_path}")
    print(f"清洗记录：{results_dir / 'removed_files.csv'}，统计：{results_dir / 'clean_summary.csv'}")


if __name__ == "__main__":
    main()
