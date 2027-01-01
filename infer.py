"""单张图像与文件夹批量推理，输出 Top-3 类别、置信度与 CSV 结果。

用法：
    python infer.py --config configs/config.yaml --model resnet18_self --input data/test.jpg
    python infer.py --config configs/config.yaml --model resnet18_self --input path/to/folder --output results/pred.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.common import build_model, load_checkpoint, load_config, resolve_device, set_seed  # noqa: E402
from utils.dataset import IMAGE_EXTENSIONS, load_class_map  # noqa: E402
from utils.transforms import get_transforms  # noqa: E402


class InferenceDataset(Dataset):
    """推理专用数据集：只返回图像与路径，与训练共用同一套确定性预处理。"""

    def __init__(self, paths: List[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        try:
            with Image.open(path) as img:
                image = img.convert("RGB").copy()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise RuntimeError(f"图像无法读取 [{path}]：{exc}") from exc
        return self.transform(image), str(path)


def collect_inputs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"目录中没有可识别的图像：{input_path}")
        return files
    raise FileNotFoundError(f"输入路径不存在：{input_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="水果分类推理程序（单张/批量，输出 Top-3）")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default="resnet18_self", choices=["baseline_cnn", "resnet18_self"])
    p.add_argument("--weights", default=None, help="权重路径，默认 weights/best_<model>.pt")
    p.add_argument("--tag", default="", help="权重文件名后缀，需与训练时的 --tag 一致")
    p.add_argument("--input", required=True, help="单张图像路径或图像文件夹")
    p.add_argument("--output", default=None, help="CSV 输出路径；不传则按配置写入")
    p.add_argument("--topk", type=int, default=None, help="输出前 K 个候选类别")
    p.add_argument("--threshold", type=float, default=None, help="人工复核置信度阈值")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(args.device or cfg["project"]["device"])
    icfg = cfg.get("infer", {})
    topk = int(args.topk or icfg.get("topk", 3))
    threshold = float(args.threshold if args.threshold is not None else icfg.get("confidence_threshold", 0.65))

    suffix = f"_{args.tag}" if args.tag else ""
    ckpt_path = Path(args.weights) if args.weights else ROOT / cfg["paths"]["weights_dir"] / f"best_{args.model}{suffix}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.is_file() else {}
    class_to_idx = ckpt.get("class_to_idx") or load_class_map(ROOT / cfg["paths"]["class_map"])
    idx_to_name = {v: k for k, v in class_to_idx.items()}
    zh = cfg["data"].get("classes", {})

    model = build_model(cfg, args.model, pretrained=False, freeze_stages=0).to(device)
    load_checkpoint(model, ckpt_path)
    model.eval()

    files = collect_inputs(Path(args.input))
    ds = InferenceDataset(files, get_transforms(cfg, "infer"))
    loader = DataLoader(ds, batch_size=int(icfg.get("batch_size", 16)), shuffle=False, num_workers=0)

    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for images, paths in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
            vals, idxs = probs.topk(min(topk, probs.size(1)), dim=1)
            for p, v, ix in zip(paths, vals, idxs):
                name = Path(p).name
                top1_conf = float(v[0])
                row: Dict[str, Any] = {"文件名": name}
                for k in range(len(v)):
                    cls = idx_to_name[int(ix[k])]
                    label = f"{zh.get(cls, cls)}({cls})"
                    row[f"Top-{k + 1}"] = f"{label} ({float(v[k]):.3f})"
                row["Top-1置信度"] = f"{top1_conf:.3f}"
                row["建议人工复核"] = "是" if top1_conf < threshold else "否"
                rows.append(row)
                print(f"{name} -> " + " | ".join(row[f"Top-{k + 1}"] for k in range(len(v)))
                      + ("  [建议人工复核]" if top1_conf < threshold else ""))
    elapsed = time.perf_counter() - t0
    print(f"完成 {len(rows)} 张图像推理，总耗时 {elapsed:.3f} s，平均 {elapsed / max(len(rows), 1) * 1000:.1f} ms/张")

    out_path = Path(args.output) if args.output else ROOT / icfg.get("output_csv", "results/inference.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"推理结果已保存：{out_path}")


if __name__ == "__main__":
    main()
