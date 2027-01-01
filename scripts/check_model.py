"""核对两种自研网络的逐层输出维度、参数量与计算量。

用法：
    python scripts/check_model.py --config configs/config.yaml --model resnet18_self
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.common import build_model, count_macs, count_parameters, format_number, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="模型维度与复杂度核对")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model", default="all", choices=["all", "baseline_cnn", "resnet18_self"])
    p.add_argument("--global-pool", action="store_true", help="基线网络使用全局平均池化")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    size = int(cfg["data"]["image_size"])
    models = ["baseline_cnn", "resnet18_self"] if args.model == "all" else [args.model]

    for name in models:
        overrides = {"pretrained": False, "freeze_stages": 0}
        if name == "baseline_cnn" and args.global_pool:
            overrides["global_pool"] = True
        model = build_model(cfg, name, **overrides).eval()
        params = count_parameters(model)
        macs = count_macs(model, (3, size, size))

        print("=" * 70)
        print(f"{name} | 输入: 3×{size}×{size} | 参数量: {format_number(params)} ({params:,}) "
              f"| {macs / 1e9:.3f} GMACs ({2 * macs / 1e9:.3f} GFLOPs)")
        print("-" * 70)
        hooks = []

        def make_hook(module):
            def hook(_m, inp, out):
                shape = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
                print(f"  {module.__class__.__name__:<20} -> {shape}")
            return hook

        for layer in model.children():
            hooks.append(layer.register_forward_hook(make_hook(layer)))
        with torch.no_grad():
            model(torch.zeros(1, 3, size, size))
        for h in hooks:
            h.remove()


if __name__ == "__main__":
    main()
