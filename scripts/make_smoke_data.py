"""生成合成占位图，仅用于无真实数据集时跑通「清洗→划分→训练→评估→推理」全链路。

注意：合成图不是真实水果照片，训练得到的指标没有任何论文意义，
正式实验请按 data/README.md 下载 Fruits-360 并替换 data/raw。

用法：
    python scripts/make_smoke_data.py --out data/raw --per-class 12
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


COLORS = {
    "apple": (200, 35, 40),
    "banana": (235, 205, 55),
    "orange": (240, 130, 25),
    "grape": (120, 55, 150),
    "kiwi": (110, 145, 60),
    "mango": (245, 175, 45),
    "pear": (185, 205, 90),
    "peach": (245, 155, 145),
    "pomegranate": (165, 30, 55),
    "strawberry": (225, 45, 65),
}


def make_image(color: tuple[int, int, int], idx: int, size: int = 320) -> Image.Image:
    """绘制带随机背景与果形色块的合成图像，保证类间可区分。"""
    rng = random.Random(idx)
    bg = (rng.randint(180, 235), rng.randint(180, 235), rng.randint(180, 235))
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2 + rng.randint(-20, 20), size // 2 + rng.randint(-20, 20)
    r = rng.randint(75, 110)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    draw.ellipse((cx - r // 2, cy - r, cx + r // 4, cy - r // 2), fill=(245, 235, 180))
    return img


def main() -> None:
    p = argparse.ArgumentParser(description="生成合成占位图用于代码自检")
    p.add_argument("--out", default="data/raw", help="输出根目录")
    p.add_argument("--per-class", type=int, default=12, help="每类图像数量（建议 >= 10）")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out)
    rng = random.Random(args.seed)
    total = 0
    for class_name, color in COLORS.items():
        cls_dir = out / class_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = make_image(color, args.seed * 1000 + total + i)
            img.save(cls_dir / f"smoke_{class_name}_{i:04d}.jpg", quality=90)
            total += 1
    print(f"已在 {out} 生成 {len(COLORS)} 类共 {total} 张合成占位图（仅供代码自检，请勿用于正式实验）。")


if __name__ == "__main__":
    main()
