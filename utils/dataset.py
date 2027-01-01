"""自定义图像数据集：路径清单、标签映射与外部注入的变换解耦。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_class_map(path: str | Path) -> Dict[str, int]:
    """读取类别名 -> 标签索引映射文件。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"类别映射文件不存在：{p}，请先运行 data/split_dataset.py")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "class_to_idx" in data:
        return {str(k): int(v) for k, v in data["class_to_idx"].items()}
    return {str(k): int(v) for k, v in data.items()}


def validate_class_dirs(dataset_dir: str | Path, class_to_idx: Dict[str, int]) -> List[str]:
    """校验三个集合下类别目录是否齐全，返回缺失项列表。"""
    missing = []
    root = Path(dataset_dir)
    for split in ("train", "val", "test"):
        for cls in class_to_idx:
            if not (root / split / cls).is_dir():
                missing.append(f"{split}/{cls}")
    return missing


class FruitDataset(Dataset):
    """水果图像分类数据集。

    只负责按索引返回 (image, label, path)；具体预处理由构造时传入的 transform 决定，
    使训练增强与验证/测试确定性预处理共用同一份代码。
    """

    def __init__(
        self,
        root: str | Path,
        class_to_idx: Dict[str, int],
        transform: Optional[Callable] = None,
        split: str = "train",
        skip_log: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.split = split
        self.class_to_idx = dict(class_to_idx)
        self.samples: List[Tuple[str, int]] = []
        self.skip_log = skip_log if skip_log is not None else []

        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"数据集合目录不存在：{split_dir}，请先运行 data/split_dataset.py")

        for cls_name, label in sorted(self.class_to_idx.items(), key=lambda x: x[1]):
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"类别目录缺失：{cls_dir}")
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((str(p), label))

        if not self.samples:
            raise RuntimeError(f"集合 {split_dir} 中未找到任何图像文件")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                image = img.copy()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            # 损坏图像交由上层记录并跳过，不中断整个批次
            self.skip_log.append({"path": path, "split": self.split, "reason": str(exc)})
            raise RuntimeError(f"图像读取失败 [{path}]：{exc}") from exc

        if self.transform is not None:
            image = self.transform(image)
        return image, label, path


def find_image_files(root: str | Path) -> List[Path]:
    """递归列出目录下所有支持的图像文件。"""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
