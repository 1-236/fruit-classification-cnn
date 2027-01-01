# 数据集说明与获取方式

## 类别

10 类常见水果（目录名与中文名一一对应，训练 / 评估 / 推理共用 `class_to_idx.json`）：

| 目录名 | 中文名 | 目录名 | 中文名 |
|---|---|---|---|
| `apple` | 苹果 | `mango` | 芒果 |
| `banana` | 香蕉 | `pear` | 梨 |
| `orange` | 橙子 | `peach` | 桃子 |
| `grape` | 葡萄 | `pomegranate` | 石榴 |
| `kiwi` | 猕猴桃 | `strawberry` | 草莓 |

## 来源与许可

- 主体来源：**Fruits-360** 公开数据集（Mureșan H, Oltean M. *Fruit recognition from images using deep learning*, Acta Universitatis Sapientiae, Informatica, 2018, 10(1): 26-42），项目主页 <https://www.vision.fi.babriskie.com/fruits-360/> / Kaggle <https://www.kaggle.com/datasets/moltean/fruits>。该数据集允许用于教学与科研，请遵守其许可条款并注明出处。
- 补充来源：按同一标注规范自采的复杂背景、遮挡与不同成熟度样本。
- 原始图像、清洗剔除清单与划分结果因体积原因不随代码仓库分发，可按下方步骤自行获取并生成，保证来源可追溯。

## 获取与清洗

1. 从 Fruits-360（例如 `fruits-360_dataset_100x100.zip` 或 `fruits-360_original-size` 子集）下载，解压后把上述 10 类对应图像复制到 `data/raw/<类别目录>/` 下，文件按 `类别_编号.jpg` 形式命名。
2. 运行清洗与划分脚本：

```bash
python data/split_dataset.py --config configs/config.yaml
```

脚本完成：
- 逐张解码校验，剔除非 RGB / 损坏图像；
- 剔除短边 < 100 px 或长宽比 > 5 的异常尺寸图像；
- 计算 8×8 均值哈希（aHash）并两两比对，汉明距离 ≤ 3（可在 `configs/config.yaml` 调整）的判为重复或近似重复，保留首张；
- 按类别分层、固定种子 42 以 6∶2∶2 划分到 `data/dataset/{train,val,test}/<类别>/`，输出 `class_to_idx.json`；
- 在 `results/removed_files.csv` 与 `results/clean_summary.csv` 记录剔除路径、原因和各类别划分统计，保证全过程可追溯。

## 无数据集时的代码自检

```bash
python scripts/make_smoke_data.py --out data/raw --per-class 12
```

该命令生成的图像为**合成占位图**，仅用于验证清洗、划分、训练、评估、推理全链路是否可运行，不可用于得到报告中的真实精度指标。
