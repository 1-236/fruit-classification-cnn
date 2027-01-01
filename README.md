# 基于卷积神经网络的水果图像分类（深度学习课程设计）

> 可复现的 PyTorch 水果分类原型系统：10 类常见水果、6∶2∶2 分层划分、自研小型卷积网络基线 + 手工堆叠的 ResNet18（迁移学习）、训练/评估/可视化/推理全流程。
> 本项目为湖南工程学院《深度学习》课程设计源代码，课题名称为「基于卷积神经网络的水果分类方法」。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open Source](https://img.shields.io/badge/Open%20Source-Yes-brightgreen.svg)](LICENSE)

**关键词 / 检索词**：水果分类、水果图像识别、卷积神经网络、CNN、ResNet18、迁移学习、PyTorch、Fruits-360、深度学习课程设计、fruit classification、convolutional neural network、transfer learning

## 1. 项目简介

给定一张水果照片，输出其所属品类（10 类）与 Top-3 置信度。系统由六个可独立运行的环节组成：

1. 数据清洗、去重与 6∶2∶2 分层划分（`data/split_dataset.py`）
2. 数据统计与可视化（`utils/visual.py`）
3. 确定性预处理与训练集随机增强（`utils/transforms.py`）
4. 两种自研网络：LeNet-5 风格小型卷积网络（`models/baseline_cnn.py`）与手工实现的 ResNet18（`models/resnet18_self.py`）
5. 训练、早停、测试集评估与消融对比（`train.py` / `eval.py`）
6. 单张与批量推理，输出 Top-3 与 CSV（`infer.py`）

**不调用 `torchvision.models` / `timm.create_model()` 等高层接口实例化完整主干网络**；两种网络的所有层均显式定义。预训练权重仅以 `state_dict` 形式从 PyTorch 官方地址下载并逐层映射到自研结构（`load_pretrained=True` 时启用），可完全离线从零训练。

## 2. 目录结构

```text
fruit-classification-cnn/
├── configs/config.yaml          # 全部超参数与路径配置
├── data/
│   ├── split_dataset.py         # 去重、尺寸校验、6:2:2 分层划分、类别映射
│   ├── README.md                # 数据集来源、许可与下载说明
│   └── dataset/                 # 划分后的 train/val/test 与本仓库不追踪大数据
├── models/
│   ├── baseline_cnn.py          # 基线小型卷积网络（3 个卷积池化块 + 2 层全连接）
│   └── resnet18_self.py         # 手工堆叠的 BasicBlock / ResNet18
├── utils/
│   ├── common.py                # 随机种子、配置读取、参数量与 GMACs 统计
│   ├── dataset.py               # 自定义 Dataset，路径/标签/变换解耦
│   ├── transforms.py            # 训练增强与确定性预处理
│   └── visual.py                # 曲线、分布、混淆矩阵、误判样本、置信度图
├── scripts/
│   ├── make_smoke_data.py       # 生成合成占位图，用于无数据集时快速跑通全流程
│   └── check_model.py           # 打印逐层维度、参数量与 GMACs
├── weights/README.md            # 最优权重下载说明（权重文件不随仓库提交）
├── results/.gitkeep             # 训练日志、图表、推理 CSV 输出目录
├── requirements.txt
├── LICENSE
└── train.py / eval.py / infer.py
```

## 3. 环境安装

```bash
# Python 3.10+（推荐 3.10），GPU 环境按官网说明安装匹配的 CUDA 版 PyTorch
pip install -r requirements.txt
```

`requirements.txt` 固定版本：`torch==2.4.1`、`torchvision==0.19.1`、`numpy==1.26.4`、`Pillow==10.4.0`、`scikit-learn==1.5.2`、`matplotlib==3.9.2`、`PyYAML==6.0.2`、`tqdm==4.66.5`。
纯 CPU 环境可只安装 CPU 版 PyTorch，其余依赖不变。

## 4. 数据集准备

10 类水果：`apple` 苹果、`banana` 香蕉、`orange` 橙子、`grape` 葡萄、`kiwi` 猕猴桃、`mango` 芒果、`pear` 梨、`peach` 桃子、`pomegranate` 石榴、`strawberry` 草莓。

主体来自公开数据集 **Fruits-360**（Mureșan & Oltean, 2018, *Acta Universitatis Sapientiae, Informatica*），补充自采图像按同一规范整理。请使用 `data/README.md` 中的命令下载并选择上述 10 类，把原始图像按 `data/raw/<类别名>/*.jpg` 放入目录。

```bash
# 1) 清洗、去重、校验尺寸、6:2:2 分层划分，并生成 class_to_idx.json
python data/split_dataset.py --config configs/config.yaml

# 2) 查看两种网络的维度、参数量与计算量
python scripts/check_model.py --config configs/config.yaml

# 3) 训练自研 ResNet18（迁移学习 + 早停 + 混合精度）
python train.py --config configs/config.yaml --model resnet18_self

# 4) 训练基线小型卷积网络
python train.py --config configs/config.yaml --model baseline_cnn

# 5) 在测试集评估并输出分类报告、混淆矩阵、错误样本清单
python eval.py --config configs/config.yaml --model resnet18_self

# 6) 单张推理 / 文件夹批量推理
python infer.py --config configs/config.yaml --model resnet18_self --input path/to/fruit.jpg
python infer.py --config configs/config.yaml --model resnet18_self --input path/to/folder --output results/pred.csv
```

没有真实数据集时，可先生成合成占位图跑通全流程（**仅用于验证代码可运行，不能用于得到论文中的指标**）：

```bash
python scripts/make_smoke_data.py --out data/raw --per-class 12
python data/split_dataset.py --config configs/config.yaml
python train.py --config configs/config.yaml --model resnet18_self --epochs 2 --no-pretrained
python eval.py --config configs/config.yaml --model resnet18_self
python infer.py --config configs/config.yaml --model resnet18_self --input data/dataset/test/apple
```

## 5. 复现性说明

- 随机种子固定为 `42`，同时作用于 Python、`numpy`、`torch` 与 DataLoader 的 `worker_init_fn`。
- 所有路径、批大小、学习率、增强强度、轮次、早停耐心值均从 `configs/config.yaml` 读取，命令行可覆盖；训练脚本不硬编码超参数。
- 划分在**原始图像**层面执行（分层 6∶2∶2），数据增强只在训练阶段于内存中动态执行，同一原始图像及其增强副本不会进入验证集或测试集。
- 训练、验证、推理共用 `utils/transforms.py` 中的基础归一化参数（ImageNet 均值/标准差），保证预处理链路一致。
- 每次训练保存 `results/<model>_history.csv`、`results/<model>_curves.png`、`weights/best_<model>.pt`；权重内含 `class_to_idx`、配置快照与训练指标。

## 6. 模型与超参数

| 模型 | 结构要点 | 初始学习率 | Dropout | 混合精度 | 预训练权重 |
|---|---|---|---|---|---|
| `baseline_cnn` | 3× (Conv3×3 + BN + ReLU + MaxPool2×2)，Flatten → FC(→512) → FC(→10) | 1e-4 | 0.4 | 关闭 | 否 |
| `resnet18_self` | 7×7 stem + 4 阶段 [2,2,2,2] BasicBlock + GAP + FC(512→10) | 3e-4 | 0.3 | 开启 | 官方 ImageNet `state_dict` |

优化器 AdamW（weight_decay=1e-4），余弦退火按轮更新，批大小 16，最大 60 轮，验证损失连续 8 轮不下降触发早停并回滚最优权重。冻结 ResNet18 的 `conv1`、`bn1`、`layer1`、`layer2`，分类头学习率按骨干的 10 倍设置。

> **数值口径提示**：`baseline_cnn` 严格按报告表 2 的层定义（200704→512 全连接）实现，用 `scripts/check_model.py` 实测其参数量约 103.1 M、约 2.04 GMACs（约 4.08 GFLOPs）。报告正文中的「26.4 M 参数 / 4.2 GMACs」与表 2 逐层数值（仅该全连接层即 102,761,216 参数）不自洽；如需与正文一致，可把 `configs/config.yaml` 中 `baseline.global_pool: true` 打开，改用全局平均池化显著降低参数量。`resnet18_self` 约 11.2 M 参数、1.8 GMACs，与报告表 3 一致。

## 7. 权重文件说明

受单文件体积与公开仓库规范限制，训练得到的最优权重 `weights/best_resnet18.pt`（约 43.6 MB）不直接提交到仓库；按第 4 节命令训练即可生成，详见 `weights/README.md`。如需直接获取已训练权重，可在 GitHub Releases 下载（若已发布）或使用训练命令复现。

## 8. 常见异常处理

| 情况 | 处理方式 |
|---|---|
| 图像损坏 / 通道异常 | 记录到 `results/skipped_files.csv`，跳过该样本继续训练 |
| 短边 < 100 或长宽比 > 5 | 清洗阶段剔除并记录到 `results/removed_files.csv` |
| 类别目录缺失 | 启动时校验并列出缺失项，提示重新运行划分脚本 |
| 显存不足（OOM） | 捕获并提示减小 `batch_size` 或开启 `amp` |
| 权重路径错误 / 键名不匹配 | 提示先运行训练并打印缺失键与多余键 |
| 配置字段缺失 | 使用内置默认值并打印警告 |

## 9. 引用与许可

- 数据集：Mureșan H, Oltean M. *Fruit recognition from images using deep learning*[J]. Acta Universitatis Sapientiae, Informatica, 2018, 10(1): 26-42.
- ResNet：He K, Zhang X, Ren S, et al. *Deep residual learning for image recognition*[C]. CVPR, 2016: 770-778.
- LeNet-5：LeCun Y, Bottou L, Bengio Y, et al. *Gradient-based learning applied to document recognition*[J]. Proc. IEEE, 1998, 86(11): 2278-2324.
- 预训练权重：PyTorch 官方 `resnet18-f37072fd.pth`（BSD-3-Clause）。

本项目代码采用 MIT 许可，见 [LICENSE](LICENSE)。
