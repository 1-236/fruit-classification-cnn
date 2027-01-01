# 模型权重说明

本目录用于存放训练得到的最优权重：

- `best_resnet18.pt`：自研 ResNet18 在验证集上损失最优的快照（约 43.6 MB）
- `best_baseline_cnn.pt`：基线小型卷积网络的最优快照

权重文件体积较大，未随源码仓库直接提交；按下列任一方式即可获得：

## 方式一：本地重新训练（推荐，可完全复现）

```bash
python train.py --config configs/config.yaml --model resnet18_self
```

训练结束后自动保存到 `weights/best_resnet18.pt`。若本机无法联网下载官方预训练权重，加 `--no-pretrained` 从零训练：

```bash
python train.py --config configs/config.yaml --model resnet18_self --no-pretrained
```

## 方式二：下载已发布权重

若仓库 Releases 中提供了 `best_resnet18.pt`，下载后放到本目录即可被 `eval.py` 与 `infer.py` 自动读取。

## 权重文件内容

每个 `.pt` 文件为字典，包含：

```text
state_dict        # 模型参数
class_to_idx      # 类别名 -> 标签索引映射
config            # 训练时的配置快照
model_name        # 模型名称
epoch             # 最优轮次
best_val_loss     # 最优验证损失
best_val_acc      # 最优验证准确率
env               # Python / PyTorch / CUDA 版本
```

载入时 `eval.py` 与 `infer.py` 会打印缺失键与多余键清单，以便校验自研结构与权重的一致性。
