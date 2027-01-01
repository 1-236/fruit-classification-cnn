# 运行结果目录

本目录在 `.gitignore` 中默认不追踪具体输出文件，仅保留本说明与 `.gitkeep`，避免把大量日志、图表和临时推理结果提交到仓库。

运行脚本后会自动生成：

- `<model>_history.csv`：每轮训练/验证损失与准确率
- `<model>_curves.png`：损失与准确率曲线
- `<model>_metrics.csv` / `<model>_classification_report.txt`：测试集指标与分类报告
- `<model>_confusion_matrix.png`：混淆矩阵热图
- `<model>_error_samples.csv` / `<model>_error_samples.png`：典型误判样本清单与图示
- `<model>_confidence.png`：正确/错误样本 Top-1 置信度分布
- `removed_files.csv` / `clean_summary.csv`：数据清洗剔除记录与划分统计
- `skipped_files.csv`：训练时读取失败的图像清单
- `inference.csv`：批量推理 Top-3 结果
