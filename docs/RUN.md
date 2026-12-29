# 如何运行

## 1. 复算汇总结果

进入包含 README.md 的目录，在 Python 3.11 下运行 `python verify.py`。示例输出来自 [scores.csv](../evidence/scores.csv)。运行 `python -B -m unittest test_verify` 检查缺项、重复、不一致的平均值、BOM、非有限数与错误参数。指标使用 0 到 1 的原始值，输出时乘以 100。

## 2. 检查检测模型

建议在虚拟环境中使用 Python 3.11。包依赖按 [requirements.txt](../requirements.txt) 安装。GPU 复核环境为 PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124 和 Ultralytics 8.3.29。选择与本机匹配的 PyTorch 构建。

```sh
python -m pip install -r requirements.txt
python -B -X utf8 check_models.py
python -B -X utf8 -m wrist39.train --help
python -B -X utf8 -m wrist39.localize --help
```

默认模型测试利用临时随机网络和噪声校准的批归一化统计量，检查不同类别数的参数迁移、梯度、候选保护、评估器与异常输入。187 项测试不需要原始图像或预训练权重。配置齐下方两份本地初始化权重后，可用 `python check_models.py --real` 重测权重迁移。公开版本从已安装的包读取 YOLOv8 配置，并将旧存档中的 DFL 类名映射到相同的官方模块。保留 weights_only 读取约束。

## 3. 用单种子独立参数包推理

从 [GitHub Releases](https://github.com/mesiyoq965-sudo/FADE/releases/tag/v1.0.0) 下载 `FADE-offline.zip`，解压后进入 FADE 目录。完整离线包包含 `weights/detector.pt`、`weights/axis.json`、`weights/phase.json`。它们分别是种子 0 的几何微调状态字典和两组校准系数。公开源码包与参数包分开，校验值见 [replay.json](../evidence/replay.json)。禁止将来源不明的权重载入运行环境。

```sh
python -B -X utf8 infer.py
python -B -X utf8 infer.py --help
```

不传图片时，用几何图案检查整条推理链，只报告候选张量的形状。传入 `--image` 后接自备的 1024 × 1024 单通道或 RGB 8 位 PNG 文件路径，模型返回像素坐标 xyxy、类别和分数。输入必须已按研究协议预处理，不做自动裁剪。输出是供算法评测用的候选框，其中包括低分候选。合成输入和历史 AP 分数均不能用来判断个人健康状况。

## 4. 复现实验的前提

- 参照 [数据论文](https://doi.org/10.1038/s41597-022-01328-z) 获取使用许可及原始数据。保持同一患者的图像互斥划分，准备 data1/dataset_split_patientwise_70_20_10.csv，包含 filestem、patient_id、split、fracture_visible。表头可带 UTF-8 BOM。真实清单和原始患者标识不公开。
- 按 data/{train,val}/images 与 data/{train,val}/labels 放置 PNG 与同名 TXT。每行按 class x y width height 提供归一化的 YOLO 标注。类别顺序以 [data.py](../wrist39/data.py) 为准。若采用不同划分，结果无法逐项匹配。
- COCO 初始化使用根目录 yolov8n.pt。腕部初始化需要已训练的八类模型 outputs/model_results1/YOLOv8n_Baseline_1024_Aligned/weights/best.pt。原始训练权重和逐图中间档案未包含在仓库中。由头训练、存档重放和独立推理有不同输入要求。
- [研究笔记](../wrist39/README.md) 按阶段列出原始实验。依赖时间戳目录的命令需要改为本轮前序任务实际输出的路径。耗时任务若支持 STOP 文件，会在批次或重采样边界检查，不保证立刻停止。缺少完成标记的记录不得作为完整结果。

[原始报告摘要](../evidence/sources.json) 保留汇总材料的 SHA-256，便于持有原档案时核对。[重采样摘要](../evidence/intervals.json) 来自稳定排序的患者配对重采样，不能仅凭 scores.csv 重建患者级区间。

有原始档案时，使用 `python -B -X utf8 replay.py --root <实验根目录>`，将占位符替换为同时包含 data、data1 和 outputs 的路径。该命令比对种子 0 的历史文件 weighted-0.npz，默认在 12 分钟后于批次边界停止。逐元素对比依赖一致的 CUDA 和预处理环境。公开版请直接使用 verify.py 复核汇总统计。
