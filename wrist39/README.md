# 实验路线

[返回项目首页](../README.md)　·　[运行环境和输入约定](../docs/RUN.md)

从早期 FADE XRay 第 39 版的特征增强实验开始，后续实现独立为 wrist39 包。研究中逐步拆分特征增强、定位微调和校准。各阶段模型独立比较。旧版脚本中对第三方库源码的覆盖操作已经移除。

| 阶段 | 设计与核验 | 实验结果 |
|---|---|---|
| 特征增强 | [几何采样与频域](MATH.md)、[模块干预](MODULES.md)、[信号通路](SIGNALS.md) | [首次冻结实验](RESULTS.md)、[快速筛查](RAPID.md) |
| 定位与保护 | [三尺度微调](LOCALIZE.md)、[低频类核查](EDGE.md)、[自适应连接](ADAPTIVE.md) | [逐种子指标](../evidence/scores.csv) |
| 四边校准 | [任务目标](TASK.md)、[排序](RANK.md)、[相位](PHASE.md)、[分轴](AXIS.md) | [分轴对照](../evidence/axis-residual.md) |
| 邻框比较 | [载波](CARRIER.md)、[边界](BORDER.md)、[邻框投票](TRANSPORT.md) | [19 组验证](../evidence/transport-study.md) |
| 精度诊断 | [检测头内相位](INNER.md)、[局部回归](PATCH.md) | [归因](../evidence/inner-attribution.md)、[局部回归](../evidence/patch-report.md)、[曲线](../evidence/curve-report.md) |
| 最新筛查 | [跨位置相位](LAG.md)、[拟合](patch_lag.py)、[评估](patch_lag_eval.py)、[重抽样实现](patch_lag_boot.py) | [四折结果](../evidence/lag-report.md) |

历史笔记对应原始训练环境，包含当时的运行参数和本地输出目录名。未完整落盘的最后一轮 lag 重采样没有纳入结论。不要把训练折上的结果与开发验证集结果混用。
