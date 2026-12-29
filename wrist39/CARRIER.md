# 保留正负号的跨分支相位交互

> 研究笔记。下文保留当时的实验设置。历史运行目录、逐图缓存和原始权重不随源码分发。当前版本请见[项目首页](../README.md)和[运行说明](../docs/RUN.md)。

## 本轮的实验约定

在本轮计算验证指标前写下以下判断条件。已看过同一验证集的往轮结果，本轮仍是开发实验。前一轮见 [AXIS.md](AXIS.md)。所有方法固定 P5、分类分数、候选顺序与 NMS，长尾五类和骨膜反应逐候选框及十档 TP 必须相同。仅在 P3/P4 上更新骨折和文字框。用训练患者四折折外预测拟合第二级权重，验证集不参与系数拟合，测试集不打开。此前初始化检测器可能见过这些训练图。

1. 三个几何权重种子、原排序和同分稳定排序下，相位联合头 joint 的八类 mAP50–95 与骨折 AP50–95 均须逐次严格超过 single、contrast、prior、additive、separate、neutral、amplitude。prior 对应上轮 routed_image，已包含骨折内外对比和文字图像头。另报单独频域、上下文和交互的表现。方向平衡准确率只能辅助诊断。
2. 固定系数 0.25 的 full 中一次仅撤掉一项，其他系数不变。另在非负系数 stack 中保留其余已学权重再单项撤掉。九项各自都要在两种方案中逐种子、两种排序同时提升 mAP 和骨折 AP，才称所有读出均有一致增益。被置零、持平、只提高文字一律不算。冻结上游的读出试验不能证明移除上游再训练的因果收益。
3. 以患者为单位做 2,000 次配对重抽样，随机种子 39，三份权重共享同一组抽样。报告稳定排序下差值的 2.5%、50%、97.5% 分位数。区间跨零保留不确定判断。验证集复用、种子少、未做多重检验校正，禁止据此推断临床有效性或独立测试集显著性。

[特征](carrier_features.py) · [拟合与消融组成](carrier_model.py) · [患者折外训练](carrier_train.py) · [验证约束](carrier_eval.py)

## 实测结论

自适应融合的整体 mAP 在三个种子都高于单开、仅内外对比。但和仅对比相比，骨折 AP 只赢一次，均值低 0.01669 个百分点。撤掉相位乘积后骨折 AP 三次都更好。**本轮保留 prior 作为更稳妥的比较起点。相位交互的独立增益没有通过检验。**

31 组全部指标 · 逐类 AP、方向和碰撞记录 · 患者级抽样 · 原始配对结果 · 复核日志 · [边界位置排序与误差来源](BORDER.md)

|校准增量方案|八类 mAP|骨折 AP|文字 AP|相对 prior 的八类差值 pp|
|---|---:|---:|---:|---:|
|保护单开 single|40.22464|56.37478|74.59381|−0.01263|
|仅内外对比 contrast|40.23079|56.39762|74.62015|−0.00648|
|前次无新增相位方案 prior|40.23727|56.39762|74.67200|0|
|相加 additive|40.24097|56.37691|74.72227|+0.00369|
|独立谐波 separate|40.23618|56.34498|74.71590|−0.00109|
|替换频域 neutral|40.23604|56.33681|74.72292|−0.00124|
|仅幅值 amplitude|40.23731|56.37892|74.69099|+0.00004|
|相位交互 joint|40.23741|56.32654|74.74417|+0.00014|
|固定九项 full|40.22627|56.28275|74.69887|−0.01100|
|学习九项权重 stack|40.24200|56.38093|74.72649|+0.00472|
|学习后撤掉交互 stack_drop_cross|40.24254|56.39265|74.71911|+0.00527|

均为原排序 AP50–95 百分数，三种子等权平均。每个实验复用三份既有 P3/P4 几何微调权重及其原始候选。每份权重的几何微调使用 2,048 张，随后由与该阶段患者互斥的 7,209 张训练图、2,671 名患者拟合读出头。验证集 3,986 张、1,218 人，检测器前向和正交响应提取在本机 GPU，回归拟合、排名和重采样在 CPU。未重训主干，未在 Jetson 测速。

### 如何区分相位信息与滤波收益

[实际频域实现](blocks.py) 使用的未提示增益是

$$g_\omega=M_\omega\,\sigma\left(\frac{\operatorname{Re}(Q_\omega\bar K_\omega)}{T\sqrt{(|Q_\omega|^2+10^{-5})(|K_\omega|^2+10^{-5})}}\right),\qquad F_0=\mathcal F^{-1}(gV).$$

在有限数值、正温度和正掩膜下，$g>0$。在 $V\bar C\ne 0$ 处，$\arg(gV\bar C)=\arg(V\bar C)$。因此单个频点没有新增相位差。局部相位涉及不同频点的复数和，权重变化能改变其方向。例如 $1+i$ 与 $1+0.3i$。空间提示与通道投影也能影响局部结果，结论仅限未提示、投影前的单频乘法。[实际算子反例测试](test_border.py) 同时检查两种情形。局部加权相位与位移的联系参考 [Fleet 的局部相位相关工作](https://www.cs.toronto.edu/~fleet/research/Papers/phase-corr.pdf)，该工作研究双目视差，不能推断这里的框回归收益。

取 1×1 输出投影前的实际带提示张量 $F$，单独记录 $F-F_0$。用相同的 $W_V$ 映射上下文、Haar 相对输入的变化、几何采样相对输入的变化、多尺度增量、相对均匀融合的增量和能量加权相对 $0.5Y$ 的增量。与输入 $V$、未提示 $F_0$、提示增量共九个来源。full 里去掉原始 V 对照，再添加交互。所有读出共享上游特征，撤掉其中一项并不清除该信息在别处的传播。

对每通道先做频带响应和二维 Riesz 变换，再沿边界 13 个位置平均实部和法向奇分量，得到 $z=E+i\,n^\top R$。使用 $q=z/\sqrt{|z|^2+0.04}$ 降低弱响应的影响。对每组频域和上下文分量 $f,c$ 使用 $f\bar c$ 和 $fc$ 的实虚部。若 $f,c$ 同时旋转 $\theta$，前者不变，后者旋转 $2\theta$。二者有不同的方向信息，后者也会带来周期歧义。独立谐波 $f^2,c^2$、未滤波对照和纯幅值组保持相同输入宽度。P3、P4 分别用 16、32 个通道，两类和左右、上下分轴独立。

### 训练目标与假设

设 $e$ 为对应宽或高归一化的外向坐标误差，$p_i\propto\sqrt{\mathrm{conf}_i}$，$\tau=\max(0.005,\operatorname{median}|e|)$。令 $\psi(e)=e/\sqrt{e^2+\tau^2}$，$\kappa=\sum_i p_i\psi'(e_i)$。对标准化裁切后的特征 $Z$，以含截距的 $X$ 控制原有边长、分数、层级、几何变化、局部特征、梯度、对比与定位不确定性。求带 0.03 斜率惩罚的加权岭回归投影 $P$，令 $H=Z-XP$。存在正则，故不能声称严格正交。

将每例曲率近似为同组平均值，最小化局部二次近似得到

$$\beta=(H^\top WH+\lambda I)^{-1}H^\top W\psi(e)/\kappa,\qquad W=\operatorname{diag}(p),\quad\lambda=0.18+2d\sum_i p_i^2.$$

$d$ 是该项宽度。每项限幅至 0.04 后还原坐标符号。训练目标以几何框为原点，增量叠加到 prior，二者存在误差基准差异。投影只能去掉近似线性可预测部分。该推导不保证 AP 上升。

第二级以已有 prior 修正后误差 $u$ 和折外增量矩阵 $D$ 求解

$$\min_{0\le a\le1}\sum_i p_i\,\tau\left(\sqrt{\tau^2+(u_i-D_i a)^2}-\tau\right)+\tfrac12\sum_j\lambda_j a_j^2.$$

按类和轴拟合，$\lambda_j=0.15\sum_i p_iD_{ij}^2+10^{-10}$。标量损失二阶导不超过 1，故可用 $D^\top WD+\operatorname{diag}(\lambda)$ 的迹给出梯度 Lipschitz 上界。投影梯度走 120 步并检查目标不增。约束针对定位损失，无法保证十个 IoU 阈值的排序 AP。stack 在拟合权重所用训练折上的表现包含元模型拟合，不能视为完全折外评估。

### 稳定性与归因

- stack 相对 single 的原排序 mAP 为 +0.01735 ± 0.00513 pp，相对 contrast 为 +0.01121 ± 0.00246 pp，均 3/3。± 是配对差的样本标准差。对 prior 仅 2/3。患者重采样中前两项的稳定排序 95% 分位区间分别为 [+0.00613,+0.02754] 和 [−0.00037,+0.02070] pp。相对仅对比的区间仍跨零。
- joint 相对 additive 骨折 AP 三次都低。稳定排序患者抽样的骨折差值分位区间为 [−0.08906,−0.01056] pp。相位乘积对该目标有明确的负面迹象。
- stack 撤掉未提示 FFT 读出时，mAP 与骨折 AP 在两种排序下均三次下降，原排序平均贡献分别为 +0.00322、+0.00306 pp。看到结果后追加重抽样，两项区间分别为 [−0.00129,+0.00657]、[−0.01353,+0.01938] pp。这个线索值得复验，仍有抽样不确定性。九项中没有一项同时通过固定和自适应两套严格检验。
- 五类长尾宏平均保持 31.43824%，骨膜反应保持 33.63734%。每份输出均核对 51,563 条候选中六类共 22,736 个框、分数、类别、十个 TP 标志以及 P5 框。整图回退为零，局部重叠约束仍能收缩或恢复个别框。保护机制不改善受保护类别的漏检。

## 复现

三份拟合权重清单 · 训练参数 · GPU 0 · GPU 1 · GPU 2 · 测试日志。编号指随机种子，使用同一块本机 GPU。先前依赖见 [AXIS.md](AXIS.md)。下列命令引用实际产物，单独复核用前两行和最后一行。重跑会创建独立的时间戳目录，后续命令把旧路径换成对应阶段打印的 Output 路径。计时任务支持 --minutes 和在输出目录创建 STOP 文件，批次、折、实验组或重采样边界生效。中断结果不标记完成，重跑保留旧目录。

```powershell

$py = 'python'
& $py -B -X utf8 -m wrist39.carrier_features --workers 2 --seed 0 --features outputs/wrist39/task-features-1798110168525302200 --minutes 45
& $py -B -X utf8 -m wrist39.carrier_features --workers 2 --seed 1 --features outputs/wrist39/task-features-1798110194496260100 --minutes 45
& $py -B -X utf8 -m wrist39.carrier_features --workers 2 --seed 2 --features outputs/wrist39/task-features-1798110196069250400 --minutes 45
& $py -B -X utf8 -m wrist39.carrier_train --parent outputs/wrist39/axis-fit-1798114285707059900 --features outputs/wrist39/carrier-features-1798115553703119900 outputs/wrist39/carrier-features-1798115566985962300 outputs/wrist39/carrier-features-1798115572620106700
& $py -B -X utf8 -m wrist39.carrier_eval --fit outputs/wrist39/carrier-fit-1798115952785150400 --previous outputs/wrist39/axis-residual-1798114584899269700
& $py -B -X utf8 -m wrist39.carrier_bootstrap --study outputs/wrist39/carrier-study-1798116137621073700 --repeats 2000 --seed 39
& $py -B -X utf8 -m wrist39.carrier_live --study outputs/wrist39/carrier-study-1798116137621073700 --workers 2 --seed 0 --minutes 30
& $py -B -X utf8 -m wrist39.carrier_live --study outputs/wrist39/carrier-study-1798116137621073700 --workers 2 --seed 1 --minutes 30
& $py -B -X utf8 -m wrist39.carrier_live --study outputs/wrist39/carrier-study-1798116137621073700 --workers 2 --seed 2 --minutes 30
& $py -B -X utf8 -m wrist39.carrier_audit --study outputs/wrist39/carrier-study-1798116137621073700 --bootstrap outputs/wrist39/carrier-bootstrap-1798116208379485500 --live outputs/wrist39/carrier-live-1798116213710857800 outputs/wrist39/carrier-live-1798116213686720100 outputs/wrist39/carrier-live-1798116213698721500
```

[在线推理入口](carrier_live.py) 使用 load(study, seed, device) 和 predict(*loaded, images, arms=("stack",))，输入为 1024 像素、归一化 BCHW 批次。该入口为研究复核计算多组特征，未声称推理加速。
