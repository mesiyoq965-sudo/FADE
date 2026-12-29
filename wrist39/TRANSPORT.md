# 同次前向的邻框定位和跨位置相位

> 研究笔记。下文保留当时的实验设置。历史运行目录、逐图缓存和原始权重不随源码分发。当前版本请见[项目首页](../README.md)和[运行说明](../docs/RUN.md)。

## 预先固定的实验

本轮在读取新方法的训练成绩和验证成绩前确定以下比较。沿用已有三份几何微调权重、训练患者四折、3,986 张验证图、两种排序、P5 及六类保护。三个种子都运行相同的 [消融组](transport_model.py)，保留所有负结果。此前已看过该验证集，仍是开发实验。禁止用验证集决定强度，测试集不参与。

- 先在训练正例检查已知位移 ±0.5 和 ±1 个本层单元下的符号恢复率。诊断点不进入模型。这个指标只验证位移编码，不等价于确定真实标注方向。
- 主要方案 joint 与 single、contrast、prior、加权投票、学习邻框矩、独立分支、同宽各分支谐波、替换频域、幅值、仅用距离生成额外相位的同宽对照、两轴共享比较。三种子在原排序、稳定排序下的八类 mAP50–95 和骨折 AP50–95 都要逐次严格胜出。另报单轴、单分支、仅和相位及仅差相位。每组增量权重均为 0.5。原 NMS 只跑一次，分类分数、候选次序、P5 框和六类输出不变。
- 固定使用全部对照验证一次，按 1,218 名患者配对重抽样 2,000 次，种子 39。报告稳定排序的三种子平均差的 2.5% 和 97.5% 分位数。区间跨零的结果保留不确定判断。该轮检验第二阶段跨分支读出，与重训原主干的结论分开。

[特征与邻框](transport_features.py) · [回归](transport_model.py) · [训练](transport_train.py) · [验证](transport_eval.py)

## 追加归因约定

看到主实验中 weighted 的收益后，再对类别分数、IoU 核和 DFL 离散度三因素做全部八种组合。对三个单项撤除追加总投票质量匹配，区分“缩放整条边”和“改变邻框间的相对信任”。另外计算三因素全排列的平均边际贡献，不据此搜索最优阈值。加权头保持主实验既定的估计式。该追加结果只能作探索性分析。

## 主要发现

**保留 weighted 作为当前二阶段候选。** 同一张图的邻近检测位置确实提供了额外的定位信息。在三份既有几何权重、两种排序下，weighted 对 single、contrast、prior 的八类 mAP 和骨折 AP 都是 3/3 正差。含相位的 joint 整体也三次超过这三项基准，但骨折只赢两次。它在 mAP 和骨折上都三次输给 weighted，不能把加权邻框的收益归给第二条相位交互。单模型端到端结果仍见 [LOCALIZE.md](LOCALIZE.md)。

19 组完整验证 · 逐种子、方向与原始分数 · 2,000 次患者抽样 · 抽样 AP 存档 · 全组匹配与 21 份 GPU 复核

|方案|八类 mAP|骨折 AP|文字 AP|左右方向|上下方向|
|---|---:|---:|---:|---:|---:|
|保护单开 single|40.22464|56.37478|74.59381|—|—|
|仅内外对比 contrast|40.23079|56.39762|74.62015|51.10|50.38|
|上一轮基准 prior|40.23727|56.39762|74.67200|51.10|50.38|
|等权邻框 uniform|40.24850|56.42706|74.73238|54.98|51.78|
|加权邻框 weighted|**40.25474**|**56.44827**|**74.76107**|54.84|51.78|
|学习邻框矩 vote|40.24640|56.40881|74.73384|54.48|51.87|
|两支独立 additive|40.24599|56.40128|74.73805|54.41|51.79|
|分轴交互 joint|40.24554|56.39930|74.73645|54.46|51.75|
|等宽独立谐波 separate|40.24534|56.40102|74.73312|54.45|51.79|
|只由几何生成额外交互对照 synthetic|40.24539|56.40041|74.73412|54.51|51.79|
|共享轴参数 shared|40.24907|56.41353|74.75047|54.36|52.18|

原排序 AP50–95 与方向平衡准确率以百分数显示。只统计单开相对真值误差至少 1 像素的边，按内外两个方向分别计召回再等权平均，未移动视为未命中。表中 single 相对自己没有移动。以 prior 为原点看 weighted 的增量，骨折左右、上下方向分别为 54.82%、51.44%，对应宽高归一化 MAE 从 3.12030%、10.26310% 降至 3.10789%、10.25982%。上下边仍难预测。k=2 骨折附加量的逐边统计见 report.json 内 diagnostics.weighted 下各种子的 increment。

|配对比较|原排序 mAP 差 pp，均值 ± 样本标准差|骨折差 pp|稳定排序 mAP 患者分位区间 pp|骨折区间 pp|
|---|---:|---:|---:|---:|
|weighted − single|+0.03009 ± 0.00123|+0.07349|[+0.01607,+0.04265]|[+0.00129,+0.14180]|
|weighted − contrast|+0.02395 ± 0.00393|+0.05065|[+0.00946,+0.03577]|[−0.01494,+0.11925]|
|weighted − prior|+0.01746 ± 0.00582|+0.05065|[+0.00537,+0.02741]|[−0.01494,+0.11925]|
|joint − contrast|+0.01475 ± 0.00290|+0.00167|[+0.00154,+0.02459]|[−0.05339,+0.05359]|
|joint − weighted|−0.00920 ± 0.00664|−0.04898|[−0.01579,−0.00302]|[−0.09177,−0.00942]|
|joint − additive|−0.00045 ± 0.00073|−0.00198|[−0.00208,+0.00052]|[−0.00924,+0.00461]|

患者抽样以 1,218 名患者为单位，同一人多张图一起复制，所有方法和种子共享每次计数。先求种子平均，再报告配对差值分位数。三个种子的方向一致不能替代患者区间。重复使用验证集、多重比较和同源权重限制了外推，未查看独立测试集。P5 始终参与检测，原排序长尾五类宏平均 31.43824%，骨膜反应 33.63734%。核对每份的 51,563 条候选和 22,736 条六类锁定记录，整图回退为零。局部防冲突仍使 weighted 在三份权重上分别恢复 72、74、84 个框。

## 为什么需要第二个空间位置

[上轮实验](CARRIER.md) 发现，在同一空间位置直接相乘可能消去共同平移。令 $z_B(x)$ 是通道在法线上经 Riesz 变换后的复响应，$q_B=z_B/\sqrt{|z_B|^2+0.04}$。取实际带第一条提示的频域分支在输出投影前的响应 F，和相同 V 投影下的上下文 C。定义

$$P_B(x,t)=q_B(x+t)\overline{q_B(x)},\quad U_+=P_F P_C,\quad U_-=P_F\overline{P_C}.$$

在局部单频且相位平滑时，$z_B(x+t)\approx A_B(x+t)e^{i(\theta_B+\omega_Bt)}$，所以 $P_B$ 能去掉固定相位差，$U_\pm$ 的虚部近似与 $\sin((\omega_F\pm\omega_C)t)$ 成比例。当两支频率接近时，差相位的一阶项趋近零，符号还受两频率先后大小影响。和相位保留共同位移，超过半周期也会翻转。低振幅、纹理混合、图像边缘及尺度变化会破坏这些条件。实现对每条边沿切向取 13 个对应点，乘积先逐点、逐通道算完再平均。[已知方向、反射、相位缠绕和零支持反例](test_transport.py) 与 [局部相位相关的原始研究](https://www.cs.toronto.edu/~fleet/research/Papers/phase-corr.pdf) 界定了可解释范围。

骨折训练正例每轴 10,704 条边，每边测试四个已知位移。频域和上下文独立编码均已能接近完全恢复已知方向。三份权重下，和相位上下方向均为 100%，差相位仅 51.21%、88.87%、16.27%。左右差相位为 98.62%、82.26%、98.50%。原始检测框并没有真实标注作为参照，**准确恢复已施加的位移符号，不代表能判断标注在框的哪一侧**。差相位额外的噪声与频率相近时的数学退化相符，不能据此断言全部误差只由频率差造成。

种子 0 的 probe 与参数 · 种子 1 · 种子 2。使用 7,209 张、2,671 名训练患者四折拟合，与 2,048 张几何微调子集按患者分开。初始化检测器可能已见过这些训练图。分轴参数跨 P3 和 P4 共享，骨折训练正例中 P3 只有 199 个、P4 有 5,153 个。保留尺寸与层级作为回归控制量。

## 如何把候选几何变成修正量

一次前向在原 NMS 选中位置周围同层 5×5 网格找同类别的候选意见，排除自身和越界网格。固定原类别分数至少 0.001、相对几何框的 IoU 至少 0.5，按二者乘积稳定取前八个。邻居不必单独通过 NMS。保留原始 NMS 集合和分类，只有骨折和文字 P3/P4 算位移。采用 [Location uncertainty 论文中的多框投票思路](https://openaccess.thecvf.com/content_CVPR_2019/papers/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.pdf)，本项目用已有 DFL 分布构造离散度代理，没有增加方差预测头。

对邻居的每条边，令 $J$ 为 DFL 的离散距离，$b=\lfloor E[J]\rfloor$，$p_i$ 为同类置信度，$u_i$ 为与中心几何框的 IoU。以 $L$ 为中心宽或高，$n$ 为法向符号，得到

$$s_i^2=E[(J-b)(J-b-1)]=\operatorname{Var}(J)-\{E[J]\}(1-\{E[J]\}),$$
$$a_i=\frac{p_i\exp(-((1-u_i)/0.25)^2)}{\sqrt{0.25+s_i^2}},\quad w_i=\frac{a_i}{p_0+\sum_j a_j},\quad d_i=\operatorname{clip}\left(n\frac{b_i-b_0}{L},-0.2,0.2\right).$$

为免混淆，上式 $b_i,b_0$ 表示框边坐标，花括号表示小数部分。第一式由展开平方得到，整数 $J$ 使乘积非负，两相邻支撑点的最小方差不会被误当成额外不确定性。$p_0$ 为原候选保留一部分权重。weighted 以 $n\,\operatorname{clip}(\sum_i w_i d_i,-0.04,0.04)/2$ 为附加坐标增量，叠加在 prior 上。prior 为骨折使用旧的内外对比头、文字使用图像分轴头。没有有效票时附加量为零，局部碰撞约束前单边附加量至多为对应宽高的 2%。置信度和离散度相关，不能把 $w_i$ 解释为独立高斯测量的精确最优权重。

学习分支另以同样的 $w_i$ 构造有符号矩，实部乘 $d_i$、虚部乘 $|d_i|$ 后求和。反向运动会改变奇分量的符号。先通过加权岭回归去除已有几何与图像特征可解释的线性部分，再用稳健得分拟合，推导同 [CARRIER.md](CARRIER.md) 的局部二次近似。惩罚为 $0.25+2d/N_{\rm eff}$，位移限幅为 $\min(0.04,\sum_i w_i|d_i|)$。joint、separate、neutral、amplitude、synthetic 均为 18 维。后两组只替换交互增量，保留两个分支各自的位移编码。独立和相位、差相位及共享轴见全表。

## 三个加权因素各自做了什么

全部因子原始 AP 与 Shapley 值 · 配对分位区间 · 原始抽样 · [计算脚本](neighbor_factors.py) · 复核记录

固定前八个邻居，令 $v(S)$ 为只在最终权重中打开集合 $S$ 时的 AP。撤掉类别分数项时中心和邻居的类别权重都置 1，撤掉 IoU 或离散度因子时相应乘子置 1。邻居筛选仍使用原分数和 IoU。各项在六种加入顺序下的边际贡献取平均，即 $\phi_k=\frac{1}{6}\sum_\pi [v(S_{\pi,k}\cup\{k\})-v(S_{\pi,k})]$，其中 $S_{\pi,k}$ 为排在 $k$ 之前的因素。逐种子验证三项之和等于 weighted 减 uniform。另将撤项后的邻居权重重新调至完整方案的总和，分离相对分配和整体幅度。匹配发生在限幅前，个别候选最终修正仍会受局部约束。

|完整方案减去该项关闭组|mAP 差 pp|骨折差 pp|原排序两项胜次|稳定排序两项胜次|患者 mAP 分位区间 pp|
|---|---:|---:|---:|---:|---:|
|类别分数|+0.00473|+0.01679|3、3|3、2|[−0.00080,+0.00747]|
|IoU 核|+0.00302|+0.01309|3、3|3、3|[+0.00107,+0.00552]|
|DFL 离散度|+0.00277|+0.00660|3、3|3、3|[+0.00008,+0.00517]|
|类别分数，匹配总权重|+0.00512|+0.01871|3、3|3、3|[+0.00055,+0.00843]|
|IoU 核，匹配总权重|+0.00213|+0.00643|3、2|3、2|[+0.00021,+0.00435]|
|DFL 离散度，匹配总权重|+0.00079|+0.00213|3、1|3、1|[−0.00077,+0.00210]|

原排序 Shapley 平均 mAP 贡献按类别分数、IoU、离散度分别为 +0.00338、+0.00185、+0.00101 pp。三项合计约 +0.00624 pp，余下主要收益来自纳入邻框。撤掉 IoU 后的骨折差值区间为 [+0.00128,+0.02795] pp，匹配总权重后为 [−0.00407,+0.01942] pp。DFL 参与整体缩放有价值的迹象，仍不能确认它能在多个邻居间选出更准确的骨折框。此轮含两个重复端点，共 11×3 份结果，与主表 19×3 分列。

## 让相位学习每个邻居的可信度

[有界校正模型](transport_confidence.py) · [训练筛选](transport_screen.py) · 四折结果

额外实验保留表现最稳的加权估计，学习一个有界的分数校正。每个邻居令 $\log a_i'=\log a_i+L\tanh(h_i^\top\beta/L)$，这里 $L=\log 3$。每个非零原始权重能改为原来的三分之一至三倍。采用偶对称特征，奇相位分量按 $t/(t^2+0.1^2)$ 转换为有界斜率代理。若 $\mu=\sum_i w_i d_i$，中心位移为零，在 $\beta=0$ 处有

$$\frac{\partial\mu}{\partial\beta}=\sum_i w_i(d_i-\mu)h_i.$$

[中心差分测试](test_transport.py) 核对了该导数。在训练折对实际 0.5 倍步长应用局部稳健二阶近似，推理时再用有界权重和完整归一化。局部近似控制的是几何误差，未覆盖后续限幅、既有 prior 的全部变化和 AP 排序跳变。联合模型相对原 weighted 的折外骨折差分别为 +0.01045、+0.00715、−0.00213 pp，mAP 差分别为 +0.00206、+0.00151、−0.00288 pp。相对替换频域的同宽对照，骨折三次都下降。未通过全部对照，8×3 份训练折结果不再拿去验证。

## 本机运行与复核

[精简推理](neighbor_live.py) · [研究版推理](transport_live.py) · 144 项测试 · 精简种子 0 · 种子 1 · 种子 2

实际使用 weighted 只需既有几何模型和先前校准权重，无须加载 transport 的学习参数。它保留原网络频域与小波路径，跳过此次相位剖面、探针与候选交互回归。三组从原图重算的框、顺序、类别、分数、标签和十阈值命中与研究版逐元素相同。投票本身没有新增学习参数，仍增加计算。GPU 用于网络与特征，部分校准和局部约束在 CPU。没有测端侧时延。

程序接口为 `neighbor_live.load(parent, seed, device)` 和 `neighbor_live.predict(*loaded, images)`，parent 使用下方 axis-fit 路径，device 为 CUDA 设备。输入归一化 float32 RGB BCHW 1024 方图，输出为按图像分组的 $N\times6$ 张量，坐标为输入像素，随后是分数与类别。复核 CLI 另传 study 做逐元素校验。

下列为本轮实际 PowerShell 命令。只核查现有存档时运行开头三行和末尾两行。前序来源见 [分轴报告](AXIS.md)。重新提取时将后续目录替换为每一步打印的 Output 路径。建议顺序执行，旧的公共运行函数在 Windows 并发时可能遇到相同时间戳，遇到冲突时拒绝覆盖。本轮 seed 2 的首次研究版复跑在建目录时退出，单独重跑成功，精简版增加了种子前缀。长实验支持 --minutes 和输出目录内 STOP 文件，批次、折、实验组或重采样边界生效，重跑新建目录。无独立测试集或诊断效能结论。

```powershell

$py = 'python'
& $py -B -X utf8 -m unittest wrist39.test_wrist39 wrist39.test_rapid wrist39.test_localize wrist39.test_refine wrist39.test_signal wrist39.test_edge wrist39.test_adaptive wrist39.test_task wrist39.test_rank wrist39.test_phase wrist39.test_axis wrist39.test_carrier wrist39.test_border wrist39.test_transport -v
& $py -B -X utf8 -m wrist39.transport_features --workers 2 --seed 0 --features outputs/wrist39/task-features-1798110168525302200 --minutes 45
& $py -B -X utf8 -m wrist39.transport_features --workers 2 --seed 1 --features outputs/wrist39/task-features-1798110194496260100 --minutes 45
& $py -B -X utf8 -m wrist39.transport_features --workers 2 --seed 2 --features outputs/wrist39/task-features-1798110196069250400 --minutes 45
& $py -B -X utf8 -m wrist39.transport_train --parent outputs/wrist39/axis-fit-1798114285707059900 --features outputs/wrist39/transport-features-1798117273667673900 outputs/wrist39/transport-features-1798117300093438100 outputs/wrist39/transport-features-1798117300233438000
& $py -B -X utf8 -m wrist39.transport_eval --fit outputs/wrist39/transport-fit-1798117592157180300 --previous outputs/wrist39/axis-residual-1798114584899269700
& $py -B -X utf8 -m wrist39.transport_bootstrap --study outputs/wrist39/transport-study-1798117765544342500 --repeats 2000 --seed 39
& $py -B -X utf8 -m wrist39.transport_screen --fit outputs/wrist39/transport-fit-1798117592157180300
& $py -B -X utf8 -m wrist39.transport_live --study outputs/wrist39/transport-study-1798117765544342500 --workers 2 --seed 0 --minutes 30
& $py -B -X utf8 -m wrist39.transport_live --study outputs/wrist39/transport-study-1798117765544342500 --workers 2 --seed 1 --minutes 30
& $py -B -X utf8 -m wrist39.transport_live --study outputs/wrist39/transport-study-1798117765544342500 --workers 2 --seed 2 --minutes 30
& $py -B -X utf8 -m wrist39.neighbor_factors --study outputs/wrist39/transport-study-1798117765544342500
& $py -B -X utf8 -m wrist39.neighbor_bootstrap --factors outputs/wrist39/neighbor-factors-1798118205349922700 --repeats 2000 --seed 39
& $py -B -X utf8 -m wrist39.neighbor_live --study outputs/wrist39/transport-study-1798117765544342500 --parent outputs/wrist39/axis-fit-1798114285707059900 --workers 0 --seed 0 --minutes 30
& $py -B -X utf8 -m wrist39.neighbor_live --study outputs/wrist39/transport-study-1798117765544342500 --parent outputs/wrist39/axis-fit-1798114285707059900 --workers 0 --seed 1 --minutes 30
& $py -B -X utf8 -m wrist39.neighbor_live --study outputs/wrist39/transport-study-1798117765544342500 --parent outputs/wrist39/axis-fit-1798114285707059900 --workers 0 --seed 2 --minutes 30
& $py -B -X utf8 -m wrist39.transport_audit --study outputs/wrist39/transport-study-1798117765544342500 --bootstrap outputs/wrist39/transport-bootstrap-1798117816161901700 --live outputs/wrist39/transport-live-1798117829962336000 outputs/wrist39/transport-live-1798117829966987700 outputs/wrist39/transport-live-1798117872448510400
& $py -B -X utf8 -m wrist39.neighbor_audit --factors outputs/wrist39/neighbor-factors-1798118205349922700 --bootstrap outputs/wrist39/neighbor-bootstrap-1798118288296316800 --screen outputs/wrist39/transport-screen-1798117814476962400 --live outputs/wrist39/neighbor-live-s0-1798118100306888800 outputs/wrist39/neighbor-live-s1-1798118115760874800 outputs/wrist39/neighbor-live-s2-1798118116723920000
```
