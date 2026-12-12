# 待补实验 · v1

安装与自检见 [根 README](../../README.md)。新模拟、拟合及评估用 `dml-train`，仅 FMU 采集使用 `dml-fmu`。运行命令见 [服务器指令](../pending/SERVER_PROMPT.md)。

完整服务器任务见 [SERVER_PROMPT.md](SERVER_PROMPT.md)。本目录用于新实验，不会读取旧标量模拟的结果。主比较按相同 DGP、相同轨迹、相同外层评估折进行。不要将旧 R50 的误差和这里的输出拼成同一张表。

## 常用命令

在仓库根目录运行。用独立目录保存输出。

```bash
python experiments/pending/check.py
python experiments/pending/run.py smoke --out "$HOME/dml_check" --reps 1 --steps 5 --epochs 2
bash experiments/pending/suite.sh "$HOME/dynamic_dml_pending_v1/sde" 4
# 仅运行一组或断点续跑
python experiments/pending/run.py scalar --out "$HOME/dynamic_dml_pending_v1/sde" --reps 50 --workers 4
```

单独调用默认 30 次，suite.sh 按下表指定。每个设定限制 1–100 次。已完成的 cell 按编号跳过，提高 reps 只补缺少的编号，降低 reps 不会删除或忽略原目录中已有结果。--retry 重做记录了异常的整组配对估计。修改源代码、轮次、训练预算等必须换输出目录。日志中的空列表表示该次没有方法抛出异常，仍需检查 solver_success。数值检查及模拟只依赖 NumPy、SciPy、pandas、Matplotlib、scikit-learn。CPU MLP 由 sklearn 实现。

| 实验 | 设计 | 每设定重复 |
|---|---|---:|
| scalar | 1、2 维 Z，N=2000、5000、10000、20000 | 50 |
| hybrid | Michaelis–Menten A/B/C，N=10000，ρ=0、.5、.8、.95、.99 | 20 |
| initial | scalar2、mmB，N=5000，δ 从 −.6 至 .6，每次 .2 | 20 |
| stepsize | scalar2，N=5000、10000、20000，α=.25、.30、.34、.36、.40、.50 | 10 |
| horizon | scalar2，四档 N，固定总观测时长 Nh=20 | 10 |

## 统计设计

- 观测步长 h=.01(N/2000)^(-α)，默认 α=.34。每次 5 条独立轨迹，各 N/5 个增量。内部积分步长 h/10，预热 20，响应噪声系数 .1。按照相同 rep 配对，跨场景共用随机数，独立测试路径单独生成。scalar2 延用原漂移和外部动力学，重新生成样本。scalar1 同时移除 g 和 D 条件中心中的 Z2。
- 饱和模型漂移为 −θ₁Y+θ₂D/(θ₃+D)+g(Z)，真值 (1,2,.5)。D=exp(ρZ₁+√(1−ρ²)U)，独立同分布的平滑高斯外部过程。A 为 .5sin(Z₁)，B 加 .3tanh(Z₂)，C 为 .5sin(Z₁Z₂)+.3tanh(Z₃+Z₄)+.2Z₅Z₆。记录 OOF 残差梯度 Gram 的最小特征值。这是估计诊断，受学习误差影响，不能直接当总体识别强度。
- 每折顺序轮换 1 条评估、1 条 pilot、1 条验证、2 条训练。迭代法预留同一 pilot 折，默认初值 1.2 或 (.8,1.4,.8)。两支 64×64 tanh MLP 独立冷启动，训练集标准化、验证轨迹早停。迭代过程中全样本参数会反馈到新标签。不得宣称每轮迭代参数与评估轨迹独立。
- 比较包括 oracle（已知 g）、physics（忽略 g）、LDML（样条 pilot、冻结两支网络）、未加权 series SMD、标量可分离残差化、局部线性 Profile NLS（一维）、带 .95 收缩的样条回代 Profile NLS（二维）、joint_nn（饱和模型，单隐藏层联合拟合增量漂移，100 次目标函数评估上限）。这些是针对 Euler 数据的改编，未照搬原论文的独立样本推断。参考 [Li & Nie](https://pmc.ncbi.nlm.nih.gov/articles/PMC2679946/)、[Zhou et al.](https://www.sciencedirect.com/science/article/pii/S122631921600017X)、[Ai & Chen](https://doi.org/10.1111/1468-0262.00470)、[LDML](https://jmlr.org/papers/v25/23-0661.html)。尚未核对 Shan & Liu 全文，暂不列作已实现的文献复现。
- 初值组使用 (1+δ)θ₀，仅作机制分析。相同起点和第一轮网络下比较冻结求解、1/2/5/10 次更新。保留所有边界、异常与优化预算耗尽记录。终止轮固定，不用真值或历史最小分数选轮。
- 每次输出 cell*.json。汇总 estimates.csv、summary.csv、failures.csv、iterations.csv、terminal.csv、quantiles.csv、PDF；标量多次重复另有 w2.csv。每个参数单独报告，图中 pooled RMSE 为分量等权。预测指标为单独测试轨迹上的漂移和单步增量误差，统一用给定参数后再拟合的随机 Fourier 特征岭回归背景，oracle 使用已知 g。不能解读成各网络原生的轨迹预测精度。
- 令 V=ΔY/h，r、J 分别为 V−f 和 ∇f 经 OOF 残差化的值。记录 h²‖mean(rJ)‖ 和 √(Nh)‖mean(rJ)‖。迭代矩阵在归一化尺度加 I/N。默认有界投影并记录 clipped。SE 用 M=mean(JJᵀ) 和逐增量 score 外积的 sandwich 近似，省略余项及长程协方差；只对迭代法做探索性覆盖率诊断。报告 MC 精度，R=50 时 95% 覆盖率附近的 MC 标准误约 3.1 个百分点。固定时长和强重叠场景是压力测试。
- 可用 --cmix 传入有依据的正混合常数，按 main.tex 计算 T_N，并用 --unbounded 关闭标量迭代的投影。例子为 `python experiments/pending/run.py scalar --out "$HOME/dml_theory" --workers 4 --reps 20 --cmix "$C_MIX" --unbounded`。只有迭代法关闭投影，其余估计器仍有界。未核实常数时仅报告固定步数结果。

## HVAC 新比较

由 hvac.py 调用原工程采集和五秒左端点重构。所有方法使用相同自然供暖数据。外部历史仅取 −1800、−600、0 秒，单步与迭代 MLP 共用梯度预测、特征、验证划分和训练预算。训练前不读取参考参数。候选误差只在 evaluate 时计算。

| 方法 | 定义 |
|---|---|
| physics_ols | 七项物理回归，无截距、无背景 |
| spline_profile | 同时投影掉外部变量加性三次样条和截距的加权最小二乘 |
| rf_plr | 随机森林交叉拟合残差化 |
| boost_plr | 直方图梯度提升交叉拟合残差化 |
| mlp_plr | 神经网络单步残差化 |
| mlp_iterative | 同一梯度网络，逐轮重拟合响应残差，固定 10 次更新 |
| neural_ode | 原 300 秒 Heun shooting，最多 300 epochs，检查最佳轮是否接近预算上限 |

RF、Boost 和 MLP 是 PLR 的三个学习器版本。新 MLP 实验与归档 Transformer 结果分开。测试自然日为第 8、9 天。另在未参与拟合和校准的第 349–363 天中按固定顺序选前三个通过物理筛查的清晨做 A/B，六窗口、四剂量，每格一次。共用实测输入和滞后特征，对 A/B 温度增量差和累计差打分，非闭环 rollout。自然日预测采用统一重拟合的提升树背景。参考值仍为 awaiting_review，五组仅报告描述性统计。

原始采集在外部工作区 code/runs，新增估计、测试集与汇总在 pending/。collect 会跳过有完成标记的阶段。部分写入的 FMU 目录须先隔离再重试，不要删除旧实验。若只有 PyFMI 环境可用，可先完成采集，后用单独环境训练。详见服务器指令。
