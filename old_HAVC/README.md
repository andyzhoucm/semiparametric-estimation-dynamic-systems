# BESTEST Air：七维线性参数识别的完整交接

这是参数估计实验，不是温度预测。先读本文件，再读 `../new_HAVC/README.md`。Stage 1 校准参考参数，Stage 2 在默认控制自然轨迹上识别参数。参考值只用于最终评价，不能用于训练、选择 epoch 或选择迭代。

## 模型与单位

`dY = [β Q + Σ(j=1..6) θ_j X_j + g(Z)]dt`，参数顺序为 `beta_Q,theta_1,...,theta_6`，单位 K/J；时间用秒。Y 是室内温度（K），`Q = flow_kg_s * 1006 * (Tsup_K-Y)`（W）。X_j 是 Q 在过去 `[0,1],[1,2],[2,5],[5,10],[10,20],[20,30]` 分钟窗口内的平均值（W），不是窗口总能量。本实验不是四参数 Gamma kernel 模型。

## Simulator 和安装

使用 BOPTEST **v0.9.0 bestest_air** 案例： https://github.com/ibpsa/project1-boptest/tree/v0.9.0 。上游源码提交 `9b1610bf7a108826bb3d22c72bffd2d71d7bb0a9`。下载 `testcases/bestest_air/models/wrapped.fmu`，期望 SHA-256：

```
158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a
```

`simulator_provenance.json` 保存实际运行的 FMU 元数据、变量和天气/日程资源校验值。不能使用原安装目录 README 介绍的 `multizone_office_complex_air`：它不是本实验案例。

采集直接调用 PyFMI，无需 BOPTEST HTTP 服务。Linux x86_64 安装 conda-forge `pyfmi=2.14.1`（含 FMI Library）、numpy/pandas/scipy/matplotlib；训练环境再安装 `code/requirements.txt` 及支持 A800 的 CUDA PyTorch。此 FMU 为 JModelica FMI 2.0 co-simulation，`needsExecutionTool=false`，不需要调用 Spawn 服务。每个采集 worker 为单独进程；FMU 不支持同进程多实例和状态序列化。FMU 二进制、原始数据不在 Git，需下载或从原机传输。

```bash
cd old_HAVC/code
export HVAC_SIM_PYTHON=/absolute/path/to/pyfmi-env/bin/python
export HVAC_DML_PYTHON=/absolute/path/to/torch-env/bin/python
python configure.py --fmu /absolute/path/to/bestest_air/models/wrapped.fmu --device cuda
python check_simulator.py /absolute/path/to/bestest_air/models/wrapped.fmu
```

以上只配置和核验，不运行模拟。后续命令均在 `old_HAVC/code` 执行。两个 runtime wrapper 已移除原机 Python/动态库绝对路径；若系统需要特定共享库，用该 PyFMI 环境的标准激活/LD_LIBRARY_PATH 配置。不要复制原机 runtime_compat 绝对路径。

## 实际 FMU 读写与送风温度

映射实现：`code/src/simulator/boptest.py` 的 SIGNALS/COMMANDS。

| 量 | FMU 变量 |
|---|---|
| 室内温度 | `zon_reaTRooAir_y` |
| 实际流量 | `fcu_reaFloSup_y` |
| 送风端口焓 | `mod.fcu.supplyAir.h_outflow` |
| 送风端口含湿量 | `mod.fcu.supplyAir.Xi_outflow[1]` |
| 风机控制/激活 | `fcu_oveFan_u` / `fcu_oveFan_activate` |
| 送风温度控制/激活 | `fcu_oveTSup_u` / `fcu_oveTSup_activate` |

实际送风温度重建：`Tsup = 273.15 + (h-x*2501014.5)/[(1-x)*1006+x*1860]`，见 `features/thermal_input.py`。不能拿设定温度代替实际送风温度；采集器核对送风跟踪、回风与室温、端口焓平衡。

## Stage 1：A/B 数据生成

三个 seed 分别使用 `code/configs/seed<seed>/reference10_config.json`，每个有10种分散在日内不同时刻的已筛选环境，确切日期/时刻/风机/温度以配置为准。不要重新只挑上午9点，也不要把配置顶层默认 dose 当成覆盖了环境内的 dose。

每环境 `t0=(day_of_year-1)*86400+t0_hour*3600`。A、B 独立加载同一个 FMU，从 `t0-60min-3days` 开始默认控制预热3天（通信步300s），记录 `[-60,+90]` 分钟（相对 t0），通信/观测步5s。

B 始终默认 thermostat。A 对六个窗口 `[a,b]` 分别在 `[-b,-a]` 分钟打开风机和送风温度 override，pulse结束释放；其他时刻默认控制。每窗口四种剂量，每设计重复两次：每环境48对、每seed十环境480对/960臂。

天气、occupancy、照明、插座日程完全一致；程序逐点检查外生Z、pulse前全部FMU states和原始输出。是相同初始化与预热的确定性重放核对，不是保存/恢复FMU序列化状态。切换保留左右极限；供暖、控制读回、热力学平衡或配对核验失败会停止。重复的确定性轨迹不会当成新的独立样本。

入口：`code/run_stage1_full.py` → `src.stage1.collect` → `src.simulator.boptest.simulate`。原始左右端数据、pair审计、environment、manifest分别保存，之后压缩归档。

## Stage 1：参考 theta 的估计方法

每个30s区间构造 `y_i = ΔY_A-ΔY_B`，`D_i=∫[Q_A-Q_B,X1_A-X1_B,...,X6_A-X6_B]dt`。5s网格之间做分段线性Q重建，以一阶/二阶原函数解析计算Q及历史均值的时间积分（`features/distributed_lag.py`）。这不是30s左Euler，也不是Simulator连续真路径的精确积分。

在每环境相对t0的 `[-30,+30)` 分钟拟合。先将重复重放按cell/time平均，再用**无截距七维SVD OLS**最小化 `Σ(y_i-D_i theta)^2`。见 `stage1/full_analysis.fit_frame` 和 `stage1/estimator.fit`；这是线性参考拟合，不需要 nonlinear optimizer。按窗口×dose cell计算cluster稳健协方差，保存设计秩、Gram特征值/条件数、leave-dose/window误差、跨日期验证与残差诊断。

最后对十环境theta等权平均，按Simulator日期进行10,000次block bootstrap；输出 `results/reference_candidate.json`，逐环境theta和跨环境SD分别在 `tables/theta_by_environment.csv`、`tables/reference_estimate.csv`。

归档参考状态仍为 **awaiting_review**。它是模型/干预设计下的校准参考或pseudo-true candidate，不是已验证的物理真值。相同外部Z不保证干预后内部墙体传热完全抵消；必须根据跨环境稳定性与残差诊断判断适用性。不得静默将candidate改成physical truth。

已有每seed参考已保存在 `code/configs/seed<seed>/reference_candidate.json`，运行configure.py后复制到 `code/runs/linear7_seed<seed>_reference10/results/reference_candidate.json` 供历史评价入口读取。正常Stage 2直接复用，无需重跑Stage 1。确需重采集时选择新run ID：

```bash
bash run_runtime.sh -u run_stage1_full.py --run stage1_replay_20261130 \
  --config configs/seed20261130/reference10_config.json --jobs 4
# 已采集完只重新分析：同一 --run，增加 --analyze-only
```

不要将复跑结果覆盖归档参考来改变既有表。

## Stage 2：自然数据生成、积分和fold

| seed | 连续记录的年内日 | 供暖筛选后30s行数 |
|---|---|---:|
| 20261130 | 17–23 | 7683 |
| 20261201 | 42–48 | 7410 |
| 20261202 | 350–356 | 3253 |

每seed独立初始化、预热3天，然后**连续**默认控制记录7天，无人为干预，5s观测。`continuous.json`是连续采集配置，`data.json`是按日分区配置。`stage2.seven_days.collect(seed)`调用`stage2.generate`采集后拆为日文件。seed不是物理模型的噪声开关；FMU和天气年确定性且共同使用。

每天首30min不进入评分，避免滑窗跨日重用。识别区间30s；D使用分段线性Q路径及六个滑窗均值的解析时间积分，与Stage 1同定义。`observations.csv.gz`为5s观测，`intervals.csv.gz`为`Q_J,X1_J,...,X6_J,delta_Y_K,start_s,end_s,z*`。单臂自然数据绝不能使用配对差分feature。

供暖筛选：区间及过去30min均无设备制冷功率超容差或负Q，本区间平均Q≥1W；见`generate.py`的`active_heating/no_cooling_with_history`，不是只按温度或仅删除当刻制冷点。

外折日索引modulo4，再合并 `[0,2]` 和 `[1,3]`，即交替天4/3分组。训练侧最早一天完整用作validation，其余作train并加1小时purge；held score不进入训练或选epoch。**旧实验的建筑状态跨日连续，所以按天分折不等于独立物理轨迹。** 不能用iid理论保证解释这些实验。

只生成Stage 2数据：

```bash
python prepare_old_suite.py
bash run_runtime.sh -c 'from src.stage2.seven_days import collect; collect(20261130)'
bash run_runtime.sh -c 'from src.stage2.seven_days import collect; collect(20261201)'
bash run_runtime.sh -c 'from src.stage2.seven_days import collect; collect(20261202)'
```

不要直接执行历史`src.stage2.seven_days.main()`：它会另起Stage 1和全部训练。这里提供的是分步入口。

## Stage 2：三种识别方法及命令

记`y=ΔY,D=∫[Q,X1,...,X6]dt`。Z只含室外温度、GHI/直射/散射、室外RH、人数、照明、插座及日/年周期，不输入室内Y。dense nuisance输入包含过去30min每30s外生历史及区间末端点；这是完整区间特征，不能声称仅左端适应的filtration。

**迭代DML**：先每折训练`G=E[D|Z]`。attention和boosted-tree由训练侧validation选优，不如均值则退回训练均值。共享head结构见`g_only.make_network`，不是后来独立head实验。固定G后，每轮每折冷启动训练`epsilon_theta=E[y-D theta|Z]`。`A=G-D,r=y-D theta-epsilon`，score=`Σw A r`，matrix=`Σw A A'`，ridge=`30²/N`，`theta -= solve(matrix+ridge*I,score)`。折等权、折内均匀。theta零初值，最多30轮，三轮score不改善早停；选最低score轮的**输入theta**。详细设置在每seed g.json/dml.json：AdamW lr0.00015、weight decay0.001、batch256、最多20epoch、patience5。

```bash
# 第一个seed，另外两个只替换seed；在目标服务器执行
bash run_dml_runtime.sh -m src.stage2.g_only --run linear7_seed20261130 \
  --label g_dense30 --config configs/seed20261130/g.json
bash run_dml_runtime.sh -m src.stage2.cold_refit --run linear7_seed20261130 \
  --label fixedg_dense30 --config configs/seed20261130/dml.json \
  --fixed-g runs/linear7_seed20261130/results/nuisance/g_dense30
```

**2018一步DML**：Chernozhukov et al. (2018), https://doi.org/10.1111/ectj.12097 ，PLR partialling-out eq.(4.4)。用户选的是`ell=E[y|Z],m=E[D|Z]`构造；论文还讨论其他score，不能说只有这一种。本表实际复用迭代版同一份G作m，额外训练ell（同折、同验证划分），对`y-ell`关于`D-m`做一次无ridge加权最小二乘，零外层迭代。不是后来的预算诊断`plr2018_budget`。三seed的迭代版都完成后：

```bash
bash run_dml_runtime.sh -m src.stage2.plr2018
```

**Neural ODE trajectory MSE**：联合估计七维theta和12输入128-128 GELU MLP背景漂移。300s非重叠shooting，5s Heun（显式梯形）delay-state积分；初始Y和30min历史Q用观测，之后Q由积分状态Y、实际流量/送风温度重新计算。不是观测导数回归。theta零初始、以1e-6缩放，最多150epoch、validation patience20，以轨迹MSE选checkpoint。源`neural_ode.py`保留CUDA实现。

```bash
bash run_dml_runtime.sh -m src.stage2.neural_ode --run linear7_seed20261130 \
  --config configs/seed20261130/g.json --epochs 150
```

## 最终指标与原结果定位

`error_pct=100*||theta_hat-theta_ref(seed)||₂/||theta_ref(seed)||₂`，SD为三个误差的样本SD（ddof=1），单位百分点，不是theta标准误。

| Seed | 2018一步DML | 迭代DML | Neural ODE MSE |
|---|---:|---:|---:|
| 20261130 | 59.38% | 8.37% | 76.24% |
| 20261201 | 56.11% | 15.77% | 76.84% |
| 20261202 | 9.64% | 10.49% | 91.80% |
| 均值±样本SD | 41.71%±27.82pp | 11.54%±3.81pp | 81.63%±8.81pp |

只存最终指标`results/final_metrics.csv`。原机来源为`HVAC/new experiment/runs/linear7_seed<seed>/results/fits/{plr2018,fixedg_dense30,neural_ode}/fit.json`，参考为对应`_reference10/results/reference_candidate.json`。第三组迭代DML达到30轮上限，不可说全部早停收敛。三个seed共享确定性Simulator与天气年；不能声称完全独立外部环境。

此移植不包含原始数据或checkpoint，目标机必须传输原数据或按步骤重新采集。参考JSON是复用评价所需的紧凑最终参数，不是原始轨迹。不要提交新的`runs`训练产物。
