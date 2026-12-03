# 待执行：5s all-left-Euler HVAC Stage 2

先读[旧实验完整说明](../old_HAVC/README.md)：模型、Simulator安装、实际端口温度/Q重建、Stage 1 A/B生成和参考theta估计全部相同。这里是独立待运行实验，不包含最终指标；用户要求在A800执行，本机不再采集或训练。

## 与旧实验的真实区别

| 项目 | old_HAVC | new_HAVC |
|---|---|---|
| 原始观测 | 5s | 5s |
| Stage 2识别区间 | 30s | **5s** |
| f的时间积分 | 分段线性观测重建后解析积分 | **5*f(V左端;theta)** |
| 梯度时间积分 | 同一解析积分设计D | **5*grad f(V左端;theta)** |
| 单seed物理采集 | 连续7天，再拆日 | **7条分别初始化/预热的日轨迹** |
| fold | 连续状态的交替天 | 完整日文件分为4/3，两折不延续FMU状态 |
| dense G历史 | 每30s，patch5点 | **每5s，patch5点** |
| epsilon输入 | dense 30s attention | runner当前使用tokens的稀疏历史Nuisance |
| nuisance cap/patience | 20/5 epoch | 当前归档配置 **12/3** epoch |
| Stage 1 | 每seed十环境的reference10 | **原样复用同seed reference10** |

因此不能将全部差异归因于积分方式；fold物理初始化、nuisance输入与训练预算也有变化。如做隔离积分效应实验，需另建实验并匹配这些设置，不能静默改此归档。三个seed的日期、环境和七维参数定义未改。

这里“两折独立”具体指分别加载FMU、单日预热3天、没有跨日传递建筑状态，也没有跨fold切分同一轨迹。共享天气年与确定性Simulator仍然存在，不能据此断言统计独立/iid。

## 目标、Stage 1 和数据

模型仍为`dY=[beta_Q*Q+Σtheta_j*X_j+g(Z)]dt`，七参数K/J、六个固定历史均值窗。不是nonlinear Gamma模型。Stage 1方法和供暖/物理核验见旧说明；每seed参考已提供于`code/configs/seed<seed>/reference_candidate.json`。**不要再生成Stage 1**。

供暖筛选与旧实验一致：当前区间及历史30min无制冷，当前平均Q至少1W。每日日初30min不评分。自然记录仍必须先采满一天，再筛选供暖，而非只采预选供暖时段。每seed七条日轨迹见`code/configs/seed<seed>/data.json`，fold配置`[[0],[1]]`。

## 在A800的分步命令

Simulator必须是旧说明指定的BOPTEST v0.9.0 **bestest_air** FMU，SHA-256必须匹配。`src/simulator/`、Stage 1/2完整依赖、原共享模型位于此目录及`experiment/`，无需依赖原机器的`HVAC/experiment`。

```bash
cd new_HAVC/code
export HVAC_SIM_PYTHON=/absolute/path/to/pyfmi-env/bin/python
export HVAC_DML_PYTHON=/absolute/path/to/torch-env/bin/python
python configure.py --fmu /absolute/path/to/bestest_air/models/wrapped.fmu --device cuda
python check_simulator.py /absolute/path/to/bestest_air/models/wrapped.fmu
```

以下显式分步命令用第一个seed举例，其余两个替换seed；三个seed可并行，但先评估CPU RAM，单seed内部G候选已限为逐个执行，不能在内存不足时无上限嵌套并发。

```bash
# 1. 每个日轨迹单独初始化和预热；只生成Stage 2自然数据。
bash run_runtime.sh -u -m src.stage2.generate \
  --run euler5_dt5_20261202_seed20261130 \
  --config configs/seed20261130/data.json --jobs 1

# 2. 把设计列重算为5s左端Euler标签。5s观测/区间不符即拒绝。
bash run_dml_runtime.sh -m src.stage2.repo_euler --seed 20261130 --transform

# 3. 每折拟合一次G=E[5*grad f(V_left)|Z]，验证侧选候选。
bash run_dml_runtime.sh -u -m src.stage2.repo_euler --seed 20261130 \
  --g-only --g-label g_left_euler_dt5

# 4. 迭代DML：f与gradient都用左Euler，不跑Stage 1。
bash run_dml_runtime.sh -u -m src.stage2.repo_euler --seed 20261130 \
  --fit --all-left --g-label g_left_euler_dt5 --label dt5_all_left
```

`transform`保留F_*梯形诊断列，但正式all-left fit从不使用它们；f和gradient共用D_left。X_j左端值本身仍用过去5s Q分段线性重建计算滑窗均值，这不等于把外层f时间积分改回梯形。runner每轮训练epsilon目标`y-D_left*theta`，G固定；沿用A=G-D、score rA、AA'矩阵、折等权、ridge=5²/N、最多30轮、三轮score不改善选择最低score输入参数。末端外生Z仍作为区间特征，沿用现有nuisance定义。

输出为`runs/euler5_dt5_20261202_seed<seed>/results/fits/dt5_all_left/{fit.json,newton.csv,plan.json,...}`。最终只计算同seed参考相对L2参数误差，不以预测误差代替参数误差。不要用旧30s Euler诊断结果或失败目录填充这里的结果。

## 数据是否随仓库提供

不提供原始数据/checkpoint；`configs`提供生成与拟合配方。另机可以按上述步骤从FMU生成，或从原机复制已经生成的数据并核对配置/审计。新run标签避免与部分失败的历史G输出目录冲突；不要把空目录误认成已完成（需要`selected_oof.npz`）。未完成目录应另取标签，不要静默复用。

此目录同时保留Stage 1源码便于理解来源；正常新实验流程没有Stage 1命令。`code/src/stage2/seven_days.py`是旧连续采集历史入口，不适用于新fold设计，不得直接运行其main。
