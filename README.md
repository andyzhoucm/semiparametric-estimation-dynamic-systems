# Semiparametric estimation for dynamic systems

This repository contains archived results and a separate suite of pending experiments.

## 实验环境与安装

服务器建议使用 Linux x86-64、Bash 和 Conda。所有命令从仓库根目录执行。**新 SDE 模拟先用 `dml-train` 跑，HVAC 采集单独用 `dml-fmu`。** 采集环境缺失时仍可先运行 SDE。以下是建议的安装范围，历史实验没有保存完整版本锁。

| 任务 | Python 环境 | 直接依赖和设备 |
|---|---|---|
| 新 SDE 全部五组、`check.py`、HVAC `fit` 和 `evaluate` | `dml-train` | NumPy、SciPy、pandas、Matplotlib、scikit-learn，CPU 即可 |
| HVAC `ode` | `dml-train` | 上述库加 PyTorch，按准备工作区时的 `--device cpu` 或 `cuda` 运行 |
| 旧标量 `monte_carlo.py` 和 `ldml_monte_carlo.py` | `dml-train` | CPU 基础库、Numba、CUDA 版 PyTorch、可见 NVIDIA GPU。两个入口均写死 CUDA，旧 LDML 还需原始轨迹 |
| 旧 HVAC 神经网络训练、诊断 | `dml-train` | CPU 基础库、PyTorch，`g_diagnose.py` 和旧 boosted 分支另需 XGBoost。新 boost_plr 使用 sklearn |
| HVAC 自然轨迹、Stage 1 和新 A/B 采集 | `dml-fmu` | PyFMI、NumPy、SciPy、pandas、Matplotlib、匹配 FMU 的原生运行库及 `wrapped.fmu` |
| 仅准备 HVAC 工作区 | 训练环境即可 | Python 标准库及通过校验的 FMU |

### 1. 训练与新模拟

有可用环境可直接激活并自检。首次创建时执行以下命令。无图形界面的服务器可用 Agg 后端。

```bash
conda create -y -n dml-train python=3.11 pip
conda activate dml-train
export MPLBACKEND=Agg
python -m pip install -r envs/requirements-cpu.txt
python envs/check.py cpu
python experiments/pending/check.py
```

仅运行新 SDE 时到此即可。完整训练环境还需以下步骤。GPU 服务器先运行 `nvidia-smi`，按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择 Linux、Pip、Python 和驱动支持的 CUDA 版本，在当前环境执行对应的 torch 安装命令。仅做 CPU 训练可改用 `python -m pip install 'torch>=2.5' --index-url https://download.pytorch.org/whl/cpu`。

```bash
python -m pip install -r requirements.txt
python -m pip check
python envs/check.py full
# 旧标量和 GPU 模式额外验证 CUDA 实际分配
python envs/check.py full --cuda
```

CPU 机器跳过最后一行。仅训练 HVAC 可用 `experiments/hvac_dt5/requirements.txt` 代替根依赖表，使用 `python envs/check.py ode` 检查。完整训练表包含 Numba、torch、XGBoost，**PyFMI 另装**。代码中的 `src`、`models`、`data`、`simulator` 都是仓库内模块。

### 2. HVAC 采集与 FMU

先检查 `conda env list`。已有可用的 PyFMI 环境时，设置 `export FMUPY=/absolute/path/to/env/bin/python`，跳过新建采集环境。首次创建使用项目历史配置中的 [PyFMI](https://anaconda.org/conda-forge/pyfmi) 2.14.1。旧 [libgfortran4](https://anaconda.org/conda-forge/libgfortran4) 单独装在一个目录，避免与科学计算库使用的 Fortran 运行库冲突。

```bash
conda env create -f envs/fmu.yml
conda create -y -p "$HOME/.dml-fortran" --override-channels -c conda-forge libgfortran4
```

保持训练环境激活。下面的包装脚本默认查找 `dml-fmu`，如指定了 `FMUPY` 则优先使用该解释器。已有旧库可设 `FORTRAN_PREFIX` 为包含 `lib/libgfortran.so.4` 的目录。不要把 `.so.5` 软链接成 `.so.4`。

从服务器已有 [BOPTEST BESTEST Air](https://github.com/ibpsa/project1-boptest/tree/master/testcases/bestest_air) 工程或原实验归档中取得 `models/wrapped.fmu`。Git 不包含这个文件，其他版本的同名 FMU 可能不匹配。把下方路径改为本机实际绝对路径。

```bash
export FMU=/root/boptest-simulator/testcases/bestest_air/models/wrapped.fmu
bash envs/fmu-python envs/check.py fmu --fmu "$FMU"
```

自检会核对 SHA-256 并尝试实际加载 FMU。预期值为 `158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a`。若摘要不同，请找回匹配版本。若找不到动态库，请检查旧版运行库及 `FORTRAN_PREFIX`。采集命令用 `bash envs/fmu-python` 启动，所有训练和汇总命令继续用 `dml-train` 的 `python`。

### 3. 启动与交接

```bash
conda activate dml-train
export OUT="$HOME/dynamic_dml_pending_v1"
bash experiments/pending/suite.sh "$OUT/sde" 4
```

[服务器 Codex 指令](experiments/pending/SERVER_PROMPT.md) 包含完整 HVAC 采集、拟合、ODE 和评估命令。[实验协议](experiments/pending/README.md) 说明断点续跑和统计指标。

## Scalar dynamic DML

The nonlinear scalar-Y, scalar-D, two-covariate experiment is implemented in `experiments/scalar_y_z2/` and summarized in `results/scalar_y_z2_R50/`. The retained sample sizes are N=2,000, 5,000, 7,000, and 10,000, with 50 Monte Carlo replications per size. Relative RMSE is 15.26%, 10.15%, 9.58%, and 6.78%; truth-centered standardized W2 distances are 0.374, 0.348, 0.216, and 0.168.

The four-sample-size normalized-theta figure is `results/scalar_y_z2_R50/theta_normalized_distributions_4N.png`. Its black dashed curve is N(0,1); the colored curves are KDEs of estimates centered at the true parameter and divided by the Monte Carlo sample standard deviation.

## HVAC strict 5-second left Euler

The final HVAC implementation and portable recipes are in `experiments/hvac_dt5/`. Both the structural term and its gradient use the left endpoint of each 5-second interval. Stage 1 uses paired A/B interventions and seven-parameter SVD OLS calibration; Stage 2 uses natural thermostat trajectories, cross-fitted iterative DML, a single-step PLR DML comparator, and a Neural ODE MSE comparator.

The five eligible seed results are in `results/hvac_dt5_five_seed_20261203/`. Every retained dataset has at least 44,000 active-heating 5-second intervals. The report contains the method definitions, parameter errors, validation checks, and limitations. Raw FMU trajectories, checkpoints, and generated runs remain outside Git.

Use `experiments/hvac_dt5/code/prepare_suite.py` to create a fresh external workspace after downloading the verified BESTEST Air FMU. The script validates the FMU checksum and copies only code, configurations, and calibration candidates; it does not start simulation or training.

The Stage 1 references are calibration candidates marked `awaiting_review`, not verified physical truth. The five HVAC configurations share a deterministic simulator/weather year and are not iid Monte Carlo replications.

## Pending experiments

See the [server handoff](experiments/pending/SERVER_PROMPT.md) and [protocol](experiments/pending/README.md) for the new simulations and seven-configuration HVAC benchmark. The archived results above predate this protocol.
