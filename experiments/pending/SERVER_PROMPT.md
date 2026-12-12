# 给服务器 Codex 的执行指令

请在 andyzhoucm/semiparametric-estimation-dynamic-systems 的 main 分支最新版本上执行待补实验。先读 AGENTS.md、experiments/pending/README.md 和 main.tex 的两个主定理。已归档的结果继续保留。目标是产出可复核的结果表、图、运行日志和问题清单。不要用预期结论筛选种子或调参。

## 1. 环境与模拟

从仓库根目录执行。先确认工作区状态，干净时用 git pull --ff-only 同步。有本地修改时保护现场。先读根 README 的环境章节。优先复用通过自检的环境，否则按该章节新建 dml-train 和独立 dml-fmu。不要在 PyFMI 环境里安装训练依赖。若已有训练环境名称不同，请替换下方 dml-train。下面的 OUT 须位于仓库外，有持久存储空间。

```bash
conda activate dml-train
export MPLBACKEND=Agg
python envs/check.py cpu
export OUT="$HOME/dynamic_dml_pending_v1"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/revision.txt"
python -m pip freeze > "$OUT/environment.txt"
bash experiments/pending/suite.sh "$OUT/sde" 4
```

先看 check.py 与 smoke 是否通过，再监控 scalar、initial、hybrid、stepsize、horizon。脚本按此顺序自动跑。CPU 进程数可按服务器负载调整。同一输出目录一次只开一个写入进程池。每个设定的独立 Monte Carlo 次数分别为 50、20、20、10、10，任何设定最多 100 次。续跑沿用原目录与种子，不要叠加新批次。失败需定位并记录，原始文件保留，代码或协议变化后使用新目录。不要自动扩到 100 次。

重点检查每个参数的偏差、RMSE、有效重复数、边界率、求解状态、标准误和覆盖率，记录终止 score、截断率、初值敏感性和信息矩阵最小特征值。识别强弱按实际输出判断。经验标准差归一化的 W2 与可行推断分开报告。不要声称 10 轮就是定理的 T_N。若能独立给出混合常数依据，再按 README 单独做未投影 T_N 诊断。比较 joint_nn 的求解成功率，保留预算耗尽的最终估计。

## 2. HVAC

先定位服务器上的 BESTEST Air wrapped.fmu 及能 import pyfmi 的 Python。下面给出项目旧环境的默认 FMU 路径，如实调整。先核对文件哈希，运行时路径均为绝对路径。不要使用旧 runs 目录作为新工作区。

```bash
export HW="$OUT/hvac"
export FMU=/root/boptest-simulator/testcases/bestest_air/models/wrapped.fmu
# 默认自动选择 dml-fmu。已有其他采集环境时设置 FMUPY 为其 Python 绝对路径。
bash envs/fmu-python envs/check.py fmu --fmu "$FMU"
bash envs/fmu-python -m pip freeze > "$OUT/fmu-environment.txt"
python envs/check.py ode
DEVICE=$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
# 仅首次准备，后续沿用已验证的外部工作区
python experiments/hvac_dt5/code/prepare_suite.py --output "$HW" --fmu "$FMU" --device "$DEVICE"
bash envs/fmu-python experiments/pending/hvac.py collect "$HW"
python experiments/pending/hvac.py fit "$HW"
python experiments/pending/hvac.py ode "$HW"
python experiments/pending/hvac.py evaluate "$HW"
```

每条 hvac.py 命令均可用 --seed 20261130 先检查一个配置。最后不带 --seed 执行 evaluate 汇总五组。确认 5×7 行、每组至少 44000 个有效供暖区间、每个方法参数顺序正确。检查所有 A/B 配对、测试日期、训练验证隔离、ODE 每轮验证损失及最佳 epoch。若某部分环境缺失，继续独立可做部分，报告缺失项。不得把缺少 ODE 或新干预的表当成完整结果。未知校准参数只能用于训练完成后的评估。

## 3. 交付

在 OUT 下生成 REPORT.md，逐个实验说明配置、耗时、失败、主要发现和限制。保留逐次估计和迭代轨迹。将精简表格和图整理到新的 results/pending_v1/，附版本、运行命令和实际重复次数。只收小型 CSV、PDF 和 Markdown。不要覆盖旧表，不上传原始轨迹、模型、日志或 FMU。不要改论文或自行 push。运行 git diff --check，明确列出未完成部分和下一条可恢复的命令。
