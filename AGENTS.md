# Repository handoff

This repository retains two final experiment records: the four-size scalar dynamic DML experiment and the five-seed HVAC strict 5-second left-Euler comparison. Raw trajectories, checkpoints, FMUs and generated runs remain outside Git.

The scalar record is in `experiments/scalar_y_z2/` and `results/scalar_y_z2_R50/`; it retains N=2,000, 5,000, 7,000 and 10,000 only. The HVAC record is in `experiments/hvac_dt5/` and `results/hvac_dt5_five_seed_20261203/`.

The HVAC Stage 1 references are calibration candidates marked `awaiting_review`, not physical truth. They are used only for final evaluation. The five HVAC configurations share a deterministic simulator/weather year and are not iid Monte Carlo replications. The data-count gate is 44,000 active-heating 5-second intervals; it is a row-count rule, not an effective independent-sample guarantee.

Do not commit raw data, model checkpoints, FMUs, or generated `runs/` directories. Validate code with syntax/import checks and inspect `git diff --check` before committing. Push only when explicitly requested by the user.

## 2026-12-04 — nonlinear scalar LDML comparator

Added `experiments/scalar_y_z2/ldml_monte_carlo.py` and compact `results/scalar_y_z2_LDML_R50/`. Completed 200/200 same-data fits, 8 workers, no regenerated trajectories and no Iterative DML rerun. Relative RMSE percentages for N=2000/5000/7000/10000: LDML150.17/113.57/104.36/109.88 versus archived iterative15.26/10.15/9.58/6.78. K=2 evaluation at independent trajectory level; chronological pilot/nuisance blocks within opposite trajectory, one-unit embargo, training-side validation. Nuisance frozen after pilot localization; bounds[.1,8]. Many pilots hit bounds and frozen scores lack roots; do not claim localization/theory assumptions verified or attribute all difference solely to nuisance updating. See result README for full predeclared numerical choices, counts and limitations. All200 data hashes/baseline estimates verified. Raw diagnostics `/root/scalar_ldml_20261204/cells/` outside Git. Final implementation and compact results committed locally at user request; no push.

## 待执行 · 2026-12-12 补充实验

服务器 Codex 首先按 [根 README](README.md) 检查环境。训练和新 SDE 用 dml-train，真实 HVAC 采集用 `bash envs/fmu-python` 调用 dml-fmu。不要把 FMUPY 默认指向训练解释器。再读 [完整执行提示词](experiments/pending/SERVER_PROMPT.md) 和 [实验设计及限制](experiments/pending/README.md)。这是独立的新协议，正式实验尚未执行。原有 scalar R50、LDML R50 和五组 HVAC 表保留为历史记录。

- [ ] 仓库根目录运行 `python experiments/pending/check.py`。从 `bash experiments/pending/suite.sh "$HOME/dynamic_dml_pending_v1/sde" 4` 启动 CPU 模拟，已有 cell 自动跳过。
- [ ] scalar 每格 50 次，核对公平比较、分量 RMSE、W2、SE 和探索性覆盖率。initial 和 hybrid 各 20 次，检查初值、终止分数与机理重叠。
- [ ] stepsize 和 horizon 各 10 次，对比采样步长和固定时长。任何设定的 Monte Carlo 次数不得超过 100。报告失败和边界，避免用最优轮替代终止轮。
- [ ] 在全新外部工作区按提示词完成 HVAC collect、fit、ode、evaluate。增加 OLS、样条、RF-PLR、Boost-PLR，与 MLP-PLR、迭代 MLP、Neural ODE 共七种配置。五个 seed，独立自然日及额外 A/B 测试。禁止使用参考参数调参。
- [ ] 汇总到外部 REPORT.md，精简产物另放 results/pending_v1/。保留每个配置的样本数和异常，核实理论与实验协议差异。未获新授权不要推送实验结果或修改论文。
