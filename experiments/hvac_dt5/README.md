# HVAC strict 5-second left-Euler experiment

安装与自检见 [根 README](../../README.md)。新模拟、拟合及评估用 `dml-train`，仅 FMU 采集使用 `dml-fmu`。运行命令见 [服务器指令](../pending/SERVER_PROMPT.md)。

This is the retained HVAC experiment. Historical HVAC directories were removed from the repository.

Stage 1 calibrates seven coefficients from paired A/B BESTEST Air interventions using 5-second observations and strict left-endpoint Euler response integrals. Stage 2 records independently initialized and warmed natural thermostat days, filters active-heating intervals, and uses the same 5-second left-endpoint design for structural and gradient terms. See [STAGE1.md](STAGE1.md) for calibration details.

The five retained seeds are `20261130`, `20261201`, `20261203`, `20261204`, and `20261205`. Each has at least 44,000 active-heating intervals. Results and checks are in [`results/hvac_dt5_five_seed_20261203`](../../results/hvac_dt5_five_seed_20261203/README.md).

Prepare a fresh workspace outside Git:

```bash
python experiments/hvac_dt5/code/prepare_suite.py \
  --output /absolute/path/to/hvac_workspace \
  --fmu /absolute/path/to/bestest_air/models/wrapped.fmu \
  --device cuda
```

The FMU must have SHA-256 `158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a`. The preparation script only validates and copies portable inputs; it does not run simulation or training. See the result report for method definitions, data gates, and limitations.
