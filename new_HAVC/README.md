# new_HAVC

Implementation-only archive for the requested 5-second left-endpoint Euler rerun. No results are recorded because the user will execute the experiment on an A800.

## Difference from old_HAVC

`old_HAVC` uses the established 30-second identification intervals and the original structural integration convention (the existing iterative DML uses its validated structural integral and gradient construction). `new_HAVC` changes the Stage 2 numerical integration: identification intervals are 5 seconds, and both the structural term `f` and its gradient use the left-endpoint Euler rule. The gradient nuisance target is therefore `5 * grad f(V_t)` at each interval's left endpoint. The same seven-dimensional linear HVAC structural model, active-heating filter, cross-fitting, Newton score, and seed-specific Stage 1 references are retained. Stage 1 is not rerun.

The three intended seeds are 20261130, 20261201, and 20261202. The data are seven-day BESTEST Air trajectories sampled at 5 seconds; whole-day trajectory files remain assigned to one fold. G is fit once per fold for this linear model, then iterative DML updates theta using left-Euler labels. The code does not contain generated raw data or result checkpoints.

## Code and execution

`code/src/` preserves the HVAC project module layout. The runner is `code/src/stage2/repo_euler.py`; nuisance models and fit code are under `code/src/stage2/`. `legacy_models.py`, `legacy_run.py`, and `legacy_data.py` provide the shared original neural nuisance architecture and helper functions imported by the DML code.

Configurations copied from the executed 5-second data preparation are in `configs/`. To run, place this repository directory inside the HVAC project root (or configure the runner's `ROOT` and legacy helper path), make the prepared raw `runs/euler5_dt5_20261202_seed*` data available under the project's `runs/`, and invoke the runner with `--fit --all-left --g-label g_left_euler_dt5` for each seed. This repository intentionally does not include those trajectories.
