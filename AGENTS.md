# Repository handoff

This repository retains two final experiment records: the four-size scalar dynamic DML experiment and the five-seed HVAC strict 5-second left-Euler comparison. Raw trajectories, checkpoints, FMUs and generated runs remain outside Git.

The scalar record is in `experiments/scalar_y_z2/` and `results/scalar_y_z2_R50/`; it retains N=2,000, 5,000, 7,000 and 10,000 only. The HVAC record is in `experiments/hvac_dt5/` and `results/hvac_dt5_five_seed_20261203/`.

The HVAC Stage 1 references are calibration candidates marked `awaiting_review`, not physical truth. They are used only for final evaluation. The five HVAC configurations share a deterministic simulator/weather year and are not iid Monte Carlo replications. The data-count gate is 44,000 active-heating 5-second intervals; it is a row-count rule, not an effective independent-sample guarantee.

Do not commit raw data, model checkpoints, FMUs, or generated `runs/` directories. Validate code with syntax/import checks and inspect `git diff --check` before committing. Push only when explicitly requested by the user.

## 2026-12-04 — nonlinear scalar LDML comparator

Added `experiments/scalar_y_z2/ldml_monte_carlo.py` and compact `results/scalar_y_z2_LDML_R50/`. Completed 200/200 same-data fits, 8 workers, no regenerated trajectories and no Iterative DML rerun. Relative RMSE percentages for N=2000/5000/7000/10000: LDML150.17/113.57/104.36/109.88 versus archived iterative15.26/10.15/9.58/6.78. K=2 evaluation at independent trajectory level; chronological pilot/nuisance blocks within opposite trajectory, one-unit embargo, training-side validation. Nuisance frozen after pilot localization; bounds[.1,8]. Many pilots hit bounds and frozen scores lack roots; do not claim localization/theory assumptions verified or attribute all difference solely to nuisance updating. See result README for full predeclared numerical choices, counts and limitations. All200 data hashes/baseline estimates verified. Raw diagnostics `/root/scalar_ldml_20261204/cells/` outside Git. Final implementation and compact results committed locally at user request; no push.
