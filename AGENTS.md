# Repository handoff

This repository retains two final experiment records: the four-size scalar dynamic DML experiment and the five-seed HVAC strict 5-second left-Euler comparison. Raw trajectories, checkpoints, FMUs and generated runs remain outside Git.

The scalar record is in `experiments/scalar_y_z2/` and `results/scalar_y_z2_R50/`; it retains N=2,000, 5,000, 7,000 and 10,000 only. The HVAC record is in `experiments/hvac_dt5/` and `results/hvac_dt5_five_seed_20261203/`.

The HVAC Stage 1 references are calibration candidates marked `awaiting_review`, not physical truth. They are used only for final evaluation. The five HVAC configurations share a deterministic simulator/weather year and are not iid Monte Carlo replications. The data-count gate is 44,000 active-heating 5-second intervals; it is a row-count rule, not an effective independent-sample guarantee.

Do not commit raw data, model checkpoints, FMUs, or generated `runs/` directories. Validate code with syntax/import checks and inspect `git diff --check` before committing. Push only when explicitly requested by the user.
