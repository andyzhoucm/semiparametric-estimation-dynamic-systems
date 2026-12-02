# Semiparametric estimation for dynamic systems

This repository contains the reproducible code and compact final summaries for the nonlinear scalar-Y, scalar-D, two-relevant-Z DML experiment.

The archived experiment used five sample sizes (`N=2000, 5000, 7000, 10000, 20000`) and 50 independent Monte Carlo replications per size. Each replication generated two independent trajectories, used simulator step `h/10`, and selected nuisance epochs using the opposite trajectory as specified in the experiment protocol. The repository contains summaries and figures only; raw trajectories and intermediate per-replication files remain on the experiment machine and are intentionally excluded.

Run a new experiment with:

```bash
python experiments/scalar_y_z2/monte_carlo.py --workers 16 --repetitions 50
```

See `results/scalar_y_z2_R50/summary.csv` and the reports for percentage parameter errors and normality diagnostics.
