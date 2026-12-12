# Pending v1 experiment record

Revision: `bb2fe38`. Outputs were written first to `/root/dynamic_dml_pending_v1`; this directory contains compact CSV/PDF artifacts only.

## Completed experiments

- SDE scalar: 400 cells, corresponding to 50 repetitions per scalar1/scalar2 and sample size setting.
- SDE hybrid: 300 cells, 20 repetitions per Michaelis–Menten and correlation setting.
- Initial value sensitivity: 280 cells, 20 repetitions per initial-value setting.
- Step size sensitivity: 180 cells, 10 repetitions per setting.
- Fixed-horizon sensitivity: 40 cells, 10 repetitions per setting.
- HVAC: five seeds, all seven methods, 44,000+ active-heating rows per seed, natural-day evaluation and independent A/B validation. Neural ODE completed for all five seeds.

## Interpretation

The SDE summaries support reporting component-wise bias/RMSE, empirical standard deviation, sandwich SE, solver success, boundary rates, drift/increment prediction error, and exploratory coverage. Results vary substantially by dimension, correlation, starting value, step size, and horizon; coverage is exploratory and the small 10-repetition sensitivity studies do not estimate asymptotic coverage. Boundary and non-convergence records are retained in the external workspace.

HVAC evaluation is descriptive. The reference parameters are calibration candidates used only after fitting. The comparison includes physics OLS, spline profile, RF-PLR, Boost-PLR, MLP-PLR, iterative MLP, and neural ODE, plus the independent A/B paired scores. These data do not establish physical truth or the paper's asymptotic assumptions.

## Limitations

The experiments use finite Euler data and trajectory-level dependence; nuisance rates, mixing constants, and theorem-level iteration horizons were not independently verified. Neural ODE training and all reported scores retain their terminal/validation records. No paper source was modified and no experiment result was pushed.

Commands and environment provenance are recorded in `/root/dynamic_dml_pending_v1/revision.txt` and `environment.txt`.
