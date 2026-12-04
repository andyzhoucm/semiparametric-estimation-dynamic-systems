# Scalar nonlinear LDML: same-data comparison

Completed 2026-12-04. All four sample sizes have 50 successful completed fits; no trajectories were generated. All 200 source SHA-256 checks passed against `/root/dynamic_dml_scalar_y_z2_h001_R20/results/N*/rep_*/trajectories.npz`. Existing Iterative DML estimates exactly match the source result files; Iterative DML was not rerun.

| N | Iterative DML Relative RMSE | LDML Relative RMSE | Exact root / 50 | Bounded minimum with no root / 50 |
|---:|---:|---:|---:|---:|
| 2,000 | 15.26% | 150.17% | 9 | 41 |
| 5,000 | 10.15% | 113.57% | 19 | 31 |
| 7,000 | 9.58% | 104.36% | 20 | 30 |
| 10,000 | 6.78% | 109.88% | 23 | 27 |

Relative RMSE is `100*sqrt(mean((theta_hat-2)^2))/2`. All 50 outcomes per N are included, including no-root bounded minima. Numerical completion does not mean an exact root exists. All reported exact roots have normalized absolute score below 1e-8.

## K=2 adaptation and fixed settings

This follows the localization/frozen-nuisance idea of Kallus, Mao and Uehara's LDML, adapted to this dynamic score. Each saved replication has only two independent trajectories. One entire trajectory supplies evaluation; the opposite trajectory supplies disjoint chronological pilot and nuisance blocks. Roles swap for the second fold. It is not the paper's five-fold independent-observation design or a direct verification of its theorem.

The training trajectory's first half (less an embargo) supplies the pilot; the second half supplies nuisance fitting and validation. The last 20% of the nuisance block is reserved for validation with another embargo before it. Each embargo is `ceil(1/h)` rows, one simulation time unit. Pilot and nuisance blocks are dependent portions of a trajectory; the embargo is a blocking convention, not proof of independence. Evaluation outcomes never select nuisance epochs. This differs from the archived Iterative DML experiment, whose evaluation trajectory also selected nuisance epochs; this comparator is not an iteration-only ablation.

Pilot: additive cubic splines in the two start-point Z coordinates, six knots, plus an intercept. Profile out spline coefficients by SVD projection of `(DeltaY/h - f(theta))`. Optimize over `[0.1,8]`, the existing legacy parameter bounds, using a fixed 101-point coarse scan and bounded scalar minimization around the best grid point. No true-parameter information selects the pilot.

At each pilot, train epsilon and G separately using the existing 64–64 SiLU network, AdamW lr0.001, weight decay0.0001, batch256, at most100 epochs, patience15. The targets are normalized by h as in the original code. Because both score factors are normalized, the computed score equals the specified integral score divided by h squared; roots and score minima are unchanged. Predictions are then frozen throughout final solving. Each replication makes exactly four network fits (two targets per evaluation fold).

Aggregate both held trajectories with equal observation weight. Search `[0.1,8]` using a fixed1601-point grid to bracket sign-changing roots, then Brent solves. If multiple roots exist, select the root nearest the mean pilot. If no root exists, minimize squared score in every grid-detected local-minimum bracket and compare endpoints. This is a numerical bounded search, not a proof that all tangential roots/global minima were found. The parameter bounds and multiple-root rule were fixed before seeing estimates.

## Pilot diagnostics and interpretation

For N=2000/5000/7000/10000, respectively, 71/9/2/0 of the 100 fold pilots are boundary estimates. Median fold pilots are 0.100/1.192/1.550/1.699. Final boundary estimates occur in 13/3/3/3 replications. Multiple bracketed roots occur in 3/7/9/8 replications.

The LDML adaptation performs poorly in this run. Small-N pilot localization is particularly weak, and many frozen scores have no root in the selected domain. These outcomes do not isolate the value of nuisance updating: training-sample allocation, validation protocol, pilot quality, parameter-domain restriction and method construction differ from the archived Iterative DML. Conditional-mean orthogonality at the true parameter alone does not establish LDML localization rates, identification or time-series conditions.

## Reproduction

Run from an environment with the repository requirements and CUDA PyTorch:

```bash
LDML_DATA_ROOT=/root/dynamic_dml_scalar_y_z2_h001_R20/results \
LDML_OUTPUT_ROOT=/absolute/path/to/new_ldml_run \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python experiments/scalar_y_z2/ldml_monte_carlo.py --workers 8
```

Use a fresh output directory. The raw files are read-only. Per-cell diagnostics stay outside Git under `/root/scalar_ldml_20261204/cells/`. `estimates.csv`, `summary.csv`, `comparison.png`, `pilot_diagnostics.csv` and `verification.json` are compact outputs. No other experiment was run. Only final compact estimates, fold-pilot summaries and verification results are tracked; raw data, per-round histories and model files are excluded.
