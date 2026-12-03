# Five eligible HVAC datasets: three-method comparison

All files remain outside Git. No experiment artifacts have been committed or pushed. Source checkout: 95d94b4. Each method uses the same seed-specific Stage 2 data and matching 5-second Stage 1 reference candidate. References enter evaluation only, never training or checkpoint selection.

## Data eligibility

The row-count gate was fixed at 44,000 active-heating five-second intervals before fitting the three new datasets. They began at simulator days 25,54,320 and were extended forward in seven-day batches only until crossing the gate, without inspecting parameter error. The new runs have 14,14,21 separately initialized one-day trajectories; existing two runs each have seven days. Every day is initialized and warmed independently for three days. Five-second rows within each day remain dependent: this threshold is a row-count criterion, not an effective iid sample size.

The earlier seed 20261202 (19,508 rows, iterative error43.55%) is retained in the earlier three-seed report but excluded from this eligible-five table. The earlier two fits were reused. All three new datasets and all their method outcomes are included, regardless of accuracy.

## Results

Parameter error = 100*||theta_hat-theta_ref(seed)||/||theta_ref(seed)||.

| Seed | Effective heating rows | Record days | Iterative DML | Single-step DML | Neural ODE MSE |
|---|---:|---:|---:|---:|---:|
| 20261130 | 46,040 | 7 | 5.91% | 47.09% | 78.36% |
| 20261201 | 44,526 | 7 | 4.74% | 61.05% | 79.33% |
| 20261203 | 70,928 | 14 | 11.84% | 20.06% | 70.18% |
| 20261204 | 65,433 | 14 | 21.68% | 48.34% | 75.09% |
| 20261205 | 79,970 | 21 | 5.74% | 78.95% | 69.38% |

| Method | Mean | Sample SD | Median | Range |
|---|---:|---:|---:|---:|
| Iterative DML | 9.98% | 7.11 pp | 5.91% | 4.74–21.68% |
| Neural ODE MSE | 74.47% | 4.57 pp | 75.09% | 69.38–79.33% |
| Single-step DML | 51.10% | 21.57 pp | 48.34% | 20.06–78.95% |

![Three-method errors](five_seed_three_method_errors.png)

## Methods and validation

Iterative DML uses strict 5-second left-endpoint structural and gradient designs, fixed OOF G, cold epsilon per round, equal fold weighting, ridge25/N, maximum30 rounds and three stale-score rounds stopping. The minimum-score input iterate is selected, without reference parameters. All five stopped by this rule; it is not a guarantee of parameter convergence.

Single-step DML is PLR partialling-out: reuse exact aligned OOF m=E[D|Z], train ell=E[DeltaY|Z] with training-side validation, then solve one unregularized weighted least-squares equation of DeltaY-ell on D-m. All five residualized designs are rank7 and normal-equation scores <1.7e-13.

Neural ODE MSE jointly learns seven theta and a 128–128 background MLP using 300s nonoverlapping shooting windows and 5s Heun delay-state integration. Global training/validation sets are disjoint and retain purge exclusions. All sixty 5-second constituent intervals of a shooting window must pass heating and partition checks. Batched background evaluation was verified equal to the original per-step computation. All five models reached the 150-epoch cap, with best validation checkpoints near the cap. These are results under the chosen budget, not confirmed optimizer convergence.

The ordinary PLR outcome nuisance uses dense external history whereas the iterative epsilon uses the archived sparse-history Nuisance. This is the supplied method comparison, not a training-budget or architecture-matched iteration-only ablation. G inputs retain the supplied interval-end exterior covariates; no strictly left-adapted filtration theorem is asserted. Neural ODE Heun is the archived MSE trajectory solver; DML integrals are left Euler.

## Stage 1 references and interpretation

New seed references were separately generated on ten predetermined/physically screened environment slots, six pulse windows, four doses, two deterministic repeats, giving480 A/B pairs per seed. Physical feasibility screening did not inspect theta or DML errors. All pairing audits pass and all Stage1 fits have rank7. The reference candidates remain awaiting_review rather than physical truth. See /root/stage1_left_euler_extension_20261203/REPORT.md for dose selection and environment details. Stage2 records extend beyond the initial Stage1 calibration block for new seeds; their date support differs.

Iterative DML has the smallest parameter error in each eligible configuration, mean9.98%, range4.74–21.68%. More rows alone do not guarantee accuracy: the65,433-row configuration still has21.68% iterative error. The earlier low-data run is not removed from the record. Different record durations, weather blocks, calibration designs and nuisance learnability can all matter. This does not establish that lack of data alone caused the earlier failure.

The five configurations share a deterministic simulator and weather year and are not iid Monte Carlo replications. Means/SDs are descriptive. These candidate-relative errors neither establish physical truth nor prove asymptotic results.

## Artifacts

- five_seed_three_method_summary.csv: all15 errors, data counts and fit diagnostics.
- five_seed_three_method_parameters.csv: all105 coefficients with references.
- five_seed_method_summary.csv: descriptive summaries.
- five_seed_three_method_errors.png: plot.
- single_step_REPORT.md and neural_ode_five_seed_REPORT.md: comparator details.
- five_seed_plan.json and extend_data.log: eligibility and data extension record.
- code/runs/euler5_dt5_20261202_seed*/: raw data, audits, G, all fit/checkpoint/log records.
- /root/stage1_left_euler_20261203/: original two Stage1 references.
- /root/stage1_left_euler_extension_20261203/: three new Stage1 references and audits.
