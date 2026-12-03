# Instructions for agents working on this repository

## Project scope

This repository contains a paper and several dynamic DML experiments. The experiment described below is the current completed reference experiment; it is only one part of the project. Future experiments must get their own directory under `experiments/` and their own compact result directory under `results/`.

Do not treat the current scalar-Y experiment as the only model or as the final answer of the paper. Preserve the distinction between executed results, exploratory diagnostics, and theoretical claims.

## Completed reference experiment

**Experiment:** nonlinear scalar `Y`, scalar `D`, and two relevant covariates `Z=(Z1,Z2)`.

**Code:** `experiments/scalar_y_z2/`.

**Compact results:** `results/scalar_y_z2_R50/`.

**Paper:** `paper/article.tex`.

**Design:** five sample sizes `N=2000, 5000, 7000, 10000, 20000`; 50 independent Monte Carlo datasets per N; two independent trajectories per dataset, one per fold; simulator step `h/10`; `h=0.01*(N/2000)^(-0.34)`; smooth D and Z position processes; Brownian noise in Y with `sigma_Y=0.1`; nonlinear cubic and exponential response retained; nuisance input dimension exactly two.

**Main compact result:** parameter percentage RMSE was 15.26%, 10.15%, 9.58%, 6.78%, and 6.23% as N increased. The truth-centered standardized W2 distances to N(0,1) were 0.374, 0.348, 0.216, 0.168, and 0.301. The increase at N=20000 is mainly a finite-50-replication location shift: shape-only W2 improved from 0.163 at N=10000 to 0.159 at N=20000. The N=20000 signed bias was +1.56%, with a bootstrap interval that includes zero. Read `results/scalar_y_z2_R50/REPORT.md` before interpreting these numbers.

**Known limitations:** the current epoch-selection protocol uses the opposite fold both to select the nuisance epoch and to evaluate the score, as requested for this diagnostic experiment. This is not automatically the independent nuisance construction required by the theorem. The recorded nuisance target MSE includes irreducible Brownian noise and is not itself an estimate of latent nuisance-function error. The current result is exploratory evidence, not a proof of the asymptotic theorem.

**Useful follow-up already performed:** `normality_decomposition.png` and `uncertainty.json` separate location and shape contributions to the W2 distance. A same-data known-`g` comparator reduced N=20000 percentage RMSE to about 2.83%, which motivates checking nuisance/score construction, but it is not an isolated neural-network ablation.

## Reproducibility and data policy

Raw trajectories, `trajectories.npz`, fold split archives, per-round JSON, model checkpoints, and per-replication intermediate files stay on the experiment machine and must never be committed or pushed. Commit code, configurations, compact summaries, plots, and reports only. Do not copy raw data into a new result directory merely to make a run reproducible; record seeds and design metadata instead.

Report parameter error as a percentage relative to the experiment’s true parameter (`theta0=2` for the current scalar experiment). Never select a model or iteration using the true parameter. Keep irrelevant padded coordinates out of nuisance inputs. Preserve the nonlinear data-generating model unless a new experiment explicitly documents a change.

Use a new dated output directory for new runs. Do not overwrite `results/scalar_y_z2_R50/`. Check `git status`, run checks appropriate to the change, and inspect tracked file sizes before committing.

## Progress reporting for handoff

Every agent that runs, changes, or diagnoses an experiment must update this file before handing off. Add a dated entry under **Experiment log** containing:

- the experiment name and directory;
- code/config changes and random seeds;
- completed and pending N/replication cells;
- the latest percentage RMSE, bias, and normality-distance summaries;
- nuisance, score, convergence, or numerical-failure diagnostics;
- the next action and any unresolved theoretical mismatch.

Do not replace earlier entries. This file is the handoff record for agents working on another server.

## Experiment log

- **2026-12-02 — scalar_y_z2_R50:** completed 250/250 cells with zero recorded numerical failures. Compact summaries and diagnostics are in `results/scalar_y_z2_R50/`. No raw data is stored in this repository. The open questions are nuisance-rate verification, independent epoch validation, and the non-monotone finite-replication W2 distance at N=20000.

- **2026-12-02 — iteration stability audit:** archived rounds show that at N=20000, 47/50 runs have a last-three-round theta range below 0.01% of theta0. Replications 34, 39, and 47 stopped early and remain unstable; their last-three-round ranges are approximately 6.04%, 1.39%, and 3.83%. Do not claim every run converged. The most direct next diagnostic is to continue these three datasets with more rounds and without the three-stale-round stop, in a new output directory. No continuation has been run. Compact audit: `results/scalar_y_z2_R50/iteration_stability.csv`.

## Source-machine locations and portability

These absolute paths identify local archives, not dependencies to hard-code on another server:

- Raw reference run: `/root/dynamic_dml_scalar_y_z2_h001_R20/results/` (despite R20 in the name, it contains replications 0–49).
- Original summary: `/root/dynamic_dml_diagnostics/scalar_y_z2_R50/`.
- Normality audit: `/root/dynamic_dml_diagnostics/N20000_normality_audit/`.
- Iteration audit: `/root/dynamic_dml_diagnostics/iteration_stability_R50/`.
- Earlier experiment directories under `/root/dynamic_dml*` are historical explorations, not all catalogued or included here; do not infer their settings from the current scalar run. Earlier high-dimensional Y/Z designs, fixed-data training-seed repetitions, and other step coefficients are not interchangeable with this independent-data reference. The user explicitly retired the 0.001 setting.

The experiment source was copied from the executed run and still contains legacy helpers/descriptive configuration fields. Use `monte_carlo.py` as the reference entry point; inspect effective overrides there. It currently chooses CUDA and writes local `results/` next to the code. Before running elsewhere, explicitly choose an available device and a fresh output directory, then validate the change. Do not run the obsolete `run_check.py` standalone entry point as if it were the reference experiment. Its `model_fit` helper is used by `monte_carlo.py`.

The paper source is copied unchanged. It references `article.bib` and the JMLR style; these were not present next to the supplied source. Paper compilation has not been verified. The paper's trapezoidal epsilon integration statement is a known issue identified by the user; do not change experiment integration merely to match it.

- **2026-12-02 — HVAC comparison archive:** added `old_HAVC/` with the final three-seed comparison (2018 one-step DML, existing iterative DML, and Neural ODE MSE) and compact metrics only. Added `new_HAVC/` with the implementation/configuration archive for the unexecuted 5-second all-left-Euler Stage 2 rerun. The new experiment deliberately reuses seed-specific Stage 1 references and changes Stage 2 integration only; no new results were run or recorded. Raw HVAC trajectories and checkpoints remain outside Git.

## HVAC handoff — read before any HVAC work

Full Stage 1/Stage 2 protocol, FMU installation/variables, A/B pairing, SVD reference calibration, natural-data generation, filters, integral rules, fold construction and estimator commands: **`old_HAVC/README.md`**. Pending experiment and exact differences: **`new_HAVC/README.md`**. Read both; the scalar-Y experiment above is unrelated to the HVAC simulator.

- The simulator is BOPTEST v0.9.0 `bestest_air`, not `multizone_office_complex_air`. Verify the archived FMU SHA-256 and resources in `old_HAVC/simulator_provenance.json`.
- Stage 1 references are seed-specific ten-environment paired-intervention SVD OLS estimates, still `awaiting_review` pseudo-true candidates, not validated physical truth. Reuse the supplied final reference JSONs; do not rerun Stage 1 for the pending Stage 2.
- Old data are one continuous seven-day trajectory per seed divided into day folds. New data are individually initialized/warmed daily trajectories with whole-file fold assignment. Do not describe the old folds as independent or the new shared deterministic weather as iid.
- New Stage 2: observation and response interval both 5s; both f and gradient left Euler. It also changes initialization, nuisance history resolution, epsilon architecture and epoch budget; do not attribute every performance change solely to quadrature.
- User stopped all local experiment execution. Do not start simulator collection or training here. A800 execution is a handoff task; code/import/preflight checks are allowed.
- Only code/configurations, compact final references and final metrics are tracked. Never commit raw trajectories, checkpoints or generated run outputs. Compact references are in code/configs/seed*/reference_candidate.json; configure.py installs copies in ignored runs/ for historical evaluators. All generated runs stay untracked.

- **2026-12-03 — HVAC handoff repair:** completed missing Stage 1 collection/analysis, Stage 2 collection/splitting, feature/simulator modules, shared model dependencies and actual per-seed configs. Replaced incomplete flattened source copies with runnable `code/src` trees and portable runtime wrappers. Added FMU-only preflight (no stepping), configuration helper, reused final references, and detailed Chinese protocols/commands in both READMEs. No simulations/training executed; no new parameter errors claimed. Existing final error means/SD remain 41.71±27.82%, 11.54±3.81%, 81.63±8.81% (SD in percentage points). Next: A800 operator installs/verifies FMU, follows new_HAVC README and executes Stage 2 only.

- **2026-12-03 — HVAC verification:** Python compilation, shell syntax, actual PyFMI Stage 1/Stage 2 module imports, estimator/shared-model imports and Euler CLI help passed without running simulation/training. FMU-only SHA-256/required-variable preflight passed. Recomputed all nine archived percentage errors from original final theta files against bundled references: 59.38/8.37/76.24, 56.11/15.77/76.84, 9.64/10.49/91.80. No tracked file exceeds 500 KB; staged contents exclude runs/, raw archives, checkpoints and FMUs. Full A800 execution remains intentionally unperformed.
