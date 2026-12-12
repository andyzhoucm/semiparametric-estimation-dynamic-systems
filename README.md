# Semiparametric estimation for dynamic systems

This repository contains two final experiment records.

## Scalar dynamic DML

The nonlinear scalar-Y, scalar-D, two-covariate experiment is implemented in `experiments/scalar_y_z2/` and summarized in `results/scalar_y_z2_R50/`. The retained sample sizes are N=2,000, 5,000, 7,000, and 10,000, with 50 Monte Carlo replications per size. Relative RMSE is 15.26%, 10.15%, 9.58%, and 6.78%; truth-centered standardized W2 distances are 0.374, 0.348, 0.216, and 0.168.

The four-sample-size normalized-theta figure is `results/scalar_y_z2_R50/theta_normalized_distributions_4N.png`. Its black dashed curve is N(0,1); the colored curves are KDEs of estimates centered at the true parameter and divided by the Monte Carlo sample standard deviation.

## HVAC strict 5-second left Euler

The final HVAC implementation and portable recipes are in `experiments/hvac_dt5/`. Both the structural term and its gradient use the left endpoint of each 5-second interval. Stage 1 uses paired A/B interventions and seven-parameter SVD OLS calibration; Stage 2 uses natural thermostat trajectories, cross-fitted iterative DML, a single-step PLR DML comparator, and a Neural ODE MSE comparator.

The five eligible seed results are in `results/hvac_dt5_five_seed_20261203/`. Every retained dataset has at least 44,000 active-heating 5-second intervals. The report contains the method definitions, parameter errors, validation checks, and limitations. Raw FMU trajectories, checkpoints, and generated runs remain outside Git.

Use `experiments/hvac_dt5/code/prepare_suite.py` to create a fresh external workspace after downloading the verified BESTEST Air FMU. The script validates the FMU checksum and copies only code, configurations, and calibration candidates; it does not start simulation or training.

The Stage 1 references are calibration candidates marked `awaiting_review`, not verified physical truth. The five HVAC configurations share a deterministic simulator/weather year and are not iid Monte Carlo replications.

Install dependencies with `pip install -r requirements.txt` for the scalar experiment. HVAC runtime dependencies and FMU installation are documented in `experiments/hvac_dt5/README.md`.

## Pending experiments

See the [server handoff](experiments/pending/SERVER_PROMPT.md) and [protocol](experiments/pending/README.md) for the new simulations and seven-configuration HVAC benchmark. The archived results above predate this protocol.
