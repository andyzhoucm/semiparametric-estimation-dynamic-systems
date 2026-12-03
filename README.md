# Semiparametric estimation for dynamic systems

This project studies estimation of a structural parameter in a stochastic dynamic model with an unknown nuisance drift. The repository contains the theoretical paper, experiment implementations, compact Monte Carlo results, and diagnostics.

## Reference experiment

The completed reference experiment is the nonlinear scalar-response, scalar-treatment model with two relevant covariates in [`experiments/scalar_y_z2/`](experiments/scalar_y_z2/). It uses 50 independent Monte Carlo datasets at each of five sample sizes. The complete results and their interpretation are archived in [`results/scalar_y_z2_R50/REPORT.md`](results/scalar_y_z2_R50/REPORT.md).

| N | Relative RMSE | Signed relative bias | Truth-centered standardized W₂ to N(0,1) |
|---:|---:|---:|---:|
| 2,000 | 15.26% | +3.83% | 0.374 |
| 5,000 | 10.15% | −2.63% | 0.348 |
| 7,000 | 9.58% | +0.90% | 0.216 |
| 10,000 | 6.78% | −0.28% | 0.168 |
| 20,000 | 6.23% | +1.56% | 0.301 |

The first four sample sizes show decreasing RMSE and decreasing W₂ distance. At N=20,000, RMSE decreases further, while the truth-centered W₂ distance rises; after removing the empirical location shift, the shape-only W₂ is 0.159. The report discusses the finite-replication uncertainty and interpretation. These are exploratory Monte Carlo results, not a verification of the asymptotic theorem.

## Four-sample-size distribution figure

The figure below displays the four runs with N ≤ 10,000. Each colored curve is a Gaussian-kernel density estimate of
\[
Z_N = (\widehat\theta - \theta_0)/s_N,
\]
where \(s_N\) is the sample standard deviation of the 50 estimates at that N. The black dashed curve is the standard normal density. The normalization is centered at the true parameter, so any empirical location shift remains visible. Each density is estimated from 50 replications.

This is a four-size subset for visualization; the full reference experiment also includes N=20,000 and its result remains part of the project record above and in the complete report.

![Truth-centered normalized theta distributions for four sample sizes](results/scalar_y_z2_R50/theta_normalized_distributions_4N.png)

The figure's methods and paper-ready description are in [`results/scalar_y_z2_R50/FOUR_N_SUBSET.md`](results/scalar_y_z2_R50/FOUR_N_SUBSET.md). Recreate it with:

```bash
python results/scalar_y_z2_R50/plot_theta_normalized_distributions.py
```

## Paper and reproduction

The paper source is [`paper/article.tex`](paper/article.tex). It develops an orthogonal score and a cross-fitted iterative estimator under stated assumptions. The current experiment has known finite-sample design limitations documented in the result report; its output should not be presented as proof of the theoretical claims.

Install dependencies with `pip install -r requirements.txt`. Raw trajectories and intermediate per-replication artifacts remain outside Git. The repository stores compact summaries, reports, figures, code, configuration, and provenance-level metadata. New Monte Carlo runs should write to a fresh output directory rather than overwrite archived results.

Project handoff notes, experiment records, and open diagnostics are maintained in [`AGENTS.md`](AGENTS.md).

## HVAC archives

`old_HAVC/` records the completed three-seed BESTEST Air comparison and its final metrics. `new_HAVC/` contains the code and configurations for the pending 5-second left-endpoint Euler Stage 2 experiment; it is intentionally result-free until execution on the A800 machine. See each directory's README for the full setting and the precise difference between the two experiments.

For an AI/operator taking over the HVAC project, start with the complete [Stage 1/Stage 2 protocol](old_HAVC/README.md) and [5-second Euler execution handoff](new_HAVC/README.md). They include the exact BESTEST Air FMU identity, actual variable reads, paired calibration, data generation, per-seed references, fold limitations and commands. No simulator run or training is started by cloning or configuring the project.
