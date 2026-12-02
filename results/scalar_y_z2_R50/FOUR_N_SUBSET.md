# Four-sample-size distribution figure

This figure presents a restricted visualization of the reference Monte Carlo experiment for `N = 2,000, 5,000, 7,000, 10,000`. The complete experiment also includes `N = 20,000`; its results and interpretation remain in [`REPORT.md`](REPORT.md) and [`summary.csv`](summary.csv). The four-size figure should not be described as the complete experiment.

For each sample size, let `theta_hat_1, ..., theta_hat_50` be the successful estimates and let `s_N` be their sample standard deviation, using denominator `R - 1`. The plotted values are

\[
Z_{N,r} = (\widehat\theta_{N,r} - \theta_0)/s_N, \qquad \theta_0=2.
\]

Thus, the values are centered at the true parameter rather than at the Monte Carlo sample mean. The colored curves are Gaussian-kernel density estimates using SciPy's default bandwidth rule. The black dashed curve is the `N(0,1)` density. Each curve uses 50 independent Monte Carlo estimates; the KDEs are descriptive and their smoothness should not be interpreted as additional sampling information.

The first four sample sizes have relative RMSE values `15.26%`, `10.15%`, `9.58%`, and `6.78%`, respectively. Their truth-centered standardized Wasserstein-2 distances to `N(0,1)` are `0.374`, `0.348`, `0.216`, and `0.168`. These observed sequences decrease across the four displayed values of N. They are finite-replication results and do not establish a general monotonicity claim.

Recreate the PNG from `individual_estimates.csv` by running:

```bash
python results/scalar_y_z2_R50/plot_theta_normalized_distributions.py
```

The plotting code uses only the compact estimate file in this repository; no raw trajectories or fitted checkpoints are needed.
