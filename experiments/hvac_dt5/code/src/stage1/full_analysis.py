"""Calibrate instantaneous supply heat and six lag averages on heating-only pairs."""
from datetime import date, timedelta
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage1.analyze import DX, WX, build_dataset, rms
from src.stage1.collect import dump
from src.stage1.estimator import fit

PARAMETERS = ["beta_Q", *(f"theta_{j}" for j in range(1, 7))]
DESIGN = ["dQ_J", *DX]


def fit_frame(frame, confidence):
    return fit(frame[DESIGN].to_numpy(), frame.dY_K.to_numpy(), frame.cell.to_numpy(), confidence)


def errors(frame, theta):
    residual = frame.dY_K - frame[DESIGN].to_numpy() @ theta
    scale = rms(frame.dY_K)
    return {"RMSE_K": rms(residual), "response_RMS_K": scale, "relative_RMSE": rms(residual) / scale}


def summarize(draws, conf):
    return np.quantile(draws, [(1 - conf) / 2, (1 + conf) / 2], axis=0)


def reference_summary(theta, envs, cfg):
    """Equal environment mean; resample calendar dates as blocks for precision."""
    dates = np.asarray([e["day_of_year"] for e in envs])
    groups = np.unique(dates)
    # Count the observations from each sampled date so that the bootstrap estimate
    # reduces to the same equal-environment average when each date appears once.
    rng = np.random.default_rng(cfg["seed"])
    day_vectors = np.stack([theta[dates == day].sum(axis=0) for day in groups])
    day_count = np.array([sum(dates == day) for day in groups])
    counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    bootstrap = (counts @ day_vectors) / (counts @ day_count)[:, None]
    lo, hi = summarize(bootstrap, cfg["confidence_level"])
    return pd.DataFrame({"parameter": PARAMETERS, "equal_env_mean_K_J": theta.mean(axis=0),
                         "between_env_SD_K_J": theta.std(axis=0, ddof=1), "min_K_J": theta.min(axis=0), "max_K_J": theta.max(axis=0),
                         "date_block_bootstrap_ci_low_K_J": lo, "date_block_bootstrap_ci_high_K_J": hi}), np.cov(bootstrap, rowvar=False)


def cross_environment(data, estimates, envs):
    day = {e["id"]: e["day_of_year"] for e in envs}
    hours = {e["id"]: e["t0_hour"] for e in envs}
    rows = []
    for env, full in data.items():
        validation = full[full.in_fit]
        for scope, train in (("within_environment", [env]),
                             ("leave_calendar_day_out", [e for e in data if day[e] != day[env]]),
                             ("other_occupancy_regime", [e for e in data if hours[e] != hours[env]])):
            if train:
                theta = np.mean([estimates[e]["theta"] for e in train], axis=0)
                rows.append({"env": env, "check": scope, "training_environments": len(train)} | errors(validation, theta))
    return pd.DataFrame(rows)


def plot_results(plots, theta, summary, environments, residuals, cfg):
    ids = [e["id"] for e in environments]
    pretty = [f"{e['id'][:5]} {e['t0_hour']:02d}h" for e in environments]
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), layout="constrained")
    for j, (key, ax) in enumerate(zip(PARAMETERS, axes.flat)):
        p = theta[theta.parameter.eq(key)].set_index("env").loc[ids]
        val = p.theta_K_J.to_numpy() * 1e6
        ax.errorbar(range(len(ids)), val, yerr=[val - p.cluster_low_K_J * 1e6, p.cluster_high_K_J * 1e6 - val], marker="o", ms=3, capsize=2)
        ax.axhline(summary.iloc[j].equal_env_mean_K_J * 1e6, ls="--", color="0.35", lw=1)
        ax.set_title("Immediate heat" if j == 0 else f"Lag {j}: {cfg['windows_min'][j-1][0]}–{cfg['windows_min'][j-1][1]} min")
        ax.set_xticks(range(len(pretty)), pretty, rotation=55, ha="right", fontsize=7)
    axes.flat[-1].set_axis_off()
    fig.supylabel(r"Coefficient with trajectory cluster interval ($10^{-6}$ K/J)")
    fig.savefig(plots / "coefficients.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for column, (edge, title) in enumerate((("pulse_start_s", "Centring on pulse onset"), ("pulse_end_s", "Centring on override release"))):
        temp = residuals.assign(edge_s=residuals.relative_s - residuals[edge])
        temp = temp[temp.edge_s.between(-120, 300)]
        for i, period in enumerate(("occupied", "unoccupied")):
            ax = axes[i, column]
            for env, sub in temp[temp.occupancy_regime.eq(period)].groupby("env"):
                center = sub.groupby("edge_s").residual_K.mean() * 1e3
                ax.plot(center.index, center, lw=1, alpha=.75, label=env)
            ax.axvline(0, ls="--", lw=1, color="0.4")
            ax.axhline(0, lw=1, color="0.7")
            ax.set(title=f"{title} · {period}", xlabel="Seconds from switch", ylabel="Mean residual (mK per 30 s)")
            if period == "unoccupied":
                ax.legend(fontsize=8)
    fig.savefig(plots / "switch_residuals.png", dpi=170)
    plt.close(fig)


def analyze_full(run: Path, cfg):
    results = run / "results"
    tables, plots, derived = [results / k for k in ("tables", "figures", "derived")]
    for directory in (tables, plots, derived):
        directory.mkdir(parents=True, exist_ok=True)
    interval, step, confidence = [cfg[k] for k in ("fit_interval_s", "primary_step_s", "confidence_level")]
    estimates, data, coefficients, diagnostics, spectrum, targeting, environments, sensitivities, covariance = {}, {}, [], [], [], [], [], [], []
    # Write derived tables one environment at a time to keep memory proportional to one environment.
    for i, env in enumerate(cfg["environments"]):
        key = env["id"]
        raw = run / "raw" / f"{step}s" / key
        audit = json.loads((raw / "completed.json").read_text())
        rows, features, target, records = build_dataset(raw, step, interval, export=True)
        if not audit["all_A_repeats_identical_within_cell"] or not audit["all_B_replays_identical"]:
            raise ValueError(f"Unexpected nonidentical simulation replays in {key}; original data are retained")
        points = pd.concat([features[features.arm.eq("A")].drop_duplicates(["cell", "relative_s"]),
                            features[features.arm.eq("B")].drop_duplicates(["relative_s"]).assign(cell="baseline")])
        points[["arm", "cell", "relative_s", "time_s", "room_K", "Q_W", *WX]].assign(env=key).to_csv(
            derived / "features.csv.gz", mode="a" if i else "w", header=i == 0, index=False)
        rows = rows.groupby(["cell", "window", "dose", "pulse_start_s", "pulse_end_s", "relative_s"], as_index=False)[
            [*DX, "dY_K", "dQ_mean_W", "dWall_loss_mean_W"]].mean()
        rows["dQ_J"] = rows.dQ_mean_W * interval
        rows["in_fit"] = rows.relative_s.ge(cfg["fit_start_min"] * 60) & rows.relative_s.lt(cfg["fit_end_min"] * 60)
        observed = rows[rows.in_fit]
        result = fit_frame(observed, confidence)
        estimates[key] = result
        rows["predicted_K"] = rows[DESIGN].to_numpy() @ result["theta"]
        rows["residual_K"] = rows.dY_K - rows.predicted_K
        conditions = pd.read_csv(raw / "environment.csv.gz").query("relative_s == 0").iloc[0]
        regime = "occupied" if conditions.occupancy_people > 0 else "unoccupied"
        rows["env"], rows["occupancy_regime"] = key, regime
        data[key] = rows
        rows.to_csv(derived / "paired_intervals_and_residuals.csv.gz", mode="a" if i else "w", header=i == 0, index=False)
        targeting.append(target.assign(env=key))
        summary = {"env": key, "model_calendar": str(date(2001, 1, 1) + timedelta(days=env["day_of_year"]-1))[5:],
                   "day_of_year": env["day_of_year"], "hour": env["t0_hour"], "outdoor_C": conditions.outdoor_K - 273.15,
                   "ghi_W_m2": conditions.ghi_W_m2, "occupancy_people": conditions.occupancy_people, "occupancy_regime": regime}
        environments.append(summary | audit)
        for j, param in enumerate(PARAMETERS):
            coefficients.append({"env": key, "parameter": param, "theta_K_J": result["theta"][j],
                                 "cluster_SE_K_J": result["se"][j], "cluster_low_K_J": result["low"][j], "cluster_high_K_J": result["high"][j]})
            spectrum.append({"env": key, "index": j+1, "eigenvalue_J2": result["gram_eigenvalues"][j]})
            covariance.extend({"env": key, "row": param, "column": other, "covariance": result["covariance"][j, k]}
                              for k, other in enumerate(PARAMETERS))
        fitted = rows[rows.in_fit].copy()
        fitted["prior_residual_K"] = fitted.groupby("cell").residual_K.shift()
        switches = fitted.relative_s.eq(fitted.pulse_start_s) | fitted.relative_s.eq(fitted.pulse_end_s)
        tail = rows[~rows.in_fit & rows.relative_s.ge(cfg["fit_end_min"] * 60)]
        probe = records[0]["B"]["fmuprobe"]
        capacity_inv = 1 / (cfg["cp_J_kgK"] * probe["mod.zon.roo.air.vol.dynBal.m"] * probe["mod.zon.roo.air.vol.dynBal.mSenFac"])
        diagnostics.append({"env": key, "rank": result["rank"], "minimum_gram_eigenvalue_J2": result["gram_eigenvalues"][0],
                            "gram_condition": result["gram_condition"], "column_scaled_gram_condition": result["scaled_gram_condition"],
                            "fit_rows": result["rows"], "trajectory_clusters": result["clusters"],
                            "naive_air_capacity_inverse_K_J": capacity_inv, "peak_residual_K": fitted.residual_K.abs().max(),
                            "switch_SSE_fraction": sum(fitted.loc[switches, "residual_K"]**2) / sum(fitted.residual_K**2),
                            "within_cluster_lag1_residual_corr": fitted.residual_K.corr(fitted.prior_residual_K),
                            "residual_surface_flux_corr": fitted.residual_K.corr(fitted.dWall_loss_mean_W),
                            "tail_RMSE_K": rms(tail.residual_K), "tail_actual_RMS_K": rms(tail.dY_K)} | errors(fitted, result["theta"]))
        for variable in ("dose", "window"):
            for level in sorted(observed[variable].unique()):
                held = observed[variable].eq(level)
                estimate = fit_frame(observed[~held], confidence)
                sensitivities.append({"env": key, "held_type": variable, "held_level": level,
                                      **dict(zip(PARAMETERS, estimate["theta"])), **errors(observed[held], estimate["theta"])})
        print(f"Analyzed {key}: rank {result['rank']}, fit RMSE {diagnostics[-1]['RMSE_K']:.5f} K", flush=True)

    theta = pd.DataFrame(coefficients)
    summary, boot_cov = reference_summary(np.stack([x["theta"] for x in estimates.values()]), cfg["environments"], cfg)
    validation = cross_environment(data, estimates, cfg["environments"])
    table_data = {"environment_conditions": pd.DataFrame(environments), "theta_by_environment": theta,
                  "reference_estimate": summary, "fit_diagnostics": pd.DataFrame(diagnostics), "gram_spectrum": pd.DataFrame(spectrum),
                  "trajectory_cluster_covariance": pd.DataFrame(covariance), "pairing_and_targeting": pd.concat(targeting),
                  "held_out_predictions": validation, "intervention_sensitivity": pd.DataFrame(sensitivities)}
    for name, frame in table_data.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    pd.DataFrame(boot_cov, index=PARAMETERS, columns=PARAMETERS).to_csv(tables / "reference_bootstrap_covariance.csv")
    plot_results(plots, theta, summary, cfg["environments"], pd.concat(data.values(), ignore_index=True), cfg)
    confidence_interval = summary[["date_block_bootstrap_ci_low_K_J", "date_block_bootstrap_ci_high_K_J"]].to_numpy().tolist()
    candidate = {"schema": "bestest_air.stage1.reference.v1", "status": "awaiting_review",
         "model": cfg["model"], "parameter_order": PARAMETERS, "coefficient_unit": "K/J",
         "theta": summary.equal_env_mean_K_J.to_list(), "confidence_level": confidence, "confidence_interval": confidence_interval,
         "bootstrap_covariance_K2_J2": boot_cov.tolist(), "weighting": "equal environment", "bootstrap_cluster": "simulator calendar date",
         "environments": len(estimates), "distinct_dates": len({e["day_of_year"] for e in cfg["environments"]}),
         "windows_min": cfg["windows_min"], "cp_J_kgK": cfg["cp_J_kgK"],
         "response_interval_s": interval, "primary_step_s": step,
         "conditions": "heating only; simulator calibration for the specified paired intervention and integration protocol"}
    frozen_path = results / "reference.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if not all(key in frozen and frozen[key] == value for key, value in candidate.items() if key != "status"):
            raise ValueError("Recomputed result differs from the frozen reference. Use a new run ID to recalibrate.")
    else:
        dump(results / "reference_candidate.json", candidate)
    print(f"Wrote the seven-parameter fit and diagnostics to {results}", flush=True)
