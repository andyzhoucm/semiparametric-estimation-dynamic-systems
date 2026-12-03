"""Generate Stage 1 diagnostics and descriptive estimates from recorded A/B arms."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from src.features.distributed_lag import LagFeatures
from src.stage1.collect import ROOT, dump, load_config
from src.stage1.estimator import fit

X = [f"X{j}" for j in range(1, 7)]
DX = [f"d{x}_J" for x in X]
WX = [f"{x}_W" for x in X]


def arm_features(frame, step, interval):
    right = frame.loc[frame.side.eq("right")].set_index("relative_s")
    left = frame.loc[frame.side.eq("left")].set_index("relative_s")
    native_step = np.diff(left.index.to_numpy())
    if np.any(native_step != native_step[0]) or step % native_step[0] or not right.index.equals(left.index[:-1]):
        raise ValueError("Invalid sampling grid or missing side of an interval")
    left = left.iloc[::step // native_step[0]]
    ts = left.index.to_numpy()
    right = right.loc[ts[:-1]]
    lag = LagFeatures(ts, right.Q_W.to_numpy(), left.Q_W.to_numpy()[1:])
    points = left[["time_s", "room_K", "Q_W", "wall_air_loss_W"]].copy()
    points[WX] = lag.means(ts)
    starts = np.arange(ts[0] + 1800, ts[-1], interval)
    ends = starts + interval
    if interval % step:
        raise ValueError("Left-Euler response interval must be divisible by the observation step")
    substeps = interval // step
    start_idx = np.searchsorted(ts, starts)
    end_idx = np.searchsorted(ts, ends)
    if not np.array_equal(ts[start_idx], starts) or not np.array_equal(ts[end_idx], ends):
        raise ValueError("Response interval endpoints do not align with observations")
    left_idx = start_idx[:, None] + np.arange(substeps)[None, :]
    # Strict left-endpoint Euler: sum h * X(t_left) over each 30 s response row.
    windows = pd.DataFrame(points.iloc[left_idx.ravel()][WX].to_numpy().reshape(len(starts), substeps, len(DX)).sum(axis=1) * step, columns=DX)
    windows["dY_K"] = left.loc[ends, "room_K"].to_numpy() - left.loc[starts, "room_K"].to_numpy()
    for field in ("Q_W", "wall_air_loss_W"):
        left_values = right[field].to_numpy()[left_idx]
        windows[field] = left_values.sum(axis=1) * step / interval
    windows["relative_s"] = starts
    return points, windows


def pair_frames(path):
    """Read archived raw series, or a collection that has not yet been packed."""
    packed = path / "trajectories.zip"
    if not packed.exists():
        for pair in sorted(path.glob("w*_r*")):
            record = json.loads((pair / "pair.json").read_text())
            arms = [pd.read_csv(pair / f"{arm}.csv.gz", float_precision="round_trip") for arm in ("A", "B")]
            yield record, *arms
        return
    with ZipFile(packed) as archive:
        index = json.loads(archive.read("index.json"))
        for entry in index.values():
            arms = []
            for arm in ("A", "B"):
                with archive.open(entry["arms"][arm]["member"]) as stream:
                    arms.append(pd.read_csv(stream, compression="gzip", float_precision="round_trip"))
            yield entry["audit"], *arms


def build_dataset(path, read_step, interval, export=False):
    rows, features, targeting, pair_audit = [], [], [], []
    expected_pairs = json.loads((path / "completed.json").read_text())["pairs"]
    for audit, aa, bb in pair_frames(path):
        pair_audit.append(audit)
        key = {field: audit[field] for field in ("pair", "cell", "window", "dose", "repeat")}
        a, ia = arm_features(aa, read_step, interval)
        b, ib = arm_features(bb, read_step, interval)
        diff = ia - ib
        diff["relative_s"] = ia.relative_s
        diff = diff.rename(columns={"Q_W": "dQ_mean_W", "wall_air_loss_W": "dWall_loss_mean_W"})
        diff["pulse_start_s"], diff["pulse_end_s"] = audit["pulse_s"]
        rows.append(diff.assign(**key))
        deltas = a.loc[0, WX] - b.loc[0, WX]
        start, end = audit["pulse_s"]
        active = diff.relative_s.ge(start) & diff.relative_s.lt(end)
        rest = diff.relative_s.ge(end)
        targeting.append(key | {col: deltas[col] for col in WX} | {
            "pulse_delta_Q_mean_W": diff.loc[active, "dQ_mean_W"].mean(),
            "pulse_delta_energy_J": diff.loc[active, "dQ_mean_W"].sum() * interval,
            "postpulse_peak_abs_delta_Q_W": diff.loc[rest, "dQ_mean_W"].abs().max(),
            "delta_Y_at_t0_K": a.loc[0, "room_K"] - b.loc[0, "room_K"],
            "max_abs_Z": max(audit["max_abs_Z_difference"].values()),
            "max_state_gap": audit["max_state_difference_until_pulse"],
            "max_raw_pre_pulse_gap": audit["max_raw_difference_until_pulse"],
            "min_Q_either_W": min(audit[k]["min_Q_W"] for k in ("A", "B")),
            "max_cooling_either_W": max(audit[k]["max_cooling_W"] for k in ("A", "B")),
            "max_port_coil_error_W": max(audit[k]["max_port_vs_coil_W"] for k in ("A", "B")),
            "max_supply_ideal_tracking_error_K": max(audit[k]["max_supply_vs_setpoint_K"] for k in ("A", "B")),
        })
        if export:
            features.extend([f.reset_index().assign(arm=arm, **key) for arm, f in [("A", a), ("B", b)]])
    if len(rows) != expected_pairs:
        raise ValueError(f"Incomplete run in {path}")
    return pd.concat(rows, ignore_index=True), pd.concat(features, ignore_index=True) if export else None, pd.DataFrame(targeting), pair_audit


def study(rows, cfg, step, interval, env, source):
    # Duplicate deterministic replays carry equal design weight but supply no additional clusters.
    rows = rows.groupby(["cell", "window", "dose", "pulse_start_s", "pulse_end_s", "relative_s"], as_index=False)[
        [*DX, "dY_K", "dQ_mean_W", "dWall_loss_mean_W"]].mean()
    mask = rows.relative_s.ge(cfg["fit_start_min"] * 60) & rows.relative_s.lt(cfg["fit_end_min"] * 60)
    fitted = rows.loc[mask]
    x, y = fitted[DX].to_numpy(), fitted.dY_K.to_numpy()
    results = fit(x, y, fitted.cell.to_numpy(), cfg["confidence_level"])
    theta = results["theta"]
    rows["prediction_K"] = rows[DX].to_numpy() @ theta
    rows["residual_K"] = rows.dY_K - rows.prediction_K
    rows["fit"] = mask
    rows["time_since_pulse_end_s"] = rows.relative_s - rows.pulse_end_s
    rows["time_since_pulse_start_s"] = rows.relative_s - rows.pulse_start_s
    fit_res = rows.loc[mask].copy()
    fit_res["prior_residual"] = fit_res.groupby("cell").residual_K.shift()
    post = rows.loc[~mask & rows.relative_s.ge(cfg["fit_end_min"] * 60)]
    transfer_input_scale = rms(y)
    stats = {"env": env, "step_s": step, "interval_s": interval, "source": source,
             "rank": results["rank"], "gram_min_J2": results["gram_eigenvalues"][0],
             "gram_condition": results["gram_condition"], "scaled_gram_condition": results["scaled_gram_condition"],
             "n_rows": results["rows"], "trajectory_clusters": results["clusters"],
             "fit_RMSE_K": rms(fit_res.residual_K), "fit_response_RMS_K": transfer_input_scale,
             "relative_RMSE": rms(fit_res.residual_K) / transfer_input_scale,
             "postfit_RMSE_K": rms(post.residual_K), "postfit_response_RMS_K": rms(post.dY_K),
             "lag1_residual_corr": fit_res.residual_K.corr(fit_res.prior_residual),
             "residual_wall_loss_corr": fit_res.residual_K.corr(fit_res.dWall_loss_mean_W),
             "fit_max_abs_residual_K": float(fit_res.residual_K.abs().max())}
    coefficients = [{k: stats[k] for k in ("env", "step_s", "interval_s", "source")} | {
        "parameter": k, "theta_K_J": th, "cluster_se_K_J": se, "ci_low_K_J": lo, "ci_high_K_J": hi}
        for k, th, se, lo, hi in zip(X, theta, results["se"], results["low"], results["high"])]
    return rows, results, stats, coefficients


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def stability(table, confidence):
    grouped = table.groupby("parameter").theta_K_J
    out = grouped.agg(mean_K_J="mean", sd_between_env_K_J="std", observed_min_K_J="min", observed_max_K_J="max", environments="count")
    half = t.ppf((1 + confidence) / 2, out.environments - 1) * out.sd_between_env_K_J / np.sqrt(out.environments)
    return out.assign(descriptive_t_low_K_J=out.mean_K_J - half, descriptive_t_high_K_J=out.mean_K_J + half)


def sensitivity(data, confidence):
    results = []
    for env, table in data.items():
        work = table.loc[table.fit]
        for kind in ("dose", "window"):
            for label in sorted(work[kind].unique()):
                train = work[kind].eq(label) if kind == "dose" else work[kind].ne(label)
                subset = work.loc[train]
                held = work.loc[~train]
                result = fit(subset[DX].to_numpy(), subset.dY_K.to_numpy(), subset.cell, confidence)
                residual = held.dY_K - held[DX].to_numpy() @ result["theta"]
                results.append({"env": env, "check": "dose_only" if kind == "dose" else "leave_window_out",
                                "label": label, "fit_clusters": result["clusters"], "target_RMSE_K": rms(residual),
                                "target_response_RMS_K": rms(held.dY_K)} | dict(zip(X, result["theta"])))
    return pd.DataFrame(results)


def physics_diagnostics(data, properties, cfg, interval):
    """Compare restricted energy-balance probes using the same outcomes and fit intervals."""
    work = {env: frame.loc[frame.fit] for env, frame in data.items()}
    quantities = {env: frame.assign(q_J=frame.dQ_mean_W * interval,
                                    wall_loss_J=frame.dWall_loss_mean_W * interval)
                  for env, frame in work.items()}
    scores, edges = [], []
    designs = {"instantaneous_only": ["q_J"], "instantaneous_and_six_lags": ["q_J", *DX],
               "instantaneous_and_surface_flux": ["q_J", "wall_loss_J"]}
    for env, frame in quantities.items():
        props = properties[env]
        dry_gain = 1 / (props["mod.zon.roo.air.vol.dynBal.m"] * cfg["cp_J_kgK"] * props["mod.zon.roo.air.vol.dynBal.mSenFac"])
        switches = frame.time_since_pulse_start_s.eq(0) | frame.time_since_pulse_end_s.eq(0)
        switch_sse = sum(frame.loc[switches, "residual_K"]**2) / sum(frame.residual_K**2)
        for edge, col in [("onset", "time_since_pulse_start_s"), ("release", "time_since_pulse_end_s")]:
            section = frame.loc[frame[col].eq(0)]
            edges.append({"env": env, "edge": edge, "mean_actual_K": section.dY_K.mean(),
                          "mean_six_lag_predicted_K": section.prediction_K.mean(),
                          "mean_six_lag_residual_K": section.residual_K.mean(),
                          "mean_delta_Q_W": section.dQ_mean_W.mean(), "mean_delta_wall_loss_W": section.dWall_loss_mean_W.mean(),
                          "both_edges_fraction_of_six_lag_SSE": switch_sse})
        for name, columns in designs.items():
            beta = np.linalg.lstsq(frame[columns], frame.dY_K, rcond=None)[0]
            for target_env, target in quantities.items():
                residual = target.dY_K - target[columns].to_numpy() @ beta
                scores.append({"from": env, "to": target_env, "probe": name, "rmse_K": rms(residual),
                               "actual_RMS_K": rms(target.dY_K), "dry_air_gain_K_J": dry_gain,
                               "instantaneous_Q_coefficient_K_J": beta[0],
                               "surface_flux_coefficient_K_J": beta[1] if "wall_loss_J" in columns else np.nan,
                               "residual_surface_flux_corr": residual.corr(target.wall_loss_J)})
    return pd.DataFrame(scores), pd.DataFrame(edges)


def plots(out, primary, data, targeting, interval, confidence):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=True, layout="constrained")
    envs = list(data)
    for feature, ax in zip(X, axes.flat):
        p = primary[primary.parameter.eq(feature)].set_index("env").loc[envs]
        val = p.theta_K_J.to_numpy() * 1e6
        ax.errorbar(range(len(envs)), val, yerr=[val - p.ci_low_K_J * 1e6, p.ci_high_K_J * 1e6 - val], marker="o", capsize=3)
        ax.axhline(0, color="0.8", lw=1)
        ax.set_title(feature)
        ax.set_xticks(range(len(envs)), [x.split('_')[0] for x in envs])
    fig.supylabel(r"$\hat\theta$ and trajectory-cluster " + f"{confidence:.0%} interval " + r"($10^{-6}$ K/J)")
    fig.savefig(out / "coefficients.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(len(envs), 3, figsize=(14, 7), squeeze=False, layout="constrained")
    for (env, frame), (a, b, c) in zip(data.items(), axes):
        for j, trace in frame.groupby("window"):
            trace = trace.groupby("relative_s", as_index=False).residual_K.mean()
            a.plot(trace.relative_s / 60, trace.residual_K * 1000, label=f"X{j}")
        a.axvline(0, ls="--", color="0.5")
        a.axhline(0, color="0.7", lw=1)
        a.set(xlabel="Minutes relative to evaluation t0", ylabel=f"Mean residual (mK / {interval} s)", title=env)
        a.legend(ncol=3, fontsize=8)
        shown = frame[frame.fit]
        b.scatter(shown.prediction_K * 1000, shown.residual_K * 1000, s=6, alpha=0.35)
        b.axhline(0, color="0.7", lw=1)
        b.set(xlabel="Fitted temperature increment (mK)", ylabel="Residual (mK)")
        tail = frame.loc[frame.time_since_pulse_start_s.between(-60, 180)]
        for dose, trace in tail.groupby("dose"):
            trace = trace.groupby("time_since_pulse_start_s", as_index=False).residual_K.mean()
            c.plot(trace.time_since_pulse_start_s, trace.residual_K * 1000, marker="o", label=dose)
        c.axvline(0, ls="--", color="0.5")
        c.axhline(0, color="0.7", lw=1)
        c.set(xlabel="Seconds relative to pulse onset", ylabel=f"Mean residual (mK / {interval} s)")
        c.legend(fontsize=8)
    fig.savefig(out / "residuals.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(envs), figsize=(10, 4), squeeze=False, layout="constrained")
    for env, ax in zip(envs, axes.ravel()):
        q = targeting[targeting.env.eq(env)].groupby("window")[WX].mean()
        img = ax.imshow(q.to_numpy(), cmap="RdBu_r", vmin=-targeting[WX].abs().max().max(), vmax=targeting[WX].abs().max().max())
        ax.set(xticks=range(6), xticklabels=X, yticks=range(6), yticklabels=q.index, xlabel="Feature at t0", ylabel="Targeted window", title=env)
    fig.colorbar(img, ax=axes.ravel().tolist(), label="Actual mean A–B feature difference (W)")
    fig.savefig(out / "targeting.png", dpi=180)
    plt.close(fig)


def run(run_id):
    run_dir = ROOT / "runs" / run_id
    out, raw = run_dir / "results", run_dir / "raw"
    tables, figures, derived = [out / k for k in ("tables", "figures", "derived")]
    for subdir in (tables, figures, derived):
        subdir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(run_dir / "config.yaml")
    primary_step, interval = cfg["primary_step_s"], cfg["fit_interval_s"]
    stats, coeffs, grams, audits = [], [], [], []
    primary_data, primary_fit, properties, baseline_at_t0, timings = {}, {}, {}, [], []
    for env in (e["id"] for e in cfg["environments"]):
        fine = raw / f"{primary_step}s" / env
        for step in cfg["steps_s"]:
            path = raw / f"{step}s" / env
            timing = json.loads((path / "completed.json").read_text())
            timings.append({"env": env, "step_s": step} | timing)
            is_primary = step == primary_step
            versions = [(path, step, interval, "native")]
            if is_primary and step != interval:
                versions.append((path, step, step, "native_short_increment"))
            if not is_primary:
                versions.append((fine, step, interval, "decimated_from_fine"))
            for input_dir, read_step, fit_interval, source in versions:
                primary_case = is_primary and source == "native"
                rows, features, target, records = build_dataset(input_dir, read_step, fit_interval, primary_case)
                residuals, est, stat, coefficients = study(rows, cfg, step, fit_interval, env, source)
                stats.append(stat)
                coeffs.extend(coefficients)
                grams.extend({"env": env, "step_s": step, "interval_s": fit_interval, "source": source,
                              "eigen_index": j, "eigenvalue_J2": value}
                             for j, value in enumerate(est["gram_eigenvalues"], start=1))
                if primary_case:
                    primary_data[env], primary_fit[env] = residuals, est
                    properties[env] = records[0]["B"]["fmuprobe"]
                    features.to_csv(derived / f"{env}_features_{primary_step}s.csv.gz", index=False)
                    rows.to_csv(derived / f"{env}_paired_integrals.csv.gz", index=False)
                    residuals.to_csv(derived / f"{env}_residuals.csv", index=False)
                    audits.append(target.assign(env=env))
                    covariance = pd.DataFrame(est["covariance"], index=X, columns=X)
                    covariance.to_csv(tables / f"{env}_covariance.csv")
                    weather = pd.read_csv(path / "environment.csv.gz")
                    baseline_at_t0.append(weather.loc[weather.relative_s.eq(0)].assign(env=env))
    coef = pd.DataFrame(coeffs)
    primary = coef[coef.step_s.eq(primary_step) & coef.interval_s.eq(interval) & coef.source.eq("native")]
    primary.to_csv(tables / "theta_by_environment.csv", index=False)
    stability(primary, cfg["confidence_level"]).to_csv(tables / "stability.csv")
    coef.to_csv(tables / "sampling_coefficients.csv", index=False)
    pd.DataFrame(stats).to_csv(tables / "diagnostics.csv", index=False)
    pd.DataFrame(grams).to_csv(tables / "gram_eigenvalues.csv", index=False)
    pd.DataFrame(timings).to_csv(tables / "simulation_timings.csv", index=False)
    pd.concat(baseline_at_t0).to_csv(tables / "environment_at_t0.csv", index=False)
    target = pd.concat(audits)
    target.to_csv(tables / "pairing_targeting.csv", index=False)
    sensitivity(primary_data, cfg["confidence_level"]).to_csv(tables / "intervention_sensitivity.csv", index=False)
    transfers = []
    for source, result in primary_fit.items():
        for env, residuals in primary_data.items():
            work = residuals.loc[residuals.fit]
            pred = work[DX].to_numpy() @ result["theta"]
            transfers.append({"from": source, "to": env, "rmse_K": rms(work.dY_K - pred), "response_rms_K": rms(work.dY_K)})
    pd.DataFrame(transfers).to_csv(tables / "cross_environment_transfer.csv", index=False)
    physics, edges = physics_diagnostics(primary_data, properties, cfg, interval)
    physics.to_csv(tables / "diagnostic_physics_probes.csv", index=False)
    edges.to_csv(tables / "diagnostic_control_switches.csv", index=False)
    plots(figures, primary, primary_data, target, interval, cfg["confidence_level"])
    dump(out / "reference_status.json", {"status": "pilot_review_required", "frozen_reference": None,
         "reason": "Two-environment pilot only. Evaluate model fit and stability before defining a reference."})
    print(f"Stage 1 results: {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    run(parser.parse_args().run)
