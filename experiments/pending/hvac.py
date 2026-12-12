"""Fresh HVAC benchmark. Split PyFMI collection from sklearn / torch fitting."""

import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse, json, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def generate(code, name, config):
    from src.stage2.repo_euler import transform

    run = code / "runs" / name
    if not (run / "manifest.json").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.stage2.generate",
                "--run",
                name,
                "--config",
                str(config),
                "--jobs",
                "2",
            ],
            cwd=code,
            check=True,
        )
    if read(run / "config.yaml") != read(config):
        raise ValueError("changed config")
    if not (run / "integration.json").exists():
        transform(run)


def collect(code, folder, seed):
    from src.stage1.collect import collect as pairs
    from src.stage1.screen import screen_one
    from src.stage1.analyze import build_dataset, DX

    config = code / "configs" / f"seed{seed}"
    cfg = read(config / "data.json")
    generate(code, f"pending{seed}", config / "data.json")
    out = folder / "validation"
    out.mkdir(exist_ok=True)
    natural = out / "natural.json"
    if not natural.exists():
        traces = [
            dict(cfg["trajectories"][0], id=f"d{day:03}", start_day_of_year=day, days=1)
            for day in [8, 9]
        ]
        write(natural, dict(cfg, trajectories=traces))
    generate(code, "pending_test", natural)
    if (out / "pairs.csv.gz").exists():
        return
    # Shared withheld dates, outside all five calibration and natural records.
    source = read(sorted((code / "configs").glob("seed*/stage1.json"))[0])
    candidates = [
        dict(source["environments"][0], day_of_year=d, id=f"d{d:03}_05", t0_hour=5)
        for d in (349, 351, 353, 355, 357, 359, 361, 363)
    ]
    for path in (code / "configs").glob("seed*"):
        train_days = {
            d
            for t in read(path / "data.json")["trajectories"]
            for d in range(t["start_day_of_year"], t["start_day_of_year"] + t["days"])
        }
        train_days.update(
            e["day_of_year"] for e in read(path / "stage1.json")["environments"]
        )
        if train_days & {8, 9, *[e["day_of_year"] for e in candidates]}:
            raise ValueError("day overlap")
    source.update(environments=candidates, repeats=1)
    path = out / "ab.json"
    if path.exists():
        source = read(path)
    else:
        write(path, source)
    tables = []
    for env in source["environments"]:
        key = env["id"]
        check = out / f"{key}.csv"
        if not check.exists():
            pd.DataFrame(screen_one(source, env, out)).to_csv(check, index=False)
        if not pd.read_csv(check).eligible.all():
            continue
        raw = out / "raw" / "5s" / key
        if not (raw / "completed.json").exists():
            pairs(path, "pending_test", key, 5, raw_root=out / "raw")
        rows = build_dataset(raw, 5, 5)[0]
        rows["dQ_J"] = 5 * rows.dQ_mean_W
        rows = rows[
            (rows.relative_s >= 60 * source["fit_start_min"])
            & (rows.relative_s < 60 * source["fit_end_min"])
        ]
        tables.append(
            rows[["pair", "relative_s", "dY_K", "dQ_J", *DX]].assign(environment=key)
        )
        if len(tables) == 3:
            break
    if len(tables) < 3:
        raise RuntimeError("insufficient physically eligible A/B environments")
    tmp = out / "pairs.tmp"
    pd.concat(tables).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(out / "pairs.csv.gz")


def solve(d, y, w):
    root = np.sqrt(w)
    t, _, rank, _ = np.linalg.lstsq(d * root[:, None], y * root, rcond=None)
    if rank != d.shape[1]:
        raise ValueError("rank-deficient structural design")
    return t


def fits(x, d, y, splits, w, seed, epochs=12, steps=10, trees=100):
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.preprocessing import StandardScaler
    from models import mlp, spline

    yield "physics_ols", solve(d, y, w)
    # Partial out unpenalized additive spline controls by weighted projection.
    b = np.column_stack((np.ones(len(y)), spline(x)))
    u = np.column_stack((y, d))
    beta = np.linalg.lstsq(
        b * np.sqrt(w[:, None]), u * np.sqrt(w[:, None]), rcond=1e-9
    )[0]
    v = u - b @ beta
    yield "spline_profile", solve(v[:, 1:], v[:, 0], w)
    for name in ("rf_plr", "boost_plr", "mlp_plr"):
        pred = np.full_like(u, np.nan)
        for k, (_, tr, va, te) in enumerate(splits):
            if name == "mlp_plr":
                pred[te, 0] = mlp(x, u[:, :1], tr, va, te, seed + k, epochs).ravel()
                pred[te, 1:] = mlp(x, d, tr, va, te, seed + 10 + k, epochs)
            else:
                model = (
                    RandomForestRegressor(
                        n_estimators=trees,
                        min_samples_leaf=30,
                        max_features=0.7,
                        random_state=seed + k,
                        n_jobs=1,
                    )
                    if name == "rf_plr"
                    else MultiOutputRegressor(
                        HistGradientBoostingRegressor(
                            max_iter=trees,
                            min_samples_leaf=30,
                            early_stopping=False,
                            random_state=seed + k,
                        )
                    )
                )
                scale = StandardScaler().fit(u[tr])
                model.fit(x[tr], scale.transform(u[tr]))
                pred[te] = scale.inverse_transform(model.predict(x[te]))
        if not np.isfinite(pred).all():
            raise ValueError("OOF alignment")
        a = d - pred[:, 1:]
        yield name, solve(a, y - pred[:, 0], w)
    # Matched MLP-PLR and iterative use identical OOF m, X, validation, seeds.
    theta = np.zeros(d.shape[1])
    mat = a.T @ (w[:, None] * a) + 25 / len(y) * np.eye(len(theta))
    for i in range(steps):
        r = y - d @ theta
        eps = pred[:, 0].copy()
        if i:
            for k, (_, tr, va, te) in enumerate(splits):
                eps[te] = mlp(x, r[:, None], tr, va, te, seed + k, epochs).ravel()
        theta += np.linalg.solve(mat, a.T @ (w * (r - eps)))
    yield "mlp_iterative", theta


def load(run):
    from src.stage2.dml import load_natural, tokens, D

    cfg = read(run / "config.yaml")
    if (
        cfg["step_s"] != 5
        or cfg["fit_interval_s"] != 5
        or "left-endpoint" not in read(run / "integration.json")["gradient_operator"]
    ):
        raise ValueError("require strict Euler")
    df = load_natural(run, cfg, None)
    if not len(df) or (df.end_s - df.start_s != 5).any():
        raise ValueError("invalid intervals")
    # Drop t+5 and constant offset. Only -1800, -600 and 0 are exposed.
    if cfg["history_offsets_s"] != [-1800, -600, 0]:
        raise ValueError("unexpected history")
    x = tokens(df, cfg)[:, :-1, :-1].reshape(len(df), -1).astype(float)
    return df, x, df[D].to_numpy(float), df.delta_Y_K.to_numpy(float)


def fit(code, folder, seed):
    from src.stage2.cold_refit import fold_plan
    from src.stage2.dml import weights

    run = code / "runs" / f"pending{seed}"
    df, x, d, y = load(run)
    config = code / "configs" / f"seed{seed}"
    if read(run / "config.yaml") != read(config / "data.json") or len(df) < 44000:
        raise ValueError("config/eligibility")
    rc = read(config / "dml.json")
    fold, splits = fold_plan(df, rc)
    for _, tr, va, te in splits:
        if not min(len(tr), len(va), len(te)) or len(
            np.unique(np.r_[tr, va, te])
        ) != len(tr) + len(va) + len(te):
            raise ValueError("split")
    estimates = {k: v.tolist() for k, v in fits(x, d, y, splits, weights(fold), seed)}
    write(
        folder / f"{seed}.json",
        dict(rows=len(df), splits=[s[0] for s in splits], theta=estimates),
    )


def evaluate(code, folder, seed):
    from src.stage2.dml import NAMES
    from sklearn.ensemble import HistGradientBoostingRegressor

    rec = read(folder / f"{seed}.json")
    run = code / "runs" / f"pending{seed}"
    _, x, d, y = load(run)
    _, xx, dd, yy = load(code / "runs/pending_test")
    if len(y) != rec["rows"]:
        raise ValueError("different run")
    ode = run / "results/fits/neural_ode/fit.json"
    if ode.exists():
        fit = read(ode)
        if fit["parameter_order"] != NAMES:
            raise ValueError("ODE order")
        rec["theta"]["neural_ode"] = fit["theta_K_J"]
    ref = read(code.parent / "references" / f"seed{seed}.json")
    if ref["parameter_order"] != NAMES:
        raise ValueError("order")
    truth = np.array(ref["theta"])
    ab = folder / "validation/pairs.csv.gz"
    rows = []
    for name, coef in rec["theta"].items():
        t = np.array(coef)
        row = dict(
            seed=seed,
            method=name,
            rows=len(y),
            **dict(zip(NAMES, t)),
            reference_error_pct=100 * np.linalg.norm(t - truth) / np.linalg.norm(truth),
        )
        # Same background refit for every coefficient vector; no test data in training.
        background = HistGradientBoostingRegressor(
            early_stopping=False, random_state=seed
        ).fit(x, y - d @ t)
        row["recalibrated_increment_rmse_K"] = np.sqrt(
            np.mean((yy - dd @ t - background.predict(xx)) ** 2)
        )
        if ab.exists():
            pairs = pd.read_csv(ab)
            design = pairs[["dQ_J", *[f"dX{i}_J" for i in range(1, 7)]]].to_numpy()
            diff = pairs.dY_K - design @ t
            row["paired_increment_rmse_K"] = np.sqrt(np.mean(diff**2))
            keys = [pairs.environment, pairs.pair]
            row["paired_cumulative_rmse_K"] = np.sqrt(
                np.mean(diff.groupby(keys).cumsum() ** 2)
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / f"{seed}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["collect", "fit", "ode", "evaluate"])
    p.add_argument("workspace", type=Path)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    base = a.workspace.resolve()
    code = base / "code"
    sys.path.insert(0, str(code))
    folder = base / "pending"
    folder.mkdir(exist_ok=True)
    seeds = read(base / "workspace_manifest.json")["seeds"]
    if a.seed is not None and a.seed not in seeds:
        p.error("seed outside workspace")
    for seed in seeds:
        if a.seed is not None and seed != a.seed:
            continue
        if a.mode == "ode":
            run = f"pending{seed}"
            config = code / "configs" / f"seed{seed}"
            ode_config = folder / f"ode{seed}.json"
            merged = {**read(config / "g.json"), **read(config / "dml.json")}
            write(ode_config, merged)
            if not (code / "runs" / run / "results/fits/neural_ode/fit.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.stage2.neural_ode",
                        "--run",
                        run,
                        "--config",
                        str(ode_config),
                        "--epochs",
                        "300",
                    ],
                    cwd=code,
                    check=True,
                )
        else:
            globals()[a.mode](code, folder, seed)
    if a.mode == "evaluate" and a.seed is None:
        df = pd.concat([pd.read_csv(folder / f"{s}.csv") for s in seeds])
        df.to_csv(folder / "comparison.csv", index=False)
        df.groupby("method")[[k for k in df if "rmse" in k or "error" in k]].agg(
            ["mean", "std", "median"]
        ).to_csv(folder / "summary.csv")
