"""Run or resume paired simulations. Use a separate output root for each protocol."""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[key] = "1"
import argparse, json, hashlib, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from models import simulate, test_error
from estimators import profile, nuisance, frozen, iterate, separable


def cases(group):
    if group == "smoke":
        for kind in ("scalar1", "scalar2", "mmA", "mmB", "mmC"):
            yield kind, 500, 0.01, 0.5, 0.34, 0.0
    if group == "scalar":
        for n in (2000, 5000, 10000, 20000):
            for kind in ("scalar1", "scalar2"):
                yield kind, n, 0.01 * (n / 2000) ** (-0.34), 0.5, 0.34, 0.0
    if group == "hybrid":
        for kind in ("mmA", "mmB", "mmC"):
            for rho in (0.0, 0.5, 0.8, 0.95, 0.99):
                yield kind, 10000, 0.01 * 5 ** (-0.34), rho, 0.34, 0.0
    if group == "initial":
        for kind in ("scalar2", "mmB"):
            for d in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
                yield kind, 5000, 0.01 * 2.5 ** (-0.34), 0.5, 0.34, d
    if group == "stepsize":
        for n in (5000, 10000, 20000):
            for a in (0.25, 0.30, 0.34, 0.36, 0.40, 0.50):
                yield "scalar2", n, 0.01 * (n / 2000) ** (-a), 0.5, a, 0.0
    if group == "horizon":
        for n in (2000, 5000, 10000, 20000):
            yield "scalar2", n, 20 / n, 0.5, -1.0, 0.0


def horizon(n, h, c):
    b = np.ceil(2 * np.log(n) / (c * h)) + 1
    u = (b * np.log(n) ** 2) ** (1 / 32)
    s = np.sqrt(b / n) * h**1.5 * u
    return int(np.ceil(np.log2(h * h / s)) + 2 * np.ceil(0.25 * np.log2(n)))


def job(task):
    args, case, rep, path = task
    kind, n, h, rho, alpha, delta = case
    seed = 170000 + rep
    data = simulate(kind, n, h, rho, seed)
    test = simulate(kind, 2000, h, rho, seed + 10000, paths=1)
    truth, start, lo, hi = data.spec
    group = args.group
    if group == "initial":
        start = truth * (1 + delta)
    steps = horizon(n, h, args.cmix) if args.cmix else args.steps
    if steps < 1:
        raise ValueError("invalid T")
    meta = dict(
        group=group,
        kind=kind,
        n=n,
        h=h,
        rho=rho,
        alpha=alpha,
        delta=delta,
        rep=rep,
        steps=steps,
    )
    values = []
    trace = []
    failures = {}

    def save(method, t, ok=True, se=None):
        if not np.isfinite(t).all():
            raise ArithmeticError("invalid estimate")
        metrics = test_error(data, test, t)
        if method == "oracle":
            drift = test.terms(t)[0] + test.g
            metrics = dict(
                drift_rmse=np.mean((drift - test.terms(truth)[0] - test.g) ** 2) ** 0.5,
                increment_rmse=h * np.mean((test.v - drift) ** 2) ** 0.5,
            )
        for j, (u, v) in enumerate(zip(t, truth)):
            row = dict(
                method=method,
                parameter=j + 1,
                estimate=u,
                truth=v,
                error=u - v,
                success=bool(ok),
                boundary=bool(np.isclose(u, lo[j]) or np.isclose(u, hi[j])),
                **metrics,
            )
            if se is not None:
                row.update(se=se[j], coverage=float(abs(u - v) <= 1.96 * se[j]))
            values.append(row)

    methods = ["iterative"]
    if group in ("scalar", "hybrid", "smoke"):
        methods += ["ldml", "oracle", "physics", "smd"]
        if data.z.shape[1] < 3:
            methods += ["local_linear" if data.z.shape[1] == 1 else "backfit"]
        if data.mm:
            methods += ["joint_nn"]
        else:
            methods += ["separable"]
    for method in methods:
        try:
            if method == "iterative":
                t, se, trace, extra = iterate(
                    data,
                    start,
                    seed,
                    args.epochs,
                    steps,
                    group in ("initial", "smoke"),
                    not args.unbounded,
                )
                save(method, t, se=se)
                for name, pair in extra.items():
                    save(name, *pair)
            elif method == "separable":
                save(method, *separable(data, seed, args.epochs))
            elif method == "ldml":
                nu, a = nuisance(data, start, seed, args.epochs, True)
                save(method, *frozen(data, nu, a))
            else:
                save(method, *profile(data, method))
        except Exception:
            failures[method] = traceback.format_exc()
    record = dict(meta=meta, values=values, trace=trace, failures=failures)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, default=lambda x: x.item()))
    tmp.replace(path)
    return path.name, list(failures)


def report(root):
    result = []
    traces = []
    failed = []
    for file in sorted(root.glob("cell*.json")):
        r = json.loads(file.read_text())
        m = r["meta"]
        result.extend(m | v for v in r["values"])
        traces.extend(m | v for v in r["trace"])
        failed.extend(m | dict(method=k, reason=v) for k, v in r["failures"].items())
    pd.DataFrame(failed).to_csv(root / "failures.csv", index=False)
    if not result:
        raise RuntimeError("no estimates; inspect failures.csv")
    df = pd.DataFrame(result)
    df.to_csv(root / "estimates.csv", index=False)
    keys = ["kind", "n", "h", "rho", "alpha", "delta"]
    for k in ("se", "coverage"):
        if k not in df:
            df[k] = np.nan
    summary = df.groupby(keys + ["method", "parameter"]).agg(
        completed=("rep", "size"),
        bias=("error", "mean"),
        rmse=("error", lambda x: np.sqrt(np.mean(x * x))),
        empirical_sd=("estimate", "std"),
        mean_se=("se", "mean"),
        coverage=("coverage", "mean"),
        boundary_rate=("boundary", "mean"),
        solver_success=("success", "mean"),
        drift_rmse=("drift_rmse", "mean"),
        increment_rmse=("increment_rmse", "mean"),
    )
    summary["relative_rmse_pct"] = (
        100
        * summary.rmse
        / df.groupby(keys + ["method", "parameter"]).truth.first().abs()
    )
    summary.to_csv(root / "summary.csv")
    if df.kind.str.startswith("scalar").any():
        from scipy.stats import norm

        rows = []
        for key, g in df[
            (df.method == "iterative") & df.kind.str.startswith("scalar")
        ].groupby(keys):
            e = g.error.to_numpy()
            if len(e) < 2 or e.std(ddof=1) == 0:
                continue
            z = np.sort(e / e.std(ddof=1))
            pdf = norm.pdf(norm.ppf(np.linspace(0, 1, len(z) + 1)))
            w2 = np.sqrt(max(0, 1 + np.mean(z * z) + 2 * z @ np.diff(pdf)))
            rows.append(dict(zip(keys, key)) | dict(w2=w2, reps=len(z)))
        if rows:
            pd.DataFrame(rows).to_csv(root / "w2.csv", index=False)
    if traces:
        hist = pd.DataFrame(traces)
        hist.to_csv(root / "iterations.csv", index=False)
        hist.groupby(keys + ["iteration"])[
            ["normalized", "score", "error", "lambda_min"]
        ].quantile([0.1, 0.5, 0.9]).to_csv(root / "quantiles.csv")
        hist.query("iteration == steps").to_csv(root / "terminal.csv", index=False)
        plot(root, df, hist)
    if failed:
        raise RuntimeError(
            f"{len(failed)} method failures; inspect failures.csv and use --retry"
        )


def plot(root, df, hist):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for kind, sub in df.groupby("kind"):
        group = sub.group.iloc[0]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        lines = hist[hist.kind == kind]
        if group in ("hybrid", "initial"):
            x = "rho" if group == "hybrid" else "delta"
            for method, g in sub.groupby("method"):
                tab = g.assign(sq=g.error**2).groupby(x)
                axes[0].plot(np.sqrt(tab.sq.mean()), "o-", label=method)
                axes[1].plot(tab.drift_rmse.mean(), "o-")
            axes[2].plot(
                lines.query("iteration==steps").groupby(x).lambda_min.median(), "o-"
            )
            for ax, title in zip(
                axes,
                [
                    "Parameter RMSE (pooled)",
                    "Drift RMSE",
                    "Terminal OOF min eigenvalue",
                ],
            ):
                ax.set(xlabel=x, title=title)
        else:
            for ax, col in zip(axes, ["error", "score", "normalized"]):
                for (n, a), g in lines.groupby(["n", "alpha"]):
                    q = g.groupby("iteration")[col].quantile([0.1, 0.5, 0.9]).unstack()
                    ax.plot(q.index, q[0.5], label=f"{n}, {a:g}")
                    ax.fill_between(q.index, q[0.1], q[0.9], alpha=0.12)
                ax.set(yscale="log", xlabel="iteration", title=col)
        axes[0].legend(fontsize=6)
        fig.savefig(root / f"{kind}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "group", choices=["smoke", "scalar", "hybrid", "initial", "stepsize", "horizon"]
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--cmix", type=float)
    p.add_argument("--unbounded", action="store_true")
    p.add_argument("--retry", action="store_true")
    args = p.parse_args()
    if (
        not 1 <= args.reps <= 100
        or min(args.workers, args.epochs, args.steps) < 1
        or (args.cmix is not None and args.cmix <= 0)
    ):
        p.error("1 <= reps <= 100; positive workers, epochs, steps and mixing constant")
    if args.unbounded and args.group not in ("stepsize", "horizon", "scalar"):
        p.error("Unbounded diagnostics only for scalar models")
    root = args.out / args.group
    root.mkdir(parents=True, exist_ok=True)
    spec = {
        k: v
        for k, v in vars(args).items()
        if k not in ("reps", "workers", "retry", "out")
    }
    spec["sources"] = {
        f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
        for f in ["run.py", "models.py", "estimators.py"]
    }
    manifest = root / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        p.error("Protocol changed; use a fresh --out")
    manifest.write_text(json.dumps(spec, indent=2))
    tasks = []
    for i, case in enumerate(cases(args.group)):
        for r in range(args.reps):
            path = root / f"cell{i:02d}_{r:03d}.json"
            if not path.exists() or (
                args.retry and json.loads(path.read_text())["failures"]
            ):
                tasks.append((args, case, r, path))
    with ProcessPoolExecutor(args.workers) as pool:
        for value in pool.map(job, tasks):
            print(value, flush=True)
    report(root)
