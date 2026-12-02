"""Legacy model, two independent long paths, full unbounded DML updates."""

import json, hashlib, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from config import ROOT, configuration
from smooth_simulator import simulate
from simulator import observations
from legacy_core import (
    THETA0,
    LOWER,
    UPPER,
    fit_regressor,
    targets,
    features,
    score_arrays,
)


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def model_fit(x, y, split, cfg, seed):
    import torch

    torch.set_num_threads(1)
    predict, curve = fit_regressor(x, y, split, cfg, seed)
    pred = predict(x[split["test"]])
    mean = y[split["train"]].mean(0)
    metrics = {}
    for name, ix in split.items():
        value = predict(x[ix])
        mse = np.mean((value - y[ix]) ** 2, axis=0)
        base = np.mean((mean - y[ix]) ** 2, axis=0)
        metrics[name] = dict(
            rows=len(ix),
            MSE=mse.tolist(),
            RMSE=np.sqrt(mse).tolist(),
            baseline_MSE=base.tolist(),
            baseline_RMSE=np.sqrt(base).tolist(),
            improvement=(1 - mse / base).tolist(),
        )
    val = [z for z in curve if z["split"] == "validation" and z["epoch"] > 0]
    best = min(val, key=lambda z: z["rmse_normalized"])
    return pred, dict(
        metrics=metrics,
        learning_curve=curve,
        best_epoch=best["epoch"],
        epochs=len(val),
        validation_final_over_best=val[-1]["rmse_normalized"] / best["rmse_normalized"],
        overfit=bool(val[-1]["rmse_normalized"] > 1.1 * best["rmse_normalized"]),
        input_dim=x.shape[1],
        output_dim=y.shape[1],
        test_used_for_selection=True,
        selection_validation_is_other_independent_trajectory=True,
    )


def main():
    cfg = configuration()
    out = ROOT / "results"
    write(out / "config.json", cfg)
    start = time.monotonic()
    print(
        "Legacy3-state,4-parameter model;2 long trajectories, full unconstrained updates",
        flush=True,
    )
    try:
        endpoint, meta = simulate(cfg)
        np.savez_compressed(out / "trajectories.npz", states=endpoint, h=cfg["h"])
        write(out / "data_generation.json", meta)
        w = observations(endpoint)
        x = features(w, "start")
        n = cfg["N"] // 2
        fold = np.repeat(np.arange(2), n)
        assert len(w["dy"]) == cfg["N"]
        splits = []
        gap = int(np.ceil(1.0 / cfg["h"]))
        for held in range(2):
            pool = np.flatnonzero(fold != held)
            cut = int(len(pool) * (1 - cfg["validation_fraction"]))
            split = dict(
                train=pool[: cut - gap],
                validation=pool[cut:],
                test=np.flatnonzero(fold == held),
            )
            splits.append(split)
        np.savez_compressed(
            out / "splits.npz",
            **{
                f"fold{k}_{role}": ix
                for k, s in enumerate(splits)
                for role, ix in s.items()
            },
        )
        theta = np.array(cfg["theta_init"])
        history = []
        status = "horizon_complete"
        with ProcessPoolExecutor(max_workers=4) as executor:
            for t in range(cfg["iterations"] + 1):
                et, gt, grad = targets(w, theta, cfg["h"], cfg)
                if not all(np.isfinite(z).all() for z in [et, gt, grad]):
                    status = "nonfinite_targets"
                    break
                predictions = [{} for _ in range(2)]
                futuremap = {}
                for k, split in enumerate(splits):
                    for name, target, offset in [("epsilon", et, 0), ("G", gt, 1)]:
                        f = executor.submit(
                            model_fit,
                            x,
                            target,
                            split,
                            cfg,
                            cfg["seed"] + 3 + 100 * k + offset,
                        )
                        futuremap[f] = (k, name)
                diagnostics = [{} for _ in range(2)]
                for f in as_completed(futuremap):
                    k, name = futuremap[f]
                    pred, stats = f.result()
                    predictions[k][name] = pred
                    diagnostics[k][name] = stats
                scores = []
                matrices = []
                for k, split in enumerate(splits):
                    ix = split["test"]
                    sc, M = score_arrays(
                        et[ix], grad[ix], predictions[k]["epsilon"], predictions[k]["G"]
                    )
                    scores.append(sc)
                    matrices.append(M)
                score = np.concatenate(scores).mean(0)
                M = np.mean(matrices, axis=0)
                ev = np.linalg.eigvalsh(M)
                if not (np.isfinite(score).all() and np.isfinite(M).all()):
                    status = "nonfinite_score"
                    break
                record = dict(
                    iteration=t,
                    theta_input=theta.tolist(),
                    error=(theta - THETA0).tolist(),
                    error_norm=float(np.linalg.norm(theta - THETA0)),
                    score=score.tolist(),
                    score_norm=float(np.linalg.norm(score)),
                    integral_score_norm=float(cfg["h"] ** 2 * np.linalg.norm(score)),
                    M_normalized=M.tolist(),
                    eigenvalues_normalized=ev.tolist(),
                    condition_number=float(ev[-1] / ev[0]) if ev[0] > 0 else None,
                    ridge_normalized=cfg["ridge"],
                    ridge_integral_scale=cfg["ridge"] * cfg["h"] ** 2,
                    nuisance=diagnostics,
                )
                if t < cfg["iterations"]:
                    direction = np.linalg.solve(M + cfg["ridge"] * np.eye(4), score)
                    proposed = theta - direction
                    if not np.isfinite(proposed).all():
                        status = "nonfinite_update"
                        break
                    record.update(
                        theta_output=proposed.tolist(),
                        step_norm=float(np.linalg.norm(direction)),
                        outside_old_box=bool(
                            np.any(proposed < LOWER) or np.any(proposed > UPPER)
                        ),
                    )
                    theta = proposed
                history.append(record)
                write(out / f"round_{t:02d}.json", record)
                print(
                    f"Iteration{t}: theta_input={record['theta_input']},score={record['score_norm']:.6g},next={record.get('theta_output')}",
                    flush=True,
                )
        result = dict(
            status=status,
            theta=theta.tolist(),
            true_theta=THETA0.tolist(),
            error=(theta - THETA0).tolist(),
            error_norm=float(np.linalg.norm(theta - THETA0)),
            history=history,
            elapsed_seconds=time.monotonic() - start,
            configuration=cfg,
        )
        write(out / "estimate.json", result)
        print(
            "Finished",
            status,
            theta.tolist(),
            "elapsed",
            result["elapsed_seconds"],
            flush=True,
        )
    except Exception as exc:
        write(
            out / "STOPPED.json",
            dict(
                reason="Numerical/runtime failure",
                exception=repr(exc),
                elapsed_seconds=time.monotonic() - start,
            ),
        )
        raise


if __name__ == "__main__":
    main()
