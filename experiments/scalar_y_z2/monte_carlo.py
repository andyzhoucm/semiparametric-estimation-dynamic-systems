"""Forty independent trajectory-pair replicates; score-selected best iterate."""

import os, json, time, hashlib, traceback, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from config import ROOT, configuration
from simulator import observations
from smooth_simulator import simulate
from run_check import model_fit, write
from legacy_core import THETA0, LOWER, UPPER, targets, features, score_arrays


def one(N, rep):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    start = time.monotonic()
    directory = ROOT / "results" / f"N{N}" / f"rep_{rep:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        return json.loads((directory / "result.json").read_text())
    cfg = configuration()
    cfg["device"]="cuda"
    cfg.update(
        N=N,
        h=0.01 * (N / 2000) ** (-0.34),
        seed=2026 + rep * 100000 + {2000: 0, 5000: 10000, 7000: 20000, 10000: 30000, 20000: 40000}[N],
        replication=rep,
        iterations=10,
        early_stopping_patience=3,
        minimum_score_improvement=0.0,
        best_criterion="Smallest norm of current cross-fitted mean score; never true-parameter error.",
        scaling="h=0.01*(N/2000)^(-.34)",
        simulator_step="h/10",
        validation="entire other independent trajectory; used to select nuisance epoch and score",
        parallelism="16 independent workers; native-step simulation compiled on CPU; nuisance models CUDA, one torch CPU thread.",
    )
    write(directory / "config.json", cfg)
    history = []
    best = None
    stale = 0
    status = "max_updates"
    failure = None
    theta = np.array(cfg["theta_init"], dtype=float)
    try:
        if (directory / "trajectories.npz").exists():
            archive = np.load(directory / "trajectories.npz")
            endpoint = archive["states"]
            meta = json.loads((directory / "data_generation.json").read_text())
        else:
            endpoint, meta = simulate(cfg)
            np.savez_compressed(
                directory / "trajectories.npz", states=endpoint, h=cfg["h"]
            )
            write(directory / "data_generation.json", meta)
        w = observations(endpoint)
        x = features(w, "start")
        n = N // 2
        fold = np.repeat(np.arange(2), n)
        fold_ids = [np.flatnonzero(fold == k) for k in range(2)]
        assert len(fold_ids[0]) == len(fold_ids[1]) == n
        assert not np.intersect1d(fold_ids[0], fold_ids[1]).size
        assert len(meta["streams"]) == 2
        assert meta["streams"][0]["seed_entropy"] != meta["streams"][1]["seed_entropy"]
        splits = []
        for held in range(2):
            train = fold_ids[1 - held]
            evaluation = fold_ids[held]
            splits.append(dict(train=train, validation=evaluation, test=evaluation))
        write(directory / "fold_independence.json", dict(
            trajectory_count=2, rows_per_fold=n,
            stream_seeds=[x["seed_entropy"] for x in meta["streams"]],
            disjoint_observation_indices=True, train_evaluate_roles="swap trajectories",
            epoch_selection="held-out independent trajectory error"))
        np.savez_compressed(
            directory / "splits.npz",
            **{f"k{k}_{key}": v for k, s in enumerate(splits) for key, v in s.items()},
        )
        for t in range(cfg["iterations"] + 1):
            et, gt, grad = targets(w, theta, cfg["h"], cfg)
            if not all(np.isfinite(v).all() for v in [et, gt, grad]):
                raise FloatingPointError("Nonfinite nuisance targets")
            scores = []
            matrices = []
            diagnostics = []
            for k, split in enumerate(splits):
                ep, eps = model_fit(x, et, split, cfg, cfg["seed"] + 3 + 100 * k)
                gp, gs = model_fit(x, gt, split, cfg, cfg["seed"] + 4 + 100 * k)
                ix = split["test"]
                sc, matrix = score_arrays(et[ix], grad[ix], ep, gp)
                scores.append(sc)
                matrices.append(matrix)
                diagnostics.append(dict(fold=k, epsilon=eps, G=gs))
            score = np.concatenate(scores).mean(0)
            M = np.mean(matrices, axis=0)
            if not (np.isfinite(score).all() and np.isfinite(M).all()):
                raise FloatingPointError("Nonfinite score/matrix")
            ev = np.linalg.eigvalsh(M)
            norm = float(np.linalg.norm(score))
            improved = best is None or norm < best["score_norm"]
            if improved:
                best = dict(
                    iteration=t,
                    theta=theta.tolist(),
                    score_norm=norm,
                    score=score.tolist(),
                    error_norm=float(np.linalg.norm(theta - THETA0)),
                )
                stale = 0
            else:
                stale += 1
            row = dict(
                iteration=t,
                theta=theta.tolist(),
                score=score.tolist(),
                score_norm=norm,
                integral_score_norm=norm * cfg["h"] ** 2,
                M_normalized=M.tolist(),
                eigenvalues=ev.tolist(),
                condition_number=float(ev[-1] / ev[0]) if ev[0] > 0 else None,
                improved=improved,
                stale_rounds=stale,
                best_round=best["iteration"],
                nuisance=diagnostics,
                outside_legacy_box=bool(np.any(theta < LOWER) or np.any(theta > UPPER)),
            )
            history.append(row)
            write(directory / f"round_{t:02d}.json", row)
            if stale >= 3:
                status = "early_stopped"
                break
            if t == cfg["iterations"]:
                status = "max_updates"
                break
            step = np.linalg.solve(M + cfg["ridge"] * np.eye(len(THETA0)), score)
            candidate = theta - step
            if not np.isfinite(candidate).all():
                raise FloatingPointError("Nonfinite full parameter update")
            row.update(
                theta_next=candidate.tolist(), step_norm=float(np.linalg.norm(step))
            )
            write(directory / f"round_{t:02d}.json", row)
            theta = candidate
        result = dict(
            N=N,
            h=cfg["h"],
            replication=rep,
            seed=cfg["seed"],
            status=status,
            failure=False,
            best=best,
            selected_theta=best["theta"],
            last_theta=theta.tolist(),
            evaluations=len(history),
            updates=len(history) - 1,
            score_path=[row["score_norm"] for row in history],
            best_round=best["iteration"],
            any_outside_old_box=any(row["outside_legacy_box"] for row in history),
            elapsed_seconds=time.monotonic() - start,
        )
    except Exception as error:
        result = dict(
            N=N,
            h=cfg["h"],
            replication=rep,
            seed=cfg["seed"],
            status="numerical_failure",
            failure=True,
            exception=repr(error),
            traceback=traceback.format_exc(),
            partial_best=best,
            last_theta=theta.tolist(),
            evaluations=len(history),
            elapsed_seconds=time.monotonic() - start,
        )
    write(directory / "result.json", result)
    print(
        "RESULT",
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                in [
                    "N",
                    "replication",
                    "status",
                    "best_round",
                    "selected_theta",
                    "elapsed_seconds",
                    "exception",
                ]
            }
        ),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repetitions", type=int, default=50)
    args = p.parse_args()
    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    manifest = dict(
        N=[2000,5000,7000,10000,20000],
        fold_design="Independent C1 D/Z and Y trajectories, SeedSequence([seed,fold_id]), burn-in=20",
        nuisance_epoch_selection="Full other trajectory trains; evaluation trajectory selects epoch and supplies score",
        replications=args.repetitions,
        alpha=0.34,
        h_anchor=0.01,
        model="scalar nonlinear Y, scalar D, Z2; only relevant coordinates enter nuisance",
        N_anchor=2000,
        score_early_stopping_patience=3,
        max_parameter_updates=10,
        selection="Minimum score norm, including initial round; exact strict improvement, no truth-based selection.",
        data="Independent trajectories and independent N/rep cells; N2000 rep0 matches previous sample.",
        normalization="Per-coordinate MC sample SD across completed successful replicates; center at TRUE theta, not MC mean. Exploratory, not population sigma normalization.",
        failed_replications="Retain records and report count; partial best not silently accepted as a completed estimator.",
        configuration={**configuration(),"device":"cuda"},
        extension="Fresh independent-data R20; separate trajectory and SeedSequence stream per fold; full opposite fold selects nuisance epoch; Euler step h/10; sigma, network and optimizer unchanged. Held-out epoch selection reuses score fold and is diagnostic, not theorem validation.",
    )
    if (root / "manifest.json").exists() and json.loads(
        (root / "manifest.json").read_text()
    ) != manifest:
        raise ValueError("Manifest differs; do not overwrite")
    write(root / "manifest.json", manifest)
    tasks = [(N, r) for r in range(args.repetitions) for N in manifest["N"]]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(one, N, r): (N, r) for N, r in tasks}
        for future in as_completed(futures):
            result = future.result()
            print("SAVED", futures[future], result["status"], flush=True)
    print("All requested cells finished", flush=True)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn",force=True)
    main()
