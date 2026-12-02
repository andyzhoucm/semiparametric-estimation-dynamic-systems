from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

THETA0 = np.array([2.])
LOWER = np.array([.1])
UPPER = np.array([8.])
AR = np.array([0])
AC = np.array([0])

def f_phys(y,d,z,theta):
    rt=.008314*(300.+20.*np.tanh(z[...,:1]))
    return -4.*np.exp(-theta[0]/rt)*(.6*y+.15*y**3-d[...,:1])

def grad_phys(y,d,z,theta):
    rt=.008314*(300.+20.*np.tanh(z[...,:1]))
    return (-f_phys(y,d,z,theta)/rt)[...,None]

def g_phys(z):
    return .35*np.sin(z[...,:1])+.20*np.tanh(z[...,1:2])

def d_mean(z):
    return .8*np.tanh(z[...,:1]+.5*z[...,1:2])

# ---------- 每次 MC 仅模拟一次，共享所有 N、h ----------
def generate_bank(cfg, directory, seed):
    """
    每条轨道从 0 模拟到 max(h) 一次。
    五点观察时刻取所有 {0,h/4,h/2,3h/4,h} 的并集。
    前 max(N) 条用于估计，剩余轨道用于独立 audit。
    """
    hs = cfg["h_list"]
    total = max(cfg["N_list"]) + cfg["audit_N"]
    observations = np.array([np.linspace(0., h, 5) for h in hs])
    times = np.unique(observations.ravel())
    hits = [[] for _ in times]
    for j in range(len(hs)):
        for q, t in enumerate(observations[j]):
            hits[np.searchsorted(times, t)].append((j, q))

    paths = [directory / f"bank_h{h:.12g}.npy" for h in hs]
    banks = [
        np.lib.format.open_memmap(
            p, mode="w+", dtype="float64", shape=(total, 5, 12))
        for p in paths
    ]
    sigma = np.r_[
        np.full(3, cfg["sigma_y"] if cfg["brownian_y"] else 0.),
        np.full(9, cfg["sigma_dz"] if cfg["brownian_dz"] else 0.),
    ]
    stochastic = np.any(sigma)

    for batch, start in enumerate(range(0, total, cfg["sim_batch"])):
        stop = min(start + cfg["sim_batch"], total)
        n = stop - start
        rng = np.random.default_rng(np.random.SeedSequence([seed, batch]))
        z = rng.normal(size=(n, 6))
        d = d_mean(z) + .7*rng.normal(size=(n, 3))
        y = rng.uniform(-1., 1., size=(n, 3))
        state = np.concatenate([y, d, z], axis=1)

        for j, q in hits[0]:
            banks[j][start:stop, q] = state

        for index in range(1, len(times)):
            gap = times[index] - times[index-1]
            steps = max(cfg["substeps"], int(np.ceil(gap/cfg["sim_dt"])))
            dt = gap/steps
            for _ in range(steps):
                if stochastic:
                    state = (
                        state + dt*drift(state)
                        + np.sqrt(dt)*sigma*rng.normal(size=state.shape)
                    )
                else:
                    a = drift(state)
                    b = drift(state + dt*a/2)
                    c = drift(state + dt*b/2)
                    e = drift(state + dt*c)
                    state += dt*(a+2*b+2*c+e)/6

            if not np.isfinite(state).all():
                raise FloatingPointError("模拟发散，请减小 sim_dt。")
            for j, q in hits[index]:
                banks[j][start:stop, q] = state

    for bank in banks:
        bank.flush()
    del bank, banks
    return paths


def data_view(bank, start, stop):
    a = bank[start:stop]
    return {
        "Y": a[..., :3], "D": a[..., 3:6], "Z": a[..., 6:],
        "dy": a[:, -1, :3] - a[:, 0, :3],
    }


# ---------- 积分与 score ----------
def integrate(v, h, method):
    weights = {
        "left": [1, 0, 0, 0, 0],
        "left4": [.25, .25, .25, .25, 0],
        "trapezoid": [1/8, 1/4, 1/4, 1/4, 1/8],
        "simpson": [1/12, 4/12, 2/12, 4/12, 1/12],
    }
    return h*np.einsum("q,nq...->n...", weights[method], v)


def terms(w, theta, h, cfg):
    f = integrate(f_phys(w["Y"], w["D"], w["Z"], theta),
                  h, cfg["integration_f"])
    g = integrate(grad_phys(w["Y"], w["D"], w["Z"], theta),
                  h, cfg["integration_gradient"])
    return f, g


def features(w, mode):
    points = {"start": [0], "three": [0, 2, 4], "all": [0, 1, 2, 3, 4]}
    return w["Z"][:, points[mode]].reshape(len(w["dy"]), -1)


def targets(w, theta, h, cfg):
    f, g = terms(w, theta, h, cfg)
    return (w["dy"]-f)/h, g[:, AR, AC]/h, g/h


def score_arrays(target, gradient, eps_hat, g_hat):
    centered = gradient.copy()
    centered[:, AR, AC] -= g_hat
    residual = target - eps_hat
    score = -np.einsum("nyp,ny->np", centered, residual)
    gram = np.einsum("nyp,nyq->pq", centered, centered)/len(centered)
    return score, gram


# ---------- 独立 nuisance 模型 ----------
def fit_regressor(x, y, splits, cfg, seed):
    tr, va = splits["train"], splits["validation"]
    xm, xs = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-6)
    ym, ys = y[tr].mean(0), np.maximum(y[tr].std(0), 1e-6)
    xx, yy = (x-xm)/xs, (y-ym)/ys
    history = []

    def record(predict, epoch):
        for name, ix in splits.items():
            error = predict(x[ix])-y[ix]
            history.append({
                "epoch": epoch, "split": name,
                "rmse_normalized": float(np.sqrt(np.mean(error**2))),
            })

    if cfg["nuisance"] == "spline":
        # 与原版一致：加性 spline，不包含跨变量 tensor-product 交互。
        model = make_pipeline(
            SplineTransformer(n_knots=cfg["knots"], degree=3,
                              include_bias=False, extrapolation="linear"),
            StandardScaler(), Ridge(alpha=cfg["spline_ridge"]),
        )
        model.fit(xx[tr], yy[tr])

        def predict(a):
            return np.concatenate([
                model.predict((a[i:i+cfg["prediction_batch"]]-xm)/xs)
                for i in range(0, len(a), cfg["prediction_batch"])
            ])*ys + ym

        record(predict, 1)
        record(predict, -1)
        return predict, history

    torch.manual_seed(seed)
    device = cfg["device"]
    model = nn.Sequential(
        nn.Linear(x.shape[1], cfg["width"]), nn.SiLU(),
        nn.Linear(cfg["width"], cfg["width"]), nn.SiLU(),
        nn.Linear(cfg["width"], y.shape[1]),
    ).to(device)
    xt = torch.tensor(xx, dtype=torch.float32, device=device)
    yt = torch.tensor(yy, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    best, state, stale = np.inf, None, 0

    def predict(a):
        model.eval()
        result = []
        with torch.no_grad():
            for i in range(0, len(a), cfg["prediction_batch"]):
                xb = torch.tensor(
                    (a[i:i+cfg["prediction_batch"]]-xm)/xs,
                    dtype=torch.float32, device=device)
                result.append(model(xb).cpu().numpy())
        return np.concatenate(result).astype(float)*ys + ym

    for epoch in range(1, cfg["nn_epochs"]+1):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), cfg["batch_size"]):
            ix = torch.as_tensor(order[i:i+cfg["batch_size"]], device=device)
            optimizer.zero_grad()
            loss = ((model(xt[ix])-yt[ix])**2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            ix = torch.as_tensor(va, device=device)
            value = float(((model(xt[ix])-yt[ix])**2).mean().cpu())
        record(predict, epoch)
        if value < best:
            best, stale = value, 0
            state = {k: v.detach().cpu().clone()
                     for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break

    if state is None:
        raise FloatingPointError("NN validation loss 无效。")
    model.load_state_dict(state)
    record(predict, -1)
    return predict, history


# ---------- N 嵌套，fold/validation 归属保持稳定 ----------
def make_schedule(n, cfg, seed):
    total = max(cfg["N_list"])
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(total)
    halves = [permutation[::2], permutation[1::2]]
    count = cfg["iterations"] + 1
    validation = np.random.default_rng(seed+1).random(total)
    sequential = cfg["fold_mode"] == "sequential"

    # 先在最大数据集上确定角色，再取 sample_id < N。
    blocks = [
        [a[t::count] for t in range(count)] if sequential else [a]*count
        for a in halves
    ]
    schedule = []
    for t in range(count):
        pair = [blocks[k][t][blocks[k][t] < n] for k in range(2)]
        folds = []
        for k in range(2):
            pool = pair[1-k]
            mask = validation[pool] < cfg["validation_fraction"]
            split = {
                "train": pool[~mask],
                "validation": pool[mask],
                "test": pair[k],
            }
            if min(map(len, split.values())) < 2 or len(split["train"]) < 8:
                raise ValueError("每轮样本不足，请增大最小 N 或减少 iterations。")
            folds.append(split)
        schedule.append(folds)
    return schedule


def evaluate(w, audit, theta, h, folds, cfg, seed, phase, iteration):
    x, xa = features(w, cfg["nuisance_input"]), features(audit, cfg["nuisance_input"])
    et, gt, grad = targets(w, theta, h, cfg)
    ea, _, grada = targets(audit, theta, h, cfg)
    scores, grams, weights, audit_scores, logs = [], [], [], [], []

    for k, split in enumerate(folds):
        predictions = []
        for name, target in [("epsilon", et), ("G", gt)]:
            predict, history = fit_regressor(
                x, target, split, cfg, seed+100*k+(name == "G"))
            logs.extend({
                **r, "phase": phase, "iteration": iteration,
                "fold": k, "nuisance": name,
                "rmse_raw": h*r["rmse_normalized"],
            } for r in history)
            predictions.append((predict(x[split["test"]]), predict(xa)))

        ix = split["test"]
        s, j = score_arrays(et[ix], grad[ix],
                            predictions[0][0], predictions[1][0])
        sa, _ = score_arrays(ea, grada,
                             predictions[0][1], predictions[1][1])
        scores.append(s)
        grams.append(j)
        weights.append(len(ix))
        audit_scores.append(sa.mean(0))

    weights = np.asarray(weights)/sum(weights)
    s = np.concatenate(scores).mean(0)
    j = np.einsum("k,kij->ij", weights, np.stack(grams))
    sa = np.einsum("k,kj->j", weights, np.stack(audit_scores))
    eig = np.linalg.eigvalsh(j)
    row = {
        "phase": phase, "iteration": iteration,
        "psi_normalized": np.linalg.norm(s),
        "audit_psi_normalized": np.linalg.norm(sa),
        "gram_min_normalized": eig[0],
        "gram_condition": eig[-1]/max(eig[0], 1e-30),
        **{f"theta_{i}": theta[i] for i in range(4)},
        **{f"psi_{i}": h*h*s[i] for i in range(4)},
        **{f"audit_psi_{i}": h*h*sa[i] for i in range(4)},
    }
    return s, j, row, logs


def run_one(cfg, rep, directory):
    directory = Path(directory)/f"mc_{rep:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    seed = cfg["seed"] + rep*100000
    print(f"MC={rep}: generating ONE shared trajectory bank", flush=True)
    paths = generate_bank(cfg, directory, seed)
    maximum = max(cfg["N_list"])

    schedules = {
        n: make_schedule(n, cfg, seed+2) for n in cfg["N_list"]
    }
    truth_schedules = {
        n: make_schedule(n, {**cfg, "fold_mode": "standard"}, seed+2)[0]
        for n in cfg["N_list"]
    }
    # 保存划分，一套划分被全部 h 复用。
    for n, schedule in schedules.items():
        arrays = {}
        for t, folds in enumerate(schedule):
            for k, split in enumerate(folds):
                for role, ix in split.items():
                    arrays[f"t{t}_k{k}_{role}"] = ix
        for k, split in enumerate(truth_schedules[n]):
            for role, ix in split.items():
                arrays[f"truth_k{k}_{role}"] = ix
        np.savez_compressed(directory/f"splits_N{n}.npz", **arrays)

    for h, path in zip(cfg["h_list"], paths):
        bank = np.load(path, mmap_mode="r")
        audit = data_view(bank, maximum, maximum+cfg["audit_N"])

        for n in cfg["N_list"]:
            w = data_view(bank, 0, n)
            assert len(w["dy"]) == n
            print(f"MC={rep}, N={n}, h={h:g}: using shared bank", flush=True)
            exp = directory/f"N{n}_h{h:.12g}"
            exp.mkdir()
            meta = {"rep": rep, "N": n, "h": h}
            theta = np.array(cfg["theta_init"], dtype=float)
            iterations, learning = [], []

            for t, folds in enumerate(schedules[n]):
                s, j, row, logs = evaluate(
                    w, audit, theta, h, folds, cfg, seed+3, "iterate", t)
                row.update({"step_norm": 0., "boundary_hit": 0})
                if t < cfg["iterations"]:
                    direction = np.linalg.solve(j+cfg["ridge"]*np.eye(4), s)
                    direction *= min(1., cfg["max_step"] /
                                     max(np.linalg.norm(direction), 1e-15))
                    proposed = theta-cfg["alpha"]*direction
                    next_theta = np.clip(proposed, LOWER, UPPER)
                    row["step_norm"] = np.linalg.norm(next_theta-theta)
                    row["boundary_hit"] = int(np.any(proposed != next_theta))
                    theta = next_theta
                iterations.append({**meta, **row})
                learning.extend({**meta, **r} for r in logs)

            _, _, row, logs = evaluate(
                w, audit, THETA0, h, truth_schedules[n], cfg,
                seed+3, "truth", -1)
            iterations.append({**meta, **row})
            learning.extend({**meta, **r} for r in logs)
            pd.DataFrame(iterations).to_csv(exp/"iterations.csv", index=False)
            pd.DataFrame(learning).to_csv(exp/"learning.csv", index=False)

        del w, audit, bank
        if not cfg["save_data"]:
            path.unlink()

    return str(directory)