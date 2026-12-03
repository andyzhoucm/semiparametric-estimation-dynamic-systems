"""The HVAC paper's score and Newton update, specialized to linear f."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ['Q_J', *(f'X{j}_J' for j in range(1, 7))]
NAMES = ['beta_Q', *(f'theta_{j}' for j in range(1, 7))]
Z = ['outdoor_K', 'ghi_W_m2', 'direct_W_m2', 'diffuse_W_m2', 'outdoor_RH', 'occupancy_people', 'lighting_W', 'plug_W']


def load_natural(run, cfg, subset):
    manifest = json.loads((run/'manifest.json').read_text())
    if manifest['dataset'] != 'stage2' or manifest['source'] != 'BESTEST Air natural operation; default thermostat only':
        raise ValueError('Only the Stage 2 default thermostat dataset can be fit')
    parts = []
    tracks = [t for t in cfg['trajectories'] if subset is None or t['disjoint_group'] == subset]
    for i, trace in enumerate(tracks):
        table = pd.read_csv(run/'raw'/trace['id']/'intervals.csv.gz', float_precision='round_trip')
        fold = trace['fold'] if subset is None else i % 3
        parts.append(table[table.active_heating].assign(trajectory=trace['id'], fold=fold))
    return pd.concat(parts, ignore_index=True)


def tokens(data, cfg):
    offsets = [*cfg['history_offsets_s'], cfg['fit_interval_s']]
    output = []
    for i, offset in enumerate(offsets):
        z = data[[f'z{i}_{name}' for name in Z]].to_numpy(copy=True)
        z -= np.array([273.15, 0, 0, 0, 0, 0, 0, 0])
        z /= np.array([20, 800, 800, 800, 1, 2, 600, 300])
        t = data.start_s.to_numpy() + offset
        day = 2*np.pi*(t % 86400)/86400
        year = 2*np.pi*t/(365*86400)
        output.append(np.column_stack([z, np.sin(day), np.cos(day), np.sin(year), np.cos(year), np.full(len(data), offset/1800)]))
    return np.stack(output, axis=1).astype(np.float32)


def nuisance_splits(data, cfg, seed, train_cap=None):
    """Return whole-trajectory evaluation and validation folds and fit row indices."""
    rng = np.random.default_rng(seed)
    train_cap = cfg['nuisance_train_max'] if train_cap is None else train_cap
    for fold in np.sort(data.fold.unique()):
        held = data.fold.eq(fold).to_numpy()
        eligible = data.loc[~held, 'trajectory'].unique()
        valid_names = rng.choice(eligible, size=max(1,len(eligible)//5), replace=False)
        valid = data.trajectory.isin(valid_names).to_numpy()
        train = ~held & ~valid
        if np.any(held & valid) or np.any(held & train):
            raise ValueError('Cross-fit split overlaps')
        all_train, valid_idx, held_idx = (np.flatnonzero(m) for m in (train, valid, held))
        # Keep the main run's validation and training subset identical when raising the cap.
        base_cap = cfg['nuisance_train_max']
        train_idx = np.sort(rng.choice(all_train, base_cap, replace=False)) if len(all_train) > base_cap else all_train
        limit = cfg['nuisance_validation_max']
        if len(valid_idx)>limit:
            valid_idx = np.sort(rng.choice(valid_idx,limit,replace=False))
        if train_cap != base_cap:
            size = min(len(all_train), train_cap)
            extra_rng = np.random.default_rng([seed, int(fold), 998])
            if size < len(train_idx):
                train_idx = np.sort(extra_rng.choice(train_idx, size, replace=False))
            else:
                available = np.setdiff1d(all_train, train_idx, assume_unique=True)
                extra = extra_rng.choice(available, size-len(train_idx), replace=False)
                train_idx = np.sort(np.r_[train_idx, extra])
        split = dict(fold=int(fold), evaluation_trajectories=sorted(data.loc[held,'trajectory'].unique()),
                     fit_trajectories=sorted(data.iloc[train_idx].trajectory.unique()), validation_trajectories=sorted(valid_names),
                     score_rows=len(held_idx), training_rows=len(train_idx), validation_rows=len(valid_idx))
        yield split, train_idx, valid_idx, held_idx


def crossfit(data, cfg, seed, out, train_cap=None):
    # Reuse the project's actual attention nuisance and training/early-stopping implementation.
    import torch
    sys.path.insert(0, str(ROOT.parent/'experiment'))
    import run as legacy
    from models import Nuisance
    legacy.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    labels = data[['delta_Y_K', *D]].to_numpy(dtype=np.float32)
    features = torch.tensor(tokens(data, cfg), device=legacy.DEVICE)
    predictions = np.full(labels.shape, np.nan, dtype=np.float64)
    splits = []
    for split, train_idx, valid_idx, held_idx in nuisance_splits(data, cfg, seed, train_cap):
        fold = split['fold']
        scale = np.maximum(labels[train_idx].std(axis=0), np.array([1e-4, *[1.0]*7], dtype=np.float32))
        torch.manual_seed(seed + int(fold))
        model = Nuisance(features=features.shape[-1]).to(legacy.DEVICE)
        model.head[-1] = torch.nn.Linear(128, 8).to(legacy.DEVICE)
        legacy.fit_nuisance(model, features[train_idx], labels[train_idx], features[valid_idx], labels[valid_idx],
                           scale, cfg['epochs'], out, cfg['fit_interval_s'], seed % 100000, int(fold),
                           output_names=['m_Y_RMSE_K', *(f'm_{name}_RMSE_J' for name in NAMES)])
        predictions[held_idx] = legacy.nuisance_predict(model, features[held_idx]).astype(np.float64)*scale
        splits.append(split)
        print('fold',fold,'held',len(held_idx),'train',len(train_idx),'validation',len(valid_idx),flush=True)
    if not np.isfinite(predictions).all():
        raise RuntimeError('Missing out-of-fold predictions')
    return predictions, splits, legacy.DEVICE, torch.__version__


def weights(folds):
    _, inverse, counts = np.unique(folds, return_inverse=True, return_counts=True)
    return 1/(len(counts)*counts[inverse])


def paper_estimate(y, d, prediction, fold, cfg):
    """epsilon(theta)=m_Y-m_D theta and G(theta)=m_D, exactly for linear f."""
    w = weights(fold)
    a = prediction[:,1:] - d
    m = a.T @ (w[:,None]*a)
    eigen = np.linalg.eigvalsh(m)
    if eigen[0] <= 0:
        raise ValueError(f'Non-identifiable DML matrix: eigenvalues {eigen}')
    diag = np.sqrt(np.diag(m))
    scaled = m / np.outer(diag, diag)
    ridge = cfg['fit_interval_s']**2/len(y)
    system = m + ridge*np.eye(d.shape[1])
    theta = np.asarray(cfg['initial_K_J'], dtype=float)
    records = []
    for round_number in range(1,cfg['rounds']+1):
        epsilon = prediction[:,0] - prediction[:,1:] @ theta
        resid = y - d @ theta - epsilon
        score = a.T @ (w*resid)
        step = np.linalg.solve(system,score)
        theta = theta - step
        records.append(dict(round=round_number, score_L2_before=float(np.linalg.norm(score)), step_L2=float(np.linalg.norm(step)),
                            **dict(zip(NAMES,theta))))
    final_r = y - prediction[:,0] + a @ theta
    score_by_row = a*final_r[:,None]
    return theta, records, m, eigen, scaled, ridge, final_r, score_by_row, a, w


def block_bootstrap(data, y_centered, a, cfg, seed):
    # Resample whole trajectories within score folds, keeping nuisance predictions fixed.
    rng = np.random.default_rng(seed+1024)
    size = cfg['block_bootstrap_draws']
    gram = np.zeros((size, a.shape[1], a.shape[1]))
    moment = np.zeros((size, a.shape[1]))
    counts = np.zeros(size)
    unique_folds = data.fold.unique()
    for f in unique_folds:
        sub = data[data.fold.eq(f)]
        g, b, n = [], [], []
        for _, idx in sub.groupby('trajectory').groups.items():
            ai = a[idx]; n.append(len(idx)); g.append(ai.T@ai); b.append(ai.T@y_centered[idx])
        replicas = rng.multinomial(len(n), np.full(len(n),1/len(n)),size=size)
        total = replicas@np.asarray(n)
        counts += total
        gram += np.einsum('bk,kij->bij',replicas,np.asarray(g))/total[:,None,None]/len(unique_folds)
        moment += (replicas@np.asarray(b))/total[:,None]/len(unique_folds)
    regularized = gram + (cfg['fit_interval_s']**2/counts)[:,None,None]*np.eye(a.shape[1])
    values = np.broadcast_to(np.asarray(cfg['initial_K_J'], dtype=np.float64),moment.shape).copy()
    for _ in range(cfg['rounds']):
        score = np.einsum('bij,bj->bi',gram,values)+moment
        values -= np.linalg.solve(regularized,score[...,None])[...,0]
    return values


def execute(run, label, seed, subset=None, train_cap=None):
    cfg = json.loads((run/'config.yaml').read_text())
    out = run/'results'/'fits'/label
    out.mkdir(parents=True, exist_ok=True)
    if (out/'fit.json').exists():
        raise ValueError(f'This fit already exists: {out}')
    data = load_natural(run,cfg,subset)
    y = data.delta_Y_K.to_numpy(); d = data[D].to_numpy(); fold = data.fold.to_numpy()
    if not np.isfinite(d).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite DML observations')
    pending = out/'pending_oof.npz'
    if pending.exists():
        with np.load(pending) as saved:
            if not np.array_equal(saved['times'], data.start_s) or int(saved['seed']) != seed:
                raise ValueError('Pending nuisance predictions belong to another fit')
            predicted = saved['predictions']
            splits, device, version = json.loads(str(saved['metadata']))
    else:
        predicted, splits, device, version = crossfit(data,cfg,seed,out,train_cap)
        np.savez_compressed(pending, predictions=predicted, times=data.start_s.to_numpy(), seed=seed,
                            metadata=json.dumps([splits, device, version]))
    theta, records, m, eigen, scaled, ridge, r, score, a, w = paper_estimate(y,d,predicted,fold,cfg)
    b = block_bootstrap(data, y-predicted[:,0], a, cfg, seed)
    err = np.sqrt(np.mean((np.column_stack([y,d])-predicted)**2,axis=0))
    cov = np.cov(b,rowvar=False)
    mean_score = w @ score
    np.savez_compressed(out/'oof.npz', d=d, y=y, prediction=predicted, times=data.start_s, folds=fold,
                        trajectories=data.trajectory.to_numpy(dtype='U'), score_weights=w, bootstrap=b)
    pd.DataFrame(records).to_csv(out/'newton.csv',index=False)
    pd.DataFrame({'component':['delta_Y_K',*D],'oof_RMSE':err}).to_csv(out/'oof_diagnostics.csv',index=False)
    eig_raw = np.linalg.eigvalsh(d.T @ (w[:,None]*d))
    audit = dict(algorithm='HVAC paper cross-fitted integral score and Newton update; exact linear nuisance identity',
                 nuisance='HVAC experiment.models.Nuisance and experiment.run.fit_nuisance',device=device, torch_version=version,
                 seed=seed, subset=subset, nuisance_train_cap=cfg['nuisance_train_max'] if train_cap is None else train_cap,
                 rows=len(y), trajectory_count=int(data.trajectory.nunique()), splits=splits,
                 parameter_order=NAMES, theta_K_J=theta.tolist(), bootstrap_ci_K_J=np.quantile(b,[.025,.975],axis=0).T.tolist(),
                 covariance_K2_J2=cov.tolist(), gram_J2=m.tolist(), eigenvalues_J2=eigen.tolist(), unadjusted_eigenvalues_J2=eig_raw.tolist(),
                 gram_rank=int(np.linalg.matrix_rank(m)), condition=float(np.linalg.cond(m)), scaled_condition=float(np.linalg.cond(scaled)),
                 ridge_J2=ridge, score_after=mean_score.tolist(), centered_increment_RMSE_K=float(np.sqrt(w @ (r*r))))
    (out/'fit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    pending.unlink()
    print(label,'theta (1e-6 K/J)',theta*1e6,'cond',audit['condition'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='natural7'); p.add_argument('--label',required=True); p.add_argument('--seed',type=int,default=20261127)
    p.add_argument('--subset',type=int,choices=[0,1]); p.add_argument('--train-cap',type=int)
    args=p.parse_args()
    for value in (args.run,args.label):
        if not value or not all(c.isalnum() or c in '_-' for c in value):
            p.error('Use a valid run and fit identifier')
    execute(ROOT/'runs'/args.run,args.label,args.seed,args.subset,args.train_cap)
