#!/usr/bin/env python3
"""Single-solve PLR DML for the strict 5-second HVAC data, outside Git."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
WORKSPACE = CODE.parent
sys.path.insert(0, str(CODE))
from src.stage2.cold_refit import fold_plan, fit_nuisance, load_fixed_gradient
from src.stage2.dml import D, NAMES, load_natural, weights
from src.stage2.g_only import make_network, read_dense

SEEDS = (20261130, 20261201, 20261203, 20261204, 20261205)
LABEL = 'plr2018_dt5'
MINIMUM_ROWS = 44000


def run_path(seed, run_name):
    return CODE / 'runs' / run_name


def reference_path(seed):
    return WORKSPACE / 'references' / f'seed{seed}.json'


def prepare(seed, run_name):
    run = run_path(seed, run_name)
    config_bytes = (run / 'config.yaml').read_bytes()
    cfg = json.loads(config_bytes)
    if cfg['step_s'] != 5 or cfg['fit_interval_s'] != 5:
        raise ValueError('Single-step DML requires 5-second observations and response intervals')
    rc = json.loads((CODE / f'configs/seed{seed}/dml.json').read_text())
    data = load_natural(run, cfg, None)
    if len(data) < MINIMUM_ROWS:
        raise ValueError(f'{seed}: {len(data)} rows below the predeclared {MINIMUM_ROWS} requirement')
    design = data[D].to_numpy(dtype=float)
    y = data.delta_Y_K.to_numpy(dtype=float)
    if not np.isfinite(design).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite PLR inputs')
    fold, splits = fold_plan(data, rc)
    g_dir = run / 'results/nuisance/g_left_euler_dt5'
    m, provenance, gc = load_fixed_gradient(g_dir, data, fold, design, splits, config_bytes)
    # Outcome nuisance has exactly the archived dense-history representation.
    dense, x, offsets = read_dense(run, cfg, gc)
    np.testing.assert_array_equal(dense[['trajectory', 'start_s']].to_numpy(), data[['trajectory', 'start_s']].to_numpy())
    np.testing.assert_array_equal(dense[D].to_numpy(), design)
    for _, train, valid, held in splits:
        assert not np.intersect1d(train, valid).size
        assert not np.intersect1d(train, held).size
        assert not np.intersect1d(valid, held).size
    if seed not in (20261130, 20261201) and not (run / 'ELIGIBLE.json').exists():
        raise ValueError('New data extension has not been finalized with ELIGIBLE.json')
    out = run / 'results/fits' / LABEL
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(method='Chernozhukov et al. (2018) PLR partialling-out, eq. (4.4)',
                paper='https://doi.org/10.1111/ectj.12097', seed=seed,
                response_interval_s=5, structural_integration='5 * left-endpoint structural regressor',
                row_eligibility_rule=f'At least {MINIMUM_ROWS} heating intervals, applied without reference errors',
                refit_config=rc, rows=len(data), splits=[meta for meta,*_ in splits],
                fixed_m=provenance, source_config_sha256=sha256(config_bytes).hexdigest(),
                outcome_model='Same dense shared-history attention architecture as archived single-step comparator; one output',
                offsets_s=offsets.tolist(),
                weighting='Equal outer-fold weight; uniform rows within fold',
                solver='Exactly one unregularized weighted least-squares solve after cross-fitting',
                qualification='Blocked adaptation on deterministic simulator/weather; no iid inference claim. Stage 1 references excluded from fitting and selection.')
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    np.save(out / 'features.npy', x)
    indices = {f'{key}{meta["fold"]}':ix for meta,*parts in splits for key,ix in zip(('train','valid','held'),parts)}
    np.savez_compressed(out / 'training.npz',y=y,D=design,m=m,fold=fold,time_s=data.start_s,
                        trajectory=data.trajectory.to_numpy(dtype='U'),**indices)
    print(seed, 'prepared', len(y), 'rows', flush=True)


def worker(seed, run_name, fold):
    import torch
    torch.set_num_threads(2)
    begin = perf_counter()
    out = run_path(seed, run_name) / 'results/fits' / LABEL
    plan = json.loads((out / 'plan.json').read_text())
    rc = plan['refit_config']
    path = out / f'fold{fold}'
    path.mkdir(exist_ok=False)
    x = np.load(out / 'features.npy', mmap_mode='r')
    with np.load(out / 'training.npz') as saved:
        y = saved['y'][:,None].astype(np.float32)
        train,valid,held = [saved[f'{key}{fold}'] for key in ('train','valid','held')]
    torch.manual_seed(seed+fold)
    device = rc.get('device','cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    net = make_network(torch, x.shape[1], x.shape[2], 5, outputs=1).to(device)
    tx,vx,hx = [torch.from_numpy(np.array(x[ix],copy=True)).to(device) for ix in (train,valid,held)]
    prediction, history, stats, center, scale = fit_nuisance(torch, net, tx, y[train], vx, y[valid], hx, y[held], rc)
    pd.DataFrame(history).to_csv(path / 'ell_epochs.csv', index=False)
    torch.save(dict(model=net.state_dict(), center=center, scale=scale), path / 'ell.pt')
    np.savez_compressed(path / 'ell_oof.npz', indices=held, ell=prediction[:,0])
    stats.update(seed=seed, fold=fold, method='ell = E[deltaY | external interval history]',
                 training_rows=len(train), validation_rows=len(valid), held_rows=len(held),
                 elapsed_seconds=perf_counter()-begin,device=device)
    (path / 'fit.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(seed, 'fold', fold, 'ell complete, best epoch', stats['best_epoch'], flush=True)


def evaluate(seed, run_name):
    out = run_path(seed, run_name) / 'results/fits' / LABEL
    with np.load(out / 'training.npz') as saved:
        y,design,m,fold = [saved[k] for k in ('y','D','m','fold')]
        ell = np.full(len(y), np.nan)
        for k in (0,1):
            with np.load(out / f'fold{k}/ell_oof.npz') as z:
                ell[z['indices']] = z['ell']
        if not np.isfinite(ell).all():
            raise ValueError('Missing/nonfinite cross-fitted ell')
        dr = design-m
        yr = y-ell
        weight = weights(fold)
        root = np.sqrt(weight)
        theta,_,rank,singular = np.linalg.lstsq(dr*root[:,None], yr*root, rcond=None)
        if rank != design.shape[1]:
            raise ValueError(f'Residualized design rank {rank}')
        residual = yr-dr@theta
        score = dr.T@(weight*residual)
        scale = max(np.linalg.norm(dr.T@(weight*yr)),1.)
        if np.linalg.norm(score) > 1e-10*scale:
            raise ValueError('PLR solve does not satisfy the normal equations')
        fit = dict(state='fit_complete', seed=seed, method='2018 single-step PLR DML, eq.(4.4)',
                   parameter_order=NAMES,theta_K_J=theta.tolist(),rows=len(y),outer_iterations=0,
                   linear_solves=1,rank=int(rank),gram_condition=float((singular[0]/singular[-1])**2),
                   score=score.tolist(),score_L2=float(np.linalg.norm(score)),
                   residual_RMSE_K=float(np.sqrt(weight@(residual**2))),
                   selection='Only training-side validation selects ell epochs; references unused',
                   response_interval_s=5, integration='strict left-endpoint Euler')
        np.savez_compressed(out / 'oof.npz',y=y,D=design,m=m,ell=ell,fold=fold,
                            time_s=saved['time_s'],trajectory=saved['trajectory'])
    (out / 'fit.json').write_text(json.dumps(fit, indent=2) + '\n')
    print(seed, 'theta (1e-6 K/J)', theta*1e6, 'score', np.linalg.norm(score), flush=True)


def summarize():
    rows, parameters = [], []
    for seed in SEEDS:
        out=run_path(seed, f'hvac_seed{seed}')/'results/fits'/LABEL
        fit_path=out/'fit.json'
        if not fit_path.exists():
            continue
        fit=json.loads(fit_path.read_text())
        theta=np.asarray(fit['theta_K_J'])
        refpath=reference_path(seed)
        row=dict(seed=seed,method='single_step_dml',rows=fit['rows'],linear_solves=1,
                 score_L2=fit['score_L2'],gram_condition=fit['gram_condition'],reference_available=refpath.exists())
        if refpath.exists():
            ref_bytes=refpath.read_bytes(); ref=json.loads(ref_bytes); truth=np.asarray(ref['theta'])
            row.update(relative_L2_pct=float(100*np.linalg.norm(theta-truth)/np.linalg.norm(truth)),
                       reference_path=str(refpath),reference_sha256=sha256(ref_bytes).hexdigest(),
                       reference_status=ref['status'])
            for name,t,r in zip(NAMES,theta,truth):
                parameters.append(dict(seed=seed,parameter=name,theta_K_J=t,reference_K_J=r,
                                       signed_relative_error_pct=float(100*(t-r)/abs(r))))
            (out/'evaluation.json').write_text(json.dumps(row,indent=2)+'\n')
        rows.append(row)
    pd.DataFrame(rows).to_csv(WORKSPACE/'single_step_summary.csv',index=False)
    pd.DataFrame(parameters).to_csv(WORKSPACE/'single_step_parameters.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--run',required=False,help='Run directory name under code/runs')
    parser.add_argument('--worker',type=int,choices=(0,1))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--wait-references',action='store_true')
    args=parser.parse_args()
    if args.wait_references:
        import time
        missing=[s for s in SEEDS if not reference_path(s).exists()]
        while missing:
            print('Waiting for Stage 1 references:',missing,flush=True)
            time.sleep(20)
            missing=[s for s in SEEDS if not reference_path(s).exists()]
        summarize(); return
    if args.summarize:
        summarize(); return
    if args.seed is None:
        parser.error('--seed is required for fitting')
    run_name=args.run or f'hvac_seed{args.seed}'
    if args.worker is not None:
        worker(args.seed,run_name,args.worker); return
    out=run_path(args.seed,run_name)/'results/fits'/LABEL
    if (out/'fit.json').exists():
        summarize(); return
    if not (out/'plan.json').exists():
        prepare(args.seed,run_name)
    pending=[fold for fold in (0,1) if not (out/f'fold{fold}/ell_oof.npz').exists()]
    def launch(fold):
        with (out/f'worker{fold}.log').open('a') as log:
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--seed',str(args.seed),'--run',run_name,'--worker',str(fold)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(launch,pending))
    evaluate(args.seed,run_name)
    summarize()


if __name__=='__main__':
    main()
