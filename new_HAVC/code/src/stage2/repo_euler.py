"""Replay the paper DML update with left-Euler integral gradients.

The paper uses trapezoidal I1 for the structural f term and left-endpoint I2
for its gradient. This script keeps those two operators distinct. In the
linear HVAC model, I2[grad f] is theta-invariant, so G is fit once per fold.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.features.distributed_lag import LagFeatures
from src.stage2.cold_refit import fold_plan, fit_nuisance, score_progress
from src.stage2.dml import D, NAMES, ROOT, tokens, weights


def transform(run):
    """Make paper I1(f) trapezoids and I2(gradient) left Euler labels."""
    cfg = json.loads((run/'config.yaml').read_text())
    if cfg['step_s'] != 5 or cfg['fit_interval_s'] != 5:
        raise ValueError('This experiment requires 5-second observations AND identification intervals')
    for trace in cfg['trajectories']:
        folder = run/'raw'/trace['id']
        obs = pd.read_csv(folder/'observations.csv.gz', float_precision='round_trip')
        raw = pd.read_csv(folder/'intervals.csv.gz', float_precision='round_trip')
        lag = LagFeatures(obs.time_s.to_numpy(), obs.Q_W.to_numpy()[:-1], obs.Q_W.to_numpy()[1:])
        t0, t1 = raw.start_s.to_numpy(), raw.end_s.to_numpy()
        ix0 = np.searchsorted(obs.time_s.to_numpy(), t0)
        ix1 = np.searchsorted(obs.time_s.to_numpy(), t1)
        if not np.array_equal(obs.time_s.to_numpy()[ix0], t0) or not np.array_equal(obs.time_s.to_numpy()[ix1], t1):
            raise ValueError(f'Interval endpoints do not align with 5-second observations: {trace["id"]}')
        x0 = np.column_stack([obs.Q_W.to_numpy()[ix0], lag.means(t0)])
        x1 = np.column_stack([obs.Q_W.to_numpy()[ix1], lag.means(t1)])
        dt = t1-t0
        if np.any(dt != cfg['fit_interval_s']):
            raise ValueError('Unexpected response interval length')
        # I2 is the paper's left-endpoint Euler rule; I1 is its trapezoid rule.
        d_left = dt[:,None]*x0
        f_trap = (dt[:,None]/2)*(x0+x1)
        for j,name in enumerate(D):
            raw[name] = d_left[:,j]
            raw[f'F_{name}'] = f_trap[:,j]
        raw['trajectory'] = trace['id']
        raw['fold'] = int(trace['fold'])
        raw.to_csv(folder/'intervals.csv.gz', index=False)
    (run/'integration.json').write_text(json.dumps({
        'gradient_operator':f'left-endpoint Euler, {cfg["fit_interval_s"]}-second interval',
        'structural_f_operator':'left-endpoint Euler when --all-left (default); F_* trapezoid columns are unused',
        'lag_reconstruction':'piecewise-linear Q between 5-second observations; causal lag means evaluated at interval endpoints',
        'fold_unit':'individually initialized and warmed one-day FMU trajectories; no state carried between days',
        'fold_trajectories':{str(k):[t['id'] for t in cfg['trajectories'] if int(t['fold'])==k] for k in (0,1)},
    },indent=2)+'\n')


def run_g(run, label, config_path):
    out=run/'results'/'nuisance'/label
    if not (out/'selected_oof.npz').exists():
        subprocess.run([sys.executable,'-B','-u','-m','src.stage2.g_only','--run',run.name,'--label',label,'--config',str(config_path)],cwd=ROOT,check=True)
    return out


def fit(run, g_dir, out, rc, all_left=False):
    import torch
    sys.path.insert(0,str(ROOT.parent/'experiment'))
    from models import Nuisance

    cfg=json.loads((run/'config.yaml').read_text())
    parts=[]
    for trace in cfg['trajectories']:
        part=pd.read_csv(run/'raw'/trace['id']/'intervals.csv.gz',float_precision='round_trip')
        parts.append(part[part.active_heating].copy())
    data=pd.concat(parts,ignore_index=True)
    fold,splits=fold_plan(data,rc)
    y=data.delta_Y_K.to_numpy(float)
    design=data[D].to_numpy(float)
    fdesign=(design if all_left else data[[f'F_{name}' for name in D]].to_numpy(float))
    feat=tokens(data,cfg)
    with np.load(g_dir/'selected_oof.npz') as saved:
        if not np.array_equal(saved['fold'],fold) or not np.array_equal(saved['trajectory'],data.trajectory.to_numpy(dtype='U')):
            raise ValueError('G predictions do not match the independent-trajectory fold assignment')
        gradient_hat=saved['G'].astype(float)
    if gradient_hat.shape!=design.shape:
        raise ValueError('G output shape mismatch')

    out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(algorithm='iterative orthogonal score; both f and gradient left Euler' if all_left else 'mixed integration',
        all_left_override=bool(all_left),
        integration=json.loads((run/'integration.json').read_text()),folds=[m for m,*_ in splits],refit_config=rc,
        rows=len(y),trajectory_counts={str(k):len(set(data.loc[fold==k,'trajectory'])) for k in (0,1)},
        weight_rule='equal fold weight, uniform within fold'),indent=2)+'\n')
    torch.set_num_threads(rc['cpu_threads_per_fold'])
    device=rc.get('device','cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')

    theta=np.asarray(rc['initial_K_J'],float)
    history=[]
    best=np.inf; stale=0
    for round_id in range(1,rc['round_safety_limit']+1):
        started=perf_counter()
        eps_hat=np.full(len(y),np.nan)
        fitlogs=[]
        for meta,train,valid,held in splits:
            torch.manual_seed(rc['seed']+int(meta['fold']))
            model=Nuisance(features=feat.shape[-1])
            model.head[-1]=torch.nn.Linear(128,1)
            torch.nn.init.zeros_(model.head[-1].weight); torch.nn.init.zeros_(model.head[-1].bias)
            model=model.to(device)
            labels=y-fdesign@theta
            fx,vx,hx=[torch.from_numpy(feat[idx]).to(device) for idx in (train,valid,held)]
            pred,progress,stats,loc,scale=fit_nuisance(torch,model,fx,labels[train,None].astype(np.float32),
                vx,labels[valid,None].astype(np.float32),hx,labels[held,None].astype(np.float32),rc)
            eps_hat[held]=pred[:,0]
            fold_dir=out/f'fold{meta["fold"]}'; fold_dir.mkdir(exist_ok=True)
            pd.DataFrame(progress).assign(round=round_id).to_csv(fold_dir/'epsilon_epochs.csv',index=False,mode='a',header=not (fold_dir/'epsilon_epochs.csv').exists())
            fitlogs.append(dict(fold=meta['fold'],train_rows=len(train),valid_rows=len(valid),held_rows=len(held),**stats))
        if not np.isfinite(eps_hat).all(): raise ValueError('Missing cross-fitted epsilon')
        residual=y-fdesign@theta-eps_hat
        factor=gradient_hat-design
        w=weights(fold)
        score=factor.T@(w*residual)
        matrix=factor.T@(w[:,None]*factor)
        eig=np.linalg.eigvalsh(matrix)
        ridge=cfg['fit_interval_s']**2/len(y)
        step=np.linalg.solve(matrix+ridge*np.eye(len(NAMES)),score)
        candidate=theta-step
        norm=float(np.linalg.norm(score))
        improved=norm<best
        if improved: best=norm; stale=0
        else: stale+=1
        history.append(dict(round=round_id,score_L2=norm,step_L2=float(np.linalg.norm(step)),
            best_score_L2=best,stale_rounds=stale,theta_input=theta.tolist(),theta_output=candidate.tolist(),
            min_eigenvalue=float(eig[0]),condition=float(np.linalg.cond(matrix)),ridge=ridge,
            elapsed_s=perf_counter()-started,fold_fits=fitlogs))
        pd.DataFrame([{k:v for k,v in row.items() if k!='fold_fits'} for row in history]).to_csv(out/'newton.csv',index=False)
        print(f'{run.name} round {round_id}: score={norm:.6g}, step={np.linalg.norm(step):.4g}, theta_e-6={candidate*1e6}',flush=True)
        theta=candidate
        if stale>=rc['score_patience']: break
    chosen=min(history,key=lambda r:r['score_L2'])
    selected=np.asarray(chosen['theta_input'])
    result=dict(state='fit_complete',theta_K_J=selected.tolist(),theta_last_output_K_J=theta.tolist(),
        rounds=len(history),best_score_round=chosen['round'],best_score_L2=chosen['score_L2'],rows=len(y),
        score_rule='selected input iterate with minimum cross-fitted score norm; no reference parameter used',
        integration=json.loads((run/'integration.json').read_text()))
    (out/'fit.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'round_fits.json').write_text(json.dumps([r['fold_fits'] for r in history],indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--suite',type=Path,default=ROOT/'configs')
    p.add_argument('--run',type=Path)
    p.add_argument('--transform',action='store_true')
    p.add_argument('--g-only',action='store_true')
    p.add_argument('--fit',action='store_true')
    p.add_argument('--label',default='repo_paper_i1trap_i2left')
    p.add_argument('--g-label',default='g_left_euler')
    p.add_argument('--all-left',action='store_true',default=True)
    a=p.parse_args()
    run=a.run if a.run is not None else ROOT/'runs'/f'euler5_dt5_20261202_seed{a.seed}'
    if a.transform: transform(run)
    gcfg=a.suite/f'seed{a.seed}'/'g.json'
    if a.g_only:
        g_dir=run/'results/nuisance'/a.g_label
        run_g(run,a.g_label,gcfg)
    if a.fit:
        g_dir=run/'results/nuisance'/a.g_label
        rc=json.loads((a.suite/f'seed{a.seed}'/'dml.json').read_text())
        rc['source_folds']=[[0],[1]]
        fit(run,g_dir,run/'results/fits'/a.label,rc,all_left=a.all_left)


if __name__=='__main__': main()
