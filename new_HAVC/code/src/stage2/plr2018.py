"""Chernozhukov et al. (2018), equation (4.4), on integrated thermal data."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing

import numpy as np
import pandas as pd

from src.stage2.cold_refit import fit_nuisance, fold_plan, load_fixed_gradient
from src.stage2.dml import D, NAMES, ROOT, load_natural, weights
from src.stage2.g_only import make_network, read_dense
from src.stage2.seed_repeats import SEEDS


def partialling_out(y, design, ell, m, weight):
    residual_design = np.asarray(design)-m
    residual_y = np.asarray(y)-np.asarray(ell)
    root_weight = np.sqrt(weight)
    theta,_,rank,singular = np.linalg.lstsq(residual_design*root_weight[:,None],residual_y*root_weight,rcond=None)
    if rank != design.shape[1]:
        raise ValueError('Residualized design is not full rank')
    score = residual_design.T@(weight*(residual_y-residual_design@theta))
    return theta,score,float((singular[0]/singular[-1])**2)


def train_ell(run_name, fold_id, label='plr2018'):
    import torch

    run=ROOT/'runs'/run_name
    out=run/'results/fits'/label
    plan=json.loads((out/'plan.json').read_text())
    rc=plan['refit_config']
    torch.set_num_threads(rc['cpu_threads_per_fold'])
    torch.manual_seed(rc['seed']+fold_id)
    with np.load(out/'training.npz') as saved:
        x,y=saved['x'],saved['y'][:,None].astype(np.float32)
        train,valid,held=[saved[f'{name}{fold_id}'] for name in ['train','valid','held']]
    device=rc.get('device','cpu')
    net=make_network(torch,x.shape[1],x.shape[2],5,outputs=1).to(device)
    tx,vx,hx=[torch.from_numpy(x[ix]).to(device) for ix in [train,valid,held]]
    prediction,history,stats,center,scale=fit_nuisance(torch,net,tx,y[train],vx,y[valid],hx,y[held],rc)
    folder=out/f'fold{fold_id}'
    folder.mkdir(exist_ok=False)
    pd.DataFrame(history).to_csv(folder/'ell_epochs.csv',index=False)
    torch.save(dict(model=net.state_dict(),center=center,scale=scale),folder/'ell.pt')
    np.savez_compressed(folder/'ell_oof.npz',indices=held,ell=prediction[:,0])
    (folder/'fit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(f'{run_name} fold {fold_id}: ell best epoch {stats["best_epoch"]}',flush=True)


def prepare(run_name, label='plr2018', training_override=None):
    run=ROOT/'runs'/run_name
    previous=run/'results/fits/fixedg_dense30'
    original=json.loads((previous/'plan.json').read_text())
    rc=dict(original['refit_config'])
    if training_override:
        rc.update(training_override)
    config_bytes=(run/'config.yaml').read_bytes()
    cfg=json.loads(config_bytes)
    data=load_natural(run,cfg,None)
    fold,splits=fold_plan(data,rc)
    if [meta for meta,*_ in splits] != original['splits']:
        raise ValueError('Splits differ from the iterative experiment')
    design=data[D].to_numpy()
    m,provenance,g_cfg=load_fixed_gradient(run/'results/nuisance/g_dense30',data,fold,design,splits,config_bytes)
    dense,x,_=read_dense(run,cfg,g_cfg)
    np.testing.assert_array_equal(dense[['trajectory','start_s']].to_numpy(),data[['trajectory','start_s']].to_numpy())
    out=run/'results/fits'/label
    out.mkdir(exist_ok=False)
    plan=dict(method='2018 PLR partialling-out score, eq. (4.4)',
              paper='https://doi.org/10.1111/ectj.12097',refit_config=rc,splits=original['splits'],
              fixed_m=provenance,source_config_sha256=sha256(config_bytes).hexdigest(),
              weighting='Equal fold weight, matching the iterative experiment',
              solver='Unregularized weighted least squares, pooled cross-fitted score (DML2-style)',
              qualification='Blocked time-series adaptation. Original iid inference guarantees are not asserted.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    indices={f'{key}{meta["fold"]}':ix for meta,*parts in splits for key,ix in zip(['train','valid','held'],parts)}
    np.savez_compressed(out/'training.npz',x=x,y=data.delta_Y_K.to_numpy(),D=design,m=m,fold=fold,
                        time_s=data.start_s,trajectory=data.trajectory.to_numpy(dtype='U'),**indices)


def evaluate(run_name, label='plr2018'):
    run=ROOT/'runs'/run_name
    out=run/'results/fits'/label
    with np.load(out/'training.npz') as saved:
        y,design,m,fold=[saved[k] for k in ['y','D','m','fold']]
        ell=np.full(len(y),np.nan)
        for k in [0,1]:
            with np.load(out/f'fold{k}/ell_oof.npz') as predictions:
                ell[predictions['indices']]=predictions['ell']
        if not np.isfinite(ell).all():
            raise ValueError('Missing outcome nuisance predictions')
        theta,score,condition=partialling_out(y,design,ell,m,weights(fold))
        np.savez_compressed(out/'oof.npz',y=y,D=design,m=m,ell=ell,fold=fold,time_s=saved['time_s'],trajectory=saved['trajectory'])
    fit=dict(state='fit_complete',parameter_order=NAMES,theta_K_J=theta.tolist(),rows=len(y),
             outer_iterations=0,linear_solves=1,gram_condition=condition,score=score.tolist(),
             score_L2=float(np.linalg.norm(score)))
    (out/'fit.json').write_text(json.dumps(fit,indent=2)+'\n')
    (out/'training.npz').unlink()
    return theta


def main():
    names=[f'linear7_seed{seed}' for seed in SEEDS]
    for name in names:
        prepare(name)
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(train_ell,name,k) for name in names for k in [0,1]]
        for future in futures:
            future.result()
    rows,parameters=[],[]
    for seed,name in zip(SEEDS,names):
        estimate=evaluate(name)
        ref_path=ROOT/'runs'/f'{name}_reference10/results/reference_candidate.json'
        truth=np.array(json.loads(ref_path.read_text())['theta'])
        iterative=np.array(json.loads((ROOT/'runs'/name/'results/fits/fixedg_dense30/fit.json').read_text())['theta_K_J'])
        for method,value in [('plr2018',estimate),('iterative_dml',iterative)]:
            rows.append(dict(seed=seed,method=method,relative_L2_pct=float(100*np.linalg.norm(value-truth)/np.linalg.norm(truth)),
                             reference_sha256=sha256(ref_path.read_bytes()).hexdigest()))
            for parameter,t,r in zip(NAMES,value,truth):
                parameters.append(dict(seed=seed,method=method,parameter=parameter,estimate_K_J=t,reference_K_J=r,
                                       absolute_relative_error_pct=float(100*abs((t-r)/r))))
    table=pd.DataFrame(rows)
    suite=ROOT/'runs/linear_seven_days'
    table.to_csv(suite/'plr2018_comparison.csv',index=False)
    pd.DataFrame(parameters).to_csv(suite/'plr2018_parameters.csv',index=False)
    table.groupby('method').relative_L2_pct.agg(['mean','std']).to_csv(suite/'plr2018_summary.csv')
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':main()
