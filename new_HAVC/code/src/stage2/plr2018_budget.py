"""Extended-budget PLR nuisance training, with fixed-m and extended-m contrasts."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np
import pandas as pd

from src.stage2.cold_refit import fit_nuisance
from src.stage2.dml import NAMES, ROOT, weights
from src.stage2.g_only import make_network
from src.stage2.plr2018 import prepare, partialling_out
from src.stage2.seed_repeats import SEEDS

LABEL='plr2018_budget'


def train(run_name,k,head):
    import torch

    run=ROOT/'runs'/run_name
    out=run/'results/fits'/LABEL
    plan=json.loads((out/'plan.json').read_text())
    rc=dict(plan['refit_config'])
    rc['nuisance_max_epochs']=plan['budget_by_fold'][str(k)]
    if head=='ell':
        outputs=1
    else:
        outputs=7
    torch.set_num_threads(2)
    torch.manual_seed(rc['seed']+k)
    with np.load(out/'training.npz') as saved:
        x=saved['x']
        y=saved['y'][:,None].astype(np.float32) if head=='ell' else saved['D'].astype(np.float32)
        ix=[saved[f'{name}{k}'] for name in ['train','valid','held']]
    net=make_network(torch,x.shape[1],x.shape[2],5,outputs=outputs).cuda()
    tx,vx,hx=[torch.from_numpy(x[idx]).cuda() for idx in ix]
    tr,va,held=ix
    prediction,history,stats,center,scale=fit_nuisance(torch,net,tx,y[tr],vx,y[va],hx,y[held],rc)
    folder=out/f'fold{k}'/head
    folder.mkdir(parents=True)
    pd.DataFrame(history).to_csv(folder/'epochs.csv',index=False)
    torch.save(dict(model=net.state_dict(),center=center,scale=scale),folder/'model.pt')
    np.savez_compressed(folder/'oof.npz',held=held,prediction=prediction)
    stats.update(epoch_cap=rc['nuisance_max_epochs'])
    (folder/'fit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(run_name,k,head,'best',stats['best_epoch'],'ran',stats['epochs_run'],'cap',stats['epoch_cap'],flush=True)


def main():
    for seed in SEEDS:
        name=f'linear7_seed{seed}'
        run=ROOT/'runs'/name
        fits=pd.read_csv(run/'results/fits/fixedg_dense30/round_fits.csv')
        budgets={str(k):max(100,int(fits.loc[fits.fold.eq(k),'epochs_run'].sum())) for k in [0,1]}
        prepare(name,LABEL,dict(nuisance_max_epochs=max(budgets.values()),nuisance_patience=30))
        out=run/'results/fits'/LABEL
        plan=json.loads((out/'plan.json').read_text())
        plan.update(budget_by_fold=budgets,budget_rule='Per head cap equals total iterative epsilon epochs in that fold, minimum 100. Validation patience 30.',
                    qualification='More generous per-head budget than the original. Additional m training increases total compute beyond iterative epsilon training. No claim of exactly equal compute.')
        (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks=[pool.submit(train,f'linear7_seed{seed}',k,head) for seed in SEEDS for k in [0,1] for head in ['ell','m']]
        for future in tasks:future.result()
    rows,components,selection=[],[],[]
    for seed in SEEDS:
        run=ROOT/'runs'/f'linear7_seed{seed}'
        out=run/'results/fits'/LABEL
        with np.load(out/'training.npz') as saved:
            y,d,old_m,fold=[saved[key] for key in ['y','D','m','fold']]
        ell=np.full(len(y),np.nan)
        new_m=old_m.copy()
        for k in [0,1]:
            with np.load(out/f'fold{k}/ell/oof.npz') as saved:
                ell[saved['held']]=saved['prediction'][:,0]
            stats=json.loads((out/f'fold{k}/m/fit.json').read_text())
            source=run/'results/nuisance/g_dense30'
            chosen=json.loads((source/'selected_models.json').read_text())[str(k)]
            old_loss=json.loads((source/f'folds/fold{k}'/chosen/'fit.json').read_text())['validation_mse'] if chosen!='train_mean' else stats['epoch0_validation']
            use_new=stats['best_validation']<old_loss
            if use_new:
                with np.load(out/f'fold{k}/m/oof.npz') as saved:new_m[saved['held']]=saved['prediction']
            selection.append(dict(seed=seed,fold=k,old_model=chosen,old_validation=old_loss,new_validation=stats['best_validation'],selected_extended=use_new))
        reference_path=ROOT/'runs'/f'linear7_seed{seed}_reference10/results/reference_candidate.json'
        truth=np.array(json.loads(reference_path.read_text())['theta'])
        for method,m in [('extended_ell_fixed_m',old_m),('extended_ell_selected_m',new_m)]:
            theta,score,condition=partialling_out(y,d,ell,m,weights(fold))
            rows.append(dict(seed=seed,method=method,relative_L2_pct=float(100*np.linalg.norm(theta-truth)/np.linalg.norm(truth))))
            (out/f'{method}.json').write_text(json.dumps(dict(theta_K_J=theta.tolist(),score_L2=float(np.linalg.norm(score)),condition=condition),indent=2)+'\n')
            for param,t,r in zip(NAMES,theta,truth):components.append(dict(seed=seed,method=method,parameter=param,estimate_K_J=t,reference_K_J=r,relative_error_pct=100*abs((t-r)/r)))
        for label,method in [('plr2018','original_plr2018'),('fixedg_dense30','iterative_dml')]:
            theta=np.array(json.loads((run/'results/fits'/label/'fit.json').read_text())['theta_K_J'])
            rows.append(dict(seed=seed,method=method,relative_L2_pct=float(100*np.linalg.norm(theta-truth)/np.linalg.norm(truth))))
        np.savez_compressed(out/'extended_oof.npz',y=y,D=d,ell=ell,old_m=old_m,selected_m=new_m,fold=fold)
    suite=ROOT/'runs/linear_seven_days'
    table=pd.DataFrame(rows)
    table.to_csv(suite/'plr2018_budget_comparison.csv',index=False)
    table.groupby('method').relative_L2_pct.agg(['mean','std']).to_csv(suite/'plr2018_budget_summary.csv')
    pd.DataFrame(components).to_csv(suite/'plr2018_budget_parameters.csv',index=False)
    pd.DataFrame(selection).to_csv(suite/'plr2018_budget_m_selection.csv',index=False)
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':main()
