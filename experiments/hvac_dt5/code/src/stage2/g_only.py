"""Fit G(Z)=E[D|Z] on dense external histories, without an outcome or DML update."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.stage2.cold_refit import fold_plan, fit_nuisance
from src.stage2.dml import D, NAMES, ROOT, Z


def offsets_for(cfg,interval):
    step, history = cfg['sample_seconds'], cfg['history_seconds']
    if step <= 0 or step != interval or history <= 0 or history % step:
        raise ValueError('History and interval must align to the Z sampling grid')
    return np.arange(-history,interval+step,step)


def read_dense(run,config,cfg):
    manifest = json.loads((run/'manifest.json').read_text())
    if manifest['dataset'] != 'stage2' or manifest['source'] != 'BESTEST Air natural operation; default thermostat only':
        raise ValueError('Only Stage 2 default thermostat trajectories are allowed')
    offsets = offsets_for(cfg,config['fit_interval_s'])
    if cfg['validation_purge_seconds'] < -offsets[0] + offsets[-1]:
        raise ValueError('The validation buffer must exceed the dense sample span')
    cols = ['time_s',*Z]
    data, x = [], []
    for trace in config['trajectories']:
        key = trace['id']
        path = run/'raw'/key
        df = pd.read_csv(path/'intervals.csv.gz',usecols=['start_s','end_s','active_heating',*D],float_precision='round_trip')
        df = df[df.active_heating].assign(trajectory=key,fold=trace['fold'])
        # G fitting does not read Delta Y or the indoor-temperature column.
        inputs = pd.read_csv(path/'observations.csv.gz',usecols=cols,float_precision='round_trip')
        grid = inputs.time_s.to_numpy()
        t = df.start_s.to_numpy()[:,None] + offsets
        ix = np.searchsorted(grid,t)
        if (ix>=len(grid)).any() or not np.array_equal(grid[ix],t):
            raise ValueError(f'Dense Z samples do not align within {key}')
        z = inputs[Z].to_numpy()[ix]
        z -= np.array([273.15,0,0,0,0,0,0,0])
        z /= np.array([20,800,800,800,1,2,600,300])
        day = 2*np.pi*(t%86400)/86400
        season = 2*np.pi*t/(365*86400)
        extras = np.stack([np.sin(day),np.cos(day),np.sin(season),np.cos(season),
                           np.broadcast_to(offsets/cfg['history_seconds'],t.shape)],axis=-1)
        x.append(np.concatenate([z,extras],axis=2).astype(np.float32))
        data.append(df)
    return pd.concat(data,ignore_index=True),np.concatenate(x),offsets


def make_network(torch,seq,channels,patch,outputs=7,independent_heads=False):
    from torch import nn
    if (seq-2)%patch:
        raise ValueError('The historical points must form complete patches')

    class DenseG(nn.Module):
        def __init__(self):
            super().__init__()
            self.history = nn.Linear(patch*channels,128)
            self.current = nn.Linear(channels,128)
            self.position = nn.Parameter(torch.zeros(1,(seq-2)//patch+2,128))
            layer = nn.TransformerEncoderLayer(128,8,512,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
            self.encoder = nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
            self.query = nn.Parameter(torch.randn(128)*.02)
            if independent_heads:
                self.heads = nn.ModuleList([
                    nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU(),
                                  nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
                    for _ in range(outputs)
                ])
                for head in self.heads:
                    nn.init.zeros_(head[-1].weight)
                    nn.init.zeros_(head[-1].bias)
            else:
                self.head = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU(),nn.Linear(128,outputs))
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)

        def forward(self,x):
            past = x[:,:-2].reshape(x.shape[0],-1,patch*channels)
            z = torch.cat([self.history(past),self.current(x[:,-2:])],dim=1)
            z = self.encoder(z+self.position)
            score = torch.softmax((z*self.query).sum(dim=-1)/128**.5,dim=1)
            pooled = (z*score[...,None]).sum(dim=1)
            if independent_heads:
                return torch.cat([head(pooled) for head in self.heads],dim=1)
            return self.head(pooled)

    return DenseG()


def fit_candidate(run_dir,label,k):
    plan=json.loads((run_dir/'config.json').read_text())
    cfg = plan['fit']
    begin = perf_counter()
    with np.load(run_dir/'work.npz') as f:
        x, Y = f['x'],f['D']
        train,valid,held = [f[f'{key}{k}'] for key in ('train','valid','held')]
    path = run_dir/'folds'/f'fold{k}'/label
    path.mkdir(parents=True,exist_ok=False)
    y,vy,hy = [Y[idx] for idx in (train,valid,held)]
    loc = y.mean(axis=0)
    sd = np.maximum(y.std(axis=0),1.0)
    validation_baseline = float(np.mean(((vy-loc)/sd)**2))
    if label=='dense_attention':
        import torch
        torch.set_num_threads(cfg['cpu_threads_per_fit'])
        torch.manual_seed(cfg['seed']+k)
        device = cfg.get('device','cpu')
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        model = make_network(torch,x.shape[1],x.shape[2],cfg['history_patch_points']).to(device)
        input_x,vx,hx = [torch.from_numpy(x[idx]).to(device) for idx in (train,valid,held)]
        prediction,history,stats,center,scale = fit_nuisance(torch,model,input_x,y,vx,vy,hx,hy,cfg)
        val_loss = stats['best_validation']
        best_iteration = stats['best_epoch']
        trace = pd.DataFrame(history).rename(columns={'epoch':'iteration'})
        torch.save({'model':model.state_dict(),'train_center':center,'train_scale':scale,
                    'sequence_length':x.shape[1],'feature_count':x.shape[2]},path/'model.pt')
        capacity = sum(p.numel() for p in model.parameters())
    elif label in ('dense_boosted','sparse_boosted'):
        from xgboost import XGBRegressor
        if label=='sparse_boosted':
            x=x[:,[plan['offsets_s'].index(t) for t in (-1800,-600,0,plan['offsets_s'][-1])]]
        flat = np.ascontiguousarray(x.reshape(len(x),-1))
        model=XGBRegressor(n_estimators=cfg['tree_estimators'],learning_rate=cfg['tree_learning_rate'],
            max_depth=cfg['tree_depth'],tree_method='hist',max_bin=64,objective='reg:squarederror',eval_metric='rmse',
            min_child_weight=cfg['tree_min_child_weight'],reg_lambda=cfg['tree_l2'],subsample=cfg['tree_subsample'],
            colsample_bytree=cfg['tree_column_subsample'],random_state=cfg['seed']+k,n_jobs=cfg['cpu_threads_per_fit'],
            early_stopping_rounds=cfg['tree_patience'])
        model.fit(flat[train],(y-loc)/sd,eval_set=[(flat[train],(y-loc)/sd),(flat[valid],(vy-loc)/sd)],verbose=False)
        prediction=model.predict(flat[held])*sd+loc
        best_iteration = int(model.best_iteration)+1
        history=model.evals_result()
        val_loss=float(np.mean(((model.predict(flat[valid])*sd+loc-vy)/sd)**2))
        trace = pd.DataFrame({'iteration':np.arange(1,len(history['validation_1']['rmse'])+1),
                              'validation_loss':np.asarray(history['validation_1']['rmse'])**2,
                              'train_loss':np.asarray(history['validation_0']['rmse'])**2})
        model.save_model(path/'model.ubj')
        np.savez(path/'normalization.npz',center=loc,scale=sd)
        capacity = None
    else:
        raise ValueError(label)
    trace.to_csv(path/'loss.csv',index=False)
    np.savez_compressed(path/'held.npz',y=hy,prediction=prediction,train_mean=loc,train_sd=sd)
    stats = dict(fold=k,model=label,best_iteration=best_iteration,validation_mse=val_loss,
                 validation_baseline_mse=validation_baseline,parameters=capacity,seconds=perf_counter()-begin)
    (path/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(f'Fold {k} {label}: validation MSE {val_loss:.5f}, mean baseline {validation_baseline:.5f}, best {best_iteration} ({stats["seconds"]:.0f}s)',flush=True)


def summarize(out):
    import matplotlib.pyplot as plt

    rows, component, chosen_array = [], [], []
    for k in (0,1):
        candidates = []
        for model in ('dense_attention','dense_boosted'):
            path=out/'folds'/f'fold{k}'/model
            stats=json.loads((path/'fit.json').read_text())
            with np.load(path/'held.npz') as f:
                yd,pred,loc,sd = [f[key] for key in ('y','prediction','train_mean','train_sd')]
            candidates.append((stats,yd,pred,loc,sd))
            rmse=np.sqrt(np.mean((yd-pred)**2,axis=0))
            baseline=np.sqrt(np.mean((yd-loc)**2,axis=0))
            err=np.sqrt(np.mean(((yd-pred)/sd)**2))
            base=np.sqrt(np.mean(((yd-loc)/sd)**2))
            rows.append(stats|dict(held_normalized_RMSE=err,mean_baseline_RMSE=base,improvement_pct=100*(1-err/base)))
            for name,e,m in zip(NAMES,rmse,baseline):
                component.append(dict(fold=k,model=model,component=name,RMSE_J=e,train_mean_RMSE_J=m,improvement_pct=100*(1-e/m)))
        chosen=min(candidates,key=lambda z:z[0]['validation_mse'])
        stats,yd,pred,loc,sd=chosen
        if stats['validation_mse']>=stats['validation_baseline_mse']:
            pred=np.broadcast_to(loc,yd.shape)
            name='train_mean'
        else:
            name=stats['model']
        for row in rows:
            if row['fold']==k:
                row['selected']=row['model']==name
        chosen_array.append((k,name,yd,pred))
    table=pd.DataFrame(rows)
    table.to_csv(out/'model_comparison.csv',index=False)
    pd.DataFrame(component).to_csv(out/'component_rmse.csv',index=False)
    with np.load(out/'work.npz') as source:
        full_pred=np.full_like(source['D'],np.nan)
        for k,name,yd,pred in chosen_array:
            full_pred[source[f'held{k}']]=pred
        if not np.isfinite(full_pred).all():
            raise ValueError('Missing selected out-of-fold predictions')
        np.savez_compressed(out/'selected_oof.npz',D=source['D'],G=full_pred,fold=source['fold'],
                            time_s=source['times'],trajectory=source['trajectory'])
    (out/'selected_models.json').write_text(json.dumps({str(k):name for k,name,*_ in chosen_array},indent=2)+'\n')
    fig, ax=plt.subplots(figsize=(7,4),layout='constrained')
    for idx,(label,g) in enumerate(table.groupby('model',sort=False)):
        ax.bar(g.fold+(idx-.5)*.32,g.improvement_pct,width=.31,label=label)
    ax.axhline(0,color='0.5',lw=1)
    ax.set(xticks=[0,1],xticklabels=['Fold 0','Fold 1'],ylabel='Held RMSE reduction vs train mean (%)')
    ax.legend()
    fig.savefig(out/'held_rmse.png',dpi=170)
    plt.close(fig)
    print(table.to_string(index=False),flush=True)


def sampling_ablation(out):
    results=[]
    for k in (0,1):
        for name,points in (('sparse_boosted',4),('dense_boosted',len(json.loads((out/'config.json').read_text())['offsets_s']))):
            root=out/'folds'/f'fold{k}'/name
            stats=json.loads((root/'fit.json').read_text())
            with np.load(root/'held.npz') as f:
                y,pred,loc,sd=(f[k] for k in ('y','prediction','train_mean','train_sd'))
            base=np.sqrt(np.mean(((y-loc)/sd)**2))
            error=np.sqrt(np.mean(((y-pred)/sd)**2))
            results.append({'fold':k,'model':name,'input_points':points,'validation_mse':stats['validation_mse'],
                            'held_normalized_RMSE':error,'improvement_vs_mean_pct':100*(1-error/base)})
    pd.DataFrame(results).to_csv(out/'sampling_ablation.csv',index=False)


def run_all(dataset,out,cfg):
    config_bytes=(dataset/'config.yaml').read_bytes()
    config=json.loads(config_bytes)
    df,x,offsets=read_dense(dataset,config,cfg)
    fold,parts=fold_plan(df,cfg)
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(fit=cfg,rows=len(df),offsets_s=offsets.tolist(),channels=Z+['sin_day','cos_day','sin_year','cos_year','relative_time'],
              splits=[m for m,*_ in parts],dataset_config_sha256=sha256(config_bytes).hexdigest())
    (out/'config.json').write_text(json.dumps(plan,indent=2)+'\n')
    indices={f'{key}{meta["fold"]}':idx for meta,*values in parts for key,idx in zip(('train','valid','held'),values)}
    np.savez(out/'work.npz',x=x,D=df[D].to_numpy(dtype=np.float32),fold=fold,times=df.start_s,
             trajectory=df.trajectory.to_numpy(dtype='U'),**indices)
    def launch(task):
        k,label=task
        log_path = out/f'{label}_fold{k}.log'
        with log_path.open('w') as log:
            subprocess.run([sys.executable,'-B','-u','-m','src.stage2.g_only','--worker',label,'--fold',str(k),
                            '--output',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(log_path.name,log_path.read_text().splitlines()[-1],flush=True)
    # Keep the memory footprint bounded when several independent seeds run together.
    with ThreadPoolExecutor(1) as executor:
        list(executor.map(launch,[(k,label) for label in ('dense_boosted','dense_attention','sparse_boosted') for k in (0,1)]))
    summarize(out)
    sampling_ablation(out)
    (out/'work.npz').unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='natural7'); p.add_argument('--label',default='g_dense30')
    p.add_argument('--config',type=Path,default=ROOT/'config/g_dense.yaml')
    p.add_argument('--worker',choices=['dense_attention','dense_boosted','sparse_boosted']); p.add_argument('--fold',type=int); p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.worker:
        fit_candidate(a.output,a.worker,a.fold)
        return
    for key in (a.run,a.label):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',key):
            p.error('Invalid run or diagnostic label')
    run=ROOT/'runs'/a.run
    run_all(run,run/'results'/'nuisance'/a.label,json.loads(a.config.read_text()))


if __name__=='__main__':
    main()
