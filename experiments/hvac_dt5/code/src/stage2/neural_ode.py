"""Joint seven-parameter and neural-background identification by ODE trajectory MSE."""
import argparse
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.stage2.cold_refit import fold_plan
from src.stage2.dml import NAMES, ROOT, load_natural, Z
from src.stage2.g_only import read_dense


def prepare(run, cfg, rc, horizon_s=300):
    data,_,_ = read_dense(run,cfg,rc)
    natural = load_natural(run,cfg,None)
    np.testing.assert_array_equal(data.start_s,natural.start_s)
    _,splits = fold_plan(natural,rc)
    # Joint MSE uses all eligible training days, with both validation days held
    # out globally. Preserve every source-fold purge exclusion as well.
    train_set = set(splits[0][1]) | set(splits[1][1])
    valid_set = set(splits[0][2]) | set(splits[1][2])
    purged_set = set()
    for _, train, valid, held in splits:
        purged_set |= set(range(len(natural))) - set(train) - set(valid) - set(held)
    train_set -= valid_set | purged_set
    assert not train_set & valid_set
    step = cfg['step_s']
    count = horizon_s//step
    parts = []
    for trace in cfg['trajectories']:
        frame = pd.read_csv(run/'raw'/trace['id']/'observations.csv.gz')
        rows = natural[natural.trajectory.eq(trace['id'])]
        time = frame.time_s.to_numpy()
        # Nonoverlapping shooting windows; require every constituent 5s interval
        # to belong to the same split and pass the original heating filter.
        lookup = {int(t):int(i) for i,t in zip(rows.index,rows.start_s)}
        for start in range(int(time[0])+1800,int(time[-1])-horizon_s+1,horizon_s):
            indices = [lookup.get(t,-1) for t in range(start,start+horizon_s,step)]
            partition = 'train' if all(i in train_set for i in indices) else 'validation' if all(i in valid_set for i in indices) else None
            if partition is None:
                continue
            origin = int((start-time[0])/step)
            history = frame.Q_W.to_numpy()[origin-360:origin]
            future = frame.iloc[origin:origin+count+1]
            exterior = future[Z].to_numpy(copy=True)
            exterior[:,0] -= 273.15
            exterior /= np.array([20,800,800,800,1,2,600,300])
            phase = 2*np.pi*future.time_s.to_numpy()/86400
            year = phase/365
            z = np.column_stack([exterior,np.sin(phase),np.cos(phase),np.sin(year),np.cos(year)])
            parts.append(dict(partition=partition,history=history,
                              flow=future.flow_kg_s.to_numpy(),supply=future.supply_K.to_numpy(),z=z,
                              initial=float(future.room_K.iloc[0]),target=future.room_K.to_numpy()[1:]))
    if not parts:
        raise ValueError('No complete Neural ODE shooting windows')
    arrays = {name:torch.tensor(np.stack([p[name] for p in parts]),dtype=torch.float32,device=rc.get('device','cuda'))
              for name in ['history','flow','supply','z','initial','target']}
    partition = np.array([p['partition'] for p in parts])
    audit = dict(total_windows=len(parts), training_windows=int(np.sum(partition=='train')),
                 validation_windows=int(np.sum(partition=='validation')),
                 train_validation_overlap=bool(set(np.flatnonzero(partition=='train')) & set(np.flatnonzero(partition=='validation'))),
                 outer_split='global union of source-fold validation rows; training is union of training rows minus global validation and purge exclusions',
                 constituent_interval_s=step, intervals_per_window=count,
                 trajectory_counts={str(k):int(sum(p['partition']==k for p in parts)) for k in ('train','validation')})
    return arrays,partition,audit


class ThermalODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta_scaled = nn.Parameter(torch.zeros(7))
        self.background = nn.Sequential(nn.Linear(12,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,1))
        nn.init.zeros_(self.background[-1].weight)
        nn.init.zeros_(self.background[-1].bias)

    def rollout(self, batch, step_s=5., background_values=None):
        y = batch['initial']
        history = batch['history']
        outputs = []
        boundaries = [0,12,24,60,120,240,360]
        theta = self.theta_scaled*1e-6
        # Historical measured values initialize the delay state. All Q values
        # after the shooting origin depend on the integrated indoor state.
        for t in range(batch['target'].shape[1]):
            q0 = batch['flow'][:,t]*1006*(batch['supply'][:,t]-y)
            lags = torch.stack([history[:,-b:history.shape[1]-a if a else None].mean(1)
                                for a,b in zip(boundaries[:-1],boundaries[1:])],dim=1)
            if background_values is None:
                g0 = self.background(batch['z'][:,t]).squeeze(-1)*.01
            else:
                g0 = background_values[:,t]
            derivative = theta[0]*q0+(lags*theta[1:]).sum(1)+g0
            trial = y+step_s*derivative
            q1 = batch['flow'][:,t+1]*1006*(batch['supply'][:,t+1]-trial)
            next_history = torch.cat([history[:,1:],((q0+q1)/2)[:,None]],dim=1)
            next_lags = torch.stack([next_history[:,-b:next_history.shape[1]-a if a else None].mean(1)
                                     for a,b in zip(boundaries[:-1],boundaries[1:])],dim=1)
            if background_values is None:
                g1 = self.background(batch['z'][:,t+1]).squeeze(-1)*.01
            else:
                g1 = background_values[:,t+1]
            end_derivative = theta[0]*q1+(next_lags*theta[1:]).sum(1)+g1
            y = y+step_s*(derivative+end_derivative)/2
            history = next_history
            outputs.append(y)
        return torch.stack(outputs,dim=1)


def execute(run, rc, epochs=150):
    torch.set_num_threads(2)
    torch.manual_seed(rc['seed'])
    cfg = json.loads((run/'config.yaml').read_text())
    out = run/'results/fits/neural_ode'
    out.mkdir(parents=True,exist_ok=False)
    device=rc.get('device','cuda')
    arrays,partition,partition_audit = prepare(run,cfg,rc)
    train = torch.tensor(np.flatnonzero(partition=='train'),device=device)
    valid = torch.tensor(np.flatnonzero(partition=='validation'),device=device)
    if not len(train) or not len(valid):
        raise ValueError('Neural ODE requires disjoint training and validation windows')
    assert not partition_audit['train_validation_overlap']
    (out/'partition_audit.json').write_text(json.dumps(partition_audit,indent=2)+'\n')
    model = ThermalODE().to(device)
    optimizer = torch.optim.AdamW([dict(params=[model.theta_scaled],lr=.01),
                                  dict(params=model.background.parameters(),lr=.0003)],weight_decay=0.)
    best,stale = float('inf'),0
    records=[]
    def batch(index):
        return {name:value[index] for name,value in arrays.items()}

    def rollout(index):
        b=batch(index)
        z=b['z']
        # Evaluate the time-only nuisance MLP as one batched call rather than
        # hundreds of tiny calls inside every Euler/Heun step.
        background=model.background(z.reshape(-1,z.shape[-1])).reshape(z.shape[:2]+(1,)).squeeze(-1)*.01
        return model.rollout(b,background_values=background)
    for epoch in range(1,epochs+1):
        model.train()
        total=0.
        for index in train[torch.randperm(len(train),device='cuda')].split(64):
            optimizer.zero_grad(set_to_none=True)
            loss=(rollout(index)-arrays['target'][index]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite Neural ODE loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())*len(index)
        model.eval()
        with torch.no_grad():
            validation=sum(float((rollout(ix)-arrays['target'][ix]).square().mean())*len(ix)
                           for ix in valid.split(64))/len(valid)
        records.append(dict(epoch=epoch,train_mse=total/len(train),validation_mse=validation,
                            **dict(zip(NAMES,(model.theta_scaled.detach().cpu().numpy()*1e-6).tolist()))))
        pd.DataFrame(records).to_csv(out/'training.csv',index=False)
        if validation < best-1e-8:
            best,stale,best_epoch=validation,0,epoch
            checkpoint=deepcopy(model.state_dict())
        else:
            stale+=1
        print(f'Neural ODE epoch {epoch}: validation {validation:.6g}, theta_e6={model.theta_scaled.detach().cpu().tolist()}',flush=True)
        if stale>=20:
            break
    model.load_state_dict(checkpoint)
    torch.save(checkpoint,out/'model.pt')
    result=dict(state='fit_complete',method='Joint Neural ODE trajectory MSE',parameter_order=NAMES,
                theta_K_J=(model.theta_scaled.detach().cpu().numpy()*1e-6).tolist(),seed=rc['seed'],
                best_epoch=best_epoch,epochs_run=epoch,train_windows=len(train),validation_windows=len(valid),
                partition=partition_audit,
                rollout_seconds=300,integration_step_seconds=5,solver='Explicit trapezoidal (Heun) delay-state integration',
                initial_theta_K_J=[0.]*7,background='12 external and time channels, 128-128 MLP',
                qualification='Joint structure/background identification. Stage 1 reference excluded from training and selection.')
    (out/'fit.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--epochs',type=int,default=150)
    args=parser.parse_args()
    execute(ROOT/'runs'/args.run,json.loads(open(args.config).read()),args.epochs)


if __name__=='__main__':
    main()
