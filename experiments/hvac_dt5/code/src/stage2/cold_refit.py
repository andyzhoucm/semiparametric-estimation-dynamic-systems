"""Two-fold integral DML with cold nuisance fits and outer score early stopping."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.stage2.dml import D, NAMES, ROOT, load_natural, tokens
from src.stage2.refit import integral_labels, update


def score_progress(score, best, stale):
    if score < best:
        return score, 0, True
    return best, stale + 1, False


def fold_plan(data, rc):
    sources = rc['source_folds']
    if len(sources) != 2 or sorted(k for item in sources for k in item) != sorted(data.fold.unique()):
        raise ValueError('Source folds must form an exact two-fold partition')
    twofold = np.empty(len(data),dtype=int)
    parts = []
    for k, source in enumerate(sources):
        held = data.fold.isin(source).to_numpy()
        valid = np.zeros(len(data),dtype=bool)
        train = ~held
        purge_s = rc['validation_purge_seconds']
        validation_days = {}
        eligible_names = sorted(data.loc[~held,'trajectory'].unique())
        for j,(name,rows) in enumerate(data[~held].groupby('trajectory',sort=True)):
            if rc.get('validation_mode') == 'one_whole_day' and name != eligible_names[0]:
                continue
            offset = 0 if rc.get('validation_mode') == 'one_whole_day' else rc['validation_day_offsets'][j % len(rc['validation_day_offsets'])]
            day = int(name[1:]) - 1 + offset  # Natural trajectory IDs are d<starting day of year>.
            begin,end = day*86400,(day+1)*86400
            valid[rows.index] = rows.start_s.ge(begin) & rows.end_s.le(end)
            excluded = data.index[~held & data.start_s.lt(end+purge_s) & data.end_s.gt(begin-purge_s)]
            train[excluded] = False
            validation_days[name] = day+1
        if not valid.any() or (held & valid).any() or (valid & train).any():
            raise ValueError('Invalid separation between fitting, validation and held scores')
        twofold[held] = k
        indices = [np.flatnonzero(mask) for mask in (train,valid,held)]
        parts.append((dict(fold=k, training=list(data.loc[train,'trajectory'].unique()),
                           validation_days_by_trajectory=validation_days,
                           held=list(data.loc[held,'trajectory'].unique()),
                           training_rows=int(train.sum()), validation_rows=int(valid.sum()),
                           purged_rows=int((~held & ~valid & ~train).sum()),held_rows=int(held.sum())), *indices))
    return twofold, parts


def fit_nuisance(torch, net, x, y_np, vx, vy_np, held_x, held_y, rc):
    """Independent train-only normalization and full validation-block early stopping."""
    from copy import deepcopy

    location = y_np.mean(axis=0)
    scale = np.maximum(y_np.std(axis=0), np.float32(0.001))
    target = torch.from_numpy((y_np-location)/scale).to(x.device)
    valid = torch.from_numpy((vy_np-location)/scale).to(vx.device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=rc['nuisance_learning_rate'],weight_decay=rc['nuisance_weight_decay'])
    batch_size = rc['nuisance_batch_size']

    @torch.no_grad()
    def predict(values):
        net.eval()
        return torch.cat([net(batch) for batch in values.split(batch_size)])

    baseline = float((predict(vx)-valid).square().mean())
    best, best_epoch = baseline, 0
    checkpoint = deepcopy(net.state_dict())
    stale, rows = 0, []
    for epoch in range(1,rc['nuisance_max_epochs']+1):
        net.train()
        train_total = 0.
        for idx in torch.randperm(len(x)).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = (net(x[idx])-target[idx]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite nuisance loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            train_total += float(loss.detach())*len(idx)
        val = float((predict(vx)-valid).square().mean())
        rows.append(dict(epoch=epoch,train_loss=train_total/len(x),validation_loss=val))
        print(f'nuisance epoch={epoch} train={train_total/len(x):.6g} validation={val:.6g}', file=sys.stderr, flush=True)
        if val < best-rc['nuisance_min_delta']:
            best, best_epoch, stale = val, epoch, 0
            checkpoint = deepcopy(net.state_dict())
        else:
            stale += 1
        if stale >= rc['nuisance_patience']:
            break
    net.load_state_dict(checkpoint)
    prediction = predict(held_x).cpu().numpy().astype(float)*scale+location
    err = np.sqrt(np.mean((prediction-held_y)**2,axis=0))
    naive = np.sqrt(np.mean((held_y-location)**2,axis=0))
    return prediction, rows, dict(epochs_run=epoch,best_epoch=best_epoch,epoch0_validation=baseline,best_validation=best,
                                  held_rmse=err.tolist(),held_train_mean_rmse=naive.tolist()), location, scale


def worker(out, fold):
    import torch
    sys.path.insert(0,str(ROOT.parent/'experiment'))
    from models import Nuisance

    plan = json.loads((out/'plan.json').read_text())
    rc = plan['refit_config']
    fixed_g = plan.get('fixed_g')
    if fixed_g:
        from src.stage2.g_only import make_network
    torch.set_num_threads(rc['cpu_threads_per_fold'])
    device = rc.get('device','cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    with np.load(out/'exchange'/'shared.npz') as z:
        y,d,feat = (z[key] for key in ('y','design','features'))
        ix = [z[f'{key}{fold}'] for key in ('train','valid','held')]
    train, valid, held = ix
    x,vx,hx = [torch.from_numpy(feat[idx]).to(device) for idx in ix]
    heads = [('epsilon',slice(0,1),1)]
    if not fixed_g:
        heads.append(('gradient',slice(1,8),7))
    directory = out/'folds'/f'fold{fold}'
    directory.mkdir(parents=True)
    for line in sys.stdin:
        task = json.loads(line)
        theta = np.asarray(task['theta'],dtype=float)
        labels = [integral_labels(y[idx],d[idx],theta).astype(np.float32) for idx in ix]
        parts, runs = [], []
        for i,(name,cols,size) in enumerate(heads):
            # Reset both the model and RNG to a reproducible, matched starting point.
            torch.manual_seed(rc['seed'] + fold + 10000*i)
            if fixed_g:
                net = make_network(torch,x.shape[1],x.shape[2],fixed_g['history_patch_points'],outputs=size)
            else:
                net = Nuisance(features=x.shape[-1])
                net.head[-1] = torch.nn.Linear(128,size)
            torch.nn.init.zeros_(net.head[-1].weight)
            torch.nn.init.zeros_(net.head[-1].bias)
            net = net.to(device)
            fit_y, valid_y, held_y = [v[:,cols] for v in labels]
            prediction, progress, stats, location, scale = fit_nuisance(torch,net,x,fit_y,vx,valid_y,hx,held_y,rc)
            parts.append(prediction)
            stats.update(round=task['round'],fold=fold,head=name,parameters=sum(p.numel() for p in net.parameters()))
            runs.append(stats)
            path = directory/f'{name}_epochs.csv'
            pd.DataFrame(progress).assign(round=task['round']).to_csv(path,index=False,mode='a',header=not path.exists())
            torch.save({'round':task['round'],'theta_input_K_J':theta.tolist(),'center':location.tolist(),
                        'scale':scale.tolist(),'model':net.state_dict()},out/'exchange'/f'{name}_{fold}.pt')
        np.save(out/'exchange'/f'prediction_{fold}.npy',np.column_stack(parts))
        print(json.dumps(runs,allow_nan=False),flush=True)


def save_oof(path,target,prediction,matrix,theta_in,theta_out,fold,data):
    np.savez_compressed(path,target=target,prediction=prediction,matrix=matrix,theta_before=theta_in,
                        theta_after=theta_out,fold=fold,start_s=data.start_s,trajectory=data.trajectory.to_numpy(dtype='U'))


def load_fixed_gradient(g_dir, natural, fold, design, splits, config_bytes):
    """Use only the frozen, aligned OOF prediction from an identical two-fold split."""
    from src.stage2.g_only import offsets_for

    plan = json.loads((g_dir/'config.json').read_text())
    if plan['dataset_config_sha256'] != sha256(config_bytes).hexdigest() or plan['splits'] != [m for m,*_ in splits]:
        raise ValueError('Fixed G training/validation/held splits differ from the DML run')
    config = json.loads(config_bytes)
    offsets = offsets_for(plan['fit'],config['fit_interval_s'])
    if not np.array_equal(plan['offsets_s'],offsets):
        raise ValueError('Fixed G sample grid differs from the input configuration')
    path = g_dir/'selected_oof.npz'
    with np.load(path) as oof:
        for key,value in (('fold',fold),('time_s',natural.start_s),('trajectory',natural.trajectory.to_numpy(dtype='U')),
                          ('D',design.astype(oof['D'].dtype))):
            if not np.array_equal(oof[key],value):
                raise ValueError(f'Fixed G rows do not match DML input: {key}')
        gradient = oof['G'].astype(float)
    if gradient.shape != design.shape or not np.isfinite(gradient).all():
        raise ValueError('Fixed G is missing seven finite predictions per held row')
    record = {'prediction_sha256':sha256(path.read_bytes()).hexdigest(),'offsets_s':offsets.tolist(),
              'source':str(g_dir),'history_patch_points':plan['fit']['history_patch_points'],
              'selected_models':json.loads((g_dir/'selected_models.json').read_text())}
    return gradient,record,plan['fit']


def train(run,out,rc,g_dir=None):
    config_bytes = (run/'config.yaml').read_bytes()
    cfg = json.loads(config_bytes)
    natural = load_natural(run,cfg,None)
    fold,splits = fold_plan(natural,rc)
    y = natural.delta_Y_K.to_numpy()
    design = natural[D].to_numpy()
    gradient = None
    if g_dir is not None:
        from src.stage2.g_only import read_dense

        gradient,g_record,g_cfg = load_fixed_gradient(g_dir,natural,fold,design,splits,config_bytes)
        dense,features,_ = read_dense(run,cfg,g_cfg)
        if not np.array_equal(dense[['trajectory','start_s',*D]],natural[['trajectory','start_s',*D]]):
            raise ValueError('Dense epsilon input is not aligned with the outcome and integral rows')
    else:
        features = tokens(natural,cfg)
    out.mkdir(parents=True)
    exchange = out/'exchange'; exchange.mkdir()
    plan = {'run_config':cfg,'refit_config':rc,'splits':[meta for meta,*_ in splits],
            'source_dataset_config_sha256':sha256(config_bytes).hexdigest()}
    if gradient is not None:
        plan['fixed_g'] = g_record
        print(f'Using fixed G for all {len(y)} held rows; SHA-256 {g_record["prediction_sha256"]}',flush=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    indices = {f'{key}{meta["fold"]}':idx for meta,*parts in splits for key,idx in zip(('train','valid','held'),parts)}
    np.savez(exchange/'shared.npz',y=y,design=design,features=features,**indices)
    theta = np.asarray(rc['initial_K_J'],dtype=float)
    history, diagnostics, workers = [], [], []
    best, stale, best_round = np.inf, 0, 0
    stop = 'safety limit'
    try:
        with ExitStack() as stack:
            for meta,*_ in splits:
                k = meta['fold']
                err = stack.enter_context((out/f'worker{k}.log').open('w'))
                workers.append(subprocess.Popen([sys.executable,'-B','-u','-m','src.stage2.cold_refit','--worker',str(k),
                                                  '--output',str(out)],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                                 stderr=err,text=True,bufsize=1))
            for i in range(1,rc['round_safety_limit']+1):
                started = perf_counter()
                target = integral_labels(y,design,theta)
                predicted = np.full_like(target,np.nan)
                if gradient is not None:
                    predicted[:,1:] = gradient
                msg = json.dumps(dict(round=i,theta=theta.tolist()))+'\n'
                mode = 'cold epsilon, fixed G' if gradient is not None else 'cold initialization for epsilon and G'
                print(f'Round {i}: 2 folds, {mode}',flush=True)
                for proc in workers:
                    proc.stdin.write(msg); proc.stdin.flush()
                for proc,(meta,_,_,held) in zip(workers,splits):
                    response = proc.stdout.readline()
                    if not response:
                        raise RuntimeError(f'Fold {meta["fold"]} stopped; see its worker log')
                    records = json.loads(response)
                    if any(v['round']!=i or v['fold']!=meta['fold'] for v in records):
                        raise RuntimeError(f'Invalid worker response {records}')
                    diagnostics.extend(records)
                    predictions = np.load(exchange/f'prediction_{meta["fold"]}.npy')
                    if gradient is not None:
                        predicted[held,:1] = predictions
                    else:
                        predicted[held] = predictions
                    for v in records:
                        print(f'  fold {v["fold"]} {v["head"]}: best epoch {v["best_epoch"]}/{v["epochs_run"]}, '
                              f'val {v["epoch0_validation"]:.4g} -> {v["best_validation"]:.4g}',flush=True)
                proposal, stats, _, matrix = update(target,predicted,fold,theta,cfg['fit_interval_s'])
                best,stale,improved = score_progress(stats['score_L2_before'],best,stale)
                if improved:
                    best_round = i
                    best_input, best_proposal = theta.copy(), proposal.copy()
                    best_theta_score = stats['score_L2_before']
                    save_oof(out/'best_oof.npz',target,predicted,matrix,theta,proposal,fold,natural)
                    for meta,*_ in splits:
                        k = meta['fold']
                        for name in (('epsilon',) if gradient is not None else ('epsilon','gradient')):
                            checkpoint = exchange/f'{name}_{k}.pt'
                            checkpoint.replace(out/'folds'/f'fold{k}'/f'{name}_best_score.pt')
                history.append(dict(round=i,**stats,best_score_L2=best,stale_rounds=stale,
                                    took_best_score=improved,elapsed_s=perf_counter()-started,
                                    **{f'{name}_input':value for name,value in zip(NAMES,theta)},**dict(zip(NAMES,proposal))))
                pd.DataFrame(history).to_csv(out/'newton.csv',index=False)
                pd.DataFrame(diagnostics).to_csv(out/'round_fits.csv',index=False)
                print(f'  score={stats["score_L2_before"]:.6g}; best={best:.6g} at {best_round}; '
                      f'stale={stale}/{rc["score_patience"]}; step={stats["step_L2_K_J"]:.4g}; '
                      f'theta_after_e-6={np.round(proposal*1e6,5)} ({history[-1]["elapsed_s"]:.1f}s)',flush=True)
                if stale >= rc['score_patience']:
                    stop = 'three consecutive rounds without a new lowest score'
                    break
                theta = proposal
            for proc in workers:
                proc.stdin.close()
                if proc.wait()!=0:
                    raise RuntimeError('Nuisance worker failed to exit')
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            proc.stdout.close()
    # The round score is measured at theta_input. Its Newton output is also retained,
    # but calling that output the minimum-score parameter would be off by one round.
    result = dict(state='fit_complete',parameter_order=NAMES,rows=len(y),folds=2,rounds=len(history),
                  nuisance_training_calls=len(diagnostics),stop_reason=stop,best_scored_round=best_round,
                  best_score_L2=best_theta_score,best_scored_theta_K_J=best_input.tolist(),
                  best_round_newton_output_K_J=best_proposal.tolist(),last_round_newton_output_K_J=proposal.tolist(),
                  theta_K_J=best_input.tolist())
    if gradient is not None:
        result.update(fixed_g=True,gradient_training_calls=0,epsilon_training_calls=len(diagnostics))
    (out/'fit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for path in exchange.iterdir():
        path.unlink()
    exchange.rmdir()
    print(f'Stopped after {len(history)} rounds: {stop}. Best scored iterate was the input to round {best_round}.',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='natural7'); p.add_argument('--label',default='cold2_early')
    p.add_argument('--config',type=Path,default=ROOT/'config/refit2_early.yaml')
    p.add_argument('--fixed-g',type=Path,help='Finished G-only directory with selected OOF predictions.')
    p.add_argument('--worker',type=int); p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.worker is not None:
        worker(a.output,a.worker)
        return
    if any(not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*',v) for v in (a.run,a.label)):
        p.error('Invalid run or fit identifier')
    run=ROOT/'runs'/a.run
    train(run,run/'results'/'fits'/a.label,json.loads(a.config.read_text()),a.fixed_g)


if __name__=='__main__':
    main()
