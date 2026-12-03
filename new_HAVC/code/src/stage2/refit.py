"""Run the generic paper DML iteration with separate nuisance fits every round."""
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

from src.stage2.dml import D, NAMES, ROOT, load_natural, nuisance_splits, tokens, weights


def integral_labels(y, design, theta):
    """Direct labels (Delta Y - I1[f(theta)], I2[grad f(theta)])."""
    # Both quadratures use the measured path and the same exact integration rule.
    integral_f = design @ theta
    gradient = design
    return np.column_stack([y - integral_f, gradient])


def update(target, prediction, fold, theta, interval):
    """Paper score r A, matrix A A^T, and unconstrained Newton step."""
    w = weights(fold)
    residual = target[:, 0] - prediction[:, 0]
    factor = prediction[:, 1:] - target[:, 1:]
    scores = residual[:, None]*factor
    matrix = factor.T @ (w[:, None]*factor)
    score = scores.T @ w
    ridge = interval**2/len(fold)
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] <= 0 or not np.isfinite(score).all():
        raise ValueError(f'Invalid Newton system: eigenvalues {eigenvalues}, score {score}')
    rms = np.sqrt(np.diag(matrix))
    step = np.linalg.solve(matrix + ridge*np.eye(len(theta)), score)
    candidate = theta - step
    if not np.isfinite(candidate).all():
        raise ValueError(f'Nonfinite Newton proposal: {candidate}')
    record = dict(score_L2_before=float(np.linalg.norm(score)), step_L2_K_J=float(np.linalg.norm(step)),
                  nuisance_centered_RMSE_K=float(np.sqrt(w @ (residual**2))), gram_rank=int(np.linalg.matrix_rank(matrix)),
                  gram_cond=float(np.linalg.cond(matrix)), gram_scaled_cond=float(np.linalg.cond(matrix/np.outer(rms,rms))),
                  gram_min_J2=float(eigenvalues[0]), ridge_J2=ridge)
    return candidate, record, scores, matrix


def worker(out, fold):
    import torch
    sys.path.insert(0, str(ROOT.parent/'experiment'))
    import run as legacy
    from models import Nuisance

    plan = json.loads((out/'plan.json').read_text())
    cfg = plan['run_config']
    rc = plan['refit_config']
    torch.set_num_threads(rc['cpu_threads_per_fold'])
    legacy.DEVICE = 'cpu'
    with np.load(out/'exchange'/'data.npz') as data:
        arrays = {k: data[k] for k in ('y','design','features')}
        ix = [data[f'{k}{fold}'] for k in ('train','validation','held')]
    y, design, features = (arrays[k] for k in ('y','design','features'))
    train, valid, held = ix
    fit_x = torch.tensor(features[train], device=legacy.DEVICE)
    valid_x = torch.tensor(features[valid], device=legacy.DEVICE)
    held_x = torch.tensor(features[held], device=legacy.DEVICE)
    heads = ((slice(0,1),'epsilon',['residual_RMSE_K']),
             (slice(1,8),'gradient',[f'{name}_gradient_RMSE_J' for name in NAMES]))
    folder = out/'folds'/f'fold_{fold}'
    initial_labels = integral_labels(y[train],design[train],np.asarray(rc['initial_K_J'])).astype(np.float32)
    scale = np.maximum(initial_labels.std(axis=0),np.float32(0.001))
    networks = []
    for i, (columns, name, names) in enumerate(heads):
        torch.manual_seed(rc['seed'] + fold + 10000*i)
        model = Nuisance(features=features.shape[-1]).to(legacy.DEVICE)
        model.head[-1] = torch.nn.Linear(128,len(names)).to(legacy.DEVICE)
        networks.append(model)
        (folder/name).mkdir(parents=True)
    for line in sys.stdin:
        request = json.loads(line)
        round_id = request['round']
        theta = np.asarray(request['theta'],dtype=float)
        fit_y = integral_labels(y[train],design[train],theta).astype(np.float32)
        valid_y = integral_labels(y[valid],design[valid],theta).astype(np.float32)
        parts, progress = [], {}
        for (columns, name, names), model in zip(heads, networks):
            legacy.fit_nuisance(model,fit_x,fit_y[:,columns],valid_x,valid_y[:,columns],scale[columns],
                                rc['nuisance_epochs_max'],folder/name,cfg['fit_interval_s'],round_id,fold,output_names=names)
            pred = legacy.nuisance_predict(model,held_x).astype(np.float64)*scale[columns]
            parts.append(pred)
            last = pd.read_csv(folder/name/'nuisance.csv').iloc[-1]
            progress[name] = dict(epochs_run=int(last.epochs_run), best_epoch=int(last.best_epoch))
        np.save(out/'exchange'/f'held_{fold}.npy',np.concatenate(parts,axis=1))
        if round_id == rc['rounds']:
            for (_,name,_), model in zip(heads,networks):
                torch.save({'round':round_id,'theta_used_K_J':theta.tolist(),'scale':scale.tolist(),
                            'model':model.state_dict()},folder/name/'final_weights.pt')
        print(json.dumps({'round':round_id,'fold':fold,**progress}),flush=True)


def fit_refit(run, out, rc):
    cfg_bytes = (run/'config.yaml').read_bytes()
    cfg = json.loads(cfg_bytes)
    df = load_natural(run,cfg,subset=None)
    splits = list(nuisance_splits(df,cfg,rc['seed'],train_cap=len(df)))
    y = df.delta_Y_K.to_numpy()
    design = df[D].to_numpy()
    fold = df.fold.to_numpy()
    out.mkdir(parents=True,exist_ok=False)
    exchange = out/'exchange'
    exchange.mkdir()
    (out/'plan.json').write_text(json.dumps({'run_config':cfg,'refit_config':rc,'splits':[s for s,*_ in splits],
        'source_dataset_config_sha256':sha256(cfg_bytes).hexdigest()},indent=2)+'\n')
    indices = {f'{key}{split["fold"]}':ix for split,*parts in splits
               for key,ix in zip(('train','validation','held'),parts)}
    np.savez(exchange/'data.npz',y=y,design=design,features=tokens(df,cfg),**indices)
    stats, logs = [], []
    theta = np.asarray(rc['initial_K_J'],dtype=float)
    processes = []
    try:
        with ExitStack() as stack:
            for split,*_ in splits:
                i = split['fold']
                log = stack.enter_context((out/f'worker_{i}.log').open('w'))
                proc = subprocess.Popen([sys.executable,'-B','-u','-m','src.stage2.refit','--worker',str(i), '--output',str(out)],
                                        cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
                processes.append(proc)
            for round_id in range(1,rc['rounds']+1):
                begin = perf_counter()
                target = integral_labels(y,design,theta)
                prediction = np.full_like(target,np.nan)
                payload = json.dumps(dict(round=round_id,theta=theta.tolist()))+'\n'
                print(f'Round {round_id:02d}/{rc["rounds"]}: refitting epsilon and G in all {len(splits)} folds',flush=True)
                for proc in processes:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                for proc, (split,_,_,held) in zip(processes,splits):
                    message = proc.stdout.readline()
                    if not message:
                        raise RuntimeError(f'Worker {split["fold"]} exited in round {round_id}. See worker log.')
                    progress = json.loads(message)
                    if progress['round']!=round_id or progress['fold']!=split['fold']:
                        raise RuntimeError(f'Out-of-order worker response: {progress}')
                    prediction[held] = np.load(exchange/f'held_{split["fold"]}.npy')
                    rec = dict(round=round_id,fold=split['fold'])
                    for head in ('epsilon','gradient'):
                        rec.update({f'{head}_{key}':value for key,value in progress[head].items()})
                    logs.append(rec)
                    print(f'  fold {split["fold"]}: epsilon epochs {rec["epsilon_epochs_run"]} (best {rec["epsilon_best_epoch"]}), '
                          f'G epochs {rec["gradient_epochs_run"]} (best {rec["gradient_best_epoch"]})',flush=True)
                before = theta.copy()
                theta, stat, scores, matrix = update(target,prediction,fold,theta,cfg['fit_interval_s'])
                seconds = perf_counter()-begin
                stats.append(dict(round=round_id,**stat,seconds=seconds,**dict(zip(NAMES,theta))))
                pd.DataFrame(stats).to_csv(out/'newton.csv',index=False)
                pd.DataFrame(logs).to_csv(out/'round_fits.csv',index=False)
                print(f'  score={stat["score_L2_before"]:.6g} step={stat["step_L2_K_J"]:.5g} '
                      f'cond={stat["gram_scaled_cond"]:.3f} theta_e-6={np.round(theta*1e6,6)} ({seconds:.1f}s)',flush=True)
            for proc in processes:
                proc.stdin.close()
                if proc.wait()!=0:
                    raise RuntimeError('A nuisance worker failed to exit cleanly')
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            proc.stdout.close()
    np.savez_compressed(out/'final_oof.npz',target=target,prediction=prediction,score_by_row=scores,
                        matrix=matrix,theta_before=before,theta_after=theta,fold=fold,start_s=df.start_s,
                        trajectory=df.trajectory.to_numpy(dtype='U'))
    result = {'algorithm':'Separate epsilon(theta) and G(theta) refits each round using the project attention trainer',
              'rows':len(df),'folds':len(splits),'rounds':rc['rounds'],'head_training_calls':len(logs)*2,'parameter_order':NAMES,
              'theta_K_J':theta.tolist(),
              'final_round_theta_input_K_J':before.tolist(),'fit_device':'cpu','state':'fit_complete'}
    (out/'fit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for temp in exchange.iterdir():
        temp.unlink()
    exchange.rmdir()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='natural7'); p.add_argument('--label',default='refit20')
    p.add_argument('--config',type=Path,default=ROOT/'config/refit20.yaml')
    p.add_argument('--worker',type=int); p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.worker is not None:
        worker(args.output,args.worker)
        return
    for value in (args.run,args.label):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',value):
            p.error('Use a valid run and fit identifier')
    run = ROOT/'runs'/args.run
    fit_refit(run,run/'results'/'fits'/args.label,json.loads(args.config.read_text()))


if __name__=='__main__':
    main()
