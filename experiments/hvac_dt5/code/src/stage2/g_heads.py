"""Fit seven independent MLP output heads on the frozen dense G split."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.stage2.cold_refit import fit_nuisance, fold_plan
from src.stage2.dml import D, NAMES, ROOT
from src.stage2.g_only import make_network, read_dense
from src.stage2.refit import update


def main():
    run = ROOT / 'runs/natural7'
    source = run / 'results/nuisance/g_dense30'
    out = run / 'results/nuisance/g_heads30'
    original_plan = json.loads((source / 'config.json').read_text())
    cfg = original_plan['fit']
    config_bytes = (run / 'config.yaml').read_bytes()
    data, x, offsets = read_dense(run, json.loads(config_bytes), cfg)
    fold, splits = fold_plan(data, cfg)
    if [m for m, *_ in splits] != original_plan['splits']:
        raise ValueError('The original G split differs')
    out.mkdir(exist_ok=True)
    plan = dict(original_plan, architecture='shared dense Transformer; seven independent 128-128-64-1 MLP heads',
                dataset_config_sha256=sha256(config_bytes).hexdigest())
    (out / 'config.json').write_text(json.dumps(plan, indent=2)+'\n')
    y = data[D].to_numpy(dtype=np.float32)
    predicted = np.empty_like(y, dtype=float)
    metrics, components = [], []
    torch.set_num_threads(cfg['cpu_threads_per_fit'])
    for meta, train, valid, held in splits:
        k = meta['fold']
        torch.manual_seed(cfg['seed']+k)
        model = make_network(torch,x.shape[1],x.shape[2],cfg['history_patch_points'],independent_heads=True)
        # Use exactly the original encoder initialization, so that the head is
        # the only architecture change. Restart the training RNG for both designs.
        torch.manual_seed(cfg['seed']+k)
        original = make_network(torch,x.shape[1],x.shape[2],cfg['history_patch_points'])
        original_state = original.state_dict()
        state = model.state_dict()
        for key in state:
            if not key.startswith('heads.'):
                state[key] = original_state[key]
        model.load_state_dict(state)
        # Match the original RNG state immediately after network construction.
        started = perf_counter()
        folder = out / 'folds' / f'fold{k}'
        if (folder/'model.pt').exists():
            checkpoint = torch.load(folder/'model.pt',weights_only=False)
            model.load_state_dict(checkpoint['model'])
            center, scale = checkpoint['train_center'], checkpoint['train_scale']
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(part) for part in torch.from_numpy(x[held]).split(256)]).numpy().astype(float)*scale+center
            history = pd.read_csv(folder/'loss.csv')
            best = history.loc[history.validation_loss.idxmin()]
            stats = dict(best_epoch=int(best.epoch),epochs_run=len(history),best_validation=float(best.validation_loss))
        else:
            pred, history, stats, center, scale = fit_nuisance(
                torch,model,torch.from_numpy(x[train]),y[train],torch.from_numpy(x[valid]),y[valid],
                torch.from_numpy(x[held]),y[held],cfg)
            folder.mkdir(parents=True)
            pd.DataFrame(history).to_csv(folder/'loss.csv',index=False)
            torch.save(dict(model=model.state_dict(),train_center=center,train_scale=scale,
                            independent_heads=True),folder/'model.pt')
        predicted[held] = pred
        with np.load(source/f'folds/fold{k}/dense_attention/held.npz') as old:
            np.testing.assert_array_equal(old['y'],y[held])
            old_pred = old['prediction']
        baseline = np.sqrt(np.mean(((y[held]-center)/scale)**2))
        old_rmse = float(np.sqrt(np.mean(((old_pred-y[held])/scale)**2)))
        new_rmse = float(np.sqrt(np.mean(((pred-y[held])/scale)**2)))
        row = dict(fold=k,best_epoch=stats['best_epoch'],epochs_run=stats['epochs_run'],
                   validation_mse=stats['best_validation'],parameters=sum(p.numel() for p in model.parameters()),
                   old_held_normalized_RMSE=old_rmse,new_held_normalized_RMSE=new_rmse,
                   RMSE_reduction_vs_old_pct=100*(1-new_rmse/old_rmse),
                   RMSE_reduction_vs_mean_pct=float(100*(1-new_rmse/baseline)),seconds=perf_counter()-started)
        metrics.append(row)
        for j, name in enumerate(NAMES):
            old_error = float(np.sqrt(np.mean((old_pred[:,j]-y[held,j])**2)))
            new_error = float(np.sqrt(np.mean((pred[:,j]-y[held,j])**2)))
            components.append(dict(fold=k,parameter=name,old_RMSE_J=old_error,new_RMSE_J=new_error,
                                   reduction_pct=100*(1-new_error/old_error)))
        pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
        pd.DataFrame(components).to_csv(out/'components.csv',index=False)
        print(json.dumps(row),flush=True)
    np.savez_compressed(out/'selected_oof.npz',D=y,G=predicted,fold=fold,time_s=data.start_s,
                        trajectory=data.trajectory.to_numpy(dtype='U'))
    (out/'selected_models.json').write_text(json.dumps({str(k):'independent_mlp_heads' for k in (0,1)},indent=2)+'\n')
    # A fixed-nuisance sensitivity check isolates the effect of changing G on
    # one Newton update. Full DML must refit epsilon at subsequent theta values.
    dml = run/'results/fits/fixedg_dense30'
    with np.load(dml/'best_oof.npz') as saved:
        np.testing.assert_array_equal(saved['fold'],fold)
        np.testing.assert_array_equal(saved['target'][:,1:],data[D].to_numpy())
        target = saved['target']
        theta = saved['theta_before']
        new_prediction = saved['prediction'].copy()
        new_prediction[:,1:] = predicted
        proposal, stats, _, _ = update(target,new_prediction,fold,theta,30)
        result = dict(theta_input_K_J=theta.tolist(),new_G_one_step_K_J=proposal.tolist(),
                      original_G_one_step_K_J=saved['theta_after'].tolist(),**stats,
                      qualification='One step holding epsilon and theta fixed. Full DML is evaluated separately.')
    (out/'fixed_epsilon_step.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
