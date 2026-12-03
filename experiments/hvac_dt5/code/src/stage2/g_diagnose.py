"""Diagnose G estimation on the frozen trajectory split using validation selection."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.stage2.cold_refit import fit_nuisance, fold_plan
from src.stage2.dml import D, ROOT
from src.stage2.g_only import make_network, read_dense


def main():
    run = ROOT / 'runs/natural7'
    source = run / 'results/nuisance/g_dense30'
    out = run / 'results/nuisance/g_diagnostic'
    out.mkdir(exist_ok=False)
    plan = json.loads((source / 'config.json').read_text())
    cfg = dict(plan['fit'], nuisance_max_epochs=60, nuisance_patience=12)
    config = json.loads((run / 'config.yaml').read_text())
    data, x, _ = read_dense(run, config, cfg)
    fold, splits = fold_plan(data, cfg)
    assert [m for m, *_ in splits] == plan['splits']
    y = data[D].to_numpy(dtype=np.float32)
    flat = x.reshape(len(x), -1)
    torch.set_num_threads(2)
    rows, components, trajectories = [], [], []
    predictions = {}
    for meta, train, valid, held in splits:
        k = meta['fold']
        loc, scale = y[train].mean(0), y[train].std(0)
        targets = (y - loc) / scale

        def record(name, prediction, train_prediction, valid_prediction, **extra):
            error = np.mean(((prediction - y[held]) / scale)**2, axis=0)
            baseline = np.mean(targets[held]**2, axis=0)
            row = dict(fold=k, model=name,
                       train_mse=float(np.mean(((train_prediction-y[train])/scale)**2)),
                       validation_mse=float(np.mean(((valid_prediction-y[valid])/scale)**2)),
                       held_mse=float(error.mean()),
                       held_baseline_mse=float(baseline.mean()),
                       held_R2_vs_train_mean=float(1-error.mean()/baseline.mean()), **extra)
            rows.append(row)
            for j, column in enumerate(D):
                components.append(dict(fold=k,model=name,component=column,
                                       held_R2_vs_train_mean=float(1-error[j]/baseline[j])))
            for name_t, indices in data.iloc[held].groupby('trajectory').groups.items():
                position = np.searchsorted(held, indices)
                trajectories.append(dict(fold=k,model=name,trajectory=name_t,
                                         normalized_mse=float(np.mean(((prediction[position]-y[indices])/scale)**2))))
            predictions.setdefault(name, np.empty_like(y, dtype=float))[held] = prediction
            pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
            print(json.dumps(row), flush=True)

        checkpoint = torch.load(source/f'folds/fold{k}/dense_attention/model.pt', weights_only=False)
        model = make_network(torch, x.shape[1], x.shape[2], cfg['history_patch_points'])
        model.load_state_dict(checkpoint['model'])

        def predict(net, indices):
            net.eval()
            with torch.no_grad():
                result = torch.cat([net(torch.from_numpy(x[part])) for part in np.array_split(indices,max(1,int(np.ceil(len(indices)/256))))])
            return result.numpy()*scale+loc

        record('original_transformer',predict(model,held),predict(model,train),predict(model,valid))

        # Fit each candidate using only training rows and select on internal validation.
        best_loss = np.inf
        for alpha in [1., 100., 10000.]:
            ridge = Ridge(alpha=alpha).fit(flat[train],targets[train])
            val = ridge.predict(flat[valid])*scale+loc
            loss = np.mean(((val-y[valid])/scale)**2)
            if loss < best_loss:
                best_loss, best_ridge, best_alpha = loss, ridge, alpha
        record('ridge',best_ridge.predict(flat[held])*scale+loc,
               best_ridge.predict(flat[train])*scale+loc,best_ridge.predict(flat[valid])*scale+loc,
               alpha=best_alpha)

        for depth in [3,6]:
            tree = XGBRegressor(n_estimators=800,max_depth=depth,learning_rate=.03,
                                tree_method='hist',max_bin=64,min_child_weight=10,
                                reg_lambda=10.,subsample=.9,colsample_bytree=.8,n_jobs=2,
                                random_state=cfg['seed']+k,early_stopping_rounds=40)
            tree.fit(flat[train],targets[train],eval_set=[(flat[valid],targets[valid])],verbose=False)
            record(f'boosted_depth{depth}',tree.predict(flat[held])*scale+loc,
                   tree.predict(flat[train])*scale+loc,tree.predict(flat[valid])*scale+loc,
                   best_epoch=int(tree.best_iteration)+1)

        torch.manual_seed(cfg['seed']+k)
        net = make_network(torch,x.shape[1],x.shape[2],cfg['history_patch_points'])
        started = perf_counter()
        pred, history, stats, _, _ = fit_nuisance(
            torch,net,torch.from_numpy(x[train]),y[train],torch.from_numpy(x[valid]),y[valid],
            torch.from_numpy(x[held]),y[held],cfg)
        pd.DataFrame(history).to_csv(out/f'extended_fold{k}_loss.csv',index=False)
        record('extended_transformer',pred,predict(net,train),predict(net,valid),
               best_epoch=stats['best_epoch'],epochs_run=stats['epochs_run'],seconds=perf_counter()-started)
    pd.DataFrame(components).to_csv(out/'components.csv',index=False)
    pd.DataFrame(trajectories).to_csv(out/'trajectories.csv',index=False)
    np.savez_compressed(out/'oof.npz',fold=fold,D=y,**predictions)
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')


if __name__ == '__main__':
    main()
