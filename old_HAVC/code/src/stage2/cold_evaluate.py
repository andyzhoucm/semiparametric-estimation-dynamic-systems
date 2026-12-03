"""Evaluate the completed two-fold, cold-initialized DML run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage2.dml import NAMES, ROOT
from src.stage2.refit_evaluate import draw_updates


def evaluate(out, reference):
    fit = json.loads((out/'fit.json').read_text())
    plan = json.loads((out/'plan.json').read_text())
    rounds = pd.read_csv(out/'newton.csv')
    training = pd.read_csv(out/'round_fits.csv')
    rc = plan['refit_config']
    best_id = fit['best_scored_round']
    fixed_g = plan.get('fixed_g')
    assert len(rounds) == fit['rounds'] and len(training) == len(rounds)*(2 if fixed_g else 4)
    if fixed_g:
        assert set(training['head']) == {'epsilon'} and fit['gradient_training_calls'] == 0
    assert best_id == int(rounds.loc[rounds.score_L2_before.idxmin(),'round'])
    assert rounds.iloc[-1].stale_rounds == rc['score_patience'] or len(rounds)==rc['round_safety_limit']
    ref_bytes = reference.read_bytes()
    ref = json.loads(ref_bytes)
    cfg = plan['run_config']
    if ref['status'] != 'frozen' or ref['parameter_order'] != NAMES or any(ref[k] != cfg[k] for k in ('windows_min','cp_J_kgK')) or ref['response_interval_s'] != cfg['fit_interval_s'] or ref['primary_step_s'] != cfg['step_s']:
        raise ValueError('Reference does not match the DML feature specification')
    theta = np.array(fit['theta_K_J'])
    truth = np.array(ref['theta'])
    best_output = np.array(fit['best_round_newton_output_K_J'])
    try:
        earlier = np.array(json.loads((out.parent/'train_all'/'fit.json').read_text())['theta_K_J'])
    except FileNotFoundError:
        earlier = np.full(len(theta),np.nan)
    table = pd.DataFrame({'parameter':NAMES,'stage1_K_J':truth,'cold_dml_K_J':theta,'difference_K_J':theta-truth,
                          'best_round_newton_output_K_J':best_output,'previous_linear_K_J':earlier})
    table.to_csv(out/'comparison.csv',index=False)
    selected = training[training['round'].eq(best_id)].copy()
    prediction_quality = []
    for row in selected.itertuples():
        labels = ['epsilon'] if row.head=='epsilon' else NAMES
        for name,error,base in zip(labels,json.loads(row.held_rmse),json.loads(row.held_train_mean_rmse)):
            prediction_quality.append(dict(fold=row.fold,head=row.head,component=name,RMSE=error,train_mean_RMSE=base,
                                           RMSE_reduction_pct=100*(1-error/base),
                                           validation_loss_ratio=row.best_validation/row.epoch0_validation))
    quality = pd.DataFrame(prediction_quality)
    quality.to_csv(out/'best_nuisance_quality.csv',index=False)
    with np.load(out/'best_oof.npz') as oof:
        np.testing.assert_allclose(oof['theta_before'],theta,rtol=0,atol=0)
        np.testing.assert_allclose(oof['theta_after'],best_output,rtol=0,atol=0)
        if fixed_g:
            source=Path(fixed_g['source'])/'selected_oof.npz'
            assert sha256(source.read_bytes()).hexdigest() == fixed_g['prediction_sha256']
            with np.load(source) as gradient:
                np.testing.assert_array_equal(oof['prediction'][:,1:],gradient['G'])
        draws = draw_updates(oof['trajectory'],oof['fold'],oof['target'],oof['prediction'],theta,plan)
    # This describes only the resampled update at the selected fixed point.
    # It is not a confidence interval for a model selected by score early stopping.
    step_quantiles = np.quantile(draws - theta,[.025,.975],axis=0)
    pd.DataFrame({'parameter':NAMES,'step_low_K_J':step_quantiles[0],'step_high_K_J':step_quantiles[1]}).to_csv(
        out/'conditional_step_bootstrap.csv',index=False)
    metrics = {'reference_sha256':sha256(ref_bytes).hexdigest(),'best_scored_round':best_id,'completed_rounds':len(rounds),
               'score_at_selected_theta_KJ':fit['best_score_L2'],'L2_vs_stage1_K_J':float(np.linalg.norm(theta-truth)),
               'L2_vs_stage1_after_selected_round_step_K_J':float(np.linalg.norm(best_output-truth)),
               'nuisance_parameters':training.groupby('head').parameters.first().astype(int).to_dict(),
               'nuisance_best_epoch_0_counts':training.assign(zero=training.best_epoch.eq(0)).groupby('head').zero.sum().astype(int).to_dict()}
    (out/'evaluation.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    fig, axes = plt.subplots(4,2,figsize=(11,9),layout='constrained')
    for name,ref_value,ax in zip(NAMES,truth,axes.flat):
        ax.plot(rounds['round'],rounds[f'{name}_input']*1e6,marker='o',ms=3,label='Scored iterate')
        ax.axhline(ref_value*1e6,color='#b45435',ls='--',label='Stage 1')
        ax.axvline(best_id,color='0.55',ls=':',lw=1)
        ax.set(title=name,ylabel=r'$10^{-6}$ K/J')
    axes.flat[0].legend(fontsize=8)
    ax = axes.flat[-1]
    ax.semilogy(rounds['round'],rounds.score_L2_before,marker='o',ms=3,label='Held fold score norm')
    ax.axvline(best_id,color='0.55',ls=':',lw=1)
    ax.set(title='Score and early stopping',ylabel='K J per interval')
    for ax in axes[-1,:]: ax.set_xlabel('DML round')
    fig.savefig(out/'rounds.png',dpi=160)
    plt.close(fig)
    print(table.to_string(index=False),flush=True)
    print(metrics,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='natural7'); p.add_argument('--label',default='cold2_early')
    p.add_argument('--reference',type=Path,default=ROOT/'runs/full7/results/reference.json')
    a = p.parse_args()
    evaluate(ROOT/'runs'/a.run/'results'/'fits'/a.label,a.reference)
