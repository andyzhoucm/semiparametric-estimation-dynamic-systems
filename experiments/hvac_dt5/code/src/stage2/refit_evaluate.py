"""Evaluate the completed round-by-round DML experiment against the frozen reference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage2.dml import ROOT


def draw_updates(trajectory, fold, target, prediction, theta, plan):
    """Bootstrap the final Newton step at fixed iteration input and nuisance fits."""
    rc = plan['refit_config']
    rng = np.random.default_rng(rc['seed'] + 1024)
    a = prediction[:,1:] - target[:,1:]
    r = target[:,0] - prediction[:,0]
    p = len(theta)
    size = rc['bootstrap_draws']
    total_n = np.zeros(size)
    gram = np.zeros((size,p,p))
    score = np.zeros((size,p))
    folds = np.unique(fold)
    for f in folds:
        components = []
        for block in np.unique(trajectory[fold==f]):
            match = (fold == f) & (trajectory == block)
            factor = a[match]
            components.append((int(match.sum()),factor.T@factor,factor.T@r[match]))
        n,g,s = map(np.asarray,zip(*components))
        draws = rng.multinomial(len(n),np.full(len(n),1/len(n)),size=size)
        n_draw = draws@n
        total_n += n_draw
        gram += np.einsum('bk,kij->bij',draws,g)/n_draw[:,None,None]/len(folds)
        score += (draws@s)/n_draw[:,None]/len(folds)
    delta = plan['run_config']['fit_interval_s']
    system = gram + (delta**2/total_n)[:,None,None]*np.eye(p)
    return theta - np.linalg.solve(system,score[...,None])[...,0]


def evaluate(out, reference):
    fit = json.loads((out/'fit.json').read_text())
    rounds = pd.read_csv(out/'newton.csv')
    counts = pd.read_csv(out/'round_fits.csv')
    if fit['rounds']!=len(rounds) or len(counts)!=fit['rounds']*fit['folds']:
        raise ValueError('Refit experiment incomplete')
    plan = json.loads((out/'plan.json').read_text())
    ref_bytes = reference.read_bytes()
    ref = json.loads(ref_bytes)
    cfg = plan['run_config']
    if ref['status']!='frozen' or ref['parameter_order']!=fit['parameter_order'] or any(ref[k]!=cfg[k] for k in ('windows_min','cp_J_kgK')) or ref['response_interval_s']!=cfg['fit_interval_s'] or ref['primary_step_s']!=cfg['step_s']:
        raise ValueError('Reference does not match the completed refit')
    names = fit['parameter_order']
    theta = np.array(fit['theta_K_J'])
    truth = np.array(ref['theta'])
    with np.load(out/'final_oof.npz') as p:
        draw = draw_updates(p['trajectory'],p['fold'],p['target'],p['prediction'],p['theta_before'],plan)
    lo, hi = np.quantile(draw,[.025,.975],axis=0)
    rng = np.random.default_rng(plan['refit_config']['seed']+1)
    noise = rng.multivariate_normal(truth,ref['bootstrap_covariance_K2_J2'],len(draw))
    dif_lo, dif_hi = np.quantile(draw-noise,[.025,.975],axis=0)
    legacy_path = out.parent/'train_all'/'fit.json'
    previous = json.loads(legacy_path.read_text())['theta_K_J'] if legacy_path.exists() else [np.nan]*len(names)
    comparison = pd.DataFrame(dict(parameter=names,stage1_K_J=truth,refit_K_J=theta,previous_linear_K_J=previous,
                                  difference_K_J=theta-truth,refit_ci_low_K_J=lo,refit_ci_high_K_J=hi,
                                  difference_ci_low_K_J=dif_lo,difference_ci_high_K_J=dif_hi))
    comparison.to_csv(out/'comparison.csv',index=False)
    trajectory = rounds.assign(L2_vs_stage1_K_J=np.linalg.norm(rounds[names].to_numpy()-truth,axis=1))
    trajectory[['round','L2_vs_stage1_K_J']].to_csv(out/'error_by_round.csv',index=False)
    summary = {'reference_sha256':sha256(ref_bytes).hexdigest(),'L2_vs_stage1_K_J':float(np.linalg.norm(theta-truth)),
               'previous_linear_L2_vs_stage1_K_J':float(np.linalg.norm(np.asarray(previous)-truth)) if legacy_path.exists() else None,
               'uncertainty':'Final round trajectory bootstrap conditional on fixed nuisance networks and round input; Stage 1 covariance added for pairwise differences.'}
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    fig, axes = plt.subplots(4,2,figsize=(11,9),layout='constrained')
    for name, reference_value, ax in zip(names,truth,axes.flat):
        ax.plot(rounds['round'],rounds[name]*1e6,marker='o',ms=3,label='Refit DML')
        ax.axhline(reference_value*1e6,color='#b45435',ls='--',label='Stage 1')
        ax.set(title=name,ylabel=r'$10^{-6}$ K/J')
    axes.flat[0].legend(fontsize=8)
    ax = axes.flat[-1]
    ax.semilogy(rounds['round'],rounds.score_L2_before,marker='o',ms=3)
    ax.set(title='Score before each Newton update',ylabel='Score norm (K J)')
    for ax in axes[-1,:]:
        ax.set_xlabel('DML round')
    fig.savefig(out/'iterations.png',dpi=170)
    plt.close(fig)
    print(comparison.to_string(index=False),flush=True)
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='natural7'); p.add_argument('--label',default='refit20')
    p.add_argument('--reference',type=Path,default=ROOT/'runs/full7/results/reference.json')
    args=p.parse_args()
    evaluate(ROOT/'runs'/args.run/'results'/'fits'/args.label,args.reference)
