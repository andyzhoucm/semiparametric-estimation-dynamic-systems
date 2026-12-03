"""Compare completed natural DML fits to the frozen Stage 1 reference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def evaluate(run, reference_path):
    out = run/'results'
    # Check that the natural-only fit exists before any Stage 1 file is read.
    paths = {name:out/'fits'/name/'fit.json' for name in ('main','seed2','halfA','halfB')}
    optional = {'train6k':'Train 6k','train_all':'Train all'}
    for name in optional:
        sensitivity = out/'fits'/name/'fit.json'
        if sensitivity.exists():
            paths[name] = sensitivity
    fits = {name:json.loads(path.read_text()) for name,path in paths.items()}
    cfg = json.loads((run/'config.yaml').read_text())
    ref_bytes = reference_path.read_bytes()
    ref = json.loads(ref_bytes)
    if ref['status'] != 'frozen' or any(fit['parameter_order']!=ref['parameter_order'] for fit in fits.values()):
        raise ValueError('Incompatible or unfrozen reference')
    if any(ref[k] != cfg[k] for k in ('windows_min','cp_J_kgK')) or ref['response_interval_s']!=cfg['fit_interval_s'] or ref['primary_step_s']!=cfg['step_s']:
        raise ValueError('Natural intervals or thermal features do not match Stage 1')
    names = ref['parameter_order']; theta_ref = np.array(ref['theta']); ref_ci = np.array(ref['confidence_interval'])
    rng = np.random.default_rng(cfg['seed'])
    tables = out/'tables'; plots = out/'figures'
    tables.mkdir(exist_ok=True); plots.mkdir(exist_ok=True)
    estimates, diagnostics, spectra, score_checks = [], [], [], []
    main_boot = None
    clock_diagnostics = []
    for label, fit in fits.items():
        theta = np.array(fit['theta_K_J'])
        with np.load(out/'fits'/label/'oof.npz') as payload:
            d,y,p,w,b = (payload[x] for x in ('d','y','prediction','score_weights','bootstrap'))
            a = p[:,1:]-d
            if label=='main': main_boot = b.copy()
            sample_ref = rng.multivariate_normal(theta_ref,ref['bootstrap_covariance_K2_J2'],len(b))
            combined = b - sample_ref
            lo, hi = np.quantile(combined,[.025,.975],axis=0)
            ci = np.array(fit['bootstrap_ci_K_J'])
            for i,name in enumerate(names):
                estimates.append(dict(fit=label,parameter=name,natural_K_J=theta[i],stage1_K_J=theta_ref[i],
                                      difference_K_J=theta[i]-theta_ref[i],natural_CI_low_K_J=ci[i,0],natural_CI_high_K_J=ci[i,1],
                                      reference_CI_low_K_J=ref_ci[i,0],reference_CI_high_K_J=ref_ci[i,1],
                                      difference_CI_low_K_J=lo[i],difference_CI_high_K_J=hi[i]))
            centered = y - p[:,0]
            naive_r = centered + a @ theta_ref
            rmse_ref = float(np.sqrt(w @ (naive_r*naive_r)))
            raw_std = np.sqrt(w @ ((d - w@d)**2))
            residual_std = np.sqrt(w @ ((d - p[:,1:])**2))
            ref_moment = a.T@(w*naive_r)
            if label == 'main':
                hour = payload['times'] % 86400 / 3600
                for regime, mask in (('unoccupied', (hour < 8) | (hour >= 18)),
                                     ('first_occupied_hour', (hour >= 8) & (hour < 9)),
                                     ('other_occupied', (hour >= 9) & (hour < 18))):
                    weight = w[mask]
                    error = centered[mask] + a[mask] @ theta
                    clock_diagnostics.append(dict(regime=regime, rows=int(mask.sum()), score_weight=float(weight.sum()),
                                                  reference_score_KJ=(a[mask].T@(weight*naive_r[mask])).tolist(),
                                                  centered_RMSE_at_dml_K=float(np.sqrt(np.average(error**2, weights=weight))),
                                                  centered_RMSE_at_reference_K=float(np.sqrt(np.average(naive_r[mask]**2, weights=weight)))))
            for n, m, raw, partial in zip(names,ref_moment,raw_std,residual_std):
                score_checks.append(dict(fit=label,parameter=n,reference_score_KJ=m,raw_centered_SD_J=raw,
                                         residualized_RMS_J=partial))
        diagnostics.append(dict(fit=label,rows=fit['rows'],trajectories=fit['trajectory_count'],
                                L2_error_K_J=float(np.linalg.norm(theta-theta_ref)),
                                across_parameter_RMSE_K_J=float(np.sqrt(np.mean((theta-theta_ref)**2))),
                                centered_increment_RMSE_K=fit['centered_increment_RMSE_K'],centered_increment_RMSE_at_reference_K=rmse_ref,
                                gram_rank=fit['gram_rank'],raw_condition=fit['condition'],scaled_condition=fit['scaled_condition'],
                                min_gram_eigenvalue_J2=fit['eigenvalues_J2'][0],max_gram_eigenvalue_J2=fit['eigenvalues_J2'][-1],
                                score_L2_at_reference=float(np.linalg.norm(ref_moment)),score_L2_at_dml=float(np.linalg.norm(fit['score_after']))))
        for i,(n,s) in enumerate(zip(fit['unadjusted_eigenvalues_J2'],fit['eigenvalues_J2'])):
            spectra.append(dict(fit=label,eigenvalue=i+1,unadjusted_J2=n,after_nuisance_J2=s))
    table = pd.DataFrame(estimates)
    table.to_csv(tables/'parameter_comparison.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(tables/'fit_comparison.csv',index=False)
    pd.DataFrame(score_checks).to_csv(tables/'score_at_reference.csv',index=False)
    pd.DataFrame(spectra).to_csv(tables/'gram_spectrum.csv',index=False)
    pd.DataFrame(clock_diagnostics).to_csv(tables/'clock_diagnostics.csv',index=False)
    halves = table[table.fit.isin(['halfA','halfB'])].groupby('parameter').difference_K_J
    pd.DataFrame({'mean_error_vs_reference_K_J':halves.mean(), 'RMSE_vs_reference_K_J':halves.agg(lambda x: np.sqrt(np.mean(x**2))),
                  'disjoint_replicates':halves.size()}).loc[names].to_csv(tables/'disjoint_block_errors.csv')
    pd.DataFrame(np.cov(main_boot,rowvar=False),index=names,columns=names).to_csv(tables/'main_bootstrap_covariance.csv')
    fig, axes = plt.subplots(4,2,figsize=(10,11),layout='constrained')
    labels = list(fits)
    ordering = ['Stage 1','DML','Seed 2','Half A','Half B'] + [label for name,label in optional.items() if name in fits]
    for i,(name,ax) in enumerate(zip(names,axes.flat)):
        p=table[table.parameter.eq(name)].set_index('fit').loc[labels]
        val=np.r_[theta_ref[i],p.natural_K_J.to_numpy()]*1e6
        low=np.r_[ref_ci[i,0],p.natural_CI_low_K_J.to_numpy()]*1e6
        high=np.r_[ref_ci[i,1],p.natural_CI_high_K_J.to_numpy()]*1e6
        ax.scatter(range(len(val)),val,color=['#087f8c',*['#29366f']*len(labels)],zorder=3)
        ax.vlines(range(len(val)),low,high,color='0.5',lw=1.5)
        ax.axhline(0,color='0.85',lw=1)
        ax.set(xticks=range(len(val)),xticklabels=ordering,title=name)
        ax.tick_params(axis='x',labelsize=8,labelrotation=20)
    axes.flat[-1].set_axis_off()
    fig.supylabel(r'Coefficient and trajectory/date bootstrap interval ($10^{-6}$ K/J)')
    fig.savefig(plots/'stage1_vs_dml.png',dpi=170)
    plt.close(fig)
    (out/'comparison_provenance.json').write_text(json.dumps({'reference_sha256':sha256(ref_bytes).hexdigest(),
        'comparison_only':True,'difference_intervals':'Natural trajectory bootstrap with fixed fitted nuisances minus independent Gaussian approximation to frozen Stage 1 date bootstrap covariance',
        'coverage':'Not estimated with two disjoint replicates.'},indent=2)+'\n')
    print(pd.DataFrame(diagnostics).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='natural7')
    parser.add_argument('--reference',type=Path,default=ROOT/'runs/full7/results/reference.json')
    args=parser.parse_args()
    evaluate(ROOT/'runs'/args.run,args.reference)
