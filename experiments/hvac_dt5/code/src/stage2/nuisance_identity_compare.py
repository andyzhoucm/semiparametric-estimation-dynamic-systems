"""Compare directly learned and reconstructed epsilon at the same selected theta."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from src.stage2.dml import ROOT, NAMES, weights
from src.stage2.plr2018 import partialling_out
from src.stage2.seed_repeats import SEEDS


def main():
    metrics,fold_metrics,parameters,trajectory_metrics=[],[],[],[]
    for seed in SEEDS:
        run=ROOT/'runs'/f'linear7_seed{seed}'
        fits=run/'results/fits'
        iterative=json.loads((fits/'fixedg_dense30/fit.json').read_text())
        theta=np.array(iterative['theta_K_J'])
        with np.load(fits/'fixedg_dense30/best_oof.npz') as direct:
            target=direct['target'][:,0]
            direct_prediction=direct['prediction'][:,0]
            design=direct['target'][:,1:]
            original_m=direct['prediction'][:,1:]
            fold=direct['fold']
            time=direct['start_s']
            trajectory=direct['trajectory']
            np.testing.assert_array_equal(direct['theta_before'],theta)
        with np.load(fits/'plr2018/oof.npz') as original:
            for key,value in [('D',design),('m',original_m),('fold',fold),('time_s',time),('trajectory',trajectory)]:
                np.testing.assert_array_equal(original[key],value)
            y=original['y']
            original_ell=original['ell']
        np.testing.assert_allclose(target,y-design@theta,rtol=0,atol=1e-12)
        with np.load(fits/'plr2018_budget/extended_oof.npz') as extended:
            np.testing.assert_array_equal(extended['D'],design)
            np.testing.assert_array_equal(extended['fold'],fold)
            np.testing.assert_array_equal(extended['old_m'],original_m)
            np.testing.assert_array_equal(extended['y'],y)
            extended_ell=extended['ell']
            selected_m=extended['selected_m']
        predictions={
            'direct_epsilon':direct_prediction,
            'original_ell_minus_m_theta':original_ell-original_m@theta,
            'extended_ell_minus_original_m_theta':extended_ell-original_m@theta,
            'extended_ell_minus_selected_m_theta':extended_ell-selected_m@theta,
        }
        w=weights(fold)
        factor=original_m-design
        gram=factor.T@(w[:,None]*factor)
        direct_mse=float(w@((target-direct_prediction)**2))
        reference_path=ROOT/'runs'/f'linear7_seed{seed}_reference10/results/reference_candidate.json'
        truth=np.array(json.loads(reference_path.read_text())['theta'])
        for method,prediction in predictions.items():
            residual=target-prediction
            mse=float(w@(residual**2))
            mean_score=factor.T@(w*residual)
            step=-np.linalg.solve(gram,mean_score)
            # Fix G to the original estimate for all comparisons, isolating epsilon.
            row=dict(seed=seed,method=method,held_RMSE_K=float(np.sqrt(mse)),held_MSE_K2=mse,
                     MSE_ratio_to_direct=mse/direct_mse,RMSE_ratio_to_direct=float(np.sqrt(mse/direct_mse)),
                     weighted_bias_K=float(w@residual),score_L2_KJ=float(np.linalg.norm(mean_score)),
                     epsilon_difference_RMS_K=float(np.sqrt(w@((prediction-direct_prediction)**2))),
                     implied_step_L2_K_J=float(np.linalg.norm(step)),
                     one_step_relative_parameter_error_pct=float(100*np.linalg.norm(theta+step-truth)/np.linalg.norm(truth)))
            metrics.append(row)
            for k in np.unique(fold):
                ix=fold==k
                fold_metrics.append(dict(seed=seed,fold=int(k),method=method,rows=int(ix.sum()),
                                         held_RMSE_K=float(np.sqrt(np.mean(residual[ix]**2))),bias_K=float(np.mean(residual[ix]))))
            for block in np.unique(trajectory):
                ix=trajectory==block
                trajectory_metrics.append(dict(seed=seed,trajectory=block,method=method,rows=int(ix.sum()),
                                               held_MSE_K2=float(np.mean(residual[ix]**2))))
            for name,value,update in zip(NAMES,theta,step):
                parameters.append(dict(seed=seed,method=method,parameter=name,selected_theta_K_J=value,
                                       implied_step_K_J=update))
        # Exact identities verify that reconstructed epsilon leads back to PLR.
        for ell,m in [(original_ell,original_m),(extended_ell,original_m)]:
            plr,_,_=partialling_out(y,design,ell,m,w)
            epsilon=ell-m@theta
            score=factor.T@(w*(target-epsilon))
            root=theta-np.linalg.solve(gram,score)
            np.testing.assert_allclose(root,plr,rtol=1e-9,atol=1e-15)
        out=fits/'nuisance_identity_comparison'
        out.mkdir(exist_ok=False)
        np.savez_compressed(out/'held_comparison.npz',theta=theta,target=target,fold=fold,time_s=time,
                            trajectory=trajectory,**predictions)
        record=dict(seed=seed,selected_round=iterative['best_scored_round'],theta_K_J=theta.tolist(),
                    theta_selection='Selected from held scores by the existing iterative run',
                    reference_sha256=sha256(reference_path.read_bytes()).hexdigest(),
                    qualification='Held label error includes conditional variance and is not a direct measure of true conditional-mean estimation error. The selected theta uses the same held scores, so this is a post-selection diagnostic. All step comparisons hold original G fixed; they are local diagnostics, not new full DML runs.')
        (out/'plan.json').write_text(json.dumps(record,indent=2)+'\n')
    suite=ROOT/'runs/linear_seven_days'
    pd.DataFrame(metrics).to_csv(suite/'nuisance_identity_metrics.csv',index=False)
    pd.DataFrame(fold_metrics).to_csv(suite/'nuisance_identity_folds.csv',index=False)
    pd.DataFrame(parameters).to_csv(suite/'nuisance_identity_steps.csv',index=False)
    pd.DataFrame(trajectory_metrics).to_csv(suite/'nuisance_identity_days.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)


if __name__=='__main__':main()
