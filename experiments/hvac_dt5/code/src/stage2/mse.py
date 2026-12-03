"""Fit the seven thermal coefficients by direct squared-error minimization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.stage2.cold_refit import fold_plan
from src.stage2.dml import D, NAMES, ROOT, load_natural, weights


def fit_mse(run, dml_dir, out, reference):
    plan = json.loads((dml_dir / 'plan.json').read_text())
    config_bytes = (run / 'config.yaml').read_bytes()
    config = json.loads(config_bytes)
    if sha256(config_bytes).hexdigest() != plan['source_dataset_config_sha256']:
        raise ValueError('Dataset configuration differs from the DML comparison')
    data = load_natural(run, config, subset=None)
    fold, splits = fold_plan(data, plan['refit_config'])
    if [meta for meta, *_ in splits] != plan['splits']:
        raise ValueError('Trajectory splits differ from the DML comparison')
    y = data.delta_Y_K.to_numpy()
    design = data[D].to_numpy()
    with np.load(dml_dir / 'best_oof.npz') as saved:
        for key, value in [('fold', fold), ('start_s', data.start_s.to_numpy()),
                           ('trajectory', data.trajectory.to_numpy(dtype='U'))]:
            np.testing.assert_array_equal(saved[key], value)
        np.testing.assert_array_equal(saved['target'][:, 1:], design)
        np.testing.assert_allclose(saved['target'][:, 0], y - design @ saved['theta_before'],
                                   rtol=0, atol=1e-12)

    # Scale the coefficients to units of 1e-6 K/J for the numerical solve.
    # The linear model's global MSE minimum is available by least squares.
    weight = weights(fold)
    scaled_design = design * 1e-6
    root_weight = np.sqrt(weight)
    coefficients, _, rank, singular = np.linalg.lstsq(
        scaled_design * root_weight[:, None], y * root_weight, rcond=None)
    if rank != len(NAMES):
        raise ValueError(f'MSE design has rank {rank}, expected {len(NAMES)}')
    theta = coefficients * 1e-6
    residual = y - design @ theta
    gradient = scaled_design.T @ (weight * residual)
    np.testing.assert_allclose(gradient, 0, rtol=0, atol=1e-12)

    # Read the reference only after fitting. It never enters the MSE objective.
    ref_bytes = reference.read_bytes()
    ref = json.loads(ref_bytes)
    if (ref['status'] != 'frozen' or ref['parameter_order'] != NAMES
            or any(ref[k] != config[k] for k in ('windows_min', 'cp_J_kgK'))
            or ref['response_interval_s'] != config['fit_interval_s']
            or ref['primary_step_s'] != config['step_s']):
        raise ValueError('Reference feature specification differs from the dataset')
    truth = np.asarray(ref['theta'])
    dml_bytes = (dml_dir / 'fit.json').read_bytes()
    dml_fit = json.loads(dml_bytes)
    dml_theta = np.asarray(dml_fit['theta_K_J'])
    comparison = pd.DataFrame({'parameter': NAMES, 'stage1_K_J': truth,
                               'mse_K_J': theta, 'dml_K_J': dml_theta,
                               'mse_difference_K_J': theta - truth,
                               'dml_difference_K_J': dml_theta - truth,
                               'mse_relative_error_pct': 100 * np.abs((theta - truth) / truth),
                               'dml_relative_error_pct': 100 * np.abs((dml_theta - truth) / truth)})
    metrics = {}
    for name, value in [('mse', theta), ('dml', dml_theta), ('stage1', truth)]:
        difference = value - truth
        metrics[name] = {
            'L2_vs_stage1_K_J': float(np.linalg.norm(difference)),
            'relative_L2_vs_stage1_pct': float(100 * np.linalg.norm(difference) / np.linalg.norm(truth)),
            'direct_increment_RMSE_K': float(np.sqrt(weight @ (y - design @ value)**2)),
        }
    result = {
        'state': 'fit_complete', 'algorithm': 'Exact weighted least squares using numpy.linalg.lstsq',
        'objective': 'sum_i w_i (delta_Y_i - D_i @ theta)^2',
        'weighting': 'Equal outer-fold weight, uniform rows within each fold, matching DML',
        'parameter_order': NAMES, 'theta_K_J': theta.tolist(), 'rows': len(y),
        'intercept': False, 'gram_rank': int(rank),
        'gram_condition': float((singular[0] / singular[-1])**2),
        'scaled_objective_gradient_max_abs': float(np.abs(2 * gradient).max()),
        'metrics': metrics, 'dml_comparison': str(dml_dir),
        'dataset_config_sha256': sha256(config_bytes).hexdigest(),
        'dml_fit_sha256': sha256(dml_bytes).hexdigest(),
        'reference_sha256': sha256(ref_bytes).hexdigest(),
        'qualification': 'Direct seven-parameter fit with zero background. RMSE uses the fitting rows. '
                         'DML RMSE here also uses D @ theta alone. Parameter errors are relative to the frozen Stage 1 reference.',
    }
    out.mkdir(parents=True, exist_ok=False)
    comparison.to_csv(out / 'comparison.csv', index=False)
    (out / 'fit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(comparison.to_string(index=False))
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='natural7')
    parser.add_argument('--label', default='mse_direct')
    parser.add_argument('--dml-label', default='fixedg_dense30')
    parser.add_argument('--reference', type=Path, default=ROOT / 'runs/full7/results/reference.json')
    args = parser.parse_args()
    for value in (args.run, args.label, args.dml_label):
        if not value or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in value):
            parser.error('Use a valid run and fit identifier')
    run = ROOT / 'runs' / args.run
    fits = run / 'results/fits'
    fit_mse(run, fits / args.dml_label, fits / args.label, args.reference)


if __name__ == '__main__':
    main()
