"""Old saved experiment configuration, with explicitly requested changes."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path("/home/andyzhoucm/code/UCLA_project/results_sde_y_20260922_112156_653907")


def configuration():
    old = json.loads((ROOT / "legacy_config.json").read_text())
    return {
        **old,
        "N": 2000,
        "theta_init": [1.2],
        "h": 0.01,
        "trajectories": 2,
        "replication": 0,
        "sigma_y": 0.1,
        "brownian_dz": True,
        "sigma_z": (2 * 0.4) ** 0.5,
        "sigma_d": (2 * 0.7) ** 0.5 * 0.7,
        "external_process": "dZ=-.4Z dt+sqrt(.8)dWz; dD=-.7(D-d_mean(Z))dt+sqrt(1.4)*.7 dWd; independent driving noises",
        "range_interpretation": "Mean reversion with finite variance, not a hard bound; no clipping.",
        "nuisance": "nn",
        "fold_mode": "one_independent_trajectory_per_fold",
        "alpha": 1.0,
        "max_step": None,
        "project_parameters": False,
        "validation": "Last20% of training trajectory, with a1.0-time-unit embargo before it; no evaluation trajectory used for selection.",
        "stationarity": "Z starts from N(0,I), its continuous-time stationary marginal; D starts near its target with SD.7. Full joint stationarity is not claimed; no burn-in.",
        "stop": "Nonfinite state/score/parameter or failed solve only. Finite out-of-box parameters continue.",
        "initialization": "theta_init copied from original saved config; no artificial near-truth initialization.",
        "ridge_scale": "Old normalized targets/score; ridge=.001 corresponds to .001*h^2 in integral score units.",
    }
