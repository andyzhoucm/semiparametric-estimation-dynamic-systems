"""Small deterministic numerical and split checks without FMU, Torch or GPU."""

import hvac
import numpy as np
from models import simulate, splits, mlp
from estimators import smooth, iterate
from run import horizon
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hvac_dt5/code"))
from src.stage2.cold_refit import fold_plan
from src.stage2.dml import weights


def test_sde():
    for name in ["scalar1", "scalar2", "mmA", "mmB", "mmC"]:
        data = simulate(name, 500, 0.01, 0.8, 43)
        t = data.spec[1]
        j = data.terms(t)[1]
        for k, b in enumerate(np.eye(len(t)) * 1e-5):
            diff = (data.terms(t + b)[0] - data.terms(t - b)[0]) / 2e-5
            np.testing.assert_allclose(diff, j[:, k], atol=1e-7)
        held = []
        for tr, va, te, pi in splits(data.fold):
            np.testing.assert_array_equal(
                np.sort(np.r_[tr, va, te, pi]), np.arange(len(data.v))
            )
            held.extend(te)
        assert sorted(held) == list(range(500))
    target = data.v[:, None].copy()
    first = mlp(data.z, target, tr, va, te, 123, 2)
    target[te] = 1e9
    np.testing.assert_array_equal(first, mlp(data.z, target, tr, va, te, 123, 2))
    _, _, hist, _ = iterate(data, t, 42, 1, 2)
    assert len(hist) == 3
    for r in hist:
        np.testing.assert_allclose(
            r["normalized"], r["score"] * np.sqrt(500) / 0.01**1.5
        )
    u = np.linspace(-2, 2, 500)
    np.testing.assert_allclose(smooth(u)(u), u, atol=1e-9)
    assert horizon(10000, 0.005, 0.1) > 0


def test_hvac():
    rng = np.random.default_rng(17)
    ids = np.repeat(np.arange(8), 100)
    t = ids * 86400 + np.tile(np.arange(100), 8) * 5
    frame = pd.DataFrame(
        dict(
            start_s=t, end_s=t + 5, trajectory=[f"d{k+1:03}" for k in ids], fold=ids % 2
        )
    )
    cfg = hvac.read(
        Path(__file__).resolve().parents[1] / "hvac_dt5/configs/seed20261130/dml.json"
    )
    fold, parts = fold_plan(frame, cfg)
    x = rng.normal(size=(len(t), 6))
    d = rng.normal(size=(len(t), 7)) * 1e4
    theta = rng.normal(size=7) * 1e-6
    out = dict(
        hvac.fits(
            x, d, d @ theta, parts, weights(fold), 101, epochs=1, steps=2, trees=2
        )
    )
    assert len(out) == 6 and np.isfinite(list(out.values())).all()
    for name in ("physics_ols", "spline_profile"):
        np.testing.assert_allclose(out[name], theta, atol=1e-12)


if __name__ == "__main__":
    test_sde()
    test_hvac()
    print("All numerical checks passed.")
