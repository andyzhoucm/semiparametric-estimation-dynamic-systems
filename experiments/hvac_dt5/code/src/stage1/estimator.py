"""Joint six-dimensional OLS and uncertainty at the paired trajectory level."""
import numpy as np
from scipy.stats import t


def fit(design, response, clusters, confidence):
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    rank = int(np.linalg.matrix_rank(design))
    if rank < design.shape[1]:
        raise ValueError(f"Rank {rank}: cannot jointly identify all six coefficients")
    theta = vt.T @ ((u.T @ response) / s)
    residual = response - design @ theta
    groups = np.unique(clusters)
    gram_inverse = (vt.T / s**2) @ vt
    scores = np.stack([design[clusters == g].T @ residual[clusters == g] for g in groups])
    n, p = design.shape
    correction = (len(groups) / (len(groups) - 1)) * (n - 1) / (n - p)
    covariance = correction * gram_inverse @ (scores.T @ scores) @ gram_inverse
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    half = t.ppf((1 + confidence) / 2, len(groups) - 1) * se
    scaled_s = np.linalg.svd(design / np.linalg.norm(design, axis=0), compute_uv=False)
    return {"theta": theta, "covariance": covariance, "se": se, "low": theta - half, "high": theta + half,
            "rank": rank, "gram_eigenvalues": s[::-1]**2, "gram_condition": (s[0] / s[-1])**2,
            "scaled_gram_condition": (scaled_s[0] / scaled_s[-1])**2, "clusters": len(groups), "rows": n}
