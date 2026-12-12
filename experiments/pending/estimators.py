"""CPU estimators for the pending experiments. No archived fit is modified."""

import numpy as np
from scipy.optimize import least_squares, minimize_scalar, brentq

from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import StandardScaler
from models import mlp, spline, splits


def basis(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > 1e-10 * s[0]]


def smooth(x):
    # Uniform kernel local linear fit via neighborhood sums, O(n) per RHS.
    x = (x - x.mean()) / max(x.std(), 1e-12)
    bw = 1.06 * len(x) ** (-0.2)
    order = np.argsort(x)
    lo = np.searchsorted(x[order], x - bw)
    hi = np.searchsorted(x[order], x + bw, side="right")

    def total(v):
        prefix = np.cumsum(np.concatenate([np.zeros_like(v[:1]), v[order]]), axis=0)
        return prefix[hi] - prefix[lo]

    count = hi - lo
    mean = total(x) / count
    ss = total(x * x) - count * mean**2
    factor = np.divide(x - mean, ss, out=np.zeros_like(x), where=ss > 1e-9)

    def apply(y):
        v = y.reshape(len(x), -1)
        a = total(v)
        return (
            a / count[:, None]
            + factor[:, None] * (total(x[:, None] * v) - mean[:, None] * a)
        ).reshape(y.shape)

    return apply


def additive(z):
    if z.shape[1] == 1:
        smoother = smooth(z[:, 0])
        return lambda y: y - smoother(y)
    # Centered spline backfitting with fixed shrinkage to stabilize concurvity.
    operators = []
    for col in z.T:
        b = spline(col[:, None])
        operators.append(basis(b - b.mean(axis=0)))

    def residual(y):
        r = y - y.mean(axis=0)
        fitted = [np.zeros_like(r) for op in operators]
        for _ in range(300):
            before = r.copy()
            for j, op in enumerate(operators):
                r += fitted[j]
                u = 0.95 * (op @ (op.T @ r))
                fitted[j] = u - u.mean(axis=0)
                r -= fitted[j]
            if np.linalg.norm(before - r) < 1e-7 * (1 + np.linalg.norm(r)):
                return r
        raise ArithmeticError("backfitting did not converge")

    return residual


def profile(data, method, ix=None):
    truth, start, low, high = data.spec
    if ix is None:
        ix = np.arange(len(data.v))
    z = data.z[ix]
    y = data.v[ix]

    def project(q):
        return lambda a: a - q @ (q.T @ a)

    if method == "oracle":
        y = y - data.g[ix]
        op = lambda a: a
    elif method == "physics":
        op = lambda a: a
    elif method == "pilot":
        op = project(basis(np.column_stack((np.ones(len(z)), spline(z)))))
    elif method == "smd":
        # Unweighted series minimum distance in orthonormal instrument coordinates.
        zz = StandardScaler().fit_transform(z)
        x = StandardScaler().fit_transform(np.column_stack((data.y[ix], data.d[ix], z)))
        b = np.column_stack(
            (
                np.ones(len(z)),
                spline(z),
                RBFSampler(n_components=24, random_state=3).fit_transform(zz),
            )
        )
        p = basis(
            np.column_stack(
                (
                    b,
                    x,
                    RBFSampler(
                        gamma=1 / x.shape[1], n_components=64, random_state=4
                    ).fit_transform(x),
                )
            )
        )
        res = project(basis(p.T @ b))
        op = lambda a: res(p.T @ a)
    elif method in ("local_linear", "backfit"):
        op = additive(z)
    elif method == "joint_nn":
        # Joint drift MSE with a trainable single hidden layer. Analytic Jacobian.
        x = np.column_stack((np.ones(len(z)), StandardScaler().fit_transform(z)))
        rng = np.random.default_rng(301)
        p = len(start)
        width = 16

        def parts(w):
            f, j = data.terms(w[:p])
            u = np.tanh(x @ w[p:-width].reshape(-1, width))
            return f[ix], j[ix], u

        def jac(w):
            _, j, u = parts(w)
            block = x[:, :, None] * ((1 - u * u) * w[-width:])[:, None, :]
            return np.column_stack((j, block.reshape(len(y), -1), u))

        w = np.r_[start, rng.normal(0, 0.2, width * (x.shape[1] + 1))]
        fit = least_squares(
            lambda w: parts(w)[0] + parts(w)[2] @ w[-width:] - y,
            w,
            jac=jac,
            bounds=(
                np.r_[low, np.full(len(w) - p, -5)],
                np.r_[high, np.full(len(w) - p, 5)],
            ),
            max_nfev=100,
        )
        return fit.x[:p], fit.success
    else:
        raise KeyError(method)

    def fun(t):
        return op(y - data.terms(t)[0][ix])

    fit = least_squares(
        fun,
        start,
        jac=lambda t: -op(data.terms(t)[1][ix]),
        bounds=(low, high),
        max_nfev=100,
    )
    return fit.x, fit.success


def nuisance(data, t, seed, epochs, localized=False):
    out = np.empty((len(data.v), 1 + len(t)))
    pilots = []
    for k, (tr, va, te, pi) in enumerate(splits(data.fold)):
        a = profile(data, "pilot", pi)[0] if localized else t
        pilots.append(a)
        f, j = data.terms(a)
        out[te, 0] = mlp(
            data.z, (data.v - f)[:, None], tr, va, te, seed + k, epochs
        ).ravel()
        out[te, 1:] = mlp(data.z, j, tr, va, te, seed + 10 + k, epochs)
    return out, np.mean(pilots, axis=0)


def residual(data, t, nu):
    f, j = data.terms(t)
    return data.v - f - nu[:, 0], j - nu[:, 1:]


def frozen(data, nu, start):
    _, _, lo, hi = data.spec

    def fun(t):
        r, j = residual(data, t, nu)
        return j.T @ r / len(r)

    if len(start) == 1:
        grid = np.linspace(lo[0], hi[0], 201)

        def score(x):
            return fun(np.array([x]))[0]

        vals = np.array([score(x) for x in grid])
        roots = [
            brentq(score, a, b)
            for a, b in zip(grid[:-1], grid[1:])
            if score(a) * score(b) <= 0
        ]
        if roots:
            return np.array([min(roots, key=lambda x: abs(x - start[0]))]), True
        v = vals**2
        candidates = [grid[0], grid[-1]]
        for i in np.flatnonzero((v[1:-1] <= v[:-2]) & (v[1:-1] <= v[2:])) + 1:
            candidates.append(
                minimize_scalar(
                    lambda x: score(x) ** 2,
                    bounds=grid[[i - 1, i + 1]],
                    method="bounded",
                ).x
            )
        return np.array([min(candidates, key=lambda x: abs(score(x)))]), True
    fit = least_squares(fun, start, bounds=(lo, hi), gtol=1e-12, max_nfev=250)
    return fit.x, fit.success


def iterate(data, start, seed, epochs, steps, compare=False, project=True):
    truth, _, lo, hi = data.spec
    t = start.copy()
    n = len(data.v)
    h = data.h
    trace = []
    extra = {}
    clipped = False
    for k in range(steps + 1):
        nu, _ = nuisance(data, t, seed, epochs)
        if compare and k == 0:
            extra["frozen"] = frozen(data, nu, t)
        r, j = residual(data, t, nu)
        scores = -j * r[:, None]
        s = scores.mean(axis=0)
        m = j.T @ j / n
        norm = np.linalg.norm(s)
        trace.append(
            dict(
                iteration=k,
                error=np.linalg.norm(t - truth),
                score=h * h * norm,
                normalized=norm * np.sqrt(n * h),
                lambda_min=np.linalg.eigvalsh(m)[0],
                clipped=clipped,
            )
        )
        if compare and k in [1, 2, 5]:
            extra[f"step{k}"] = (t.copy(), True)
        if k == steps:
            break
        proposal = t - np.linalg.solve(m + np.eye(len(t)) / n, s)
        t = np.clip(proposal, lo, hi) if project else proposal
        clipped |= bool(np.any(t != proposal))
        if not np.isfinite(t).all():
            raise ArithmeticError("nonfinite update")
    # Leading M approximation to J. Increment sandwich, exploratory until validated.
    inv = np.linalg.inv(m)
    se = np.sqrt(np.sum((scores @ inv.T) ** 2, axis=0)) / n
    return t, se, trace, extra


def separable(data, seed, epochs):
    """Exploit f=a_theta(Z) X; cross-fit V and X once, then profile theta."""
    x = 0.6 * data.y + 0.15 * data.y**3 - data.d
    rt = 0.008314 * (300 + 20 * np.tanh(data.z[:, 0]))
    residuals = np.empty((len(x), 2))
    for k, (tr, va, te, _) in enumerate(splits(data.fold)):
        for j, col in enumerate([data.v, x]):
            residuals[te, j] = (
                col[te]
                - mlp(
                    data.z, col[:, None], tr, va, te, seed + 10 * j + k, epochs
                ).ravel()
            )
    _, start, lo, hi = data.spec
    fit = least_squares(
        lambda t: residuals[:, 0] + 4 * np.exp(-t[0] / rt) * residuals[:, 1],
        start,
        bounds=(lo, hi),
    )
    return fit.x, fit.success
