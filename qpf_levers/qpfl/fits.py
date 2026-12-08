"""Unweighted log-log least squares with cluster-bootstrap intervals (clusters = (N, gap) points)."""
import numpy as np


def fit(d, y, x_gap="Delta"):
    """ln y = c0 + a ln(1/x_gap) + b ln(1/gamma) + e ln(1/eps). Returns (coefficients, R^2)."""
    X = np.c_[np.ones(len(d)), np.log(1 / d[x_gap]), np.log(1 / d.gamma), np.log(1 / d.eps)]
    Y = np.log(d[y].values)
    co, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r = Y - X @ co
    return co, 1 - r.var() / Y.var()


def bootstrap(d, y, x_gap="Delta", B=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = list(d.groupby(["N", "gap_target"]).indices.values())
    out = []
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append(fit(d.iloc[idx], y, x_gap)[0])
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


def row(d, y, x_gap="Delta", B=1000):
    co, R2 = fit(d, y, x_gap)
    lo, hi = bootstrap(d, y, x_gap, B)
    names = ("gap", "gamma", "eps")
    out = dict(n=len(d), R2=R2)
    for i, nm in enumerate(names, 1):
        out[nm], out[nm + "_lo"], out[nm + "_hi"] = co[i], lo[i], hi[i]
    return out
