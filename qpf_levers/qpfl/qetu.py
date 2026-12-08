"""QETU (Dong, Lin and Tong 2022) under exact evolution: the post-selected amplitude on an eigenstate with scaled energy
lam is the designed even polynomial F(x), x = cos(k ((pi - 2 eta) lam + eta) / 2).

F: Eq. (11) linear program, min-max error t with |F - c| <= t on the pass band, |F| <= t on the stop band, |F| <= c on
[0, 1]; eta = 0.1, c = 0.999, threshold mid-gap. k = 1 (original) or k = tau_max_factor(g) (Kane, Gomes and Kreshchuk,
Phys. Rev. A 110, 012455 (2024), Eq. 17). One query evolves for scaled time k (pi - 2 eta) / 2; d queries per attempt.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog

ETA, CMAX = 0.1, 0.999
TAU = (np.pi - 2 * ETA) / 2


def tau_max_factor(g, eta=ETA, margin=0.999):
    c1 = np.pi - 2 * eta
    mu, Dl = eta + c1 * g / 2, c1 * g
    return margin * 2 * np.pi / (np.pi - eta + mu + Dl / 2)


def sigmas(g, k=1.0, eta=ETA):
    c1 = np.pi - 2 * eta
    mu, Dl = eta + c1 * g / 2, c1 * g
    return (np.cos(k * (np.pi - eta) / 2), np.cos(k * (mu + Dl / 2) / 2), np.cos(k * (mu - Dl / 2) / 2),
            np.cos(k * eta / 2))


def _even_cheb_matrix(x, d):
    return np.stack([C.chebval(x, np.eye(2 * k + 1)[2 * k]) for k in range(d // 2 + 1)], axis=1)


def even_cheb_eval(coef, x):
    full = np.zeros(2 * len(coef) - 1)
    full[::2] = coef
    return C.chebval(x, full)


def lp_polynomial(d, sig_min, sig_m, sig_p, sig_max, c=CMAX, M=2000):
    x = np.sort(np.cos(np.arange(M) * np.pi / (2 * (M - 1))))
    x = np.unique(np.r_[x, sig_min, sig_m, sig_p, sig_max])
    A = _even_cheb_matrix(x, d)
    up, lo = (x >= sig_p) & (x <= sig_max), (x >= sig_min) & (x <= sig_m)
    n = A.shape[1]
    rows, b = [], []
    for Aj in A[up]:
        rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [c, -c]
    for Aj in A[lo]:
        rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [0, 0]
    for Aj in A:
        rows += [np.r_[Aj, 0], np.r_[-Aj, 0]]; b += [c, c]
    res = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(rows), b_ub=np.array(b), bounds=[(None, None)] * (n + 1),
                  method="highs-ds", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x[:n], res.x[n]


_CACHE = {}


def polynomial(g, d, k=1.0):
    key = (round(float(g), 12), d, round(float(k), 12))
    if key not in _CACHE:
        sig = sigmas(g, k)
        for M in (2000, 1000, 600, 3000):
            try:
                _CACHE[key] = lp_polynomial(d, *sig, M=M)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"LP failed at d = {d}")
    return _CACHE[key]


def minimal_degree(w, lam, g, eps, k=1.0, d_max=2000):
    """Smallest even d with 1 - F <= eps on trial weights w (lam = scaled energies). Returns (d, p, infid, t) or None."""
    x = np.cos(k * ((np.pi - 2 * ETA) * lam + ETA) / 2)

    def infid(d):
        coef, t = polynomial(g, d, k)
        a2 = even_cheb_eval(coef, x) ** 2
        p = w @ a2
        return 1 - w[0] * a2[0] / p, p, t
    hi = 4
    while infid(hi)[0] > eps and hi < d_max:
        hi *= 2
    if infid(hi)[0] > eps:
        return None
    lo = hi // 2 if hi > 4 else 0
    while hi - lo > 2:
        mid = (lo + hi) // 4 * 2
        if mid <= lo:
            break
        if infid(mid)[0] <= eps:
            hi = mid
        else:
            lo = mid
    inf, p, t = infid(hi)
    return hi, p, inf, t
