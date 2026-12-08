"""Doubling ladder t_k = 2^k t0 (Cohen and Oh's geometric schedule), its reference cost and the early-abort bound.

prod_{k<m} cos(2^k t0 E) = sin(2^m t0 E) / (2^m sin t0 E). With t0 = pi / (W + Delta) and theta = t0 Delta, one block
leaks at most 1/a, a = 2^m sin theta. Worst-case sizing: R ln a >= L = ln(1/l*), l* = sqrt(gamma eps / ((1-gamma)(1-eps))).
"""
import numpy as np


def l_star(gamma, eps):
    return np.sqrt(eps * gamma / ((1 - gamma) * (1 - eps)))


def schedule(Delta, W, ls, R_max=60, m_max=40):
    """Cheapest integer (m, R) whose worst-case leakage is <= ls. Returns (T_attempt, m, R, t0) in 1/J1."""
    t0 = np.pi / (W + Delta)
    s = np.sin(np.pi * Delta / (W + Delta))
    best = None
    for R in range(1, R_max + 1):
        m = max(1, int(np.ceil(np.log2(ls ** (-1.0 / R) / s))))
        if m > m_max:
            continue
        T = R * (2 ** m - 1) * t0
        if best is None or T < best[0]:
            best = (T, m, R)
    return best + (t0,)


def reference_cost(Delta, W, gamma, eps):
    """Eq. (Tsucc): T_succ = (e / 2 gamma Delta) (theta / sin theta) ln[(1-gamma)(1-eps) / (gamma eps)]."""
    th = np.pi * Delta / (W + Delta)
    return np.e * (th / np.sin(th)) * np.log(1 / l_star(gamma, eps)) / Delta / gamma


def ea_closed(Delta, W, gamma, eps):
    """Eq. (eaclosed): (e / Delta) (theta / sin theta) [L + 1.16 (1 - gamma) / gamma]; 1.16 = 1 / (1 - e^-2)."""
    th = np.pi * Delta / (W + Delta)
    return np.e / Delta * (th / np.sin(th)) * (np.log(1 / l_star(gamma, eps)) + (1 - gamma) / (gamma * (1 - np.exp(-2))))


def evaluate(w, lam, Delta, W, gamma, eps):
    """Exact RUS and early-abort (shortest first in each block) cost of the worst-case-sized ladder on one trial.
    lam = E - E0 in J1. Returns dict."""
    T, m, R, t0 = schedule(Delta, W, l_star(gamma, eps))
    reach = np.asarray(w, float).copy()
    tea = 0.0
    for _ in range(R):
        for k in range(m):
            tea += 2 ** k * t0 * reach.sum()
            reach = reach * np.cos(2 ** k * t0 * lam) ** 2
    p = float(reach.sum())
    a = 2 ** m * np.sin(np.pi * Delta / (W + Delta))
    Tb = (2 ** m - 1) * t0
    w = np.asarray(w, float)
    tau_b = np.minimum(Tb, 3 * t0 / np.maximum(np.abs(np.sin(t0 * lam[1:])), 1e-300))     # Eq. (ea), per excited level
    tau_exc = float(w[1:] @ tau_b) / (1 - gamma)
    return dict(m=m, R=R, queries_attempt=m * R, T_attempt=T, p=p, infid=1 - reach[0] / p, rus=T / p, ea=tea / p,
                ea_bound_spectral=Tb * R + (1 - gamma) / gamma * tau_exc / (1 - a ** -2),
                ea_bound_worst=Tb * (R + (1 - gamma) / (gamma * (1 - a ** -2))),
                reference=reference_cost(Delta, W, gamma, eps), ea_closed=ea_closed(Delta, W, gamma, eps))
