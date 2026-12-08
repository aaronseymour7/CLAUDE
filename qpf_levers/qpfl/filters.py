"""Cosine filters f(E) = prod_k cos(t_k E + phi_k) under exact evolution, and their costs.

Everything is diagonal in the eigenbasis: a trial is a weight vector w_n = |<E_n|psi>|^2 and x_n = (E_n - E0)/W.
Pulse times are in scaled units (multiply by 1/W for units of 1/J1).
"""
import numpy as np


def response(x, times, phases=None):
    t = np.asarray(times, float)
    ph = np.zeros_like(t) if phases is None else np.asarray(phases, float)
    return np.prod(np.cos(np.outer(x, t) + ph), axis=1)


def rus(w, f, R=1):
    """Success probability and post-selected infidelity of R blocks."""
    a2 = f ** (2 * R)
    p = float(w @ a2)
    return p, 1 - w[0] * a2[0] / p


def early_abort(w, x, pulses):
    """Measure after every pulse and stop at the first failure. pulses = [(t, phase), ...] in execution order.
    Returns (expected scaled time per attempt, expected calls per attempt, p)."""
    reach = np.asarray(w, float).copy()
    T = Q = 0.0
    for t, ph in pulses:
        s = reach.sum()
        T += t * s
        Q += s
        reach = reach * np.cos(t * x + ph) ** 2
    return T, Q, float(reach.sum())


def cheapest(w, x, designs, eps, R_max=8, metrics=("rus", "ea")):
    """Cheapest (design, R) meeting 1 - F <= eps, separately per metric. designs = {key: dict(times, phases, T)}.
    Returns {metric: dict(key, R, p, infid, time, queries)} with time and queries per success (scaled time)."""
    best = {}
    for k, d in designs.items():
        f = response(x, d["times"], d.get("phases"))
        for R in range(1, R_max + 1):
            p, inf = rus(w, f, R)
            if inf > eps:
                continue
            m = len(d["times"])
            cand = {"rus": (R * d["T"] / p, R * m / p)}
            if "ea" in metrics:
                blk = sorted(zip(d["times"], np.zeros(m) if d.get("phases") is None else d["phases"])) * R
                Tea, Qea, _ = early_abort(w, x, sorted(blk))
                cand["ea"] = (Tea / p, Qea / p)
            for met in metrics:
                if met not in best or cand[met][0] < best[met]["time"]:
                    best[met] = dict(key=k, R=R, p=p, infid=inf, time=cand[met][0], queries=cand[met][1])
            break
    return best
