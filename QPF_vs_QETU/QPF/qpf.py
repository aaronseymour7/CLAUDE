"""Quantum projection filter, Stetcu, Baroni, Carlson, PRC 108, L031306 (2023), arXiv:2211.10545, as published.

Step (Eq. 1-2): ancilla |0>, exp(-i (t O + delta) (x) Y_a), measure; reading 0 keeps cos(t O + delta)|psi>.
Here Y_a = S H Z_a H S^dag, so the step is the ancilla-controlled pulse exp(-i (t O + delta) (x) Z_a) between
single-qubit Cliffords: post-selected output (e^{-i delta} U(t) + e^{i delta} U(-t)) / 2, U(t) = exp(-i t O).

Stage 1, J^2 projection: zero phases, halving times t1 = pi/4, t1/2, ... until every J != 0 up to N/2 is zeroed
(cos(J(J+1) pi/4) = 0 for J = 1, 2, 5, 6, ...).
Stage 2, energy projection on Hs = (H - E0)/(Emax - E0): times (and phases) from the authors' design notebook
(A. Baroni, optimize_times_phases.ipynb): pseudo-spectrum {0} u linspace(gap, 1, 999), cost
|1 - prod cos(delta_i) / sqrt(sum_n prod_i cos^2(t_i E_n + delta_i))|, sum t_i = T = pi/gap, 0 <= t_i <= T/3,
v3: phases with prod cos^2(delta_i) >= 0.9; v4: no phases. SLSQP from halving times. m chosen by design cost.
Steps applied shortest first. The energy block may be repeated ("iterated until converged").
The gap is the singlet gap: after stage 1 only S = 0 states remain.
"""
import numpy as np
from scipy.optimize import minimize

from chain import branch, cnot_pulse


def j2_ladder(N):
    vals = np.array([J * (J + 1) for J in range(1, N // 2 + 1)], float)
    for n in range(1, 30):
        ts = [np.pi / 4 / 2 ** k for k in range(n)]
        if np.all(np.abs(np.prod([np.cos(t * vals) for t in ts], axis=0)) < 1e-12):
            return ts
    raise ValueError


def design(gap, m, method):
    T = np.pi / gap
    E = np.r_[0.0, np.linspace(gap, 1, 999)]
    split = lambda x: (x[:m], x[m:] if method == "v3" else np.zeros(m))
    cost = lambda x: abs(1 - np.prod(np.cos(split(x)[1])) /
                         np.sqrt(np.sum(np.prod(np.cos(E[:, None] * split(x)[0] + split(x)[1]) ** 2, axis=1))))
    cons = [{"type": "eq", "fun": lambda x: abs(np.sum(x[:m]) - T)}]
    if method == "v3":
        cons.append({"type": "ineq", "fun": lambda x: np.prod(np.cos(x[m:]) ** 2) - 0.9})
    h = 1.0 / 2.0 ** np.arange(m)
    r = minimize(cost, np.r_[T * h / h.sum(), np.zeros(m)], method="SLSQP", constraints=cons,
                 bounds=[(0, T / 3)] * m + [(-np.pi / 2, np.pi / 2)] * m, options=dict(maxiter=5000, ftol=1e-12),
                 tol=1e-13)
    t, d = split(r.x)
    d = np.asarray(d)
    keep = t > 1e-6 * T                                      # SLSQP leaves zero-length pulses: drop them
    t, d = t[keep], d[keep]
    o = np.argsort(t)
    return dict(times=t[o], phases=d[o], m=int(keep.sum()), cost=float(r.fun), f0=float(np.prod(np.cos(d))))


def best_design(gap, method, ms=range(4, 13)):
    out = None
    for m in ms:
        q = design(gap, m, method)
        if method == "v3" and q["f0"] ** 2 < 0.85:          # SLSQP exit with infeasible phases
            continue
        if out is None or q["cost"] < out["cost"] * (1 - 1e-6):
            out = q
    return out


def pulses(times, n_longest):
    """Designed times kept exactly; Trotter step at most dt = t_max / n_longest: n_i = ceil(t_i / dt)."""
    dt = max(times) / n_longest
    ns = [max(1, int(np.ceil(t / dt - 1e-9))) for t in times]
    return list(times), ns


def stage(op, times, phases, n_longest, is_H):
    """Pulse list [(op, t, delta, n, is_H)] of one stage."""
    ts, ns = pulses(times, n_longest)
    return [(op, t, d, n, is_H) for t, d, n in zip(ts, phases, ns)]


def apply(seq, V):
    """Post-selected state after the pulses, and the cumulative success probability after each pulse (per column)."""
    P = []
    for op, t, d, n, _ in seq:
        V = 0.5 * (np.exp(-1j * d) * branch(op, V, t, n, 1) + np.exp(1j * d) * branch(op, V, t, n, -1))
        P.append(np.sum(abs(V) ** 2, axis=0))
    return V, P


def costs(seq, P, W, cx0):
    """Per column: full attempt (CNOT, H-time) and expected per attempt with early abort (stop at first failure)."""
    cx = np.array([cnot_pulse(op, n) for op, t, d, n, _ in seq], float)
    th = np.array([t / W if isH else 0.0 for op, t, d, n, isH in seq])
    reach = np.vstack([np.ones(P.shape[1]), P[:-1]])         # probability of reaching pulse i
    one = np.ones(P.shape[1])
    return dict(cx_attempt=(cx0 + cx.sum()) * one, cx_abort=cx0 + cx @ reach, time=th.sum() * one,
                time_abort=th @ reach)
