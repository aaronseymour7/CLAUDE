"""QETU, Dong, Lin, Tong, PRX Quantum 3, 040305 (2022), arXiv:2204.05955, with the query time of
Kane, Gomes, Kreshchuk et al., arXiv:2310.13757, Eq. (17).

Mapping: Hs = (H - E0)/(Emax - E0) in [0, 1]; lambda = (pi - 2 eta) Hs + eta in [eta, pi - eta]; x = cos(lambda/2), so
the ground state sits at sigma_max = cos(eta/2). Gap Delta (in lambda), threshold mu mid-gap:
sigma_min = cos((pi - eta)/2), sigma_-+ = cos((mu +- Delta/2)/2). eta = 0.1, c = 0.999 (DLT Sec. IV).
tau_max (Kane Eq. 17): every angle multiplied by k = 2 pi / (pi - eta + mu + Delta/2) (x 0.999 margin): states above
pi wrap to x < 0 and, F being even, stay in the stop band.

Design, Eq. (11): even Chebyshev polynomial F of degree d minimising t with |F - c| <= t on [sigma_+, sigma_max],
|F| <= t on [sigma_min, sigma_-], |F| <= c on [0, 1] (linear program on a Chebyshev grid).
Phases, Eq. (12)-(13): symmetric W-convention QSP phases fitted on the d/2 + 1 positive Chebyshev nodes
(quasi-Newton from (pi/4, 0, ..., 0)); target (-1)^(d/2) F; converted to the Wz/X convention by Theorem 16.
Circuit (control-free, Fig. 1(c)): e^{i phi_0 X} prod_j [U_j e^{i phi_j X}], U_j = exp(-i s_j k tau Hs (x) Z_a) with
s_j alternating and tau = (pi - 2 eta)/2, the shift eta as the ancilla phases exp(-+ i s_j k eta / 2). d queries,
one measurement; post-selecting 0 applies F(x(H)).
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog, minimize

from chain import branch, cnot_pulse

ETA, CC = 0.1, 0.999
TAU = (np.pi - 2 * ETA) / 2


def k_tau_max(gap):
    c1 = np.pi - 2 * ETA
    mu, Dl = ETA + c1 * gap / 2, c1 * gap
    return 0.999 * 2 * np.pi / (np.pi - ETA + mu + Dl / 2)


def sigmas(gap, k):
    c1 = np.pi - 2 * ETA
    mu, Dl = ETA + c1 * gap / 2, c1 * gap
    return [np.cos(k * a / 2) for a in (np.pi - ETA, mu + Dl / 2, mu - Dl / 2, ETA)]


def _T(x, d):
    return np.stack([C.chebval(x, np.eye(2 * j + 1)[2 * j]) for j in range(d // 2 + 1)], axis=1)


def minmax(d, smin, sm, sp_, smax, M=2000):
    """Eq. (11) as a linear program in the even Chebyshev coefficients and t."""
    x = np.unique(np.r_[np.sort(np.cos(np.arange(M) * np.pi / (2 * (M - 1)))), smin, sm, sp_, smax])
    A = _T(x, d)
    n = A.shape[1]
    rows, b = [], []
    for Aj, xi in zip(A, x):
        if sp_ <= xi <= smax:
            rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [CC, -CC]
        if smin <= xi <= sm:
            rows += [np.r_[Aj, -1], np.r_[-Aj, -1]]; b += [0, 0]
        rows += [np.r_[Aj, 0], np.r_[-Aj, 0]]; b += [CC, CC]
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(rows), b_ub=np.array(b), bounds=[(None, None)] * (n + 1),
                method="highs")
    assert r.status == 0, r.message
    return r.x[:n], r.x[n]


def F(coef, x):
    full = np.zeros(2 * len(coef) - 1)
    full[::2] = coef
    return C.chebval(x, full)


def _qsp(phis, x):
    """<0| e^{i phi_0 Z} W(x) e^{i phi_1 Z} ... W(x) e^{i phi_d Z} |0> and its gradient, W(x) = [[x, i s], [i s, x]]."""
    d, K, s = len(phis) - 1, len(x), np.sqrt(1 - x ** 2)
    W = np.empty((K, 2, 2), complex); W[:, 0, 0] = W[:, 1, 1] = x; W[:, 0, 1] = W[:, 1, 0] = 1j * s
    ez = lambda p: np.array([np.exp(1j * p), np.exp(-1j * p)])
    L, R = np.empty((d + 1, K, 2), complex), np.empty((d + 1, K, 2), complex)
    v = np.zeros((K, 2), complex); v[:, 0] = 1
    for j in range(d + 1):
        L[j] = v
        v = v * ez(phis[j])
        if j < d:
            v = np.einsum("ka,kab->kb", v, W)
    val = v[:, 0]
    w = np.zeros((K, 2), complex); w[:, 0] = 1
    for j in range(d, -1, -1):
        R[j] = w
        w = w * ez(phis[j])
        if j > 0:
            w = np.einsum("kab,kb->ka", W, w)
    z = np.array([1, -1])
    return val, np.stack([np.sum(L[j] * (1j * z * ez(phis[j])) * R[j], axis=1) for j in range(d + 1)])


def phases(target, d, h0=None):
    """Eq. (12)-(13): symmetric phases with Re <0|U_W|0> = target on [-1, 1]; returned in the Wz/X convention
    (and the half-vector in the W convention, for warm starts)."""
    dt = d // 2 + 1
    xk = np.cos((2 * np.arange(1, dt + 1) - 1) * np.pi / (4 * dt))
    y = target(xk)
    full = lambda h: np.r_[h, h[-2::-1]]

    def fg(h):
        val, gr = _qsp(full(h), xk)
        r = val.real - y
        g = 2 / dt * (gr.real * r).sum(axis=1)
        gh = g[:dt].copy(); gh[:dt - 1] += g[dt:][::-1]
        return np.mean(r ** 2), gh
    if h0 is None:
        h0 = np.zeros(dt); h0[0] = np.pi / 4
    h = minimize(fg, h0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=20000, ftol=1e-30, gtol=1e-15, maxcor=50)).x
    res = lambda h: _qsp(full(h), xk)[0].real - y
    r = res(h)
    for _ in range(200):                     # damped Newton polish on the d/2 + 1 equations (exact Jacobian)
        if np.max(abs(r)) < 1e-14:
            break
        Jf = _qsp(full(h), xk)[1].real.T     # (nodes, d + 1)
        Jh = Jf[:, :dt].copy(); Jh[:, :dt - 1] += Jf[:, dt:][:, ::-1]
        step = np.linalg.lstsq(Jh, -r, rcond=None)[0]
        lam = 1.0
        while lam > 1e-4:                    # backtracking: accept only if the residual norm drops
            rn = res(h + lam * step)
            if np.linalg.norm(rn) < np.linalg.norm(r):
                h, r = h + lam * step, rn
                break
            lam /= 2
        else:
            break
    ph = full(h) + np.pi / 2                                 # Theorem 16: phi_j + (2 - delta_j0) pi/4
    ph[0] -= np.pi / 4; ph[-1] -= np.pi / 4
    return ph, h


_CACHE, _HALF = {}, {}


def build(gap, d, k):
    key = (round(gap, 12), d, round(k, 12))
    if key not in _CACHE:
        coef, t = minmax(d, *sigmas(gap, k))
        target = lambda x: (-1) ** (d // 2) * F(coef, x)
        xs = np.linspace(0, 1, 2001)
        best = None
        # start (pi/4, 0, ..., 0) as in DLT; if the fit stalls, warm-start from the degree d - 2 solution
        # (one more zero in the middle; the sign flip of (-1)^(d/2) is absorbed by phi_0 -> phi_0 + pi/2)
        prev = _HALF.get((key[0], d - 2, key[2]))
        starts = [None] + ([np.r_[prev[0] + (np.pi / 2 if (d // 2) % 2 != ((d - 2) // 2) % 2 else 0), prev[1:], 0.0]]
                           if prev is not None else [])
        for h0 in starts:
            ph, h = phases(target, d, h0)
            W = np.r_[h, h[-2::-1]]
            resid = float(np.max(abs(_qsp(W, xs)[0].real - target(xs))))
            if best is None or resid < best[2]:
                best = (ph, t, resid, h)
            if resid < 1e-10:
                break
        # A residual only perturbs the applied filter; compare.py selects on the simulated fidelity, so a poor fit can
        # only make QETU look worse. Fits are typically 1e-13; with tau_max at d >~ 60 the optimiser can stall near
        # 1e-3 (|F| comes within 1e-3 of 1). The residual is reported in results.csv (column qsp_resid).
        assert best[2] < 1e-2, f"QSP phase fit residual {best[2]:.1e} at d={d}"
        _HALF[key] = best[3]
        _CACHE[key] = best[:3]
    return _CACHE[key]


def run(Hs, V, vph, n, k):
    """Post-selected (ancilla 0) output on the columns of V; n Trotter steps per query."""
    a0, a1 = V.astype(complex), np.zeros(V.shape, complex)
    xr = lambda p, a, b: (np.cos(p) * a + 1j * np.sin(p) * b, 1j * np.sin(p) * a + np.cos(p) * b)
    a0, a1 = xr(vph[0], a0, a1)
    for j, p in enumerate(vph[1:]):
        s = 1 if j % 2 == 0 else -1
        a0 = np.exp(-1j * s * k * ETA / 2) * branch(Hs, a0, k * TAU, n, s)
        a1 = np.exp(1j * s * k * ETA / 2) * branch(Hs, a1, k * TAU, n, -s)
        a0, a1 = xr(p, a0, a1)
    return a0


def cost(Hs, d, n, k, W, cx0):
    return dict(cx_attempt=cx0 + d * cnot_pulse(Hs, n), time=d * k * TAU / W)
