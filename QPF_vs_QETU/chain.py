"""Shared model for the comparison: dimerised J1-J2 chain in the S^z = 0 sector, ED, Trotter simulator, gate model.

H = J1 sum_i (1 + (-1)^i delta) S_i.S_{i+1} + J2 sum_i S_i.S_{i+2}, open. With S_i.S_j = (2 SWAP_ij - 1)/4 every
operator here is O = const + sum_k w_k SWAP_k, so a controlled evolution exp(-i t O (x) Z_a) is a product of
exp(-i s w dt SWAP) = cos(w dt) - i s sin(w dt) SWAP on the ancilla branch with Z_a = s.

Gate model (shared by QPF and QETU): one ancilla-controlled pulse exp(-i t O (x) Z_a), second-order Trotter with n
steps on B SWAP terms, merged half-steps = n(2B - 2) + 1 controlled-SWAP blocks of 6 CNOT each.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import eigsh

J1, J2 = 1.0, 0.2411


class SwapSum:
    def __init__(self, pairs, weights, const, idx):
        self.pairs, self.w, self.const = list(pairs), np.asarray(weights, float), float(const)
        self.perms = []
        for i, j in self.pairs:
            flip = ((idx >> i) & 1) != ((idx >> j) & 1)
            self.perms.append(np.searchsorted(idx, np.where(flip, idx ^ (1 << i) ^ (1 << j), idx)))

    def matrix(self):
        d = len(self.perms[0])
        rows, cols = np.concatenate(self.perms), np.tile(np.arange(d), len(self.perms))
        vals = np.concatenate([np.full(d, w) for w in self.w])
        return sp.csr_matrix((vals, (rows, cols)), shape=(d, d)) + self.const * sp.identity(d, format="csr")

    def scaled(self, a, b):
        """(O - a) / b as a new SwapSum (same permutations)."""
        o = object.__new__(SwapSum)
        o.pairs, o.perms, o.w, o.const = self.pairs, self.perms, self.w / b, (self.const - a) / b
        return o


def sector(N):
    s = np.arange(1 << N)
    return s[np.array([bin(x).count("1") for x in s]) == N // 2]


def hamiltonian(N, delta, idx):
    b = [(i, i + 1, J1 * (1 + delta * (-1) ** i)) for i in range(N - 1)] + [(i, i + 2, J2) for i in range(N - 2)]
    return SwapSum([(i, j) for i, j, _ in b], [J / 2 for *_, J in b], -0.25 * sum(J for *_, J in b), idx)


def total_spin_sq(N, idx):
    p = [(i, j) for i in range(N) for j in range(i + 1, N)]
    return SwapSum(p, np.ones(len(p)), 0.75 * N - 0.25 * N * (N - 1), idx)


def branch(op, V, t, n, s):
    """Second-order Trotter product for exp(-i s t O) on the columns of V (s = +-1)."""
    dt = t / n
    seq = [(p, w * dt / 2) for p, w in zip(op.perms, op.w)]
    seq = seq + seq[::-1]
    for _ in range(n):
        for p, a in seq:
            V = np.cos(a) * V - 1j * s * np.sin(a) * V[p]
    return np.exp(-1j * s * op.const * t) * V


def cnot_pulse(op, n):
    return 6 * (n * (2 * len(op.pairs) - 2) + 1)


class Spectrum:
    """Exact E0, ground state, Emax, global gap (lowest S^z = 0 excitation) and singlet gap."""

    def __init__(self, N, delta, idx, S2):
        self.H = hamiltonian(N, delta, idx)
        M = self.H.matrix()
        w, V = eigsh(M, k=4, which="SA", tol=1e-12)
        o = np.argsort(w)
        self.E0, self.g0 = float(w[o[0]]), V[:, o[0]].astype(complex)
        self.gap_global = float(w[o][w[o] > w[o[0]] + 1e-8][0]) - self.E0
        self.Emax = float(eigsh(M, k=1, which="LA", tol=1e-10, return_eigenvectors=False)[0])
        self.W = self.Emax - self.E0
        ws = np.sort(eigsh(M + 2 * (abs(self.E0) + 1) * S2, k=2, which="SA", tol=1e-12, return_eigenvectors=False))
        self.gap_singlet = float(ws[1] - ws[0])
        self.Hs = self.H.scaled(self.E0, self.W)            # spectrum in [0, 1], ground state at 0


def delta_for_singlet_gap(N, target, idx, S2, lo=-0.3, hi=0.85, scan=24):
    """delta with singlet gap = target, on the branch right of the singlet-gap minimum."""
    f = lambda d: Spectrum(N, d, idx, S2).gap_singlet
    ds = np.linspace(lo, hi, scan)
    g = np.array([f(d) for d in ds])
    for k in range(int(np.argmin(g)), scan - 1):
        if (g[k] - target) * (g[k + 1] - target) <= 0:
            return brentq(lambda d: f(d) - target, ds[k], ds[k + 1], xtol=1e-7)
    return None


def trial(knob, N, idx, g0, gamma):
    """Knob on the exact ground state with |<g0|trial>|^2 = gamma. staggered: exp(-i e sum (-1)^i Z_i) (breaks S^2);
    singlet: brick layer prod exp(-+i e SWAP_{i,i+1}) (keeps S^2). Returns (state, CNOTs of the knob) or None."""
    if knob == "staggered":
        Z = sum((-1) ** i * (1 - 2 * ((idx >> i) & 1)) for i in range(N)).astype(float)
        f, hi, cx = (lambda e: np.exp(-1j * e * Z) * g0), 1.5, 0
    else:
        P = [np.searchsorted(idx, np.where(((idx >> i) & 1) != ((idx >> (i + 1)) & 1),
                                           idx ^ (1 << i) ^ (1 << (i + 1)), idx)) for i in range(N - 1)]

        def f(e):
            v = g0
            for i, p in enumerate(P):
                th = e if i % 2 == 0 else -e
                v = np.cos(th) * v - 1j * np.sin(th) * v[p]
            return v
        hi, cx = np.pi / 2, 3 * (N - 1)
    es = np.linspace(0, hi, 600)
    ov = np.array([abs(np.vdot(g0, f(e))) ** 2 for e in es])
    hit = np.flatnonzero(ov <= gamma)
    if not len(hit):
        return None
    e = brentq(lambda e: abs(np.vdot(g0, f(e))) ** 2 - gamma, es[hit[0] - 1], es[hit[0]], xtol=1e-13)
    return f(e), cx
