"""Dimerized J1-J2 chain in the S^z = 0 sector, exact spectrum, and the trial states used in the paper.

H = J1 sum_i [1 + (-1)^i delta] S_i.S_{i+1} + J2 sum_i S_i.S_{i+2}, open chain, J1 = 1, J2 = 0.2411.
S_i.S_j = (SWAP_ij - 1/2) / 2, so every operator here is a weighted sum of SWAPs plus a constant.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq

J1, J2 = 1.0, 0.2411


def sector(N):
    """Sorted basis states (bit strings) with N/2 up spins."""
    s = np.arange(1 << N)
    return s[np.array([bin(x).count("1") for x in s]) == N // 2]


def swap_perm(idx, i, j):
    """Index map of SWAP_ij on the basis idx."""
    t = np.where(((idx >> i) & 1) != ((idx >> j) & 1), idx ^ (1 << i) ^ (1 << j), idx)
    return np.searchsorted(idx, t)


def swap_sum(idx, pairs, weights, const=0.0):
    """Sparse matrix of sum_k w_k SWAP_{pairs_k} + const."""
    d = len(idx)
    rows = np.concatenate([swap_perm(idx, i, j) for i, j in pairs])
    cols = np.tile(np.arange(d), len(pairs))
    vals = np.concatenate([np.full(d, w) for w in weights])
    return (sp.csr_matrix((vals, (rows, cols)), shape=(d, d)) + const * sp.identity(d)).tocsr()


def bonds(N, delta):
    return [(i, i + 1, J1 * (1 + delta * (-1) ** i)) for i in range(N - 1)] + [(i, i + 2, J2) for i in range(N - 2)]


def hamiltonian(N, delta, idx):
    b = bonds(N, delta)
    return swap_sum(idx, [(i, j) for i, j, _ in b], [J / 2 for *_, J in b], -0.25 * sum(J for *_, J in b))


def total_spin_sq(N, idx):
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    return swap_sum(idx, pairs, np.ones(len(pairs)), 0.75 * N - 0.25 * N * (N - 1))


def spectrum(N, delta):
    """Full spectrum in the S^z = 0 sector, eigenvectors of H resolved by S^2 (found from H + 1e-7 S^2).
    Returns dict(idx, H, S2, E, s2, V, W, gap_singlet) with E ascending and gap_singlet = lowest singlet excitation."""
    idx = sector(N)
    H, S2 = hamiltonian(N, delta, idx), total_spin_sq(N, idx)
    Hd, S2d = H.toarray(), S2.toarray()
    _, V = np.linalg.eigh(Hd + 1e-7 * S2d)
    E = np.einsum("in,ij,jn->n", V, Hd, V)
    s2 = np.einsum("in,ij,jn->n", V, S2d, V)
    o = np.argsort(E)
    E, s2, V = E[o], s2[o], V[:, o]
    singlets = np.flatnonzero(np.abs(s2) < 1e-6)
    return dict(idx=idx, H=H, S2=S2, E=E, s2=s2, V=V, W=float(E[-1] - E[0]),
                gap_singlet=float(E[singlets[1]] - E[singlets[0]]))


def delta_for_gap(N, target, lo=-0.3, hi=0.85, scan=24):
    """Dimerization giving singlet gap `target` (J1), on the branch right of the singlet-gap minimum."""
    gap = lambda d: spectrum(N, d)["gap_singlet"]
    ds = np.linspace(lo, hi, scan)
    g = np.array([gap(d) for d in ds])
    for k in range(int(np.argmin(g)), scan - 1):
        if (g[k] - target) * (g[k + 1] - target) <= 0:
            return float(brentq(lambda d: gap(d) - target, ds[k], ds[k + 1], xtol=1e-7))
    return None


# ---------------------------------------------------------------- trial states (all exact singlets)
def swap_rotation(v, idx, i, j, a):
    """exp(-i a SWAP_ij) v."""
    return np.cos(a) * v - 1j * np.sin(a) * v[swap_perm(idx, i, j)]


def rotated_ground_state(N, idx, g0, e):
    """Main trial: prod_i exp(-+ i e SWAP_{i,i+1}) |E0>, sign alternating with i (one brick layer of SWAP rotations)."""
    v = g0.astype(complex)
    for i in range(N - 1):
        v = swap_rotation(v, idx, i, i + 1, e if i % 2 == 0 else -e)
    return v


def angle_for_overlap(N, idx, g0, gamma, hi=np.pi / 2, n=600):
    """Smallest rotation angle e with |<E0|trial(e)>|^2 = gamma (first descent)."""
    ov = lambda e: abs(np.vdot(g0, rotated_ground_state(N, idx, g0, e))) ** 2
    es = np.linspace(0, hi, n)
    g = np.array([ov(e) for e in es])
    i = np.flatnonzero(g <= gamma)
    if not len(i):
        return None
    return float(brentq(lambda e: ov(e) - gamma, es[i[0] - 1], es[i[0]], xtol=1e-13))


def dimer(N, delta, idx, wrong=False):
    """Product of singlets on the strong bonds (wrong=True: on the weak bonds)."""
    even = (delta >= 0) != wrong
    pairs = [(i, i + 1) for i in range(0, N, 2)] if even else [(i, i + 1) for i in range(1, N - 1, 2)] + [(0, N - 1)]
    states = [(0, 1.0)]
    for i, j in pairs:
        states = [(b | (1 << i), c / np.sqrt(2)) for b, c in states] + [(b | (1 << j), -c / np.sqrt(2)) for b, c in states]
    v = np.zeros(len(idx), complex)
    for b, c in states:
        v[np.searchsorted(idx, b)] += c
    return v / np.linalg.norm(v)


def krylov(H, v0, k):
    """Rayleigh-Ritz ground state of the k-dimensional Krylov space of H from v0."""
    K = [v0 / np.linalg.norm(v0)]
    for _ in range(k - 1):
        w = H @ K[-1]
        for u in K:
            w = w - np.vdot(u, w) * u
        K.append(w / np.linalg.norm(w))
    B = np.array(K).T
    _, c = np.linalg.eigh(B.conj().T @ (H @ B))
    return B @ c[:, 0]


def imaginary_time_weights(w, E, gamma):
    """Eigen-weights of e^{-beta H} psi (normalized) with beta chosen so the ground weight is gamma."""
    lo, hi = 0.0, 400.0
    for _ in range(100):
        b = 0.5 * (lo + hi)
        ww = w * np.exp(-2 * b * (E - E[0]))
        ww /= ww.sum()
        lo, hi = (b, hi) if ww[0] < gamma else (lo, b)
    return ww
