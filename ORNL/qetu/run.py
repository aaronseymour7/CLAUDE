"""Control-free QETU (Dong, Lin, Tong, PRX Quantum 3, 040305 (2022)) on SWAP-sum Hamiltonians, Trotterised.

Ported from the earlier comparison (project files ornl/qetu_paper/compare.py) with two changes: it works on a block
of trial columns at once, and the degree grid is every even d.

  scaling   Hs = (H - E0) / (Emax - E0) in [0, 1]. One query is exp(-i tau Hs (x) Z_a) with tau = (pi - 2 eta) / 2,
            and the energy shift eta enters as the ancilla phases exp(-+ i s eta / 2). The relative phase of the two
            ancilla branches is theta = (pi - 2 eta) lambda + eta in [eta, pi - eta], and the filter acts on
            x = cos(theta / 2): the ground state (lambda = 0) sits at x = cos(eta / 2) = sigma_max.
  design    Eq. (11): even Chebyshev polynomial F of degree d, min-max error t with |F - c| <= t on the pass band
            [sigma_+, sigma_max], |F| <= t on the stop band [sigma_min, sigma_-], |F| <= c on [0, 1]; c = 0.999.
            The threshold mu sits mid-gap; sigma_+- = cos((mu -+ Delta/2) / 2).
  phases    symmetric QSP phases from the quasi-Newton fit of Eq. (12)-(13), W -> Wz convention (Theorem 16).
  tau_max   option (Kane et al. 2023, Eq. 17): all angles stretched by k = tau_max_factor(gap) ~ 1.9; one query is
            then exp(-i k tau Hs (x) Z_a). Same circuit, same counts per Trotter step, longer evolution per query.
  circuit   e^{i phi_0 X} prod_j [ U_j e^{i phi_j X} ], U_j alternating the sign of the Z_a coupling
            (U on one branch, U^dagger on the other). d queries, d + 1 ancilla X rotations, one final measurement.
"""
import numpy as np

from j1j2 import trotter
from .core import minmax_shifted_sign, even_cheb_eval, find_phases, W_to_Wz

ETA, C = 0.1, 0.999
TAU = (np.pi - 2 * ETA) / 2          # Hs-time per query (each ancilla branch)
_PH = {}


def tau_max_factor(gap_scaled, eta=ETA, margin=0.999):
    """Kane et al. (arXiv:2310.13757) Eq. (17): stretch every angle by k = 2 pi / (pi - eta + mu + Delta/2) (times a
    0.999 margin). States above pi wrap to x < 0; F is even, so they land at |x| <= sigma_- (still stop band) as long
    as k (pi - eta) <= 2 pi - k (mu + Delta/2)."""
    c1 = np.pi - 2 * eta
    mu, Dl = eta + c1 * gap_scaled / 2, c1 * gap_scaled
    return margin * 2 * np.pi / (np.pi - eta + mu + Dl / 2)


def sigmas(gap_scaled, k=1.0, eta=ETA):
    c1 = np.pi - 2 * eta
    mu = eta + c1 * gap_scaled / 2
    Dl = c1 * gap_scaled
    return (np.cos(k * (np.pi - eta) / 2), np.cos(k * (mu + Dl / 2) / 2), np.cos(k * (mu - Dl / 2) / 2),
            np.cos(k * eta / 2))


def design(gap_scaled, d, k=1.0):
    """(Wz phases, Chebyshev coefficients, min-max error t). Cached. k = 1: DLT; k = tau_max_factor: Kane tau_max."""
    key = (round(float(gap_scaled), 12), d, round(float(k), 12))
    if key not in _PH:
        sig = sigmas(gap_scaled, k)
        for M in (2000, 1000, 600, 3000):
            try:
                coef, t = minmax_shifted_sign(d, *sig, c=C, M=M)
                break
            except AssertionError:
                continue
        else:
            raise RuntimeError(f"LP failed at d={d}")
        ph, _ = find_phases(lambda x: (-1) ** (d // 2) * even_cheb_eval(coef, x), d)
        _PH[key] = (W_to_Wz(ph), coef, float(t))
    return _PH[key]


def run(op, perms, vph, V, n, order=2, k=1.0):
    """Post-selected (ancilla 0) output of the control-free QETU circuit on columns V; n Trotter steps per query."""
    a0, a1 = V.astype(complex), np.zeros(V.shape, complex)

    def xr(p, a0, a1):
        c, s = np.cos(p), 1j * np.sin(p)
        return c * a0 + s * a1, s * a0 + c * a1

    a0, a1 = xr(vph[0], a0, a1)
    for j, p in enumerate(vph[1:]):
        s = 1 if j % 2 == 0 else -1
        a0 = np.exp(-1j * s * k * ETA / 2) * trotter._branch(op, perms, a0, k * TAU, n, order, s)
        a1 = np.exp(+1j * s * k * ETA / 2) * trotter._branch(op, perms, a1, k * TAU, n, order, -s)
        a0, a1 = xr(p, a0, a1)
    return a0


def query_counts(B, n):
    """Analytic model: one query = one controlled, merged second-order pulse on B SWAP bonds with n steps."""
    blocks = n * (2 * B - 2) + 1
    return 6 * blocks, 3 * blocks + 1
