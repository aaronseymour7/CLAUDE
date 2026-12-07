"""Analytic QPF cost from the dyadic cosine identity (no optimiser, no Chebyshev).

    prod_{k=0}^{m-1} cos(2^k t0 E) = sin(2^m t0 E) / (2^m sin(t0 E))

With t0 = pi/(W+Delta) every stop-band energy E in [Delta, W] has |sin(t0 E)| >= sin(theta),
theta = pi*Delta/(W+Delta), so one block leaks at most 1/(2^m sin theta) and R blocks at most
(2^m sin theta)^-R. Pick the integer (m, R) with the least time R*(2^m-1)*t0 such that the leak
is <= delta_* (worst-case trial), then evaluate the schedule exactly on each singlet-knob trial.

    python j1j2/lever_dyadic.py SPECDIR OUT.csv
"""
import glob, json, sys
import numpy as np, pandas as pd

EPS = (1e-2, 1e-3, 1e-4)


def delta_star(gamma, eps):
    return np.sqrt(eps * gamma / ((1 - gamma) * (1 - eps)))


def schedule(Delta, W, dstar, Rmax=60, mmax=40):
    t0 = np.pi / (W + Delta); s = np.sin(np.pi * Delta / (W + Delta)); best = None
    for R in range(1, Rmax + 1):
        m = max(1, int(np.ceil(np.log2(dstar ** (-1.0 / R) / s))))
        if m > mmax:
            continue
        T = R * (2 ** m - 1) * t0
        if best is None or T < best[0]:
            best = (T, m, R)
    return best + (t0,)


def closed_form(Delta, W, gamma, eps):
    """Continuous optimum: a = 2^m sin(theta) = e, R = ln(1/delta_*)."""
    th = np.pi * Delta / (W + Delta)
    TA = np.e * (th / np.sin(th)) * np.log(1 / delta_star(gamma, eps)) / Delta
    return TA, TA / gamma


def main(specdir, out):
    rows = []
    for fn in sorted(glob.glob(f"{specdir}/*.npz")):
        S = np.load(fn); W = float(S["W"]); lam = S["E"] - S["E"][0]
        Delta = float(S["gap_singlet"]); meta = json.loads(str(S["meta"]))
        for mt, w in zip(meta, S["trials"]):
            if mt["knob"] != "singlet":
                continue
            gamma = float(w[0])
            for eps in EPS:
                T, m, R, t0 = schedule(Delta, W, delta_star(gamma, eps))
                f = np.ones_like(lam)
                for k in range(m):
                    f *= np.cos(2 ** k * t0 * lam)
                a2 = f ** (2 * R); p = w @ a2; inf = 1 - w[0] * a2[0] / p
                TAc, Tc = closed_form(Delta, W, gamma, eps)
                rows.append(dict(N=int(S["N"]), gap_target=str(S["gap_target"]), gamma_target=mt.get("gamma_target"),
                                 W=W, Delta=Delta, g=Delta / W, gamma=gamma, eps=eps, m=m, R=R, pulses=m * R,
                                 T_attempt=T, p=p, infid=inf, time_per_success=T / p,
                                 T_attempt_closed=TAc, time_per_success_closed=Tc))
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
