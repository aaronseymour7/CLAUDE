"""QETU validation, Trotter-free, on the lever study's singlet-knob points (energy stage only, singlet gap).

    python j1j2/lever_qetu.py SPECDIR OUT.csv [--procs 4]
With exact evolution the post-selected QETU amplitude on an eigenstate with scaled energy lam is exactly the designed
polynomial F(x), x = cos(k ((pi - 2 eta) lam + eta) / 2) (DLT Eq. 11 LP, eta = 0.1, c = 0.999; k = 1 for DLT, k =
tau_max_factor for Kane et al. Eq. 17). For each trial and eps the smallest even degree d with 1 - F <= eps is found.
Time per attempt = d k tau / W (tau = (pi - 2 eta)/2), queries = d.
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qetu import run as Q  # noqa: E402
from qetu.core import even_cheb_eval  # noqa: E402

EPS = (1e-2, 1e-3, 1e-4)
DMAX = 2000


def job(fn):
    S = np.load(fn)
    W = float(S["W"]); lam = (S["E"] - S["E"][0]) / W; g = float(S["gap_singlet_scaled"])
    meta = json.loads(str(S["meta"]))
    rows = []
    for var, k in (("DLT", 1.0), ("Kane tau_max", Q.tau_max_factor(g))):
        x = np.cos(k * ((np.pi - 2 * Q.ETA) * lam + Q.ETA) / 2)
        cache = {}

        def ev(d):
            if d not in cache:
                _, coef, t = Q.design(g, d, k)
                cache[d] = (even_cheb_eval(coef, x), t)
            return cache[d]
        for m, w in zip(meta, S["trials"]):
            if m["knob"] != "singlet":
                continue
            for eps in EPS:
                def infid(d):
                    F, _ = ev(d); a2 = F ** 2; p = w @ a2
                    return 1 - w[0] * a2[0] / p, p
                hi = 4
                while infid(hi)[0] > eps and hi < DMAX:
                    hi *= 2
                if infid(hi)[0] > eps:
                    continue
                lo = hi // 2 if hi > 4 else 0
                while hi - lo > 2:                       # smallest even d in (lo, hi] (bisection; assumes monotone)
                    mid = (lo + hi) // 4 * 2
                    if mid <= lo:
                        break
                    if infid(mid)[0] <= eps:
                        hi = mid
                    else:
                        lo = mid
                inf, p = infid(hi)
                t = ev(hi)[1]
                rows.append(dict(N=int(S["N"]), gap_target=str(S["gap_target"]), delta=float(S["delta"]), W=W, g=g,
                                 Delta=g * W, gamma=m["gamma"], gamma_target=m["gamma_target"], eps=eps, variant=var,
                                 k=k, d=hi, t_lp=t, p=p, infid=inf, time_attempt=hi * k * Q.TAU / W,
                                 time_per_success=hi * k * Q.TAU / W / p))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("out"); ap.add_argument("--procs", type=int, default=4)
    A = ap.parse_args()
    fns = sorted(glob.glob(f"{A.spec}/spec_*.npz"))
    out = []
    with Pool(A.procs) as p:
        for r in p.imap_unordered(job, fns):
            out += r
            print(len(out), flush=True)
    pd.DataFrame(out).to_csv(A.out, index=False)
