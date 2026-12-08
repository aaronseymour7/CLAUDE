"""QETU reference (exact evolution): minimal even degree per point, trial and eps, original step and Kane tau_max.
Writes results/qetu.csv."""
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import points, RESULTS, EPS
from qpfl import qetu as Q


def job(P):
    rows = []
    for var, k in (("DLT", 1.0), ("Kane tau_max", Q.tau_max_factor(P["g"]))):
        for gt, w in zip(P["gamma_targets"], P["trials"]):
            for eps in EPS:
                r = Q.minimal_degree(w, P["x"], P["g"], eps, k)
                if r is None:
                    continue
                d, p, inf, t = r
                rows.append(dict(N=P["N"], gap_target=P["gap_target"], W=P["W"], Delta=P["Delta"], g=P["g"],
                                 gamma_target=float(gt), gamma=float(w[0]), eps=eps, variant=var, k=k, d=d, t_lp=t, p=p,
                                 infid=inf, time_attempt=d * k * Q.TAU / P["W"],
                                 time_per_success=d * k * Q.TAU / P["W"] / p, queries_per_success=d / p))
    return rows


if __name__ == "__main__":
    with Pool() as pool:
        out = [r for rs in pool.imap_unordered(job, list(points())) for r in rs]
    pd.DataFrame(out).to_csv(f"{RESULTS}/qetu.csv", index=False)
    print("wrote results/qetu.csv", len(out))
