"""Query rows are fitted in g = Delta/W (column Delta holds g for them); time rows in Delta.
Cluster-bootstrap exponent fits for queries per success (QPF RUS, QPF early abort, QETU) and QETU/QPF ratios.
    python j1j2/lever_fit_queries.py QUERIES.csv QETU_EXACT.csv OUT.csv"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lever_fit_ci import fit, boot

q = pd.read_csv(sys.argv[1]); q["gap_target"] = q.gap_target.astype(str)
qe = pd.read_csv(sys.argv[2]); qe["gap_target"] = qe.gap_target.astype(str)
qe = qe.assign(queries_per_success=qe.d / qe.p)
rows = []
sets = {"QPF RUS": q[q.metric == "rus"], "QPF early abort": q[q.metric == "ea_short"]}
for v in qe.variant.unique(): sets[f"QETU {v}"] = qe[qe.variant == v]
for name, d in sets.items():
    d = d.reset_index(drop=True)
    if "QETU" in name: d = d.assign(Delta=d.g)
    for y in ("queries_per_success",) + (("time_per_success",) if "QPF" in name else ()):
        dd = d.assign(Delta=d.Delta / d.W) if (y == "queries_per_success" and "QPF" in name) else d   # query fits in g
        co, r = fit(dd, y, False); B = boot(dd, y, False, B=1000)
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0); R2 = 1 - r.var() / np.log(dd[y]).var()
        rows.append(dict(set=name, y=y, n=len(dd), Delta=co[1], Delta_lo=lo[1], Delta_hi=hi[1], gamma=co[2], gamma_lo=lo[2],
                         gamma_hi=hi[2], eps=co[3], eps_lo=lo[3], eps_hi=hi[3], R2=R2))
out = pd.DataFrame(rows); out.to_csv(sys.argv[3], index=False)
pd.set_option("display.width", 200); print(out.round(3))
k = ["N", "gap_target", "gamma_target", "eps"]
r = q[q.metric == "rus"].set_index(k).queries_per_success; e = q[q.metric == "ea_short"].set_index(k).queries_per_success
print("EA/RUS queries by gamma:", (e / r).groupby("gamma_target").median().round(3).to_dict())
print("queries per attempt RUS: median", q[q.metric == "rus"].queries_attempt.median(), "range", q[q.metric == "rus"].queries_attempt.min(), q[q.metric == "rus"].queries_attempt.max())
for v in qe.variant.unique():
    s = qe[qe.variant == v].set_index(k).queries_per_success
    for lab, ref in (("RUS", r), ("EA", e)):
        rat = (s / ref).dropna(); print(f"QETU {v} / QPF {lab} queries: n {len(rat)} median {rat.median():.2f} range {rat.min():.2f}-{rat.max():.2f}")
        g = rat.groupby("gamma_target").median().round(2).to_dict(); print("   by gamma", g)
