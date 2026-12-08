"""Evaluate every design x R (<= 8) on every trial (exact evolution) and pick the cheapest valid setting per lever
family and metric.  Writes results/evals.csv.gz and results/choices.csv.gz.

Metrics per success, energy-stage evolution time in 1/J1: rus = R T / (W p); ea_short / ea_long = early abort with
all R m pulses run shortest-first / longest-first. Queries (controlled-evolution calls) per success: q_rus = R m / p,
q_ea_short = expected calls with early abort / p.
"""
import numpy as np, pandas as pd
from common import points, RESULTS, EPS
from qpfl.filters import response, early_abort

R_MAX = 8
rows = []
for P in points():
    for gt, w in zip(P["gamma_targets"], P["trials"]):
        for key, d in P["designs"].items():
            t, ph = np.asarray(d["times"]), np.asarray(d["phases"])
            f = response(P["x"], t, ph)
            for R in range(1, R_MAX + 1):
                a2 = f ** (2 * R); p = float(w @ a2); inf = 1 - w[0] * a2[0] / p
                srt = sorted(zip(t, ph)) * R; srt.sort()
                Ts, Qs, _ = early_abort(w, P["x"], srt)
                Tl, _, _ = early_abort(w, P["x"], srt[::-1])
                rows.append(dict(N=P["N"], gap_target=P["gap_target"], delta=P["delta"], W=P["W"], Delta=P["Delta"],
                                 g=P["g"], gamma_target=float(gt), gamma=float(w[0]), design=key, c=d.get("c"), m=len(t),
                                 R=R, p=p, infid=inf, time_attempt=R * d["T"] / P["W"],
                                 rus=R * d["T"] / P["W"] / p, ea_short=Ts / P["W"] / p, ea_long=Tl / P["W"] / p,
                                 q_rus=R * len(t) / p, q_ea_short=Qs / p))
                if inf < 1e-6:
                    break
    print("evaluated", P["N"], P["gap_target"], flush=True)
ev = pd.DataFrame(rows)
ev.to_csv(f"{RESULTS}/evals.csv.gz", index=False)


def families(k, R):
    nocap = k.str.match(r"mm_nocap_c[\d.]+$")
    F = {"mean-f2 v4 (t)": (k == "pub_v4") & (R <= 4), "mean-f2 v3 (t, phi)": (k == "pub_v3") & (R <= 4),
         "mean-f2 best": k.isin(["pub_v3", "pub_v4"]) & (R <= 4),
         "minimax, original T and cap": (k == "mm_cap3_c1.0") & (R <= 4),
         "minimax, cap T/3": k.str.startswith("mm_cap3_") & (R <= 4),
         "minimax, cap T/2": k.str.startswith("mm_cap2_") & (R <= 4),
         "minimax": nocap,                                           # baseline: no cap, c free, R <= 8
         "minimax, R = 1": nocap & (R == 1),
         "minimax, c in {1, 1.5}": k.isin(["mm_nocap_c1.0", "mm_nocap_c1.5"]) & (R <= 4),
         "minimax, c in {1.5, 2}": k.isin(["mm_nocap_c1.5", "mm_nocap_c2.0"]) & (R <= 4)}
    for p0 in ("0.5", "0.7", "0.9"):
        F[f"phases p0 = {p0}"] = k.isin([f"ph_p{p0}_c1.0", f"ph_p{p0}_c1.5"]) & (R <= 4)
    for m in (4, 6, 8):
        F[f"m = {m} fixed"] = k.isin([f"mm_nocap_m{m}_c1.5", f"mm_nocap_m{m}_c2.0"]) & (R <= 4)
    return F


keys = ["N", "gap_target", "gamma_target"]
F = families(ev.design, ev.R)
out = []
for eps in EPS:
    ok = ev.infid <= eps
    for fam, mask in F.items():
        sub = ev[ok & mask]
        for met, q in (("rus", "q_rus"), ("ea_short", "q_ea_short"), ("ea_long", None)):
            c = sub.loc[sub.groupby(keys)[met].idxmin()].copy()
            c["time_per_success"] = c[met]
            c["queries_per_success"] = c[q] if q else np.nan
            c["eps"], c["family"], c["metric"] = eps, fam, met
            out.append(c[keys + ["delta", "W", "Delta", "g", "gamma", "eps", "family", "metric", "design", "c", "m", "R",
                                 "p", "infid", "time_per_success", "queries_per_success"]])
pd.concat(out, ignore_index=True).to_csv(f"{RESULTS}/choices.csv.gz", index=False)
print("wrote results/evals.csv.gz and results/choices.csv.gz")
