"""Query counts (calls to controlled e^{-iHt}, one per cosine pulse) per success for the chosen minimax designs,
RUS and early abort (shortest pulse first), exact evolution. Checks the recomputed early-abort time against CHOICES.
    python j1j2/lever_queries.py CHOICES.csv SPECDIR BANKDIR OUT.csv"""
import json, sys
import numpy as np, pandas as pd

choices, specdir, bankdir, out = sys.argv[1:5]
ch = pd.read_csv(choices, low_memory=False); ch["gap_target"] = ch.gap_target.astype(str)
ch = ch[(ch.knob == "singlet") & (ch.route == "H only") & (ch.family == "v5, R <= 8") & ch.metric.isin(["rus", "ea_short"])]
rows = []
for (N, gt), grp in ch.groupby(["N", "gap_target"]):
    S = np.load(f"{specdir}/spec_N{N}_gap{gt}.npz"); W = float(S["W"]); x = (S["E"] - S["E"][0]) / W
    meta = json.loads(str(S["meta"])); bank = json.load(open(f"{bankdir}/bank_N{N}_gap{gt}_singlet.json"))["bank"]
    for r in grp.itertuples():
        w = [w for m, w in zip(meta, S["trials"]) if m["knob"] == "singlet" and abs(m["gamma_target"] - r.gamma_target) < 1e-9][0]
        d = bank[r.design]; seq = sorted(list(zip(d["times"], d["phases"])) * int(r.R))
        reach = w.copy(); q = t = 0.0
        for ti, dl in seq:
            s = reach.sum(); q += s; t += ti * s; reach = reach * np.cos(ti * x + dl) ** 2
        p = reach.sum()
        if r.metric == "rus": q, t = len(seq), r.R * d["T"]
        rows.append(dict(N=N, gap_target=gt, Delta=r.g * r.W, W=W, gamma=r.gamma, gamma_target=r.gamma_target, eps=r.eps,
                         metric=r.metric, design=r.design, R=r.R, m=r.m, p=p, queries_attempt=q, queries_per_success=q / p,
                         time_per_success=t / W / p, time_check=r.time_per_success))
df = pd.DataFrame(rows); df.to_csv(out, index=False)
print("max rel time mismatch", (df.time_per_success / df.time_check - 1).abs().max())
