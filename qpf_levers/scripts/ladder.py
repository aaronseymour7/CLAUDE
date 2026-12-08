"""Doubling ladder (reference curve and early-abort bound), worst-case vs realized sizing, and equal pulses.
Writes results/ladder.csv (one row per point, trial and eps)."""
import numpy as np, pandas as pd
from common import points, RESULTS, EPS
from qpfl import ladder as L
from qpfl.filters import response, rus, early_abort

rows = []
for P in points():
    lam, W, D, x = P["lam"], P["W"], P["Delta"], P["x"]
    mm = {k: d for k, d in P["designs"].items() if k.startswith("mm_nocap_c")}
    F = {k: response(x, d["times"]) for k, d in mm.items()}
    t0 = np.pi / (W + D); th = t0 * D
    lad = {m: np.prod([np.cos(2 ** k * t0 * lam) for k in range(m)], axis=0) for m in range(1, 9)}
    pc = np.cos(t0 * lam)                                          # one equal pulse (power-cosine step)
    for gt, w in zip(P["gamma_targets"], P["trials"]):
        gam = float(w[0])
        for eps in EPS:
            ls = L.l_star(gam, eps)
            ev = L.evaluate(w, lam, D, W, gam, eps)

            def realized(fs):                                       # cheapest (filter, R) meeting eps on this trial
                best = None
                for f, Tb in fs:
                    for R in range(1, 200):
                        p, inf = rus(w, f, R)
                        if inf <= eps:
                            best = R * Tb / p if best is None else min(best, R * Tb / p)
                            break
                return best
            mm_real = realized([(F[k], d["T"] / W) for k, d in mm.items()])
            mm_wc = min(int(np.ceil(np.log(ls) / np.log(np.sqrt(d["max_leak"])))) * d["T"] / W / gam
                        for d in mm.values() if d["max_leak"] < 1)
            lad_real = realized([(lad[m], (2 ** m - 1) * t0) for m in lad])
            lad_wc = min(int(np.ceil(np.log(1 / ls) / np.log(2 ** m * np.sin(th)))) * (2 ** m - 1) * t0 / gam
                         for m in lad if 2 ** m * np.sin(th) > 1)
            # equal pulses: smallest d meeting eps (RUS), and the same with early abort after every pulse
            reach, tea, d_ = w.copy(), 0.0, 0
            while True:
                d_ += 1; tea += t0 * reach.sum(); reach = reach * pc ** 2
                p = reach.sum()
                if 1 - reach[0] / p <= eps or d_ > 200000:
                    break
            rows.append(dict(N=P["N"], gap_target=P["gap_target"], W=W, Delta=D, g=P["g"], gamma_target=float(gt),
                             gamma=gam, eps=eps, **{f"ladder_{k}": v for k, v in ev.items()},
                             minimax_realized=mm_real, minimax_worst=mm_wc, ladder_realized=lad_real, ladder_worst=lad_wc,
                             equal_rus=d_ * t0 / p, equal_ea=tea / p, equal_pulses=d_,
                             equal_worst=np.ceil(np.log(ls) / np.log(np.cos(th))) * t0 / gam))
    print("ladder", P["N"], P["gap_target"], flush=True)
pd.DataFrame(rows).to_csv(f"{RESULTS}/ladder.csv", index=False)
