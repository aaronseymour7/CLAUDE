"""Early-abort cost of the doubling ladder: exact evaluation on the spectra vs the closed-form estimate
    T_EA,succ <= T_block [ L + (1 - gamma) / (gamma (1 - e^-2)) ] / (p / gamma),   T_block = (2^m - 1) t0
(ground survives every pulse; an excited component costs at most one block, and survives a block with prob <= e^-2).
    python j1j2/lever_ea_ladder.py SPECDIR OUT.csv"""
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from j1j2.lever_dyadic import schedule, delta_star

rows = []
for fn in sorted(glob.glob(f"{sys.argv[1]}/*.npz")):
    S = np.load(fn); W = float(S["W"]); D = float(S["gap_singlet"]); lam = S["E"] - S["E"][0]
    meta = json.loads(str(S["meta"]))
    for mt, w in zip(meta, S["trials"]):
        if mt["knob"] != "singlet": continue
        g = float(w[0])
        for eps in (1e-2, 1e-3, 1e-4):
            T, m, R, t0 = schedule(D, W, delta_star(g, eps))
            reach = w.copy(); tea = 0.0
            for r in range(R):
                for k in range(m):                       # shortest first within each block
                    tea += 2 ** k * t0 * reach.sum(); reach = reach * np.cos(2 ** k * t0 * lam) ** 2
            p = reach.sum(); Tb = (2 ** m - 1) * t0; L = np.log(1 / delta_star(g, eps))
            a = 2 ** m * np.sin(np.pi * D / (W + D))
            bound = Tb * (R + (1 - g) / (g * (1 - a ** -2)))          # per success, using p ~ gamma
            # excited-state mean abort time per attempt, realized
            rows.append(dict(N=int(S["N"]), gap_target=str(S["gap_target"]), Delta=D, W=W, g=D / W, gamma=g, eps=eps,
                             m=m, R=R, L=L, a=a, T_block=Tb, rus=R * Tb / p, ea=tea / p, ea_bound=bound,
                             tau_ex=(tea - g * R * Tb) / (1 - g), closed=np.e / D * (L + 1 / (1 - np.exp(-2)) * (1 - g) / g)))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
