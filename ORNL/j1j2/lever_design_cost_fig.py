"""Equal-target comparison of filter designs: time per success vs target infidelity eps, each design at its cheapest
block count R (and, for minimax, cheapest time scale c) that meets eps. Rotated-ground-state trials, one (N, gap) point.
    python j1j2/lever_design_cost_fig.py SPEC.npz BANK.json OUT.pdf"""
import json, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

spec, bankf, out = sys.argv[1:4]
S = np.load(spec); W = float(S["W"]); lam = (S["E"] - S["E"][0]) / W
meta = json.loads(str(S["meta"])); bank = json.load(open(bankf))["bank"]
EPS = np.logspace(-1, -6, 26); RMAX = 16; GAMMAS = (0.01, 0.1, 0.6)
sets = [("minimax", [k for k in bank if k.startswith("mm_nocap_c")], "#2a6fdb", "-"),
        ("mean-optimized $(t)$", ["pub_v4"], "#d9822b", "--"),
        ("mean-optimized $(t,\\delta)$", ["pub_v3"], "#3a9a5b", ":")]
resp = {k: np.prod(np.cos(np.outer(lam, bank[k]["times"]) + np.asarray(bank[k]["phases"])), axis=1) ** 2 for k in bank}

def cost(w, keys, eps):
    best = np.inf
    for k in keys:
        for R in range(1, RMAX + 1):
            a = resp[k] ** R; p = w @ a
            if p > 0 and 1 - w[0] * a[0] / p <= eps: best = min(best, R * bank[k]["T"] / p); break
    return best / W

INK, MUTED = "#1f2328", "#6e7781"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED})
fig, ax = plt.subplots(1, len(GAMMAS), figsize=(7.0, 2.5), sharey=True, constrained_layout=True)
for a, G in zip(ax, GAMMAS):
    w = [w for m, w in zip(meta, S["trials"]) if m["knob"] == "singlet" and abs(m["gamma_target"] - G) < 1e-9][0]
    ref = None
    for lab, keys, col, ls in sets:
        c = np.array([cost(w, keys, e) for e in EPS]); a.loglog(EPS, c, color=col, ls=ls, lw=1.6, label=lab)
        if ref is None: ref = c
        else: r = c / ref; m = np.isfinite(r); print(f"gamma {G} {lab}: ratio to minimax min {r[m].min():.2f} median {np.median(r[m]):.2f} max {r[m].max():.2f}")
    a.invert_xaxis(); a.set_title(f"γ = {G}", fontsize=8, color=INK); a.set_xlabel("target infidelity ε")
    a.grid(True, which="major", color="#e6e8eb", lw=0.6)
ax[0].set_ylabel("time per success $T/p$ $(1/J_1)$")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=150)
