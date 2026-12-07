"""Filter response and post-filter residual weight for minimax (v5) vs the published v3 (t_i, delta_i) and v4 (t_i)
designs, one (N, gap) point and one brick-layer trial, each design at the smallest R meeting eps.
    python j1j2/lever_weight_cmp_fig.py SPEC.npz BANK.json GAMMA EPS OUT.pdf"""
import json, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

spec, bankf, G, EPS, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
S = np.load(spec); W = float(S["W"]); lam = (S["E"] - S["E"][0]) / W; g = float(S["gap_singlet_scaled"])
meta = json.loads(str(S["meta"]))
w = [w for m, w in zip(meta, S["trials"]) if m["knob"] == "singlet" and abs(m["gamma_target"] - G) < 1e-9][0]
bank = json.load(open(bankf))["bank"]

def pick(keys):
    """R = 1 for every design. Minimax: cheapest c that meets eps in one block; published: their single design,
    whether or not one block meets eps."""
    ok, any_ = None, None
    for k in keys:
        d = bank[k]; f = np.prod(np.cos(np.outer(lam, d["times"]) + np.asarray(d["phases"])), axis=1)
        a2 = f ** 2; p = w @ a2; inf = 1 - w[0] * a2[0] / p; c = (d["T"] / p, k, 1, a2, p, inf)
        if inf <= EPS and (ok is None or c[0] < ok[0]): ok = c
        if any_ is None or inf < any_[5]: any_ = c
    return ok or any_

sets = [("minimax (v5)", [k for k in bank if k.startswith("mm_nocap_c")], "#2a6fdb"),
        ("published v4 $(t_i)$", ["pub_v4"], "#d9822b"),
        ("published v3 $(t_i,\\delta_i)$", ["pub_v3"], "#3a9a5b")]
INK, MUTED = "#1f2328", "#6e7781"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED})
fig, ax = plt.subplots(2, 1, figsize=(3.6, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4]), constrained_layout=True)
bins = np.linspace(0, 1, 61); ctr = 0.5 * (bins[1:] + bins[:-1]); xx = np.linspace(0, 1, 4000)
hb, _ = np.histogram(lam[1:], bins, weights=w[1:])
ax[1].step(ctr, np.maximum(hb, 1e-20), where="mid", color="#9aa4b1", lw=1, label="before")
for i, (lab, keys, col) in enumerate(sets):
    T, k, R, a2, p, inf = pick(keys); d = bank[k]
    fx = np.prod(np.cos(np.outer(xx, d["times"]) + np.asarray(d["phases"])), axis=1) ** (2 * R)
    ax[0].semilogy(xx, np.maximum(fx, 1e-16), color=col, lw=1, label=lab)
    after = w * a2 / p; ha, _ = np.histogram(lam[1:], bins, weights=after[1:])
    ax[1].step(ctr, np.maximum(ha, 1e-20), where="mid", color=col, lw=1.2, label=f"{lab}: 1−F = {inf:.1e}, T/p = {T / W:.0f}")
    print(lab, k, R, "T_succ", T / W, "infid", inf, "p", p, "f0^2", a2[0])
for a in ax:
    a.axvline(g, color=MUTED, lw=1, ls="--")

ax[0].set_ylim(1e-12, 2); ax[0].set_ylabel("$f^2$"); 
ax[1].set_yscale("log"); ax[1].set_ylim(1e-10, 1); ax[1].set_ylabel("excited weight per bin"); ax[1].set_xlabel("scaled energy $(E-E_0)/W$")
h, l = ax[1].get_legend_handles_labels(); from matplotlib.lines import Line2D; h.append(Line2D([], [], color="#6e7781", lw=1, ls="--")); l.append("singlet gap $\\Delta$"); fig.legend(h, l, loc="outside lower center", ncol=1, frameon=False, fontsize=7)
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=150)
