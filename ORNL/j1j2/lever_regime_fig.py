"""Regime figure (singlet knob, energy stage only, minimax v5, eps = 1e-3), one chain length N:
(a) RUS time per success vs singlet gap, one line per overlap; (b) early-abort / RUS vs overlap, median over gaps with
range band; (c) Trotterised RUS CNOT per success vs gap, one line per overlap.
    python j1j2/lever_regime_fig.py CHOICES.csv TROTTER_CX.csv OUT.png [N=12]
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

NN = int(sys.argv[4]) if len(sys.argv) > 4 else 12
ch = pd.read_csv(sys.argv[1], low_memory=False)
ch = ch[(ch.knob == "singlet") & (ch.route == "H only") & (ch.family == "v5, R <= 8") & (ch.eps == 1e-3) & (ch.N == NN)]
ch = ch.assign(Delta=ch.g * ch.W)
r = ch[ch.metric == "rus"].set_index(["gap_target", "gamma_target"])
e = ch[ch.metric == "ea_short"].set_index(["gap_target", "gamma_target"])
r["gain"] = e.time_per_success / r.time_per_success; r = r.reset_index()
q = pd.read_csv(sys.argv[2], low_memory=False)
q = q[(q.metric == "rus") & (q.eps == 1e-3) & (q.N == NN)]

INK, MUTED = "#1f2328", "#6e7781"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
G = sorted(r.gamma_target.unique()); cmap = plt.get_cmap("Blues"); col = {g: cmap(0.35 + 0.6 * (1 - i / (len(G) - 1))) for i, g in enumerate(G)}
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), constrained_layout=True)
fmt = FuncFormatter(lambda v, _: f"{v:g}")
for a, d, ycol, ylab, title in ((ax[0], r, "time_per_success", "time per success $(1/J_1)$", "(a) RUS time"),
                                (ax[2], q, "cx_per_success", "CX per success", "(c) RUS CX (Trotterized)")):
    for g in G:
        s = d[d.gamma_target == g].sort_values("Delta")
        a.loglog(s.Delta, s[ycol], "-o", color=col[g], ms=3, lw=1.4)
        a.annotate(f"γ={g:g}", (s.Delta.iloc[-1], s[ycol].iloc[-1]), xytext=(4, {0.3: -5, 0.6: 5}.get(g, 0) if a is ax[2] else 0), textcoords="offset points",
                   fontsize=7, color=INK, va="center")
    a.set_xlabel("singlet gap Δ $(J_1)$"); a.set_ylabel(ylab); a.set_title(title, loc="left", color=INK, fontsize=8)
    a.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3.5])); a.xaxis.set_minor_locator(NullLocator()); a.xaxis.set_major_formatter(fmt)
    a.set_xlim(right=a.get_xlim()[1] * 1.9)
gs = r.groupby("gamma_target").gain; med, lo, hi = gs.median(), gs.min(), gs.max()
ax[1].fill_between(med.index, lo, hi, color="#2a6fdb", alpha=0.18, lw=0, label="range over gaps")
ax[1].semilogx(med.index, med, "-o", color="#2a6fdb", ms=3, lw=1.6, label="median over gaps")
ax[1].axhline(1, color=MUTED, lw=0.8, ls="--")
ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("overlap γ"); ax[1].set_ylabel("early abort / RUS time")
ax[1].set_title("(b) Early-abort gain", loc="left", color=INK, fontsize=8); ax[1].legend(frameon=False, fontsize=7, loc="upper left")
ax[1].xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 0.9])); ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].xaxis.set_major_formatter(fmt)
for a in ax: a.grid(True, which="major", color="#e6e8eb", lw=0.6)
print(r.groupby("gamma_target").gain.describe()[["min", "50%", "max"]])
fig.savefig(sys.argv[3], dpi=200); fig.savefig(sys.argv[3].rsplit(".", 1)[0] + ".pdf")
