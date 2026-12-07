"""Regime map (singlet knob, energy stage only, exact evolution, minimax v5): time per success, early-abort gain,
and the Trotter floor share from the Trotterised qpf_maps runs.
    python j1j2/lever_regime_fig.py CHOICES.csv QPF_POINTS.csv OUT.png
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ch = pd.read_csv(sys.argv[1], low_memory=False)
ch = ch[(ch.knob == "singlet") & (ch.route == "H only") & (ch.family == "v5, R <= 8") & (ch.eps == 1e-3)]
ch = ch.assign(Delta=ch.g * ch.W)
r = ch[ch.metric == "rus"].set_index(["N", "gap_target", "gamma_target"])
e = ch[ch.metric == "ea_short"].set_index(["N", "gap_target", "gamma_target"])
r["gain"] = e.time_per_success / r.time_per_success
q = pd.read_csv(sys.argv[2], low_memory=False)
q = q[(q.gate_model == "analytic") & (q.schedule == "best") & (q.protocol == "rus") & (q.knob == "singlet") & (q.route == "H only")].copy()
q["floor"] = q.ns_E.astype(str).apply(lambda s: np.mean([int(x) == 1 for x in s.split(";")]))
q["spt"] = q.trotter_steps_E / q.time_E

INK, MUTED = "#1f2328", "#6e7781"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
jit = {8: 0.94, 10: 0.98, 12: 1.02, 14: 1.06}
x = r.Delta * [jit[n] for n in r.index.get_level_values("N")]
y = r.gamma
s0 = ax[0].scatter(x, y, c=r.time_per_success, cmap="Blues", norm=LogNorm(), s=26, edgecolors="white", linewidths=0.6)
fig.colorbar(s0, ax=ax[0], label="time per success (1/J1)")
ax[0].set_title("(a) RUS time per success, ε = 1e-3", loc="left", color=INK)
s1 = ax[1].scatter(x, y, c=r.gain, cmap="Blues_r", vmin=0, vmax=1, s=26, edgecolors="white", linewidths=0.6)
fig.colorbar(s1, ax=ax[1], label="early abort / RUS")
ax[1].set_title("(b) Early-abort gain", loc="left", color=INK)
for a in ax[:2]:
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("singlet gap Δ (J1)"); a.set_ylabel("overlap γ")
g = q.groupby("gap_target").agg(D=("gap_used_value", "median"), floor=("floor", "median"), spt=("spt", "median"),
                                lo=("spt", lambda v: v.quantile(.1)), hi=("spt", lambda v: v.quantile(.9))).reset_index()
ax[2].errorbar(g.D, g.spt, yerr=[g.spt - g.lo, g.hi - g.spt], fmt="o-", color="#2f6fb3", lw=2, ms=6, capsize=3)
for _, row in g.iterrows():
    ax[2].annotate(f"{row.floor:.0%} 1-step", (row.D, row.spt), textcoords="offset points", xytext=(6, -10), color=MUTED, fontsize=8)
ax[2].set_xscale("log"); ax[2].set_yscale("log")
ax[2].set_xlabel("singlet gap Δ (J1)"); ax[2].set_ylabel("Trotter steps per unit time (J1)")
ax[2].set_title("(c) Trotter floor (published QPF, Trotterised)", loc="left", color=INK)
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
fmt = FuncFormatter(lambda v, _: f"{v:g}")
for a in ax:
    a.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3.5])); a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_major_formatter(fmt)
for a in ax[:2]:
    a.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 0.9])); a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(fmt)
ax[2].yaxis.set_major_locator(FixedLocator([1, 2, 4, 6])); ax[2].yaxis.set_minor_locator(NullLocator()); ax[2].yaxis.set_major_formatter(fmt)
fig.savefig(sys.argv[3], dpi=200)
print(g.round(2).to_string())
