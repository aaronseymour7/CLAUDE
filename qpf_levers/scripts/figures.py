"""Figures of the paper from results/*.csv (and, for fig_weights, one rebuilt spectrum). Writes results/fig_*.pdf/.png."""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
from common import RESULTS, DATA
from qpfl import model as M
from qpfl.filters import response, rus

INK, MUTED, BLUE, ORANGE, GREEN = "#1f2328", "#6e7781", "#2a6fdb", "#d9822b", "#3a9a5b"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fmt = FuncFormatter(lambda v, _: f"{v:g}")
K = ["N", "gap_target", "gamma_target", "eps"]
ch = pd.read_csv(f"{RESULTS}/choices.csv.gz"); ch["gap_target"] = ch.gap_target.astype(str)
lad = pd.read_csv(f"{RESULTS}/ladder.csv"); lad["gap_target"] = lad.gap_target.astype(str)
base = ch[(ch.family == "minimax") & (ch.metric == "rus")].set_index(K)
ea = ch[(ch.family == "minimax") & (ch.metric == "ea_short")].set_index(K)
ref = lad.set_index(K).ladder_reference


def save(fig, name):
    fig.savefig(f"{RESULTS}/{name}.pdf"); fig.savefig(f"{RESULTS}/{name}.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- fig_analytic: measured vs reference curve
fig, ax = plt.subplots(figsize=(3.4, 3.0), constrained_layout=True)
ax.loglog(ref.loc[base.index], base.time_per_success, "o", ms=2.5, color=BLUE, alpha=0.6, label="minimax, RUS")
ax.loglog(ref.loc[ea.index], ea.time_per_success, "o", ms=2.5, color=ORANGE, alpha=0.6, label="minimax, early abort")
xx = np.array([ref.min(), ref.max()])
ax.loglog(xx, xx, "-", color=MUTED, lw=1, label="reference, Eq. (5)")
ax.loglog(xx, 0.45 * xx, "--", color=MUTED, lw=1, label="0.45 × reference")
ax.set_xlabel("reference time per success $(1/J_1)$"); ax.set_ylabel("measured time per success $(1/J_1)$")
ax.legend(frameon=False, fontsize=7)
save(fig, "fig_analytic")

# ---------------------------------------------------------------- fig_regime (N = 12, eps = 1e-3)
r = base.reset_index(); e = ea.reset_index()
r, e = r[(r.N == 12) & (r.eps == 1e-3)], e[(e.N == 12) & (e.eps == 1e-3)]
gain = e.set_index(["gap_target", "gamma_target"]).time_per_success / r.set_index(["gap_target", "gamma_target"]).time_per_success
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.8), constrained_layout=True)
for gm, col, mk in ((0.01, BLUE, "o"), (0.1, ORANGE, "s"), (0.9, GREEN, "^")):
    s = r[r.gamma_target == gm].sort_values("Delta")
    ax[0].loglog(s.Delta, s.time_per_success, "-", marker=mk, color=col, ms=3.5, lw=1.5, label=f"overlap γ = {gm:g}")
ax[0].set_xlabel("singlet gap Δ $(J_1)$"); ax[0].set_ylabel("time per success $(1/J_1)$")
ax[0].set_title("(a) RUS time", loc="left", fontsize=8, color=INK)
ax[0].xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3.5])); ax[0].xaxis.set_minor_locator(NullLocator()); ax[0].xaxis.set_major_formatter(fmt)
med = gain.groupby("gamma_target").median()
ax[1].semilogx(med.index, med, "-o", color=INK, ms=3, lw=1.6)
ax[1].axhline(1, color=MUTED, lw=0.8, ls="--"); ax[1].set_ylim(0, 1.05)
ax[1].set_xlabel("overlap γ"); ax[1].set_ylabel("early abort / RUS time")
ax[1].set_title("(b) Early-abort gain, median over gaps", loc="left", fontsize=8, color=INK)
ax[1].xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 0.9])); ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].xaxis.set_major_formatter(fmt)
for a in ax:
    a.grid(True, which="major", color="#e6e8eb", lw=0.6)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
save(fig, "fig_regime")

# ---------------------------------------------------------------- fig_qetu
q = pd.read_csv(f"{RESULTS}/qetu.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), constrained_layout=True)
for var, col, lab in (("DLT", BLUE, "original step"), ("Kane tau_max", ORANGE, "τ_max stretch")):
    s = q[q.variant == var]
    ax[0].plot(np.log(1 / (s.gamma * s.eps)), s.d * s.g, "o", ms=2, alpha=0.5, color=col, label=lab)
s = q[q.variant == "DLT"]
x = s.gamma * (0.999 - s.t_lp) ** 2
ax[1].loglog(x, s.p, "o", ms=2, alpha=0.5, color=BLUE); ax[1].loglog([x.min(), x.max()], [x.min(), x.max()], "-", color=MUTED, lw=1)
ax[0].set_xlabel("ln(1/γε)"); ax[0].set_ylabel("degree × scaled gap, d g"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("(a) degree", loc="left", fontsize=8, color=INK)
ax[1].set_xlabel("γ (c − t)²"); ax[1].set_ylabel("success probability p"); ax[1].set_title("(b) success probability", loc="left", fontsize=8, color=INK)
save(fig, "fig_qetu")

# ---------------------------------------------------------------- fig_weights (N = 12, Delta = 0.55, gamma = 0.1, eps = 1e-3)
S = np.load(f"{DATA}/spectra/N12_gap0.55.npz")
designs = {k: d for k, d in json.load(open(f"{DATA}/designs/N12_gap0.55.json"))["designs"].items() if k.startswith("mm_nocap_c")}
sp = M.spectrum(12, float(S["delta"]))
E, V, W = sp["E"], sp["V"], sp["W"]; lam = (E - E[0]) / W; g = sp["gap_singlet"] / W
wa = S["trials"][list(S["gamma_targets"]).index(0.1)]
w0 = np.abs(V.T @ M.dimer(12, float(S["delta"]), sp["idx"], wrong=True)) ** 2; w0 /= w0.sum()
wb = M.imaginary_time_weights(w0, E, 0.1)
EPSW = 1e-3


def best(w):
    b = None
    for k, d in designs.items():
        f = response(lam, d["times"]); p, inf = rus(w, f, 1)
        if inf <= EPSW and (b is None or d["T"] / p < b[0]):
            b = (d["T"] / p, k, f ** 2, p, inf)
    return b


fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]), constrained_layout=True)
bins = np.linspace(0, 1, 61); ctr = 0.5 * (bins[1:] + bins[:-1]); xx = np.linspace(0, 1, 4000)
for c, (name, w) in enumerate((("(a) rotated exact ground state", wa), ("(b) imaginary-time-evolved dimer", wb))):
    T, k, a2, p, inf = best(w)
    ax[0, c].semilogy(xx, np.maximum(response(xx, designs[k]["times"]) ** 2, 1e-16), color=INK, lw=1)
    ax[0, c].set_ylim(1e-12, 2); ax[0, c].set_title(f"{name}, overlap γ = {w[0]:.2f}", loc="left", fontsize=8, color=INK)
    hb, _ = np.histogram(lam[1:], bins, weights=w[1:]); ha, _ = np.histogram(lam[1:], bins, weights=(w * a2 / p)[1:])
    ax[1, c].bar(ctr, hb, width=0.012, color="#9aa4b1", label="excited weight before")
    ax[1, c].bar(ctr, ha, width=0.012, color=BLUE, label="excited weight after (post-selected)")
    ax[1, c].set_yscale("log"); ax[1, c].set_ylim(1e-10, 1); ax[1, c].set_xlabel("scaled energy $(E-E_0)/W$")
    ax[1, c].text(0.98, 0.95, f"ground: {w[0]:.2f} → {1 - inf:.4f}\n1−F = {inf:.1e}", transform=ax[1, c].transAxes, ha="right", va="top")
    for r_ in (0, 1):
        ax[r_, c].axvline(g, color=MUTED, lw=1, ls="--")
    near = lambda v: v[(lam >= g - 1e-12) & (lam <= 2 * g)].sum() / v[1:].sum()
    print(f"{name}: before in [g,2g] {near(w):.2f}, after {near(w * a2):.2f}, mean excited x {w[1:] @ lam[1:] / w[1:].sum():.2f}, 1-F {inf:.2e}, design {k}")
ax[0, 0].set_ylabel("$f^2$"); ax[1, 0].set_ylabel("weight per bin")
h, l = ax[1, 0].get_legend_handles_labels()
h.append(Line2D([], [], color=MUTED, lw=1, ls="--")); l.append("singlet gap Δ")
fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
save(fig, "fig_weights")
print("wrote results/fig_*.pdf/.png")
