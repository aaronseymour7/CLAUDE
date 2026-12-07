"""Where the trial weight lies before and after the minimax filter (exact evolution), one (N, gap) point,
brick-layer trial vs imaginary-time trial at the same overlap.
    python j1j2/lever_weight_fig.py SPEC.npz BANK.json GAMMA EPS OUT.pdf"""
import json, sys, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from j1j2 import qpf_maps as qm, trotter
from j1j2.lever_trials import dimer

spec, bankf, G, EPS, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
S = np.load(spec); N = int(S["N"]); delta = float(S["delta"]); W = float(S["W"])
idx = qm.sector(N); ch = qm.Chain(N, delta, idx); Hd = ch.H.toarray()
S2 = qm.matrix(qm.as_sector(trotter.total_spin_sq(N)), idx).toarray()
w_, V = np.linalg.eigh(Hd + 1e-7 * S2); E = np.real(np.einsum("in,ij,jn->n", V.conj(), Hd, V)); o = np.argsort(E); E, V = E[o], V[:, o]
lam = (E - E[0]) / W; g = float(S["gap_singlet"]) / W
meta = json.loads(str(S["meta"]))
brick = [w for m, w in zip(meta, S["trials"]) if m["knob"] == "singlet" and abs(m["gamma_target"] - G) < 1e-9][0]
dw = dimer(N, delta, idx, wrong=True); w0 = np.abs(V.conj().T @ dw) ** 2; w0 /= w0.sum()
lo, hi = 0.0, 400.0
for _ in range(100):
    b = 0.5 * (lo + hi); ww = w0 * np.exp(-2 * b * (E - E[0])); ww /= ww.sum(); lo, hi = (b, hi) if ww[0] < G else (lo, b)
ite = ww
bank = {k: v for k, v in json.load(open(bankf))["bank"].items() if k.startswith("mm_nocap_c")}
F = {k: np.prod(np.cos(np.outer(lam, d["times"])), axis=1) for k, d in bank.items()}

def best(w):
    b = None
    for k, d in bank.items():
        for R in range(1, 9):
            a2 = F[k] ** (2 * R); p = w @ a2; inf = 1 - w[0] * a2[0] / p
            if inf <= EPS:
                if b is None or R * d["T"] / p < b[0]: b = (R * d["T"] / p, k, R, a2, p, inf)
                break
    return b

INK, MUTED = "#1f2328", "#6e7781"; C0, C1 = "#9aa4b1", "#2a6fdb"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED})
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]), constrained_layout=True)
bins = np.linspace(0, 1, 61); ctr = 0.5 * (bins[1:] + bins[:-1])
for c, (name, w) in enumerate([("brick-layer trial", brick), ("imaginary-time trial", ite)]):
    T, k, R, a2, p, inf = best(w)
    xx = np.linspace(0, 1, 4000); fx = np.prod(np.cos(np.outer(xx, bank[k]["times"])), axis=1) ** (2 * R)
    ax[0, c].semilogy(xx, np.maximum(fx, 1e-16), color=INK, lw=1)
    ax[0, c].axvspan(0, g, color="#e7f1fb", lw=0); ax[0, c].set_ylim(1e-12, 2)
    ax[0, c].set_title(f"{name}, γ = {w[0]:.2f}: filter $f^2$ ({k.split('_')[-1]}, R = {R})", loc="left", fontsize=8, color=INK)
    after = w * a2 / p
    hb, _ = np.histogram(lam[1:], bins, weights=w[1:]); ha, _ = np.histogram(lam[1:], bins, weights=after[1:])
    ax[1, c].bar(ctr, np.maximum(hb, 1e-20), width=0.8 / 60, color=C0, label="excited weight before")
    ax[1, c].bar(ctr, np.maximum(ha, 1e-20), width=0.45 / 60, color=C1, label="excited weight after (post-selected)")
    ax[1, c].axvspan(0, g, color="#e7f1fb", lw=0)
    for r_ in (0, 1):
        ax[r_, c].axvline(g, color="#d9822b", lw=1, ls="--")
    ax[1, c].text(g - 0.006, 3e-9, "singlet gap Δ", rotation=90, ha="right", va="bottom", color="#b0651d", fontsize=7)
    ax[1, c].set_yscale("log"); ax[1, c].set_ylim(1e-10, 1); ax[1, c].set_xlabel("scaled energy $(E-E_0)/W$")
    edge = (lam > 0) & (lam < 2 * g)
    print(name, "gamma", w[0], "design", k, R, "p", p, "infid", inf,
          "| before: excited weight in [g,2g] %.3f, mean lambda %.3f" % (w[edge].sum() / w[1:].sum(), (w[1:] @ lam[1:]) / w[1:].sum()),
          "| after: residual in [g,2g] %.3f" % (after[edge].sum() / after[1:].sum()))
    ax[1, c].text(0.98, 0.95, f"ground: {w[0]:.2f} → {after[0]:.4f}\n1−F = {inf:.1e}", transform=ax[1, c].transAxes,
                  ha="right", va="top", color=INK)
ax[0, 0].set_ylabel("$f^2$"); ax[1, 0].set_ylabel("weight per bin"); h, l = ax[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=150)
