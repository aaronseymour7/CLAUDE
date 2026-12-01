"""CSV, ratios, fits and figures for qpf_qetu_gaps.py.

    python j1j2/qpf_qetu_gaps_analyze.py --res results/qpf_qetu_gaps --out OUTDIR
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEEP = ["N", "gap_target", "delta", "gap_singlet", "gap_global", "W", "knob", "gamma_target", "gamma", "eps", "method",
        "schedule", "protocol", "reached", "p", "infid", "cx_attempt", "cx_per_success", "cx_per_success_abort",
        "time_H", "time_H_per_success", "time_H_per_success_abort", "time_J", "trotter_steps", "measurements",
        "d", "n_per_query", "R", "m_E", "n_E", "k_J", "p_J", "k", "P_aa", "knob_cx"]
COL = {"QPF J2+E": "#257de0", "QPF J2+E, early abort": "#6a4ce2", "QETU": "#f2a600", "QETU tau_max": "#f47230",
       "QETU tau_max, singlet gap": "#ee7fac", "J2 ladder -> QETU tau_max (singlet gap)": "#00b894"}


def load(res):
    rows = []
    for f in sorted(glob.glob(os.path.join(res, "pt_N*_gap*.json"))):
        r = json.load(open(f))
        for x in r["rows"]:
            rows.append(dict(N=r["N"], gap_target=r["gap_target"], delta=r["delta"], gap_singlet=r["gap_singlet"],
                             gap_global=r["gap_global"], W=r["W"], **x))
    d = pd.DataFrame(rows)
    d["time_H_per_success"] = d["time_H"] / d["p"]
    return d[[c for c in KEEP if c in d.columns]]


def best_table(d):
    """One row per (point, method) with the cheapest schedule (RUS). QPF also as 'QPF J2+E, early abort'."""
    key = ["N", "gap_target", "knob", "gamma_target", "eps"]
    r = d[(d.protocol == "rus") & d.reached]
    out = []
    for _, g in r.groupby(key + ["method"]):
        b = g.loc[g.cx_per_success.idxmin()]
        out.append(b)
        if b["method"] == "QPF J2+E":
            a = g.loc[g.cx_per_success_abort.idxmin()].copy()
            a["method"] = "QPF J2+E, early abort"
            a["cx_per_success"] = a["cx_per_success_abort"]
            a["time_H_per_success"] = a["time_H_per_success_abort"]
            out.append(a)
    return pd.DataFrame(out).reset_index(drop=True)


def fits(b):
    """ln C = c + a ln(W / Delta_singlet) per method, knob, gamma, eps, N (C = CNOT or H-time per success)."""
    out = []
    for (m, kn, gm, e, N), g in b.groupby(["method", "knob", "gamma_target", "eps", "N"]):
        if len(g) < 4:
            continue
        x = np.log(g.W / g.gap_singlet)
        for y, name in ((g.cx_per_success, "cx_per_success"), (g.time_H_per_success, "time_H_per_success"),
                        (g.cx_attempt, "cx_attempt")):
            a, c = np.polyfit(x, np.log(y), 1)
            out.append(dict(method=m, knob=kn, gamma_target=gm, eps=e, N=N, quantity=name, a_gap=a, n_pts=len(g)))
    return pd.DataFrame(out)


def fig_cost(b, q, ylabel, path, eps, methods):
    gms = sorted(b.gamma_target.unique())
    fig, ax = plt.subplots(2, len(gms), figsize=(4.2 * len(gms), 7.2), sharex=True, squeeze=False)
    Ns = sorted(b.N.unique())
    alpha = {N: 0.35 + 0.65 * i / max(1, len(Ns) - 1) for i, N in enumerate(Ns)}
    for i, kn in enumerate(("staggered", "singlet")):
        for j, gm in enumerate(gms):
            a = ax[i, j]
            s = b[(b.knob == kn) & (b.gamma_target == gm) & (b.eps == eps)]
            for m in methods:
                for N in Ns:
                    g = s[(s.method == m) & (s.N == N)].sort_values("gap_singlet")
                    if len(g):
                        a.plot(g.gap_singlet, g[q], "-o", color=COL[m], alpha=alpha[N], lw=1.6, ms=3.5,
                               label=m if N == Ns[-1] else None)
            a.set_xscale("log"); a.set_yscale("log")
            a.set_title(f"{kn} knob, γ = {gm}", fontsize=10)
            a.grid(alpha=0.25, which="both", lw=0.5)
            if j == 0:
                a.set_ylabel(ylabel)
            if i == 1:
                a.set_xlabel("singlet gap Δ_s (units of J1)")
    h, l = [], []
    for a in ax.flat:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=9, frameon=False)
    fig.text(0.5, 0.005, f"1 − F ≤ {eps:g}, RUS. Faint → dark: N = {', '.join(map(str, Ns))}.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ratio(rt, path, col, ylabel, ref):
    gms = sorted(rt.gamma_target.unique())
    fig, ax = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    Ns = sorted(rt.N.unique())
    cmap = plt.get_cmap("Blues")
    for i, kn in enumerate(("staggered", "singlet")):
        for j, e in enumerate((1e-2, 1e-3)):
            a = ax[i, j]
            s = rt[(rt.knob == kn) & (rt.eps == e)]
            for k, gm in enumerate(gms):
                for N in Ns:
                    g = s[(s.gamma_target == gm) & (s.N == N)].sort_values("gap_singlet")
                    if len(g):
                        a.plot(g.gap_singlet, g[col], ["-o", "--s", ":^"][k % 3],
                               color=cmap(0.35 + 0.65 * Ns.index(N) / max(1, len(Ns) - 1)), ms=3.5, lw=1.4,
                               label=f"γ = {gm}" if N == Ns[-1] else None)
            a.axhline(1, color="0.4", lw=0.8)
            a.set_xscale("log"); a.set_yscale("log")
            a.set_title(f"{kn} knob, 1 − F ≤ {e:g}", fontsize=10)
            a.grid(alpha=0.25, which="both", lw=0.5)
            if j == 0:
                a.set_ylabel(ylabel)
            if i == 1:
                a.set_xlabel("singlet gap Δ_s (units of J1)")
            a.legend(fontsize=8, frameon=False)
    fig.text(0.5, 0.005, f"Above 1: {ref} is cheaper. Light → dark blue: N = {', '.join(map(str, Ns))}.", ha="center",
             fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.res)
    d.to_csv(os.path.join(a.out, "points_all.csv"), index=False)
    b = best_table(d)
    b.to_csv(os.path.join(a.out, "points_best.csv"), index=False)
    # ratios QETU / QPF
    key = ["N", "gap_target", "gap_singlet", "gap_global", "W", "knob", "gamma_target", "eps"]
    w = b.pivot_table(index=key, columns="method", values="cx_per_success").reset_index()
    t = b.pivot_table(index=key, columns="method", values="time_H_per_success").reset_index()
    rt = w[key].copy()
    for q, src in (("cx", w), ("time", t)):
        for qe in ("QETU", "QETU tau_max"):
            rt[f"{q}_{qe.replace(' ', '_')}_over_QPF"] = src[qe] / src["QPF J2+E"]
            rt[f"{q}_{qe.replace(' ', '_')}_over_QPFabort"] = src[qe] / src["QPF J2+E, early abort"]
        rt[f"{q}_bestQETU_over_QPF"] = src[[c for c in src.columns if "QETU" in c]].min(axis=1) / src["QPF J2+E"]
    for c in [c for c in w.columns if c not in key]:
        rt[f"cx[{c}]"] = w[c]
        rt[f"time[{c}]"] = t[c]
    rt.to_csv(os.path.join(a.out, "ratios.csv"), index=False)
    f = fits(b)
    f.to_csv(os.path.join(a.out, "gap_exponents.csv"), index=False)
    main_m = ["QPF J2+E", "QPF J2+E, early abort", "QETU", "QETU tau_max"]
    for e in (1e-2, 1e-3):
        fig_cost(b, "cx_per_success", "CNOT per success", os.path.join(a.out, f"fig_cnot_vs_gap_eps{e:g}.png"), e,
                 main_m + ["QETU tau_max, singlet gap"])
        fig_cost(b, "time_H_per_success", "H evolution time per success (1/J1)",
                 os.path.join(a.out, f"fig_time_vs_gap_eps{e:g}.png"), e, main_m + ["QETU tau_max, singlet gap"])
        fig_cost(b, "cx_attempt", "CNOT per attempt (circuit size)",
                 os.path.join(a.out, f"fig_cnot_attempt_vs_gap_eps{e:g}.png"), e, ["QPF J2+E"] + main_m[2:] +
                 ["QETU tau_max, singlet gap", "J2 ladder -> QETU tau_max (singlet gap)"])
    fig_ratio(rt, os.path.join(a.out, "fig_ratio_cnot.png"), "cx_QETU_tau_max_over_QPF", "QETU τmax / QPF J²+E, CNOT per success",
              "QPF")
    fig_ratio(rt, os.path.join(a.out, "fig_ratio_time.png"), "time_QETU_tau_max_over_QPF",
              "QETU τmax / QPF J²+E, H-time per success", "QPF")
    cols = [c for c in rt.columns if c.endswith("_over_QPF") or c.endswith("_over_QPFabort")]
    print(rt.groupby(["knob", "eps"])[cols].median().round(2).T)


if __name__ == "__main__":
    main()
