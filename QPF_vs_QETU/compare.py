"""QPF (J^2 ladder + designed energy pulses) vs QETU on the dimerised J1-J2 chain, exact diagonalisation.

    python compare.py                       # N = 8, 10, 12; writes results.csv and fig_compare.png
    python compare.py --N 8 --gaps 0.55 3.2 --gammas 0.3

Gap axis: delta is solved per N so that the singlet gap E1(S=0) - E0 hits each target (J1 units).
Trials: knob on the exact ground state with weight gamma (staggered: breaks S^2; singlet: keeps it).
Both methods use the same oracle (exp(-i t Hs (x) Z_a), second-order Trotter, 6 CNOT per controlled SWAP block),
exact E0, Emax and gaps, and the same rule: 1 - F <= eps at the chosen Trotter steps and one step finer.
  QPF        J^2 ladder, then the best of the v3 (t, delta) and v4 (t) designs on the singlet gap, block repeated
             R <= 4 times. Cost per success: full attempt / p, and with early abort (it measures after every pulse).
  QETU       designed on the global gap (no symmetry stage); "QETU (DLT)": tau = (pi - 2 eta)/2;
             "QETU tau_max": Kane et al. query time. Cost per success: attempt / p (one measurement at the end).
             Sensitivity row "QETU tau_max, singlet gap": singlet-knob trials only (no S > 0 weight to filter).
Times are Hamiltonian evolution times in 1/J1; the J^2 stage is not H-time.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "QPF"), os.path.join(HERE, "QETU")]
import chain  # noqa: E402
import qetu  # noqa: E402
import qpf  # noqa: E402

KJ = [1, 2, 3, 4, 6]                       # Trotter steps of the longest J^2 pulse
NE = [1, 2, 3, 4, 6, 8, 12, 16]            # Trotter steps of the longest energy pulse
RMAX = 4
NQ = [1, 2, 3]                             # Trotter steps per QETU query


def run_qpf(sp, J2, V0, cx0, N, eps_list):
    jt = qpf.j2_ladder(N)
    gs = sp.gap_singlet / sp.W
    rows = []
    for method in ("v3", "v4"):
        E = qpf.best_design(gs, method)
        tab = {}
        for a, kJ in enumerate(KJ):
            sJ = qpf.stage(J2, jt, np.zeros(len(jt)), kJ, False)
            VJ, PJ = qpf.apply(sJ, V0)
            for b, nE in enumerate(NE):
                sE = qpf.stage(sp.Hs, E["times"], E["phases"], nE, True)
                V, seq, P = VJ, list(sJ), list(PJ)
                for R in range(1, RMAX + 1):
                    V, Pn = qpf.apply(sE, V)
                    seq += sE; P += Pn
                    p = P[-1]
                    inf = 1 - abs(sp.g0.conj() @ V) ** 2 / p
                    tab[(a, b, R)] = (inf, p, qpf.costs(seq, np.array(P), sp.W, cx0))
        for c in range(V0.shape[1]):
            for eps in eps_list:
                ok = lambda k: k in tab and tab[k][0][c] <= eps
                cand = [(k, v) for k, v in tab.items()
                        if ok(k) and ok((k[0] + 1, k[1], k[2])) and ok((k[0], k[1] + 1, k[2]))]
                for key, label in (("cx_attempt", "QPF J2+E"), ("cx_abort", "QPF J2+E, early abort")):
                    if not cand:
                        rows.append(dict(col=c, eps=eps, method=label, design=method))
                        continue
                    (a, b, R), (inf, p, co) = min(cand, key=lambda kv: kv[1][2][key][c] / kv[1][1][c])
                    t = (co["time"] if key == "cx_attempt" else co["time_abort"])[c]
                    rows.append(dict(col=c, eps=eps, method=label, design=method, k_J=KJ[a], n_E=NE[b], R=R,
                                     m=E["m"], infid=inf[c], p=p[c], cx_per_success=co[key][c] / p[c], time_per_success=t / p[c]))
    return rows


def run_qetu(sp, V0, cx0, eps_list, tau_max, dmax=600, singlet=False):
    gap = (sp.gap_singlet if singlet else sp.gap_global) / sp.W
    k = qetu.k_tau_max(gap) if tau_max else 1.0
    label = ("QETU tau_max" if tau_max else "QETU (DLT)") + (", singlet gap" if singlet else "")
    tab, d, stop = {}, 0, None
    while d < dmax and (stop is None or d < stop):
        d += 2
        vph, _, resid = qetu.build(gap, d, k)
        for n in NQ:
            X = qetu.run(sp.Hs, V0, vph, n, k)
            p = np.sum(abs(X) ** 2, axis=0)
            tab[(d, n)] = (1 - abs(sp.g0.conj() @ X) ** 2 / p, p, resid)
        if stop is None and np.all(tab[(d, NQ[-1])][0] <= min(eps_list)):
            stop = d + 12                                        # a few degrees past the first passing one
    rows = []
    for c in range(V0.shape[1]):
        for eps in eps_list:
            best = None
            for (dd, n), (inf, p, resid) in tab.items():
                if inf[c] > eps or (dd, n + 1) not in tab or tab[(dd, n + 1)][0][c] > eps:
                    continue
                co = qetu.cost(sp.Hs, dd, n, k, sp.W, cx0[c])
                if best is None or co["cx_attempt"] / p[c] < best["cx_per_success"]:
                    best = dict(col=c, eps=eps, method=label, d=dd, n_q=n, infid=inf[c], p=p[c],
                                cx_per_success=co["cx_attempt"] / p[c], time_per_success=co["time"] / p[c],
                                qsp_resid=resid)
            rows.append(best or dict(col=c, eps=eps, method=label))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[8, 10, 12])
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.55, 0.8, 1.15, 1.65, 2.35, 3.2])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.03, 0.3, 0.9])
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-2, 1e-3])
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    rows = []
    for N in a.N:
        idx = chain.sector(N)
        J2 = chain.total_spin_sq(N, idx)
        S2 = J2.matrix()
        for gt in a.gaps:
            delta = chain.delta_for_singlet_gap(N, gt, idx, S2)
            if delta is None:
                continue
            sp = chain.Spectrum(N, delta, idx, S2)
            cols, meta = [], []
            for knob in ("staggered", "singlet"):
                for g in a.gammas:
                    t = chain.trial(knob, N, idx, sp.g0, g)
                    if t is not None:
                        cols.append(t[0]); meta.append(dict(knob=knob, gamma=g, knob_cx=t[1]))
            V0 = np.stack(cols, axis=1)
            cx0 = np.array([m["knob_cx"] for m in meta])
            out = run_qpf(sp, J2, V0, 0, N, a.eps)
            for r in out:                                        # knob CNOTs are paid on every attempt
                if "p" in r:
                    r["cx_per_success"] += cx0[r["col"]] / r["p"]
            out += run_qetu(sp, V0, cx0, a.eps, False) + run_qetu(sp, V0, cx0, a.eps, True)
            rows += [dict(N=N, delta=delta, gap_singlet=sp.gap_singlet, gap_global=sp.gap_global, W=sp.W,
                          **meta[r["col"]], **{k: v for k, v in r.items() if k != "col"}) for r in out]
            # sensitivity (referee item l): QETU told the singlet gap, for the S^2-preserving trials only
            cs = [c for c, m in enumerate(meta) if m["knob"] == "singlet"]
            if cs:
                out = run_qetu(sp, V0[:, cs], cx0[cs], a.eps, True, singlet=True)
                rows += [dict(N=N, delta=delta, gap_singlet=sp.gap_singlet, gap_global=sp.gap_global, W=sp.W,
                              **meta[cs[r["col"]]], **{k: v for k, v in r.items() if k != "col"}) for r in out]
            print(f"N={N} singlet gap {gt}: done", flush=True)
    df = pd.DataFrame(rows)
    qp = df[df.method.str.startswith("QPF")].sort_values("cx_per_success").groupby(
        ["N", "gap_singlet", "knob", "gamma", "eps", "method"]).head(1)
    df = pd.concat([qp, df[df.method.str.startswith("QETU")]]).sort_values(["N", "gap_singlet", "knob", "gamma", "eps"])
    df.to_csv(os.path.join(a.out, "results.csv"), index=False)
    plot(df, os.path.join(a.out, "fig_compare.png"))


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"QPF J2+E": "#257de0", "QPF J2+E, early abort": "#6a4ce2", "QETU (DLT)": "#f2a600",
           "QETU tau_max": "#f47230", "QETU tau_max, singlet gap": "#ee7fac"}
    gms = sorted(df.gamma.unique())
    fig, ax = plt.subplots(2, len(gms), figsize=(4 * len(gms), 6.5), squeeze=False, sharex=True)
    s = df[df.eps == df.eps.max()]
    for i, knob in enumerate(("staggered", "singlet")):
        for j, g in enumerate(gms):
            x = ax[i, j]
            for m, c in col.items():
                for N in sorted(s.N.unique()):
                    q = s[(s.knob == knob) & (s.gamma == g) & (s.method == m) & (s.N == N)].sort_values("gap_singlet")
                    x.plot(q.gap_singlet, q.cx_per_success, "-o", color=c, ms=3,
                           alpha=0.4 + 0.6 * N / s.N.max(), label=m if N == s.N.max() else None)
            x.set_xscale("log"); x.set_yscale("log"); x.grid(alpha=0.25, which="both", lw=0.5)
            x.set_title(f"{knob} knob, γ = {g}", fontsize=10)
            if i == 1:
                x.set_xlabel("singlet gap (J1)")
            if j == 0:
                x.set_ylabel("CNOT per success")
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"1 − F ≤ {s.eps.max():g}; darker = larger N", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
