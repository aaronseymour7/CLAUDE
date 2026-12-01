"""Exact Baroni QPF (J^2 ladder + designed energy pulses) vs standard QETU across gap sizes, dimerised J1-J2 chain, ED.

    python j1j2/qpf_qetu_gaps.py --N 8 --gap 0.55 --out DIR       # one (N, singlet-gap target); DIR/pt_N8_gap0.55.json

Model, gap axis, trials, Trotter and success rule are those of j1j2/qpf_maps.py (manuscript Section A):
  H = J1 sum_i (1 + (-1)^i delta) S_i.S_{i+1} + J2 sum_i S_i.S_{i+2}, open, J1 = 1, J2 = 0.2411, S^z = 0 sector;
  delta solved per N for singlet-gap targets 0.55 ... 3.2 J1; trial = knob on the exact ground state with
  ground-state weight gamma (staggered Rz knob breaks S^2, singlet SWAP knob keeps it).

Methods (analytic 6-CNOT model for every controlled pulse / query; knob layer counted, ground-state prep not):
  QPF J^2+E     Stetcu-Baroni-Carlson as published: J^2 halving ladder pi/4, pi/8, ... (zero phases), then the
                authors' designed energy block for the scaled singlet gap, T = pi/Delta, (t_i, delta_i) "v3" and
                (t_i) "v4", m = 4..12 by design cost, block repeated R <= 4 times. Run for both knobs (for the
                singlet knob the J^2 stage is a no-op on the state but its gates are still paid).
  QETU          Dong-Lin-Tong control-free QETU (qetu/run.py), eta = 0.1, c = 0.999, on the gap of H that the trial
                sees without any symmetry stage: the lowest excitation in S^z = 0 (global gap).
  QETU tau_max  the same with Kane et al.'s longer query time tau_max (Eq. 17), the referee's "standardised" choice.
                For the singlet knob also on the singlet gap ("QETU tau_max, singlet gap": the trial has no S > 0
                weight, so that is the relevant gap).
  J^2 -> QETU   hybrid (staggered knob only): the QPF J^2 ladder, then QETU tau_max on the singlet gap. Not in either
                paper; it separates the symmetry stage from the energy filter.
Selection: the cheapest settings with 1 - F <= eps at the chosen Trotter steps and one step finer (QPF: each stage;
QETU: steps per query). RUS cost per success = C_attempt / p. QPF also gets the expected cost with early abort
(it measures after every pulse; a failed measurement ends the attempt), which is how the published protocol runs.
AA as in qpf_maps.aa (one ancilla per pulse for QPF, one for QETU).
Times: Hamiltonian evolution time in units of 1/J1 (per ancilla branch); the J^2 stage time is reported separately.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from j1j2 import qpf_maps as qm, trotter  # noqa: E402
from j1j2.route_costs import pick  # noqa: E402
from qetu import run as qetu  # noqa: E402
from qpf import symmetry  # noqa: E402

qm.robust_counts = lambda op, key, t, d, n: (0, 0)          # analytic model only (no transpile)
EPS = (1e-2, 1e-3)
GAMMAS = (0.03, 0.3, 0.9)
KNOBS = ("staggered", "singlet")
QETU_N = [1, 2, 3]
HYB_KJ = (2, 3, 4)
SCHEDS = {"QPF (t_i, δ_i)": "v3", "QPF (t_i)": "v4"}


def nb(op):
    return len(op.pairs)


# ---------------------------------------------------------------- QPF J^2 + E
def qpf(ch, Hs, idx, V0, meta, log):
    N, W = ch.N, ch.W
    Jop = qm.as_sector(trotter.total_spin_sq(N))
    jt = symmetry.j2_ladder(0, N // 2)
    J = qm.Stage(Jop, ("J", N), jt, np.zeros(len(jt)), qm.K_J)
    VJ = [qm._norm(J.apply(V0, gi, idx)) for gi in range(len(J.grid))]
    gs = ch.gap_singlet / W
    rows, cs = [], list(range(V0.shape[1]))
    for sname, method in SCHEDS.items():
        d = pick(gs, method)
        E = qm.Stage(Hs, ("H", N), d["times"], d["phases"], qm.N_E)
        tab = qm.evaluate_energy(E, VJ, ch.g0, idx)
        nJ = len(VJ)
        for c in cs:
            m = meta[c]
            for eps in EPS:
                best = {"rus": None, "aa": None}
                for (gi, gj, R), (inf, P) in tab.items():
                    if not qm.valid(tab, gi, gj, R, c, eps, nJ, True):
                        continue
                    cJ, cE = J.counts(gi), E.counts(gj)
                    p = float(P[c])
                    cx = m["knob_cx"] + cJ["cx_an"] + R * cE["cx_an"]
                    rz = m["knob_rz"] + cJ["rz_an"] + R * cE["rz_an"]
                    n_anc = len(jt) + R * len(d["times"])
                    cand = {"rus": cx / p, "aa": qm.aa(p, cx, rz, N, n_anc)}
                    for proto in ("rus", "aa"):
                        val = cand[proto] if proto == "rus" else cand[proto]["cx"]
                        if best[proto] is not None and val >= best[proto]["cx_per_success"]:
                            continue
                        g = E.grid[gj]
                        best[proto] = dict(gi=gi, gj=gj, R=R, k_J=J.grid[gi]["n_longest"], ns_J=J.grid[gi]["ns"],
                                           n_E=g["n_longest"], ns_E=g["ns"], m_E=len(d["times"]),
                                           times_E_scaled=g["times"], phases_E=d["phases"].tolist(),
                                           infid=float(inf[c]), p=p, cx_attempt=int(cx), rz_attempt=int(rz),
                                           cx_J=cJ["cx_an"], cx_E_block=cE["cx_an"],
                                           time_H=R * cE["time"] / W, time_J=cJ["time"],
                                           trotter_steps=cJ["steps"] + R * cE["steps"],
                                           measurements=len(jt) + R * len(d["times"]), n_anc=n_anc,
                                           cx_per_success=val,
                                           **({k: cand["aa"][k] for k in ("k", "P_aa")} if proto == "aa" else {}))
                for proto, b in best.items():
                    if b is not None and proto == "rus":
                        b.update(early_abort(J, E, b, V0[:, c], idx, m["knob_cx"], W))
                    rows.append(dict(m, eps=eps, method="QPF J2+E", schedule=sname, protocol=proto,
                                     gap_design=ch.gap_singlet, reached=b is not None, **(b or {})))
        log(f"    QPF {sname} done")
    return rows


def early_abort(J, E, b, v, idx, knob_cx, W):
    """Expected CNOTs and H-time per success when each pulse is measured and a failure ends the attempt."""
    gJ, gE = J.grid[b["gi"]], E.grid[b["gj"]]
    pulses = [(J.op, t, 0.0, n, 0.0) for t, n in zip(gJ["times"], gJ["ns"])]
    pulses += [(E.op, t, ph, n, abs(t) / W) for _ in range(b["R"])
               for t, ph, n in zip(gE["times"], E.phases, gE["ns"])]
    P, cx_exp, t_exp, v = 1.0, float(knob_cx), 0.0, v.copy()
    for op, t, ph, n, th in pulses:
        cx_exp += P * 6 * ((2 * nb(op) - 2) * n + 1)
        t_exp += P * th
        v = trotter.pulse(op, idx, v, t, ph, n, qm.ORDER)
        P = float(np.vdot(v, v).real)
    return dict(cx_per_success_abort=cx_exp / P, time_H_per_success_abort=t_exp / P, p_check=P)


# ---------------------------------------------------------------- QETU
def qetu_scan(Hs, idx, V, g0, gap_s, log, dmax=1200, tag="", k=1.0):
    """tab[(d, n)] = (1 - F, p) per column. d is screened at n = 3 by doubling + bisection per (column, eps), then a
    window above the largest screened d is filled in at every n."""
    perms = Hs.perms(idx)
    cache = {}

    def ev(d, n):
        if (d, n) not in cache:
            vph = qetu.design(gap_s, d, k)[0]
            X = qetu.run(Hs, perms, vph, V, n, k=k)
            p = np.sum(abs(X) ** 2, axis=0)
            cache[(d, n)] = (1 - abs(g0.conj() @ X) ** 2 / p, p)
        return cache[(d, n)]

    nc = V.shape[1]
    dmin = {}
    for eps in EPS:
        ok = lambda d: ev(d, 3)[0] <= eps
        lo, hi = 0, 4
        while not np.all(ok(hi)) and hi < dmax:
            lo, hi = hi, min(2 * hi, dmax)
        # per column: smallest even d in (lo, hi] that passes, scanning down from hi by bisection on the column max
        for c in range(nc):
            if not ok(hi)[c]:
                dmin[(c, eps)] = None
                continue
            a, z = 0, hi
            while z - a > 2:
                mid = (a + z) // 4 * 2
                if mid <= a:
                    break
                a, z = (a, mid) if ev(mid, 3)[0][c] <= eps else (mid, z)
            dmin[(c, eps)] = z
    found = [x for x in dmin.values() if x]
    tab = {}
    if found:
        ds = sorted({d for x in found for d in range(max(2, x - 4), x + 14, 2)})
        for d in ds:
            for n in QETU_N:
                tab[(d, n)] = ev(d, n)
    log(f"    QETU{tag} gap={gap_s:.4f} dmin={sorted(set(found)) if found else None} evals={len(cache)}")
    return tab, dmin


def qetu_select(tab, c, eps, cx0, N, W, B, extra=None, k=1.0):
    best = {"rus": None, "aa": None}
    for (d, n), (inf, P) in tab.items():
        if inf[c] > eps or (d, n + 1) not in tab or tab[(d, n + 1)][0][c] > eps:
            continue
        cxq, rzq = qetu.query_counts(B, n)
        p = float(P[c])
        cx = cx0 + d * cxq
        rz = d * rzq + (d + 1)
        cand = {"rus": cx / p, "aa": qm.aa(p, cx, rz, N, 1)}
        for proto in best:
            val = cand[proto] if proto == "rus" else cand[proto]["cx"]
            if best[proto] is not None and val >= best[proto]["cx_per_success"]:
                continue
            best[proto] = dict(d=d, n_per_query=n, infid=float(inf[c]), p=p, cx_attempt=int(cx),
                               cx_per_success=val, time_H=d * k * qetu.TAU / W, tau_factor=k, trotter_steps=d * n, measurements=1,
                               queries=d, **({k: cand["aa"][k] for k in ("k", "P_aa")} if proto == "aa" else {}),
                               **(extra or {}))
    return best


def run_point(N, delta, idx, S2, log=print):
    t0 = time.time()
    ch = qm.Chain(N, delta, idx, S2).spectrum()
    W = ch.W
    res = dict(N=N, delta=delta, E0=ch.E0, Emax=ch.Emax, W=W, gap_singlet=ch.gap_singlet, gap_global=ch.gap_global,
               rows=[], qetu_designs={})
    cols, meta = [], []
    for kn in KNOBS:
        f, hi = qm.knob_fn(kn, N, idx, ch.g0)
        for gt in GAMMAS:
            e = qm.eps_for(f, ch.g0, gt, hi)
            if e is None:
                continue
            v = f(e)
            kc = qm.knob_counts(kn, N, e)
            meta.append(dict(knob=kn, gamma_target=gt, gamma=float(abs(np.vdot(ch.g0, v)) ** 2), eps_knob=e,
                             S2_expect=float(np.real(np.vdot(v, S2 @ v))), knob_cx=kc[0], knob_rz=kc[1]))
            cols.append(v)
    V0 = np.stack(cols, axis=1)
    Hs = qm.SectorSwapSum(N, ch.Hop.pairs, ch.Hop.weights / W, (ch.Hop.const - ch.E0) / W)
    B = nb(Hs)
    log(f"  N={N} delta={delta:+.4f} gaps s={ch.gap_singlet:.3f} g={ch.gap_global:.3f} W={W:.2f}")
    res["rows"] += qpf(ch, Hs, idx, V0, meta, log)
    # standard QETU: global gap, every trial; singlet gap, singlet-knob trials
    allc = list(range(len(meta)))
    sing = [c for c, m in enumerate(meta) if m["knob"] == "singlet"]
    variants = [("QETU", ch.gap_global, allc, False), ("QETU tau_max", ch.gap_global, allc, True),
                ("QETU tau_max, singlet gap", ch.gap_singlet, sing, True)]
    for label, gap, cs, tm in variants:
        if not cs:
            continue
        k = qetu.tau_max_factor(gap / W) if tm else 1.0
        tab, _ = qetu_scan(Hs, idx, V0[:, cs], ch.g0, gap / W, log, tag=f" [{label}]", k=k)
        for cl, c in enumerate(cs):
            for eps in EPS:
                best = qetu_select(tab, cl, eps, meta[c]["knob_cx"], N, W, B, k=k)
                for proto, b in best.items():
                    res["rows"].append(dict(meta[c], eps=eps, method=label, schedule="QETU", protocol=proto,
                                            gap_design=gap, reached=b is not None, **(b or {})))
    # hybrid J^2 ladder -> QETU (singlet gap), staggered knob
    cs = [c for c, m in enumerate(meta) if m["knob"] == "staggered"]
    if cs:
        Jop = qm.as_sector(trotter.total_spin_sq(N))
        jt = symmetry.j2_ladder(0, N // 2)
        J = qm.Stage(Jop, ("J", N), jt, np.zeros(len(jt)), qm.K_J)
        # J^2 Trotter grid points k_J in HYB_KJ; valid = QETU valid at k_J and at the next finer k_J
        gis = [i for i, g in enumerate(J.grid) if g["n_longest"] in HYB_KJ]
        tabs = {}
        kS = qetu.tau_max_factor(ch.gap_singlet / W)
        for gi in gis + [gis[-1] + 1]:
            X, q = qm._norm(J.apply(V0[:, cs], gi, idx))
            tabs[gi] = (qetu_scan(Hs, idx, X, ch.g0, ch.gap_singlet / W, log, k=kS,
                                  tag=f" [J2(k={J.grid[gi]['n_longest']}) -> singlet]")[0], q)
        for cl, c in enumerate(cs):
            for eps in EPS:
                best = {"rus": None, "aa": None}
                for gi in gis:
                    tab, q = tabs[gi]
                    nxt = tabs[gi + 1][0]
                    cJ = J.counts(gi)
                    sub = {k: v for k, v in tab.items() if k in nxt and nxt[k][0][cl] <= eps}
                    pJ = float(q[cl])
                    cand = qetu_select(sub, cl, eps, meta[c]["knob_cx"] + cJ["cx_an"], N, W, B,
                                       extra=dict(k_J=J.grid[gi]["n_longest"], time_J=cJ["time"], p_J=pJ), k=kS)
                    for proto, b in cand.items():
                        if b is None:
                            continue
                        b["p"] *= pJ
                        b["measurements"] = 1 + len(jt)
                        if proto == "rus":
                            b["cx_per_success"] = b["cx_attempt"] / b["p"]
                        else:
                            a = qm.aa(b["p"], b["cx_attempt"], 0, N, 1 + len(jt))
                            b.update(k=a["k"], P_aa=a["P_aa"], cx_per_success=a["cx"])
                        if best[proto] is None or b["cx_per_success"] < best[proto]["cx_per_success"]:
                            best[proto] = b
                for proto, b in best.items():
                    res["rows"].append(dict(meta[c], eps=eps, method="J2 ladder -> QETU tau_max (singlet gap)",
                                            schedule="QETU", protocol=proto, gap_design=ch.gap_singlet,
                                            reached=b is not None, **(b or {})))
    res["qetu_tmin"] = {f"{g}|{d}|{k}": v[2] for (g, d, k), v in qetu._PH.items()}
    res["seconds"] = time.time() - t0
    log(f"  N={N} delta={delta:+.4f} done [{res['seconds']:.0f} s]")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--gap", type=float, required=True)
    ap.add_argument("--grid", default=os.path.join(HERE, "results", "qpf_maps"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "qpf_qetu_gaps"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    delta = qm.grid(a.N, [a.gap], a.grid)[a.gap]
    idx = qm.sector(a.N)
    S2 = qm.matrix(qm.as_sector(trotter.total_spin_sq(a.N)), idx)
    r = run_point(a.N, delta, idx, S2, log=lambda s: print(s, flush=True))
    r.update(gap_target=a.gap, J2=qm.J2, eps_list=list(EPS), eta=qetu.ETA, c=qetu.C)
    path = os.path.join(a.out, f"pt_N{a.N}_gap{a.gap:g}.json")
    json.dump(qm._clean(r), open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
