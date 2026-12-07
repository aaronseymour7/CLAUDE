"""Extend the lever grid in gap: new dimerisations delta for N = 8-14, then designs for their scaled gaps.

    python j1j2/lever_extend.py points OUTDIR          # solve delta, knob angles -> OUTDIR/raw_ext/pt_N{N}_{label}.json
    python j1j2/lever_extend.py bank OUTDIR [--procs 4] # minimax v5 designs (no cap, c grid) -> OUTDIR/bank/

Targets (units of J1):
  singlet gap 0.4 (right of the singlet-gap minimum; reachable for N >= 12) and 3.5 (delta ~ 0.93)
  global gap 0.01, 0.03, 0.1 on the delta < 0 branch. Here the open chain's weak end bonds leave nearly free edge
  spins, and the lowest triplet (global gap) closes fast while the singlet gap stays at 0.5-1 J1.
Only the baseline family (minimax, no cap, c in C_EXT) is designed for the new gaps; small scaled gaps (< 0.02) use a
reduced search (m = 10, 12 for c <= 1 and 12, 14 above, 3 random starts, and pulses are dropped only below 0.05 in absolute
scaled time: the default relative cut 1e-3 T would drop the short pulses that suppress E ~ 1 when T is large), because the full search takes minutes per design there.
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from j1j2 import qpf_maps as qm, trotter  # noqa: E402

SINGLET = (0.4, 3.5)
GLOBAL = (0.01, 0.03, 0.1)
GAMMAS = (0.01, 0.03, 0.1, 0.3, 0.6, 0.9)
C_EXT = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
C_SMALL = (0.75, 1.0, 1.5, 2.0)                       # scaled gap < 0.02: fewer c, R up to 8 makes up the rest


def gaps(N, d, idx, S2):
    c = qm.Chain(N, d, idx, S2).spectrum()
    return c


def solve(N, idx, S2):
    out = []
    f_s = lambda d: gaps(N, d, idx, S2).gap_singlet
    f_g = lambda d: gaps(N, d, idx, S2).gap_global
    ds = np.linspace(-0.15, 1.0, 24)
    gs = np.array([f_s(d) for d in ds])
    i0 = int(np.argmin(gs))
    for t in SINGLET:
        k = [j for j in range(i0, len(ds) - 1) if (gs[j] - t) * (gs[j + 1] - t) <= 0]
        if k:
            out.append((f"singlet{t}", brentq(lambda d: f_s(d) - t, ds[k[0]], ds[k[0] + 1], xtol=1e-7)))
    dn = np.linspace(-0.45, 0.0, 19)
    gg = np.array([f_g(d) for d in dn])
    for t in GLOBAL:
        k = [j for j in range(len(dn) - 1) if (gg[j] - t) * (gg[j + 1] - t) <= 0]
        if k:
            out.append((f"global{t}", brentq(lambda d: f_g(d) - t, dn[k[-1]], dn[k[-1] + 1], xtol=1e-9)))
    return out


def points(OUT):
    os.makedirs(f"{OUT}/raw_ext", exist_ok=True)
    for N in (8, 10, 12, 14):
        idx = qm.sector(N)
        S2 = qm.matrix(qm.as_sector(trotter.total_spin_sq(N)), idx)
        for lab, d in solve(N, idx, S2):
            ch = gaps(N, d, idx, S2)
            trials = []
            for kn in ("staggered", "singlet"):
                f, hi = qm.knob_fn(kn, N, idx, ch.g0)
                for gt in GAMMAS:
                    e = qm.eps_for(f, ch.g0, gt, hi)
                    trials.append(dict(knob=kn, gamma_target=gt, reached=e is not None, eps_knob=e))
            rec = dict(N=N, delta=d, gap_target=lab, W=ch.W, E0=ch.E0, gap_singlet=ch.gap_singlet,
                       gap_global=ch.gap_global, gap_singlet_scaled=ch.gap_singlet / ch.W,
                       gap_global_scaled=ch.gap_global / ch.W, trials=trials)
            json.dump(rec, open(f"{OUT}/raw_ext/pt_N{N}_{lab}.json", "w"))
            print(N, lab, round(d, 5), round(ch.gap_singlet, 4), round(ch.gap_global, 5), round(ch.W, 3), flush=True)


def bank_job(job):
    from qpf.design_plus import design, max_leak, _solve, _starts, BETAS, log_f2
    fn, g = job
    if os.path.exists(fn):
        return fn
    bank = {}
    for c in (C_EXT if g >= 0.02 else C_SMALL):
        if g >= 0.02:
            r = design(g, "minimax", c=c, cap_frac=1.0)
        else:
            best = None
            T = c * np.pi / g
            for m in ((10, 12) if c <= 1.0 else (12, 14)):   # drop only pulses < 0.05 (absolute): they cover E ~ 1
                r0 = design(g, "minimax", c=c, m=m, cap_frac=1.0, n_random=3, drop=0.05 / T)
                if best is None or r0["max_leak"] < best["max_leak"]:
                    best = r0
            r = best
        t = np.asarray(r["times"], float)
        bank[f"mm_nocap_c{c}"] = dict(kind="minimax nocap", times=t.tolist(), phases=[0.0] * len(t), m=len(t),
                                      T=float(t.sum()), max_leak=max_leak(g, t), f0=1.0, c=c, cap=1.0)
        print(fn, c, len(t), bank[f"mm_nocap_c{c}"]["max_leak"], flush=True)
    json.dump(dict(g=g, bank=bank), open(fn + ".tmp", "w"))
    os.replace(fn + ".tmp", fn)
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=4)
    A = ap.parse_args()
    if A.mode == "points":
        points(A.out)
    else:
        jobs = []
        for fn in sorted(glob.glob(f"{A.out}/raw_ext/pt_*.json")):
            d = json.load(open(fn))
            for gk in ("singlet", "global"):
                jobs.append((f"{A.out}/bank/bank_N{d['N']}_gap{d['gap_target']}_{gk}.json", d[f"gap_{gk}_scaled"]))
        jobs.sort(key=lambda j: j[1])
        with Pool(A.procs) as p:
            for r in p.imap_unordered(bank_job, jobs):
                print("done", r, flush=True)
