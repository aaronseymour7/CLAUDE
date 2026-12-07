"""Trotterised CX cost of the chosen minimax (v5, R <= 8) designs on the singlet-knob points (energy stage only).

For each (N, gap) point, singlet trial and eps, take the design the exact-evolution analysis chose (metric 'rus' or
'ea_short'), run it with second-order (Strang) Trotter pulses on the scaled H, and pick the coarsest uniform step grid
(qpf_maps rule: longest pulse split into n_longest steps, others snapped) that keeps 1 - F <= eps at that grid and the
next finer one. CX uses the analytic 6-CNOT model, 6 [(2B - 2) n_i + 1] per controlled merged Strang pulse.
Trial preparation (knob layer, ground state) is not counted.

    python j1j2/lever_trotter.py CHOICES.csv SPECDIR BANKDIR OUT.csv [--procs 4]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from j1j2 import qpf_maps as qm, trotter

RAWS = ["/mnt/project-files/manuscript/qpf_maps/raw", "/mnt/project-files/manuscript/levers_exact/raw_ext"]
NMAX = 60


def raw_for(N, gt):
    for d in RAWS:
        for fn in glob.glob(f"{d}/*N{N}_*{gt}.json"):
            r = json.load(open(fn))
            if str(r["gap_target"]) == gt and int(r["N"]) == N:
                return r
    raise FileNotFoundError((N, gt))


def cx_of(ns, B):
    return 6 * sum((2 * B - 2) * n + 1 for n in ns)


def job(args):
    fn, picks, bankdir = args
    S = np.load(fn); N, gt = int(S["N"]), str(S["gap_target"])
    r = raw_for(N, gt); delta = float(r["delta"])
    idx = qm.sector(N); ch = qm.Chain(N, delta, idx).spectrum()
    E0, W = ch.E0, float(S["W"])
    bnd = qm.bonds(N, delta); B = len(bnd)
    op = qm.as_sector(trotter.scaled_hamiltonian(N, bnd, E0, E0 + W))
    g0 = ch.g0; bank = json.load(open(f"{bankdir}/bank_N{N}_gap{gt}_singlet.json"))["bank"]
    trials = {t["gamma_target"]: t for t in r["trials"] if t["knob"] == "singlet" and t.get("reached")}
    rows = []
    for pk in picks:
        t = trials.get(pk["gamma_target"])
        if t is None:
            continue
        f, _ = qm.knob_fn("singlet", N, idx, g0); v0 = f(t["eps_knob"])
        dsg = bank[pk["design"]]; R = int(pk["R"]); eps = pk["eps"]
        times, phases = np.asarray(dsg["times"]), np.asarray(dsg["phases"])
        ok_prev, chosen = None, None
        for nl in range(1, NMAX + 1):
            ns, ts, _ = trotter.uniform_steps(times, nl)
            seq = sorted(zip(ts, phases, ns)) * 1
            blk = list(zip(ts, phases, ns)) * R
            order = sorted(blk) if pk["metric"] == "ea_short" else blk
            V = v0.copy(); reach, cx_ea = [], 0.0
            for (tt, dd, nn) in order:
                q = float(np.vdot(V, V).real); cx_ea += cx_of([nn], B) * q
                V = trotter.pulse(op, idx, V, tt, dd, nn, 2)
            p = float(np.vdot(V, V).real); inf = 1 - abs(np.vdot(g0, V)) ** 2 / p
            res = dict(nl=nl, ns=ns, p=p, inf=inf, cx_att=cx_of(ns, B) * R, cx_ea=cx_ea,
                       steps=int(sum(ns)) * R, time=R * float(np.sum(np.abs(ts))) / W)
            if inf <= eps and ok_prev is not None and ok_prev["inf"] <= eps:
                chosen = ok_prev; break
            ok_prev = res
        if chosen is None:
            continue
        rows.append(dict(N=N, gap_target=gt, delta=delta, W=W, Delta=float(S["gap_singlet"]), g=float(S["gap_singlet"]) / W,
                         gamma_target=pk["gamma_target"], gamma=float(abs(np.vdot(g0, v0)) ** 2), eps=eps,
                         metric=pk["metric"], design=pk["design"], R=R, m=len(times), B=B, n_longest=chosen["nl"],
                         steps=chosen["steps"], one_step_share=float(np.mean(np.array(chosen["ns"]) == 1)),
                         time_attempt=chosen["time"], p=chosen["p"], infid=chosen["inf"],
                         cx_attempt=chosen["cx_att"], cx_per_success=(chosen["cx_ea"] if pk["metric"] == "ea_short"
                                                                      else chosen["cx_att"]) / chosen["p"]))
    print("done", N, gt, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("choices"); ap.add_argument("specdir"); ap.add_argument("bankdir")
    ap.add_argument("out"); ap.add_argument("--procs", type=int, default=4); A = ap.parse_args()
    ch = pd.read_csv(A.choices, low_memory=False); ch["gap_target"] = ch.gap_target.astype(str)
    ch = ch[(ch.knob == "singlet") & (ch.route == "H only") & (ch.family == "v5, R <= 8") & ch.metric.isin(["rus", "ea_short"])]
    jobs = []
    for fn in sorted(glob.glob(f"{A.specdir}/*.npz")):
        S = np.load(fn); N, gt = int(S["N"]), str(S["gap_target"])
        sub = ch[(ch.N == N) & (ch.gap_target == gt)]
        sub = sub.sort_values("time_per_success").drop_duplicates(["gamma_target", "eps", "metric"])
        jobs.append((fn, sub[["gamma_target", "eps", "metric", "design", "R"]].to_dict("records"), A.bankdir))
    jobs.sort(key=lambda j: -int(np.load(j[0])["N"]))
    rows = []
    with Pool(A.procs) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows += r
    pd.DataFrame(rows).to_csv(A.out, index=False)
