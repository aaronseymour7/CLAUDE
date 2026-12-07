"""Trotter-free (exact e^{-iHt}) evaluation of every design in the lever bank on the Section A grid.

    python j1j2/lever_exact.py spectra OUTDIR [--procs 4]     # exact spectra + trial weights per (N, gap target)
    python j1j2/lever_exact.py eval BANKDIR OUTDIR            # evaluate all designs x R x trials -> evals.csv.gz

Everything is diagonal in the joint eigenbasis of H and S^2 (found from H + 1e-7 S^2; the shift is < 1e-5 J1).
For a trial with weights w_n, scaled energies x_n = (E_n - E0)/W and a pulse list (t_i, delta_i) repeated R times:
  amplitude  a_n = fJ_n * prod_i cos(t_i x_n + delta_i)^R        fJ = prod_k cos(t_k s2_n) for route J2 -> H, else 1
  p = sum w_n a_n^2,  1 - F = 1 - w_0 a_0^2 / p
  time per attempt (energy stage) = R T_s / W  [1/J1]
  early abort: expected energy time per attempt = sum_i tau_i P(reach pulse i), P(reach i) = sum_n w_n fJ_n^2 prod_{j<i} cos^2
    orders: 'block' (each block shortest first, blocks in sequence), 'short' (all R m pulses shortest first),
    'long' (longest first)
Routes as in qpf_maps: 'H only' (staggered knob -> global-gap designs, singlet knob -> singlet-gap designs) and
'J2 -> H' (exact J^2 halving ladder, then singlet-gap designs).
"""
import argparse, glob, gzip, json, os, sys
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
RAW = "/mnt/project-files/manuscript/qpf_maps/raw"
R_MAX = 8


def spectrum_job(fn):
    from j1j2 import qpf_maps as qm, trotter
    from qpf import symmetry
    d = json.load(open(fn))
    N, delta = d["N"], d["delta"]
    out = f"{OUT}/spec_N{N}_gap{d['gap_target']}.npz"
    if os.path.exists(out):
        return out
    idx = qm.sector(N)
    S2 = qm.matrix(qm.as_sector(trotter.total_spin_sq(N)), idx)
    ch = qm.Chain(N, delta, idx, S2).spectrum()
    Hd = ch.H.toarray()
    w, V = np.linalg.eigh(Hd + 1e-7 * S2.toarray())
    E = np.real(np.einsum("in,ij,jn->n", V.conj(), Hd, V))
    s2 = np.real(np.einsum("in,ij,jn->n", V.conj(), S2.toarray(), V))
    o = np.argsort(E)
    E, s2, V = E[o], s2[o], V[:, o]
    g0 = V[:, 0]
    trials, meta = [], []
    for t in d["trials"]:
        if not t.get("reached"):
            continue
        f, _ = qm.knob_fn(t["knob"], N, idx, g0)
        v = f(t["eps_knob"])
        wts = np.abs(V.conj().T @ v) ** 2
        trials.append(wts)
        meta.append(dict(knob=t["knob"], gamma_target=t["gamma_target"], gamma=float(wts[0])))
    jt = np.asarray(symmetry.j2_ladder(0, N // 2), float)
    fJ = np.prod(np.cos(np.outer(s2, jt)), axis=1)
    np.savez(out, E=E, s2=s2, W=d["W"], E0=E[0], gap_singlet=d["gap_singlet"], gap_global=d["gap_global"],
             gap_singlet_scaled=d["gap_singlet_scaled"], gap_global_scaled=d["gap_global_scaled"],
             trials=np.array(trials), meta=json.dumps(meta), fJ=fJ, jt=jt, N=N, delta=delta, gap_target=d["gap_target"])
    return out


def ea_time(wq, x, seq):
    """Expected energy time of one attempt with mid-circuit measurement and abort at the first failure."""
    reach = wq.copy()
    tot = 0.0
    for t, dl in seq:
        tot += t * reach.sum()
        reach = reach * np.cos(t * x + dl) ** 2
    return tot


def eval_spec(fn, bankdir):
    S = np.load(fn, allow_pickle=False)
    N, gt, W = int(S["N"]), str(S["gap_target"]), float(S["W"])
    x = (S["E"] - S["E"][0]) / W
    meta = json.loads(str(S["meta"]))
    banks = {gk: json.load(open(f"{bankdir}/bank_N{N}_gap{gt}_{gk}.json"))["bank"] for gk in ("singlet", "global")}
    delta = float(S["delta"])
    rows = []
    for ti, (m, wts) in enumerate(zip(meta, S["trials"])):
        routes = [("H only", "global" if m["knob"] == "staggered" else "singlet", np.ones_like(x)),
                  ("J2 -> H", "singlet", S["fJ"])]
        for route, gk, fJ in routes:
            g = float(S[f"gap_{gk}_scaled"])
            for key, dsg in banks[gk].items():
                t, dl = np.asarray(dsg["times"]), np.asarray(dsg["phases"])
                f = np.prod(np.cos(np.outer(x, t) + dl), axis=1)
                for R in range(1, R_MAX + 1):
                    a2 = (fJ * f ** R) ** 2
                    p = float(wts @ a2)
                    if p <= 0:
                        continue
                    inf = 1 - wts[0] * a2[0] / p
                    wq = wts * fJ ** 2
                    blk = list(zip(t, dl)) * R
                    srt = sorted(blk)
                    rows.append(dict(N=N, gap_target=gt, delta=delta, W=W, g=g, gap_used=gk, route=route, knob=m["knob"],
                                     gamma_target=m["gamma_target"], gamma=m["gamma"], p_J=float(wts @ fJ ** 2),
                                     design=key, kind=dsg["kind"], c=dsg.get("c"), m=dsg["m"], R=R,
                                     max_leak=dsg["max_leak"], f0=dsg["f0"], T_s=R * dsg["T"], time_E=R * dsg["T"] / W,
                                     p=p, infid=inf,
                                     ea_block=ea_time(wq, x, blk) / W, ea_short=ea_time(wq, x, srt) / W,
                                     ea_long=ea_time(wq, x, srt[::-1]) / W))
                    if inf < 1e-6:
                        break
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--procs", type=int, default=4)
    A = ap.parse_args()
    if A.mode == "spectra":
        OUT = A.a
        os.makedirs(OUT, exist_ok=True)
        fns = sorted(glob.glob(f"{RAW}/qpf_N*_gap*.json"))
        with Pool(A.procs, initializer=globals().update, initargs=({"OUT": OUT},)) as p:
            for r in p.imap_unordered(spectrum_job, fns):
                print("spec", r, flush=True)
    else:
        import pandas as pd
        bankdir, out = A.a, A.b
        fns = sorted(glob.glob(f"{out}/spectra/spec_*.npz"))
        rows = []
        for fn in fns:
            rows += eval_spec(fn, bankdir)
            print("eval", fn, len(rows), flush=True)
        pd.DataFrame(rows).to_csv(f"{out}/evals.csv.gz", index=False)
