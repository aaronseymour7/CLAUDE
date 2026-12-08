"""Robustness: the minimax cost on six further singlet trial families (needs eigenvectors, so it rebuilds each spectrum;
slow at N = 14). Writes results/trials.csv.  Optional argument: max N (e.g. 10 for a quick run).

Families: dimer (strong bonds) and its Krylov refinements k = 2..4; weak-bond dimer (wdimer) and its Krylov
refinements; imaginary-time evolution of wdimer to gamma = 0.03, 0.1, 0.3, 0.6; one brick layer of SWAP rotations with
random per-bond angles (3 seeds)."""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import points, RESULTS, EPS
from qpfl import model as M, ladder as L
from qpfl.filters import cheapest

NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 99


def trial_states(N, delta, idx, H, g0):
    out = [("dimer", M.dimer(N, delta, idx))]
    out += [(f"lanczos_{k}", M.krylov(H, out[0][1], k)) for k in (2, 3, 4)]
    dw = M.dimer(N, delta, idx, wrong=True)
    out += [("wdimer", dw)] + [(f"wlanczos_{k}", M.krylov(H, dw, k)) for k in (2, 3, 4)]
    out.append(("ite", dw))
    rng = np.random.default_rng(N * 1000 + int(1e3 * abs(delta)))
    for s, sc in enumerate((0.5, 1.0, 1.5)):
        v = g0.astype(complex)
        for i in range(N - 1):
            v = M.swap_rotation(v, idx, i, i + 1, sc * rng.uniform(-1, 1))
        out.append((f"rbrick_{s}", v))
    return out


def job(P):
    sp = M.spectrum(P["N"], P["delta"])
    E, V, W, D = sp["E"], sp["V"], sp["W"], sp["gap_singlet"]
    x = (E - E[0]) / W
    designs = {k: d for k, d in P["designs"].items() if k.startswith("mm_nocap_c")}
    todo = []
    for name, v in trial_states(P["N"], P["delta"], sp["idx"], sp["H"], V[:, 0]):
        w = np.abs(V.T @ v) ** 2; w /= w.sum()
        if name == "ite":
            todo += [(f"ite_{gt}", M.imaginary_time_weights(w, E, gt)) for gt in (0.03, 0.1, 0.3, 0.6) if w[0] < gt]
        else:
            todo.append((name, w))
    rows = []
    for name, w in todo:
        gam = float(w[0])
        if not 0.004 < gam < 0.97:
            continue
        for eps in EPS:
            best = cheapest(w, x, designs, eps)
            for met, b in best.items():
                rows.append(dict(N=P["N"], gap_target=P["gap_target"], W=W, Delta=D, g=D / W,
                                 family=name.split("_")[0].rstrip("0123456789"), trial=name, gamma=gam, eps=eps,
                                 metric="rus" if met == "rus" else "ea_short", design=b["key"], R=b["R"],
                                 time_per_success=b["time"] / W, queries_per_success=b["queries"],
                                 reference=L.reference_cost(D, W, gam, eps),
                                 excited_mean_x=float(w[1:] @ x[1:]) / (1 - gam)))
    print("trials", P["N"], P["gap_target"], len(rows), flush=True)
    return rows


if __name__ == "__main__":
    pts = sorted([P for P in points() if P["N"] <= NMAX], key=lambda P: -P["N"])
    with Pool() as pool:
        out = [r for rs in pool.imap_unordered(job, pts) for r in rs]
    pd.DataFrame(out).to_csv(f"{RESULTS}/trials.csv", index=False)
    print("wrote results/trials.csv", len(out))
