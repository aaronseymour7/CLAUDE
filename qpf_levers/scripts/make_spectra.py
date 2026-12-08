"""Optional: rebuild data/spectra/*.npz from data/grid.csv with qpfl.model (N = 14 takes a few minutes per point).

    python make_spectra.py [OUTDIR] [--max-n 12]
For each (N, delta) the full S^z = 0 spectrum is diagonalized, and for each target overlap the main trial (one brick
layer of SWAP rotations on the exact ground state) is built with the rotation angle solved for that overlap.
Compare with the shipped files with tests/test_reproduce.py."""
import argparse, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import DATA
from qpfl import model as M

GAMMAS = (0.01, 0.03, 0.1, 0.3, 0.6, 0.9)


def job(a):
    r, out = a
    N, delta = int(r.N), float(r.delta)
    sp = M.spectrum(N, delta)
    g0 = sp["V"][:, 0]
    gts, trials = [], []
    for gm in GAMMAS:
        e = M.angle_for_overlap(N, sp["idx"], g0, gm)
        if e is None:
            continue
        gts.append(gm)
        trials.append(np.abs(sp["V"].T @ M.rotated_ground_state(N, sp["idx"], g0, e)) ** 2)
    fn = os.path.join(out, f"N{N}_gap{r.gap_target}.npz")
    np.savez_compressed(fn, N=N, delta=delta, gap_target=str(r.gap_target), E=sp["E"], s2=sp["s2"], W=sp["W"],
                        gap_singlet=sp["gap_singlet"], gamma_targets=np.array(gts), trials=np.array(trials))
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out", nargs="?", default=os.path.join(DATA, "spectra_rebuilt"))
    ap.add_argument("--max-n", type=int, default=14); A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    grid = pd.read_csv(os.path.join(DATA, "grid.csv"), dtype={"gap_target": str})
    rows = [(r, A.out) for r in grid.itertuples() if r.N <= A.max_n]
    with Pool() as p:
        for fn in p.imap_unordered(job, rows):
            print("wrote", fn, flush=True)
