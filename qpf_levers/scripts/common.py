import glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA, RESULTS = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
EPS = (1e-2, 1e-3, 1e-4)


def points():
    """Yield one dict per (N, gap) point: spectrum, trials and designs."""
    for fn in sorted(glob.glob(os.path.join(DATA, "spectra", "*.npz"))):
        S = np.load(fn)
        N, gt = int(S["N"]), str(S["gap_target"])
        D = json.load(open(os.path.join(DATA, "designs", f"N{N}_gap{gt}.json")))
        E = S["E"]
        yield dict(N=N, gap_target=gt, delta=float(S["delta"]), E=E, lam=E - E[0], W=float(S["W"]),
                   Delta=float(S["gap_singlet"]), x=(E - E[0]) / float(S["W"]), g=float(S["gap_singlet"]) / float(S["W"]),
                   gamma_targets=S["gamma_targets"], trials=S["trials"], designs=D["designs"])
