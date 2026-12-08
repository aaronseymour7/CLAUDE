"""Optional: rebuild the minimax pulse designs in data/designs/*.json with qpfl.design (slow: minutes per gap).

    python make_designs.py [OUTDIR]
The two mean-f^2 designs of Stetcu, Baroni and Carlson (keys pub_v3, pub_v4) come from those authors' code and are
copied unchanged from the shipped files. Keys:
  mm_nocap_c{c}        minimax, no per-pulse cap, T = c pi / g            (the paper's baseline; c = 0.5 ... 3)
  mm_cap3_c{c}         minimax with t_i <= T/3;  mm_cap2_c{c}: t_i <= T/2
  mm_nocap_m{m}_c{c}   minimax, no cap, m pulses fixed
  ph_p{p0}_c{c}        minimax with phases, f(0)^2 >= p0
"""
import glob, json, os, sys
import numpy as np
from multiprocessing import Pool
from common import DATA
from qpfl.design import design, design_phases, max_leak, max_leak_ratio

C_NOCAP = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
C_CAP3 = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
C_CAP2 = (1.0, 1.5, 2.0)
M_FIX = ((4, 1.5), (6, 1.5), (8, 1.5), (4, 2.0), (6, 2.0), (8, 2.0))
PH = ((0.5, 1.0), (0.7, 1.0), (0.9, 1.0), (0.5, 1.5), (0.7, 1.5), (0.9, 1.5))


def rec(kind, r, g, **kw):
    t, ph = np.asarray(r["times"], float), np.asarray(r["phases"], float)
    leak = max_leak_ratio(g, t, ph) if np.any(ph) else max_leak(g, t)
    return dict(kind=kind, times=t.tolist(), phases=ph.tolist(), m=len(t), T=float(t.sum()), max_leak=leak,
                f0=float(np.prod(np.cos(ph))), **kw)


def job(a):
    fn, out = a
    old = json.load(open(fn)); g = old["g"]
    D = {k: v for k, v in old["designs"].items() if k.startswith("pub_")}
    for c in C_NOCAP:
        D[f"mm_nocap_c{c}"] = rec("minimax nocap", design(g, "minimax", c=c, cap_frac=1.0), g, c=c, cap=1.0)
    for c in C_CAP3:
        D[f"mm_cap3_c{c}"] = rec("minimax cap T/3", design(g, "minimax", c=c), g, c=c, cap=1 / 3)
    for c in C_CAP2:
        D[f"mm_cap2_c{c}"] = rec("minimax cap T/2", design(g, "minimax", c=c, cap_frac=0.5), g, c=c, cap=0.5)
    for m, c in M_FIX:
        D[f"mm_nocap_m{m}_c{c}"] = rec("minimax nocap m fixed", design(g, "minimax", c=c, m=m, cap_frac=1.0), g, c=c,
                                       cap=1.0, m_fixed=m)
    for p0, c in PH:
        D[f"ph_p{p0}_c{c}"] = rec("minimax + phases", design_phases(g, c=c, p0=p0, cap_frac=1.0), g, c=c, cap=1.0, p0=p0)
    dst = os.path.join(out, os.path.basename(fn))
    json.dump(dict(N=old["N"], gap_target=old["gap_target"], g=g, designs=D), open(dst, "w"))
    return dst


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "designs_rebuilt")
    os.makedirs(out, exist_ok=True)
    with Pool() as p:
        for fn in p.imap_unordered(job, [(f, out) for f in sorted(glob.glob(os.path.join(DATA, "designs", "*.json")))]):
            print("wrote", fn, flush=True)
