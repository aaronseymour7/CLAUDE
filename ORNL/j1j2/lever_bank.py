"""Design bank for the Trotter-free lever study: every QPF energy-pulse design, per scaled gap of the Section A grid.

    python j1j2/lever_bank.py OUTDIR [--procs 4]

Scaled gaps come from manuscript/qpf_maps/raw/qpf_N*_gap*.json (singlet and global gap / W). Per gap, keys:
  pub_v3, pub_v4               the published designs used in qpf_maps (authors' code, (t_i, delta_i) and (t_i))
  mm_nocap_c{c}                minimax (v5), no per-pulse cap, T = c pi / gap, m = 4..12 free
  mm_cap3_c{c}, mm_cap2_c{c}   minimax with the authors' cap t_i <= T/3, and t_i <= T/2
  mm_nocap_m{m}_c{c}           minimax, no cap, m fixed
  ph_p{p0}_c{c}                minimax with phases, f(0)^2 >= p0, no cap
One JSON per gap: OUTDIR/bank_N{N}_gap{target}_{singlet|global}.json, written as soon as it is complete.
"""
import glob, json, os, sys, argparse
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qpf.design_plus import design, design_phases, max_leak, max_leak_ratio  # noqa: E402

RAW = "/mnt/project-files/manuscript/qpf_maps/raw"
C_NOCAP = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
C_CAP3 = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
C_CAP2 = (1.0, 1.5, 2.0)
M_FIX = ((4, 1.5), (6, 1.5), (8, 1.5), (4, 2.0), (6, 2.0), (8, 2.0))
PH = ((0.5, 1.0), (0.7, 1.0), (0.9, 1.0), (0.5, 1.5), (0.7, 1.5), (0.9, 1.5))


def jobs():
    out = []
    for fn in sorted(glob.glob(f"{RAW}/qpf_N*_gap*.json")):
        d = json.load(open(fn))
        for gk in ("singlet", "global"):
            g = d[f"gap_{gk}_scaled"]
            pub = {f"pub_{'v3' if 'δ' in k else 'v4'}": v for k, v in d["designs"].items() if k.startswith(gk + "|")}
            out.append(dict(N=d["N"], gap_target=d["gap_target"], gapk=gk, g=g, pub=pub))
    return out


def rec(kind, r, g, **kw):
    t, ph = np.asarray(r["times"], float), np.asarray(r["phases"], float)
    leak = max_leak_ratio(g, t, ph) if np.any(ph) else max_leak(g, t)
    return dict(kind=kind, times=t.tolist(), phases=ph.tolist(), m=len(t), T=float(t.sum()), max_leak=leak,
                f0=float(np.prod(np.cos(ph))), **kw)


def run(job):
    fn = f"{OUT}/bank_N{job['N']}_gap{job['gap_target']}_{job['gapk']}.json"
    if os.path.exists(fn):
        return fn
    g = job["g"]
    bank = {}
    for k, v in job["pub"].items():
        bank[k] = rec(k, v, g, c=float(np.sum(v["times"]) * g / np.pi))
    for c in C_NOCAP:
        bank[f"mm_nocap_c{c}"] = rec("minimax nocap", design(g, "minimax", c=c, cap_frac=1.0), g, c=c, cap=1.0)
    for c in C_CAP3:
        bank[f"mm_cap3_c{c}"] = rec("minimax cap T/3", design(g, "minimax", c=c), g, c=c, cap=1 / 3)
    for c in C_CAP2:
        bank[f"mm_cap2_c{c}"] = rec("minimax cap T/2", design(g, "minimax", c=c, cap_frac=0.5), g, c=c, cap=0.5)
    for m, c in M_FIX:
        bank[f"mm_nocap_m{m}_c{c}"] = rec("minimax nocap m fixed", design(g, "minimax", c=c, m=m, cap_frac=1.0), g,
                                          c=c, cap=1.0, m_fixed=m)
    for p0, c in PH:
        bank[f"ph_p{p0}_c{c}"] = rec("minimax + phases", design_phases(g, c=c, p0=p0, cap_frac=1.0), g, c=c, cap=1.0,
                                     p0=p0)
    json.dump(dict(job, bank=bank, pub=None), open(fn + ".tmp", "w"))
    os.replace(fn + ".tmp", fn)
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    OUT = a.out
    J = jobs()
    J.sort(key=lambda j: j["g"])            # small gaps (slow) first
    print(len(J), "gaps", flush=True)
    with Pool(a.procs, initializer=globals().update, initargs=({"OUT": OUT},)) as p:
        for fn in p.imap_unordered(run, J):
            print("done", fn, flush=True)
