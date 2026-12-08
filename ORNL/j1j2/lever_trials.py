"""Robustness of the cost laws to the trial-state construction (exact evolution, S^2-preserving trials only).

Trial families per (N, gap) point, all exact singlets:
  dimer      valence-bond product state on the strong bonds (ends paired for delta < 0)
  lanczos_k  Rayleigh-Ritz ground state of the k-dim Krylov space of H from the dimer state, k = 2, 3, 4
  wdimer     dimer state on the weak bonds (a poor initial guess), and wlanczos_k from it
  ite_g      imaginary-time evolution e^{-beta H} of wdimer with beta set to reach gamma = 0.03, 0.1, 0.3, 0.6
             (excited weight Boltzmann-concentrated near the gap: the hard case for a filter)
  rbrick     ground state rotated by one brick layer with random per-bond angles (3 seeds, scale chosen to vary gamma)
For each trial and eps the cheapest minimax design (mm_nocap_c*, R <= 8) is chosen for RUS and for early abort
(shortest first); the doubling-ladder schedule (lever_dyadic.schedule) is evaluated too.

    python j1j2/lever_trials.py SPECDIR BANKDIR OUT.csv [--procs 4]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from j1j2 import qpf_maps as qm, trotter
from j1j2.lever_trotter import raw_for
from j1j2.lever_dyadic import schedule, delta_star, closed_form
from j1j2.lever_exact import ea_time

EPS = (1e-2, 1e-3, 1e-4); R_MAX = 8


def swap_apply(v, idx, i, j, a):
    t = np.where(((idx >> i) & 1) != ((idx >> j) & 1), idx ^ (1 << i) ^ (1 << j), idx)
    return np.cos(a) * v - 1j * np.sin(a) * v[np.searchsorted(idx, t)]


def basis_vec(idx, bits):
    v = np.zeros(len(idx), complex); v[np.searchsorted(idx, bits)] = 1.0; return v


def dimer(N, delta, idx, wrong=False):
    even = (delta >= 0) != wrong
    pairs = [(i, i + 1) for i in range(0, N, 2)] if even else [(i, i + 1) for i in range(1, N - 1, 2)] + [(0, N - 1)]
    # product of singlets: (|01> - |10>)/sqrt2 on each pair
    states = [(0, 1.0)]
    for i, j in pairs:
        states = [(b | (1 << i), c / np.sqrt(2)) for b, c in states] + [(b | (1 << j), -c / np.sqrt(2)) for b, c in states]
    v = np.zeros(len(idx), complex)
    for b, c in states:
        v[np.searchsorted(idx, b)] += c
    return v / np.linalg.norm(v)


def hva(v0, N, idx, theta):
    v = v0
    for L in range(len(theta) // 3):
        a, b, c = theta[3 * L:3 * L + 3]
        for i in range(0, N - 1, 2): v = swap_apply(v, idx, i, i + 1, a)
        for i in range(1, N - 1, 2): v = swap_apply(v, idx, i, i + 1, b)
        for i in range(N - 2): v = swap_apply(v, idx, i, i + 2, c)
    return v


def trials_for(N, delta, idx, Hs, g0):
    out = []
    d0 = dimer(N, delta, idx); out.append(("dimer", d0))
    K = [d0]
    for k in range(2, 5):
        w = Hs @ K[-1]
        for u in K: w = w - np.vdot(u, w) * u
        K.append(w / np.linalg.norm(w)); B = np.array(K).T
        e, c = np.linalg.eigh(B.conj().T @ (Hs @ B)); out.append((f"lanczos_{k}", B @ c[:, 0]))
    dw = dimer(N, delta, idx, wrong=True); out.append(("wdimer", dw))
    K = [dw]
    for k in range(2, 5):
        w = Hs @ K[-1]
        for u in K: w = w - np.vdot(u, w) * u
        K.append(w / np.linalg.norm(w)); B = np.array(K).T
        e, c = np.linalg.eigh(B.conj().T @ (Hs @ B)); out.append((f"wlanczos_{k}", B @ c[:, 0]))
    out.append(("ite_from_wdimer", dw))            # weights reshaped by e^{-2 beta E} in job()
    rng = np.random.default_rng(N * 1000 + int(1e3 * abs(delta)))
    for s, sc in enumerate((0.5, 1.0, 1.5)):
        v = g0.astype(complex)
        for i in range(N - 1): v = swap_apply(v, idx, i, i + 1, sc * rng.uniform(-1, 1))
        out.append((f"rbrick_{s}", v))
    return out


def job(args):
    fn, bankdir = args
    S = np.load(fn); N, gt = int(S["N"]), str(S["gap_target"]); W = float(S["W"]); Delta = float(S["gap_singlet"])
    delta = float(S["delta"]); idx = qm.sector(N)
    ch = qm.Chain(N, delta, idx); Hs = ch.H
    S2 = qm.matrix(qm.as_sector(trotter.total_spin_sq(N)), idx)
    Hd = Hs.toarray(); w, V = np.linalg.eigh(Hd + 1e-7 * S2.toarray())
    E = np.real(np.einsum("in,ij,jn->n", V.conj(), Hd, V)); o = np.argsort(E); E, V = E[o], V[:, o]
    x = (E - E[0]) / W; g0 = V[:, 0]
    bank = {k: v for k, v in json.load(open(f"{bankdir}/bank_N{N}_gap{gt}_singlet.json"))["bank"].items() if k.startswith("mm_nocap_c")}
    F = {k: np.prod(np.cos(np.outer(x, np.asarray(d["times"]))), axis=1) for k, d in bank.items()}
    rows = []
    todo = []
    for name, v in trials_for(N, delta, idx, Hs, g0):
        wts = np.abs(V.conj().T @ v) ** 2; wts /= wts.sum()
        s2 = float(np.real(np.vdot(v, S2 @ v)) / np.vdot(v, v).real)
        if name.startswith("ite"):
            for gt_ in (0.03, 0.1, 0.3, 0.6):
                lo, hi = 0.0, 200.0
                if wts[0] >= gt_: continue
                for _ in range(80):
                    b = 0.5 * (lo + hi); ww = wts * np.exp(-2 * b * (E - E[0])); ww /= ww.sum()
                    lo, hi = (b, hi) if ww[0] < gt_ else (lo, b)
                todo.append((f"ite_{gt_}", ww, s2))
        else:
            todo.append((name, wts, s2))
    for name, wts, s2 in todo:
        gamma = float(wts[0])
        if not (0.004 < gamma < 0.97):
            continue
        for eps in EPS:
            best = {}
            for k, d in bank.items():
                for R in range(1, R_MAX + 1):
                    a2 = F[k] ** (2 * R); p = float(wts @ a2); inf = 1 - wts[0] * a2[0] / p
                    if inf > eps: continue
                    T = R * d["T"] / W; blk = sorted(list(zip(d["times"], [0.0] * len(d["times"]))) * R)
                    for met, val in (("rus", T / p), ("ea_short", ea_time(wts, x, blk) / W / p)):
                        if met not in best or val < best[met][0]: best[met] = (val, k, R)
                    break
            Tl, m, R, t0 = schedule(Delta, W, delta_star(gamma, eps))
            f = np.ones_like(x)
            for kk in range(m): f *= np.cos(2 ** kk * t0 * (E - E[0]))
            a2 = f ** (2 * R); pl = float(wts @ a2); infl = 1 - wts[0] * a2[0] / pl
            _, Tc = closed_form(Delta, W, gamma, eps)
            leak_w = float(wts[1:] @ a2[1:]) / (1 - gamma)          # actual mean leak^2 over excited weight
            mean_x = float(wts[1:] @ x[1:]) / (1 - gamma)
            for met, (val, k, RR) in best.items():
                rows.append(dict(N=N, gap_target=gt, delta=delta, W=W, Delta=Delta, g=Delta / W, family=name.split("_")[0].rstrip("0123456789"),
                                 trial=name, gamma=gamma, s2=s2, eps=eps, metric=met, design=k, R=RR, time_per_success=val,
                                 closed=Tc, ladder_time=Tl / pl, ladder_infid=infl, ladder_leak_mean=leak_w,
                                 ladder_leak_worst=float(delta_star(gamma, eps)) ** 2, excited_mean_x=mean_x))
    print("done", N, gt, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("specdir"); ap.add_argument("bankdir"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=4); A = ap.parse_args()
    fns = sorted(glob.glob(f"{A.specdir}/*.npz"), key=lambda f: -int(np.load(f)["N"]))
    rows = []
    with Pool(A.procs) as p:
        for r in p.imap_unordered(job, [(f, A.bankdir) for f in fns]):
            rows += r
    pd.DataFrame(rows).to_csv(A.out, index=False)
