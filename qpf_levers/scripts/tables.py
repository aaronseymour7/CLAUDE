"""Tables I and II and the other numbers quoted in the paper, from results/*.csv. Writes results/numbers.md."""
import os
import numpy as np, pandas as pd
from common import RESULTS
from qpfl.fits import row as fitrow
from qpfl.ladder import reference_cost

ch = pd.read_csv(f"{RESULTS}/choices.csv.gz"); ch["gap_target"] = ch.gap_target.astype(str)
lad = pd.read_csv(f"{RESULTS}/ladder.csv"); lad["gap_target"] = lad.gap_target.astype(str)
qe = pd.read_csv(f"{RESULTS}/qetu.csv"); qe["gap_target"] = qe.gap_target.astype(str)
K = ["N", "gap_target", "gamma_target", "eps"]
out = []
say = out.append


def q(s):
    s = s.dropna()
    return f"{s.median():.2f} ({s.quantile(.1):.2f}-{s.quantile(.9):.2f})"


def sel(fam, met="rus"):
    return ch[(ch.family == fam) & (ch.metric == met)].set_index(K)


base, ea = sel("minimax"), sel("minimax", "ea_short")

# ---------------------------------------------------------------- Table I
say("## Table I: exponent fits (95% cluster-bootstrap intervals)\n")
say("| row | gap | gamma | eps | R^2 | n |\n|---|---|---|---|---|---|")
rows = [("Time, RUS", base.reset_index(), "time_per_success", "Delta"),
        ("Time, abort", ea.reset_index(), "time_per_success", "Delta"),
        ("Queries, RUS (in g)", base.reset_index(), "queries_per_success", "g"),
        ("Queries, abort (in g)", ea.reset_index(), "queries_per_success", "g"),
        ("Queries, QETU (in g)", qe[qe.variant == "DLT"].reset_index(drop=True), "queries_per_success", "g")]
fits = []
for name, d, y, xg in rows:
    r = fitrow(d, y, xg)
    fits.append(dict(row=name, **r))
    say(f"| {name} | {r['gap']:.2f} [{r['gap_lo']:.2f}, {r['gap_hi']:.2f}] | {r['gamma']:.2f} [{r['gamma_lo']:.2f}, "
        f"{r['gamma_hi']:.2f}] | {r['eps']:.2f} [{r['eps_lo']:.2f}, {r['eps_hi']:.2f}] | {r['R2']:.3f} | {r['n']} |")
pd.DataFrame(fits).to_csv(f"{RESULTS}/table1_fits.csv", index=False)
b = base.reset_index()
X = np.c_[np.log(1 / b.Delta), np.log(1 / b.gamma), np.log(1 / b.eps)]
say(f"\nRegressor correlations: max |r| = {np.abs(np.corrcoef(X.T) - np.eye(3)).max():.2f}")
ref = reference_cost(b.Delta, b.W, b.gamma, b.eps)
say(f"Reference curve fitted the same way: exponents {np.round(-np.linalg.lstsq(np.c_[np.ones(len(b)), -X], np.log(ref), rcond=None)[0][1:], 2)} (gap, gamma, eps)")

# ---------------------------------------------------------------- Table II
say("\n## Table II: levers, time per success relative to minimax RUS, median (10-90%)\n")


def ratio(a, b):
    return (a.time_per_success / b.time_per_success).dropna()


r = ratio(base, sel("mean-f2 best"))
say(f"- Minimax vs mean-f2: {q(r)}; by eps {r.groupby('eps').median().round(2).to_dict()}")
say(f"- Single block, R = 1: {q(ratio(sel('minimax, R = 1'), base))}")
say(f"- Per-pulse cap T/3: {q(ratio(sel('minimax, cap T/3'), base))}; T/2: {q(ratio(sel('minimax, cap T/2'), base))}")
for m in (4, 6, 8):
    say(f"- m = {m} fixed (vs c in {{1.5, 2}}): {q(ratio(sel(f'm = {m} fixed'), sel('minimax, c in {1.5, 2}')))}")
for p0 in ("0.5", "0.7", "0.9"):
    say(f"- phases p0 = {p0} (vs c in {{1, 1.5}}): {q(ratio(sel(f'phases p0 = {p0}'), sel('minimax, c in {1, 1.5}')))}")
r = ratio(ea, base)
say(f"- Early abort, shortest first: {q(r)}; by gamma {r.groupby('gamma_target').median().round(2).to_dict()}")
say(f"- Shortest- vs longest-first: {q(ratio(ea, sel('minimax', 'ea_long')))}")
say(f"- Original T and cap T/3 (minimax) vs mean-f2 best: {q(ratio(sel('minimax, original T and cap'), sel('mean-f2 best')))}")

# ---------------------------------------------------------------- reference curve and the factor 0.45
say("\n## Reference curve (Sec. III) and the factor 0.45 (Sec. IV)\n")
L = lad.set_index(K)
say(f"- Ladder meets eps at {(lad.ladder_infid <= lad.eps * (1 + 1e-9)).mean() * 100:.0f}% of points; p/gamma = {q(lad.ladder_p / lad.gamma)}")
say(f"- Integer ladder / closed form: {q(lad.ladder_rus / lad.ladder_reference)}")
mm_ref = base.time_per_success / L.ladder_reference
say(f"- Minimax / closed form: {q(mm_ref)}; mean-f2 best / closed form: {q(sel('mean-f2 best').time_per_success / L.ladder_reference)}")
say(f"- Minimax realized / worst-case sizing: {q(lad.minimax_realized / lad.minimax_worst)}")
say(f"- Ladder realized / worst-case sizing: {q(lad.ladder_realized / lad.ladder_worst)} (Appendix A)")
say(f"- Ladder realized infidelity / eps when worst-case sized: median {(lad.ladder_infid / lad.eps).median():.3g}")
say(f"- Minimax / ladder, both worst case: {q(lad.minimax_worst / lad.ladder_worst)}; both realized: {q(lad.minimax_realized / lad.ladder_realized)}")

# ---------------------------------------------------------------- early abort on the ladder
say("\n## Early abort on the ladder (Eqs. ea, eaclosed)\n")
say(f"- Eq. (ea) holds at {(lad.ladder_ea <= lad.ladder_ea_bound_spectral * (1 + 1e-12)).mean() * 100:.0f}% of points; realized / Eq. (ea): {q(lad.ladder_ea / lad.ladder_ea_bound_spectral)}")
say(f"- Realized / worst-case form (tau_b = T_block, integer m and R): {q(lad.ladder_ea / lad.ladder_ea_bound_worst)}; "
    f"realized / continuous form Eq. (eaclosed): {q(lad.ladder_ea / lad.ladder_ea_closed)}")
say(f"- Ladder EA / RUS by gamma: {(lad.ladder_ea / lad.ladder_rus).groupby(lad.gamma_target).median().round(2).to_dict()}")

# ---------------------------------------------------------------- equal pulses
say("\n## Equal pulses (power-cosine) vs minimax (Appendix B)\n")
eq = lad.set_index(K)
r = eq.equal_rus / base.time_per_success
say(f"- RUS: {q(r)}; g < 0.06: {r[eq.g < 0.06].median():.1f}; g > 0.2: {r[eq.g > 0.2].median():.1f}")
r = eq.equal_ea / ea.time_per_success
say(f"- Early abort for both: {q(r)}; g < 0.06: {r[eq.g < 0.06].median():.1f}; g > 0.2: {r[eq.g > 0.2].median():.1f}")
d = lad.assign(y=lad.equal_rus)
co = np.linalg.lstsq(np.c_[np.ones(len(d)), np.log(d.Delta), np.log(d.W), np.log(1 / d.gamma), np.log(1 / d.eps)],
                     np.log(d.y), rcond=None)[0]
say(f"- Equal-pulse time per success ~ Delta^{co[1]:.2f} W^{co[2]:.2f}")

# ---------------------------------------------------------------- queries
say("\n## Query counts (Sec. Query count)\n")
qa = b.R * b.m
say(f"- Queries per attempt (RUS): median {qa.median():.0f} ({qa.quantile(.1):.0f}-{qa.quantile(.9):.0f}); by N {qa.groupby(b.N).median().to_dict()}")
c = np.linalg.lstsq(np.c_[np.ones(len(b)), np.log(b.W / b.Delta), 0.5 * np.log((1 - b.gamma) * (1 - b.eps) / (b.gamma * b.eps))],
                    qa, rcond=None)
pred = np.c_[np.ones(len(b)), np.log(b.W / b.Delta), 0.5 * np.log((1 - b.gamma) * (1 - b.eps) / (b.gamma * b.eps))] @ c[0]
say(f"- Queries per attempt ~ {c[0][0]:.1f} + {c[0][1]:.1f} ln(W/Delta) + {c[0][2]:.1f} L, R^2 = {1 - np.var(qa - pred) / np.var(qa):.2f}")
r = (ea.queries_per_success / base.queries_per_success).dropna()
say(f"- Early abort / RUS queries: {q(r)}; by gamma {r.groupby('gamma_target').median().round(2).to_dict()}")
say(f"- W/Delta range: {(b.W / b.Delta).min():.1f}-{(b.W / b.Delta).max():.1f}")

# ---------------------------------------------------------------- QETU
say("\n## QETU (Sec. QETU)\n")
Qd = qe[qe.variant == "DLT"].set_index(K); Qk = qe[qe.variant == "Kane tau_max"].set_index(K)
say(f"- p / [gamma (c - t)^2]: {q(Qd.p / (Qd.gamma * (0.999 - Qd.t_lp) ** 2))}")
Qr = Qd.reset_index(); xx, yy = np.log(1 / (Qr.gamma * Qr.eps)), Qr.d * Qr.g
s = np.polyfit(xx, yy, 1); r2 = np.corrcoef(xx, yy)[0, 1] ** 2
say(f"- d g vs ln(1/gamma eps): slope {s[0]:.2f}, R^2 = {r2:.2f}")
say(f"- tau_max: d_DLT / d_tau_max = {q(Qd.d / Qk.d)}, k = {Qk.k.median():.2f}; time tau_max / DLT = {q(Qk.time_per_success / Qd.time_per_success)}")
say(f"- QETU time / RUS QPF: {q(Qd.time_per_success / base.time_per_success)}")
for nm, X in (("DLT", Qd), ("tau_max", Qk)):
    r1 = X.queries_per_success / base.queries_per_success; r2_ = X.queries_per_success / ea.queries_per_success
    say(f"- QETU {nm} queries / QPF RUS: {q(r1)}; / QPF early abort: {q(r2_)}, at gamma = 0.01: {r2_.xs(0.01, level='gamma_target').median():.1f}")

# ---------------------------------------------------------------- regimes (Fig. regime, N = 12, eps = 1e-3)
say("\n## Regimes (N = 12, eps = 1e-3)\n")
r = ratio(ea, base).reset_index(); r = r[(r.N == 12) & (r.eps == 1e-3)]
g = r.groupby("gamma_target").time_per_success
say(f"- EA / RUS median by gamma: {g.median().round(3).to_dict()}; max deviation from median over gaps: "
    f"{(r.time_per_success - g.transform('median')).abs().max():.3f}; gaps per gamma: {r.groupby('gamma_target').size().min()}")

# ---------------------------------------------------------------- robustness
if os.path.exists(f"{RESULTS}/trials.csv"):
    t = pd.read_csv(f"{RESULTS}/trials.csv")
    say("\n## Other trial states (Sec. robust)\n")
    tr = t[t.metric == "rus"].copy()
    f = [x for x in fits if x["row"] == "Time, RUS"][0]
    co = fitrow  # noqa
    from qpfl.fits import fit
    c0, _ = fit(b, "time_per_success")
    pred = np.exp(c0[0] + c0[1] * np.log(1 / tr.Delta) + c0[2] * np.log(1 / tr.gamma) + c0[3] * np.log(1 / tr.eps))
    say(f"- Trials: {tr.trial.nunique()} kinds, {len(tr.drop_duplicates(['N', 'gap_target', 'trial']))} trials")
    say(f"- Measured / fitted by family: {(tr.time_per_success / pred).groupby(tr.family).median().round(2).to_dict()}")
    cj, _ = fit(tr, "time_per_success")
    say(f"- Joint fit: Delta^-{cj[1]:.2f} gamma^-{cj[2]:.2f} eps^-{cj[3]:.2f}")
    say(f"- Minimax / closed form by family: {(tr.time_per_success / tr.reference).groupby(tr.family).median().round(2).to_dict()}")
    e = t[t.metric == "ea_short"].set_index(["N", "gap_target", "trial", "eps"]).time_per_success
    rr = (e / tr.set_index(["N", "gap_target", "trial", "eps"]).time_per_success).dropna().reset_index()
    rr = rr.merge(tr[["N", "gap_target", "trial", "eps", "gamma"]], on=["N", "gap_target", "trial", "eps"])
    bins = pd.cut(rr.gamma, [0, 0.05, 0.2, 0.5, 0.97])
    say(f"- EA gain by gamma bin: {rr.groupby(bins, observed=True).time_per_success.median().round(2).to_dict()}")
    say(f"- Mean excited energy / W by family: {t.groupby('family').excited_mean_x.median().round(2).to_dict()}")

open(f"{RESULTS}/numbers.md", "w").write("# Numbers reproduced from the data\n\n" + "\n".join(out) + "\n")
print("\n".join(out))
