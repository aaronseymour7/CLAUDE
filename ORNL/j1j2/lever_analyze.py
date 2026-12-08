"""Pick the cheapest valid setting per lever family from evals.csv.gz (Trotter-free) and summarise.

    python j1j2/lever_analyze.py OUTDIR
Writes OUTDIR/choices.csv (one row per point x eps x route x family x metric) and prints the summaries.
Metrics (all energy-stage evolution time in 1/J1, exact evolution):
  rus  time per success = R T / (W p)
  aa   time per success with amplitude amplification = R T / W x min_k (2k+1)/sin^2((2k+1) asin sqrt p)
  ea_block / ea_short / ea_long   early abort (measure after each pulse, stop at the first failure), per success
Each family re-chooses its own setting (design option, R) per metric, so early abort is chosen on its own cost.
"""
import sys, numpy as np, pandas as pd

OUT = sys.argv[1]
EPS = (1e-2, 1e-3, 1e-4)


def aa_calls(p):
    th = np.arcsin(np.sqrt(np.clip(p, 1e-15, 1)))
    best = 1 / p
    for k in range(1, 60):
        P = np.sin((2 * k + 1) * th) ** 2
        best = np.minimum(best, np.where((2 * k + 1) * th <= np.pi / 2 + th, (2 * k + 1) / np.maximum(P, 1e-15), np.inf))
    return best


def families(d):
    k = d.design
    nocap = k.str.match(r"mm_nocap_c[\d.]+$")
    F = {
        "published (t_i) v4": (k == "pub_v4") & (d.R <= 4),
        "published (t_i, d_i) v3": (k == "pub_v3") & (d.R <= 4),
        "published best": k.isin(["pub_v3", "pub_v4"]) & (d.R <= 4),
        "minimax, authors' T and cap": (k == "mm_cap3_c1.0") & (d.R <= 4),
        "minimax, cap T/3, c free": k.str.startswith("mm_cap3_") & (d.R <= 4),
        "minimax, cap T/2, c free": k.str.startswith("mm_cap2_") & (d.R <= 4),
        "minimax v5 (no cap, c free)": nocap & (d.R <= 4),
        "v5, R = 1 only": nocap & (d.R == 1),
        "v5, R <= 8": nocap,
        "v5, c in {1, 1.5}": k.isin(["mm_nocap_c1.0", "mm_nocap_c1.5"]) & (d.R <= 4),
        "v5, c in {1.5, 2}": k.isin(["mm_nocap_c1.5", "mm_nocap_c2.0"]) & (d.R <= 4),
        "v5 + phases, all p0": (k.str.startswith("ph_") | k.isin(["mm_nocap_c1.0", "mm_nocap_c1.5"])) & (d.R <= 4),
    }
    for p0 in ("0.5", "0.7", "0.9"):
        F[f"phases p0 = {p0}, c in {{1, 1.5}}"] = k.isin([f"ph_p{p0}_c1.0", f"ph_p{p0}_c1.5"]) & (d.R <= 4)
    for m in (4, 6, 8):
        F[f"m = {m} fixed, c in {{1.5, 2}}"] = k.isin([f"mm_nocap_m{m}_c1.5", f"mm_nocap_m{m}_c2.0"]) & (d.R <= 4)
    return F


def main():
    d = pd.read_csv(f"{OUT}/evals.csv.gz")
    d["rus"] = d.time_E / d.p
    d["aa"] = d.time_E * aa_calls(d.p.values)
    for o in ("block", "short", "long"):
        d[f"ea_{o}"] = d[f"ea_{o}"] / d.p
    keys = ["N", "gap_target", "knob", "gamma_target", "route"]
    F = families(d)
    out = []
    for eps in EPS:
        ok = d.infid <= eps
        for fam, mask in F.items():
            sub = d[ok & mask]
            for met in ("rus", "aa", "ea_block", "ea_short", "ea_long"):
                i = sub.groupby(keys)[met].idxmin()
                c = sub.loc[i, keys + ["delta", "W", "g", "gamma", "p_J", "design", "c", "m", "R", "T_s", "time_E", "p", "infid", met]]
                c = c.rename(columns={met: "time_per_success"})
                c["eps"], c["family"], c["metric"] = eps, fam, met
                out.append(c)
    ch = pd.concat(out, ignore_index=True)
    ch.to_csv(f"{OUT}/choices.csv", index=False)
    return ch


if __name__ == "__main__":
    main()
