"""R2: measured suppression rate of every design in the bank (Trotter-free, design level, no chain needed).

    python j1j2/lever_rates.py BANKDIR OUT.csv
Per design: delta = sqrt(max leak on [g, 1]) relative to f(0) (amplitude), e-folds ln(1/delta), and the time-bandwidth
product g T_s (= Delta T). Rate per family = slope of ln(1/delta) vs g T_s across c, offset = intercept.
"""
import glob, json, sys, numpy as np, pandas as pd
rows = []
for fn in sorted(glob.glob(f"{sys.argv[1]}/bank_*.json")):
    b = json.load(open(fn))
    for k, d in b["bank"].items():
        rows.append(dict(N=b["N"], gap_target=b["gap_target"], gapk=b["gapk"], g=b["g"], design=k, kind=d["kind"],
                         c=d.get("c"), m=d["m"], T_s=d["T"], gT=b["g"] * d["T"], max_leak=d["max_leak"], f0=d["f0"],
                         efolds=0.5 * np.log(1 / d["max_leak"])))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
