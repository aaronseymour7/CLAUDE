"""Exponent fits with cluster-bootstrap CIs (resampling (N, gap) points) and leave-range-out sensitivity.
Unweighted OLS of ln(cost) on ln(1/Delta), ln(1/gamma), ln(1/eps) [, ln N].
    python j1j2/lever_fit_ci.py CHOICES.csv TROTTER_CX.csv OUT.csv"""
import sys, numpy as np, pandas as pd
ORIG = ['0.55', '0.8', '1.15', '1.65', '2.35', '3.2']


def fit(d, y, useN):
    cols = [np.ones(len(d)), np.log(1 / d.Delta), np.log(1 / d.gamma), np.log(1 / d.eps)] + ([np.log(d.N)] if useN else [])
    X = np.c_[tuple(cols)]; co, *_ = np.linalg.lstsq(X, np.log(d[y]), rcond=None)
    r = np.log(d[y]) - X @ co
    return co, r


def boot(d, y, useN, B=2000, seed=0):
    rng = np.random.default_rng(seed); keys = d.groupby(['N', 'gap_target']).indices; ks = list(keys)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(ks), len(ks))
        idx = np.concatenate([keys[ks[i]] for i in pick]); out.append(fit(d.iloc[idx], y, useN)[0])
    return np.array(out)


def main(choices, trot, out):
    ch = pd.read_csv(choices, low_memory=False); ch['gap_target'] = ch.gap_target.astype(str)
    ch = ch[(ch.knob == 'singlet') & (ch.route == 'H only') & (ch.family == 'v5, R <= 8')].assign(Delta=lambda d: d.g * d.W)
    t = pd.read_csv(trot); t['gap_target'] = t.gap_target.astype(str)
    sets = {'time RUS': (ch[ch.metric == 'rus'], 'time_per_success', False),
            'time EA': (ch[ch.metric == 'ea_short'], 'time_per_success', False),
            'CX RUS (balanced)': (t[(t.metric == 'rus') & t.gap_target.isin(ORIG)], 'cx_per_success', True),
            'CX EA (balanced)': (t[(t.metric == 'ea_short') & t.gap_target.isin(ORIG)], 'cx_per_success', True)}
    rows = []
    names = ['Delta', 'gamma', 'eps', 'N']
    for lab, (d, y, useN) in sets.items():
        d = d.reset_index(drop=True); co, r = fit(d, y, useN); bs = boot(d, y, useN)
        R2 = 1 - r.var() / np.log(d[y]).var()
        row = dict(fit=lab, n=len(d), clusters=d.groupby(['N', 'gap_target']).ngroups, R2=R2, rms_log=r.std(),
                   max_abs_resid=np.abs(r).max())
        for k, nm in enumerate(names[:len(co) - 1]):
            row[nm] = co[k + 1]; row[nm + '_lo'], row[nm + '_hi'] = np.percentile(bs[:, k + 1], [2.5, 97.5])
        # sensitivity: leave out ranges
        for tag, mask in {'no eps1e-4': d.eps != 1e-4, 'no gamma<=0.03': d.gamma > 0.035, 'no g>0.3': d.g <= 0.3,
                          'no N=8': d.N != 8, 'no Delta<0.5': d.Delta >= 0.5}.items():
            c2, _ = fit(d[mask], y, useN)
            row[f'Delta[{tag}]'] = c2[1]; row[f'gamma[{tag}]'] = c2[2]
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 60):
        print(df.round(3).T)
    # correlations between regressors
    d = sets['time RUS'][0]
    print(np.corrcoef(np.c_[np.log(d.g * d.W), np.log(d.gamma), np.log(d.eps), np.log(d.N)].T).round(2))
    d = sets['CX RUS (balanced)'][0]
    print(np.corrcoef(np.c_[np.log(d.Delta), np.log(d.gamma), np.log(d.eps), np.log(d.N)].T).round(2))


if __name__ == '__main__':
    main(*sys.argv[1:4])
