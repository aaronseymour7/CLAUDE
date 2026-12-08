# Numbers reproduced from the data

## Table I: exponent fits (95% cluster-bootstrap intervals)

| row | gap | gamma | eps | R^2 | n |
|---|---|---|---|---|---|
| Time, RUS | 1.03 [1.02, 1.03] | 1.14 [1.13, 1.14] | 0.11 [0.11, 0.12] | 0.996 | 720 |
| Time, abort | 0.93 [0.89, 0.97] | 0.61 [0.58, 0.64] | 0.07 [0.07, 0.07] | 0.970 | 720 |
| Queries, RUS (in g) | 0.22 [0.21, 0.23] | 1.13 [1.12, 1.14] | 0.10 [0.10, 0.11] | 0.994 | 720 |
| Queries, abort (in g) | 0.23 [0.20, 0.26] | 0.78 [0.77, 0.80] | 0.06 [0.05, 0.06] | 0.983 | 720 |
| Queries, QETU (in g) | 0.92 [0.89, 0.94] | 1.14 [1.13, 1.15] | 0.11 [0.11, 0.12] | 0.994 | 720 |

Regressor correlations: max |r| = 0.01
Reference curve fitted the same way: exponents [0.96 1.19 0.14] (gap, gamma, eps)

## Table II: levers, time per success relative to minimax RUS, median (10-90%)

- Minimax vs mean-f2: 0.71 (0.50-0.90); by eps {0.0001: 0.62, 0.001: 0.81, 0.01: 0.75}
- Single block, R = 1: 1.00 (1.00-1.00)
- Per-pulse cap T/3: 1.00 (1.00-1.25); T/2: 1.00 (1.00-1.21)
- m = 4 fixed (vs c in {1.5, 2}): 2.00 (1.00-2.25)
- m = 6 fixed (vs c in {1.5, 2}): 1.00 (1.00-1.50)
- m = 8 fixed (vs c in {1.5, 2}): 1.00 (1.00-1.00)
- phases p0 = 0.5 (vs c in {1, 1.5}): 1.33 (1.00-2.01)
- phases p0 = 0.7 (vs c in {1, 1.5}): 1.07 (0.95-1.43)
- phases p0 = 0.9 (vs c in {1, 1.5}): 1.11 (0.75-1.12)
- Early abort, shortest first: 0.44 (0.10-0.94); by gamma {0.01: 0.1, 0.03: 0.14, 0.1: 0.25, 0.3: 0.48, 0.6: 0.74, 0.9: 0.95}
- Shortest- vs longest-first: 0.77 (0.26-1.00)
- Original T and cap T/3 (minimax) vs mean-f2 best: 1.00 (0.81-1.80)

## Reference curve (Sec. III) and the factor 0.45 (Sec. IV)

- Ladder meets eps at 100% of points; p/gamma = 1.00 (1.00-1.00)
- Integer ladder / closed form: 0.96 (0.77-1.13)
- Minimax / closed form: 0.45 (0.39-0.54); mean-f2 best / closed form: 0.64 (0.49-0.90)
- Minimax realized / worst-case sizing: 1.00 (0.80-1.00)
- Ladder realized / worst-case sizing: 0.66 (0.50-0.80) (Appendix A)
- Ladder realized infidelity / eps when worst-case sized: median 0.00456
- Minimax / ladder, both worst case: 0.51 (0.45-0.61); both realized: 0.76 (0.61-1.02)

## Early abort on the ladder (Eqs. ea, eaclosed)

- Eq. (ea) holds at 100% of points; realized / Eq. (ea): 0.83 (0.49-0.99)
- Realized / worst-case form (tau_b = T_block, integer m and R): 0.78 (0.29-0.98); realized / continuous form Eq. (eaclosed): 0.60 (0.26-0.98)
- Ladder EA / RUS by gamma: {0.01: 0.05, 0.03: 0.08, 0.1: 0.17, 0.3: 0.38, 0.6: 0.66, 0.9: 0.92}

## Equal pulses (power-cosine) vs minimax (Appendix B)

- RUS: 3.35 (1.65-9.37); g < 0.06: 9.1; g > 0.2: 1.9
- Early abort for both: 2.23 (1.18-6.34); g < 0.06: 5.9; g > 0.2: 1.3
- Equal-pulse time per success ~ Delta^-1.88 W^0.87

## Query counts (Sec. Query count)

- Queries per attempt (RUS): median 8 (4-12); by N {8: 6.0, 10: 7.0, 12: 8.0, 14: 8.0}
- Queries per attempt ~ -1.5 + 1.6 ln(W/Delta) + 1.4 L, R^2 = 0.86
- Early abort / RUS queries: 0.56 (0.21-0.96); by gamma {0.01: 0.21, 0.03: 0.28, 0.1: 0.38, 0.3: 0.63, 0.6: 0.82, 0.9: 0.97}
- W/Delta range: 2.3-29.0

## QETU (Sec. QETU)

- p / [gamma (c - t)^2]: 1.00 (1.00-1.01)
- d g vs ln(1/gamma eps): slope 0.48, R^2 = 0.80
- tau_max: d_DLT / d_tau_max = 1.77 (1.50-1.93), k = 1.80; time tau_max / DLT = 1.01 (0.95-1.08)
- QETU time / RUS QPF: 1.05 (0.84-1.27)
- QETU DLT queries / QPF RUS: 4.11 (1.78-7.94); / QPF early abort: 8.50 (2.78-23.83), at gamma = 0.01: 23.1
- QETU tau_max queries / QPF RUS: 2.35 (1.25-4.19); / QPF early abort: 4.84 (1.71-12.98), at gamma = 0.01: 12.5

## Regimes (N = 12, eps = 1e-3)

- EA / RUS median by gamma: {0.01: 0.105, 0.03: 0.141, 0.1: 0.228, 0.3: 0.486, 0.6: 0.735, 0.9: 0.944}; max deviation from median over gaps: 0.047; gaps per gamma: 11

## Other trial states (Sec. robust)

- Trials: 15 kinds, 460 trials
- Measured / fitted by family: {'dimer': 1.01, 'ite': 1.07, 'lanczos': 0.99, 'rbrick': 1.0, 'wdimer': 1.08, 'wlanczos': 1.04}
- Joint fit: Delta^-1.05 gamma^-1.16 eps^-0.12
- Minimax / closed form by family: {'dimer': 0.52, 'ite': 0.45, 'lanczos': 0.54, 'rbrick': 0.44, 'wdimer': 0.48, 'wlanczos': 0.48}
- EA gain by gamma bin: {Interval(0.0, 0.05, closed='right'): 0.19, Interval(0.05, 0.2, closed='right'): 0.33, Interval(0.2, 0.5, closed='right'): 0.54, Interval(0.5, 0.97, closed='right'): 0.84}
- Mean excited energy / W by family: {'dimer': 0.12, 'ite': 0.22, 'lanczos': 0.07, 'rbrick': 0.28, 'wdimer': 0.16, 'wlanczos': 0.15}
