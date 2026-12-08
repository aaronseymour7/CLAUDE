# Companion code and data: resource costs of cosine ground-state filters on the dimerized J1–J2 chain

This directory is self-contained. It reproduces every table, figure and quoted number of the manuscript
*"Resource costs of cosine ground-state filters on the dimerized J1–J2 chain: what the levers of the quantum
projection filter buy"* from exact evolution. It needs only numpy, scipy, pandas and matplotlib, and it does not
import anything from the rest of the repository.

```bash
pip install -r requirements.txt
./run_all.sh                 # about 5 min on 4 cores; writes results/
python -m pytest tests -q    # quick consistency checks, about 1 s
```

## What is computed

All costs use exact evolution in the joint eigenbasis of H and S². A trial state enters only through its eigen-weights
w_n = |⟨E_n|ψ⟩|², and a cosine filter f(E) = ∏ cos(t_k E + φ_k) acts as a diagonal operator. Two costs are reported:
- **evolution time per success** (in 1/J1);
- **queries per success**, the number of calls to controlled e^{-iHt}.

Both are given under repeat-until-success (RUS) and under early abort (measure after each pulse, stop at the first
failure, shortest pulse first). No Hamiltonian-simulation method, gate count or hardware model is assumed.

## Layout

| Path | Contents |
|---|---|
| `qpfl/model.py` | The chain in the S^z = 0 sector, full spectrum with S² labels, singlet gap. Also the trial states: rotated ground state, dimer, Krylov, imaginary time. |
| `qpfl/filters.py` | Filter response, success probability and infidelity, and early-abort expected time and calls. Also the cheapest (design, R) meeting ε. |
| `qpfl/design.py` | Minimax pulse-time optimizer (soft-max objective, SLSQP, multistart), with and without phases. |
| `qpfl/ladder.py` | Doubling ladder: the reference curve (Eq. 5), worst-case sizing, and the early-abort bound (Eqs. ea, eaclosed). |
| `qpfl/qetu.py` | QETU linear-program polynomial (Dong, Lin and Tong, Eq. 11) and Kane, Gomes and Kreshchuk's τ_max stretch. |
| `qpfl/fits.py` | Log-log least squares with cluster-bootstrap intervals. |
| `data/grid.csv` | The 42 (N, dimerization δ) points: N = 8–14, singlet gap 0.32–3.5 J1. |
| `data/spectra/` | Spectrum and trial weights per point (6 overlaps γ = 0.01–0.9; 720 point × overlap × ε cases). |
| `data/designs/` | Every pulse design per point: minimax families and the two mean-f² designs of Stetcu, Baroni and Carlson (`pub_v3`, `pub_v4`). |
| `scripts/` | One script per analysis step (below). `make_spectra.py` and `make_designs.py` rebuild the data from scratch. |
| `results/` | Outputs, committed as a reference copy. |

## From script to paper

| Script | Output | Paper |
|---|---|---|
| `evaluate.py` | `choices.csv.gz` (cheapest valid setting per lever family, metric, point and ε), `evals.csv.gz` | Table I time rows; Table II; Sec. Query count |
| `ladder.py` | `ladder.csv` | Sec. III (reference curve, ladder at 0.96×); the 0.45 decomposition; early abort on the ladder; Appendix A; Appendix B (equal pulses) |
| `qetu.py` | `qetu.csv` | Sec. QETU, Fig. qetu, Table I QETU row |
| `trials.py` | `trials.csv` | Sec. Other trial states (six further families) |
| `tables.py` | `numbers.md`, `table1_fits.csv` | Every number above, in one file |
| `figures.py` | `fig_analytic`, `fig_regime`, `fig_weights`, `fig_qetu` | Figs. 1–4 |

`results/numbers.md` lists each quoted number next to the quantity it measures. Ranges are 10–90% unless marked as
95% bootstrap intervals.

## Rebuilding the data

- `scripts/make_spectra.py` diagonalizes each grid point and solves the trial rotation angle for each overlap. A full
  rebuild takes about 30 min, because the N = 14 points are slow. The rebuilt spectra and trial weights agree with the
  shipped files to machine precision (checked at N = 8, 10 and 14).
- `scripts/make_designs.py` reruns the minimax optimizer, which takes several minutes per point at small gaps. The
  rebuilt designs agree with the shipped ones (checked at N = 8, g = 0.42, c = 1 and c = 2).
- The mean-f² designs `pub_v3` and `pub_v4` come from Stetcu, Baroni and Carlson's own design code. They are copied
  unchanged, not rebuilt.

## Conventions

- H = J1 Σ [1 + (−1)^i δ] S_i·S_{i+1} + J2 Σ S_i·S_{i+2}, with J1 = 1 and J2 = 0.2411, on an open chain in the
  S^z = 0 sector.
- W = E_max − E0. The scaled gap is g = Δ/W.
- Pulse times in the design files are in scaled units; divide by W to get 1/J1.
- The main trial is ∏_i exp(∓iε SWAP_{i,i+1})|E0⟩, with the sign alternating in i. ε is set by the target overlap γ.
- E0 is assumed known exactly, as in the methods compared.
