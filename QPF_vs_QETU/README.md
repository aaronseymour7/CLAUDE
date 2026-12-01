# QPF vs QETU: bare-bones comparison (dimerised J1-J2 chain, exact diagonalisation)

```
QPF_vs_QETU/
  chain.py      model (S^z = 0 sector, SWAP sums), exact spectrum, Trotter simulator, gate model, trial knobs
  compare.py    the comparison: python compare.py [--N 8 10 12] [--gaps ...] [--gammas ...] [--eps ...]
  QPF/qpf.py    Stetcu, Baroni, Carlson, PRC 108, L031306 (2023), arXiv:2211.10545
  QETU/qetu.py  Dong, Lin, Tong, PRX Quantum 3, 040305 (2022), arXiv:2204.05955; tau_max from Kane et al., arXiv:2310.13757
  results.csv, fig_compare.png   output of the default run (N = 8, 10, 12)
```
Needs numpy, scipy, pandas and matplotlib. The default run takes about 30–45 minutes on 4 cores. N up to 16 works, but it is slow.

## What is compared
- **Model.** H = J1 Σ(1 + (−1)^i δ) S_i·S_{i+1} + J2 Σ S_i·S_{i+2}, open, J2 = 0.2411. δ is solved per N so that the singlet gap hits each target (0.55 … 3.2 J1).
- **Trials.** A knob on the exact ground state with weight γ:
  - staggered Rz, which breaks S²;
  - singlet SWAP brick, which keeps S².
- **QPF.** The J² halving ladder from π/4, then the authors' designed energy pulses on the singlet gap: the v3 (t, δ) and v4 (t) designs, T = π/Δ, m = 4–12. The block is repeated R ≤ 4 times.
  - Costed per full attempt, and with early abort (it measures after each pulse and stops at the first failure).
- **QETU.** Control-free; Eq. (11) design with c = 0.999 and η = 0.1, on the global gap (no symmetry stage).
  - "QETU (DLT)": τ = (π − 2η)/2.
  - "QETU tau_max": Kane et al.'s Eq. (17) query time.
  - "QETU tau_max, singlet gap": sensitivity row, singlet-knob trials only.
- **Same for both methods:**
  - the oracle exp(−i t Hs ⊗ Z_a) with second-order Trotter;
  - 6 CNOT per controlled-SWAP block, n(2B − 2) + 1 blocks per pulse;
  - exact E0, Emax and gaps;
  - the selection rule: the cheapest settings with 1 − F ≤ ε, also passing one Trotter step finer.
- **Costs.** CNOT per success and Hamiltonian evolution time per success (1/J1). The J² stage time is not H-time.

## Referee
An independent review checked the code against the three papers and the authors' design notebook, both by reading them and numerically. Its report is summarised in `REFEREE.md`.
