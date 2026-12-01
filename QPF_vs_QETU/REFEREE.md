# Referee report (summary)

An independent reviewer (a separate Claude agent) read the code against these sources:
- Stetcu, Baroni, Carlson, arXiv:2211.10545 (main text and Supplemental Material);
- the authors' design notebook, `ORNL/reference/optimize_times_phases.ipynb`;
- Dong, Lin, Tong, arXiv:2204.05955;
- Kane et al., arXiv:2310.13757.

The reviewer also checked each point numerically. **Verdict: approved**, after one blocker and two minor fixes, all applied.

| | Item | Verdict | How it was checked |
|--|--|--|--|
| a | QPF step and post-selection (Eq. 1–2) | matches | Y_a is Clifford-equivalent to Z_a. On eigenstates the step gives ∏cos(t_i E + δ_i) to 1e-7. |
| b | J² ladder: π/4, halving | matches | Zeroes J = 1..N/2 for N = 8–16. |
| c | Energy design (pseudo-spectrum, objective, T = π/Δ, t_i ≤ T/3, v3 phase constraint, v4, SLSQP from the halving start) | matches the notebook | Reproduces the notebook output: cost 1.3187e-1, fdiff 2.498529e-3. The m scan (4–12, lowest design cost) is a choice. |
| d | Shortest pulse first; block repetition | matches | Supplemental Material. |
| e | Energy stage designed on the post-J² (singlet) gap | matches | The paper's Heisenberg example. |
| f | Early-abort accounting | matches | The protocol measures after every step. |
| g | QETU mapping, η = 0.1, σ's, μ mid-gap | matches | DLT Sec. IV; Kane Eq. 3–4. |
| h | Eq. (11) linear program, c = 0.999 | matches | |
| i | Phases: Eq. 12–13, Theorem 16, the (−1)^(d/2) sign | matches | Circuit amplitude = +F to 1e-14, for d ≡ 0 and 2 mod 4. |
| j | Control-free circuit, alternating signs, η as an ancilla phase, d queries | matches | DLT Cor. 17. Matches F(x) to 3e-7. |
| k | τ_max | matches | Kane Eq. 17. States that wrap past π stay in the stop band. |
| l | QETU on the global gap | standard setting | Sensitivity row added: QETU on the singlet gap, singlet-knob trials only. |
| m | Fairness | same oracle, gate model and selection rule | The one bias it found ran against QPF, and was fixed (see below). |

## Fixes applied
1. **Blocker, `QPF/qpf.py` `pulses()`.** The designed times were snapped to one step-size grid per stage.
   - At one Trotter step, every energy pulse became t_max, and the J² ladder became [π/4, π/4].
   - Fix: the designed times are now applied exactly, with n_i = ceil(t_i/dt).
   - The same snapping is in the ORNL engine (`j1j2/trotter.uniform_steps`), which the manuscript Section A QPF maps use.
2. **Zero-length design pulses are dropped.** m now counts only the nonzero pulses.
3. **The QETU phase-fit residual is checked** in `build()` (see "After the review" for the threshold).

On the re-review, the reviewer confirmed that the applied filter matches ∏cos up to Trotter error. That error shrinks as n grows and is covered by the selection rule.

## After the review
The residual check from fix 3 caught one more issue.
- **What failed.** With τ_max at d ≳ 60 and small gaps, the DLT optimisation start (π/4, 0, …, 0) can stall, leaving a phase-fit residual of about 1e-3. The reason is that |F| comes within 1e-3 of 1.
- **What changed in `build()`.**
  - It now tries a warm start from the degree d − 2 solution.
  - It polishes with damped Newton steps.
  - It keeps the best fit and records the residual in `results.csv` (`qsp_resid`). The fit is rejected only above 1e-2.
- **Why the comparison stays valid.** Selection uses the simulated fidelity of the circuit that is actually applied, so a poor fit can only make QETU look worse.
- **Earlier ORNL QETU runs.** The QETU runs in the ORNL code (`ornl/qetu_paper`, today's `qpf_vs_qetu_gaps`) had no residual check. Any stalled fits there biased those runs against QETU.
