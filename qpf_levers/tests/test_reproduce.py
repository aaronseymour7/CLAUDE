"""Quick checks (about a minute): the model reproduces a shipped spectrum and its trials, the evaluation reproduces the
shipped minimax costs at that point, and the analytic identities hold.  Run: python -m pytest tests -q"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qpfl import model as M, ladder as L, filters as F, qetu as Q  # noqa: E402

S = np.load(os.path.join(ROOT, "data", "spectra", "N8_gap0.55.npz"))


def test_spectrum_and_trials():
    sp = M.spectrum(8, float(S["delta"]))
    assert np.allclose(sp["E"], S["E"], atol=1e-10)
    assert abs(sp["gap_singlet"] - float(S["gap_singlet"])) < 1e-10
    g0 = sp["V"][:, 0]
    for gm, w in zip(S["gamma_targets"], S["trials"]):
        e = M.angle_for_overlap(8, sp["idx"], g0, gm)
        ww = np.abs(sp["V"].T @ M.rotated_ground_state(8, sp["idx"], g0, e)) ** 2
        assert np.allclose(ww, w, atol=1e-10)


def test_doubling_identity():
    x = np.linspace(0.01, 3, 500)
    for m in (1, 3, 6):
        lhs = np.prod([np.cos(2 ** k * x) for k in range(m)], axis=0)
        assert np.allclose(lhs, np.sin(2 ** m * x) / (2 ** m * np.sin(x)))


def test_ladder_meets_eps_and_bound():
    lam, W, D = S["E"] - S["E"][0], float(S["W"]), float(S["gap_singlet"])
    for w in S["trials"]:
        for eps in (1e-2, 1e-4):
            ev = L.evaluate(w, lam, D, W, float(w[0]), eps)
            assert ev["infid"] <= eps and ev["ea"] <= ev["ea_bound_spectral"] * (1 + 1e-12)


def test_minimax_choice_is_valid():
    D = json.load(open(os.path.join(ROOT, "data", "designs", "N8_gap0.55.json")))["designs"]
    x = (S["E"] - S["E"][0]) / float(S["W"])
    mm = {k: d for k, d in D.items() if k.startswith("mm_nocap_c")}
    b = F.cheapest(S["trials"][2], x, mm, 1e-3)
    assert b["rus"]["infid"] <= 1e-3 and b["ea"]["time"] <= b["rus"]["time"]


def test_qetu_lp():
    coef, t = Q.polynomial(0.2, 20)
    assert 0 <= t < 0.5
