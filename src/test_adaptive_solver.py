"""Verification checks for selective refinement; these are not model benchmarks."""
from __future__ import annotations

import importlib.util
import json
import numpy as np

from adaptive_solver import selective_refine
from thermal_core import assemble, fields, parameters, solve_case


def run():
    checks = []
    for regime in ("ordinary", "weak", "spatial", "barrier"):
        k, q, beta = fields(parameters(881, regime), 25)
        reference, mean, _ = solve_case(k, q, beta)
        K, load, _, B, _ = assemble(k, q, beta)
        b = np.asarray(B.sum(axis=1)).ravel()
        f0 = load-mean*b
        exact = reference.ravel()
        norm = float(np.sqrt(exact@(K@exact)))
        # A deliberately constructed near-solution checks the acceptance
        # branch; it is not a learned predictor or a performance experiment.
        for label, initial in (("verification_near_solution", .999*exact),
                               ("zero", np.zeros_like(exact))):
            result = selective_refine(K, f0, k, beta, initial, nc=6, tau=.02)
            error = result["w"].ravel()-exact
            true_error = float(np.sqrt(max(error@(K@error), 0.0))/norm)
            initial_error = initial-exact
            initial_norm = float(np.sqrt(max(initial_error@(K@initial_error), 0.0))/norm)
            assert result["certified"]
            assert true_error <= result["relative_bound"]+1e-10
            assert true_error <= initial_norm+1e-10
            assert result["times"]["end_to_end_seconds"] is None
            checks.append({"regime": regime, "start": label,
                           "stage": result["stage"], "true_relative_energy": true_error,
                           "certified_upper": result["relative_bound"],
                           "amg_available": result["amg_available"]})

    k, q, beta = fields(parameters(311, "ordinary"), 25)
    reference, mean, _ = solve_case(k, q, beta)
    K, load, _, B, _ = assemble(k, q, beta)
    b = np.asarray(B.sum(axis=1)).ravel()
    f0 = load-mean*b
    first = selective_refine(K, f0, k, beta, None, nc=6, tau=.2)
    second = selective_refine(K, f0, k, beta, None, nc=12, tau=.02)
    assert first["stage"] == "cycle1"
    assert second["stage"] == "cycle2"
    assert first["counts"]["coarse_solves"] == 1
    assert second["counts"]["jacobi_sweeps"] == 12
    assert all(record.get("coarse_energy_reduction", 0.0) >= 0 for record in second["history"])
    fallback = selective_refine(K, f0, k, beta, None, nc=6, tau=1e-8, max_cycles=0)
    assert fallback["certified"] and fallback["stage"] in ("amg_cg", "direct")
    installed = importlib.util.find_spec("pyamg") is not None
    if not installed:
        assert fallback["amg_available"] is False
        assert fallback["counts"]["cg_iterations"] == 0
        assert fallback["stage"] == "direct"
        assert any(item["stage"] == "amg_unavailable" for item in fallback["history"])
    zero = selective_refine(K, np.zeros_like(f0), k, beta, None, nc=6)
    assert zero["stage"] == "zero_solution"
    assert zero["relative_bound"] is None and zero["absolute_bound"] == 0.0
    assert zero["certified"] and not np.any(zero["w"])
    try:
        selective_refine(K, np.ones_like(f0), k, beta, None, nc=6)
    except ValueError as exc:
        assert "mean-free" in str(exc)
    else:
        raise AssertionError("An incompatible mean-free load was accepted")
    report = {"verification_cases": checks, "cycle1_checked": True,
              "cycle2_checked": True, "zero_load_checked": True,
              "incompatible_load_rejected": True,
              "pyamg_installed": installed, "fallback_stage": fallback["stage"]}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
