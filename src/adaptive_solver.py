"""Reference-free selective refinement of a Q1 thermal fluctuation.

The policy checks an algebraic FEM energy certificate, applies at most two
fixed symmetric smoothing/coarse-correction cycles, then tries SA-AMG-PCG and
finally a sparse direct solve if certification still fails.  Every decision
uses only the operator, load, coefficients, and current prediction.  No
reference-solution argument enters this module or its decisions.

All numerical components are conventional.  The comparison of interest is
the same frozen policy started from a learned fluctuation or from zero.
Measured neural inference cost is separate from the refinement timer and
must be supplied to obtain an end-to-end time.  The bounds concern the
discrete FEM energy, including diffusion and reaction.  They do not certify
pure flux error, continuum discretization error, or physical-model error.
"""
from __future__ import annotations

import math
import time
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, kron
from scipy.sparse.linalg import cg, splu

from certificates import reaction_weights, residual_energy_bounds, relative_energy_bounds


@lru_cache(maxsize=24)
def interpolation(n, nc):
    """Reusable grid-only bilinear prolongation; no coefficient-dependent cache."""
    n, nc = int(n), int(nc)
    if not 2 <= nc <= n:
        raise ValueError("Coarse node count must lie between 2 and n")
    positions = np.linspace(0.0, 1.0, n)*(nc-1)
    left = np.minimum(positions.astype(np.int64), nc-2)
    fraction = positions-left
    rows = np.repeat(np.arange(n), 2)
    columns = np.column_stack((left, left+1)).reshape(-1)
    values = np.column_stack((1.0-fraction, fraction)).reshape(-1)
    P1 = coo_matrix((values, (rows, columns)), shape=(n, nc)).tocsr()
    return kron(P1, P1, format="csr")


def selective_refine(K, f0, k, beta, initial, *, nc=12, tau=0.02,
                     J=3, damp=0.55, max_cycles=2, cg_rtol=1e-10,
                     cg_maxiter=2000, initial_cost_seconds=None,
                     operator_assembly_seconds=None, contrast_degree=None,
                     contrast_threshold_ratio=.2,
                     contrast_min_region_fraction=.02):
    """Return a selectively refined fluctuation and complete decision/timing data.

    Parameters
    ----------
    K : sparse (n*n, n*n) matrix
        The exact assembled Q1 Neumann operator for the supplied coefficients.
    f0 : flat vector or (n,n) array
        The mean-free load f - (sum(f)/integral(beta))*B@1.  Its sum must vanish
        up to floating-point assembly error.  The load is never modified.
    k, beta : scalar or (n-1,n-1) arrays
        Positive conductivity and nonnegative reaction with positive integral.
    initial : flat vector, (n,n) array, or None
        An initial fluctuation, or None for the matched zero-start policy.
        The routine restores its exact input-determined weighted mean first.
    nc, tau, J, damp, max_cycles
        Frozen policy settings.  At most two J-sweep/coarse/J-sweep cycles are
        allowed.  Select these settings using development cases only.
    initial_cost_seconds : float or None
        Measured predictor/preparation time before this function.  Without it,
        end_to_end_seconds is None; refinement_seconds remains available.
    operator_assembly_seconds : float or None
        Measured coefficient-dependent FEM assembly cost.  Supply 0 only for
        an explicitly reused operator.  End-to-end time stays None unless
        both this cost and the initial predictor cost are supplied.
    contrast_degree : None, 0, or 1
        None preserves the original geometric coarse-space policy.  Otherwise,
        add conductivity-only harmonic region modes with constant (0) or
        constant/linear (1) traces.  The same deterministic augmentation is
        available to the zero and neural starts.

    Returns
    -------
    dict
        ``w`` has the input field's shape; ``stage`` identifies the accepted or
        final attempted stage.  ``certified`` means the recomputed relative
        energy upper bound does not exceed tau.  SA-AMG availability/failures
        are explicit; a missing PyAMG installation is never called an AMG run.
        For exactly zero load, ``stage=zero_solution`` and relative_bound=None
        describe the exact zero field without assigning a relative error to
        a zero-norm reference solution.
    """
    started = time.perf_counter()
    rhs_input = np.asarray(f0, dtype=np.float64)
    n = math.isqrt(rhs_input.size)
    if n < 2 or n*n != rhs_input.size:
        raise ValueError("f0 must contain a square nodal grid")
    if rhs_input.ndim not in (1, 2) or (rhs_input.ndim == 2 and rhs_input.shape != (n, n)):
        raise ValueError("f0 must be a flat vector or square nodal field")
    rhs = rhs_input.reshape(-1).copy()
    if not np.all(np.isfinite(rhs)):
        raise ValueError("f0 contains a non-finite value")
    K = csr_matrix(K, dtype=np.float64)
    if K.shape != (n*n, n*n) or not np.all(np.isfinite(K.data)):
        raise ValueError("Operator shape or finite-value check failed")
    if int(nc) != nc or not 2 <= nc <= n:
        raise ValueError("Invalid coarse node count")
    if int(J) != J or J < 0 or int(max_cycles) != max_cycles or not 0 <= max_cycles <= 2:
        raise ValueError("J must be nonnegative and max_cycles must be 0, 1, or 2")
    if not np.isfinite(damp) or not 0 < damp < 8.0/9.0:
        raise ValueError("Q1 Jacobi contraction requires 0 < damp < 8/9")
    if not np.isfinite(tau) or not 0 < tau < 1:
        raise ValueError("tau must lie strictly between zero and one")
    if not 0 < cg_rtol < 1 or int(cg_maxiter) != cg_maxiter or cg_maxiter < 1:
        raise ValueError("Invalid CG stopping settings")
    if initial_cost_seconds is not None and (not np.isfinite(initial_cost_seconds) or initial_cost_seconds < 0):
        raise ValueError("initial_cost_seconds must be nonnegative or None")
    if operator_assembly_seconds is not None and (not np.isfinite(operator_assembly_seconds) or operator_assembly_seconds < 0):
        raise ValueError("operator_assembly_seconds must be nonnegative or None")
    if contrast_degree not in (None, 0, 1):
        raise ValueError("contrast_degree must be None, 0, or 1")
    if not 0 < contrast_threshold_ratio < 1 or not 0 < contrast_min_region_fraction < .5:
        raise ValueError("Invalid contrast-enrichment settings")
    k_input = np.asarray(k, dtype=np.float64)
    if k_input.ndim != 0 and k_input.shape != (n-1, n-1):
        raise ValueError("Conductivity must be scalar or cellwise (n-1,n-1)")
    if not np.all(np.isfinite(k_input)) or np.any(k_input <= 0):
        raise ValueError("Conductivity must be finite and positive")
    diagonal = K.diagonal()
    if np.any(diagonal <= 0):
        raise ValueError("The supplied FEM operator has a nonpositive diagonal")
    b = reaction_weights(beta, n).reshape(-1)
    H = float(np.sum(b))
    if H <= 0:
        raise ValueError("Integrated reaction must be positive")
    rhs_sum = float(np.sum(rhs))
    compatibility_tolerance = 256*np.finfo(float).eps*max(float(np.sum(np.abs(rhs))), np.finfo(float).tiny)
    if abs(rhs_sum) > compatibility_tolerance:
        raise ValueError("f0 has a nonzero total source and is not a mean-free load")
    if initial is None:
        output_shape = rhs_input.shape
        w = np.zeros_like(rhs)
    else:
        original = np.asarray(initial, dtype=np.float64)
        output_shape = original.shape
        if original.size != rhs.size or original.ndim not in (1, 2):
            raise ValueError("Initial fluctuation shape mismatch")
        if original.ndim == 2 and original.shape != (n, n):
            raise ValueError("Initial fluctuation must be flat or square")
        if not np.all(np.isfinite(original)):
            raise ValueError("Initial fluctuation contains a non-finite value")
        w = original.reshape(-1).copy()

    times = {name: 0.0 for name in (
        "balance_seconds", "contrast_basis_seconds", "coarse_setup_seconds", "coarse_solve_seconds",
        "relaxation_seconds", "certificate_seconds", "amg_setup_seconds",
        "amg_cg_seconds", "direct_setup_seconds", "direct_solve_seconds")}
    counts = {name: 0 for name in (
        "jacobi_sweeps", "coarse_solves", "cg_iterations", "certificate_evaluations")}
    history = []
    amg_available = None
    amg_error = None
    amg_info = None
    last_certificate = None
    contrast_info = {"enabled": contrast_degree is not None, "constructed": False,
                     "retained_modes": 0}

    def balanced(z):
        tick = time.perf_counter()
        answer = np.asarray(z, dtype=np.float64).reshape(-1).copy()
        answer += (rhs_sum-float(b@answer))/H
        times["balance_seconds"] += time.perf_counter()-tick
        return answer

    def assess(z, stage, **details):
        nonlocal last_certificate
        tick = time.perf_counter()
        action = K@z
        residual = action-rhs
        bound = residual_energy_bounds(residual, k, beta, n)
        L = float(2.0*rhs@z-z@action)
        lower, upper = relative_energy_bounds(
            bound["energy_lo_sq"], bound["energy_hi_sq"], L,
            known_norm_lower_sq=rhs_sum*rhs_sum/H)
        elapsed = time.perf_counter()-tick
        times["certificate_seconds"] += elapsed
        counts["certificate_evaluations"] += 1
        accepted = bool(np.isfinite(upper) and upper <= tau)
        last_certificate = {
            "relative_lower": float(lower), "relative_upper": float(upper),
            "absolute_lower": bound["eta_lo"], "absolute_upper": bound["eta_hi"],
            "poincare_absolute_upper": bound["eta_hi_poincare"],
            "comparison_absolute_upper": bound["eta_hi_comparison"],
            "variational_lower": L,
            "relative_algebraic_residual": float(np.linalg.norm(residual)/max(np.linalg.norm(rhs), np.finfo(float).tiny)),
            "weighted_mean_error": float((b@z-rhs_sum)/H),
        }
        history.append({"stage": stage, "certified": accepted,
                        "certificate_seconds": elapsed, **last_certificate, **details})
        return accepted

    def finish(stage, certified, relative_defined=True):
        elapsed = time.perf_counter()-started
        return {
            "w": w.reshape(output_shape), "stage": stage,
            "certified": bool(certified),
            "relative_bound": (last_certificate["relative_upper"] if relative_defined else None),
            "absolute_bound": (last_certificate["absolute_upper"] if last_certificate is not None else 0.0),
            "certificate": last_certificate,
            "times": {**times, "refinement_seconds": elapsed,
                      "initial_cost_seconds": initial_cost_seconds,
                      "operator_assembly_seconds": operator_assembly_seconds,
                      "predictor_plus_refinement_seconds": (None if initial_cost_seconds is None else elapsed+initial_cost_seconds),
                      "end_to_end_seconds": (None if initial_cost_seconds is None or operator_assembly_seconds is None
                                             else elapsed+initial_cost_seconds+operator_assembly_seconds)},
            "counts": dict(counts), "history": history,
            "amg_available": amg_available, "amg_error": amg_error,
            "amg_scipy_info": amg_info,
            "contrast": dict(contrast_info),
            "policy": {"nc": int(nc), "tau": float(tau), "J": int(J),
                       "damp": float(damp), "max_cycles": int(max_cycles),
                       "cg_rtol": float(cg_rtol), "cg_maxiter": int(cg_maxiter),
                       "contrast_degree": contrast_degree,
                       "contrast_threshold_ratio": float(contrast_threshold_ratio),
                       "contrast_min_region_fraction": float(contrast_min_region_fraction)},
            "load_sum": rhs_sum,
            "scope": "Discrete Q1 diffusion-plus-reaction energy of the mean-free problem",
        }

    if not np.any(rhs):
        w = np.zeros_like(rhs)
        history.append({"stage": "zero_solution", "certified": True,
                        "relative_upper": None, "absolute_upper": 0.0})
        return finish("zero_solution", True, relative_defined=False)

    w = balanced(w)
    if assess(w, "initial"):
        return finish("initial", True)

    if max_cycles:
        if contrast_degree is None:
            tick = time.perf_counter()
            P = interpolation(n, int(nc))
            coarse_operator = (P.T@K@P).tocsc()
            coarse_factor = splu(coarse_operator)
            Z = np.empty((n*n, 0), dtype=np.float64)
            times["coarse_setup_seconds"] += time.perf_counter()-tick
        else:
            from contrast_modes import harmonic_region_modes, setup_augmented_galerkin
            tick = time.perf_counter()
            cell_k = np.broadcast_to(np.asarray(k, dtype=float), (n-1, n-1))
            modes, mode_info = harmonic_region_modes(
                cell_k, threshold_ratio=contrast_threshold_ratio,
                min_region_fraction=contrast_min_region_fraction,
                polynomial_degree=contrast_degree)
            times["contrast_basis_seconds"] += time.perf_counter()-tick
            tick = time.perf_counter()
            setup = setup_augmented_galerkin(K, n, modes, nc=int(nc))
            P, coarse_factor, Z = setup["P"], setup["factor"], setup["Z"]
            times["coarse_setup_seconds"] += time.perf_counter()-tick
            contrast_info.update(mode_info, constructed=True, retained_modes=setup["extra_modes"])

        def smooth(z):
            tick = time.perf_counter()
            z = z.copy()
            for _ in range(int(J)):
                z += damp*(rhs-K@z)/diagonal
            counts["jacobi_sweeps"] += int(J)
            times["relaxation_seconds"] += time.perf_counter()-tick
            return z

        for iteration in range(1, int(max_cycles)+1):
            w = smooth(w)
            tick = time.perf_counter()
            coarse_rhs = P.T@(rhs-K@w)
            coefficients = coarse_factor.solve(coarse_rhs)
            # This is the exact Galerkin squared-energy reduction in exact
            # arithmetic.  It is computable without the unknown reference.
            energy_drop = float(coarse_rhs@coefficients)
            if energy_drop < -1e-12*max(float(np.linalg.norm(coarse_rhs)*np.linalg.norm(coefficients)), np.finfo(float).tiny):
                raise ArithmeticError("Coarse Galerkin correction has negative energy reduction")
            w += P@coefficients
            if Z.shape[1]:
                # Z is K-orthonormal and K-orthogonal to P in exact arithmetic.
                # Its squared coefficient norm is the additional Galerkin
                # energy reduction, with no reference solution required.
                enrichment_coefficients = Z.T@(rhs-K@w)
                w += Z@enrichment_coefficients
                energy_drop += float(enrichment_coefficients@enrichment_coefficients)
            counts["coarse_solves"] += 1
            times["coarse_solve_seconds"] += time.perf_counter()-tick
            w = balanced(w)
            w = balanced(smooth(w))
            stage = f"cycle{iteration}"
            if assess(w, stage, coarse_energy_reduction=max(0.0, energy_drop)):
                return finish(stage, True)

    # No reference data or observed error influences this fallback policy.
    tick = time.perf_counter()
    try:
        import pyamg
        amg_available = True
        hierarchy = pyamg.smoothed_aggregation_solver(
            K, B=np.ones((K.shape[0], 1)), symmetry="symmetric",
            strength="symmetric", aggregate="standard",
            smooth=("jacobi", {"omega": 4.0/3.0}),
            presmoother=("gauss_seidel", {"sweep": "symmetric"}),
            postsmoother=("gauss_seidel", {"sweep": "symmetric"}),
            max_levels=10, max_coarse=16, coarse_solver="splu")
        preconditioner = hierarchy.aspreconditioner(cycle="V")
        times["amg_setup_seconds"] += time.perf_counter()-tick
        w = balanced(w)
        tick = time.perf_counter()

        def callback(_):
            counts["cg_iterations"] += 1

        candidate, amg_info = cg(K, rhs, x0=w, M=preconditioner,
                                 rtol=cg_rtol, atol=0.0, maxiter=int(cg_maxiter),
                                 callback=callback)
        times["amg_cg_seconds"] += time.perf_counter()-tick
        if np.all(np.isfinite(candidate)):
            w = balanced(candidate)
            if assess(w, "amg_cg", scipy_info=int(amg_info)):
                return finish("amg_cg", True)
        else:
            amg_error = "SA-AMG-PCG returned a non-finite field"
    except ImportError as exc:
        amg_available = False
        amg_error = f"{type(exc).__name__}: {exc}"
        times["amg_setup_seconds"] += time.perf_counter()-tick
    except (RuntimeError, ValueError, ArithmeticError, TypeError) as exc:
        amg_error = f"{type(exc).__name__}: {exc}"
        # If setup failed, record its elapsed cost.  Solve errors are visible
        # in total refinement time even if no completed solve duration exists.
        if times["amg_setup_seconds"] == 0:
            times["amg_setup_seconds"] += time.perf_counter()-tick
    if amg_error is not None:
        history.append({"stage": "amg_unavailable" if amg_available is False else "amg_failed",
                        "certified": False, "reason": amg_error})

    tick = time.perf_counter()
    direct_factor = splu(K.tocsc())
    times["direct_setup_seconds"] += time.perf_counter()-tick
    tick = time.perf_counter()
    w = direct_factor.solve(rhs)
    times["direct_solve_seconds"] += time.perf_counter()-tick
    if not np.all(np.isfinite(w)):
        raise ArithmeticError("Direct fallback returned a non-finite field")
    w = balanced(w)
    accepted = assess(w, "direct")
    return finish("direct", accepted)
