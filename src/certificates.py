"""Discrete energy bounds for Q1 Neumann reaction--diffusion on the unit square.

The mesh has ``n`` nodes along each axis and row-major (y, x) ordering.
Conductivity and reaction coefficients are scalar or cellwise constant arrays.
All routines use float64 and the consistent, not lumped, FEM mass matrix.

These are bounds on algebraic error relative to the specified FEM system.
They do not include continuum discretization error.  ``spatial`` below means
the error after its reaction-weighted mean has been removed: its norm still
contains both diffusion and reaction energy.  It is not a pure flux norm.
The inequalities are exact-arithmetic statements, evaluated in floating point;
this implementation does not perform outward-rounded interval arithmetic.

Constant-coefficient comparison uses the Loewner inequalities
  k_min A0 + beta_min M <= K <= k_max A0 + beta_max M.
The reference inverses use a cached 1D generalized eigendecomposition.  Their
constant mode is evaluated analytically, avoiding division by a roundoff
eigenvalue when beta is small.  If beta_min=0, a finite upper comparison is
available for the zero-sum deflated residual through the Neumann pseudoinverse.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, eigh, cho_factor, cho_solve


def _grid(values, n=None):
    array = np.asarray(values, dtype=np.float64)
    shape = array.shape
    if n is None:
        if array.ndim == 2 and array.shape[0] == array.shape[1]:
            n = array.shape[0]
        elif array.ndim == 1:
            n = math.isqrt(array.size)
        else:
            raise ValueError("Expected a flat nodal vector or a square nodal field")
    n = int(n)
    if n < 2 or array.size != n*n or array.ndim not in (1, 2):
        raise ValueError("Nodal shape does not match n by n")
    if array.ndim == 2 and array.shape != (n, n):
        raise ValueError("A two-dimensional nodal input must have shape (n, n)")
    if not np.all(np.isfinite(array)):
        raise ValueError("Nodal input contains a non-finite value")
    return array.reshape(n, n), n, shape


def _cells(values, n, name, strictly_positive=False):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = np.full((n-1, n-1), float(array), dtype=np.float64)
    if array.shape != (n-1, n-1) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and scalar or cellwise (n-1, n-1)")
    if np.any(array <= 0) if strictly_positive else np.any(array < 0):
        raise ValueError(f"{name} violates its positivity condition")
    return array


@lru_cache(maxsize=12)
def _one_dimensional(n):
    """Consistent 1D mass/stiffness, mass Cholesky, weights and eigenvectors."""
    n = int(n)
    if n < 2:
        raise ValueError("n must be at least two")
    h = 1.0/(n-1)
    diagonal = np.full(n, 2.0*h/3.0)
    diagonal[[0, -1]] = h/3.0
    offdiagonal = np.full(n-1, h/6.0)
    mass = np.diag(diagonal) + np.diag(offdiagonal, 1) + np.diag(offdiagonal, -1)
    kd = np.full(n, 2.0/h)
    kd[[0, -1]] = 1.0/h
    stiffness = np.diag(kd) + np.diag(np.full(n-1, -1.0/h), 1)
    stiffness += np.diag(np.full(n-1, -1.0/h), -1)
    band = np.zeros((2, n), dtype=np.float64)
    band[0] = diagonal
    band[1, :-1] = offdiagonal
    factor = cholesky_banded(band, lower=True, check_finite=False)
    weights = np.full(n, h)
    weights[[0, -1]] = h/2.0
    # All 2D coefficient changes reuse this same one-dimensional decomposition.
    eigenvalues, vectors = eigh(stiffness, mass, check_finite=False)
    eigenvalues[0] = 0.0
    if np.any(eigenvalues[1:] <= 0):
        raise ArithmeticError("Unexpected nonpositive nonconstant reference eigenvalue")
    for item in (mass, stiffness, factor, weights, eigenvalues, vectors):
        item.flags.writeable = False
    return mass, stiffness, factor, weights, eigenvalues, vectors


def mass_weights(n):
    """Return M @ 1 as an (n, n) array; its entries sum to one."""
    weights = _one_dimensional(int(n))[3]
    return np.outer(weights, weights)


def mass_inverse(rhs, n=None):
    """Apply (T1 tensor T1)^(-1) with two tridiagonal Cholesky solves.

    Work after the cached 1D setup is O(n^2).  Input/output shapes agree.
    """
    grid, n, shape = _grid(rhs, n)
    factor = _one_dimensional(n)[2]
    first = cho_solve_banded((factor, True), grid, check_finite=False)
    answer = cho_solve_banded((factor, True), first.T, check_finite=False).T
    return answer.reshape(shape)


def reaction_weights(beta, n):
    """Return B @ 1 using exact cell integrals of cellwise beta times Q1."""
    beta = _cells(beta, n, "beta")
    corner = beta/(4.0*(n-1)**2)
    result = np.zeros((n, n), dtype=np.float64)
    result[:-1, :-1] += corner
    result[:-1, 1:] += corner
    result[1:, :-1] += corner
    result[1:, 1:] += corner
    return result


def _reference_spectral(rhs, conductivity, reaction, n=None, zero_sum=False):
    grid, n, shape = _grid(rhs, n)
    conductivity = float(conductivity)
    reaction = float(reaction)
    if not np.isfinite(conductivity) or conductivity <= 0:
        raise ValueError("Reference conductivity must be finite and positive")
    if not np.isfinite(reaction) or reaction < 0:
        raise ValueError("Reference reaction must be finite and nonnegative")
    _, _, _, _, eigenvalues, vectors = _one_dimensional(n)
    total = float(np.sum(grid, dtype=np.float64))
    tolerance = 128.0*np.finfo(float).eps*max(float(np.sum(np.abs(grid))), np.finfo(float).tiny)
    if zero_sum:
        if abs(total) > tolerance:
            raise ValueError("zero_sum=True supplied with an incompatible residual")
        total = 0.0
    if reaction == 0.0 and abs(total) > tolerance:
        raise ValueError("Pure Neumann reference inverse needs a zero-sum load")
    if reaction == 0.0:
        total = 0.0
    # Remove the exact constant functional before transformation.  Roundoff in
    # its transformed (0,0) coefficient is never divided by a tiny reaction.
    remaining = grid - float(np.sum(grid))*mass_weights(n)
    coefficients = vectors.T @ remaining @ vectors
    coefficients[0, 0] = 0.0
    denominator = conductivity*(eigenvalues[:, None] + eigenvalues[None, :]) + reaction
    denominator[0, 0] = 1.0
    solution_coefficients = coefficients/denominator
    constant_solution = total/reaction if reaction > 0 else 0.0
    constant_energy = total*constant_solution
    quadratic = constant_energy + float(np.sum(coefficients*solution_coefficients))
    return n, shape, vectors, solution_coefficients, constant_solution, quadratic


def reference_inverse(rhs, conductivity, reaction, n=None, *, zero_sum=False):
    """Apply the homogeneous-coefficient FEM inverse (or compatible pseudoinverse).

    The returned pseudoinverse has zero consistent-mass mean.  ``zero_sum``
    allows only roundoff-level incompatibility, never a nonzero physical load.
    """
    n, shape, vectors, coefficients, constant, _ = _reference_spectral(
        rhs, conductivity, reaction, n, zero_sum)
    answer = vectors @ coefficients @ vectors.T
    answer -= float(np.sum(mass_weights(n)*answer))
    answer += constant
    return answer.reshape(shape)


def reference_dual_norm_squared(rhs, conductivity, reaction, n=None, *, zero_sum=False):
    """Return r^T (conductivity*A0 + reaction*M)^(-1) r stably."""
    return _reference_spectral(rhs, conductivity, reaction, n, zero_sum)[-1]


def _nonnegative(value, scale=1.0):
    value = float(value)
    if value < -256*np.finfo(float).eps*max(float(scale), np.finfo(float).tiny):
        raise ArithmeticError("A theoretically nonnegative quadratic became negative")
    return max(0.0, value)


def residual_energy_bounds(residual, conductivity, reaction, n=None):
    """Bound ||K^(-1)r||_K, without solving the actual heterogeneous system.

    Returns absolute full-error bounds ``eta_lo``/``eta_hi``; bounds for the
    error after the exact constant correction are ``spatial_eta_lo`` and
    ``spatial_eta_hi``.  The latter remove the reaction-weighted mean, not all
    reaction energy.  Separate comparison and Poincare upper bounds are kept.
    """
    r, n, _ = _grid(residual, n)
    k = _cells(conductivity, n, "conductivity", strictly_positive=True)
    beta = _cells(reaction, n, "reaction")
    b = reaction_weights(beta, n)
    H = float(np.sum(b))
    if H <= 0:
        raise ValueError("The actual system needs positive integrated reaction")
    total = float(np.sum(r))
    shift = total/H
    r0 = r-shift*b
    # Compensate only floating cancellation; the exact formula has sum r0=0.
    r0 -= float(np.sum(r0))*mass_weights(n)
    mean_energy = total*shift
    kmin, kmax = float(np.min(k)), float(np.max(k))
    betamin, betamax = float(np.min(beta)), float(np.max(beta))
    theta = float(np.mean(beta*beta))/(H*H)
    coercivity = betamin + kmin*np.pi**2/theta
    mass_dual = _nonnegative(np.sum(r0*mass_inverse(r0)), scale=np.sum(r0*r0))
    spatial_poincare_sq = mass_dual/coercivity
    spatial_comparison_lo_sq = reference_dual_norm_squared(r0, kmax, betamax, zero_sum=True)
    spatial_comparison_hi_sq = reference_dual_norm_squared(r0, kmin, betamin, zero_sum=True)
    direct_lo_sq = reference_dual_norm_squared(r, kmax, betamax)
    direct_hi_sq = (reference_dual_norm_squared(r, kmin, betamin)
                    if betamin > 0 else math.inf)
    lo_sq = max(mean_energy+spatial_comparison_lo_sq, direct_lo_sq)
    comparison_hi_sq = min(mean_energy+spatial_comparison_hi_sq, direct_hi_sq)
    poincare_hi_sq = mean_energy+spatial_poincare_sq
    hi_sq = min(comparison_hi_sq, poincare_hi_sq)
    spatial_hi_sq = min(spatial_comparison_hi_sq, spatial_poincare_sq)
    tolerance = 1e-10*max(lo_sq, hi_sq, np.finfo(float).tiny)
    if lo_sq > hi_sq+tolerance:
        raise ArithmeticError("Computed lower certificate exceeds upper certificate")
    return {
        "eta_lo": math.sqrt(max(0.0, lo_sq)),
        "eta_hi": math.sqrt(max(0.0, hi_sq)),
        "eta_hi_comparison": math.sqrt(max(0.0, comparison_hi_sq)),
        "eta_hi_poincare": math.sqrt(max(0.0, poincare_hi_sq)),
        "energy_lo_sq": max(0.0, lo_sq),
        "energy_hi_sq": max(0.0, hi_sq),
        "mean_energy_sq": mean_energy,
        "constant_error_coefficient": shift,
        "spatial_eta_lo": math.sqrt(max(0.0, spatial_comparison_lo_sq)),
        "spatial_eta_hi": math.sqrt(max(0.0, spatial_hi_sq)),
        "spatial_eta_hi_comparison": math.sqrt(max(0.0, spatial_comparison_hi_sq)),
        "spatial_eta_hi_poincare": math.sqrt(max(0.0, spatial_poincare_sq)),
        "spatial_energy_lo_sq": max(0.0, spatial_comparison_lo_sq),
        "spatial_energy_hi_sq": max(0.0, spatial_hi_sq),
        "reaction_integral": H,
        "beta_variation_factor": theta,
        "poincare_coercivity": coercivity,
        "k_min": kmin, "k_max": kmax,
        "beta_min": betamin, "beta_max": betamax,
        "spatial_definition": "Reaction-weighted mean removed; diffusion plus reaction energy",
    }


def relative_energy_bounds(energy_lo_sq, energy_hi_sq, variational_lower, known_norm_lower_sq=0.0):
    """Convert absolute bounds using ||u||_K^2 = L(v) + ||v-u||_K^2.

    ``variational_lower`` is L(v)=2*f^T*v-v^T*K*v.  A nonpositive L need not
    invalidate an absolute certificate: the fallback uses a separate positive
    lower bound for ||u||_K^2, or returns infinity when none is available.
    """
    lo = max(0.0, float(energy_lo_sq))
    hi = max(lo, float(energy_hi_sq))
    L = float(variational_lower)
    D = max(0.0, float(known_norm_lower_sq))
    if L > 0:
        return math.sqrt(lo/(L+lo)), math.sqrt(hi/(L+hi))
    if L == 0 and lo > 0:
        return 1.0, 1.0
    lower = math.sqrt(hi/(L+hi)) if hi > 0 and L+hi > 0 else 0.0
    if L < 0:
        lower = max(1.0, lower)
    denominator_lower = max(D, L+lo)
    upper = math.sqrt(hi/denominator_lower) if denominator_lower > 0 else math.inf
    if L < 0 and L+lo > 0:
        upper = min(upper, math.sqrt(lo/(L+lo)))
    if hi == 0 and denominator_lower > 0:
        lower = upper = 0.0
    return lower, upper


def prediction_energy_bounds(operator, load, prediction, conductivity, reaction, n=None):
    """Residual and relative certificates for an actual FEM prediction.

    ``operator`` must match the Q1 assembly and the supplied coefficients.
    Relative spatial bounds normalize by the energy of the exact solution
    after its reaction-weighted mean is removed; they may be infinite if the
    available variational lower bound does not resolve this spatial norm.
    """
    v, n, _ = _grid(prediction, n)
    f, nf, _ = _grid(load, n)
    if nf != n or operator.shape != (n*n, n*n):
        raise ValueError("Operator or load shape mismatch")
    vf, ff = v.reshape(-1), f.reshape(-1)
    Kv = np.asarray(operator @ vf).reshape(-1)
    r = Kv-ff
    result = residual_energy_bounds(r, conductivity, reaction, n)
    H = result["reaction_integral"]
    Q = float(np.sum(ff))
    L = float(2.0*ff@vf-vf@Kv)
    relative_lo, relative_hi = relative_energy_bounds(
        result["energy_lo_sq"], result["energy_hi_sq"], L, Q*Q/H)
    # Remove both prediction error mean and exact solution mean.
    b = reaction_weights(reaction, n).reshape(-1)
    w = vf-result["constant_error_coefficient"]-Q/H
    f0 = ff-(Q/H)*b
    L0 = float(2.0*f0@w-w@(operator@w))
    spatial_lo, spatial_hi = relative_energy_bounds(
        result["spatial_energy_lo_sq"], result["spatial_energy_hi_sq"], L0)
    result.update({
        "relative_eta_lo": relative_lo, "relative_eta_hi": relative_hi,
        "relative_spatial_eta_lo": spatial_lo, "relative_spatial_eta_hi": spatial_hi,
        "variational_lower": L, "spatial_variational_lower": L0,
        "load_integral": Q,
    })
    return result


def galerkin_correction(operator, load, prediction, basis):
    """Energy-optimal correction in a supplied full-column-rank dense basis.

    The returned positive ``energy_drop`` is an absolute squared-energy
    reduction.  This conventional Galerkin identity is not a novelty claim.
    No diagonal regularization is added, because it would change the identity.
    """
    v = np.asarray(prediction, dtype=np.float64)
    f = np.asarray(load, dtype=np.float64).reshape(-1)
    S = np.asarray(basis, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != v.size or f.size != v.size or S.shape[1] == 0:
        raise ValueError("Basis, load and prediction shapes do not agree")
    if not np.all(np.isfinite(S)):
        raise ValueError("Basis contains a non-finite value")
    KS = operator@S
    gram = S.T@KS
    gram = 0.5*(gram+gram.T)
    rhs = S.T@(f-operator@v.reshape(-1))
    factor = cho_factor(gram, lower=True, check_finite=True)
    coefficients = cho_solve(factor, rhs, check_finite=False)
    corrected = v.reshape(-1)+S@coefficients
    return {
        "prediction": corrected.reshape(v.shape),
        "coefficients": coefficients,
        "energy_drop": float(rhs@coefficients),
        "basis_dimension": S.shape[1],
        "remaining_basis_residual": S.T@(operator@corrected-f),
    }
