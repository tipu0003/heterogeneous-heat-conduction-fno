"""Conventional coefficient-aware harmonic enrichment for insulating barriers.

Only conductivity determines the extra modes.  No source, reference solution,
prediction error, or test label enters their construction.  A conductivity
threshold identifies separated well-conducting regions.  Low-degree traces
on these regions are extended by a minimum-diffusion-energy solve through
the remaining nodes.  The functions augment a standard geometric Galerkin
space; this is exploratory coarse-space engineering, not a new general
domain-decomposition method or an implementation of the GenEO algorithm.

Prior context: Spillane et al., Numerische Mathematik 126 (2014), 741--770,
doi:10.1007/s00211-013-0576-y, establishes coefficient-robust spectral coarse
spaces.  The simple region heuristic here has no corresponding robustness
theorem and can miss disconnected or nonpercolating coefficient patterns.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from thermal_core import KE, topology, interpolation


def harmonic_region_modes(k, A=None, *, threshold_ratio=.2,
                          min_region_fraction=.02, max_regions=8,
                          polynomial_degree=0):
    """Return ``(dense_modes, metadata)`` for a square cellwise conductivity.

    Degree 0 adds one indicator-like harmonic mode per retained region after
    the largest; degree 1 adds the traces 1, x, and y.  The largest region is
    the zero-trace reference because the geometric coarse space includes the
    global constant.  All thresholds are input-only policy choices.
    """
    started = time.perf_counter()
    k = np.asarray(k, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or not np.all(np.isfinite(k)) or np.any(k <= 0):
        raise ValueError("k must be a positive finite square cell field")
    if not 0 < threshold_ratio < 1 or not 0 < min_region_fraction < .5:
        raise ValueError("Invalid coefficient threshold or region fraction")
    if polynomial_degree not in (0, 1):
        raise ValueError("This prescribed exploration supports degrees 0 and 1")
    n = k.shape[0]+1
    threshold = float(threshold_ratio*np.median(k))
    connected, found = label(k >= threshold, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    sizes = np.bincount(connected.reshape(-1), minlength=found+1)
    ids = np.array([i for i in range(1, found+1)
                    if sizes[i] >= max(1, int(np.ceil(min_region_fraction*k.size)))], dtype=int)
    ids = ids[np.argsort(-sizes[ids], kind="stable")][:max_regions]
    info = {"conductivity_threshold": threshold, "threshold_ratio": threshold_ratio,
            "min_region_fraction": min_region_fraction, "detected_regions": int(found),
            "retained_regions": len(ids), "region_cell_counts": sizes[ids].tolist(),
            "polynomial_degree": polynomial_degree, "raw_modes": 0,
            "harmonic_free_nodes": 0}
    if len(ids) < 2:
        info["construction_seconds"] = time.perf_counter()-started
        return np.empty((n*n, 0), dtype=np.float64), info
    # Map retained cell components to consecutive labels.  A nodal core is
    # fixed only when all incident retained regions agree on its label.
    mapped = np.zeros_like(connected)
    for j, component in enumerate(ids, 1):
        mapped[connected == component] = j
    lowest = np.full((n, n), len(ids)+1, dtype=int)
    highest = np.zeros((n, n), dtype=int)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        area = np.s_[dy:dy+n-1, dx:dx+n-1]
        lowest[area] = np.minimum(lowest[area], np.where(mapped > 0, mapped, len(ids)+1))
        highest[area] = np.maximum(highest[area], mapped)
    core = np.where((highest > 0) & (lowest == highest), highest, 0).reshape(-1)
    fixed = np.flatnonzero(core > 0)
    free = np.flatnonzero(core == 0)
    if any(not np.any(core == j) for j in range(1, len(ids)+1)):
        raise ArithmeticError("A retained region has no unambiguous nodal core")
    if A is None:
        _, rows, columns = topology(n)
        entries = k.reshape(-1, 1, 1)*KE
        A = coo_matrix((entries.reshape(-1), (rows, columns)), shape=(n*n, n*n)).tocsr()
    if A.shape != (n*n, n*n):
        raise ValueError("Diffusion matrix shape mismatch")
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    traces = [np.ones(n*n)] if polynomial_degree == 0 else [np.ones(n*n), x.reshape(-1), y.reshape(-1)]
    modes = np.zeros((n*n, (len(ids)-1)*len(traces)), dtype=np.float64)
    column = 0
    for region in range(2, len(ids)+1):
        for trace in traces:
            chosen = core == region
            modes[chosen, column] = trace[chosen]
            column += 1
    if free.size:
        factor = splu(A[free][:, free].tocsc())
        modes[free] = factor.solve(-(A[free][:, fixed]@modes[fixed]))
    info.update(raw_modes=modes.shape[1], harmonic_free_nodes=int(free.size),
                construction_seconds=time.perf_counter()-started)
    return modes, info


def setup_augmented_galerkin(K, n, raw_modes, *, nc=12, rank_tolerance=1e-10):
    """Build the same coefficient-aware coarse solve for any initial field.

    Extra modes are projected out of the geometric coarse space in the K
    inner product and orthonormalized.  Dependent modes are discarded using
    a fixed relative energy threshold.  This preserves the exact augmented
    Galerkin space while permitting a small dense correction after G12.
    """
    started = time.perf_counter()
    P = interpolation(n, nc)
    R = (P.T@K@P).tocsc()
    factor = splu(R)
    modes = np.asarray(raw_modes, dtype=np.float64)
    if modes.ndim != 2 or modes.shape[0] != n*n:
        raise ValueError("Additional mode dimensions do not match the grid")
    if modes.shape[1]:
        projected = modes-P@factor.solve(P.T@(K@modes))
        gram = projected.T@(K@projected)
        gram = .5*(gram+gram.T)
        eigenvalues, vectors = eigh(gram, check_finite=True)
        keep = eigenvalues > max(float(np.max(eigenvalues)), 0.0)*rank_tolerance
        keep &= eigenvalues > 1e-24
        Z = projected@vectors[:, keep]/np.sqrt(eigenvalues[keep])[None, :]
        retained = int(np.sum(keep))
    else:
        Z = np.empty((n*n, 0))
        retained = 0
    return {"P": P, "factor": factor, "Z": Z, "extra_modes": retained,
            "nc": int(nc), "setup_seconds": time.perf_counter()-started}


def augmented_correction(K, rhs, field, setup):
    """Apply the energy-optimal correction in geometric plus retained modes."""
    residual = np.asarray(rhs)-K@np.asarray(field)
    P, factor, Z = setup["P"], setup["factor"], setup["Z"]
    answer = np.asarray(field).copy()+P@factor.solve(P.T@residual)
    if Z.shape[1]:
        # Recompute after the geometric correction to control roundoff in
        # the analytically K-orthogonal subspaces.
        answer += Z@(Z.T@(np.asarray(rhs)-K@answer))
    return answer


def augmented_cycle(K, rhs, field, b, setup, *, J=3, damp=.55):
    """Same J-C-J cycle for a learned field and for the zero-start control."""
    diagonal = K.diagonal()
    result = np.asarray(field, dtype=float).copy()
    for _ in range(J):
        result += damp*(rhs-K@result)/diagonal
    result = augmented_correction(K, rhs, result, setup)
    result += (np.sum(rhs)-b@result)/np.sum(b)
    for _ in range(J):
        result += damp*(rhs-K@result)/diagonal
    result += (np.sum(rhs)-b@result)/np.sum(b)
    return result
