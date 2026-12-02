"""Independent numerical checks of the discrete certificate identities."""
import json
import numpy as np
from scipy.sparse import coo_matrix, diags, kron
from scipy.sparse.linalg import spsolve

from certificates import (
    mass_inverse, mass_weights, reference_inverse, reference_dual_norm_squared,
    residual_energy_bounds, prediction_energy_bounds, reaction_weights,
    galerkin_correction,
)


def assemble_independent(n, k, beta):
    """Q1 assembly by two-point Gauss quadrature, not the hard-coded stencil."""
    h = 1.0/(n-1)
    a = np.zeros((4, 4))
    m = np.zeros((4, 4))
    for xi in (-1/np.sqrt(3), 1/np.sqrt(3)):
        for eta in (-1/np.sqrt(3), 1/np.sqrt(3)):
            shape = np.array([(1-xi)*(1-eta), (1+xi)*(1-eta),
                              (1+xi)*(1+eta), (1-xi)*(1+eta)])/4
            gradient = np.array([[-(1-eta), -(1-xi)], [(1-eta), -(1+xi)],
                                 [(1+eta), (1+xi)], [-(1+eta), (1-xi)]])/(2*h)
            a += (h*h/4)*(gradient@gradient.T)
            m += (h*h/4)*np.outer(shape, shape)
    ll = np.array([j*n+i for j in range(n-1) for i in range(n-1)])
    connectivity = np.array([ll, ll+1, ll+n+1, ll+n]).T
    rows = np.repeat(connectivity, 4, axis=1).reshape(-1)
    cols = np.tile(connectivity, (1, 4)).reshape(-1)
    cells = len(ll)
    k = np.broadcast_to(k, (n-1, n-1)).reshape(cells, 1, 1)
    beta = np.broadcast_to(beta, (n-1, n-1)).reshape(cells, 1, 1)
    K = coo_matrix(((k*a+beta*m).reshape(-1), (rows, cols)), shape=(n*n, n*n)).tocsr()
    M = coo_matrix((np.tile(m, (cells, 1, 1)).reshape(-1), (rows, cols)), shape=(n*n, n*n)).tocsr()
    return K, M


def within(lower, value, upper, tolerance=2e-9):
    slack = 2e-12 + tolerance*max(abs(value), abs(upper), np.finfo(float).tiny)
    assert lower <= value+slack, (lower, value, upper)
    assert value <= upper+slack, (lower, value, upper)


def run():
    rng = np.random.default_rng(7612026)
    summary = {"random_systems": 0, "max_mass_inverse_relative_error": 0.0,
               "max_constant_inverse_relative_error": 0.0,
               "max_constant_bound_relative_gap": 0.0,
               "max_galerkin_identity_relative_error": 0.0,
               "bound_violations": 0}
    effectivity = []
    for n in (5, 9, 17):
        K, M = assemble_independent(n, 1.3, .7)
        for _ in range(3):
            rhs = rng.normal(size=n*n)
            actual = mass_inverse(rhs)
            reference = spsolve(M, rhs)
            err = np.linalg.norm(actual-reference)/np.linalg.norm(reference)
            summary["max_mass_inverse_relative_error"] = max(summary["max_mass_inverse_relative_error"], err)
            assert err < 2e-12
            actual = reference_inverse(rhs, 1.3, .7)
            reference = spsolve(K, rhs)
            err = np.linalg.norm(actual-reference)/np.linalg.norm(reference)
            summary["max_constant_inverse_relative_error"] = max(summary["max_constant_inverse_relative_error"], err)
            assert err < 2e-10
            energy = float(rhs@reference)
            bound = residual_energy_bounds(rhs, 1.3, .7)
            within(bound["energy_lo_sq"], energy, bound["energy_hi_sq"])
            gap = abs(bound["energy_hi_sq"]-energy)/energy
            summary["max_constant_bound_relative_gap"] = max(summary["max_constant_bound_relative_gap"], gap)
            assert gap < 2e-10
        # The homogeneous constant mode must remain accurate at tiny reaction.
        for beta in (1e-14, 1e-10, 1e-5, 1.0):
            rhs = (2.7*beta*mass_weights(n)).reshape(-1)
            answer = reference_inverse(rhs, 1.0, beta)
            assert np.max(np.abs(answer-2.7)) < 3e-13
            quad = reference_dual_norm_squared(rhs, 1.0, beta)
            assert abs(quad/(2.7**2*beta)-1) < 3e-13
        for trial in range(24):
            k = np.exp(rng.uniform(np.log(.08), np.log(7.), (n-1, n-1)))
            beta = np.exp(rng.uniform(np.log(.01), np.log(4.), (n-1, n-1)))
            if trial % 3 == 0:
                beta[:, :max(1, (n-1)//2)] = 0.0
            K, M = assemble_independent(n, k, beta)
            rhs = rng.normal(size=n*n)
            reference = spsolve(K, rhs)
            energy = float(rhs@reference)
            bound = residual_energy_bounds(rhs, k, beta)
            within(bound["energy_lo_sq"], energy, bound["energy_hi_sq"])
            e0 = reference-bound["constant_error_coefficient"]
            energy0 = float(e0@(K@e0))
            within(bound["spatial_energy_lo_sq"], energy0, bound["spatial_energy_hi_sq"])
            assert abs(energy-energy0-bound["mean_energy_sq"]) < 2e-8*energy
            effectivity.append(bound["eta_hi"]/np.sqrt(energy))
            summary["random_systems"] += 1
        # Generalized relative normalization, including negative L(v).
        for factor in (.1, .9, 1.0, 1.1, 3.0, -2.0):
            K, M = assemble_independent(n, 1.3, .7)
            f = rng.normal(size=n*n)
            u = spsolve(K, f)
            v = factor*u
            result = prediction_energy_bounds(K, f, v, 1.3, .7)
            true_relative = abs(factor-1.0)
            within(result["relative_eta_lo"], true_relative, result["relative_eta_hi"], tolerance=5e-8)
        # Energy-orthogonal coarse correction, checked against a direct solution.
        x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
        S = np.column_stack([np.ones(n*n), np.cos(np.pi*x).ravel(), np.cos(np.pi*y).ravel()])
        K, _ = assemble_independent(n, 1.3, .7)
        f = rng.normal(size=n*n)
        u = spsolve(K, f)
        v = rng.normal(size=n*n)
        correction = galerkin_correction(K, f, v, S)
        e, e_new = v-u, correction["prediction"]-u
        before, after = float(e@(K@e)), float(e_new@(K@e_new))
        discrepancy = abs(before-after-correction["energy_drop"])/before
        summary["max_galerkin_identity_relative_error"] = max(summary["max_galerkin_identity_relative_error"], discrepancy)
        assert discrepancy < 1e-10
    summary["comparison_bound_effectivity_range"] = [min(effectivity), max(effectivity)]
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
