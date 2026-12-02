"""Independent Q1 assembly, verification, and VTK field export.

The scikit-fem implementation evaluates variational forms by numerical
quadrature. It does not import the study's hardcoded element matrices. The
optional native module is used only as a comparison implementation.

All public nodal arrays use y-row/x-column order. Cell arrays have shape
(ny - 1, nx - 1). The exterior boundary has homogeneous Neumann conditions.
Conductivity is positive; cooling is nonnegative and positive on at least
one cell. Coefficients and coordinates are nondimensional.

Dependencies: numpy, scipy, scikit-fem. PyVista is optional for rendering.
VTU export itself has no meshio or VTK dependency.

Examples
--------
python src/independent_fem.py verify --native-source legacy_evidence/source/fem_cpu.py \
    --output independent_verification.json
python independent_fem.py export --case-npz selected_fields.npz \
    --output selected_fields.vtu --prediction-keys balanced corrected
python independent_fem.py render --vtu selected_fields.vtu \
    --scalars corrected_energy_error_density --association cell \
    --output-prefix corrected_energy_error

Primary API references
----------------------
https://scikit-fem.readthedocs.io/en/stable/api.html
https://scikit-fem.readthedocs.io/en/stable/howto.html
https://docs.pyvista.org/api/plotting/_autosummary/pyvista.plotter
https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from xml.etree import ElementTree as ET

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


def _skfem():
    try:
        import skfem
    except ImportError as exc:
        raise ImportError("Independent assembly requires scikit-fem.") from exc
    return skfem


def _cell_array(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0 or array.size == 1:
        array = np.full(shape, float(array.reshape(-1)[0]), dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name}: expected cell shape {shape}, received {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    return np.ascontiguousarray(array)


def grid_topology(cell_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates (nnode, 2) and BL, BR, TR, TL connectivity (nelem, 4)."""
    cy, cx = map(int, cell_shape)
    if cy < 1 or cx < 1:
        raise ValueError("Each coordinate direction requires at least one element")
    xx, yy = np.meshgrid(np.linspace(0.0, 1.0, cx + 1),
                         np.linspace(0.0, 1.0, cy + 1), indexing="xy")
    points = np.column_stack((xx.ravel(order="C"), yy.ravel(order="C")))
    rows, cols = np.meshgrid(np.arange(cy), np.arange(cx), indexing="ij")
    bottom_left = (rows * (cx + 1) + cols).ravel(order="C")
    cells = np.column_stack((bottom_left, bottom_left + 1,
                             bottom_left + cx + 2, bottom_left + cx + 1))
    return points, cells.astype(np.int64)


def tensor_gauss(points_per_axis: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Gauss rule on the scikit-fem reference square [0, 1]^2."""
    if points_per_axis < 2:
        raise ValueError("At least two Gauss points per axis are required")
    nodes, weights = np.polynomial.legendre.leggauss(points_per_axis)
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    xx, yy = np.meshgrid(nodes, nodes, indexing="xy")
    ww = np.outer(weights, weights)
    return np.vstack((xx.ravel(), yy.ravel())), ww.ravel()


@dataclass
class FEMSystem:
    K: csr_matrix
    f: np.ndarray
    A: csr_matrix
    M: csr_matrix
    R: csr_matrix
    mesh: Any
    basis: Any
    points: np.ndarray
    cells: np.ndarray
    node_to_dof: np.ndarray
    conductivity: np.ndarray
    source: np.ndarray
    cooling: np.ndarray

    @property
    def node_shape(self) -> tuple[int, int]:
        return tuple(int(n + 1) for n in self.conductivity.shape)

    def coefficients(self, nodal_values: Any) -> np.ndarray:
        """Convert y-row/x-column nodal values to scikit-fem DOF order."""
        nodal = np.asarray(nodal_values, dtype=np.float64).reshape(-1)
        if nodal.size != self.K.shape[0] or not np.all(np.isfinite(nodal)):
            raise ValueError("Nodal values must be finite and match the mesh")
        coefficients = np.empty_like(nodal)
        coefficients[self.node_to_dof] = nodal
        return coefficients

    def solve(self) -> np.ndarray:
        answer = spsolve(self.K, self.f)
        if not np.all(np.isfinite(answer)):
            raise ArithmeticError("Sparse FEM solution is nonfinite")
        return answer.reshape(self.node_shape)


def assemble_skfem(k: Any, q: Any, beta: Any,
                   points_per_axis: int = 2) -> FEMSystem:
    """Independently assemble the Q1 diffusion, mass, cooling, and load forms.

    All three coefficients are cellwise constants. A two-by-two Gauss rule
    exactly integrates these Q1 forms on the axis-aligned rectangular mesh.
    No essential boundary conditions are imposed.
    """
    fem = _skfem()
    from skfem.helpers import dot, grad

    conductivity = np.asarray(k, dtype=np.float64)
    if conductivity.ndim != 2:
        raise ValueError("Conductivity must be a two-dimensional cell array")
    shape = conductivity.shape
    conductivity = _cell_array(conductivity, shape, "conductivity")
    source = _cell_array(q, shape, "source")
    cooling = _cell_array(beta, shape, "cooling")
    if np.any(conductivity <= 0.0):
        raise ValueError("Conductivity must be positive")
    if np.any(cooling < 0.0) or not np.any(cooling > 0.0):
        raise ValueError("Neumann problem requires nonnegative, nonzero cooling")

    points, cells = grid_topology(shape)
    mesh = fem.MeshQuad(points.T, cells.T, sort_t=False)
    if not np.array_equal(mesh.t.T, cells):
        raise ArithmeticError("Unexpected element ordering in MeshQuad")
    basis = fem.Basis(mesh, fem.ElementQuad1(), quadrature=tensor_gauss(points_per_axis))
    node_to_dof = np.asarray(basis.nodal_dofs[0], dtype=np.int64)
    if node_to_dof.size != len(points):
        raise ArithmeticError("Unexpected number of Q1 nodal degrees of freedom")
    if not np.allclose(basis.doflocs[:, node_to_dof].T, points, rtol=0.0, atol=1e-14):
        raise ArithmeticError("Q1 degree-of-freedom locations do not match node ordering")

    # Explicit (element, quadrature point) coefficient arrays avoid nodal
    # interpolation of the discontinuous material and reaction fields.
    nq = basis.dx.shape[1]
    kvals = np.broadcast_to(conductivity.ravel()[:, None], (len(cells), nq))
    bvals = np.broadcast_to(cooling.ravel()[:, None], (len(cells), nq))
    qvals = np.broadcast_to(source.ravel()[:, None], (len(cells), nq))

    @fem.BilinearForm
    def diffusion(u, v, w):
        return w.conductivity * dot(grad(u), grad(v))

    @fem.BilinearForm
    def reaction(u, v, w):
        return w.cooling * u * v

    @fem.BilinearForm
    def mass(u, v, w):
        return u * v

    @fem.LinearForm
    def load(v, w):
        return w.source * v

    def reorder(matrix):
        return matrix.tocsr()[node_to_dof][:, node_to_dof].tocsr()

    A = reorder(diffusion.assemble(basis, conductivity=kvals))
    R = reorder(reaction.assemble(basis, cooling=bvals))
    M = reorder(mass.assemble(basis))
    f = np.asarray(load.assemble(basis, source=qvals))[node_to_dof]
    K = (A + R).tocsr()
    return FEMSystem(K, f, A, M, R, mesh, basis, points, cells,
                     node_to_dof, conductivity, source, cooling)


def _sparse_frobenius(matrix: csr_matrix) -> float:
    return float(np.sqrt(np.dot(matrix.data, matrix.data)))


def compare_native(k: Any, q: Any, beta: Any, native_K: Any, native_f: Any,
                   native_solution: Any | None = None,
                   rtol: float = 1e-10, atol: float = 1e-12) -> dict[str, Any]:
    """Compare independently assembled K/f with supplied native arrays.

    The native solution is optional. If absent, solve the supplied native
    system in FP64. Do not pass an FP32-stored target when testing FP64 solver
    agreement; such a comparison measures target rounding as well.
    """
    system = assemble_skfem(k, q, beta)
    matrix = csr_matrix(native_K, dtype=np.float64)
    load = np.asarray(native_f, dtype=np.float64).reshape(-1)
    if matrix.shape != system.K.shape or load.shape != system.f.shape:
        raise ValueError("Native and independent systems have different dimensions")
    diff = (system.K - matrix).tocsr()
    dmax = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    mmax = float(np.max(np.abs(matrix.data)))
    fmax = float(np.max(np.abs(load)))
    load_max = float(np.max(np.abs(system.f - load)))
    u = system.solve().ravel()
    un = (spsolve(matrix, load) if native_solution is None else
          np.asarray(native_solution, dtype=np.float64).reshape(-1))
    error = u - un
    denom_energy = float(un @ (system.K @ un))
    report = {
        "nodes": int(u.size),
        "cells": int(len(system.cells)),
        "matrix_max_abs_difference": dmax,
        "matrix_relative_frobenius_difference": _sparse_frobenius(diff) /
            max(_sparse_frobenius(matrix), np.finfo(float).tiny),
        "load_max_abs_difference": load_max,
        "load_relative_difference": float(np.linalg.norm(system.f - load) /
            max(np.linalg.norm(load), np.finfo(float).tiny)),
        "solution_relative_nodal_difference": float(np.linalg.norm(error) /
            max(np.linalg.norm(un), np.finfo(float).tiny)),
        "solution_relative_energy_difference": float(np.sqrt(max(0.0,
            error @ (system.K @ error)) / max(denom_energy, np.finfo(float).tiny))),
        "independent_relative_residual": float(np.linalg.norm(system.K @ u - system.f) /
            max(np.linalg.norm(system.f), np.finfo(float).tiny)),
        "matrix_agrees": bool(dmax <= atol + rtol * mmax),
        "load_agrees": bool(load_max <= atol + rtol * fmax),
    }
    report["solution_agrees"] = bool(
        report["solution_relative_nodal_difference"] <= 5e-8
        and report["solution_relative_energy_difference"] <= 5e-8)
    report["independent_solve_passed"] = bool(report["independent_relative_residual"] <= 1e-7)
    return report


def quadrature_fields(system: FEMSystem, nodal_values: Any,
                      points_per_axis: int = 2) -> tuple[Any, Any]:
    fem = _skfem()
    basis = fem.Basis(system.mesh, fem.ElementQuad1(),
                      quadrature=tensor_gauss(points_per_axis))
    return basis, basis.interpolate(system.coefficients(nodal_values))


def integrated_errors(system: FEMSystem, nodal_values: Any,
                      exact: Callable[[np.ndarray], np.ndarray],
                      exact_gradient: Callable[[np.ndarray], np.ndarray],
                      points_per_axis: int = 4) -> dict[str, float]:
    """Integrated Q1 errors against an analytical continuous solution."""
    basis, field = quadrature_fields(system, nodal_values, points_per_axis)
    coordinates = np.asarray(basis.global_coordinates())
    ustar = np.asarray(exact(coordinates), dtype=np.float64)
    gradient = np.asarray(exact_gradient(coordinates), dtype=np.float64)
    weights = basis.dx
    e = np.asarray(field) - ustar
    ge = field.grad - gradient
    l2_sq = float(np.sum(e * e * weights))
    h1_sq = float(np.sum(np.sum(ge * ge, axis=0) * weights))
    ref_l2_sq = float(np.sum(ustar * ustar * weights))
    ref_h1_sq = float(np.sum(np.sum(gradient * gradient, axis=0) * weights))
    return {
        "L2_absolute": float(np.sqrt(l2_sq)),
        "L2_relative": float(np.sqrt(l2_sq / ref_l2_sq)),
        "H1_seminorm_absolute": float(np.sqrt(h1_sq)),
        "H1_seminorm_relative": float(np.sqrt(h1_sq / ref_h1_sq)),
    }


def manufactured_convergence(nodes: Sequence[int] = (12, 20, 32, 48, 72, 96),
                             beta: float = 0.82,
                             source_rule: str = "cell_center") -> list[dict[str, Any]]:
    """Cosine Neumann test with cell-sampled or quadrature-integrated forcing."""
    if source_rule not in {"cell_center", "quadrature"}:
        raise ValueError("source_rule must be cell_center or quadrature")
    exact = lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])

    def exact_grad(x):
        return np.stack((-np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1]),
                         -np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1])))

    rows = []
    for n in nodes:
        centers = (np.arange(n - 1) + 0.5) / (n - 1)
        xx, yy = np.meshgrid(centers, centers, indexing="xy")
        source = (2.0 * np.pi ** 2 + beta) * exact(np.stack((xx, yy)))
        system = assemble_skfem(np.ones_like(source), source, beta, points_per_axis=4)
        if source_rule == "quadrature":
            fem = _skfem()

            @fem.LinearForm
            def analytic_load(v, w):
                return (2.0 * np.pi ** 2 + beta) * exact(w.x) * v

            system.f = np.asarray(analytic_load.assemble(system.basis))[system.node_to_dof]
        u = system.solve()
        ref = exact(system.points.T)
        four = integrated_errors(system, u, exact, exact_grad, 4)
        six = integrated_errors(system, u, exact, exact_grad, 6)
        entry = {
            "N": int(n), "h": 1.0 / (n - 1), "source_rule": source_rule,
            "nodal_relative": float(np.linalg.norm(u.ravel() - ref) / np.linalg.norm(ref)),
            **four,
            "L2_quadrature_4_vs_6_abs": abs(four["L2_relative"] - six["L2_relative"]),
            "H1_quadrature_4_vs_6_abs": abs(four["H1_seminorm_relative"] - six["H1_seminorm_relative"]),
            "relative_residual": float(np.linalg.norm(system.K @ u.ravel() - system.f) /
                                       np.linalg.norm(system.f)),
        }
        if rows:
            log_ratio = np.log(rows[-1]["h"] / entry["h"])
            entry["L2_order"] = float(np.log(rows[-1]["L2_relative"] /
                                               entry["L2_relative"]) / log_ratio)
            entry["H1_order"] = float(np.log(rows[-1]["H1_seminorm_relative"] /
                                               entry["H1_seminorm_relative"]) / log_ratio)
        rows.append(entry)
    return rows


def variable_cooling_constant_solution(n: int = 48, seed: int = 711) -> dict[str, Any]:
    """Check an exact constant solution with discontinuous k and beta."""
    rng = np.random.default_rng(seed)
    shape = (n - 1, n - 1)
    k = np.exp(rng.uniform(np.log(0.03), np.log(30.0), size=shape))
    beta = np.exp(rng.uniform(np.log(0.02), np.log(4.0), size=shape))
    constant = 1.37
    system = assemble_skfem(k, beta * constant, beta)
    u = system.solve().ravel()
    one = np.ones_like(u)
    weights = system.M @ one
    balance = float(one @ (system.R @ u) - np.sum(system.f))
    return {
        "N": n, "seed": seed, "constant": constant,
        "max_abs_error": float(np.max(np.abs(u - constant))),
        "relative_nodal_error": float(np.linalg.norm(u - constant) / np.linalg.norm(one * constant)),
        "diffusion_constant_defect_max": float(np.max(np.abs(system.A @ one))),
        "reaction_load_identity_max": float(np.max(np.abs(system.R @ (one * constant) - system.f))),
        "global_heat_balance_abs": abs(balance),
        "domain_area": float(np.sum(weights)),
    }


def field_data(system: FEMSystem, temperature: Any,
               predictions: Mapping[str, Any] | None = None) -> tuple[dict, dict, dict]:
    """Return native nodal data and quadrature-derived element diagnostics.

    Flux vectors are element-average conductive fluxes. Energy-error density
    is the element-average k|grad(e)|^2 + beta e^2; its area integral equals
    e.T K e. The exported element contribution is available separately.
    Neither field uses smoothing across material interfaces.
    """
    reference = np.asarray(temperature, dtype=np.float64).reshape(-1)
    basis, ref = quadrature_fields(system, reference, 2)
    dx = basis.dx
    area = dx.sum(axis=1)
    k = system.conductivity.ravel()
    beta = system.cooling.ravel()
    ref_flux_qp = -k[None, :, None] * ref.grad

    def cell_average(value):
        return np.sum(value * dx, axis=-1) / area

    def vec3(value):
        return np.column_stack((value.T, np.zeros(len(area))))

    ref_flux = vec3(cell_average(ref_flux_qp))
    point = {"temperature": reference}
    cell = {
        "conductivity": k,
        "cooling": beta,
        "source": system.source.ravel(),
        "cell_area": area,
        "temperature_cell_average": cell_average(np.asarray(ref)),
        "heat_flux": ref_flux,
        "heat_flux_magnitude": np.linalg.norm(ref_flux, axis=1),
        "heat_flux_rms": np.sqrt(cell_average(np.sum(ref_flux_qp ** 2, axis=0))),
        "reference_energy_density": cell_average(k[:, None] * np.sum(ref.grad ** 2, axis=0)
                                                 + beta[:, None] * np.asarray(ref) ** 2),
    }
    metadata = {
        "reference_algebraic_residual_relative": float(np.linalg.norm(system.K @ reference - system.f) /
            max(np.linalg.norm(system.f), np.finfo(float).tiny)),
        "node_order": "y-row/x-column; C-order flattening",
        "cell_order": "y-row/x-column; BL, BR, TR, TL vertices",
        "flux_definition": "negative conductivity times Q1 gradient, averaged within each cell",
        "energy_error_density_definition": "cell average of k*|gradient(error)|^2+beta*error^2",
        "coefficient_display": "discontinuous cell values; no nodal smoothing",
        "units": "nondimensional",
        "predictions": {},
    }
    for label, values in (predictions or {}).items():
        if not label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in label):
            raise ValueError(f"Use a simple alphanumeric prediction label: {label!r}")
        u = np.asarray(values, dtype=np.float64).reshape(-1)
        _, interpolant = quadrature_fields(system, u, 2)
        error = u - reference
        error_qp = np.asarray(interpolant) - np.asarray(ref)
        gradient_error = interpolant.grad - ref.grad
        energy_integrand = k[:, None] * np.sum(gradient_error ** 2, axis=0) + beta[:, None] * error_qp ** 2
        local_energy = np.sum(energy_integrand * dx, axis=1)
        flux_qp = -k[None, :, None] * interpolant.grad
        flux = vec3(cell_average(flux_qp))
        residual = system.K @ u - system.f
        point[f"{label}_temperature"] = u
        point[f"{label}_signed_error"] = error
        point[f"{label}_absolute_error"] = np.abs(error)
        point[f"{label}_assembled_residual"] = residual
        cell[f"{label}_heat_flux"] = flux
        cell[f"{label}_heat_flux_magnitude"] = np.linalg.norm(flux, axis=1)
        cell[f"{label}_flux_error_rms"] = np.sqrt(cell_average(np.sum((flux_qp - ref_flux_qp) ** 2, axis=0)))
        cell[f"{label}_energy_error_contribution"] = local_energy
        cell[f"{label}_energy_error_density"] = local_energy / area
        energy_sparse = float(error @ (system.K @ error))
        metadata["predictions"][label] = {
            "energy_error_squared_from_quadrature": float(local_energy.sum()),
            "energy_error_squared_from_matrix": energy_sparse,
            "energy_identity_abs_difference": abs(float(local_energy.sum()) - energy_sparse),
            "relative_nodal_error": float(np.linalg.norm(error) /
                                          max(np.linalg.norm(reference), np.finfo(float).tiny)),
            "relative_energy_error": float(np.sqrt(max(energy_sparse, 0.0) /
                max(float(reference @ (system.K @ reference)), np.finfo(float).tiny))),
        }
    return point, cell, metadata


def _vtk_array(parent: ET.Element, name: str, values: Any, dtype: str,
               components: int = 1, binary: bool = True) -> None:
    vtk_dtype = {"Float64": "<f8", "Int64": "<i8", "UInt8": "u1"}[dtype]
    array = np.asarray(values, dtype=vtk_dtype).reshape(-1)
    if components < 1 or array.size % components:
        raise ValueError(f"Invalid component count for {name}")
    attributes = {"type": dtype, "Name": name,
                  "NumberOfComponents": str(components),
                  "format": "binary" if binary else "ascii"}
    element = ET.SubElement(parent, "DataArray", attributes)
    if binary:
        raw = array.tobytes(order="C")
        header = np.asarray([len(raw)], dtype="<u8").tobytes()
        element.text = base64.b64encode(header + raw).decode("ascii")
    else:
        formatting = (lambda value: format(float(value), ".17g")) if dtype == "Float64" else str
        element.text = " ".join(formatting(value) for value in array)


def export_vtu(path: str | Path, k: Any, q: Any, beta: Any, temperature: Any,
               predictions: Mapping[str, Any] | None = None,
               extra_point_data: Mapping[str, Any] | None = None,
               extra_cell_data: Mapping[str, Any] | None = None,
               binary: bool = True) -> dict[str, Any]:
    """Write a genuine VTK unstructured quadrilateral FEM dataset and metadata."""
    path = Path(path)
    if path.suffix.lower() != ".vtu":
        raise ValueError("VTK unstructured-grid output must use .vtu")
    system = assemble_skfem(k, q, beta)
    point_data, cell_data, metadata = field_data(system, temperature, predictions)
    for destination, additions, length in ((point_data, extra_point_data, len(system.points)),
                                            (cell_data, extra_cell_data, len(system.cells))):
        for key, value in (additions or {}).items():
            if key in destination:
                raise ValueError(f"Additional field would replace computed field {key}")
            array = np.asarray(value)
            if array.shape[0] != length:
                raise ValueError(f"Additional field {key} has incompatible shape")
            destination[key] = array
    root = ET.Element("VTKFile", {"type": "UnstructuredGrid", "version": "1.0",
                                  "byte_order": "LittleEndian", "header_type": "UInt64"})
    grid = ET.SubElement(root, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", {"NumberOfPoints": str(len(system.points)),
                                          "NumberOfCells": str(len(system.cells))})
    points_xml = ET.SubElement(piece, "Points")
    points3 = np.column_stack((system.points, np.zeros(len(system.points))))
    _vtk_array(points_xml, "Points", points3, "Float64", 3, binary)
    cells_xml = ET.SubElement(piece, "Cells")
    _vtk_array(cells_xml, "connectivity", system.cells, "Int64", 1, binary)
    _vtk_array(cells_xml, "offsets", 4 * np.arange(1, len(system.cells) + 1), "Int64", 1, binary)
    _vtk_array(cells_xml, "types", np.full(len(system.cells), 9), "UInt8", 1, binary)
    for tag, arrays, expected in (("PointData", point_data, len(system.points)),
                                  ("CellData", cell_data, len(system.cells))):
        target = ET.SubElement(piece, tag)
        for name, values in arrays.items():
            array = np.asarray(values, dtype=np.float64)
            if array.ndim > 2 or array.shape[0] != expected or not np.all(np.isfinite(array)):
                raise ValueError(f"Invalid finite-element field {name}: {array.shape}")
            components = 1 if array.ndim == 1 else array.shape[1]
            _vtk_array(target, name, array, "Float64", components, binary)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    metadata.update({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "nodes": len(system.points), "cells": len(system.cells),
                     "point_fields": list(point_data), "cell_fields": list(cell_data)})
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def render_vtu(vtu: str | Path, output_prefix: str | Path, scalars: str,
               association: str = "point", cmap: str = "viridis",
               clim: Sequence[float] | None = None, log_scale: bool = False,
               contours: int = 0, show_edges: bool = False,
               warp_factor: float | None = None,
               flux_vectors: str | None = None) -> dict[str, str]:
    """Optional VTK-native offscreen image and PDF export from saved FE fields.

    Warping is only a display of a scalar temperature surface; it does not
    represent mechanical displacement. Native cell fields retain discontinuous
    values. Contours are offered only for point fields.
    """
    import pyvista as pv

    if association not in {"point", "cell"}:
        raise ValueError("association must be point or cell")
    grid = pv.read(str(vtu))
    available = grid.point_data if association == "point" else grid.cell_data
    if scalars not in available:
        raise KeyError(f"No {association} field {scalars!r}")
    values = np.asarray(available[scalars])
    if values.ndim != 1:
        raise ValueError("Choose a scalar field for color rendering")
    if log_scale and np.any(values <= 0.0):
        raise ValueError("Logarithmic display requires strictly positive values")
    display = grid
    if warp_factor is not None:
        if association != "point":
            raise ValueError("Surface warping requires a point scalar")
        display = grid.warp_by_scalar(scalars, factor=float(warp_factor), normal=(0, 0, 1))
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=True, window_size=(1800, 1600))
    plotter.set_background("white")
    scalar_bar = dict(title="", n_labels=5, fmt="%.3g", color="black",
                      vertical=False, position_x=0.20, position_y=0.045,
                      width=0.60, height=0.055, label_font_size=24,
                      title_font_size=24, font_family="arial")
    plotter.add_mesh(display, scalars=scalars, preference=association,
                     cmap=cmap, clim=clim, log_scale=log_scale,
                     show_edges=show_edges, edge_color="#59626c", line_width=0.3,
                     lighting=False, scalar_bar_args=scalar_bar)
    if contours > 1 and association == "point":
        levels = np.linspace(float(np.min(values)), float(np.max(values)), contours + 2)[1:-1]
        if levels[-1] > levels[0]:
            contour_mesh = display.contour(isosurfaces=levels, scalars=scalars)
            plotter.add_mesh(contour_mesh, color="#29333d", line_width=1.2, opacity=0.65)
    if flux_vectors:
        if flux_vectors not in grid.cell_data:
            raise KeyError(f"No cell flux field {flux_vectors!r}")
        centers = grid.cell_centers()
        stride = max(1, int(np.sqrt(grid.n_cells) / 18))
        side = int(round(np.sqrt(grid.n_cells)))
        if side * side == grid.n_cells:
            take = np.arange(grid.n_cells).reshape(side, side)[::stride, ::stride].ravel()
        else:
            take = np.arange(0, grid.n_cells, stride * stride)
        sample = pv.PolyData(centers.points[take])
        arrows = np.asarray(grid.cell_data[flux_vectors])[take]
        norm = np.linalg.norm(arrows, axis=1)
        maximum = float(np.max(norm))
        if maximum > 0:
            sample["flux"] = arrows / maximum
            glyph = sample.glyph(orient="flux", scale="flux", factor=0.055)
            plotter.add_mesh(glyph, color="#202830", lighting=False)
    if warp_factor is None:
        plotter.view_xy()
        plotter.enable_parallel_projection()
    else:
        plotter.view_isometric()
        plotter.enable_parallel_projection()
    plotter.show_bounds(grid=False, location="outer", all_edges=False,
                         xtitle="x", ytitle="y", ztitle="", show_zaxis=warp_factor is not None,
                         color="black", font_size=22, n_xlabels=3, n_ylabels=3,
                         fmt="%.1f")
    plotter.camera.zoom(0.93)
    png = prefix.with_suffix(".png")
    pdf = prefix.with_suffix(".pdf")
    try:
        plotter.show(auto_close=False, interactive=False)
        plotter.screenshot(str(png), scale=2)
        plotter.save_graphic(str(pdf), raster=True)
    finally:
        plotter.close()
    return {"png": str(png), "pdf": str(pdf)}


def _load_native(source: str | Path):
    source = Path(source).resolve()
    spec = importlib.util.spec_from_file_location("comparison_native_fem", source)
    if spec is None or spec.loader is None:
        raise ImportError(str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(native_source: str | Path, output: str | Path) -> dict[str, Any]:
    """Fixed cases test independently implemented assembly at N=48 and N=96."""
    native = _load_native(native_source)
    results = []
    for n in (48, 96):
        for index, regime in enumerate(("id", "ood_material", "ood_hotspot", "ood_cooling")):
            seed = 91000001 + 104729 * index
            params = native.sample_parameters(seed, regime)
            k, q, beta = native.fields_from_parameters(params, n)
            matrix, load, active = native.assemble(k.astype(np.float64), q.astype(np.float64),
                                                  float(beta), "neumann")
            if not np.all(active):
                raise ArithmeticError("Native Neumann comparison unexpectedly excludes DOFs")
            result = compare_native(k, q, float(beta), matrix, load)
            result.update({"N": n, "regime": regime, "seed": seed})
            results.append(result)
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_fem": _skfem().__version__,
        "native_source": str(Path(native_source).resolve()),
        "native_source_sha256": hashlib.sha256(Path(native_source).read_bytes()).hexdigest(),
        "independent_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_comparison": results,
        "variable_cooling_constant_solution": [variable_cooling_constant_solution(n) for n in (48, 96)],
        "manufactured_cell_center": manufactured_convergence(source_rule="cell_center"),
        "manufactured_quadrature": manufactured_convergence(source_rule="quadrature"),
        "assembly_comparison_passed": all(r["matrix_agrees"] and r["load_agrees"] for r in results),
    }
    report["solution_comparison_passed"] = all(r["solution_agrees"] and r["independent_solve_passed"]
                                               for r in results)
    report["variable_cooling_check_passed"] = all(
        r["max_abs_error"] < 1e-8 and r["reaction_load_identity_max"] < 1e-11
        and abs(r["domain_area"] - 1.0) < 1e-12
        for r in report["variable_cooling_constant_solution"])
    report["manufactured_convergence_passed"] = all(
        rows[-1]["L2_order"] > 1.8 and rows[-1]["H1_order"] > 0.9
        and all(r["L2_quadrature_4_vs_6_abs"] < 1e-8
                and r["H1_quadrature_4_vs_6_abs"] < 1e-8 for r in rows)
        for rows in (report["manufactured_cell_center"], report["manufactured_quadrature"]))
    report["all_checks_passed"] = all(report[key] for key in (
        "assembly_comparison_passed", "solution_comparison_passed",
        "variable_cooling_check_passed", "manufactured_convergence_passed"))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--native-source", required=True)
    check.add_argument("--output", required=True)
    export = sub.add_parser("export")
    export.add_argument("--case-npz", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--temperature-key", default="u")
    export.add_argument("--prediction-keys", nargs="*", default=[])
    export.add_argument("--case-index", type=int, default=None,
                        help="Select a case from batched arrays; omit for a single-case file")
    render = sub.add_parser("render")
    render.add_argument("--vtu", required=True)
    render.add_argument("--scalars", required=True)
    render.add_argument("--association", choices=("point", "cell"), default="point")
    render.add_argument("--output-prefix", required=True)
    render.add_argument("--cmap", default="viridis")
    render.add_argument("--contours", type=int, default=0)
    render.add_argument("--log-scale", action="store_true")
    render.add_argument("--show-edges", action="store_true")
    render.add_argument("--warp-factor", type=float)
    render.add_argument("--flux-vectors")
    args = parser.parse_args()
    if args.command == "verify":
        report = verify(args.native_source, args.output)
        print(json.dumps({"report": args.output,
                          "all_checks_passed": report["all_checks_passed"]}, indent=2))
        if not report["all_checks_passed"]:
            raise SystemExit(2)
    elif args.command == "export":
        with np.load(args.case_npz, allow_pickle=False) as data:
            def pick(name):
                value = data[name]
                return value if args.case_index is None else value[args.case_index]
            info = export_vtu(args.output, pick("k"), pick("q"), pick("beta"),
                              pick(args.temperature_key),
                              {key: pick(key) for key in args.prediction_keys})
        print(json.dumps(info, indent=2))
    else:
        print(json.dumps(render_vtu(args.vtu, args.output_prefix, args.scalars,
                                    args.association, args.cmap, log_scale=args.log_scale,
                                    contours=args.contours, show_edges=args.show_edges,
                                    warp_factor=args.warp_factor, flux_vectors=args.flux_vectors), indent=2))


if __name__ == "__main__":
    main()
