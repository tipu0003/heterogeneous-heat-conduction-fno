"""Generate native Q1 field files and display metadata for the prescribed cases."""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VTK_SMP_MAX_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import argparse
import hashlib
import json
import platform
import re
import string
import sys
import textwrap
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from PIL import Image
import pyvista as pv

from independent_fem import assemble_skfem, export_vtu, field_data, grid_topology


LABELS = {
    "raw_raw": "Raw FNO",
    "raw": "Raw FNO + balance",
    "normalized_raw": "Scaled FNO",
    "normalized": "Scaled FNO + balance",
    "centered": "Centered FNO",
    "factored": "Scaled + centered FNO",
    "factored_energy": "Energy-trained FNO",
    "G12": "Galerkin G12",
    "G24": "Galerkin G24",
    "Classical_cycle12": "Classical G12 cycle",
    "Classical_cycle12x2": "Two classical G12 cycles",
    "Classical_contrast_cycle12": "Enriched G12, zero start (1)",
    "Classical_contrast_cycle12x2": "Enriched G12, zero start (2)",
    "Legacy_FE-CoNO": "FE-CoNO + balance",
    "Legacy_FNO": "Archived FNO + balance",
    "Legacy_UNet": "U-Net + balance",
    "Legacy_DeepONet": "DeepONet + balance",
}


def method_label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    for suffix, text in (("_contrast_cycle12x2", " + two enriched G12 cycles"),
                         ("_contrast_cycle12", " + enriched G12 cycle"),
                         ("_cycle12x2", " + two G12 cycles"),
                         ("_cycle12", " + G12 cycle"),
                         ("_cycle24", " + G24 cycle"),
                         ("_J30", " + 30 Jacobi steps"),
                         ("_J3", " + 3 Jacobi steps")):
        if name.endswith(suffix):
            base = name[:-len(suffix)]
            short = "Energy FNO" if base == "factored_energy" else LABELS.get(base, base)
            return short + text
    return LABELS.get(name, name.replace("_", " "))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_harmonic_mode(name: str) -> bool:
    """Distinguish raw, dimensionless basis arrays from temperature fields."""
    return re.fullmatch(r"contrast_mode_\d+", name) is not None


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def q1_upsample(values: np.ndarray, subdivisions: int) -> np.ndarray:
    """Evaluate the actual Q1 interpolant on a finer visualization grid."""
    u = np.asarray(values, dtype=np.float64)
    if u.ndim != 2 or min(u.shape) < 2 or subdivisions < 1:
        raise ValueError("Q1 display requires a nodal 2D array and subdivisions >= 1")
    cy, cx = u.shape[0] - 1, u.shape[1] - 1
    sx = np.arange(cx * subdivisions + 1, dtype=float) / subdivisions
    sy = np.arange(cy * subdivisions + 1, dtype=float) / subdivisions
    ix = np.minimum(sx.astype(int), cx - 1)
    iy = np.minimum(sy.astype(int), cy - 1)
    tx, ty = sx - ix, sy - iy
    a = u[iy[:, None], ix[None, :]]
    b = u[iy[:, None], ix[None, :] + 1]
    c = u[iy[:, None] + 1, ix[None, :] + 1]
    d = u[iy[:, None] + 1, ix[None, :]]
    return ((1.0 - ty[:, None]) * ((1.0 - tx[None, :]) * a + tx[None, :] * b)
            + ty[:, None] * ((1.0 - tx[None, :]) * d + tx[None, :] * c))


def vtk_quad_grid(cell_shape: tuple[int, int]) -> pv.UnstructuredGrid:
    points, cells = grid_topology(cell_shape)
    packed = np.column_stack((np.full(len(cells), 4, dtype=np.int64), cells))
    return pv.UnstructuredGrid(packed.ravel(), np.full(len(cells), 9, dtype=np.uint8),
                               np.column_stack((points, np.zeros(len(points)))))


@dataclass
class Case:
    path: Path
    data: dict[str, np.ndarray]
    grid: pv.UnstructuredGrid
    cell: dict[str, np.ndarray]
    metadata: dict[str, Any]
    node_shape: tuple[int, int]
    mu: float
    seed: int
    methods: tuple[str, ...]
    display_cache: dict[int, pv.UnstructuredGrid] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, export_dir: Path) -> "Case":
        with np.load(path, allow_pickle=False) as archive:
            data = {key: np.array(archive[key], copy=True) for key in archive.files}
        required = {"k", "q", "beta", "reference", "reference_fluctuation", "mu", "seed"}
        missing = sorted(required - data.keys())
        if missing:
            raise ValueError(f"{path.name}: missing {missing}")
        k = np.asarray(data["k"], dtype=float)
        shape = tuple(n + 1 for n in k.shape)
        if k.ndim != 2 or data["reference"].shape != shape:
            raise ValueError(f"{path.name}: incompatible cell and nodal dimensions")
        for key, values in data.items():
            if np.issubdtype(values.dtype, np.number) and not np.all(np.isfinite(values)):
                raise ValueError(f"{path.name}: nonfinite values in {key}")
        mu = float(np.asarray(data["mu"]).reshape(-1)[0])
        seed = int(np.asarray(data["seed"]).reshape(-1)[0])
        harmonic_modes = tuple(sorted((key for key in data if is_harmonic_mode(key)),
                                      key=lambda key: int(key.rsplit("_", 1)[1])))
        for key in harmonic_modes:
            if data[key].shape != shape:
                raise ValueError(f"{path.name}: {key} must be a nodal Q1 basis array")
        methods = tuple(sorted(key for key, value in data.items()
                               if value.shape == shape and key not in
                               {"reference", "reference_fluctuation"}
                               and not is_harmonic_mode(key)))
        predictions = {name: data[name] for name in methods}
        system = assemble_skfem(data["k"], data["q"], data["beta"])
        b = np.asarray(system.R.sum(axis=1)).ravel()
        shifted = replace(system, f=system.f - mu * b)
        # Use the saved bounded reference response for its derivatives. The
        # total temperature is retained in the VTU and temperature panels.
        shifted_predictions = {name: data[name] - mu for name in methods}
        _, stable_cell, stable_meta = field_data(shifted, data["reference_fluctuation"],
                                                 shifted_predictions)
        extra_point = {"reference_fluctuation": data["reference_fluctuation"].ravel()}
        extra_point.update({f"{name}_fluctuation": value.ravel()
                            for name, value in shifted_predictions.items()})
        # These are raw harmonic basis functions, not temperature predictions.
        # Preserve their amplitudes and do not apply mu, balance, flux-error,
        # or temperature-error calculations to them.
        extra_point.update({name: np.asarray(data[name], dtype=float).ravel()
                            for name in harmonic_modes})
        extra_cell = {f"stable_{name}": np.asarray(value) for name, value in stable_cell.items()
                      if name not in {"conductivity", "cooling", "source", "cell_area"}}
        reference_average = (data["reference"][:-1, :-1] + data["reference"][:-1, 1:]
                             + data["reference"][1:, 1:] + data["reference"][1:, :-1]) / 4.0
        beta = np.broadcast_to(data["beta"], k.shape)
        net_heating = np.asarray(data["q"]) - beta * reference_average
        extra_cell["reference_net_volumetric_heating"] = net_heating.ravel()
        output = export_dir / path.with_suffix(".vtu").name
        info = export_vtu(output, data["k"], data["q"], data["beta"], data["reference"],
                          predictions=predictions, extra_point_data=extra_point,
                          extra_cell_data=extra_cell)
        info.update({
            "case_index": 0,
            "parameter_seed": seed,
            "input_npz": path.name,
            "input_npz_sha256": sha256(path),
            "selection_rule": "First case (index zero) in each predeclared regime",
            "temperature_level_mu": mu,
            "stable_fluctuation_diagnostics": stable_meta,
            "stable_fields": "Computed from saved reference fluctuation and prediction-minus-mu",
            "net_heating_definition": "q - beta * Q1 cell-average reference temperature",
            "harmonic_basis_fields": {
                name: {"role": "raw conductivity-based harmonic basis",
                       "dimensionless": True, "temperature_offset_applied": False,
                       "raw_min": float(np.min(data[name])),
                       "raw_max": float(np.max(data[name]))}
                for name in harmonic_modes},
            "temperature_prediction_fields": list(methods),
        })
        atomic_json(output.with_suffix(".json"), info)
        grid = pv.read(str(output))
        grid.field_data["case_index"] = np.array([0], dtype=np.int64)
        grid.field_data["parameter_seed"] = np.array([seed], dtype=np.int64)
        grid.field_data["temperature_level_mu"] = np.array([mu], dtype=np.float64)
        grid.field_data["source_npz_sha256"] = np.array([sha256(path)])
        grid.field_data["coordinate_convention"] = np.array(["y-row/x-column; C-order; unit square"])
        if harmonic_modes:
            grid.field_data["harmonic_basis_fields"] = np.array(harmonic_modes)
            grid.field_data["harmonic_basis_convention"] = np.array([
                "Raw dimensionless harmonic functions; no temperature mean subtraction"])
        grid.save(output, binary=True)
        info["sha256"] = sha256(output)
        atomic_json(output.with_suffix(".json"), info)
        print(json.dumps({"stage": "native_export", "case": path.name,
                          "seed": seed, "nodes": grid.n_points, "cells": grid.n_cells}), flush=True)
        return cls(path, data, grid, stable_cell, info, shape, mu, seed, methods)

    def require(self, name: str) -> str:
        if name not in self.methods:
            raise KeyError(f"{self.path.name}: method {name!r} missing; available {self.methods}")
        return name

    def baseline(self) -> str:
        return self.require("Legacy_FE-CoNO" if "Legacy_FE-CoNO" in self.methods else "raw")

    def harmonic_mode(self, index: int = 1) -> np.ndarray:
        key = f"contrast_mode_{index}"
        if key not in self.data:
            raise KeyError(f"{self.path.name}: raw harmonic basis field {key!r} missing")
        values = np.asarray(self.data[key], dtype=float)
        if values.shape != self.node_shape:
            raise ValueError(f"{self.path.name}: malformed harmonic basis field {key!r}")
        return values

    def point(self, name: str, kind: str = "temperature") -> np.ndarray:
        if name == "reference":
            if kind == "fluctuation":
                return np.asarray(self.data["reference_fluctuation"], dtype=float)
            if kind == "temperature":
                return np.asarray(self.data["reference"], dtype=float)
            raise ValueError(kind)
        self.require(name)
        if kind == "temperature":
            return np.asarray(self.data[name], dtype=float)
        if kind == "fluctuation":
            return np.asarray(self.data[name], dtype=float) - self.mu
        if kind == "error":
            return (np.asarray(self.data[name], dtype=float) - self.mu
                    - np.asarray(self.data["reference_fluctuation"], dtype=float))
        raise ValueError(kind)

    def cell_field(self, name: str, kind: str) -> np.ndarray:
        if name == "reference":
            key = {"flux": "heat_flux_magnitude", "vector": "heat_flux",
                   "flux_rms": "heat_flux_rms"}[kind]
        else:
            self.require(name)
            key = f"{name}_" + {"flux": "heat_flux_magnitude", "vector": "heat_flux",
                                  "flux_error": "flux_error_rms",
                                  "energy_error": "energy_error_density"}[kind]
        return np.asarray(self.cell[key], dtype=float)


@dataclass
class Panel:
    case: Case
    values: np.ndarray
    association: str
    label: str
    color_label: str
    group: str
    cmap: str = "viridis"
    symmetric: bool = False
    logarithmic: bool = False
    nonnegative: bool = False
    contours: int = 0
    mesh_edges: bool = False
    vectors: np.ndarray | None = None
    vector_group: str | None = None
    source_field: str = ""
    field_role: str = "physical_field"


def point_panel(case: Case, name: str, kind: str, group: str,
                label: str | None = None) -> Panel:
    descriptions = {"temperature": ("Temperature $u$", "inferno", False),
                    "fluctuation": ("Fluctuation $u-\\mu$", "RdBu_r", True),
                    "error": ("Temperature error", "RdBu_r", True)}
    title, cmap, symmetric = descriptions[kind]
    return Panel(case, case.point(name, kind), "point",
                 label or ("Reference" if name == "reference" else method_label(name)),
                 title, group, cmap, symmetric=symmetric,
                 contours=5 if kind != "error" else 0,
                 source_field=f"{name}:{kind}", field_role=kind)


def cell_panel(case: Case, name: str, kind: str, group: str,
               label: str | None = None, vectors: bool = False,
               logarithmic: bool = False) -> Panel:
    descriptions = {"flux": ("Flux magnitude $|\\bar{\\mathbf{j}}|$", "viridis"),
                    "flux_error": ("Flux error (cell RMS)", "magma"),
                    "energy_error": ("Energy-error density", "magma")}
    title, cmap = descriptions[kind]
    return Panel(case, case.cell_field(name, kind), "cell",
                 label or ("Reference" if name == "reference" else method_label(name)),
                 title, group, cmap, logarithmic=logarithmic,
                 nonnegative=True,
                 vectors=case.cell_field(name, "vector") if vectors else None,
                 vector_group=group if vectors else None,
                 source_field=f"{name}:{kind}", field_role=kind)


class NativeRenderer:
    def __init__(self, pixels: int, subdivisions: int, native_dir: Path):
        # Old Linux wheels require an X server even for off-screen rendering.
        # Check this before constructing a render window: VTK otherwise aborts
        # the process, rather than raising a Python exception.
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            from vtkmodules import vtkRenderingOpenGL2 as vtk_gl
            if not os.environ.get("VTK_DEFAULT_OPENGL_WINDOW"):
                if hasattr(vtk_gl, "vtkEGLRenderWindow"):
                    os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkEGLRenderWindow"
                elif hasattr(vtk_gl, "vtkOSOpenGLRenderWindow"):
                    os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkOSOpenGLRenderWindow"
                else:
                    raise RuntimeError(
                        "This VTK build needs an X display. Use an EGL/OSMesa-enabled "
                        "VTK build (recent official wheels), or run under Xvfb. "
                        "No figure was rendered.")
        self.pixels = pixels
        self.subdivisions = subdivisions
        self.native_dir = native_dir
        self.native_dir.mkdir(parents=True, exist_ok=True)

    def render(self, panel: Panel, norm: colors.Normalize, vector_scale: float,
               filename: str) -> np.ndarray:
        if panel.association == "point":
            if self.subdivisions not in panel.case.display_cache:
                cy, cx = np.asarray(panel.case.data["k"]).shape
                panel.case.display_cache[self.subdivisions] = vtk_quad_grid(
                    (cy * self.subdivisions, cx * self.subdivisions))
            display = panel.case.display_cache[self.subdivisions].copy(deep=True)
            values = q1_upsample(panel.values.reshape(panel.case.node_shape), self.subdivisions).ravel()
            display.point_data["display_scalar"] = values
        elif panel.association == "cell":
            display = panel.case.grid.copy(deep=True)
            values = np.asarray(panel.values).reshape(-1)
            display.cell_data["display_scalar"] = values
        else:
            raise ValueError(panel.association)
        if len(values) != (display.n_points if panel.association == "point" else display.n_cells):
            raise ValueError(f"Wrong field length for {panel.source_field}")
        plotter = pv.Plotter(off_screen=True, window_size=(self.pixels, self.pixels),
                             lighting="none")
        plotter.set_background("white")
        plotter.add_mesh(display, scalars="display_scalar", preference=panel.association,
                         cmap=panel.cmap, clim=(float(norm.vmin), float(norm.vmax)),
                         log_scale=panel.logarithmic, show_scalar_bar=False,
                         lighting=False, smooth_shading=False,
                         interpolate_before_map=True, show_edges=False)
        if panel.mesh_edges:
            edges = panel.case.grid.extract_all_edges()
            points = edges.points.copy()
            points[:, 2] = 0.0004
            edges.points = points
            plotter.add_mesh(edges, color="#16222e", line_width=0.45, opacity=0.45,
                             lighting=False)
        if panel.contours and panel.association == "point" and np.ptp(values) > 0.0:
            levels = np.linspace(float(norm.vmin), float(norm.vmax), panel.contours + 2)[1:-1]
            iso = display.contour(isosurfaces=levels, scalars="display_scalar")
            if iso.n_points:
                points = iso.points.copy()
                points[:, 2] = 0.0006
                iso.points = points
                plotter.add_mesh(iso, color="#272f38", line_width=1.0,
                                 opacity=0.45, lighting=False)
        if panel.vectors is not None and vector_scale > 0.0:
            cy, cx = panel.case.data["k"].shape
            stride = max(1, int(np.ceil(max(cx, cy) / 14)))
            yy = np.arange(stride // 2, cy, stride)
            xx = np.arange(stride // 2, cx, stride)
            take = (yy[:, None] * cx + xx[None, :]).ravel()
            centers = panel.case.grid.cell_centers().points[take].copy()
            centers[:, 2] = 0.001
            samples = pv.PolyData(centers)
            vectors = np.asarray(panel.vectors)[take] / vector_scale
            # A common factor for each vector group preserves relative lengths.
            samples.point_data["flux_vector"] = vectors
            glyph = samples.glyph(orient="flux_vector", scale="flux_vector", factor=0.065)
            if glyph.n_points:
                plotter.add_mesh(glyph, color="#101a28", lighting=False)
                # Trace the same native glyph geometry so arrows remain visible
                # over dark scalar colors without changing any vector or length.
                plotter.add_silhouette(glyph, color="#ffffff",
                                       line_width=max(1.5, self.pixels / 800.0),
                                       feature_angle=None, decimate=None)
        plotter.camera_position = [(0.5, 0.5, 3.0), (0.5, 0.5, 0.0), (0.0, 1.0, 0.0)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = 0.5
        try:
            plotter.show(auto_close=False, interactive=False)
            image = plotter.screenshot(transparent_background=False, return_img=True)
        finally:
            plotter.close()
        if image is None or image.ndim != 3:
            raise RuntimeError("VTK did not return a rendered field image")
        Image.fromarray(image).save(self.native_dir / filename)
        return image


def limits_for(panels: list[Panel]) -> dict[str, colors.Normalize]:
    groups: dict[str, list[Panel]] = {}
    for panel in panels:
        groups.setdefault(panel.group, []).append(panel)
    result = {}
    for group, members in groups.items():
        styles = {(m.cmap, m.symmetric, m.logarithmic, m.nonnegative) for m in members}
        if len(styles) != 1:
            raise ValueError(f"Inconsistent color scale specification in {group}")
        values = np.concatenate([np.asarray(m.values).reshape(-1) for m in members])
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite display data in {group}")
        first = members[0]
        if first.logarithmic:
            if np.any(values < 0.0):
                raise ValueError(f"Negative values cannot use a logarithmic scale: {group}")
            positive = values[values > 0.0]
            lo = float(positive.min()) if positive.size else 1e-16
            hi = float(positive.max()) if positive.size else 1e-15
            if hi <= lo:
                lo, hi = lo / 2.0, hi * 2.0
            result[group] = colors.LogNorm(lo, hi, clip=True)
        elif first.symmetric:
            maximum = float(np.max(np.abs(values)))
            maximum = maximum if maximum > 0.0 else 1e-15
            result[group] = colors.Normalize(-maximum, maximum)
        else:
            lo = 0.0 if first.nonnegative else float(values.min())
            hi = float(values.max())
            if hi <= lo:
                padding = max(abs(lo) * 0.02, 1e-12)
                lo, hi = lo - padding, hi + padding
            result[group] = colors.Normalize(lo, hi)
    return result


def format_colorbar(colorbar, logarithmic: bool, fontsize: float = 11.5) -> None:
    if logarithmic:
        colorbar.locator = ticker.LogLocator(base=10.0, numticks=4)
        colorbar.formatter = ticker.LogFormatterSciNotation(base=10.0, labelOnlyBase=False)
        colorbar.update_ticks()
        colorbar.minorticks_off()
    else:
        colorbar.locator = ticker.MaxNLocator(nbins=4, min_n_ticks=3)
        formatter = ticker.ScalarFormatter(useMathText=True, useOffset=False)
        formatter.set_powerlimits((-3, 4))
        colorbar.formatter = formatter
        colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=fontsize, length=3.0, width=0.7, pad=2)
    colorbar.ax.xaxis.get_offset_text().set_fontsize(fontsize)
    colorbar.outline.set_linewidth(0.65)


def make_figure(name: str, panels: list[Panel], ncols: int, caption: str,
                output: Path, renderer: NativeRenderer, width_pixels: int) -> dict[str, Any]:
    nrows = int(np.ceil(len(panels) / ncols))
    width = 8.8 if ncols == 2 else 12.8
    height = 4.6 * nrows
    # At 160 mm print width, 15 pt on the 12.8-inch canvas becomes 7.38 pt.
    # Keep the already larger printed type in the two-column figure.
    three_columns = ncols == 3
    axis_fontsize = 15 if three_columns else 14
    tick_fontsize = 15 if three_columns else 11.8
    title_fontsize = 16 if three_columns else 14
    colorbar_fontsize = 15 if three_columns else 13
    norms = limits_for(panels)
    vector_scales: dict[str, float] = {}
    for panel in panels:
        if panel.vectors is not None:
            key = panel.vector_group or panel.group
            maximum = float(np.linalg.norm(panel.vectors, axis=1).max())
            vector_scales[key] = max(vector_scales.get(key, 0.0), maximum)
    fig = plt.figure(figsize=(width, height), facecolor="white")
    outer = fig.add_gridspec(nrows, ncols, left=0.058, right=0.980, bottom=0.075,
                             top=0.919, wspace=0.32, hspace=0.40)
    metadata = []
    for index, panel in enumerate(panels):
        inner = outer[index // ncols, index % ncols].subgridspec(
            2, 1, height_ratios=(1.0, 0.058), hspace=0.40)
        ax = fig.add_subplot(inner[0])
        cax = fig.add_subplot(inner[1])
        norm = norms[panel.group]
        image_name = f"{name}_{string.ascii_lowercase[index]}.png"
        image = renderer.render(panel, norm, vector_scales.get(panel.vector_group or panel.group, 0.0),
                                image_name)
        ax.imshow(image, origin="upper", extent=(0.0, 1.0, 0.0, 1.0), interpolation="none")
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
        ax.set_xlabel("$x$", fontsize=axis_fontsize, labelpad=1)
        ax.set_ylabel("$y$", fontsize=axis_fontsize, labelpad=1)
        ax.tick_params(labelsize=tick_fontsize, length=3.2, width=0.8, pad=2)
        for spine in ax.spines.values():
            spine.set_color("#344252")
            spine.set_linewidth(0.75)
        # Keep the method and correction count readable at the right figure edge.
        # This changes only typesetting; field selection and all scales stay fixed.
        title_breaks = {
            "Energy FNO + two G12 cycles": "Energy FNO + G12\n(two cycles)",
            "First-cycle temperature change": "First-cycle\ntemperature change",
            "Second-cycle temperature change": "Second-cycle\ntemperature change",
            "Local change in error energy": "Local change in\nerror energy",
            "Spatial cooling coefficient": "Spatial cooling\ncoefficient",
            "Net volumetric heating": "Net volumetric\nheating",
            "Insulating barrier and mesh": "Insulating barrier\nand mesh",
            "Harmonic basis mode 1": "Harmonic basis\nmode 1",
            "Geometric G12: neural start": "Geometric G12:\nneural start",
            "Enriched G12: zero start": "Enriched G12:\nzero start",
            "Enriched G12: neural start": "Enriched G12:\nneural start",
        }
        display_label = title_breaks.get(panel.label, panel.label)
        label = "\n".join(
            textwrap.fill(line, width=23 if three_columns else 37,
                          break_long_words=False, break_on_hyphens=False)
            for line in display_label.splitlines())
        ax.set_title(f"({string.ascii_lowercase[index]}) {label}", loc="left",
                     fontsize=title_fontsize, fontweight="medium", pad=9, color="#182433")
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=panel.cmap),
                           cax=cax, orientation="horizontal")
        format_colorbar(bar, panel.logarithmic, fontsize=15 if three_columns else 11.5)
        bar.set_label(panel.color_label, fontsize=colorbar_fontsize, labelpad=4, color="#182433")
        metadata.append({
            "panel": string.ascii_lowercase[index], "case": panel.case.path.name,
            "case_index": 0, "seed": panel.case.seed, "field": panel.source_field,
            "label": panel.label, "color_label": panel.color_label,
            "display_label": label,
            "field_role": panel.field_role,
            "association": panel.association, "group": panel.group,
            "range": [float(norm.vmin), float(norm.vmax)], "colormap": panel.cmap,
            "logarithmic": panel.logarithmic, "raw_min": float(np.min(panel.values)),
            "raw_max": float(np.max(panel.values)),
            "zero_count": int(np.count_nonzero(np.asarray(panel.values) == 0)),
            "vector_scale": vector_scales.get(panel.vector_group or panel.group),
            "native_image": f"native_panels/{image_name}",
        })
        print(json.dumps({"stage": "panel", "figure": name,
                          "panel": string.ascii_lowercase[index], "field": panel.source_field}), flush=True)
    png = output / f"{name}.png"
    pdf = output / f"{name}.pdf"
    fig.savefig(png, dpi=width_pixels / width, facecolor="white")
    fig.savefig(pdf, dpi=600, facecolor="white", metadata={
        "Title": name, "Subject": caption,
        "Creator": "Q1 FEM / PyVista-VTK field rendering; Matplotlib layout"})
    plt.close(fig)
    with Image.open(png) as check:
        size = list(check.size)
    if size[0] != width_pixels:
        raise RuntimeError(f"PNG width is {size[0]}, expected {width_pixels}")
    info = {"name": name, "caption": caption, "png": png.name, "pdf": pdf.name,
            "png_pixels": size, "panels": metadata,
            "native_panel_pixels": renderer.pixels, "q1_visual_subdivisions": renderer.subdivisions,
            "png_sha256": sha256(png), "pdf_sha256": sha256(pdf)}
    atomic_json(output / f"{name}.json", info)
    print(json.dumps({"stage": "figure_complete", "name": name,
                      "png_pixels": size, "pdf_bytes": pdf.stat().st_size}), flush=True)
    return info


def barrier_figure_spec(barrier: Case, primary: str) -> tuple[list[Panel], str]:
    """Use the fixed barrier case, including the same enriched zero-start control."""
    corrected = primary + "_cycle12x2"
    enriched = primary + "_contrast_cycle12x2"
    enriched_zero = "Classical_contrast_cycle12x2"
    has_enrichment = enriched in barrier.methods or enriched_zero in barrier.methods
    if not has_enrichment:
        # Compatibility with the original evaluation export. Missing enriched
        # results must never be synthesized or relabeled as computed results.
        panels = [
            Panel(barrier, barrier.data["k"], "cell", "Insulating barrier and mesh", "Conductivity $k$",
                  "k", "viridis", logarithmic=True, mesh_edges=True, source_field="conductivity"),
            point_panel(barrier, "reference", "fluctuation", "fluctuation", "Reference fluctuation"),
            cell_panel(barrier, "reference", "flux", "flux", "Reference heat flux", vectors=True),
        ]
        panels += [cell_panel(barrier, method, "flux_error", "flux_error")
                   for method in (primary, corrected, "G24")]
        caption = (f"Insulating-barrier case at index zero (seed {barrier.seed}). "
                   "The conductivity panel uses a logarithmic scale and retains the original material interfaces. "
                   "The upper row shows the reference thermal response and conductive flux. "
                   "The lower row compares cell RMS flux errors on a common scale for the learned prediction, "
                   "its two-cycle correction, and G24. This fixed case is retained irrespective of which method "
                   "has the smallest error.")
        return panels, caption

    for method in (corrected, enriched_zero, enriched):
        barrier.require(method)
    if "contrast_mode_1" in barrier.data:
        mode_panel = Panel(
            barrier, barrier.harmonic_mode(1), "point", "Harmonic basis mode 1",
            "$\\phi_1$ (dimensionless)", "harmonic_basis", "cividis", contours=5,
            source_field="contrast_mode_1", field_role="raw_harmonic_basis")
        mode_description = (
            "Panel (b) shows the first conductivity-based harmonic basis function, dimensionless and "
            "unshifted before coarse-space projection. ")
    elif ("contrast_mode_count" in barrier.data
          and int(np.asarray(barrier.data["contrast_mode_count"]).reshape(-1)[0]) == 0):
        # A genuine zero-mode case stays in the figure; do not select a later
        # case merely to obtain a visually attractive basis function.
        mode_panel = cell_panel(barrier, "reference", "flux", "reference_flux",
                                "Reference heat flux", vectors=True)
        mode_description = (
            "The coefficient-based construction produced no additional harmonic basis function for this fixed case. "
            "Panel (b) therefore shows the reference conductive flux. ")
    else:
        raise KeyError(
            f"{barrier.path.name}: enriched predictions require contrast_mode_1, or an explicit "
            "contrast_mode_count=0 when the construction produces no mode. The case will not be replaced.")

    panels = [
        Panel(barrier, barrier.data["k"], "cell", "Insulating barrier and mesh", "Conductivity $k$",
              "k", "viridis", logarithmic=True, mesh_edges=True, source_field="conductivity"),
        mode_panel,
        point_panel(barrier, "reference", "fluctuation", "reference_fluctuation", "Reference fluctuation"),
    ]
    comparisons = (
        (corrected, "Geometric G12: neural start"),
        (enriched_zero, "Enriched G12: zero start"),
        (enriched, "Enriched G12: neural start"),
    )
    panels += [cell_panel(barrier, method, "energy_error", "barrier_energy_error",
                          label=label, logarithmic=True)
               for method, label in comparisons]
    panels += [cell_panel(barrier, method, "flux_error", "barrier_flux_error", label=label)
               for method, label in comparisons]
    caption = (
        f"Conductivity-based coarse-space enrichment for the insulating-barrier case at index zero "
        f"(seed {barrier.seed}). Panel (a) shows the original conductivity and Q1 mesh; "
        "panel (c) shows the reference temperature relative to the cooling-weighted level. "
        + mode_description +
        "The middle row compares cell-average energy-error densities "
        "$d_E=k|\\nabla e|^2+\\beta e^2$ on a common logarithmic scale. "
        "The lower row compares cell RMS conductive-flux errors on a common linear scale. "
        "Both rows show, from left to right, two geometric G12 cycles from the neural prediction, "
        "two enriched G12 cycles from a zero fluctuation, and two enriched G12 cycles from the same neural prediction. "
        "The enriched runs share the coarse space and smoothing schedule, isolating the contribution "
        "of the learned starting field. "
        "Conductivity-aware coarse spaces have established foundations \\cite{spillane2014robust}. "
        "The present harmonic-region heuristic has no coefficient-independent convergence bound. "
        "Errors retain the discontinuous conductivity and use Q1 Gauss integration. "
        "Zero energy values use the lower color limit.")
    return panels, caption


def figure_specs(cases: dict[str, Case], primary: str, include_weak: bool):
    ordinary = cases["id"]
    material = cases["material"]
    spatial = cases["spatial"]
    barrier = cases["barrier"]
    first_cycle, corrected = primary + "_cycle12", primary + "_cycle12x2"
    for case in (ordinary, material, spatial, barrier):
        for method in (primary, first_cycle, corrected, "G24"):
            case.require(method)
    panels = [
        Panel(ordinary, ordinary.data["k"], "cell", "Conductivity and Q1 mesh",
              "Conductivity $k$", "k", mesh_edges=True, source_field="conductivity"),
        Panel(ordinary, ordinary.data["q"], "cell", "Distributed heat source",
              "Source $q$", "q", "magma", nonnegative=True, source_field="source"),
        point_panel(ordinary, "reference", "temperature", "temperature", "Reference temperature"),
        cell_panel(ordinary, "reference", "flux", "flux", "Reference heat flux", vectors=True),
    ]
    caption = (f"In-distribution case at index zero (parameter seed {ordinary.seed}). "
               "Conductivity and source retain the original cell values. The mesh shows the Q1 elements. "
               "Temperature contours evaluate the bilinear finite-element interpolant. Flux colors show "
               "the magnitude of the element-average conductive flux; arrows show its direction and scaled magnitude. "
               "All coordinates and physical fields are nondimensional.")
    yield "FEM01_domain_reference", panels, 2, caption

    baseline = ordinary.baseline()
    methods = ("reference", baseline, primary)
    panels = [point_panel(ordinary, method, "temperature", "temperature") for method in methods]
    panels += [point_panel(ordinary, method, "fluctuation", "fluctuation") for method in methods]
    caption = (f"Total temperature and the response relative to the cooling-weighted level "
               f"for the fixed in-distribution case (seed {ordinary.seed}). Columns show the reference, "
               f"{method_label(baseline)}, and {method_label(primary)}. Each row uses a common scale. "
               "The lower row subtracts the same input-determined level from every field; it does not "
               "remove a separate fitted offset from each prediction.")
    yield "FEM02_temperature_and_fluctuation", panels, 3, caption

    baseline = material.baseline()
    panels = [cell_panel(material, method, "flux", "flux", vectors=True)
              for method in ("reference", baseline, primary)]
    panels += [cell_panel(material, method, "flux_error", "flux_error")
               for method in (baseline, primary, corrected)]
    caption = (f"Heat-flux comparison for the material-shift case at index zero (seed {material.seed}). "
               "The upper row uses a common flux-magnitude scale and a common arrow-length factor. "
               "The lower row shows the within-cell root-mean-square flux error for the indicated predictions. "
               "A two-by-two Gauss rule evaluates the Q1 flux error exactly within each cell. "
               "No averaging across conductivity interfaces is applied.")
    yield "FEM03_material_flux", panels, 3, caption

    panels = [cell_panel(material, method, "energy_error", "energy", logarithmic=True)
              for method in (baseline, primary, corrected)]
    delta1 = material.point(first_cycle, "fluctuation") - material.point(primary, "fluctuation")
    delta2 = material.point(corrected, "fluctuation") - material.point(first_cycle, "fluctuation")
    reduction = material.cell_field(primary, "energy_error") - material.cell_field(corrected, "energy_error")
    panels += [
        Panel(material, delta1, "point", "First-cycle temperature change",
              "$u_{1}-u_{0}$", "change", "RdBu_r", symmetric=True,
              source_field=f"{first_cycle}-{primary}"),
        Panel(material, delta2, "point", "Second-cycle temperature change",
              "$u_{2}-u_{1}$", "change", "RdBu_r", symmetric=True,
              source_field=f"{corrected}-{first_cycle}"),
        Panel(material, reduction, "cell", "Local change in error energy",
              "$d_{E,0}-d_{E,2}$", "energy_difference", "RdBu_r", symmetric=True,
              source_field=f"{primary}:energy_error-{corrected}:energy_error"),
    ]
    caption = (f"Spatial effect of two G12 correction cycles for the fixed material-shift case "
               f"(seed {material.seed}). The upper row shows the cell-average density "
               "$d_E=k|\\nabla e|^2+\\beta e^2$ on a common logarithmic scale. "
               "The lower row shows the two successive temperature changes and the initial-minus-final "
               "local error-energy density. Positive values in the last panel indicate a local decrease; "
               "negative values indicate a local increase. Global energy reduction does not require every "
               "cell contribution to decrease. Zero energy values, if present, use the lower color limit.")
    yield "FEM04_energy_and_corrections", panels, 3, caption

    beta = np.broadcast_to(spatial.data["beta"], spatial.data["k"].shape)
    panels = [
        Panel(spatial, beta, "cell", "Spatial cooling coefficient", "Cooling $\\beta$",
              "beta", "viridis", source_field="cooling"),
        Panel(spatial, np.asarray(spatial.grid.cell_data["reference_net_volumetric_heating"]),
              "cell", "Net volumetric heating", "$q-\\beta\\bar{u}_e$", "net", "RdBu_r",
              symmetric=True, source_field="reference_net_volumetric_heating"),
        point_panel(spatial, "reference", "fluctuation", "fluctuation", "Reference fluctuation"),
    ]
    panels += [point_panel(spatial, method, "error", "error")
               for method in (primary, corrected, "G24")]
    caption = (f"Spatially varying cooling case at index zero (seed {spatial.seed}). "
               "The first row shows the cell cooling coefficient, reference net volumetric heating "
               "$q-\\beta\\bar{u}_e$, and the reference temperature relative to the cooling-weighted level. "
               "Here $\\bar{u}_e$ is the Q1 cell-average temperature. The second row compares signed "
               "temperature errors on one common scale, including the conventional G24 solution. "
               "The net-heating field is a physical source-minus-cooling quantity, not an assembled nodal residual.")
    yield "FEM05_spatial_cooling", panels, 3, caption

    panels, caption = barrier_figure_spec(barrier, primary)
    yield "FEM06_insulating_barrier", panels, 3, caption

    if include_weak:
        weak = cases["weak"]
        baseline = weak.baseline()
        for method in (primary, corrected):
            weak.require(method)
        panels = [point_panel(weak, method, "fluctuation", "fluctuation")
                  for method in ("reference", baseline, primary)]
        panels += [point_panel(weak, method, "error", "error")
                   for method in (baseline, primary, corrected)]
        caption = (f"Weak-cooling case at index zero (seed {weak.seed}). "
                   "The upper row displays the bounded spatial response after subtracting the same "
                   "input-determined temperature level. The lower row uses a common signed-error scale. "
                   "These fields isolate spatial error from the large temperature level produced by weak cooling.")
        yield "FEM07_weak_cooling", panels, 3, caption


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--fields-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("dev", "test"), default="test")
    parser.add_argument("--method", default="factored_energy")
    parser.add_argument("--png-width", type=int, default=2400)
    parser.add_argument("--native-pixels", type=int, default=1600)
    parser.add_argument("--q1-subdivisions", type=int, default=4)
    parser.add_argument("--skip-weak", action="store_true")
    parser.add_argument("--only", nargs="*", help="Optional figure stems for a bounded rerender")
    args = parser.parse_args()
    if args.fields_dir is None:
        if args.root is None:
            parser.error("Provide --root or --fields-dir")
        args.fields_dir = args.root / f"evaluation_{args.stage}" / "fields"
    output = args.output or args.fields_dir.parent / "native_figures"
    if args.png_width < 1200 or args.native_pixels < 600 or args.q1_subdivisions < 1:
        parser.error("Use PNG width >=1200, native pixels >=600, and subdivisions >=1")
    required = ("id", "material", "spatial", "barrier") + (() if args.skip_weak else ("weak",))
    paths = {regime: args.fields_dir / f"{args.stage}_{regime}_first_case.npz" for regime in required}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required fixed-case outputs are missing: " + "; ".join(missing))
    output.mkdir(parents=True, exist_ok=True)
    export_dir = output / "vtk_fields"
    native_dir = output / "native_panels"
    export_dir.mkdir(exist_ok=True)
    native_dir.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14, "mathtext.fontset": "dejavusans",
        "axes.labelcolor": "#182433", "xtick.color": "#344252", "ytick.color": "#344252",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    cases = {regime: Case.load(path, export_dir) for regime, path in paths.items()}
    # Export additional requested regimes even when the six main figures do
    # not use them. Their native datasets remain available for inspection.
    for regime in ("strong",):
        path = args.fields_dir / f"{args.stage}_{regime}_first_case.npz"
        if path.is_file() and regime not in cases:
            cases[regime] = Case.load(path, export_dir)
    renderer = NativeRenderer(args.native_pixels, args.q1_subdivisions, native_dir)
    manifest = {
        "generator": Path(__file__).name, "generator_sha256": sha256(Path(__file__)),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "matplotlib": matplotlib.__version__, "pyvista": pv.__version__,
        "vtk": pv.vtk_version_info.__str__(), "method": args.method, "stage": args.stage,
        "selection": "Index zero in every fixed regime; no error-based selection",
        "units": "nondimensional", "case_seeds": {key: value.seed for key, value in cases.items()},
        "case_field_roles": {
            key: {"temperature_predictions": list(value.methods),
                  "raw_harmonic_basis": list(value.metadata["harmonic_basis_fields"])}
            for key, value in cases.items()},
        "coarse_space_context": {
            "bibliography_key": "spillane2014robust", "doi": "10.1007/s00211-013-0576-y",
            "prior_method": "Generalized eigenproblems in subdomain overlaps with robustness analysis",
            "current_method": "Prescribed conductivity-region harmonic enrichment of geometric G12",
            "scope": "No GenEO implementation or coefficient-independent robustness theorem is claimed"},
        "figures": [],
    }
    for name, panels, ncols, caption in figure_specs(cases, args.method, not args.skip_weak):
        if args.only and name not in args.only:
            continue
        manifest["figures"].append(make_figure(name, panels, ncols, caption,
                                               output, renderer, args.png_width))
        atomic_json(output / "figure_manifest.json", manifest)
    if not manifest["figures"]:
        raise ValueError("No requested figure names matched")
    captions = []
    for item in manifest["figures"]:
        captions.append("\\begin{figure}[!htbp]\n\\centering\n"
                        f"\\includegraphics[width=\\linewidth]{{{item['pdf']}}}\n"
                        f"\\caption{{{item['caption']}}}\n"
                        f"\\label{{fig:{item['name'].lower()}}}\n\\end{{figure}}\n")
    (output / "native_figure_captions.tex").write_text("\n".join(captions), encoding="utf-8")
    print(json.dumps({"stage": "complete", "figures": len(manifest["figures"]),
                      "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
