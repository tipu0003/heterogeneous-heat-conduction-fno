"""Publication figures 8--10 from completed numerical records only.

No solver results are generated here. Missing required inputs stop the build.
Optional neural timing points require a measured total cost, one CPU thread,
and an explicit flag that inference is included. Infinite certificates remain
in the figure metadata and are counted in the displayed annotation.

Outputs: vector PDF, SVG, 600 dpi PNG, per-figure plotdata JSON, captions.json.
Use --selected and --cycle only after freezing the development-set choice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

REGIMES = ["id", "material", "source", "weak", "strong", "spatial", "barrier"]
REGIME_LABELS = {"id": "Ordinary", "material": "Material", "source": "Source",
                 "weak": "Weak cooling", "strong": "Strong cooling",
                 "spatial": "Spatial cooling", "barrier": "Barrier"}
SHORT_LABELS = {"id": "Ord.", "material": "Mat.", "source": "Src.",
                "weak": "Wk.", "strong": "Str.",
                "spatial": "Spat.", "barrier": "Barr."}
# Okabe--Ito colors; the final grey is distinct from the six saturated colors.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6F6F6F"]
PALETTE = dict(zip(REGIMES, COLORS))
METHOD_COLOR = {"Direct-LU": "#262626", "Galerkin-12": "#CC79A7",
                "Galerkin-24": "#009E73", "Jacobi-PCG": "#0072B2",
                "SA-AMG-PCG": "#D55E00"}
METHOD_MARKER = {"Direct-LU": "s", "Galerkin-12": "v", "Galerkin-24": "^",
                 "Jacobi-PCG": "o", "SA-AMG-PCG": "D"}
EXTRA_TIMING_LABELS = {
    "factored_energy": "FNO ensemble",
    "factored_energy_cycle12x2": "FNO + 2 G12",
    "factored_energy_contrast_cycle12x2": "FNO + 2 enriched",
    "Classical_cycle12x2": "Zero + 2 G12",
    "Classical_contrast_cycle12x2": "Zero + 2 enriched",
}
EXTRA_TIMING_COLORS = {
    "factored_energy": "#E69F00",
    "factored_energy_cycle12x2": "#56B4E9",
    "factored_energy_contrast_cycle12x2": "#CC79A7",
    "Classical_cycle12x2": "#427C69",
    "Classical_contrast_cycle12x2": "#8A562D",
}
BOOTSTRAP_SEED = 20261202
BOOTSTRAP_REPLICATES = 5000


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15,
        "axes.labelsize": 16, "axes.titlesize": 16,
        "xtick.labelsize": 15, "ytick.labelsize": 15,
        "legend.fontsize": 14.5, "figure.dpi": 140,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.8,
        "lines.linewidth": 1.5, "lines.markersize": 6,
        "axes.axisbelow": True, "grid.color": "#D8DDE3",
        "grid.linewidth": 0.65, "grid.alpha": 0.7,
        "mathtext.fontset": "dejavusans",
    })


def clean_json(value: Any):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return "NaN" if np.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    return value


def records(frame: pd.DataFrame):
    return frame.where(pd.notna(frame), None).to_dict(orient="records")


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path, required_columns=()) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required measured results are missing: {path}")
    frame = pd.read_csv(path)
    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} lacks required columns {sorted(missing)}")
    return frame


def panel(ax, label):
    ax.text(-0.09, 1.025, f"({label})", transform=ax.transAxes,
            ha="left", va="bottom", fontweight="bold", fontsize=16)


def save(fig, output: Path, name: str, data: dict, caption: str):
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.07}
        if suffix == "png":
            kwargs["dpi"] = 600
        if suffix == "pdf":
            kwargs["metadata"] = {"CreationDate": None, "ModDate": None}
        fig.savefig(output / f"{name}.{suffix}", **kwargs)
    data["caption"] = caption
    (output / f"{name}_plotdata.json").write_text(
        json.dumps(clean_json(data), indent=2, allow_nan=False), encoding="utf-8")
    plt.close(fig)
    return {"figure": name, "caption": caption,
            "files": {ext: str(output / f"{name}.{ext}") for ext in ("pdf", "svg", "png")}}


def finite_positive(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values) & (values > 0)]


def verification_figure(root: Path, output: Path):
    path = root / "independent_verification.json"
    extension_path = root / "extension_verification.json"
    for required in (path, extension_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    report = json.loads(path.read_text(encoding="utf-8"))
    extension_report = json.loads(extension_path.read_text(encoding="utf-8"))
    mms = pd.DataFrame(report["manufactured_cell_center"])
    native = pd.DataFrame(extension_report["independent_checks"])
    constant = pd.DataFrame(report["variable_cooling_constant_solution"])
    if len(mms) < 3 or native.empty or constant.empty:
        raise ValueError("Numerical verification report is incomplete")
    for n, group in native.groupby("n"):
        if set(group.regime) != set(REGIMES):
            raise ValueError(f"Independent fluctuation checks omit a regime at N={n}")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.1), layout="constrained")
    ax = axes[0]
    h = mms["h"].to_numpy(float)
    ax.loglog(h, mms["L2_relative"], "o-", color=COLORS[0], label=r"Integrated $L^2$")
    ax.loglog(h, mms["H1_seminorm_relative"], "s-", color=COLORS[1], label=r"Integrated $H^1$ seminorm")
    ax.invert_xaxis()
    ax.set_xlabel("Element size, h")
    ax.set_ylabel("Relative integrated error")
    ax.grid(True, which="both")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.035),
              frameon=False, borderaxespad=0)
    last = mms.iloc[-1]
    if "L2_order" in mms and "H1_order" in mms:
        ax.text(0.04, 0.06, "Final observed order\n"
                + rf"$L^2$: {last['L2_order']:.3f}; $H^1$: {last['H1_order']:.3f}",
                transform=ax.transAxes, fontsize=14.5, va="bottom")
    panel(ax, "a")

    ax = axes[1]
    aggregation = native.groupby("n", sort=True).agg({
        "matrix_relative": "max",
        "load_relative": "max",
        "fluctuation_relative": "max",
    }).reset_index().rename(columns={"n": "N"})
    series = [
        (aggregation["N"], aggregation["matrix_relative"], "Matrix", "o", COLORS[0]),
        (aggregation["N"], aggregation["load_relative"], "Load", "s", COLORS[1]),
        (aggregation["N"], aggregation["fluctuation_relative"], "Fluctuation", "^", COLORS[2]),
        (constant["N"], constant["relative_nodal_error"], "Variable cooling", "D", COLORS[3]),
    ]
    all_positive = finite_positive(np.concatenate([np.asarray(s[1]) for s in series]))
    floor = min(all_positive) / 3 if all_positive.size else 1e-18
    zero_count = 0
    for x, y, label, marker, color in series:
        values = np.asarray(y, float)
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Invalid verification discrepancy")
        zero_count += int(np.sum(values == 0))
        shown = np.where(values == 0, floor, values)
        ax.semilogy(x, shown, marker=marker, color=color, label=label)
        if np.any(values == 0):
            ax.scatter(np.asarray(x)[values == 0], shown[values == 0], marker="v",
                       s=70, facecolors="white", edgecolors=color, zorder=5)
    ax.set_xticks(sorted(set(aggregation["N"]) | set(constant["N"])))
    ax.set_xlabel("Nodes per coordinate direction, N")
    ax.set_ylabel("Maximum relative discrepancy")
    ax.grid(True, which="both")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.035), ncols=2,
              frameon=False, borderaxespad=0, columnspacing=0.9)
    if zero_count:
        ax.text(0.03, 0.02, f"{zero_count} exact zeros shown at {floor:.1e}",
                transform=ax.transAxes, fontsize=14.5)
    panel(ax, "b")
    caption = (
        "Independent finite-element verification. (a) Integrated errors of the bilinear finite-element "
        "interpolant for the cosine manufactured solution with cell-center source sampling. "
        "Observed orders refer to the final mesh refinement. (b) Maximum relative differences across "
        "all seven coefficient regimes between the current study assembler and independent scikit-fem "
        "quadrature assembly, for the matrix, load and cooling-weighted fluctuation solution. "
        "An exact constant-solution test under spatially varying cooling provides an additional "
        "check. Every comparison uses double precision. These checks concern "
        "numerical implementation and do not constitute validation against physical measurements."
    )
    return save(fig, output, "Fig8", {
        "source": str(path), "source_sha256": hash_file(path),
        "extension_source": str(extension_path), "extension_source_sha256": hash_file(extension_path),
        "source_hashes": {str(path): hash_file(path), str(extension_path): hash_file(extension_path)},
        "manufactured_solution": records(mms), "native_comparisons": records(native),
        "comparison_maxima": records(aggregation), "variable_cooling": records(constant),
        "comparison_quantity": "cooling-weighted fluctuation; maxima over seven regimes at each N",
        "original_full_temperature_comparisons_not_plotted": report.get("native_comparison"),
        "all_checks_passed": bool(report.get("all_checks_passed") and extension_report.get("all_checks_passed")),
        "independent_verification_passed": report.get("all_checks_passed"),
        "extension_verification_passed": extension_report.get("all_checks_passed"),
        "zero_display_floor": floor if zero_count else None,
        "zero_display_count": zero_count,
        "integrated_quadrature_confirmation": {key: report.get(key) for key in
            ("manufactured_convergence_passed", "manufactured_quadrature")},
    }, caption)


def method_labels(selected: str, cycle: int):
    corrected = f"{selected}_contrast_cycle{cycle}x2"
    labels = {
        "raw": "Raw FNO", "normalized": "Normalized FNO", "centered": "Centered FNO",
        "factored": "Factored FNO", "factored_energy": "Energy FNO",
        f"{selected}_cycle{cycle}x2": "FNO + G2", corrected: "FNO + E2",
        f"Classical_cycle{cycle}x2": "Zero start + G2",
        f"Classical_contrast_cycle{cycle}x2": "Zero start + E2",
        f"Classical_cycle{cycle}": f"One G{cycle} cycle", "G24": "G24",
        "Legacy_FE-CoNO": "Archived FE-CoNO", "Legacy_UNet": "Archived U-Net",
        "Legacy_FNO": "Archived FNO", "Legacy_DeepONet": "Archived DeepONet",
        f"Legacy_FE-CoNO_contrast_cycle{cycle}x2": "FE-CoNO + E2",
        "UNet_normalized": "Normalized U-Net", "DeepONet_normalized": "Normalized DeepONet",
        "UNet_factored_energy": "Energy U-Net", "DeepONet_factored_energy": "Energy DeepONet",
        f"UNet_factored_energy_contrast_cycle{cycle}x2": "U-Net + E2",
        f"DeepONet_factored_energy_contrast_cycle{cycle}x2": "DeepONet + E2",
    }
    return labels, corrected


def paired_ratio_interval(per_case: pd.DataFrame, dataset: str, proposed: str,
                          competitor: str, metric: str, rng: np.random.Generator):
    selected = per_case[(per_case.dataset == dataset) & (per_case.method == proposed)]
    baseline = per_case[(per_case.dataset == dataset) & (per_case.method == competitor)]
    key = "parameter_seed" if "parameter_seed" in per_case else "index"
    if selected[key].duplicated().any() or baseline[key].duplicated().any():
        raise ValueError("Duplicate case identifiers in paired comparison")
    merged = selected[[key, metric]].merge(baseline[[key, metric]], on=key,
                                            suffixes=("_proposed", "_baseline"), validate="one_to_one")
    if len(merged) != len(selected) or len(merged) != len(baseline) or merged.empty:
        raise ValueError("Paired comparison requires identical, nonempty case sets")
    a = merged[metric + "_proposed"].to_numpy(float)
    b = merged[metric + "_baseline"].to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or b.mean() <= 0:
        raise ValueError("Percentage comparison has nonfinite values or zero baseline")
    ratios = np.empty(BOOTSTRAP_REPLICATES)
    for start in range(0, BOOTSTRAP_REPLICATES, 250):
        count = min(250, BOOTSTRAP_REPLICATES - start)
        ids = rng.integers(0, len(a), size=(count, len(a)))
        ratios[start:start + count] = 100.0 * (1.0 - a[ids].mean(axis=1) / b[ids].mean(axis=1))
    return dict(dataset=dataset, proposed=proposed, competitor=competitor, metric=metric,
                cases=len(a), proposed_mean=float(a.mean()), competitor_mean=float(b.mean()),
                reduction_pct=float(100.0 * (1.0 - a.mean() / b.mean())),
                ci_low=float(np.quantile(ratios, 0.025)), ci_high=float(np.quantile(ratios, 0.975)))


def number_label(value):
    if not np.isfinite(value):
        return "--"
    if value == 0:
        return "0"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 0.1:
        return f"{value:.2f}"
    return f"{value:.1g}"


def draw_error_heatmaps(fig, axes, methods, labels, values, norm, cmap):
    """A shared set of row labels leaves enough room for readable cell values."""
    image = None
    for column, (ax, metric, letter, xlabel) in enumerate(zip(
            axes, ("fluct", "flux"), ("a", "b"),
            (r"Mean-free $L^2$ error (%)", "Heat-flux error (%)"))):
        vals = values[metric]
        ax.set_facecolor("#F3F3F3")
        image = ax.pcolormesh(np.arange(len(REGIMES) + 1) - 0.5,
                              np.arange(len(methods) + 1) - 0.5,
                              np.ma.masked_where(~np.isfinite(vals) | (vals <= 0), vals),
                              cmap=cmap, norm=norm, shading="flat", rasterized=False)
        ax.set_xlim(-0.5, len(REGIMES) - 0.5)
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.set_xticks(np.arange(len(REGIMES)), [SHORT_LABELS[r] for r in REGIMES])
        ax.set_yticks(np.arange(len(methods)), [labels.get(m, m) for m in methods])
        ax.tick_params(axis="y", labelleft=column == 0, pad=8)
        ax.set_xlabel(xlabel, labelpad=11)
        ax.tick_params(axis="both", length=0, labelsize=15)
        ax.set_xticks(np.arange(len(REGIMES) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(methods) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(len(methods)):
            for j in range(len(REGIMES)):
                value = vals[i, j]
                color = "black"
                if np.isfinite(value) and value > 0:
                    rgba = cmap(norm(value))
                    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    color = "white" if luminance < 0.49 else "black"
                ax.text(j, i, number_label(value), ha="center", va="center", color=color, fontsize=15)
        panel(ax, letter)
    return image


def performance_figure(root: Path, output: Path, selected: str, cycle: int):
    folder = root / "evaluation_test"
    summary = read_csv(folder / "summary.csv", ("dataset", "method", "fluct", "flux"))
    per_case = read_csv(folder / "per_case.csv", ("dataset", "method", "fluct", "flux"))
    contrasts = read_csv(folder / "contrasts.csv", ("dataset", "proposed", "competitor", "metric", "reduction_pct"))
    labels, corrected = method_labels(selected, cycle)
    datasets = ["test_" + name for name in REGIMES]
    missing = set(datasets) - set(summary.dataset)
    if missing:
        raise ValueError(f"Seven-regime comparison is incomplete: {sorted(missing)}")
    requested = ["raw", "normalized", "centered", "factored", "factored_energy",
                 f"{selected}_cycle{cycle}x2", corrected,
                 f"Classical_cycle{cycle}x2", f"Classical_contrast_cycle{cycle}x2", "G24",
                 "Legacy_FE-CoNO", f"Legacy_FE-CoNO_contrast_cycle{cycle}x2",
                 "UNet_normalized", "DeepONet_normalized",
                 "UNet_factored_energy", "DeepONet_factored_energy",
                 f"UNet_factored_energy_contrast_cycle{cycle}x2",
                 f"DeepONet_factored_energy_contrast_cycle{cycle}x2"]
    methods = []
    for method in dict.fromkeys(requested):
        existing = summary[summary.method == method]
        if set(datasets).issubset(set(existing.dataset)):
            methods.append(method)
    main_requested = ["normalized", selected, "UNet_factored_energy", "DeepONet_factored_energy",
                      corrected, f"UNet_factored_energy_contrast_cycle{cycle}x2",
                      f"DeepONet_factored_energy_contrast_cycle{cycle}x2",
                      f"Classical_contrast_cycle{cycle}x2",
                      f"Legacy_FE-CoNO_contrast_cycle{cycle}x2", "G24"]
    main_methods = [method for method in dict.fromkeys(main_requested) if method in methods]
    if corrected not in methods or "normalized" not in methods:
        raise ValueError("Selected correction and normalized baseline are required in every regime")
    all_values, values = {}, {}
    for metric in ("fluct", "flux"):
        table = summary[summary.method.isin(methods)].pivot(index="method", columns="dataset", values=metric)
        all_values[metric] = table.reindex(index=methods, columns=datasets).to_numpy(float) * 100.0
        values[metric] = table.reindex(index=main_methods, columns=datasets).to_numpy(float) * 100.0
    positive = finite_positive(np.concatenate([v.ravel() for v in all_values.values()]))
    if not len(positive):
        raise ValueError("No positive measured error values")
    norm = LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))
    cmap = matplotlib.colormaps["cividis"].copy()
    cmap.set_bad("#F3F3F3")

    # 15-point text at a 12.8-inch source width becomes 7.4 points at 160 mm.
    # Only the left heatmap repeats method labels; both metrics retain all values.
    fig = plt.figure(figsize=(12.8, 12.0))
    axes = [fig.add_axes((0.195, 0.60, 0.35, 0.36)),
            fig.add_axes((0.605, 0.60, 0.35, 0.36)),
            fig.add_axes((0.195, 0.105, 0.35, 0.275)),
            fig.add_axes((0.605, 0.105, 0.35, 0.275))]
    image = draw_error_heatmaps(fig, axes[:2], main_methods, labels, values, norm, cmap)
    colorbar_axis = fig.add_axes((0.195, 0.465, 0.76, 0.018))
    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Relative error (%); logarithmic color scale", fontsize=15, labelpad=4)
    colorbar.ax.tick_params(labelsize=15)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = []
    comparisons = [
        (f"Classical_contrast_cycle{cycle}x2", "Zero start + E2", COLORS[0], "o"),
        (f"Legacy_FE-CoNO_contrast_cycle{cycle}x2", "FE-CoNO + E2", COLORS[1], "s"),
    ]
    comparisons = [item for item in comparisons if item[0] in methods]
    if not comparisons or comparisons[0][0] != f"Classical_contrast_cycle{cycle}x2":
        raise ValueError("The identical enriched zero-start control is required for paired comparisons")
    for column, (ax, metric, letter, xlabel) in enumerate(zip(
            axes[2:], ("fluct", "flux"), ("c", "d"),
            (r"Mean-free $L^2$ error reduction (%)", "Heat-flux error reduction (%)"))):
        current = []
        for index, regime in enumerate(REGIMES):
            for competitor_index, (competitor, competitor_label, color, marker) in enumerate(comparisons):
                comparison = paired_ratio_interval(per_case, "test_" + regime, corrected, competitor, metric, rng)
                known = contrasts[(contrasts.dataset == "test_" + regime) &
                                  (contrasts.proposed == corrected) &
                                  (contrasts.competitor == competitor) & (contrasts.metric == metric)]
                if len(known) > 1 or (len(known) == 1 and not np.isclose(
                    float(known.iloc[0].reduction_pct), comparison["reduction_pct"], rtol=1e-9, atol=1e-9)):
                    raise ValueError("Paired reduction differs from the saved contrast table")
                comparison["saved_contrast_row_available"] = bool(len(known))
                center, low, high = comparison["reduction_pct"], comparison["ci_low"], comparison["ci_high"]
                y = index + (competitor_index - (len(comparisons) - 1) / 2) * 0.28
                ax.plot([low, high], [y, y], color=color, lw=2.3)
                ax.plot([low, high], [y, y], "|", color=color, markersize=10)
                ax.plot(center, y, marker=marker, color=color, ms=7,
                        label=competitor_label if index == 0 else None)
                current.append(comparison)
        intervals.extend(current)
        ax.axvline(0, color="#60666D", linewidth=1.2, linestyle="--")
        ax.set_yticks(np.arange(len(REGIMES)), [REGIME_LABELS[r] for r in REGIMES])
        ax.tick_params(axis="y", labelleft=column == 0)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        panel(ax, letter)
    handles, legend_labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.575, 0.005),
               ncols=len(comparisons), fontsize=15, frameon=False)

    architecture_sentence = (
        "The U-Net and DeepONet rows report independently fitted architecture controls; their E2 rows "
        "use the same additional numerical correction budget. "
        if any(m.startswith(("UNet_", "DeepONet_")) for m in main_methods) else "")
    comparator_sentence = ("relative to the zero-start and archived FE-CoNO controls"
                           if len(comparisons) == 2 else "relative to the zero-start control")
    shorthand = ("Ord., Mat., Src., Spat. and Barr. indicate ordinary, material-shift, source-shift, "
                 "spatial-cooling and insulating-barrier regimes. Wk. and Str. denote weak and strong cooling. "
                 f"E2 denotes two conductivity-enriched G{cycle} cycles; the FNO, U-Net and DeepONet "
                 "E2 rows use the factored, energy-trained predictors. Energy denotes that representation "
                 "and training objective, and normalized FNO includes analytical balance restoration. ")
    caption = (
        "Performance across seven independent test regimes. (a,b) Case-mean relative mean-free temperature "
        "and heat-flux errors; entries give percentages and the shared color scale is logarithmic. "
        + shorthand + architecture_sentence + "The full representation comparison appears in Figure S1. "
        "(c,d) Paired percentage error reductions of the energy-trained FNO after two enriched correction cycles "
        + comparator_sentence + " with the identical enriched space, "
        f"{cycle}-node geometric coarse grid, smoothing budget, and cycle count. Horizontal intervals are 95% paired "
        f"case-bootstrap intervals from {BOOTSTRAP_REPLICATES:,} resamples. Negative reductions indicate larger error. "
        "Intervals condition on the fitted ensembles and do not represent retraining variation. "
        "The comparisons use the same physical configurations within each regime."
    )
    common_data = {
        "selected": selected, "cycle": cycle, "corrected_method": corrected,
        "method_labels": labels, "datasets": datasets,
        "optional_methods_missing": [method for method in requested if method not in methods],
        "log_color_limits": [norm.vmin, norm.vmax],
        "source_hashes": {name: hash_file(folder / name) for name in ("summary.csv", "per_case.csv", "contrasts.csv")},
        "print_design": {"target_width_mm": 160, "source_width_inches": 12.8,
                         "minimum_type_points": 15, "minimum_final_type_points": 15 * 160 / (25.4 * 12.8)},
    }
    main = save(fig, output, "Fig9", {
        **common_data, "methods": main_methods, "heatmap_error_percent": values,
        "matched_comparators": [item[0] for item in comparisons],
        "paired_ratio_intervals": intervals,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES,
                      "unit": "paired physical configuration within regime", "interval": "percentile",
                      "estimand": "100*(1 - mean(proposed error)/mean(baseline error))",
                      "conditional_on": "fitted ensembles", "denominator_resampled": True},
        "summary_rows": records(summary[summary.method.isin(main_methods) & summary.dataset.isin(datasets)]),
    }, caption)

    # Full data remain visible without shrinking the main figure's typography.
    full_map = plt.figure(figsize=(12.8, 2.55 + 0.43 * len(methods)))
    full_axes = [full_map.add_axes((0.195, 0.19, 0.35, 0.77)),
                 full_map.add_axes((0.605, 0.19, 0.35, 0.77))]
    full_image = draw_error_heatmaps(full_map, full_axes, methods, labels, all_values, norm, cmap)
    cax = full_map.add_axes((0.195, 0.055, 0.76, 0.018))
    bar = full_map.colorbar(full_image, cax=cax, orientation="horizontal")
    bar.set_label("Relative error (%); logarithmic color scale", fontsize=15, labelpad=4)
    bar.ax.tick_params(labelsize=15)
    full_comparison_caption = (
        "Full representation and architecture comparison on the same seven test regimes. "
        "Panels show case-mean relative mean-free temperature and heat-flux errors in percent. "
        "All five FNO representations and the available architecture controls remain visible. "
        "Raw and normalized predictions include analytical balance restoration. "
        + shorthand + f"G2 denotes two geometric G{cycle} cycles. The heatmaps use the same "
        "logarithmic color limits as Figure 9. Architecture controls added after primary analysis "
        "are identified as exploratory in the experimental protocol."
    )
    main["full_comparison"] = [save(full_map, output, "representation_comparison", {
        **common_data, "methods": methods, "heatmap_error_percent": all_values,
        "summary_rows": records(summary[summary.method.isin(methods) & summary.dataset.isin(datasets)]),
    }, full_comparison_caption)]
    return main


def truthy(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def neural_timing_points(path: Path | None, dataset: str, per_case: pd.DataFrame,
                         metric: str, timed_seeds: set[int]):
    if path is None or not path.exists():
        return [], {"available": False, "reason": "No neural timing file"}
    frame = read_csv(path, ("dataset", "method", "parameter_seed", "cpu_threads", "inference_included"))
    time_column = "end_to_end_seconds" if "end_to_end_seconds" in frame else "total_seconds"
    if time_column not in frame:
        raise ValueError("Neural timing records require end_to_end_seconds or total_seconds")
    points, skipped = [], []
    for method, group in frame[frame.dataset == dataset].groupby("method", sort=False):
        kind = str(group["kind"].iloc[0]) if "kind" in group else "neural"
        if "kind" in group and group["kind"].nunique() != 1:
            raise ValueError("Mixed timing categories for one method")
        if not (group.cpu_threads == 1).all() or (kind != "classical" and not group.inference_included.map(truthy).all()):
            skipped.append({"method": method, "reason": "Not a one-thread measurement including inference"})
            continue
        medians = group.groupby("parameter_seed")[time_column].median()
        if set(int(s) for s in medians.index) != timed_seeds:
            skipped.append({"method": method, "reason": "Timed case set differs from classical comparison"})
            continue
        measured_metric = {"fluct": "relative_mean_free_L2", "flux": "relative_flux_error"}.get(metric)
        if measured_metric and measured_metric in group:
            case_errors = group.groupby("parameter_seed")[measured_metric].median()
            mean_error = float(case_errors.mean())
            error_source = "actual timed predictions"
        else:
            errors = per_case[(per_case.dataset == dataset) & (per_case.method == method)]
            errors = errors[errors.parameter_seed.isin(timed_seeds)]
            if len(errors) != len(timed_seeds) or errors.parameter_seed.duplicated().any():
                skipped.append({"method": method, "reason": "No uniquely matched per-case errors"})
                continue
            mean_error = float(errors[metric].mean())
            error_source = "matched confirmation predictions"
        durations = medians.to_numpy(float)
        if not np.isfinite(durations).all() or np.any(durations <= 0):
            raise ValueError("Neural timing records contain invalid measured durations")
        points.append({"method": method, "time_ms": float(np.median(durations) * 1000),
                       "error": mean_error, "kind": kind, "error_source": error_source,
                       "cases": len(timed_seeds), "residual_rtol": None})
    return points, {"available": True, "path": str(path), "sha256": hash_file(path),
                    "skipped": skipped, "included": points}


def certificate_timing_figure(root: Path, output: Path, selected: str, cycle: int,
                              preferred_dataset: str, neural_timing: Path | None):
    per_case_path = root / "evaluation_test" / "per_case.csv"
    per_case = read_csv(per_case_path, ("dataset", "method", "spatial_energy", "certificate_hi", "effectivity"))
    _, corrected = method_labels(selected, cycle)
    selected_rows = per_case[(per_case.method == corrected) &
                             per_case.dataset.isin(["test_" + r for r in REGIMES])].copy()
    if set(selected_rows.dataset) != {"test_" + r for r in REGIMES}:
        raise ValueError("Selected-method certificate records are incomplete")
    cold_path = root / "benchmarks" / "cold_operator_raw.csv"
    amortization_path = root / "benchmarks" / "repeated_load_amortization.csv"
    cold = read_csv(cold_path, ("dataset", "seed", "N", "method", "residual_rtol",
                                "initial_guess", "end_to_end_seconds", "relative_mean_free_L2"))
    amortization = read_csv(amortization_path, ("dataset", "method", "residual_rtol", "distinct_loads", "seconds_per_load"))
    available = cold.groupby("dataset")["N"].max()
    dataset = preferred_dataset if preferred_dataset in available.index else str(available.idxmax())
    fig = plt.figure(figsize=(12.8, 12.8))
    axes = np.array([
        fig.add_axes((0.10, 0.585, 0.36, 0.315)),
        fig.add_axes((0.61, 0.585, 0.36, 0.315)),
        fig.add_axes((0.10, 0.15, 0.36, 0.29)),
        fig.add_axes((0.61, 0.15, 0.36, 0.29)),
    ], dtype=object).reshape(2, 2)
    ax = axes[0, 0]
    omitted, certificate_points, effectivity_data = [], [], []
    for regime in REGIMES:
        frame = selected_rows[selected_rows.dataset == "test_" + regime]
        x = frame.spatial_energy.to_numpy(float)
        y = frame.certificate_hi.to_numpy(float)
        finite = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        ax.scatter(x[finite], y[finite], s=15, color=PALETTE[regime],
                   alpha=0.45, edgecolors="none", rasterized=False, label=REGIME_LABELS[regime])
        omitted.append({"regime": regime, "cases": len(frame),
                        "infinite_relative_certificates": int(np.sum(np.isinf(y))),
                        "missing_relative_certificates": int(np.sum(np.isnan(y))),
                        "nonpositive_values": int(np.sum((x <= 0) | (y <= 0))),
                        "finite_positive_displayed": int(np.sum(finite))})
        certificate_points.extend(records(frame[["dataset", "parameter_seed", "spatial_energy", "certificate_hi", "effectivity"]]))
    positive = finite_positive(np.r_[selected_rows.spatial_energy, selected_rows.certificate_hi])
    if not len(positive):
        raise ValueError("No finite positive certificate/error pairs to display")
    low, high = max(positive.min() * 0.7, 1e-15), positive.max() * 1.4
    ax.plot([low, high], [low, high], "--", color="#444444", lw=1.2, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("True relative spatial-energy error")
    ax.set_ylabel("Relative energy upper bound")
    ax.grid(True, which="both")
    regime_handles, regime_labels = ax.get_legend_handles_labels()
    fig.legend(regime_handles, regime_labels, loc="upper center", bbox_to_anchor=(0.55, 0.99),
               ncols=4, fontsize=15, frameon=False, markerscale=1.4,
               handletextpad=0.4, columnspacing=1.2, labelspacing=0.4)
    infinite = sum(r["infinite_relative_certificates"] for r in omitted)
    missing = sum(r["missing_relative_certificates"] for r in omitted)
    fig.text(0.10, 0.495, f"Infinite relative bounds: {infinite}/{len(selected_rows)}"
            + (f"\nMissing: {missing}" if missing else ""),
            ha="left", va="center", fontsize=15)
    panel(ax, "a")

    ax = axes[0, 1]
    random = np.random.default_rng(54321)
    for index, regime in enumerate(REGIMES):
        frame = selected_rows[selected_rows.dataset == "test_" + regime]
        raw = frame.effectivity.to_numpy(float)
        values = finite_positive(raw)
        if len(values):
            jitter = random.uniform(-0.16, 0.16, size=len(values))
            ax.scatter(index + jitter, values, s=9, color=PALETTE[regime], alpha=0.22, edgecolors="none")
            quantiles = np.quantile(values, [0.0, 0.1, 0.5, 0.9, 1.0])
            ax.plot([index, index], [quantiles[0], quantiles[4]], color=PALETTE[regime], lw=1.0, alpha=0.65)
            ax.plot([index, index], [quantiles[1], quantiles[3]], color=PALETTE[regime], lw=4.5)
            ax.plot(index, quantiles[2], "o", color="white", mec=PALETTE[regime], mew=1.6, ms=6.5)
        else:
            quantiles = np.full(5, np.nan)
        effectivity_data.append(dict(regime=regime, finite_positive_count=len(values),
                                    total_count=len(raw), quantiles_0_10_50_90_100=quantiles,
                                    infinite_count=int(np.sum(np.isinf(raw))), missing_count=int(np.sum(np.isnan(raw)))))
    ax.axhline(1, color="#444444", linestyle="--", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(REGIMES)), [SHORT_LABELS[r] for r in REGIMES])
    ax.set_ylabel("Absolute-bound effectivity")
    ax.set_xlabel("Test regime")
    ax.grid(axis="y", which="both")
    panel(ax, "b")

    ax = axes[1, 0]
    current = cold[(cold.dataset == dataset) & (cold.initial_guess == "zero")].copy()
    points = []
    for (method, tolerance), group in current.groupby(["method", "residual_rtol"], dropna=False, sort=False):
        measured = group.dropna(subset=["end_to_end_seconds"])
        if measured.empty:
            continue
        cases = measured.groupby("seed").agg(end_to_end_seconds=("end_to_end_seconds", "median"),
                                             relative_mean_free_L2=("relative_mean_free_L2", "median"))
        points.append(dict(method=method, residual_rtol=None if pd.isna(tolerance) else float(tolerance),
                           time_ms=float(cases.end_to_end_seconds.median() * 1000),
                           error=float(cases.relative_mean_free_L2.mean()), kind="classical", cases=len(cases)))
    timed_seeds = set(int(s) for s in current.seed)
    neural, neural_provenance = neural_timing_points(neural_timing, dataset, per_case, "fluct", timed_seeds)
    points.extend(neural)
    if not points:
        raise ValueError("No measured error/time points")
    for method in dict.fromkeys(p["method"] for p in points):
        group = [p for p in points if p["method"] == method]
        group.sort(key=lambda p: p["time_ms"])
        is_neural = group[0]["kind"] == "neural"
        color = METHOD_COLOR.get(method, EXTRA_TIMING_COLORS.get(method, "#CC79A7"))
        marker = "*" if is_neural else METHOD_MARKER.get(method, "P")
        x = np.array([p["time_ms"] for p in group])
        y = np.array([p["error"] for p in group])
        if np.any(x <= 0) or np.any(y < 0) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid measured time/error point")
        # Exact zero errors are not changed into a positive accuracy value.
        display = y > 0
        ax.plot(x[display], y[display], marker=marker, color=color,
                markersize=9 if is_neural else 6, label=EXTRA_TIMING_LABELS.get(method, method))
    nondominated = []
    for point in points:
        dominated = any(other["time_ms"] <= point["time_ms"] and other["error"] <= point["error"]
                         and (other["time_ms"] < point["time_ms"] or other["error"] < point["error"])
                         for other in points)
        if not dominated:
            nondominated.append(point)
    nondominated.sort(key=lambda p: p["time_ms"])
    positive_front = [p for p in nondominated if p["error"] > 0]
    if len(positive_front) > 1:
        ax.plot([p["time_ms"] for p in positive_front], [p["error"] for p in positive_front],
                ":", color="#777777", linewidth=1.2, alpha=0.8, zorder=0)
    for threshold in (1e-2, 1e-3):
        ax.axhline(threshold, color="#A9AEB4", ls=":", lw=0.9, zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Cold-operator cost (ms), CPU: 1 thread")
    ax.set_ylabel(r"Mean relative mean-free $L^2$ error")
    ax.grid(True, which="both")
    N = int(current.N.max())
    ax.set_xlabel(f"Cold cost (ms); N = {N}, CPU: 1 thread")
    handles, legend_labels = ax.get_legend_handles_labels()
    timing_legend = dict(zip(legend_labels, handles))
    panel(ax, "c")

    ax = axes[1, 1]
    repeats = amortization[amortization.dataset == dataset].copy()
    kept = []
    for method in METHOD_COLOR:
        frame = repeats[repeats.method == method]
        if method in {"Jacobi-PCG", "SA-AMG-PCG"}:
            frame = frame[np.isclose(frame.residual_rtol, 1e-5)]
        if frame.empty:
            continue
        average = frame.groupby("distinct_loads").seconds_per_load.median().reset_index()
        kept.extend(records(frame))
        ax.plot(average.distinct_loads, 1000 * average.seconds_per_load,
                marker=METHOD_MARKER[method], color=METHOD_COLOR[method], label=method)
    neural_reuse_path = root / "benchmarks" / "neural_repeated_amortization.csv"
    neural_reuse_data = []
    if neural_reuse_path.exists():
        extra = read_csv(neural_reuse_path, ("dataset", "method", "distinct_loads", "seconds_per_load", "cpu_threads", "inference_included"))
        for method, frame in extra[extra.dataset == dataset].groupby("method", sort=False):
            kind = str(frame["kind"].iloc[0]) if "kind" in frame else "neural"
            if not (frame.cpu_threads == 1).all() or (kind != "classical" and not frame.inference_included.map(truthy).all()):
                continue
            averaged = frame.groupby("distinct_loads").seconds_per_load.median().reset_index()
            ax.plot(averaged.distinct_loads, 1000 * averaged.seconds_per_load,
                    marker="*" if kind == "neural" else "P",
                    markersize=8 if kind == "neural" else 6,
                    color=EXTRA_TIMING_COLORS.get(method, "#8A562D"),
                    label=EXTRA_TIMING_LABELS.get(method, method))
            neural_reuse_data.extend(records(frame))
    if not kept:
        raise ValueError("No distinct-load reuse measurements for the timing dataset")
    counts = sorted(set(int(r["distinct_loads"]) for r in kept))
    ax.set_xticks(counts)
    ax.set_xlabel("Distinct sources for one fixed operator")
    ax.set_ylabel("Amortized cost per source (ms)")
    ax.set_yscale("log")
    ax.grid(True, which="both")
    handles, legend_labels = ax.get_legend_handles_labels()
    for legend_label, handle in zip(legend_labels, handles):
        timing_legend.setdefault(legend_label, handle)
    fig.legend(list(timing_legend.values()), list(timing_legend), loc="lower center",
               bbox_to_anchor=(0.55, 0.005), ncols=4, fontsize=15, frameon=False,
               columnspacing=1.0, handlelength=1.7, labelspacing=0.4)
    panel(ax, "d")
    caption = (
        "Discrete energy certificates and computational comparisons. (a) Relative upper certificates "
        "against the true spatial-energy error after two enriched correction cycles; the dashed diagonal "
        "marks equality. Infinite relative certificates are counted explicitly because they do not "
        "resolve a finite relative guarantee. (b) Absolute-bound effectivity across regimes. Individual "
        "points show every finite positive value, thick segments span the 10th to 90th percentiles, "
        "open circles mark medians, and thin segments span the full finite range. The abbreviated regime "
        "labels follow Figure 9, and the same regime colors apply in (a) and (b). (c) Mean-free error "
        f"against measured cold-operator cost for {dataset.replace('test_', '').replace('_', ' ')} "
        f"cases at N={N}, using {len(timed_seeds)} matched parameter configurations; all displayed costs use one CPU thread. Cold costs include assembly, "
        "coefficient-dependent setup, solution, and balance projection. Neural points, when present, "
        "also include measured inference and use the same cases. The dotted envelope joins the "
        "nondominated measured points. CG solutions use fixed residual tolerances; reference errors "
        "do not determine stopping. (d) Costs for distinct sources with a fixed conductivity and "
        "cooling field, including amortized operator setup. The CG curves use relative "
        "residual tolerance 10^-5; learned and zero-start correction curves use the fixed two-cycle budget. "
        "Coarse Galerkin solutions retain approximation error; their "
        "timings do not imply the accuracy of a converged fine-grid solve."
    )
    adaptive_files = sorted((root / "adaptive_test").glob("*.csv")) if (root / "adaptive_test").exists() else []
    return save(fig, output, "Fig10", {
        "selected": selected, "corrected_method": corrected,
        "certificate_points": certificate_points, "certificate_display_counts": omitted,
        "effectivity_summary": effectivity_data,
        "timing_dataset": dataset, "timed_parameter_seeds": sorted(timed_seeds),
        "error_time_points": points, "nondominated_points": nondominated,
        "neural_timing": neural_provenance, "repeated_load_records": kept,
        "neural_repeated_load_records": neural_reuse_data,
        "neural_repeated_load_source": ({"path": str(neural_reuse_path), "sha256": hash_file(neural_reuse_path)}
                                         if neural_reuse_path.exists() else None),
        "source_hashes": {str(path): hash_file(path) for path in (per_case_path, cold_path, amortization_path)},
        "adaptive_inputs_available": {str(path): hash_file(path) for path in adaptive_files},
        "adaptive_inputs_used": False,
        "timing_aggregation": "median repetitions per case, median case time, mean case error",
        "effectivity_jitter": {"seed": 54321, "purpose": "visual separation only; every finite point retained"},
        "scope": "Discrete FEM diffusion-plus-reaction energy; no continuum, physical, or flux certificate asserted",
    }, caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selected", default="factored_energy")
    parser.add_argument("--cycle", type=int, default=12)
    parser.add_argument("--timing-dataset", default="test_id192")
    parser.add_argument("--neural-timing", type=Path)
    parser.add_argument("--figures", nargs="+", type=int, choices=(8, 9, 10), default=[8, 9, 10])
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "publication_figures"
    neural_timing = args.neural_timing or root / "benchmarks" / "neural_timing.csv"
    style()
    generated = []
    if 8 in args.figures:
        generated.append(verification_figure(root, output))
    if 9 in args.figures:
        comparison = performance_figure(root, output, args.selected, args.cycle)
        generated.append(comparison)
        generated.extend(comparison.get("full_comparison", []))
    if 10 in args.figures:
        generated.append(certificate_timing_figure(root, output, args.selected, args.cycle,
                                                  args.timing_dataset, neural_timing))
    output.mkdir(parents=True, exist_ok=True)
    captions = output / "captions_quantitative.json"
    captions.write_text(json.dumps(clean_json({"figures": generated,
                       "source_sha256": hash_file(Path(__file__))}), indent=2), encoding="utf-8")
    print(json.dumps({"created": [g["figure"] for g in generated], "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
