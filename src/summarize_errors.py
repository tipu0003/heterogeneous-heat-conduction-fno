"""Regenerate the numerical summaries used in the heat-conduction study."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(root, out):
    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = ["mass", "fluct", "flux", "diffusion", "spatial_energy"]
    cases = pd.read_csv(root / "evaluation_test" / "per_case.csv",
                        usecols=["dataset", "method", "parameter_seed"] + metrics)
    case_key = ["dataset", "method", "parameter_seed"]
    if cases.duplicated(case_key).any():
        raise ValueError("Duplicate configuration within a method and dataset.")
    errors = cases.groupby(["dataset", "method"])[metrics].mean().mul(100)
    errors.rename(columns=lambda s: s + "_pct").to_csv(out / "relative_errors.csv")
    enriched = cases[cases.method.isin(["factored_energy_contrast_cycle12x2",
                     "Classical_contrast_cycle12x2"])].pivot(
                     index=["dataset", "parameter_seed"], columns="method", values="flux")
    wins = enriched["factored_energy_contrast_cycle12x2"] < enriched["Classical_contrast_cycle12x2"]
    wins.groupby(level="dataset").agg(["sum", "count", "mean"]).to_csv(out / "flux_wins.csv")

    mesh_records = []
    for ordinary, fine in [("test_id", "test_id96"), ("test_material", "test_material96"),
                           ("test_id", "test_id192")]:
        joined = cases[cases.dataset == fine].merge(cases[cases.dataset == ordinary],
                    on=["method", "parameter_seed"], suffixes=("_fine", "_48"),
                    how="left", validate="one_to_one")
        if joined["dataset_48"].isna().any():
            raise ValueError("A fine-grid case has no matching training-grid case.")
        for method, group in joined.groupby("method"):
            record = {"dataset": fine, "method": method, "paired_cases": len(group)}
            for name in metrics:
                for size in ("48", "fine"):
                    record[f"{name}_{size}_pct"] = 100 * group[f"{name}_{size}"].mean()
            mesh_records.append(record)
    pd.DataFrame(mesh_records).to_csv(out / "paired_mesh_errors.csv", index=False)

    adaptive = pd.read_csv(root / "evaluation_adaptive_v2" / "per_case.csv")
    stages = adaptive.groupby(["dataset", "start", "stage"]).size().unstack(fill_value=0)
    stages.to_csv(out / "adaptive_stops.csv")
    # The crossing counts pair zero and neural decisions on the same load and mesh.
    cross = adaptive.pivot(index=["dataset", "parameter_seed"], columns="start", values="stage")
    if cross.isna().any().any():
        raise ValueError("Adaptive policies did not solve identical sets of cases.")
    cross.value_counts().to_csv(out / "paired_adaptive_stops.csv")
    cross.groupby(level="dataset").value_counts().to_csv(out / "paired_adaptive_stops_by_regime.csv")

    cold = root / "benchmarks"
    outputs = []
    for name, label in [("neural_timing.csv", "field_initializations"),
                        ("cold_operator_raw.csv", "iterative_and_direct")]:
        measurements = pd.read_csv(cold / name)
        keys = ["dataset", "method"]
        if "residual_rtol" in measurements:
            keys.extend(["residual_rtol", "initial_guess"])
        # Three repetitions define one median time per case. Each case contributes
        # once to the final median time and mean relative error.
        group = measurements.groupby(keys + ["case"], dropna=False)
        per_case = group.agg(seconds=("end_to_end_seconds", "median"),
                             flux=("relative_flux_error", "mean"),
                             fluct=("relative_mean_free_L2", "mean")).reset_index()
        costs = per_case.groupby(keys, dropna=False).agg(
                    median_seconds=("seconds", "median"), mean_flux=("flux", "mean"),
                    mean_fluct=("fluct", "mean"), cases=("case", "size")).reset_index()
        costs["series"] = label
        costs["median_ms"] = 1000 * costs.pop("median_seconds")
        costs["mean_flux_pct"] = 100 * costs.pop("mean_flux")
        costs["mean_fluct_pct"] = 100 * costs.pop("mean_fluct")
        outputs.append(costs)
    pd.concat(outputs, ignore_index=True).to_csv(out / "runtime_and_accuracy.csv", index=False)

    plot = root / "publication_figures"
    intervals = json.loads((plot / "Fig9_plotdata.json").read_text())["paired_ratio_intervals"]
    pd.DataFrame(intervals).to_csv(out / "paired_bootstrap_intervals.csv", index=False)
    effects = json.loads((plot / "Fig10_plotdata.json").read_text())["effectivity_summary"]
    pd.DataFrame([{"regime": row["regime"], **dict(zip(["min", "p10", "median", "p90", "max"],
                   row["quantiles_0_10_50_90_100"])), "finite_n": row["finite_positive_count"]}
                  for row in effects]).to_csv(out / "absolute_effectivity.csv", index=False)
    scaling = pd.read_csv(root / "scaling_validation" / "summary.csv")
    defect_cols = ["equivariance_mass_defect_max", "equivariance_mean_free_defect_max",
                   "equivariance_diffusion_defect_max"]
    scaling.groupby(["variant", "model_seed"])[defect_cols].max().to_csv(out / "scaling_defects.csv")
    config = []
    for path in sorted((root / "models").glob("*/config.json")):
        row = json.loads(path.read_text())
        config.append({"fit": path.parent.name, "architecture": row.get("architecture", "FNO"),
                       "parameters": row["parameters"], "device": row.get("device", row.get("gpu")),
                       "seed": row["seed"]})
    pd.DataFrame(config).to_csv(out / "model_parameters.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root, args.output)
