"""Evaluate a frozen selective-refinement policy from zero and neural starts.

All acceptance and fallback decisions precede reference-based diagnostics.
Default inputs are every data/test_*.npz file and its saved factored_energy
ensemble in evaluation_test/predictions.  The same conductivity-only enriched
space is available to both initializations.  Per-case times measure refinement
of an already assembled system in a parallel run, not end-to-end inference or
uncontended single-case latency.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
import concurrent.futures
import csv
import importlib.util
import json
import multiprocessing
from pathlib import Path
import platform
import time

import numpy as np

from adaptive_solver import selective_refine
from thermal_core import assemble, errors, load_dataset, hash_file


def json_clean(value):
    if isinstance(value, dict):
        return {str(key): json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_clean(value.tolist())
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(json_clean(value), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def evaluate_pair(task):
    """Worker: stop both policies first; inspect reference fields afterward."""
    dataset, index, parameter_seed, k, q, beta, prediction, reference, stored_mean, policy = task
    tick = time.perf_counter()
    K, f, A, B, M = assemble(k, q, beta)
    b = np.asarray(B.sum(axis=1)).ravel()
    H = float(np.sum(b))
    Q = float(np.sum(f))
    mean = Q/H
    f0 = f-mean*b
    assembly_seconds = time.perf_counter()-tick
    n = k.shape[0]+1
    starts = {"zero": None, "NN": np.asarray(prediction, dtype=float).reshape(-1)}
    # Alternate ordering without observing labels, so the one-time cached
    # reference eigendecomposition is not always charged to the same start.
    order = ("zero", "NN") if index % 2 == 0 else ("NN", "zero")
    results = {}
    for name in order:
        results[name] = selective_refine(
            K, f0, k, beta, starts[name], **policy,
            initial_cost_seconds=None, operator_assembly_seconds=None)

    # Reference access begins here, after every acceptance/fallback decision.
    truth = np.asarray(reference, dtype=float).reshape(-1)
    if abs(mean-float(stored_mean)) > 1e-10*max(1.0, abs(mean)):
        raise ArithmeticError("Stored mean differs from the input-derived mean")
    true_norm_sq = max(float(truth@(K@truth)), 0.0)
    reference_norm = float(np.sqrt(true_norm_sq))
    rows = []
    histories = []
    first_fields = None
    if index == 0:
        first_fields = {"k": k, "q": q, "beta": beta,
                        "reference_fluctuation": truth.reshape(n, n),
                        "reference_temperature": truth.reshape(n, n)+mean,
                        "mu": np.array(mean), "parameter_seed": np.array(parameter_seed)}
    for name in ("zero", "NN"):
        result = results[name]
        field = np.asarray(result["w"]).reshape(-1)
        if reference_norm > 0:
            # Passing fluctuations and mu=0 avoids subtracting two large
            # temperatures in weak-cooling cases.  The returned energy metric
            # is consequently the desired relative spatial energy.
            measured = errors(field, truth, 0.0, K, f0, A, B, M, k)
            true_relative = measured["energy"]
            absolute_error = measured["energy_abs"]
            diagnostics = {"fluct": measured["fluct"], "diffusion": measured["diffusion"],
                           "flux": measured["flux"], "spatial_energy": true_relative,
                           "spatial_mass": measured["mass"],
                           "spatial_nodal": measured["nodal"],
                           "hotspot_absolute": measured["hotspot"],
                           "energy_error_absolute": absolute_error}
        else:
            difference = field-truth
            absolute_error = float(np.sqrt(max(difference@(K@difference), 0.0)))
            true_relative = None
            diagnostics = {"fluct": None, "diffusion": None, "flux": None,
                           "spatial_energy": None, "spatial_mass": None,
                           "spatial_nodal": None, "hotspot_absolute": float(np.max(np.abs(difference))),
                           "energy_error_absolute": absolute_error}
        upper = result["relative_bound"]
        certificate_finite = upper is not None and bool(np.isfinite(upper))
        norm_tolerance = 1e-9*max(reference_norm, np.finfo(float).tiny)
        violation = bool(absolute_error > result["absolute_bound"]+norm_tolerance)
        row = {"dataset": dataset, "index": int(index), "parameter_seed": int(parameter_seed),
               "n": n, "start": name, "stage": result["stage"],
               "certified": bool(result["certified"]), "certificate_hi": upper,
               "certificate_finite": certificate_finite,
               "certificate_absolute_hi": result["absolute_bound"],
               "bound_violation": violation,
               "bound_excess_absolute": absolute_error-result["absolute_bound"],
               "target_met": bool(true_relative <= policy["tau"]+1e-10) if true_relative is not None else bool(absolute_error == 0),
               "effectivity": result["absolute_bound"]/max(absolute_error, np.finfo(float).tiny),
               "weighted_mean_error": float(b@field/H),
               "balance_relative_original_load": float(abs(b@field)/max(abs(Q), np.finfo(float).tiny)),
               "relative_shifted_residual": float(np.linalg.norm(K@field-f0)/max(np.linalg.norm(f0), np.finfo(float).tiny)),
               "contrast_modes": result["contrast"]["retained_modes"],
               "contrast_constructed": result["contrast"]["constructed"],
               "amg_available": result["amg_available"], "amg_scipy_info": result["amg_scipy_info"],
               "amg_error": result["amg_error"],
               "assembly_seconds_shared_diagnostic": assembly_seconds,
               **diagnostics, **result["counts"]}
        for key, value in result["times"].items():
            # End-to-end values are deliberately absent from the performance
            # rows; neural inference was performed in a separate saved run.
            if key not in ("initial_cost_seconds", "operator_assembly_seconds",
                           "end_to_end_seconds", "predictor_plus_refinement_seconds"):
                row[key] = value
        rows.append(row)
        history = []
        for event in result["history"]:
            event = dict(event)
            upper_event = event.get("relative_upper")
            event["relative_upper_finite"] = upper_event is not None and bool(np.isfinite(upper_event))
            history.append(event)
        histories.append({"dataset": dataset, "index": int(index), "parameter_seed": int(parameter_seed),
                          "start": name, "execution_order": list(order),
                          "stage": result["stage"], "certified": result["certified"],
                          "policy": result["policy"], "contrast": result["contrast"],
                          "history": history, "times": result["times"], "counts": result["counts"]})
        if first_fields is not None:
            first_fields[f"{name}_fluctuation"] = field.reshape(n, n)
            first_fields[f"{name}_temperature"] = field.reshape(n, n)+mean
    return rows, histories, first_fields


def finite_summary(values):
    array = np.asarray([np.nan if value is None else value for value in values], dtype=float)
    finite = array[np.isfinite(array)]
    return {"finite_cases": int(finite.size), "nonfinite_cases": int(array.size-finite.size),
            "mean": float(np.mean(finite)) if finite.size else None,
            "median": float(np.median(finite)) if finite.size else None,
            "p95": float(np.quantile(finite, .95)) if finite.size else None,
            "max": float(np.max(finite)) if finite.size else None}


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["start"]), []).append(row)
    summaries = []
    metrics = ("fluct", "diffusion", "flux", "spatial_energy", "certificate_hi", "effectivity",
               "refinement_seconds", "certificate_seconds", "contrast_basis_seconds",
               "coarse_setup_seconds", "coarse_solve_seconds", "relaxation_seconds",
               "amg_setup_seconds", "amg_cg_seconds", "direct_setup_seconds", "direct_solve_seconds",
               "jacobi_sweeps", "coarse_solves", "cg_iterations", "certificate_evaluations", "contrast_modes")
    for (dataset, start), selected in sorted(grouped.items()):
        stages = Counter(row["stage"] for row in selected)
        summaries.append({
            "dataset": dataset, "start": start, "cases": len(selected), "n": selected[0]["n"],
            "stage_counts": dict(stages),
            "certified_cases": sum(row["certified"] for row in selected),
            "true_target_cases": sum(row["target_met"] for row in selected),
            "bound_violations": sum(row["bound_violation"] for row in selected),
            "accepted_before_full_solver": sum(row["stage"] in ("initial", "cycle1", "cycle2", "zero_solution") for row in selected),
            "amg_unavailable_cases": sum(row["amg_available"] is False for row in selected),
            "statistics": {metric: finite_summary([row[metric] for row in selected]) for metric in metrics},
        })
    paired = []
    datasets = sorted({row["dataset"] for row in rows})
    for dataset in datasets:
        zero = {row["index"]: row for row in rows if row["dataset"] == dataset and row["start"] == "zero"}
        neural = {row["index"]: row for row in rows if row["dataset"] == dataset and row["start"] == "NN"}
        if zero.keys() != neural.keys():
            raise ArithmeticError("Paired policy case indices differ")
        paired.append({"dataset": dataset, "cases": len(zero),
                       "NN_avoids_solver_zero_needs": sum(neural[i]["stage"] in ("initial", "cycle1", "cycle2") and zero[i]["stage"] in ("amg_cg", "direct") for i in zero),
                       "zero_avoids_solver_NN_needs": sum(zero[i]["stage"] in ("initial", "cycle1", "cycle2") and neural[i]["stage"] in ("amg_cg", "direct") for i in zero),
                       "NN_minus_zero_coarse_solves": finite_summary([neural[i]["coarse_solves"]-zero[i]["coarse_solves"] for i in zero]),
                       "NN_minus_zero_cg_iterations": finite_summary([neural[i]["cg_iterations"]-zero[i]["cg_iterations"] for i in zero]),
                       "NN_minus_zero_refinement_seconds": finite_summary([neural[i]["refinement_seconds"]-zero[i]["refinement_seconds"] for i in zero])})
    return {"groups": summaries, "paired_policy_decisions": paired,
            "timing_scope": "Refinement only, with already assembled K; parallel-run wall times, not end-to-end or isolated latency"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", default="factored_energy")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--nc", type=int, default=12)
    parser.add_argument("--tau", type=float, default=.02)
    parser.add_argument("--contrast-degree", type=int, choices=(0, 1), default=1)
    parser.add_argument("--geometric-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must lie between 1 and 16")
    root = args.root
    prediction_dir = args.prediction_dir or root/"evaluation_test"/"predictions"
    out = args.output or root/"evaluation_adaptive_v2"
    out.mkdir(parents=True, exist_ok=True)
    (out/"fields").mkdir(exist_ok=True)
    paths = ([root/"data"/(name+".npz") for name in args.datasets]
             if args.datasets else sorted((root/"data").glob("test_*.npz")))
    if not paths:
        raise FileNotFoundError("No requested datasets were found")
    policy = dict(nc=args.nc, tau=args.tau, J=3, damp=.55, max_cycles=2,
                  cg_rtol=1e-10, cg_maxiter=2000,
                  contrast_degree=None if args.geometric_only else args.contrast_degree,
                  contrast_threshold_ratio=.2, contrast_min_region_fraction=.02)
    sources = ("adaptive_solver.py", "contrast_modes.py", "certificates.py", "thermal_core.py", "evaluate_adaptive.py")
    protocol = {"policy": policy, "variant": args.variant,
                "datasets": [path.stem for path in paths], "workers": args.workers,
                "blas_threads": 1, "python": platform.python_version(),
                "pyamg_available_in_driver": importlib.util.find_spec("pyamg") is not None,
                "source_sha256": {name: hash_file(Path(__file__).with_name(name)) for name in sources},
                "decisions": "No reference fields enter selective_refine; diagnostics begin after both policies stop",
                "timing_scope": "Refinement only; excludes neural inference and assembly; parallel-run wall times",
                "inputs": {}}
    atomic_json(out/"protocol.json", protocol)
    all_rows = []
    started = time.perf_counter()
    history_path = out/"histories.jsonl"
    with open(history_path, "w", encoding="utf-8") as history_stream:
        # Explicit spawn avoids inheriting initialized numerical/runtime state.
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn")) as pool:
            for path in paths:
                data = load_dataset(path)
                prediction_path = prediction_dir/f"{path.stem}_{args.variant}.npz"
                with np.load(prediction_path, allow_pickle=False) as archive:
                    if not np.array_equal(archive["parameter_seeds"], data["seed"]):
                        raise ValueError(f"Prediction case seeds differ: {prediction_path}")
                    member_predictions = np.asarray(archive["w"], dtype=float)
                    if member_predictions.ndim == 4:
                        predictions = np.mean(member_predictions, axis=0)
                    elif member_predictions.ndim == 3:
                        predictions = member_predictions
                    else:
                        raise ValueError("Expected member/case/nodal prediction dimensions")
                    model_seeds = archive["model_seeds"].tolist() if "model_seeds" in archive else None
                if predictions.shape != data["w"].shape or not np.all(np.isfinite(predictions)):
                    raise ValueError(f"Prediction shape or finite-value mismatch: {prediction_path}")
                protocol["inputs"][path.stem] = {"cases": len(data["seed"]),
                                                "dataset_sha256": hash_file(path),
                                                "prediction_sha256": hash_file(prediction_path),
                                                "model_seeds": model_seeds}
                atomic_json(out/"protocol.json", protocol)
                tasks = ((path.stem, i, int(data["seed"][i]), data["k"][i], data["q"][i],
                          data["beta"][i], predictions[i], data["w"][i], float(data["mu"][i]), policy)
                         for i in range(len(data["seed"])))
                count = 0
                for rows, histories, first_fields in pool.map(evaluate_pair, tasks, chunksize=1):
                    all_rows.extend(rows)
                    for history in histories:
                        history_stream.write(json.dumps(json_clean(history), allow_nan=False)+"\n")
                    if first_fields is not None:
                        np.savez_compressed(out/"fields"/f"{path.stem}_first_case.npz", **first_fields)
                    count += 1
                history_stream.flush()
                write_csv(out/"per_case.csv", all_rows)
                atomic_json(out/"summary.json", summarize(all_rows))
                print(json.dumps({"dataset": path.stem, "completed_cases": count,
                                  "elapsed_seconds": time.perf_counter()-started}), flush=True)
    atomic_json(out/"complete.json", {"completed": True, "cases": len(all_rows)//2,
                                      "rows": len(all_rows), "seconds": time.perf_counter()-started,
                                      "bound_violations": sum(row["bound_violation"] for row in all_rows),
                                      "uncertified_outputs": sum(not row["certified"] for row in all_rows),
                                      "source_sha256": protocol["source_sha256"]})


if __name__ == "__main__":
    main()
