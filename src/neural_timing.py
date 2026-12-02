"""One-thread online timings for frozen three-seed thermal ensembles.

Cold-operator timings start from materialized k/q/beta arrays and include
feature construction, three CPU FP32 forward passes, FP64 physical decoding
and balance, FEM assembly, coefficient-dependent coarse/mode construction,
factorization, and the prescribed correction cycles. Model files are loaded
once before timing; their loading cost is recorded separately. NPZ disk I/O
and reference-error assessment are outside the online timer.

Every correction starts from the same actual learned prediction or the
matched zero-start classical control. Repeated-source results reuse only the
fixed operator and its coarse spaces. They rebuild the source-dependent input
features and run the three-model ensemble for every new source.

Run serially after other research jobs finish. No GPU is used.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import contextlib
import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

import thermal_core as core
from classical_benchmarks import (DEFAULT_DATASETS, assemble_load, environment_snapshot,
                                   sparse_bytes, stable_metrics, write_csv)
from contrast_modes import harmonic_region_modes, setup_augmented_galerkin, augmented_cycle

VARIANT = "factored_energy"
METHODS = (
    "factored_energy",
    "factored_energy_cycle12x2",
    "factored_energy_contrast_cycle12x2",
    "Classical_cycle12x2",
    "Classical_contrast_cycle12x2",
)


def load_ensemble(root, seeds):
    import torch
    from learn_thermal import FNO2D
    models, records = [], []
    started = time.perf_counter()
    for seed in seeds:
        path = root / "models" / f"{VARIANT}_seed{seed}" / "model.pth"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        if config["variant"] != VARIANT or int(config["seed"]) != seed:
            raise ValueError(f"Checkpoint identity mismatch: {path}")
        model = FNO2D(int(config["width"]), int(config["modes"])).to("cpu")
        model.load_state_dict(checkpoint["state"])
        model.eval()
        models.append((model, float(config["scale"])))
        records.append({"seed": seed, "path": str(path), "sha256": core.hash_file(path),
                        "parameters": sum(p.numel() for p in model.parameters())})
    return models, {"checkpoint_records": records,
                    "checkpoint_loading_seconds": time.perf_counter() - started}


def ensemble_prediction(k, q, beta, b, models):
    """Single-query ensemble with the same feature map and decoder as fitting."""
    import torch
    from learn_thermal import decode
    from scaling_validation import InferenceInputs

    tick = time.perf_counter()
    resident = InferenceInputs(k[None], q[None], beta[None], VARIANT)
    feature_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    decoded = []
    with torch.inference_mode():
        for model, scale in models:
            decoded.append(decode(model(resident.x), resident, VARIANT, scale))
    network_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    fields = [tensor.numpy().astype(np.float64)[0] * float(resident.amp64[0, 0, 0])
              for tensor in decoded]
    prediction = np.mean(np.stack(fields), axis=0).ravel()
    reconstruction_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    prediction -= float(b @ prediction / b.sum())
    balance_seconds = time.perf_counter() - tick
    return prediction, {
        "feature_seconds": feature_seconds,
        "network_seconds": network_seconds,
        "reconstruction_seconds": reconstruction_seconds,
        "initial_balance_seconds": balance_seconds,
        "prediction_only_seconds": feature_seconds + network_seconds + reconstruction_seconds + balance_seconds,
    }


def build_correction(K, A, k, method, args):
    """Construct the actual coefficient-dependent space, including all costs."""
    n = k.shape[0] + 1
    if "cycle" not in method:
        return None, {"mode_seconds": 0.0, "coarse_setup_seconds": 0.0,
                      "raw_modes": 0, "extra_modes": 0, "retained_regions": 0,
                      "coarse_retained_storage_bytes": 0}
    if "contrast" in method:
        tick = time.perf_counter()
        modes, info = harmonic_region_modes(k, A,
            threshold_ratio=args.threshold_ratio,
            min_region_fraction=args.min_region_fraction,
            max_regions=args.max_regions, polynomial_degree=args.polynomial_degree)
        mode_seconds = time.perf_counter() - tick
    else:
        modes = np.empty((n * n, 0), dtype=np.float64)
        info = {"raw_modes": 0, "retained_regions": 0}
        mode_seconds = 0.0
    tick = time.perf_counter()
    setup = setup_augmented_galerkin(K, n, modes, nc=12, rank_tolerance=args.rank_tolerance)
    coarse_seconds = time.perf_counter() - tick
    storage = (sparse_bytes(setup["P"]) + sparse_bytes(setup["factor"].L)
               + sparse_bytes(setup["factor"].U) + int(setup["Z"].nbytes))
    return setup, {"mode_seconds": mode_seconds, "coarse_setup_seconds": coarse_seconds,
                   "raw_modes": int(info["raw_modes"]), "extra_modes": int(setup["extra_modes"]),
                   "retained_regions": int(info["retained_regions"]),
                   "coarse_retained_storage_bytes": storage}


def online_query(k, q, beta, method, models, args):
    """Execute one complete cold-operator query and return the measured field."""
    started = time.perf_counter()
    tick = time.perf_counter()
    K, f, A, B, M = core.assemble(k, q, beta)
    b = np.asarray(B.sum(axis=1)).ravel()
    mu = float(f.sum() / b.sum())
    f0 = f - mu * b
    assembly_seconds = time.perf_counter() - tick
    if method.startswith("Classical"):
        w = np.zeros_like(f)
        prediction_times = {name: 0.0 for name in (
            "feature_seconds", "network_seconds", "reconstruction_seconds",
            "initial_balance_seconds", "prediction_only_seconds")}
    else:
        w, prediction_times = ensemble_prediction(k, q, beta, b, models)
    setup, setup_info = build_correction(K, A, k, method, args)
    tick = time.perf_counter()
    if setup is not None:
        for _ in range(2):
            w = augmented_cycle(K, f0, w, b, setup, J=3, damp=0.55)
    correction_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    w -= float(b @ w / b.sum())
    final_balance_seconds = time.perf_counter() - tick
    elapsed = time.perf_counter() - started
    result = {"assembly_seconds": assembly_seconds, **prediction_times, **setup_info,
              "correction_seconds": correction_seconds,
              "final_balance_seconds": final_balance_seconds,
              "end_to_end_seconds": elapsed,
              "cycles": 0 if setup is None else 2,
              "cpu_threads": 1, "inference_included": not method.startswith("Classical"),
              "inference_required": not method.startswith("Classical"),
              "kind": "classical" if method.startswith("Classical") else "neural",
              "operator_assembly_included": True,
              "coefficient_setup_included": True,
              "model_count": 0 if method.startswith("Classical") else len(models),
              "operator_sparse_bytes": sparse_bytes(K),
              "scenario": "cold_operator"}
    return w, mu, (K, f, B, M), result


def distinct_sources(k, beta, case, count):
    """Use the same fixed source seeds as classical_benchmarks.py."""
    n = k.shape[0] + 1
    sources = []
    for j in range(count):
        seed = 810000001 + 138191 * j + 100003 * case
        _, q, _ = core.fields(core.parameters(seed, "id"), n)
        sources.append((seed, q))
    return sources


def repeated_source_queries(dataset, data, case, method, models, args):
    k, beta = data["k"][case], data["beta"][case]
    tick = time.perf_counter()
    K, _, A, B, M = core.assemble(k, np.zeros_like(k), beta)
    b = np.asarray(B.sum(axis=1)).ravel()
    assembly_seconds = time.perf_counter() - tick
    setup, setup_info = build_correction(K, A, k, method, args)
    # Error references are prepared outside all online timings.
    factor = splu(K.tocsc())
    rows = []
    for index, (seed, q) in enumerate(distinct_sources(k, beta, case, args.repeated_loads)):
        f_ref = assemble_load(q)
        mu_ref = float(f_ref.sum() / b.sum())
        reference = factor.solve(f_ref - mu_ref * b)
        reference -= float(b @ reference / b.sum())
        started = time.perf_counter()
        tick = time.perf_counter()
        f = assemble_load(q)
        mu = float(f.sum() / b.sum())
        f0 = f - mu * b
        load_seconds = time.perf_counter() - tick
        if method.startswith("Classical"):
            w = np.zeros_like(f)
            prediction_times = {name: 0.0 for name in (
                "feature_seconds", "network_seconds", "reconstruction_seconds",
                "initial_balance_seconds", "prediction_only_seconds")}
        else:
            w, prediction_times = ensemble_prediction(k, q, beta, b, models)
        tick = time.perf_counter()
        if setup is not None:
            for _ in range(2):
                w = augmented_cycle(K, f0, w, b, setup, J=3, damp=0.55)
        correction_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        w -= float(b @ w / b.sum())
        final_balance_seconds = time.perf_counter() - tick
        online_seconds = time.perf_counter() - started
        rows.append({"dataset": dataset, "operator_case": case,
            "operator_parameter_seed": int(data["seed"][case]), "source_seed": seed,
            "load_index": index, "method": method, "cpu_threads": 1,
            "scenario": "fixed_operator_distinct_sources",
            "kind": "classical" if method.startswith("Classical") else "neural",
            "inference_included": not method.startswith("Classical"),
            "assembly_seconds": assembly_seconds, **setup_info, **prediction_times,
            "load_assembly_seconds": load_seconds, "correction_seconds": correction_seconds,
            "final_balance_seconds": final_balance_seconds,
            "marginal_load_seconds": online_seconds,
            **stable_metrics(w, reference, mu, K, f, B, M, k)})
    amortization = []
    setup_cost = assembly_seconds + setup_info["mode_seconds"] + setup_info["coarse_setup_seconds"]
    for count in sorted({1, min(2, len(rows)), min(4, len(rows)), len(rows)}):
        chosen = rows[:count]
        elapsed = setup_cost + sum(row["marginal_load_seconds"] for row in chosen)
        amortization.append({"dataset": dataset, "operator_case": case,
            "operator_parameter_seed": int(data["seed"][case]), "method": method,
            "distinct_loads": count, "cpu_threads": 1,
            "total_seconds": elapsed, "seconds_per_load": elapsed / count,
            "inference_included": not method.startswith("Classical"),
            "kind": "classical" if method.startswith("Classical") else "neural",
            "mean_relative_mean_free_L2": float(np.mean([r["relative_mean_free_L2"] for r in chosen])),
            "mean_relative_diffusion_error": float(np.mean([r["relative_diffusion_error"] for r in chosen])),
            "fraction_meets_both_1pct": float(np.mean([r["meets_both_1pct"] for r in chosen]))})
    return rows, amortization


def run(args):
    import torch
    root = args.root.resolve()
    output = args.output or root / "benchmarks"
    output.mkdir(parents=True, exist_ok=True)
    models, model_info = load_ensemble(root, args.seeds)
    protocol = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment_before": environment_snapshot(), **model_info,
        "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "device": "cpu", "network_precision": "FP32",
        "physical_reconstruction_and_solver_precision": "FP64",
        "seeds": args.seeds, "methods": list(METHODS),
        "requested_cases_per_dataset": args.cases, "timing_repeats": args.repeats,
        "timing_repetition_scope": "Three cold-query repetitions by default; each distinct-source sequence is measured once, matching the classical reuse study",
        "datasets": args.datasets,
        "case_selection": "First min(12, available) prescribed cases; no accuracy-based selection",
        "cold_operator_scope": "Materialized input arrays to assembled operator and final predicted field; all feature, network, balance, mode, setup, and correction work included",
        "uncorrected_scope": "factored_energy total also includes the requested FEM operator bundle; prediction_only_seconds separately exposes intrinsic learned prediction cost",
        "resident_assets": "Model weights and grid-only topology/prolongation cached; coefficient-dependent operators/spaces rebuilt for each cold query",
        "warmup": "One untimed ensemble prediction per mesh size primes CPU kernels; no fitting or label-based adaptation",
        "I_O": "Input-file loading and checkpoint loading excluded from per-query timing; checkpoint loading recorded separately",
        "error_assessment": "Reference error evaluation occurs after the timer stops",
        "repeated_source_scope": "Fixed k/beta operator and coarse space reused; full source feature construction and all three forward passes repeated for each distinct source",
        "classical_control": "Identical space, smoothing, damping, and two-cycle budget with a zero initial fluctuation",
        "policy": {"nc": 12, "J": 3, "damp": 0.55, "cycles": 2,
                   "polynomial_degree": args.polynomial_degree,
                   "threshold_ratio": args.threshold_ratio,
                   "min_region_fraction": args.min_region_fraction,
                   "max_regions": args.max_regions, "rank_tolerance": args.rank_tolerance},
        "source_hashes": {name: core.hash_file(Path(__file__).with_name(name)) for name in
                          ("neural_timing.py", "learn_thermal.py", "thermal_core.py",
                           "contrast_modes.py", "scaling_validation.py", "classical_benchmarks.py")},
        "inputs": {},
    }
    core.atomic_json(output / "neural_timing_protocol.json", protocol)
    rows, reuse_rows, amortization_rows = [], [], []
    primed = set()
    for dataset in args.datasets:
        path = root / "data" / (dataset + ".npz")
        data = core.load_dataset(path)
        count = min(args.cases, len(data["seed"]))
        n = data["k"].shape[-1] + 1
        protocol["inputs"][dataset] = {"sha256": core.hash_file(path),
                                       "parameter_seeds": data["seed"][:count].tolist(), "N": n}
        core.topology(n); core.interpolation(n, 12)
        if n not in primed:
            _, _, _, B, _ = core.assemble(data["k"][0], data["q"][0], data["beta"][0])
            b = np.asarray(B.sum(axis=1)).ravel()
            ensemble_prediction(data["k"][0], data["q"][0], data["beta"][0], b, models)
            primed.add(n)
        for case in range(count):
            for repeat in range(args.repeats):
                order = np.random.default_rng(6173 + 1009 * case + 17 * repeat).permutation(len(METHODS))
                for index in order:
                    method = METHODS[int(index)]
                    gc.collect()
                    w, mu, (K, f, B, M), timing = online_query(
                        data["k"][case], data["q"][case], data["beta"][case], method, models, args)
                    metrics = stable_metrics(w, data["w"][case], mu, K, f, B, M, data["k"][case])
                    rows.append({"dataset": dataset, "method": method, "case": case,
                                 "parameter_seed": int(data["seed"][case]), "N": n,
                                 "repeat": repeat, **timing, **metrics})
            write_csv(output / "neural_timing.csv", rows)
            print(json.dumps({"dataset": dataset, "completed_cases": case + 1,
                              "total_cases": count, "timing_rows": len(rows)}), flush=True)
        for case in range(min(args.repeat_operators, count)):
            for method in METHODS:
                values, amortized = repeated_source_queries(dataset, data, case, method, models, args)
                reuse_rows.extend(values); amortization_rows.extend(amortized)
            write_csv(output / "neural_repeated_load.csv", reuse_rows)
            write_csv(output / "neural_repeated_amortization.csv", amortization_rows)
        core.atomic_json(output / "neural_timing_protocol.json", protocol)
    protocol.update(completed=True, completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    timing_rows=len(rows), repeated_source_rows=len(reuse_rows),
                    environment_after=environment_snapshot())
    core.atomic_json(output / "neural_timing_protocol.json", protocol)
    print(json.dumps({"completed": True, "output": str(output), "rows": len(rows)}), flush=True)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--repeat-operators", type=int, default=1)
    parser.add_argument("--repeated-loads", type=int, default=8)
    parser.add_argument("--polynomial-degree", type=int, choices=(0, 1), default=1)
    parser.add_argument("--threshold-ratio", type=float, default=0.2)
    parser.add_argument("--min-region-fraction", type=float, default=0.02)
    parser.add_argument("--max-regions", type=int, default=8)
    parser.add_argument("--rank-tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.seeds != [11, 23, 47]:
        parser.error("The declared timing comparison requires the ordered three-seed ensemble 11, 23, 47")
    if not 1 <= args.cases <= 12 or min(args.repeats, args.repeated_loads) < 1 or args.repeat_operators < 0:
        parser.error("Use 1--12 cases, positive repetitions/loads, and nonnegative repeat-operators")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        from threadpoolctl import threadpool_limits
        context = threadpool_limits(limits=1)
    except ImportError:
        context = contextlib.nullcontext()
    with context:
        run(args)


if __name__ == "__main__":
    main()
