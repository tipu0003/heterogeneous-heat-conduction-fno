"""Single-thread classical FEM comparisons with fixed residual stopping rules.

Run only after competing research jobs finish. The first prescribed cases are
used, without accuracy-based selection. Test references assess the answers
after timing; they never select CG stopping points or enter solver inputs.

Cold-operator and repeated-load results are separate. In repeated-load tests,
conductivity and cooling stay fixed while independently generated source
fields change. Factorizations or preconditioners are reused explicitly.

Examples
--------
python classical_benchmarks.py --root D:/.../Research_2026_12_02 --cases 12
python classical_benchmarks.py --root D:/.../Research_2026_12_02 \
  --prediction-dir D:/.../predictions --warm-keys factored_energy

Prediction files: <prediction-dir>/<dataset>.npz. Each requested warm key is
an array (cases,N,N), representing a fluctuation by default. A matching seed
array is required; a prefix containing all timed cases is sufficient.
Optional timing_seconds_<key> values give measured predictor
time per case. Without these timings the warm-start end-to-end time is null;
the known linear-solver cost is still reported explicitly.

Reference APIs: scipy.sparse.linalg.cg and pyamg.smoothed_aggregation_solver.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import contextlib
import csv
import gc
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu

import thermal_core as core

DEFAULT_DATASETS = ("test_id", "test_material", "test_id96", "test_material96", "test_id192")
FIXED_RTOLS = (1e-3, 1e-5, 1e-8)


def sparse_bytes(matrix) -> int:
    if matrix is None:
        return 0
    return sum(int(getattr(matrix, name).nbytes) for name in ("data", "indices", "indptr")
               if hasattr(matrix, name))


def rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def environment_snapshot() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "threads_environment": {name: os.environ[name] for name in
                                 ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    for package in ("pyamg", "threadpoolctl", "psutil"):
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = None
    try:
        import psutil
        info.update(physical_cpus=psutil.cpu_count(logical=False),
                    system_cpu_percent=psutil.cpu_percent(interval=0.25),
                    available_memory_bytes=int(psutil.virtual_memory().available),
                    process_rss_bytes=rss_bytes())
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_info
        info["threadpools"] = threadpool_info()
    except ImportError:
        info["threadpools"] = "threadpoolctl unavailable; environment limits only"
    return info


def diffusion_quadrature(field: np.ndarray, k: np.ndarray, power: int = 1) -> float:
    """Stable integral of k**power times |gradient(Q1 field)| squared."""
    n = k.shape[0] + 1
    v = np.asarray(field, dtype=np.float64).reshape(n, n)
    a, b, c, d = v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]
    result = 0.0
    for s in ((1.0 - 1.0 / np.sqrt(3.0)) / 2.0,
              (1.0 + 1.0 / np.sqrt(3.0)) / 2.0):
        for t in ((1.0 - 1.0 / np.sqrt(3.0)) / 2.0,
                  (1.0 + 1.0 / np.sqrt(3.0)) / 2.0):
            gx = (1.0 - t) * (b - a) + t * (c - d)
            gy = (1.0 - s) * (d - a) + s * (c - b)
            result += float(np.sum(0.25 * k ** power * (gx * gx + gy * gy)))
    return result


def stable_metrics(w_pred, w_ref, mu, K, f, B, M, k) -> dict[str, float | bool]:
    """Measure spatial errors without adding and subtracting the large mean."""
    v = np.asarray(w_pred, dtype=np.float64).ravel()
    ref = np.asarray(w_ref, dtype=np.float64).ravel()
    e = v - ref
    mass = np.asarray(M.sum(axis=1)).ravel()
    area = float(mass.sum())
    vm = v - float(mass @ v / area)
    rm = ref - float(mass @ ref / area)
    em = vm - rm
    tiny = np.finfo(float).tiny
    fluct = float(np.sqrt(max(0.0, em @ (M @ em)) /
                          max(float(rm @ (M @ rm)), tiny)))
    diffusion = float(np.sqrt(diffusion_quadrature(e, k) /
                              max(diffusion_quadrature(ref, k), tiny)))
    flux = float(np.sqrt(diffusion_quadrature(e, k, 2) /
                         max(diffusion_quadrature(ref, k, 2), tiny)))
    energy_sq = diffusion_quadrature(e, k) + float(e @ (B @ e))
    u_ref = ref + float(mu)
    energy_ref = diffusion_quadrature(ref, k) + float(u_ref @ (B @ u_ref))
    b = np.asarray(B.sum(axis=1)).ravel()
    f0 = f - float(mu) * b
    residual = K @ v - f0
    report: dict[str, float | bool] = {
        "relative_mean_free_L2": fluct,
        "relative_diffusion_error": diffusion,
        "relative_flux_error": flux,
        "relative_energy_error": float(np.sqrt(max(energy_sq, 0.0) / max(energy_ref, tiny))),
        "energy_error_squared": float(energy_sq),
        "relative_shifted_residual": float(np.linalg.norm(residual) / max(np.linalg.norm(f0), tiny)),
        "relative_full_load_residual": float(np.linalg.norm(residual) / max(np.linalg.norm(f), tiny)),
        "relative_balance_defect": float(abs(b @ v) / max(abs(f.sum()), tiny)),
    }
    for target, label in ((1e-2, "1pct"), (1e-3, "0p1pct")):
        report[f"meets_L2_{label}"] = fluct <= target
        report[f"meets_diffusion_{label}"] = diffusion <= target
        report[f"meets_both_{label}"] = fluct <= target and diffusion <= target
    return report


def solver_setup(method: str, K, n: int) -> tuple[dict[str, Any], float]:
    """Construct a fresh coefficient-dependent factorization or preconditioner."""
    started = time.perf_counter()
    result: dict[str, Any] = {"method": method}
    if method == "Direct-LU":
        factor = splu(K.tocsc())
        result.update(factor=factor,
                      retained_sparse_bytes=sparse_bytes(factor.L) + sparse_bytes(factor.U))
    elif method.startswith("Galerkin-"):
        nc = int(method.split("-")[-1])
        P = core.interpolation(n, nc)
        R = (P.T @ K @ P).tocsc()
        factor = splu(R)
        result.update(P=P, factor=factor,
                      retained_sparse_bytes=sparse_bytes(P) + sparse_bytes(R)
                      + sparse_bytes(factor.L) + sparse_bytes(factor.U))
    elif method == "Jacobi-PCG":
        inverse = 1.0 / K.diagonal()
        if np.any(inverse <= 0) or not np.all(np.isfinite(inverse)):
            raise ArithmeticError("Jacobi preconditioner is not positive definite")
        M = LinearOperator(K.shape, matvec=lambda x: inverse * x, dtype=np.float64)
        result.update(M=M, inverse=inverse, retained_sparse_bytes=int(inverse.nbytes))
    elif method == "SA-AMG-PCG":
        import pyamg
        hierarchy = pyamg.smoothed_aggregation_solver(
            K, B=np.ones((K.shape[0], 1)), symmetry="symmetric",
            strength="symmetric", aggregate="standard",
            smooth=("jacobi", {"omega": 4.0 / 3.0}),
            presmoother=("gauss_seidel", {"sweep": "symmetric"}),
            postsmoother=("gauss_seidel", {"sweep": "symmetric"}),
            max_levels=10, max_coarse=16, coarse_solver="splu")
        seen: set[int] = set()
        count = 0
        for level in hierarchy.levels:
            for attr in ("A", "P", "R"):
                matrix = getattr(level, attr, None)
                if matrix is not None and id(matrix) not in seen:
                    seen.add(id(matrix))
                    count += sparse_bytes(matrix)
        result.update(hierarchy=hierarchy, M=hierarchy.aspreconditioner(cycle="V"),
                      retained_sparse_bytes=count,
                      operator_complexity=float(hierarchy.operator_complexity()),
                      hierarchy_levels=len(hierarchy.levels))
    else:
        raise ValueError(method)
    elapsed = time.perf_counter() - started
    return result, elapsed


def solve_fixed(policy, setup, K, f0, b, x0, maxiter):
    """Solve with a prescribed policy; callbacks count iterations only."""
    method, rtol, start_label = policy
    H = float(b.sum())
    prep_started = time.perf_counter()
    initial = None if x0 is None else np.asarray(x0, dtype=np.float64).ravel().copy()
    if initial is not None:
        initial -= float(b @ initial / H)
    prepare_seconds = time.perf_counter() - prep_started
    count = 0

    def callback(_):
        nonlocal count
        count += 1

    started = time.perf_counter()
    if method == "Direct-LU":
        solution = setup["factor"].solve(f0)
        info = 0
    elif method.startswith("Galerkin-"):
        P = setup["P"]
        solution = P @ setup["factor"].solve(P.T @ f0)
        info = 0
    else:
        solution, info = cg(K, f0, x0=initial, M=setup["M"], rtol=rtol,
                            atol=0.0, maxiter=maxiter, callback=callback)
    solve_seconds = time.perf_counter() - started
    # Restore the exact input-determined beta-weighted mean. This fixed
    # postprocessing uses no reference; its cost is included explicitly.
    started = time.perf_counter()
    before_balance = float(b @ solution / H)
    solution -= before_balance
    postprocess_seconds = time.perf_counter() - started
    return solution, {
        "solve_seconds": solve_seconds,
        "warm_start_preparation_seconds": prepare_seconds,
        "postprocess_seconds": postprocess_seconds,
        "iterations": count,
        "scipy_info": int(info),
        "converged": bool(info == 0),
        "pre_balance_fluctuation_weighted_mean": before_balance,
    }


def policies(warm_keys: list[str], with_amg: bool) -> list[tuple[str, float | None, str]]:
    result = [(m, None, "zero") for m in ("Direct-LU", "Galerkin-12", "Galerkin-24")]
    for method in (("Jacobi-PCG", "SA-AMG-PCG") if with_amg else ("Jacobi-PCG",)):
        for tolerance in FIXED_RTOLS:
            for label in ["zero"] + warm_keys:
                result.append((method, tolerance, label))
    return result


def load_warm(path: Path | None, keys: list[str], data, space: str, required_count: int):
    if not keys:
        return {}, {}, None
    if path is None or not path.exists():
        raise FileNotFoundError(f"Required warm-start prediction file: {path}")
    with np.load(path, allow_pickle=False) as z:
        if "seed" not in z:
            raise ValueError(f"Prediction case IDs are missing: {path}")
        prediction_count = len(z["seed"])
        if prediction_count < required_count or not np.array_equal(z["seed"], data["seed"][:prediction_count]):
            raise ValueError(f"Prediction case IDs differ from dataset: {path}")
        predictions, timings = {}, {}
        for key in keys:
            array = np.asarray(z[key], dtype=np.float64)
            expected_shape = (prediction_count,) + data["w"].shape[1:]
            if array.shape != expected_shape or not np.all(np.isfinite(array)):
                raise ValueError(f"Prediction dimensions/nonfinite values: {key}")
            predictions[key] = (array if space == "fluctuation" else
                                array - data["mu"][:prediction_count, None, None])
            timing_key = "timing_seconds_" + key
            timing = None
            if timing_key in z:
                t = np.asarray(z[timing_key], dtype=np.float64)
                if t.size == 1:
                    t = np.full(prediction_count, float(t.reshape(-1)[0]))
                if t.shape != (prediction_count,) or np.any(t < 0) or not np.all(np.isfinite(t)):
                    raise ValueError(f"Invalid predictor timings: {timing_key}")
                timing = t
            timings[key] = timing
    return predictions, timings, core.hash_file(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(rows):
    groups: dict[tuple, list] = {}
    for row in rows:
        key = (row["dataset"], row["method"], row["residual_rtol"], row["initial_guess"])
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in groups.items():
        dataset, method, tolerance, initial = key
        entry = dict(dataset=dataset, method=method, residual_rtol=tolerance,
                     initial_guess=initial, case_count=len({r["seed"] for r in group}),
                     timing_observations=len(group), converged_fraction=float(np.mean([r["converged"] for r in group])))
        for column in ("assembly_seconds", "setup_seconds", "solve_seconds", "postprocess_seconds",
                       "known_online_seconds_excluding_prediction", "end_to_end_seconds",
                       "iterations", "relative_mean_free_L2", "relative_diffusion_error",
                       "relative_flux_error", "relative_shifted_residual", "retained_sparse_bytes"):
            values = [r[column] for r in group if r.get(column) is not None]
            if column.endswith("seconds") or column == "known_online_seconds_excluding_prediction":
                case_times = {}
                for row in group:
                    if row.get(column) is not None:
                        case_times.setdefault(row["seed"], []).append(row[column])
                values = [float(np.median(times)) for times in case_times.values()]
            entry[column + "_median"] = float(np.median(values)) if values else None
            entry[column + "_mean"] = float(np.mean(values)) if values else None
        for target in ("1pct", "0p1pct"):
            entry["fraction_meets_both_" + target] = float(np.mean([r["meets_both_" + target] for r in group]))
        output.append(entry)
    return output


def assemble_load(q):
    n = q.shape[0] + 1
    connectivity = core.topology(n)[0]
    return np.bincount(connectivity.ravel(), weights=np.repeat(q.ravel() / (4 * (n - 1) ** 2), 4),
                       minlength=n * n)


def repeated_load_study(dataset, data, case, args, with_amg):
    """A single operator supports distinct sources; no warm neural arrays reused."""
    k, beta = data["k"][case], data["beta"][case]
    n = k.shape[0] + 1
    started = time.perf_counter()
    K, _, _, B, M = core.assemble(k, np.zeros_like(k), beta)
    assembly_seconds = time.perf_counter() - started
    b = np.asarray(B.sum(axis=1)).ravel()
    H = float(b.sum())
    # A separate high-accuracy reference factorization is outside all timings.
    ref_factor = splu(K.tocsc())
    sources = []
    for j in range(args.repeated_loads):
        parameter_seed = 810000001 + 138191 * j + 100003 * case
        params = core.parameters(parameter_seed, "id")
        _, q, _ = core.fields(params, n)
        started = time.perf_counter()
        f = assemble_load(q)
        mu = float(f.sum() / H)
        f0 = f - mu * b
        load_seconds = time.perf_counter() - started
        ref = ref_factor.solve(f0)
        ref -= float(b @ ref / H)
        sources.append((parameter_seed, f, f0, mu, ref, load_seconds))
    del ref_factor
    output, amortized = [], []
    for policy in policies([], with_amg):
        method, tolerance, label = policy
        setup, setup_seconds = solver_setup(method, K, n)
        method_rows = []
        for index, (seed, f, f0, mu, ref, load_seconds) in enumerate(sources):
            solution, timing = solve_fixed(policy, setup, K, f0, b, None, args.maxiter)
            row = dict(dataset=dataset, operator_case=case, operator_seed=int(data["seed"][case]),
                       load_index=index, source_seed=seed, method=method, residual_rtol=tolerance,
                       initial_guess=label, assembly_seconds=assembly_seconds,
                       setup_seconds=setup_seconds, load_assembly_seconds=load_seconds,
                       retained_sparse_bytes=setup["retained_sparse_bytes"], **timing,
                       **stable_metrics(solution, ref, mu, K, f, B, M, k))
            row["marginal_load_seconds"] = (load_seconds + row["warm_start_preparation_seconds"]
                                             + row["solve_seconds"] + row["postprocess_seconds"])
            method_rows.append(row)
            output.append(row)
        for count in sorted({1, min(2, len(method_rows)), min(4, len(method_rows)), len(method_rows)}):
            selected = method_rows[:count]
            total = assembly_seconds + setup_seconds + sum(r["marginal_load_seconds"] for r in selected)
            amortized.append(dict(dataset=dataset, operator_case=case,
                                  operator_seed=int(data["seed"][case]), method=method,
                                  residual_rtol=tolerance, distinct_loads=count,
                                  total_seconds=total, seconds_per_load=total / count,
                                  fraction_meets_both_1pct=float(np.mean([r["meets_both_1pct"] for r in selected])),
                                  fraction_meets_both_0p1pct=float(np.mean([r["meets_both_0p1pct"] for r in selected]))))
        del setup
    return output, amortized


def run(args):
    root = args.root.resolve()
    out = args.output or root / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    try:
        import pyamg
        with_amg = True
    except ImportError:
        if not args.allow_missing_amg:
            raise ImportError("PyAMG is required for the declared AMG baseline; install it or explicitly use --allow-missing-amg")
        with_amg = False
    warm_keys = args.warm_keys
    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment_before": environment_snapshot(),
        "source_sha256": core.hash_file(__file__), "core_sha256": core.hash_file(core.__file__),
        "case_selection": "first min(requested_count, available_count) cases, in stored order",
        "datasets": args.datasets, "requested_cases_per_dataset": args.cases,
        "timing_repeats": args.repeats, "fixed_residual_rtols": list(FIXED_RTOLS),
        "maxiter": args.maxiter, "pyamg_available": with_amg,
        "stopping": "CG uses only the shifted linear-system residual; true errors are computed after each timed solve",
        "target_errors": "1e-2 and 1e-3 mean-free L2 and diffusion errors are post hoc qualification, not stopping criteria",
        "mean_treatment": "input-determined mu=sum(f)/sum(B1); solve K w=f-mu B1; beta-weighted constant projection after solution",
        "assembly_scope": "thermal_core.assemble returns K,f,A,B,M; timing includes the shared diagnostic matrix bundle",
        "cold_operator": "fresh coefficient-dependent factorization/preconditioner for every timing observation; fixed mesh topology and interpolation cached",
        "repeated_load": "fixed k and beta with distinct prescribed ordinary-regime source fields; setup reused",
        "memory_scope": "retained sparse array bytes and RSS snapshots; neither is a measured peak allocation; AMG counts hierarchy A/P/R arrays and excludes hidden coarse-factor or smoother workspaces",
        "reference_cost": "precomputed labels and all error diagnostics excluded from solve timings",
        "input_io": "NPZ decompression and disk I/O excluded; not a disk-to-answer throughput measurement",
        "warm_keys": warm_keys, "prediction_space": args.prediction_space,
        "warm_time_rule": "end_to_end_seconds is null unless measured predictor time is supplied",
        "inputs": {},
    }
    core.atomic_json(out / "protocol.json", manifest)
    all_rows, repeat_rows, amortized_rows = [], [], []
    for dataset in args.datasets:
        path = root / "data" / (dataset + ".npz")
        if not path.exists():
            raise FileNotFoundError(f"Declared benchmark dataset is missing: {path}")
        data = core.load_dataset(path)
        count = min(args.cases, len(data["seed"]))
        predictions, prediction_timings, prediction_hash = load_warm(
            args.prediction_dir / (dataset + ".npz") if args.prediction_dir else None,
            warm_keys, data, args.prediction_space, count)
        manifest["inputs"][dataset] = {"dataset_sha256": core.hash_file(path),
                                       "prediction_sha256": prediction_hash,
                                       "case_seeds": data["seed"][:count].tolist()}
        core.atomic_json(out / "protocol.json", manifest)
        for case in range(count):
            n = data["k"].shape[-1] + 1
            # Geometry is common to all cases on a fixed mesh. Prime these
            # caches once, then time each fresh coefficient-dependent operator.
            core.topology(n)
            core.interpolation(n, 12)
            core.interpolation(n, 24)
            for repeat in range(args.repeats):
                gc.collect()
                start = time.perf_counter()
                K, f, _, B, M = core.assemble(data["k"][case], data["q"][case], data["beta"][case])
                b = np.asarray(B.sum(axis=1)).ravel()
                mu = float(f.sum() / b.sum())
                f0 = f - mu * b
                assembly_seconds = time.perf_counter() - start
                sequence = policies(warm_keys, with_amg)
                order = np.random.default_rng(7331 + 1009 * case + 17 * repeat).permutation(len(sequence))
                for policy_index in order:
                    policy = sequence[int(policy_index)]
                    method, tolerance, label = policy
                    memory_before = rss_bytes()
                    setup, setup_seconds = solver_setup(method, K, n)
                    memory_after_setup = rss_bytes()
                    initial = None if label == "zero" else predictions[label][case]
                    solution, timing = solve_fixed(policy, setup, K, f0, b, initial, args.maxiter)
                    memory_after_solve = rss_bytes()
                    predictor_seconds = (0.0 if label == "zero" else
                        None if prediction_timings[label] is None else float(prediction_timings[label][case]))
                    known = assembly_seconds + setup_seconds + timing["warm_start_preparation_seconds"] + timing["solve_seconds"] + timing["postprocess_seconds"]
                    row = dict(dataset=dataset, case=case, seed=int(data["seed"][case]), N=n,
                               repeat=repeat, method=method, residual_rtol=tolerance,
                               initial_guess=label, assembly_seconds=assembly_seconds,
                               setup_seconds=setup_seconds, prediction_seconds=predictor_seconds,
                               known_online_seconds_excluding_prediction=known,
                               end_to_end_seconds=None if predictor_seconds is None else known + predictor_seconds,
                               operator_sparse_bytes=sparse_bytes(K),
                               retained_sparse_bytes=setup["retained_sparse_bytes"],
                               rss_before=memory_before, rss_after_setup=memory_after_setup,
                               rss_after_solve=memory_after_solve,
                               hierarchy_levels=setup.get("hierarchy_levels"),
                               operator_complexity=setup.get("operator_complexity"),
                               **timing,
                               **stable_metrics(solution, data["w"][case], mu, K, f, B, M, data["k"][case]))
                    all_rows.append(row)
                    del setup, solution
            write_csv(out / "cold_operator_raw.csv", all_rows)
            print(json.dumps({"dataset": dataset, "case": case + 1, "cases": count,
                              "observations": len(all_rows)}), flush=True)
        for case in range(min(args.repeat_operators, count)):
            rows, amortization = repeated_load_study(dataset, data, case, args, with_amg)
            repeat_rows.extend(rows)
            amortized_rows.extend(amortization)
            write_csv(out / "repeated_load_raw.csv", repeat_rows)
            write_csv(out / "repeated_load_amortization.csv", amortized_rows)
        write_csv(out / "cold_operator_summary.csv", summarize(all_rows))
    manifest["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["environment_after"] = environment_snapshot()
    manifest["completed"] = True
    manifest["cold_observations"] = len(all_rows)
    manifest["repeated_load_observations"] = len(repeat_rows)
    core.atomic_json(out / "protocol.json", manifest)
    print(json.dumps({"completed": True, "output": str(out),
                      "cold_observations": len(all_rows),
                      "repeated_load_observations": len(repeat_rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=8000)
    parser.add_argument("--repeated-loads", type=int, default=8)
    parser.add_argument("--repeat-operators", type=int, default=1)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--warm-keys", nargs="*", default=[])
    parser.add_argument("--prediction-space", choices=("fluctuation", "temperature"), default="fluctuation")
    parser.add_argument("--allow-missing-amg", action="store_true")
    args = parser.parse_args()
    if min(args.cases, args.repeats, args.maxiter, args.repeated_loads) < 1 or args.repeat_operators < 0:
        parser.error("Counts and iteration limits must be positive; repeat-operators may be zero")
    if args.warm_keys and args.prediction_dir is None:
        parser.error("--warm-keys requires --prediction-dir")
    if "zero" in args.warm_keys or len(set(args.warm_keys)) != len(args.warm_keys):
        parser.error("Warm labels must be unique and must not be 'zero'")
    try:
        from threadpoolctl import threadpool_limits
        context = threadpool_limits(limits=1)
    except ImportError:
        context = contextlib.nullcontext()
    with context:
        run(args)


if __name__ == "__main__":
    main()
