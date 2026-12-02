"""Paired physical-scaling tests of frozen thermal predictors on the CPU.

For positive scalars s and t, the linear FEM problem obeys
    (k, beta, q, u) -> (t*k, t*beta, s*q, (s/t)*u).
This script measures trained-model accuracy and equivariance under that
transformation. All predictors receive the same exact balance restoration.
No residual correction, retraining, or model selection occurs here.

The first 16 prescribed ordinary test cases are reused under each scaling.
They remain 16 physical configurations, not 176 independent observations.
All network operations use CPU FP32. Input-derived physical amplitude and
mean reconstruction, weighted balance, FEM checks, and metrics use FP64.

python scaling_validation.py --root <project> --threads 2 --seeds 11 23 47
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

import thermal_core as core

DEFAULT_VARIANTS = ("raw", "normalized", "centered", "factored", "factored_energy")
VARIANT_LABELS = {
    "raw": "Raw representation with balance restoration",
    "normalized": "Normalized representation with balance restoration",
    "centered": "Centered temperature representation",
    "factored": "Factored temperature representation",
    "factored_energy": "Factored representation with energy loss",
}
SCALE_FACTORS = (0.01, 0.1, 10.0, 100.0)
TRANSFORMS = [("Unscaled", "baseline", 1.0, 1.0)]
TRANSFORMS += [(f"Source multiplied by {s:g}", "source", s, 1.0) for s in SCALE_FACTORS]
TRANSFORMS += [(f"Conductivity and cooling multiplied by {t:g}", "coefficient", 1.0, t) for t in SCALE_FACTORS]
TRANSFORMS += [("Source multiplied by 0.1; coefficients multiplied by 10", "mixed", 0.1, 10.0),
               ("Source multiplied by 10; coefficients multiplied by 0.1", "mixed", 10.0, 0.1)]


def serializable(value: Any):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serializable(value), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(serializable(rows))
    temporary.replace(path)


def reaction_weights(beta):
    """Exact Q1 integration weights for cellwise-constant beta on a unit square."""
    beta = np.asarray(beta, dtype=np.float64)
    if beta.ndim != 3 or beta.shape[-1] != beta.shape[-2]:
        raise ValueError("Expected batched square cell arrays for beta")
    batch, cells, _ = beta.shape
    weights = np.zeros((batch, cells + 1, cells + 1), dtype=np.float64)
    local = beta / (4.0 * cells * cells)
    weights[:, :-1, :-1] += local
    weights[:, :-1, 1:] += local
    weights[:, 1:, 1:] += local
    weights[:, 1:, :-1] += local
    return weights


def restore_fluctuation_balance(values, beta):
    values = np.asarray(values, dtype=np.float64)
    weights = reaction_weights(beta)
    if values.shape != weights.shape:
        raise ValueError("Prediction and cooling grid dimensions differ")
    mean = np.sum(weights * values, axis=(-2, -1), keepdims=True) / np.sum(weights, axis=(-2, -1), keepdims=True)
    return values - mean


class InferenceInputs:
    """Resident-like input object built from scaled input arrays, without labels."""

    def __init__(self, k, q, beta, variant):
        import torch
        from learn_thermal import inputs
        k = np.asarray(k, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        beta = np.asarray(beta, dtype=np.float64)
        if k.shape != q.shape or k.shape != beta.shape or k.ndim != 3:
            raise ValueError("Scaled input array shapes differ")
        if not np.isfinite(k).all() or not np.isfinite(q).all() or not np.isfinite(beta).all():
            raise ValueError("Scaled input contains nonfinite values")
        if np.any(k <= 0) or np.any(beta <= 0) or np.any(q < 0):
            raise ValueError("This scaling test requires positive coefficients and nonnegative sources")
        Q = q.mean(axis=(-2, -1), keepdims=True)
        H = beta.mean(axis=(-2, -1), keepdims=True)
        if np.any(Q <= 0):
            raise ValueError("Positive total source is required for source normalization")
        k0 = np.exp(np.log(k).mean(axis=(-2, -1), keepdims=True))
        self.n = len(k)
        self.mu64 = Q / H
        self.amp64 = Q / k0
        self.k = torch.from_numpy(np.ascontiguousarray(k, dtype=np.float32))
        self.q = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
        self.beta = torch.from_numpy(np.ascontiguousarray(beta, dtype=np.float32))
        self.x, self.mu, self.amp = inputs(self.k, self.q, self.beta, variant)


def gradient_energy(field, k, power=1):
    n = k.shape[0] + 1
    z = np.asarray(field, dtype=np.float64).reshape(n, n)
    a, b, c, d = z[:-1, :-1], z[:-1, 1:], z[1:, 1:], z[1:, :-1]
    result = 0.0
    for s in ((1.0 - 1.0 / np.sqrt(3.0)) / 2.0, (1.0 + 1.0 / np.sqrt(3.0)) / 2.0):
        for t in ((1.0 - 1.0 / np.sqrt(3.0)) / 2.0, (1.0 + 1.0 / np.sqrt(3.0)) / 2.0):
            gx = (1.0 - t) * (b - a) + t * (c - d)
            gy = (1.0 - s) * (d - a) + s * (c - b)
            result += float(np.sum(0.25 * k ** power * (gx * gx + gy * gy)))
    return result


def mass_sq(z, M):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    return max(float(z @ (M @ z)), 0.0)


def relative_from_squares(numerator, denominator):
    if denominator <= 0:
        return None
    return float(np.sqrt(max(numerator, 0.0) / denominator))


def case_metrics(prediction, truth, mu, base_prediction, base_mu, factor, k, B, M,
                 truth_mu=None):
    p = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    pbase = np.asarray(base_prediction, dtype=np.float64).reshape(-1)
    error = p - truth
    weights = np.asarray(M.sum(axis=1)).ravel()
    area = float(weights.sum())

    def center(v):
        return v - float(weights @ v / area)

    truth_centered = center(truth)
    p_centered = center(p)
    scaled_base = factor * pbase
    equivariance_error = p - scaled_base
    total_equivariance_error = equivariance_error + (float(mu) - factor * float(base_mu))
    truth_mu = float(mu) if truth_mu is None else float(truth_mu)
    physical_reference = truth + truth_mu
    total_error = error + (float(mu) - truth_mu)
    scaled_base_temperature = factor * (pbase + float(base_mu))
    baseline_spatial_norm = mass_sq(center(scaled_base), M)
    mean_free_error = relative_from_squares(mass_sq(p_centered - truth_centered, M), mass_sq(truth_centered, M))
    diffusion_error = relative_from_squares(gradient_energy(error, k), gradient_energy(truth, k))
    flux_error = relative_from_squares(gradient_energy(error, k, 2), gradient_energy(truth, k, 2))
    spatial_error_sq = gradient_energy(error, k) + float(error @ (B @ error))
    spatial_truth_sq = gradient_energy(truth, k) + float(truth @ (B @ truth))
    return {
        "mean_free_L2_error": mean_free_error,
        "diffusion_error": diffusion_error,
        "flux_error": flux_error,
        "spatial_energy_error": relative_from_squares(spatial_error_sq, spatial_truth_sq),
        "temperature_mass_error": relative_from_squares(mass_sq(total_error, M), mass_sq(physical_reference, M)),
        "equivariance_mass_defect": relative_from_squares(mass_sq(total_equivariance_error, M),
                                                           mass_sq(scaled_base_temperature, M)),
        "equivariance_mean_free_defect": relative_from_squares(mass_sq(center(equivariance_error), M),
                                                                baseline_spatial_norm),
        "equivariance_diffusion_defect": relative_from_squares(gradient_energy(equivariance_error, k),
                                                                gradient_energy(scaled_base, k)),
        "equivariance_max_abs_defect": float(np.max(np.abs(total_equivariance_error))),
        "baseline_prediction_spatial_mass_norm": float(np.sqrt(baseline_spatial_norm)),
    }


def check_scaled_fem(data, transforms, count):
    """Fresh scaled reference solves verify the algebraic transformation."""
    rows = []
    for case in range(min(count, len(data["seed"]))):
        k0, q0, beta0 = data["k"][case], data["q"][case], data["beta"][case]
        K0, f0, _, _, M = core.assemble(k0, q0, beta0)
        for label, kind, s, t in transforms:
            factor = s / t
            k, q, beta = t * k0, s * q0, t * beta0
            w, mu, residual = core.solve_case(k, q, beta)
            K, f, _, _, _ = core.assemble(k, q, beta)
            dw = w.ravel() - factor * data["w"][case].ravel()
            dmu = float(mu - factor * data["mu"][case])
            transformed_u = factor * (data["w"][case].ravel() + data["mu"][case])
            matrix_diff = (K - t * K0).tocsr()
            matrix_norm = float(np.linalg.norm((t * K0).data))
            field_rel = relative_from_squares(mass_sq(dw + dmu, M), mass_sq(transformed_u, M))
            fluct_rel = relative_from_squares(mass_sq(dw, M), mass_sq(factor * data["w"][case], M))
            load_rel = float(np.linalg.norm(f - s * f0) / np.linalg.norm(s * f0))
            matrix_rel = float(np.linalg.norm(matrix_diff.data) / matrix_norm)
            mu_rel = float(abs(dmu) / max(abs(factor * data["mu"][case]), np.finfo(float).tiny))
            passed = (field_rel is not None and fluct_rel is not None
                      and field_rel < 5e-9 and fluct_rel < 5e-8
                      and matrix_rel < 1e-12 and load_rel < 1e-12 and mu_rel < 1e-11)
            rows.append(dict(case=case, parameter_seed=int(data["seed"][case]), transform=label,
                             transform_kind=kind, source_factor=s, coefficient_factor=t,
                             expected_temperature_factor=factor,
                             solution_scaling_mass_discrepancy=field_rel,
                             fluctuation_scaling_mass_discrepancy=fluct_rel,
                             mean_scaling_relative_discrepancy=mu_rel,
                             operator_scaling_relative_discrepancy=matrix_rel,
                             load_scaling_relative_discrepancy=load_rel,
                             fresh_solve_residual=residual, passed=bool(passed)))
    return rows


def summary(rows):
    groups = {}
    identity = {"variant", "variant_label", "aggregation", "model_seed", "case", "parameter_seed", "N",
                "transform", "transform_kind", "source_factor", "coefficient_factor", "expected_temperature_factor"}
    for row in rows:
        key = tuple(row[name] for name in ("variant", "aggregation", "model_seed", "transform"))
        groups.setdefault(key, []).append(row)
    output = []
    for _, group in groups.items():
        first = group[0]
        entry = {name: first[name] for name in identity if name not in {"case", "parameter_seed", "N"}}
        entry.update(cases=len(group), N=first["N"])
        for name in first:
            if name in identity:
                continue
            values = [r[name] for r in group if r[name] is not None and np.isfinite(r[name])]
            entry[name + "_finite_count"] = len(values)
            entry[name + "_mean"] = float(np.mean(values)) if values else None
            entry[name + "_median"] = float(np.median(values)) if values else None
            entry[name + "_p95"] = float(np.quantile(values, 0.95)) if values else None
            entry[name + "_max"] = float(np.max(values)) if values else None
        output.append(entry)
    return output


def load_checkpoint(root, variant, seed):
    import torch
    from learn_thermal import FNO2D
    path = root / "models" / f"{variant}_seed{seed}" / "model.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen checkpoint is missing: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config["variant"] != variant or int(config["seed"]) != seed:
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    model = FNO2D(int(config["width"]), int(config["modes"])).to("cpu")
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, config, path


def run(args):
    import torch
    from learn_thermal import predict_model
    root = args.root.resolve()
    output = args.output or root / "scaling_validation"
    output.mkdir(parents=True, exist_ok=True)
    source = root / "data" / "test_id.npz"
    if not source.is_file():
        raise FileNotFoundError(source)
    full = core.load_dataset(source)
    count = min(args.cases, len(full["seed"]))
    data = {key: value[:count] for key, value in full.items()}
    if data["k"].shape[-2:] != (47, 47):
        raise ValueError("This prescribed scaling test requires the N=48 ordinary test dataset")
    # Check all requested identities before running any experiment.
    checkpoint_paths = [root / "models" / f"{v}_seed{s}" / "model.pth"
                        for v in args.variants for s in args.seeds]
    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Frozen checkpoints are missing: " + "; ".join(missing))
    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": str(source), "dataset_sha256": core.hash_file(source),
        "source_sha256": core.hash_file(__file__), "core_sha256": core.hash_file(core.__file__),
        "inference_source_sha256": core.hash_file(Path(__file__).with_name("learn_thermal.py")),
        "model_sha256": {str(path.relative_to(root)): core.hash_file(path) for path in checkpoint_paths},
        "variants": args.variants, "model_seeds": args.seeds,
        "case_selection": "first prescribed ordinary test cases in stored order",
        "base_case_count": count, "parameter_seeds": data["seed"].tolist(),
        "transforms": [{"name": label, "kind": kind, "source_factor": s,
                        "coefficient_factor": t, "temperature_factor": s/t}
                       for label, kind, s, t in TRANSFORMS],
        "pairing": "Every transformation reuses the same base configurations; transformed rows are not independent test cases",
        "selection": "Scale factors are excluded from checkpoint, representation, and policy selection",
        "physical_identity": "K'=tK, f'=sf, u'=(s/t)u, mu'=(s/t)mu, w'=(s/t)w",
        "input_condition": "positive conductivity and cooling; nonnegative source with positive integral",
        "precision": "CPU FP32 network/input map and existing decoder; FP64 physical Q/H and Q/k0 reconstruction, final balance, references, and metrics",
        "balance": "Every model receives the same exact beta-weighted constant restoration, using only input fields",
        "numerical_postprocessing": "No Jacobi, Galerkin, or residual correction",
        "equivariance_definitions": {
            "mass": "M-norm of uhat(sq,tk,tbeta)-(s/t)uhat(q,k,beta), divided by M-norm of the scaled baseline prediction",
            "mean_free": "M-norm after subtracting the M-weighted mean, divided by the same norm of the scaled baseline prediction",
            "diffusion": "Diffusion norm of the fluctuation equivariance defect divided by diffusion norm of the scaled baseline prediction",
            "zero_denominator": "Undefined relative metrics are null, not assigned an artificial finite value",
        },
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "inference_batch": args.batch,
        "FEM_verification_case_count": min(args.verify_cases, count),
    }
    write_json(output / "protocol.json", manifest)
    verification = check_scaled_fem(data, TRANSFORMS, args.verify_cases)
    write_csv(output / "fem_scaling_verification.csv", verification)
    if not all(row["passed"] for row in verification):
        write_json(output / "verification_failure.json", {"passed": False, "records": verification})
        raise ArithmeticError("Scaled FEM solves did not satisfy the prescribed transformation tolerance")
    # The mass matrix stays fixed under material/source scaling. Keep each
    # original reaction matrix and scale it algebraically for error metrics.
    matrices = []
    for case in range(count):
        _, _, _, B, M = core.assemble(data["k"][case], data["q"][case], data["beta"][case])
        matrices.append((B, M))
    rows, inference_records = [], []
    for variant in args.variants:
        models = []
        for seed in args.seeds:
            model, config, _ = load_checkpoint(root, variant, seed)
            models.append((seed, model, float(config["scale"])))
        base = None
        base_mu = None
        saved_fields = {}
        for transform_index, (label, kind, s, t) in enumerate(TRANSFORMS):
            factor = s / t
            k, q, beta = data["k"] * t, data["q"] * s, data["beta"] * t
            resident = InferenceInputs(k, q, beta, variant)
            predictions = []
            for seed, model, scale in models:
                started = time.perf_counter()
                pred = predict_model(model, resident, variant, scale, batch=args.batch)
                pred = restore_fluctuation_balance(pred, beta)
                elapsed = time.perf_counter() - started
                if not np.isfinite(pred).all():
                    raise ArithmeticError(f"Nonfinite scaled prediction: {variant}, seed {seed}, {label}")
                predictions.append(pred)
                inference_records.append(dict(variant=variant, model_seed=seed,
                    transform=label, transform_kind=kind, cases=count, seconds=elapsed,
                    precision="CPU FP32 network; FP64 reconstruction and balance",
                    timing_scope="batched prediction and balance only; input-map construction excluded; not an end-to-end latency benchmark"))
            array = np.stack(predictions)
            all_predictions = list(array) + [array.mean(axis=0)]
            seed_labels = [str(seed) for seed in args.seeds] + ["ensemble"]
            if transform_index == 0:
                base = np.stack(all_predictions)
                base_mu = resident.mu64[:, 0, 0].copy()
            if args.save_fields:
                saved_fields[f"w_transform_{transform_index:02d}"] = array
            for member_index, (pred, model_seed) in enumerate(zip(all_predictions, seed_labels)):
                for case in range(count):
                    B, M = matrices[case]
                    truth = data["w"][case] * factor
                    physical_mu = float(resident.mu64[case, 0, 0])
                    metric = case_metrics(pred[case], truth, physical_mu,
                                           base[member_index, case], base_mu[case], factor,
                                           k[case], B * t, M, truth_mu=factor * data["mu"][case])
                    weights = reaction_weights(beta[case:case+1])[0]
                    balance_defect = float(abs(np.sum(weights * pred[case])) /
                                           max(abs(q[case].mean()), np.finfo(float).tiny))
                    rows.append(dict(variant=variant, variant_label=VARIANT_LABELS.get(variant, variant),
                                     aggregation="ensemble" if model_seed == "ensemble" else "individual model",
                                     model_seed=model_seed, case=case, parameter_seed=int(data["seed"][case]), N=48,
                                     transform=label, transform_kind=kind, source_factor=s,
                                     coefficient_factor=t, expected_temperature_factor=factor,
                                     relative_balance_defect=balance_defect, **metric))
            del resident, array, predictions
        if args.save_fields:
            np.savez_compressed(output / f"predictions_{variant}.npz", parameter_seeds=data["seed"],
                                model_seeds=np.asarray(args.seeds), **saved_fields)
        del models, base
        write_csv(output / "per_case.csv", rows)
        write_csv(output / "inference_record.csv", inference_records)
        summary_rows = summary(rows)
        write_csv(output / "summary.csv", summary_rows)
        write_json(output / "summary.json", {"groups": summary_rows,
                    "base_physical_configurations": count, "paired_scaling_conditions": len(TRANSFORMS),
                    "model_seeds": args.seeds, "FEM_checks_passed": True})
        print(json.dumps({"variant": variant, "completed": True, "records": len(rows)}), flush=True)
    manifest.update(completed=True, completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    output_records=len(rows), FEM_checks_passed=True,
                    fem_verification_records=len(verification), field_arrays_saved=bool(args.save_fields))
    write_json(output / "protocol.json", manifest)
    print(json.dumps({"completed": True, "output": str(output), "records": len(rows)}), flush=True)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    parser.add_argument("--variants", nargs="+", choices=DEFAULT_VARIANTS, default=list(DEFAULT_VARIANTS))
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--verify-cases", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--save-fields", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.cases, args.verify_cases, args.batch) < 1:
        parser.error("Threads, case counts, and batch size must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("Model seeds and variants must be unique")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args)


if __name__ == "__main__":
    main()
