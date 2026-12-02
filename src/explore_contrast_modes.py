"""Bounded development-only exploration of harmonic contrast modes.

All 32 declared barrier development cases and the first 8 material cases are
used.  No confirmation inputs are generated or opened.  Degree-0 and degree-1
region traces are both retained, along with all unimproved cases.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from thermal_core import make_one, assemble, errors, hash_file, atomic_json
from contrast_modes import harmonic_region_modes, setup_augmented_galerkin, augmented_correction, augmented_cycle
from certificates import residual_energy_bounds, relative_energy_bounds


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def run(root):
    out = root/"explore_contrast_modes"
    out.mkdir(exist_ok=True)
    protocol = {"scope": "Exploratory development cases only; no confirmation cases",
                "regimes": {"barrier": 32, "material": 8}, "n": 48,
                "threshold_ratio": .2, "min_region_fraction": .02,
                "degrees": [0, 1], "nc": 12, "cycles": [1, 2], "J": 3,
                "damp": .55, "timing_repetitions": 3,
                "timing_scope": "Local one-thread refinement; excludes NN inference, FEM assembly, and reference solve",
                "source_sha256": hash_file(Path(__file__).with_name("contrast_modes.py")),
                "predictions": {regime: hash_file(root/f"dev_{regime}_factored_energy.npz")
                                for regime in ("barrier", "material")}}
    atomic_json(out/"protocol.json", protocol)
    rows = []
    for regime, count in (("barrier", 32), ("material", 8)):
        with np.load(root/f"dev_{regime}_factored_energy.npz") as archive:
            predictions = archive["w"].mean(axis=0)
            seeds = archive["parameter_seeds"]
        base = 600000001+(6 if regime == "barrier" else 1)*20000000
        assert np.array_equal(seeds, base+104729*np.arange(32))
        for index in range(count):
            record = make_one((int(seeds[index]), regime, 48))
            k, q, beta = record["k"], record["q"], record["beta"]
            reference, mean = record["w"], record["mu"]
            K, f, A, B, M = assemble(k, q, beta)
            b = np.asarray(B.sum(axis=1)).ravel()
            f0 = f-mean*b
            exact = reference.ravel()
            zero = np.zeros_like(exact)
            nn = predictions[index].ravel().copy()
            nn -= float(b@nn/b.sum())
            first_fields = {"k": k, "q": q, "beta": beta, "reference": reference,
                            "mu": np.array(mean), "NN": nn.reshape(48, 48)}
            for degree in (-1, 0, 1):
                name = "geometric" if degree == -1 else f"region_degree{degree}"
                if degree == -1:
                    modes = np.empty((48*48, 0))
                    info = {"construction_seconds": 0.0, "retained_regions": 0,
                            "harmonic_free_nodes": 0}
                else:
                    modes, info = harmonic_region_modes(k, A, polynomial_degree=degree)
                setup = setup_augmented_galerkin(K, 48, modes, nc=12)
                if index == 0 and regime == "barrier" and degree >= 0:
                    first_fields[f"modes_degree{degree}"] = modes
                tasks = [("Galerkin", 0, zero)]
                tasks += [(start_name, cycles, start) for start_name, start in (("zero", zero), ("NN", nn)) for cycles in (1, 2)]
                for start_name, cycles, initial in tasks:
                    timings = []
                    for _ in range(3):
                        tick = time.perf_counter()
                        answer = initial.copy()
                        if cycles == 0:
                            answer = augmented_correction(K, f0, answer, setup)
                        else:
                            for _ in range(cycles):
                                answer = augmented_cycle(K, f0, answer, b, setup)
                        answer -= float(b@answer/b.sum())
                        timings.append(time.perf_counter()-tick)
                    result = errors(answer+mean, reference, mean, K, f, A, B, M, k)
                    e = answer-exact
                    energy = float(e@(K@e));norm = float(exact@(K@exact))
                    result["spatial_energy"] = float(np.sqrt(max(energy, 0)/norm))
                    bound = residual_energy_bounds(K@answer-f0, k, beta)
                    _, relative_hi = relative_energy_bounds(bound["energy_lo_sq"], bound["energy_hi_sq"], float(2*f0@answer-answer@(K@answer)))
                    result.update(regime=regime, index=index, seed=int(seeds[index]),
                                  space=name, start=start_name, cycles=cycles,
                                  modes=setup["extra_modes"], regions=info["retained_regions"],
                                  harmonic_free_nodes=info["harmonic_free_nodes"],
                                  basis_seconds=info["construction_seconds"],
                                  coarse_setup_seconds=setup["setup_seconds"],
                                  correction_seconds=float(np.median(timings)),
                                  certificate_hi=relative_hi,
                                  certified_2pct=bool(relative_hi <= .02))
                    rows.append(result)
                    if index == 0 and regime == "barrier":
                        first_fields[f"{name}_{start_name}_cycles{cycles}"] = answer.reshape(48, 48)
            if index == 0 and regime == "barrier":
                np.savez_compressed(out/"first_barrier_fields.npz", **first_fields)
            if (index+1) % 8 == 0:
                print(json.dumps({"regime": regime, "completed": index+1}), flush=True)
        write_csv(out/"per_case.csv", rows)
    groups = {}
    for row in rows:
        key = (row["regime"], row["space"], row["start"], row["cycles"])
        groups.setdefault(key, []).append(row)
    summaries = []
    metrics = ("fluct", "diffusion", "flux", "spatial_energy", "basis_seconds", "coarse_setup_seconds", "correction_seconds", "modes", "regions", "harmonic_free_nodes", "certified_2pct")
    for (regime, space, start, cycles), selected in groups.items():
        row = dict(regime=regime, space=space, start=start, cycles=cycles, cases=len(selected))
        for metric in metrics:
            vals = np.array([value[metric] for value in selected], dtype=float)
            row[metric] = float(np.mean(vals))
            row[metric+"_median"] = float(np.median(vals))
        summaries.append(row)
    write_csv(out/"summary.csv", summaries)
    atomic_json(out/"complete.json", {"complete": True, "cases": 40, "rows": len(rows),
                                     "scope": protocol["scope"], "source_sha256": protocol["source_sha256"]})
    print(json.dumps([{key: row[key] for key in ("regime", "space", "start", "cycles", "fluct", "flux", "spatial_energy", "modes", "certified_2pct")} for row in summaries], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().root)
