# Fourier neural operator with Galerkin correction for heterogeneous heat conduction

This repository contains the finite-element solver, neural models and numerical records for steady conduction in an internally heated square. Global heat balance fixes the cooling-weighted mean temperature. The network predicts the remaining spatial variation. A Galerkin step corrects the field, and a residual bound tests its error against the discrete finite-element solution.

## Research files

| Path | Contents |
|---|---|
| `src/` | Case generation, Q1 assembly and independent verification, model training, evaluation, coarse correction, residual bounds, timing and plotting |
| `experiments/models/` | Weights, settings, training histories and selected epochs for 27 fitted networks |
| `legacy_evidence/` | The three earlier FE-CoNO thermal checkpoint files, inference architecture and comparison assembly |
| `experiments/evaluation_test/` | Per-case errors, paired comparisons, seven prescribed field examples and six native quadrilateral meshes with several fields in each |
| `experiments/evaluation_adaptive_v2/` | Per-case stopping decisions, verified errors, bounds and solver histories |
| `experiments/benchmarks/` | Single-thread timings for new operators and for repeated sources |
| `experiments/scaling_validation/` | Paired scaling experiments and finite-element verification |
| `experiments/publication_figures/` | Numerical records used for the verification, model comparisons and cost figures |
| `development_inputs/`, `development_exploration/` | Fixed development fields and the comparison of harmonic basis functions |
| `schematics/` | Independent TikZ sources for the method diagrams |

Each physical test regime has 256 configurations. The 112 finer-mesh evaluations use the same physical parameters as their matching cases on the original mesh. The training seeds are 11, 23 and 47. The per-case CSV records store relative errors as fractions. The fields `mass`, `fluct`, `flux`, `diffusion` and `spatial_energy` denote the full-temperature mass norm, mean-free mass norm, conductive-flux norm, diffusion seminorm and discrete fluctuation-energy norm. The threshold for the adaptive solver is 0.02 in relative fluctuation energy. Reported timings use the median of the three repetitions for each case and then the median across the 12 cases in its cohort.

## Read the results and reproduce the figures

Use Python 3.12 and the versions listed in `requirements.txt`. Install the PyTorch build for the chosen CPU or CUDA platform. Run the commands from the repository root.

```sh
python -m pip install -r requirements.txt
python src/summarize_errors.py --root experiments --output reproduced/tables
python src/render_field_maps.py --root . --output reproduced/field_figures
python src/render_quantitative_figures.py --data experiments/publication_figures --output reproduced/comparisons
python src/test_certificates.py
python src/test_adaptive_solver.py
```

The field renderer uses the stored nodal temperatures and cell data. The comparison renderer uses the numerical plot records. Each LaTeX schematic compiles independently with pdfLaTeX.

## Reproduce model evaluation and timings

Generate the larger training and test data sets from their deterministic parameter seeds. A new output directory keeps the recorded errors and timings available for comparison. Use CPU worker counts that fit the machine.

```sh
python -c "from pathlib import Path; import shutil; p=Path('replay'); p.mkdir(); shutil.copytree('src',p/'src'); shutil.copytree('experiments/models',p/'experiments/models')"
python replay/src/prepare_data.py --root replay/experiments --stage fit --workers 4
python replay/src/prepare_data.py --root replay/experiments --stage confirm --workers 4
python replay/src/independent_fem.py verify --native-source legacy_evidence/source/fem_cpu.py --output replay/experiments/independent_verification.json
python replay/src/verify_extension.py --root replay/experiments
python replay/src/evaluate_thermal_confirmation.py --root replay/experiments --evidence legacy_evidence --stage test --variants raw normalized centered factored factored_energy UNet_normalized DeepONet_normalized --seeds 11 23 47 --legacy FE-CoNO --selected factored_energy --workers 4
python replay/src/scaling_validation.py --root replay/experiments --threads 2 --seeds 11 23 47 --cases 16 --verify-cases 2 --batch 16
python replay/src/evaluate_adaptive.py --root replay/experiments --variant factored_energy --workers 4 --nc 12 --tau 0.02 --contrast-degree 1
python replay/src/benchmark_ensemble.py replay
python replay/src/make_native_figures.py --root replay/experiments --stage test --method factored_energy --png-width 3600 --native-pixels 1800 --q1-subdivisions 4
python replay/src/summarize_errors.py --root replay/experiments --output replay/tables
```

For new fits, generate the fitting data in a separate root and train each target and architecture combination. These commands use the three original seeds and fit all 27 networks. For CPU training, replace `cuda` with `cpu`.

```sh
python src/prepare_data.py --root refit/experiments --stage fit --workers 4
python src/learn_thermal.py --root refit/experiments --architecture FNO --variants raw normalized centered factored factored_energy --seeds 11 23 47 --device cuda
python src/learn_thermal.py --root refit/experiments --architecture UNet --variants normalized factored_energy --seeds 11 23 47 --device cuda
python src/learn_thermal.py --root refit/experiments --architecture DeepONet --variants normalized factored_energy --seeds 11 23 47 --device cuda
```

To evaluate the two energy-trained architecture controls alone, generate the confirmation cases using the same experiment root, then run the following command. In the full replay above, `benchmark_ensemble.py` performs this step before it combines the architecture results and runs the timings.

```sh
python src/prepare_data.py --root refit/experiments --stage confirm --workers 4
python src/evaluate_thermal.py --root refit/experiments --stage test --variants UNet_factored_energy DeepONet_factored_energy --seeds 11 23 47 --workers 4 --output refit/experiments/evaluation_architectures
```

Training used 110 epochs and batches of 24. The lowest validation loss determined the selected weights. The CUDA training path samples GPU temperature through `nvidia-smi`. The CPU path does not require that program. The matched architecture benchmark uses 16 workers for field evaluation and times the solvers sequentially on one thread. Recorded wall times describe the original hardware.

The development comparison can be repeated with `python src/explore_contrast_modes.py --root development_inputs`. It uses 32 development barrier cases and the first eight material cases. The test records use separate seeds.

The original FE-CoNO deposit and its license are identified in [ATTRIBUTION.md](ATTRIBUTION.md).
