# FE-CoNO comparison

Rupesh Kumar Tipu deposited *FE-Consistent Physics-Guided Neural Operators with Calibrated Uncertainty for Heterogeneous Processor Thermal Fields* under the Creative Commons Attribution 4.0 International license. The deposit contains the source and a file-level manifest. [Zenodo deposit](https://doi.org/10.5281/zenodo.24030302) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The three thermal FE-CoNO checkpoints in `legacy_evidence/models/chip/` reproduce the original weights. Their SHA-256 digests match the Zenodo manifest.

| Seed | SHA-256 |
|---|---|
| 11 | 04fb3f445e456d804e30acaf937b474cddf5e2afbaecc89ecee2caf8fb62f7c4 |
| 23 | 342ce1bcf3ecbe359527466f7eced5dc1c74d5c575a2b2fe15306f4ea0659ec0 |
| 47 | 91d85b3f9037f714339137892116a0850ee834f3a6e62c7965d782e5e4b7ed85 |

The module `legacy_evidence/source/fecono.py` extracts the original Fourier-layer and network definitions and supplies the model constructor required by the thermal evaluation. The accompanying `fem_cpu.py` is the earlier reference assembly. The attribution and license above apply to these earlier materials.
