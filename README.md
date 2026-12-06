# AdaptCal

**Calibration and corruption robustness of linear probing, BitFit, LoRA and full fine-tuning on MedMNIST+ multiclass
benchmarks.**

When a small self-supervised vision transformer (DINOv2 ViT-S/14) is adapted to a medical image classification task,
which adaptation method yields the most trustworthy class probabilities once test images are degraded in clinically
realistic ways? And does temperature scaling fitted on clean data keep helping under corruption?

AdaptCal compares five adaptation variants that share one code path, optimiser, step budget and augmentation policy:

| Variant | What is trained | Temperature scaling |
|---|---|---|
| LoRA | low-rank adapters on the query and value projections of all 12 blocks, plus a linear head | yes |
| LoRA without temperature scaling | as above | no |
| Linear probe | linear head on a frozen backbone | yes |
| BitFit | biases, LayerNorm parameters and the head | yes |
| Full fine-tuning | every backbone parameter (layer-wise learning-rate decay) and the head | yes |

Each method is also compared with a tuned classical pipeline (gradient boosting and multinomial logistic regression on
pixels and hand-crafted image descriptors).

## Data

Seven MedMNIST+ multiclass tasks (PathMNIST, DermaMNIST, BloodMNIST, RetinaMNIST, OCTMNIST, TissueMNIST and
OrganAMNIST) are rendered at 64×64 from the official 224×224 releases. Held-out test images are evaluated clean and under
MedMNIST-C corruptions at severities 1–5 with a balanced corruption rotation. The data package in `adaptcal_data/`
rebuilds every artefact byte-for-byte from the official files and records a SHA-256 manifest. Corrupted images are used
for evaluation only, never for training, tuning or model selection.

## Repository layout

| Path | Contents |
|---|---|
| `adaptcal_data/` | Deterministic data package: download and checksum, subset selection, MedMNIST-C corruption, 64 px rendering, Parquet writer, manifest and rebuild verification |
| `source/` | Model and feature code: compact ViT-S/14, LoRA, adaptation variants, training loop, temperature scaling, per-image descriptors and the run entry points |
| `tests/` | Unit tests on synthetic data |
| `benchmarks/` | CPU throughput and memory micro-benchmarks |
| `scripts/` | Utilities (weight download with checksum, reference-implementation checks) |
| `docs/` | Protocol documents |

## Status

Under active development. No results are available yet. The analysis plan is fixed before any model is evaluated on
held-out test images.

## Licence

The code in this repository is released under the Apache License 2.0 (see `LICENSE`).

## Licences of the inputs

MedMNIST+ datasets are distributed under CC BY 4.0, except DermaMNIST (CC BY-NC 4.0, non-commercial; the
leakage-corrected DermaMNIST partitions are used). DINOv2 ViT-S/14 weights are Apache-2.0. Derived data artefacts
inherit the licence of their source dataset and are not covered by the code licence.
