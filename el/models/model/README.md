# EL Model 1 — 4-Class Baseline Trial

> **Status:** Early baseline archive. See **[EL Models Overview](../README.md)**, **[`el/models/model5`](../model5/README.md)** for our final selected model, and **[Full 5-Model Documentation](../docs/EL_MODELS_DOCUMENTATION.md)** for complete analysis.

Baseline 4-class transfer-learning setup trained on the 44-module ELPV split (`30` train modules / `1,815` cells, `7` validation modules / `408` cells) using `224×224` replicated grayscale inputs, `solar_standard` augmentations, `WeightedRandomSampler`, and weighted Cross-Entropy.

## Validation Results

| Model | Best Ep | Val Macro F1 | Val Acc | Mono F1 | Poly F1 | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`swin_t`** | `29` | **`0.6083`** | `76.47%` | `0.4610` | `0.6295` | `105.27 MB` |
| `densenet121` | `17` | `0.5545` | `66.18%` | `0.4507` | `0.6368` | `27.11 MB` |
| `convnext_tiny` | `25` | `0.5499` | `67.89%` | `0.4232` | `0.6089` | `106.20 MB` |
| `resnet18` | `16` | `0.5331` | `67.65%` | `0.3956` | `0.5889` | `42.72 MB` |

![Model 1 Validation Comparison](artifacts/plots/model_comparison.png)

## Takeaway
- `swin_t` reached `0.6083` 4-class Val Macro F1, but oversampling rare classes memorized training cells and validation temperature scaling degraded calibration (`ECE: 0.0692 -> 0.1151`).
