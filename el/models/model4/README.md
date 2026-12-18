# EL Model 4 — DINOv3 Backbones & Mono/Poly Specialists

> **Status:** Strongest 4-class trial before switching to 3-class debiasing in **[`el/models/model5`](../model5/README.md)**. See **[EL Models Overview](../README.md)** and **[Full 5-Model Documentation](../docs/EL_MODELS_DOCUMENTATION.md)** for complete analysis.

Upgraded the backbone family to compact self-supervised **DINOv3** models (`dinov3_vit_small`, `dinov3_convnext_tiny`, `dinov3_vit_tiny`, `dinov3_vit_small_plus`) with `el_norm_3ch`, **Stage-Wise LLRD**, and a two-stage **Mono/Poly specialist architecture** routed by `mobilenet_v3_small` (`100.0%` val accuracy, `5.91 MB`, `5.4 ms` CPU).

## Validation & CV Results

| Track / Model | Val Macro F1 | Val Acc | Mono F1 | Poly F1 | Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exported Specialists (`mobilenet_v3` + `dinov3_vit_small` Mono + `dinov3_convnext_tiny` Poly)** | **`0.6031`** (`0.7488` 3-cls) | `75.49%` | `0.5839` | `0.5855` | `194.52 MB` |
| Unified `dinov3_vit_small` (single split) | `0.5862` | `77.45%` | `0.5695` | `0.5776` | `82.42 MB` |
| Mono Specialist `dinov3_vit_small` | `0.5839` | `82.46%` | `0.5839` | — | `82.41 MB` |
| Poly Specialist `dinov3_vit_small` | `0.6093` | `73.89%` | — | `0.6093` | `82.41 MB` |
| Unified `dinov3_vit_small` (5-Fold 37-Mod CV OOF) | **`0.5739`** OOF | `75.53%` | — | — | — |

![Model 4 Validation Comparison](artifacts/plots/model_comparison.png)

## Takeaway
- DINOv3 + LLRD jumped 5-fold 37-module CV by `+0.120` over Model 3 (`0.4542 -> 0.5739` OOF) with calibrated output (`ECE = 0.0469`), isolating the final ceiling to 4-class `1/3 vs 2/3` label noise and module brightness shortcuts—solved directly in [`el/models/model5`](../model5/README.md).
