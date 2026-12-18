# SolarShield — Electroluminescence (EL) Defect Classifier (`model5` — Final Selected Pipeline)

> **[EL Models Overview](../README.md)** · **[Full 5-Model Team Documentation](../docs/EL_MODELS_DOCUMENTATION.md)** · **[Dataset Preparation Protocol](../../README.md)**

Single-cell **Electroluminescence (EL)** inspection pipeline for **SolarShield**, built on the leak-free **44-module ELPV split** (`30` training modules / `1,815` cells, `7` validation modules / `408` cells, and `7` held-out test modules / `401` cells reserved strictly for final test evaluation).

**`el/models/model5/` is our selected production model.** Across our five iterations ([`model`](../model/README.md) → `model5`), `model5` is the first pipeline that clears the **`>= 0.75` Macro F1 target** on unseen modules (**`0.7709`** single `dinov3_vit_small` / **`0.7804`** Top-2 DINOv3 ensemble), eliminates overfitting (`gap = -0.0687` on Val, `-0.0226` across 5-fold CV), stays well-calibrated, and fits under **`220 MB`**.

---

## Why We Chose `model5`

| Criterion | Target | `model5` Result |
| :--- | :--- | :--- |
| Held-out Val Macro F1 | `>= 0.75` | **`0.7709`** (`dinov3_vit_small`) / **`0.7595`** (`dinov3_convnext_tiny`) / **`0.7804`** (Top-2 ensemble) |
| Generalization Gap (`Train F1 - Val F1`) | Low / near `0` | **`-0.0687`** single split / **`-0.0226`** 5-fold CV (`dinov3_vit_small`) |
| 37-Module 5-Fold OOF Macro F1 | Cross-module stability | **`0.7091`** exported 4-model CV ensemble (`0.6961` `swin_t`, `0.6884` `dinov3_vit_small`) |
| Calibration (ECE) | Well calibrated | **`0.0192`** (`dinov3_vit_small` OOF) / **`0.0410–0.0464`** exported |
| Exported Size | `<= 220 MB` | **`188.0 MB`** (4-model FP16 CV ensemble) or **`82.4 MB`** / **`188.6 MB`** (single / top-2) |
| Safety & Explainability | Human-in-the-loop + OOD | Auto `review_flag`, `Grad-CAM++` / `HiResCAM` boxes, Gemini/offline note, color/blank rejection |

---

## Summary of Earlier Trials ([`model`](../model/README.md) → [`model4`](../model4/README.md))

| Version | Main Idea | Best Held-Out Model | Val Macro F1 | Val Acc | Export ECE | Key Lesson Learned |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **[`el/models/model`](../model/README.md) (V1)** | 4-class baseline, `224×224` gray, `WeightedRandomSampler` | `swin_t` | `0.6083` | `76.47%` | `0.1151` | Heavy oversampling memorized rare cells and hurt calibration. |
| **[`el/models/model2`](../model2/README.md) (V2)** | 4-class `el_3ch` (`[Gray, CLAHE, Sobel]`), `OrdinalHybridLoss`, EMA | `swin_t` | `0.6198` | `76.47%` | `0.0498` | Improved CNNs (`+0.04` to `+0.06` F1) and ECE, still limited by module exposure shortcuts. |
| **[`el/models/model3`](../model3/README.md) (V3)** | 4-class heavy domain randomization, partial freeze, `OrdinalFocalLoss` | `vgg19_bn` | `0.5235` | `76.23%` | `0.0690` | Aggressive blur/jitter/erasing washed out thin micro-cracks (`0.4542` 5-fold CV). |
| **[`el/models/model4`](../model4/README.md) (V4)** | 4-class DINOv3, `el_norm_3ch`, LLRD, 100% Mono/Poly router + specialists | `mobilenet_v3` + DINOv3 | `0.6031` (`0.7488` 3-cls) | `75.49%` | `0.0469` | Proved DINOv3 + LLRD learns strong crack features (`0.5739` CV), isolating the data bottlenecks. |
| **`el/models/model5` (V5)** | **3-class mapping + natural shuffle + `1/n^0.50` + FDA + 8 px trim + `el_debiased_3ch`** | **`dinov3_vit_small` / Top-2 / 4-Mod CV** | **`0.7709` / `0.7804`** | **`81.62%` / `82.11%`** | **`0.0192–0.0464`** | **Selected.** Cured overfitting and passed the `0.75` target on unseen modules. |

---

## Methods Inside `model5`

![Data Debiasing Preview](artifacts/plots/preview_data_debiasing.png)

1. **3-Class Operational Framing (`el_models.py`):** Maps raw ELPV labels (`0 -> 0 No Defect`, `1 & 2 -> 1 Suspected Defect [1/3-2/3]`, `3 -> 2 Confirmed Defect`) dynamically in code without altering split CSVs, reducing imbalance from `14.2:1` to `3.76:1` (`train = [1043, 283, 489]`, `val = [232, 72, 104]`).
2. **Natural Shuffle + Mild Weights (`el_models.py`, `train_el.py`):** Uses standard shuffled batches (`shuffle=True`, no oversampling) with inverse-sqrt loss weights `1 / count^0.50` (`[0.685, 1.315, 1.000]`) inside `OrdinalHybridLoss3` (`reg_weight=0.6`, `neighbor_mass=0.05`).
3. **Data Debiasing (`el_augmentations.py`):** Combines cross-module **Fourier Domain Adaptation (`apply_fda_from_amp`, `fda_prob=0.45`, `beta=0.05`)**, **8 px outer border trim**, and **`el_debiased_3ch`** (`[Trimmed Gray, Per-Cell IQR Z-Norm, Bilateral-Denoised CLAHE]`) alongside crack-safe flips, 90° turns, reflect shifts, and mild exposure jitter.
4. **Six Compact Backbones + Stage-Wise LLRD + Fast Caching (`el_models.py`, `train_el.py`):** Fine-tunes `dinov3_vit_small` (`304px`), `dinov3_convnext_tiny` (`300px`), `swin_t` (`224px`), `densenet121` (`300px`), `resnet18` (`300px`), and `vgg19_bn` (`300px`) with LLRD, `LinearLR + CosineAnnealingLR`, auxiliary `mono/poly` head, Mixup, `ModelEMA`, RAM image/val caching, 4-thread batch prefetching, and fused CUDA `AdamW`.
5. **5-Fold 37-Module CV & OOF Calibration (`train_el.py`, `calibrate_and_select.py`):** `StratifiedGroupKFold` across 37 modules (`2,223` cells), nested group-CV decision-rule selection (`argmax` vs `class_multipliers` vs `ordinal_cutpoints`), OOF temperature scaling, and `<= 220 MB` frozen export.
6. **Inference, Explainability & OOD Guard (`el_inference.py`):** Rejects blank or color/thermal uploads (`InvalidELImageError`), extracts numbered `Grad-CAM++` / `HiResCAM` focus regions + side-by-side comparison panels, auto-flags `Suspected Defect` / low confidence / high entropy / ensemble disagreement (`review_flag`), and builds a structured Gemini 2.5 Flash or offline template note.

---

## Results

### Stage 1 — Single-Split Held-Out Validation (`30` Train Modules → `7` Val Modules)

| Model | Img Size | Val Macro F1 | Overfit Gap | Suspected F1 | Val Acc | Mono F1 | Poly F1 | Checkpoint Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dinov3_vit_small`** | `304` | **`0.7709`** | `-0.0687` | `0.5556` | `81.62%` | `0.7674` | `0.7460` | `82.42 MB` |
| **`dinov3_convnext_tiny`** | `300` | **`0.7595`** | `-0.0168` | `0.5806` | `79.90%` | `0.6930` | `0.7723` | `106.21 MB` |
| `swin_t` | `224` | `0.7397` | `-0.0404` | `0.4966` | `79.17%` | `0.7108` | `0.7414` | `105.27 MB` |
| `densenet121` | `300` | `0.7085` | `+0.0790` | `0.4706` | `75.98%` | `0.6627` | `0.7058` | `27.12 MB` |
| `resnet18` | `300` | `0.7066` | `+0.1019` | `0.4416` | `75.74%` | `0.6403` | `0.6971` | `42.72 MB` |
| `vgg19_bn` | `300` | `0.6966` | `+0.1051` | `0.4211` | `76.47%` | `0.5765` | `0.6920` | `76.52 MB` |
| **Top-2 Ensemble (`vit_small + convnext_tiny`)** | `304/300` | **`0.7804`** | — | `0.5793` | **`82.11%`** | — | — | `188.63 MB` |

![Model 5 Validation Comparison](artifacts/plots/model_comparison.png)

### Stage 2 & Stage 3 — 5-Fold 37-Module CV (`2,223` Cells) & Exported Config

| Entry | 37-Mod OOF F1 | Nested Best Rule (OOF F1) | OOF Suspected F1 | OOF Acc | Mean Gap | OOF ECE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`el_config.json` (`2×swin_t + 2×dinov3_vit_small`, `188.0 MB`)** | `0.6970` | `class_multipliers [1.0, 1.3, 1.0]` (**`0.7091`**) | `0.4873` | `75.35%` | — | `0.0464` |
| `swin_t` (5-fold OOF) | `0.6961` | `argmax` (`0.6961`) | `0.4645` | `75.08%` | `+0.1021` | `0.0392` |
| `dinov3_vit_small` (5-fold OOF) | `0.6884` | `argmax` (`0.6884`) | `0.4201` | `75.66%` | `-0.0226` | `0.0192` |
| `densenet121` (5-fold OOF) | `0.6420` | `argmax` (`0.6420`) | `0.4097` | `71.48%` | `+0.1256` | — |

| 5-Fold CV Comparison | OOF Reliability Diagram |
| :---: | :---: |
| ![CV Comparison](artifacts/plots/cv_comparison.png) | ![OOF Reliability Diagram](artifacts/plots/cv_oof_reliability_diagram.png) |

### Research Benchmark Context

- **Harder Module-Level Evaluation:** Prior ELPV benchmarks evaluated on random cell splits (`10` simple brightness/border stats identify a module with `69.8%` accuracy), whereas `model5` generalizes cleanly across unseen panels (`-0.0226` CV overfit gap).
- **Vs. Deitsch et al. (2019) & Khosa et al. (2023):** On Deitsch et al.'s `< 0.5 vs >= 0.5` binary task (`88.42%` acc), our earlier Model 2 ensemble reached **`90.44%` acc** on unseen modules; on 3-class operational framing (`0`, `Suspected`, `1`), `model5` achieves **`0.7709–0.7804` Val Macro F1** (`81.62–82.11%` acc) and **`0.7091` 37-module 5-fold CV**, sitting right next to Khosa et al.'s leaky 4-class split (`83.5%` acc, `~0.739` Macro F1). (Sumaydah et al., 2026's reported `98.35%` F1 is excluded due to internal metric contradictions.)
- **Full Citations & Breakdown:** See [Section 5 — Literature Comparison](../docs/EL_MODELS_DOCUMENTATION.md#5-literature-comparison--benchmark-context) and [References](../docs/EL_MODELS_DOCUMENTATION.md#7-references).

---

## Folder Layout

```text
el/models/model5/
├── README.md
├── .gitignore
├── requirements.txt
├── module_ids.csv
├── el_augmentations.py
├── el_models.py
├── train_el.py
├── calibrate_and_select.py
├── el_inference.py
├── train_el.ipynb
└── artifacts/
    ├── el_config.json
    ├── validation_comparison.csv
    ├── cv_comparison.csv
    ├── cv_summary_*.json
    ├── report_*.json
    ├── plots/
    └── el_model*.pth
```

Full cross-version documentation lives in [el/models/docs/EL_MODELS_DOCUMENTATION.md](../docs/EL_MODELS_DOCUMENTATION.md). The active exported production weights (`artifacts/el_model*.pth`, `188.0 MB` FP16) and CV OOF arrays (`artifacts/cv_*/oof_*.npy`) are tracked in Git for immediate inference, while intermediate `best_*.pth` training checkpoints are excluded by `.gitignore`.

---

## Quick Start

### 1. Train & Export

```powershell
python el/models/model5/train_el.py --models dinov3_vit_small swin_t dinov3_convnext_tiny densenet121 resnet18 vgg19_bn
python el/models/model5/train_el.py --cv-folds 5 --models dinov3_vit_small swin_t densenet121
python el/models/model5/calibrate_and_select.py --cv-summaries el/models/model5/artifacts/cv_summary_swin_t.json el/models/model5/artifacts/cv_summary_dinov3_vit_small.json
```

Omit `--cv-summaries` when running `calibrate_and_select.py` if you want to export the single-split `dinov3_vit_small` or Top-2 `dinov3_vit_small + dinov3_convnext_tiny` ensemble instead.

### 2. Inference API (`el_inference.py`)

```python
from el.models.model5.el_inference import InvalidELImageError, predict_el

try:
    result = predict_el(
        "path/to/single_el_cell.png",
        config_path="el/models/model5/artifacts/el_config.json",
        include_gradcam=True,
        include_ai_note=True,
    )
except InvalidELImageError as exc:
    print("Invalid EL upload:", exc)
```
