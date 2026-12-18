# SolarShield — Electroluminescence (EL) Defect Inspection Models

Single-cell **Electroluminescence (EL)** defect classifier for **SolarShield**, built on the leak-free **44-module ELPV split** (`30` train modules / `1,815` cells, `7` validation modules / `408` cells, and `7` test modules / `401` cells reserved strictly for final test evaluation).

All model training, calibration, inference, and engineering docs live inside [`el/models/`](README.md), cleanly separated from the data-splitting scripts in [`el/`](../README.md). **[`el/models/model5/`](model5/README.md)** is our selected production pipeline: it is the first iteration to pass the **`>= 0.75` Macro F1 target** on held-out unseen modules (**`0.7709`** single `dinov3_vit_small` / **`0.7804`** Top-2 DINOv3 ensemble) with zero overfitting (`gap = -0.0687` on Val, `-0.0226` across 5-fold CV), well-calibrated probabilities, visual attention focus boxes, invalid-upload rejection, and `<= 220 MB` exported weights.

---

## Navigation

| Document / Folder | Description |
| :--- | :--- |
| **[Full 5-Model Team Documentation](docs/EL_MODELS_DOCUMENTATION.md)** | Complete engineering handout: dataset forensics, Models 1–5 breakdown, CV metrics, and backend integration guide |
| **[Model 5 — Final Selected Pipeline](model5/README.md)** | 3-class operational framing + FDA data debiasing + LLRD + 5-fold 37-module CV (**Selected**) |
| **[Model 4 — DINOv3 & Mono/Poly Specialists](model4/README.md)** | Self-supervised DINOv3 backbones + `100%` Mono/Poly router + specialists (`0.6031` 4-class) |
| **[Model 3 — Anti-Overfitting & 5-Fold CV](model3/README.md)** | Heavy domain randomization + partial freezing + 7-backbone benchmark (`0.5235` Val F1) |
| **[Model 2 — Physics-Guided 3-Ch & Ordinal Loss](model2/README.md)** | `el_3ch` (`[Gray, CLAHE, Sobel]`) + `OrdinalHybridLoss` + EMA (`0.6198` Val F1) |
| **[Model 1 — 4-Class Baseline](model/README.md)** | Initial 4-class transfer-learning baseline & imbalance ablation (`0.6083` Val F1) |
| **[Dataset Preparation Protocol](../README.md)** | Raw ELPV setup and leak-free 44-module split scripts in `el/` |

---

## Folder Structure

```text
el/models/
├── README.md
├── docs/
│   └── EL_MODELS_DOCUMENTATION.md
├── model/
├── model2/
├── model3/
├── model4/
└── model5/
```

---

## Five-Version Progression

| Version | Classes | Key Method | Best Held-Out Model | Val Macro F1 | Val Acc | Export ECE | Overfitting Status | Export Size |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| [`el/models/model`](model/README.md) | 4 | `224px` Gray + `WeightedRandomSampler` | `swin_t` | `0.6083` | `76.47%` | `0.1151` | Heavy memorization | `105.3 MB` |
| [`el/models/model2`](model2/README.md) | 4 | `el_3ch` (`CLAHE + Sobel`) + `OrdinalHybridLoss` | `swin_t` | `0.6198` | `76.47%` | `0.0498` | Overfit after ep 24 | `105.3 MB` |
| [`el/models/model3`](model3/README.md) | 4 | Heavy domain randomization + partial freeze | `vgg19_bn` | `0.5235` | `76.23%` | `0.0690` | Underfit rare defects | `76.5 MB` |
| [`el/models/model4`](model4/README.md) | 4 | DINOv3 + LLRD + `100%` Mono/Poly router | `mobilenet_v3` + DINOv3 | `0.6031` (`0.7488` 3-cls) | `75.49%` | `0.0469` | Reduced (`0.5739` CV) | `194.5 MB` |
| **[`el/models/model5`](model5/README.md)** | **3** | **Natural shuffle + `1/n^0.50` + FDA + 8 px trim + `el_debiased_3ch`** | **`dinov3_vit_small` / Top-2 / 4-Mod CV** | **`0.7709` / `0.7804`** | **`81.62%` / `82.11%`** | **`0.0192–0.0464`** | **Eliminated (`-0.0226` CV)** | **`188.0 MB` / `82.4 MB`** |

---

## Benchmark Comparison vs. Literature

Unlike prior ELPV studies that split randomly at the cell level (allowing cells from the same PV module into both train and test), our **44-module split** holds out completely unseen panels (`30` train / `7` val / `7` test modules).

| Reference | Task | Split Protocol | Their Result | SolarShield Comparable Result |
| :--- | :--- | :--- | :--- | :--- |
| **Deitsch et al. (2019)** *(ELPV Benchmark)* | Binary (`< 0.5` vs `>= 0.5`) | Random cell split (`75/25`) | `88.42%` acc (VGG-19 CNN) | **Model 2 ensemble (same binary mapping):** **`90.44%` acc** (`0.8783` Macro F1) on unseen modules |
| **Khosa et al. (2023)** *(Fault-Level Grading)* | 4-class (`0, 1/3, 2/3, 1`) | Random cell split (`70/15/15`) | `83.5%` acc (`~0.739` Macro F1) | **Model 4 (4-class):** `0.6031` Macro F1 (`75.49%` acc); **Model 5 (3-class framing):** **`0.7709–0.7804` Val Macro F1** (`0.7091` 5-fold CV) |
| **Sumaydah et al. (2026)** *(VGG19-COA)* | Binary (`Not Defected` vs `Defected`) | Random cell split, ratio unstated | `98.35%` F1 (`98.34%` acc) | Excluded from valid baselines due to internal metric contradictions |

See **[Section 5 — Literature Comparison](docs/EL_MODELS_DOCUMENTATION.md#5-literature-comparison--benchmark-context)** and **[References](docs/EL_MODELS_DOCUMENTATION.md#7-references)** for exact confusion-matrix breakdowns, dataset citations, and DOIs.

---

## Production Quick Start (`el/models/model5`)

```python
from el.models.model5.el_inference import InvalidELImageError, predict_el

try:
    result = predict_el(
        "path/to/single_el_cell.png",
        config_path="el/models/model5/artifacts/el_config.json",
        include_gradcam=True,
        include_ai_note=True,
    )
    print(result["predicted_class"], result["confidence"], result["review_flag"])
except InvalidELImageError as exc:
    print("Rejected invalid upload:", exc)
```

> **Note:** The active exported production weights (`el/models/model5/artifacts/el_model*.pth`, `188.0 MB` FP16 total) and 5-fold OOF prediction arrays (`oof_*.npy`) are tracked directly in Git so `predict_el()` runs out of the box after `git pull`. Intermediate `best_*.pth` training checkpoints remain excluded by `.gitignore` to keep the repository compact.
