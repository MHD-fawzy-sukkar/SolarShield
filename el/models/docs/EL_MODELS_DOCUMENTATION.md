# SolarShield EL Inspection — Complete Documentation of Models 1–5

> **[EL Models Overview](../README.md)** · **[Model 5 — Final Selected Pipeline](../model5/README.md)** · **[Dataset Preparation Protocol](../../README.md)**

This document is the full technical handoff for the **SolarShield Electroluminescence (EL)** single-cell defect classifier. It covers why standard 4-class training overfit on ELPV, what changed across every experiment folder (`el/models/model`–`el/models/model5`), all verified validation and cross-validation metrics, why **`el/models/model5/`** was chosen, how our results compare against published ELPV benchmarks, and how to integrate it.

## Table of Contents
1. [1. Project Target & 44-Module Split Protocol](#1-project-target--44-module-split-protocol)
2. [2. Dataset Forensics — Why 4-Class Models Overfit](#2-dataset-forensics--why-4-class-models-overfit)
3. [3. Trial-by-Trial Breakdown (Models 1–5)](#3-trial-by-trial-breakdown-models-15)
4. [4. Master Comparison & Why We Chose Model 5](#4-master-comparison--why-we-chose-model-5)
5. [5. Literature Comparison & Benchmark Context](#5-literature-comparison--benchmark-context)
6. [6. Team Handoff & Integration Contract](#6-team-handoff--integration-contract)
7. [7. References](#7-references)

---

## 1. Project Target & 44-Module Split Protocol

- **Task:** Classify an individual EL solar-cell crop into defect-probability categories and flag uncertain captures for technician review.
- **Target KPI:** Macro F1 `>= 0.75` on module-held-out data, low Expected Calibration Error (ECE), visual attention localization (`HiResCAM` / `Grad-CAM++`), OOD/invalid-image rejection, and `<= 220 MB` exported model weights runnable on CPU.
- **44-Module Leak-Free Split (`SolarShield_EL_Module_Prepared/`):**
  All 2,624 ELPV cells (`1,074` mono, `1,550` poly) belong to 44 physical solar modules (`module_ids.csv`). Every run keeps all cells from a given module inside a single split:
  - **Train:** `30` modules (`1,815` cells)
  - **Validation:** `7` modules (`408` cells) — used for model selection, early stopping, calibration, and CV comparison
  - **Test:** `7` modules (`401` cells) — reserved strictly for final test evaluation and never used during development (`model`–`model5`)

| Raw ELPV Class | Label Meaning | Train (`30` mod) | Val (`7` mod) | Dev (`37` mod) | Test (`7` mod) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `0` (`0.0`) | No Defect | `1,043` | `232` | `1,275` | `233` |
| `1` (`1/3`) | Low Defect Probability | `202` | `57` | `259` | `31` |
| `2` (`2/3`) | High Defect Probability | `81` | `15` | `96` | `15` |
| `3` (`1.0`) | Confirmed Defect | `489` | `104` | `593` | `122` |

---

## 2. Dataset Forensics — Why 4-Class Models Overfit

Across V1–V4, even strong backbones plateaued around `0.58–0.62` on 4-class held-out validation despite high training scores. Inspecting the data revealed two root causes:

1. **Module-ID Brightness & Border Shortcuts**
   - Cells photographed from the same module share imaging exposure and outer dark vignette borders. Ten simple global brightness and border statistics alone identified which of the 30 training modules a cell came from with **`69.8%` accuracy** (vs `3.3%` random).
   - Mean brightness correlates with defect labels across modules (`r = -0.435`): dark modules like `M01_mono` (mean intensity `94.3`) are `91.7%` defective, while bright modules like `M42_poly` (mean `172.1`) are `93.3%` healthy. Models memorized module lighting instead of learning crack geometry.
2. **Class `2/3` (`label=2`) Scarcity & Annotator Noise**
   - Class `2/3` has only **`81` training cells** (over half clustered in 4 modules) and **`15` validation cells** (`60%` in extreme-exposure `M19_mono` and `M14_poly`), creating a `14.2:1` imbalance against healthy cells and noisy 1-cell swings in Macro F1.
   - Operationally, `1/3` and `2/3` differ only by reviewer vote counts (1 vs 2 out of 3) and both mean "suspected defect — inspect manually".

---

## 3. Trial-by-Trial Breakdown (Models 1–5)

### 3.1 `el/models/model` — Model 1 (4-Class Baseline)
Detailed folder notes: [`el/models/model/README.md`](../model/README.md)

- **Setup:** `224×224` grayscale replicated to 3 RGB channels, `solar_standard` augmentations, `WeightedRandomSampler`, and weighted Cross-Entropy (with a 4-loss imbalance ablation on ResNet18).
- **Single-Split Validation Results (`el/models/model/artifacts/validation_comparison.csv`):**

| Model | Best Ep | Val Macro F1 | Val Acc | Mono F1 | Poly F1 | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`swin_t`** | `29` | **`0.6083`** | `76.47%` | `0.4610` | `0.6295` | `105.27 MB` |
| `densenet121` | `17` | `0.5545` | `66.18%` | `0.4507` | `0.6368` | `27.11 MB` |
| `convnext_tiny` | `25` | `0.5499` | `67.89%` | `0.4232` | `0.6089` | `106.20 MB` |
| `resnet18` | `16` | `0.5331` | `67.65%` | `0.3956` | `0.5889` | `42.72 MB` |

- **Exported Config (`el/models/model/artifacts/el_config.json`):** Single `swin_t` (`0.6083` F1, `32.2 ms` CPU). Naive temperature scaling hurt calibration (`ECE: 0.0692 -> 0.1151`), and oversampling memorized rare cells.

---

### 3.2 `el/models/model2` — Model 2 (Physics-Guided `el_3ch` & Ordinal Loss)
Detailed folder notes: [`el/models/model2/README.md`](../model2/README.md)

- **Upgrades over V1:** Moved CNN inputs to `300×300` (keeping `swin_t` at `224×224`), introduced **`el_3ch`** (`[Gray, CLAHE, Sobel]` edge channels), crack-preserving `el_gentle` augmentations, **`OrdinalHybridLoss`**, auxiliary `mono/poly` crystal head, `ModelEMA`, `vgg19_bn`, and OOF-guarded calibration.
- **Single-Split Validation Results (`el/models/model2/artifacts/validation_comparison.csv`):**

| Model | Img Size | Best Ep | Val Macro F1 | Val Acc | Mono F1 | Poly F1 | Per-Class F1 `[0, 1/3, 2/3, 1]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`swin_t`** | `224` | `24` | **`0.6198`** | `76.47%` | `0.4865` | `0.6464` | `[0.8421, 0.5246, 0.2449, 0.8677]` |
| `resnet18` | `300` | `30` | `0.5955` | `76.23%` | `0.4395` | `0.6239` | `[0.8270, 0.4715, 0.2143, 0.8691]` |
| `vgg19_bn` | `300` | `40` | `0.5952` | `78.43%` | `0.5032` | `0.6315` | `[0.8531, 0.4737, 0.2000, 0.8542]` |
| `densenet121` | `300` | `10` | `0.5931` | `76.96%` | `0.4649` | `0.6285` | `[0.8319, 0.5766, 0.1053, 0.8586]` |
| `convnext_tiny` | `300` | `34` | `0.5887` | `77.94%` | `0.4714` | `0.6110` | `[0.8490, 0.4314, 0.1935, 0.8808]` |

- **Exported Config (`el/models/model2/artifacts/el_config.json`):** Single `swin_t` (`0.6198` F1, `ECE = 0.0498`, `31.0 ms` CPU). Improved every CNN (`+0.04` to `+0.06` F1) and calibration, though overfitting remained after ~epoch 24.

---

### 3.3 `el/models/model3` — Model 3 (Domain Randomization, Partial Freeze & 5-Fold CV)
Detailed folder notes: [`el/models/model3/README.md`](../model3/README.md)

- **Upgrades over V2:** Tested aggressive anti-overfitting defenses across 7 backbones (adding `efficientnet_b0`, `resnet50`): `el_clean_3ch` (`[Gray, Z-Norm, CLAHE]`), strong `el_domain_rand` (blur, jitter, random erasing), partial freezing, `0.5` dropout, `OrdinalFocalLoss`, and 5-fold CV.
- **Single-Split Validation Results (`el/models/model3/artifacts/validation_comparison.csv`):**

| Model | Val Macro F1 | Val Acc | Per-Class F1 `[0, 1/3, 2/3, 1]` | Size |
| :--- | :---: | :---: | :--- | :---: |
| **`vgg19_bn`** | **`0.5235`** | `76.23%` | `[0.8267, 0.1867, 0.2222, 0.8586]` | `76.52 MB` |
| `efficientnet_b0` | `0.4863` | `73.53%` | `[0.8069, 0.1905, 0.1111, 0.8367]` | `15.61 MB` |
| `swin_t` | `0.4688` | `75.74%` | `[0.8286, 0.0571, 0.1250, 0.8643]` | `105.28 MB` |
| `resnet18` | `0.4681` | `72.79%` | `[0.8031, 0.1266, 0.1250, 0.8177]` | `42.73 MB` |
| `densenet121` | `0.4660` | `73.53%` | `[0.8097, 0.1471, 0.1176, 0.7897]` | `27.14 MB` |
| `resnet50` | `0.4245` | `72.30%` | `[0.7964, 0.0000, 0.1250, 0.7766]` | `90.03 MB` |
| `convnext_tiny` | `0.4107` | `74.75%` | `[0.8185, 0.0000, 0.0000, 0.8242]` | `106.21 MB` |

- **5-Fold 37-Module CV (`vgg19_bn`):** Mean fold F1 `0.4488`, OOF Macro F1 **`0.4542`**. Heavy blur and `RandomErasing` erased thin hairline cracks, collapsing `1/3` and `2/3`.

---

### 3.4 `el/models/model4` — Model 4 (DINOv3 + `100%` Mono/Poly Router & Specialists)
Detailed folder notes: [`el/models/model4/README.md`](../model4/README.md)

- **Upgrades over V3:** Switched to self-supervised ungated **DINOv3** backbones (`dinov3_vit_small`, `dinov3_convnext_tiny`, `dinov3_vit_tiny`, `dinov3_vit_small_plus`), cleaned channels (`el_norm_3ch`), **Stage-Wise LLRD**, and a two-stage **Mono/Poly specialist architecture** routed by a `mobilenet_v3_small` classifier (`100.0%` val accuracy, `5.91 MB`, `5.4 ms` CPU).
- **Key Results (`el/models/model4/artifacts/validation_comparison.csv` & `specialists_comparison.csv`):**
  - **Unified Models:** `dinov3_vit_small` `0.5862` (`77.45%` acc, Mono `0.5695`, Poly `0.5776`), `dinov3_vit_tiny` `0.5572`, `dinov3_convnext_tiny` `0.5540`, `dinov3_vit_small_plus` `0.5456`.
  - **Unified 5-Fold 37-Module CV (`dinov3_vit_small`):** **`0.5739`** OOF Macro F1 (`75.53%` acc, `+0.124` fold-mean gain over V3).
  - **Specialists:** Mono `dinov3_vit_small` **`0.5839`** (`82.46%` acc, Confirmed Defect F1 `0.9000`); Poly `dinov3_vit_small` **`0.6093`** (`73.89%` acc, `C2 F1 = 0.2667`).
  - **Exported Specialist Pair (`el/models/model4/artifacts/el_config.json`):** `mobilenet_v3_small` router + `dinov3_vit_small` (Mono) + `dinov3_convnext_tiny` (Poly, TTA) → **`0.6031` 4-class Val Macro F1** (`75.49%` acc, `ECE = 0.0469`, `194.52 MB`, `51.1 ms` CPU).
- **Takeaway:** DINOv3 + LLRD fixed feature quality, proving the remaining barrier was strictly the 4-class `1/3 vs 2/3` label split and module brightness shortcuts.

---

### 3.5 `el/models/model5` — Model 5 (Final Selected 3-Class Data-Debiased Pipeline)
Detailed folder guide & inference docs: [`el/models/model5/README.md`](../model5/README.md)

![Model 5 Data Debiasing](../model5/artifacts/plots/preview_data_debiasing.png)

1. **3-Class Operational Framing:** Maps `0 -> 0 (No Defect)`, `1 & 2 -> 1 (Suspected Defect [1/3-2/3])`, `3 -> 2 (Confirmed Defect)` cleanly inside `el_models.py` without modifying source CSVs (`train = [1043, 283, 489]`, `val = [232, 72, 104]`, `dev = [1275, 355, 593]`).
2. **Natural Shuffle + Mild Weights:** Trains with standard shuffled minibatches (`shuffle=True`, zero oversampling) and `1 / count^0.50` class weights (`[0.685, 1.315, 1.000]`) inside `OrdinalHybridLoss3`.
3. **Cross-Module FDA + Border Trim + `el_debiased_3ch`:** Swaps low-frequency (`beta=0.05`) `rfft2` style amplitudes across different training modules of the same crystal type (`fda_prob=0.45`), crops `8 px` module borders, and feeds `[Trimmed Gray, Per-Cell IQR Z-Norm, Bilateral-Denoised CLAHE]`.
4. **Stage-Wise LLRD + Auxiliary Task + Mixup + EMA:** Fine-tunes 6 compact backbones with fused `AdamW`, RAM image caching, precomputed validation tensors, and 4-thread batch prefetching.
5. **Nested-Validated Decision Rules & OOF Calibration:** Evaluates `argmax`, `class_multipliers`, and `ordinal_cutpoints` with nested 5-fold group CV (`+0.005` minimum gain required) so post-processing never overfits validation.

#### Stage 1 — Single-Split Held-Out Validation (`el/models/model5/artifacts/validation_comparison.csv`)

| Model | Size | Best Ep | Train F1 | **Val Macro F1** | **Overfit Gap** | Suspected F1 | Val Acc | Mono F1 | Poly F1 | Per-Class F1 `[0, Sus, 1]` | Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`dinov3_vit_small`** | `304` | `52` | `0.7022` | **`0.7709`** | **`-0.0687`** | `0.5556` | **`81.62%`** | **`0.7674`** | `0.7460` | `[0.8626, 0.5556, 0.8945]` | `82.42 MB` |
| **`dinov3_convnext_tiny`** | `300` | `45` | `0.7427` | **`0.7595`** | **`-0.0168`** | **`0.5806`** | `79.90%` | `0.6930` | **`0.7723`** | `[0.8522, 0.5806, 0.8458]` | `106.21 MB` |
| `swin_t` | `224` | `17` | `0.6994` | `0.7397` | **`-0.0404`** | `0.4966` | `79.17%` | `0.7108` | `0.7414` | `[0.8476, 0.4966, 0.8750]` | `105.27 MB` |
| `densenet121` | `300` | `28` | `0.7875` | `0.7085` | `+0.0790` | `0.4706` | `75.98%` | `0.6627` | `0.7058` | `[0.8251, 0.4706, 0.8300]` | `27.12 MB` |
| `resnet18` | `300` | `32` | `0.8085` | `0.7066` | `+0.1019` | `0.4416` | `75.74%` | `0.6403` | `0.6971` | `[0.8195, 0.4416, 0.8586]` | `42.72 MB` |
| `vgg19_bn` | `300` | `28` | `0.8018` | `0.6966` | `+0.1051` | `0.4211` | `76.47%` | `0.5765` | `0.6920` | `[0.8279, 0.4211, 0.8410]` | `76.52 MB` |
| **Top-2 DINOv3 Ensemble** | `304/300` | — | — | **`0.7804`** | — | `0.5793` | **`82.11%`** | — | — | **`[0.8620, 0.5793, 0.9000]`** | `188.63 MB` |

![Model 5 Validation Comparison](../model5/artifacts/plots/model_comparison.png)

**Per-Module Validation Accuracy (`M07`–`M44`) & Confusion Matrices:**

| Model | `M07_mono` | `M14_poly` | `M19_mono` | `M26_mono` | `M30_poly` | `M41_mono` | `M44_poly` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dinov3_vit_small` | `98.33%` | `60.00%` | `76.67%` | `93.33%` | `91.67%` | `70.83%` | `78.33%` |
| `dinov3_convnext_tiny` | `96.67%` | `53.33%` | `63.33%` | `95.00%` | `90.00%` | `70.83%` | `88.33%` |

- `dinov3_vit_small` Confusion Matrix (`[0, Suspected, Confirmed]`): `[[204, 26, 2], [28, 40, 4], [9, 6, 89]]` (`ECE = 0.0450`).
- `dinov3_convnext_tiny` Confusion Matrix: `[[196, 30, 6], [21, 45, 6], [11, 8, 85]]` (`ECE = 0.0562`).
- Top-2 Soft-Voting Ensemble (`dinov3_vit_small + dinov3_convnext_tiny`): **`0.7804` Val Macro F1**, `82.11%` accuracy, **`ECE = 0.0410`**, `188.63 MB`.

#### Stage 2 & Stage 3 — 5-Fold 37-Module CV (`el/models/model5/artifacts/cv_comparison.csv` & `el_config.json`)

| Entry | 37-Mod OOF F1 | Nested Rule (`OOF F1`) | OOF Suspected F1 | OOF Acc | Mono OOF F1 | Poly OOF F1 | Mean Gap | OOF ECE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`el_config.json` (`2×swin_t + 2×dinov3_vit_small`, `188.0 MB` FP16)** | `0.6970` | `class_multipliers [1.0, 1.3, 1.0]` (**`0.7091`**) | `0.4873` | `75.35%` | — | — | — | `0.0464` |
| `swin_t` (5-fold OOF) | `0.6961` | `argmax` (`0.6961`) | `0.4645` | `75.08%` | `0.6552` | `0.7254` | `+0.1021` | `0.0392` |
| `dinov3_vit_small` (5-fold OOF) | `0.6884` | `argmax` (`0.6884`) | `0.4201` | `75.66%` | `0.6745` | `0.6977` | **`-0.0226`** | **`0.0192`** |
| `densenet121` (5-fold OOF) | `0.6420` | `argmax` (`0.6420`) | `0.4097` | `71.48%` | `0.6015` | `0.6715` | `+0.1256` | — |

| 5-Fold 37-Module CV Comparison | OOF Reliability Diagram |
| :---: | :---: |
| ![Model 5 CV Comparison](../model5/artifacts/plots/cv_comparison.png) | ![Model 5 OOF Calibration](../model5/artifacts/plots/cv_oof_reliability_diagram.png) |

---

## 4. Master Comparison & Why We Chose Model 5

| Metric / Feature | [`model`](../model/README.md) (V1) | [`model2`](../model2/README.md) (V2) | [`model3`](../model3/README.md) (V3) | [`model4`](../model4/README.md) (V4) | **[`model5`](../model5/README.md) (V5 — Selected)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Classes | 4 (`0, 1/3, 2/3, 1`) | 4 (`0, 1/3, 2/3, 1`) | 4 (`0, 1/3, 2/3, 1`) | 4 (`0, 1/3, 2/3, 1`) | **3 (`0, Suspected, 1`)** |
| Input Mode | Raw RGB Gray (`224`) | `el_3ch` + Sobel (`300/224`) | `el_clean_3ch` (`300/224`) | `el_norm_3ch` (`304/300`) | **`el_debiased_3ch` + 8 px Trim + FDA** |
| Imbalance Strategy | `WeightedRandomSampler` + CE | Sampler + `OrdinalHybrid` | Sampler + `OrdinalFocal` | Mild sampler + `OrdinalHybrid` | **Natural Shuffle + `1/n^0.50` Weights** |
| Best Backbone(s) | `swin_t` | `swin_t` | `vgg19_bn` | `dinov3_vit_small` + `convnext_tiny` | **`dinov3_vit_small` / `convnext_tiny` / `swin_t`** |
| Top Val Macro F1 | `0.6083` | `0.6198` | `0.5235` | `0.6031` (`0.7488` 3-cls) | **`0.7709` single / `0.7804` Top-2** |
| 37-Mod 5-Fold CV F1 | Not run | Not run | `0.4542` (`vgg19_bn`) | `0.5739` (`dinov3_vit_small`) | **`0.6961` (`swin_t`) / `0.7091` (Ens)** |
| Export ECE | `0.1151` | `0.0498` | `0.0690` | `0.0469` | **`0.0192` (DINOv3 OOF) / `0.0410–0.0464`** |
| Overfitting | Severe | Moderate-High | Underfit intermediate | Reduced | **Eliminated (`-0.0226` CV, `-0.0687` Val)** |
| Exported Size | `105.3 MB` | `105.3 MB` | `76.5 MB` | `194.52 MB` | **`188.0 MB` CV Ens / `82.4 MB` Single** |

**Why `model5` wins:**
1. Only version to exceed the `>= 0.75` Val Macro F1 target cleanly (**`0.7709`** single `dinov3_vit_small`, **`0.7595`** `dinov3_convnext_tiny`, **`0.7804`** Top-2 ensemble).
2. Negative overfit gap on both held-out validation (`-0.0687`) and 37-module 5-fold CV (`-0.0226`), confirming generalization to unseen panels.
3. Supports both deployment profiles under `220 MB`: active `188.00 MB` 4-model 37-module CV ensemble (`2×swin_t + 2×dinov3_vit_small`) or `188.63 MB` Top-2 single-split DINOv3 ensemble (`calibrate_and_select.py` without `--cv-summaries`).

---

## 5. Literature Comparison & Benchmark Context

### Why Splits Are Not Directly Equivalent
Prior ELPV studies evaluate using **random cell-level splits** (cells from the same physical PV module appear in both training and test sets). As shown in [Section 2](#2-dataset-forensics--why-4-class-models-overfit), 10 global brightness and border statistics alone identify the source module with `69.8%` accuracy, so random cell splits leak module-specific exposure and vignette cues and inflate scores. Our **44-module split** holds out entire unseen panels (`7` validation modules, `7` test modules), measuring real deployment generalization.

| Study / System | Task | Split Protocol | Reported Result | SolarShield Comparable Result |
| :--- | :--- | :--- | :--- | :--- |
| **Deitsch et al. (2019)** `[1]` | Binary (`< 0.5` vs `>= 0.5`) | Random cell split (`75/25`) | `88.42%` acc (VGG-19 CNN), `82.44%` (SVM) | **Model 2 ensemble (same `< 0.5` binary mapping):** **`90.44%` acc**, `0.8783` Macro F1 on unseen modules |
| **Khosa et al. (2023)** `[2]` | 4-class (`0, 1/3, 2/3, 1`) & binary (`0.5` thresh) | Random cell split (`70/15/15`) | `83.5%` 4-class acc (`~0.739` Macro F1, Class `2/3` F1 `0.522`); `89.3%` binary (`0.5` thresh) | **Model 4 (4-class):** `0.6031` Macro F1 (`75.49%` acc) on unseen modules; **Model 2 ens:** `79.17%` 4-class acc; **Model 5 (3-class):** **`0.7709` / `0.7804` Val Macro F1** (`81.62–82.11%` acc), **`0.7091` 5-fold CV F1** |
| **Sumaydah et al. (2026)** `[3]` | Binary (`Not Defected` vs `Defected`) | No module split; train/test ratio omitted | `98.34%` acc, `98.35%` F1, `94.03%` AUC | Not a valid benchmark (internal mathematical inconsistencies detailed below) |

### Key Takeaways Against Each Paper
1. **Deitsch et al. (2019) `[1]` (Original ELPV Benchmark):** On the exact same `< 0.5` vs `>= 0.5` binary boundary, our Model 2 ensemble surpasses VGG-19 by **`+2.0` percentage points** (`90.44%` vs `88.42%` accuracy) despite being evaluated on unseen modules instead of random cell splits.
2. **Khosa et al. (2023) `[2]` (4-Class Fault-Level Grading):** Their custom CNN achieved `83.5%` 4-class accuracy (`~0.739` Macro F1 computed from their Table 10(c) confusion matrix, with Class `2/3` precision `40.0%` and F1 `0.522`) under random cell-level splits. On unseen modules, our 4-class `model4` reached `0.6031` Macro F1 (`75.49%` acc) because only `81` training and `15` validation cells exist in `2/3`. Moving to the operational 3-class formulation (`0`, `Suspected`, `1`) in **`model5`** lifts held-out Macro F1 to **`0.7709–0.7804`** (`81.62–82.11%` acc)—note this is a 3-class framing choice rather than a direct 4-class comparison. On a stricter healthy (`0`) vs any-defect (`> 0`) binary collapse, `model5` (`dinov3_vit_small`) reaches `84.1%` accuracy (`0.836` Macro F1).
3. **Sumaydah et al. (2026) `[3]` (Audit Note):** The reported `98.35%` F1-score should not be used as an engineering baseline because its published figures contain internal contradictions:
   - Reported `F1 = 98.35%` is lower than both `Precision = 98.68%` and `Recall = 98.71%`, which is mathematically impossible since $F_1 = \frac{2PR}{P+R}$ must lie between $P$ and $R$.
   - Reported `Accuracy = 98.34%` is lower than both `Sensitivity = 98.71%` and `Specificity = 98.69%`, which is also mathematically impossible.
   - Reported `AUC = 94.03%` falls below the theoretical lower bound $\frac{\text{Sensitivity} + \text{Specificity}}{2} = 98.70\%$ (similarly, `MobileNetV2` lists `96.86%` sensitivity and `96.54%` specificity alongside `70.49%` AUC).
   - No confusion matrix is provided, and Table 1 contradicts the main text by placing `0.33` under `Defected` in the table while classifying `0.33` as `Non-Defective` in text.
4. **Generalization Caveat:** None of the three papers report cross-validation across unseen panels. All SolarShield metrics above reflect held-out validation (`7` modules) and 37-module 5-fold CV (**`0.7091` Macro F1**, mean overfit gap `-0.0226`); single-split validation scores lean slightly optimistic from model selection until the final one-shot evaluation on `test.csv`.

---

## 6. Team Handoff & Integration Contract

### For Frozen Test-Set Evaluation (`test.csv`)
- Evaluate strictly with `el/models/model5/el_inference.py` or apply `el_models.map_elpv_labels_array` to `test.csv` labels (`0 -> 0`, `1|2 -> 1`, `3 -> 2`).
- Report Accuracy, 3-class Macro F1, Per-Class Precision/Recall/F1 (`0`, `Suspected`, `Confirmed`), Confusion Matrix, Mono vs Poly Macro F1, Expected Calibration Error (ECE), and manual-review flag rate.
- Keep `test.csv` isolated—never re-tune thresholds, temperatures, or multipliers on test predictions.

### For Backend (FastAPI) & Frontend Integration
- **Entrypoint:** `predict_el(image_input, config_path="el/models/model5/artifacts/el_config.json", include_gradcam=True, include_ai_note=True)` in `el/models/model5/el_inference.py`.
- **Accepted Inputs:** `PIL.Image.Image`, file path, or raw `bytes` (single EL solar-cell crop).
- **HTTP 400 Validation:** Catch `InvalidELImageError` for unreadable files, blank images, or RGB color/thermal photos uploaded to the EL page.
- **UI Rendering:**
  - Always display `predicted_class`, calibrated `confidence`, and `probabilities`.
  - When `review_flag` is `True`, highlight `review_reasons` (auto-triggered on `Suspected Defect`, confidence `< 0.60`, entropy `> 0.80`, or ensemble model disagreement).
  - Display `comparison_panel_base64` (`HiResCAM`/`Grad-CAM++` focus boxes beside original cell) and `ai_inspection_note` strictly as **preliminary screening guidance + model-attention visualization**, never as physical crack length or wattage loss.
- **Model Weights Included:** The 4 exported FP16 production weights (`el/models/model5/artifacts/el_model_cv*.pth`, `188.0 MB` total, each `< 53 MB`) and the 5-fold CV OOF arrays (`oof_*.npy`) are committed directly alongside `el/models/model5/artifacts/el_config.json`, so teammates can run `predict_el()` immediately after pulling the branch (only intermediate `best_*.pth` training checkpoints are ignored).

---

## 7. References

1. S. Deitsch, V. Christlein, S. Berger, C. Buerhop-Lutz, A. Maier, F. Gallwitz, and C. Riess, "Automatic classification of defective photovoltaic module cells in electroluminescence images," *Solar Energy*, vol. 185, pp. 455–468, 2019. DOI: [10.1016/j.solener.2019.02.067](https://doi.org/10.1016/j.solener.2019.02.067)
2. I. Khosa, A. Rahman, K. Ali, J. Akhtar, A. Armghan, J. Arshad, and M. D. Amentie, "Fault-Level Grading of Photovoltaic Cells Employing Lightweight Deep Learning Models," *Computational Intelligence and Neuroscience*, vol. 2023, Article ID 2663150, 16 pages, 2023. DOI: [10.1155/2023/2663150](https://doi.org/10.1155/2023/2663150)
3. A. M. A. Sumaydah, S. A. Avcı, and J. Rahebi, "Detection of Faults in Solar Panels with CNN-VGG19 Based on Coati Optimization Algorithm," *International Journal of Computational Intelligence Systems*, vol. 19, Article 60, 2026. DOI: [10.1007/s44196-025-01136-4](https://doi.org/10.1007/s44196-025-01136-4)
4. C. J. Brabec, C. Camus, J. Hauch, et al., "A benchmark for visual identification of defective solar cells in electroluminescence imagery," *35th European Photovoltaic Solar Energy Conference and Exhibition (EU PVSEC)*, pp. 1287–1289, 2018.
