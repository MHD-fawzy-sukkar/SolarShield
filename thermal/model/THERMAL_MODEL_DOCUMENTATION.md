# SolarShield — Thermal Inspection Model Technical Documentation

**Module:** Thermal Photovoltaic (PV) Module Anomaly Screening  
**Dataset:** RaptorMaps `InfraredSolarModules` (12-Class Stratified Splits)  
**Production Selection:** Calibrated Soft Voting Ensemble (`EfficientNet-B0 + DenseNet121 + MobileNetV3-Large`)  
**Held-Out Test Result:** **Macro-F1 = `0.7488`** *(Target ≥ `0.70`)* | **Accuracy = `85.81%`** | **Calibrated ECE = `0.0177`**

---

## 1. Executive Summary & Action Plan Alignment

This document records the complete engineering workflow, experimental methodology, design decisions, and verified evaluation results for the **SolarShield Thermal Inspection Model**. Every stage strictly follows the project's scientific and reliability guidelines:

1. **Leakage-Free Data Integrity:** All `19,972` cleaned images across the team's stratified `70 / 15 / 15` splits (`train.csv`, `validation.csv`, `test.csv`) were verified (`0` missing, `0` corrupt). Normalization statistics (`mean`, `std`) and inverse-frequency class weights were computed strictly on the training split only.
2. **Aspect-Ratio-Preserving Preprocessing:** Native `24 × 40` (`W × H`, `3:5` ratio) single-channel grayscale (`L`) thermal crops are resized using documented **Bicubic** interpolation with zero geometric distortion under two benchmarked modes: `aspect_96x160` (`4×` exact scaling) and `pad_224x224` (symmetric zero-padding to standard ImageNet dimensions).
3. **Fair Multi-Architecture Benchmarking:** Five pretrained transfer-learning architectures (`ResNet18`, `ResNet34`, `DenseNet121`, `EfficientNet-B0`, `MobileNetV3-Large`) and one from-scratch baseline (`CompactThermalCNN`) were trained and evaluated under identical splits, random seed (`42`), augmentations, loss function, optimizer, scheduler, and selection criteria.
4. **Probability Calibration & Ensemble Selection (Validation Only):** Post-hoc **Temperature Scaling** was fitted exclusively on validation logits, reducing Expected Calibration Error (`ECE`) by `3×`–`8×`. Soft Voting Ensembles of calibrated models were evaluated on validation Macro-F1, calibration error, model footprint, and CPU inference latency.
5. **Single Held-Out Test Evaluation:** After freezing model selection and calibration temperatures, all individual models and the selected Soft Voting Ensemble were evaluated once on the held-out test set (`2,996` unseen images).
6. **Explainability & Production Safety:** **HiResCAM** visual attention maps with numbered bounding-box focus regions, a Layer-1 input sanity & domain-suitability gate, a Layer-2 uncertainty/disagreement review gate (`review_flag`), and a structured AI inspection note (requiring qualified inspector approval) were implemented and verified end-to-end.

---

## 2. Dataset Verification & Class Distribution

All images in `thermal/data/processed/{train,validation,test}.csv` were audited programmatically via `thermal/model/download_data.py` (full artifact: `artifacts/01_data_verification/dataset_verification_report.json`).

- **Total Verified Images:** `19,972` (`0` missing, `0` corrupt)
- **Native Color Mode:** `100%` single-channel grayscale (`L`)
- **Native Resolution:** `100%` `24 × 40` pixels (`W × H`)
- **Splits:** Stratified `70%` Train (`13,980`) / `15%` Validation (`2,996`) / `15%` Held-Out Test (`2,996`)

| Class | Physical / Thermal Interpretation | Train | Val | Test | Train Share | Train Class Weight |
|---|---|---:|---:|---:|---:|---:|
| `No-Anomaly` | Thermally healthy PV module | 7,000 | 1,500 | 1,500 | 50.07% | 0.2606 |
| `Cell` | Single localized hot cell | 1,313 | 281 | 282 | 9.39% | 0.9142 |
| `Vegetation` | Vegetation shading / encroachment | 1,147 | 246 | 245 | 8.20% | 1.0117 |
| `Diode` | Single activated / bypassed diode substring | 1,047 | 224 | 225 | 7.49% | 1.0834 |
| `Cell-Multi` | Multiple hot cells across the module | 900 | 193 | 193 | 6.44% | 1.2136 |
| `Shadowing` | External shadow cast across the module | 731 | 157 | 157 | 5.23% | 1.4184 |
| `Cracking` | Thermal signature consistent with cell/glass cracking | 656 | 141 | 140 | 4.69% | 1.5384 |
| `Offline-Module` | Uniformly elevated temperature (open-circuit/offline) | 575 | 123 | 123 | 4.11% | 1.6982 |
| `Hot-Spot` | Concentrated single hot-spot signature *(rare)* | 174 | 37 | 37 | 1.24% | 4.1623 |
| `Hot-Spot-Multi` | Multiple concentrated hot-spot signatures *(rare)* | 172 | 37 | 37 | 1.23% | 4.1985 |
| `Soiling` | Surface dirt/debris accumulation *(rare)* | 143 | 31 | 30 | 1.02% | 4.8222 |
| `Diode-Multi` | Multiple activated/faulty bypass diodes *(rarest)* | 122 | 26 | 27 | 0.87% | 5.4322 |
| **Total** | **12 Classes** | **13,980** | **2,996** | **2,996** | **100.0%** | — |

---

## 3. Preprocessing, Normalization & Class-Imbalance Handling

Implemented in `thermal_augmentations.py` and `thermal_dataset.py` (saved record: `artifacts/01_data_verification/preprocessing_and_weights_aspect_96x160_ch1.json`):

1. **Aspect-Ratio-Preserving Resizing (`ResizeAndPad`):**
   - Uses `PIL.Image.Resampling.BICUBIC` to scale without distorting spatial fault geometry.
   - Primary mode **`aspect_96x160`**: exact `4×` scaling of native `24 × 40` to `96 × 160` (`W × H`).
   - Comparison mode **`pad_224x224`**: scales the longer side to `224` and symmetrically zero-pads the shorter side to `224 × 224`.
2. **Training-Split-Only Normalization:**
   - Computed strictly over the `13,980` training images (`1-channel`):
     - `mean = [0.619383]`
     - `std  = [0.154371]`
   - The exact same deterministic preprocessing transform is shared across validation, held-out testing, and production inference.
3. **Label-Preserving Geometric Augmentations (Training Split Only):**
   - `RandomHorizontalFlip(p=0.5)`
   - `RandomVerticalFlip(p=0.5)` (domain-valid for top-down aerial PV module crops)
   - `RandomRotation(degrees=10.0, interpolation=BILINEAR, fill=0)`
   - Validation and test distributions remain completely untouched.
4. **Capped Inverse-Frequency Class Weights (Training Split Only):**
   - Because `No-Anomaly` (`50.07%`) outnumbers `Diode-Multi` (`0.87%`) by `~57×`, class weights are computed on the training set using smoothed inverse frequency:
     $$w_c = \text{clip}\!\left(\left(\frac{N}{K \cdot n_c}\right)^{0.75},\; 0.25,\; 10.0\right)$$
   - Resulting weights range smoothly from `0.2606` (`No-Anomaly`) to `5.4322` (`Diode-Multi`), elevating rare-class recall without destabilizing gradient updates.

---

## 4. Model Architectures & Training Protocol

Implemented in `thermal_models.py` and `train_thermal.py`:

### 4.1 Architectures Benchmarked
- **Five Pretrained Transfer-Learning Backbones (ImageNet Weights):**
  1. `EfficientNet-B0` (`4.02M` params, `15.63 MB`)
  2. `DenseNet121` (`6.96M` params, `27.13 MB`)
  3. `MobileNetV3-Large` (`4.22M` params, `16.28 MB`)
  4. `ResNet18` (`11.18M` params, `42.71 MB`)
  5. `ResNet34` (`21.28M` params, `81.33 MB`)
- **Single-Channel Input Adaptation:** Rather than duplicating grayscale pixels into 3 redundant channels or re-initializing the first layer randomly, each pretrained model's initial `3-channel` convolution kernel is converted to `1-channel` by averaging its pretrained RGB weights along the channel axis, preserving learned edge and texture filters.
- **Custom From-Scratch Baseline (`CompactThermalCNN`):**
  - `616,748` params (`2.37 MB`): 4 convolutional blocks (`32 → 64 → 128 → 256` channels) with `BatchNorm2d`, **`LeakyReLU(0.01)`** (chosen over standard `ReLU` to prevent dying neurons during from-scratch training under weighted cross-entropy), `MaxPool2d`, `AdaptiveAvgPool2d`, and a regularized MLP head (`Dropout=0.25`).

### 4.2 Shared Training Configuration
- **Loss Function:** Weighted Cross-Entropy Loss (capped train-only weights)
- **Optimizer:** `AdamW` (`lr=3e-4` for pretrained backbones, `lr=1e-3` for `CompactThermalCNN`, `weight_decay=1e-4`, gradient clipping `max_norm=2.0`)
- **Learning-Rate Schedule:** `ReduceLROnPlateau(mode="max", factor=0.5, patience=3, min_lr=1e-6)` monitoring validation Macro-F1
- **Early Stopping & Checkpointing:** Max `35` epochs, patience `8`, `batch_size=64`, fixed `seed=42`, mixed precision (`AMP`), saving `best_weights.pt` strictly at highest **Validation Macro-F1**

---

## 5. Validation Benchmarking, Calibration & Ensemble Selection

Implemented in `calibrate_and_select.py` (artifacts: `artifacts/02_training/aspect_96x160_ch1/` and `artifacts/03_calibration_and_selection/aspect_96x160_ch1/`).

### 5.1 Individual Models — Validation Performance & Temperature Scaling
Scalar temperature $T > 0$ was fitted per model by minimizing Negative Log-Likelihood (`NLL`) on validation logits only:

| Rank | Model | Best Epoch | Val Macro-F1 | Val Accuracy | Temp ($T$) | Val ECE (Raw → Cal) | Val Brier (Raw → Cal) | CPU Latency (ms) | Size (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`efficientnet_b0`** | 33 | **`0.7372`** | `85.01%` | `2.159` | `0.0923 → 0.0278` | `0.2544 → 0.2368` | `8.73` | `15.63` |
| 2 | **`densenet121`** | 34 | **`0.7303`** | `84.98%` | `2.084` | `0.0919 → 0.0129` | `0.2466 → 0.2278` | `21.51` | `27.13` |
| 3 | **`mobilenet_v3_large`** | 26 | **`0.7254`** | `84.31%` | `2.961` | `0.1141 → 0.0187` | `0.2729 → 0.2408` | `7.90` | `16.28` |
| 4 | **`resnet18`** | 32 | **`0.7149`** | `83.95%` | `1.985` | `0.0945 → 0.0119` | `0.2573 → 0.2358` | `7.37` | `42.71` |
| 5 | **`resnet34`** | 27 | **`0.7110`** | `83.88%` | `2.083` | `0.0913 → 0.0254` | `0.2587 → 0.2423` | `14.13` | `81.33` |
| 6 | **`compact_cnn`** *(baseline)* | 30 | **`0.5447`** | `68.66%` | `0.790` | `0.0982 → 0.0333` | `0.4531 → 0.4401` | `5.68` | `2.37` |

### 5.2 Soft Voting Ensemble Search (Validation Only)
Averaging calibrated class probabilities across diverse top-performing backbones, followed by an ensemble-level post-calibration temperature $T_{\text{ens}}$ fitted on validation data to correct averaging underconfidence:

| Ensemble Members | Val Macro-F1 | Val Acc | $T_{\text{ens}}$ | Val ECE (Pre → Cal) | Val Brier | Total CPU (ms) | Total Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`efficientnet_b0 + densenet121 + mobilenet_v3_large`** | **`0.7567`** | **`86.88%`** | `0.825` | `0.0517 → 0.0165` | `0.1977` | **`38.14`** | **`59.04`** |
| `efficientnet_b0 + mobilenet_v3_large + resnet18` | `0.7562` | `86.75%` | `0.816` | `0.0532 → 0.0073` | `0.1984` | `24.00` | `74.62` |
| `efficientnet_b0 + mobilenet_v3_large + resnet34` | `0.7546` | `86.78%` | `0.808` | `0.0582 → 0.0135` | `0.1987` | `30.76` | `113.24` |
| `efficientnet_b0 + resnet18 + resnet34` | `0.7522` | `86.65%` | `0.811` | `0.0558 → 0.0166` | `0.1983` | `30.23` | `139.67` |
| `efficientnet_b0 + densenet121 + resnet18` | `0.7522` | `86.61%` | `0.823` | `0.0515 → 0.0138` | `0.1965` | `37.61` | `85.47` |

**Production Selection Decision:** `efficientnet_b0 + densenet121 + mobilenet_v3_large` achieved the highest validation Macro-F1 (`0.7567`, `+1.95%` over the best single model), highest validation Accuracy (`86.88%`), strong calibration (`ECE = 0.0165`), fast CPU inference (`38.14 ms/image`), and the smallest combined footprint (`59.04 MB` — smaller than a single `ResNet34`).

---

## 6. Held-Out Test Set Evaluation (`test.csv` — 2,996 Unseen Images)

Executed once after freezing checkpoints and calibration parameters via `evaluate_thermal.py` (artifacts: `artifacts/04_test_evaluation/aspect_96x160_ch1/`).

### 6.1 Overall Held-Out Test Benchmark

| Model | Test Accuracy | Test Macro-F1 | Test ECE (Raw → Cal) | Test Brier | CPU (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **`Ensemble (EfficientNet-B0 + DenseNet121 + MobileNetV3)`** | **`85.81%`** | **`0.7488`** | **`0.0515 → 0.0177`** | **`0.2116`** | `38.14` | `59.04` |
| `densenet121` | `83.45%` | `0.7157` | `0.1071 → 0.0152` | `0.2484` | `21.51` | `27.13` |
| `resnet34` | `82.44%` | `0.7055` | `0.1084 → 0.0119` | `0.2612` | `14.13` | `81.33` |
| `mobilenet_v3_large` | `83.11%` | `0.7044` | `0.1244 → 0.0186` | `0.2509` | `7.90` | `16.28` |
| `efficientnet_b0` | `83.41%` | `0.7044` | `0.1085 → 0.0165` | `0.2455` | `8.73` | `15.63` |
| `resnet18` | `82.88%` | `0.6989` | `0.1039 → 0.0131` | `0.2470` | `7.37` | `42.71` |
| `compact_cnn` *(from-scratch baseline)* | `68.39%` | `0.5304` | `0.0943 → 0.0404` | `0.4395` | `5.68` | `2.37` |

### 6.2 Per-Class Held-Out Test Metrics (Selected Soft Voting Ensemble)

| Class | Precision | Recall | F1-Score | Test Support |
|---|---:|---:|---:|---:|
| `Diode` | `0.9688` | `0.9644` | **`0.9666`** | 225 |
| `No-Anomaly` | `0.9452` | `0.9767` | **`0.9607`** | 1,500 |
| `Diode-Multi` *(rarest)* | `0.9231` | `0.8889` | **`0.9057`** | 27 |
| `Offline-Module` | `0.8505` | `0.7398` | **`0.7913`** | 123 |
| `Shadowing` | `0.7744` | `0.8089` | **`0.7913`** | 157 |
| `Vegetation` | `0.7500` | `0.7592` | **`0.7546`** | 245 |
| `Hot-Spot` *(rare)* | `0.7500` | `0.7297` | **`0.7397`** | 37 |
| `Cracking` | `0.7949` | `0.6643` | **`0.7237`** | 140 |
| `Cell` | `0.6949` | `0.7270` | **`0.7106`** | 282 |
| `Hot-Spot-Multi` *(rare)* | `0.6410` | `0.6757` | **`0.6579`** | 37 |
| `Cell-Multi` | `0.6037` | `0.5130` | **`0.5546`** | 193 |
| `Soiling` *(rare & subtle)* | `0.4615` | `0.4000` | **`0.4286`** | 30 |
| **Macro Average** | **`0.7632`** | **`0.7373`** | **`0.7488`** | **2,996** |

### 6.3 Input Resolution Study: `aspect_96x160` vs. `pad_224x224`

To empirically evaluate resizing to standard `224 × 224` ImageNet dimensions (with symmetric zero-padding to avoid aspect-ratio distortion) versus `4×` native aspect scaling (`96 × 160`), `ResNet18` was trained under both modes with identical splits and hyperparameters (artifact: `artifacts/02_training/input_resolution_comparison.md`):

| Configuration | Val Macro-F1 | Test Macro-F1 | Test Acc | Test ECE (Raw → Cal) | CPU (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `ResNet18` (`aspect_96x160`, 1-ch) | `0.7149` | `0.6989` | `82.88%` | `0.1039 → 0.0131` | `7.37` | `42.71` |
| `ResNet18` (`pad_224x224`, 1-ch) | `0.7314` | `0.7062` | `82.91%` | `0.0908 → 0.0126` | `21.30` | `42.71` |
| **Selected Ensemble (`aspect_96x160`, 1-ch)** | **`0.7567`** | **`0.7488`** | **`85.81%`** | **`0.0515 → 0.0177`** | **`38.14`** | **`59.04`** |

**Conclusion:** Padding `ResNet18` to `224 × 224` improves single-model Macro-F1 (`+0.73%` on test) at `~2.9×` higher CPU inference cost, whereas the **3-model Soft Voting Ensemble at `aspect_96x160`** achieves a much larger accuracy and Macro-F1 gain (`0.7488` vs `0.7062`) while preserving fast CPU inference (`38.14 ms`).

### 6.4 Regularization & Overfitting Ablation Study (Validation Only)

Because `v1` validation loss rose in late epochs due to logit overconfidence, two controlled regularization ablations were evaluated on `EfficientNet-B0` strictly on the validation split (`artifacts/02_training/regularization_ablation.md`):

| Variant | Recipe Summary | Val Macro-F1 | Val Acc | Val Loss | Calibrated Val ECE | Calibrated Val Brier |
|---|---|---:|---:|---:|---:|---:|
| **`v1` (Retained)** | Geometric augs + `wd=1e-4` + `dropout=0.25` + Temperature Scaling | **`0.7372`** | **`85.01%`** | `1.4187` | **`0.0278`** | **`0.2368`** |
| `v2` (Jitter + Mixup) | Adds thermal brightness/contrast jitter (`±12%`) + `Mixup (α=0.2)` + `LS=0.08` + `wd=1e-2` | `0.7074` | `83.04%` | **`0.8957`** | — | — |
| `v3` (Physics-Preserving) | Geometric augs only + `LS=0.05` + `wd=1e-3` + `dropout=0.30` + `EMA` + `Cosine` | `0.7364` | `84.88%` | `0.9277` | `0.0684` | `0.2488` |

**Takeaway:** Radiometric jitter and Mixup degraded thermal discrimination (`-3.0%` F1) by distorting physical temperature contrast. Physics-preserving regularization (`v3`) lowered `Val Loss` by `-35%` and matched `v1` F1 (`0.7364`), but label smoothing slightly degraded calibrated ECE (`0.0684` vs `0.0278`). Consequently, `v1 + Temperature Scaling + Soft Voting Ensemble` remains the empirically optimal production choice.

---

## 7. Explainability (`HiResCAM`), Reliability Gates & Live Verification

Implemented in `thermal_inference.py` and verified end-to-end via `demo_test_inference.py` (artifact: `artifacts/05_live_demo/live_demo_summary.md`):

1. **HiResCAM Visual Explanations:**
   - Computes element-wise gradient × activation maps ($\text{ReLU}(\sum_c A_c \odot \nabla_{A_c} y_k)$) on the primary model's final spatial convolutional layer without Global-Average-Pooling distortion.
   - Extracts connected high-attention regions (`#1`, `#2`, `#3`) and renders both an Inferno heatmap overlay and a side-by-side comparison panel (`Original | HiResCAM Overlay`).
   - Full CPU end-to-end latency (3-model calibrated ensemble + HiResCAM + PNG rendering): **`~88 ms/image`**.
2. **Layer-1 Input Sanity & Domain Suitability Gate (Verified):**
   - **Corrupt / non-image payloads:** `REJECTED` (`InvalidThermalImageError`)
   - **Blank / uniform images (`pixel std < 3.0`):** `REJECTED`
   - **Under-resolution images (`< 16 × 16`) & extreme aspect ratios (`> 4:1`):** `REJECTED`
   - **Colorful visible-light RGB / non-PV photos (high saturation `mean_sat > 0.35`) or oversized resolutions:** Emits explicit domain warnings and automatically forces `review_flag = True`.
3. **Layer-2 Uncertainty & Ensemble-Disagreement Gate (Verified on 12 One-Per-Class Unseen Test Images):**
   - Triggers `review_flag = True` whenever calibrated confidence `< 0.65`, normalized Shannon entropy `> 0.60`, ensemble total-variation disagreement `> 0.30`, or input warnings exist.
   - Across 12 unseen test images (1 per class), the Ensemble achieved `9 / 12` (`75.0%`) exact matches; **100% of unflagged (`review_flag=False`) predictions were correct (`4/4`, confidence `89.5%–99.8%`)**, and **100% of misclassifications (`3/3`) were automatically caught and flagged (`review_flag=True`)** for qualified human inspection.
4. **Structured AI Inspection Note:**
   - Generated strictly from validated model outputs, clearly labelled `ai_generated: true` and `requires_inspector_approval: true`, never fabricating unpredicted defects or temperature/wattage measurements.

---

## 8. Key Findings & Takeaways

- **Transfer Learning vs. From-Scratch Baseline:** Pretrained models (`0.6989–0.7157` single-model Test Macro-F1) dramatically outperformed the from-scratch `CompactThermalCNN` baseline (`0.5304`), confirming that adapted pretrained visual features transfer strongly to low-resolution `24 × 40` thermal PV imagery.
- **Efficiency Advantage of Compact Modern Backbones:** `EfficientNet-B0`, `DenseNet121`, and `MobileNetV3-Large` outperformed heavier `ResNet18/34` models on generalization while using significantly fewer parameters.
- **Rare-Class Handling:** Smoothed, capped inverse-frequency weights enabled strong detection on severely underrepresented critical faults (`Diode-Multi` F1 = `0.9057`, `Hot-Spot` F1 = `0.7397`), while `Soiling` (`0.4286`) remains the most visually subtle anomaly at `24 × 40` resolution.
- **Calibration Impact:** Temperature Scaling consistently reduced `ECE` from `~0.09–0.12` down to `~0.012–0.018`, ensuring probabilities presented to technicians reflect true empirical likelihoods rather than overconfident raw logits.

---

## 9. Repository & Artifacts Map

```text
thermal/model/
├── THERMAL_MODEL_DOCUMENTATION.md          # This full technical report
├── README.md                               # Quick-start commands & workflow
├── requirements.txt                        # Python ML dependencies
├── download_data.py                        # Dataset fetch & integrity verification
├── thermal_augmentations.py                # Aspect-preserving ResizeAndPad + train augmentations
├── thermal_dataset.py                      # Dataset loader, train-only stats & capped weights
├── thermal_models.py                       # 6 architectures, 1-ch conv adaptation, HiResCAM targets
├── train_thermal.py                        # Unified training & validation benchmark runner
├── calibrate_and_select.py                 # Temperature Scaling, CPU latency & Soft Voting selection
├── evaluate_thermal.py                     # Held-out test evaluator & report/plot generator
├── thermal_inference.py                    # Production ThermalPredictor + HiResCAM + safety gates
├── demo_test_inference.py                  # Live 12-class + edge-case verification script
└── artifacts/
    ├── README.md                           # Artifacts directory index
    ├── thermal_config.json                 # Frozen production inference configuration
    ├── 01_data_verification/               # 19,972-image audit & preprocessing/weights records
    ├── 02_training/                        # Curves, histories, val benchmarks & 96x160 vs 224x224 study
    ├── 03_calibration_and_selection/       # Temperature Scaling & Soft Voting selection reports
    ├── 04_test_evaluation/                 # Confusion matrices, reliability diagrams, test metrics
    └── 05_live_demo/                       # Live 12-class test report, safety checks & HiResCAM panels
```
