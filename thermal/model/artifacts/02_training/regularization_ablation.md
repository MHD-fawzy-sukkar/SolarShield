# Regularization & Overfitting Ablation Study (`EfficientNet-B0`, Validation Split Only)

During validation curve auditing of `aspect_96x160_ch1` (`v1`), pretrained models exhibited late-epoch validation loss growth (overconfidence / logit expansion) even while validation Macro-F1 continued improving. To evaluate whether stronger training-time regularization could improve generalization without sacrificing calibrated probability quality, two controlled ablation runs were tested on `EfficientNet-B0` using the identical stratified validation split (`2,996` images; held-out test set untouched).

## Controlled Comparison (Validation Only)

| Experiment | Regularization & Augmentation Recipe | Best Val Macro-F1 | Val Acc | Best Val Loss | Calibrated Val ECE | Calibrated Val Brier | Key Observation |
|---|---|---:|---:|---:|---:|---:|---|
| **`v1` (Selected)** | Mild geometric augs (`HFlip`, `VFlip`, `±10°`), `wd=1e-4`, `dropout=0.25`, `ReduceLROnPlateau` + post-hoc `Temperature Scaling` | **`0.7372`** | **`85.01%`** | `1.4187` | **`0.0278`** (`T=2.159`) | **`0.2368`** | Highest Macro-F1 and best post-calibration reliability (`ECE` & `Brier`). |
| `v2` (Heavy Aug + Mixup) | `RandomAffine`, `ThermalIntensityJitter (±12%)`, `Mixup (α=0.2, p=0.3)`, `LS=0.08`, `wd=1e-2`, `dropout=0.35`, `EMA`, `Cosine` | `0.7074` *(TTA: `0.7118`)* | `83.04%` *(TTA: `83.74%`)* | **`0.8957`** | — | — | Cut `Val Loss` by `-37%` and halved train-val gap, but radiometric intensity jitter & Mixup corrupted physical thermal contrast (`-3.0%` Macro-F1). |
| `v3` (Physics-Preserving Reg) | Geometric-only augs (no jitter, no Mixup), `LS=0.05`, `wd=1e-3`, `dropout=0.30`, `EMA (0.995)`, `Cosine`, `1-ep warmup` | `0.7364` *(TTA: `0.7344`)* | `84.88%` *(TTA: `85.35%`)* | `0.9277` *(TTA: `0.8956`)* | `0.0684` (`T=0.781`) | `0.2488` | Eliminated `Val Loss` growth (`-35%`) and matched `v1` Macro-F1, but label smoothing induced mild underconfidence (`ECE 0.0684` vs `0.0278`). |

## Engineering Conclusion
1. **Thermal Physics Constraint:** Intensity/contrast jitter and Mixup—while effective on natural RGB datasets—degrade thermal PV classification because pixel intensity encodes physical temperature differences (`No-Anomaly` vs. `Offline-Module`, `Cell` vs. `Hot-Spot`).
2. **Optimal Trade-Off:** Standard `v1` training with **post-hoc Temperature Scaling** + **Soft Voting Ensemble** (`EfficientNet-B0 + DenseNet121 + MobileNetV3-Large`) achieves both the strongest discriminative performance (`Val Macro-F1 = 0.7567`, `Test Macro-F1 = 0.7488`) and dramatically tighter calibration (`Test ECE = 0.0177`, `Brier = 0.2116`) than label-smoothed alternatives, and is therefore retained as the frozen production model.
3. **4-Way TTA Finding (Validation):** Evaluating the frozen `v1` ensemble with 4-way label-preserving dihedral flips (`orig`, `hflip`, `vflip`, `hvflip`) further lifted validation metrics to `Val Macro-F1 = 0.7591`, `Val Acc = 87.02%`, and `Val ECE = 0.0100` without retraining.
