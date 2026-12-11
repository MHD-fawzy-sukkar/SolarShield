# SolarShield — Thermal Inspection Model Pipeline

End-to-end training, calibration, benchmarking, held-out evaluation, and HiResCAM inference pipeline for the **InfraredSolarModules** (12-class) thermal PV dataset.

> **Full Technical Report & Verified Results:** See [THERMAL_MODEL_DOCUMENTATION.md](./THERMAL_MODEL_DOCUMENTATION.md) and the structured artifacts index in [artifacts/README.md](./artifacts/README.md).

## Models Compared (Identical Splits & Conditions)
1. `resnet18` (pretrained)
2. `resnet34` (pretrained)
3. `densenet121` (pretrained)
4. `efficientnet_b0` (pretrained)
5. `mobilenet_v3_large` (pretrained)
6. `compact_cnn` (lightweight baseline trained from scratch)
7. **Soft Voting Ensemble** (top-performing calibrated models selected on validation data)

## Input Pipelines
- `aspect_96x160` (default): Bicubic resize preserving the exact `24×40` (`3:5`) aspect ratio -> `96×160` (`W×H`).
- `pad_224x224`: Aspect-ratio-preserving bicubic resize + symmetric zero padding to `224×224` (zero distortion).

## Workflow Commands

### 1. Download & verify raw thermal images
```powershell
.venv\Scripts\python.exe thermal/model/download_data.py
```

### 2. Train all 6 models under identical splits
```powershell
.venv\Scripts\python.exe thermal/model/train_thermal.py --models all --input-mode aspect_96x160 --epochs 35
```
To also compare `224×224` padded input:
```powershell
.venv\Scripts\python.exe thermal/model/train_thermal.py --models resnet18 compact_cnn --input-mode pad_224x224 --epochs 35
```

### 3. Calibrate (Temperature Scaling on val), benchmark CPU latency, & select Soft Voting Ensemble
```powershell
.venv\Scripts\python.exe thermal/model/calibrate_and_select.py --run-dir thermal/model/runs/aspect_96x160_ch1
```
This exports `thermal/model/artifacts/thermal_config.json` and the selected frozen checkpoint(s).

### 4. Evaluate once on the held-out test set
```powershell
.venv\Scripts\python.exe thermal/model/evaluate_thermal.py --run-dir thermal/model/runs/aspect_96x160_ch1
```
