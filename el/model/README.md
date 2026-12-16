# SolarShield EL Inspection Model (Model 5 Deployment Package)

Self-contained inference package for **Model 5** (`2 x Swin-T + 2 x DINOv3-small`, 188.0 MB FP16) with calibrated probabilities, pure-PyTorch Grad-CAM++ crack localization, Layer-1 input rejection, and human-in-the-loop review flags.

## Folder Contents

- `el_inference.py` — `ELPredictor`, `predict_el()`, `InvalidELImageError`, pure-PyTorch Grad-CAM++ / HiResCAM visual explanations, and grounded offline inspection notes.
- `el_models.py` & `el_augmentations.py` — exact model architectures and Model 5 debiased 3-channel preprocessing (`8 px` trim, IQR normalization, denoised CLAHE).
- `demo_el_inference.py` — single-image CLI demo and `--self-test` verification script.
- `requirements.txt` — minimal runtime dependencies (no `pytorch-grad-cam` required).
- `artifacts/` — locked `el_config.json` and 4 FP16 CV checkpoints (`cv1`–`cv4`).

## Backend & Demo Integration (Already Compatible)

`backend/app/services.py` and `backend/app/main.py` already point to `el/model/artifacts/el_config.json` and call:

```python
predictor = ELPredictor(config_path=cfg_path, device="cpu")
prediction = predictor.predict(raw_bytes, include_xai=include_xai)
```

No changes to `services.py`, `main.py`, `schemas.py`, or `ResultsPanel.tsx` are required once this `el/model/` folder is present on the integration branch.

### Two Quick Integration Notes

1. **`backend/Dockerfile`:** Add `timm` and `opencv-python-headless` to the Python dependencies and copy `el/model`:

   ```dockerfile
   RUN pip install --no-cache-dir -r /app/backend/requirements.txt matplotlib timm opencv-python-headless
   COPY el/model /app/el/model
   ```

2. **`frontend/src/pages/ElInspectPage.tsx` (optional text update):** Update the subtitle/spec copy from `4 defect levels (0, 1/3, 2/3, 1)` to `3 screening classes: No Defect (0), Suspected (1/3–2/3), and Confirmed (1)` to match Model 5's deployed classes.

## Quick Verification

```bash
python el/model/demo_el_inference.py --self-test
python el/model/demo_el_inference.py path/to/cell.png --save-panel panel.png
```
