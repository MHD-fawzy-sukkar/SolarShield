# SolarShield — AI-Powered Solar Panel Inspection Platform

**SolarShield** is an AI-assisted screening platform for photovoltaic (PV) equipment developed by **Team Mentalists** (AI Course Capstone Project). It combines calibrated deep-learning classifiers, visual explainability (**HiResCAM**), strict input-suitability & uncertainty safety gates, and an interactive full-stack inspection workbench (**FastAPI + PostgreSQL + React / TypeScript / Tailwind CSS + Docker**).

> **Clinical / Operational Disclaimer:** SolarShield is designed to help PV technicians and trainees screen inspection images and prioritize cases for qualified review. All outputs are calibrated screening probabilities—never certainty—and every AI-drafted note requires review and approval by a qualified PV inspector.

---

## Team preview

[Start the Docker app](#docker-preview) to use **Thermal Inspection** and **EL Cell Inspection**. Git includes the three thermal checkpoints and four EL Model 5 checkpoints. The benchmark page displays recorded thermal test results. Check the live status of each predictor in the sidebar.

### EL cell inspection

Model 5 combines two Swin-T and two DINOv3-small checkpoints. Upload a single grayscale EL cell, ideally 300 × 300 pixels. The three screening classes are No Defect (0), Suspected Defect (1/3 and 2/3), and Confirmed Defect (1). Grad-CAM++ highlights regions that influenced the prediction.

On 401 cells from seven held-out modules, the model achieved 74.81% accuracy and 0.6906 macro F1, below the 0.75 target. Suspected Defect had the lowest F1 (0.3784). See the [EL evaluation](el/testing/README.md).

### Thermal benchmark

| Metric | Result (Held-Out Test Set, `2,996` Images) | Project Target |
|---|---:|---:|
| **Evaluated Model** | **Soft Voting Ensemble** (`EfficientNet-B0 + DenseNet121 + MobileNetV3-Large`) | — |
| **Test Macro F1-Score** | **`0.7488`** | `≥ 0.7000` |
| **Test Accuracy** | **`85.81%`** | — |
| **Calibrated ECE** | **`0.0177`** *(reduced from `0.0515` raw)* | Calibrated (`Temperature Scaling`) |
| **Test Brier Score** | **`0.2116`** | — |
| **CPU Inference Latency** | **`38.14 ms`** / image *(`~88 ms` end-to-end incl. HiResCAM)* | Fast CPU deployment |
| **Combined Model Footprint** | **`59.04 MB`** | Compact footprint |

---

## 1. Repository Architecture

```text
SolarShield/
├── README.md                              # Project overview, methodology & verified results
├── docker-compose.yml                     # Full stack: PostgreSQL 16 + FastAPI + React/Nginx
├── el/
│   ├── model/                             # EL runtime and four Model 5 checkpoints
│   ├── models/                            # Training experiments
│   └── testing/                           # Held-out predictions and reports
├── thermal/
│   ├── scripts/                           # Dataset preparation and validation
│   ├── data/processed/                    # Stratified 70/15/15 splits (train, validation, test)
│   └── model/
│       ├── THERMAL_MODEL_DOCUMENTATION.md # Full technical report & experimental methodology
│       ├── download_data.py               # Dataset verification (19,972 images)
│       ├── thermal_augmentations.py       # Aspect-preserving ResizeAndPad (96×160 & 224×224)
│       ├── thermal_dataset.py             # Train-only normalization stats & capped class weights
│       ├── thermal_models.py              # 6 architectures + 1-ch conv adaptation + HiResCAM targets
│       ├── train_thermal.py               # Unified fair training & validation benchmark runner
│       ├── calibrate_and_select.py        # Temperature Scaling, CPU latency & Soft Voting selection
│       ├── evaluate_thermal.py            # Single-pass held-out test evaluator & plot generator
│       ├── thermal_inference.py           # Production ThermalPredictor + HiResCAM + safety gates
│       ├── demo_test_inference.py         # Live 12-class + invalid/out-of-domain verification
│       └── artifacts/                     # Complete documented reports, curves, CMs & HiResCAM panels
├── backend/
│   ├── Dockerfile                         # FastAPI production container
│   ├── requirements.txt
│   └── app/
│       ├── main.py                        # REST API endpoints (/inspect, /inspections, /genai, /benchmarks)
│       ├── database.py                    # SQLAlchemy ORM (PostgreSQL + local SQLite fallback)
│       ├── schemas.py                     # Strict Pydantic v2 request/response schemas
│       ├── services.py                    # Model loaders, held-out demo samples, benchmark reader
│       └── genai_service.py               # BYOK GenAI note generator (xAI Grok, Groq, Gemini, OpenAI)
└── frontend/
    ├── Dockerfile                         # Multi-stage Vite build + Nginx reverse proxy
    ├── nginx.conf
    └── src/
        ├── pages/                         # ThermalInspectPage, ElInspectPage, HistoryPage, BenchmarksPage
        └── components/                    # Sidebar, UploadZone, ResultsPanel, GenAISettingsModal
```

---

## 2. Thermal Inspection Model — Action Plan & Methodology

Full technical details are documented in [thermal/model/THERMAL_MODEL_DOCUMENTATION.md](thermal/model/THERMAL_MODEL_DOCUMENTATION.md) and indexed in [thermal/model/artifacts/README.md](thermal/model/artifacts/README.md).

### 2.1 Dataset Verification & Leakage Prevention
- **Dataset:** RaptorMaps `InfraredSolarModules` (`12` classes: `No-Anomaly` + `11` real-world thermal fault categories).
- **Integrity Audit (`download_data.py`):** Verified all **`19,972`** split images — **`0` missing, `0` corrupt**, **`100%` single-channel grayscale (`L`)**, **`100%` native `24 × 40` (`W × H`)**.
- **Stratified Splits:** `13,980` Train (`70%`) / `2,996` Validation (`15%`) / `2,996` Held-Out Test (`15%`).
- **Strict Split Isolation:** Normalization statistics (`mean = [0.619383]`, `std = [0.154371]`), inverse-frequency class weights, and mild geometric augmentations (`HorizontalFlip`, `VerticalFlip`, `±10°` rotation) are computed and applied strictly on the **training split only**. Validation and test distributions remain untouched.

### 2.2 Aspect-Ratio-Preserving Preprocessing & Class Imbalance
- **`ResizeAndPad` (Bicubic Interpolation, Zero Distortion):**
  - Primary pipeline **`aspect_96x160`**: exact `4×` scaling preserving the native `3:5` (`24×40`) aspect ratio.
  - Comparison pipeline **`pad_224x224`**: scales the longer side to `224` and symmetrically zero-pads to `224×224` to align with ImageNet receptive fields without distorting module geometry.
- **Class Imbalance (`50.07%` `No-Anomaly` vs. `0.87%` `Diode-Multi`):** Handled via smoothed, capped inverse-frequency weights in **Weighted Cross-Entropy Loss** ($w_c = \text{clip}((N / (K \cdot n_c))^{0.75},\; 0.25,\; 10.0)$), ranging from `0.2606` to `5.4322`.

### 2.3 Architectures Benchmarked (Identical Splits & Conditions)
1. **`EfficientNet-B0`** *(pretrained ImageNet, first conv adapted to 1-channel by averaging RGB kernel weights)*
2. **`DenseNet121`** *(pretrained ImageNet, 1-channel adapted)*
3. **`MobileNetV3-Large`** *(pretrained ImageNet, 1-channel adapted)*
4. **`ResNet18`** *(pretrained ImageNet, 1-channel adapted — benchmarked at both `96×160` and `224×224`)*
5. **`ResNet34`** *(pretrained ImageNet, 1-channel adapted)*
6. **`CompactThermalCNN`** *(custom 4-block baseline trained from scratch with `BatchNorm2d` and `LeakyReLU(0.01)` to prevent dying neurons under weighted loss)*

**Training Protocol:** `AdamW`, `ReduceLROnPlateau` monitoring Validation Macro-F1, gradient clipping (`max_norm=2.0`), `Early Stopping`, fixed seed (`42`), and best-checkpoint selection strictly by **Validation Macro-F1**.

### 2.4 Calibration, Regularization Ablation & Soft Voting Ensemble (Validation Only)
- **Temperature Scaling** fitted strictly on validation logits reduced `ECE` by **`3×`–`8×`** across all models.
- **Regularization Ablation Study (`v1` vs `v2` vs `v3` on `EfficientNet-B0`):** Controlled validation ablations ([regularization_ablation.md](thermal/model/artifacts/02_training/regularization_ablation.md)) demonstrated that radiometric brightness/contrast jitter and Mixup harm thermal physics (`-3.0%` Macro-F1), while physics-preserving `Label Smoothing (0.05) + EMA + Cosine` cut validation loss by `-35%` (`1.42 → 0.93`) at the same Macro-F1 (`0.7364`) but yielded softer calibration (`ECE 0.0684` vs `0.0278`). Thus `v1 + Temperature Scaling` was empirically retained.
- **Soft Voting Ensemble** search over calibrated models selected **`EfficientNet-B0 + DenseNet121 + MobileNetV3-Large`** (Val Macro-F1 `0.7567`, Val Accuracy `86.88%`, ensemble-calibrated Val ECE `0.0165`).

---

## 3. Verified Held-Out Test Results (`2,996` Unseen Images)

### 3.1 Multi-Architecture & Ensemble Benchmark

| Model | Test Accuracy | Test Macro-F1 | Test ECE (Raw → Cal) | Test Brier | CPU (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **`Ensemble (EfficientNet-B0 + DenseNet121 + MobileNetV3)`** | **`85.81%`** | **`0.7488`** | **`0.0515 → 0.0177`** | **`0.2116`** | **`38.14`** | **`59.04`** |
| `densenet121` | `83.45%` | `0.7157` | `0.1071 → 0.0152` | `0.2484` | `21.51` | `27.13` |
| `resnet34` | `82.44%` | `0.7055` | `0.1084 → 0.0119` | `0.2612` | `14.13` | `81.33` |
| `mobilenet_v3_large` | `83.11%` | `0.7044` | `0.1244 → 0.0186` | `0.2509` | `7.90` | `16.28` |
| `efficientnet_b0` | `83.41%` | `0.7044` | `0.1085 → 0.0165` | `0.2455` | `8.73` | `15.63` |
| `resnet18` (`aspect_96x160`) | `82.88%` | `0.6989` | `0.1039 → 0.0131` | `0.2470` | `7.37` | `42.71` |
| `resnet18` (`pad_224x224`) | `82.91%` | `0.7062` | `0.0908 → 0.0126` | `0.2458` | `21.30` | `42.71` |
| `compact_cnn` *(from-scratch baseline)* | `68.39%` | `0.5304` | `0.0943 → 0.0404` | `0.4395` | `5.68` | `2.37` |

### 3.2 Per-Class Held-Out Performance (Deployed Ensemble)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Diode` | `0.9688` | `0.9644` | **`0.9666`** | 225 |
| `No-Anomaly` | `0.9452` | `0.9767` | **`0.9607`** | 1,500 |
| `Diode-Multi` *(rarest class)* | `0.9231` | `0.8889` | **`0.9057`** | 27 |
| `Offline-Module` | `0.8505` | `0.7398` | **`0.7913`** | 123 |
| `Shadowing` | `0.7744` | `0.8089` | **`0.7913`** | 157 |
| `Vegetation` | `0.7500` | `0.7592` | **`0.7546`** | 245 |
| `Hot-Spot` *(rare)* | `0.7500` | `0.7297` | **`0.7397`** | 37 |
| `Cracking` | `0.7949` | `0.6643` | **`0.7237`** | 140 |
| `Cell` | `0.6949` | `0.7270` | **`0.7106`** | 282 |
| `Hot-Spot-Multi` *(rare)* | `0.6410` | `0.6757` | **`0.6579`** | 37 |
| `Cell-Multi` | `0.6037` | `0.5130` | **`0.5546`** | 193 |
| `Soiling` *(rare & subtle)* | `0.4615` | `0.4000` | **`0.4286`** | 30 |

### 3.3 Evaluation Plots & HiResCAM Visual Attribution

![Model Benchmark Comparison](thermal/model/artifacts/04_test_evaluation/aspect_96x160_ch1/benchmark_comparison.png)

| Confusion Matrix (Soft Voting Ensemble) | Reliability Diagram (Calibration) |
|---|---|
| ![Confusion Matrix](thermal/model/artifacts/04_test_evaluation/aspect_96x160_ch1/confusion_matrix_ensemble.png) | ![Reliability Diagram](thermal/model/artifacts/04_test_evaluation/aspect_96x160_ch1/reliability_diagram_ensemble.png) |

**Sample HiResCAM Explanations on Held-Out Test Images (Original | Attention Overlay):**

| Bypass Diode (`Diode`) | Multi-Diode (`Diode-Multi`) | Hot-Spot (`Hot-Spot`) | Healthy (`No-Anomaly`) |
|---|---|---|---|
| ![Diode HiResCAM](thermal/model/artifacts/05_live_demo/hirescam_panels/Diode_1304.png) | ![Diode-Multi HiResCAM](thermal/model/artifacts/05_live_demo/hirescam_panels/Diode-Multi_829.png) | ![Hot-Spot HiResCAM](thermal/model/artifacts/05_live_demo/hirescam_panels/Hot-Spot_6767.png) | ![Healthy HiResCAM](thermal/model/artifacts/05_live_demo/hirescam_panels/No-Anomaly_18343.png) |

---

## 4. Full-Stack Web Application

### Features Implemented
- **Separate Inspection Modes:** Each inspection screen activates when its predictor loads at backend startup.
- **Shared Inspection Results Workbench:**
  - Calibrated class probability distribution bars, entropy ratio, ensemble disagreement, and CPU latency telemetry.
  - **Layer-1 Input Sanity & Domain Gate:** Rejects corrupt, blank, under-resolution (`<16×16`), or extreme-aspect files (`422`); emits warnings and forces `review_flag = True` on out-of-domain / high-saturation visible RGB photos.
  - **Layer-2 Uncertainty Review Gate:** Automatically flags low-confidence, high-entropy, or high-disagreement predictions for qualified inspector verification.
  - **Interactive HiResCAM Viewer:** Switch between `Side-by-Side`, `Overlay`, and `Original` views alongside detected bounding-box focus regions (`#1`, `#2`, `#3`).
  - **BYOK GenAI Inspection Note Drafting:** Users can supply their own API key (**xAI Grok**, **Groq**, **Google Gemini**, **OpenAI**, or any OpenAI-compatible endpoint) stored only in browser `sessionStorage`. Only validated JSON model outputs are sent under a strict Pydantic schema forbidding fabricated temperatures or power-loss figures.
  - **Qualified Inspector Sign-Off Workflow:** Inspectors can record `Approved`, `Needs On-Site Check`, or `Rejected` decisions with notes, persisted in **PostgreSQL** (`Inspection Log`) with JSON report export.
- **Live Model Benchmarks Dashboard:** Renders verified test metrics, per-class F1 scores, and resolution comparisons directly from `thermal/model/artifacts/`.

### REST API Endpoints (`FastAPI` — Swagger UI at `/docs`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model readiness & database engine status |
| `POST` | `/api/v1/inspect/thermal` | Run calibrated Thermal ensemble + HiResCAM + persist record |
| `POST` | `/api/v1/inspect/el` | Run EL cell classifier |
| `GET` | `/api/v1/samples/thermal` | List curated held-out verification & out-of-domain samples |
| `POST` | `/api/v1/samples/thermal/{sample_id}/inspect` | Screen a curated verification sample |
| `GET` | `/api/v1/inspections` | Filterable inspection history log |
| `GET` | `/api/v1/inspections/{id}` | Retrieve full inspection details & HiResCAM visuals |
| `PATCH` | `/api/v1/inspections/{id}/review` | Save qualified inspector sign-off & notes |
| `POST` | `/api/v1/inspections/{id}/generate-note` | Draft structured GenAI note using user-supplied API key (BYOK) |
| `GET` | `/api/v1/benchmarks/thermal` | Serve verified evaluation artifacts |

---

## 5. Quick Start

### Docker preview

With Git and Docker Compose v2 installed, start a fresh checkout:

```bash
git clone --branch integration/final --single-branch https://github.com/MHD-fawzy-sukkar/SolarShield.git
cd SolarShield
docker compose up -d --build --wait
```

For an existing checkout on this branch, run the last command from the repository root. The initial build downloads CPU PyTorch and the application dependencies.

1. Open [SolarShield](http://127.0.0.1:3010) and choose **EL Cell Inspection**. [Health](http://127.0.0.1:3010/health) should report `el_model_ready: true`, `thermal_model_ready: true` and `database_engine: postgresql`.
2. Download [cell1566.png](https://raw.githubusercontent.com/zae-bayern/elpv-dataset/93e82ae507c36b3f2c8227eade8b792fcbefcca6/src/elpv_dataset/data/images/cell1566.png) and [cell0421.png](https://raw.githubusercontent.com/zae-bayern/elpv-dataset/93e82ae507c36b3f2c8227eade8b792fcbefcca6/src/elpv_dataset/data/images/cell0421.png) from ELPV. Run each separately. Expect No Defect (about 92%) and Confirmed Defect (about 95%), respectively.
3. Open **Visual Attribution** to inspect the overlay, then reopen both records in **Inspection Log**.

[API docs](http://127.0.0.1:8010/docs) are available on port 8010. Override the host ports with `SOLARSHIELD_WEB_PORT` and `SOLARSHIELD_API_PORT`. PostgreSQL uses an internal network and the persistent `pgdata` volume. Run `docker compose down` to stop the stack while retaining records.

### Verify thermal inspection

The backend loads these files alongside `thermal_config.json` in `thermal/model/artifacts/`:

- `efficientnet_b0.pt`
- `densenet121.pt`
- `mobilenet_v3_large.pt`

Compose mounts that directory read-only. If you already ran the EL-only preview, run `git pull --ff-only` on `integration/final`, then `docker compose restart backend` and refresh the page after startup. If a model stays offline, check `docker compose logs backend`.

Upload grayscale thermal module crops on **Thermal Inspection**. The [recorded demo](thermal/model/artifacts/05_live_demo/live_demo_summary.md) includes 18343.jpg (No-Anomaly, 99.38%) and 1304.jpg (Diode, 99.50%). To populate the optional built-in thermal samples, run `python thermal/model/download_data.py` with the thermal dependencies installed and reload the page.

### Local development
1. **Install Python dependencies & start Backend (`port 8000`):**
```bash
pip install -r thermal/model/requirements.txt -r backend/requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
2. **Start Frontend (`port 5173`):**
```bash
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5173`.

---

## 6. Reproducing the Thermal Model Pipeline
```bash
# 1. Download & verify InfraredSolarModules images against stratified splits
python thermal/model/download_data.py

# 2. Train all 6 architectures under identical splits and conditions
python thermal/model/train_thermal.py --models all --input-mode aspect_96x160 --in-channels 1 --epochs 35

# 3. Calibrate (Temperature Scaling on validation), benchmark CPU latency, & select Ensemble
python thermal/model/calibrate_and_select.py --run-dir thermal/model/runs/aspect_96x160_ch1

# 4. Run single held-out test evaluation & generate all report artifacts
python thermal/model/evaluate_thermal.py --run-dir thermal/model/runs/aspect_96x160_ch1
```
