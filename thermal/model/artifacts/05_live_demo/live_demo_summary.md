# Live Thermal Inspection Demo Report (12 Held-Out Classes + Safety Gate)

## 1. Ensemble Predictions (1 Unseen Test Image per Class)

| Image ID | True Class | Predicted | Match | Confidence | Runner-Up | Review Flag | CPU (ms) |
|---:|---|---|:---:|---:|---|:---:|---:|
| `18343` | No-Anomaly | **No-Anomaly** | ✅ | 0.994 | Offline-Module (0.01) | No | 259.7 |
| `5974` | Cell | **Soiling** | ❌ | 0.548 | Cracking (0.21) | ⚠️ Yes | 85.6 |
| `3863` | Cell-Multi | **Cell-Multi** | ✅ | 0.714 | Cracking (0.18) | ⚠️ Yes | 87.3 |
| `7321` | Cracking | **Cell-Multi** | ❌ | 0.257 | Soiling (0.23) | ⚠️ Yes | 86.4 |
| `1304` | Diode | **Diode** | ✅ | 0.995 | No-Anomaly (0.00) | No | 90.4 |
| `829` | Diode-Multi | **Diode-Multi** | ✅ | 0.998 | Diode (0.00) | No | 88.3 |
| `6767` | Hot-Spot | **Hot-Spot** | ✅ | 0.633 | Hot-Spot-Multi (0.36) | ⚠️ Yes | 90.7 |
| `7988` | Hot-Spot-Multi | **Hot-Spot-Multi** | ✅ | 0.710 | Cracking (0.16) | ⚠️ Yes | 89.5 |
| `283` | Offline-Module | **Offline-Module** | ✅ | 0.690 | No-Anomaly (0.20) | ⚠️ Yes | 112.4 |
| `2696` | Shadowing | **Shadowing** | ✅ | 0.895 | No-Anomaly (0.04) | No | 90.7 |
| `8252` | Soiling | **Soiling** | ✅ | 0.336 | Cracking (0.22) | ⚠️ Yes | 91.2 |
| `9052` | Vegetation | **Cell** | ❌ | 0.560 | Vegetation (0.41) | ⚠️ Yes | 84.0 |

## 2. Layer-1 Input Sanity & Domain Gate

| Test Case | Outcome | Details |
|---|---|---|
| Corrupt / Non-image bytes | `REJECTED` | Could not decode uploaded image: cannot identify image file <_io.BytesIO object at 0x00000215E4F23BF0> |
| Blank uniform image (24x40) | `REJECTED` | Image appears blank or nearly uniform (pixel std=0.00). |
| Tiny image (8x8) | `REJECTED` | Image resolution 8x8 is too small (minimum 16x16). |
| Colorful RGB photo (400x300, non-thermal) | `WARNED_AND_FLAGGED` | High color saturation detected (mean_sat=0.93). If this is a visible-light RGB photo or non-PV image rather than a grayscale/thermal module crop, results may be unreliable. |
