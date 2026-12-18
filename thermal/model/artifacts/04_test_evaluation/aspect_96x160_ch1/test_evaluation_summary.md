# Thermal Model Held-Out Test Evaluation

- **Input Mode:** `aspect_96x160` | **Channels:** `1` | **Test Samples:** `2996`

| Model | Accuracy | Macro F1 | ECE (Raw -> Cal) | Brier | CPU (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Ensemble(efficientnet_b0+densenet121+mobilenet_v3_large) | 0.8581 | **0.7488** | 0.0515 -> 0.0177 | 0.2116 | 38.14 | 59.04 |
| densenet121 | 0.8345 | **0.7157** | 0.1071 -> 0.0152 | 0.2484 | 21.51 | 27.13 |
| resnet34 | 0.8244 | **0.7055** | 0.1084 -> 0.0119 | 0.2612 | 14.13 | 81.33 |
| mobilenet_v3_large | 0.8311 | **0.7044** | 0.1244 -> 0.0186 | 0.2509 | 7.90 | 16.28 |
| efficientnet_b0 | 0.8341 | **0.7044** | 0.1085 -> 0.0165 | 0.2455 | 8.73 | 15.63 |
| resnet18 | 0.8288 | **0.6989** | 0.1039 -> 0.0131 | 0.2470 | 7.37 | 42.71 |
| compact_cnn | 0.6839 | **0.5304** | 0.0943 -> 0.0404 | 0.4395 | 5.68 | 2.37 |
