# Thermal Calibration & Model Selection Report — `aspect_96x160_ch1`

- **Selected Deployment Mode:** `soft_voting_ensemble`
- **Selected Models:** `efficientnet_b0, densenet121, mobilenet_v3_large`

## Individual Models (Validation)

| Model | Val Macro-F1 | Val Acc | Temp (T) | ECE (Raw -> Cal) | Brier (Raw -> Cal) | CPU (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| efficientnet_b0 | **0.7372** | 0.8501 | 2.159 | 0.0923 -> 0.0278 | 0.2544 -> 0.2368 | 8.73 | 15.63 |
| densenet121 | **0.7303** | 0.8498 | 2.084 | 0.0919 -> 0.0129 | 0.2466 -> 0.2278 | 21.51 | 27.13 |
| mobilenet_v3_large | **0.7254** | 0.8431 | 2.961 | 0.1141 -> 0.0187 | 0.2729 -> 0.2408 | 7.90 | 16.28 |
| resnet18 | **0.7149** | 0.8395 | 1.985 | 0.0945 -> 0.0119 | 0.2573 -> 0.2358 | 7.37 | 42.71 |
| resnet34 | **0.7110** | 0.8388 | 2.083 | 0.0913 -> 0.0254 | 0.2587 -> 0.2423 | 14.13 | 81.33 |
| compact_cnn | **0.5447** | 0.6866 | 0.790 | 0.0982 -> 0.0333 | 0.4531 -> 0.4401 | 5.68 | 2.37 |

## Top Soft Voting Ensembles (Validation)

| Ensemble Members | Val Macro-F1 | Val Acc | T_ens | Val ECE (pre->cal) | Val Brier | CPU (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| efficientnet_b0 + densenet121 + mobilenet_v3_large | **0.7567** | 0.8688 | 0.825 | 0.0517 -> 0.0165 | 0.1977 | 38.14 | 59.04 |
| efficientnet_b0 + mobilenet_v3_large + resnet18 | **0.7562** | 0.8675 | 0.816 | 0.0532 -> 0.0073 | 0.1986 | 24.00 | 74.62 |
| efficientnet_b0 + mobilenet_v3_large + resnet34 | **0.7546** | 0.8678 | 0.808 | 0.0582 -> 0.0135 | 0.1992 | 30.76 | 113.24 |
| efficientnet_b0 + resnet18 + resnet34 | **0.7522** | 0.8665 | 0.811 | 0.0558 -> 0.0166 | 0.1986 | 30.23 | 139.67 |
| efficientnet_b0 + densenet121 + resnet18 | **0.7522** | 0.8661 | 0.823 | 0.0515 -> 0.0138 | 0.1956 | 37.61 | 85.47 |
