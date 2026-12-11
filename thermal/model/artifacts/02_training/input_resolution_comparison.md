# Input Resolution Comparison: `aspect_96x160` vs `pad_224x224`

Both pipelines preserve the native `24×40` (`3:5`) aspect ratio using documented **Bicubic** interpolation with **zero geometric distortion** (`pad_224x224` adds symmetric zero-padding to match ResNet18's native ImageNet spatial dimensions).

| Configuration | Val Macro-F1 | Test Macro-F1 | Test Acc | Test ECE (Raw -> Cal) | CPU (ms) | Train Time (min) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ResNet18` (`aspect_96x160`, 1-ch) | 0.7149 | 0.6989 | 0.8288 | 0.1039 -> 0.0131 | 7.37 | 9.0 | 42.71 |
| `ResNet18` (`pad_224x224`, 1-ch) | 0.7314 | 0.7062 | 0.8291 | 0.0908 -> 0.0126 | 21.30 | 26.6 | 42.71 |
| **Selected Ensemble (`aspect_96x160`, 1-ch)** | **0.7567** | **0.7488** | **0.8581** | **0.0515 -> 0.0177** | **38.14** | — | **59.04** |

## Key Takeaway
- Padding to `224×224` improves single `ResNet18` performance (`Val F1: 0.7149 -> 0.7314`, `Test F1: 0.6989 -> 0.7062`), confirming that ImageNet receptive fields align better at `224×224`, at the cost of **~2.9× higher CPU latency** and **~3.0× longer training**.
- Meanwhile, the **3-model Soft Voting Ensemble at `aspect_96x160`** (`EfficientNet-B0 + DenseNet121 + MobileNetV3-Large`) still substantially outperforms `ResNet18 (224×224)` (`Test Macro-F1: 0.7488` vs `0.7062`) while keeping CPU inference fast (`38.1 ms`).
