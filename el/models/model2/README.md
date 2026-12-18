# EL Model 2 — Physics-Guided `el_3ch` & Ordinal Hybrid Loss

> **Status:** Intermediate 4-class iteration. See **[EL Models Overview](../README.md)**, **[`el/models/model5`](../model5/README.md)** for our final selected model, and **[Full 5-Model Documentation](../docs/EL_MODELS_DOCUMENTATION.md)** for complete analysis.

Upgraded V1 to `300×300` resolution (with `swin_t` at `224×224`), physics-guided **`el_3ch`** channels (`[Gray, CLAHE, Sobel]`), crack-preserving `el_gentle` augmentations, **`OrdinalHybridLoss`**, an auxiliary `mono/poly` crystal head, `ModelEMA`, `vgg19_bn`, and OOF-guarded calibration.

## Validation Results

| Model | Img Size | Best Ep | Val Macro F1 | Val Acc | Mono F1 | Poly F1 | Per-Class F1 `[0, 1/3, 2/3, 1]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`swin_t`** | `224` | `24` | **`0.6198`** | `76.47%` | `0.4865` | `0.6464` | `[0.8421, 0.5246, 0.2449, 0.8677]` |
| `resnet18` | `300` | `30` | `0.5955` | `76.23%` | `0.4395` | `0.6239` | `[0.8270, 0.4715, 0.2143, 0.8691]` |
| `vgg19_bn` | `300` | `40` | `0.5952` | `78.43%` | `0.5032` | `0.6315` | `[0.8531, 0.4737, 0.2000, 0.8542]` |
| `densenet121` | `300` | `10` | `0.5931` | `76.96%` | `0.4649` | `0.6285` | `[0.8319, 0.5766, 0.1053, 0.8586]` |
| `convnext_tiny` | `300` | `34` | `0.5887` | `77.94%` | `0.4714` | `0.6110` | `[0.8490, 0.4314, 0.1935, 0.8808]` |

![Model 2 Validation Comparison](artifacts/plots/model_comparison.png)

## Takeaway
- Boosted all CNN backbones by `+0.04` to `+0.06` Macro F1 and improved exported `swin_t` calibration (`ECE = 0.0498`), though overfitting persisted after ~epoch 24 and Class `2/3` remained low (`0.2449`).
