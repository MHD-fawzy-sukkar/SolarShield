# EL Model 3 — Domain Randomization, Partial Freezing & 5-Fold CV

> **Status:** Experimental anti-overfitting trial. See **[EL Models Overview](../README.md)**, **[`el/models/model5`](../model5/README.md)** for our final selected model, and **[Full 5-Model Documentation](../docs/EL_MODELS_DOCUMENTATION.md)** for complete analysis.

Tested aggressive anti-overfitting defenses across 7 backbones (`vgg19_bn`, `efficientnet_b0`, `swin_t`, `resnet18`, `densenet121`, `resnet50`, `convnext_tiny`) using `el_clean_3ch`, heavy `el_domain_rand` (blur, jitter, random erasing), partial backbone freezing, `0.5` dropout, `OrdinalFocalLoss`, and 5-fold module CV.

## Validation & CV Results

| Model | Val Macro F1 | Val Acc | Per-Class F1 `[0, 1/3, 2/3, 1]` | Size |
| :--- | :---: | :---: | :--- | :---: |
| **`vgg19_bn`** | **`0.5235`** | `76.23%` | `[0.8267, 0.1867, 0.2222, 0.8586]` | `76.52 MB` |
| `efficientnet_b0` | `0.4863` | `73.53%` | `[0.8069, 0.1905, 0.1111, 0.8367]` | `15.61 MB` |
| `swin_t` | `0.4688` | `75.74%` | `[0.8286, 0.0571, 0.1250, 0.8643]` | `105.28 MB` |
| `resnet18` | `0.4681` | `72.79%` | `[0.8031, 0.1266, 0.1250, 0.8177]` | `42.73 MB` |
| `densenet121` | `0.4660` | `73.53%` | `[0.8097, 0.1471, 0.1176, 0.7897]` | `27.14 MB` |
| `resnet50` | `0.4245` | `72.30%` | `[0.7964, 0.0000, 0.1250, 0.7766]` | `90.03 MB` |
| `convnext_tiny` | `0.4107` | `74.75%` | `[0.8185, 0.0000, 0.0000, 0.8242]` | `106.21 MB` |

- **5-Fold 37-Module CV (`vgg19_bn`):** Mean fold F1 `0.4488`, OOF Macro F1 **`0.4542`**.

![Model 3 Validation Comparison](artifacts/plots/model_comparison.png)

## Takeaway
- Heavy blur and `RandomErasing` erased thin hairline cracks, collapsing intermediate defect detection (`1/3` and `2/3`) and showing that subtle debiasing works better than heavy visual distortion.
