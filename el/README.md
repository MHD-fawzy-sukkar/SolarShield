# SolarShield EL dataset handoff

Fawzy prepares the EL data. Mohammad trains the four-class model, Lana evaluates it on the frozen test split, and Obada integrates the verified inference function. The EL model expects an individual solar-cell image from an electroluminescence capture.

## Windows setup

Run from the SolarShield project root with Python 3.11. The local environment uses the matched CPU builds of PyTorch and torchvision.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r el/requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip check
```

The audited data are from [the official ELPV repository](https://github.com/zae-bayern/elpv-dataset/tree/93e82ae507c36b3f2c8227eade8b792fcbefcca6). For an empty checkout, fetch that revision once.

```powershell
git clone https://github.com/zae-bayern/elpv-dataset.git elpv-dataset
git -C elpv-dataset checkout 93e82ae507c36b3f2c8227eade8b792fcbefcca6
```

Prepare the data with the CLI, or open `el/EL.ipynb` in JupyterLab from the environment and run all cells.

```powershell
.\.venv\Scripts\python.exe el/prepare_elpv.py
.\.venv\Scripts\python.exe el/audit_elpv_similarity.py
.\.venv\Scripts\python.exe -m jupyterlab
```

The prepared files go to `SolarShield_EL_Prepared/` next to the project folder. If you choose another directory with `prepare_elpv.py --output`, pass the same path to `audit_elpv_similarity.py --splits-dir`. Both scripts accept `--dataset-root` for the directory containing `labels.csv` and `images/`. In Colab, use its CUDA-enabled PyTorch and torchvision pair. Run the preparation script from this checkout, or copy the prepared folder and point the loader at the downloaded ELPV images.

## Data and splits

- The official dataset has 2,624 individual cell images from 44 modules. All files decoded as 8-bit grayscale PNG at 300 × 300 in the audited revision. Examples per class in ID order are 1,508, 295, 106 and 715. There are 1,074 mono and 1,550 poly cells.
- IDs 0, 1, 2 and 3 map to the dataset's annotation levels 0, 1/3, 2/3 and 1. The middle two are uncertain annotations. Keep them for the four-class objective and review their errors individually.
- Preparation validates image decoding, expected format, approved label values and cell types. It logs all exclusions, consolidates consistent exact duplicates, and excludes all copies in pixel-identical groups with conflicting annotations. It excludes constant images. The audited official revision had zero excluded rows.
- Preparation starts from the seed-42 split stratified by class and cell type, then keeps the connected pairs in `similarity_groups.csv` together. The final counts are 1,828 training, 397 validation and 399 test cells. The repository includes the 64 grouping decisions, so a fresh checkout reproduces the split. Use `--similarity-review` to supply an alternate reviewed CSV with the same columns.
- The audit flagged 153 pairs using dHash distance ≤ 4 and 32 × 32 thumbnail RMSE ≤ 4 intensity levels. The review selected 64 for grouping and kept the original annotations. The optional audit command writes `near_duplicate_candidates.csv` with the current split assignments.
- ELPV's public labels contain no module IDs. The review reduces overlap between suspected related images. Assessing performance on unseen modules still requires verified cell-to-module metadata or external EL data from separate modules.
- Some valid cells are very dark. For example, `cell1836.png` and `cell1896.png` have intensity ranges of 5–55 and 2–61 out of 255 and each has annotation level 1. Review cases such as these before introducing quality thresholds. Preserve them while validating whether contrast adjustment helps.

## Training and inference contract

- Use the three generated split CSVs and the weights in `dataset_metadata.json` together. Image paths are relative to the dataset root. Fetch the images separately under the [ELPV dataset license](https://github.com/zae-bayern/elpv-dataset/blob/93e82ae507c36b3f2c8227eade8b792fcbefcca6/LICENSE).
- Baseline input is 224 × 224, grayscale replicated to three channels, with bilinear resize and ImageNet normalization. Horizontal/vertical flips and quarter turns are training-only. Use the same `dataset.py` and `img_size` in training, evaluation and deployment.
- Start with weighted cross-entropy using the values in `recommended_class_weights` in class-ID order. Keep `use_weighted_sampler=False` for this run. Compare any alternative sampling or weighting on validation. Track macro-F1, per-class recall and the confusion matrix, with separate mono/poly metrics where sample counts support them. Freeze validation decisions before evaluating the test set.
- `preprocess_el_image` produces `[1, 3, H, W]` and matches validation/test preprocessing. The API should request an individual EL cell image and explain the difference between model confidence and the dataset’s defect-probability category. Use validation to select any review threshold and qualify it on images from separate modules or capture setups.

Run this from the project root after preparing the data to load the splits and loss for a four-output ResNet18.

```python
import json
from pathlib import Path

import torch

from el.elpv_dataset import create_dataloaders

prepared = Path("../SolarShield_EL_Prepared")
images = Path("elpv-dataset/src/elpv_dataset/data")
train_loader, val_loader, test_loader = create_dataloaders(prepared, images)

metadata = json.loads((prepared / "dataset_metadata.json").read_text(encoding="utf-8"))
class_weights = torch.tensor(metadata["recommended_class_weights"], dtype=torch.float32)
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
```

Move the model, batches and loss to the same device when training on a GPU. Use validation to choose the checkpoint and reserve the test loader for final evaluation.
