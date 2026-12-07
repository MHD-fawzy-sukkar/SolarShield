# SolarShield EL dataset handoff

Fawzy prepares the EL data. Mohammad trains the four-class model, Lana evaluates it on the frozen test split, and Obada integrates the verified inference function. The EL model expects an individual solar-cell image from an electroluminescence capture.

## Start a baseline run

The cell-level baseline is ready for developing and trying the training pipeline while the module-level protocol is being decided. It uses 1,828 training, 397 validation and 399 test cells. Use training and validation for this work. Reserve the final test results for the approved split.

Check out the updated branch and run the following after [setting up the dependencies and ELPV images](#windows-setup). The explicit similarity review selects the cell-level baseline even if a local module map is present.

```powershell
.\.venv\Scripts\python.exe el/prepare_elpv.py --similarity-review el/similarity_groups.csv
```

From the project root, load the three splits and the loss in the training code.

```python
from pathlib import Path

from el.elpv_dataset import create_training_setup

prepared = Path("../SolarShield_EL_Prepared")
images = Path("elpv-dataset/src/elpv_dataset/data")
train_loader, val_loader, test_loader, criterion = create_training_setup(prepared, images)
```

The setup uses four class weights calculated directly from `train.csv`. Use `criterion(logits, labels)` with the four-output ResNet18. On a GPU, move the model, batches and criterion to the same device. Use validation macro-F1 to choose a checkpoint. If the approved split changes membership, start final training from the original pretrained weights and select a new checkpoint on the approved validation split.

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

Use the baseline command above, or open `el/EL.ipynb` in JupyterLab. Run the optional similarity audit after generating the splits.

```powershell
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

## Module-held-out evaluation

For the supervisor's protocol, obtain a verified CSV with headers `image_path,module_id`. Use the image paths from ELPV's `labels.csv` and one stable ID per source module. The map must cover every retained cell. The public ELPV release provides cell type and defect probability, and the authors' Jülich archive mirrors the same dataset. [Official ELPV archive](https://doi.org/10.26165/JUELICH-DATA/GCBNMA)

```powershell
.\.venv\Scripts\python.exe el/prepare_elpv.py --require-module-split --module-map path/to/module_ids.csv --output ../SolarShield_EL_Module_Prepared
```

Preparation also detects `module_ids.csv` next to `labels.csv`. In module mode each module belongs to one split. The seeded selection targets a 70/15/15 distribution of cells and balances the label and cell-type mix as closely as the available groups allow. Each split must contain all four classes. The split CSVs include `module_id`, and the metadata records the map checksum and module counts. Keep this version separate from the cell-level baseline and freeze its test split before comparing runs. Without a map, `--require-module-split` stops with a clear error.

## Training and inference contract

- Image paths in the generated CSVs are relative to the dataset root. The metadata records the split sizes, class counts and weights for that run. Fetch the images separately under the [ELPV dataset license](https://github.com/zae-bayern/elpv-dataset/blob/93e82ae507c36b3f2c8227eade8b792fcbefcca6/LICENSE).
- Baseline input is 224 × 224, grayscale replicated to three channels, with bilinear resize and ImageNet normalization. Horizontal/vertical flips and quarter turns are training-only. Use the same `dataset.py` and `img_size` in training, evaluation and deployment.
- `create_training_setup` uses weights `N_train / (4 × class_count)` from the selected training CSV, including after a split change. The baseline has 1,047 / 207 / 74 / 500 training examples by class ID. To compare balanced sampling, use `balance="weighted_sampler"` for a train-only sampler and unweighted loss. Validation and test retain their original distribution for either method.
- Select the checkpoint by validation macro-F1. The proposed EL target is macro-F1 above 0.75 on module-held-out test data. Report accuracy, macro-F1, per-class precision and recall, the confusion matrix and class support. Fit calibration on validation predictions if the app displays confidence, and evaluate calibration on held-out predictions.
- `preprocess_el_image` produces `[1, 3, H, W]` and matches validation/test preprocessing. The API should require an individual EL cell image, reject invalid or unsupported uploads, and warn when a capture setup is outside the validated range. Select any review threshold on validation data and check it on images from separate modules or capture setups.
