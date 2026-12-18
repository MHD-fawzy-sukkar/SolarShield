"""Dataset loader, training-set normalization statistics, and capped class weights."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from download_data import PROCESSED_DIR, RAW_DIR, find_images_root

# Canonical deterministic class ordering (12 classes in InfraredSolarModules)
THERMAL_CLASSES: list[str] = [
    "No-Anomaly",
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Diode",
    "Diode-Multi",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Offline-Module",
    "Shadowing",
    "Soiling",
    "Vegetation",
]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(THERMAL_CLASSES)}
NUM_CLASSES: int = len(THERMAL_CLASSES)


def load_split_records(csv_path: Path) -> list[dict]:
    """Read a thermal split CSV and validate class labels."""
    records: list[dict] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label_name = row["anomaly_class"].strip()
            if label_name not in CLASS_TO_IDX:
                raise ValueError(f"Unknown anomaly_class '{label_name}' in {csv_path}")
            records.append({
                "image_id": row["image_id"],
                "image_filepath": row["image_filepath"],
                "anomaly_class": label_name,
                "label": CLASS_TO_IDX[label_name],
            })
    return records


def resolve_data_root(raw_dir: Path = RAW_DIR) -> Path:
    root = find_images_root(raw_dir)
    if root is None:
        raise FileNotFoundError(
            f"InfraredSolarModules images not found under {raw_dir}. "
            "Run `python thermal/model/download_data.py` first."
        )
    return root


class ThermalSolarDataset(Dataset):
    """PyTorch Dataset for InfraredSolarModules thermal images (with optional RAM preloading)."""

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        transform: Callable | None = None,
        in_channels: int = 1,
        preload: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform
        self.in_channels = int(in_channels)
        if self.in_channels not in (1, 3):
            raise ValueError(f"in_channels must be 1 or 3, got {in_channels}")
        self.records = load_split_records(self.csv_path)
        self.mode = "L" if self.in_channels == 1 else "RGB"
        self._cached_images: list[np.ndarray] | None = None
        if preload:
            self._cached_images = []
            for rec in self.records:
                with Image.open(self.data_root / rec["image_filepath"]) as img:
                    self._cached_images.append(np.asarray(img.convert(self.mode), dtype=np.uint8))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        if self._cached_images is not None:
            img = Image.fromarray(self._cached_images[idx], mode=self.mode)
        else:
            img_path = self.data_root / rec["image_filepath"]
            with Image.open(img_path) as raw:
                img = raw.convert(self.mode)
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[None, :, :]
            else:
                arr = arr.transpose(2, 0, 1)
            tensor = torch.from_numpy(arr)
        return tensor, rec["label"]


def compute_train_normalization_stats(
    train_csv: Path = PROCESSED_DIR / "train.csv",
    data_root: Path | None = None,
    in_channels: int = 1,
) -> tuple[list[float], list[float]]:
    """Compute exact per-channel mean and std using the training split ONLY."""
    if data_root is None:
        data_root = resolve_data_root()
    records = load_split_records(train_csv)
    mode = "L" if in_channels == 1 else "RGB"

    channel_sum = np.zeros(in_channels, dtype=np.float64)
    channel_sq_sum = np.zeros(in_channels, dtype=np.float64)
    pixel_count = 0

    for rec in records:
        with Image.open(data_root / rec["image_filepath"]) as img:
            arr = np.asarray(img.convert(mode), dtype=np.float64) / 255.0
        if arr.ndim == 2:
            arr = arr[:, :, None]
        channel_sum += arr.sum(axis=(0, 1))
        channel_sq_sum += (arr ** 2).sum(axis=(0, 1))
        pixel_count += arr.shape[0] * arr.shape[1]

    mean = channel_sum / pixel_count
    var = np.maximum(channel_sq_sum / pixel_count - mean ** 2, 1e-12)
    std = np.sqrt(var)
    return [round(float(x), 6) for x in mean], [round(float(x), 6) for x in std]


def compute_capped_class_weights(
    train_csv: Path = PROCESSED_DIR / "train.csv",
    max_weight: float = 10.0,
    power: float = 1.0,
) -> torch.Tensor:
    """Compute inverse-frequency class weights on training split only, capped for stability.

    w_c = (N / (K * count_c)) ** power, then clipped to [0.25, max_weight]
    and normalized so the mean weight across classes is ~1.0 (while respecting the cap).
    """
    records = load_split_records(train_csv)
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for rec in records:
        counts[rec["label"]] += 1.0

    if np.any(counts == 0):
        raise ValueError("One or more classes have 0 samples in the training split.")

    total = counts.sum()
    raw_weights = (total / (NUM_CLASSES * counts)) ** power
    capped = np.clip(raw_weights, 0.25, max_weight)
    return torch.tensor(capped, dtype=torch.float32)
