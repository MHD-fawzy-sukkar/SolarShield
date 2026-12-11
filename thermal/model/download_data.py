"""Download and verify the RaptorMaps InfraredSolarModules dataset for SolarShield.

Downloads 2020-02-14_InfraredSolarModules.zip into thermal/data/raw/ and verifies
that every image referenced by thermal/data/processed/{train,validation,test}.csv
exists, is readable, and records its mode (L vs RGB) and native resolution.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

from PIL import Image

DATASET_URL = (
    "https://github.com/RaptorMaps/InfraredSolarModules/raw/master/"
    "2020-02-14_InfraredSolarModules.zip"
)

THERMAL_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = THERMAL_DIR / "data" / "processed"
RAW_DIR = THERMAL_DIR / "data" / "raw"
ARTIFACTS_DATA_DIR = MODEL_DIR / "artifacts" / "01_data_verification"


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = min(block_num * block_size, total_size)
    pct = downloaded / total_size * 100
    mb_done = downloaded / (1024 * 1024)
    mb_tot = total_size / (1024 * 1024)
    print(f"\rDownloading InfraredSolarModules: {mb_done:6.1f} / {mb_tot:6.1f} MB ({pct:5.1f}%)", end="", flush=True)


def find_images_root(raw_dir: Path) -> Path | None:
    """Locate the directory containing images/*.jpg inside raw_dir."""
    candidates = [
        raw_dir / "InfraredSolarModules",
        raw_dir,
    ]
    for cand in candidates:
        if (cand / "images").is_dir():
            return cand
    for p in raw_dir.rglob("images"):
        if p.is_dir() and any(p.glob("*.jpg")):
            return p.parent
    return None


def download_and_extract(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = find_images_root(raw_dir)
    if existing is not None and not force:
        print(f"Found existing extracted dataset at: {existing}")
        return existing

    zip_path = raw_dir / "InfraredSolarModules.zip"
    if not zip_path.is_file() or force:
        print(f"Fetching {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, zip_path, reporthook=_progress_hook)
        print()

    print(f"Extracting {zip_path.name} to {raw_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)

    # Clean up macOS resource forks if present in zip
    macosx_dir = raw_dir / "__MACOSX"
    if macosx_dir.exists():
        shutil.rmtree(macosx_dir, ignore_errors=True)

    root = find_images_root(raw_dir)
    if root is None:
        raise FileNotFoundError(f"Could not find 'images/' directory after extracting into {raw_dir}")
    print(f"Extracted dataset root: {root}")
    return root


def verify_splits(data_root: Path, processed_dir: Path = PROCESSED_DIR, sample_check_all: bool = True) -> dict:
    """Verify all CSV splits against extracted images and summarize image properties."""
    summary: dict = {"data_root": str(data_root), "splits": {}}
    modes = Counter()
    sizes = Counter()
    missing = []
    corrupt = []

    for split in ("train", "validation", "test"):
        csv_path = processed_dir / f"{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split CSV: {csv_path}")

        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        class_counts = Counter(r["anomaly_class"] for r in rows)
        split_missing = 0
        for idx, row in enumerate(rows):
            img_path = data_root / row["image_filepath"]
            if not img_path.is_file():
                split_missing += 1
                if len(missing) < 20:
                    missing.append(str(img_path))
                continue
            if sample_check_all or idx < 500:
                try:
                    with Image.open(img_path) as img:
                        modes[img.mode] += 1
                        sizes[f"{img.width}x{img.height}"] += 1
                except Exception as err:
                    corrupt.append((str(img_path), str(err)))

        summary["splits"][split] = {
            "num_samples": len(rows),
            "missing": split_missing,
            "class_counts": dict(sorted(class_counts.items())),
        }

    summary["image_modes"] = dict(modes)
    summary["image_sizes_WxH"] = dict(sizes)
    summary["total_missing"] = sum(v["missing"] for v in summary["splits"].values())
    summary["total_corrupt"] = len(corrupt)
    summary["sample_missing"] = missing
    summary["sample_corrupt"] = corrupt[:10]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify InfraredSolarModules dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract.")
    args = parser.parse_args()

    root = download_and_extract(args.raw_dir, force=args.force)
    report = verify_splits(root, args.processed_dir)

    ARTIFACTS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    json_out = ARTIFACTS_DATA_DIR / "dataset_verification_report.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Thermal Dataset Verification Report",
        "",
        f"- **Data Root:** `{report['data_root']}`",
        f"- **Image Modes:** `{report['image_modes']}`",
        f"- **Image Dimensions (W×H):** `{report['image_sizes_WxH']}`",
        f"- **Missing / Corrupt:** `{report['total_missing']}` / `{report['total_corrupt']}`",
        "",
        "## Split Distribution (12 Classes)",
        "",
        "| Class | Train | Validation | Test | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    all_classes = sorted(report["splits"]["train"]["class_counts"].keys())
    for cls in all_classes:
        tr = report["splits"]["train"]["class_counts"].get(cls, 0)
        va = report["splits"]["validation"]["class_counts"].get(cls, 0)
        te = report["splits"]["test"]["class_counts"].get(cls, 0)
        md_lines.append(f"| {cls} | {tr} | {va} | {te} | {tr + va + te} |")
    tr_tot = report["splits"]["train"]["num_samples"]
    va_tot = report["splits"]["validation"]["num_samples"]
    te_tot = report["splits"]["test"]["num_samples"]
    md_lines.append(f"| **Total** | **{tr_tot}** | **{va_tot}** | **{te_tot}** | **{tr_tot + va_tot + te_tot}** |")
    md_out = ARTIFACTS_DATA_DIR / "dataset_verification_summary.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved verification artifacts -> {ARTIFACTS_DATA_DIR}")
    if report["total_missing"] > 0 or report["total_corrupt"] > 0:
        raise SystemExit(
            f"Verification failed: {report['total_missing']} missing, {report['total_corrupt']} corrupt."
        )
    print("Dataset verification PASSED: all split images exist and are readable.")


if __name__ == "__main__":
    main()
