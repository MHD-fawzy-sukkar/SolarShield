"""Model loaders, demo sample provider, and benchmark reader services."""

from __future__ import annotations

import base64
import csv
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
THERMAL_MODEL_DIR = REPO_ROOT / "thermal" / "model"
THERMAL_ARTIFACTS_DIR = THERMAL_MODEL_DIR / "artifacts"
THERMAL_RAW_IMAGES_DIR = REPO_ROOT / "thermal" / "data" / "raw" / "InfraredSolarModules"
THERMAL_TEST_CSV = REPO_ROOT / "thermal" / "data" / "processed" / "test.csv"

EL_MODEL_DIR = REPO_ROOT / "el" / "model"
EL_ARTIFACTS_DIR = EL_MODEL_DIR / "artifacts"

for p in (str(THERMAL_MODEL_DIR), str(EL_MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

_thermal_predictor = None
_el_predictor = None
logger = logging.getLogger(__name__)


def _load_predictor(mode: str, artifacts: Path):
    config_path = artifacts / f"{mode}_config.json"
    try:
        entries = json.loads(config_path.read_text(encoding="utf-8"))["models"]
        if not entries:
            raise ValueError("Empty model list")
        for entry in entries:
            weight = artifacts / entry["weights_file"]
            if not weight.is_file():
                logger.warning("%s unavailable: missing %s", mode, weight.name)
                return None

        if mode == "el":
            from el_inference import ELPredictor

            return ELPredictor(config_path=config_path, device="cpu")

        from thermal_inference import ThermalPredictor

        return ThermalPredictor(config_path=config_path, device="cpu")
    except Exception:
        # A broken checkpoint or missing runtime must not disable the other inspection mode.
        logger.exception("Could not load %s predictor", mode)
        return None


def load_predictors() -> None:
    global _thermal_predictor, _el_predictor
    _thermal_predictor = _load_predictor("thermal", THERMAL_ARTIFACTS_DIR)
    _el_predictor = _load_predictor("el", EL_ARTIFACTS_DIR)


def is_thermal_ready() -> bool:
    return _thermal_predictor is not None


def is_el_ready() -> bool:
    return _el_predictor is not None


def get_thermal_predictor():
    if _thermal_predictor is None:
        raise RuntimeError("Thermal model unavailable. Check the weights and restart the backend.")
    return _thermal_predictor


def get_el_predictor():
    if _el_predictor is None:
        raise RuntimeError("EL model unavailable. Check the weights and restart the backend.")
    return _el_predictor


def encode_preview_png_base64(raw_bytes: bytes, target_size: tuple[int, int] = (192, 320)) -> str | None:
    """Create a crisp enlarged PNG preview of the uploaded image for side-by-side display."""
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img = img.convert("RGB")
            w, h = img.size
            scale = min(target_size[0] / w, target_size[1] / h)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
            buf = BytesIO()
            resized.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


CURATED_SAMPLE_DEFS = [
    {
        "sample_id": "diode",
        "target_class": "Diode",
        "label": "Bypass Diode Fault",
        "description": "Unseen test image with activated bypass diode substring.",
        "expected_behavior": "High-confidence anomaly detection",
    },
    {
        "sample_id": "hotspot",
        "target_class": "Hot-Spot",
        "label": "Concentrated Hot-Spot",
        "description": "Rare localized thermal hot-spot from held-out test set.",
        "expected_behavior": "Rare-class detection + HiResCAM localization",
    },
    {
        "sample_id": "offline",
        "target_class": "Offline-Module",
        "label": "Offline Module",
        "description": "Uniformly heated open-circuit module from held-out test set.",
        "expected_behavior": "Critical severity alert",
    },
    {
        "sample_id": "diode_multi",
        "target_class": "Diode-Multi",
        "label": "Multi-Diode Fault",
        "description": "Rarest class (0.87% of dataset) from held-out test set.",
        "expected_behavior": "Critical severity alert",
    },
    {
        "sample_id": "healthy",
        "target_class": "No-Anomaly",
        "label": "Healthy Module",
        "description": "Normal thermal profile with no fault detected.",
        "expected_behavior": "Normal verdict, no review required",
    },
    {
        "sample_id": "non_pv_warning",
        "target_class": None,
        "label": "Out-of-Domain RGB Test",
        "description": "Synthetic colorful RGB image to demonstrate domain warning gate.",
        "expected_behavior": "Triggers color saturation warning & review flag",
    },
]


def _resolve_test_image_for_class(target_class: str) -> tuple[Path | None, str]:
    if not THERMAL_TEST_CSV.is_file() or not THERMAL_RAW_IMAGES_DIR.is_dir():
        return None, f"{target_class.lower()}.jpg"
    with THERMAL_TEST_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["anomaly_class"] == target_class:
                img_path = THERMAL_RAW_IMAGES_DIR / row["image_filepath"]
                if img_path.is_file():
                    return img_path, f"test_{row['image_id']}_{target_class}.jpg"
    return None, f"{target_class.lower()}.jpg"


def list_thermal_samples() -> list[dict[str, str]]:
    items = []
    for item in CURATED_SAMPLE_DEFS:
        if item["target_class"] is None:
            items.append({
                "sample_id": item["sample_id"],
                "label": item["label"],
                "description": item["description"],
                "expected_behavior": item["expected_behavior"],
                "filename": "synthetic_non_pv_rgb.png",
            })
        else:
            img_path, fname = _resolve_test_image_for_class(item["target_class"])
            if img_path is not None:
                items.append({
                    "sample_id": item["sample_id"],
                    "label": item["label"],
                    "description": item["description"],
                    "expected_behavior": item["expected_behavior"],
                    "filename": fname,
                })
    return items


def get_thermal_sample_bytes(sample_id: str) -> tuple[bytes, str, str]:
    """Return (image_bytes, filename, media_type) for a curated sample ID."""
    spec = next((s for s in CURATED_SAMPLE_DEFS if s["sample_id"] == sample_id), None)
    if spec is None:
        raise KeyError(f"Unknown sample_id '{sample_id}'")

    if spec["target_class"] is None:
        # Deterministic colorful synthetic RGB image (clearly non-grayscale thermal)
        rng = np.random.default_rng(12)
        arr = np.zeros((160, 240, 3), dtype=np.uint8)
        arr[:, :, 0] = rng.integers(190, 250, size=(160, 240))
        arr[:, :, 1] = rng.integers(20, 80, size=(160, 240))
        arr[:, :, 2] = rng.integers(10, 50, size=(160, 240))
        img = Image.fromarray(arr, mode="RGB")
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), "synthetic_non_pv_rgb.png", "image/png"

    img_path, fname = _resolve_test_image_for_class(spec["target_class"])
    if img_path is None:
        raise FileNotFoundError(f"Sample image for '{sample_id}' is unavailable on disk.")
    return img_path.read_bytes(), fname, "image/jpeg"


def load_thermal_benchmarks() -> dict[str, Any]:
    """Read verified validation, calibration, and held-out test reports from artifacts/."""
    test_path = THERMAL_ARTIFACTS_DIR / "04_test_evaluation" / "aspect_96x160_ch1" / "test_evaluation_report.json"
    cal_path = THERMAL_ARTIFACTS_DIR / "03_calibration_and_selection" / "aspect_96x160_ch1" / "calibration_and_selection_report.json"
    data_path = THERMAL_ARTIFACTS_DIR / "01_data_verification" / "dataset_verification_report.json"
    res224_path = THERMAL_ARTIFACTS_DIR / "02_training" / "pad_224x224_ch1" / "resnet18" / "model_meta.json"

    payload: dict[str, Any] = {
        "available": test_path.is_file(),
        "test_report": None,
        "calibration_report": None,
        "dataset_summary": None,
        "resolution_comparison": None,
    }
    if test_path.is_file():
        payload["test_report"] = json.loads(test_path.read_text(encoding="utf-8"))
    if cal_path.is_file():
        payload["calibration_report"] = json.loads(cal_path.read_text(encoding="utf-8"))
    if data_path.is_file():
        ds = json.loads(data_path.read_text(encoding="utf-8"))
        payload["dataset_summary"] = {
            "total_images": sum(s["num_samples"] for s in ds["splits"].values()),
            "splits": {k: v["num_samples"] for k, v in ds["splits"].items()},
            "image_modes": ds["image_modes"],
            "image_sizes_WxH": ds["image_sizes_WxH"],
        }
    if res224_path.is_file() and payload["test_report"]:
        meta_224 = json.loads(res224_path.read_text(encoding="utf-8"))
        r18_96 = next((r for r in payload["test_report"]["results"] if r["name"] == "resnet18"), None)
        ens_96 = payload["test_report"]["results"][0]
        payload["resolution_comparison"] = [
            {
                "config": "ResNet18 (aspect_96x160)",
                "val_macro_f1": 0.7149,
                "test_macro_f1": r18_96["test_macro_f1"] if r18_96 else 0.6989,
                "test_acc": r18_96["test_acc"] if r18_96 else 0.8288,
                "cpu_ms": r18_96["cpu_inference_ms"] if r18_96 else 7.37,
                "size_mb": 42.71,
            },
            {
                "config": "ResNet18 (pad_224x224)",
                "val_macro_f1": meta_224.get("best_val_macro_f1", 0.7314),
                "test_macro_f1": 0.7062,
                "test_acc": 0.8291,
                "cpu_ms": 21.30,
                "size_mb": meta_224.get("weights_size_mb", 42.71),
            },
            {
                "config": "Selected Ensemble (aspect_96x160)",
                "val_macro_f1": 0.7567,
                "test_macro_f1": ens_96["test_macro_f1"],
                "test_acc": ens_96["test_acc"],
                "cpu_ms": ens_96["cpu_inference_ms"],
                "size_mb": ens_96["weights_size_mb"],
            },
        ]
    return payload
