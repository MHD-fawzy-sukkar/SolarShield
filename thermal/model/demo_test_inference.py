"""Live end-to-end demo of the Thermal Inspection models on held-out test images + edge cases.

Tests:
  1. One unseen held-out test image from each of the 12 classes via ThermalPredictor
     (calibrated Soft Voting Ensemble + HiResCAM + review_flag + AI inspection note).
  2. Model-by-model vote comparison on the same 12 images (all 6 models vs Ensemble).
  3. Layer-1 Input Sanity & Suitability Gate on invalid / out-of-domain inputs
     (corrupt bytes, blank image, tiny image, colorful non-PV RGB image).

Saves full report + HiResCAM panels to thermal/model/artifacts/05_live_demo/.
"""

from __future__ import annotations

import base64
import csv
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from download_data import PROCESSED_DIR, RAW_DIR
from thermal_augmentations import get_thermal_eval_transform
from thermal_dataset import NUM_CLASSES, THERMAL_CLASSES, resolve_data_root
from thermal_inference import InvalidThermalImageError, ThermalPredictor
from thermal_models import ALL_MODELS, build_thermal_model

MODEL_DIR = Path(__file__).resolve().parent
DEMO_OUT_DIR = MODEL_DIR / "artifacts" / "05_live_demo"
RUN_DIR = MODEL_DIR / "runs" / "aspect_96x160_ch1"


def pick_one_per_class(test_csv: Path) -> list[dict]:
    """Deterministically pick the first unseen test sample for each of the 12 classes."""
    picked: dict[str, dict] = {}
    with test_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = row["anomaly_class"]
            if cls not in picked:
                picked[cls] = row
            if len(picked) == len(THERMAL_CLASSES):
                break
    return [picked[c] for c in THERMAL_CLASSES if c in picked]


def run_all_models_on_samples(samples: list[dict], data_root: Path) -> dict[str, list[tuple[str, float]]]:
    """Run all 6 trained individual models (calibrated) on the selected samples."""
    cal_report = json.loads(
        (MODEL_DIR / "artifacts" / "03_calibration_and_selection" / "aspect_96x160_ch1" / "calibration_and_selection_report.json")
        .read_text(encoding="utf-8")
    )
    exp_cfg = json.loads((RUN_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    eval_tf = get_thermal_eval_transform(exp_cfg["input_mode"], exp_cfg["norm_mean"], exp_cfg["norm_std"])

    tensors = []
    for row in samples:
        with Image.open(data_root / row["image_filepath"]) as img:
            tensors.append(eval_tf(img.convert("L")))
    batch = torch.stack(tensors, dim=0)

    preds_by_model: dict[str, list[tuple[str, float]]] = {}
    for m_info in cal_report["individual_models"]:
        name = m_info["model_name"]
        model = build_thermal_model(name, num_classes=NUM_CLASSES, in_channels=1, pretrained=False, dropout=m_info.get("dropout", 0.25))
        model.load_state_dict(torch.load(m_info["weights_path"], map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            logits = model(batch)
            probs = F.softmax(logits / float(m_info["temperature"]), dim=1).numpy()
        preds_by_model[name] = [
            (THERMAL_CLASSES[int(p.argmax())], float(p.max()))
            for p in probs
        ]
    return preds_by_model


def test_edge_cases(predictor: ThermalPredictor) -> list[dict]:
    """Verify Layer-1 input sanity gate & domain warnings on invalid / out-of-domain inputs."""
    results = []

    # 1. Corrupt non-image bytes
    try:
        predictor.predict(b"not an image at all - corrupted payload")
        results.append({"case": "Corrupt / Non-image bytes", "outcome": "UNEXPECTED_ACCEPT"})
    except InvalidThermalImageError as err:
        results.append({"case": "Corrupt / Non-image bytes", "outcome": "REJECTED", "detail": str(err)})

    # 2. Blank uniform grayscale image
    blank = Image.new("L", (24, 40), color=128)
    try:
        predictor.predict(blank)
        results.append({"case": "Blank uniform image (24x40)", "outcome": "UNEXPECTED_ACCEPT"})
    except InvalidThermalImageError as err:
        results.append({"case": "Blank uniform image (24x40)", "outcome": "REJECTED", "detail": str(err)})

    # 3. Tiny 8x8 image
    tiny = Image.fromarray(np.random.default_rng(0).integers(0, 255, (8, 8), dtype=np.uint8), mode="L")
    try:
        predictor.predict(tiny)
        results.append({"case": "Tiny image (8x8)", "outcome": "UNEXPECTED_ACCEPT"})
    except InvalidThermalImageError as err:
        results.append({"case": "Tiny image (8x8)", "outcome": "REJECTED", "detail": str(err)})

    # 4. High-saturation colorful RGB photo (simulates non-PV visible-light camera photo)
    rng = np.random.default_rng(7)
    rgb_arr = np.zeros((300, 400, 3), dtype=np.uint8)
    rgb_arr[:, :, 0] = rng.integers(180, 255, size=(300, 400))  # bright red/green vivid color
    rgb_arr[:, :, 1] = rng.integers(0, 60, size=(300, 400))
    rgb_arr[:, :, 2] = rng.integers(0, 40, size=(300, 400))
    non_pv_rgb = Image.fromarray(rgb_arr, mode="RGB")
    res = predictor.predict(non_pv_rgb, include_xai=False)
    results.append({
        "case": "Colorful RGB photo (400x300, non-thermal)",
        "outcome": "WARNED_AND_FLAGGED" if (res["input_warnings"] and res["review_flag"]) else "ACCEPTED",
        "review_flag": res["review_flag"],
        "warnings": res["input_warnings"],
        "review_reasons": res["review_reasons"],
    })

    return results


def main() -> None:
    DEMO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels_dir = DEMO_OUT_DIR / "hirescam_panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    data_root = resolve_data_root(RAW_DIR)
    samples = pick_one_per_class(PROCESSED_DIR / "test.csv")
    predictor = ThermalPredictor(device="cpu")

    print("=== 1. Live Soft Voting Ensemble Predictions on 12 Unseen Test Images (1 per Class) ===")
    print(f"{'ID':>6s} | {'True Class':15s} | {'Predicted':15s} | {'OK':^3s} | {'Conf':>6s} | {'Top-2':22s} | {'Rev':^3s} | {'CPU ms':>6s}")
    print("-" * 98)

    ensemble_rows = []
    correct_count = 0
    for row in samples:
        img_path = data_root / row["image_filepath"]
        res = predictor.predict(img_path, include_xai=True)
        ok = res["predicted_class"] == row["anomaly_class"]
        if ok:
            correct_count += 1

        top2 = list(res["calibrated_probabilities"].items())[:2]
        top2_str = f"{top2[1][0]} ({top2[1][1]:.2f})" if len(top2) > 1 else "-"

        panel_file = panels_dir / f"{row['anomaly_class']}_{row['image_id']}.png"
        panel_file.write_bytes(base64.b64decode(res["comparison_panel_base64"]))

        print(
            f"{row['image_id']:>6s} | {row['anomaly_class']:15s} | {res['predicted_class']:15s} | "
            f"{'YES' if ok else 'NO':^3s} | {res['calibrated_confidence']:6.3f} | {top2_str:22s} | "
            f"{'YES' if res['review_flag'] else 'no':^3s} | {res['inference_ms']:6.1f}"
        )

        ensemble_rows.append({
            "image_id": row["image_id"],
            "true_class": row["anomaly_class"],
            "predicted_class": res["predicted_class"],
            "correct": ok,
            "calibrated_confidence": res["calibrated_confidence"],
            "top2_class": top2[1][0] if len(top2) > 1 else None,
            "top2_prob": top2[1][1] if len(top2) > 1 else None,
            "entropy_ratio": res["entropy_ratio"],
            "ensemble_disagreement": res["ensemble_disagreement"],
            "review_flag": res["review_flag"],
            "review_reasons": res["review_reasons"],
            "severity": res["ai_inspection_note"]["severity"],
            "panel_file": str(panel_file.relative_to(DEMO_OUT_DIR)),
            "inference_ms": res["inference_ms"],
        })

    print(f"\nEnsemble accuracy on these 12 one-per-class samples: {correct_count}/{len(samples)} ({correct_count/len(samples)*100:.1f}%)")

    print("\n=== 2. Model-by-Model Comparison on the Same 12 Test Images ===")
    per_model = run_all_models_on_samples(samples, data_root)
    model_order = ["efficientnet_b0", "densenet121", "mobilenet_v3_large", "resnet18", "resnet34", "compact_cnn"]
    header = f"{'True Class':15s} | " + " | ".join(f"{m[:10]:10s}" for m in model_order) + " | Ensemble"
    print(header)
    print("-" * len(header))
    model_hits = {m: 0 for m in model_order}
    for idx, row in enumerate(samples):
        true_c = row["anomaly_class"]
        cells = []
        for m in model_order:
            p_cls, _ = per_model[m][idx]
            hit = p_cls == true_c
            if hit:
                model_hits[m] += 1
            cells.append(f"{'OK' if hit else p_cls[:10]:10s}")
        ens_ok = "OK" if ensemble_rows[idx]["correct"] else ensemble_rows[idx]["predicted_class"][:10]
        print(f"{true_c:15s} | " + " | ".join(cells) + f" | {ens_ok}")
    print("-" * len(header))
    totals = " | ".join(f"{model_hits[m]:2d}/12     " for m in model_order)
    print(f"{'Total Correct':15s} | {totals} | {correct_count}/12")

    print("\n=== 3. Safety & Input Validation Gate Tests ===")
    edge_results = test_edge_cases(predictor)
    for e in edge_results:
        detail = e.get("detail") or ("; ".join(e.get("warnings", [])))
        print(f"  [{e['outcome']:18s}] {e['case']} -> {detail}")

    # Save structured JSON + Markdown summary
    report = {
        "ensemble_samples": ensemble_rows,
        "per_model_hits_out_of_12": {**model_hits, "ensemble": correct_count},
        "edge_case_tests": edge_results,
    }
    (DEMO_OUT_DIR / "live_demo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Live Thermal Inspection Demo Report (12 Held-Out Classes + Safety Gate)",
        "",
        "## 1. Ensemble Predictions (1 Unseen Test Image per Class)",
        "",
        "| Image ID | True Class | Predicted | Match | Confidence | Runner-Up | Review Flag | CPU (ms) |",
        "|---:|---|---|:---:|---:|---|:---:|---:|",
    ]
    for r in ensemble_rows:
        md_lines.append(
            f"| `{r['image_id']}` | {r['true_class']} | **{r['predicted_class']}** | "
            f"{'✅' if r['correct'] else '❌'} | {r['calibrated_confidence']:.3f} | "
            f"{r['top2_class']} ({r['top2_prob']:.2f}) | {'⚠️ Yes' if r['review_flag'] else 'No'} | {r['inference_ms']:.1f} |"
        )
    md_lines.extend([
        "",
        "## 2. Layer-1 Input Sanity & Domain Gate",
        "",
        "| Test Case | Outcome | Details |",
        "|---|---|---|",
    ])
    for e in edge_results:
        detail = e.get("detail") or ("; ".join(e.get("warnings", [])))
        md_lines.append(f"| {e['case']} | `{e['outcome']}` | {detail} |")
    (DEMO_OUT_DIR / "live_demo_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved live demo artifacts & 12 HiResCAM panels -> {DEMO_OUT_DIR}")


if __name__ == "__main__":
    main()
