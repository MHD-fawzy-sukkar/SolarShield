"""Quick CLI demo and backend schema smoke test for SolarShield EL Model 5."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from el_inference import DEFAULT_CONFIG_PATH, ELPredictor, InvalidELImageError

REQUIRED_BACKEND_KEYS = {
    "inspection_mode",
    "deployment_mode",
    "models_used",
    "predicted_class_id",
    "predicted_class",
    "calibrated_confidence",
    "severity",
    "calibrated_probabilities",
    "entropy_ratio",
    "ensemble_disagreement",
    "review_flag",
    "review_reasons",
    "input_warnings",
    "image_metadata",
    "xai_method",
    "xai_model",
    "focus_regions",
    "attention_map_base64",
    "comparison_panel_base64",
    "ai_inspection_note",
    "inference_ms",
}


def run_self_test(predictor: ELPredictor) -> None:
    # 1. Layer-1 sanity gate checks
    bad_cases = [
        ("corrupt_bytes", b"not-a-valid-image"),
        ("blank_white", Image.new("L", (300, 300), color=255)),
        ("blank_small", Image.new("L", (16, 16), color=120)),
    ]
    rng = np.random.default_rng(7)
    rgb_arr = np.zeros((300, 300, 3), dtype=np.uint8)
    rgb_arr[:, :, 0] = rng.integers(190, 250, size=(300, 300))
    rgb_arr[:, :, 1] = rng.integers(20, 70, size=(300, 300))
    rgb_arr[:, :, 2] = rng.integers(10, 50, size=(300, 300))
    portrait = Image.fromarray(np.tile(np.linspace(40, 200, 24, dtype=np.uint8), (40, 1)))
    for image in (Image.fromarray(rgb_arr), portrait):
        result = predictor.predict(image, include_xai=False)
        assert result["input_warnings"] and result["review_flag"]
        print("[PASS] Atypical input returned a prediction with a warning.")

    for name, payload in bad_cases:
        try:
            predictor.predict(payload, include_xai=False)
            raise AssertionError(f"Expected InvalidELImageError for {name}")
        except InvalidELImageError as err:
            assert isinstance(err, ValueError)
            print(f"[PASS] Rejected {name}: {err}")

    # 2. Synthetic grayscale EL-like test image -> verify full backend JSON contract
    gray = np.full((300, 300), 175, dtype=np.float32)
    gray[:, 98:102] = 65
    gray[:, 198:202] = 65
    gray[135:155, 110:190] = 85
    gray += rng.normal(0, 4.0, size=(300, 300))
    buf = BytesIO()
    Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L").save(buf, format="PNG")

    res = predictor.predict(buf.getvalue(), include_xai=True)
    missing = sorted(REQUIRED_BACKEND_KEYS - set(res.keys()))
    assert not missing, f"Missing backend keys: {missing}"
    assert res["attention_map_base64"] and res["comparison_panel_base64"]
    note = res["ai_inspection_note"]
    for key in ("ai_generated", "requires_inspector_approval", "source", "severity", "plain_summary", "observations", "confidence_note", "recommended_actions", "disclaimer"):
        assert key in note, f"Missing note key: {key}"
    for reg in res["focus_regions"]:
        for rkey in ("id", "bbox_norm", "peak_attention", "mean_attention", "area_fraction"):
            assert rkey in reg, f"Missing focus_region key: {rkey}"

    print(
        f"[PASS] Schema check passed: {res['predicted_class']} "
        f"({res['calibrated_confidence']:.2%}, {res['xai_method']} via {res['xai_model']}, {res['inference_ms']:.1f} ms)"
    )


def main():
    parser = argparse.ArgumentParser(description="Run SolarShield EL Model 5 inference.")
    parser.add_argument("image_path", nargs="?", help="Path to a single grayscale EL cell image.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to el_config.json.")
    parser.add_argument("--save-panel", default=None, help="Optional output path for comparison panel PNG.")
    parser.add_argument("--no-xai", action="store_true", help="Disable Grad-CAM++ heatmap rendering.")
    parser.add_argument("--self-test", action="store_true", help="Run input sanity and schema verification.")
    args = parser.parse_args()

    predictor = ELPredictor(config_path=args.config, device="cpu")

    if args.self_test:
        run_self_test(predictor)
        return

    if not args.image_path:
        parser.error("Provide an image_path or run with --self-test.")

    res = predictor.predict(args.image_path, include_xai=not args.no_xai)
    if args.save_panel and res.get("comparison_panel_base64"):
        out_path = Path(args.save_panel)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(res["comparison_panel_base64"]))
        print(f"Saved Grad-CAM++ comparison panel to: {out_path}")

    summary = {k: v for k, v in res.items() if k not in {"attention_map_base64", "comparison_panel_base64"}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
