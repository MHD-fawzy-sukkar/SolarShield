"""Calibrate trained thermal models (Temperature Scaling on val only), benchmark CPU
latency & model size, search Soft Voting Ensembles, and freeze production artifacts.

Example:
  python thermal/model/calibrate_and_select.py --run-dir thermal/model/runs/aspect_96x160_ch1
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn.functional as F

from thermal_augmentations import get_target_hw
from thermal_dataset import NUM_CLASSES, THERMAL_CLASSES
from thermal_models import build_thermal_model

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = MODEL_DIR / "artifacts"


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) with equal-width confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error between one-hot labels and probabilities)."""
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on validation logits only."""
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    def nll_loss(log_temp: np.ndarray) -> float:
        temp = float(np.exp(log_temp[0]))
        loss = F.cross_entropy(logits_t / temp, labels_t)
        return float(loss.item())

    res = minimize(nll_loss, x0=np.array([0.0]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
    best_t = float(np.clip(np.exp(res.x[0]), 0.1, 10.0))
    return round(best_t, 5)


@torch.no_grad()
def benchmark_cpu_inference_ms(
    model_name: str,
    weights_path: Path,
    input_mode: str,
    in_channels: int,
    dropout: float,
    warmup: int = 10,
    runs: int = 50,
) -> float:
    """Measure single-image CPU inference latency in milliseconds."""
    model = build_thermal_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        in_channels=in_channels,
        pretrained=False,
        dropout=dropout,
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    h, w = get_target_hw(input_mode)
    dummy = torch.randn(1, in_channels, h, w)

    for _ in range(warmup):
        _ = model(dummy)

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
    return round(elapsed_ms, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate thermal models and select best individual & ensemble.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory produced by train_thermal.py")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--max-ensemble-size", type=int, default=3)
    parser.add_argument("--cpu-bench-runs", type=int, default=40)
    parser.add_argument("--deploy-mode", choices=["auto", "ensemble", "single"], default="auto")
    args = parser.parse_args()

    exp_cfg_path = args.run_dir / "experiment_config.json"
    if not exp_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {exp_cfg_path}. Run train_thermal.py first.")
    exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))

    # Discover trained models in run_dir
    model_entries: dict[str, dict] = {}
    for sub in sorted(args.run_dir.iterdir()):
        meta_file = sub / "model_meta.json"
        logits_file = sub / "val_logits.npz"
        weights_file = sub / "best_weights.pt"
        if not (sub.is_dir() and meta_file.is_file() and logits_file.is_file() and weights_file.is_file()):
            continue

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        npz = np.load(logits_file)
        logits = npz["logits"]
        labels = npz["labels"]

        raw_probs = softmax_np(logits, temperature=1.0)
        raw_ece = compute_ece(raw_probs, labels)
        raw_brier = compute_brier_score(raw_probs, labels)

        temp = fit_temperature_scaling(logits, labels)
        cal_probs = softmax_np(logits, temperature=temp)
        cal_ece = compute_ece(cal_probs, labels)
        cal_brier = compute_brier_score(cal_probs, labels)

        preds = cal_probs.argmax(axis=1)
        val_acc = float(accuracy_score(labels, preds))
        val_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))

        cpu_ms = benchmark_cpu_inference_ms(
            model_name=meta["model_name"],
            weights_path=weights_file,
            input_mode=meta["input_mode"],
            in_channels=meta["in_channels"],
            dropout=meta.get("dropout", 0.25),
            runs=args.cpu_bench_runs,
        )

        model_entries[meta["model_name"]] = {
            **meta,
            "weights_path": str(weights_file),
            "temperature": temp,
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "val_ece_before": round(raw_ece, 5),
            "val_ece_after": round(cal_ece, 5),
            "val_brier_before": round(raw_brier, 5),
            "val_brier_after": round(cal_brier, 5),
            "cpu_inference_ms": cpu_ms,
            "_cal_probs": cal_probs,
            "_labels": labels,
        }

    if not model_entries:
        raise RuntimeError(f"No trained models found in {args.run_dir}")

    ranked_single = sorted(model_entries.values(), key=lambda x: -x["val_macro_f1"])
    best_single = ranked_single[0]

    print("\n=== Individual Model Calibration & CPU Benchmark (Validation) ===")
    print(
        f"{'Model':20s} | {'Val F1':>7s} | {'Val Acc':>7s} | {'Temp':>6s} | "
        f"{'ECE(raw->cal)':>15s} | {'CPU ms':>7s} | {'Size MB':>7s}"
    )
    print("-" * 86)
    for m in ranked_single:
        print(
            f"{m['model_name']:20s} | {m['val_macro_f1']:7.4f} | {m['val_acc']:7.4f} | "
            f"{m['temperature']:6.3f} | {m['val_ece_before']:.4f} -> {m['val_ece_after']:.4f} | "
            f"{m['cpu_inference_ms']:7.2f} | {m['weights_size_mb']:7.2f}"
        )

    # Evaluate Soft Voting Ensembles (equal-weight average of calibrated probabilities)
    ensemble_candidates = []
    model_names = [m["model_name"] for m in ranked_single]
    ref_labels = best_single["_labels"]

    for k in range(2, min(args.max_ensemble_size, len(model_names)) + 1):
        for combo in combinations(model_names, k):
            avg_probs = np.mean([model_entries[name]["_cal_probs"] for name in combo], axis=0)
            ens_log_probs = np.log(np.clip(avg_probs, 1e-12, 1.0))
            ens_temp = fit_temperature_scaling(ens_log_probs, ref_labels)
            cal_ens_probs = softmax_np(ens_log_probs, temperature=ens_temp)
            preds = cal_ens_probs.argmax(axis=1)
            ens_f1 = float(f1_score(ref_labels, preds, average="macro", zero_division=0))
            ens_acc = float(accuracy_score(ref_labels, preds))
            ens_ece_raw = compute_ece(avg_probs, ref_labels)
            ens_ece = compute_ece(cal_ens_probs, ref_labels)
            ens_brier = compute_brier_score(cal_ens_probs, ref_labels)
            total_cpu_ms = round(sum(model_entries[name]["cpu_inference_ms"] for name in combo), 2)
            total_size_mb = round(sum(model_entries[name]["weights_size_mb"] for name in combo), 2)
            ensemble_candidates.append({
                "members": list(combo),
                "ensemble_temperature": ens_temp,
                "val_macro_f1": round(ens_f1, 5),
                "val_acc": round(ens_acc, 5),
                "val_ece_before_ens_temp": round(ens_ece_raw, 5),
                "val_ece": round(ens_ece, 5),
                "val_brier": round(ens_brier, 5),
                "total_cpu_inference_ms": total_cpu_ms,
                "total_size_mb": total_size_mb,
            })

    ensemble_candidates.sort(key=lambda x: (-x["val_macro_f1"], x["total_cpu_inference_ms"]))
    best_ensemble = ensemble_candidates[0] if ensemble_candidates else None

    if best_ensemble:
        print("\n=== Top Soft Voting Ensembles (Validation) ===")
        for cand in ensemble_candidates[:5]:
            print(
                f"{' + '.join(cand['members']):48s} | F1={cand['val_macro_f1']:.4f} | "
                f"Acc={cand['val_acc']:.4f} | T_ens={cand['ensemble_temperature']:.3f} | "
                f"ECE={cand['val_ece_before_ens_temp']:.4f}->{cand['val_ece']:.4f} | "
                f"CPU={cand['total_cpu_inference_ms']:.1f}ms"
            )

    # Decide deployed selection
    use_ensemble = False
    if args.deploy_mode == "ensemble" and best_ensemble is not None:
        use_ensemble = True
    elif args.deploy_mode == "auto" and best_ensemble is not None:
        # Prefer ensemble if it improves validation Macro-F1 by at least +0.003
        use_ensemble = best_ensemble["val_macro_f1"] >= (best_single["val_macro_f1"] + 0.003)

    chosen_names = best_ensemble["members"] if use_ensemble else [best_single["model_name"]]

    # Export frozen artifacts
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    exported_models = []
    for name in chosen_names:
        m = model_entries[name]
        dst_weights = args.artifacts_dir / f"{name}.pt"
        shutil.copy2(m["weights_path"], dst_weights)
        exported_models.append({
            "model_name": name,
            "weights_file": dst_weights.name,
            "temperature": m["temperature"],
            "dropout": m.get("dropout", 0.25),
            "val_macro_f1": m["val_macro_f1"],
            "val_ece_after": m["val_ece_after"],
            "cpu_inference_ms": m["cpu_inference_ms"],
            "weights_size_mb": m["weights_size_mb"],
        })

    # Clean serializable report
    clean_individual = [
        {k: v for k, v in m.items() if not k.startswith("_")}
        for m in ranked_single
    ]
    selection_report = {
        "run_dir": str(args.run_dir),
        "input_mode": exp_cfg["input_mode"],
        "in_channels": exp_cfg["in_channels"],
        "best_single_model": best_single["model_name"],
        "best_ensemble": best_ensemble,
        "selected_for_deployment": {
            "mode": "soft_voting_ensemble" if use_ensemble else "single_model",
            "models": chosen_names,
        },
        "individual_models": clean_individual,
        "top_ensembles": ensemble_candidates[:10],
    }
    (args.run_dir / "calibration_and_selection_report.json").write_text(
        json.dumps(selection_report, indent=2), encoding="utf-8"
    )
    art_cal_dir = args.artifacts_dir / "03_calibration_and_selection" / args.run_dir.name
    art_cal_dir.mkdir(parents=True, exist_ok=True)
    (art_cal_dir / "calibration_and_selection_report.json").write_text(
        json.dumps(selection_report, indent=2), encoding="utf-8"
    )

    md_lines = [
        f"# Thermal Calibration & Model Selection Report — `{args.run_dir.name}`",
        "",
        f"- **Selected Deployment Mode:** `{selection_report['selected_for_deployment']['mode']}`",
        f"- **Selected Models:** `{', '.join(chosen_names)}`",
        "",
        "## Individual Models (Validation)",
        "",
        "| Model | Val Macro-F1 | Val Acc | Temp (T) | ECE (Raw -> Cal) | Brier (Raw -> Cal) | CPU (ms) | Size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in clean_individual:
        md_lines.append(
            f"| {m['model_name']} | **{m['val_macro_f1']:.4f}** | {m['val_acc']:.4f} | "
            f"{m['temperature']:.3f} | {m['val_ece_before']:.4f} -> {m['val_ece_after']:.4f} | "
            f"{m['val_brier_before']:.4f} -> {m['val_brier_after']:.4f} | "
            f"{m['cpu_inference_ms']:.2f} | {m['weights_size_mb']:.2f} |"
        )
    if ensemble_candidates:
        md_lines.extend([
            "",
            "## Top Soft Voting Ensembles (Validation)",
            "",
            "| Ensemble Members | Val Macro-F1 | Val Acc | T_ens | Val ECE (pre->cal) | Val Brier | CPU (ms) | Size (MB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for cand in ensemble_candidates[:5]:
            md_lines.append(
                f"| {' + '.join(cand['members'])} | **{cand['val_macro_f1']:.4f}** | {cand['val_acc']:.4f} | "
                f"{cand['ensemble_temperature']:.3f} | {cand['val_ece_before_ens_temp']:.4f} -> {cand['val_ece']:.4f} | "
                f"{cand['val_brier']:.4f} | "
                f"{cand['total_cpu_inference_ms']:.2f} | {cand['total_size_mb']:.2f} |"
            )
    (art_cal_dir / "calibration_and_selection_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    thermal_config = {
        "model_family": "thermal_pv_classifier",
        "deployment_mode": "soft_voting_ensemble" if use_ensemble else "single_model",
        "ensemble_temperature": best_ensemble["ensemble_temperature"] if (use_ensemble and best_ensemble) else 1.0,
        "input_mode": exp_cfg["input_mode"],
        "in_channels": exp_cfg["in_channels"],
        "norm_mean": exp_cfg["norm_mean"],
        "norm_std": exp_cfg["norm_std"],
        "class_names": THERMAL_CLASSES,
        "models": exported_models,
        "primary_xai_model": exported_models[0]["model_name"],
        "image_sanity_limits": {
            "min_width": 16,
            "min_height": 16,
            "max_file_size_mb": 15.0,
            "min_pixel_std": 3.0,
            "max_aspect_ratio": 4.0,
            "warn_color_saturation": 0.35,
        },
        "review_thresholds": {
            "min_calibrated_confidence": 0.65,
            "max_entropy_ratio": 0.60,
            "max_ensemble_disagreement": 0.30,
        },
    }
    cfg_out = args.artifacts_dir / "thermal_config.json"
    cfg_out.write_text(json.dumps(thermal_config, indent=2), encoding="utf-8")

    print(f"\nExported production thermal config -> {cfg_out}")
    print(f"Selected deployment mode: {thermal_config['deployment_mode']} -> {chosen_names}")


if __name__ == "__main__":
    main()
