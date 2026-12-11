"""Held-out test set evaluation and benchmarking for Thermal PV models & Soft Voting Ensemble.

Run ONLY after model selection and temperature scaling are finalized on validation data.

Outputs:
  - test_evaluation_report.json (all metrics: Acc, Macro-F1, Per-class P/R/F1, ECE, Brier, CPU ms, Size MB)
  - test_evaluation_summary.md  (clean Markdown table ready for project report)
  - confusion_matrix_<name>.png
  - reliability_diagram.png
  - benchmark_comparison.png

Example:
  python thermal/model/evaluate_thermal.py --run-dir thermal/model/runs/aspect_96x160_ch1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import torch
from torch.utils.data import DataLoader

from calibrate_and_select import compute_brier_score, compute_ece, softmax_np
from download_data import PROCESSED_DIR, RAW_DIR
from thermal_augmentations import get_thermal_eval_transform
from thermal_dataset import (
    NUM_CLASSES,
    THERMAL_CLASSES,
    ThermalSolarDataset,
    resolve_data_root,
)
from thermal_models import build_thermal_model


@torch.no_grad()
def predict_logits(
    model_name: str,
    weights_path: Path,
    loader: DataLoader,
    in_channels: int,
    dropout: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model = build_thermal_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        in_channels=in_channels,
        pretrained=False,
        dropout=dropout,
    ).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    all_logits = []
    all_labels = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(title, fontsize=12)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_reliability_diagram(
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    labels: np.ndarray,
    title: str,
    out_path: Path,
    n_bins: int = 15,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    for probs, lbl, color in [
        (raw_probs, f"Uncalibrated (ECE={compute_ece(raw_probs, labels):.4f})", "#e76f51"),
        (cal_probs, f"Calibrated (ECE={compute_ece(cal_probs, labels):.4f})", "#2a9d8f"),
    ]:
        conf = probs.max(axis=1)
        acc = (probs.argmax(axis=1) == labels).astype(np.float64)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if np.any(mask):
                xs.append(conf[mask].mean())
                ys.append(acc[mask].mean())
        ax.plot(xs, ys, marker="o", linewidth=2, label=lbl, color=color)

    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_benchmark_comparison(entries: list[dict], out_path: Path) -> None:
    names = [e["name"] for e in entries]
    f1s = [e["test_macro_f1"] for e in entries]
    cpus = [e["cpu_inference_ms"] for e in entries]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    y_pos = np.arange(len(names))

    axes[0].barh(y_pos, f1s, color="#264653")
    axes[0].axvline(0.70, color="#e76f51", linestyle="--", label="Target Macro-F1 (0.70)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Held-Out Test Macro F1")
    axes[0].set_title("Test Macro F1 Comparison")
    axes[0].grid(True, axis="x", alpha=0.3)
    axes[0].legend()

    axes[1].barh(y_pos, cpus, color="#2a9d8f")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("CPU Inference Time (ms / image)")
    axes[1].set_title("CPU Inference Latency")
    axes[1].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_probabilities(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    ece = compute_ece(probs, labels)
    brier = compute_brier_score(probs, labels)
    cls_report = classification_report(
        labels,
        preds,
        target_names=THERMAL_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    return {
        "test_acc": round(acc, 5),
        "test_macro_f1": round(macro_f1, 5),
        "test_weighted_f1": round(weighted_f1, 5),
        "test_ece": round(ece, 5),
        "test_brier": round(brier, 5),
        "per_class": {
            cls: {
                "precision": round(cls_report[cls]["precision"], 4),
                "recall": round(cls_report[cls]["recall"], 4),
                "f1": round(cls_report[cls]["f1-score"], 4),
                "support": int(cls_report[cls]["support"]),
            }
            for cls in THERMAL_CLASSES
        },
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate thermal models & ensemble on held-out test set.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    exp_cfg = json.loads((args.run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    sel_path = args.run_dir / "calibration_and_selection_report.json"
    if not sel_path.is_file():
        raise FileNotFoundError(f"Missing {sel_path}. Run calibrate_and_select.py first.")
    sel_report = json.loads(sel_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = resolve_data_root(args.raw_dir)
    eval_tf = get_thermal_eval_transform(
        input_mode=exp_cfg["input_mode"],
        mean=exp_cfg["norm_mean"],
        std=exp_cfg["norm_std"],
    )
    test_ds = ThermalSolarDataset(
        args.processed_dir / "test.csv",
        data_root=data_root,
        transform=eval_tf,
        in_channels=exp_cfg["in_channels"],
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    out_dir = Path(__file__).resolve().parent / "artifacts" / "04_test_evaluation" / args.run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_probs_by_model: dict[str, np.ndarray] = {}
    cal_probs_by_model: dict[str, np.ndarray] = {}
    ref_labels = None
    results_summary = []

    for m in sel_report["individual_models"]:
        name = m["model_name"]
        logits, labels = predict_logits(
            model_name=name,
            weights_path=Path(m["weights_path"]),
            loader=test_loader,
            in_channels=exp_cfg["in_channels"],
            dropout=m.get("dropout", 0.25),
            device=device,
        )
        ref_labels = labels
        raw_p = softmax_np(logits, temperature=1.0)
        cal_p = softmax_np(logits, temperature=m["temperature"])
        raw_probs_by_model[name] = raw_p
        cal_probs_by_model[name] = cal_p

        metrics = evaluate_probabilities(cal_p, labels)
        raw_ece = compute_ece(raw_p, labels)
        entry = {
            "name": name,
            "type": "individual",
            "temperature": m["temperature"],
            "test_ece_uncalibrated": round(raw_ece, 5),
            "cpu_inference_ms": m["cpu_inference_ms"],
            "weights_size_mb": m["weights_size_mb"],
            "param_count": m["param_count"],
            **metrics,
        }
        results_summary.append(entry)

        _plot_confusion_matrix(
            np.array(metrics["confusion_matrix"]),
            THERMAL_CLASSES,
            title=f"Thermal Test Confusion Matrix — {name} (Macro-F1={metrics['test_macro_f1']:.4f})",
            out_path=out_dir / f"confusion_matrix_{name}.png",
        )

    # Evaluate Best Soft Voting Ensemble on held-out test set
    best_ens = sel_report.get("best_ensemble")
    if best_ens and ref_labels is not None:
        members = best_ens["members"]
        ens_temp = float(best_ens.get("ensemble_temperature", 1.0))
        ens_raw_p = np.mean([raw_probs_by_model[m] for m in members], axis=0)
        ens_avg_cal_p = np.mean([cal_probs_by_model[m] for m in members], axis=0)
        ens_cal_p = softmax_np(np.log(np.clip(ens_avg_cal_p, 1e-12, 1.0)), temperature=ens_temp)
        ens_metrics = evaluate_probabilities(ens_cal_p, ref_labels)
        ens_entry = {
            "name": f"Ensemble({'+'.join(members)})",
            "type": "soft_voting_ensemble",
            "members": members,
            "ensemble_temperature": ens_temp,
            "test_ece_uncalibrated": round(compute_ece(ens_raw_p, ref_labels), 5),
            "cpu_inference_ms": best_ens["total_cpu_inference_ms"],
            "weights_size_mb": best_ens["total_size_mb"],
            **ens_metrics,
        }
        results_summary.append(ens_entry)
        _plot_confusion_matrix(
            np.array(ens_metrics["confusion_matrix"]),
            THERMAL_CLASSES,
            title=f"Thermal Test Confusion Matrix — Soft Voting Ensemble (Macro-F1={ens_metrics['test_macro_f1']:.4f})",
            out_path=out_dir / "confusion_matrix_ensemble.png",
        )
        _plot_reliability_diagram(
            ens_raw_p,
            ens_cal_p,
            ref_labels,
            title="Test Reliability Diagram — Soft Voting Ensemble",
            out_path=out_dir / "reliability_diagram_ensemble.png",
        )

    # Reliability diagram for best single model
    best_single_name = sel_report["best_single_model"]
    if ref_labels is not None and best_single_name in cal_probs_by_model:
        _plot_reliability_diagram(
            raw_probs_by_model[best_single_name],
            cal_probs_by_model[best_single_name],
            ref_labels,
            title=f"Test Reliability Diagram — {best_single_name}",
            out_path=out_dir / f"reliability_diagram_{best_single_name}.png",
        )

    results_summary.sort(key=lambda x: -x["test_macro_f1"])
    _plot_benchmark_comparison(results_summary, out_dir / "benchmark_comparison.png")

    report = {
        "run_dir": str(args.run_dir),
        "input_mode": exp_cfg["input_mode"],
        "in_channels": exp_cfg["in_channels"],
        "test_samples": len(test_ds),
        "results": results_summary,
    }
    (out_dir / "test_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Markdown summary table
    md_lines = [
        "# Thermal Model Held-Out Test Evaluation",
        "",
        f"- **Input Mode:** `{exp_cfg['input_mode']}` | **Channels:** `{exp_cfg['in_channels']}` | **Test Samples:** `{len(test_ds)}`",
        "",
        "| Model | Accuracy | Macro F1 | ECE (Raw -> Cal) | Brier | CPU (ms) | Size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_summary:
        md_lines.append(
            f"| {r['name']} | {r['test_acc']:.4f} | **{r['test_macro_f1']:.4f}** | "
            f"{r['test_ece_uncalibrated']:.4f} -> {r['test_ece']:.4f} | "
            f"{r['test_brier']:.4f} | {r['cpu_inference_ms']:.2f} | {r['weights_size_mb']:.2f} |"
        )
    (out_dir / "test_evaluation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n".join(md_lines))
    print(f"\nSaved full test report & plots -> {out_dir}")


if __name__ == "__main__":
    main()
