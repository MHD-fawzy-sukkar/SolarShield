"""One-time frozen evaluation on the held-out EL test split (test.csv).

Run ONLY after all training, model selection, calibration, and threshold choices
are frozen on val.csv. Uses the exact production ELPredictor pipeline and saves
all test metrics, per-image predictions, Val-vs-Test comparison, and PNG plots.
"""

import argparse
import json
from pathlib import Path
import sys

if "ipykernel" not in sys.modules:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent
EL_DIR = MODEL_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from calibrate_and_select import compute_ece
from el_inference import DEFAULT_CONFIG_PATH, ELPredictor
from train_el import DEFAULT_IMAGES_ROOT, DEFAULT_SPLITS_DIR, SHORT_CLASS_NAMES, compute_metrics, save_confusion_matrix


def _save_per_class_chart(metrics, save_path):
    """Grouped bar chart of held-out Test Precision, Recall, and F1 per class."""
    x = np.arange(4)
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.bar(x - w, metrics["per_class_precision"], width=w, label="Precision")
    ax.bar(x, metrics["per_class_recall"], width=w, label="Recall")
    ax.bar(x + w, metrics["per_class_f1"], width=w, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_CLASS_NAMES)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Set: Per-Class Precision, Recall, and F1")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_test_reliability(probs, labels, save_path, n_bins=10):
    """Held-out test Reliability Diagram with calibrated Test ECE."""
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confs = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    accs = []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confs > low) & (confs <= high) if low > 0 else (confs >= low) & (confs <= high)
        accs.append(correct[mask].mean() if mask.any() else 0.0)

    ece = compute_ece(probs, labels, n_bins=n_bins)
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.bar(centers, accs, width=0.085, alpha=0.75, edgecolor="black", label="Observed test accuracy")
    ax.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
    ax.set_title(f"Held-Out Test Calibration\nCalibrated ECE = {ece:.4f}")
    ax.set_xlabel("Predicted Confidence"); ax.set_ylabel("Observed Accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3); ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_test_mistakes(pred_df, images_root, save_path):
    """Save a 2x4 gallery of the highest-confidence held-out test mistakes."""
    wrong = pred_df[~pred_df["correct"]].sort_values("confidence", ascending=False).head(8)
    if wrong.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, wrong.iterrows()):
        with Image.open(Path(images_root) / row["image_path"]) as img:
            ax.imshow(img, cmap="gray")
        ctype = row.get("cell_type", "")
        ax.set_title(
            f"True:{row['true_label']} Pred:{row['pred_label']} ({row['confidence']:.2f}) {ctype}",
            fontsize=9,
        )
    plt.suptitle("Top Held-Out Test Mistakes (Highest Confidence)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_val_vs_test_chart(val_summary, test_metrics, test_ece, save_csv, save_png):
    """Compare final Validation vs. Held-Out Test scores side by side."""
    df = pd.DataFrame([
        {
            "split": "Validation",
            "macro_f1": val_summary.get("final_val_macro_f1", 0.0),
            "accuracy": val_summary.get("final_val_accuracy", 0.0),
            "calibrated_ece": val_summary.get("ece_after", 0.0),
        },
        {
            "split": "Held-Out Test",
            "macro_f1": round(test_metrics["macro_f1"], 4),
            "accuracy": round(test_metrics["accuracy"], 4),
            "calibrated_ece": round(test_ece, 4),
        },
    ])
    df.to_csv(save_csv, index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    df.set_index("split")[["macro_f1", "accuracy", "calibrated_ece"]].plot(kind="bar", ax=ax)
    ax.axhline(0.75, color="green", linestyle="--", alpha=0.8, label="Macro F1 Target (0.75)")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score / Error")
    ax.set_title("Validation vs. Held-Out Test Generalization Check")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_png, dpi=150)
    plt.close(fig)


def evaluate_test_split(
    config_path=DEFAULT_CONFIG_PATH,
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    device="cpu",
):
    """Run the frozen production predictor once on test.csv and save all outputs."""
    config_path = Path(config_path).resolve()
    out_dir = config_path.parent / "test_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = ELPredictor(config_path=config_path, device=device)
    test_df = pd.read_csv(Path(splits_dir) / "test.csv")
    class_names = predictor.class_names

    records = []
    probs_matrix = []
    for row in test_df.itertuples(index=False):
        res = predictor.predict(Path(images_root) / row.image_path)
        p_vec = [res["probabilities"][name] for name in class_names]
        probs_matrix.append(p_vec)
        records.append({
            "image_path": row.image_path,
            "cell_type": getattr(row, "cell_type", ""),
            "module_id": getattr(row, "module_id", ""),
            "true_label": int(row.label),
            "pred_label": int(res["predicted_class_id"]),
            "correct": int(row.label) == int(res["predicted_class_id"]),
            "confidence": res["confidence"],
            "entropy": res["entropy"],
            "review_flag": res["review_flag"],
            "review_reasons": ";".join(res["review_reasons"]),
            "p_0": p_vec[0],
            "p_1": p_vec[1],
            "p_2": p_vec[2],
            "p_3": p_vec[3],
        })

    pred_df = pd.DataFrame(records)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    probs_arr = np.asarray(probs_matrix, dtype=np.float64)
    y_true = pred_df["true_label"].to_numpy()
    y_pred = pred_df["pred_label"].to_numpy()
    cell_types = pred_df["cell_type"].to_numpy() if (pred_df["cell_type"] != "").any() else None

    metrics = compute_metrics(y_true, y_pred, cell_types=cell_types)
    test_ece = compute_ece(probs_arr, y_true)
    flagged = pred_df["review_flag"].to_numpy()
    review_stats = {
        "flagged_count": int(flagged.sum()),
        "flagged_rate": round(float(flagged.mean()), 4),
        "accepted_accuracy": round(float(pred_df.loc[~flagged, "correct"].mean()), 4) if (~flagged).any() else 0.0,
        "flagged_accuracy": round(float(pred_df.loc[flagged, "correct"].mean()), 4) if flagged.any() else 0.0,
    }

    report = {
        "split": "test",
        "num_samples": len(pred_df),
        "selection_mode": predictor.config.get("selection_mode"),
        "models": predictor.config.get("models"),
        "macro_f1": round(metrics["macro_f1"], 4),
        "target_met_0_75": bool(metrics["macro_f1"] >= 0.75),
        "accuracy": round(metrics["accuracy"], 4),
        "calibrated_ece": round(test_ece, 4),
        "mono_macro_f1": round(metrics.get("mono_macro_f1", 0.0), 4),
        "poly_macro_f1": round(metrics.get("poly_macro_f1", 0.0), 4),
        "per_class_precision": [round(x, 4) for x in metrics["per_class_precision"]],
        "per_class_recall": [round(x, 4) for x in metrics["per_class_recall"]],
        "per_class_f1": [round(x, 4) for x in metrics["per_class_f1"]],
        "class_support": metrics["class_support"],
        "confusion_matrix": metrics["confusion_matrix"],
        "review_flag_stats": review_stats,
    }
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Save all held-out test plots + Val-vs-Test comparison
    save_confusion_matrix(metrics["confusion_matrix"], out_dir / "test_confusion_matrix.png", "Held-Out Test Confusion Matrix")
    _save_per_class_chart(metrics, out_dir / "test_per_class_metrics.png")
    _save_test_reliability(probs_arr, y_true, out_dir / "test_reliability_diagram.png")
    _save_test_mistakes(pred_df, images_root, out_dir / "test_mistakes.png")
    _save_val_vs_test_chart(
        predictor.config.get("validation_summary", {}),
        metrics,
        test_ece,
        out_dir / "val_vs_test_comparison.csv",
        out_dir / "val_vs_test_comparison.png",
    )

    print(f"\n=== Held-Out EL Test Results ({len(pred_df)} cells) ===")
    print(f"Macro F1       : {report['macro_f1']} (Target >= 0.75: {report['target_met_0_75']})")
    print(f"Accuracy       : {report['accuracy']}")
    print(f"Calibrated ECE : {report['calibrated_ece']}")
    print(f"Mono / Poly F1 : {report['mono_macro_f1']} / {report['poly_macro_f1']}")
    print(f"Saved report, predictions CSV, and 5 plots in {out_dir}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one-time held-out EL test evaluation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = parser.parse_args()

    evaluate_test_split(
        config_path=args.config,
        splits_dir=args.splits_dir,
        images_root=args.images_root,
        device=args.device,
    )
