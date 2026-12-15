"""SolarShield EL Model 5 | Lana Hassan

python el_testing_final.py              Rebuild reports from the saved CSV.
python el_testing_final.py --check      Verify splits and run one validation cell.
python el_testing_final.py --infer      Only for a fresh, authorized test run.
Paths are relative to this file. The default command never imports the model.
"""
import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "elpv-dataset/src/elpv_dataset/data"
MODEL = ROOT / "SolarShield/el/models/model5"
CONFIG = MODEL / "artifacts/el_config.json"
SPLITS = ROOT / "EL_Prepared"
SOURCE = ROOT / "EL_Results/test_predictions.csv"
OUT = ROOT / "EL_Final"
NAMES = ["No Defect", "Suspected Defect", "Confirmed Defect"]
SHORT = ["No defect", "Suspected", "Confirmed"]
IDS = [0, 1, 2]
PROBS = ["prob_no_defect", "prob_suspected", "prob_confirmed"]
KEYS = ["image_path", "module_id", "cell_type", "true_label"]
# Sorted ELPV paths, module IDs, crystal types and mapped ground truth.
REFERENCE = "4de96ab41fe8a78f3acd476b4c605c0c072d72f6b70b028ad781ae07efb0525a"
TARGET = 0.75


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_truth(frame):
    require(len(frame) == 401 and frame.image_path.is_unique, "Expected 401 unique cells")
    normalized = frame.sort_values("image_path")[KEYS].copy()
    require(normalized.true_label.isin(IDS).all(), "Invalid label")
    normalized["true_label"] = normalized.true_label.astype(int)
    raw = normalized.to_csv(index=False, lineterminator="\n").encode()
    require(hashlib.sha256(raw).hexdigest() == REFERENCE, "Frozen test metadata mismatch")


def load_splits():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    mapping = {int(k): int(v) for k, v in cfg["label_mapping"].items()}
    require(mapping == {0: 0, 1: 1, 2: 1, 3: 2}, "Label mapping changed")
    require(cfg["selection_mode"] == "cv_ensemble_4models" and len(cfg["models"]) == 4
            and cfg["num_classes"] == 3 and cfg["decision_rule"] == "class_multipliers"
            and cfg["class_multipliers"] == [1, 1.3, 1], "Model configuration changed")
    frames = []
    for part, size, modules in [("train", 1815, 30), ("val", 408, 7), ("test", 401, 7)]:
        frame = pd.read_csv(SPLITS / f"{part}.csv")
        frame["true_label"] = frame.label.map(mapping)
        require(len(frame) == size and frame.module_id.nunique() == modules
                and frame.image_path.is_unique and frame[KEYS].notna().all().all(),
                f"Invalid {part} split")
        frames.append(frame)
    for left, right in combinations(frames, 2):
        for col in ("image_path", "module_id"):
            require(set(left[col]).isdisjoint(right[col]), f"Overlap in {col}")
    verify_truth(frames[2])
    return cfg, frames[1], frames[2]


def run_model(check_only):
    """Keep validation optional and protect all existing prediction files."""
    log = SOURCE.with_name("predictions.jsonl")
    if not check_only and SOURCE.exists():
        raise FileExistsError("Predictions exist. Run without --infer to analyze them.")
    cfg, val, test = load_splits()
    sys.path.insert(0, str(MODEL))
    from el_inference import predict_el, InvalidELImageError
    from tqdm import tqdm

    def predict(path):
        result = predict_el(str(DATA / path), config_path=CONFIG,
                            include_gradcam=False, include_ai_note=False)
        probs = [float(result["probabilities"][name]) for name in cfg["class_names"]]
        require(abs(sum(probs) - 1) < 0.001, "Invalid probabilities")
        return dict(status="accepted", predicted_label=int(result["predicted_class_id"]),
                    confidence=float(result["confidence"]), review_flag=bool(result["review_flag"]),
                    **dict(zip(PROBS, probs)))

    if check_only:
        sample = val.iloc[0]
        print("Validation only", sample.image_path, int(sample.true_label), predict(sample.image_path))
        return

    require(all((DATA / p).is_file() for p in test.image_path), "Missing test files")
    SOURCE.parent.mkdir(exist_ok=True)
    # Bind resumed runs to the same configuration and weights.
    stamp = log.with_suffix(".sha256")
    digest = hashlib.sha256(CONFIG.read_bytes())
    for item in cfg["models"]:
        digest.update((CONFIG.parent / item["weights_file"]).read_bytes())
    signature = digest.hexdigest()
    rows = []
    if log.exists():
        require(stamp.exists() and stamp.read_text().strip() == signature,
                "Unverified checkpoint. Original and new runs cannot be mixed.")
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        require([r["image_path"] for r in rows] == test.image_path.tolist()[:len(rows)],
                "Checkpoint order mismatch")
    if input("Type RUN to start or resume the frozen test: ").strip() != "RUN":
        raise SystemExit("Cancelled")
    stamp.write_text(signature)
    with log.open("a", encoding="utf-8") as handle:
        for row in tqdm(test.iloc[len(rows):][KEYS].to_dict("records")):
            try:
                row.update(predict(row["image_path"]))
            except InvalidELImageError as exc:
                row.update(status="rejected", error=str(exc))
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            rows.append(row)
    pd.DataFrame(rows).to_csv(SOURCE, mode="x", index=False)


def load_predictions():
    frame = pd.read_csv(SOURCE)
    verify_truth(frame)
    require(frame.status.eq("accepted").all(),
            "Incomplete coverage. Inspect rejected rows before scoring this run.")
    require(frame.predicted_label.isin(IDS).all() and frame.review_flag.isin([True, False]).all(),
            "Invalid class or review flag")
    p = frame[PROBS].to_numpy(float)
    pred = frame.predicted_label.to_numpy(int)
    require(((p >= 0) & (p <= 1)).all() and np.allclose(p.sum(1), 1, atol=0.001),
            "Invalid probabilities")
    require(np.allclose(p[np.arange(len(p)), pred], frame.confidence, atol=0.0001),
            "Confidence disagrees with returned class")
    # API exports four decimal places. Allow rounding near decision boundaries.
    weighted = p * [1, 1.3, 1]
    require((weighted.max(1) - weighted[np.arange(len(p)), pred] < 0.00015).all(),
            "Decisions inconsistent with Model 5")
    return frame


def ece(confidence, correct):
    """Ten equal-width bins, including the right endpoint, as in Model 5."""
    bins = np.searchsorted(np.linspace(0, 1, 11)[1:], confidence, side="left")
    total = 0.0
    for i in range(10):
        mask = bins == i
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def group_metrics(frame):
    cells, modules = [], []
    for kind, group in frame.groupby("cell_type"):
        score = f1_score(group.true_label, group.predicted_label, labels=IDS,
                         average="macro", zero_division=0)
        cells.append(dict(cell_type=kind, samples=len(group), macro_f1=float(score),
                          accuracy=float(group.correct.mean())))
    for name, group in frame.groupby("module_id"):
        modules.append(dict(module=name, samples=len(group), errors=int((~group.correct).sum()),
                            accuracy=float(group.correct.mean())))
    return cells, sorted(modules, key=lambda row: row["accuracy"])


def evaluate(frame):
    y = frame.true_label.to_numpy(int)
    pred = frame.predicted_label.to_numpy(int)
    p = frame[PROBS].to_numpy(float)
    flags = frame.review_flag.to_numpy(bool)
    correct = y == pred
    cells, modules = group_metrics(frame.assign(correct=correct))
    report = classification_report(y, pred, labels=IDS, target_names=NAMES,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, pred, labels=IDS)
    macro = report["macro avg"]["f1-score"]
    errors = int((~correct).sum())
    caught = int((flags & ~correct).sum())
    summary = {
        "model": "SolarShield EL Model 5",
        "dataset": dict(total_images=len(y), total_modules=len(modules), rejected_images=0,
                        correct_predictions=int(correct.sum()), incorrect_predictions=errors),
        "overall_metrics": dict(
            accuracy=float(correct.mean()), macro_f1=macro,
            weighted_f1=report["weighted avg"]["f1-score"],
            macro_precision=report["macro avg"]["precision"],
            macro_recall=report["macro avg"]["recall"],
            ece_top_label=ece(p.max(1), p.argmax(1) == y),
            ece_decision=ece(frame.confidence.to_numpy(float), correct)),
        "calibration_note": "10 bins using saved four-decimal probabilities. Top label uses argmax. Decision uses the deployed class.",
        "target_evaluation": dict(target_macro_f1=TARGET, target_achieved=bool(macro >= TARGET)),
        "manual_review": dict(flagged_images=int(flags.sum()), review_rate=float(flags.mean()),
                              flagged_errors=caught, unflagged_errors=errors-caught,
                              error_detection_rate=caught/errors if errors else None),
        "per_class_metrics": {name: report[name] for name in NAMES},
        "cell_type_metrics": cells, "module_performance": modules,
        "matrix_order": NAMES, "confusion_matrix": matrix.tolist(),
        "predictions_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    }
    # Accuracy is a single scalar in the JSON. Keep only genuine class/average rows here.
    table = pd.DataFrame({k: v for k, v in report.items() if k != "accuracy"}).T
    table["support"] = table.support.astype(int)
    mistakes = frame.loc[~correct].copy()
    for col in ("true", "predicted"):
        mistakes[col + "_class"] = mistakes[col + "_label"].map(dict(enumerate(NAMES)))
    return summary, table, mistakes


def save_plot(fig, name):
    fig.savefig(OUT / name, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_charts(summary):
    matrix = np.array(summary["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.imshow(matrix, cmap="Blues", vmin=0, aspect="auto")
    ax.set_xticks(IDS, SHORT)
    ax.set_yticks(IDS, SHORT)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.set_title("EL Model 5  |  Frozen test set", loc="left", pad=14, weight="bold")
    for i, j in np.ndindex(matrix.shape):
        count = matrix[i, j]
        ax.text(j, i, f"{count}\n{count / matrix[i].sum():.1%}", ha="center", va="center",
                color="white" if count > matrix.max() * .55 else "#102e49", fontsize=13)
    save_plot(fig, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for i, row in enumerate(summary["module_performance"]):
        value = row["accuracy"]
        ax.barh(i, value, color="#b3472e" if i == 0 else "#17688b", height=.64)
        ax.text(1.02, i, f"{value:.2%}", va="center", transform=ax.get_yaxis_transform())
    labels = [f"{r['module']}  (n={r['samples']})" for r in summary["module_performance"]]
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(np.arange(6)/5, [f"{i}%" for i in range(0, 101, 20)])
    accuracy = summary["overall_metrics"]["accuracy"]
    ax.axvline(accuracy, color="#c27118", linestyle="--", linewidth=2)
    ax.set_title(f"Accuracy by module  |  Dashed line shows overall accuracy of {accuracy:.2%}",
                 loc="left", pad=14, weight="bold")
    ax.set_xlim(0, 1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save_plot(fig, "module_accuracy.png")


def draw_examples(mistakes):
    if mistakes.empty:
        return
    examples = mistakes.groupby(["true_label", "predicted_label"]).sample(n=1, random_state=42)
    if not all((DATA / path).is_file() for path in examples.image_path):
        print("ELPV images unavailable. Skipped example gallery.")
        return
    fig, axes = plt.subplots(2, 3, figsize=(11, 9), constrained_layout=True)
    fig.suptitle("EL Model 5  |  One example per error type", fontsize=16, weight="bold")
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, examples.itertuples()):
        with Image.open(DATA / row.image_path) as image:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{row.module_id}  ·  {Path(row.image_path).stem}\n"
                     f"True: {SHORT[int(row.true_label)]}   |   Predicted: {SHORT[int(row.predicted_label)]}\n"
                     f"Confidence: {row.confidence:.2%}", fontsize=10, pad=8)
    fig.supxlabel("ELPV dataset · ZAE Bayern · CC BY-NC-SA 4.0 · Grayscale images with added labels", fontsize=9)
    save_plot(fig, "misclassified_examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check splits and one validation image")
    mode.add_argument("--infer", action="store_true", help="Explicit first run or verified resume only")
    args = parser.parse_args()
    if args.check or args.infer:
        run_model(args.check)
        if args.check:
            return
    frame = load_predictions()
    summary, table, mistakes = evaluate(frame)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "classification_report.csv", index_label="class")
    mistakes.to_csv(OUT / "misclassified_images.csv", index=False)
    pd.DataFrame(summary["cell_type_metrics"]).to_csv(OUT / "cell_type_metrics.csv", index=False)
    pd.DataFrame(summary["module_performance"]).to_csv(OUT / "module_performance.csv", index=False)
    pd.DataFrame(summary["confusion_matrix"], index=NAMES, columns=NAMES).to_csv(
        OUT / "confusion_matrix.csv", index_label="True / Predicted")
    (OUT / "final_evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    draw_charts(summary)
    draw_examples(mistakes)
    print(json.dumps(summary["overall_metrics"], indent=2))
    score = summary["overall_metrics"]["macro_f1"]
    gap = score - TARGET
    print(f"Test Macro-F1: {score:.4f} | Proposed target: {TARGET:.4f}")
    print(f"Difference (score - target): {gap:+.4f}")
    print("Reports saved in", OUT)


if __name__ == "__main__":
    main()
