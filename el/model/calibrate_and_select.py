"""Validation-only model selection, TTA check, Temperature Scaling, and config export.

Runs on val.csv ONLY (never touches test.csv). Outputs frozen weights + el_config.json
ready for el_inference.py and FastAPI deployment.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent
EL_DIR = MODEL_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, get_el_eval_transform, get_tta_tensors
from el_models import NUM_CLASSES, build_el_model

MODULE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Module_Prepared"
BASELINE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Prepared"
DEFAULT_SPLITS_DIR = MODULE_SPLITS_DIR if MODULE_SPLITS_DIR.is_dir() else BASELINE_SPLITS_DIR
DEFAULT_IMAGES_ROOT = PROJECT_ROOT.parent / "elpv-dataset" / "src" / "elpv_dataset" / "data"
DEFAULT_ARTIFACTS_DIR = MODEL_DIR / "artifacts"

CLASS_NAMES = [
    "0 (No Defect)",
    "1/3 (Low Defect Probability)",
    "2/3 (High Defect Probability)",
    "1 (Confirmed Defect)",
]


def load_checkpoint(ckpt_path, device):
    """Load a saved training checkpoint into its matching backbone in eval mode."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    model = build_el_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model_name, model


@torch.inference_mode()
def collect_val_logits(model, val_df, images_root, device, use_tta=False, img_size=DEFAULT_IMAGE_SIZE):
    """Collect raw validation logits (plain or 4-way TTA) without gradients."""
    images_root = Path(images_root)
    eval_tf = get_el_eval_transform(img_size)
    logits_list = []

    for rel_path in val_df["image_path"]:
        img_path = images_root / rel_path
        if use_tta:
            batch = get_tta_tensors(img_path, img_size=img_size).to(device)
            logits = model(batch).mean(dim=0, keepdim=True)
        else:
            with Image.open(img_path) as img:
                x = eval_tf(img.convert("RGB")).unsqueeze(0).to(device)
            logits = model(x)
        logits_list.append(logits.cpu())

    logits_all = torch.cat(logits_list, dim=0)
    labels = torch.tensor(val_df["label"].to_numpy(), dtype=torch.long)
    return logits_all, labels


@torch.inference_mode()
def measure_cpu_ms(model, img_size=DEFAULT_IMAGE_SIZE, runs=15):
    """Measure average single-image CPU inference latency in milliseconds."""
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    for _ in range(3):
        cpu_model(dummy)
    t0 = time.perf_counter()
    for _ in range(runs):
        cpu_model(dummy)
    return round(((time.perf_counter() - t0) / runs) * 1000.0, 1)


def compute_ece(probs, labels, n_bins=10):
    """Expected Calibration Error (lower is better; 0.0 is perfectly calibrated)."""
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confs = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confs > low) & (confs <= high) if low > 0 else (confs >= low) & (confs <= high)
        if mask.any():
            ece += (mask.mean()) * abs(correct[mask].mean() - confs[mask].mean())
    return float(ece)


def fit_temperature(logits, labels):
    """Optimize a single scalar T > 0 on validation logits using L-BFGS."""
    logits = logits.detach().clone()
    labels = labels.detach().clone()
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())

    probs_before = F.softmax(logits, dim=1).numpy()
    probs_after = F.softmax(logits / temp, dim=1).numpy()
    ece_before = compute_ece(probs_before, labels.numpy())
    ece_after = compute_ece(probs_after, labels.numpy())
    return round(temp, 4), round(ece_before, 4), round(ece_after, 4)


def save_reliability_diagram(probs_before, probs_after, labels, save_path, n_bins=10):
    """Save a before-vs-after Reliability Diagram PNG for your report."""
    labels = np.asarray(labels)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [
        ("Before Calibration (T = 1.0)", probs_before),
        ("After Temperature Scaling", probs_after),
    ]
    for ax, (title, probs) in zip(axes, panels):
        confs = probs.max(axis=1)
        correct = (probs.argmax(axis=1) == labels).astype(np.float64)
        accs = []
        for low, high in zip(bins[:-1], bins[1:]):
            mask = (confs > low) & (confs <= high) if low > 0 else (confs >= low) & (confs <= high)
            accs.append(correct[mask].mean() if mask.any() else 0.0)

        ece = compute_ece(probs, labels, n_bins=n_bins)
        ax.bar(centers, accs, width=0.085, alpha=0.75, edgecolor="black", label="Observed accuracy")
        ax.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
        ax.set_title(f"{title}\nECE = {ece:.4f}")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(alpha=0.3); ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def normalized_entropy(probs):
    """Normalized Shannon entropy in [0, 1] (0 = certain, 1 = uniform guess)."""
    probs = np.clip(np.asarray(probs), 1e-12, 1.0)
    return -np.sum(probs * np.log(probs), axis=1) / np.log(probs.shape[1])


def tune_review_thresholds(probs, labels):
    """Choose confidence & entropy thresholds on val.csv for review_flag.

    Looks for thresholds that catch mistakes well while keeping the flagged share
    practical (ideally 10% - 25% of clean validation cells).
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confs = probs.max(axis=1)
    ent = normalized_entropy(probs)
    correct = probs.argmax(axis=1) == labels

    best = {"conf_threshold": 0.60, "entropy_threshold": 0.70, "score": -1.0}
    for c_th in (0.50, 0.55, 0.60, 0.65, 0.70):
        for e_th in (0.60, 0.65, 0.70, 0.75, 0.80):
            flagged = (confs < c_th) | (ent > e_th)
            flag_rate = float(flagged.mean())
            if not (0.05 <= flag_rate <= 0.30):
                continue
            accepted_acc = float(correct[~flagged].mean()) if (~flagged).any() else 0.0
            flagged_err_rate = float((~correct[flagged]).mean()) if flagged.any() else 0.0
            # Reward high accuracy on accepted cases and high error-catch rate on flagged ones
            score = accepted_acc + 0.5 * flagged_err_rate
            if score > best["score"]:
                best = {
                    "conf_threshold": c_th,
                    "entropy_threshold": e_th,
                    "val_flag_rate": round(flag_rate, 4),
                    "val_accepted_accuracy": round(accepted_acc, 4),
                    "val_flagged_error_rate": round(flagged_err_rate, 4),
                    "score": round(score, 4),
                }

    best.pop("score", None)
    return best


def calibrate_and_export(
    checkpoint_paths=None,
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_ARTIFACTS_DIR,
    img_size=DEFAULT_IMAGE_SIZE,
    ensemble_min_gain=0.005,
    max_ensemble_mb=200.0,
    force_top2=False,
):
    """Evaluate checkpoints on val.csv, fit Temperature Scaling, pick best single vs. Top-2 ensemble,
    and write frozen weights + el_config.json.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    val_df = pd.read_csv(Path(splits_dir) / "val.csv")

    if not checkpoint_paths:
        checkpoint_paths = sorted(output_dir.glob("best_*.pth"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No best_*.pth checkpoints found in {output_dir}. Run train_el.py first.")

    candidates = []
    for ckpt_path in checkpoint_paths:
        ckpt_path = Path(ckpt_path)
        model_name, model = load_checkpoint(ckpt_path, device)

        # Compare plain vs 4-way TTA on validation
        logits_plain, labels = collect_val_logits(model, val_df, images_root, device, use_tta=False, img_size=img_size)
        logits_tta, _ = collect_val_logits(model, val_df, images_root, device, use_tta=True, img_size=img_size)

        f1_plain = float(f1_score(labels.numpy(), logits_plain.argmax(dim=1).numpy(), average="macro", zero_division=0))
        f1_tta = float(f1_score(labels.numpy(), logits_tta.argmax(dim=1).numpy(), average="macro", zero_division=0))
        use_tta = f1_tta > f1_plain + 0.002
        chosen_logits = logits_tta if use_tta else logits_plain
        chosen_f1 = f1_tta if use_tta else f1_plain

        temp, ece_before, ece_after = fit_temperature(chosen_logits, labels)
        cal_probs = F.softmax(chosen_logits / temp, dim=1).numpy()
        cpu_ms = measure_cpu_ms(model, img_size=img_size)
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

        candidates.append({
            "run_tag": ckpt_path.stem.replace("best_", ""),
            "model_name": model_name,
            "checkpoint_path": ckpt_path,
            "use_tta": use_tta,
            "val_f1_plain": round(f1_plain, 4),
            "val_f1_tta": round(f1_tta, 4),
            "val_macro_f1": round(chosen_f1, 4),
            "val_accuracy": round(float(accuracy_score(labels.numpy(), cal_probs.argmax(axis=1))), 4),
            "temperature": temp,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "cpu_ms": cpu_ms,
            "size_mb": size_mb,
            "raw_probs": F.softmax(chosen_logits, dim=1).numpy(),
            "cal_probs": cal_probs,
            "labels": labels.numpy(),
        })
        print(
            f"[{ckpt_path.stem:38s}] plain={f1_plain:.4f} tta={f1_tta:.4f} (TTA={use_tta}) | "
            f"T={temp:.3f} ECE:{ece_before:.4f}->{ece_after:.4f} | CPU={cpu_ms}ms ({size_mb}MB)"
        )

    candidates.sort(key=lambda c: c["val_macro_f1"], reverse=True)

    # Keep all runs for CSV logging, and keep the best checkpoint per architecture for selection
    all_candidates = candidates
    seen_arch = set()
    arch_candidates = []
    for item in all_candidates:
        if item["model_name"] not in seen_arch:
            seen_arch.add(item["model_name"])
            arch_candidates.append(item)

    best_single = arch_candidates[0]

    # Check if a Top-2 diverse ensemble clearly beats the best single model within RAM limits
    selected = [best_single]
    final_raw_probs = best_single["raw_probs"]
    final_cal_probs = best_single["cal_probs"]
    selection_mode = "single_model"
    ensemble_info = None

    diverse_second = arch_candidates[1] if len(arch_candidates) > 1 else None
    if diverse_second is not None:
        ens_cal = 0.5 * (best_single["cal_probs"] + diverse_second["cal_probs"])
        ens_raw = 0.5 * (best_single["raw_probs"] + diverse_second["raw_probs"])
        ens_f1 = float(f1_score(best_single["labels"], ens_cal.argmax(axis=1), average="macro", zero_division=0))
        ens_mb = round(best_single["size_mb"] + diverse_second["size_mb"], 2)
        gain = round(ens_f1 - best_single["val_macro_f1"], 4)
        ensemble_info = {
            "models": [best_single["model_name"], diverse_second["model_name"]],
            "val_macro_f1": round(ens_f1, 4),
            "gain_over_single": gain,
            "total_mb": ens_mb,
        }
        print(f"\n[Ensemble Check] {ensemble_info['models']}: Val F1={ens_f1:.4f} (gain={gain:+.4f}, {ens_mb}MB)")

        if (force_top2 or gain >= ensemble_min_gain) and ens_mb <= max_ensemble_mb:
            selected = [best_single, diverse_second]
            final_raw_probs = ens_raw
            final_cal_probs = ens_cal
            selection_mode = "top2_soft_voting_ensemble"

    # Save full candidate table + per-architecture comparison chart + reliability diagram
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    all_df = pd.DataFrame([
        {k: v for k, v in c.items() if k not in {"raw_probs", "cal_probs", "labels"}}
        for c in all_candidates
    ])
    all_df.to_csv(output_dir / "calibration_candidates.csv", index=False)

    cand_df = pd.DataFrame([
        {k: v for k, v in c.items() if k not in {"raw_probs", "cal_probs", "labels"}}
        for c in arch_candidates
    ])

    # Plain vs TTA vs Ensemble comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(cand_df))
    w = 0.35
    ax.bar(x - w / 2, cand_df["val_f1_plain"], width=w, label="Plain Val Macro F1")
    ax.bar(x + w / 2, cand_df["val_f1_tta"], width=w, label="4-Way TTA Val Macro F1")
    if ensemble_info is not None:
        ax.axhline(ensemble_info["val_macro_f1"], color="purple", linestyle="--",
                   label=f"Top-2 Avg ({'+'.join(ensemble_info['models'])}) = {ensemble_info['val_macro_f1']:.3f}")
    ax.axhline(0.75, color="green", linestyle=":", label="Target (0.75)")
    ax.set_xticks(x)
    ax.set_xticklabels(cand_df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 1.0); ax.set_ylabel("Validation Macro F1")
    ax.set_title("EL Validation Comparison: Plain vs. TTA vs. Top-2 Average")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "calibration_comparison.png", dpi=150)
    plt.close(fig)

    save_reliability_diagram(final_raw_probs, final_cal_probs, best_single["labels"], plots_dir / "reliability_diagram.png")
    thresholds = tune_review_thresholds(final_cal_probs, best_single["labels"])

    # Export clean frozen state_dict weight files + el_config.json
    model_entries = []
    for idx, item in enumerate(selected, 1):
        frozen_name = "el_model.pth" if len(selected) == 1 else f"el_model_{idx}_{item['model_name']}.pth"
        raw_ckpt = torch.load(item["checkpoint_path"], map_location="cpu", weights_only=False)
        torch.save(raw_ckpt["state_dict"], output_dir / frozen_name)
        model_entries.append({
            "model_name": item["model_name"],
            "weights_file": frozen_name,
            "temperature": item["temperature"],
            "tta_enabled": item["use_tta"],
            "cpu_ms": item["cpu_ms"],
        })

    config = {
        "modality": "el",
        "selection_mode": selection_mode,
        "models": model_entries,
        "img_size": img_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "class_names": CLASS_NAMES,
        "review_thresholds": {
            "conf_threshold": thresholds.get("conf_threshold", 0.60),
            "entropy_threshold": thresholds.get("entropy_threshold", 0.70),
            "flag_on_ensemble_disagreement": True,
        },
        "image_sanity_limits": {
            "min_aspect_ratio": 0.70,
            "max_aspect_ratio": 1.40,
            "color_diff_warn": 10.0,
            "color_diff_reject": 25.0,
        },
        "validation_summary": {
            "final_val_macro_f1": round(float(f1_score(best_single["labels"], final_cal_probs.argmax(axis=1), average="macro", zero_division=0)), 4),
            "final_val_accuracy": round(float(accuracy_score(best_single["labels"], final_cal_probs.argmax(axis=1))), 4),
            "ece_before": round(compute_ece(final_raw_probs, best_single["labels"]), 4),
            "ece_after": round(compute_ece(final_cal_probs, best_single["labels"]), 4),
            "threshold_stats": thresholds,
            "ensemble_check": ensemble_info,
        },
    }

    (output_dir / "el_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Selected: {selection_mode} ({[m['model_name'] for m in model_entries]})")
    print(f"       Val Macro F1 = {config['validation_summary']['final_val_macro_f1']} | "
          f"ECE: {config['validation_summary']['ece_before']} -> {config['validation_summary']['ece_after']}")
    print(f"       Saved frozen weights + {output_dir / 'el_config.json'}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate and export the winning SolarShield EL model.")
    parser.add_argument("--checkpoints", nargs="*", type=Path, help="Specific best_*.pth files (defaults to all in artifacts/)")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--ensemble-min-gain", type=float, default=0.005)
    parser.add_argument("--max-ensemble-mb", type=float, default=200.0)
    parser.add_argument("--force-top2", action="store_true", help="Always export Top-2 soft-voting average if within RAM limit")
    args = parser.parse_args()

    calibrate_and_export(
        checkpoint_paths=args.checkpoints,
        splits_dir=args.splits_dir,
        images_root=args.images_root,
        output_dir=args.output_dir,
        ensemble_min_gain=args.ensemble_min_gain,
        max_ensemble_mb=args.max_ensemble_mb,
        force_top2=args.force_top2,
    )
