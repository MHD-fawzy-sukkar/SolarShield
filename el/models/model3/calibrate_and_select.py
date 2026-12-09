import argparse
import gc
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
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODEL_DIR.parent
EL_DIR = MODELS_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import (
    DEFAULT_INPUT_MODE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_el_eval_transform,
    get_model_img_size,
    get_tta_tensors,
)
from el_models import NUM_CLASSES, build_el_model
from train_el import fit_ordinal_cutpoints, predict_with_cutpoints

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
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    img_size = int(ckpt.get("img_size", get_model_img_size(model_name)))
    input_mode = ckpt.get("input_mode", DEFAULT_INPUT_MODE)
    dropout = float(ckpt.get("dropout", 0.5))
    use_aux = bool(ckpt.get("use_aux_cell_type", True))

    model = build_el_model(
        model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=dropout,
        use_aux_cell_type=use_aux,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {
        "img_size": img_size,
        "input_mode": input_mode,
        "dropout": dropout,
        "use_aux_cell_type": use_aux,
    }
    return model_name, model, meta


@torch.inference_mode()
def collect_val_logits(model, val_df, images_root, device, use_tta=False, img_size=300, input_mode=DEFAULT_INPUT_MODE):
    images_root = Path(images_root)
    eval_tf = get_el_eval_transform(img_size=img_size, input_mode=input_mode)
    logits_list = []

    for rel_path in val_df["image_path"]:
        img_path = images_root / rel_path
        if use_tta:
            batch = get_tta_tensors(img_path, img_size=img_size, input_mode=input_mode).to(device)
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
def measure_cpu_ms(model, img_size=300, runs=12):
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    for _ in range(3):
        cpu_model(dummy)
    t0 = time.perf_counter()
    for _ in range(runs):
        cpu_model(dummy)
    return round(((time.perf_counter() - t0) / runs) * 1000.0, 1)


def compute_ece(probs, labels, n_bins=10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confs = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confs > low) & (confs <= high) if low > 0 else (confs >= low) & (confs <= high)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confs[mask].mean())
    return float(ece)


def _fit_temp_only(logits, labels):
    logits = logits.detach().clone().float()
    labels = labels.detach().clone().long()
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.2, max=8.0)
        loss = F.cross_entropy(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp = float(torch.exp(log_temp).clamp(min=0.2, max=8.0).item())
    return temp, [0.0] * NUM_CLASSES


def _fit_temp_and_bias(logits, labels, reg=0.05):
    logits = logits.detach().clone().float()
    labels = labels.detach().clone().long()
    log_temp = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(NUM_CLASSES, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp, bias], lr=0.1, max_iter=60)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.2, max=8.0)
        centered_bias = bias - bias.mean()
        loss = F.cross_entropy(logits / temp + centered_bias, labels) + reg * (centered_bias ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    temp = float(torch.exp(log_temp).clamp(min=0.2, max=8.0).item())
    centered = (bias.detach() - bias.detach().mean()).tolist()
    return temp, [float(b) for b in centered]


def apply_calibration(logits, temp, bias):
    bias_t = torch.tensor(bias, dtype=logits.dtype, device=logits.device)
    return F.softmax(logits / float(temp) + bias_t, dim=1)


def fit_calibration(logits, labels, reg=0.05):
    logits = logits.detach().clone().float()
    labels = labels.detach().clone().long()
    y_np = labels.numpy()

    raw_probs = F.softmax(logits, dim=1).numpy()
    raw_ece = compute_ece(raw_probs, y_np)
    raw_f1 = float(f1_score(y_np, raw_probs.argmax(axis=1), average="macro", zero_division=0))

    min_class = int(np.bincount(y_np, minlength=NUM_CLASSES).min())
    n_splits = min(5, max(2, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_temp = np.zeros((len(y_np), NUM_CLASSES), dtype=np.float64)
    oof_tb = np.zeros((len(y_np), NUM_CLASSES), dtype=np.float64)
    for tr_idx, va_idx in skf.split(np.zeros(len(y_np)), y_np):
        t1, b1 = _fit_temp_only(logits[tr_idx], labels[tr_idx])
        oof_temp[va_idx] = apply_calibration(logits[va_idx], t1, b1).numpy()

        t2, b2 = _fit_temp_and_bias(logits[tr_idx], labels[tr_idx], reg=reg)
        oof_tb[va_idx] = apply_calibration(logits[va_idx], t2, b2).numpy()

    temp_ece = compute_ece(oof_temp, y_np)
    tb_ece = compute_ece(oof_tb, y_np)
    tb_f1 = float(f1_score(y_np, oof_tb.argmax(axis=1), average="macro", zero_division=0))

    tb_improves_f1 = tb_f1 > raw_f1 + 0.002 and tb_ece <= min(raw_ece, temp_ece) + 0.005
    tb_improves_ece = tb_ece < min(raw_ece, temp_ece) - 0.002 and tb_f1 >= raw_f1 - 0.002

    if tb_improves_f1 or tb_improves_ece:
        best_temp, best_bias = _fit_temp_and_bias(logits, labels, reg=reg)
        cal_mode = "temp_and_bias"
    elif temp_ece < raw_ece - 0.001:
        best_temp, best_bias = _fit_temp_only(logits, labels)
        cal_mode = "temp_only"
    else:
        best_temp, best_bias = 1.0, [0.0] * NUM_CLASSES
        cal_mode = "identity"

    cal_probs = apply_calibration(logits, best_temp, best_bias).numpy()
    ece_after = compute_ece(cal_probs, y_np)
    best_bias = [round(b, 4) for b in best_bias]
    return round(best_temp, 4), best_bias, cal_mode, round(raw_ece, 4), round(ece_after, 4), cal_probs


def evaluate_oof_cutpoints(probs, labels, min_gain=0.005):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    argmax_f1 = float(f1_score(labels, probs.argmax(axis=1), average="macro", zero_division=0))

    min_class = int(np.bincount(labels, minlength=NUM_CLASSES).min())
    n_splits = min(5, max(2, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_preds = np.zeros(len(labels), dtype=np.int64)
    for tr_idx, va_idx in skf.split(np.zeros(len(labels)), labels):
        cuts, _ = fit_ordinal_cutpoints(probs[tr_idx], labels[tr_idx])
        oof_preds[va_idx] = predict_with_cutpoints(probs[va_idx], cuts)

    oof_cut_f1 = float(f1_score(labels, oof_preds, average="macro", zero_division=0))
    if oof_cut_f1 > argmax_f1 + min_gain:
        full_cuts, full_f1 = fit_ordinal_cutpoints(probs, labels)
        return "ordinal_cutpoints", full_cuts, round(oof_cut_f1, 4), round(full_f1, 4)

    return "argmax", None, round(oof_cut_f1, 4), round(argmax_f1, 4)


def save_reliability_diagram(probs_before, probs_after, labels, save_path, n_bins=10):
    labels = np.asarray(labels)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [
        ("Before Calibration (T = 1.0)", probs_before),
        ("After Calibration", probs_after),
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
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(alpha=0.3); ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def normalized_entropy(probs):
    probs = np.clip(np.asarray(probs), 1e-12, 1.0)
    return -np.sum(probs * np.log(probs), axis=1) / np.log(probs.shape[1])


def tune_review_thresholds(probs, labels, decision_rule="argmax", cutpoints=None):
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    confs = probs.max(axis=1)
    ent = normalized_entropy(probs)
    preds = predict_with_cutpoints(probs, cutpoints) if (decision_rule == "ordinal_cutpoints" and cutpoints) else probs.argmax(axis=1)
    correct = preds == labels

    best = {"conf_threshold": 0.55, "entropy_threshold": 0.75, "score": -1.0}
    for c_th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        for e_th in (0.60, 0.65, 0.70, 0.75, 0.80):
            flagged = (confs < c_th) | (ent > e_th)
            flag_rate = float(flagged.mean())
            if not (0.05 <= flag_rate <= 0.30):
                continue
            accepted_acc = float(correct[~flagged].mean()) if (~flagged).any() else 0.0
            flagged_err_rate = float((~correct[flagged]).mean()) if flagged.any() else 0.0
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
    ensemble_min_gain=0.005,
    max_ensemble_mb=220.0,
    force_top2=False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    val_df = pd.read_csv(Path(splits_dir) / "val.csv")

    if not checkpoint_paths:
        checkpoint_paths = sorted(output_dir.glob("best_*.pth"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No best_*.pth checkpoints found in {output_dir}.")

    candidates = []
    for ckpt_path in checkpoint_paths:
        ckpt_path = Path(ckpt_path)
        model_name, model, meta = load_checkpoint(ckpt_path, device)
        img_size = meta["img_size"]
        input_mode = meta["input_mode"]

        logits_plain, labels = collect_val_logits(
            model, val_df, images_root, device, use_tta=False, img_size=img_size, input_mode=input_mode
        )
        logits_tta, _ = collect_val_logits(
            model, val_df, images_root, device, use_tta=True, img_size=img_size, input_mode=input_mode
        )

        f1_plain = float(f1_score(labels.numpy(), logits_plain.argmax(dim=1).numpy(), average="macro", zero_division=0))
        f1_tta = float(f1_score(labels.numpy(), logits_tta.argmax(dim=1).numpy(), average="macro", zero_division=0))
        use_tta = f1_tta > f1_plain + 0.002
        chosen_logits = logits_tta if use_tta else logits_plain

        temp, bias, cal_mode, ece_before, ece_after, cal_probs = fit_calibration(chosen_logits, labels)
        cal_f1 = float(f1_score(labels.numpy(), cal_probs.argmax(axis=1), average="macro", zero_division=0))
        cpu_ms = measure_cpu_ms(model, img_size=img_size)
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

        candidates.append({
            "run_tag": ckpt_path.stem.replace("best_", ""),
            "model_name": model_name,
            "img_size": img_size,
            "input_mode": input_mode,
            "dropout": meta["dropout"],
            "use_aux_cell_type": meta["use_aux_cell_type"],
            "checkpoint_path": ckpt_path,
            "use_tta": use_tta,
            "val_f1_plain": round(f1_plain, 4),
            "val_f1_tta": round(f1_tta, 4),
            "val_macro_f1": round(cal_f1, 4),
            "val_accuracy": round(float(accuracy_score(labels.numpy(), cal_probs.argmax(axis=1))), 4),
            "cal_mode": cal_mode,
            "temperature": temp,
            "logit_bias": bias,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "cpu_ms": cpu_ms,
            "size_mb": size_mb,
            "raw_probs": F.softmax(chosen_logits, dim=1).numpy(),
            "cal_probs": cal_probs,
            "labels": labels.numpy(),
        })
        print(
            f"[{ckpt_path.stem:48s}] plain={f1_plain:.4f} tta={f1_tta:.4f} cal={cal_f1:.4f} "
            f"(TTA={use_tta}, {cal_mode}) | T={temp:.3f} ECE:{ece_before:.4f}->{ece_after:.4f} | CPU={cpu_ms}ms ({size_mb}MB)"
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    candidates.sort(key=lambda c: c["val_macro_f1"], reverse=True)

    all_candidates = candidates
    seen_arch = set()
    arch_candidates = []
    for item in all_candidates:
        if item["model_name"] not in seen_arch:
            seen_arch.add(item["model_name"])
            arch_candidates.append(item)

    best_single = arch_candidates[0]
    selected = [best_single]
    final_raw_probs = best_single["raw_probs"]
    final_cal_probs = best_single["cal_probs"]
    selection_mode = "single_model"
    ensemble_info = None

    best_pair = None
    for i in range(len(arch_candidates)):
        for j in range(i + 1, len(arch_candidates)):
            a, b = arch_candidates[i], arch_candidates[j]
            ens_mb = round(a["size_mb"] + b["size_mb"], 2)
            if ens_mb > max_ensemble_mb:
                continue
            ens_cal = 0.5 * (a["cal_probs"] + b["cal_probs"])
            ens_raw = 0.5 * (a["raw_probs"] + b["raw_probs"])
            ens_f1 = float(f1_score(a["labels"], ens_cal.argmax(axis=1), average="macro", zero_division=0))
            if best_pair is None or ens_f1 > best_pair["val_macro_f1"]:
                best_pair = {
                    "items": [a, b],
                    "models": [a["model_name"], b["model_name"]],
                    "val_macro_f1": round(ens_f1, 4),
                    "gain_over_single": round(ens_f1 - best_single["val_macro_f1"], 4),
                    "total_mb": ens_mb,
                    "ens_cal": ens_cal,
                    "ens_raw": ens_raw,
                }

    if best_pair is not None:
        ensemble_info = {
            "models": best_pair["models"],
            "val_macro_f1": best_pair["val_macro_f1"],
            "gain_over_single": best_pair["gain_over_single"],
            "total_mb": best_pair["total_mb"],
        }
        print(
            f"\n[Ensemble Check] {ensemble_info['models']}: Val F1={ensemble_info['val_macro_f1']:.4f} "
            f"(gain={ensemble_info['gain_over_single']:+.4f}, {ensemble_info['total_mb']}MB)"
        )
        if force_top2 or ensemble_info["gain_over_single"] >= ensemble_min_gain:
            selected = best_pair["items"]
            final_raw_probs = best_pair["ens_raw"]
            final_cal_probs = best_pair["ens_cal"]
            selection_mode = "top2_soft_voting_ensemble"

    decision_rule, cutpoints, oof_cut_f1, final_f1 = evaluate_oof_cutpoints(final_cal_probs, best_single["labels"])
    final_preds = (
        predict_with_cutpoints(final_cal_probs, cutpoints)
        if decision_rule == "ordinal_cutpoints"
        else final_cal_probs.argmax(axis=1)
    )
    print(f"[Decision Rule] {decision_rule} (OOF cutpoint F1={oof_cut_f1:.4f}, final Val F1={final_f1:.4f}, cuts={cutpoints})")

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    drop_keys = {"raw_probs", "cal_probs", "labels"}
    all_df = pd.DataFrame([{k: v for k, v in c.items() if k not in drop_keys} for c in all_candidates])
    all_df.to_csv(output_dir / "calibration_candidates.csv", index=False)

    cand_df = pd.DataFrame([{k: v for k, v in c.items() if k not in drop_keys} for c in arch_candidates])

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    x = np.arange(len(cand_df))
    w = 0.27
    ax.bar(x - w, cand_df["val_f1_plain"], width=w, label="Plain Val Macro F1")
    ax.bar(x, cand_df["val_f1_tta"], width=w, label="4-Way TTA Val Macro F1")
    ax.bar(x + w, cand_df["val_macro_f1"], width=w, label="Calibrated Val Macro F1")
    if ensemble_info is not None:
        ax.axhline(
            ensemble_info["val_macro_f1"], color="purple", linestyle="--",
            label=f"Top-2 Avg ({'+'.join(ensemble_info['models'])}) = {ensemble_info['val_macro_f1']:.3f}",
        )
    ax.axhline(0.75, color="green", linestyle=":", label="Target (0.75)")
    ax.set_xticks(x)
    ax.set_xticklabels(cand_df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 1.0); ax.set_ylabel("Validation Macro F1")
    ax.set_title("EL V3 Validation Comparison: Plain vs. TTA vs. Calibrated vs. Top-2 Avg")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "calibration_comparison.png", dpi=150)
    plt.close(fig)

    save_reliability_diagram(final_raw_probs, final_cal_probs, best_single["labels"], plots_dir / "reliability_diagram.png")
    thresholds = tune_review_thresholds(final_cal_probs, best_single["labels"], decision_rule=decision_rule, cutpoints=cutpoints)

    model_entries = []
    for idx, item in enumerate(selected, 1):
        frozen_name = "el_model.pth" if len(selected) == 1 else f"el_model_{idx}_{item['model_name']}.pth"
        raw_ckpt = torch.load(item["checkpoint_path"], map_location="cpu", weights_only=False)
        torch.save(raw_ckpt["state_dict"], output_dir / frozen_name)
        model_entries.append({
            "model_name": item["model_name"],
            "weights_file": frozen_name,
            "img_size": item["img_size"],
            "input_mode": item["input_mode"],
            "dropout": item["dropout"],
            "use_aux_cell_type": item["use_aux_cell_type"],
            "cal_mode": item["cal_mode"],
            "temperature": item["temperature"],
            "logit_bias": item["logit_bias"],
            "tta_enabled": item["use_tta"],
            "cpu_ms": item["cpu_ms"],
        })

    config = {
        "modality": "el",
        "pipeline_version": "v3",
        "selection_mode": selection_mode,
        "decision_rule": decision_rule,
        "ordinal_cutpoints": cutpoints,
        "models": model_entries,
        "img_size": selected[0]["img_size"],
        "input_mode": selected[0]["input_mode"],
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "class_names": CLASS_NAMES,
        "review_thresholds": {
            "conf_threshold": thresholds.get("conf_threshold", 0.55),
            "entropy_threshold": thresholds.get("entropy_threshold", 0.75),
            "flag_on_ensemble_disagreement": True,
        },
        "image_sanity_limits": {
            "min_aspect_ratio": 0.70,
            "max_aspect_ratio": 1.40,
            "color_diff_warn": 10.0,
            "color_diff_reject": 25.0,
        },
        "validation_summary": {
            "final_val_macro_f1": round(float(f1_score(best_single["labels"], final_preds, average="macro", zero_division=0)), 4),
            "final_val_accuracy": round(float(accuracy_score(best_single["labels"], final_preds)), 4),
            "ece_before": round(compute_ece(final_raw_probs, best_single["labels"]), 4),
            "ece_after": round(compute_ece(final_cal_probs, best_single["labels"]), 4),
            "oof_cutpoint_f1": oof_cut_f1,
            "threshold_stats": thresholds,
            "ensemble_check": ensemble_info,
        },
    }

    (output_dir / "el_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Selected: {selection_mode} ({[m['model_name'] for m in model_entries]})")
    print(
        f"       Val Macro F1 = {config['validation_summary']['final_val_macro_f1']} | "
        f"ECE: {config['validation_summary']['ece_before']} -> {config['validation_summary']['ece_after']}"
    )
    print(f"       Saved frozen weights + {output_dir / 'el_config.json'}")
    return config


def export_cv_ensemble(cv_report, output_dir, use_cutpoints=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_entries = []
    for idx, ckpt_str in enumerate(cv_report["fold_checkpoints"], 1):
        raw_ckpt = torch.load(ckpt_str, map_location="cpu", weights_only=False)
        model_name = raw_ckpt["model_name"]
        frozen_name = f"el_model_fold{idx}_{model_name}.pth"
        torch.save(raw_ckpt["state_dict"], output_dir / frozen_name)
        model_entries.append({
            "model_name": model_name,
            "weights_file": frozen_name,
            "img_size": int(raw_ckpt.get("img_size", get_model_img_size(model_name))),
            "input_mode": raw_ckpt.get("input_mode", DEFAULT_INPUT_MODE),
            "dropout": float(raw_ckpt.get("dropout", 0.5)),
            "use_aux_cell_type": bool(raw_ckpt.get("use_aux_cell_type", True)),
            "cal_mode": "identity",
            "temperature": 1.0,
            "logit_bias": [0.0] * NUM_CLASSES,
            "tta_enabled": False,
        })

    oof_argmax_f1 = cv_report["oof_argmax_metrics"]["macro_f1"]
    oof_cut_f1 = cv_report["oof_cutpoint_metrics"]["macro_f1"]
    pick_cuts = use_cutpoints and (oof_cut_f1 > oof_argmax_f1 + 0.005)

    config = {
        "modality": "el",
        "pipeline_version": "v3",
        "selection_mode": f"{len(model_entries)}fold_module_cv_ensemble",
        "decision_rule": "ordinal_cutpoints" if pick_cuts else "argmax",
        "ordinal_cutpoints": cv_report["oof_ordinal_cutpoints"] if pick_cuts else None,
        "models": model_entries,
        "img_size": model_entries[0]["img_size"],
        "input_mode": model_entries[0]["input_mode"],
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "class_names": CLASS_NAMES,
        "review_thresholds": {
            "conf_threshold": 0.55,
            "entropy_threshold": 0.75,
            "flag_on_ensemble_disagreement": True,
        },
        "image_sanity_limits": {
            "min_aspect_ratio": 0.70,
            "max_aspect_ratio": 1.40,
            "color_diff_warn": 10.0,
            "color_diff_reject": 25.0,
        },
        "cv_summary": {
            "dev_modules": cv_report["dev_modules"],
            "dev_cells": cv_report["dev_cells"],
            "oof_argmax_macro_f1": round(oof_argmax_f1, 4),
            "oof_cutpoint_macro_f1": round(oof_cut_f1, 4),
        },
    }
    (output_dir / "el_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Exported {len(model_entries)}-fold CV ensemble -> {output_dir / 'el_config.json'}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="*", type=Path)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--ensemble-min-gain", type=float, default=0.005)
    parser.add_argument("--max-ensemble-mb", type=float, default=220.0)
    parser.add_argument("--force-top2", action="store_true")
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
