"""Training and validation comparison pipeline for the SolarShield EL model.

Uses train.csv and val.csv only; test.csv stays frozen for final evaluation.
Automatically saves best checkpoints, JSON reports, CSV tables, and PNG plots
into el/model/artifacts/.
"""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

MODEL_DIR = Path(__file__).resolve().parent
EL_DIR = MODEL_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from elpv_dataset import ELPVDataset
from el_augmentations import DEFAULT_IMAGE_SIZE, get_el_transforms
from el_models import (
    NUM_CLASSES,
    SUPPORTED_MODELS,
    TRANSFORMER_MODELS,
    build_el_model,
    build_loss,
    set_backbone_trainable,
    split_param_groups,
)

MODULE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Module_Prepared"
BASELINE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Prepared"
DEFAULT_SPLITS_DIR = MODULE_SPLITS_DIR if MODULE_SPLITS_DIR.is_dir() else BASELINE_SPLITS_DIR
DEFAULT_IMAGES_ROOT = PROJECT_ROOT.parent / "elpv-dataset" / "src" / "elpv_dataset" / "data"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "artifacts"
# On Windows, num_workers=0 avoids spawn/Jupyter hangs and is fast for ~1,800 small PNGs
DEFAULT_WORKERS = 0 if os.name == "nt" else 2
SHORT_CLASS_NAMES = ["0 (No Defect)", "1/3 (Low)", "2/3 (High)", "1 (Defect)"]


def set_seed(seed=42):
    """Keep runs repeatable across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_splits(splits_dir):
    """Make sure no image or solar module leaks across train, val, and test."""
    splits_dir = Path(splits_dir)
    dfs = {name: pd.read_csv(splits_dir / f"{name}.csv") for name in ("train", "val", "test")}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        img_overlap = set(dfs[a]["image_path"]) & set(dfs[b]["image_path"])
        if img_overlap:
            raise ValueError(f"Leakage: {len(img_overlap)} images appear in both {a} and {b}.")

    if all("module_id" in df.columns for df in dfs.values()):
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            mod_overlap = set(dfs[a]["module_id"]) & set(dfs[b]["module_id"])
            if mod_overlap:
                raise ValueError(f"Module leakage: {sorted(mod_overlap)} in both {a} and {b}.")
        counts = {k: dfs[k]["module_id"].nunique() for k in ("train", "val", "test")}
        print(f"[OK] Module split verified (modules: {counts})")
    else:
        print("[WARNING] No 'module_id' column in CSVs — splits appear to be cell-level.")

    return dfs["train"], dfs["val"]


def make_dataloaders(
    splits_dir,
    images_root,
    preset="solar_standard",
    img_size=DEFAULT_IMAGE_SIZE,
    batch_size=32,
    use_weighted_sampler=False,
    num_workers=DEFAULT_WORKERS,
    seed=42,
):
    """Build train and validation DataLoaders with our EL augmentations."""
    splits_dir = Path(splits_dir)
    train_tf, eval_tf = get_el_transforms(img_size=img_size, preset=preset)
    train_ds = ELPVDataset(splits_dir / "train.csv", images_root, transform=train_tf)
    val_ds = ELPVDataset(splits_dir / "val.csv", images_root, transform=eval_tf)

    gen = torch.Generator().manual_seed(seed)
    sampler = None
    if use_weighted_sampler:
        labels = train_ds.data["label"].to_numpy()
        counts = np.bincount(labels, minlength=NUM_CLASSES)
        sampler = WeightedRandomSampler(1.0 / counts[labels], len(labels), replacement=True, generator=gen)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, shuffle=(sampler is None),
        num_workers=num_workers, pin_memory=pin, generator=gen,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    return train_loader, val_loader


def compute_metrics(y_true, y_pred, cell_types=None):
    """Return Macro F1, Accuracy, per-class precision/recall/F1, confusion matrix, and mono/poly F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = [0, 1, 2, 3]
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_precision": [float(x) for x in precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)],
        "per_class_recall": [float(x) for x in recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)],
        "per_class_f1": [float(x) for x in f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)],
        "class_support": [int((y_true == c).sum()) for c in labels],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if cell_types is not None:
        cell_types = np.asarray(cell_types)
        for kind in ("mono", "poly"):
            mask = cell_types == kind
            if mask.any():
                out[f"{kind}_macro_f1"] = float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0))
    return out


def cpu_state_dict(model):
    """Copy model weights to CPU so checkpoints stay portable across GPU/CPU machines."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_training_curves(history, save_path, title, warmup_epochs, best_epoch):
    """Save Train vs. Val Loss and Macro F1 curves as a PNG."""
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_f1 = [h["train_macro_f1"] for h in history]
    va_f1 = [h["val_macro_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(epochs, tr_loss, marker="o", markersize=3, label="Train Loss")
    ax1.plot(epochs, va_loss, marker="o", markersize=3, label="Val Loss")
    if warmup_epochs > 0:
        ax1.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="Unfreeze")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3); ax1.legend()

    ax2.plot(epochs, tr_f1, marker="o", markersize=3, label="Train Macro F1")
    ax2.plot(epochs, va_f1, marker="o", markersize=3, label="Val Macro F1")
    if warmup_epochs > 0:
        ax2.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="Unfreeze")
    ax2.axhline(0.75, color="green", linestyle=":", alpha=0.7, label="Target (0.75)")
    if best_epoch in epochs:
        idx = epochs.index(best_epoch)
        ax2.scatter([best_epoch], [va_f1[idx]], color="red", s=70, zorder=5, label=f"Best (ep {best_epoch})")
    ax2.set_title(f"{title} — Macro F1")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Macro F1")
    ax2.set_ylim(0, 1.0); ax2.grid(alpha=0.3); ax2.legend()

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm, save_path, title="Validation Confusion Matrix"):
    """Save a 4x4 confusion matrix heatmap PNG."""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(SHORT_CLASS_NAMES, rotation=25, ha="right")
    ax.set_yticklabels(SHORT_CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            color = "white" if cm[r, c] > cm.max() * 0.5 else "black"
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color=color, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_comparison_chart(table, x_col, save_path, title="EL Validation Comparison"):
    """Save a bar chart comparing Overall, Mono, and Poly Macro F1 across runs."""
    cols = [c for c in ("val_macro_f1", "val_mono_f1", "val_poly_f1") if c in table.columns]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    table.set_index(x_col)[cols].plot(kind="bar", ax=ax)
    ax.axhline(0.75, color="green", linestyle="--", alpha=0.8, label="Target (0.75)")
    ax.set_ylabel("Macro F1"); ax.set_ylim(0, 1.0)
    ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """Run one training epoch with mixed precision (GPU) and gradient clipping."""
    model.train()
    use_amp = device.type == "cuda"
    loss_sum, y_true, y_pred = 0.0, [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item() * len(targets)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    return loss_sum / len(loader.dataset), compute_metrics(y_true, y_pred)


@torch.inference_mode()
def evaluate_loader(model, loader, criterion, device, cell_types=None):
    """Run one validation epoch without gradients."""
    model.eval()
    loss_sum, y_true, y_pred = 0.0, [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)

        loss_sum += loss.item() * len(targets)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    return loss_sum / len(loader.dataset), compute_metrics(y_true, y_pred, cell_types=cell_types)


def train_model(
    model_name="resnet18",
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    loss_name="sqrt_ce_smooth",
    preset="solar_standard",
    use_weighted_sampler=False,
    warmup_epochs=5,
    finetune_epochs=25,
    patience=7,
    batch_size=32,
    num_workers=DEFAULT_WORKERS,
    seed=42,
):
    """Two-stage fine-tuning: warm up the head, then fine-tune with cosine decay + early stopping.

    Saves best checkpoint (.pth), full report (.json), training curves (.png), and confusion matrix (.png).
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use_weighted_sampler and loss_name != "ce":
        print("[WARNING] Using WeightedRandomSampler + weighted loss together can over-predict rare classes.")

    train_df, val_df = verify_splits(splits_dir)
    val_types = val_df["cell_type"].to_numpy() if "cell_type" in val_df.columns else None

    train_loader, val_loader = make_dataloaders(
        splits_dir, images_root, preset=preset, batch_size=batch_size,
        use_weighted_sampler=use_weighted_sampler, num_workers=num_workers, seed=seed,
    )

    model = build_el_model(model_name, num_classes=NUM_CLASSES, pretrained=True).to(device)
    criterion = build_loss(loss_name, train_df["label"].to_numpy(), device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{model_name}_{loss_name}_{preset}"
    ckpt_path = output_dir / f"best_{run_tag}.pth"

    # Transformers and ConvNeXt need a smaller learning rate and stronger weight decay
    is_transformer = model_name in TRANSFORMER_MODELS
    backbone_lr = 3e-5 if is_transformer else 1e-4
    head_lr = 3e-4 if is_transformer else 5e-4
    weight_decay = 0.05 if is_transformer else 1e-2

    history = []
    best_f1, best_metrics, best_epoch = -1.0, None, 0
    no_improve = 0
    t0 = time.time()

    print(f"\n=== Training {model_name} | loss={loss_name} | aug={preset} | device={device} ===")

    # Stage 1: train only the new 4-class head
    set_backbone_trainable(model, model_name, trainable=False)
    optimizer = torch.optim.AdamW(
        split_param_groups(model, model_name, backbone_lr=0.0, head_lr=1e-3),
        weight_decay=weight_decay,
    )
    for epoch in range(1, warmup_epochs + 1):
        tr_loss, tr_m = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types)
        history.append({
            "epoch": epoch, "stage": "warmup", "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "val_loss": va_loss,
            "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": va_m["macro_f1"], "val_acc": va_m["accuracy"],
        })
        print(f"[Warmup {epoch:02d}/{warmup_epochs}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} "
              f"va_f1={va_m['macro_f1']:.4f} va_acc={va_m['accuracy']:.4f}")
        if va_m["macro_f1"] > best_f1:
            best_f1, best_metrics, best_epoch = va_m["macro_f1"], va_m, epoch
            torch.save({"model_name": model_name, "state_dict": cpu_state_dict(model), "val_metrics": va_m}, ckpt_path)

    # Stage 2: unfreeze backbone with differential LR + 2-epoch warmup into cosine decay
    set_backbone_trainable(model, model_name, trainable=True)
    optimizer = torch.optim.AdamW(
        split_param_groups(model, model_name, backbone_lr=backbone_lr, head_lr=head_lr),
        weight_decay=weight_decay,
    )
    lr_warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, finetune_epochs - 2), eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [lr_warm, cosine], milestones=[2])

    for step in range(1, finetune_epochs + 1):
        epoch = warmup_epochs + step
        tr_loss, tr_m = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types)
        scheduler.step()

        history.append({
            "epoch": epoch, "stage": "finetune", "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "val_loss": va_loss,
            "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": va_m["macro_f1"], "val_acc": va_m["accuracy"],
        })
        print(f"[Finetune {step:02d}/{finetune_epochs}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} "
              f"va_f1={va_m['macro_f1']:.4f} va_acc={va_m['accuracy']:.4f}")

        if va_m["macro_f1"] > best_f1:
            best_f1, best_metrics, best_epoch = va_m["macro_f1"], va_m, epoch
            no_improve = 0
            torch.save({"model_name": model_name, "state_dict": cpu_state_dict(model), "val_metrics": va_m}, ckpt_path)
            print(f"   -> Best saved ({ckpt_path.name}, Val Macro F1={best_f1:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"   -> Early stopping after {patience} epochs without Val Macro F1 gain.")
                break

    # Save training curves & confusion matrix plots automatically
    save_training_curves(history, plots_dir / f"curves_{run_tag}.png", run_tag, warmup_epochs, best_epoch)
    save_confusion_matrix(best_metrics["confusion_matrix"], plots_dir / f"cm_{run_tag}.png", f"{run_tag} — Val CM")

    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    summary = {
        "run_tag": run_tag,
        "model_name": model_name,
        "loss_name": loss_name,
        "preset": preset,
        "best_epoch": best_epoch,
        "val_macro_f1": round(best_metrics["macro_f1"], 4),
        "val_accuracy": round(best_metrics["accuracy"], 4),
        "val_mono_f1": round(best_metrics.get("mono_macro_f1", 0.0), 4),
        "val_poly_f1": round(best_metrics.get("poly_macro_f1", 0.0), 4),
        "val_per_class_precision": [round(x, 4) for x in best_metrics["per_class_precision"]],
        "val_per_class_recall": [round(x, 4) for x in best_metrics["per_class_recall"]],
        "checkpoint_mb": size_mb,
        "train_seconds": round(time.time() - t0, 1),
        "checkpoint_path": str(ckpt_path),
    }

    report = {"summary": summary, "best_metrics": best_metrics, "history": history}
    (output_dir / f"report_{run_tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Finished {run_tag}: Best Val Macro F1={summary['val_macro_f1']} (ep {best_epoch}, {size_mb} MB)")
    print(f"Saved checkpoint + plots in {output_dir}\n")
    return summary


def compare_models(model_names, **kwargs):
    """Train several backbones on the exact same setup and save validation_comparison.csv + chart."""
    rows = [train_model(model_name=name, **kwargs) for name in model_names]
    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    out_dir = Path(kwargs.get("output_dir", DEFAULT_OUTPUT_DIR))
    table.to_csv(out_dir / "validation_comparison.csv", index=False)
    save_comparison_chart(
        table, "model_name", out_dir / "plots" / "model_comparison.png",
        title=f"EL Model Comparison (loss={kwargs.get('loss_name', 'sqrt_ce_smooth')})",
    )
    print("\n=== Validation Comparison ===")
    print(table[["model_name", "loss_name", "val_macro_f1", "val_accuracy", "val_mono_f1", "val_poly_f1", "checkpoint_mb"]])
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare SolarShield EL models.")
    parser.add_argument("--models", nargs="+", default=["resnet18"], choices=SUPPORTED_MODELS)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--loss", default="sqrt_ce_smooth",
                        choices=("ce", "weighted_ce", "weighted_ce_smooth", "sqrt_ce_smooth", "focal"))
    parser.add_argument("--preset", default="solar_standard", choices=("basic", "solar_standard", "solar_strong"))
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    compare_models(
        args.models,
        splits_dir=args.splits_dir,
        images_root=args.images_root,
        output_dir=args.output_dir,
        loss_name=args.loss,
        preset=args.preset,
        use_weighted_sampler=args.weighted_sampler,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
