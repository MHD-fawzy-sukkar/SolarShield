"""Train and benchmark Thermal PV classification models under identical conditions.

Implements:
  - Weighted Cross-Entropy Loss (capped inverse-frequency weights from train split only)
  - Optional Label Smoothing, Mixup, strong thermal augmentations, EMA, 2-stage warmup,
    differential LR, CosineAnnealingLR / ReduceLROnPlateau, and 4-way TTA evaluation
  - AdamW Optimizer with zero weight decay on normalization & bias parameters
  - Early Stopping & best-checkpoint selection strictly by Validation Macro-F1
  - Mixed-precision (AMP) GPU training for CUDA-enabled environments

Example (v2 regularized):
  python thermal/model/train_thermal.py --models efficientnet_b0 --run-tag aspect_96x160_ch1_v2 ^
    --epochs 40 --lr 1.5e-4 --head-lr-mult 4.0 --weight-decay 1e-2 --dropout 0.35 ^
    --label-smoothing 0.08 --strong-aug --mixup-alpha 0.2 --mixup-prob 0.3 ^
    --warmup-freeze-epochs 2 --scheduler cosine --ema-decay 0.995 --tta-eval
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from download_data import PROCESSED_DIR, RAW_DIR
from thermal_augmentations import (
    SUPPORTED_INPUT_MODES,
    get_thermal_eval_transform,
    get_thermal_train_transform,
    get_tta_batch,
)
from thermal_dataset import (
    NUM_CLASSES,
    THERMAL_CLASSES,
    ThermalSolarDataset,
    compute_capped_class_weights,
    compute_train_normalization_stats,
    resolve_data_root,
)
from thermal_models import (
    ALL_MODELS,
    build_optimizer_param_groups,
    build_thermal_model,
    set_backbone_trainable,
)

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = MODEL_DIR / "runs"
DEFAULT_ARTIFACTS_DIR = MODEL_DIR / "artifacts"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class ModelEMA:
    """Exponential Moving Average of model weights for smoother generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ema_p, p in zip(self.module.parameters(), model.parameters()):
            ema_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for ema_b, b in zip(self.module.buffers(), model.buffers()):
            ema_b.copy_(b)


def _plot_training_curves(history: list[dict], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_f1 = [h["train_macro_f1"] for h in history]
    val_f1 = [h["val_macro_f1"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted CE Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_f1, label="Train Macro-F1", marker="o", markersize=3)
    axes[1].plot(epochs, val_f1, label="Val Macro-F1", marker="s", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1-Score")
    axes[1].set_title(f"{title} — Macro F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    use_tta: bool = False,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_logits = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if use_tta:
                views = get_tta_batch(images)
                logits = torch.stack([model(v) for v in views], dim=0).mean(dim=0)
            else:
                logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    preds_np = logits_np.argmax(axis=1)
    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(labels_np, preds_np))
    macro_f1 = float(f1_score(labels_np, preds_np, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, logits_np, labels_np


def _make_optimizer_and_scheduler(
    model: nn.Module,
    model_name: str,
    base_lr: float,
    head_lr: float,
    args: argparse.Namespace,
    remaining_epochs: int,
):
    param_groups = build_optimizer_param_groups(
        model=model,
        model_name=model_name,
        backbone_lr=base_lr,
        head_lr=head_lr,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, remaining_epochs),
            eta_min=1e-6,
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=args.lr_patience,
            min_lr=1e-6,
        )
    return optimizer, scheduler


def train_single_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    run_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    norm_mean: list[float],
    norm_std: list[float],
) -> dict:
    seed_everything(args.seed)
    model_out = run_dir / model_name
    model_out.mkdir(parents=True, exist_ok=True)

    pretrained = (model_name != "compact_cnn") and (not args.no_pretrained)
    model = build_thermal_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        in_channels=args.in_channels,
        pretrained=pretrained,
        dropout=args.dropout,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=args.label_smoothing,
    )
    # Unsmoothed validation criterion for clean loss comparability across experiments
    val_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    base_lr = args.compact_lr if model_name == "compact_cnn" else args.lr
    head_lr = base_lr if model_name == "compact_cnn" else base_lr * args.head_lr_mult
    warmup_epochs = args.warmup_freeze_epochs if pretrained else 0

    if warmup_epochs > 0:
        set_backbone_trainable(model, model_name, trainable=False)
        optimizer, scheduler = _make_optimizer_and_scheduler(
            model, model_name, base_lr, head_lr, args, remaining_epochs=warmup_epochs
        )
    else:
        optimizer, scheduler = _make_optimizer_and_scheduler(
            model, model_name, base_lr, head_lr, args, remaining_epochs=args.epochs
        )

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = 999.0
    best_train_f1 = 0.0
    best_epoch = 0
    best_val_logits = None
    best_val_labels = None
    best_used_ema = False
    epochs_no_improve = 0
    history: list[dict] = []

    print(
        f"\n{'='*76}\n"
        f"Training {model_name} | pretrained={pretrained} | params={param_count:,} | "
        f"input={args.input_mode} | lr={base_lr} (head={head_lr}) | wd={args.weight_decay} | "
        f"ls={args.label_smoothing} | mixup={args.mixup_alpha} | ema={args.ema_decay} | "
        f"sched={args.scheduler}\n"
        f"{'='*76}"
    )
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        if warmup_epochs > 0 and epoch == warmup_epochs + 1:
            print(f"--- Unfreezing full backbone for {model_name} at epoch {epoch} ---")
            set_backbone_trainable(model, model_name, trainable=True)
            optimizer, scheduler = _make_optimizer_and_scheduler(
                model,
                model_name,
                base_lr,
                head_lr,
                args,
                remaining_epochs=args.epochs - warmup_epochs,
            )
            if ema is not None:
                ema = ModelEMA(model, decay=args.ema_decay)

        model.train()
        running_loss = 0.0
        seen = 0
        train_preds = []
        train_targets = []

        pbar = tqdm(
            train_loader,
            desc=f"[{model_name}] Ep {epoch:02d}/{args.epochs}",
            leave=False,
            disable=args.quiet,
        )
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            use_mixup = (
                args.mixup_alpha > 0
                and random.random() < args.mixup_prob
                and epoch > warmup_epochs
            )
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if use_mixup:
                    lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
                    perm = torch.randperm(images.size(0), device=device)
                    mixed_x = lam * images + (1.0 - lam) * images[perm]
                    logits = model(mixed_x)
                    loss = lam * criterion(logits, labels) + (1.0 - lam) * criterion(logits, labels[perm])
                else:
                    logits = model(images)
                    loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            bs = labels.size(0)
            running_loss += loss.item() * bs
            seen += bs
            if not use_mixup:
                train_preds.append(logits.detach().argmax(dim=1).cpu().numpy())
                train_targets.append(labels.detach().cpu().numpy())

        train_loss = running_loss / max(1, seen)
        if train_preds:
            tr_p = np.concatenate(train_preds)
            tr_y = np.concatenate(train_targets)
            train_acc = float(accuracy_score(tr_y, tr_p))
            train_f1 = float(f1_score(tr_y, tr_p, average="macro", zero_division=0))
        else:
            train_acc, train_f1 = 0.0, 0.0

        eval_model = ema.module if (ema is not None and epoch > warmup_epochs) else model
        val_loss, val_acc, val_f1, val_logits, val_labels = evaluate_loader(
            eval_model, val_loader, val_criterion, device, use_amp, use_tta=False
        )
        # If EMA is active, also check raw model and keep whichever is better on val Macro-F1
        used_ema_this_ep = (eval_model is not model)
        if used_ema_this_ep:
            raw_vl, raw_va, raw_vf1, raw_logits, raw_labels = evaluate_loader(
                model, val_loader, val_criterion, device, use_amp, use_tta=False
            )
            if raw_vf1 > val_f1:
                val_loss, val_acc, val_f1, val_logits, val_labels = (
                    raw_vl, raw_va, raw_vf1, raw_logits, raw_labels
                )
                eval_model = model
                used_ema_this_ep = False

        current_lr = optimizer.param_groups[0]["lr"]
        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_f1)

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_macro_f1": round(train_f1, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "used_ema": used_ema_this_ep,
        }
        history.append(row)

        improved = val_f1 > (best_val_f1 + 1e-4)
        marker = "*" if improved else ""
        ema_tag = "[EMA]" if used_ema_this_ep else "     "
        print(
            f"Ep {epoch:02d}/{args.epochs} | lr={current_lr:.2e} | "
            f"tr_loss={train_loss:.4f} tr_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} {ema_tag} {marker}"
        )

        if improved:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_train_f1 = train_f1
            best_epoch = epoch
            best_val_logits = val_logits
            best_val_labels = val_labels
            best_used_ema = used_ema_this_ep
            epochs_no_improve = 0
            torch.save(eval_model.state_dict(), model_out / "best_weights.pt")
        else:
            if epoch > warmup_epochs:
                epochs_no_improve += 1
                if epochs_no_improve >= args.early_stopping_patience:
                    print(f"Early stopping triggered for {model_name} at epoch {epoch} (best epoch: {best_epoch}).")
                    break

    elapsed_sec = time.perf_counter() - t_start
    weights_path = model_out / "best_weights.pt"
    size_mb = weights_path.stat().st_size / (1024 * 1024)

    tta_val_f1 = None
    tta_val_acc = None
    tta_val_loss = None
    if args.tta_eval:
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        tta_vl, tta_va, tta_vf1, tta_logits, tta_labels = evaluate_loader(
            model, val_loader, val_criterion, device, use_amp, use_tta=True
        )
        tta_val_loss = round(tta_vl, 5)
        tta_val_acc = round(tta_va, 5)
        tta_val_f1 = round(tta_vf1, 5)
        print(
            f">>> 4-way TTA on best {model_name} checkpoint: "
            f"val_loss={tta_vl:.4f} | val_acc={tta_va:.4f} | val_f1={tta_vf1:.4f} "
            f"(single-view={best_val_f1:.4f}, delta={tta_vf1 - best_val_f1:+.4f})"
        )
        np.savez_compressed(
            model_out / "val_logits_tta.npz",
            logits=tta_logits,
            labels=tta_labels,
        )

    np.savez_compressed(
        model_out / "val_logits.npz",
        logits=best_val_logits,
        labels=best_val_labels,
    )
    (model_out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    _plot_training_curves(history, model_out / "training_curves.png", model_name)

    meta = {
        "model_name": model_name,
        "pretrained": pretrained,
        "input_mode": args.input_mode,
        "in_channels": args.in_channels,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "strong_aug": args.strong_aug,
        "mixup_alpha": args.mixup_alpha,
        "ema_decay": args.ema_decay,
        "scheduler": args.scheduler,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "class_names": THERMAL_CLASSES,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_used_ema": best_used_ema,
        "best_train_macro_f1": round(best_train_f1, 5),
        "best_val_loss": round(best_val_loss, 5),
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_val_acc": round(best_val_acc, 5),
        "train_val_f1_gap": round(best_train_f1 - best_val_f1, 5),
        "tta_val_loss": tta_val_loss,
        "tta_val_acc": tta_val_acc,
        "tta_val_macro_f1": tta_val_f1,
        "param_count": param_count,
        "weights_size_mb": round(size_mb, 3),
        "train_seconds": round(elapsed_sec, 2),
    }
    (model_out / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Mirror lightweight training documentation & curves into artifacts/02_training/<run_tag>/<model_name>/
    art_model_dir = DEFAULT_ARTIFACTS_DIR / "02_training" / run_dir.name / model_name
    art_model_dir.mkdir(parents=True, exist_ok=True)
    (art_model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (art_model_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _plot_training_curves(history, art_model_dir / "training_curves.png", model_name)
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Thermal PV models on InfraredSolarModules.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help=f"Model names to train, or 'all'. Choices: {', '.join(ALL_MODELS)}",
    )
    parser.add_argument("--input-mode", choices=SUPPORTED_INPUT_MODES, default="aspect_96x160")
    parser.add_argument("--in-channels", type=int, choices=[1, 3], default=1)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial backbone LR for pretrained models.")
    parser.add_argument("--head-lr-mult", type=float, default=1.0, help="Classifier head LR multiplier.")
    parser.add_argument("--compact-lr", type=float, default=1e-3, help="Initial LR for compact_cnn.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--strong-aug", action="store_true", help="Enable RandomAffine + thermal radiometric jitter.")
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--mixup-prob", type=float, default=0.3)
    parser.add_argument("--warmup-freeze-epochs", type=int, default=0)
    parser.add_argument("--scheduler", choices=["plateau", "cosine"], default="plateau")
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--tta-eval", action="store_true", help="Also evaluate best checkpoint with 4-way TTA.")
    parser.add_argument("--weight-cap", type=float, default=10.0)
    parser.add_argument("--weight-power", type=float, default=0.75)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-vflip", action="store_true")
    parser.add_argument("--max-rotation", type=float, default=10.0)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_models = list(ALL_MODELS) if "all" in args.models else args.models
    for m in selected_models:
        if m not in ALL_MODELS:
            raise ValueError(f"Unknown model '{m}'. Valid choices: {ALL_MODELS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = resolve_data_root(args.raw_dir)
    train_csv = args.processed_dir / "train.csv"
    val_csv = args.processed_dir / "validation.csv"

    run_tag = args.run_tag or f"{args.input_mode}_ch{args.in_channels}"
    run_dir = DEFAULT_RUNS_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    print("Computing exact training-set normalization statistics (train split only)...")
    norm_mean, norm_std = compute_train_normalization_stats(
        train_csv=train_csv,
        data_root=data_root,
        in_channels=args.in_channels,
    )
    print(f"Train stats -> mean={norm_mean}, std={norm_std}")

    class_weights = compute_capped_class_weights(
        train_csv=train_csv,
        max_weight=args.weight_cap,
        power=args.weight_power,
    )

    train_tf = get_thermal_train_transform(
        input_mode=args.input_mode,
        mean=norm_mean,
        std=norm_std,
        enable_vflip=not args.no_vflip,
        max_rotation_deg=args.max_rotation,
        strong_aug=args.strong_aug,
    )
    eval_tf = get_thermal_eval_transform(
        input_mode=args.input_mode,
        mean=norm_mean,
        std=norm_std,
    )

    train_ds = ThermalSolarDataset(train_csv, data_root, transform=train_tf, in_channels=args.in_channels)
    val_ds = ThermalSolarDataset(val_csv, data_root, transform=eval_tf, in_channels=args.in_channels)

    pin_mem = device.type == "cuda"
    workers = args.num_workers if os.name != "nt" or args.num_workers >= 0 else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_mem,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_mem,
        persistent_workers=workers > 0,
    )

    exp_config = {
        "run_tag": run_tag,
        "input_mode": args.input_mode,
        "in_channels": args.in_channels,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "class_names": THERMAL_CLASSES,
        "class_weights": {c: round(w, 4) for c, w in zip(THERMAL_CLASSES, class_weights.tolist())},
        "weight_cap": args.weight_cap,
        "weight_power": args.weight_power,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "head_lr_mult": args.head_lr_mult,
        "compact_lr": args.compact_lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "strong_aug": args.strong_aug,
        "mixup_alpha": args.mixup_alpha,
        "mixup_prob": args.mixup_prob,
        "warmup_freeze_epochs": args.warmup_freeze_epochs,
        "scheduler": args.scheduler,
        "ema_decay": args.ema_decay,
        "tta_eval": args.tta_eval,
        "enable_vflip": not args.no_vflip,
        "max_rotation_deg": args.max_rotation,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
    }
    (run_dir / "experiment_config.json").write_text(json.dumps(exp_config, indent=2), encoding="utf-8")

    art_train_dir = DEFAULT_ARTIFACTS_DIR / "02_training" / run_tag
    art_train_dir.mkdir(parents=True, exist_ok=True)
    (art_train_dir / "experiment_config.json").write_text(json.dumps(exp_config, indent=2), encoding="utf-8")

    summaries = []
    for model_name in selected_models:
        summary = train_single_model(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            run_dir=run_dir,
            args=args,
            device=device,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        summaries.append(summary)

    summary_path = run_dir / "benchmark_val_summary.json"
    existing_map = {}
    if summary_path.is_file():
        for item in json.loads(summary_path.read_text(encoding="utf-8")):
            existing_map[item["model_name"]] = item
    for item in summaries:
        existing_map[item["model_name"]] = item
    merged = sorted(existing_map.values(), key=lambda x: -x["best_val_macro_f1"])
    summary_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    (art_train_dir / "benchmark_val_summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")

    md_lines = [
        f"# Thermal Training Validation Benchmark — `{run_tag}`",
        "",
        f"- **Input Mode:** `{args.input_mode}` | **Channels:** `{args.in_channels}` | **Seed:** `{args.seed}`",
        "",
        "| Model | Best Ep | Val Macro-F1 | Val Acc | Val Loss | Train-Val F1 Gap | TTA Val F1 | Size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in merged:
        tta_str = f"{r['tta_val_macro_f1']:.4f}" if r.get("tta_val_macro_f1") is not None else "—"
        md_lines.append(
            f"| {r['model_name']} | {r['best_epoch']} | **{r['best_val_macro_f1']:.4f}** | "
            f"{r['best_val_acc']:.4f} | {r.get('best_val_loss', 0):.4f} | "
            f"{r.get('train_val_f1_gap', 0):+.3f} | {tta_str} | {r['weights_size_mb']:.2f} |"
        )
    (art_train_dir / "benchmark_val_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved training documentation artifacts -> {art_train_dir}")

    print("\n=== Validation Benchmark Summary ===")
    print(f"{'Model':20s} | {'Val F1':>7s} | {'Val Acc':>7s} | {'ValLoss':>7s} | {'F1 Gap':>7s} | {'TTA F1':>7s}")
    print("-" * 72)
    for r in merged:
        tta_str = f"{r['tta_val_macro_f1']:7.4f}" if r.get("tta_val_macro_f1") is not None else "      -"
        print(
            f"{r['model_name']:20s} | {r['best_val_macro_f1']:7.4f} | {r['best_val_acc']:7.4f} | "
            f"{r.get('best_val_loss', 0):7.4f} | {r.get('train_val_f1_gap', 0):+7.3f} | {tta_str}"
        )


if __name__ == "__main__":
    main()
