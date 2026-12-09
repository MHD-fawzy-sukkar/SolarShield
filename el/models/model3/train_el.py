import argparse
import copy
import gc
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
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MODEL_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODEL_DIR.parent
EL_DIR = MODELS_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import DEFAULT_INPUT_MODE, get_el_transforms, get_model_img_size
from el_models import (
    NUM_CLASSES,
    SUPPORTED_LOSSES,
    SUPPORTED_MODELS,
    TRANSFORMER_MODELS,
    build_el_model,
    build_loss,
    count_trainable_params,
    set_backbone_stage,
    split_param_groups,
)

MODULE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Module_Prepared"
BASELINE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Prepared"
DEFAULT_SPLITS_DIR = MODULE_SPLITS_DIR if MODULE_SPLITS_DIR.is_dir() else BASELINE_SPLITS_DIR
DEFAULT_IMAGES_ROOT = PROJECT_ROOT.parent / "elpv-dataset" / "src" / "elpv_dataset" / "data"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "artifacts"
DEFAULT_WORKERS = 0 if os.name == "nt" else 2
SHORT_CLASS_NAMES = ["0 (No Defect)", "1/3 (Low)", "2/3 (High)", "1 (Defect)"]
ORDINAL_LEVELS = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ELPVMultiTaskDataset(Dataset):
    def __init__(self, dataframe, root_dir, transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        with Image.open(self.root_dir / row["image_path"]) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["label"])
        cell_type = 1.0 if str(row.get("cell_type", "mono")).lower() == "poly" else 0.0
        return image, torch.tensor(label, dtype=torch.long), torch.tensor(cell_type, dtype=torch.float32)


class ModelEMA:
    def __init__(self, model, decay=0.992):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def verify_splits(splits_dir):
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


def make_dataloaders_from_dfs(
    train_df,
    val_df,
    images_root,
    preset="el_domain_rand",
    img_size=300,
    input_mode=DEFAULT_INPUT_MODE,
    batch_size=32,
    sampler_power=0.25,
    num_workers=DEFAULT_WORKERS,
    seed=42,
):
    train_tf, eval_tf = get_el_transforms(img_size=img_size, preset=preset, input_mode=input_mode)
    train_ds = ELPVMultiTaskDataset(train_df, images_root, transform=train_tf)
    val_ds = ELPVMultiTaskDataset(val_df, images_root, transform=eval_tf)

    gen = torch.Generator().manual_seed(seed)
    sampler = None
    if sampler_power > 0.0:
        labels = train_ds.data["label"].to_numpy()
        counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
        sample_weights = 1.0 / np.power(counts[labels], sampler_power)
        sampler = WeightedRandomSampler(sample_weights, len(labels), replacement=True, generator=gen)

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


def make_dataloaders(
    splits_dir,
    images_root,
    preset="el_domain_rand",
    img_size=300,
    input_mode=DEFAULT_INPUT_MODE,
    batch_size=32,
    sampler_power=0.25,
    num_workers=DEFAULT_WORKERS,
    seed=42,
):
    splits_dir = Path(splits_dir)
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    return make_dataloaders_from_dfs(
        train_df, val_df, images_root, preset=preset, img_size=img_size,
        input_mode=input_mode, batch_size=batch_size, sampler_power=sampler_power,
        num_workers=num_workers, seed=seed,
    )


def compute_metrics(y_true, y_pred, cell_types=None):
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


def fit_ordinal_cutpoints(probs, labels):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    scores = (probs * ORDINAL_LEVELS).sum(axis=1)

    best_f1 = -1.0
    best_cuts = (0.20, 0.50, 0.80)
    for t1 in np.linspace(0.12, 0.42, 16):
        for t2 in np.linspace(0.36, 0.70, 18):
            if t2 <= t1 + 0.08:
                continue
            for t3 in np.linspace(0.62, 0.90, 15):
                if t3 <= t2 + 0.08:
                    continue
                preds = np.digitize(scores, [t1, t2, t3])
                score = float(f1_score(labels, preds, average="macro", zero_division=0))
                if score > best_f1:
                    best_f1 = score
                    best_cuts = (round(float(t1), 4), round(float(t2), 4), round(float(t3), 4))
    return list(best_cuts), round(best_f1, 4)


def predict_with_cutpoints(probs, cutpoints):
    probs = np.asarray(probs, dtype=np.float64)
    scores = (probs * ORDINAL_LEVELS).sum(axis=1)
    return np.digitize(scores, cutpoints)


def cpu_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_training_curves(history, save_path, title, warmup_epochs, best_epoch):
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_f1 = [h["train_macro_f1"] for h in history]
    va_f1 = [h["val_macro_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(epochs, tr_loss, marker="o", markersize=3, label="Train Loss")
    ax1.plot(epochs, va_loss, marker="o", markersize=3, label="Val Loss")
    if warmup_epochs > 0:
        ax1.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="Partial Unfreeze")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3); ax1.legend()

    ax2.plot(epochs, tr_f1, marker="o", markersize=3, label="Train Macro F1")
    ax2.plot(epochs, va_f1, marker="o", markersize=3, label="Val Macro F1")
    if warmup_epochs > 0:
        ax2.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="Partial Unfreeze")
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


def save_comparison_chart(table, x_col, save_path, title="EL Validation Comparison (V3)"):
    cols = [c for c in ("val_macro_f1", "val_mono_f1", "val_poly_f1") if c in table.columns]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    table.set_index(x_col)[cols].plot(kind="bar", ax=ax)
    ax.axhline(0.75, color="green", linestyle="--", alpha=0.8, label="Target (0.75)")
    ax.set_ylabel("Macro F1"); ax.set_ylim(0, 1.0)
    ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    aux_weight=0.15,
    mixup_alpha=0.4,
    mixup_prob=0.6,
    ema=None,
):
    model.train()
    use_amp = device.type == "cuda"
    loss_sum, y_true, y_pred = 0.0, [], []

    for images, targets, cell_types in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        cell_types = cell_types.to(device, non_blocking=True)

        use_mixup = mixup_alpha > 0.0 and len(targets) > 1 and random.random() < mixup_prob
        if use_mixup:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            lam = max(lam, 1.0 - lam)
            perm = torch.randperm(images.size(0), device=device)
            mixed_images = lam * images + (1.0 - lam) * images[perm]
            targets_b = targets[perm]
            types_b = cell_types[perm]
        else:
            mixed_images = images

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits, aux_logit = model.forward_train(mixed_images)

        logits_f = logits.float()
        aux_f = aux_logit.float() if aux_logit is not None else None
        if use_mixup:
            main_loss = lam * criterion(logits_f, targets) + (1.0 - lam) * criterion(logits_f, targets_b)
            if aux_f is not None and aux_weight > 0.0:
                aux_loss = (
                    lam * F.binary_cross_entropy_with_logits(aux_f, cell_types)
                    + (1.0 - lam) * F.binary_cross_entropy_with_logits(aux_f, types_b)
                )
                loss = main_loss + aux_weight * aux_loss
            else:
                loss = main_loss
        else:
            main_loss = criterion(logits_f, targets)
            if aux_f is not None and aux_weight > 0.0:
                aux_loss = F.binary_cross_entropy_with_logits(aux_f, cell_types)
                loss = main_loss + aux_weight * aux_loss
            else:
                loss = main_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update(model)

        loss_sum += loss.item() * len(targets)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits_f.argmax(dim=1).cpu().tolist())

    return loss_sum / len(loader.dataset), compute_metrics(y_true, y_pred)


@torch.inference_mode()
def evaluate_loader(model, loader, criterion, device, cell_types=None):
    model.eval()
    loss_sum, y_true, y_pred, logits_all = 0.0, [], [], []

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images).float()
        loss = criterion(logits, targets)

        loss_sum += loss.item() * len(targets)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        logits_all.append(logits.cpu())

    metrics = compute_metrics(y_true, y_pred, cell_types=cell_types)
    metrics["logits"] = torch.cat(logits_all, dim=0)
    return loss_sum / len(loader.dataset), metrics


def _strip_logits(metrics):
    return {k: v for k, v in metrics.items() if k != "logits"}


def train_model(
    model_name="resnet18",
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    loss_name="binomial_ordinal",
    preset="el_domain_rand",
    input_mode=DEFAULT_INPUT_MODE,
    img_size=None,
    finetune_stage="partial",
    sampler_power=0.25,
    dropout=0.5,
    aux_weight=0.15,
    mixup_alpha=0.4,
    mixup_prob=0.6,
    use_ema=True,
    ema_decay=0.992,
    warmup_epochs=5,
    finetune_epochs=25,
    patience=10,
    batch_size=32,
    num_workers=DEFAULT_WORKERS,
    seed=42,
    train_df=None,
    val_df=None,
    run_tag=None,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_size = int(img_size) if img_size is not None else get_model_img_size(model_name)

    if train_df is None or val_df is None:
        train_df, val_df = verify_splits(splits_dir)
    val_types = val_df["cell_type"].to_numpy() if "cell_type" in val_df.columns else None

    train_loader, val_loader = make_dataloaders_from_dfs(
        train_df, val_df, images_root, preset=preset, img_size=resolved_size,
        input_mode=input_mode, batch_size=batch_size, sampler_power=sampler_power,
        num_workers=num_workers, seed=seed,
    )

    use_aux = aux_weight > 0.0
    model = build_el_model(
        model_name, num_classes=NUM_CLASSES, pretrained=True,
        dropout=dropout, use_aux_cell_type=use_aux,
    ).to(device)
    use_loss_weights = (sampler_power <= 0.0)
    criterion = build_loss(loss_name, train_df["label"].to_numpy(), device, use_class_weights=use_loss_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    run_tag = run_tag or f"{model_name}_{loss_name}_{preset}_{input_mode}_{resolved_size}"
    ckpt_path = output_dir / f"best_{run_tag}.pth"

    is_transformer = model_name in TRANSFORMER_MODELS
    backbone_lr = 2e-5 if is_transformer else 5e-5
    head_lr = 2e-4 if is_transformer else 4e-4
    weight_decay = 0.08 if is_transformer else 0.05

    history = []
    best_f1, best_metrics, best_epoch = -1.0, None, 0
    no_improve = 0
    t0 = time.time()
    total_epochs = warmup_epochs + finetune_epochs

    print(
        f"\n=== Training {model_name} ({resolved_size}px, {input_mode}, {finetune_stage}) | "
        f"loss={loss_name} | aug={preset} | epochs={total_epochs} | device={device} ==="
    )

    set_backbone_stage(model, model_name, stage="warmup")
    optimizer = torch.optim.AdamW(
        split_param_groups(model, model_name, backbone_lr=0.0, head_lr=8e-4),
        weight_decay=weight_decay,
    )
    for epoch in range(1, warmup_epochs + 1):
        tr_loss, tr_m = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            aux_weight=aux_weight, mixup_alpha=0.0, mixup_prob=0.0, ema=None,
        )
        va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types)
        history.append({
            "epoch": epoch, "stage": "warmup", "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "val_loss": va_loss,
            "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": va_m["macro_f1"], "val_acc": va_m["accuracy"],
        })
        print(
            f"[Warmup   {epoch:02d}/{warmup_epochs}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} "
            f"tr_f1={tr_m['macro_f1']:.4f} va_f1={va_m['macro_f1']:.4f} va_acc={va_m['accuracy']:.4f}"
        )
        if va_m["macro_f1"] > best_f1:
            best_f1, best_metrics, best_epoch = va_m["macro_f1"], _strip_logits(va_m), epoch
            torch.save({
                "model_name": model_name,
                "img_size": resolved_size,
                "input_mode": input_mode,
                "dropout": dropout,
                "use_aux_cell_type": use_aux,
                "finetune_stage": finetune_stage,
                "state_dict": cpu_state_dict(model),
                "val_metrics": best_metrics,
            }, ckpt_path)

    set_backbone_stage(model, model_name, stage=finetune_stage)
    tr_params, tot_params = count_trainable_params(model)
    print(f"   -> Unfroze '{finetune_stage}' stage: {tr_params / 1e6:.2f}M / {tot_params / 1e6:.2f}M trainable params")

    optimizer = torch.optim.AdamW(
        split_param_groups(model, model_name, backbone_lr=backbone_lr, head_lr=head_lr),
        weight_decay=weight_decay,
    )
    lr_warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.25, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, finetune_epochs - 2), eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [lr_warm, cosine], milestones=[2])
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None

    for step in range(1, finetune_epochs + 1):
        epoch = warmup_epochs + step
        tr_loss, tr_m = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            aux_weight=aux_weight, mixup_alpha=mixup_alpha, mixup_prob=mixup_prob, ema=ema,
        )
        va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types)
        chosen_model = model
        chosen_loss, chosen_m, source_tag = va_loss, va_m, "raw"

        if ema is not None:
            ema_loss, ema_m = evaluate_loader(ema.ema, val_loader, criterion, device, cell_types=val_types)
            if ema_m["macro_f1"] >= va_m["macro_f1"]:
                chosen_model = ema.ema
                chosen_loss, chosen_m, source_tag = ema_loss, ema_m, "ema"

        scheduler.step()
        history.append({
            "epoch": epoch, "stage": "finetune", "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "val_loss": chosen_loss,
            "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": chosen_m["macro_f1"],
            "val_acc": chosen_m["accuracy"], "eval_source": source_tag,
        })
        print(
            f"[Finetune {step:02d}/{finetune_epochs}] tr_loss={tr_loss:.4f} va_loss={chosen_loss:.4f} "
            f"tr_f1={tr_m['macro_f1']:.4f} va_f1={chosen_m['macro_f1']:.4f} ({source_tag}) va_acc={chosen_m['accuracy']:.4f}"
        )

        if chosen_m["macro_f1"] > best_f1:
            best_f1, best_metrics, best_epoch = chosen_m["macro_f1"], _strip_logits(chosen_m), epoch
            no_improve = 0
            torch.save({
                "model_name": model_name,
                "img_size": resolved_size,
                "input_mode": input_mode,
                "dropout": dropout,
                "use_aux_cell_type": use_aux,
                "finetune_stage": finetune_stage,
                "state_dict": cpu_state_dict(chosen_model),
                "val_metrics": best_metrics,
            }, ckpt_path)
            print(f"   -> Best saved ({ckpt_path.name}, Val Macro F1={best_f1:.4f}, {source_tag})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"   -> Early stopping after {patience} epochs without Val Macro F1 gain.")
                break

    save_training_curves(history, plots_dir / f"curves_{run_tag}.png", run_tag, warmup_epochs, best_epoch)
    save_confusion_matrix(best_metrics["confusion_matrix"], plots_dir / f"cm_{run_tag}.png", f"{run_tag} — Val CM")

    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    summary = {
        "run_tag": run_tag,
        "model_name": model_name,
        "img_size": resolved_size,
        "input_mode": input_mode,
        "loss_name": loss_name,
        "preset": preset,
        "finetune_stage": finetune_stage,
        "best_epoch": best_epoch,
        "val_macro_f1": round(best_metrics["macro_f1"], 4),
        "val_accuracy": round(best_metrics["accuracy"], 4),
        "val_mono_f1": round(best_metrics.get("mono_macro_f1", 0.0), 4),
        "val_poly_f1": round(best_metrics.get("poly_macro_f1", 0.0), 4),
        "val_per_class_f1": [round(x, 4) for x in best_metrics["per_class_f1"]],
        "val_per_class_precision": [round(x, 4) for x in best_metrics["per_class_precision"]],
        "val_per_class_recall": [round(x, 4) for x in best_metrics["per_class_recall"]],
        "checkpoint_mb": size_mb,
        "train_seconds": round(time.time() - t0, 1),
        "checkpoint_path": str(ckpt_path),
    }

    report = {"summary": summary, "best_metrics": best_metrics, "history": history}
    (output_dir / f"report_{run_tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Finished {run_tag}: Best Val Macro F1={summary['val_macro_f1']} "
        f"| Per-class F1={summary['val_per_class_f1']} (ep {best_epoch}, {size_mb} MB)\n"
    )
    del model, ema, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def compare_models(model_names, **kwargs):
    rows = [train_model(model_name=name, **kwargs) for name in model_names]
    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    out_dir = Path(kwargs.get("output_dir", DEFAULT_OUTPUT_DIR))
    table.to_csv(out_dir / "validation_comparison.csv", index=False)
    save_comparison_chart(
        table, "model_name", out_dir / "plots" / "model_comparison.png",
        title=f"EL V3 Model Comparison (loss={kwargs.get('loss_name', 'binomial_ordinal')})",
    )
    print("\n=== Validation Comparison (V3) ===")
    cols = ["model_name", "img_size", "val_macro_f1", "val_accuracy", "val_mono_f1", "val_poly_f1", "checkpoint_mb"]
    print(table[cols])
    return table


def run_module_cv(
    model_name="swin_t",
    n_splits=5,
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    **train_kwargs,
):
    train_df, val_df = verify_splits(splits_dir)
    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    if "module_id" not in dev_df.columns:
        raise ValueError("Module-level CV requires a 'module_id' column in train.csv and val.csv.")

    output_dir = Path(output_dir)
    cv_dir = output_dir / f"cv_{model_name}"
    cv_dir.mkdir(parents=True, exist_ok=True)

    splitter = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros((len(dev_df), NUM_CLASSES), dtype=np.float64)
    fold_rows = []
    fold_ckpts = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(dev_df, dev_df["label"], dev_df["module_id"]), 1):
        tr_fold = dev_df.iloc[tr_idx].reset_index(drop=True)
        va_fold = dev_df.iloc[va_idx].reset_index(drop=True)
        tag = f"cv_fold{fold_idx}_{model_name}"

        summary = train_model(
            model_name=model_name,
            splits_dir=splits_dir,
            images_root=images_root,
            output_dir=cv_dir,
            train_df=tr_fold,
            val_df=va_fold,
            run_tag=tag,
            **train_kwargs,
        )
        fold_rows.append(summary)
        fold_ckpts.append(summary["checkpoint_path"])

        ckpt = torch.load(summary["checkpoint_path"], map_location=device, weights_only=False)
        model = build_el_model(
            model_name,
            num_classes=NUM_CLASSES,
            pretrained=False,
            dropout=ckpt.get("dropout", 0.5),
            use_aux_cell_type=ckpt.get("use_aux_cell_type", True),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        _, va_loader = make_dataloaders_from_dfs(
            tr_fold, va_fold, images_root,
            img_size=ckpt["img_size"], input_mode=ckpt["input_mode"],
            batch_size=train_kwargs.get("batch_size", 32), sampler_power=0.0,
            num_workers=train_kwargs.get("num_workers", DEFAULT_WORKERS),
        )
        criterion = build_loss("ce", tr_fold["label"].to_numpy(), device)
        _, va_m = evaluate_loader(model, va_loader, criterion, device)
        oof_probs[va_idx] = F.softmax(va_m["logits"], dim=1).numpy()

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    y_dev = dev_df["label"].to_numpy()
    cell_types = dev_df["cell_type"].to_numpy() if "cell_type" in dev_df.columns else None
    oof_argmax = compute_metrics(y_dev, oof_probs.argmax(axis=1), cell_types=cell_types)
    cutpoints, _ = fit_ordinal_cutpoints(oof_probs, y_dev)
    oof_cut = compute_metrics(y_dev, predict_with_cutpoints(oof_probs, cutpoints), cell_types=cell_types)

    np.save(cv_dir / f"oof_probs_{model_name}.npy", oof_probs)
    cv_report = {
        "model_name": model_name,
        "n_splits": n_splits,
        "dev_cells": len(dev_df),
        "dev_modules": int(dev_df["module_id"].nunique()),
        "mean_fold_macro_f1": round(float(np.mean([r["val_macro_f1"] for r in fold_rows])), 4),
        "std_fold_macro_f1": round(float(np.std([r["val_macro_f1"] for r in fold_rows])), 4),
        "oof_argmax_metrics": oof_argmax,
        "oof_ordinal_cutpoints": cutpoints,
        "oof_cutpoint_metrics": oof_cut,
        "fold_checkpoints": fold_ckpts,
        "folds": fold_rows,
    }
    (output_dir / f"cv_summary_{model_name}.json").write_text(json.dumps(cv_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[CV DONE] {model_name} ({n_splits}-fold across {cv_report['dev_modules']} modules):\n"
        f"  OOF Argmax Macro F1   = {oof_argmax['macro_f1']:.4f} | per_class={np.round(oof_argmax['per_class_f1'], 3).tolist()}\n"
        f"  OOF Cutpoint Macro F1 = {oof_cut['macro_f1']:.4f} (cuts={cutpoints}) | per_class={np.round(oof_cut['per_class_f1'], 3).tolist()}"
    )
    return cv_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["resnet18"], choices=SUPPORTED_MODELS)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--loss", default="binomial_ordinal", choices=SUPPORTED_LOSSES)
    parser.add_argument("--preset", default="el_domain_rand", choices=("basic", "el_gentle", "el_domain_rand"))
    parser.add_argument("--input-mode", default=DEFAULT_INPUT_MODE, choices=("el_clean_3ch", "grayscale"))
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--finetune-stage", default="partial", choices=("partial", "full"))
    parser.add_argument("--sampler-power", type=float, default=0.25)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.15)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--mixup-prob", type=float, default=0.6)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=0)
    args = parser.parse_args()

    common_kwargs = dict(
        splits_dir=args.splits_dir,
        images_root=args.images_root,
        output_dir=args.output_dir,
        loss_name=args.loss,
        preset=args.preset,
        input_mode=args.input_mode,
        img_size=args.img_size,
        finetune_stage=args.finetune_stage,
        sampler_power=args.sampler_power,
        dropout=args.dropout,
        aux_weight=args.aux_weight,
        mixup_alpha=args.mixup_alpha,
        mixup_prob=args.mixup_prob,
        use_ema=(not args.no_ema),
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    if args.cv_folds > 1:
        for arch in args.models:
            run_module_cv(model_name=arch, n_splits=args.cv_folds, **common_kwargs)
    else:
        compare_models(args.models, **common_kwargs)
