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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MODEL_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODEL_DIR.parent
EL_DIR = MODELS_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import (
    DEFAULT_INPUT_MODE,
    get_el_transforms,
    get_model_img_size,
    get_router_transforms,
)
from el_models import (
    DEFAULT_MODEL_POOL,
    NUM_CLASSES,
    SUPPORTED_LOSSES,
    SUPPORTED_MODELS,
    build_cell_type_router,
    build_el_model,
    build_llrd_param_groups,
    build_loss,
    count_trainable_params,
    get_model_hyperparams,
    set_backbone_stage,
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
    def __init__(self, model, decay=0.993):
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
    preset="el_balanced",
    img_size=304,
    input_mode=DEFAULT_INPUT_MODE,
    batch_size=32,
    sampler_power=0.50,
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
        sample_weights = 1.0 / np.power(np.maximum(counts[labels], 1.0), sampler_power)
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
    preset="el_balanced",
    img_size=304,
    input_mode=DEFAULT_INPUT_MODE,
    batch_size=32,
    sampler_power=0.50,
    num_workers=DEFAULT_WORKERS,
    seed=42,
    cell_type_filter=None,
):
    splits_dir = Path(splits_dir)
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    if cell_type_filter is not None:
        train_df = train_df[train_df["cell_type"] == cell_type_filter].reset_index(drop=True)
        val_df = val_df[val_df["cell_type"] == cell_type_filter].reset_index(drop=True)
    return make_dataloaders_from_dfs(
        train_df, val_df, images_root, preset=preset, img_size=img_size,
        input_mode=input_mode, batch_size=batch_size, sampler_power=sampler_power,
        num_workers=num_workers, seed=seed,
    )


def compute_metrics(y_true, y_pred, cell_types=None, module_ids=None):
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
    if module_ids is not None:
        module_ids = np.asarray(module_ids)
        mod_acc = {}
        for mod in sorted(np.unique(module_ids)):
            m = module_ids == mod
            mod_acc[str(mod)] = round(float((y_true[m] == y_pred[m]).mean()), 4)
        out["per_module_accuracy"] = mod_acc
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
        ax1.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="LLRD Unfreeze")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3); ax1.legend()

    ax2.plot(epochs, tr_f1, marker="o", markersize=3, label="Train Macro F1")
    ax2.plot(epochs, va_f1, marker="o", markersize=3, label="Val Macro F1")
    if warmup_epochs > 0:
        ax2.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="LLRD Unfreeze")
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


def save_comparison_chart(table, x_col, save_path, title="EL V4 DINOv3 Validation Comparison"):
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


def train_cell_type_router(
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    img_size=224,
    epochs=8,
    batch_size=32,
    num_workers=DEFAULT_WORKERS,
    seed=42,
    train_df=None,
    val_df=None,
    run_tag="mobilenet_v3_small",
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if train_df is None or val_df is None:
        train_df, val_df = verify_splits(splits_dir)

    train_tf, eval_tf = get_router_transforms(img_size=img_size)
    train_ds = ELPVMultiTaskDataset(train_df, images_root, transform=train_tf)
    val_ds = ELPVMultiTaskDataset(val_df, images_root, transform=eval_tf)

    pin = torch.cuda.is_available()
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = build_cell_type_router(pretrained=True, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"best_router_{run_tag}.pth"

    best_acc = -1.0
    best_epoch = 0
    best_preds = None
    t0 = time.time()
    print(f"\n=== Training Mono/Poly Router ({run_tag}, {img_size}px, epochs={epochs}, device={device}) ===")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_correct, tr_total = 0, 0
        for images, _, cell_types in train_loader:
            images = images.to(device, non_blocking=True)
            targets = cell_types.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), targets, label_smoothing=0.03)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_correct += int((logits.argmax(dim=1) == targets).sum().item())
            tr_total += len(targets)

        scheduler.step()
        model.eval()
        va_preds, va_true = [], []
        with torch.inference_mode():
            for images, _, cell_types in val_loader:
                logits = model(images.to(device, non_blocking=True)).float()
                va_preds.extend(logits.argmax(dim=1).cpu().tolist())
                va_true.extend(cell_types.long().tolist())

        tr_acc = tr_correct / max(tr_total, 1)
        va_acc = float(accuracy_score(va_true, va_preds))
        print(f"[Router {epoch:02d}/{epochs}] tr_acc={tr_acc:.4f} | val_acc={va_acc:.4f}")
        if va_acc >= best_acc:
            best_acc = va_acc
            best_epoch = epoch
            best_preds = np.asarray(va_preds, dtype=np.int64)
            torch.save({
                "specialty": "router",
                "model_name": "mobilenet_v3_small",
                "img_size": img_size,
                "input_mode": "el_norm_3ch",
                "classes": ["mono", "poly"],
                "val_accuracy": round(best_acc, 4),
                "state_dict": cpu_state_dict(model),
            }, ckpt_path)

    va_true_arr = np.asarray([1 if str(t).lower() == "poly" else 0 for t in val_df["cell_type"]], dtype=np.int64)
    mod_acc = {}
    if "module_id" in val_df.columns:
        for mod in sorted(val_df["module_id"].unique()):
            mask = (val_df["module_id"] == mod).to_numpy()
            mod_acc[str(mod)] = round(float((va_true_arr[mask] == best_preds[mask]).mean()), 4)

    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    report = {
        "model_name": "mobilenet_v3_small",
        "img_size": img_size,
        "input_mode": "el_norm_3ch",
        "best_epoch": best_epoch,
        "val_accuracy": round(best_acc, 4),
        "per_module_accuracy": mod_acc,
        "checkpoint_mb": size_mb,
        "train_seconds": round(time.time() - t0, 1),
        "checkpoint_path": str(ckpt_path),
    }
    (output_dir / "router_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Router DONE] Val Acc={report['val_accuracy']:.4f} ({size_mb} MB) | Per-module={mod_acc}\n")

    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    aux_weight=0.10,
    mixup_alpha=0.2,
    mixup_prob=0.3,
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
def evaluate_loader(model, loader, criterion, device, cell_types=None, module_ids=None):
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

    metrics = compute_metrics(y_true, y_pred, cell_types=cell_types, module_ids=module_ids)
    metrics["logits"] = torch.cat(logits_all, dim=0)
    return loss_sum / len(loader.dataset), metrics


def _strip_logits(metrics):
    return {k: v for k, v in metrics.items() if k != "logits"}


def _save_el_checkpoint(
    ckpt_path,
    model,
    *,
    specialty,
    model_name,
    img_size,
    input_mode,
    dropout,
    use_aux_cell_type,
    val_metrics,
):
    torch.save({
        "specialty": specialty,
        "model_name": model_name,
        "img_size": img_size,
        "input_mode": input_mode,
        "dropout": dropout,
        "use_aux_cell_type": use_aux_cell_type,
        "state_dict": cpu_state_dict(model),
        "val_metrics": val_metrics,
    }, ckpt_path)


def train_model(
    model_name="dinov3_vit_small",
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    loss_name="ordinal_hybrid",
    preset="el_balanced",
    input_mode=DEFAULT_INPUT_MODE,
    img_size=None,
    cell_type_filter=None,
    init_from_checkpoint=None,
    sampler_power=0.50,
    dropout=0.35,
    aux_weight=0.10,
    mixup_alpha=0.2,
    mixup_prob=0.3,
    use_ema=True,
    ema_decay=0.993,
    warmup_epochs=3,
    finetune_epochs=27,
    patience=10,
    batch_size=32,
    num_workers=DEFAULT_WORKERS,
    seed=42,
    lr_scale=1.0,
    train_df=None,
    val_df=None,
    run_tag=None,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_size = int(img_size) if img_size is not None else get_model_img_size(model_name)

    if train_df is None or val_df is None:
        train_df, val_df = verify_splits(splits_dir)

    specialty = "unified"
    if cell_type_filter is not None:
        specialty = str(cell_type_filter).lower()
        train_df = train_df[train_df["cell_type"] == specialty].reset_index(drop=True)
        val_df = val_df[val_df["cell_type"] == specialty].reset_index(drop=True)

    val_types = val_df["cell_type"].to_numpy() if "cell_type" in val_df.columns else None
    val_modules = val_df["module_id"].to_numpy() if "module_id" in val_df.columns else None

    train_loader, val_loader = make_dataloaders_from_dfs(
        train_df, val_df, images_root, preset=preset, img_size=resolved_size,
        input_mode=input_mode, batch_size=batch_size, sampler_power=sampler_power,
        num_workers=num_workers, seed=seed,
    )

    use_aux = (aux_weight > 0.0) and (specialty == "unified")
    eff_aux_weight = aux_weight if use_aux else 0.0

    load_pretrained = init_from_checkpoint is None
    model = build_el_model(
        model_name, num_classes=NUM_CLASSES, pretrained=load_pretrained,
        dropout=dropout, use_aux_cell_type=use_aux,
    ).to(device)

    if init_from_checkpoint is not None:
        init_ckpt = torch.load(init_from_checkpoint, map_location=device, weights_only=False)
        sd = init_ckpt["state_dict"] if isinstance(init_ckpt, dict) and "state_dict" in init_ckpt else init_ckpt
        filtered_sd = {k: v for k, v in sd.items() if use_aux or not k.startswith("aux_head.")}
        model.load_state_dict(filtered_sd, strict=False)

    use_loss_weights = (sampler_power <= 0.0)
    criterion = build_loss(loss_name, train_df["label"].to_numpy(), device, use_class_weights=use_loss_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    run_tag = run_tag or f"{specialty}_{model_name}_{loss_name}_{input_mode}_{resolved_size}"
    ckpt_path = output_dir / f"best_{run_tag}.pth"

    hp = get_model_hyperparams(model_name)
    backbone_lr = hp["backbone_lr"] * float(lr_scale)
    head_lr = hp["head_lr"] * float(lr_scale)
    llrd_decay = hp["llrd_decay"]
    weight_decay = hp["weight_decay"]

    history = []
    best_f1, best_metrics, best_epoch = -1.0, None, 0
    no_improve = 0
    t0 = time.time()
    eff_warmup = 0 if init_from_checkpoint is not None else int(warmup_epochs)
    total_epochs = eff_warmup + finetune_epochs

    print(
        f"\n=== Training [{specialty.upper()}] {model_name} ({resolved_size}px, {input_mode}) | "
        f"loss={loss_name} | aug={preset} | epochs={total_epochs} | device={device} ==="
    )

    if init_from_checkpoint is not None:
        init_loss, init_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types, module_ids=val_modules)
        best_f1, best_metrics, best_epoch = init_m["macro_f1"], _strip_logits(init_m), 0
        _save_el_checkpoint(
            ckpt_path, model, specialty=specialty, model_name=model_name, img_size=resolved_size,
            input_mode=input_mode, dropout=dropout, use_aux_cell_type=use_aux, val_metrics=best_metrics,
        )
        print(f"   -> Warm-started from {Path(init_from_checkpoint).name}: baseline Val Macro F1={best_f1:.4f} (loss={init_loss:.4f})")

    if eff_warmup > 0:
        set_backbone_stage(model, stage="warmup")
        optimizer = torch.optim.AdamW(
            build_llrd_param_groups(model, model_name, backbone_lr=0.0, head_lr=8e-4, weight_decay=weight_decay),
        )
        for epoch in range(1, eff_warmup + 1):
            tr_loss, tr_m = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device,
                aux_weight=eff_aux_weight, mixup_alpha=0.0, mixup_prob=0.0, ema=None,
            )
            va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types, module_ids=val_modules)
            history.append({
                "epoch": epoch, "stage": "warmup", "lr": optimizer.param_groups[0]["lr"],
                "train_loss": tr_loss, "val_loss": va_loss,
                "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": va_m["macro_f1"], "val_acc": va_m["accuracy"],
            })
            print(
                f"[Warmup   {epoch:02d}/{eff_warmup}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} "
                f"tr_f1={tr_m['macro_f1']:.4f} va_f1={va_m['macro_f1']:.4f} va_acc={va_m['accuracy']:.4f}"
            )
            if va_m["macro_f1"] > best_f1:
                best_f1, best_metrics, best_epoch = va_m["macro_f1"], _strip_logits(va_m), epoch
                _save_el_checkpoint(
                    ckpt_path, model, specialty=specialty, model_name=model_name, img_size=resolved_size,
                    input_mode=input_mode, dropout=dropout, use_aux_cell_type=use_aux, val_metrics=best_metrics,
                )

    set_backbone_stage(model, stage="full")
    tr_params, tot_params = count_trainable_params(model)
    param_groups = build_llrd_param_groups(
        model, model_name, backbone_lr=backbone_lr, head_lr=head_lr,
        weight_decay=weight_decay, llrd_decay=llrd_decay,
    )
    lrs = sorted({round(g["lr"], 8) for g in param_groups})
    print(
        f"   -> LLRD full finetune: {tr_params / 1e6:.2f}M / {tot_params / 1e6:.2f}M params | "
        f"LR range [{lrs[0]:.1e} .. {lrs[-1]:.1e}] (decay={llrd_decay})"
    )

    optimizer = torch.optim.AdamW(param_groups)
    lr_warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.20, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, finetune_epochs - 2), eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [lr_warm, cosine], milestones=[2])
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None

    for step in range(1, finetune_epochs + 1):
        epoch = eff_warmup + step
        tr_loss, tr_m = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            aux_weight=eff_aux_weight, mixup_alpha=mixup_alpha, mixup_prob=mixup_prob, ema=ema,
        )
        va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types, module_ids=val_modules)
        chosen_model = model
        chosen_loss, chosen_m, source_tag = va_loss, va_m, "raw"

        if ema is not None:
            ema_loss, ema_m = evaluate_loader(ema.ema, val_loader, criterion, device, cell_types=val_types, module_ids=val_modules)
            if ema_m["macro_f1"] >= va_m["macro_f1"]:
                chosen_model = ema.ema
                chosen_loss, chosen_m, source_tag = ema_loss, ema_m, "ema"

        scheduler.step()
        history.append({
            "epoch": epoch, "stage": "finetune", "lr": optimizer.param_groups[-1]["lr"],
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
            _save_el_checkpoint(
                ckpt_path, chosen_model, specialty=specialty, model_name=model_name, img_size=resolved_size,
                input_mode=input_mode, dropout=dropout, use_aux_cell_type=use_aux, val_metrics=best_metrics,
            )
            print(f"   -> Best saved ({ckpt_path.name}, Val Macro F1={best_f1:.4f}, {source_tag})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"   -> Early stopping after {patience} epochs without Val Macro F1 gain.")
                break

    save_training_curves(history, plots_dir / f"curves_{run_tag}.png", run_tag, eff_warmup, best_epoch)
    save_confusion_matrix(best_metrics["confusion_matrix"], plots_dir / f"cm_{run_tag}.png", f"{run_tag} — Val CM")

    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    summary = {
        "run_tag": run_tag,
        "specialty": specialty,
        "model_name": model_name,
        "img_size": resolved_size,
        "input_mode": input_mode,
        "loss_name": loss_name,
        "preset": preset,
        "best_epoch": best_epoch,
        "val_macro_f1": round(best_metrics["macro_f1"], 4),
        "val_accuracy": round(best_metrics["accuracy"], 4),
        "val_mono_f1": round(best_metrics.get("mono_macro_f1", 0.0), 4),
        "val_poly_f1": round(best_metrics.get("poly_macro_f1", 0.0), 4),
        "val_per_class_f1": [round(x, 4) for x in best_metrics["per_class_f1"]],
        "val_per_class_precision": [round(x, 4) for x in best_metrics["per_class_precision"]],
        "val_per_class_recall": [round(x, 4) for x in best_metrics["per_class_recall"]],
        "val_module_accuracy": best_metrics.get("per_module_accuracy", {}),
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


def compare_models(model_names=DEFAULT_MODEL_POOL, **kwargs):
    rows = [train_model(model_name=name, **kwargs) for name in model_names]
    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    out_dir = Path(kwargs.get("output_dir", DEFAULT_OUTPUT_DIR))
    table.to_csv(out_dir / "validation_comparison.csv", index=False)
    save_comparison_chart(
        table, "model_name", out_dir / "plots" / "model_comparison.png",
        title=f"EL V4 DINOv3 Unified Comparison (loss={kwargs.get('loss_name', 'ordinal_hybrid')})",
    )
    print("\n=== Validation Comparison (V4 Unified) ===")
    cols = ["model_name", "img_size", "val_macro_f1", "val_accuracy", "val_mono_f1", "val_poly_f1", "checkpoint_mb"]
    print(table[cols])
    return table


def train_specialists(
    model_names=("dinov3_vit_small", "dinov3_convnext_tiny", "dinov3_vit_tiny"),
    unified_checkpoints=None,
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    finetune_epochs=20,
    patience=8,
    lr_scale=0.5,
    **kwargs,
):
    unified_checkpoints = unified_checkpoints or {}
    rows = []
    for arch in model_names:
        init_ckpt = unified_checkpoints.get(arch)
        for kind in ("mono", "poly"):
            summary = train_model(
                model_name=arch,
                splits_dir=splits_dir,
                images_root=images_root,
                output_dir=output_dir,
                cell_type_filter=kind,
                init_from_checkpoint=init_ckpt,
                warmup_epochs=0 if init_ckpt is not None else kwargs.get("warmup_epochs", 3),
                finetune_epochs=finetune_epochs,
                patience=patience,
                lr_scale=lr_scale if init_ckpt is not None else 1.0,
                **{k: v for k, v in kwargs.items() if k != "warmup_epochs"},
            )
            rows.append(summary)

    table = pd.DataFrame(rows).sort_values(["specialty", "val_macro_f1"], ascending=[True, False])
    out_dir = Path(output_dir)
    table.to_csv(out_dir / "specialists_comparison.csv", index=False)
    print("\n=== Mono / Poly Specialists Summary (V4) ===")
    print(table[["specialty", "model_name", "img_size", "val_macro_f1", "val_accuracy", "checkpoint_mb"]])
    return table


def run_module_cv(
    model_name="dinov3_vit_small",
    n_splits=5,
    cell_type_filter=None,
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    **train_kwargs,
):
    train_df, val_df = verify_splits(splits_dir)
    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    if "module_id" not in dev_df.columns:
        raise ValueError("Module-level CV requires a 'module_id' column in train.csv and val.csv.")

    specialty = "unified"
    if cell_type_filter is not None:
        specialty = str(cell_type_filter).lower()
        dev_df = dev_df[dev_df["cell_type"] == specialty].reset_index(drop=True)

    actual_splits = min(int(n_splits), int(dev_df["module_id"].nunique()))
    output_dir = Path(output_dir)
    cv_dir = output_dir / f"cv_{specialty}_{model_name}"
    cv_dir.mkdir(parents=True, exist_ok=True)

    splitter = StratifiedGroupKFold(n_splits=actual_splits)
    oof_probs = np.zeros((len(dev_df), NUM_CLASSES), dtype=np.float64)
    fold_rows = []
    fold_ckpts = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(dev_df, dev_df["label"], dev_df["module_id"]), 1):
        tr_fold = dev_df.iloc[tr_idx].reset_index(drop=True)
        va_fold = dev_df.iloc[va_idx].reset_index(drop=True)
        tag = f"cv_{specialty}_fold{fold_idx}_{model_name}"

        summary = train_model(
            model_name=model_name,
            splits_dir=splits_dir,
            images_root=images_root,
            output_dir=cv_dir,
            cell_type_filter=cell_type_filter,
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
            dropout=ckpt.get("dropout", 0.35),
            use_aux_cell_type=ckpt.get("use_aux_cell_type", False),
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
    module_ids = dev_df["module_id"].to_numpy() if "module_id" in dev_df.columns else None
    oof_argmax = compute_metrics(y_dev, oof_probs.argmax(axis=1), cell_types=cell_types, module_ids=module_ids)
    cutpoints, _ = fit_ordinal_cutpoints(oof_probs, y_dev)
    oof_cut = compute_metrics(y_dev, predict_with_cutpoints(oof_probs, cutpoints), cell_types=cell_types, module_ids=module_ids)

    np.save(cv_dir / f"oof_probs_{specialty}_{model_name}.npy", oof_probs)
    cv_report = {
        "specialty": specialty,
        "model_name": model_name,
        "n_splits": actual_splits,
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
    (output_dir / f"cv_summary_{specialty}_{model_name}.json").write_text(json.dumps(cv_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[CV DONE] [{specialty.upper()}] {model_name} ({actual_splits}-fold across {cv_report['dev_modules']} modules):\n"
        f"  OOF Argmax Macro F1   = {oof_argmax['macro_f1']:.4f} | per_class={np.round(oof_argmax['per_class_f1'], 3).tolist()}\n"
        f"  OOF Cutpoint Macro F1 = {oof_cut['macro_f1']:.4f} (cuts={cutpoints}) | per_class={np.round(oof_cut['per_class_f1'], 3).tolist()}"
    )
    return cv_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODEL_POOL), choices=SUPPORTED_MODELS)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--loss", default="ordinal_hybrid", choices=SUPPORTED_LOSSES)
    parser.add_argument("--preset", default="el_balanced", choices=("basic", "el_gentle", "el_balanced"))
    parser.add_argument("--input-mode", default=DEFAULT_INPUT_MODE, choices=("el_norm_3ch", "el_clean_3ch", "grayscale"))
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--sampler-power", type=float, default=0.50)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--aux-weight", type=float, default=0.10)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--mixup-prob", type=float, default=0.3)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=27)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-router", action="store_true")
    parser.add_argument("--train-specialists", action="store_true")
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

    if args.train_router:
        train_cell_type_router(
            splits_dir=args.splits_dir, images_root=args.images_root,
            output_dir=args.output_dir, batch_size=args.batch_size,
            num_workers=args.num_workers, seed=args.seed,
        )

    if args.cv_folds > 1:
        for arch in args.models:
            run_module_cv(model_name=arch, n_splits=args.cv_folds, **common_kwargs)
    else:
        table = compare_models(args.models, **common_kwargs)
        if args.train_specialists:
            ckpt_map = dict(zip(table["model_name"], table["checkpoint_path"]))
            train_specialists(args.models, unified_checkpoints=ckpt_map, **common_kwargs)
