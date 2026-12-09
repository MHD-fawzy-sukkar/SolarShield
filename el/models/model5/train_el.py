import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

MODEL_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODEL_DIR.parent
EL_DIR = MODELS_DIR.parent
PROJECT_ROOT = EL_DIR.parent
for p in (str(EL_DIR), str(MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from el_augmentations import (
    DEFAULT_CROP_BORDER,
    DEFAULT_INPUT_MODE,
    apply_fda_from_amp,
    extract_fda_low_amp,
    get_el_eval_transform,
    get_el_transforms,
    get_model_img_size,
)
from el_models import (
    CLASS_NAMES,
    NUM_CLASSES,
    ORDINAL_LEVELS,
    SHORT_CLASS_NAMES,
    SUPPORTED_LOSSES,
    SUPPORTED_MODELS,
    build_el_model,
    build_llrd_param_groups,
    build_loss,
    compute_mild_class_weights,
    count_trainable_params,
    get_model_hyperparams,
    map_elpv_labels_array,
    set_backbone_trainable,
)

MODULE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Module_Prepared"
BASELINE_SPLITS_DIR = PROJECT_ROOT.parent / "SolarShield_EL_Prepared"
DEFAULT_SPLITS_DIR = MODULE_SPLITS_DIR if MODULE_SPLITS_DIR.is_dir() else BASELINE_SPLITS_DIR
DEFAULT_IMAGES_ROOT = PROJECT_ROOT.parent / "elpv-dataset" / "src" / "elpv_dataset" / "data"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "artifacts"
DEFAULT_WORKERS = 0 if os.name == "nt" else 2


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def prepare_3class_df(df):
    out = df.copy().reset_index(drop=True)
    if "label_raw" not in out.columns:
        out["label_raw"] = out["label"].astype(int)
        out["label"] = map_elpv_labels_array(out["label_raw"].to_numpy())
    return out


class ELPV3ClassDataset(Dataset):
    def __init__(
        self,
        dataframe,
        root_dir,
        transform=None,
        fda_prob=0.0,
        fda_beta=0.05,
        fda_alpha_range=(0.25, 0.70),
        bank_per_module=3,
        cache_in_ram=True,
        cache_eval_tensors=False,
    ):
        self.data = prepare_3class_df(dataframe)
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.fda_prob = float(fda_prob)
        self.fda_beta = float(fda_beta)
        self.fda_alpha_range = fda_alpha_range
        self.cache_in_ram = bool(cache_in_ram)

        self.paths = [self.root_dir / rel for rel in self.data["image_path"].tolist()]
        self.labels = [torch.tensor(int(v), dtype=torch.long) for v in self.data["label"].tolist()]
        if "cell_type" in self.data.columns:
            self.ctype_strs = [str(v).lower() for v in self.data["cell_type"].tolist()]
        else:
            self.ctype_strs = ["mono"] * len(self.data)
        self.cell_types = [
            torch.tensor(1.0 if c == "poly" else 0.0, dtype=torch.float32)
            for c in self.ctype_strs
        ]
        if "module_id" in self.data.columns:
            self.mod_ids = [str(v) for v in self.data["module_id"].tolist()]
        else:
            self.mod_ids = [""] * len(self.data)

        self.gray_images = None
        self.cached_tensors = None
        if self.cache_in_ram or cache_eval_tensors:
            grays = []
            for p in self.paths:
                with Image.open(p) as img:
                    grays.append(np.asarray(img.convert("L"), dtype=np.uint8))
            if cache_eval_tensors and self.transform is not None and self.fda_prob <= 0.0:
                self.cached_tensors = [self.transform(Image.fromarray(g, mode="L")) for g in grays]
            else:
                self.gray_images = grays

        self.style_bank = {}
        self.other_mods_map = {}
        if self.fda_prob > 0.0 and "module_id" in self.data.columns:
            for (ctype, mod), grp in self.data.groupby(["cell_type", "module_id"]):
                amps = []
                for idx in grp.index[:bank_per_module]:
                    if self.gray_images is not None:
                        gray_u8 = self.gray_images[int(idx)]
                    else:
                        with Image.open(self.paths[int(idx)]) as img:
                            gray_u8 = np.asarray(img.convert("L"), dtype=np.uint8)
                    amps.append(extract_fda_low_amp(gray_u8, beta=self.fda_beta))
                self.style_bank.setdefault(str(ctype).lower(), {})[str(mod)] = amps

            for ctype, mod_map in self.style_bank.items():
                all_mods = list(mod_map.keys())
                for mod in all_mods:
                    self.other_mods_map[(ctype, mod)] = [m for m in all_mods if m != mod]

    def __len__(self):
        return len(self.labels)

    def _maybe_apply_fda(self, src_gray, mod_id, cell_type_str):
        if self.fda_prob <= 0.0 or random.random() >= self.fda_prob:
            return src_gray
        other_mods = self.other_mods_map.get((cell_type_str, mod_id))
        if not other_mods:
            return src_gray
        ref_mod = random.choice(other_mods)
        ref_amp = random.choice(self.style_bank[cell_type_str][ref_mod])
        alpha = random.uniform(self.fda_alpha_range[0], self.fda_alpha_range[1])
        return apply_fda_from_amp(src_gray, ref_amp, beta=self.fda_beta, alpha=alpha)

    def __getitem__(self, idx):
        if self.cached_tensors is not None:
            return self.cached_tensors[idx], self.labels[idx], self.cell_types[idx]

        if self.gray_images is not None:
            gray = self.gray_images[idx]
        else:
            with Image.open(self.paths[idx]) as img:
                gray = np.asarray(img.convert("L"), dtype=np.uint8)

        gray = self._maybe_apply_fda(gray, self.mod_ids[idx], self.ctype_strs[idx])
        image = Image.fromarray(gray, mode="L")
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = image.convert("RGB")

        return image, self.labels[idx], self.cell_types[idx]


class ThreadedBatchLoader:
    def __init__(self, dataset, batch_size=32, shuffle=True, seed=42, threads=4):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.gen = torch.Generator().manual_seed(int(seed))
        self.threads = max(1, int(threads))

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def _collate_indices(self, idxs):
        items = [self.dataset[i] for i in idxs]
        imgs = torch.stack([x[0] for x in items], dim=0)
        tgts = torch.stack([x[1] for x in items], dim=0)
        ctypes = torch.stack([x[2] for x in items], dim=0)
        return imgs, tgts, ctypes

    def __iter__(self):
        n = len(self.dataset)
        indices = torch.randperm(n, generator=self.gen).tolist() if self.shuffle else list(range(n))
        batches = [indices[i : i + self.batch_size] for i in range(0, n, self.batch_size)]
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            pending = []
            for batch_idxs in batches:
                pending.append(pool.submit(self._collate_indices, batch_idxs))
                if len(pending) >= self.threads:
                    yield pending.pop(0).result()
            while pending:
                yield pending.pop(0).result()


class ModelEMA:
    def __init__(self, model, decay=0.993):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._ema_params = list(self.ema.parameters())
        self._ema_buffers = list(self.ema.buffers())

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        mod_params = [p.detach() for p in model.parameters()]
        if self._ema_params:
            torch._foreach_lerp_(self._ema_params, mod_params, 1.0 - d)
        for eb, mb in zip(self._ema_buffers, model.buffers()):
            eb.copy_(mb)


def make_adamw(param_groups, device):
    if device.type == "cuda":
        return torch.optim.AdamW(param_groups, fused=True)
    return torch.optim.AdamW(param_groups)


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
        print("[WARNING] No 'module_id' column in CSVs.")

    return prepare_3class_df(dfs["train"]), prepare_3class_df(dfs["val"])


def make_dataloaders_from_dfs(
    train_df,
    val_df,
    images_root,
    preset="el_clean_aug",
    img_size=300,
    input_mode=DEFAULT_INPUT_MODE,
    crop_border=DEFAULT_CROP_BORDER,
    fda_prob=0.45,
    batch_size=32,
    num_workers=DEFAULT_WORKERS,
    seed=42,
):
    train_tf, eval_tf = get_el_transforms(
        img_size=img_size, preset=preset, input_mode=input_mode, crop_border=crop_border
    )
    train_ds = ELPV3ClassDataset(
        train_df, images_root, transform=train_tf, fda_prob=fda_prob,
        cache_in_ram=True, cache_eval_tensors=False,
    )
    val_ds = ELPV3ClassDataset(
        val_df, images_root, transform=eval_tf, fda_prob=0.0,
        cache_in_ram=True, cache_eval_tensors=True,
    )

    pin = torch.cuda.is_available()
    if num_workers == 0:
        train_loader = ThreadedBatchLoader(
            train_ds, batch_size=batch_size, shuffle=True, seed=seed, threads=4,
        )
    else:
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin, generator=gen,
        )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=pin,
    )
    return train_loader, val_loader


def make_dataloaders(
    splits_dir,
    images_root,
    preset="el_clean_aug",
    img_size=300,
    input_mode=DEFAULT_INPUT_MODE,
    crop_border=DEFAULT_CROP_BORDER,
    fda_prob=0.45,
    batch_size=32,
    num_workers=DEFAULT_WORKERS,
    seed=42,
):
    train_df, val_df = verify_splits(splits_dir)
    return make_dataloaders_from_dfs(
        train_df, val_df, images_root, preset=preset, img_size=img_size,
        input_mode=input_mode, crop_border=crop_border, fda_prob=fda_prob,
        batch_size=batch_size, num_workers=num_workers, seed=seed,
    )


def compute_metrics(y_true, y_pred, cell_types=None, module_ids=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = [0, 1, 2]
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
    best_cuts = (0.30, 0.70)
    for t1 in np.linspace(0.15, 0.48, 34):
        for t2 in np.linspace(0.52, 0.85, 34):
            if t2 <= t1 + 0.10:
                continue
            preds = np.digitize(scores, [t1, t2])
            score = float(f1_score(labels, preds, average="macro", zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_cuts = (round(float(t1), 4), round(float(t2), 4))
    return list(best_cuts), round(best_f1, 4)


def predict_with_cutpoints(probs, cutpoints):
    probs = np.asarray(probs, dtype=np.float64)
    scores = (probs * ORDINAL_LEVELS).sum(axis=1)
    return np.digitize(scores, cutpoints)


def fit_class_multipliers(probs, labels, reg=0.015):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    mult = np.ones(NUM_CLASSES, dtype=np.float64)

    def _objective(m):
        preds = (probs * m[None, :]).argmax(axis=1)
        f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        return f1 - reg * float(np.sum((np.log(m)) ** 2))

    best_obj = _objective(mult)
    grid = np.linspace(0.50, 2.20, 35)
    for _ in range(3):
        for cls in (1, 2):
            best_val = mult[cls]
            for cand in grid:
                trial = mult.copy()
                trial[cls] = cand
                obj = _objective(trial)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_val = cand
            mult[cls] = best_val

    preds = (probs * mult[None, :]).argmax(axis=1)
    raw_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    return [round(float(x), 4) for x in mult], round(raw_f1, 4)


def predict_with_multipliers(probs, multipliers):
    probs = np.asarray(probs, dtype=np.float64)
    m = np.asarray(multipliers, dtype=np.float64)
    return (probs * m[None, :]).argmax(axis=1)


def evaluate_nested_decision_rules(probs, labels, module_ids=None, min_gain=0.005):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    argmax_f1 = float(f1_score(labels, probs.argmax(axis=1), average="macro", zero_division=0))

    if module_ids is not None and len(np.unique(module_ids)) >= 5:
        splitter = StratifiedGroupKFold(n_splits=5)
        splits = list(splitter.split(probs, labels, module_ids))
    else:
        min_c = int(np.bincount(labels, minlength=NUM_CLASSES).min())
        if min_c < 2:
            return {"rule": "argmax", "params": None, "argmax_f1": round(argmax_f1, 4), "nested_oof_f1": round(argmax_f1, 4)}
        splitter = StratifiedKFold(n_splits=min(5, max(2, min_c)), shuffle=True, random_state=42)
        splits = list(splitter.split(probs, labels))

    oof_mult = np.zeros(len(labels), dtype=np.int64)
    oof_cut = np.zeros(len(labels), dtype=np.int64)
    for tr_idx, va_idx in splits:
        m, _ = fit_class_multipliers(probs[tr_idx], labels[tr_idx])
        oof_mult[va_idx] = predict_with_multipliers(probs[va_idx], m)
        c, _ = fit_ordinal_cutpoints(probs[tr_idx], labels[tr_idx])
        oof_cut[va_idx] = predict_with_cutpoints(probs[va_idx], c)

    mult_f1 = float(f1_score(labels, oof_mult, average="macro", zero_division=0))
    cut_f1 = float(f1_score(labels, oof_cut, average="macro", zero_division=0))

    best_rule, best_oof, best_params = "argmax", argmax_f1, None
    if mult_f1 > best_oof + min_gain:
        best_rule, best_oof = "class_multipliers", mult_f1
        best_params, _ = fit_class_multipliers(probs, labels)
    if cut_f1 > best_oof + min_gain:
        best_rule, best_oof = "ordinal_cutpoints", cut_f1
        best_params, _ = fit_ordinal_cutpoints(probs, labels)

    return {
        "rule": best_rule,
        "params": best_params,
        "argmax_f1": round(argmax_f1, 4),
        "nested_mult_f1": round(mult_f1, 4),
        "nested_cut_f1": round(cut_f1, 4),
        "nested_oof_f1": round(best_oof, 4),
    }


def cpu_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_training_curves(history, save_path, title, warmup_epochs, best_epoch):
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_f1 = [h["train_macro_f1"] for h in history]
    va_f1 = [h["val_macro_f1"] for h in history]
    va_sus = [h.get("val_suspected_f1", 0.0) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    ax1.plot(epochs, tr_loss, marker="o", markersize=3, label="Train Loss")
    ax1.plot(epochs, va_loss, marker="o", markersize=3, label="Val Loss")
    if warmup_epochs > 0:
        ax1.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6, label="LLRD Unfreeze")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3); ax1.legend()

    ax2.plot(epochs, tr_f1, marker="o", markersize=3, label="Train Macro F1")
    ax2.plot(epochs, va_f1, marker="o", markersize=3, label="Val Macro F1")
    ax2.plot(epochs, va_sus, linestyle="--", alpha=0.8, label="Val Suspected F1")
    if warmup_epochs > 0:
        ax2.axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.6)
    ax2.axhline(0.75, color="green", linestyle=":", alpha=0.8, label="Target (0.75)")
    if best_epoch in epochs:
        idx = epochs.index(best_epoch)
        ax2.scatter([best_epoch], [va_f1[idx]], color="red", s=70, zorder=5, label=f"Best (ep {best_epoch})")
    ax2.set_title(f"{title} — 3-Class Macro F1")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("F1")
    ax2.set_ylim(0, 1.0); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm, save_path, title="3-Class Validation Confusion Matrix"):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(SHORT_CLASS_NAMES, rotation=20, ha="right")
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


def save_comparison_chart(table, x_col, save_path, title="EL V5 3-Class Model Comparison"):
    cols = [c for c in ("val_macro_f1", "oof_macro_f1", "val_suspected_f1", "oof_suspected_f1", "val_mono_f1", "val_poly_f1") if c in table.columns]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    table.set_index(x_col)[cols].plot(kind="bar", ax=ax)
    ax.axhline(0.75, color="green", linestyle="--", alpha=0.8, label="Target (0.75)")
    ax.set_ylabel("F1 Score"); ax.set_ylim(0, 1.0)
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
    use_amp = device.type == "cuda"
    loss_sum, y_true, y_pred, logits_all = 0.0, [], [], []

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        logits = logits.float()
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


def train_model(
    model_name="dinov3_vit_small",
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    loss_name="ordinal_hybrid",
    weight_power=0.50,
    preset="el_clean_aug",
    input_mode=DEFAULT_INPUT_MODE,
    crop_border=DEFAULT_CROP_BORDER,
    fda_prob=0.45,
    img_size=None,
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
    train_df=None,
    val_df=None,
    run_tag=None,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_size = int(img_size) if img_size is not None else get_model_img_size(model_name)

    if train_df is None or val_df is None:
        train_df, val_df = verify_splits(splits_dir)
    else:
        train_df = prepare_3class_df(train_df)
        val_df = prepare_3class_df(val_df)

    val_types = val_df["cell_type"].to_numpy() if "cell_type" in val_df.columns else None
    val_mods = val_df["module_id"].to_numpy() if "module_id" in val_df.columns else None

    train_loader, val_loader = make_dataloaders_from_dfs(
        train_df, val_df, images_root, preset=preset, img_size=resolved_size,
        input_mode=input_mode, crop_border=crop_border, fda_prob=fda_prob,
        batch_size=batch_size, num_workers=num_workers, seed=seed,
    )

    use_aux = aux_weight > 0.0
    model = build_el_model(
        model_name, num_classes=NUM_CLASSES, pretrained=True,
        dropout=dropout, use_aux_cell_type=use_aux,
    ).to(device)
    criterion = build_loss(loss_name, train_df["label"].to_numpy(), device, weight_power=weight_power)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    run_tag = run_tag or f"3cls_{model_name}_{loss_name}_{resolved_size}"
    ckpt_path = output_dir / f"best_{run_tag}.pth"

    hp = get_model_hyperparams(model_name)
    history = []
    best_f1, best_metrics, best_epoch = -1.0, None, 0
    no_improve = 0
    t0 = time.time()
    total_epochs = warmup_epochs + finetune_epochs
    weights_preview = [round(float(x), 3) for x in compute_mild_class_weights(train_df["label"].to_numpy(), power=weight_power)]

    print(
        f"\n=== Training 3-Class {model_name} ({resolved_size}px, {input_mode}, border={crop_border}, fda={fda_prob}) | "
        f"loss={loss_name} weights={weights_preview} | shuffle=True | epochs={total_epochs} | device={device} ==="
    )

    if warmup_epochs > 0:
        set_backbone_trainable(model, trainable=False)
        warmup_lr = 8.0e-4
        optimizer = make_adamw(
            build_llrd_param_groups(model, model_name, backbone_lr=0.0, head_lr=warmup_lr, weight_decay=hp["weight_decay"]),
            device,
        )
        for epoch in range(1, warmup_epochs + 1):
            t_ep = time.perf_counter()
            tr_loss, tr_m = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device,
                aux_weight=aux_weight, mixup_alpha=0.0, mixup_prob=0.0, ema=None,
            )
            va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types, module_ids=val_mods)
            ep_sec = time.perf_counter() - t_ep
            sus_f1 = va_m["per_class_f1"][1]
            history.append({
                "epoch": epoch, "stage": "warmup", "lr": warmup_lr,
                "epoch_seconds": round(ep_sec, 2),
                "train_loss": tr_loss, "val_loss": va_loss,
                "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": va_m["macro_f1"],
                "val_suspected_f1": sus_f1, "val_acc": va_m["accuracy"],
            })
            print(
                f"[Warmup   {epoch:02d}/{warmup_epochs}] lr={warmup_lr:.1e} | tr_f1={tr_m['macro_f1']:.4f} | "
                f"va_f1={va_m['macro_f1']:.4f} | sus_f1={sus_f1:.4f} | va_acc={va_m['accuracy']:.4f} | {ep_sec:.1f}s"
            )
            if va_m["macro_f1"] > best_f1:
                best_f1, best_metrics, best_epoch = va_m["macro_f1"], _strip_logits(va_m), epoch
                torch.save({
                    "num_classes": NUM_CLASSES, "model_name": model_name, "img_size": resolved_size,
                    "input_mode": input_mode, "crop_border": crop_border, "dropout": dropout,
                    "use_aux_cell_type": use_aux, "state_dict": cpu_state_dict(model), "val_metrics": best_metrics,
                }, ckpt_path)

    set_backbone_trainable(model, trainable=True)
    tr_p, tot_p = count_trainable_params(model)
    param_groups = build_llrd_param_groups(
        model, model_name, backbone_lr=hp["backbone_lr"], head_lr=hp["head_lr"],
        weight_decay=hp["weight_decay"], llrd_decay=hp["llrd_decay"],
    )
    lrs = sorted({round(g["lr"], 8) for g in param_groups})
    print(f"   -> LLRD finetune: {tr_p / 1e6:.2f}M / {tot_p / 1e6:.2f}M params | LR [{lrs[0]:.1e} .. {lrs[-1]:.1e}] (decay={hp['llrd_decay']})")

    optimizer = make_adamw(param_groups, device)
    lr_warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.20, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, finetune_epochs - 2), eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [lr_warm, cosine], milestones=[2])
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None

    for step in range(1, finetune_epochs + 1):
        epoch = warmup_epochs + step
        t_ep = time.perf_counter()
        epoch_lr = max(float(g["lr"]) for g in optimizer.param_groups)
        tr_loss, tr_m = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            aux_weight=aux_weight, mixup_alpha=mixup_alpha, mixup_prob=mixup_prob, ema=ema,
        )
        va_loss, va_m = evaluate_loader(model, val_loader, criterion, device, cell_types=val_types, module_ids=val_mods)
        chosen_model, chosen_loss, chosen_m, source_tag = model, va_loss, va_m, "raw"

        if ema is not None:
            ema_loss, ema_m = evaluate_loader(ema.ema, val_loader, criterion, device, cell_types=val_types, module_ids=val_mods)
            if ema_m["macro_f1"] >= va_m["macro_f1"]:
                chosen_model, chosen_loss, chosen_m, source_tag = ema.ema, ema_loss, ema_m, "ema"

        scheduler.step()
        ep_sec = time.perf_counter() - t_ep
        sus_f1 = chosen_m["per_class_f1"][1]
        history.append({
            "epoch": epoch, "stage": "finetune", "lr": epoch_lr,
            "epoch_seconds": round(ep_sec, 2),
            "train_loss": tr_loss, "val_loss": chosen_loss,
            "train_macro_f1": tr_m["macro_f1"], "val_macro_f1": chosen_m["macro_f1"],
            "val_suspected_f1": sus_f1, "val_acc": chosen_m["accuracy"], "eval_source": source_tag,
        })
        print(
            f"[Finetune {step:02d}/{finetune_epochs}] lr={epoch_lr:.1e} | tr_f1={tr_m['macro_f1']:.4f} | "
            f"va_f1={chosen_m['macro_f1']:.4f} ({source_tag}) | sus_f1={sus_f1:.4f} | va_acc={chosen_m['accuracy']:.4f} | {ep_sec:.1f}s"
        )

        if chosen_m["macro_f1"] > best_f1:
            best_f1, best_metrics, best_epoch = chosen_m["macro_f1"], _strip_logits(chosen_m), epoch
            no_improve = 0
            torch.save({
                "num_classes": NUM_CLASSES, "model_name": model_name, "img_size": resolved_size,
                "input_mode": input_mode, "crop_border": crop_border, "dropout": dropout,
                "use_aux_cell_type": use_aux, "state_dict": cpu_state_dict(chosen_model), "val_metrics": best_metrics,
            }, ckpt_path)
            print(f"   -> Best saved ({ckpt_path.name}, Val Macro F1={best_f1:.4f}, Suspected F1={sus_f1:.4f}, {source_tag})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"   -> Early stopping after {patience} epochs without Val Macro F1 gain.")
                break

    save_training_curves(history, plots_dir / f"curves_{run_tag}.png", run_tag, warmup_epochs, best_epoch)
    save_confusion_matrix(best_metrics["confusion_matrix"], plots_dir / f"cm_{run_tag}.png", f"{run_tag} — 3-Class Val CM")

    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    best_row = next((h for h in history if h["epoch"] == best_epoch), history[-1])
    summary = {
        "run_tag": run_tag,
        "model_name": model_name,
        "img_size": resolved_size,
        "input_mode": input_mode,
        "crop_border": crop_border,
        "loss_name": loss_name,
        "best_epoch": best_epoch,
        "train_macro_f1_at_best": round(best_row["train_macro_f1"], 4),
        "val_macro_f1": round(best_metrics["macro_f1"], 4),
        "overfit_gap": round(best_row["train_macro_f1"] - best_metrics["macro_f1"], 4),
        "val_suspected_f1": round(best_metrics["per_class_f1"][1], 4),
        "val_accuracy": round(best_metrics["accuracy"], 4),
        "val_mono_f1": round(best_metrics.get("mono_macro_f1", 0.0), 4),
        "val_poly_f1": round(best_metrics.get("poly_macro_f1", 0.0), 4),
        "val_per_class_f1": [round(x, 4) for x in best_metrics["per_class_f1"]],
        "val_module_accuracy": best_metrics.get("per_module_accuracy", {}),
        "checkpoint_mb": size_mb,
        "avg_epoch_seconds": round(float(np.mean([h["epoch_seconds"] for h in history])), 2),
        "train_seconds": round(time.time() - t0, 1),
        "checkpoint_path": str(ckpt_path),
    }

    report = {"summary": summary, "best_metrics": best_metrics, "history": history}
    (output_dir / f"report_{run_tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Finished {run_tag}: Val Macro F1={summary['val_macro_f1']} | Per-class={summary['val_per_class_f1']} "
        f"| gap={summary['overfit_gap']:+.4f} ({size_mb} MB)\n"
    )
    del model, ema, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def compare_models(model_names=SUPPORTED_MODELS, **kwargs):
    rows = [train_model(model_name=name, **kwargs) for name in model_names]
    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    out_dir = Path(kwargs.get("output_dir", DEFAULT_OUTPUT_DIR))
    table.to_csv(out_dir / "validation_comparison.csv", index=False)
    save_comparison_chart(
        table, "model_name", out_dir / "plots" / "model_comparison.png",
        title="EL V5 3-Class Validation Comparison (Natural Shuffle + Mild Weights + FDA)",
    )
    print("\n=== 3-Class Validation Comparison (V5) ===")
    cols = ["model_name", "img_size", "val_macro_f1", "val_suspected_f1", "overfit_gap", "val_accuracy", "val_mono_f1", "val_poly_f1"]
    print(table[cols])
    return table


def run_module_cv(
    model_name="dinov3_vit_small",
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
    oof_logits = np.zeros((len(dev_df), NUM_CLASSES), dtype=np.float32)
    oof_probs = np.zeros((len(dev_df), NUM_CLASSES), dtype=np.float64)
    fold_rows = []
    fold_ckpts = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(dev_df, dev_df["label"], dev_df["module_id"]), 1):
        tr_fold = dev_df.iloc[tr_idx].reset_index(drop=True)
        va_fold = dev_df.iloc[va_idx].reset_index(drop=True)
        tag = f"cv_fold{fold_idx}_{model_name}"

        fold_kwargs = dict(train_kwargs)
        fold_kwargs["seed"] = int(train_kwargs.get("seed", 42)) + fold_idx - 1

        summary = train_model(
            model_name=model_name,
            splits_dir=splits_dir,
            images_root=images_root,
            output_dir=cv_dir,
            train_df=tr_fold,
            val_df=va_fold,
            run_tag=tag,
            **fold_kwargs,
        )
        fold_rows.append(summary)
        fold_ckpts.append(summary["checkpoint_path"])

        ckpt = torch.load(summary["checkpoint_path"], map_location=device, weights_only=False)
        model = build_el_model(
            model_name, num_classes=NUM_CLASSES, pretrained=False,
            dropout=ckpt.get("dropout", 0.35), use_aux_cell_type=ckpt.get("use_aux_cell_type", True),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        eval_tf = get_el_eval_transform(
            img_size=ckpt["img_size"],
            input_mode=ckpt["input_mode"],
            crop_border=ckpt.get("crop_border", DEFAULT_CROP_BORDER),
        )
        va_ds = ELPV3ClassDataset(
            va_fold, images_root, transform=eval_tf, fda_prob=0.0,
            cache_in_ram=False, cache_eval_tensors=False,
        )
        va_loader = DataLoader(
            va_ds, batch_size=train_kwargs.get("batch_size", 32), shuffle=False,
            num_workers=train_kwargs.get("num_workers", DEFAULT_WORKERS),
            pin_memory=torch.cuda.is_available(),
        )
        criterion = build_loss("ce", tr_fold["label"].to_numpy(), device, weight_power=0.0)
        _, va_m = evaluate_loader(model, va_loader, criterion, device)
        oof_logits[va_idx] = va_m["logits"].numpy()
        oof_probs[va_idx] = F.softmax(va_m["logits"], dim=1).numpy()

        del model, va_loader, va_ds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    y_dev = dev_df["label"].to_numpy()
    cell_types = dev_df["cell_type"].to_numpy() if "cell_type" in dev_df.columns else None
    module_ids = dev_df["module_id"].to_numpy()

    oof_argmax = compute_metrics(y_dev, oof_probs.argmax(axis=1), cell_types=cell_types, module_ids=module_ids)
    nested = evaluate_nested_decision_rules(oof_probs, y_dev, module_ids=module_ids, min_gain=0.005)
    mult_params, _ = fit_class_multipliers(oof_probs, y_dev)
    cut_params, _ = fit_ordinal_cutpoints(oof_probs, y_dev)
    oof_mult = compute_metrics(y_dev, predict_with_multipliers(oof_probs, mult_params), cell_types=cell_types, module_ids=module_ids)
    oof_cut = compute_metrics(y_dev, predict_with_cutpoints(oof_probs, cut_params), cell_types=cell_types, module_ids=module_ids)

    np.save(cv_dir / f"oof_logits_{model_name}.npy", oof_logits)
    np.save(cv_dir / f"oof_probs_{model_name}.npy", oof_probs)
    save_confusion_matrix(
        oof_argmax["confusion_matrix"],
        output_dir / "plots" / f"cm_cv_oof_{model_name}.png",
        f"{model_name} — 5-Fold 3-Class OOF CM",
    )

    cv_report = {
        "num_classes": NUM_CLASSES,
        "model_name": model_name,
        "n_splits": n_splits,
        "dev_cells": len(dev_df),
        "dev_modules": int(dev_df["module_id"].nunique()),
        "mean_fold_macro_f1": round(float(np.mean([r["val_macro_f1"] for r in fold_rows])), 4),
        "std_fold_macro_f1": round(float(np.std([r["val_macro_f1"] for r in fold_rows])), 4),
        "mean_overfit_gap": round(float(np.mean([r["overfit_gap"] for r in fold_rows])), 4),
        "oof_argmax_metrics": oof_argmax,
        "nested_rule_check": nested,
        "oof_class_multipliers": mult_params,
        "oof_multiplier_metrics": oof_mult,
        "oof_ordinal_cutpoints": cut_params,
        "oof_cutpoint_metrics": oof_cut,
        "oof_logits_path": str(cv_dir / f"oof_logits_{model_name}.npy"),
        "oof_probs_path": str(cv_dir / f"oof_probs_{model_name}.npy"),
        "fold_checkpoints": fold_ckpts,
        "folds": fold_rows,
    }
    (output_dir / f"cv_summary_{model_name}.json").write_text(json.dumps(cv_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[5-FOLD CV DONE] {model_name} (37 modules, 3-class):\n"
        f"  Mean Fold F1 = {cv_report['mean_fold_macro_f1']} ± {cv_report['std_fold_macro_f1']} | Mean Gap = {cv_report['mean_overfit_gap']:+.4f}\n"
        f"  OOF Argmax   = {oof_argmax['macro_f1']:.4f} | per_class={np.round(oof_argmax['per_class_f1'], 3).tolist()}\n"
        f"  Nested Check = rule='{nested['rule']}' (argmax={nested['argmax_f1']}, mult={nested['nested_mult_f1']}, cuts={nested['nested_cut_f1']})"
    )
    return cv_report


def run_multi_arch_cv(
    model_names=("dinov3_vit_small", "swin_t", "densenet121"),
    n_splits=5,
    splits_dir=DEFAULT_SPLITS_DIR,
    images_root=DEFAULT_IMAGES_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    **train_kwargs,
):
    output_dir = Path(output_dir)
    train_df, val_df = verify_splits(splits_dir)
    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    y_dev = dev_df["label"].to_numpy()
    cell_types = dev_df["cell_type"].to_numpy() if "cell_type" in dev_df.columns else None
    module_ids = dev_df["module_id"].to_numpy()

    reports, rows, oof_probs_list = [], [], []
    for arch in model_names:
        rep = run_module_cv(
            model_name=arch, n_splits=n_splits, splits_dir=splits_dir,
            images_root=images_root, output_dir=output_dir, **train_kwargs,
        )
        reports.append(rep)
        oof_probs_list.append(np.load(rep["oof_probs_path"]))
        om = rep["oof_argmax_metrics"]
        rows.append({
            "model_name": arch,
            "oof_macro_f1": round(om["macro_f1"], 4),
            "oof_suspected_f1": round(om["per_class_f1"][1], 4),
            "oof_accuracy": round(om["accuracy"], 4),
            "oof_mono_f1": round(om.get("mono_macro_f1", 0.0), 4),
            "oof_poly_f1": round(om.get("poly_macro_f1", 0.0), 4),
            "mean_overfit_gap": rep["mean_overfit_gap"],
            "nested_best_rule": rep["nested_rule_check"]["rule"],
            "nested_oof_f1": rep["nested_rule_check"]["nested_oof_f1"],
        })

    if len(oof_probs_list) >= 2:
        blend_probs = np.mean(oof_probs_list, axis=0)
        blend_m = compute_metrics(y_dev, blend_probs.argmax(axis=1), cell_types=cell_types, module_ids=module_ids)
        blend_nested = evaluate_nested_decision_rules(blend_probs, y_dev, module_ids=module_ids, min_gain=0.005)
        rows.append({
            "model_name": f"blend({len(oof_probs_list)}_archs)",
            "oof_macro_f1": round(blend_m["macro_f1"], 4),
            "oof_suspected_f1": round(blend_m["per_class_f1"][1], 4),
            "oof_accuracy": round(blend_m["accuracy"], 4),
            "oof_mono_f1": round(blend_m.get("mono_macro_f1", 0.0), 4),
            "oof_poly_f1": round(blend_m.get("poly_macro_f1", 0.0), 4),
            "mean_overfit_gap": round(float(np.mean([r["mean_overfit_gap"] for r in reports])), 4),
            "nested_best_rule": blend_nested["rule"],
            "nested_oof_f1": blend_nested["nested_oof_f1"],
        })
        print(
            f"\n[MULTI-ARCH OOF BLEND] {list(model_names)}: OOF Macro F1={blend_m['macro_f1']:.4f} "
            f"| Suspected F1={blend_m['per_class_f1'][1]:.4f} | Nested Best={blend_nested['rule']} ({blend_nested['nested_oof_f1']})"
        )

    table = pd.DataFrame(rows).sort_values("nested_oof_f1", ascending=False)
    table.to_csv(output_dir / "cv_comparison.csv", index=False)
    save_comparison_chart(table, "model_name", output_dir / "plots" / "cv_comparison.png", title="EL V5 3-Class 5-Fold CV Comparison")
    return table, reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dinov3_vit_small", "swin_t", "densenet121"], choices=SUPPORTED_MODELS)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--loss", default="ordinal_hybrid", choices=SUPPORTED_LOSSES)
    parser.add_argument("--weight-power", type=float, default=0.50)
    parser.add_argument("--preset", default="el_clean_aug", choices=("basic", "el_clean_aug"))
    parser.add_argument("--input-mode", default=DEFAULT_INPUT_MODE, choices=("el_debiased_3ch", "grayscale"))
    parser.add_argument("--crop-border", type=int, default=DEFAULT_CROP_BORDER)
    parser.add_argument("--fda-prob", type=float, default=0.45)
    parser.add_argument("--img-size", type=int, default=None)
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
    parser.add_argument("--cv-folds", type=int, default=0)
    args = parser.parse_args()

    common_kwargs = dict(
        splits_dir=args.splits_dir,
        images_root=args.images_root,
        output_dir=args.output_dir,
        loss_name=args.loss,
        weight_power=args.weight_power,
        preset=args.preset,
        input_mode=args.input_mode,
        crop_border=args.crop_border,
        fda_prob=args.fda_prob,
        img_size=args.img_size,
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
        run_multi_arch_cv(model_names=args.models, n_splits=args.cv_folds, **common_kwargs)
    else:
        compare_models(args.models, **common_kwargs)
