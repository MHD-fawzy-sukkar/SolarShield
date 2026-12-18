import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_CLASSES = 4
DINOV3_SPECS = {
    "dinov3_vit_tiny": {
        "timm_name": "vit_tiny_patch16_dinov3_qkvb.eupe_lvd1689m",
        "kind": "vit",
        "drop_path_rate": 0.10,
        "backbone_lr": 8e-5,
        "head_lr": 4e-4,
        "llrd_decay": 0.78,
        "weight_decay": 0.05,
    },
    "dinov3_vit_small": {
        "timm_name": "vit_small_patch16_dinov3.lvd1689m",
        "kind": "vit",
        "drop_path_rate": 0.15,
        "backbone_lr": 6e-5,
        "head_lr": 3e-4,
        "llrd_decay": 0.75,
        "weight_decay": 0.05,
    },
    "dinov3_vit_small_plus": {
        "timm_name": "vit_small_plus_patch16_dinov3.lvd1689m",
        "kind": "vit",
        "drop_path_rate": 0.15,
        "backbone_lr": 5e-5,
        "head_lr": 3e-4,
        "llrd_decay": 0.75,
        "weight_decay": 0.05,
    },
    "dinov3_convnext_tiny": {
        "timm_name": "convnext_tiny.dinov3_lvd1689m",
        "kind": "convnext",
        "drop_path_rate": 0.20,
        "backbone_lr": 8e-5,
        "head_lr": 4e-4,
        "llrd_decay": 0.65,
        "weight_decay": 0.05,
    },
}

DEFAULT_MODEL_POOL = (
    "dinov3_vit_tiny",
    "dinov3_vit_small",
    "dinov3_convnext_tiny",
    "dinov3_vit_small_plus",
)
SUPPORTED_MODELS = DEFAULT_MODEL_POOL + ("swin_t",)
SUPPORTED_LOSSES = ("ordinal_hybrid", "binomial_ordinal", "coral_ordinal", "ordinal_focal", "ce")


def get_model_hyperparams(model_name):
    if model_name in DINOV3_SPECS:
        spec = DINOV3_SPECS[model_name]
        return {
            "backbone_lr": spec["backbone_lr"],
            "head_lr": spec["head_lr"],
            "llrd_decay": spec["llrd_decay"],
            "weight_decay": spec["weight_decay"],
        }
    return {
        "backbone_lr": 4e-5,
        "head_lr": 3e-4,
        "llrd_decay": 0.70,
        "weight_decay": 0.05,
    }


class ELMultiTaskNet(nn.Module):
    def __init__(self, backbone, feat_dim, num_classes=NUM_CLASSES, dropout=0.35, use_aux_cell_type=True):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.aux_head = (
            nn.Sequential(nn.LayerNorm(feat_dim), nn.Dropout(dropout), nn.Linear(feat_dim, 1))
            if use_aux_cell_type
            else None
        )

    def forward_train(self, x):
        feats = self.backbone(x)
        logits = self.head(feats)
        aux_logit = self.aux_head(feats).squeeze(-1) if self.aux_head is not None else None
        return logits, aux_logit

    def forward(self, x):
        return self.head(self.backbone(x))


def build_el_model(name="dinov3_vit_small", num_classes=NUM_CLASSES, pretrained=True, dropout=0.35, use_aux_cell_type=True):
    if name in DINOV3_SPECS:
        spec = DINOV3_SPECS[name]
        kwargs = {"pretrained": pretrained, "num_classes": 0, "drop_path_rate": spec["drop_path_rate"]}
        if spec["kind"] == "vit":
            kwargs["dynamic_img_size"] = True
        backbone = timm.create_model(spec["timm_name"], **kwargs)
        feat_dim = int(backbone.num_features)
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "swin_t":
        w = models.Swin_T_Weights.DEFAULT if pretrained else None
        backbone = models.swin_t(weights=w)
        feat_dim = backbone.head.in_features
        backbone.head = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    raise ValueError(f"Unsupported model '{name}'. Choose from: {', '.join(SUPPORTED_MODELS)}")


def build_cell_type_router(pretrained=True, dropout=0.2):
    w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_small(weights=w)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 2))
    return net


def set_backbone_stage(model, stage="full"):
    if stage == "warmup":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
        if getattr(model, "aux_head", None) is not None:
            for p in model.aux_head.parameters():
                p.requires_grad = True
        return

    if stage == "full":
        for p in model.parameters():
            p.requires_grad = True
        return

    raise ValueError(f"Unknown stage '{stage}'. Choose from: warmup, full")


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _is_no_decay_param(name, param):
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    lower = name.lower()
    return any(tok in lower for tok in ("cls_token", "reg_token", "pos_embed", "gamma", "norm"))


def _layer_id_for_param(name, model, model_name):
    if name.startswith("head.") or name.startswith("aux_head."):
        return "head"

    if model_name in DINOV3_SPECS:
        kind = DINOV3_SPECS[model_name]["kind"]
        if kind == "vit":
            num_blocks = len(model.backbone.blocks)
            if name.startswith("backbone.blocks."):
                idx = int(name.split(".")[2])
                return idx + 1
            if name.startswith(("backbone.norm.", "backbone.fc_norm.")):
                return num_blocks + 1
            return 0

        if kind == "convnext":
            if name.startswith("backbone.stages."):
                idx = int(name.split(".")[2])
                return idx + 1
            if name.startswith(("backbone.norm_pre.", "backbone.head.")):
                return 5
            return 0

    if model_name == "swin_t":
        if name.startswith("backbone.features."):
            idx = int(name.split(".")[2])
            return min(4, idx // 2 + 1)
        if name.startswith("backbone.norm."):
            return 5
        return 0

    return 1


def _max_backbone_layer(model, model_name):
    if model_name in DINOV3_SPECS:
        kind = DINOV3_SPECS[model_name]["kind"]
        if kind == "vit":
            return len(model.backbone.blocks) + 1
        return 5
    return 5


def build_llrd_param_groups(
    model,
    model_name,
    backbone_lr=6e-5,
    head_lr=3e-4,
    weight_decay=0.05,
    llrd_decay=0.75,
):
    max_layer = _max_backbone_layer(model, model_name)
    buckets = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        layer_id = _layer_id_for_param(name, model, model_name)
        wd = 0.0 if _is_no_decay_param(name, param) else float(weight_decay)

        if layer_id == "head":
            lr = float(head_lr)
        else:
            depth_from_top = max(0, max_layer - int(layer_id))
            lr = float(backbone_lr) * (float(llrd_decay) ** depth_from_top)

        key = (round(lr, 12), wd)
        if key not in buckets:
            buckets[key] = {"params": [], "lr": lr, "weight_decay": wd}
        buckets[key]["params"].append(param)

    return list(buckets.values())


def compute_class_weights(labels, mode="mild", num_classes=NUM_CLASSES):
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split is missing a class: counts={counts.tolist()}")

    if mode == "mild":
        weights = 1.0 / np.power(counts, 0.25)
        weights = weights / weights.mean()
    elif mode == "sqrt":
        weights = 1.0 / np.sqrt(counts)
        weights = weights / weights.mean()
    elif mode == "inverse":
        weights = len(labels) / (num_classes * counts)
    else:
        raise ValueError(f"Unknown weight mode '{mode}'.")

    return torch.tensor(weights, dtype=torch.float32)


def _build_ordinal_soft_matrix(neighbor_mass=0.08):
    half = neighbor_mass * 0.5
    return torch.tensor([
        [1.0 - neighbor_mass, neighbor_mass, 0.0, 0.0],
        [half, 1.0 - neighbor_mass, half, 0.0],
        [0.0, half, 1.0 - neighbor_mass, half],
        [0.0, 0.0, neighbor_mass, 1.0 - neighbor_mass],
    ], dtype=torch.float32)


class OrdinalHybridLoss(nn.Module):
    def __init__(self, weight=None, neighbor_mass=0.08, reg_weight=2.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("soft_targets", _build_ordinal_soft_matrix(neighbor_mass))
        self.register_buffer("levels", torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float32))
        self.reg_weight = float(reg_weight)

    def forward(self, logits, targets):
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=1)
            probs = log_probs.exp()

            soft_y = self.soft_targets[targets]
            per_sample_ce = -(soft_y * log_probs).sum(dim=1)
            if self.weight is not None:
                per_sample_ce = per_sample_ce * self.weight[targets]
            ce_loss = per_sample_ce.mean()

            exp_prob = (probs * self.levels).sum(dim=1)
            target_prob = self.levels[targets]
            reg_loss = F.smooth_l1_loss(exp_prob, target_prob, beta=0.15)
            return ce_loss + self.reg_weight * reg_loss


class BinomialOrdinalLoss(nn.Module):
    def __init__(self, weight=None, ce_weight=0.35, neighbor_mass=0.08):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("soft_targets", _build_ordinal_soft_matrix(neighbor_mass))
        self.register_buffer("levels", torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float32))
        self.ce_weight = float(ce_weight)

    def forward(self, logits, targets):
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=1)
            probs = log_probs.exp()

            exp_prob = (probs * self.levels).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
            target_prob = self.levels[targets]
            sev_bce = -(target_prob * torch.log(exp_prob) + (1.0 - target_prob) * torch.log(1.0 - exp_prob))

            soft_y = self.soft_targets[targets]
            ce_loss = -(soft_y * log_probs).sum(dim=1)
            if self.weight is not None:
                sev_bce = sev_bce * self.weight[targets]
                ce_loss = ce_loss * self.weight[targets]

            return sev_bce.mean() + self.ce_weight * ce_loss.mean()


class CumulativeOrdinalLoss(nn.Module):
    def __init__(self, weight=None, ce_weight=0.35, neighbor_mass=0.06):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("soft_targets", _build_ordinal_soft_matrix(neighbor_mass))
        self.ce_weight = float(ce_weight)

    def forward(self, logits, targets):
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=1)
            probs = log_probs.exp()

            cum_p1 = (probs[:, 1] + probs[:, 2] + probs[:, 3]).clamp(1e-6, 1.0 - 1e-6)
            cum_p2 = (probs[:, 2] + probs[:, 3]).clamp(1e-6, 1.0 - 1e-6)
            cum_p3 = probs[:, 3].clamp(1e-6, 1.0 - 1e-6)
            cum_probs = torch.stack([cum_p1, cum_p2, cum_p3], dim=1)

            cum_targets = torch.stack([
                (targets >= 1).float(),
                (targets >= 2).float(),
                (targets >= 3).float(),
            ], dim=1)
            cum_loss = -(
                cum_targets * torch.log(cum_probs)
                + (1.0 - cum_targets) * torch.log(1.0 - cum_probs)
            ).mean(dim=1)
            if self.weight is not None:
                cum_loss = cum_loss * self.weight[targets]

            soft_y = self.soft_targets[targets]
            ce_loss = -(soft_y * log_probs).sum(dim=1)
            if self.weight is not None:
                ce_loss = ce_loss * self.weight[targets]

            return cum_loss.mean() + self.ce_weight * ce_loss.mean()


class OrdinalFocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.5, neighbor_mass=0.08, reg_weight=2.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("soft_targets", _build_ordinal_soft_matrix(neighbor_mass))
        self.register_buffer("levels", torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=torch.float32))
        self.gamma = float(gamma)
        self.reg_weight = float(reg_weight)

    def forward(self, logits, targets):
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=1)
            probs = log_probs.exp()

            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
            focal = (1.0 - pt) ** self.gamma
            soft_y = self.soft_targets[targets]
            ce_loss = -(soft_y * log_probs).sum(dim=1) * focal
            if self.weight is not None:
                ce_loss = ce_loss * self.weight[targets]

            exp_prob = (probs * self.levels).sum(dim=1)
            target_prob = self.levels[targets]
            reg_loss = F.smooth_l1_loss(exp_prob, target_prob, beta=0.15)
            return ce_loss.mean() + self.reg_weight * reg_loss


def build_loss(loss_name, train_labels, device, use_class_weights=False):
    w = compute_class_weights(train_labels, mode="mild").to(device) if use_class_weights else None

    if loss_name == "ordinal_hybrid":
        return OrdinalHybridLoss(weight=w, neighbor_mass=0.08, reg_weight=2.0).to(device)

    if loss_name == "binomial_ordinal":
        return BinomialOrdinalLoss(weight=w, ce_weight=0.35, neighbor_mass=0.08).to(device)

    if loss_name == "coral_ordinal":
        return CumulativeOrdinalLoss(weight=w, ce_weight=0.35, neighbor_mass=0.06).to(device)

    if loss_name == "ordinal_focal":
        return OrdinalFocalLoss(weight=w, gamma=1.5, neighbor_mass=0.08, reg_weight=2.0).to(device)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    raise ValueError(f"Unknown loss '{loss_name}'. Choose from: {', '.join(SUPPORTED_LOSSES)}")
