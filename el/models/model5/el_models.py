import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_CLASSES = 3
CLASS_NAMES = [
    "0 (No Defect)",
    "1/3-2/3 (Suspected Defect)",
    "1 (Confirmed Defect)",
]
SHORT_CLASS_NAMES = ["0 (No Defect)", "Suspected (1/3-2/3)", "1 (Defect)"]
ORDINAL_LEVELS = np.array([0.0, 0.5, 1.0], dtype=np.float64)

DINOV3_SPECS = {
    "dinov3_vit_small": {
        "timm_name": "vit_small_patch16_dinov3.lvd1689m",
        "kind": "vit",
        "drop_path_rate": 0.15,
        "backbone_lr": 6e-5,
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

SUPPORTED_MODELS = (
    "dinov3_vit_small",
    "swin_t",
    "dinov3_convnext_tiny",
    "densenet121",
    "resnet18",
    "vgg19_bn",
)
SUPPORTED_LOSSES = ("ordinal_hybrid", "coral_ordinal", "ce")


def map_elpv_label_to_3class(raw_label):
    v = int(raw_label)
    if v <= 0:
        return 0
    if v in (1, 2):
        return 1
    return 2


def map_elpv_labels_array(raw_labels):
    arr = np.asarray(raw_labels, dtype=np.int64)
    out = np.zeros_like(arr)
    out[(arr == 1) | (arr == 2)] = 1
    out[arr >= 3] = 2
    return out


def get_model_hyperparams(model_name):
    if model_name in DINOV3_SPECS:
        spec = DINOV3_SPECS[model_name]
        return {
            "backbone_lr": spec["backbone_lr"],
            "head_lr": spec["head_lr"],
            "llrd_decay": spec["llrd_decay"],
            "weight_decay": spec["weight_decay"],
        }
    if model_name == "swin_t":
        return {"backbone_lr": 3.5e-5, "head_lr": 3e-4, "llrd_decay": 0.72, "weight_decay": 0.05}
    if model_name == "vgg19_bn":
        return {"backbone_lr": 6e-5, "head_lr": 4e-4, "llrd_decay": 0.68, "weight_decay": 0.03}
    return {"backbone_lr": 8e-5, "head_lr": 4e-4, "llrd_decay": 0.70, "weight_decay": 0.03}


class ELMultiTaskNet(nn.Module):
    def __init__(self, backbone, feat_dim, num_classes=NUM_CLASSES, dropout=0.35, use_aux_cell_type=True, use_layernorm=False):
        super().__init__()
        self.backbone = backbone
        head_layers = [nn.LayerNorm(feat_dim)] if use_layernorm else []
        head_layers.extend([nn.Dropout(dropout), nn.Linear(feat_dim, num_classes)])
        self.head = nn.Sequential(*head_layers)

        if use_aux_cell_type:
            aux_layers = [nn.LayerNorm(feat_dim)] if use_layernorm else []
            aux_layers.extend([nn.Dropout(dropout), nn.Linear(feat_dim, 1)])
            self.aux_head = nn.Sequential(*aux_layers)
        else:
            self.aux_head = None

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
        return ELMultiTaskNet(backbone, int(backbone.num_features), num_classes, dropout, use_aux_cell_type, use_layernorm=True)

    if name == "swin_t":
        w = models.Swin_T_Weights.DEFAULT if pretrained else None
        backbone = models.swin_t(weights=w)
        feat_dim = backbone.head.in_features
        backbone.head = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = models.densenet121(weights=w)
        feat_dim = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=w)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "vgg19_bn":
        w = models.VGG19_BN_Weights.DEFAULT if pretrained else None
        backbone = models.vgg19_bn(weights=w)
        backbone.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        backbone.classifier = nn.Identity()
        return ELMultiTaskNet(backbone, 512, num_classes, dropout, use_aux_cell_type)

    raise ValueError(f"Unsupported model '{name}'. Choose from: {', '.join(SUPPORTED_MODELS)}")


def set_backbone_trainable(model, trainable=True):
    head_ids = {id(p) for p in model.head.parameters()}
    if getattr(model, "aux_head", None) is not None:
        head_ids.update(id(p) for p in model.aux_head.parameters())
    for p in model.parameters():
        p.requires_grad = True if trainable else (id(p) in head_ids)


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _is_no_decay_param(name, param):
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    lower = name.lower()
    return any(tok in lower for tok in ("cls_token", "reg_token", "pos_embed", "gamma", "norm", "bn", "relative_position_bias"))


def _layer_id_for_param(name, model, model_name):
    if name.startswith("head.") or name.startswith("aux_head."):
        return "head"

    if model_name in DINOV3_SPECS:
        kind = DINOV3_SPECS[model_name]["kind"]
        if kind == "vit":
            num_blocks = len(model.backbone.blocks)
            if name.startswith("backbone.blocks."):
                return int(name.split(".")[2]) + 1
            if name.startswith(("backbone.norm.", "backbone.fc_norm.")):
                return num_blocks + 1
            return 0
        if name.startswith("backbone.stages."):
            return int(name.split(".")[2]) + 1
        if name.startswith(("backbone.norm_pre.", "backbone.head.")):
            return 5
        return 0

    if model_name == "swin_t":
        if name.startswith("backbone.features."):
            return min(4, int(name.split(".")[2]) // 2 + 1)
        if name.startswith("backbone.norm."):
            return 4
        return 0

    if model_name == "resnet18":
        for stage, prefix in ((1, "backbone.layer1."), (2, "backbone.layer2."), (3, "backbone.layer3."), (4, "backbone.layer4.")):
            if name.startswith(prefix):
                return stage
        return 0

    if model_name == "densenet121":
        if "denseblock4" in name or "norm5" in name:
            return 4
        if "denseblock3" in name or "transition3" in name:
            return 3
        if "denseblock2" in name or "transition2" in name:
            return 2
        if "denseblock1" in name or "transition1" in name:
            return 1
        return 0

    if model_name == "vgg19_bn":
        if name.startswith("backbone.features."):
            idx = int(name.split(".")[2])
            if idx >= 37:
                return 4
            if idx >= 26:
                return 3
            if idx >= 13:
                return 2
            if idx >= 6:
                return 1
        return 0

    return 2


def _max_layer_id(model, model_name):
    if model_name in DINOV3_SPECS:
        if DINOV3_SPECS[model_name]["kind"] == "vit":
            return len(model.backbone.blocks) + 1
        return 5
    return 4


def build_llrd_param_groups(
    model,
    model_name,
    backbone_lr=6e-5,
    head_lr=3e-4,
    weight_decay=0.04,
    llrd_decay=0.72,
):
    max_layer = _max_layer_id(model, model_name)
    buckets = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_id = _layer_id_for_param(name, model, model_name)
        wd = 0.0 if _is_no_decay_param(name, param) else float(weight_decay)
        if layer_id == "head":
            lr = float(head_lr)
        else:
            depth = max(0, max_layer - int(layer_id))
            lr = float(backbone_lr) * (float(llrd_decay) ** depth)
        key = (round(lr, 12), wd)
        if key not in buckets:
            buckets[key] = {"params": [], "lr": lr, "weight_decay": wd}
        buckets[key]["params"].append(param)
    return list(buckets.values())


def compute_mild_class_weights(labels, power=0.50, num_classes=NUM_CLASSES):
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split is missing a class: counts={counts.tolist()}")
    weights = 1.0 / np.power(counts, float(power))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _build_ordinal_soft_matrix_3(neighbor_mass=0.05):
    half = neighbor_mass * 0.5
    return torch.tensor([
        [1.0 - neighbor_mass, neighbor_mass, 0.0],
        [half, 1.0 - neighbor_mass, half],
        [0.0, neighbor_mass, 1.0 - neighbor_mass],
    ], dtype=torch.float32)


class OrdinalHybridLoss3(nn.Module):
    def __init__(self, weight=None, neighbor_mass=0.05, reg_weight=0.6):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("soft_targets", _build_ordinal_soft_matrix_3(neighbor_mass))
        self.register_buffer("levels", torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32))
        self.reg_weight = float(reg_weight)

    def forward(self, logits, targets):
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=1)
            probs = log_probs.exp()

            soft_y = self.soft_targets[targets]
            ce_vec = -(soft_y * log_probs).sum(dim=1)
            if self.weight is not None:
                ce_vec = ce_vec * self.weight[targets]
            ce_loss = ce_vec.mean()

            exp_sev = (probs * self.levels).sum(dim=1)
            target_sev = self.levels[targets]
            reg_loss = F.smooth_l1_loss(exp_sev, target_sev, beta=0.15)
            return ce_loss + self.reg_weight * reg_loss


class CumulativeOrdinalLoss3(nn.Module):
    def __init__(self, weight=None, ce_weight=0.35, neighbor_mass=0.05):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("soft_targets", _build_ordinal_soft_matrix_3(neighbor_mass))
        self.ce_weight = float(ce_weight)

    def forward(self, logits, targets):
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=1)
            probs = log_probs.exp()

            cum_p1 = (probs[:, 1] + probs[:, 2]).clamp(1e-6, 1.0 - 1e-6)
            cum_p2 = probs[:, 2].clamp(1e-6, 1.0 - 1e-6)
            cum_probs = torch.stack([cum_p1, cum_p2], dim=1)
            cum_targets = torch.stack([(targets >= 1).float(), (targets >= 2).float()], dim=1)
            cum_loss = -(
                cum_targets * torch.log(cum_probs)
                + (1.0 - cum_targets) * torch.log(1.0 - cum_probs)
            ).mean(dim=1)

            soft_y = self.soft_targets[targets]
            ce_loss = -(soft_y * log_probs).sum(dim=1)
            if self.weight is not None:
                cum_loss = cum_loss * self.weight[targets]
                ce_loss = ce_loss * self.weight[targets]

            return cum_loss.mean() + self.ce_weight * ce_loss.mean()


def build_loss(loss_name, train_labels, device, weight_power=0.50):
    w = compute_mild_class_weights(train_labels, power=weight_power).to(device) if weight_power > 0.0 else None

    if loss_name == "ordinal_hybrid":
        return OrdinalHybridLoss3(weight=w, neighbor_mass=0.05, reg_weight=0.6).to(device)

    if loss_name == "coral_ordinal":
        return CumulativeOrdinalLoss3(weight=w, ce_weight=0.35, neighbor_mass=0.05).to(device)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    raise ValueError(f"Unknown loss '{loss_name}'. Choose from: {', '.join(SUPPORTED_LOSSES)}")
