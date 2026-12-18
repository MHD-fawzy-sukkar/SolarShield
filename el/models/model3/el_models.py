import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_CLASSES = 4
SUPPORTED_MODELS = (
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "convnext_tiny",
    "vgg19_bn",
    "swin_t",
)
TRANSFORMER_MODELS = {"convnext_tiny", "swin_t"}
SUPPORTED_LOSSES = ("binomial_ordinal", "ordinal_hybrid", "coral_ordinal", "ordinal_focal", "ce")


class ELMultiTaskNet(nn.Module):
    def __init__(self, backbone, feat_dim, num_classes=NUM_CLASSES, dropout=0.5, use_aux_cell_type=True):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))
        self.aux_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 1)) if use_aux_cell_type else None

    def forward_train(self, x):
        feats = self.backbone(x)
        logits = self.head(feats)
        aux_logit = self.aux_head(feats).squeeze(-1) if self.aux_head is not None else None
        return logits, aux_logit

    def forward(self, x):
        return self.head(self.backbone(x))


def build_el_model(name="resnet18", num_classes=NUM_CLASSES, pretrained=True, dropout=0.5, use_aux_cell_type=True):
    if name == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=w)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=w)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=w)
        feat_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = models.densenet121(weights=w)
        feat_dim = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=w, stochastic_depth_prob=0.25)
        feat_dim = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    if name == "vgg19_bn":
        w = models.VGG19_BN_Weights.DEFAULT if pretrained else None
        backbone = models.vgg19_bn(weights=w)
        backbone.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        backbone.classifier = nn.Identity()
        return ELMultiTaskNet(backbone, 512, num_classes, dropout, use_aux_cell_type)

    if name == "swin_t":
        w = models.Swin_T_Weights.DEFAULT if pretrained else None
        backbone = models.swin_t(weights=w)
        feat_dim = backbone.head.in_features
        backbone.head = nn.Identity()
        return ELMultiTaskNet(backbone, feat_dim, num_classes, dropout, use_aux_cell_type)

    raise ValueError(f"Unsupported model '{name}'. Choose from: {', '.join(SUPPORTED_MODELS)}")


def _head_param_ids(model):
    ids = {id(p) for p in model.head.parameters()}
    if getattr(model, "aux_head", None) is not None:
        ids.update(id(p) for p in model.aux_head.parameters())
    return ids


def _unfreeze_modules(modules):
    for mod in modules:
        for p in mod.parameters():
            p.requires_grad = True


def set_backbone_stage(model, model_name, stage="partial"):
    for p in model.parameters():
        p.requires_grad = False

    head_modules = [model.head]
    if getattr(model, "aux_head", None) is not None:
        head_modules.append(model.aux_head)
    _unfreeze_modules(head_modules)

    if stage == "warmup":
        return

    if stage == "full":
        for p in model.parameters():
            p.requires_grad = True
        return

    if stage != "partial":
        raise ValueError(f"Unknown stage '{stage}'. Choose from: warmup, partial, full")

    b = model.backbone
    if model_name in ("resnet18", "resnet50"):
        _unfreeze_modules([b.layer4])
    elif model_name == "efficientnet_b0":
        _unfreeze_modules([b.features[6:]])
    elif model_name == "densenet121":
        _unfreeze_modules([b.features.denseblock4, b.features.norm5])
    elif model_name == "convnext_tiny":
        _unfreeze_modules([b.features[6:], b.classifier])
    elif model_name == "vgg19_bn":
        _unfreeze_modules([b.features[37:]])
    elif model_name == "swin_t":
        _unfreeze_modules([b.features[6:], b.norm])
    else:
        for p in model.parameters():
            p.requires_grad = True


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def split_param_groups(model, name=None, backbone_lr=5e-5, head_lr=4e-4):
    head_ids = _head_param_ids(model)
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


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

    if loss_name == "binomial_ordinal":
        return BinomialOrdinalLoss(weight=w, ce_weight=0.35, neighbor_mass=0.08).to(device)

    if loss_name == "ordinal_hybrid":
        return OrdinalHybridLoss(weight=w, neighbor_mass=0.08, reg_weight=2.0).to(device)

    if loss_name == "coral_ordinal":
        return CumulativeOrdinalLoss(weight=w, ce_weight=0.35, neighbor_mass=0.06).to(device)

    if loss_name == "ordinal_focal":
        return OrdinalFocalLoss(weight=w, gamma=1.5, neighbor_mass=0.08, reg_weight=2.0).to(device)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    raise ValueError(f"Unknown loss '{loss_name}'. Choose from: {', '.join(SUPPORTED_LOSSES)}")
