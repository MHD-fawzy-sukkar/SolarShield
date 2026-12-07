"""Model backbones and imbalance-aware loss functions for the EL classifier."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_CLASSES = 4
SUPPORTED_MODELS = (
    "resnet18",
    "densenet121",
    "efficientnet_b0",
    "convnext_tiny",
    "swin_t",
    "dinov2_vits14",
)
TRANSFORMER_MODELS = {"convnext_tiny", "swin_t", "dinov2_vits14"}


def _make_head(in_features, num_classes, dropout):
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))


def build_el_model(name="resnet18", num_classes=NUM_CLASSES, pretrained=True, dropout=0.2):
    """Build a pretrained CNN or Vision Transformer with a 4-class EL head."""
    if name == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=w)
        model.fc = _make_head(model.fc.in_features, num_classes, dropout)
        return model

    if name == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=w)
        model.classifier = _make_head(model.classifier.in_features, num_classes, dropout)
        return model

    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=w)
        model.classifier = _make_head(model.classifier[1].in_features, num_classes, dropout)
        return model

    if name == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=w, stochastic_depth_prob=0.2)
        model.classifier[2] = _make_head(model.classifier[2].in_features, num_classes, dropout)
        return model

    if name == "swin_t":
        # torchvision's swin_t already sets stochastic_depth_prob=0.2 internally
        w = models.Swin_T_Weights.DEFAULT if pretrained else None
        model = models.swin_t(weights=w)
        model.head = _make_head(model.head.in_features, num_classes, dropout)
        return model

    if name == "dinov2_vits14":
        try:
            import timm
        except ImportError as err:
            raise ImportError("Install timm (`pip install timm`) to use dinov2_vits14.") from err
        return timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
            drop_path_rate=0.2,
            dynamic_img_size=True,
        )

    raise ValueError(f"Unsupported model '{name}'. Choose from: {', '.join(SUPPORTED_MODELS)}")


def get_head_module(model, name):
    """Return the final classifier layer for any supported backbone."""
    heads = {
        "resnet18": lambda m: m.fc,
        "densenet121": lambda m: m.classifier,
        "efficientnet_b0": lambda m: m.classifier,
        "convnext_tiny": lambda m: m.classifier[2],
        "swin_t": lambda m: m.head,
        "dinov2_vits14": lambda m: m.head,
    }
    if name not in heads:
        raise ValueError(f"Unknown model name: {name}")
    return heads[name](model)


def set_backbone_trainable(model, name, trainable=True):
    """Freeze or unfreeze the backbone while keeping the head trainable.

    DINOv2 only unfreezes its last 3 transformer blocks to avoid overfitting on ~1,800 cells.
    """
    head_ids = {id(p) for p in get_head_module(model, name).parameters()}
    for p in model.parameters():
        p.requires_grad = id(p) in head_ids

    if not trainable:
        return

    if name == "dinov2_vits14":
        for p in list(model.blocks[-3:].parameters()) + list(model.norm.parameters()):
            p.requires_grad = True
        return

    for p in model.parameters():
        p.requires_grad = True


def split_param_groups(model, name, backbone_lr, head_lr):
    """Use a slower learning rate for the pretrained backbone and faster for the head."""
    head_ids = {id(p) for p in get_head_module(model, name).parameters()}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def compute_class_weights(labels, mode="inverse", num_classes=NUM_CLASSES):
    """Compute class weights strictly from the training labels."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split is missing a class: counts={counts.tolist()}")

    if mode == "inverse":
        weights = len(labels) / (num_classes * counts)
    elif mode == "sqrt":
        weights = 1.0 / np.sqrt(counts)
        weights = weights / weights.mean()
    else:
        raise ValueError(f"Unknown weight mode '{mode}'. Use 'inverse' or 'sqrt'.")

    return torch.tensor(weights, dtype=torch.float32)


class WeightedFocalLoss(nn.Module):
    """Multi-class Focal Loss to focus training on hard, rare defect classes."""

    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # Log-softmax is more numerically stable under fp16 mixed precision
        log_probs = F.log_softmax(logits, dim=1)
        pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).exp().clamp(min=1e-6, max=1.0)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_loss(loss_name, train_labels, device):
    """Create one of our 5 loss setups using training class counts only."""
    if loss_name == "ce":
        return nn.CrossEntropyLoss()

    if loss_name == "weighted_ce":
        w = compute_class_weights(train_labels, mode="inverse").to(device)
        return nn.CrossEntropyLoss(weight=w)

    if loss_name == "weighted_ce_smooth":
        w = compute_class_weights(train_labels, mode="inverse").to(device)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    if loss_name == "sqrt_ce_smooth":
        w = compute_class_weights(train_labels, mode="sqrt").to(device)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    if loss_name == "focal":
        w = compute_class_weights(train_labels, mode="sqrt").to(device)
        return WeightedFocalLoss(weight=w, gamma=2.0, label_smoothing=0.05).to(device)

    raise ValueError(f"Unknown loss '{loss_name}'.")
