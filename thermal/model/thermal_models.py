"""Thermal PV classification model zoo for SolarShield.

Supported architectures:
  - resnet18          (pretrained ImageNet weights)
  - resnet34          (pretrained ImageNet weights)
  - densenet121       (pretrained ImageNet weights)
  - efficientnet_b0   (pretrained ImageNet weights)
  - mobilenet_v3_large (pretrained ImageNet weights)
  - compact_cnn       (lightweight custom CNN baseline trained from scratch)

When in_channels == 1, the first convolution layer of pretrained RGB models is
cleanly adapted by averaging the RGB kernel weights across the input channel axis
so pretrained low-level filters are preserved for single-channel thermal imagery.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models

from thermal_dataset import NUM_CLASSES

PRETRAINED_MODELS = (
    "resnet18",
    "resnet34",
    "densenet121",
    "efficientnet_b0",
    "mobilenet_v3_large",
)
ALL_MODELS = PRETRAINED_MODELS + ("compact_cnn",)


def _adapt_first_conv_to_single_channel(conv: nn.Conv2d) -> nn.Conv2d:
    """Convert a 3-channel Conv2d into a 1-channel Conv2d preserving pretrained weights."""
    new_conv = nn.Conv2d(
        in_channels=1,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class CompactThermalCNN(nn.Module):
    """Lightweight CNN baseline designed specifically for low-resolution thermal PV modules."""

    def __init__(self, in_channels: int = 1, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01, inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01, inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.01, inplace=True),
            nn.MaxPool2d(2),
            # Block 4 (HiResCAM target)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_thermal_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    in_channels: int = 1,
    pretrained: bool = True,
    dropout: float = 0.25,
) -> nn.Module:
    """Build any supported thermal classification architecture."""
    name = model_name.lower()

    if name == "compact_cnn":
        return CompactThermalCNN(in_channels=in_channels, num_classes=num_classes, dropout=dropout)

    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        if in_channels == 1:
            model.conv1 = _adapt_first_conv_to_single_channel(model.conv1)
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.fc.in_features, num_classes),
        )
        return model

    if name == "resnet34":
        weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet34(weights=weights)
        if in_channels == 1:
            model.conv1 = _adapt_first_conv_to_single_channel(model.conv1)
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.fc.in_features, num_classes),
        )
        return model

    if name == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = tv_models.densenet121(weights=weights)
        if in_channels == 1:
            model.features.conv0 = _adapt_first_conv_to_single_channel(model.features.conv0)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.classifier.in_features, num_classes),
        )
        return model

    if name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        if in_channels == 1:
            model.features[0][0] = _adapt_first_conv_to_single_channel(model.features[0][0])
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_f, num_classes),
        )
        return model

    if name == "mobilenet_v3_large":
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v3_large(weights=weights)
        if in_channels == 1:
            model.features[0][0] = _adapt_first_conv_to_single_channel(model.features[0][0])
        in_f = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_f, num_classes)
        return model

    raise ValueError(f"Unknown model_name='{model_name}'. Supported: {ALL_MODELS}")


def get_hirescam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final spatial convolutional feature layer for HiResCAM."""
    name = model_name.lower()
    if name in ("resnet18", "resnet34"):
        return model.layer4[-1]
    if name == "densenet121":
        return model.features.denseblock4
    if name in ("efficientnet_b0", "mobilenet_v3_large"):
        return model.features[-1]
    if name == "compact_cnn":
        return model.features[-1]
    raise ValueError(f"No HiResCAM target layer defined for '{model_name}'")


def _get_head_module(model: nn.Module, model_name: str) -> nn.Module:
    name = model_name.lower()
    if name in ("resnet18", "resnet34"):
        return model.fc
    return model.classifier


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    """Freeze or unfreeze backbone parameters while keeping the classifier head trainable."""
    head = _get_head_module(model, model_name)
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable
        else:
            p.requires_grad = True


def build_optimizer_param_groups(
    model: nn.Module,
    model_name: str,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict]:
    """Create AdamW param groups with differential LR and zero weight decay on bias/norm params."""
    head = _get_head_module(model, model_name)
    head_ids = {id(p) for p in head.parameters()}

    groups: dict[tuple[str, str], list[nn.Parameter]] = {
        ("backbone", "decay"): [],
        ("backbone", "no_decay"): [],
        ("head", "decay"): [],
        ("head", "no_decay"): [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        loc = "head" if id(p) in head_ids else "backbone"
        no_decay = (p.ndim <= 1) or name.endswith(".bias")
        groups[(loc, "no_decay" if no_decay else "decay")].append(p)

    param_groups = []
    for (loc, dec), params in groups.items():
        if not params:
            continue
        param_groups.append({
            "params": params,
            "lr": head_lr if loc == "head" else backbone_lr,
            "weight_decay": 0.0 if dec == "no_decay" else weight_decay,
        })
    return param_groups
