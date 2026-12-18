"""Deterministic preprocessing, mild/regularized augmentations, and 4-way TTA for Thermal PV images.

Supports two documented aspect-ratio-preserving input pipelines:
  - 'aspect_96x160': Resizes native 24x40 (W=24, H=40) thermal images by 4x using
    bicubic interpolation to (H=160, W=96) — exact 3:5 aspect ratio, zero distortion.
  - 'pad_224x224': Scales the longer edge to 224 using bicubic interpolation and
    symmetrically pads the shorter edge to 224x224 to match ImageNet input dimensions
    without geometric distortion.
"""

from __future__ import annotations

import random

from PIL import Image, ImageOps
import torch
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


SUPPORTED_INPUT_MODES = ("aspect_96x160", "pad_224x224")


class ResizeAndPad:
    """Resize preserving aspect ratio with bicubic interpolation, then center-pad to (target_h, target_w)."""

    def __init__(self, target_h: int, target_w: int, fill: int = 0) -> None:
        self.target_h = int(target_h)
        self.target_w = int(target_w)
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = min(self.target_w / w, self.target_h / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
        if new_w == self.target_w and new_h == self.target_h:
            return resized
        pad_left = (self.target_w - new_w) // 2
        pad_right = self.target_w - new_w - pad_left
        pad_top = (self.target_h - new_h) // 2
        pad_bottom = self.target_h - new_h - pad_top
        return ImageOps.expand(
            resized,
            border=(pad_left, pad_top, pad_right, pad_bottom),
            fill=self.fill,
        )


class ThermalIntensityJitter:
    """Label-preserving thermal radiometric jitter (ambient offset, contrast gain, sensor noise)."""

    def __init__(
        self,
        brightness: float = 0.12,
        contrast: float = 0.12,
        noise_std: float = 0.02,
        p: float = 0.7,
    ) -> None:
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.noise_std = float(noise_std)
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor
        out = tensor
        if self.contrast > 0:
            c_factor = random.uniform(1.0 - self.contrast, 1.0 + self.contrast)
            mean = out.mean(dim=(-2, -1), keepdim=True)
            out = (out - mean) * c_factor + mean
        if self.brightness > 0:
            b_shift = random.uniform(-self.brightness, self.brightness)
            out = out + b_shift
        if self.noise_std > 0:
            out = out + torch.randn_like(out) * self.noise_std
        return out.clamp(0.0, 1.0)


def get_target_hw(input_mode: str) -> tuple[int, int]:
    """Return (height, width) for a named thermal input mode."""
    if input_mode == "aspect_96x160":
        return (160, 96)
    if input_mode == "pad_224x224":
        return (224, 224)
    raise ValueError(f"Unsupported input_mode='{input_mode}'. Choose from {SUPPORTED_INPUT_MODES}.")


def get_thermal_train_transform(
    input_mode: str = "aspect_96x160",
    mean: list[float] | tuple[float, ...] = (0.5,),
    std: list[float] | tuple[float, ...] = (0.25,),
    enable_vflip: bool = True,
    max_rotation_deg: float = 10.0,
    strong_aug: bool = False,
) -> T.Compose:
    """Label-preserving geometric (and optional thermal radiometric) augmentation for training only."""
    target_h, target_w = get_target_hw(input_mode)
    ops: list = [
        ResizeAndPad(target_h=target_h, target_w=target_w, fill=0),
        T.RandomHorizontalFlip(p=0.5),
    ]
    if enable_vflip:
        ops.append(T.RandomVerticalFlip(p=0.5))

    if strong_aug:
        ops.append(
            T.RandomAffine(
                degrees=max_rotation_deg,
                translate=(0.05, 0.05),
                scale=(0.92, 1.08),
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        )
    elif max_rotation_deg > 0:
        ops.append(
            T.RandomRotation(
                degrees=max_rotation_deg,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        )

    ops.append(T.ToTensor())
    if strong_aug:
        ops.append(ThermalIntensityJitter(brightness=0.12, contrast=0.12, noise_std=0.02, p=0.7))
    ops.append(T.Normalize(mean=list(mean), std=list(std)))
    return T.Compose(ops)


def get_thermal_eval_transform(
    input_mode: str = "aspect_96x160",
    mean: list[float] | tuple[float, ...] = (0.5,),
    std: list[float] | tuple[float, ...] = (0.25,),
) -> T.Compose:
    """Deterministic validation/test/production preprocessing (must match training)."""
    target_h, target_w = get_target_hw(input_mode)
    return T.Compose([
        ResizeAndPad(target_h=target_h, target_w=target_w, fill=0),
        T.ToTensor(),
        T.Normalize(mean=list(mean), std=list(std)),
    ])


def get_tta_batch(images: torch.Tensor) -> list[torch.Tensor]:
    """Return 4 label-preserving dihedral views (orig, hflip, vflip, hvflip) for (B, C, H, W)."""
    return [
        images,
        torch.flip(images, dims=[-1]),
        torch.flip(images, dims=[-2]),
        torch.flip(images, dims=[-2, -1]),
    ]
