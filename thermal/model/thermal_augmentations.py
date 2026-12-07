"""Deterministic preprocessing and mild geometric augmentation for Thermal PV images.

Supports two documented aspect-ratio-preserving input pipelines:
  - 'aspect_96x160': Resizes native 24x40 (W=24, H=40) thermal images by 4x using
    bicubic interpolation to (H=160, W=96) — exact 3:5 aspect ratio, zero distortion.
    (If an uploaded image is landscape 40x24, it is resized preserving aspect ratio
    and padded into the target canvas.)
  - 'pad_224x224': Scales the longer edge to 224 using bicubic interpolation and
    symmetrically pads the shorter edge to 224x224 to match ResNet/ImageNet input
    dimensions without geometric distortion.
"""

from __future__ import annotations

from PIL import Image, ImageOps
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


def get_target_hw(input_mode: str) -> tuple[int, int]:
    """Return (height, width) for a named thermal input mode."""
    if input_mode == "aspect_96x160":
        # Native InfraredSolarModules images are 24 (W) x 40 (H) -> 4x = 96 (W) x 160 (H)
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
) -> T.Compose:
    """Mild, label-preserving geometric augmentation for training data only."""
    target_h, target_w = get_target_hw(input_mode)
    ops: list = [
        ResizeAndPad(target_h=target_h, target_w=target_w, fill=0),
        T.RandomHorizontalFlip(p=0.5),
    ]
    if enable_vflip:
        ops.append(T.RandomVerticalFlip(p=0.5))
    if max_rotation_deg > 0:
        ops.append(
            T.RandomRotation(
                degrees=max_rotation_deg,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        )
    ops.extend([
        T.ToTensor(),
        T.Normalize(mean=list(mean), std=list(std)),
    ])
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
