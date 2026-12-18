from os import PathLike

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

try:
    import cv2
except ImportError:
    cv2 = None

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 304
DEFAULT_INPUT_MODE = "el_norm_3ch"

MODEL_IMAGE_SIZES = {
    "dinov3_vit_tiny": 304,
    "dinov3_vit_small": 304,
    "dinov3_vit_small_plus": 304,
    "dinov3_convnext_tiny": 300,
    "swin_t": 224,
    "mobilenet_v3_small": 224,
}


def get_model_img_size(model_name):
    return MODEL_IMAGE_SIZES.get(model_name, DEFAULT_IMAGE_SIZE)


def build_el_norm_3ch_image(pil_img):
    gray_u8 = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    gray = gray_u8.astype(np.float32)

    q25, q50, q75 = np.percentile(gray, [25.0, 50.0, 75.0])
    scale = max(float(q75 - q25) / 1.349, 12.0)
    z = np.clip((gray - float(q50)) / scale, -3.5, 2.5)
    rel_norm = np.round(((z + 3.5) / 6.0) * 255.0).clip(0.0, 255.0).astype(np.uint8)

    if cv2 is not None:
        denoised = cv2.bilateralFilter(rel_norm, d=5, sigmaColor=18, sigmaSpace=18)
        local_enh = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(denoised)
    else:
        rel_pil = Image.fromarray(rel_norm, mode="L")
        denoised_pil = rel_pil.filter(ImageFilter.MedianFilter(size=3))
        local_enh = np.asarray(ImageOps.autocontrast(denoised_pil, cutoff=1), dtype=np.uint8)

    stacked = np.stack([gray_u8, rel_norm, local_enh], axis=-1)
    return Image.fromarray(stacked, mode="RGB")


def build_el_clean_3ch_image(pil_img):
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)

    if cv2 is not None:
        clahe_soft = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gray)
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
        clahe_clean = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    else:
        gray_pil = Image.fromarray(gray, mode="L")
        clahe_soft = np.asarray(ImageOps.autocontrast(gray_pil, cutoff=1), dtype=np.uint8)
        denoised_pil = gray_pil.filter(ImageFilter.MedianFilter(size=3))
        clahe_clean = np.asarray(ImageOps.autocontrast(denoised_pil, cutoff=2), dtype=np.uint8)

    stacked = np.stack([gray, clahe_soft, clahe_clean], axis=-1)
    return Image.fromarray(stacked, mode="RGB")


def apply_el_input_mode(pil_img, input_mode=DEFAULT_INPUT_MODE):
    if input_mode == "el_norm_3ch":
        return build_el_norm_3ch_image(pil_img)
    if input_mode == "el_clean_3ch":
        return build_el_clean_3ch_image(pil_img)
    if input_mode == "grayscale":
        return pil_img.convert("L").convert("RGB")
    raise ValueError(f"Unknown input_mode: {input_mode}")


class ELInputChannelTransform:
    def __init__(self, input_mode=DEFAULT_INPUT_MODE):
        self.input_mode = input_mode

    def __call__(self, image):
        return apply_el_input_mode(image, input_mode=self.input_mode)


class SafeResize:
    def __init__(self, img_size):
        self.img_size = int(img_size)

    def __call__(self, image):
        if image.size == (self.img_size, self.img_size):
            return image
        return TF.resize(
            image,
            [self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )


class RandomQuarterTurn:
    def __call__(self, image):
        choices = (
            None,
            Image.Transpose.ROTATE_90,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_270,
        )
        turn = choices[torch.randint(len(choices), ()).item()]
        return image if turn is None else image.transpose(turn)


class IntegerReflectShift:
    def __init__(self, max_shift=10, p=0.5):
        self.max_shift = int(max_shift)
        self.p = float(p)

    def __call__(self, image):
        if self.max_shift <= 0 or torch.rand(()).item() >= self.p:
            return image
        dx = int(torch.randint(-self.max_shift, self.max_shift + 1, ()).item())
        dy = int(torch.randint(-self.max_shift, self.max_shift + 1, ()).item())
        if dx == 0 and dy == 0:
            return image

        arr = np.asarray(image)
        h, w = arr.shape[:2]
        pad = self.max_shift
        if arr.ndim == 2:
            padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="reflect")
            shifted = padded[pad + dy : pad + dy + h, pad + dx : pad + dx + w]
        else:
            padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            shifted = padded[pad + dy : pad + dy + h, pad + dx : pad + dx + w, :]
        return Image.fromarray(shifted, mode=image.mode)


class ExposureJitter:
    def __init__(self, brightness=0.15, contrast=0.15, gamma=(0.85, 1.18), p=0.65):
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.gamma = gamma
        self.p = float(p)

    def __call__(self, image):
        if torch.rand(()).item() >= self.p:
            return image
        b = 1.0 + torch.empty(()).uniform_(-self.brightness, self.brightness).item()
        c = 1.0 + torch.empty(()).uniform_(-self.contrast, self.contrast).item()
        g = torch.empty(()).uniform_(self.gamma[0], self.gamma[1]).item()
        image = TF.adjust_brightness(image, b)
        image = TF.adjust_contrast(image, c)
        return TF.adjust_gamma(image, g)


def get_el_eval_transform(img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE):
    return transforms.Compose([
        SafeResize(img_size),
        ELInputChannelTransform(input_mode=input_mode),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_el_train_transform(preset="el_balanced", img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE):
    resize = SafeResize(img_size)
    channels = ELInputChannelTransform(input_mode=input_mode)
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if preset == "basic":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            resize,
            channels,
            transforms.ToTensor(),
            normalize,
        ])

    if preset == "el_gentle":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            IntegerReflectShift(max_shift=10, p=0.5),
            ExposureJitter(brightness=0.08, contrast=0.08, gamma=(0.92, 1.08), p=0.5),
            resize,
            channels,
            transforms.ToTensor(),
            normalize,
        ])

    if preset == "el_balanced":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            IntegerReflectShift(max_shift=10, p=0.5),
            ExposureJitter(brightness=0.15, contrast=0.15, gamma=(0.85, 1.18), p=0.65),
            resize,
            channels,
            transforms.ToTensor(),
            normalize,
        ])

    raise ValueError(f"Unknown preset: {preset}")


def get_el_transforms(img_size=DEFAULT_IMAGE_SIZE, preset="el_balanced", input_mode=DEFAULT_INPUT_MODE):
    return (
        get_el_train_transform(preset=preset, img_size=img_size, input_mode=input_mode),
        get_el_eval_transform(img_size=img_size, input_mode=input_mode),
    )


def get_router_transforms(img_size=224):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        RandomQuarterTurn(),
        ExposureJitter(brightness=0.20, contrast=0.20, gamma=(0.82, 1.22), p=0.6),
        SafeResize(img_size),
        ELInputChannelTransform(input_mode="el_norm_3ch"),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = get_el_eval_transform(img_size=img_size, input_mode="el_norm_3ch")
    return train_tf, eval_tf


def get_tta_tensors(image_input, img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE):
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    elif isinstance(image_input, (str, PathLike)):
        with Image.open(image_input) as opened:
            img = opened.convert("RGB")
    else:
        raise TypeError("Expected a PIL image or file path.")

    eval_tf = get_el_eval_transform(img_size=img_size, input_mode=input_mode)
    views = [
        img,
        img.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        img.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        img.transpose(Image.Transpose.ROTATE_90),
    ]
    return torch.stack([eval_tf(v) for v in views], dim=0)


if __name__ == "__main__":
    sample = Image.fromarray(
        torch.randint(20, 220, (300, 300), dtype=torch.uint8).numpy(), mode="L"
    ).convert("RGB")

    for mode in ("el_norm_3ch", "el_clean_3ch", "grayscale"):
        for preset in ("basic", "el_gentle", "el_balanced"):
            train_tf, eval_tf = get_el_transforms(img_size=304, preset=preset, input_mode=mode)
            assert train_tf(sample).shape == (3, 304, 304)
            assert eval_tf(sample).shape == (3, 304, 304)
            print(f"{mode} / {preset}: OK")

    assert get_tta_tensors(sample, img_size=304, input_mode="el_norm_3ch").shape == (4, 3, 304, 304)
    print("tta: OK")
