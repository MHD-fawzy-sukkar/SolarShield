from os import PathLike
import threading

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torchvision import transforms
import torchvision.transforms.functional as TF

try:
    import cv2
except ImportError:
    cv2 = None

_THREAD_LOCAL = threading.local()


def _get_clahe():
    if cv2 is None:
        return None
    clahe = getattr(_THREAD_LOCAL, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        _THREAD_LOCAL.clahe = clahe
    return clahe

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 300
DEFAULT_INPUT_MODE = "el_debiased_3ch"
DEFAULT_CROP_BORDER = 8

MODEL_IMAGE_SIZES = {
    "dinov3_vit_small": 304,
    "dinov3_convnext_tiny": 300,
    "swin_t": 224,
    "densenet121": 300,
    "resnet18": 300,
    "vgg19_bn": 300,
}


def get_model_img_size(model_name):
    return MODEL_IMAGE_SIZES.get(model_name, DEFAULT_IMAGE_SIZE)


def trim_cell_border(gray_u8, crop_border=DEFAULT_CROP_BORDER):
    b = int(crop_border)
    if b <= 0:
        return gray_u8
    h, w = gray_u8.shape[:2]
    if h <= 2 * b + 32 or w <= 2 * b + 32:
        return gray_u8
    return gray_u8[b : h - b, b : w - b]


def extract_fda_low_amp(gray_u8, beta=0.05):
    arr = torch.from_numpy(np.ascontiguousarray(gray_u8, dtype=np.float32))
    h, w = arr.shape
    bh = max(1, int(round(h * float(beta))))
    bw = max(1, int(round(w * float(beta))))
    fft_ref = torch.fft.rfft2(arr)
    top_amp = torch.abs(fft_ref[: bh + 1, : bw + 1]).clone()
    bot_amp = torch.abs(fft_ref[h - bh :, : bw + 1]).clone()
    return top_amp, bot_amp, (h, w)


def apply_fda_from_amp(src_gray_u8, ref_low_amp, beta=0.05, alpha=0.5):
    ref_top, ref_bot, ref_shape = ref_low_amp
    src_arr = np.asarray(src_gray_u8, dtype=np.uint8)
    h, w = src_arr.shape
    if (h, w) != ref_shape:
        return src_arr

    bh = max(1, int(round(h * float(beta))))
    bw = max(1, int(round(w * float(beta))))
    a = float(alpha)

    fft_mix = torch.fft.rfft2(torch.from_numpy(np.ascontiguousarray(src_arr, dtype=np.float32)))
    top = fft_mix[: bh + 1, : bw + 1]
    bot = fft_mix[h - bh :, : bw + 1]
    top_amp = torch.abs(top)
    bot_amp = torch.abs(bot)

    top_scale = ((1.0 - a) * top_amp + a * ref_top) / top_amp.clamp(min=1e-8)
    bot_scale = ((1.0 - a) * bot_amp + a * ref_bot) / bot_amp.clamp(min=1e-8)
    fft_mix[: bh + 1, : bw + 1] = top * top_scale
    fft_mix[h - bh :, : bw + 1] = bot * bot_scale

    mixed = torch.fft.irfft2(fft_mix, s=(h, w))
    return mixed.round_().clamp_(0.0, 255.0).to(torch.uint8).numpy()


def apply_fda_gray(src_gray_u8, ref_gray_u8, beta=0.05, alpha=0.5):
    src = np.asarray(src_gray_u8, dtype=np.uint8)
    ref = np.asarray(ref_gray_u8, dtype=np.uint8)
    if ref.shape != src.shape:
        ref = np.asarray(
            Image.fromarray(ref, mode="L").resize((src.shape[1], src.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    ref_low_amp = extract_fda_low_amp(ref, beta=beta)
    return apply_fda_from_amp(src, ref_low_amp, beta=beta, alpha=alpha)


def build_el_debiased_3ch_image(pil_img, crop_border=DEFAULT_CROP_BORDER):
    gray_pil = pil_img if pil_img.mode == "L" else pil_img.convert("L")
    gray_u8 = np.asarray(gray_pil, dtype=np.uint8)
    gray_u8 = trim_cell_border(gray_u8, crop_border=crop_border)
    gray = gray_u8.astype(np.float32)

    q25, q50, q75 = np.percentile(gray[::2, ::2], [25.0, 50.0, 75.0])
    scale = max(float(q75 - q25) / 1.349, 12.0)
    z = np.clip((gray - float(q50)) / scale, -3.5, 2.5)
    rel_norm = np.round(((z + 3.5) / 6.0) * 255.0).clip(0.0, 255.0).astype(np.uint8)

    clahe = _get_clahe()
    if cv2 is not None and clahe is not None:
        denoised = cv2.bilateralFilter(rel_norm, d=5, sigmaColor=18, sigmaSpace=18)
        clahe_norm = clahe.apply(denoised)
    else:
        rel_pil = Image.fromarray(rel_norm, mode="L")
        denoised_pil = rel_pil.filter(ImageFilter.MedianFilter(size=3))
        clahe_norm = np.asarray(ImageOps.autocontrast(denoised_pil, cutoff=1), dtype=np.uint8)

    stacked = np.stack([gray_u8, rel_norm, clahe_norm], axis=-1)
    return Image.fromarray(stacked, mode="RGB")


def apply_el_input_mode(pil_img, input_mode=DEFAULT_INPUT_MODE, crop_border=DEFAULT_CROP_BORDER):
    if input_mode == "el_debiased_3ch":
        return build_el_debiased_3ch_image(pil_img, crop_border=crop_border)
    if input_mode == "grayscale":
        gray_u8 = trim_cell_border(np.asarray(pil_img.convert("L"), dtype=np.uint8), crop_border=crop_border)
        return Image.fromarray(gray_u8, mode="L").convert("RGB")
    raise ValueError(f"Unknown input_mode: {input_mode}")


class ELInputChannelTransform:
    def __init__(self, input_mode=DEFAULT_INPUT_MODE, crop_border=DEFAULT_CROP_BORDER):
        self.input_mode = input_mode
        self.crop_border = int(crop_border)

    def __call__(self, image):
        return apply_el_input_mode(image, input_mode=self.input_mode, crop_border=self.crop_border)


class SafeResize:
    def __init__(self, img_size):
        self.img_size = int(img_size)

    def __call__(self, image):
        if image.size == (self.img_size, self.img_size):
            return image
        return image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)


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


class MildExposureJitter:
    def __init__(self, brightness=0.15, contrast=0.15, gamma=(0.86, 1.16), p=0.60):
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.gamma = gamma
        self.p = float(p)
        self._ramp = np.linspace(0.0, 255.0, 256, dtype=np.float32)

    def __call__(self, image):
        if torch.rand(()).item() >= self.p:
            return image
        b = 1.0 + torch.empty(()).uniform_(-self.brightness, self.brightness).item()
        c = 1.0 + torch.empty(()).uniform_(-self.contrast, self.contrast).item()
        g = torch.empty(()).uniform_(self.gamma[0], self.gamma[1]).item()
        if image.mode == "L":
            arr = np.asarray(image, dtype=np.uint8)
            mean_val = float(arr.mean()) * b
            vals = np.clip(self._ramp * b, 0.0, 255.0)
            vals = np.clip((vals - mean_val) * c + mean_val, 0.0, 255.0)
            vals = np.clip(((vals / 255.0) ** g) * 255.0, 0.0, 255.0)
            lut = np.round(vals).astype(np.uint8)
            return Image.fromarray(lut[arr], mode="L")
        image = TF.adjust_brightness(image, b)
        image = TF.adjust_contrast(image, c)
        return TF.adjust_gamma(image, g)


def get_el_eval_transform(img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE, crop_border=DEFAULT_CROP_BORDER):
    return transforms.Compose([
        ELInputChannelTransform(input_mode=input_mode, crop_border=crop_border),
        SafeResize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_el_train_transform(
    preset="el_clean_aug",
    img_size=DEFAULT_IMAGE_SIZE,
    input_mode=DEFAULT_INPUT_MODE,
    crop_border=DEFAULT_CROP_BORDER,
):
    channels = ELInputChannelTransform(input_mode=input_mode, crop_border=crop_border)
    resize = SafeResize(img_size)
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if preset == "basic":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            channels,
            resize,
            transforms.ToTensor(),
            normalize,
        ])

    if preset == "el_clean_aug":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            IntegerReflectShift(max_shift=10, p=0.5),
            MildExposureJitter(brightness=0.15, contrast=0.15, gamma=(0.86, 1.16), p=0.60),
            channels,
            resize,
            transforms.ToTensor(),
            normalize,
        ])

    raise ValueError(f"Unknown preset: {preset}")


def get_el_transforms(
    img_size=DEFAULT_IMAGE_SIZE,
    preset="el_clean_aug",
    input_mode=DEFAULT_INPUT_MODE,
    crop_border=DEFAULT_CROP_BORDER,
):
    return (
        get_el_train_transform(preset=preset, img_size=img_size, input_mode=input_mode, crop_border=crop_border),
        get_el_eval_transform(img_size=img_size, input_mode=input_mode, crop_border=crop_border),
    )


def get_tta_tensors(image_input, img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE, crop_border=DEFAULT_CROP_BORDER):
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    elif isinstance(image_input, (str, PathLike)):
        with Image.open(image_input) as opened:
            img = opened.convert("RGB")
    else:
        raise TypeError("Expected a PIL image or file path.")

    eval_tf = get_el_eval_transform(img_size=img_size, input_mode=input_mode, crop_border=crop_border)
    views = [
        img,
        img.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        img.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        img.transpose(Image.Transpose.ROTATE_90),
    ]
    return torch.stack([eval_tf(v) for v in views], dim=0)
