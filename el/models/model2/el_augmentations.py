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
DEFAULT_IMAGE_SIZE = 300
DEFAULT_INPUT_MODE = "el_3ch"

MODEL_IMAGE_SIZES = {
    "resnet18": 300,
    "densenet121": 300,
    "convnext_tiny": 300,
    "vgg19_bn": 300,
    "swin_t": 224,
}


def get_model_img_size(model_name):
    return MODEL_IMAGE_SIZES.get(model_name, DEFAULT_IMAGE_SIZE)


def build_el_3ch_image(pil_img):
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)

    if cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        high_pass = np.clip(
            128.0 + 2.2 * (gray.astype(np.float32) - blurred.astype(np.float32)),
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        gray_pil = Image.fromarray(gray, mode="L")
        clahe = np.asarray(ImageOps.autocontrast(gray_pil, cutoff=1), dtype=np.uint8)
        blurred = np.asarray(gray_pil.filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32)
        high_pass = np.clip(
            128.0 + 2.2 * (gray.astype(np.float32) - blurred),
            0.0,
            255.0,
        ).astype(np.uint8)

    stacked = np.stack([gray, clahe, high_pass], axis=-1)
    return Image.fromarray(stacked, mode="RGB")


def apply_el_input_mode(pil_img, input_mode=DEFAULT_INPUT_MODE):
    if input_mode == "el_3ch":
        return build_el_3ch_image(pil_img)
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


class MildBrightnessJitter:
    def __init__(self, delta=0.05, p=0.5):
        self.delta = float(delta)
        self.p = float(p)

    def __call__(self, image):
        if self.delta <= 0 or torch.rand(()).item() >= self.p:
            return image
        factor = 1.0 + torch.empty(()).uniform_(-self.delta, self.delta).item()
        return TF.adjust_brightness(image, factor)


class ReflectAffine:
    def __init__(self, degrees=6, translate=(0.03, 0.03), scale=(0.97, 1.03), p=0.5):
        self.p = p
        self.affine = transforms.RandomAffine(
            degrees=degrees,
            translate=translate,
            scale=scale,
            interpolation=InterpolationMode.BILINEAR,
        )

    def __call__(self, image):
        if torch.rand(()).item() >= self.p:
            return image
        w, h = image.size
        pad_x, pad_y = max(8, int(w * 0.20)), max(8, int(h * 0.20))
        padded = TF.pad(image, [pad_x, pad_y, pad_x, pad_y], padding_mode="reflect")
        return TF.center_crop(self.affine(padded), [h, w])


class MildExposureJitter:
    def __init__(self, brightness=0.08, contrast=0.08, gamma=(0.94, 1.06), p=0.5):
        self.brightness = brightness
        self.contrast = contrast
        self.gamma = gamma
        self.p = p

    def __call__(self, image):
        if torch.rand(()).item() >= self.p:
            return image
        b = 1.0 + torch.empty(()).uniform_(-self.brightness, self.brightness).item()
        c = 1.0 + torch.empty(()).uniform_(-self.contrast, self.contrast).item()
        g = torch.empty(()).uniform_(self.gamma[0], self.gamma[1]).item()
        image = TF.adjust_brightness(image, b)
        image = TF.adjust_contrast(image, c)
        return TF.adjust_gamma(image, g)


class GrayscaleNoise:
    def __init__(self, std_range=(0.004, 0.015), p=0.35):
        self.std_range = std_range
        self.p = p

    def __call__(self, tensor):
        if torch.rand(()).item() >= self.p:
            return tensor
        std = torch.empty(()).uniform_(self.std_range[0], self.std_range[1]).item()
        noise = torch.randn((1, tensor.shape[1], tensor.shape[2]), dtype=tensor.dtype) * std
        return (tensor + noise).clamp(0.0, 1.0)


def get_el_eval_transform(img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE):
    return transforms.Compose([
        SafeResize(img_size),
        ELInputChannelTransform(input_mode=input_mode),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_el_train_transform(preset="el_gentle", img_size=DEFAULT_IMAGE_SIZE, input_mode=DEFAULT_INPUT_MODE):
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
            MildBrightnessJitter(delta=0.05, p=0.5),
            resize,
            channels,
            transforms.ToTensor(),
            normalize,
        ])

    if preset == "solar_standard":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            ReflectAffine(degrees=6, translate=(0.03, 0.03), scale=(0.97, 1.03), p=0.5),
            MildExposureJitter(brightness=0.08, contrast=0.08, gamma=(0.94, 1.06), p=0.5),
            resize,
            channels,
            transforms.ToTensor(),
            GrayscaleNoise(std_range=(0.004, 0.015), p=0.3),
            normalize,
        ])

    raise ValueError(f"Unknown preset: {preset}")


def get_el_transforms(img_size=DEFAULT_IMAGE_SIZE, preset="el_gentle", input_mode=DEFAULT_INPUT_MODE):
    return (
        get_el_train_transform(preset=preset, img_size=img_size, input_mode=input_mode),
        get_el_eval_transform(img_size=img_size, input_mode=input_mode),
    )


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

    for mode in ("el_3ch", "grayscale"):
        for preset in ("basic", "el_gentle", "solar_standard"):
            train_tf, eval_tf = get_el_transforms(img_size=300, preset=preset, input_mode=mode)
            t_img, e_img = train_tf(sample), eval_tf(sample)
            assert t_img.shape == (3, 300, 300)
            assert e_img.shape == (3, 300, 300)
            print(f"{mode} / {preset}: train={tuple(t_img.shape)}, eval={tuple(e_img.shape)}")

    tta = get_tta_tensors(sample, img_size=300, input_mode="el_3ch")
    assert tta.shape == (4, 3, 300, 300)
    print(f"tta: {tuple(tta.shape)}")
