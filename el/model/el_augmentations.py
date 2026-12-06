"""Data augmentation and TTA transforms for the SolarShield EL model."""

from os import PathLike

from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 224


class RandomQuarterTurn:
    """Randomly rotate a square cell image by 0, 90, 180, or 270 degrees."""

    def __call__(self, image):
        choices = (
            None,
            Image.Transpose.ROTATE_90,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_270,
        )
        turn = choices[torch.randint(len(choices), ()).item()]
        return image if turn is None else image.transpose(turn)


class ReflectAffine:
    """Small rotation/shift/scale using reflection padding instead of black fill.

    Plain fill=0 creates black triangles in the corners, which look like dark
    dead-corner defects in EL images.
    """

    def __init__(self, degrees=7, translate=(0.03, 0.03), scale=(0.96, 1.04), p=0.5):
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
    """Light brightness, contrast, and gamma jitter to handle camera differences."""

    def __init__(self, brightness=0.10, contrast=0.10, gamma=(0.92, 1.08), p=0.5):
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
    """Add light Gaussian sensor noise equally across all 3 channels."""

    def __init__(self, std_range=(0.005, 0.02), p=0.4):
        self.std_range = std_range
        self.p = p

    def __call__(self, tensor):
        if torch.rand(()).item() >= self.p:
            return tensor
        std = torch.empty(()).uniform_(self.std_range[0], self.std_range[1]).item()
        # Same 1-channel noise across RGB so the image stays grayscale
        noise = torch.randn((1, tensor.shape[1], tensor.shape[2]), dtype=tensor.dtype) * std
        return (tensor + noise).clamp(0.0, 1.0)


def get_el_eval_transform(img_size=DEFAULT_IMAGE_SIZE):
    """Deterministic preprocessing for val, test, and FastAPI inference."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_el_train_transform(preset="solar_standard", img_size=DEFAULT_IMAGE_SIZE):
    """Training transforms for EL solar cells.

    Presets:
        basic          - flips and 90-degree turns only (baseline)
        solar_standard - recommended everyday training recipe
        solar_strong   - a bit heavier for bigger models like ConvNeXt or Swin
    """
    resize = transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR, antialias=True)
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if preset == "basic":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            resize,
            transforms.ToTensor(),
            normalize,
        ])

    if preset == "solar_standard":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            ReflectAffine(degrees=7, translate=(0.03, 0.03), scale=(0.96, 1.04), p=0.5),
            resize,
            MildExposureJitter(brightness=0.10, contrast=0.10, gamma=(0.92, 1.08), p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.2),
            transforms.ToTensor(),
            GrayscaleNoise(std_range=(0.005, 0.02), p=0.4),
            normalize,
        ])

    if preset == "solar_strong":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            RandomQuarterTurn(),
            ReflectAffine(degrees=10, translate=(0.04, 0.04), scale=(0.94, 1.06), p=0.65),
            resize,
            MildExposureJitter(brightness=0.14, contrast=0.14, gamma=(0.88, 1.12), p=0.6),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.25),
            transforms.ToTensor(),
            GrayscaleNoise(std_range=(0.005, 0.025), p=0.5),
            normalize,
        ])

    raise ValueError(f"Unknown preset: {preset}")


def get_el_transforms(img_size=DEFAULT_IMAGE_SIZE, preset="solar_standard"):
    return get_el_train_transform(preset=preset, img_size=img_size), get_el_eval_transform(img_size=img_size)


def get_tta_tensors(image_input, img_size=DEFAULT_IMAGE_SIZE):
    """Return 4 test-time views [4, 3, H, W]: original, hflip, vflip, rot90."""
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    elif isinstance(image_input, (str, PathLike)):
        with Image.open(image_input) as opened:
            img = opened.convert("RGB")
    else:
        raise TypeError("Expected a PIL image or file path.")

    eval_tf = get_el_eval_transform(img_size=img_size)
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

    for preset in ("basic", "solar_standard", "solar_strong"):
        train_tf, eval_tf = get_el_transforms(preset=preset)
        t_img, e_img = train_tf(sample), eval_tf(sample)
        assert t_img.shape == (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
        assert e_img.shape == (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
        print(f"{preset}: train={tuple(t_img.shape)}, eval={tuple(e_img.shape)}")

    tta = get_tta_tensors(sample)
    assert tta.shape == (4, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    print(f"tta: {tuple(tta.shape)}")
