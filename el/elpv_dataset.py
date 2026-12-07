"""Shared SolarShield EL image transforms, dataset, and DataLoaders."""

from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 224
NUM_CLASSES = 4


class RandomQuarterTurn:
    def __call__(self, image):
        rotations = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
        rotation = rotations[torch.randint(len(rotations), ()).item()]
        return image if rotation is None else image.transpose(rotation)


def get_el_transforms(img_size=DEFAULT_IMAGE_SIZE):
    resize = transforms.Resize((img_size, img_size), antialias=True)
    normalize = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    train = transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        RandomQuarterTurn(),
        *normalize,
    ])
    return train, transforms.Compose([resize, *normalize])


def load_rgb(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB")


def preprocess_el_image(image_input, img_size=DEFAULT_IMAGE_SIZE):
    """Return one EL cell image as a float32 [1, 3, H, W] tensor."""
    if isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    elif isinstance(image_input, (str, PathLike)):
        image = load_rgb(image_input)
    else:
        raise TypeError("Expected an image path or a PIL image.")
    _, eval_transform = get_el_transforms(img_size)
    return eval_transform(image).unsqueeze(0)


class ELPVDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = load_rgb(self.root_dir / row["image_path"])
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(int(row["label"]), dtype=torch.long)


def create_dataloaders(
    splits_dir, images_root_dir, batch_size=32, img_size=DEFAULT_IMAGE_SIZE,
    use_weighted_sampler=False, *, num_workers=0, seed=42,
):
    splits_dir = Path(splits_dir)
    train_transform, eval_transform = get_el_transforms(img_size)
    train = ELPVDataset(splits_dir / "train.csv", images_root_dir, train_transform)
    val = ELPVDataset(splits_dir / "val.csv", images_root_dir, eval_transform)
    test = ELPVDataset(splits_dir / "test.csv", images_root_dir, eval_transform)
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if use_weighted_sampler:
        labels = train.data["label"].to_numpy()
        counts = train_class_counts(labels)
        sampler = WeightedRandomSampler(
            1.0 / counts[labels], len(labels), replacement=True, generator=generator,
        )
    return (
        DataLoader(train, batch_size=batch_size, num_workers=num_workers, sampler=sampler,
                   shuffle=sampler is None, generator=generator),
        DataLoader(val, batch_size=batch_size, num_workers=num_workers),
        DataLoader(test, batch_size=batch_size, num_workers=num_workers),
    )


def train_class_counts(labels):
    if not np.isin(labels, range(NUM_CLASSES)).all():
        raise ValueError("ELPV labels must be integers from 0 through 3")
    counts = np.bincount(labels.astype(int), minlength=NUM_CLASSES)
    if (counts == 0).any():
        raise ValueError("Training split must include all four classes to apply class balancing")
    return counts


def create_training_setup(splits_dir, images_root_dir, *, balance="class_weights", **loader_options):
    """Return the three loaders and loss with one class-balancing method."""
    if balance not in {"class_weights", "weighted_sampler", "none"}:
        raise ValueError("balance must be class_weights, weighted_sampler, or none")

    loaders = create_dataloaders(
        splits_dir, images_root_dir, use_weighted_sampler=balance == "weighted_sampler", **loader_options,
    )
    weights = None
    if balance == "class_weights":
        labels = loaders[0].dataset.data["label"].to_numpy()
        counts = train_class_counts(labels)
        weights = torch.tensor(len(labels) / (NUM_CLASSES * counts), dtype=torch.float32)
    return (*loaders, torch.nn.CrossEntropyLoss(weight=weights))
