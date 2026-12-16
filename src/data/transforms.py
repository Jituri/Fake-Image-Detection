"""Image transforms and training-only augmentations for Phase 3 & 4."""

from __future__ import annotations

import io
import random
from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class RandomJPEGCompression:
    """Apply random JPEG re-compression to simulate social-media/messaging re-encoding."""

    def __init__(self, quality_range: tuple[int, int] = (60, 95), p: float = 0.4) -> None:
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        q = random.randint(self.quality_range[0], self.quality_range[1])
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomGaussianBlur:
    """Apply mild random Gaussian blur (training only)."""

    def __init__(self, radius_range: tuple[float, float] = (0.4, 1.4), p: float = 0.3) -> None:
        self.radius_range = radius_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        r = random.uniform(self.radius_range[0], self.radius_range[1])
        return img.filter(ImageFilter.GaussianBlur(radius=r))


class RandomGaussianNoise:
    """Add mild zero-mean Gaussian sensor noise to a normalized [0, 1] tensor."""

    def __init__(self, std_range: tuple[float, float] = (0.005, 0.03), p: float = 0.3) -> None:
        self.std_range = std_range
        self.p = p

    def __call__(self, tensor):
        import torch

        if random.random() >= self.p:
            return tensor
        std = random.uniform(self.std_range[0], self.std_range[1])
        noise = torch.randn_like(tensor) * std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def get_train_transforms(
    img_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build training transforms with flips, blur, JPEG compression, and noise."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomJPEGCompression(quality_range=(60, 95), p=0.4),
            RandomGaussianBlur(radius_range=(0.4, 1.4), p=0.3),
            transforms.ToTensor(),
            RandomGaussianNoise(std_range=(0.005, 0.03), p=0.3),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(
    img_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic resize + normalize transforms for validation and test (no augmentation)."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

