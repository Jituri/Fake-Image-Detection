"""Model architectures for deepfake / AI-generated face detection.

Supports four uniform binary-classification models (logit output: >0 leans Fake):
  1. custom_cnn     - Lightweight 4-block CNN baseline (224x224)
  2. xception       - Pretrained timm legacy_xception (299x299)
  3. vit            - Pretrained timm vit_small_patch16_224 (224x224)
  4. xception_freq  - Xception visual backbone + 50-dim FFT/DCT frequency branch (299x299)
"""

from __future__ import annotations

from dataclasses import dataclass

import timm
import torch
import torch.nn as nn

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    img_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    uses_freq: bool
    default_lr: float


MODEL_SPECS: dict[str, ModelSpec] = {
    "custom_cnn": ModelSpec(
        key="custom_cnn",
        display_name="Custom CNN",
        img_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        uses_freq=False,
        default_lr=1e-3,
    ),
    "xception": ModelSpec(
        key="xception",
        display_name="XceptionNet",
        img_size=299,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        uses_freq=False,
        default_lr=2e-4,
    ),
    "vit": ModelSpec(
        key="vit",
        display_name="Vision Transformer (ViT-Small)",
        img_size=224,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        uses_freq=False,
        default_lr=1e-4,
    ),
    "xception_freq": ModelSpec(
        key="xception_freq",
        display_name="XceptionNet + FFT/DCT Frequency",
        img_size=299,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        uses_freq=True,
        default_lr=2e-4,
    ),
    "clip_multigen": ModelSpec(
        key="clip_multigen",
        display_name="CLIP ViT-B/16 + FFT/DCT (Multi-Gen)",
        img_size=224,
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        uses_freq=True,
        default_lr=3e-4,
    ),
}


class CustomCNN(nn.Module):
    """Lightweight 4-block convolutional baseline for face forgery detection."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )
        self.block4_conv = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
        self.block4_tail = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def get_cam_target_layer(self) -> nn.Module:
        return self.block4_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4_conv(x)
        x = self.block4_tail(x)
        return self.classifier(x).squeeze(-1)


class XceptionDetector(nn.Module):
    """XceptionNet binary classifier backed by timm legacy_xception."""

    def __init__(self, pretrained: bool = True, drop_rate: float = 0.3) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "legacy_xception",
            pretrained=pretrained,
            num_classes=1,
            drop_rate=drop_rate,
        )

    def get_cam_target_layer(self) -> nn.Module:
        return self.backbone.conv4.pointwise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)


class ViTDetector(nn.Module):
    """Vision Transformer binary classifier backed by timm vit_small_patch16_224."""

    def __init__(self, pretrained: bool = True, drop_rate: float = 0.2) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch16_224",
            pretrained=pretrained,
            num_classes=1,
            drop_rate=drop_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)


class XceptionFreqFusion(nn.Module):
    """Hybrid detector fusing XceptionNet spatial features with 50-dim FFT/DCT features."""

    def __init__(self, freq_dim: int = 50, pretrained: bool = True, drop_rate: float = 0.3) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.backbone = timm.create_model(
            "legacy_xception",
            pretrained=pretrained,
            num_classes=0,
        )
        vis_dim = self.backbone.num_features  # 2048 for legacy_xception

        self.freq_mlp = nn.Sequential(
            nn.Linear(freq_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=False),
            nn.Dropout(drop_rate),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(vis_dim + 128, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(drop_rate),
            nn.Linear(256, 1),
        )

    def get_cam_target_layer(self) -> nn.Module:
        return self.backbone.conv4.pointwise

    def forward(self, x: torch.Tensor, freq_feats: torch.Tensor | None = None) -> torch.Tensor:
        vis_emb = self.backbone(x)
        if freq_feats is None:
            freq_feats = torch.zeros((x.shape[0], self.freq_dim), device=x.device, dtype=x.dtype)
        freq_emb = self.freq_mlp(freq_feats)
        combined = torch.cat([vis_emb, freq_emb], dim=1)
        return self.fusion_head(combined).squeeze(-1)


class CLIPFreqDetector(nn.Module):
    """Multi-generator detector fusing CLIP ViT-B/16 embeddings with 50-dim FFT/DCT features.

    Keeps early CLIP transformer blocks frozen to preserve universal visual features
    that generalize across unseen diffusion and GAN generators.
    """

    def __init__(self, freq_dim: int = 50, pretrained: bool = True, drop_rate: float = 0.35) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.backbone = timm.create_model(
            "vit_base_patch16_clip_224",
            pretrained=pretrained,
            num_classes=0,
        )
        # Freeze early layers; allow only final 2 transformer blocks + final norm to adapt gently
        for param in self.backbone.parameters():
            param.requires_grad = False
        if hasattr(self.backbone, "blocks"):
            for blk in self.backbone.blocks[-2:]:
                for param in blk.parameters():
                    param.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

        vis_dim = self.backbone.num_features  # 768
        self.freq_mlp = nn.Sequential(
            nn.Linear(freq_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(drop_rate),
        )
        self.head = nn.Sequential(
            nn.Linear(vis_dim + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor, freq_feats: torch.Tensor | None = None) -> torch.Tensor:
        vis_emb = self.backbone(x)
        vis_emb = torch.nn.functional.normalize(vis_emb, dim=-1)
        if freq_feats is None:
            freq_feats = torch.zeros((x.shape[0], self.freq_dim), device=x.device, dtype=x.dtype)
        freq_emb = self.freq_mlp(freq_feats)
        return self.head(torch.cat([vis_emb, freq_emb], dim=1)).squeeze(-1)


def build_model(model_key: str, pretrained: bool = True) -> nn.Module:
    """Instantiate one of the supported Phase 4 architectures by key."""
    if model_key == "custom_cnn":
        return CustomCNN()
    if model_key == "xception":
        return XceptionDetector(pretrained=pretrained)
    if model_key == "vit":
        return ViTDetector(pretrained=pretrained)
    if model_key == "xception_freq":
        return XceptionFreqFusion(pretrained=pretrained)
    if model_key == "clip_multigen":
        return CLIPFreqDetector(pretrained=pretrained)
    raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(MODEL_CONFIG_KEYS())}")


def MODEL_CONFIG_KEYS() -> list[str]:
    return list(MODEL_SPECS.keys())

