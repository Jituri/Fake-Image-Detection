"""Unit tests for Phase 5 Grad-CAM, ViT Attention Rollout, and evaluation helpers."""

from pathlib import Path

import numpy as np
import torch

from src.explainability.attention_rollout import ViTAttentionRollout
from src.explainability.gradcam import GradCAM, encode_png_bytes, overlay_heatmap_bgr
from src.models.architectures import build_model
from src.training.evaluate import build_eval_dataframe


def test_gradcam_on_cnn_xception_and_fusion() -> None:
    for key, size, has_freq in [("custom_cnn", 224, False), ("xception", 299, False), ("xception_freq", 299, True)]:
        model = build_model(key, pretrained=False).eval()
        cam = GradCAM(model)
        x = torch.randn(1, 3, size, size)
        freq = torch.randn(1, 50) if has_freq else None
        hm, prob = cam.generate(x, freq_tensor=freq)
        assert hm.shape == (size, size)
        assert 0.0 <= float(hm.min()) <= float(hm.max()) <= 1.0
        assert 0.0 <= prob <= 1.0

        bgr = np.full((256, 256, 3), 128, dtype=np.uint8)
        overlay = overlay_heatmap_bgr(bgr, hm)
        png = encode_png_bytes(overlay)
        assert overlay.shape == (256, 256, 3)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_vit_attention_rollout() -> None:
    for key, uses_freq in [("vit", False), ("clip_multigen", True)]:
        model = build_model(key, pretrained=False).eval()
        rollout = ViTAttentionRollout(model, discard_ratio=0.1)
        x = torch.randn(1, 3, 224, 224)
        freq = torch.randn(1, 50) if uses_freq else None
        att_map, prob = rollout.generate(x, freq_tensor=freq)
        assert att_map.shape == (224, 224)
        assert 0.0 <= float(att_map.min()) <= float(att_map.max()) <= 1.0
        assert 0.0 <= prob <= 1.0


def test_eval_dataframe_builder() -> None:
    manifest = Path("data/processed/subset_20k/manifest.csv")
    if not manifest.exists():
        return
    seen_df, unseen_df = build_eval_dataframe(
        manifest, seen_per_class=10, unseen_real=15, unseen_per_fake=5
    )
    assert len(seen_df) == 20
    assert len(unseen_df) == 30
    assert set(seen_df["split"]) == {"test"}
    assert set(unseen_df["split"]) == {"unseen_test"}

