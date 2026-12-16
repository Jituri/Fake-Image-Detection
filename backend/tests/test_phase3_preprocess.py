"""Unit tests for Phase 3 face cropping, transforms, frequency features, and preprocessing."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.face_crop import crop_face_square, detect_largest_face, standardize_face_image
from src.data.preprocess import run_preprocessing
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.features.frequency import (
    compute_dct_band_features,
    compute_fft_magnitude,
    compute_radial_fft_profile,
    extract_frequency_feature_vector,
    render_fft_heatmap_png,
)


def test_face_crop_and_no_face_behavior() -> None:
    blank = np.zeros((256, 256, 3), dtype=np.uint8)
    assert detect_largest_face(blank) is None
    cropped, box = standardize_face_image(blank)
    assert cropped is None and box is None

    # Square crop with border reflection handles edge boxes cleanly
    img = np.full((200, 300, 3), 128, dtype=np.uint8)
    sq = crop_face_square(img, (0, 0, 80, 120), margin=0.25, output_size=256)
    assert sq.shape == (256, 256, 3)


def test_train_and_eval_transforms() -> None:
    pil_img = Image.fromarray(np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8))
    train_tf = get_train_transforms(img_size=224)
    eval_tf = get_eval_transforms(img_size=224)

    t1 = train_tf(pil_img)
    e1 = eval_tf(pil_img)
    e2 = eval_tf(pil_img)
    assert t1.shape == (3, 224, 224)
    assert e1.shape == (3, 224, 224)
    assert torch.allclose(e1, e2)


def test_frequency_features_shapes_and_png() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    mag = compute_fft_magnitude(img, size=256)
    rad = compute_radial_fft_profile(img, num_bins=32)
    dct = compute_dct_band_features(img, num_bands=16)
    vec = extract_frequency_feature_vector(img)
    png_bytes = render_fft_heatmap_png(img, size=128)

    assert mag.shape == (256, 256)
    assert 0.0 <= float(mag.min()) <= float(mag.max()) <= 1.0
    assert rad.shape == (32,)
    assert dct.shape == (16,)
    assert vec.shape == (50,)
    assert np.isfinite(vec).all()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_preprocessing_deduplicates_across_splits(tmp_path: Path) -> None:
    # Use a few real images from raw_inventory.csv if present; otherwise skip
    inv_path = Path("data/metadata/raw_inventory.csv")
    if not inv_path.exists():
        return
    inv = pd.read_csv(inv_path)
    # Build tiny synthetic inventory referencing real dataset files + an explicit cross-split duplicate
    train_r = inv[(inv["dataset"] == "kaggle_140k") & (inv["split"] == "train") & (inv["label"] == "real")].head(4)
    train_f = inv[(inv["dataset"] == "kaggle_140k") & (inv["split"] == "train") & (inv["label"] == "fake")].head(4)
    val_r = inv[(inv["dataset"] == "kaggle_140k") & (inv["split"] == "valid") & (inv["label"] == "real")].head(3)
    # Force first valid real row to be an exact duplicate of first train real row
    dup_row = train_r.iloc[[0]].copy()
    dup_row["split"] = "valid"
    mini_inv = pd.concat([train_r, train_f, dup_row, val_r], ignore_index=True)

    manifest, summary = run_preprocessing(
        inventory_df=mini_inv,
        out_dir=tmp_path / "proc",
        train_per_class=2,
        val_per_class=2,
        test_per_class=0,
        unseen_real_count=0,
        unseen_per_fake_manip=0,
        max_workers=2,
        fig_dir=tmp_path / "figs",
    )
    assert summary["cross_split_md5_leakage"] == 0
    assert summary["cross_split_dhash_leakage"] == 0
    assert len(manifest) == 6

