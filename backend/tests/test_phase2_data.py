"""Tests for Phase 2 download verification and EDA utilities."""

from pathlib import Path
from PIL import Image

from src.data.eda import (
    analyze_duplicates_and_leakage,
    collect_file_inventory,
    generate_eda_charts,
    inspect_images,
)


def _make_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")


def test_eda_pipeline_on_synthetic_data(tmp_path: Path) -> None:
    k_dir = tmp_path / "kaggle_140k" / "real_vs_fake" / "real-vs-fake"
    d_dir = tmp_path / "deepfakeface"

    _make_img(k_dir / "train" / "real" / "r1.jpg", (200, 100, 50))
    _make_img(k_dir / "train" / "fake" / "f1.jpg", (30, 180, 220))
    # Duplicate across train and valid to test leakage detection
    _make_img(k_dir / "valid" / "real" / "r1_dup.jpg", (200, 100, 50))
    # Corrupt image
    corrupt_path = k_dir / "test" / "fake" / "bad.jpg"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"not-a-valid-image")

    _make_img(d_dir / "wiki" / "w1.jpg", (120, 120, 120))
    _make_img(d_dir / "text2img" / "t1.jpg", (10, 20, 30))

    inv = collect_file_inventory(kaggle_dir=tmp_path / "kaggle_140k", dff_dir=d_dir)
    assert len(inv) == 6

    inspected = inspect_images(inv, sample_per_group=None, compute_hashes=True)
    assert int(inspected["corrupt"].sum()) == 1

    dups = analyze_duplicates_and_leakage(inspected)
    assert len(dups["md5_cross_split_leakage"]) >= 1

    charts = generate_eda_charts(inv, inspected, fig_dir=tmp_path / "figs")
    assert len(charts) == 3
    for c in charts:
        assert c.exists() and c.stat().st_size > 0

