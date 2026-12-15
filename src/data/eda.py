"""Exploratory Data Analysis (EDA) for Phase 2.

Inspects:
1. Class distribution (Kaggle 140k splits + DeepFakeFace real/manipulation types).
2. Corrupt or unreadable image files.
3. Image quality & technical properties: width, height, format, color mode,
   file size (KB), brightness, and Laplacian sharpness.
4. Exact duplicates (MD5) and near-duplicates (perceptual dhash) within splits
   and leakage across train / valid / test / unseen splits.
5. Saves summary CSVs to data/metadata/ and charts to reports/figures/.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import imagehash
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
KAGGLE_DIR = RAW_DIR / "kaggle_140k"
DFF_DIR = RAW_DIR / "deepfakeface"
META_DIR = PROJECT_ROOT / "data" / "metadata"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_kaggle_base(kaggle_dir: Path = KAGGLE_DIR) -> Path | None:
    """Locate the root folder containing train/, valid/, and test/."""
    candidates = [
        kaggle_dir / "real_vs_fake" / "real-vs-fake",
        kaggle_dir / "real-vs-fake",
        kaggle_dir,
    ]
    return next(
        (c for c in candidates if (c / "train").exists() and (c / "valid").exists()),
        None,
    )


def collect_file_inventory(
    kaggle_dir: Path = KAGGLE_DIR,
    dff_dir: Path = DFF_DIR,
) -> pd.DataFrame:
    """Build a dataframe of all image paths, dataset, split, label, and manipulation type."""
    rows: list[dict[str, str]] = []

    kaggle_base = find_kaggle_base(kaggle_dir)
    if kaggle_base is not None:
        for split in ("train", "valid", "test"):
            for label in ("real", "fake"):
                cls_dir = kaggle_base / split / label
                if not cls_dir.exists():
                    continue
                for p in cls_dir.rglob("*"):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        rows.append(
                            {
                                "dataset": "kaggle_140k",
                                "split": split,
                                "label": label,
                                "manipulation": "ffhq_real" if label == "real" else "stylegan",
                                "path": str(p),
                            }
                        )

    dff_mapping = {
        "wiki": ("real", "wiki_real"),
        "text2img": ("fake", "text2img"),
        "inpainting": ("fake", "inpainting"),
        "insight": ("fake", "insight"),
    }
    for subdir, (label, manip) in dff_mapping.items():
        folder = dff_dir / subdir
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rows.append(
                    {
                        "dataset": "deepfakeface",
                        "split": "unseen_test",
                        "label": label,
                        "manipulation": manip,
                        "path": str(p),
                    }
                )

    return pd.DataFrame(rows)


def md5_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute MD5 hex digest of a file."""
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def inspect_images(
    df: pd.DataFrame,
    sample_per_group: int | None = None,
    seed: int = 42,
    compute_hashes: bool = True,
) -> pd.DataFrame:
    """Inspect image integrity, resolution, format, sharpness, and hashes.

    If sample_per_group is set, samples up to that many images per
    (dataset, split, manipulation) group for fast quality/hash profiling.
    """
    if df.empty:
        return df.copy()

    if sample_per_group is not None:
        sampled_parts = []
        for _, grp in df.groupby(["dataset", "split", "manipulation"], sort=False):
            n = min(len(grp), sample_per_group)
            sampled_parts.append(grp.sample(n=n, random_state=seed))
        work_df = pd.concat(sampled_parts, ignore_index=True)
    else:
        work_df = df.copy().reset_index(drop=True)

    records: list[dict] = []
    for row in tqdm(work_df.itertuples(index=False), total=len(work_df), desc="Inspecting images"):
        p = Path(row.path)
        rec = {
            "dataset": row.dataset,
            "split": row.split,
            "label": row.label,
            "manipulation": row.manipulation,
            "path": row.path,
            "ext": p.suffix.lower(),
            "file_kb": round(p.stat().st_size / 1024.0, 2) if p.exists() else 0.0,
            "corrupt": False,
            "width": np.nan,
            "height": np.nan,
            "mode": None,
            "pil_format": None,
            "mean_brightness": np.nan,
            "sharpness_laplacian": np.nan,
            "md5": None,
            "dhash": None,
        }
        try:
            with Image.open(p) as img:
                img.verify()
            with Image.open(p) as img:
                rec["width"], rec["height"] = img.size
                rec["mode"] = img.mode
                rec["pil_format"] = img.format
                rgb = img.convert("RGB")
                if compute_hashes:
                    rec["dhash"] = str(imagehash.dhash(rgb))
                gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
                rec["mean_brightness"] = float(np.mean(gray))
                rec["sharpness_laplacian"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if compute_hashes:
                rec["md5"] = md5_file(p)
        except (UnidentifiedImageError, OSError, ValueError):
            rec["corrupt"] = True
        records.append(rec)

    return pd.DataFrame(records)


def analyze_duplicates_and_leakage(inspected_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Check exact (MD5) and perceptual (dhash) duplicates within and across splits."""
    valid = inspected_df[~inspected_df["corrupt"]].copy()
    results: dict[str, pd.DataFrame] = {}

    if "md5" in valid.columns and valid["md5"].notna().any():
        md5_counts = valid.groupby("md5").agg(
            count=("path", "count"),
            splits=("split", lambda s: ",".join(sorted(set(s)))),
            datasets=("dataset", lambda s: ",".join(sorted(set(s)))),
            labels=("label", lambda s: ",".join(sorted(set(s)))),
            sample_paths=("path", lambda s: " | ".join(list(s)[:3])),
        )
        results["md5_duplicates"] = md5_counts[md5_counts["count"] > 1].reset_index()
        results["md5_cross_split_leakage"] = results["md5_duplicates"][
            results["md5_duplicates"]["splits"].str.contains(",")
        ].copy()
    else:
        results["md5_duplicates"] = pd.DataFrame()
        results["md5_cross_split_leakage"] = pd.DataFrame()

    if "dhash" in valid.columns and valid["dhash"].notna().any():
        dhash_counts = valid.groupby("dhash").agg(
            count=("path", "count"),
            splits=("split", lambda s: ",".join(sorted(set(s)))),
            datasets=("dataset", lambda s: ",".join(sorted(set(s)))),
            labels=("label", lambda s: ",".join(sorted(set(s)))),
            sample_paths=("path", lambda s: " | ".join(list(s)[:3])),
        )
        results["dhash_duplicates"] = dhash_counts[dhash_counts["count"] > 1].reset_index()
        results["dhash_cross_split_leakage"] = results["dhash_duplicates"][
            results["dhash_duplicates"]["splits"].str.contains(",")
        ].copy()
    else:
        results["dhash_duplicates"] = pd.DataFrame()
        results["dhash_cross_split_leakage"] = pd.DataFrame()

    return results


def generate_eda_charts(
    inventory_df: pd.DataFrame,
    inspected_df: pd.DataFrame,
    fig_dir: Path = FIG_DIR,
) -> list[Path]:
    """Generate and save EDA charts in reports/figures/."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Class distribution across splits & manipulation types
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    k_df = inventory_df[inventory_df["dataset"] == "kaggle_140k"]
    if not k_df.empty:
        sns.countplot(data=k_df, x="split", hue="label", order=["train", "valid", "test"], ax=axes[0])
        axes[0].set_title("Kaggle 140k: Class Balance per Split")
        axes[0].set_ylabel("Image Count")
    else:
        axes[0].set_title("Kaggle 140k (not present)")

    d_df = inventory_df[inventory_df["dataset"] == "deepfakeface"]
    if not d_df.empty:
        sns.countplot(data=d_df, x="manipulation", hue="label", ax=axes[1])
        axes[1].set_title("OpenRL/DeepFakeFace: Unseen Test Counts")
        axes[1].set_ylabel("Image Count")
    else:
        axes[1].set_title("OpenRL/DeepFakeFace (not present)")

    plt.tight_layout()
    p1 = fig_dir / "eda_class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    valid = inspected_df[~inspected_df["corrupt"]].copy()
    if valid.empty:
        return saved

    # 2. Resolution & File Size differences (critical for bias detection!)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    valid["resolution"] = valid["width"].astype("Int64").astype(str) + "x" + valid["height"].astype("Int64").astype(str)
    top_res = valid["resolution"].value_counts().head(8).index
    res_sub = valid[valid["resolution"].isin(top_res)]
    sns.countplot(data=res_sub, y="resolution", hue="dataset", ax=axes[0])
    axes[0].set_title("Top Image Resolutions by Dataset")

    sns.boxplot(data=valid, x="manipulation", y="file_kb", hue="label", ax=axes[1])
    axes[1].set_title("File Size (KB) by Manipulation Type")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p2 = fig_dir / "eda_resolution_and_filesize.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Sharpness & Brightness distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sharp_clip = valid["sharpness_laplacian"].clip(upper=valid["sharpness_laplacian"].quantile(0.98))
    valid["sharpness_clipped"] = sharp_clip
    sns.boxplot(data=valid, x="manipulation", y="sharpness_clipped", hue="label", ax=axes[0])
    axes[0].set_title("Laplacian Sharpness (clipped at 98th pct)")
    axes[0].tick_params(axis="x", rotation=20)

    sns.boxplot(data=valid, x="manipulation", y="mean_brightness", hue="label", ax=axes[1])
    axes[1].set_title("Mean Brightness (0-255)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p3 = fig_dir / "eda_quality_metrics.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def run_eda(sample_per_group: int | None = 1000) -> dict[str, object]:
    """Run full EDA pipeline, save metadata CSVs and charts, and return summary."""
    META_DIR.mkdir(parents=True, exist_ok=True)
    inventory = collect_file_inventory()
    if inventory.empty:
        raise FileNotFoundError(
            "No dataset images found in data/raw/kaggle_140k or data/raw/deepfakeface."
        )

    inventory.to_csv(META_DIR / "raw_inventory.csv", index=False)
    inspected = inspect_images(inventory, sample_per_group=sample_per_group, compute_hashes=True)
    inspected.to_csv(META_DIR / "eda_inspected_sample.csv", index=False)

    dup_results = analyze_duplicates_and_leakage(inspected)
    for name, ddf in dup_results.items():
        ddf.to_csv(META_DIR / f"{name}.csv", index=False)

    charts = generate_eda_charts(inventory, inspected)
    corrupt_df = inspected[inspected["corrupt"]]
    corrupt_df.to_csv(META_DIR / "corrupt_files.csv", index=False)

    summary = {
        "total_images_found": int(len(inventory)),
        "inspected_count": int(len(inspected)),
        "corrupt_count": int(len(corrupt_df)),
        "md5_duplicate_groups": int(len(dup_results["md5_duplicates"])),
        "md5_cross_split_leakage": int(len(dup_results["md5_cross_split_leakage"])),
        "dhash_duplicate_groups": int(len(dup_results["dhash_duplicates"])),
        "dhash_cross_split_leakage": int(len(dup_results["dhash_cross_split_leakage"])),
        "charts": [str(c) for c in charts],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Exploratory Data Analysis.")
    parser.add_argument(
        "--sample-per-group",
        type=int,
        default=1000,
        help="Images to inspect per (dataset, split, manipulation). Use 0 for ALL images.",
    )
    args = parser.parse_args()
    sample = None if args.sample_per_group <= 0 else args.sample_per_group
    summary = run_eda(sample_per_group=sample)
    print("EDA Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

