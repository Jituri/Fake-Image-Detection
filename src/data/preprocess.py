"""Phase 3 preprocessing pipeline.

Builds a balanced, deduplicated, leakage-free subset:
  - Kaggle 140k: 20,000 train (10k/10k), 4,000 valid (2k/2k), 4,000 test (2k/2k)
  - DeepFakeFace (unseen_test): 3,000 wiki_real + 1,000 each of text2img, inpainting, insight

Applies IDENTICAL YuNet face detection, square crop, 256x256 resize, and JPEG quality=95
re-compression to every real and fake image so models cannot learn format/resolution bias.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imagehash
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.eda import META_DIR, collect_file_inventory
from src.data.face_crop import ensure_yunet_model, standardize_face_image
from src.features.frequency import compute_fft_magnitude, compute_radial_fft_profile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "subset_20k"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def _compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _process_candidate(args: tuple[str, int, int]) -> dict:
    """Read raw image, standardize face crop, compute MD5 & dhash, return encoded JPEG bytes."""
    path_str, output_size, jpeg_quality = args
    p = Path(path_str)
    try:
        bgr = cv2.imread(str(p))
        if bgr is None or bgr.size == 0:
            return {"source_path": path_str, "status": "corrupt"}

        cropped, box = standardize_face_image(
            bgr,
            output_size=output_size,
            margin=0.25,
            score_threshold=0.6,
            jpeg_quality=jpeg_quality,
        )
        if cropped is None or box is None:
            return {"source_path": path_str, "status": "no_face"}

        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        dhash = str(imagehash.dhash(Image.fromarray(rgb)))
        md5 = _compute_md5(p)
        ok, buf = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return {"source_path": path_str, "status": "corrupt"}

        return {
            "source_path": path_str,
            "status": "ok",
            "md5": md5,
            "dhash": dhash,
            "face_score": round(float(box[4]), 4),
            "jpg_bytes": buf.tobytes(),
        }
    except Exception:
        return {"source_path": path_str, "status": "corrupt"}


def _fill_group(
    candidates_df: pd.DataFrame,
    target_count: int,
    out_dir: Path,
    split: str,
    label: str,
    manipulation: str,
    seen_md5: set[str],
    seen_dhash: set[str],
    enforce_dhash_dedup: bool = True,
    output_size: int = 256,
    jpeg_quality: int = 95,
    max_workers: int = 4,
) -> tuple[list[dict], dict[str, int]]:
    """Process candidates in parallel batches until target_count clean unique faces are saved."""
    target_dir = out_dir / split / label
    target_dir.mkdir(parents=True, exist_ok=True)

    kept_rows: list[dict] = []
    stats = {"kept": 0, "corrupt": 0, "no_face": 0, "duplicate_or_leak": 0}
    paths = candidates_df["path"].tolist()
    dataset_name = str(candidates_df["dataset"].iloc[0]) if not candidates_df.empty else ""

    batch_size = max(16, min(400, target_count + 50))
    idx = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pbar = tqdm(total=target_count, desc=f"{split}/{label}/{manipulation}", unit="img")
        while len(kept_rows) < target_count and idx < len(paths):
            remaining = target_count - len(kept_rows)
            take = min(len(paths) - idx, max(remaining + int(remaining * 0.15) + 8, min(batch_size, len(paths) - idx)))
            batch_paths = paths[idx : idx + take]
            idx += take

            tasks = [(p, output_size, jpeg_quality) for p in batch_paths]
            for res in pool.map(_process_candidate, tasks):
                if len(kept_rows) >= target_count:
                    break
                st = res["status"]
                if st != "ok":
                    stats[st] += 1
                    continue

                md5 = res["md5"]
                dhash = res["dhash"]
                if md5 in seen_md5 or (enforce_dhash_dedup and dhash in seen_dhash):
                    stats["duplicate_or_leak"] += 1
                    continue

                seen_md5.add(md5)
                if enforce_dhash_dedup:
                    seen_dhash.add(dhash)

                seq_id = len(kept_rows)
                out_path = target_dir / f"{manipulation}_{seq_id:06d}.jpg"
                out_path.write_bytes(res["jpg_bytes"])

                kept_rows.append(
                    {
                        "split": split,
                        "dataset": dataset_name,
                        "label": label,
                        "manipulation": manipulation,
                        "source_path": res["source_path"],
                        "processed_path": str(out_path.relative_to(out_dir)).replace("\\", "/"),
                        "md5": md5,
                        "dhash": dhash,
                        "face_score": res["face_score"],
                    }
                )
                stats["kept"] += 1
                pbar.update(1)
        pbar.close()

    return kept_rows, stats


def generate_preprocessing_figure(manifest_df: pd.DataFrame, out_dir: Path, fig_path: Path) -> Path:
    """Create a comparison chart of standardized face crops + 2D FFT spectra + radial profiles."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    manips = ["ffhq_real", "stylegan", "wiki_real", "text2img", "inpainting", "insight"]
    available = [m for m in manips if m in set(manifest_df["manipulation"])]
    if not available:
        return fig_path

    n = len(available)
    fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 9.2))
    if n == 1:
        axes = np.expand_dims(axes, axis=1)

    radial_curves: dict[str, np.ndarray] = {}
    for col, manip in enumerate(available):
        sub = manifest_df[manifest_df["manipulation"] == manip]
        row0 = sub.iloc[0]
        raw_bgr = cv2.imread(row0["source_path"])
        proc_bgr = cv2.imread(str(out_dir / row0["processed_path"]))

        raw_rgb = cv2.cvtColor(cv2.resize(raw_bgr, (256, 256)), cv2.COLOR_BGR2RGB)
        proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
        fft_mag = compute_fft_magnitude(proc_bgr, size=256)

        axes[0, col].imshow(raw_rgb)
        axes[0, col].set_title(f"{manip}\n(raw)", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(proc_rgb)
        axes[1, col].set_title("YuNet crop 256x256 JPG", fontsize=9)
        axes[1, col].axis("off")

        axes[2, col].imshow(fft_mag, cmap="inferno")
        axes[2, col].set_title("2D FFT log-mag", fontsize=9)
        axes[2, col].axis("off")

        # Average radial FFT profile over up to 50 standardized images per manipulation
        sample_rows = sub.head(50)
        profs = []
        for p_rel in sample_rows["processed_path"]:
            img = cv2.imread(str(out_dir / p_rel))
            if img is not None:
                profs.append(compute_radial_fft_profile(img, num_bins=32))
        if profs:
            radial_curves[manip] = np.mean(profs, axis=0)

    plt.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Also save radial frequency comparison plot
    if radial_curves:
        fig2, ax2 = plt.subplots(figsize=(9, 4.8))
        for manip, curve in radial_curves.items():
            ls = "-" if "real" in manip else "--"
            ax2.plot(np.arange(len(curve)), curve, linestyle=ls, linewidth=2, label=manip)
        ax2.set_title("Mean Radial 2D FFT Profile (Standardized 256x256 Face Crops)")
        ax2.set_xlabel("Radial Frequency Bin (0 = Low Freq, 31 = High Freq)")
        ax2.set_ylabel("Normalized Log-Magnitude")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(fig_path.parent / "fft_radial_profiles.png", dpi=150)
        plt.close(fig2)

    return fig_path


def run_preprocessing(
    inventory_df: pd.DataFrame | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    train_per_class: int = 10000,
    val_per_class: int = 2000,
    test_per_class: int = 2000,
    unseen_real_count: int = 3000,
    unseen_per_fake_manip: int = 1000,
    output_size: int = 256,
    jpeg_quality: int = 95,
    seed: int = 42,
    max_workers: int = 4,
    fig_dir: Path = FIG_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Run the complete Phase 3 preprocessing pipeline."""
    ensure_yunet_model()
    out_dir.mkdir(parents=True, exist_ok=True)

    if inventory_df is None:
        inv_csv = META_DIR / "raw_inventory.csv"
        inventory_df = pd.read_csv(inv_csv) if inv_csv.exists() else collect_file_inventory()

    seen_md5: set[str] = set()
    seen_dhash: set[str] = set()
    all_rows: list[dict] = []
    group_stats: dict[str, dict[str, int]] = {}

    kaggle_specs = [
        ("train", "real", "ffhq_real", train_per_class),
        ("train", "fake", "stylegan", train_per_class),
        ("valid", "real", "ffhq_real", val_per_class),
        ("valid", "fake", "stylegan", val_per_class),
        ("test", "real", "ffhq_real", test_per_class),
        ("test", "fake", "stylegan", test_per_class),
    ]

    for split, label, manip, target_n in kaggle_specs:
        sub = inventory_df[
            (inventory_df["dataset"] == "kaggle_140k")
            & (inventory_df["split"] == split)
            & (inventory_df["label"] == label)
        ]
        if sub.empty or target_n <= 0:
            continue
        shuffled = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        rows, st = _fill_group(
            shuffled,
            target_count=target_n,
            out_dir=out_dir,
            split=split,
            label=label,
            manipulation=manip,
            seen_md5=seen_md5,
            seen_dhash=seen_dhash,
            enforce_dhash_dedup=True,
            output_size=output_size,
            jpeg_quality=jpeg_quality,
            max_workers=max_workers,
        )
        all_rows.extend(rows)
        group_stats[f"{split}/{label}/{manip}"] = st

    # Unseen test set (OpenRL/DeepFakeFace): pick disjoint image IDs across wiki_real and fake groups
    dff_df = inventory_df[inventory_df["dataset"] == "deepfakeface"].copy()
    if not dff_df.empty:
        dff_df["rel_name"] = dff_df["path"].apply(lambda p: Path(p).name)
        used_unseen_names: set[str] = set()

        dff_specs = [
            ("wiki_real", "real", unseen_real_count),
            ("text2img", "fake", unseen_per_fake_manip),
            ("inpainting", "fake", unseen_per_fake_manip),
            ("insight", "fake", unseen_per_fake_manip),
        ]
        for manip, label, target_n in dff_specs:
            if target_n <= 0:
                continue
            sub = dff_df[(dff_df["manipulation"] == manip) & (~dff_df["rel_name"].isin(used_unseen_names))]
            if sub.empty:
                sub = dff_df[dff_df["manipulation"] == manip]
            shuffled = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            rows, st = _fill_group(
                shuffled,
                target_count=target_n,
                out_dir=out_dir,
                split="unseen_test",
                label=label,
                manipulation=manip,
                seen_md5=seen_md5,
                seen_dhash=seen_dhash,
                enforce_dhash_dedup=True,
                output_size=output_size,
                jpeg_quality=jpeg_quality,
                max_workers=max_workers,
            )
            used_unseen_names.update(Path(r["source_path"]).name for r in rows)
            all_rows.extend(rows)
            group_stats[f"unseen_test/{label}/{manip}"] = st

    manifest_df = pd.DataFrame(all_rows)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)

    # Verify zero cross-split leakage across train / valid / test / unseen_test
    split_leakage_md5 = 0
    split_leakage_dhash = 0
    if not manifest_df.empty:
        md5_splits = manifest_df.groupby("md5")["split"].nunique()
        dhash_splits = manifest_df.groupby("dhash")["split"].nunique()
        split_leakage_md5 = int((md5_splits > 1).sum())
        split_leakage_dhash = int((dhash_splits > 1).sum())

    summary = {
        "output_dir": str(out_dir),
        "total_processed": int(len(manifest_df)),
        "output_size": output_size,
        "jpeg_quality": jpeg_quality,
        "cross_split_md5_leakage": split_leakage_md5,
        "cross_split_dhash_leakage": split_leakage_dhash,
        "group_stats": group_stats,
    }
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not manifest_df.empty:
        generate_preprocessing_figure(manifest_df, out_dir, fig_dir / "preprocessing_and_fft_examples.png")

    return manifest_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 standardized preprocessing.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-per-class", type=int, default=10000)
    parser.add_argument("--val-per-class", type=int, default=2000)
    parser.add_argument("--test-per-class", type=int, default=2000)
    parser.add_argument("--unseen-real", type=int, default=3000)
    parser.add_argument("--unseen-per-manip", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    _, summary = run_preprocessing(
        out_dir=args.out_dir,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        test_per_class=args.test_per_class,
        unseen_real_count=args.unseen_real,
        unseen_per_fake_manip=args.unseen_per_manip,
        max_workers=args.workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

