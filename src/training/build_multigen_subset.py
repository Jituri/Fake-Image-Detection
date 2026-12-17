"""Build a balanced Multi-Generator (GAN + Diffusion + Diverse Real) training subset.

Combines:
  - Existing subset_20k (ffhq_real + stylegan)
  - Streamed Hugging Face bitmind/celeb-a-hq (diverse real celebrity faces)
  - Streamed Hugging Face SDXL 1.0 faces (bitmind/celeb-a-hq___stable-diffusion-xl-base-1.0___256_training_faces
    and bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces)

All streamed images pass through the IDENTICAL YuNet face crop + 256x256 + JPEG quality=95
standardization used in Phase 3. OpenRL/DeepFakeFace remains 100% unseen.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.face_crop import ensure_yunet_model, standardize_face_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUBSET_DIR = PROJECT_ROOT / "data" / "processed" / "subset_20k"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "multigen_24k"


def _stream_hf_faces(
    repo_id: str,
    config_name: str | None,
    split_counts: tuple[int, int],
    out_dir: Path,
    label: str,
    manipulation: str,
    jpeg_quality: int = 95,
) -> list[dict]:
    """Stream images from Hugging Face, apply YuNet face crop, and save to train/valid."""
    from datasets import load_dataset

    n_train, n_val = split_counts
    total_needed = n_train + n_val
    kwargs = {"split": "train", "streaming": True}
    if config_name:
        ds = load_dataset(repo_id, config_name, **kwargs)
    else:
        ds = load_dataset(repo_id, **kwargs)

    rows: list[dict] = []
    pbar = tqdm(total=total_needed, desc=f"HF {manipulation} ({label})", unit="img")

    for idx, sample in enumerate(ds):
        if len(rows) >= total_needed:
            break
        pil_img = sample.get("image")
        if pil_img is None:
            continue
        rgb = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cropped, box = standardize_face_image(
            bgr, output_size=256, margin=0.25, score_threshold=0.6, jpeg_quality=jpeg_quality
        )
        if cropped is None or box is None:
            continue

        split_name = "train" if len(rows) < n_train else "valid"
        seq = len(rows) if split_name == "train" else len(rows) - n_train
        target_dir = out_dir / split_name / label
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{manipulation}_{seq:06d}.jpg"
        cv2.imwrite(str(out_path), cropped, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])

        rows.append(
            {
                "split": split_name,
                "dataset": repo_id,
                "label": label,
                "manipulation": manipulation,
                "source_path": f"hf://{repo_id}/{idx}",
                "processed_path": str(out_path.relative_to(out_dir)).replace("\\", "/"),
                "md5": "",
                "dhash": "",
                "face_score": round(float(box[4]), 4),
            }
        )
        pbar.update(1)

    pbar.close()
    return rows


def build_multigen_dataset(
    subset_dir: Path = DEFAULT_SUBSET_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    per_source_train: int = 6000,
    per_source_val: int = 1000,
) -> Path:
    """Create multigen_24k dataset combining StyleGAN + FFHQ + CelebA-HQ + SDXL 1.0."""
    ensure_yunet_model()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_manifest = pd.read_csv(subset_dir / "manifest.csv")
    rows: list[dict] = []

    # 1. Link/copy balanced slice from existing subset_20k (train & valid)
    for split_name, take_n in [("train", per_source_train), ("valid", per_source_val)]:
        for label in ("real", "fake"):
            sub = src_manifest[(src_manifest["split"] == split_name) & (src_manifest["label"] == label)].head(take_n)
            for _, r in sub.iterrows():
                src_p = subset_dir / str(r["processed_path"])
                dst_rel = Path(str(r["processed_path"]))
                dst_p = out_dir / dst_rel
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if not dst_p.exists():
                    shutil.copy2(src_p, dst_p)
                row_dict = r.to_dict()
                row_dict["processed_path"] = str(dst_rel).replace("\\", "/")
                rows.append(row_dict)

    # 2. Stream diverse real faces (CelebA-HQ) + SDXL 1.0 diffusion faces
    rows.extend(
        _stream_hf_faces(
            "bitmind/celeb-a-hq",
            None,
            (per_source_train, per_source_val),
            out_dir,
            label="real",
            manipulation="celeba_hq_real",
        )
    )
    half_tr = per_source_train // 2
    half_va = per_source_val // 2
    rows.extend(
        _stream_hf_faces(
            "bitmind/celeb-a-hq___stable-diffusion-xl-base-1.0___256_training_faces",
            "base_transforms",
            (half_tr, half_va),
            out_dir,
            label="fake",
            manipulation="sdxl_celeba",
        )
    )
    rows.extend(
        _stream_hf_faces(
            "bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces",
            "base_transforms",
            (per_source_train - half_tr, per_source_val - half_va),
            out_dir,
            label="fake",
            manipulation="sdxl_ffhq",
        )
    )

    # 3. Also copy subset_20k test & unseen_test into out_dir so evaluate.py runs seamlessly
    for split_name in ("test", "unseen_test"):
        sub = src_manifest[src_manifest["split"] == split_name]
        for _, r in sub.iterrows():
            src_p = subset_dir / str(r["processed_path"])
            dst_rel = Path(str(r["processed_path"]))
            dst_p = out_dir / dst_rel
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            if not dst_p.exists():
                shutil.copy2(src_p, dst_p)
            row_dict = r.to_dict()
            row_dict["processed_path"] = str(dst_rel).replace("\\", "/")
            rows.append(row_dict)

    manifest_path = out_dir / "manifest.csv"
    df = pd.DataFrame(rows)
    df.to_csv(manifest_path, index=False)
    print(f"[MultiGen] Saved {len(df)} total rows to {manifest_path}")
    print(df.groupby(["split", "label", "manipulation"]).size())
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-generator GAN+Diffusion subset.")
    parser.add_argument("--subset-dir", type=Path, default=DEFAULT_SUBSET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-source-train", type=int, default=6000)
    parser.add_argument("--per-source-val", type=int, default=1000)
    args = parser.parse_args()
    build_multigen_dataset(
        subset_dir=args.subset_dir,
        out_dir=args.out_dir,
        per_source_train=args.per_source_train,
        per_source_val=args.per_source_val,
    )


if __name__ == "__main__":
    main()

