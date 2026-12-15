"""Dataset download, extraction, and layout verification utilities.

Keeps all caches and archives inside the project's data/ directory on D:
so the C: drive is not filled up.
"""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
KAGGLE_DIR = RAW_DIR / "kaggle_140k"
DFF_DIR = RAW_DIR / "deepfakeface"

KAGGLE_DATASET = "xhlulu/140k-real-and-fake-faces"
HF_DATASET = "OpenRL/DeepFakeFace"
DFF_ARCHIVES = {
    "wiki.zip": "wiki",
    "text2img.zip": "text2img",
    "inpainting.zip": "inpainting",
    "insight.zip": "insight",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def check_kaggle_auth() -> tuple[bool, str]:
    """Check whether Kaggle API credentials (OAuth or token/file) work locally."""
    kaggle_dir = Path.home() / ".kaggle"
    if (kaggle_dir / "kaggle.json").exists():
        return True, f"Found {kaggle_dir / 'kaggle.json'}"
    if (kaggle_dir / "access_token").exists():
        return True, f"Found {kaggle_dir / 'access_token'}"
    if os.getenv("KAGGLE_API_TOKEN"):
        return True, "Found KAGGLE_API_TOKEN environment variable"
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True, "Found KAGGLE_USERNAME and KAGGLE_KEY environment variables"

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        return True, "Authenticated via Kaggle OAuth / local credentials"
    except BaseException as exc:
        return False, f"No Kaggle credentials found ({type(exc).__name__})."


def _count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def verify_layout() -> dict[str, dict[str, int | bool]]:
    """Inspect expected folders for both datasets and return image counts."""
    # Kaggle dataset can unpack as real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}
    kaggle_candidates = [
        KAGGLE_DIR / "real_vs_fake" / "real-vs-fake",
        KAGGLE_DIR / "real-vs-fake",
        KAGGLE_DIR,
    ]
    kaggle_base = next(
        (c for c in kaggle_candidates if (c / "train").exists() and (c / "valid").exists()),
        None,
    )

    kaggle_stats: dict[str, int | bool] = {"ready": kaggle_base is not None}
    if kaggle_base is not None:
        for split in ("train", "valid", "test"):
            for cls in ("real", "fake"):
                kaggle_stats[f"{split}_{cls}"] = _count_images(kaggle_base / split / cls)
        kaggle_stats["base_path"] = str(kaggle_base)

    dff_stats: dict[str, int | bool] = {}
    all_dff_ready = True
    for _, folder_name in DFF_ARCHIVES.items():
        count = _count_images(DFF_DIR / folder_name)
        dff_stats[folder_name] = count
        if count == 0:
            all_dff_ready = False
    dff_stats["ready"] = all_dff_ready

    return {"kaggle_140k": kaggle_stats, "deepfakeface": dff_stats}


def safe_extract_zip(zip_path: Path, dest_dir: Path, remove_zip: bool = False) -> None:
    """Extract a zip archive safely into dest_dir with a progress bar."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in tqdm(members, desc=f"Extracting {zip_path.name}", unit="file"):
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_dir.resolve())):
                raise RuntimeError(f"Unsafe zip path detected: {member.filename}")
            zf.extract(member, dest_dir)
    if remove_zip:
        zip_path.unlink(missing_ok=True)


def download_kaggle(keep_zip: bool = False) -> None:
    """Download and unzip xhlulu/140k-real-and-fake-faces into data/raw/kaggle_140k."""
    ok, msg = check_kaggle_auth()
    if not ok:
        raise RuntimeError(
            "Kaggle authentication not configured.\n"
            "Run: .\\.venv\\Scripts\\kaggle.exe auth login\n"
            "Or place kaggle.json / access_token in ~/.kaggle/.\n"
            "Never paste API tokens into chat or commit them to git."
        )
    print(f"[Kaggle] Auth OK ({msg})")
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"[Kaggle] Downloading {KAGGLE_DATASET} to {KAGGLE_DIR} ...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(KAGGLE_DIR), unzip=False, quiet=False)

    zip_path = KAGGLE_DIR / "140k-real-and-fake-faces.zip"
    if not zip_path.exists():
        zips = list(KAGGLE_DIR.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"Expected downloaded zip in {KAGGLE_DIR}")
        zip_path = zips[0]

    safe_extract_zip(zip_path, KAGGLE_DIR, remove_zip=not keep_zip)
    print("[Kaggle] Extraction complete.")


def download_deepfakeface(keep_zip: bool = False) -> None:
    """Download and extract OpenRL/DeepFakeFace zips into data/raw/deepfakeface."""
    DFF_DIR.mkdir(parents=True, exist_ok=True)
    hf_cache = DFF_DIR / ".hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache)

    from huggingface_hub import hf_hub_download

    for archive_name, target_subdir in DFF_ARCHIVES.items():
        target_dir = DFF_DIR / target_subdir
        existing = _count_images(target_dir)
        if existing > 0:
            print(f"[HF] {target_subdir} already has {existing} images; skipping.")
            continue

        print(f"[HF] Downloading {archive_name} from {HF_DATASET} ...")
        downloaded = Path(
            hf_hub_download(
                repo_id=HF_DATASET,
                filename=archive_name,
                repo_type="dataset",
                local_dir=str(DFF_DIR),
            )
        )
        safe_extract_zip(downloaded, target_dir, remove_zip=not keep_zip)

    # Clean up HF cache directory inside data/raw if empty or unneeded
    if not keep_zip and hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)
    print("[HF] DeepFakeFace setup complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Phase 2 datasets.")
    parser.add_argument("--check", action="store_true", help="Only check auth and folder layout.")
    parser.add_argument("--kaggle", action="store_true", help="Download Kaggle 140k dataset.")
    parser.add_argument("--hf", action="store_true", help="Download Hugging Face DeepFakeFace.")
    parser.add_argument("--keep-zip", action="store_true", help="Keep zip files after extraction.")
    args = parser.parse_args()

    if args.check or (not args.kaggle and not args.hf):
        auth_ok, auth_msg = check_kaggle_auth()
        print("Kaggle auth:", "OK -" if auth_ok else "MISSING -", auth_msg)
        layout = verify_layout()
        print("Dataset layout status:")
        for name, stats in layout.items():
            print(f"  {name}: {stats}")
        return

    if args.kaggle:
        download_kaggle(keep_zip=args.keep_zip)
    if args.hf:
        download_deepfakeface(keep_zip=args.keep_zip)

    print("Updated layout status:")
    for name, stats in verify_layout().items():
        print(f"  {name}: {stats}")


if __name__ == "__main__":
    main()

