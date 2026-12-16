"""Helper to package preprocessed subset for Google Colab and import trained checkpoints."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBSET_DIR = PROJECT_ROOT / "data" / "processed" / "subset_20k"
DEFAULT_EXPORT_ZIP = PROJECT_ROOT / "data" / "subset_20k_for_colab.zip"


def export_subset_zip(subset_dir: Path = SUBSET_DIR, out_zip: Path = DEFAULT_EXPORT_ZIP) -> Path:
    """Zip data/processed/subset_20k (without raw data) for Google Drive upload."""
    if not (subset_dir / "manifest.csv").exists():
        raise FileNotFoundError(f"manifest.csv not found in {subset_dir}. Run Phase 3 first.")

    files = [p for p in subset_dir.rglob("*") if p.is_file()]
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in tqdm(files, desc="Zipping subset_20k for Colab", unit="file"):
            arcname = f.relative_to(subset_dir)
            zf.write(f, arcname=str(arcname))
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[Exported] {out_zip} ({size_mb:.1f} MB, {len(files)} files)")
    return out_zip


def import_colab_results(zip_path: Path, project_root: Path = PROJECT_ROOT) -> list[str]:
    """Extract trained_models_and_reports.zip downloaded from Google Drive into project."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip not found: {zip_path}")

    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Unsafe zip path: {member.filename}")
            target = (project_root / rel).resolve()
            if not str(target).startswith(str(project_root.resolve())):
                raise RuntimeError(f"Unsafe zip target: {target}")
            zf.extract(member, project_root)
            extracted.append(member.filename)

    print(f"[Imported] Extracted {len(extracted)} files into {project_root}")
    for p in sorted((project_root / "models").glob("*_best.pt")):
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  Checkpoint ready: {p.name} ({mb:.1f} MB)")
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Phase 3 subset or import Colab checkpoints.")
    parser.add_argument("--export-subset", action="store_true", help="Create data/subset_20k_for_colab.zip")
    parser.add_argument("--import-results", type=Path, default=None, help="Extract Colab results zip")
    args = parser.parse_args()

    if args.export_subset:
        export_subset_zip()
    if args.import_results is not None:
        import_colab_results(args.import_results)
    if not args.export_subset and args.import_results is None:
        parser.print_help()


if __name__ == "__main__":
    main()

