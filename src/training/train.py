"""Unified training and validation-comparison script for Phase 4.

Run locally for quick CPU smoke tests (--max-samples 120 --epochs 1) or on
Google Colab GPU for full training on the 20k/4k/4k subset.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.transforms import get_eval_transforms, get_train_transforms
from src.models.architectures import MODEL_SPECS, build_model
from src.training.dataset import DeepfakeSubsetDataset
from src.training.metrics import compute_binary_metrics, tune_threshold_on_validation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subset_20k"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    uses_freq: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run deterministic evaluation and return (avg_loss, y_true, y_prob)."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []

    for batch in loader:
        if uses_freq:
            imgs, freq, labels = batch
            imgs = imgs.to(device, non_blocking=True)
            freq = freq.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs, freq)
        else:
            imgs, labels = batch
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs)

        loss = criterion(logits, labels)
        probs = torch.sigmoid(logits)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_y.append(labels.cpu().numpy())
        all_p.append(probs.cpu().numpy())

    return total_loss / max(1, total_n), np.concatenate(all_y), np.concatenate(all_p)


def _plot_training_curves(history: list[dict], model_key: str, display_name: str, fig_dir: Path) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{display_name}: Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["epoch"], df["val_roc_auc"], marker="o", label="Val ROC-AUC")
    axes[1].plot(df["epoch"], df["val_f1"], marker="s", label="Val F1 (@0.5)")
    axes[1].set_title(f"{display_name}: Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = fig_dir / f"train_curves_{model_key}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def update_validation_comparison(models_dir: Path = DEFAULT_MODELS_DIR, fig_dir: Path = DEFAULT_FIG_DIR) -> dict:
    """Aggregate saved *_best.pt checkpoints into validation comparison JSON and chart."""
    summary: dict[str, dict] = {}
    for key in MODEL_SPECS:
        ckpt_path = models_dir / f"{key}_best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        summary[key] = {
            "display_name": ckpt.get("display_name", key),
            "best_threshold": ckpt.get("best_threshold", 0.5),
            "val_metrics": ckpt.get("val_metrics", {}),
        }

    best_key = None
    if summary:
        best_key = max(
            summary.keys(),
            key=lambda k: float(summary[k]["val_metrics"].get("roc_auc") or 0.0),
        )
    out = {"best_model_by_val_roc_auc": best_key, "models": summary}
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "model_comparison_val.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    if summary:
        fig_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for k, info in summary.items():
            m = info["val_metrics"]
            rows.append(
                {
                    "model": info["display_name"],
                    "Accuracy": m.get("accuracy", 0.0),
                    "Precision": m.get("precision", 0.0),
                    "Recall": m.get("recall", 0.0),
                    "F1": m.get("f1", 0.0),
                    "ROC-AUC": m.get("roc_auc") or 0.0,
                }
            )
        comp_df = pd.DataFrame(rows).set_index("model")
        ax = comp_df.plot(kind="bar", figsize=(10, 5), ylim=(0, 1.08), rot=15)
        ax.set_title("Validation Model Comparison (Selected via Validation Split Only)")
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "model_comparison_val.png", dpi=150)
        plt.close()

    return out


def train_one_model(
    model_key: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float | None = None,
    num_workers: int = 2,
    pretrained: bool = True,
    use_amp: bool = True,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict:
    """Train one model, tune threshold on validation split, and save best checkpoint."""
    set_seed(seed)
    spec = MODEL_SPECS[model_key]
    manifest_csv = Path(data_dir) / "manifest.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")

    train_tf = get_train_transforms(img_size=spec.img_size, mean=spec.mean, std=spec.std)
    eval_tf = get_eval_transforms(img_size=spec.img_size, mean=spec.mean, std=spec.std)

    val_max = None if max_samples is None else max(20, max_samples // 3)
    train_ds = DeepfakeSubsetDataset(
        manifest_csv, data_dir, split="train", transform=train_tf, with_freq=spec.uses_freq, max_samples=max_samples, seed=seed
    )
    val_ds = DeepfakeSubsetDataset(
        manifest_csv, data_dir, split="valid", transform=eval_tf, with_freq=spec.uses_freq, max_samples=val_max, seed=seed
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )

    model = build_model(model_key, pretrained=pretrained).to(device)
    chosen_lr = lr if lr is not None else spec.default_lr
    if model_key == "clip_multigen":
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": chosen_lr * 0.05},
                {"params": head_params, "lr": chosen_lr},
            ],
            weight_decay=1e-3,
        )
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=chosen_lr,
            weight_decay=1e-4,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{model_key}_best.pt"

    best_auc = -1.0
    best_state = None
    best_val_probs = None
    best_val_y = None
    history: list[dict] = []

    print(
        f"\n[Train] {spec.display_name} ({model_key}) | device={device} | amp={amp_enabled} "
        f"| train={len(train_ds)} | val={len(val_ds)} | epochs={epochs} | lr={chosen_lr}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in tqdm(train_loader, desc=f"{model_key} ep {epoch}/{epochs}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                if spec.uses_freq:
                    imgs, freq, labels = batch
                    imgs = imgs.to(device, non_blocking=True)
                    freq = freq.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    logits = model(imgs, freq)
                else:
                    imgs, labels = batch
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, seen)

        val_loss, val_y, val_p = evaluate_loader(model, val_loader, criterion, device, spec.uses_freq)
        val_m = compute_binary_metrics(val_y, val_p, threshold=0.5)
        val_auc = float(val_m["roc_auc"]) if val_m["roc_auc"] is not None else float(val_m["accuracy"])

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": val_m["accuracy"],
            "val_f1": val_m["f1"],
            "val_roc_auc": val_m["roc_auc"],
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"  Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_acc={val_m['accuracy']:.4f} | val_f1={val_m['f1']:.4f} | val_auc={val_auc:.4f} "
            f"| {row['elapsed_sec']}s"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = val_p.copy()
            best_val_y = val_y.copy()

    # Tune decision threshold ONLY on best checkpoint's validation probabilities
    best_thr = tune_threshold_on_validation(best_val_y, best_val_probs)
    tuned_val_metrics = compute_binary_metrics(best_val_y, best_val_probs, threshold=best_thr)

    torch.save(
        {
            "model_key": model_key,
            "display_name": spec.display_name,
            "img_size": spec.img_size,
            "mean": spec.mean,
            "std": spec.std,
            "uses_freq": spec.uses_freq,
            "best_threshold": best_thr,
            "val_metrics": tuned_val_metrics,
            "history": history,
            "model_state_dict": best_state,
        },
        ckpt_path,
    )
    pd.DataFrame(history).to_csv(models_dir / f"{model_key}_history.csv", index=False)
    _plot_training_curves(history, model_key, spec.display_name, fig_dir)
    update_validation_comparison(models_dir=models_dir, fig_dir=fig_dir)

    print(
        f"[Saved] {ckpt_path} | best_val_threshold={best_thr:.2f} "
        f"| tuned_val_f1={tuned_val_metrics['f1']} | val_auc={tuned_val_metrics['roc_auc']}"
    )
    return {
        "model_key": model_key,
        "checkpoint": str(ckpt_path),
        "best_threshold": best_thr,
        "val_metrics": tuned_val_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 4 deepfake detection models.")
    parser.add_argument(
        "--model",
        type=str,
        default="custom_cnn",
        choices=[*MODEL_SPECS.keys(), "all"],
        help="Model architecture to train (or 'all').",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    keys = list(MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    for k in keys:
        train_one_model(
            model_key=k,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            fig_dir=args.fig_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
            pretrained=not args.no_pretrained,
            use_amp=not args.no_amp,
            max_samples=args.max_samples,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

