"""Phase 5 evaluation & explainability script.

Evaluates all trained checkpoints separately on:
  - Seen test split (Kaggle 140k: ffhq_real vs stylegan)
  - Unseen test split (OpenRL/DeepFakeFace: wiki_real vs text2img, inpainting, insight)
    both overall and per manipulation type, using validation-selected thresholds ONLY.

Also generates ROC curves, confusion matrices, generalization bar charts, and
Grad-CAM + ViT Attention Rollout + 2D FFT explainability showcase figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.transforms import get_eval_transforms
from src.explainability.attention_rollout import ViTAttentionRollout
from src.explainability.gradcam import GradCAM, overlay_heatmap_bgr
from src.features.frequency import compute_fft_magnitude, extract_frequency_feature_vector
from src.models.architectures import MODEL_SPECS, build_model
from src.training.dataset import LABEL_MAP
from src.training.metrics import compute_binary_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "subset_20k"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_FIG_DIR = PROJECT_ROOT / "reports" / "figures"

DISCLAIMER_TEXT = (
    "Note: Model probabilities and heatmaps are statistical indicators of possible "
    "manipulation, never definitive proof of authenticity or forgery."
)


class EvalManifestDataset(Dataset):
    """Dataset backed by an arbitrary filtered manifest DataFrame."""

    def __init__(self, df: pd.DataFrame, data_root: Path, transform, with_freq: bool) -> None:
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.transform = transform
        self.with_freq = with_freq

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        pil_img = Image.open(self.data_root / str(row["processed_path"])).convert("RGB")
        label = torch.tensor(LABEL_MAP[str(row["label"])], dtype=torch.float32)

        freq_tensor = torch.empty(0, dtype=torch.float32)
        if self.with_freq:
            gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
            freq_tensor = torch.from_numpy(extract_frequency_feature_vector(gray))

        img_tensor = self.transform(pil_img)
        if self.with_freq:
            return img_tensor, freq_tensor, label
        return img_tensor, label


def build_eval_dataframe(
    manifest_csv: Path,
    seen_per_class: int | None = None,
    unseen_real: int | None = None,
    unseen_per_fake: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load test (seen) and unseen_test DataFrames with optional balanced subsampling."""
    df = pd.read_csv(manifest_csv)
    seen_df = df[df["split"] == "test"].copy()
    unseen_df = df[df["split"] == "unseen_test"].copy()

    if seen_per_class is not None:
        parts = []
        for lbl in ("real", "fake"):
            sub = seen_df[seen_df["label"] == lbl]
            parts.append(sub.sample(n=min(len(sub), seen_per_class), random_state=seed))
        seen_df = pd.concat(parts, ignore_index=True)

    if unseen_real is not None or unseen_per_fake is not None:
        parts = []
        real_sub = unseen_df[unseen_df["manipulation"] == "wiki_real"]
        if unseen_real is not None and not real_sub.empty:
            real_sub = real_sub.sample(n=min(len(real_sub), unseen_real), random_state=seed)
        parts.append(real_sub)

        for manip in ("text2img", "inpainting", "insight"):
            f_sub = unseen_df[unseen_df["manipulation"] == manip]
            if unseen_per_fake is not None and not f_sub.empty:
                f_sub = f_sub.sample(n=min(len(f_sub), unseen_per_fake), random_state=seed)
            parts.append(f_sub)
        unseen_df = pd.concat(parts, ignore_index=True)

    return seen_df.reset_index(drop=True), unseen_df.reset_index(drop=True)


@torch.inference_mode()
def predict_dataframe(
    model: torch.nn.Module,
    df: pd.DataFrame,
    data_dir: Path,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    uses_freq: bool,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a manifest DataFrame and return (y_true, y_prob)."""
    tf = get_eval_transforms(img_size=img_size, mean=mean, std=std)
    ds = EvalManifestDataset(df, data_dir, transform=tf, with_freq=uses_freq)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for batch in tqdm(loader, desc="Scoring", leave=False):
        if uses_freq:
            imgs, freq, labels = batch
            logits = model(imgs.to(device), freq.to(device))
        else:
            imgs, labels = batch
            logits = model(imgs.to(device))
        ys.append(labels.numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def _plot_roc_curves(roc_store: dict, fig_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Seen test ROC across all models
    for key, entry in roc_store["seen"].items():
        fpr, tpr, auc = entry["fpr"], entry["tpr"], entry["roc_auc"]
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{entry['name']} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Seen Test (Kaggle StyleGAN vs FFHQ) ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    # Right: Unseen test ROC across all models
    for key, entry in roc_store["unseen_overall"].items():
        fpr, tpr, auc = entry["fpr"], entry["tpr"], entry["roc_auc"]
        axes[1].plot(fpr, tpr, linewidth=2, label=f"{entry['name']} (AUC={auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title("Unseen Test (OpenRL/DeepFakeFace) ROC Curves")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "eval_roc_seen_vs_unseen.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_confusion_matrices(report_models: dict, fig_dir: Path) -> Path:
    keys = list(report_models.keys())
    n = len(keys)
    fig, axes = plt.subplots(2, n, figsize=(3.8 * n, 6.8))
    if n == 1:
        axes = np.expand_dims(axes, axis=1)

    for col, k in enumerate(keys):
        info = report_models[k]
        for row_idx, (split_key, title_prefix) in enumerate(
            [("seen_test", "Seen"), ("unseen_overall", "Unseen")]
        ):
            cm = np.array(info[split_key]["confusion_matrix"])
            ax = axes[row_idx, col]
            ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{info['display_name']}\n({title_prefix})", fontsize=9.5)
            ax.set_xticks([0, 1], labels=["Real", "Fake"])
            ax.set_yticks([0, 1], labels=["Real", "Fake"])
            ax.set_xlabel("Predicted")
            if col == 0:
                ax.set_ylabel("Actual")
            thresh = cm.max() / 2.0 if cm.size else 0
            for i in range(2):
                for j in range(2):
                    color = "white" if cm[i, j] > thresh else "black"
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)

    fig.tight_layout()
    out = fig_dir / "eval_confusion_matrices.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_generalization_bar(report_models: dict, fig_dir: Path) -> Path:
    rows = []
    for k, info in report_models.items():
        name = info["display_name"]
        rows.append({"Model": name, "Split": "Seen: stylegan", "ROC-AUC": info["seen_test"]["roc_auc"] or 0.0})
        for manip in ("text2img", "inpainting", "insight"):
            if manip in info["unseen_by_manipulation"]:
                rows.append(
                    {
                        "Model": name,
                        "Split": f"Unseen: {manip}",
                        "ROC-AUC": info["unseen_by_manipulation"][manip]["roc_auc"] or 0.0,
                    }
                )
    df = pd.DataFrame(rows)
    piv = df.pivot(index="Model", columns="Split", values="ROC-AUC")
    cols = [c for c in ["Seen: stylegan", "Unseen: text2img", "Unseen: inpainting", "Unseen: insight"] if c in piv.columns]
    piv = piv[cols]
    ax = piv.plot(kind="bar", figsize=(11, 5.2), ylim=(0, 1.08), rot=12)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.6, label="Random Chance (0.5)")
    ax.set_title("Generalization Across Manipulation Types (ROC-AUC: Seen vs Unseen Generators)")
    ax.set_ylabel("ROC-AUC")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = fig_dir / "eval_generalization_bar.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def generate_explainability_showcase(
    data_dir: Path,
    models_dir: Path,
    fig_dir: Path,
    seen_df: pd.DataFrame,
    unseen_df: pd.DataFrame,
    device: torch.device,
) -> Path:
    """Create visual panel: Original | Xception Grad-CAM | ViT Attention Rollout | 2D FFT."""
    combined = pd.concat([seen_df, unseen_df], ignore_index=True)
    manips = ["ffhq_real", "stylegan", "wiki_real", "text2img", "inpainting", "insight"]
    samples = []
    for m in manips:
        sub = combined[combined["manipulation"] == m]
        if not sub.empty:
            samples.append(sub.iloc[0])

    xcep_ckpt = torch.load(models_dir / "xception_best.pt", map_location="cpu", weights_only=False)
    xcep_model = build_model("xception", pretrained=False).to(device)
    xcep_model.load_state_dict(xcep_ckpt["model_state_dict"])
    xcep_model.eval()
    gradcam = GradCAM(xcep_model)
    xcep_tf = get_eval_transforms(xcep_ckpt["img_size"], tuple(xcep_ckpt["mean"]), tuple(xcep_ckpt["std"]))

    vit_ckpt = torch.load(models_dir / "vit_best.pt", map_location="cpu", weights_only=False)
    vit_model = build_model("vit", pretrained=False).to(device)
    vit_model.load_state_dict(vit_ckpt["model_state_dict"])
    vit_model.eval()
    rollout = ViTAttentionRollout(vit_model)
    vit_tf = get_eval_transforms(vit_ckpt["img_size"], tuple(vit_ckpt["mean"]), tuple(vit_ckpt["std"]))

    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(12.5, 3.0 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, row in enumerate(samples):
        img_path = data_dir / str(row["processed_path"])
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        cam_map, p_xcep = gradcam.generate(xcep_tf(pil_img).unsqueeze(0).to(device))
        cam_overlay = cv2.cvtColor(overlay_heatmap_bgr(bgr, cam_map), cv2.COLOR_BGR2RGB)

        att_map, p_vit = rollout.generate(vit_tf(pil_img).unsqueeze(0).to(device))
        att_overlay = cv2.cvtColor(overlay_heatmap_bgr(bgr, att_map), cv2.COLOR_BGR2RGB)

        fft_mag = compute_fft_magnitude(bgr, size=256)

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f"{row['manipulation']}\n({row['label'].upper()})", fontsize=9)
        axes[row_i, 1].imshow(cam_overlay)
        axes[row_i, 1].set_title(f"Xception Grad-CAM\nP(fake)={p_xcep:.2f}", fontsize=9)
        axes[row_i, 2].imshow(att_overlay)
        axes[row_i, 2].set_title(f"ViT Rollout\nP(fake)={p_vit:.2f}", fontsize=9)
        axes[row_i, 3].imshow(fft_mag, cmap="inferno")
        axes[row_i, 3].set_title("2D FFT Spectrum", fontsize=9)

        for c in range(4):
            axes[row_i, c].axis("off")

    fig.suptitle(f"Explainability Showcase\n{DISCLAIMER_TEXT}", fontsize=10, y=0.995)
    fig.tight_layout()
    out = fig_dir / "explainability_showcase.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_evaluation(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
    seen_per_class: int | None = None,
    unseen_real: int | None = None,
    unseen_per_fake: int | None = None,
    batch_size: int = 32,
) -> dict:
    """Evaluate all trained checkpoints and generate report JSON + charts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    seen_df, unseen_df = build_eval_dataframe(
        data_dir / "manifest.csv",
        seen_per_class=seen_per_class,
        unseen_real=unseen_real,
        unseen_per_fake=unseen_per_fake,
    )

    report_models: dict[str, dict] = {}
    roc_store: dict[str, dict] = {"seen": {}, "unseen_overall": {}}

    for key in MODEL_SPECS:
        ckpt_path = models_dir / f"{key}_best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(key, pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        thr = float(ckpt["best_threshold"])
        img_size = int(ckpt["img_size"])
        mean = tuple(ckpt["mean"])
        std = tuple(ckpt["std"])
        uses_freq = bool(ckpt["uses_freq"])
        display_name = ckpt.get("display_name", MODEL_SPECS[key].display_name)

        print(f"\n[Eval] {display_name} ({key}) | frozen_val_threshold={thr} | device={device}")

        # 1. Seen Test
        y_seen, p_seen = predict_dataframe(
            model, seen_df, data_dir, img_size, mean, std, uses_freq, device, batch_size=batch_size
        )
        seen_metrics = compute_binary_metrics(y_seen, p_seen, threshold=thr)
        fpr_s, tpr_s, _ = roc_curve(y_seen, p_seen)
        roc_store["seen"][key] = {
            "name": display_name,
            "fpr": np.round(fpr_s, 4).tolist(),
            "tpr": np.round(tpr_s, 4).tolist(),
            "roc_auc": seen_metrics["roc_auc"],
        }
        print(f"  Seen Test (n={len(y_seen)}): F1={seen_metrics['f1']} | AUC={seen_metrics['roc_auc']}")

        # 2. Unseen Test (Overall + Per Manipulation Type vs wiki_real)
        y_unseen, p_unseen = predict_dataframe(
            model, unseen_df, data_dir, img_size, mean, std, uses_freq, device, batch_size=batch_size
        )
        unseen_metrics = compute_binary_metrics(y_unseen, p_unseen, threshold=thr)
        fpr_u, tpr_u, _ = roc_curve(y_unseen, p_unseen)
        roc_store["unseen_overall"][key] = {
            "name": display_name,
            "fpr": np.round(fpr_u, 4).tolist(),
            "tpr": np.round(tpr_u, 4).tolist(),
            "roc_auc": unseen_metrics["roc_auc"],
        }
        print(f"  Unseen Overall (n={len(y_unseen)}): F1={unseen_metrics['f1']} | AUC={unseen_metrics['roc_auc']}")

        per_manip: dict[str, dict] = {}
        real_mask = (unseen_df["manipulation"] == "wiki_real").to_numpy()
        for manip in ("text2img", "inpainting", "insight"):
            fake_mask = (unseen_df["manipulation"] == manip).to_numpy()
            if not fake_mask.any() or not real_mask.any():
                continue
            sub_mask = real_mask | fake_mask
            m_metrics = compute_binary_metrics(y_unseen[sub_mask], p_unseen[sub_mask], threshold=thr)
            m_metrics["fake_count"] = int(fake_mask.sum())
            m_metrics["real_count"] = int(real_mask.sum())
            m_metrics["fake_detection_rate"] = round(float((p_unseen[fake_mask] >= thr).mean()), 4)
            per_manip[manip] = m_metrics
            print(
                f"    vs {manip:10s}: AUC={m_metrics['roc_auc']} | F1={m_metrics['f1']} "
                f"| FakeRecall={m_metrics['fake_detection_rate']}"
            )

        report_models[key] = {
            "display_name": display_name,
            "val_threshold": thr,
            "val_metrics": ckpt.get("val_metrics", {}),
            "seen_test": seen_metrics,
            "unseen_overall": unseen_metrics,
            "unseen_by_manipulation": per_manip,
            "roc_curves": {
                "seen": {"fpr": roc_store["seen"][key]["fpr"][::max(1, len(fpr_s) // 60)], "tpr": roc_store["seen"][key]["tpr"][::max(1, len(tpr_s) // 60)]},
                "unseen": {"fpr": roc_store["unseen_overall"][key]["fpr"][::max(1, len(fpr_u) // 60)], "tpr": roc_store["unseen_overall"][key]["tpr"][::max(1, len(tpr_u) // 60)]},
            },
        }

    # Recommend model strictly from validation ROC-AUC / F1
    best_val_model = None
    if report_models:
        best_val_model = max(
            report_models.keys(),
            key=lambda k: (
                float(report_models[k]["val_metrics"].get("roc_auc") or 0.0),
                float(report_models[k]["val_metrics"].get("f1") or 0.0),
            ),
        )

    _plot_roc_curves(roc_store, fig_dir)
    _plot_confusion_matrices(report_models, fig_dir)
    _plot_generalization_bar(report_models, fig_dir)

    if "xception" in report_models and "vit" in report_models:
        generate_explainability_showcase(data_dir, models_dir, fig_dir, seen_df, unseen_df, device)

    report = {
        "disclaimer": DISCLAIMER_TEXT,
        "recommended_model_by_validation": best_val_model,
        "sample_counts": {
            "seen_test_n": int(len(seen_df)),
            "unseen_test_n": int(len(unseen_df)),
        },
        "models": report_models,
    }
    (models_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 evaluation & explainability.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--seen-per-class", type=int, default=None)
    parser.add_argument("--unseen-real", type=int, default=None)
    parser.add_argument("--unseen-per-fake", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    run_evaluation(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        fig_dir=args.fig_dir,
        seen_per_class=args.seen_per_class,
        unseen_real=args.unseen_real,
        unseen_per_fake=args.unseen_per_fake,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

