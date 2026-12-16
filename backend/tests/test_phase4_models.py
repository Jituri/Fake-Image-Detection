"""Unit tests for Phase 4 model architectures, metrics, and smoke training."""

from pathlib import Path

import numpy as np
import torch

from src.models.architectures import MODEL_SPECS, build_model
from src.training.metrics import compute_binary_metrics, tune_threshold_on_validation
from src.training.train import train_one_model


def test_all_model_forward_and_cam_layers() -> None:
    for key, spec in MODEL_SPECS.items():
        model = build_model(key, pretrained=False)
        model.eval()
        x = torch.randn(2, 3, spec.img_size, spec.img_size)
        if spec.uses_freq:
            freq = torch.randn(2, 50)
            out = model(x, freq)
        else:
            out = model(x)
        assert out.shape == (2,)
        assert torch.isfinite(out).all()
        if hasattr(model, "get_cam_target_layer"):
            layer = model.get_cam_target_layer()
            assert layer is not None


def test_metrics_and_validation_threshold_tuning() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.45, 0.8, 0.9])
    thr = tune_threshold_on_validation(y_true, y_prob)
    assert 0.35 <= thr <= 0.45
    metrics = compute_binary_metrics(y_true, y_prob, threshold=thr)
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[3, 0], [0, 3]]


def test_smoke_train_custom_cnn_on_real_subset(tmp_path: Path) -> None:
    data_dir = Path("data/processed/subset_20k")
    if not (data_dir / "manifest.csv").exists():
        return
    res = train_one_model(
        model_key="custom_cnn",
        data_dir=data_dir,
        models_dir=tmp_path / "models",
        fig_dir=tmp_path / "figs",
        epochs=1,
        batch_size=8,
        num_workers=0,
        pretrained=False,
        use_amp=False,
        max_samples=24,
    )
    assert Path(res["checkpoint"]).exists()
    assert (tmp_path / "models" / "model_comparison_val.json").exists()
    assert (tmp_path / "figs" / "train_curves_custom_cnn.png").exists()

