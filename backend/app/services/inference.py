"""ML inference, Grad-CAM / ViT Attention Rollout, FFT visualization, and video frame sampling."""

from __future__ import annotations

import base64
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from backend.app.config import settings
from src.data.face_crop import ensure_yunet_model, standardize_face_image
from src.data.transforms import get_eval_transforms
from src.explainability.attention_rollout import ViTAttentionRollout
from src.explainability.gradcam import GradCAM, encode_png_bytes, overlay_heatmap_bgr
from src.features.frequency import extract_frequency_feature_vector, render_fft_heatmap_png
from src.models.architectures import MODEL_SPECS, build_model

DISCLAIMER_TEXT = (
    "Results are statistical indicators of possible manipulation based on visual and "
    "frequency patterns — never definitive proof of authenticity or forgery."
)


@dataclass
class LoadedModelBundle:
    key: str
    display_name: str
    model: torch.nn.Module
    img_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    uses_freq: bool
    threshold: float
    transform: Any


_MODEL_CACHE: dict[str, LoadedModelBundle] = {}
_CACHE_LOCK = threading.Lock()


def list_available_models(model_dir: Path | None = None) -> list[str]:
    """Return model keys whose *_best.pt checkpoints exist in models/."""
    mdir = model_dir or settings.model_dir
    return [k for k in MODEL_SPECS if (mdir / f"{k}_best.pt").exists()]


def get_model_bundle(model_key: str, model_dir: Path | None = None) -> LoadedModelBundle:
    """Load and cache a trained checkpoint on CPU (or GPU if available)."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unsupported model '{model_key}'. Available: {list(MODEL_SPECS.keys())}")

    mdir = model_dir or settings.model_dir
    cache_key = f"{mdir.resolve()}::{model_key}"
    with _CACHE_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        ckpt_path = mdir / f"{model_key}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(model_key, pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        img_size = int(ckpt["img_size"])
        mean = tuple(float(v) for v in ckpt["mean"])
        std = tuple(float(v) for v in ckpt["std"])
        bundle = LoadedModelBundle(
            key=model_key,
            display_name=str(ckpt.get("display_name", MODEL_SPECS[model_key].display_name)),
            model=model,
            img_size=img_size,
            mean=mean,
            std=std,
            uses_freq=bool(ckpt.get("uses_freq", MODEL_SPECS[model_key].uses_freq)),
            threshold=float(ckpt.get("best_threshold", 0.5)),
            transform=get_eval_transforms(img_size=img_size, mean=mean, std=std),
        )
        _MODEL_CACHE[cache_key] = bundle
        return bundle


def classify_probability(score: float, threshold: float, uncertainty_margin: float) -> str:
    """Map manipulation probability to Likely Authentic / Potentially Manipulated / Uncertain."""
    if abs(score - threshold) <= uncertainty_margin:
        return "Uncertain"
    return "Potentially Manipulated" if score >= threshold else "Likely Authentic"


def _to_png_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def predict_bgr_frame(
    bgr_img: np.ndarray,
    model_key: str,
    model_dir: Path | None = None,
    uncertainty_margin: float | None = None,
    include_visuals: bool = True,
) -> dict[str, Any]:
    """Run face detection, classification, and optional Grad-CAM/Rollout + FFT on one BGR image."""
    ensure_yunet_model()
    margin = settings.uncertainty_margin if uncertainty_margin is None else uncertainty_margin
    bundle = get_model_bundle(model_key, model_dir=model_dir)

    face_bgr, box = standardize_face_image(bgr_img, output_size=256, margin=0.25, score_threshold=0.6)
    if face_bgr is None or box is None:
        return {
            "model_key": bundle.key,
            "model_display_name": bundle.display_name,
            "face_detected": False,
            "face_score": None,
            "label": "No face detected",
            "score": None,
            "threshold": bundle.threshold,
            "uncertainty_margin": margin,
            "face_data_url": None,
            "heatmap_data_url": None,
            "heatmap_method": None,
            "fft_data_url": None,
            "disclaimer": DISCLAIMER_TEXT,
        }

    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    x = bundle.transform(pil_img).unsqueeze(0)

    freq_tensor = None
    if bundle.uses_freq:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        freq_vec = extract_frequency_feature_vector(gray)
        freq_tensor = torch.from_numpy(freq_vec).unsqueeze(0)

    if include_visuals:
        backbone = getattr(bundle.model, "backbone", None)
        if bundle.key == "vit" or (backbone is not None and hasattr(backbone, "blocks")):
            rollout = ViTAttentionRollout(bundle.model)
            att_map, prob = rollout.generate(x, freq_tensor=freq_tensor)
            heatmap_method = "ViT Attention Rollout"
        else:
            cam = GradCAM(bundle.model)
            att_map, prob = cam.generate(x, freq_tensor=freq_tensor)
            heatmap_method = "Grad-CAM"

        overlay_bgr = overlay_heatmap_bgr(face_bgr, att_map, alpha=0.45)
        face_url = _to_png_data_url(encode_png_bytes(face_bgr))
        heatmap_url = _to_png_data_url(encode_png_bytes(overlay_bgr))
        fft_url = _to_png_data_url(render_fft_heatmap_png(face_bgr, size=256))
    else:
        with torch.inference_mode():
            logit = bundle.model(x, freq_tensor) if bundle.uses_freq else bundle.model(x)
            prob = float(torch.sigmoid(logit).item())
        heatmap_method = None
        face_url = None
        heatmap_url = None
        fft_url = None

    prob = round(float(prob), 4)
    label = classify_probability(prob, bundle.threshold, margin)
    return {
        "model_key": bundle.key,
        "model_display_name": bundle.display_name,
        "face_detected": True,
        "face_score": round(float(box[4]), 4),
        "label": label,
        "score": prob,
        "threshold": bundle.threshold,
        "uncertainty_margin": margin,
        "face_data_url": face_url,
        "heatmap_data_url": heatmap_url,
        "heatmap_method": heatmap_method,
        "fft_data_url": fft_url,
        "disclaimer": DISCLAIMER_TEXT,
    }


def predict_video_file(
    video_path: Path,
    model_key: str,
    model_dir: Path | None = None,
    max_frames: int | None = None,
    uncertainty_margin: float | None = None,
) -> dict[str, Any]:
    """Sample evenly spaced frames from an MP4 video, predict each, and aggregate."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video file.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0

        target_n = max_frames or settings.video_max_frames
        if total_frames > 0:
            n_sample = min(target_n, total_frames)
            indices = np.linspace(0, total_frames - 1, num=n_sample, dtype=int).tolist()
        else:
            indices = list(range(target_n))

        bundle = get_model_bundle(model_key, model_dir=model_dir)
        margin = settings.uncertainty_margin if uncertainty_margin is None else uncertainty_margin

        frame_results: list[dict[str, Any]] = []
        best_face_bgr: np.ndarray | None = None
        best_face_score = -1.0

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            res = predict_bgr_frame(
                frame_bgr,
                model_key=model_key,
                model_dir=model_dir,
                uncertainty_margin=margin,
                include_visuals=False,
            )
            frame_results.append(
                {
                    "frame_index": int(idx),
                    "timestamp_sec": round(float(idx) / fps, 2),
                    "face_detected": res["face_detected"],
                    "score": res["score"],
                    "label": res["label"],
                }
            )
            if res["face_detected"] and res["score"] is not None and res["score"] > best_face_score:
                best_face_score = res["score"]
                best_face_bgr = frame_bgr.copy()
    finally:
        cap.release()

    if not frame_results:
        raise ValueError("Video contained no readable frames.")

    detected_scores = [f["score"] for f in frame_results if f["face_detected"] and f["score"] is not None]
    if not detected_scores or best_face_bgr is None:
        return {
            "model_key": bundle.key,
            "model_display_name": bundle.display_name,
            "total_video_frames": total_frames if total_frames > 0 else len(frame_results),
            "sampled_frames": len(frame_results),
            "faces_detected_frames": 0,
            "label": "No face detected",
            "score": None,
            "threshold": bundle.threshold,
            "uncertainty_margin": margin,
            "frames": frame_results,
            "representative_face_data_url": None,
            "representative_heatmap_data_url": None,
            "heatmap_method": None,
            "representative_fft_data_url": None,
            "disclaimer": DISCLAIMER_TEXT,
        }

    overall_score = round(float(np.mean(detected_scores)), 4)
    overall_label = classify_probability(overall_score, bundle.threshold, margin)
    rep_vis = predict_bgr_frame(
        best_face_bgr,
        model_key=model_key,
        model_dir=model_dir,
        uncertainty_margin=margin,
        include_visuals=True,
    )

    return {
        "model_key": bundle.key,
        "model_display_name": bundle.display_name,
        "total_video_frames": total_frames if total_frames > 0 else len(frame_results),
        "sampled_frames": len(frame_results),
        "faces_detected_frames": len(detected_scores),
        "label": overall_label,
        "score": overall_score,
        "threshold": bundle.threshold,
        "uncertainty_margin": margin,
        "frames": frame_results,
        "representative_face_data_url": rep_vis["face_data_url"],
        "representative_heatmap_data_url": rep_vis["heatmap_data_url"],
        "heatmap_method": rep_vis["heatmap_method"],
        "representative_fft_data_url": rep_vis["fft_data_url"],
        "disclaimer": DISCLAIMER_TEXT,
    }

