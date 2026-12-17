"""Automated FastAPI backend tests for Phase 6."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app


def _find_sample_face_image() -> Path | None:
    sub_dir = Path("data/processed/subset_20k/test/real")
    if sub_dir.exists():
        imgs = list(sub_dir.glob("*.jpg"))
        if imgs:
            return imgs[0]
    return None


def _make_blank_png_bytes(size: tuple[int, int] = (200, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(30, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _make_mp4_bytes(tmp_dir: Path, frame_bgr: np.ndarray, num_frames: int = 6) -> bytes:
    vid_path = tmp_dir / "sample_test.mp4"
    h, w = frame_bgr.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (w, h))
    for _ in range(num_frames):
        writer.write(frame_bgr)
    writer.release()
    data = vid_path.read_bytes()
    vid_path.unlink(missing_ok=True)
    return data


def test_health_and_comparison_endpoints(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "test.db", upload_tmp_dir=tmp_path / "tmp")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert "xception_freq" in body["available_models"]

    r_comp = client.get("/api/models/comparison")
    assert r_comp.status_code == 200
    comp = r_comp.json()
    assert "models" in comp
    assert "xception_freq" in comp["models"]


def test_upload_validation_and_cleanup(tmp_path: Path) -> None:
    tmp_uploads = tmp_path / "tmp_uploads"
    app = create_app(db_path=tmp_path / "test.db", upload_tmp_dir=tmp_uploads)
    client = TestClient(app)

    # Reject invalid extension
    r_bad = client.post(
        "/api/predict/image",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert r_bad.status_code == 400
    assert list(tmp_uploads.iterdir()) == []

    # Reject oversized image (>10 MB)
    big_bytes = b"0" * (11 * 1024 * 1024)
    r_big = client.post(
        "/api/predict/image",
        files={"file": ("big.jpg", big_bytes, "image/jpeg")},
    )
    assert r_big.status_code == 413
    assert list(tmp_uploads.iterdir()) == []


def test_image_no_face_and_real_face_and_history(tmp_path: Path) -> None:
    tmp_uploads = tmp_path / "tmp_uploads"
    app = create_app(db_path=tmp_path / "test.db", upload_tmp_dir=tmp_uploads)
    client = TestClient(app)

    # 1. No face detected
    r_blank = client.post(
        "/api/predict/image",
        files={"file": ("blank.png", _make_blank_png_bytes(), "image/png")},
    )
    assert r_blank.status_code == 200
    b_blank = r_blank.json()
    assert b_blank["face_detected"] is False
    assert b_blank["label"] == "No face detected"
    assert "never definitive proof" in b_blank["disclaimer"].lower()
    assert list(tmp_uploads.iterdir()) == []

    # 2. Real face image prediction (xception_freq + vit)
    face_path = _find_sample_face_image()
    if face_path is not None:
        raw_bytes = face_path.read_bytes()
        r_face = client.post(
            "/api/predict/image?model_key=xception_freq",
            files={"file": ("face.jpg", raw_bytes, "image/jpeg")},
        )
        assert r_face.status_code == 200
        b_face = r_face.json()
        assert b_face["face_detected"] is True
        assert b_face["label"] in {"Likely Authentic", "Potentially Manipulated", "Uncertain"}
        assert 0.0 <= b_face["score"] <= 1.0
        assert b_face["heatmap_data_url"].startswith("data:image/png;base64,")
        assert b_face["fft_data_url"].startswith("data:image/png;base64,")
        assert b_face["heatmap_method"] == "Grad-CAM"
        assert list(tmp_uploads.iterdir()) == []

        # Also check ViT Attention Rollout endpoint path
        r_vit = client.post(
            "/api/predict/image?model_key=vit",
            files={"file": ("face.jpg", raw_bytes, "image/jpeg")},
        )
        assert r_vit.status_code == 200
        assert r_vit.json()["heatmap_method"] == "ViT Attention Rollout"

    # 3. Check SQLite history & delete
    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert len(hist) >= 1
    first_id = hist[0]["id"]
    r_del = client.delete(f"/api/history/{first_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True


def test_video_prediction_and_cleanup(tmp_path: Path) -> None:
    tmp_uploads = tmp_path / "tmp_uploads"
    app = create_app(db_path=tmp_path / "test.db", upload_tmp_dir=tmp_uploads)
    client = TestClient(app)

    face_path = _find_sample_face_image()
    if face_path is not None:
        frame = cv2.imread(str(face_path))
    else:
        frame = np.zeros((256, 256, 3), dtype=np.uint8)

    mp4_bytes = _make_mp4_bytes(tmp_path, frame, num_frames=6)
    r_vid = client.post(
        "/api/predict/video?model_key=custom_cnn&max_frames=4",
        files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
    )
    assert r_vid.status_code == 200
    body = r_vid.json()
    assert body["media_type"] == "video"
    assert body["sampled_frames"] == 4
    assert len(body["frames"]) == 4
    if face_path is not None:
        assert body["faces_detected_frames"] == 4
        assert body["representative_heatmap_data_url"].startswith("data:image/png;base64,")
        assert body["representative_fft_data_url"].startswith("data:image/png;base64,")
    assert list(tmp_uploads.iterdir()) == []

