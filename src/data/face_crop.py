"""Face detection and standardized square face cropping using OpenCV YuNet."""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YUNET_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

_THREAD_LOCAL = threading.local()


def ensure_yunet_model(model_path: Path = YUNET_PATH) -> Path:
    """Download the lightweight (~227 KB) YuNet ONNX face detector if missing."""
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, model_path)
    return model_path


def _get_detector(score_threshold: float = 0.6):
    det = getattr(_THREAD_LOCAL, "detector", None)
    if det is None:
        model_path = ensure_yunet_model()
        det = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold=score_threshold,
            nms_threshold=0.3,
            top_k=5,
        )
        _THREAD_LOCAL.detector = det
    return det


def detect_largest_face(
    bgr_img: np.ndarray,
    score_threshold: float = 0.6,
    max_det_side: int = 512,
) -> tuple[int, int, int, int, float] | None:
    """Detect the primary face in a BGR image.

    Returns (x, y, w, h, score) in original image coordinates, or None if no face found.
    """
    if bgr_img is None or bgr_img.size == 0:
        return None
    h, w = bgr_img.shape[:2]
    scale = 1.0
    det_img = bgr_img
    if max(h, w) > max_det_side:
        scale = max_det_side / float(max(h, w))
        det_img = cv2.resize(
            bgr_img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    dh, dw = det_img.shape[:2]
    detector = _get_detector(score_threshold=score_threshold)
    detector.setInputSize((dw, dh))
    _, faces = detector.detect(det_img)
    if faces is None or len(faces) == 0:
        return None

    # Pick face with largest area * confidence score
    best = max(faces, key=lambda f: float(f[2]) * float(f[3]) * float(f[-1]))
    bx, by, bw, bh, score = float(best[0]), float(best[1]), float(best[2]), float(best[3]), float(best[-1])
    if scale != 1.0:
        bx /= scale
        by /= scale
        bw /= scale
        bh /= scale
    return (int(round(bx)), int(round(by)), int(round(bw)), int(round(bh)), score)


def crop_face_square(
    bgr_img: np.ndarray,
    box: tuple[int, int, int, int, float] | tuple[int, int, int, int],
    margin: float = 0.25,
    output_size: int = 256,
) -> np.ndarray:
    """Crop a square region centered on the detected face with margin and resize."""
    h, w = bgr_img.shape[:2]
    bx, by, bw, bh = box[:4]
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    side = max(bw, bh) * (1.0 + 2.0 * margin)
    half = side / 2.0

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))

    if x2 <= x1 or y2 <= y1:
        crop = bgr_img
    else:
        crop = bgr_img[y1:y2, x1:x2]

    # Pad to square with border reflection if clipped at image boundary so aspect ratio stays 1:1
    ch, cw = crop.shape[:2]
    if ch != cw:
        target = max(ch, cw)
        top = (target - ch) // 2
        bottom = target - ch - top
        left = (target - cw) // 2
        right = target - cw - left
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REFLECT_101)

    interp = cv2.INTER_AREA if crop.shape[0] > output_size else cv2.INTER_LINEAR
    return cv2.resize(crop, (output_size, output_size), interpolation=interp)


def standardize_face_image(
    bgr_img: np.ndarray,
    output_size: int = 256,
    margin: float = 0.25,
    score_threshold: float = 0.6,
    jpeg_quality: int = 95,
) -> tuple[np.ndarray | None, tuple[int, int, int, int, float] | None]:
    """Detect face, apply uniform square crop + resize + JPEG re-compression.

    Re-encoding through JPEG guarantees identical file-format and compression history
    for real and fake images regardless of original source format.
    """
    box = detect_largest_face(bgr_img, score_threshold=score_threshold)
    if box is None:
        return None, None

    cropped = crop_face_square(bgr_img, box, margin=margin, output_size=output_size)
    ok, buf = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return None, box
    recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return recompressed, box

