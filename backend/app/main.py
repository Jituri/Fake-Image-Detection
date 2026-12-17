"""FastAPI application for Fake Image / Deepfake Detection."""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import settings
from backend.app.database import HistoryDatabase
from backend.app.schemas import (
    HealthResponse,
    HistoryItem,
    ImagePredictionResponse,
    VideoPredictionResponse,
)
from backend.app.services.inference import (
    get_model_bundle,
    list_available_models,
    predict_bgr_frame,
    predict_video_file,
)
from src.models.architectures import MODEL_SPECS

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4"}


def _safe_filename(name: str | None, fallback: str) -> str:
    if not name:
        return fallback
    return Path(name).name[:180]


def _read_upload_with_limit(upload: UploadFile, max_bytes: int, allowed_exts: set[str]) -> tuple[str, str, bytes]:
    filename = _safe_filename(upload.filename, "upload")
    ext = Path(filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'none'}'. Allowed: {sorted(allowed_exts)}",
        )
    data = upload.file.read(max_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"File exceeds {max_mb} MB limit.")
    return filename, ext, data


def create_app(
    db_path: Path | None = None,
    model_dir: Path | None = None,
    upload_tmp_dir: Path | None = None,
) -> FastAPI:
    resolved_db = db_path or settings.database_path
    resolved_models = model_dir or settings.model_dir
    resolved_tmp = upload_tmp_dir or settings.upload_tmp_dir
    resolved_tmp.mkdir(parents=True, exist_ok=True)
    db = HistoryDatabase(resolved_db)

    def _resolve_default_model() -> str:
        available = list_available_models(resolved_models)
        if "clip_multigen" in available:
            return "clip_multigen"
        if settings.default_model in available:
            return settings.default_model
        return available[0] if available else settings.default_model

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        def _warm_default():
            try:
                default_m = _resolve_default_model()
                if (resolved_models / f"{default_m}_best.pt").exists():
                    get_model_bundle(default_m, model_dir=resolved_models)
            except Exception:
                pass

        threading.Thread(target=_warm_default, daemon=True).start()
        yield

    app = FastAPI(
        title="Fake Image / Deepfake Detection API",
        version="1.0.0",
        description="Classifies face images and short videos as statistical indicators of possible manipulation.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        available = list_available_models(resolved_models)
        return HealthResponse(
            status="ok",
            default_model=_resolve_default_model(),
            available_models=available,
        )

    @app.get("/api/models/comparison")
    def model_comparison() -> dict:
        eval_path = resolved_models / "evaluation_report.json"
        if eval_path.exists():
            return json.loads(eval_path.read_text(encoding="utf-8"))
        val_path = resolved_models / "model_comparison_val.json"
        if val_path.exists():
            return json.loads(val_path.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="No evaluation report found.")

    @app.post("/api/predict/image", response_model=ImagePredictionResponse)
    def predict_image(
        file: UploadFile = File(...),
        model_key: str | None = Query(default=None),
    ) -> ImagePredictionResponse:
        selected_model = model_key or _resolve_default_model()
        if selected_model not in MODEL_SPECS:
            raise HTTPException(status_code=400, detail=f"Unknown model_key '{selected_model}'.")
        if not (resolved_models / f"{selected_model}_best.pt").exists():
            raise HTTPException(status_code=404, detail=f"Checkpoint for '{selected_model}' not found.")

        max_bytes = settings.max_image_size_mb * 1024 * 1024
        filename, ext, raw_bytes = _read_upload_with_limit(file, max_bytes, ALLOWED_IMAGE_EXTS)
        tmp_path = resolved_tmp / f"{uuid.uuid4().hex}{ext}"

        try:
            tmp_path.write_bytes(raw_bytes)
            bgr = cv2.imread(str(tmp_path))
            if bgr is None or bgr.size == 0:
                raise HTTPException(status_code=400, detail="File could not be decoded as a valid image.")

            res = predict_bgr_frame(bgr, model_key=selected_model, model_dir=resolved_models, include_visuals=True)
            created_at = datetime.now(timezone.utc).isoformat()
            row_id, ts = db.insert_prediction(
                filename=filename,
                media_type="image",
                model_key=res["model_key"],
                label=res["label"],
                score=res["score"],
                threshold=res["threshold"],
                face_detected=res["face_detected"],
                details={"face_score": res["face_score"], "heatmap_method": res["heatmap_method"]},
                created_at=created_at,
            )
            return ImagePredictionResponse(id=row_id, filename=filename, created_at=ts, **res)
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/predict/video", response_model=VideoPredictionResponse)
    def predict_video(
        file: UploadFile = File(...),
        model_key: str | None = Query(default=None),
        max_frames: int = Query(default=settings.video_max_frames, ge=1, le=30),
    ) -> VideoPredictionResponse:
        selected_model = model_key or _resolve_default_model()
        if selected_model not in MODEL_SPECS:
            raise HTTPException(status_code=400, detail=f"Unknown model_key '{selected_model}'.")
        if not (resolved_models / f"{selected_model}_best.pt").exists():
            raise HTTPException(status_code=404, detail=f"Checkpoint for '{selected_model}' not found.")

        max_bytes = settings.max_video_size_mb * 1024 * 1024
        filename, ext, raw_bytes = _read_upload_with_limit(file, max_bytes, ALLOWED_VIDEO_EXTS)
        tmp_path = resolved_tmp / f"{uuid.uuid4().hex}{ext}"

        try:
            tmp_path.write_bytes(raw_bytes)
            try:
                res = predict_video_file(
                    tmp_path,
                    model_key=selected_model,
                    model_dir=resolved_models,
                    max_frames=max_frames,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            created_at = datetime.now(timezone.utc).isoformat()
            row_id, ts = db.insert_prediction(
                filename=filename,
                media_type="video",
                model_key=res["model_key"],
                label=res["label"],
                score=res["score"],
                threshold=res["threshold"],
                face_detected=res["faces_detected_frames"] > 0,
                details={
                    "sampled_frames": res["sampled_frames"],
                    "faces_detected_frames": res["faces_detected_frames"],
                    "heatmap_method": res["heatmap_method"],
                },
                created_at=created_at,
            )
            return VideoPredictionResponse(id=row_id, filename=filename, created_at=ts, **res)
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/api/history", response_model=list[HistoryItem])
    def get_history(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[HistoryItem]:
        return [HistoryItem(**item) for item in db.list_predictions(limit=limit, offset=offset)]

    @app.delete("/api/history/{item_id}")
    def delete_history_item(item_id: int) -> dict[str, bool]:
        deleted = db.delete_prediction(item_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="History item not found.")
        return {"deleted": True}

    @app.delete("/api/history")
    def clear_history() -> dict[str, int]:
        removed = db.clear_all()
        return {"deleted_count": removed}

    return app


app = create_app()

