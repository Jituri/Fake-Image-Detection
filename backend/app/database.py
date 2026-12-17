"""SQLite persistence for prediction history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HistoryDatabase:
    """Lightweight SQLite store for image & video prediction history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    label TEXT NOT NULL,
                    score REAL,
                    threshold REAL NOT NULL,
                    face_detected INTEGER NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def insert_prediction(
        self,
        filename: str,
        media_type: str,
        model_key: str,
        label: str,
        score: float | None,
        threshold: float,
        face_detected: bool,
        details: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> tuple[int, str]:
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions
                (filename, media_type, model_key, label, score, threshold, face_detected, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    media_type,
                    model_key,
                    label,
                    score,
                    float(threshold),
                    1 if face_detected else 0,
                    json.dumps(details or {}),
                    ts,
                ),
            )
            conn.commit()
            return int(cur.lastrowid), ts

    def list_predictions(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, filename, media_type, model_key, label, score, threshold,
                       face_detected, details_json, created_at
                FROM predictions
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            items.append(
                {
                    "id": int(r["id"]),
                    "filename": r["filename"],
                    "media_type": r["media_type"],
                    "model_key": r["model_key"],
                    "label": r["label"],
                    "score": float(r["score"]) if r["score"] is not None else None,
                    "threshold": float(r["threshold"]),
                    "face_detected": bool(r["face_detected"]),
                    "details": json.loads(r["details_json"] or "{}"),
                    "created_at": r["created_at"],
                }
            )
        return items

    def delete_prediction(self, item_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM predictions WHERE id = ?", (item_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_all(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM predictions")
            conn.commit()
            return int(cur.rowcount)

