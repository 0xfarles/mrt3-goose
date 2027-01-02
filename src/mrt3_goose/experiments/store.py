"""Rebuildable local SQLite index and non-cascading listening judgment store for experiments."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from mrt3_goose.experiments.schema import canonical_json_bytes

_SQLITE_TIMEOUT_SEC = 30.0


def _jdump(obj: Any) -> str:
    return canonical_json_bytes(obj).decode("utf-8")


class ExperimentStore:
    """SQLite index under `data/eval/experiments/<study-id>/index.sqlite`.

    Human listening judgments live in `judgments` with NO foreign-key cascade from
    `trials`, `attempts`, `fingerprints`, or `blind_queue` so re-scoring or re-indexing
    never destroys saved blind human ratings.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=_SQLITE_TIMEOUT_SEC)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(f"PRAGMA busy_timeout={int(_SQLITE_TIMEOUT_SEC * 1000)};")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS studies (
                    study_id TEXT PRIMARY KEY,
                    schema_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trials (
                    trial_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    block_id TEXT NOT NULL,
                    arm TEXT NOT NULL,
                    prompt_id TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trials_study ON trials(study_id, block_id);

                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT PRIMARY KEY,
                    trial_id TEXT NOT NULL,
                    study_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pcm_sha256 TEXT,
                    tokens_sha256 TEXT,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_attempts_trial ON attempts(trial_id);

                CREATE TABLE IF NOT EXISTS fingerprints (
                    fingerprint_key TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    take_id TEXT NOT NULL,
                    extractor_version TEXT NOT NULL,
                    pcm_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fp_study
                    ON fingerprints(study_id, extractor_version);

                CREATE TABLE IF NOT EXISTS comparisons (
                    comparison_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    extractor_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS blind_queue (
                    clip_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    slot_order INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                -- Intentionally NO foreign-key cascade from trials, attempts, or blind_queue!
                CREATE TABLE IF NOT EXISTS judgments (
                    judgment_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    clip_id TEXT NOT NULL,
                    pocket_verdict TEXT NOT NULL,
                    persistence_verdict TEXT,
                    musical_rating TEXT,
                    artifacts_flag TEXT,
                    response_ms REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_judgments_study ON judgments(study_id, clip_id);

                CREATE TABLE IF NOT EXISTS session_state (
                    study_id TEXT PRIMARY KEY,
                    revealed INTEGER NOT NULL DEFAULT 0,
                    revealed_at REAL,
                    payload_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    def upsert_study(self, study_id: str, schema_version: str, payload: dict[str, Any]) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO studies (study_id, schema_version, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(study_id) DO UPDATE SET
                    schema_version=excluded.schema_version,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (study_id, schema_version, _jdump(payload), now),
            )

    def upsert_fingerprint(
        self,
        *,
        study_id: str,
        take_id: str,
        extractor_version: str,
        pcm_sha256: str,
        payload: dict[str, Any],
    ) -> None:
        key = f"{study_id}::{take_id}::{extractor_version}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fingerprints (
                    fingerprint_key, study_id, take_id, extractor_version,
                    pcm_sha256, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(fingerprint_key) DO UPDATE SET
                    pcm_sha256=excluded.pcm_sha256,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (key, study_id, take_id, extractor_version, pcm_sha256, _jdump(payload), now),
            )

    def upsert_comparison(
        self,
        *,
        comparison_id: str,
        study_id: str,
        extractor_version: str,
        payload: dict[str, Any],
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO comparisons (
                    comparison_id, study_id, extractor_version, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(comparison_id) DO UPDATE SET
                    extractor_version=excluded.extractor_version,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (comparison_id, study_id, extractor_version, _jdump(payload), now),
            )

    def list_fingerprints(
        self, study_id: str, extractor_version: str | None = None
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if extractor_version is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM fingerprints "
                    "WHERE study_id = ? AND extractor_version = ? ORDER BY take_id",
                    (study_id, extractor_version),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM fingerprints WHERE study_id = ? ORDER BY take_id",
                    (study_id,),
                ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def save_judgment(
        self,
        *,
        study_id: str,
        clip_id: str,
        pocket_verdict: str,
        persistence_verdict: str | None = None,
        musical_rating: str | None = None,
        artifacts_flag: str | None = None,
        response_ms: float | None = None,
        notes: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        key = f"{study_id}::{clip_id}"
        now = time.time()
        payload = {
            "study_id": study_id,
            "clip_id": clip_id,
            "pocket_verdict": pocket_verdict,
            "persistence_verdict": persistence_verdict,
            "musical_rating": musical_rating,
            "artifacts_flag": artifacts_flag,
            "response_ms": response_ms,
            "notes": notes,
            "extra": extra or {},
        }
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM judgments WHERE judgment_id = ?", (key,)
            ).fetchone()
            created = float(existing["created_at"]) if existing is not None else now
            conn.execute(
                """
                INSERT INTO judgments (
                    judgment_id, study_id, clip_id, pocket_verdict, persistence_verdict,
                    musical_rating, artifacts_flag, response_ms, notes, payload_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(judgment_id) DO UPDATE SET
                    pocket_verdict=excluded.pocket_verdict,
                    persistence_verdict=excluded.persistence_verdict,
                    musical_rating=excluded.musical_rating,
                    artifacts_flag=excluded.artifacts_flag,
                    response_ms=excluded.response_ms,
                    notes=excluded.notes,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    key,
                    study_id,
                    clip_id,
                    pocket_verdict,
                    persistence_verdict,
                    musical_rating,
                    artifacts_flag,
                    response_ms,
                    notes,
                    _jdump(payload),
                    created,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM judgments WHERE judgment_id = ?", (key,)).fetchone()
        return dict(row)

    def list_judgments(self, study_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM judgments WHERE study_id = ? ORDER BY clip_id", (study_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def is_session_revealed(self, study_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT revealed FROM session_state WHERE study_id = ?", (study_id,)
            ).fetchone()
        return bool(row is not None and int(row["revealed"]) == 1)

    def mark_session_revealed(self, study_id: str, metadata: dict[str, Any] | None = None) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_state (study_id, revealed, revealed_at, payload_json)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(study_id) DO UPDATE SET
                    revealed=1,
                    revealed_at=excluded.revealed_at,
                    payload_json=excluded.payload_json
                """,
                (study_id, now, _jdump(metadata or {})),
            )
