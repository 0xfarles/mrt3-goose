"""Global cross-study experiment catalog backed by immutable durable JSON/JSONL records.

Architecture guarantees:
  1. Durable source of truth on disk under `data/eval/experiments/`:
       - `<study_id>/design.json`                              (immutable study metadata)
       - `<study_id>/trials.jsonl`                             (immutable resolved trials)
       - `<study_id>/attempts/<trial_id>/<attempt_id>/manifest.json`
                                                               (immutable attempt/failure/replay)
       - `<study_id>/attempts/<trial_id>/<attempt_id>/features/<extractor_version>.json`
                                                               (immutable versioned analyses)
       - `<study_id>/comparisons/<extractor_version>/<comparison_id>.json`
                                                               (immutable versioned comparisons;
                                                                also reads preserved legacy flat
                                                                `comparisons/<comparison_id>.json`)
       - `judgments/<study_id>.judgments.jsonl`                (independent append-only ratings &
                                                                session-reveal log, outside study
                                                                dirs and never cascaded)
  2. Strict study scoping across ALL indexed tables:
     Every table in `catalog.sqlite` scopes trials, attempts, analyses, comparisons, failures,
     duplicates, and judgments by `study_id` so two distinct studies can NEVER silently merge
     even when they reuse identical local `trial_id` / `attempt_id` names.
  3. Immutability on published records:
     Identical writes to published studies, trials, attempts, analyses, or comparisons are
     idempotent; conflicting writes to an existing version/path raise `FileExistsError` without
     modifying disk or SQLite.
  4. 100% rebuildable global SQLite index (`data/eval/experiments/catalog.sqlite`):
     Deleting `catalog.sqlite` and calling `rebuild_from_disk()` reconstructs every row identity
     and relationship atomically via `os.replace`.
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mrt3_goose.experiments.schema import (
    ATTEMPT_SCHEMA,
    COMPARISON_SCHEMA,
    JUDGMENT_SCHEMA,
    STUDY_SCHEMA,
    TRIAL_SCHEMA,
    atomic_write_json,
    canonical_json_bytes,
    relpath_str,
    sha256_array,
    sha256_file,
    sha256_pcm_48k,
)

CATALOG_SCHEMA_VERSION = "mrt3.experiment.catalog.v3"
COMPATIBLE_READONLY_SCHEMA_VERSIONS = frozenset(
    {"mrt3.experiment.catalog.v2", "mrt3.experiment.catalog.v3"}
)
ANALYSIS_RECORD_SCHEMA = "mrt3.experiment.analysis.v1"
INPUT_PROVENANCE_SCHEMA = "mrt3.experiment.input_provenance.v1"
INPUT_PROVENANCE_INDEX_SCHEMA = "mrt3.experiment.input_provenance_index.v1"
_SQLITE_TIMEOUT_SEC = 30.0
FAILURE_STATUSES = frozenset({"failed", "error", "aborted", "invalid", "unavailable"})


class SessionRevealedError(RuntimeError):
    """Raised when an attempt is made to modify blind votes after session lock or reveal."""


class SessionLockedError(SessionRevealedError):
    """Raised when an attempt is made to modify blind votes after pre-reveal session lock."""


def _jdump(obj: Any) -> str:
    return canonical_json_bytes(obj).decode("utf-8")


def _safe_segment(value: str) -> str:
    assert value and "/" not in value and "\\" not in value and ".." not in value, (
        f"Unsafe catalog path segment: {value!r}"
    )
    return value


def make_attempt_key(study_id: str, trial_id: str, attempt_id: str) -> str:
    return f"{study_id}::{trial_id}::{attempt_id}"


def make_analysis_key(
    study_id: str, trial_id: str, attempt_id: str, extractor_version: str
) -> str:
    return f"{study_id}::{trial_id}::{attempt_id}::{extractor_version}"


def make_comparison_key(
    study_id: str, comparison_id: str, extractor_version: str | None
) -> str:
    ver = extractor_version or "unversioned"
    return f"{study_id}::{comparison_id}::{ver}"


def _init_catalog_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA busy_timeout=30000;

        CREATE TABLE IF NOT EXISTS catalog_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS studies (
            study_id TEXT PRIMARY KEY,
            milestone TEXT,
            schema_version TEXT NOT NULL,
            created_at REAL,
            manifest_relpath TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trials (
            study_id TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            pilot TEXT,
            block_id TEXT,
            arm TEXT,
            prompt_id TEXT,
            guide_track_source TEXT,
            prompt_k4_json TEXT,
            model_name TEXT,
            role TEXT,
            seed INTEGER,
            status TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (study_id, trial_id)
        );
        CREATE INDEX IF NOT EXISTS idx_cat_trials_study ON trials(study_id, pilot, seed);

        CREATE TABLE IF NOT EXISTS attempts (
            attempt_key TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            pilot TEXT,
            arm TEXT,
            block_id TEXT,
            prompt_id TEXT,
            guide_track_source TEXT,
            prompt_k4_json TEXT,
            model_name TEXT,
            role TEXT,
            seed INTEGER,
            status TEXT NOT NULL,
            pcm_sha256 TEXT,
            tokens_sha256 TEXT,
            guitar_tokens_sha256 TEXT,
            wav_relpath TEXT,
            manifest_relpath TEXT NOT NULL,
            created_at REAL NOT NULL,
            has_failure INTEGER NOT NULL DEFAULT 0,
            failure_code TEXT,
            failure_stage TEXT,
            failure_message TEXT,
            payload_json TEXT NOT NULL,
            UNIQUE (study_id, trial_id, attempt_id)
        );
        CREATE INDEX IF NOT EXISTS idx_cat_att_study ON attempts(study_id, status);
        CREATE INDEX IF NOT EXISTS idx_cat_att_aid ON attempts(attempt_id);
        CREATE INDEX IF NOT EXISTS idx_cat_att_pcm ON attempts(pcm_sha256);
        CREATE INDEX IF NOT EXISTS idx_cat_att_prompt ON attempts(prompt_id, model_name, seed);

        CREATE TABLE IF NOT EXISTS analyses (
            analysis_key TEXT PRIMARY KEY,
            attempt_key TEXT NOT NULL,
            study_id TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            extractor_version TEXT NOT NULL,
            pcm_sha256 TEXT,
            valid INTEGER NOT NULL DEFAULT 1,
            rms_dbfs REAL,
            integrated_lufs REAL,
            true_peak_dbtp REAL,
            num_complete_bars INTEGER,
            num_available_bars INTEGER,
            drone_flag INTEGER,
            silent_flag INTEGER,
            primary_y REAL,
            analysis_relpath TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            UNIQUE (study_id, trial_id, attempt_id, extractor_version)
        );
        CREATE INDEX IF NOT EXISTS idx_cat_an_ext ON analyses(extractor_version, study_id);
        CREATE INDEX IF NOT EXISTS idx_cat_an_attkey ON analyses(attempt_key);

        CREATE TABLE IF NOT EXISTS comparisons (
            comparison_key TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            comparison_id TEXT NOT NULL,
            extractor_version TEXT,
            comparison_relpath TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cat_cmp_study ON comparisons(study_id);

        CREATE TABLE IF NOT EXISTS failures (
            attempt_key TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            status TEXT NOT NULL,
            failure_code TEXT,
            failure_stage TEXT,
            failure_message TEXT,
            created_at REAL NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cat_fail_study ON failures(study_id, failure_code);

        CREATE TABLE IF NOT EXISTS duplicates (
            duplicate_attempt_key TEXT PRIMARY KEY,
            canonical_attempt_key TEXT NOT NULL,
            duplicate_attempt_id TEXT NOT NULL,
            canonical_attempt_id TEXT NOT NULL,
            duplicate_trial_id TEXT NOT NULL,
            canonical_trial_id TEXT NOT NULL,
            canonical_study_id TEXT NOT NULL,
            duplicate_study_id TEXT NOT NULL,
            pcm_sha256 TEXT NOT NULL,
            relation_kind TEXT NOT NULL,
            same_study INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cat_dup_canon ON duplicates(canonical_attempt_key);
        CREATE INDEX IF NOT EXISTS idx_cat_dup_pcm ON duplicates(pcm_sha256);

        -- Intentionally NO foreign-key cascade from studies, trials, or attempts!
        CREATE TABLE IF NOT EXISTS judgments (
            judgment_id TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            clip_id TEXT NOT NULL,
            attempt_id TEXT,
            trial_id TEXT,
            pocket_verdict TEXT NOT NULL,
            persistence_verdict TEXT,
            musical_rating TEXT,
            artifacts_flag TEXT,
            response_ms REAL,
            notes TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cat_judg_study ON judgments(study_id, clip_id);

        CREATE TABLE IF NOT EXISTS session_state (
            study_id TEXT PRIMARY KEY,
            locked INTEGER NOT NULL DEFAULT 0,
            locked_at REAL,
            revealed INTEGER NOT NULL DEFAULT 0,
            revealed_at REAL,
            payload_json TEXT NOT NULL DEFAULT '{}'
        );

        -- Post-reveal informed commentary & archived historical post-reveal events
        -- (strictly separate from blind pre-reveal `judgments`!).
        CREATE TABLE IF NOT EXISTS informed_notes (
            note_id TEXT PRIMARY KEY,
            study_id TEXT NOT NULL,
            clip_id TEXT,
            event_type TEXT NOT NULL,
            notes TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cat_inf_study ON informed_notes(study_id, clip_id);
        """
    )


def _append_jsonl_durable(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _jdump(record) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            out.append(json.loads(line))
    return out


class ExperimentCatalog:
    """Global cross-study catalog managing immutable durable records & rebuildable SQLite index."""

    def __init__(
        self,
        experiments_root: Path = Path("data/eval/experiments"),
        *,
        repo_root: Path | None = None,
        read_only: bool = False,
    ) -> None:
        self.experiments_root = Path(experiments_root).resolve()
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else None
        self.read_only = bool(read_only)
        self.db_path = self.experiments_root / "catalog.sqlite"
        self.judgments_dir = self.experiments_root / "judgments"
        self.input_provenance_dir = self.experiments_root / "input_provenance"
        if self.read_only:
            if not self.db_path.is_file():
                raise FileNotFoundError(
                    f"Missing catalog.sqlite in read_only mode: {self.db_path}"
                )
            if self._needs_schema_upgrade():
                raise ValueError(
                    f"Catalog schema mismatch or corrupt index at {self.db_path} in read_only mode"
                )
            return

        self.experiments_root.mkdir(parents=True, exist_ok=True)
        self.judgments_dir.mkdir(parents=True, exist_ok=True)
        if self._needs_schema_upgrade():
            self.rebuild_from_disk()
        else:
            with self._connect() as conn:
                _init_catalog_schema(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES (?, ?)",
                    ("schema_version", CATALOG_SCHEMA_VERSION),
                )
                conn.commit()

    def _assert_writable(self, op: str) -> None:
        if self.read_only:
            raise PermissionError(f"ExperimentCatalog is opened read_only; cannot run {op}()")

    def _needs_schema_upgrade(self) -> bool:
        if not self.db_path.is_file():
            return False
        try:
            with self._connect() as conn:
                tbls = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "attempts" not in tbls:
                    return False
                cols = {
                    str(r[1]) for r in conn.execute("PRAGMA table_info(attempts)").fetchall()
                }
                if "attempt_key" not in cols or "guide_track_source" not in cols:
                    return True
                meta = conn.execute(
                    "SELECT value FROM catalog_meta WHERE key = 'schema_version'"
                ).fetchone()
                ver = str(meta[0]) if meta is not None else None
                if self.read_only:
                    if ver is not None and ver not in COMPATIBLE_READONLY_SCHEMA_VERSIONS:
                        return True
                    return False
                if "session_state" in tbls:
                    ss_cols = {
                        str(r[1])
                        for r in conn.execute("PRAGMA table_info(session_state)").fetchall()
                    }
                    if "locked" not in ss_cols or "locked_at" not in ss_cols:
                        return True
                if ver is not None and ver != CATALOG_SCHEMA_VERSION:
                    return True
        except sqlite3.DatabaseError:
            return True
        return False

    def _connect(self, db_override: Path | None = None) -> sqlite3.Connection:
        target = db_override or self.db_path
        if self.read_only and db_override is None:
            has_wal = Path(str(target) + "-wal").is_file()
            uri = f"file:{target}?mode=ro" if has_wal else f"file:{target}?mode=ro&immutable=1"
            conn = sqlite3.connect(uri, uri=True, timeout=_SQLITE_TIMEOUT_SEC)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            return conn
        conn = sqlite3.connect(str(target), timeout=_SQLITE_TIMEOUT_SEC)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(f"PRAGMA busy_timeout={int(_SQLITE_TIMEOUT_SEC * 1000)};")
        return conn

    def _rel(self, path: Path) -> str:
        return relpath_str(path, self.repo_root or self.experiments_root)

    # ------------------------------------------------------------------ Durable writers + indexing

    def register_study(self, study_id: str, design_payload: dict[str, Any]) -> Path:
        """Persist immutable `<study_id>/design.json` atomically and index into `catalog.sqlite`.

        Identical payloads are idempotent; conflicting overwrites raise `FileExistsError`.
        """
        self._assert_writable("register_study")
        sid = _safe_segment(study_id)
        study_dir = self.experiments_root / sid
        design_path = study_dir / "design.json"
        payload = {
            "schema": STUDY_SCHEMA,
            "study_id": sid,
            "created_at": float(design_payload.get("created_at") or time.time()),
            **design_payload,
        }
        if design_path.is_file():
            existing = json.loads(design_path.read_text(encoding="utf-8"))
            ex_cmp = {k: v for k, v in existing.items() if k != "created_at"}
            nw_cmp = {k: v for k, v in payload.items() if k != "created_at"}
            if canonical_json_bytes(ex_cmp) != canonical_json_bytes(nw_cmp):
                raise FileExistsError(
                    f"Published study design already exists with different content: "
                    f"{design_path}. Create a new study_id (e.g. superseding revision)."
                )
            payload = existing
        else:
            atomic_write_json(design_path, payload)

        with self._connect() as conn:
            self._index_study(conn, payload, design_path)
            conn.commit()
        return design_path

    def write_trials(self, study_id: str, trials: list[dict[str, Any]]) -> Path:
        """Persist immutable `<study_id>/trials.jsonl` atomically and index all trials.

        Identical trial lists are idempotent; conflicting overwrites raise `FileExistsError`.
        """
        self._assert_writable("write_trials")
        sid = _safe_segment(study_id)
        trials_path = self.experiments_root / sid / "trials.jsonl"
        normalized: list[dict[str, Any]] = []
        lines: list[str] = []
        seen_tids: set[str] = set()
        for raw in trials:
            rec = {
                "schema": TRIAL_SCHEMA,
                "study_id": sid,
                **raw,
            }
            tid = str(rec.get("trial_id") or "")
            assert tid, "Trial record requires non-empty 'trial_id'"
            if tid in seen_tids:
                raise ValueError(f"Duplicate trial_id {tid!r} inside study {sid!r}")
            seen_tids.add(tid)
            normalized.append(rec)
            lines.append(_jdump(rec))

        new_text = "\n".join(lines) + ("\n" if lines else "")
        if trials_path.is_file():
            existing_text = trials_path.read_text(encoding="utf-8")
            if existing_text != new_text:
                raise FileExistsError(
                    f"Published trials.jsonl already exists with different content: "
                    f"{trials_path}. Create a new superseding study_id."
                )
        else:
            trials_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = trials_path.parent / f".trials.{uuid.uuid4().hex[:8]}.tmp"
            try:
                tmp.write_text(new_text, encoding="utf-8")
                os.replace(tmp, trials_path)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

        with self._connect() as conn:
            for rec in normalized:
                self._index_trial(conn, rec)
            conn.commit()
        return trials_path

    def record_attempt(
        self,
        *,
        study_id: str,
        trial_id: str,
        attempt_id: str,
        manifest: dict[str, Any],
    ) -> Path:
        """Persist immutable `attempts/<trial_id>/<attempt_id>/manifest.json` and index it.

        Enforces immutability: if `manifest.json` already exists with different content,
        raises `FileExistsError` (retries must allocate a fresh `attempt_id`). Also prevents
        reusing the same `attempt_id` across two different trials within the same study.
        """
        self._assert_writable("record_attempt")
        sid = _safe_segment(study_id)
        tid = _safe_segment(trial_id)
        aid = _safe_segment(attempt_id)
        att_dir = self.experiments_root / sid / "attempts" / tid / aid
        manifest_path = att_dir / "manifest.json"
        payload = {
            "schema": ATTEMPT_SCHEMA,
            "study_id": sid,
            "trial_id": tid,
            "attempt_id": aid,
            "created_at": float(manifest.get("created_at") or time.time()),
            **manifest,
        }

        with self._connect() as conn:
            clash = conn.execute(
                "SELECT trial_id FROM attempts WHERE study_id = ? AND attempt_id = ? "
                "AND trial_id != ?",
                (sid, aid, tid),
            ).fetchone()
            if clash is not None:
                raise ValueError(
                    f"attempt_id {aid!r} already exists in study {sid!r} under trial "
                    f"{clash['trial_id']!r}; cannot reuse under trial {tid!r}."
                )

        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            ex_cmp = {k: v for k, v in existing.items() if k != "created_at"}
            nw_cmp = {k: v for k, v in payload.items() if k != "created_at"}
            if canonical_json_bytes(ex_cmp) != canonical_json_bytes(nw_cmp):
                raise FileExistsError(
                    f"Immutable attempt manifest already exists with different content: "
                    f"{manifest_path}. Allocate a new attempt_id for retries."
                )
            payload = existing
        else:
            atomic_write_json(manifest_path, payload)

        with self._connect() as conn:
            self._index_attempt(conn, payload, manifest_path)
            self._recompute_duplicates_for_pcm(conn, payload.get("pcm_sha256"))
            conn.commit()
        return manifest_path

    def record_analysis(
        self,
        *,
        study_id: str,
        trial_id: str,
        attempt_id: str,
        extractor_version: str,
        fingerprint_payload: dict[str, Any],
        primary_y: float | None = None,
    ) -> Path:
        """Persist immutable versioned `features/<extractor_version>.json`.

        Identical writes are idempotent; conflicting writes to an already published
        `extractor_version` raise `FileExistsError` without modifying disk or SQLite.
        """
        self._assert_writable("record_analysis")
        sid = _safe_segment(study_id)
        tid = _safe_segment(trial_id)
        aid = _safe_segment(attempt_id)
        ver = _safe_segment(extractor_version)
        feat_path = (
            self.experiments_root / sid / "attempts" / tid / aid / "features" / f"{ver}.json"
        )
        record = {
            "schema": ANALYSIS_RECORD_SCHEMA,
            "study_id": sid,
            "trial_id": tid,
            "attempt_id": aid,
            "extractor_version": ver,
            "primary_y": primary_y,
            "fingerprint": fingerprint_payload,
        }
        if feat_path.is_file():
            existing = json.loads(feat_path.read_text(encoding="utf-8"))
            if canonical_json_bytes(existing) != canonical_json_bytes(record):
                raise FileExistsError(
                    f"Published analysis already exists with different content: {feat_path}. "
                    f"Use a new extractor_version revision to preserve prior results."
                )
            record = existing
        else:
            atomic_write_json(feat_path, record)

        with self._connect() as conn:
            self._index_analysis(conn, record, feat_path)
            conn.commit()
        return feat_path

    def record_comparison(
        self,
        *,
        study_id: str,
        comparison_id: str,
        extractor_version: str | None,
        payload: dict[str, Any],
    ) -> Path:
        """Persist immutable versioned `comparisons/<extractor_version>/<comparison_id>.json`.

        Identical writes are idempotent; conflicting writes to an already published
        `(study_id, extractor_version, comparison_id)` raise `FileExistsError`.
        """
        self._assert_writable("record_comparison")
        sid = _safe_segment(study_id)
        cid = _safe_segment(comparison_id)
        ver_seg = _safe_segment(extractor_version) if extractor_version else "unversioned"
        cmp_path = self.experiments_root / sid / "comparisons" / ver_seg / f"{cid}.json"
        record = {
            "schema": COMPARISON_SCHEMA,
            "study_id": sid,
            "comparison_id": cid,
            "extractor_version": extractor_version,
            "payload": payload,
        }
        if cmp_path.is_file():
            existing = json.loads(cmp_path.read_text(encoding="utf-8"))
            if canonical_json_bytes(existing) != canonical_json_bytes(record):
                raise FileExistsError(
                    f"Published comparison already exists with different content: {cmp_path}. "
                    f"Use a new extractor_version or comparison_id to preserve prior results."
                )
            record = existing
        else:
            atomic_write_json(cmp_path, record)

        with self._connect() as conn:
            self._index_comparison(conn, record, cmp_path)
            conn.commit()
        return cmp_path

    @contextmanager
    def _judgment_log_lock(self, study_id: str) -> Iterator[None]:
        """Serialize blind-vote & reveal mutations across threads and processes."""
        sid = _safe_segment(study_id)
        locks_dir = self.experiments_root / ".locks"
        locks_dir.mkdir(parents=True, exist_ok=True)
        lock_path = locks_dir / f"judgments_{sid}.lock"
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def read_durable_judgment_state(self, study_id: str) -> dict[str, Any]:
        """Derive frozen blind votes strictly from events before first lock or reveal.

        Read-only: never rewrites the listener JSONL log. Any `judgment` events recorded
        after the first `session_lock` or `session_reveal` are preserved in `informed_notes`
        without modifying frozen blind verdicts.
        """
        sid = _safe_segment(study_id)
        log_path = self.judgments_dir / f"{sid}.judgments.jsonl"
        events = _read_jsonl(log_path)
        pre_reveal: dict[str, dict[str, Any]] = {}
        informed: list[dict[str, Any]] = []
        locked = False
        locked_at: float | None = None
        lock_metadata: dict[str, Any] = {}
        revealed = False
        revealed_at: float | None = None
        reveal_metadata: dict[str, Any] = {}

        for seq, ev in enumerate(events):
            etype = str(ev.get("event_type", "judgment"))
            if etype == "session_lock":
                if not locked:
                    locked = True
                    ts = ev.get("timestamp")
                    locked_at = float(ts) if ts is not None else None
                    lock_metadata = dict(ev.get("metadata") or {})
                continue
            if etype == "session_reveal":
                if not locked:
                    locked = True
                    ts = ev.get("timestamp")
                    locked_at = float(ts) if ts is not None else None
                if not revealed:
                    revealed = True
                    ts = ev.get("timestamp")
                    revealed_at = float(ts) if ts is not None else None
                    reveal_metadata = dict(ev.get("metadata") or {})
                continue
            if etype == "informed_note":
                informed.append(
                    {
                        "note_id": str(ev.get("note_id") or f"{sid}::informed::{seq}"),
                        "study_id": sid,
                        "clip_id": ev.get("clip_id"),
                        "event_type": "informed_note",
                        "notes": str(ev.get("notes") or ""),
                        "created_at": float(ev.get("timestamp") or 0.0),
                        "payload": ev,
                    }
                )
                continue
            if locked or revealed:
                tag = "post_reveal_judgment_ignored" if revealed else "post_lock_judgment_ignored"
                prefix = "post_reveal_ignored" if revealed else "post_lock_ignored"
                informed.append(
                    {
                        "note_id": f"{sid}::{prefix}::{seq}",
                        "study_id": sid,
                        "clip_id": ev.get("clip_id"),
                        "event_type": tag,
                        "notes": str(ev.get("notes") or ""),
                        "created_at": float(ev.get("timestamp") or 0.0),
                        "payload": ev,
                    }
                )
                continue
            cid = str(ev["clip_id"])
            ts = float(ev.get("timestamp") or 0.0)
            prev = pre_reveal.get(cid)
            created_at = float(prev["created_at"]) if prev is not None else ts
            pre_reveal[cid] = {
                "judgment_id": str(ev.get("judgment_id") or f"{sid}::{cid}"),
                "study_id": sid,
                "clip_id": cid,
                "attempt_id": ev.get("attempt_id") or (prev.get("attempt_id") if prev else None),
                "trial_id": ev.get("trial_id") or (prev.get("trial_id") if prev else None),
                "pocket_verdict": str(ev["pocket_verdict"]),
                "persistence_verdict": ev.get("persistence_verdict"),
                "musical_rating": ev.get("musical_rating"),
                "artifacts_flag": ev.get("artifacts_flag"),
                "response_ms": ev.get("response_ms"),
                "notes": str(ev.get("notes", "")),
                "created_at": created_at,
                "updated_at": ts,
                "payload_json": _jdump(ev),
            }

        return {
            "study_id": sid,
            "has_log": log_path.is_file(),
            "locked": locked,
            "locked_at": locked_at,
            "lock_metadata": lock_metadata,
            "revealed": revealed,
            "revealed_at": revealed_at,
            "reveal_metadata": reveal_metadata,
            "pre_reveal_judgments": pre_reveal,
            "informed_notes": informed,
        }

    def record_judgment(
        self,
        *,
        study_id: str,
        clip_id: str,
        pocket_verdict: str,
        attempt_id: str | None = None,
        trial_id: str | None = None,
        persistence_verdict: str | None = None,
        musical_rating: str | None = None,
        artifacts_flag: str | None = None,
        response_ms: float | None = None,
        notes: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append blind judgment to durable `judgments/<study_id>.judgments.jsonl` & index it.

        Raises `SessionRevealedError` if revealed or `SessionLockedError` if durably locked
        before reveal, leaving both the append-only JSONL log and SQLite index untouched.
        """
        self._assert_writable("record_judgment")
        sid = _safe_segment(study_id)
        with self._judgment_log_lock(sid):
            durable = self.read_durable_judgment_state(sid)
            if durable["revealed"] or self.is_session_revealed(sid):
                raise SessionRevealedError(
                    f"Blind votes for study {sid!r} are frozen after session reveal; "
                    "record post-reveal commentary via record_informed_note() instead."
                )
            if durable["locked"] or self.is_session_locked(sid):
                raise SessionLockedError(
                    f"Blind votes for study {sid!r} are durably locked before reveal and "
                    "cannot be modified."
                )
            now = time.time()
            event = {
                "schema": JUDGMENT_SCHEMA,
                "event_type": "judgment",
                "judgment_id": f"{sid}::{clip_id}",
                "study_id": sid,
                "clip_id": clip_id,
                "attempt_id": attempt_id,
                "trial_id": trial_id,
                "pocket_verdict": pocket_verdict,
                "persistence_verdict": persistence_verdict,
                "musical_rating": musical_rating,
                "artifacts_flag": artifacts_flag,
                "response_ms": response_ms,
                "notes": notes,
                "extra": extra or {},
                "timestamp": now,
            }
            log_path = self.judgments_dir / f"{sid}.judgments.jsonl"
            _append_jsonl_durable(log_path, event)
            with self._connect() as conn:
                self._index_judgment_event(conn, event)
                conn.commit()
            return event

    def record_session_lock(
        self,
        study_id: str,
        *,
        required_clip_ids: list[str] | set[str] | tuple[str, ...] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Durably lock blind votes before reveal under the judgment lock with atomic completion.

        When `required_clip_ids` is supplied, atomically verifies every required clip has a
        saved blind judgment under `_judgment_log_lock` before appending `session_lock`.
        """
        self._assert_writable("record_session_lock")
        sid = _safe_segment(study_id)
        with self._judgment_log_lock(sid):
            durable = self.read_durable_judgment_state(sid)
            if durable["locked"]:
                event = {
                    "schema": JUDGMENT_SCHEMA,
                    "event_type": "session_lock",
                    "study_id": sid,
                    "locked": True,
                    "timestamp": durable["locked_at"],
                    "metadata": durable["lock_metadata"],
                    "already_locked": True,
                }
                with self._connect() as conn:
                    self._index_judgment_event(conn, event)
                    conn.commit()
                return event
            if required_clip_ids is not None:
                req = {str(c) for c in required_clip_ids}
                rated = set(durable["pre_reveal_judgments"].keys())
                missing = sorted(req - rated)
                if missing:
                    raise ValueError(
                        f"Cannot lock blind session {sid!r}: {len(missing)} required clip(s) "
                        "have not been rated yet."
                    )
            now = time.time()
            event = {
                "schema": JUDGMENT_SCHEMA,
                "event_type": "session_lock",
                "study_id": sid,
                "locked": True,
                "timestamp": now,
                "metadata": metadata or {},
            }
            log_path = self.judgments_dir / f"{sid}.judgments.jsonl"
            _append_jsonl_durable(log_path, event)
            with self._connect() as conn:
                self._index_judgment_event(conn, event)
                conn.commit()
            return event

    def record_informed_note(
        self,
        *,
        study_id: str,
        notes: str,
        clip_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append post-reveal informed commentary without ever modifying blind judgments."""
        self._assert_writable("record_informed_note")
        sid = _safe_segment(study_id)
        text = str(notes or "").strip()
        if not text:
            raise ValueError("Informed commentary notes must be non-empty.")
        with self._judgment_log_lock(sid):
            now = time.time()
            note_id = f"{sid}::informed::{int(now * 1000)}_{uuid.uuid4().hex[:8]}"
            event = {
                "schema": JUDGMENT_SCHEMA,
                "event_type": "informed_note",
                "note_id": note_id,
                "study_id": sid,
                "clip_id": clip_id,
                "notes": text,
                "extra": extra or {},
                "timestamp": now,
            }
            log_path = self.judgments_dir / f"{sid}.judgments.jsonl"
            _append_jsonl_durable(log_path, event)
            with self._connect() as conn:
                self._index_judgment_event(conn, event)
                conn.commit()
            return event

    def record_session_reveal(
        self,
        study_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append full-session reveal event to durable `judgments/<study_id>.judgments.jsonl`."""
        self._assert_writable("record_session_reveal")
        sid = _safe_segment(study_id)
        with self._judgment_log_lock(sid):
            durable = self.read_durable_judgment_state(sid)
            if durable["revealed"]:
                event = {
                    "schema": JUDGMENT_SCHEMA,
                    "event_type": "session_reveal",
                    "study_id": sid,
                    "revealed": True,
                    "timestamp": durable["revealed_at"],
                    "metadata": durable["reveal_metadata"],
                    "already_revealed": True,
                }
                with self._connect() as conn:
                    self._index_judgment_event(conn, event)
                    conn.commit()
                return event
            now = time.time()
            event = {
                "schema": JUDGMENT_SCHEMA,
                "event_type": "session_reveal",
                "study_id": sid,
                "revealed": True,
                "timestamp": now,
                "metadata": metadata or {},
            }
            log_path = self.judgments_dir / f"{sid}.judgments.jsonl"
            _append_jsonl_durable(log_path, event)
            with self._connect() as conn:
                self._index_judgment_event(conn, event)
                conn.commit()
            return event

    # ------------------------------------------------------------------ Internal SQLite indexers

    def _index_study(self, conn: sqlite3.Connection, payload: dict[str, Any], path: Path) -> None:
        conn.execute(
            """
            INSERT INTO studies (
                study_id, milestone, schema_version, created_at, manifest_relpath, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(study_id) DO UPDATE SET
                milestone=excluded.milestone,
                schema_version=excluded.schema_version,
                created_at=excluded.created_at,
                manifest_relpath=excluded.manifest_relpath,
                payload_json=excluded.payload_json
            """,
            (
                str(payload["study_id"]),
                payload.get("milestone"),
                str(payload.get("schema", STUDY_SCHEMA)),
                float(payload["created_at"]) if payload.get("created_at") is not None else None,
                self._rel(path),
                _jdump(payload),
            ),
        )

    def _index_trial(self, conn: sqlite3.Connection, rec: dict[str, Any]) -> None:
        k4 = rec.get("prompt_k4")
        conn.execute(
            """
            INSERT INTO trials (
                study_id, trial_id, pilot, block_id, arm, prompt_id, guide_track_source,
                prompt_k4_json, model_name, role, seed, status, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(study_id, trial_id) DO UPDATE SET
                pilot=excluded.pilot,
                block_id=excluded.block_id,
                arm=excluded.arm,
                prompt_id=excluded.prompt_id,
                guide_track_source=excluded.guide_track_source,
                prompt_k4_json=excluded.prompt_k4_json,
                model_name=excluded.model_name,
                role=excluded.role,
                seed=excluded.seed,
                status=excluded.status,
                payload_json=excluded.payload_json
            """,
            (
                str(rec["study_id"]),
                str(rec["trial_id"]),
                rec.get("pilot"),
                rec.get("block_id"),
                rec.get("arm"),
                rec.get("prompt_id"),
                rec.get("guide_track_source"),
                _jdump(k4) if k4 is not None else None,
                rec.get("model_name"),
                rec.get("role"),
                int(rec["seed"]) if rec.get("seed") is not None else None,
                str(rec.get("status", "planned")),
                _jdump(rec),
            ),
        )

    def _index_attempt(
        self, conn: sqlite3.Connection, payload: dict[str, Any], manifest_path: Path
    ) -> None:
        sid = str(payload["study_id"])
        tid = str(payload["trial_id"])
        aid = str(payload["attempt_id"])
        akey = make_attempt_key(sid, tid, aid)
        status = str(payload.get("status", "completed"))
        failure = payload.get("failure")
        has_fail = 1 if (status in FAILURE_STATUSES or failure is not None) else 0
        fail_code = failure.get("code") if isinstance(failure, dict) else None
        fail_stage = failure.get("stage") if isinstance(failure, dict) else None
        fail_msg = failure.get("message") if isinstance(failure, dict) else None
        k4 = payload.get("prompt_k4")
        created_at = float(payload.get("created_at") or 0.0)

        conn.execute(
            """
            INSERT INTO attempts (
                attempt_key, study_id, trial_id, attempt_id, pilot, arm, block_id, prompt_id,
                guide_track_source, prompt_k4_json, model_name, role, seed, status, pcm_sha256,
                tokens_sha256, guitar_tokens_sha256, wav_relpath, manifest_relpath, created_at,
                has_failure, failure_code, failure_stage, failure_message, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(attempt_key) DO UPDATE SET
                status=excluded.status,
                pcm_sha256=excluded.pcm_sha256,
                tokens_sha256=excluded.tokens_sha256,
                guide_track_source=excluded.guide_track_source,
                has_failure=excluded.has_failure,
                failure_code=excluded.failure_code,
                failure_stage=excluded.failure_stage,
                failure_message=excluded.failure_message,
                payload_json=excluded.payload_json
            """,
            (
                akey,
                sid,
                tid,
                aid,
                payload.get("pilot"),
                payload.get("arm"),
                payload.get("block_id"),
                payload.get("prompt_id"),
                payload.get("guide_track_source"),
                _jdump(k4) if k4 is not None else None,
                payload.get("model_name"),
                payload.get("role"),
                int(payload["seed"]) if payload.get("seed") is not None else None,
                status,
                payload.get("pcm_sha256"),
                payload.get("tokens_sha256"),
                payload.get("guitar_tokens_sha256"),
                payload.get("wav_relpath"),
                self._rel(manifest_path),
                created_at,
                has_fail,
                fail_code,
                fail_stage,
                fail_msg,
                _jdump(payload),
            ),
        )
        if has_fail:
            conn.execute(
                """
                INSERT INTO failures (
                    attempt_key, study_id, trial_id, attempt_id, status, failure_code,
                    failure_stage, failure_message, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(attempt_key) DO UPDATE SET
                    status=excluded.status,
                    failure_code=excluded.failure_code,
                    failure_stage=excluded.failure_stage,
                    failure_message=excluded.failure_message,
                    payload_json=excluded.payload_json
                """,
                (
                    akey,
                    sid,
                    tid,
                    aid,
                    status,
                    fail_code,
                    fail_stage,
                    fail_msg,
                    created_at,
                    _jdump(failure if isinstance(failure, dict) else {"status": status}),
                ),
            )

    def _index_analysis(
        self, conn: sqlite3.Connection, record: dict[str, Any], feat_path: Path
    ) -> None:
        sid = str(record["study_id"])
        tid = str(record["trial_id"])
        aid = str(record["attempt_id"])
        ver = str(record["extractor_version"])
        akey = make_attempt_key(sid, tid, aid)
        key = make_analysis_key(sid, tid, aid, ver)
        fp = record.get("fingerprint") or {}
        cs = fp.get("clip_summary") or {}
        hl = fp.get("health") or {}
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_key, attempt_key, study_id, trial_id, attempt_id, extractor_version,
                pcm_sha256, valid, rms_dbfs, integrated_lufs, true_peak_dbtp, num_complete_bars,
                num_available_bars, drone_flag, silent_flag, primary_y, analysis_relpath,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(analysis_key) DO UPDATE SET
                valid=excluded.valid,
                rms_dbfs=excluded.rms_dbfs,
                integrated_lufs=excluded.integrated_lufs,
                true_peak_dbtp=excluded.true_peak_dbtp,
                num_complete_bars=excluded.num_complete_bars,
                num_available_bars=excluded.num_available_bars,
                drone_flag=excluded.drone_flag,
                silent_flag=excluded.silent_flag,
                primary_y=excluded.primary_y,
                analysis_relpath=excluded.analysis_relpath,
                payload_json=excluded.payload_json
            """,
            (
                key,
                akey,
                sid,
                tid,
                aid,
                ver,
                fp.get("pcm_sha256"),
                1 if fp.get("valid", True) else 0,
                cs.get("rms_dbfs"),
                cs.get("integrated_lufs"),
                cs.get("true_peak_dbtp"),
                cs.get("num_complete_bars"),
                cs.get("num_available_bars"),
                1 if hl.get("drone_or_squeal_flag") else 0,
                1 if hl.get("silent") else 0,
                record.get("primary_y"),
                self._rel(feat_path),
                _jdump(record),
            ),
        )

    def _index_comparison(
        self, conn: sqlite3.Connection, record: dict[str, Any], cmp_path: Path
    ) -> None:
        sid = str(record["study_id"])
        cid = str(record["comparison_id"])
        ver = record.get("extractor_version")
        key = make_comparison_key(sid, cid, str(ver) if ver is not None else None)
        conn.execute(
            """
            INSERT INTO comparisons (
                comparison_key, study_id, comparison_id, extractor_version,
                comparison_relpath, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(comparison_key) DO UPDATE SET
                extractor_version=excluded.extractor_version,
                comparison_relpath=excluded.comparison_relpath,
                payload_json=excluded.payload_json
            """,
            (
                key,
                sid,
                cid,
                ver,
                self._rel(cmp_path),
                _jdump(record),
            ),
        )

    def _index_judgment_event(
        self,
        conn: sqlite3.Connection,
        event: dict[str, Any],
        *,
        seq: int | None = None,
    ) -> None:
        etype = str(event.get("event_type", "judgment"))
        sid = str(event["study_id"])
        if etype == "session_lock":
            ts = float(event.get("timestamp") or time.time())
            conn.execute(
                """
                INSERT INTO session_state (study_id, locked, locked_at, revealed, payload_json)
                VALUES (?, 1, ?, 0, ?)
                ON CONFLICT(study_id) DO UPDATE SET
                    locked=1,
                    locked_at=COALESCE(session_state.locked_at, excluded.locked_at),
                    payload_json=CASE
                        WHEN session_state.revealed = 1 THEN session_state.payload_json
                        WHEN session_state.locked = 1 THEN session_state.payload_json
                        ELSE excluded.payload_json
                    END
                """,
                (sid, ts, _jdump(event.get("metadata") or {})),
            )
            return

        if etype == "session_reveal":
            ts = float(event.get("timestamp") or time.time())
            conn.execute(
                """
                INSERT INTO session_state (
                    study_id, locked, locked_at, revealed, revealed_at, payload_json
                )
                VALUES (?, 1, ?, 1, ?, ?)
                ON CONFLICT(study_id) DO UPDATE SET
                    locked=1,
                    locked_at=COALESCE(session_state.locked_at, excluded.locked_at),
                    revealed=1,
                    revealed_at=COALESCE(session_state.revealed_at, excluded.revealed_at),
                    payload_json=CASE
                        WHEN session_state.revealed = 1 THEN session_state.payload_json
                        ELSE excluded.payload_json
                    END
                """,
                (sid, ts, ts, _jdump(event.get("metadata") or {})),
            )
            return

        if etype == "informed_note":
            ts = float(event.get("timestamp") or time.time())
            nid = str(
                event.get("note_id")
                or f"{sid}::informed::{seq if seq is not None else uuid.uuid4().hex[:8]}"
            )
            conn.execute(
                """
                INSERT INTO informed_notes (
                    note_id, study_id, clip_id, event_type, notes, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(note_id) DO NOTHING
                """,
                (
                    nid,
                    sid,
                    event.get("clip_id"),
                    "informed_note",
                    str(event.get("notes", "")),
                    ts,
                    _jdump(event),
                ),
            )
            return

        # Freeze blind judgments once the first session_lock or session_reveal is recorded!
        ss_row = conn.execute(
            "SELECT locked, revealed FROM session_state WHERE study_id = ?", (sid,)
        ).fetchone()
        if ss_row is not None and (int(ss_row["locked"]) == 1 or int(ss_row["revealed"]) == 1):
            ts = float(event.get("timestamp") or time.time())
            is_rev = int(ss_row["revealed"]) == 1
            ev_tag = "post_reveal_judgment_ignored" if is_rev else "post_lock_judgment_ignored"
            pref = "post_reveal_ignored" if is_rev else "post_lock_ignored"
            nid = f"{sid}::{pref}::{seq if seq is not None else uuid.uuid4().hex[:8]}"
            conn.execute(
                """
                INSERT INTO informed_notes (
                    note_id, study_id, clip_id, event_type, notes, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(note_id) DO NOTHING
                """,
                (
                    nid,
                    sid,
                    event.get("clip_id"),
                    ev_tag,
                    str(event.get("notes", "")),
                    ts,
                    _jdump(event),
                ),
            )
            return

        jid = str(event["judgment_id"])
        ts = float(event.get("timestamp") or time.time())
        existing = conn.execute(
            "SELECT created_at FROM judgments WHERE judgment_id = ?", (jid,)
        ).fetchone()
        created = float(existing["created_at"]) if existing is not None else ts
        conn.execute(
            """
            INSERT INTO judgments (
                judgment_id, study_id, clip_id, attempt_id, trial_id, pocket_verdict,
                persistence_verdict, musical_rating, artifacts_flag, response_ms,
                notes, created_at, updated_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(judgment_id) DO UPDATE SET
                attempt_id=COALESCE(excluded.attempt_id, judgments.attempt_id),
                trial_id=COALESCE(excluded.trial_id, judgments.trial_id),
                pocket_verdict=excluded.pocket_verdict,
                persistence_verdict=excluded.persistence_verdict,
                musical_rating=excluded.musical_rating,
                artifacts_flag=excluded.artifacts_flag,
                response_ms=excluded.response_ms,
                notes=excluded.notes,
                updated_at=excluded.updated_at,
                payload_json=excluded.payload_json
            """,
            (
                jid,
                sid,
                str(event["clip_id"]),
                event.get("attempt_id"),
                event.get("trial_id"),
                str(event["pocket_verdict"]),
                event.get("persistence_verdict"),
                event.get("musical_rating"),
                event.get("artifacts_flag"),
                event.get("response_ms"),
                str(event.get("notes", "")),
                created,
                ts,
                _jdump(event),
            ),
        )

    def _recompute_duplicates_for_pcm(
        self, conn: sqlite3.Connection, pcm_sha256: str | None
    ) -> None:
        if not pcm_sha256:
            return
        conn.execute("DELETE FROM duplicates WHERE pcm_sha256 = ?", (pcm_sha256,))
        rows = conn.execute(
            """
            SELECT attempt_key, attempt_id, study_id, trial_id, created_at
            FROM attempts
            WHERE pcm_sha256 = ?
            ORDER BY
                CASE WHEN pilot = 'suggest_release' THEN 0 ELSE 1 END ASC,
                created_at ASC,
                study_id ASC,
                trial_id ASC,
                attempt_id ASC
            """,
            (pcm_sha256,),
        ).fetchall()
        if len(rows) <= 1:
            return
        canon = rows[0]
        for dup in rows[1:]:
            conn.execute(
                """
                INSERT INTO duplicates (
                    duplicate_attempt_key, canonical_attempt_key,
                    duplicate_attempt_id, canonical_attempt_id,
                    duplicate_trial_id, canonical_trial_id,
                    canonical_study_id, duplicate_study_id,
                    pcm_sha256, relation_kind, same_study
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(dup["attempt_key"]),
                    str(canon["attempt_key"]),
                    str(dup["attempt_id"]),
                    str(canon["attempt_id"]),
                    str(dup["trial_id"]),
                    str(canon["trial_id"]),
                    str(canon["study_id"]),
                    str(dup["study_id"]),
                    pcm_sha256,
                    "exact_pcm_sha256",
                    1 if str(dup["study_id"]) == str(canon["study_id"]) else 0,
                ),
            )

    def _recompute_all_duplicates(self, conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM duplicates")
        hashes = [
            str(r[0])
            for r in conn.execute(
                "SELECT pcm_sha256 FROM attempts WHERE pcm_sha256 IS NOT NULL "
                "GROUP BY pcm_sha256 HAVING COUNT(*) > 1"
            ).fetchall()
        ]
        for h in hashes:
            self._recompute_duplicates_for_pcm(conn, h)

    # ------------------------------------------------------------------ 100% Rebuild from Disk

    def rebuild_from_disk(self) -> dict[str, Any]:
        """Rebuild `catalog.sqlite` cleanly from scratch strictly from durable JSON/JSONL files."""
        self._assert_writable("rebuild_from_disk")
        tmp_db = self.experiments_root / f".catalog.{uuid.uuid4().hex[:10]}.tmp.sqlite"
        try:
            with self._connect(tmp_db) as conn:
                _init_catalog_schema(conn)

                # 1. Scan study directories under experiments_root
                for entry in sorted(self.experiments_root.iterdir()):
                    if (
                        not entry.is_dir()
                        or entry.name.startswith(".")
                        or entry.name in {"judgments", "input_provenance"}
                    ):
                        continue
                    design_file = entry / "design.json"
                    if design_file.is_file():
                        design = json.loads(design_file.read_text(encoding="utf-8"))
                        design.setdefault("study_id", entry.name)
                        self._index_study(conn, design, design_file)

                    trials_file = entry / "trials.jsonl"
                    for rec in _read_jsonl(trials_file):
                        rec.setdefault("study_id", entry.name)
                        self._index_trial(conn, rec)

                    attempts_root = entry / "attempts"
                    if attempts_root.is_dir():
                        for manifest_path in sorted(attempts_root.glob("*/*/manifest.json")):
                            att = json.loads(manifest_path.read_text(encoding="utf-8"))
                            att.setdefault("study_id", entry.name)
                            self._index_attempt(conn, att, manifest_path)
                            feat_dir = manifest_path.parent / "features"
                            if feat_dir.is_dir():
                                for fpath in sorted(feat_dir.glob("*.json")):
                                    an = json.loads(fpath.read_text(encoding="utf-8"))
                                    an.setdefault("study_id", entry.name)
                                    self._index_analysis(conn, an, fpath)

                    cmp_root = entry / "comparisons"
                    if cmp_root.is_dir():
                        # Scan legacy flat `comparisons/*.json` & versioned `comparisons/*/*.json`
                        cmp_files = sorted(
                            list(cmp_root.glob("*.json")) + list(cmp_root.glob("*/*.json"))
                        )
                        for cpath in cmp_files:
                            cmp_rec = json.loads(cpath.read_text(encoding="utf-8"))
                            cmp_rec.setdefault("study_id", entry.name)
                            self._index_comparison(conn, cmp_rec, cpath)

                # 2. Recompute within- and cross-study exact-PCM duplicate links
                self._recompute_all_duplicates(conn)

                # 3. Replay independent durable judgments logs (zero cascade!)
                if self.judgments_dir.is_dir():
                    for jfile in sorted(self.judgments_dir.glob("*.judgments.jsonl")):
                        for seq, ev in enumerate(_read_jsonl(jfile)):
                            self._index_judgment_event(conn, ev, seq=seq)

                conn.execute(
                    "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES (?, ?)",
                    ("schema_version", CATALOG_SCHEMA_VERSION),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES (?, ?)",
                    ("rebuilt_at", str(time.time())),
                )
                conn.commit()
                # Switch away from WAL before atomic rename so no sidecar .wal/-shm lingers
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                conn.execute("PRAGMA journal_mode=DELETE;")

            # Remove stale WAL/SHM on destination before atomic swap
            for suffix in ("-wal", "-shm"):
                side = Path(str(self.db_path) + suffix)
                side.unlink(missing_ok=True)
            os.replace(tmp_db, self.db_path)
        finally:
            tmp_db.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm"):
                Path(str(tmp_db) + suffix).unlink(missing_ok=True)

        return self.summary()

    # ------------------------------------------------------------------ Cross-study queries

    def identity_snapshot(self) -> dict[str, Any]:
        """Return exact row identities across all tables to verify lossless rebuild parity."""
        with self._connect() as conn:
            studies = [
                str(r[0])
                for r in conn.execute("SELECT study_id FROM studies ORDER BY study_id").fetchall()
            ]
            trials = [
                (str(r[0]), str(r[1]))
                for r in conn.execute(
                    "SELECT study_id, trial_id FROM trials ORDER BY study_id, trial_id"
                ).fetchall()
            ]
            attempts = [
                (str(r[0]), str(r[1]), str(r[2]), str(r[3]), r[4], str(r[5]))
                for r in conn.execute(
                    "SELECT attempt_key, study_id, trial_id, attempt_id, pcm_sha256, "
                    "manifest_relpath FROM attempts ORDER BY attempt_key"
                ).fetchall()
            ]
            analyses = [
                (str(r[0]), str(r[1]), str(r[2]), str(r[3]))
                for r in conn.execute(
                    "SELECT analysis_key, study_id, extractor_version, analysis_relpath "
                    "FROM analyses ORDER BY analysis_key"
                ).fetchall()
            ]
            comparisons = [
                (str(r[0]), str(r[1]), str(r[2]), r[3], str(r[4]))
                for r in conn.execute(
                    "SELECT comparison_key, study_id, comparison_id, extractor_version, "
                    "comparison_relpath FROM comparisons ORDER BY comparison_key"
                ).fetchall()
            ]
            failures = [
                (str(r[0]), str(r[1]), r[2])
                for r in conn.execute(
                    "SELECT attempt_key, study_id, failure_code FROM failures ORDER BY attempt_key"
                ).fetchall()
            ]
            duplicates = [
                (str(r[0]), str(r[1]), str(r[2]), int(r[3]))
                for r in conn.execute(
                    "SELECT duplicate_attempt_key, canonical_attempt_key, pcm_sha256, same_study "
                    "FROM duplicates ORDER BY duplicate_attempt_key"
                ).fetchall()
            ]
            judgments = [
                (str(r[0]), str(r[1]), str(r[2]), str(r[3]))
                for r in conn.execute(
                    "SELECT judgment_id, study_id, clip_id, pocket_verdict "
                    "FROM judgments ORDER BY judgment_id"
                ).fetchall()
            ]
        return {
            "studies": studies,
            "trials": trials,
            "attempts": attempts,
            "analyses": analyses,
            "comparisons": comparisons,
            "failures": failures,
            "duplicates": duplicates,
            "judgments": judgments,
        }

    def summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            n_studies = int(conn.execute("SELECT COUNT(*) FROM studies").fetchone()[0])
            n_trials = int(conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
            n_attempts = int(conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0])
            n_unique_pcm = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT pcm_sha256) FROM attempts WHERE pcm_sha256 IS NOT NULL"
                ).fetchone()[0]
            )
            n_dups = int(conn.execute("SELECT COUNT(*) FROM duplicates").fetchone()[0])
            n_cross_dups = int(
                conn.execute("SELECT COUNT(*) FROM duplicates WHERE same_study = 0").fetchone()[0]
            )
            n_within_dups = int(
                conn.execute("SELECT COUNT(*) FROM duplicates WHERE same_study = 1").fetchone()[0]
            )
            n_fails = int(conn.execute("SELECT COUNT(*) FROM failures").fetchone()[0])
            n_cmps = int(conn.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0])
            n_judg = int(conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0])
            an_by_ver = {
                str(r[0]): int(r[1])
                for r in conn.execute(
                    "SELECT extractor_version, COUNT(*) FROM analyses "
                    "GROUP BY extractor_version ORDER BY extractor_version"
                ).fetchall()
            }
            ver_row = conn.execute(
                "SELECT value FROM catalog_meta WHERE key = 'schema_version'"
            ).fetchone()
            on_disk_schema = (
                str(ver_row["value"]) if ver_row is not None else CATALOG_SCHEMA_VERSION
            )
            studies = [
                {
                    "study_id": str(r["study_id"]),
                    "milestone": r["milestone"],
                    "attempts": int(r["cnt"]),
                }
                for r in conn.execute(
                    """
                    SELECT s.study_id, s.milestone, COUNT(a.attempt_key) AS cnt
                    FROM studies s
                    LEFT JOIN attempts a ON a.study_id = s.study_id
                    GROUP BY s.study_id
                    ORDER BY s.study_id
                    """
                ).fetchall()
            ]
        return {
            "catalog_schema": on_disk_schema,
            "db_path": self._rel(self.db_path),
            "studies_count": n_studies,
            "trials_count": n_trials,
            "attempts_count": n_attempts,
            "unique_pcm_count": n_unique_pcm,
            "duplicates_count": n_dups,
            "within_study_duplicates_count": n_within_dups,
            "cross_study_duplicates_count": n_cross_dups,
            "failures_count": n_fails,
            "comparisons_count": n_cmps,
            "judgments_count": n_judg,
            "analyses_by_extractor": an_by_ver,
            "studies": studies,
        }

    def query_attempts(
        self,
        *,
        study_id: str | None = None,
        pilot: str | None = None,
        model_name: str | None = None,
        prompt_id: str | None = None,
        guide_track_source: str | None = None,
        seed: int | None = None,
        arm: str | None = None,
        status: str | None = None,
        extractor_version: str | None = None,
        pcm_sha256: str | None = None,
        exclude_duplicates: bool = False,
        only_failures: bool = False,
        drone_flag: bool | None = None,
        min_lufs: float | None = None,
        max_lufs: float | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Search and filter cataloged attempts across all studies with strict study scoping."""
        clauses: list[str] = []
        params: list[Any] = []
        join_an = (
            extractor_version is not None
            or drone_flag is not None
            or min_lufs is not None
            or max_lufs is not None
        )

        if study_id is not None:
            clauses.append("a.study_id = ?")
            params.append(study_id)
        if pilot is not None:
            clauses.append("a.pilot = ?")
            params.append(pilot)
        if model_name is not None:
            clauses.append("a.model_name = ?")
            params.append(model_name)
        if prompt_id is not None:
            clauses.append("a.prompt_id = ?")
            params.append(prompt_id)
        if guide_track_source is not None:
            clauses.append("a.guide_track_source = ?")
            params.append(guide_track_source)
        if seed is not None:
            clauses.append("a.seed = ?")
            params.append(int(seed))
        if arm is not None:
            clauses.append("a.arm = ?")
            params.append(arm)
        if status is not None:
            clauses.append("a.status = ?")
            params.append(status)
        if pcm_sha256 is not None:
            clauses.append("a.pcm_sha256 = ?")
            params.append(pcm_sha256)
        if exclude_duplicates:
            clauses.append("d.duplicate_attempt_key IS NULL")
        if only_failures:
            clauses.append("a.has_failure = 1")
        if drone_flag is not None:
            clauses.append("an.drone_flag = ?")
            params.append(1 if drone_flag else 0)
        if min_lufs is not None:
            clauses.append("an.integrated_lufs >= ?")
            params.append(float(min_lufs))
        if max_lufs is not None:
            clauses.append("an.integrated_lufs <= ?")
            params.append(float(max_lufs))

        if extractor_version is not None:
            an_join_sql = (
                "INNER JOIN analyses an ON an.attempt_key = a.attempt_key "
                "AND an.extractor_version = ?"
            )
            join_params: list[Any] = [extractor_version]
        else:
            join_kind = "INNER JOIN" if join_an else "LEFT JOIN"
            an_join_sql = (
                f"{join_kind} analyses an ON an.analysis_key = ("
                "SELECT an2.analysis_key FROM analyses an2 "
                "WHERE an2.attempt_key = a.attempt_key "
                "ORDER BY an2.extractor_version DESC LIMIT 1)"
            )
            join_params = []

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT a.attempt_key, a.attempt_id, a.trial_id, a.study_id, a.pilot, a.arm, a.seed,
                   a.model_name, a.role, a.prompt_id, a.guide_track_source, a.prompt_k4_json,
                   a.status, a.pcm_sha256, a.wav_relpath, a.manifest_relpath,
                   a.has_failure, a.failure_code, a.failure_message,
                   d.canonical_attempt_key AS duplicate_of_attempt_key,
                   d.canonical_attempt_id AS duplicate_of_attempt_id,
                   d.canonical_study_id AS duplicate_of_study_id,
                   an.extractor_version, an.rms_dbfs, an.integrated_lufs,
                   an.num_available_bars, an.drone_flag, an.primary_y
            FROM attempts a
            LEFT JOIN duplicates d ON d.duplicate_attempt_key = a.attempt_key
            {an_join_sql}
            {where_sql}
            ORDER BY a.study_id, a.pilot, a.seed, a.arm, a.attempt_id
            LIMIT ?
        """
        full_params = join_params + params + [int(limit)]
        with self._connect() as conn:
            rows = conn.execute(sql, full_params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if item.get("prompt_k4_json"):
                item["prompt_k4"] = json.loads(item.pop("prompt_k4_json"))
            else:
                item.pop("prompt_k4_json", None)
                item["prompt_k4"] = None
            out.append(item)
        return out

    def list_duplicates(self, *, cross_study_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM duplicates"
        if cross_study_only:
            sql += " WHERE same_study = 0"
        sql += " ORDER BY canonical_study_id, canonical_attempt_key, duplicate_attempt_key"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def list_failures(self, *, study_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if study_id is not None:
                rows = conn.execute(
                    "SELECT * FROM failures WHERE study_id = ? "
                    "ORDER BY created_at DESC, attempt_key ASC",
                    (study_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM failures ORDER BY created_at DESC, attempt_key ASC"
                ).fetchall()
        return [dict(r) for r in rows]

    def list_judgments(self, *, study_id: str | None = None) -> list[dict[str, Any]]:
        if study_id is not None:
            durable = self.read_durable_judgment_state(study_id)
            if durable["has_log"]:
                return [
                    durable["pre_reveal_judgments"][cid]
                    for cid in sorted(durable["pre_reveal_judgments"].keys())
                ]
        with self._connect() as conn:
            if study_id is not None:
                rows = conn.execute(
                    "SELECT * FROM judgments WHERE study_id = ? ORDER BY clip_id", (study_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM judgments ORDER BY study_id, clip_id").fetchall()
        return [dict(r) for r in rows]

    def list_informed_notes(self, *, study_id: str | None = None) -> list[dict[str, Any]]:
        if study_id is not None:
            durable = self.read_durable_judgment_state(study_id)
            if durable["has_log"]:
                return list(durable["informed_notes"])
        with self._connect() as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='informed_notes'"
            ).fetchone()
            if tbl is None:
                return []
            if study_id is not None:
                rows = conn.execute(
                    "SELECT * FROM informed_notes WHERE study_id = ? ORDER BY created_at, note_id",
                    (study_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM informed_notes ORDER BY study_id, created_at, note_id"
                ).fetchall()
        return [dict(r) for r in rows]

    def is_session_locked(self, study_id: str) -> bool:
        durable = self.read_durable_judgment_state(study_id)
        if durable["has_log"]:
            return bool(durable["locked"])
        with self._connect() as conn:
            ss_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(session_state)").fetchall()
            }
            if "locked" in ss_cols:
                row = conn.execute(
                    "SELECT locked, revealed FROM session_state WHERE study_id = ?", (study_id,)
                ).fetchone()
                return bool(
                    row is not None and (int(row["locked"]) == 1 or int(row["revealed"]) == 1)
                )
            row = conn.execute(
                "SELECT revealed FROM session_state WHERE study_id = ?", (study_id,)
            ).fetchone()
        return bool(row is not None and int(row["revealed"]) == 1)

    def is_session_revealed(self, study_id: str) -> bool:
        durable = self.read_durable_judgment_state(study_id)
        if durable["has_log"]:
            return bool(durable["revealed"])
        with self._connect() as conn:
            row = conn.execute(
                "SELECT revealed FROM session_state WHERE study_id = ?", (study_id,)
            ).fetchone()
        return bool(row is not None and int(row["revealed"]) == 1)

    def get_replay_bundle(
        self,
        attempt_id: str,
        *,
        study_id: str | None = None,
        trial_id: str | None = None,
    ) -> dict[str, Any]:
        """Return full immutable lineage, hashes, analyses, and replay recipe for an attempt.

        When `attempt_id` exists in multiple studies and `study_id` is omitted, raises `ValueError`
        rather than silently returning an arbitrary study.
        """
        with self._connect() as conn:
            if study_id is not None and trial_id is not None:
                rows = conn.execute(
                    "SELECT * FROM attempts WHERE study_id = ? AND trial_id = ? AND attempt_id = ?",
                    (study_id, trial_id, attempt_id),
                ).fetchall()
            elif study_id is not None:
                rows = conn.execute(
                    "SELECT * FROM attempts WHERE study_id = ? AND attempt_id = ?",
                    (study_id, attempt_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM attempts WHERE attempt_id = ? ORDER BY study_id, trial_id",
                    (attempt_id,),
                ).fetchall()

            if not rows:
                raise KeyError(
                    f"Unknown attempt_id in catalog: {attempt_id!r} (study_id={study_id!r})"
                )
            if len(rows) > 1:
                matches = [f"{r['study_id']}/{r['trial_id']}/{r['attempt_id']}" for r in rows]
                raise ValueError(
                    f"Ambiguous attempt_id {attempt_id!r} matches multiple records: {matches}. "
                    f"Specify study_id= (and trial_id= if needed)."
                )
            att = rows[0]
            sid = str(att["study_id"])
            tid = str(att["trial_id"])
            akey = str(att["attempt_key"])

            trial = conn.execute(
                "SELECT payload_json FROM trials WHERE study_id = ? AND trial_id = ?",
                (sid, tid),
            ).fetchone()
            analyses = conn.execute(
                "SELECT extractor_version, analysis_relpath, rms_dbfs, integrated_lufs, primary_y "
                "FROM analyses WHERE attempt_key = ? ORDER BY extractor_version",
                (akey,),
            ).fetchall()
            dup = conn.execute(
                "SELECT * FROM duplicates WHERE duplicate_attempt_key = ?", (akey,)
            ).fetchone()
            judgments = conn.execute(
                "SELECT * FROM judgments WHERE study_id = ? AND attempt_id = ? "
                "ORDER BY updated_at DESC",
                (sid, attempt_id),
            ).fetchall()

        att_payload = json.loads(att["payload_json"])
        manifest_path = self._resolve_path(str(att["manifest_relpath"]))
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Stale catalog.sqlite index: durable manifest missing at {manifest_path}"
            )
        disk_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        disk_payload.setdefault("study_id", sid)
        if canonical_json_bytes(disk_payload) != canonical_json_bytes(att_payload):
            raise ValueError(
                f"Stale catalog.sqlite index: durable attempt manifest {manifest_path} "
                "differs from indexed row in catalog.sqlite"
            )
        ext_prov = self.load_external_input_provenance(sid, attempt_id, trial_id=tid)
        input_prov = disk_payload.get("input_provenance") or ext_prov
        return {
            "attempt_key": akey,
            "attempt_id": attempt_id,
            "study_id": sid,
            "trial_id": tid,
            "manifest_relpath": str(att["manifest_relpath"]),
            "attempt_manifest": disk_payload,
            "trial_record": json.loads(trial["payload_json"]) if trial is not None else None,
            "analyses": [dict(a) for a in analyses],
            "duplicate_relation": dict(dup) if dup is not None else None,
            "judgments": [dict(j) for j in judgments],
            "input_provenance": input_prov,
        }

    # --------------------------------------------------------- Input Provenance Index & Resolver

    def write_external_input_provenance_index(
        self,
        study_id: str,
        *,
        version: str = "v1",
        entries: dict[str, dict[str, Any]],
        description: str = "",
    ) -> Path:
        """Persist an immutable external versioned input-provenance index outside `<study_id>/`.

        Used to add verifiable input recovery to an already-published study without mutating
        any file inside the published study directory.
        """
        self._assert_writable("write_external_input_provenance_index")
        sid = _safe_segment(study_id)
        ver = _safe_segment(version)
        self.input_provenance_dir.mkdir(parents=True, exist_ok=True)
        idx_path = self.input_provenance_dir / f"{sid}.{ver}.json"
        payload = {
            "schema": INPUT_PROVENANCE_INDEX_SCHEMA,
            "study_id": sid,
            "version": ver,
            "description": description,
            "entries": entries,
        }
        if idx_path.is_file():
            existing = json.loads(idx_path.read_text(encoding="utf-8"))
            if canonical_json_bytes(existing) != canonical_json_bytes(payload):
                raise FileExistsError(
                    f"Immutable input provenance index already exists with different content: "
                    f"{idx_path}. Allocate a newer version (e.g. v2)."
                )
            return idx_path
        atomic_write_json(idx_path, payload)
        return idx_path

    def load_external_input_provenance(
        self,
        study_id: str,
        attempt_id: str,
        *,
        trial_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Load latest external versioned input-provenance entry for `(study_id, attempt_id)`."""
        if not self.input_provenance_dir.is_dir():
            return None
        sid = _safe_segment(study_id)
        candidates = sorted(self.input_provenance_dir.glob(f"{sid}.v*.json"))
        for idx_path in reversed(candidates):
            doc = json.loads(idx_path.read_text(encoding="utf-8"))
            if doc.get("schema") != INPUT_PROVENANCE_INDEX_SCHEMA:
                continue
            entries = doc.get("entries") or {}
            entry = entries.get(attempt_id)
            if entry is None and trial_id is not None:
                entry = entries.get(make_attempt_key(sid, trial_id, attempt_id))
            if entry is not None:
                return {
                    **entry,
                    "_index_relpath": self._rel(idx_path),
                    "_index_version": doc.get("version"),
                }
        return None

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        base = self.repo_root or self.experiments_root
        return (base / p).resolve()

    def resolve_attempt_input(
        self,
        attempt_id: str,
        *,
        study_id: str | None = None,
        trial_id: str | None = None,
        load_arrays: bool = False,
    ) -> dict[str, Any]:
        """Resolve and cryptographically verify the exact model input for a cataloged attempt.

        Checks inline `attempt_manifest["input_provenance"]` first, falling back to an external
        versioned index under `input_provenance/<study_id>.v*.json` (preserving immutable legacy
        studies). Strictly rejects swapped links, mismatched arms/scenarios, tampered Drive
        capture WAVs, or mismatched input token arrays.
        """
        import hashlib

        import numpy as np

        from mrt3_goose.experiments.drive_bridge import _read_drive_float32_stereo_wav

        replay = self.get_replay_bundle(attempt_id, study_id=study_id, trial_id=trial_id)
        att = replay["attempt_manifest"]
        sid = str(replay["study_id"])
        tid = str(replay["trial_id"])
        aid = str(replay["attempt_id"])

        inline_prov = att.get("input_provenance")
        if inline_prov is not None:
            prov = dict(inline_prov)
            source = "inline_attempt_manifest"
        else:
            ext_prov = self.load_external_input_provenance(sid, aid, trial_id=tid)
            if ext_prov is None:
                raise KeyError(
                    f"No input_provenance found for attempt {sid}/{tid}/{aid} "
                    "(neither inline nor external versioned index)."
                )
            prov = dict(ext_prov)
            source = "external_versioned_index"

        # 1. Strict identity & arm consistency checks (reject swapped provenance links!)
        if prov.get("study_id") != sid:
            raise ValueError(
                f"Input provenance study_id mismatch: {prov.get('study_id')!r} != {sid!r}"
            )
        if prov.get("trial_id") != tid:
            raise ValueError(
                f"Input provenance trial_id mismatch: {prov.get('trial_id')!r} != {tid!r}"
            )
        if prov.get("attempt_id") != aid:
            raise ValueError(
                f"Input provenance attempt_id mismatch: {prov.get('attempt_id')!r} != {aid!r}"
            )
        att_arm = att.get("arm")
        if att_arm is not None and prov.get("arm") != att_arm:
            raise ValueError(
                f"Input provenance arm mismatch (possible swapped link): "
                f"{prov.get('arm')!r} != attempt arm {att_arm!r}"
            )

        att_gt_sha = att.get("guitar_tokens_sha256")
        if att_gt_sha is not None and prov.get("guitar_tokens_sha256") != att_gt_sha:
            raise ValueError(
                f"Input provenance guitar_tokens_sha256 mismatch (swapped link): "
                f"{prov.get('guitar_tokens_sha256')} != attempt {att_gt_sha}"
            )

        # Arm vs Drive condition consistency (drums0_* -> unchanged, drums12_* -> ducked)
        scen_key = str(prov.get("drive_scenario_key") or "")
        scen_name = str(prov.get("drive_scenario_name") or "")
        if isinstance(att_arm, str):
            is_duck_arm = att_arm.startswith("drums12_")
            is_unchanged_arm = att_arm.startswith("drums0_")
            scen_looks_duck = ("duck" in scen_key.lower()) or ("duck" in scen_name.lower())
            if is_duck_arm and scen_name and not scen_looks_duck:
                raise ValueError(
                    f"Swapped input link: duck arm {att_arm!r} linked to non-duck scenario "
                    f"{scen_name!r}"
                )
            if is_unchanged_arm and scen_looks_duck:
                raise ValueError(
                    f"Swapped input link: unchanged arm {att_arm!r} linked to duck scenario "
                    f"{scen_name!r}"
                )

        # 2. Verify saved input_tokens (.npy) directly if linked
        resolved_tokens: np.ndarray | None = None
        tok_rel = prov.get("input_tokens_relpath")
        if tok_rel:
            tok_path = self._resolve_path(str(tok_rel))
            if not tok_path.is_file():
                raise FileNotFoundError(f"Missing linked input_tokens file: {tok_path}")
            if prov.get("input_tokens_file_sha256"):
                actual_tf_sha = sha256_file(tok_path)
                if actual_tf_sha != prov["input_tokens_file_sha256"]:
                    raise ValueError(
                        f"Input tokens file SHA-256 mismatch: {actual_tf_sha} != "
                        f"{prov['input_tokens_file_sha256']}"
                    )
            raw_toks = np.load(tok_path)
            if not np.issubdtype(raw_toks.dtype, np.integer):
                raise ValueError(f"Non-integer input tokens dtype: {raw_toks.dtype}")
            toks_arr = np.asarray(raw_toks, dtype=np.int32)
            if toks_arr.ndim != 2 or toks_arr.shape[1] != 8:
                raise ValueError(f"Unexpected input tokens shape: {toks_arr.shape}")
            if int(toks_arr.min()) < 0 or int(toks_arr.max()) >= 1024:
                raise ValueError("Input tokens out of [0, 1024) codebook range")
            actual_tok_sha = sha256_array(toks_arr)
            if att_gt_sha is not None and actual_tok_sha != att_gt_sha:
                raise ValueError(
                    f"Swapped/corrupt input tokens array: {actual_tok_sha} != "
                    f"attempt guitar_tokens_sha256 {att_gt_sha}"
                )
            resolved_tokens = toks_arr

        # 3. Verify linked Drive scenario, manifest, and ordered Model Send capture WAVs
        stitched_pcm: np.ndarray | None = None
        ordered_caps = prov.get("ordered_model_send_captures") or []
        if prov.get("drive_manifest_relpath") or ordered_caps:
            scen_path = self._resolve_path(str(prov["drive_scenario_relpath"]))
            if not scen_path.is_file():
                raise FileNotFoundError(f"Missing linked Drive scenario: {scen_path}")
            actual_scen_sha = sha256_file(scen_path)
            if actual_scen_sha != prov.get("drive_scenario_sha256"):
                raise ValueError(
                    f"Linked Drive scenario SHA-256 mismatch: {actual_scen_sha} != "
                    f"{prov.get('drive_scenario_sha256')}"
                )

            dm_path = self._resolve_path(str(prov["drive_manifest_relpath"]))
            if not dm_path.is_file():
                raise FileNotFoundError(f"Missing linked Drive manifest: {dm_path}")
            actual_dm_sha = sha256_file(dm_path)
            if actual_dm_sha != prov.get("drive_manifest_sha256"):
                raise ValueError(
                    f"Linked Drive manifest SHA-256 mismatch: {actual_dm_sha} != "
                    f"{prov.get('drive_manifest_sha256')}"
                )
            dm = json.loads(dm_path.read_text(encoding="utf-8"))
            if dm.get("runId") != prov.get("drive_run_id"):
                raise ValueError(
                    f"Linked Drive runId mismatch: {dm.get('runId')} != {prov.get('drive_run_id')}"
                )
            if (dm.get("scenario") or {}).get("sha256") != actual_scen_sha:
                raise ValueError("Linked Drive manifest scenario sha256 != linked scenario file")
            scen_name_dm = (dm.get("scenario") or {}).get("name")
            if prov.get("drive_scenario_name") and scen_name_dm != prov.get("drive_scenario_name"):
                raise ValueError(
                    f"Linked Drive manifest scenario name mismatch: "
                    f"{scen_name_dm} != {prov.get('drive_scenario_name')}"
                )
            if not ordered_caps:
                raise ValueError("Input provenance missing ordered_model_send_captures")

            chunks: list[np.ndarray] = []
            expected_start = 0
            dm_caps = dm.get("captures") or {}
            for cap in ordered_caps:
                cname = str(cap["capture"])
                if cname not in dm_caps:
                    raise ValueError(f"Capture {cname!r} absent from linked Drive manifest")
                cmeta = dm_caps[cname]
                if (
                    int(cap["start_frame"]) != expected_start
                    or int(cmeta["startFrame"]) != expected_start
                ):
                    raise ValueError(f"Non-contiguous capture start_frame for {cname!r}")
                n_frames = int(cap["frames"])
                if int(cmeta["frames"]) != n_frames:
                    raise ValueError(f"Frame count mismatch for capture {cname!r}")
                wav_path = self._resolve_path(str(cap["wav_relpath"]))
                if not wav_path.is_file():
                    raise FileNotFoundError(f"Missing linked Model Send capture WAV: {wav_path}")
                if sha256_file(wav_path) != str(cap["file_sha256"]):
                    raise ValueError(f"Capture WAV file SHA-256 mismatch for {cname!r}")
                stereo, left_b, right_b = _read_drive_float32_stereo_wav(wav_path)
                if stereo.shape != (n_frames, 2):
                    raise ValueError(f"Capture WAV shape mismatch for {cname!r}")
                l_sha = hashlib.sha256(left_b).hexdigest()
                r_sha = hashlib.sha256(right_b).hexdigest()
                if (
                    l_sha != cap["model_left_pcm_sha256"]
                    or l_sha != cmeta["taps"]["model.left"]["pcmSha256"]
                    or r_sha != cap["model_right_pcm_sha256"]
                    or r_sha != cmeta["taps"]["model.right"]["pcmSha256"]
                ):
                    raise ValueError(f"Capture Model Send channel PCM hash mismatch for {cname!r}")
                chunks.append(stereo)
                expected_start += n_frames

            stitched_pcm = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
            actual_pcm_sha = sha256_pcm_48k(stitched_pcm)
            if actual_pcm_sha != prov.get("model_send_pcm_sha256"):
                raise ValueError(
                    f"Stitched Model Send PCM SHA-256 mismatch: {actual_pcm_sha} != "
                    f"{prov.get('model_send_pcm_sha256')}"
                )

        # 4. Cross-check against published study parity_summary.json when present
        parity_path = self.experiments_root / sid / "parity_summary.json"
        if parity_path.is_file() and scen_key:
            ps = json.loads(parity_path.read_text(encoding="utf-8"))
            dr = (ps.get("drive_runs") or {}).get(scen_key)
            if dr is not None:
                if prov.get("drive_run_id") and dr.get("run_id") != prov.get("drive_run_id"):
                    raise ValueError(
                        f"Swapped Drive run_id vs parity_summary: "
                        f"{prov.get('drive_run_id')} != {dr.get('run_id')}"
                    )
                if prov.get("model_send_pcm_sha256") and dr.get("model_pcm_sha256") != prov.get(
                    "model_send_pcm_sha256"
                ):
                    raise ValueError(
                        f"Swapped Model Send PCM hash vs parity_summary for {scen_key!r}"
                    )
            ss = ps.get("spectrostream_checks") or {}
            if att_gt_sha and scen_key in ("unchanged_single", "unchanged_segmented"):
                u_tok_sha = ss.get("unchanged_tokens_sha256")
                if u_tok_sha and att_gt_sha != u_tok_sha:
                    raise ValueError(
                        "Swapped link: unchanged Drive scenario does not match attempt's "
                        "guitar_tokens_sha256"
                    )
            if att_gt_sha and scen_key in ("duck_primary", "duck_shifted"):
                if ss.get("duck_tokens_sha256") and att_gt_sha != ss["duck_tokens_sha256"]:
                    raise ValueError(
                        "Swapped link: duck Drive scenario does not match attempt's "
                        "guitar_tokens_sha256"
                    )

        if resolved_tokens is None and stitched_pcm is None:
            raise ValueError(
                f"Input provenance for {sid}/{tid}/{aid} has neither input_tokens nor captures"
            )

        out: dict[str, Any] = {
            "attempt_key": replay["attempt_key"],
            "study_id": sid,
            "trial_id": tid,
            "attempt_id": aid,
            "arm": att_arm,
            "provenance_source": source,
            "verified": True,
            "guitar_tokens_sha256": att_gt_sha,
            "input_tokens_relpath": tok_rel,
            "drive_scenario_key": scen_key or None,
            "drive_scenario_name": scen_name or None,
            "drive_scenario_relpath": prov.get("drive_scenario_relpath"),
            "drive_manifest_relpath": prov.get("drive_manifest_relpath"),
            "drive_run_id": prov.get("drive_run_id"),
            "model_send_pcm_sha256": prov.get("model_send_pcm_sha256"),
            "model_send_frames": int(stitched_pcm.shape[0]) if stitched_pcm is not None else None,
            "ordered_model_send_captures": ordered_caps,
            "input_provenance": prov,
        }
        if load_arrays:
            out["model_send_pcm"] = stitched_pcm
            out["input_tokens"] = resolved_tokens
        return out
