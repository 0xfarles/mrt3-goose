"""Resumable SQLite store, non-cascading human annotations, M1<->M2 matching, & opaque queue.

Key guarantees (Sections 1, 4, 5 of pilot brief + 0.1.1 follow-up):
1. Resumable cache: each analyzed source stores `(fingerprint_sha, analysis_version)`. Unchanged
   sources are skipped on rerun; modified audio or bumped `analysis_version` invalidates cleanly.
2. Independent structured annotations: human verdicts, 6 separate blind rating fields (`setup_fill`,
   `arrival_rating`, `pocket_change`, `persistence_rating`, `first_audible_change_sec`,
   `listener_confidence`), onset shifts, meter overrides, missed-event pins,relabeled groups, and
   verbatim `raw_rating_json` live in `annotations` with NO foreign-key cascade from `candidates`
   or `source_cache`. Re-running detection preserves 100% of human edits.
3. Strict split isolation: `build_pilot_listening_queue` and `save_listening_queue` assert
   `split == 'train'` on every item so locked holdouts never enter the review queue.
4. Opaque blind queue (`clip_<8hex>` / `exc_<8hex>`): re-shuffles the baseline items plus
   independent continuous excerpts across varied performances (explicitly including clock-rejected
   regions) and a separate blind sample of rejected / provisional-SNR candidates with zero
   prediction or filename leakage in IDs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.transitions.detectors import BoundaryCandidate
from mrt3_goose.transitions.inventory import PerformanceRecord
from mrt3_goose.transitions.timebase import ANALYSIS_VERSION, TARGET_SR_48K, orig_to_seconds


def _np_json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _jdump(payload: Any) -> str:
    return json.dumps(payload, default=_np_json_default)


def make_opaque_queue_id(
    *,
    performance_id: str,
    anchor_orig_sample: int,
    queue_kind: str,
    salt: str = "mrt3_pilot_blind_v011",
) -> str:
    """Build a deterministic opaque ID (`clip_<8hex>` or `exc_<8hex>`) with zero label clues."""
    prefix = "exc" if queue_kind == "random_continuous_excerpt" else "clip"
    digest = hashlib.sha256(
        f"{salt}::{queue_kind}::{performance_id}::{int(anchor_orig_sample)}".encode()
    ).hexdigest()[:8]
    return f"{prefix}_{digest}"


PILOT_GROUPS: tuple[str, ...] = (
    "fill_return",
    "fill_change",
    "change_without_fill",
    "dynamics_and_space",
    "controls",
)

ADDITIVE_ANNOTATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("setup_fill", "TEXT"),
    ("arrival_rating", "TEXT"),
    ("pocket_change", "TEXT"),
    ("persistence_rating", "TEXT"),
    ("first_audible_change_sec", "REAL"),
    ("first_audible_change_rec_sec", "REAL"),
    ("listener_confidence", "TEXT"),
    ("blind_completed", "INTEGER NOT NULL DEFAULT 0"),
    ("raw_rating_json", "TEXT NOT NULL DEFAULT '{}'"),
)


class TransitionPilotStore:
    """SQLite index for resumable M1/M2 transition analysis and persistent human annotations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS performances (
                    performance_id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    band TEXT NOT NULL,
                    era TEXT NOT NULL,
                    show_date TEXT NOT NULL,
                    song TEXT NOT NULL,
                    orig_sr INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_cache (
                    source_id TEXT PRIMARY KEY,
                    performance_id TEXT NOT NULL,
                    source_tier TEXT NOT NULL,
                    fingerprint_sha TEXT NOT NULL,
                    analysis_version TEXT NOT NULL,
                    grid_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS candidates (
                    candidate_id TEXT PRIMARY KEY,
                    performance_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_tier TEXT NOT NULL,
                    split TEXT NOT NULL,
                    orig_sample INTEGER NOT NULL,
                    pilot_group TEXT NOT NULL,
                    priority_score REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cand_perf ON candidates(performance_id, source_tier);

                CREATE TABLE IF NOT EXISTS listening_queue (
                    queue_id TEXT PRIMARY KEY,
                    slot_order INTEGER NOT NULL,
                    queue_kind TEXT NOT NULL,
                    target_group TEXT NOT NULL,
                    performance_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    candidate_id TEXT,
                    anchor_orig_sample INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                -- Intentionally NO foreign key cascade to candidates or source_cache!
                CREATE TABLE IF NOT EXISTS annotations (
                    annotation_key TEXT PRIMARY KEY,
                    performance_id TEXT NOT NULL,
                    anchor_orig_sample INTEGER NOT NULL,
                    orig_sr INTEGER NOT NULL,
                    candidate_id_hint TEXT,
                    queue_id_hint TEXT,
                    verdict TEXT NOT NULL,
                    relabel_group TEXT,
                    relabel_cue TEXT,
                    meter_note TEXT,
                    onset_correction_ms REAL NOT NULL DEFAULT 0.0,
                    adjusted_orig_sample INTEGER NOT NULL,
                    blind_revealed INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    setup_fill TEXT,
                    arrival_rating TEXT,
                    pocket_change TEXT,
                    persistence_rating TEXT,
                    first_audible_change_sec REAL,
                    first_audible_change_rec_sec REAL,
                    listener_confidence TEXT,
                    blind_completed INTEGER NOT NULL DEFAULT 0,
                    raw_rating_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_ann_perf ON annotations(performance_id);
                """
            )
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(annotations)").fetchall()
            }
            for col_name, col_type in ADDITIVE_ANNOTATION_COLUMNS:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE annotations ADD COLUMN {col_name} {col_type}")

    def upsert_performance(self, perf: PerformanceRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO performances (
                    performance_id, split, band, era, show_date,
                    song, orig_sr, duration_sec, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(performance_id) DO UPDATE SET
                    split=excluded.split,
                    band=excluded.band,
                    era=excluded.era,
                    show_date=excluded.show_date,
                    song=excluded.song,
                    orig_sr=excluded.orig_sr,
                    duration_sec=excluded.duration_sec,
                    payload_json=excluded.payload_json
                """,
                (
                    perf.performance_id,
                    perf.split,
                    perf.band,
                    perf.era,
                    perf.show_date,
                    perf.song,
                    perf.orig_sr,
                    perf.duration_sec,
                    _jdump(perf.to_dict()),
                ),
            )

    def is_source_cached(
        self,
        source_id: str,
        fingerprint_sha: str,
        analysis_version: str = ANALYSIS_VERSION,
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT fingerprint_sha, analysis_version FROM source_cache WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            if row is None:
                return False
            return str(row["fingerprint_sha"]) == str(fingerprint_sha) and str(
                row["analysis_version"]
            ) == str(analysis_version)

    def save_source_analysis(
        self,
        *,
        source_id: str,
        performance_id: str,
        source_tier: str,
        fingerprint_sha: str,
        grid_dict: dict[str, Any],
        stats_dict: dict[str, Any],
        candidates: list[BoundaryCandidate],
        analysis_version: str = ANALYSIS_VERSION,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO source_cache (
                    source_id, performance_id, source_tier, fingerprint_sha,
                    analysis_version, grid_json, stats_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    performance_id=excluded.performance_id,
                    source_tier=excluded.source_tier,
                    fingerprint_sha=excluded.fingerprint_sha,
                    analysis_version=excluded.analysis_version,
                    grid_json=excluded.grid_json,
                    stats_json=excluded.stats_json,
                    updated_at=excluded.updated_at
                """,
                (
                    source_id,
                    performance_id,
                    source_tier,
                    fingerprint_sha,
                    analysis_version,
                    _jdump(grid_dict),
                    _jdump(stats_dict),
                    now,
                ),
            )
            conn.execute("DELETE FROM candidates WHERE source_id = ?", (source_id,))
            for c in candidates:
                conn.execute(
                    """
                    INSERT INTO candidates (
                        candidate_id, performance_id, source_id, source_tier,
                        split, orig_sample, pilot_group, priority_score, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.candidate_id,
                        c.performance_id,
                        c.source_id,
                        c.source_tier,
                        c.split,
                        int(c.grid_t_star["orig_sample"]),
                        c.pilot_group,
                        float(c.priority_score),
                        _jdump(c.to_dict()),
                    ),
                )

    def load_candidates(
        self,
        *,
        performance_ids: list[str] | None = None,
        source_tiers: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if performance_ids:
            placeholders = ",".join("?" for _ in performance_ids)
            clauses.append(f"performance_id IN ({placeholders})")
            params.extend(performance_ids)
        if source_tiers:
            placeholders = ",".join("?" for _ in source_tiers)
            clauses.append(f"source_tier IN ({placeholders})")
            params.extend(source_tiers)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT payload_json FROM candidates {where} ORDER BY performance_id, orig_sample"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def update_candidate_payload(self, candidate_id: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE candidates SET payload_json = ? WHERE candidate_id = ?",
                (_jdump(payload), candidate_id),
            )

    def load_source_grid(self, source_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT grid_json FROM source_cache WHERE source_id = ?", (source_id,)
            ).fetchone()
        return json.loads(row["grid_json"]) if row is not None else None

    def load_source_stats(self, performance_ids: list[str] | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if performance_ids:
                ph = ",".join("?" for _ in performance_ids)
                sql_q = (
                    f"SELECT source_id, performance_id, source_tier, stats_json "
                    f"FROM source_cache WHERE performance_id IN ({ph})"
                )
                rows = conn.execute(sql_q, performance_ids).fetchall()
            else:
                rows = conn.execute(
                    "SELECT source_id, performance_id, source_tier, stats_json FROM source_cache"
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = json.loads(r["stats_json"])
            d["source_id"] = r["source_id"]
            d["performance_id"] = r["performance_id"]
            d["source_tier"] = r["source_tier"]
            out.append(d)
        return out

    def load_performance(self, performance_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM performances WHERE performance_id = ?",
                (performance_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def save_listening_queue(self, items: list[dict[str, Any]]) -> None:
        for it in items:
            assert it.get("split") == "train", (
                f"Holdout leakage blocked in listening queue: "
                f"{it.get('performance_id')} split={it.get('split')}"
            )
            qid = str(it["queue_id"])
            for leaked in PILOT_GROUPS:
                assert leaked not in qid, f"Queue ID leaked predicted class '{leaked}': {qid}"
        with self._connect() as conn:
            conn.execute("DELETE FROM listening_queue")
            for idx, it in enumerate(items):
                it_copy = {**it, "slot_order": idx}
                conn.execute(
                    """
                    INSERT INTO listening_queue (
                        queue_id, slot_order, queue_kind, target_group,
                        performance_id, source_id, candidate_id, anchor_orig_sample, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(it["queue_id"]),
                        idx,
                        str(it["queue_kind"]),
                        str(it["target_group"]),
                        str(it["performance_id"]),
                        str(it["source_id"]),
                        it.get("candidate_id"),
                        int(it["anchor_orig_sample"]),
                        _jdump(it_copy),
                    ),
                )

    def load_listening_queue(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT slot_order, payload_json FROM listening_queue ORDER BY slot_order ASC"
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            it = json.loads(r["payload_json"])
            it["slot_order"] = int(r["slot_order"])
            items.append(it)
        anns = self.list_annotations()
        for it in items:
            it["matched_annotations"] = self.match_annotations_for_event(
                performance_id=it["performance_id"],
                anchor_orig_sample=int(it["anchor_orig_sample"]),
                orig_sr=int(it["orig_sr"]),
                window_span_orig=it.get("excerpt_span_orig"),
                queue_id=str(it["queue_id"]),
                all_annotations=anns,
            )
        return items

    @staticmethod
    def build_annotation_key(
        performance_id: str,
        anchor_orig_sample: int,
        orig_sr: int,
        *,
        is_missed_pin: bool = False,
    ) -> str:
        bucket = int(round(anchor_orig_sample / max(1.0, 0.5 * orig_sr)))
        prefix = "miss" if is_missed_pin else "evt"
        return f"{prefix}::{performance_id}::halfsec_{bucket}"

    def save_annotation(
        self,
        *,
        performance_id: str,
        anchor_orig_sample: int,
        orig_sr: int,
        verdict: str,
        relabel_group: str | None = None,
        relabel_cue: str | None = None,
        meter_note: str | None = None,
        onset_correction_ms: float = 0.0,
        blind_revealed: bool = False,
        notes: str = "",
        candidate_id_hint: str | None = None,
        queue_id_hint: str | None = None,
        annotation_key: str | None = None,
        setup_fill: str | None = None,
        arrival_rating: str | None = None,
        pocket_change: str | None = None,
        persistence_rating: str | None = None,
        first_audible_change_sec: float | None = None,
        first_audible_change_rec_sec: float | None = None,
        listener_confidence: str | None = None,
        blind_completed: bool | None = None,
        raw_rating: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert verdict in ("accept", "reject", "uncertain", "missed_event", "excerpt_completed"), (
            f"Unsupported verdict: {verdict}"
        )
        is_miss = verdict == "missed_event"
        key = annotation_key or self.build_annotation_key(
            performance_id, anchor_orig_sample, orig_sr, is_missed_pin=is_miss
        )
        shift_orig = int(round((float(onset_correction_ms) / 1000.0) * orig_sr))
        adj_orig = max(0, int(anchor_orig_sample) + shift_orig)
        done_flag = (
            bool(blind_completed)
            if blind_completed is not None
            else (verdict in ("accept", "reject", "uncertain", "excerpt_completed"))
        )
        raw_json_str = _jdump(raw_rating or {})
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at, blind_completed, raw_rating_json "
                "FROM annotations WHERE annotation_key = ?",
                (key,),
            ).fetchone()
            created = float(existing["created_at"]) if existing is not None else now
            if existing is not None and int(existing["blind_completed"] or 0) == 1:
                done_flag = True
            if raw_rating is None and existing is not None and existing["raw_rating_json"]:
                raw_json_str = str(existing["raw_rating_json"])
            conn.execute(
                """
                INSERT INTO annotations (
                    annotation_key, performance_id, anchor_orig_sample, orig_sr,
                    candidate_id_hint, queue_id_hint, verdict, relabel_group, relabel_cue,
                    meter_note, onset_correction_ms, adjusted_orig_sample, blind_revealed,
                    notes, created_at, updated_at,
                    setup_fill, arrival_rating, pocket_change, persistence_rating,
                    first_audible_change_sec, first_audible_change_rec_sec,
                    listener_confidence, blind_completed, raw_rating_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(annotation_key) DO UPDATE SET
                    anchor_orig_sample=excluded.anchor_orig_sample,
                    candidate_id_hint=COALESCE(
                        excluded.candidate_id_hint, annotations.candidate_id_hint
                    ),
                    queue_id_hint=COALESCE(excluded.queue_id_hint, annotations.queue_id_hint),
                    verdict=excluded.verdict,
                    relabel_group=COALESCE(excluded.relabel_group, annotations.relabel_group),
                    relabel_cue=COALESCE(excluded.relabel_cue, annotations.relabel_cue),
                    meter_note=COALESCE(excluded.meter_note, annotations.meter_note),
                    onset_correction_ms=excluded.onset_correction_ms,
                    adjusted_orig_sample=excluded.adjusted_orig_sample,
                    blind_revealed=excluded.blind_revealed,
                    notes=excluded.notes,
                    updated_at=excluded.updated_at,
                    setup_fill=COALESCE(excluded.setup_fill, annotations.setup_fill),
                    arrival_rating=COALESCE(excluded.arrival_rating, annotations.arrival_rating),
                    pocket_change=COALESCE(excluded.pocket_change, annotations.pocket_change),
                    persistence_rating=COALESCE(
                        excluded.persistence_rating, annotations.persistence_rating
                    ),
                    first_audible_change_sec=COALESCE(
                        excluded.first_audible_change_sec, annotations.first_audible_change_sec
                    ),
                    first_audible_change_rec_sec=COALESCE(
                        excluded.first_audible_change_rec_sec,
                        annotations.first_audible_change_rec_sec
                    ),
                    listener_confidence=COALESCE(
                        excluded.listener_confidence, annotations.listener_confidence
                    ),
                    blind_completed=MAX(annotations.blind_completed, excluded.blind_completed),
                    raw_rating_json=excluded.raw_rating_json
                """,
                (
                    key,
                    performance_id,
                    int(anchor_orig_sample),
                    int(orig_sr),
                    candidate_id_hint,
                    queue_id_hint,
                    verdict,
                    relabel_group,
                    relabel_cue,
                    meter_note,
                    round(float(onset_correction_ms), 2),
                    adj_orig,
                    1 if blind_revealed else 0,
                    notes,
                    created,
                    now,
                    setup_fill,
                    arrival_rating,
                    pocket_change,
                    persistence_rating,
                    (
                        round(float(first_audible_change_sec), 3)
                        if first_audible_change_sec is not None
                        else None
                    ),
                    (
                        round(float(first_audible_change_rec_sec), 3)
                        if first_audible_change_rec_sec is not None
                        else None
                    ),
                    listener_confidence,
                    1 if done_flag else 0,
                    raw_json_str,
                ),
            )
            row = conn.execute(
                "SELECT * FROM annotations WHERE annotation_key = ?", (key,)
            ).fetchone()
        return dict(row)

    def list_annotations(self, performance_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if performance_id:
                rows = conn.execute(
                    "SELECT * FROM annotations WHERE performance_id = ? "
                    "ORDER BY anchor_orig_sample",
                    (performance_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM annotations ORDER BY performance_id, anchor_orig_sample"
                ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def match_annotations_for_event(
        *,
        performance_id: str,
        anchor_orig_sample: int,
        orig_sr: int,
        window_span_orig: list[int] | None = None,
        queue_id: str | None = None,
        all_annotations: list[dict[str, Any]],
        tol_sec: float = 2.0,
    ) -> list[dict[str, Any]]:
        tol_samples = int(round(tol_sec * orig_sr))
        out: list[dict[str, Any]] = []
        for a in all_annotations:
            if queue_id is not None and a.get("queue_id_hint") == queue_id:
                out.append(a)
                continue
            if a["performance_id"] != performance_id:
                continue
            s_ann = int(a["anchor_orig_sample"])
            if window_span_orig is not None and len(window_span_orig) == 2:
                if window_span_orig[0] <= s_ann <= window_span_orig[1]:
                    out.append(a)
                    continue
            if abs(s_ann - anchor_orig_sample) <= tol_samples:
                out.append(a)
        return out


def match_m2_against_m1_and_plan_m3(
    *,
    perf: PerformanceRecord,
    m1_slice_cands: list[dict[str, Any]],
    m1_full_stem_cands: list[dict[str, Any]],
    m2_mix_cands: list[dict[str, Any]],
    full_vocal_48k: np.ndarray | None = None,
) -> dict[str, Any]:
    """Cross-match M2 full-mix detections against M1 slice stems & full-track stem ground truth."""
    tol_orig = int(round(2.4 * perf.orig_sr))
    slice_intervals = [
        (s.orig_start_sample, s.orig_end_sample, s.source_id, s.qa_bucket) for s in perf.slice_stems
    ]
    dropped_intervals = [
        (
            int(round(d["start_sample_48k"] * perf.orig_sr / float(TARGET_SR_48K))),
            int(round(d["end_sample_48k"] * perf.orig_sr / float(TARGET_SR_48K))),
            str(d["slice_id"]),
            str(d.get("bucket", "dropped")),
        )
        for d in perf.dropped_qa_slices
    ]

    matched_in_m1 = 0
    unmatched_inside_slice = 0
    lost_in_gaps: list[dict[str, Any]] = []
    lost_in_dropped_qa: list[dict[str, Any]] = []

    # Ground-truth audit against full-track stems (`Shelter In Place` & `Fifth of Beethoven`)
    has_full_gt = len(m1_full_stem_cands) > 0 or full_vocal_48k is not None
    gt_verified_count = 0
    gt_vocal_active_misleading = 0
    gt_unconfirmed_on_stems = 0

    for m2 in m2_mix_cands:
        if m2["pilot_group"] == "controls":
            continue
        t_orig = int(m2["grid_t_star"]["orig_sample"])
        t_48k = int(m2["grid_t_star"]["sample_48k"])
        t_sec = orig_to_seconds(t_orig, perf.orig_sr)

        # 1. Check match against M1 slice candidates
        near_m1 = [
            c
            for c in m1_slice_cands
            if abs(int(c["grid_t_star"]["orig_sample"]) - t_orig) <= tol_orig
        ]
        in_slice = next(
            (sid for s0, s1, sid, _ in slice_intervals if s0 <= t_orig <= s1),
            None,
        )
        in_dropped = next(
            ((sid, bkt) for s0, s1, sid, bkt in dropped_intervals if s0 <= t_orig <= s1),
            None,
        )

        # 2. Check full-track stem GT when available (200 ms frame RMS > -30 dBFS per slicer.py)
        vocal_active_at_t = False
        if full_vocal_48k is not None:
            v_lo = max(0, t_48k - 2 * TARGET_SR_48K)
            v_hi = min(len(full_vocal_48k), t_48k + 3 * TARGET_SR_48K)
            blk = TARGET_SR_48K // 5  # 200 ms = 9600 samples
            n_blk = (v_hi - v_lo) // blk
            if n_blk > 0:
                v_seg = full_vocal_48k[v_lo : v_lo + n_blk * blk].reshape(n_blk, blk, 2)
                v_dbs = 10.0 * np.log10(np.mean(v_seg.astype(np.float64) ** 2, axis=(1, 2)) + 1e-12)
                vocal_active_at_t = bool(float(np.max(v_dbs)) > -30.0)

        stem_gt_events = [c for c in m1_slice_cands if c["pilot_group"] != "controls"] + [
            c
            for c in m1_full_stem_cands
            if c["pilot_group"] != "controls"
            or c["inferred_outcomes"].get("fill_present")
            or c["inferred_outcomes"].get("sustained_feel_changed")
        ]
        near_full_gt = [
            c
            for c in stem_gt_events
            if abs(int(c["grid_t_star"]["orig_sample"]) - t_orig) <= tol_orig
        ]
        if has_full_gt:
            if vocal_active_at_t:
                gt_vocal_active_misleading += 1
            elif near_full_gt:
                gt_verified_count += 1
            else:
                gt_unconfirmed_on_stems += 1

        match_meta: dict[str, Any] = {
            "provisional_mix_only": True,
            "inside_m1_slice_id": in_slice,
            "matched_m1_candidate_id": near_m1[0]["candidate_id"] if near_m1 else None,
            "inside_dropped_qa_slice": in_dropped[0] if in_dropped else None,
            "dropped_qa_bucket": in_dropped[1] if in_dropped else None,
            "full_stem_gt_available": has_full_gt,
            "full_stem_vocal_active_above_m30db": vocal_active_at_t if has_full_gt else None,
            "full_stem_confirmed": bool(near_full_gt) if has_full_gt else None,
        }
        m2["m2_match_info"] = match_meta

        if near_m1:
            matched_in_m1 += 1
        elif in_slice is not None:
            unmatched_inside_slice += 1
        elif in_dropped is not None:
            lost_in_dropped_qa.append(
                {
                    "candidate_id": m2["candidate_id"],
                    "seconds": round(t_sec, 2),
                    "pilot_group": m2["pilot_group"],
                    "delta_mix_db": m2["recorded_observations"]["delta_level_db"],
                    "dropped_slice_id": in_dropped[0],
                    "dropped_bucket": in_dropped[1],
                }
            )
        else:
            first_s0 = slice_intervals[0][0] if slice_intervals else perf.orig_total_samples
            last_s1 = slice_intervals[-1][1] if slice_intervals else 0
            loc_tag = (
                "before_first_slice_vocal_intro_verse"
                if t_orig < first_s0
                else (
                    "after_last_slice_outro"
                    if t_orig > last_s1
                    else "between_slices_vocal_return_or_short_gap"
                )
            )
            lost_in_gaps.append(
                {
                    "candidate_id": m2["candidate_id"],
                    "orig_sample": t_orig,
                    "seconds": round(t_sec, 2),
                    "pilot_group": m2["pilot_group"],
                    "provisional_cue": m2["inferred_outcomes"]["provisional_fable_cue"],
                    "gradual_build": m2["inferred_outcomes"]["gradual_build"],
                    "delta_mix_db": m2["recorded_observations"]["delta_level_db"],
                    "gap_location": loc_tag,
                    "known_vocal_overlap": True
                    if (not has_full_gt or vocal_active_at_t)
                    else False,
                }
            )

    m3_intervals: list[dict[str, Any]] = []
    for item in lost_in_dropped_qa:
        m3_intervals.append(
            {
                "performance_id": perf.performance_id,
                "center_sec": item["seconds"],
                "proposed_window_sec": [
                    max(0.0, round(item["seconds"] - 45.0, 1)),
                    min(perf.duration_sec, round(item["seconds"] + 30.0, 1)),
                ],
                "reason": (
                    f"Event ({item['pilot_group']}, Δ={item['delta_mix_db']:+.1f} dB) "
                    f"inside {item['dropped_bucket']} slice {item['dropped_slice_id']}"
                ),
                "touches_vocal_exclusion": False,
                "recommended_action": (
                    "Window-level bleed check outside worst-5s window "
                    "(0 GPU demix if yellow FLAC retained, ~75s demix if red)"
                ),
            }
        )
    for item in lost_in_gaps:
        if item["gradual_build"] is not None or abs(float(item["delta_mix_db"])) >= 3.5:
            m3_intervals.append(
                {
                    "performance_id": perf.performance_id,
                    "center_sec": item["seconds"],
                    "proposed_window_sec": [
                        max(0.0, round(item["seconds"] - 60.0, 1)),
                        min(perf.duration_sec, round(item["seconds"] + 30.0, 1)),
                    ],
                    "reason": (
                        f"Provisional mix {item['pilot_group']} "
                        f"(Δ={item['delta_mix_db']:+.1f} dB) in {item['gap_location']}"
                    ),
                    "touches_vocal_exclusion": bool(item["known_vocal_overlap"]),
                    "recommended_action": (
                        "Hold vocal exclusions intact; verify instrumental stretch >=40s "
                        "exists before any M3 targeted demix"
                    ),
                }
            )

    non_ctrl_m2 = sum(1 for c in m2_mix_cands if c["pilot_group"] != "controls")
    gt_summary = (
        {
            "m2_non_control_events": non_ctrl_m2,
            "confirmed_on_full_track_stems": gt_verified_count,
            "misleading_due_to_active_vocals_gt_m30db": gt_vocal_active_misleading,
            "misleading_or_unconfirmed_on_accomp_stems": gt_unconfirmed_on_stems,
            "misleading_share": round(
                (gt_vocal_active_misleading + gt_unconfirmed_on_stems) / float(max(1, non_ctrl_m2)),
                4,
            ),
        }
        if has_full_gt
        else None
    )

    return {
        "performance_id": perf.performance_id,
        "m2_non_control_total": non_ctrl_m2,
        "matched_m1_slice_events": matched_in_m1,
        "mix_only_inside_slice_unconfirmed": unmatched_inside_slice,
        "lost_in_dropped_qa_count": len(lost_in_dropped_qa),
        "lost_outside_slices_count": len(lost_in_gaps),
        "vocal_exclusion_overlap_count": sum(1 for x in lost_in_gaps if x["known_vocal_overlap"]),
        "full_track_stem_ground_truth_audit": gt_summary,
        "m3_candidate_intervals": m3_intervals[:8],
    }


def build_pilot_listening_queue(
    *,
    performances: list[PerformanceRecord],
    m1_candidates: list[dict[str, Any]],
    m2_candidates: list[dict[str, Any]],
    grids_by_source: dict[str, dict[str, Any]],
    target_per_group: int = 4,
    num_random_excerpts: int | None = None,
    num_rejected_and_snr_sample: int = 6,
    seed: int = 20270101,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build opaque blind queue: curated ~18-20 clips + rejected/SNR sample + varied excerpts.

    Guarantees (0.1.1 follow-up Points 1, 3, 5):
    - Every item gets an opaque `queue_id` (`clip_<8hex>` / `exc_<8hex>`) with zero prediction,
      filename, or group clues, and all clip strata are shuffled together in a fresh blind order.
    - Keeps a separate internal `audit_stratum` (`curated_primary`, `rejected_or_snr_sample`,
      `continuous_miss_excerpt`) so post-rating precision, rejection false-negatives, and SNR
      sub-rules (`template_only`, `joint/broadband`, `borderline`, `high_score_false_alarm`) can
      be evaluated without tuning and validating on the same 4 baseline clips.
    - Independently samples continuous excerpts across varied performances (1 per available train
      performance by default), explicitly including regions rejected for clock uncertainty, and
      attaches hidden `excerpt_machine_detections` revealed only after blind pinning completes.
    """
    train_perf_map = {p.performance_id: p for p in performances if p.split == "train"}
    assert len(train_perf_map) > 0, "No training performances available for pilot queue"

    pool_m1 = [
        c
        for c in m1_candidates
        if c["split"] == "train"
        and c["performance_id"] in train_perf_map
        and c["source_tier"] == "M1_slice_stems"
    ]
    m1_slice_keys = {
        (c["performance_id"], int(round(c["grid_t_star"]["seconds"] / 2.0))) for c in pool_m1
    }
    for c in m1_candidates:
        if (
            c["split"] == "train"
            and c["performance_id"] in train_perf_map
            and c["source_tier"] == "M1_full_stems"
        ):
            k = (c["performance_id"], int(round(c["grid_t_star"]["seconds"] / 2.0)))
            if k not in m1_slice_keys:
                pool_m1.append(c)

    pool_m2_ctrls = [
        c
        for c in m2_candidates
        if c["split"] == "train"
        and c["performance_id"] in train_perf_map
        and (
            c["pilot_group"] == "controls"
            or c.get("m2_match_info", {}).get("full_stem_vocal_active_above_m30db")
        )
    ]

    curated_items: list[dict[str, Any]] = []
    used_cand_ids: set[str] = set()
    used_opaque_ids: set[str] = set()
    group_counts: dict[str, int] = {}
    coverage_gaps: dict[str, str] = {}

    def _make_clip_entry(
        cand: dict[str, Any],
        *,
        target_group: str,
        audit_stratum: str,
        diagnostic_reason: str | None = None,
    ) -> dict[str, Any]:
        perf = train_perf_map[cand["performance_id"]]
        anchor_orig = int(cand["grid_t_star"]["orig_sample"])
        oid = make_opaque_queue_id(
            performance_id=perf.performance_id,
            anchor_orig_sample=anchor_orig,
            queue_kind="curated_candidate",
        )
        salt_try = 0
        while oid in used_opaque_ids:
            salt_try += 1
            oid = make_opaque_queue_id(
                performance_id=perf.performance_id,
                anchor_orig_sample=anchor_orig + salt_try,
                queue_kind="curated_candidate",
                salt=f"mrt3_pilot_blind_v011_{salt_try}",
            )
        used_opaque_ids.add(oid)
        return {
            "queue_id": oid,
            "opaque_id": oid,
            "queue_kind": "curated_candidate",
            "audit_stratum": audit_stratum,
            "diagnostic_reason": diagnostic_reason,
            "target_group": target_group,
            "split": perf.split,
            "performance_id": perf.performance_id,
            "band": perf.band,
            "era": perf.era,
            "show_date": perf.show_date,
            "song": perf.song,
            "orig_sr": perf.orig_sr,
            "source_id": cand["source_id"],
            "source_tier": cand["source_tier"],
            "candidate_id": cand["candidate_id"],
            "anchor_orig_sample": anchor_orig,
            "anchor_seconds": float(cand["grid_t_star"]["seconds"]),
            "bar_index": int(cand["bar_index"]),
            "bpm_local": float(cand["bpm_local"]),
            "candidate": cand,
        }

    # 1. Primary curated 5-group pool (preserves the 18 baseline clips)
    for g_idx, grp in enumerate(PILOT_GROUPS):
        grp_pool = [
            c
            for c in pool_m1
            if c["pilot_group"] == grp
            and c["candidate_id"] not in used_cand_ids
            and (
                grp == "controls"
                or (
                    c["qa_and_window_eligibility"]["away_from_5s_slice_edge"]
                    and not c["inferred_outcomes"].get("uncertain_feel_case")
                    and not c["inferred_outcomes"].get("high_score_false_alarm")
                )
            )
        ]
        if grp == "controls":
            grp_pool = [
                c
                for c in grp_pool
                if not c["inferred_outcomes"].get("uncertain_feel_case")
                and not c["inferred_outcomes"].get("high_score_false_alarm")
            ]
            if pool_m2_ctrls:
                grp_pool.extend(pool_m2_ctrls[:2])

        grp_pool.sort(key=lambda x: (-float(x["priority_score"]), x["candidate_id"]))
        by_perf: dict[str, list[dict[str, Any]]] = {}
        for c in grp_pool:
            by_perf.setdefault(c["performance_id"], []).append(c)

        picked: list[dict[str, Any]] = []
        base_keys = sorted(by_perf.keys())
        rot = (g_idx * 2) % len(base_keys) if base_keys else 0
        perf_keys = base_keys[rot:] + base_keys[:rot]
        while len(picked) < target_per_group and any(by_perf.values()):
            progressed = False
            for pk in perf_keys:
                if len(picked) >= target_per_group:
                    break
                while by_perf[pk]:
                    cand = by_perf[pk].pop(0)
                    cand_sec = float(cand["grid_t_star"]["seconds"])
                    too_close_picked = any(
                        p["performance_id"] == cand["performance_id"]
                        and abs(float(p["grid_t_star"]["seconds"]) - cand_sec) < 15.0
                        for p in picked
                    )
                    too_close_global = any(
                        q["performance_id"] == cand["performance_id"]
                        and abs(float(q["anchor_seconds"]) - cand_sec) < 15.0
                        for q in curated_items
                    )
                    if not too_close_picked and not too_close_global:
                        picked.append(cand)
                        used_cand_ids.add(cand["candidate_id"])
                        progressed = True
                        break
            if not progressed:
                break

        group_counts[grp] = len(picked)
        if len(picked) < target_per_group:
            coverage_gaps[grp] = (
                f"Found {len(picked)}/{target_per_group} distinct examples in pilot subset "
                f"(scarce category in 6-track sample)."
            )
        for cand in picked:
            curated_items.append(
                _make_clip_entry(cand, target_group=grp, audit_stratum="curated_primary")
            )

    # 2. Separate sample of rejected candidates & provisional-SNR contrast clips (Points 3 & 5)
    # Drawn ONLY from unused M1 slice candidates >= 12s away from existing picks so tuning and
    # validation do not share the same 4 clips.
    rejected_and_snr_items: list[dict[str, Any]] = []
    slice_only_unused = [
        c
        for c in pool_m1
        if c["source_tier"] == "M1_slice_stems" and c["candidate_id"] not in used_cand_ids
    ]

    diagnostic_buckets: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "rejected_clock_high_snr_change",
            sorted(
                [
                    c
                    for c in slice_only_unused
                    if c["pilot_group"] in ("change_without_fill", "fill_change")
                    and not c["qa_and_window_eligibility"]["clock_reliable_4_4"]
                ],
                key=lambda x: -float(x["inferred_outcomes"].get("feel_change_snr", 0.0)),
            ),
        ),
        (
            "rejected_context_short_pre_bars",
            sorted(
                [
                    c
                    for c in slice_only_unused
                    if c["pilot_group"] in ("change_without_fill", "fill_change", "fill_return")
                    and c["qa_and_window_eligibility"]["clock_reliable_4_4"]
                    and not c["qa_and_window_eligibility"]["has_realistic_pre_context"]
                ],
                key=lambda x: -float(x["priority_score"]),
            ),
        ),
        (
            "provisional_template_only_low_snr",
            sorted(
                [
                    c
                    for c in slice_only_unused
                    if c["inferred_outcomes"].get("provisional_feel_subbucket")
                    == "template_only_low_snr"
                ],
                key=lambda x: float(x["inferred_outcomes"].get("feel_change_snr", 9.0)),
            ),
        ),
        (
            "provisional_borderline_snr_1p05_1p22",
            sorted(
                [
                    c
                    for c in slice_only_unused
                    if c["inferred_outcomes"].get("provisional_feel_subbucket")
                    == "borderline_snr_1p05_1p22"
                    and c["qa_and_window_eligibility"]["away_from_5s_slice_edge"]
                ],
                key=lambda x: -float(x["inferred_outcomes"].get("feel_change_snr", 0.0)),
            ),
        ),
        (
            "provisional_high_score_false_alarm",
            sorted(
                [
                    c
                    for c in slice_only_unused
                    if c["inferred_outcomes"].get("provisional_feel_subbucket")
                    == "high_score_false_alarm"
                    and c["qa_and_window_eligibility"]["away_from_5s_slice_edge"]
                ],
                key=lambda x: -float(x["inferred_outcomes"].get("feel_change_snr", 0.0)),
            ),
        ),
        (
            "rejected_clock_fill_or_dynamics",
            sorted(
                [
                    c
                    for c in slice_only_unused
                    if c["pilot_group"] in ("fill_return", "dynamics_and_space")
                    and not c["qa_and_window_eligibility"]["clock_reliable_4_4"]
                    and c["qa_and_window_eligibility"]["away_from_5s_slice_edge"]
                ],
                key=lambda x: -float(x["priority_score"]),
            ),
        ),
    ]

    for diag_tag, b_list in diagnostic_buckets:
        if len(rejected_and_snr_items) >= num_rejected_and_snr_sample:
            break
        for cand in b_list:
            if cand["candidate_id"] in used_cand_ids:
                continue
            cand_sec = float(cand["grid_t_star"]["seconds"])
            too_close = any(
                q["performance_id"] == cand["performance_id"]
                and abs(float(q["anchor_seconds"]) - cand_sec) < 12.0
                for q in (curated_items + rejected_and_snr_items)
            )
            if not too_close:
                used_cand_ids.add(cand["candidate_id"])
                rejected_and_snr_items.append(
                    _make_clip_entry(
                        cand,
                        target_group=cand["pilot_group"],
                        audit_stratum="rejected_or_snr_sample",
                        diagnostic_reason=diag_tag,
                    )
                )
                break

    # Shuffle ALL single-clip items (`curated_primary` + `rejected_or_snr_sample`) together
    # under opaque IDs so listener cannot distinguish group, SNR rule, or rejected status!
    rng = np.random.default_rng(seed)
    all_clips = curated_items + rejected_and_snr_items
    perm = rng.permutation(len(all_clips)).tolist() if all_clips else []
    shuffled_clips = [all_clips[i] for i in perm]

    # 3. Independently chosen continuous excerpts across varied performances (Point 3),
    # explicitly including regions rejected for clock uncertainty!
    target_excerpts = (
        int(num_random_excerpts)
        if num_random_excerpts is not None
        else max(4, min(6, len(train_perf_map)))
    )
    random_excerpts: list[dict[str, Any]] = []
    perf_order = sorted(train_perf_map.values(), key=lambda p: p.performance_id)
    rng.shuffle(perf_order)  # type: ignore[arg-type]

    # Alternate selecting clock-rejected regions (`want_clock_rejected=True`) and accepted regions
    # across distinct performances so at least half cover clock-uncertainty-rejected regions!
    for p_idx, perf in enumerate(perf_order):
        if len(random_excerpts) >= target_excerpts:
            break
        want_clock_rej = p_idx % 2 == 0
        cand_slices = [
            (sl, grids_by_source[sl.source_id])
            for sl in perf.slice_stems
            if sl.duration_sec >= 36.0 and sl.source_id in grids_by_source
        ]
        if not cand_slices:
            continue
        rng.shuffle(cand_slices)  # type: ignore[arg-type]

        chosen_tuple: tuple[Any, dict[str, Any], int, str] | None = None
        for prefer_rej in [want_clock_rej, not want_clock_rej]:
            for sl, gdict in cand_slices:
                bars = gdict.get("bars", [])
                if len(bars) < 14:
                    continue
                interior = list(range(2, len(bars) - 10))
                rng.shuffle(interior)
                for b_i in interior:
                    seg_bars = bars[b_i : min(len(bars), b_i + 10)]
                    rej_share = sum(
                        1 for br in seg_bars if not br.get("reliable_for_countdown", True)
                    ) / float(max(1, len(seg_bars)))
                    is_rej_region = rej_share >= 0.50
                    if is_rej_region == prefer_rej:
                        dom_status = max(
                            {str(br.get("meter_status", "unknown")) for br in seg_bars},
                            key=lambda s: sum(1 for br in seg_bars if br.get("meter_status") == s),
                        )
                        region_kind = (
                            f"clock_rejected__{dom_status}"
                            if is_rej_region
                            else "clock_accepted_stable_4_4"
                        )
                        chosen_tuple = (sl, gdict, b_i, region_kind)
                        break
                if chosen_tuple is not None:
                    break
            if chosen_tuple is not None:
                break

        if chosen_tuple is None:
            continue
        sl, gdict, chosen_bar, region_kind = chosen_tuple
        bars = gdict["bars"]
        b_start = bars[chosen_bar]
        b_end = bars[min(len(bars) - 1, chosen_bar + 10)]
        s0_orig = int(b_start["start_tp"]["orig_sample"])
        s1_orig = int(b_end["end_tp"]["orig_sample"])
        oid = make_opaque_queue_id(
            performance_id=perf.performance_id,
            anchor_orig_sample=s0_orig,
            queue_kind="random_continuous_excerpt",
        )
        used_opaque_ids.add(oid)

        # Attach overlapping machine detections inside `[s0_orig, s1_orig]` (kept hidden on server
        # until user completes blind marking of the excerpt!)
        overlapping_dets = [
            {
                "candidate_id": c["candidate_id"],
                "pilot_group": c["pilot_group"],
                "seconds_in_recording": c["grid_t_star"]["seconds"],
                "seconds_in_excerpt": round(
                    float(c["grid_t_star"]["seconds"]) - float(b_start["start_tp"]["seconds"]), 2
                ),
                "provisional_fable_cue": c["inferred_outcomes"]["provisional_fable_cue"],
                "feel_change_snr": c["inferred_outcomes"]["feel_change_snr"],
                "provisional_feel_subbucket": c["inferred_outcomes"].get(
                    "provisional_feel_subbucket"
                ),
                "clock_reliable_4_4": c["qa_and_window_eligibility"]["clock_reliable_4_4"],
            }
            for c in pool_m1
            if c["source_id"] == sl.source_id
            and c["pilot_group"] != "controls"
            and s0_orig <= int(c["grid_t_star"]["orig_sample"]) <= s1_orig
        ]

        random_excerpts.append(
            {
                "queue_id": oid,
                "opaque_id": oid,
                "queue_kind": "random_continuous_excerpt",
                "audit_stratum": "continuous_miss_excerpt",
                "excerpt_region_kind": region_kind,
                "target_group": "random_miss_audit",
                "split": perf.split,
                "performance_id": perf.performance_id,
                "band": perf.band,
                "era": perf.era,
                "show_date": perf.show_date,
                "song": perf.song,
                "orig_sr": perf.orig_sr,
                "source_id": sl.source_id,
                "source_tier": "M1_slice_stems",
                "candidate_id": None,
                "anchor_orig_sample": s0_orig,
                "anchor_seconds": float(b_start["start_tp"]["seconds"]),
                "excerpt_span_orig": [s0_orig, s1_orig],
                "bar_index": int(chosen_bar),
                "bpm_local": float(b_start["bpm_local"]),
                "candidate": None,
                "excerpt_machine_detections": overlapping_dets,
            }
        )

    final_queue = shuffled_clips + random_excerpts
    clock_rej_excerpts = sum(
        1
        for x in random_excerpts
        if str(x.get("excerpt_region_kind", "")).startswith("clock_rejected")
    )
    summary = {
        "total_queue_items": len(final_queue),
        "curated_blind_items": len(curated_items),
        "rejected_and_snr_diagnostic_items": len(rejected_and_snr_items),
        "rejected_and_snr_reasons": [
            str(x.get("diagnostic_reason")) for x in rejected_and_snr_items
        ],
        "random_continuous_excerpts": len(random_excerpts),
        "continuous_excerpts_distinct_performances": len(
            {x["performance_id"] for x in random_excerpts}
        ),
        "continuous_excerpts_clock_rejected_regions": clock_rej_excerpts,
        "opaque_ids_enforced": True,
        "counts_by_group": group_counts,
        "coverage_gaps": coverage_gaps,
    }
    return final_queue, summary
