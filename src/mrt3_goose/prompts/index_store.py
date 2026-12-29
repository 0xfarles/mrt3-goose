"""SQLite prompt window index builder and hierarchical diversity-weighted roulette sampler."""

from __future__ import annotations

import logging
import os
import random
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mrt3_goose.audio import discover_audio_files
from mrt3_goose.prompts.window_scorer import (
    DEFAULT_HOP_SEC,
    DEFAULT_WINDOW_SEC,
    SOURCE_DEMIXED_ACCOMP,
    SOURCE_RAW_FLAC,
    ScoredWindow,
    TrackInfo,
    resolve_demixed_stem_paths,
    score_demixed_slice_windows,
    score_raw_audio_windows,
)

logger = logging.getLogger(__name__)

# AGENTS.md Section 4 target vibe mix when rolling with Vibe=All
TARGET_VIBE_WEIGHTS: dict[str, float] = {
    "groove": 0.40,
    "build": 0.30,
    "quiet": 0.15,
    "peak": 0.15,
}
_DISMISS_PAD_SEC = 2.0
_SQLITE_TIMEOUT_SEC = 30.0


def normalize_song_key(song: str) -> str:
    """Canonical lowercase song key for song-level sampling and unique counts."""
    s = song.strip().lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s or "unknown"


@dataclass(frozen=True)
class TrackRecord:
    track_id: str
    source_mode: str
    source_path: str
    duration_sec: float
    sample_rate: int
    year: int | None
    show_date: str
    venue: str
    song: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowRecord:
    window_id: int
    track_id: str
    source_mode: str
    source_path: str
    duration_total_sec: float
    year: int | None
    show_date: str
    venue: str
    song: str
    start_sec: float
    duration_sec: float
    vibe: str
    quality_score: float
    pulse_score: float
    bpm: float
    rms_dbfs: float
    rms_std_db: float
    rms_slope_db: float
    bass_pct: float
    mid_pct: float
    high_pct: float
    spectral_flatness: float
    keys_active: bool
    keys_rel_db: float | None
    dismissed: bool
    roll_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        PRAGMA busy_timeout=30000;

        CREATE TABLE IF NOT EXISTS tracks (
            track_id TEXT PRIMARY KEY,
            source_mode TEXT NOT NULL,
            source_path TEXT NOT NULL UNIQUE,
            mtime_ns INTEGER NOT NULL,
            duration_sec REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            year INTEGER,
            show_date TEXT NOT NULL,
            venue TEXT NOT NULL,
            song TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS windows (
            window_id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
            start_sec REAL NOT NULL,
            duration_sec REAL NOT NULL,
            vibe TEXT NOT NULL,
            quality_score REAL NOT NULL,
            pulse_score REAL NOT NULL,
            bpm REAL NOT NULL,
            rms_dbfs REAL NOT NULL,
            rms_std_db REAL NOT NULL,
            rms_slope_db REAL NOT NULL,
            bass_pct REAL NOT NULL,
            mid_pct REAL NOT NULL,
            high_pct REAL NOT NULL,
            spectral_flatness REAL NOT NULL,
            keys_active INTEGER NOT NULL,
            keys_rel_db REAL,
            dismissed INTEGER NOT NULL DEFAULT 0,
            roll_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS dismissals (
            dismissal_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            created_at REAL NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_tracks_mode_year ON tracks(source_mode, year);
        CREATE INDEX IF NOT EXISTS idx_windows_vibe_dismissed ON windows(vibe, dismissed);
        CREATE INDEX IF NOT EXISTS idx_windows_track ON windows(track_id);
        CREATE INDEX IF NOT EXISTS idx_dismissals_source ON dismissals(source_path);
        """
    )
    # Migrate any legacy dismissed flags on existing windows into persistent `dismissals` table
    legacy_rows = conn.execute(
        """
        SELECT t.source_path, w.start_sec, w.duration_sec
        FROM windows w JOIN tracks t ON w.track_id = t.track_id
        WHERE w.dismissed = 1
        """
    ).fetchall()
    for row in legacy_rows:
        sp = str(row["source_path"])
        lo = max(0.0, float(row["start_sec"]) - _DISMISS_PAD_SEC)
        hi = float(row["start_sec"]) + float(row["duration_sec"]) + _DISMISS_PAD_SEC
        exists = conn.execute(
            """
            SELECT 1 FROM dismissals
            WHERE source_path = ? AND start_sec <= ? AND end_sec >= ?
            LIMIT 1
            """,
            (sp, float(row["start_sec"]), float(row["start_sec"])),
        ).fetchone()
        if exists is None:
            conn.execute(
                "INSERT INTO dismissals (source_path, start_sec, end_sec, created_at) "
                "VALUES (?, ?, ?, ?)",
                (sp, lo, hi, time.time()),
            )
    conn.commit()


def _discover_demixed_slice_dirs(roots: Sequence[Path]) -> list[tuple[Path, Path]]:
    """Find directories containing bass, drums, and other stems (.wav or .flac)."""
    found: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for raw_root in roots:
        root = Path(raw_root)
        if not root.exists():
            continue
        if resolve_demixed_stem_paths(root) is not None:
            candidates = [root]
        else:
            candidates = sorted(
                {p.parent for p in root.rglob("bass.wav")}
                | {p.parent for p in root.rglob("bass.flac")}
            )
        for sdir in candidates:
            if resolve_demixed_stem_paths(sdir) is None:
                continue
            resolved = sdir.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append((sdir, root))
    return found


def _score_job(
    job: tuple[str, str, str, float, float, int],
) -> tuple[str, int, TrackInfo, list[ScoredWindow]]:
    """Top-level worker function for ProcessPoolExecutor."""
    mode, path_str, root_str, window_sec, hop_sec, max_windows = job
    p = Path(path_str)
    root = Path(root_str) if root_str else None
    if mode == SOURCE_DEMIXED_ACCOMP:
        stems = resolve_demixed_stem_paths(p)
        if stems is None:
            raise FileNotFoundError(f"Missing demixed stems in {p}")
        mtime_ns = max(sp.stat().st_mtime_ns for sp in stems.values())
        info, windows = score_demixed_slice_windows(
            p,
            root_dir=root,
            window_sec=window_sec,
            hop_sec=hop_sec,
            max_windows=max_windows,
        )
    else:
        mtime_ns = p.stat().st_mtime_ns
        info, windows = score_raw_audio_windows(
            p,
            root_dir=root,
            window_sec=window_sec,
            hop_sec=hop_sec,
            max_windows=max_windows,
        )
    return path_str, mtime_ns, info, windows


class PromptIndexStore:
    """SQLite-backed index of scored 10-second Goose windows + hierarchical roulette sampler."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            _init_schema(conn)
        self._lock = threading.Lock()
        self._session_song_rolls: Counter[str] = Counter()
        self._session_show_rolls: Counter[str] = Counter()
        self._recent_window_ids: list[int] = []

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=_SQLITE_TIMEOUT_SEC)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute(f"PRAGMA busy_timeout={int(_SQLITE_TIMEOUT_SEC * 1000)};")
        return conn

    def prune_missing(self) -> int:
        """Remove indexed tracks whose source file/directory no longer exists (keeps dismissals)."""
        removed = 0
        with self._connect() as conn:
            rows = conn.execute("SELECT track_id, source_mode, source_path FROM tracks").fetchall()
            for r in rows:
                p = Path(str(r["source_path"]))
                exists = (
                    resolve_demixed_stem_paths(p) is not None
                    if str(r["source_mode"]) == SOURCE_DEMIXED_ACCOMP
                    else p.is_file()
                )
                if not exists:
                    conn.execute("DELETE FROM tracks WHERE track_id = ?", (str(r["track_id"]),))
                    removed += 1
            if removed:
                conn.commit()
        return removed

    def index_sources(
        self,
        *,
        raw_roots: Sequence[Path] = (),
        demixed_roots: Sequence[Path] = (),
        window_sec: float = DEFAULT_WINDOW_SEC,
        hop_sec: float = DEFAULT_HOP_SEC,
        max_windows_per_track: int = 10,
        workers: int = 4,
        limit: int | None = None,
        years: Sequence[int] | None = None,
        overwrite: bool = False,
        prune: bool = False,
    ) -> dict[str, Any]:
        """Scan demixed slices and/or raw FLACs incrementally into SQLite (per-track commits)."""
        t0 = time.monotonic()
        year_set = set(years) if years else None
        pruned = self.prune_missing() if prune else 0

        jobs: list[tuple[str, str, str, float, float, int]] = []
        for sdir, root in _discover_demixed_slice_dirs(demixed_roots):
            jobs.append(
                (
                    SOURCE_DEMIXED_ACCOMP,
                    str(sdir.resolve()),
                    str(root.resolve()),
                    window_sec,
                    hop_sec,
                    min(max_windows_per_track, 8),
                )
            )

        for raw_root in raw_roots:
            root = Path(raw_root)
            if not root.exists():
                logger.warning("Skipping missing raw audio root: %s", root)
                continue
            for audio_file in discover_audio_files([root]):
                if year_set is not None:
                    s = str(audio_file)
                    if not any(str(y) in s for y in year_set):
                        continue
                jobs.append(
                    (
                        SOURCE_RAW_FLAC,
                        str(audio_file.resolve()),
                        str(root.resolve()),
                        window_sec,
                        hop_sec,
                        max_windows_per_track,
                    )
                )

        if limit is not None and limit > 0:
            jobs = jobs[:limit]

        existing_mtimes: dict[str, int] = {}
        if not overwrite:
            with self._connect() as conn:
                for row in conn.execute("SELECT source_path, mtime_ns FROM tracks"):
                    existing_mtimes[str(row["source_path"])] = int(row["mtime_ns"])

        pending: list[tuple[str, str, str, float, float, int]] = []
        skipped = 0
        for job in jobs:
            mode, path_str = job[0], job[1]
            p = Path(path_str)
            try:
                if mode == SOURCE_DEMIXED_ACCOMP:
                    stems = resolve_demixed_stem_paths(p)
                    if stems is None:
                        continue
                    mtime = max(sp.stat().st_mtime_ns for sp in stems.values())
                else:
                    mtime = p.stat().st_mtime_ns
            except OSError:
                continue
            if not overwrite and existing_mtimes.get(path_str) == mtime:
                skipped += 1
                continue
            pending.append(job)

        indexed_tracks = 0
        indexed_windows = 0
        failed = 0

        def _store_result(
            conn: sqlite3.Connection, mtime_ns: int, info: TrackInfo, windows: list[ScoredWindow]
        ) -> int:
            # Snapshot persistent dismissal ranges for this source before re-inserting windows (B4)
            dismiss_ranges = [
                (float(r["start_sec"]), float(r["end_sec"]))
                for r in conn.execute(
                    "SELECT start_sec, end_sec FROM dismissals WHERE source_path = ?",
                    (info.source_path,),
                )
            ]
            # Also capture any dismissed windows not yet in `dismissals`
            existing_dismiss_set = {(round(a, 2), round(b, 2)) for a, b in dismiss_ranges}
            for r in conn.execute(
                """
                SELECT w.start_sec, w.duration_sec
                FROM windows w JOIN tracks t ON w.track_id = t.track_id
                WHERE t.source_path = ? AND w.dismissed = 1
                """,
                (info.source_path,),
            ):
                lo = max(0.0, float(r["start_sec"]) - _DISMISS_PAD_SEC)
                hi = float(r["start_sec"]) + float(r["duration_sec"]) + _DISMISS_PAD_SEC
                key = (round(lo, 2), round(hi, 2))
                if key not in existing_dismiss_set:
                    existing_dismiss_set.add(key)
                    dismiss_ranges.append((lo, hi))
                    conn.execute(
                        "INSERT INTO dismissals (source_path, start_sec, end_sec, created_at) "
                        "VALUES (?, ?, ?, ?)",
                        (info.source_path, lo, hi, time.time()),
                    )

            def _is_dismissed(w: ScoredWindow) -> int:
                w_end = w.start_sec + w.duration_sec
                for d_lo, d_hi in dismiss_ranges:
                    # Overlap with padded dismissed range
                    if w.start_sec < d_hi and w_end > d_lo:
                        return 1
                return 0

            # Delete by either source_path OR colliding track_id to avoid unique failures
            conn.execute("DELETE FROM tracks WHERE source_path = ?", (info.source_path,))
            conn.execute(
                """
                INSERT INTO tracks (
                    track_id, source_mode, source_path, mtime_ns, duration_sec,
                    sample_rate, year, show_date, venue, song
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    info.track_id,
                    info.source_mode,
                    info.source_path,
                    mtime_ns,
                    info.duration_sec,
                    info.sample_rate,
                    info.year,
                    info.show_date,
                    info.venue,
                    info.song,
                ),
            )
            conn.executemany(
                """
                INSERT INTO windows (
                    track_id, start_sec, duration_sec, vibe, quality_score, pulse_score,
                    bpm, rms_dbfs, rms_std_db, rms_slope_db, bass_pct, mid_pct, high_pct,
                    spectral_flatness, keys_active, keys_rel_db, dismissed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        info.track_id,
                        w.start_sec,
                        w.duration_sec,
                        w.vibe,
                        w.quality_score,
                        w.pulse_score,
                        w.bpm,
                        w.rms_dbfs,
                        w.rms_std_db,
                        w.rms_slope_db,
                        w.bass_pct,
                        w.mid_pct,
                        w.high_pct,
                        w.spectral_flatness,
                        int(w.keys_active),
                        w.keys_rel_db,
                        _is_dismissed(w),
                    )
                    for w in windows
                ],
            )
            # Commit per track so concurrent `/api/roll` reads/writes never stall (B4)
            conn.commit()
            return len(windows)

        n_workers = max(1, min(int(workers), os.cpu_count() or 1, len(pending) or 1))
        if pending:
            with self._connect() as conn:
                if n_workers == 1:
                    for i, job in enumerate(pending, start=1):
                        try:
                            _, mtime_ns, info, windows = _score_job(job)
                            indexed_windows += _store_result(conn, mtime_ns, info, windows)
                            indexed_tracks += 1
                        except Exception as exc:
                            conn.rollback()
                            failed += 1
                            logger.warning("Failed indexing %s: %s", job[1], exc)
                        if i % 50 == 0:
                            logger.info("Indexed %d/%d tracks...", i, len(pending))
                else:
                    with ProcessPoolExecutor(max_workers=n_workers) as pool:
                        futs = {pool.submit(_score_job, j): j for j in pending}
                        done_count = 0
                        for fut in as_completed(futs):
                            done_count += 1
                            job = futs[fut]
                            try:
                                _, mtime_ns, info, windows = fut.result()
                                indexed_windows += _store_result(conn, mtime_ns, info, windows)
                                indexed_tracks += 1
                            except Exception as exc:
                                conn.rollback()
                                failed += 1
                                logger.warning("Failed indexing %s: %s", job[1], exc)
                            if done_count % 50 == 0:
                                logger.info(
                                    "Indexed %d/%d tracks (%d windows)...",
                                    done_count,
                                    len(pending),
                                    indexed_windows,
                                )

        elapsed = time.monotonic() - t0
        return {
            "discovered": len(jobs),
            "skipped_unchanged": skipped,
            "indexed_tracks": indexed_tracks,
            "indexed_windows": indexed_windows,
            "pruned_tracks": pruned,
            "failed": failed,
            "elapsed_sec": round(elapsed, 2),
        }

    def get_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            n_tracks = int(conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0])
            n_windows = int(
                conn.execute("SELECT COUNT(*) FROM windows WHERE dismissed = 0").fetchone()[0]
            )
            n_dismissed = int(
                conn.execute("SELECT COUNT(*) FROM windows WHERE dismissed = 1").fetchone()[0]
            )
            years = [
                int(r[0])
                for r in conn.execute(
                    "SELECT DISTINCT year FROM tracks WHERE year IS NOT NULL ORDER BY year"
                )
            ]
            modes = {
                str(r[0]): int(r[1])
                for r in conn.execute(
                    """
                    SELECT t.source_mode, COUNT(w.window_id)
                    FROM windows w JOIN tracks t ON w.track_id = t.track_id
                    WHERE w.dismissed = 0
                    GROUP BY t.source_mode
                    """
                )
            }
            vibes = {
                str(r[0]): int(r[1])
                for r in conn.execute(
                    "SELECT vibe, COUNT(*) FROM windows WHERE dismissed = 0 GROUP BY vibe"
                )
            }
            song_rows = conn.execute("SELECT DISTINCT song FROM tracks").fetchall()
            unique_songs = len({normalize_song_key(str(r[0])) for r in song_rows})
        return {
            "total_tracks": n_tracks,
            "unique_songs": unique_songs,
            "active_windows": n_windows,
            "dismissed_windows": n_dismissed,
            "years": years,
            "source_modes": modes,
            "vibes": vibes,
        }

    def get_track(self, track_id: str) -> TrackRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tracks WHERE track_id = ?", (track_id,)).fetchone()
        if row is None:
            return None
        return TrackRecord(
            track_id=str(row["track_id"]),
            source_mode=str(row["source_mode"]),
            source_path=str(row["source_path"]),
            duration_sec=float(row["duration_sec"]),
            sample_rate=int(row["sample_rate"]),
            year=int(row["year"]) if row["year"] is not None else None,
            show_date=str(row["show_date"]),
            venue=str(row["venue"]),
            song=str(row["song"]),
        )

    def get_track_windows(self, track_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT window_id, start_sec, duration_sec, vibe, quality_score, pulse_score,
                       bpm, rms_dbfs, bass_pct, mid_pct, high_pct, keys_active, keys_rel_db,
                       dismissed
                FROM windows
                WHERE track_id = ? AND dismissed = 0
                ORDER BY start_sec
                """,
                (track_id,),
            ).fetchall()
        return [
            {
                "window_id": int(r["window_id"]),
                "start_sec": float(r["start_sec"]),
                "duration_sec": float(r["duration_sec"]),
                "vibe": str(r["vibe"]),
                "quality_score": float(r["quality_score"]),
                "pulse_score": float(r["pulse_score"]),
                "bpm": float(r["bpm"]),
                "rms_dbfs": float(r["rms_dbfs"]),
                "bass_pct": float(r["bass_pct"]),
                "mid_pct": float(r["mid_pct"]),
                "high_pct": float(r["high_pct"]),
                "keys_active": bool(r["keys_active"]),
                "keys_rel_db": (
                    float(r["keys_rel_db"]) if r["keys_rel_db"] is not None else None
                ),
            }
            for r in rows
        ]

    def sample_window(
        self,
        *,
        source_mode: str | None = None,
        year: int | None = None,
        vibe: str | None = None,
        keys_only: bool = False,
        query: str | None = None,
        min_quality: float = 0.0,
        rng: random.Random | None = None,
    ) -> WindowRecord | None:
        """Sample a window hierarchically: target vibe mix -> song -> window (D9)."""
        clauses = ["w.dismissed = 0", "w.quality_score >= ?"]
        params: list[Any] = [float(min_quality)]

        if source_mode and source_mode != "all":
            clauses.append("t.source_mode = ?")
            params.append(source_mode)
        if year is not None:
            clauses.append("t.year = ?")
            params.append(int(year))
        if vibe and vibe != "all":
            clauses.append("w.vibe = ?")
            params.append(vibe)
        if keys_only:
            clauses.append("w.keys_active = 1")
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(t.song LIKE ? OR t.venue LIKE ? OR t.show_date LIKE ?)")
            params.extend([like, like, like])

        sql = f"""
            SELECT w.*, t.source_mode, t.source_path, t.duration_sec AS duration_total_sec,
                   t.year, t.show_date, t.venue, t.song
            FROM windows w
            JOIN tracks t ON w.track_id = t.track_id
            WHERE {' AND '.join(clauses)}
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        if not rows:
            return None

        picker = rng if rng is not None else random
        with self._lock:
            recent_set = set(self._recent_window_ids[-20:])
            pool = [r for r in rows if int(r["window_id"]) not in recent_set] or rows

            # Level 1: Hierarchical vibe selection following AGENTS target mix when vibe == 'all'
            if not vibe or vibe == "all":
                by_vibe: dict[str, list[sqlite3.Row]] = {}
                for r in pool:
                    by_vibe.setdefault(str(r["vibe"]), []).append(r)
                vibe_keys = sorted(by_vibe.keys())
                vibe_weights = [TARGET_VIBE_WEIGHTS.get(vk, 0.15) for vk in vibe_keys]
                chosen_vibe = picker.choices(vibe_keys, weights=vibe_weights, k=1)[0]
                pool = by_vibe[chosen_vibe]

            # Level 2: Song-level sampling so 100-window songs don't drown out 4-window songs
            by_song: dict[str, list[sqlite3.Row]] = {}
            for r in pool:
                skey = normalize_song_key(str(r["song"]))
                by_song.setdefault(skey, []).append(r)
            song_keys = sorted(by_song.keys())
            song_weights = [
                1.0 / (1.0 + 3.0 * self._session_song_rolls[sk]) for sk in song_keys
            ]
            chosen_song_key = picker.choices(song_keys, weights=song_weights, k=1)[0]
            song_pool = by_song[chosen_song_key]

            # Level 3: Window selection within the chosen song by quality & inverse recency
            win_weights: list[float] = []
            for r in song_pool:
                q = max(float(r["quality_score"]), 0.05)
                show_pen = 1.0 + 1.5 * self._session_show_rolls[str(r["show_date"])]
                hist_pen = 1.0 + 0.5 * int(r["roll_count"])
                win_weights.append((q**1.5) / (show_pen * hist_pen))

            chosen = picker.choices(song_pool, weights=win_weights, k=1)[0]

            win_id = int(chosen["window_id"])
            self._session_song_rolls[chosen_song_key] += 1
            self._session_show_rolls[str(chosen["show_date"])] += 1
            self._recent_window_ids.append(win_id)
            if len(self._recent_window_ids) > 100:
                self._recent_window_ids = self._recent_window_ids[-100:]

        # Best-effort roll_count write so a concurrent indexer never fails a roll (B4)
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE windows SET roll_count = roll_count + 1 WHERE window_id = ?",
                    (win_id,),
                )
                conn.commit()
        except sqlite3.OperationalError as exc:
            logger.debug("Skipping roll_count increment due to transient DB lock: %s", exc)

        return WindowRecord(
            window_id=win_id,
            track_id=str(chosen["track_id"]),
            source_mode=str(chosen["source_mode"]),
            source_path=str(chosen["source_path"]),
            duration_total_sec=float(chosen["duration_total_sec"]),
            year=int(chosen["year"]) if chosen["year"] is not None else None,
            show_date=str(chosen["show_date"]),
            venue=str(chosen["venue"]),
            song=str(chosen["song"]),
            start_sec=float(chosen["start_sec"]),
            duration_sec=float(chosen["duration_sec"]),
            vibe=str(chosen["vibe"]),
            quality_score=float(chosen["quality_score"]),
            pulse_score=float(chosen["pulse_score"]),
            bpm=float(chosen["bpm"]),
            rms_dbfs=float(chosen["rms_dbfs"]),
            rms_std_db=float(chosen["rms_std_db"]),
            rms_slope_db=float(chosen["rms_slope_db"]),
            bass_pct=float(chosen["bass_pct"]),
            mid_pct=float(chosen["mid_pct"]),
            high_pct=float(chosen["high_pct"]),
            spectral_flatness=float(chosen["spectral_flatness"]),
            keys_active=bool(chosen["keys_active"]),
            keys_rel_db=(
                float(chosen["keys_rel_db"]) if chosen["keys_rel_db"] is not None else None
            ),
            dismissed=bool(chosen["dismissed"]),
            roll_count=int(chosen["roll_count"]) + 1,
        )

    def dismiss_window(self, window_id: int) -> bool:
        """Dismiss a window and persist its (source_path, start..end) range across re-indexes."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT t.source_path, w.start_sec, w.duration_sec
                FROM windows w JOIN tracks t ON w.track_id = t.track_id
                WHERE w.window_id = ?
                """,
                (int(window_id),),
            ).fetchone()
            if row is None:
                return False
            cur = conn.execute(
                "UPDATE windows SET dismissed = 1 WHERE window_id = ?", (int(window_id),)
            )
            lo = max(0.0, float(row["start_sec"]) - _DISMISS_PAD_SEC)
            hi = float(row["start_sec"]) + float(row["duration_sec"]) + _DISMISS_PAD_SEC
            conn.execute(
                "INSERT INTO dismissals (source_path, start_sec, end_sec, created_at) "
                "VALUES (?, ?, ?, ?)",
                (str(row["source_path"]), lo, hi, time.time()),
            )
            conn.commit()
            return cur.rowcount > 0

    def undo_dismiss_window(self, window_id: int) -> bool:
        """Restore a dismissed window and remove its matching persistent dismissal entry."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT t.source_path, w.start_sec, w.duration_sec
                FROM windows w JOIN tracks t ON w.track_id = t.track_id
                WHERE w.window_id = ?
                """,
                (int(window_id),),
            ).fetchone()
            if row is None:
                return False
            cur = conn.execute(
                "UPDATE windows SET dismissed = 0 WHERE window_id = ?", (int(window_id),)
            )
            w_start = float(row["start_sec"])
            w_end = w_start + float(row["duration_sec"])
            conn.execute(
                """
                DELETE FROM dismissals
                WHERE source_path = ? AND start_sec <= ? AND end_sec >= ?
                """,
                (str(row["source_path"]), w_end, w_start),
            )
            conn.commit()
            return cur.rowcount > 0
