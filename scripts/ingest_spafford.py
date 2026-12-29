#!/usr/bin/env python3
"""Curate, deduplicate, audit, and flatten lossless Spafford FLACs into `raw_flac_spafford/`.

Reads raw downloaded Bandcamp FLACs from `audio/spafford_2026/` (leaving originals untouched),
deduplicates exact SHA-256 copies (e.g. accidental `Song (1).flac` re-downloads), resolves
canonical dates/venues/track numbers from Vorbis tags or filenames (handling Bandcamp's
zero-width spaces and `Live, Vol. 5` compilation titles), checks lossless integrity
(clipping, crest factor, stereo width, dynamic span, multi-window HF bandwidth), and creates
zero-extra-space hardlinks in `audio/raw_flac_spafford/` with canonical
`YYYY-MM-DD__<venue>__<nn>_<song>.flac` names so `mrt3_goose.audio.build_track_id` emits
identical `raw_flac_spafford__<slug>` IDs locally and on Vast.ai.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import build_track_id

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
DATE_MDY_RE = re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](\d{2})(?!\d)")
DATE_YMD_RE = re.compile(r"(?<!\d)(20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")


@dataclass(frozen=True)
class SpaffordAuditRow:
    source_rel: str
    sha256_16: str
    canonical_name: str
    track_id: str
    date: str
    venue: str
    song: str
    duration_sec: float
    sample_rate: int
    subtype: str
    channels: int
    size_mb: float
    peak_dbfs: float
    rms_dbfs: float
    crest_db: float
    clipped_samples: int
    side_mid_db: float
    span_p90_p10_db: float
    hf_16k_20k_max_db: float | None
    status: str  # "keep" | "skip_duplicate" | "skip_short" | "reject_corrupt"
    reason: str


def _strip_zw(text: str) -> str:
    return re.sub(r"\s+", " ", ZERO_WIDTH_RE.sub("", text or "")).strip()


def _clean_part(text: str) -> str:
    s = _strip_zw(text).replace("'", "").replace("\u2019", "")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def _sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _ffprobe_tags(path: Path) -> dict[str, str]:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-show_entries",
                "format_tags=title,album,date,artist,track",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    tags = data.get("format", {}).get("tags", {}) or {}
    return {str(k).lower(): _strip_zw(str(v)) for k, v in tags.items()}


def parse_spafford_metadata(
    path: Path,
    tags: dict[str, str] | None = None,
) -> tuple[str, str, str, str]:
    """Return (date_yyyy_mm_dd, venue_clean, track_num_2d, song_clean)."""
    meta = tags if tags is not None else _ffprobe_tags(path)
    album = _strip_zw(meta.get("album", ""))
    raw_title = _strip_zw(meta.get("title", ""))
    if not raw_title:
        # Strip leading "Spafford - " and trailing browser duplicate suffix " (1)"
        stem = _strip_zw(path.stem)
        stem = re.sub(r"^Spafford\s*-\s*", "", stem, flags=re.IGNORECASE)
        raw_title = re.sub(r"\s*\(\d+\)$", "", stem).strip()

    tnum_raw = _strip_zw(meta.get("track", "0")).split("/")[0]
    tnum = f"{int(tnum_raw):02d}" if tnum_raw.isdigit() else "00"

    # Resolve date: prefer album tag ("Live at X | 12-06-26 | City"), then title ("(Live, Vol. 5, 7/18/25)"), then filename
    date_str: str | None = None
    for hay in (album, raw_title, _strip_zw(path.stem), _strip_zw(meta.get("date", ""))):
        m_ymd = DATE_YMD_RE.search(hay)
        if m_ymd:
            y, mo, d = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                date_str = f"{y:04d}-{mo:02d}-{d:02d}"
                break
        m_mdy = DATE_MDY_RE.search(hay)
        if m_mdy:
            mo, d, y2 = int(m_mdy.group(1)), int(m_mdy.group(2)), int(m_mdy.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                date_str = f"20{y2:02d}-{mo:02d}-{d:02d}"
                break
    if date_str is None:
        yr = _strip_zw(meta.get("date", ""))
        date_str = f"{yr}-00-00" if re.fullmatch(r"20\d{2}", yr) else "0000-00-00"

    # Resolve venue from album tag ("Live at <Venue> | MM-DD-YY | City") or fallback
    venue = "Unknown_Venue"
    if album:
        parts = [p.strip() for p in album.split("|") if p.strip()]
        if parts:
            v0 = re.sub(r"^Live\s+at\s+", "", parts[0], flags=re.IGNORECASE).strip()
            venue = v0 if v0 else album
    else:
        # Check filename pattern "Spafford - YYYY-MM-DD Venue - 01 Song"
        m_fn = re.match(
            r"^Spafford\s*-\s*\d{4}-\d{2}-\d{2}\s+(.+?)\s*-\s*(\d+)\s+(.+)$",
            _strip_zw(path.stem),
            flags=re.IGNORECASE,
        )
        if m_fn:
            venue = m_fn.group(1).strip()
            tnum = f"{int(m_fn.group(2)):02d}"
            raw_title = m_fn.group(3).strip()

    # Strip live compilation suffix from song title for clean canonical naming
    song_clean = re.sub(r"\s*\(Live[^)]*\)", "", raw_title, flags=re.IGNORECASE).strip()
    return date_str, venue, tnum, song_clean or raw_title


def _short_venue_slug(venue: str) -> str:
    v = _clean_part(venue)
    v = re.sub(r"^The_", "", v)
    return v[:24].rstrip("_") or "Venue"


def _compute_multi_window_hf_max_db(audio: np.ndarray, sr: int, n_windows: int = 10) -> float | None:
    if sr < 40000 or len(audio) < sr * 2:
        return None
    mono = np.mean(audio, axis=1)
    win = min(len(mono), sr * 5)
    if len(mono) <= win:
        starts = [0]
    else:
        step = max(1, (len(mono) - win) // max(n_windows, 1))
        starts = [i * step for i in range(n_windows) if i * step + win <= len(mono)]
    hi_top = min(20000.0, sr * 0.5)
    ratios: list[float] = []
    for s0 in starts:
        seg = mono[s0 : s0 + win].astype(np.float64)
        spec = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        e_aud = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 14000.0)])) + 1e-18
        e_hi = float(np.sum(spec[(freqs > 16000.0) & (freqs <= hi_top)])) + 1e-18
        ratios.append(float(10.0 * np.log10(e_hi / e_aud)))
    return round(float(max(ratios)), 1) if ratios else None


def audit_and_ingest_spafford(
    source_dir: Path,
    out_dir: Path,
    *,
    min_duration_sec: float = 480.0,
    dry_run: bool = False,
    compute_audio_stats: bool = True,
) -> list[SpaffordAuditRow]:
    assert source_dir.exists(), f"Source directory does not exist: {source_dir}"
    flacs = sorted(source_dir.rglob("*.flac"))
    assert flacs, f"No .flac files found under {source_dir}"

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        for existing in list(out_dir.glob("*.flac")):
            existing.unlink()

    rows: list[SpaffordAuditRow] = []
    seen_hashes: dict[str, str] = {}
    seen_names: set[str] = set()

    # Sort without "(1)" suffix first so canonical clean filenames are preferred on exact duplicates
    flacs_ordered = sorted(
        flacs,
        key=lambda p: (1 if re.search(r"\(\d+\)$", p.stem) else 0, str(p)),
    )

    for f in flacs_ordered:
        digest = _sha256_16(f)
        info = sf.info(str(f))
        date_str, venue_raw, tnum, song_raw = parse_spafford_metadata(f)
        v_slug = _short_venue_slug(venue_raw)
        s_slug = _clean_part(song_raw)
        base_canon = f"{date_str}__{v_slug}__{tnum}_{s_slug}.flac"

        # Disambiguate rare non-duplicate filename collisions (e.g. same-night reprise)
        canonical_name = base_canon
        suffix_idx = 2
        while canonical_name in seen_names and digest not in seen_hashes:
            canonical_name = f"{date_str}__{v_slug}__{tnum}_{s_slug}_v{suffix_idx}.flac"
            suffix_idx += 1

        synthetic_path = out_dir.resolve() / canonical_name
        track_id = build_track_id(synthetic_path)

        peak_db = 0.0
        rms_db = -120.0
        crest_db = 0.0
        clips = 0
        sm_db = -120.0
        span_db = 0.0
        hf_max_db: float | None = None

        is_dup = digest in seen_hashes
        if compute_audio_stats and not is_dup:
            audio, sr = sf.read(str(f), dtype="float32", always_2d=True)
            assert sr == int(info.samplerate)
            assert np.isfinite(audio).all(), f"Non-finite samples in {f}"
            peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(audio))), 1e-12)))
            clips = int(np.sum(np.abs(audio) >= 0.9999))
            rms_db = float(
                20.0 * np.log10(max(float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))), 1e-12))
            )
            crest_db = peak_db - rms_db
            if info.channels == 2:
                l_ch = audio[:, 0].astype(np.float64)
                r_ch = audio[:, 1].astype(np.float64)
                side = float(np.sqrt(np.mean(((l_ch - r_ch) * 0.5) ** 2)))
                mid = float(np.sqrt(np.mean(((l_ch + r_ch) * 0.5) ** 2)))
                sm_db = float(20.0 * np.log10(max(side, 1e-12) / max(mid, 1e-12)))
            win = sr * 15
            if len(audio) >= win:
                wdb = [
                    float(
                        20.0
                        * np.log10(
                            max(
                                float(
                                    np.sqrt(
                                        np.mean(
                                            audio[i * win : (i + 1) * win].astype(np.float64) ** 2
                                        )
                                    )
                                ),
                                1e-12,
                            )
                        )
                    )
                    for i in range(len(audio) // win)
                ]
                p10, p90 = np.percentile(wdb, [10, 90])
                span_db = float(p90 - p10)
            hf_max_db = _compute_multi_window_hf_max_db(audio, sr)

        if is_dup:
            status = "skip_duplicate"
            reason = f"exact SHA-256 duplicate of '{seen_hashes[digest]}'"
        elif info.channels != 2:
            status, reason = "reject_corrupt", f"channels={info.channels} != 2"
        elif info.samplerate < 44100:
            status, reason = "reject_corrupt", f"sample_rate={info.samplerate} < 44100"
        elif info.duration < min_duration_sec:
            status = "skip_short"
            reason = f"duration {info.duration / 60:.1f}m < {min_duration_sec / 60:.1f}m"
        else:
            status, reason = "keep", "ok"
            seen_hashes[digest] = str(f.relative_to(source_dir))
            seen_names.add(canonical_name)
            if not dry_run:
                dst = out_dir / canonical_name
                try:
                    os.link(f, dst)
                except OSError:
                    shutil.copy2(f, dst)

        rows.append(
            SpaffordAuditRow(
                source_rel=str(f.relative_to(source_dir)),
                sha256_16=digest,
                canonical_name=canonical_name,
                track_id=track_id,
                date=date_str,
                venue=venue_raw,
                song=song_raw,
                duration_sec=round(float(info.duration), 2),
                sample_rate=int(info.samplerate),
                subtype=str(info.subtype),
                channels=int(info.channels),
                size_mb=round(f.stat().st_size / 1e6, 1),
                peak_dbfs=round(peak_db, 2),
                rms_dbfs=round(rms_db, 2),
                crest_db=round(crest_db, 2),
                clipped_samples=clips,
                side_mid_db=round(sm_db, 2),
                span_p90_p10_db=round(span_db, 2),
                hf_16k_20k_max_db=hf_max_db,
                status=status,
                reason=reason,
            )
        )

    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Deduplicate, audit, and flatten Spafford FLACs.")
    p.add_argument("--source-dir", type=Path, default=Path("audio/spafford_2026"))
    p.add_argument("--out-dir", type=Path, default=Path("audio/raw_flac_spafford"))
    p.add_argument("--min-duration-sec", type=float, default=480.0)
    p.add_argument("--fast", action="store_true", help="Skip sample-level stats (header/tag/SHA only).")
    p.add_argument(
        "--report-json",
        type=Path,
        default=Path("data/spafford_curation/spafford_ingest_audit.json"),
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    rows = audit_and_ingest_spafford(
        args.source_dir,
        args.out_dir,
        min_duration_sec=args.min_duration_sec,
        dry_run=args.dry_run,
        compute_audio_stats=not args.fast,
    )

    kept = [r for r in rows if r.status == "keep"]
    dups = [r for r in rows if r.status == "skip_duplicate"]
    short = [r for r in rows if r.status == "skip_short"]
    corrupt = [r for r in rows if r.status == "reject_corrupt"]

    print(
        f"{'[DRY-RUN] ' if args.dry_run else ''}Ingested {len(kept)}/{len(rows)} tracks "
        f"({sum(r.duration_sec for r in kept) / 3600:.2f} hrs, "
        f"{sum(r.size_mb for r in kept) / 1000:.2f} GB) -> {args.out_dir}"
    )
    print(
        f"  Skipped duplicates: {len(dups)} | short (<{args.min_duration_sec / 60:.0f}m): {len(short)} | "
        f"corrupt: {len(corrupt)}"
    )
    for d in dups:
        print(f"  [DUP] {d.source_rel} -> {d.reason}")
    print("\n--- KEPT TRACKS (sorted by canonical name) ---")
    for idx, r in enumerate(sorted(kept, key=lambda x: x.canonical_name), start=1):
        m, s = divmod(int(round(r.duration_sec)), 60)
        print(
            f"{idx:2d}. {r.canonical_name:54s} | {m:2d}:{s:02d} | "
            f"{r.sample_rate // 1000:2d}k/{r.subtype:6s} | tid={r.track_id}"
        )

    if args.report_json is not None and not args.dry_run:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps([asdict(r) for r in rows], indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nWrote audit report -> {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
