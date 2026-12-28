#!/usr/bin/env python3
"""Curate, audit, and flatten lossless 2026 pure 4-piece Cotter FLACs into `raw_flac_cotter26/`.

Reads raw downloaded show folders & standalone Bandcamp FLACs from `audio/batch_2026/`
(leaving originals untouched), resolves exact dates/venues from filenames or Vorbis tags,
excludes the 8 unseen-title benchmark songs and short vocal tracks (< 8:00), checks
clipping / stereo / 96 kHz ultrasonic bandwidth, and creates zero-extra-space hardlinks
in `audio/raw_flac_cotter26/` with canonical `YYYY-MM-DD__<venue>__<nn>_<song>.flac`
names so `mrt3_goose.audio.build_track_id` emits identical `raw_flac_cotter26__<slug>`
IDs locally and on Vast.ai.
"""

from __future__ import annotations

import argparse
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

# Locked 8 unseen-title benchmark songs from configs/bench_clips_24.yaml (holdout_a).
# Keeping these strictly out of Cotter 2026 training preserves apples-to-apples cross-era eval.
UNSEEN_BENCHMARK_TITLES: tuple[str, ...] = (
    "creatures",
    "elizabeth",
    "jive lee",
    "so ready",
    "butter rum",
    "fish in the sea",
    "empress of organos",
    "time to flee",
)


@dataclass(frozen=True)
class TrackAuditRow:
    source_rel: str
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
    ultrasonic_db: float | None
    status: str  # "keep" | "skip_unseen" | "skip_short" | "reject_corrupt"
    reason: str


def _ffprobe_tags(path: Path) -> dict[str, str]:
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
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    data = json.loads(proc.stdout)
    tags = data.get("format", {}).get("tags", {}) or {}
    return {k.lower(): str(v).strip() for k, v in tags.items()}


def _clean_part(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    return re.sub(r"_+", "_", s).strip("_")


def _parse_metadata(path: Path) -> tuple[str, str, str, str]:
    """Return (date_yyyy_mm_dd, venue_clean, track_num_2d, song_clean)."""
    tags = _ffprobe_tags(path)
    stem = path.stem

    # Try parsing Bandcamp full-show filename:
    # "Goose - 2026-04-10 Harrah's Cherokee Center, Asheville NC - 08 Elmeg The Wise"
    m = re.match(
        r"^Goose\s*-\s*(\d{4}-\d{2}-\d{2})\s+(.+?)\s*-\s*(\d+)\s+(.+)$",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        date_str, venue_raw, tnum, song_raw = m.groups()
        return date_str, venue_raw.strip(), f"{int(tnum):02d}", song_raw.strip()

    # Fallback: standalone Bandcamp single with Vorbis ALBUM="2026/06/16 ..."
    album = tags.get("album", "")
    song_raw = tags.get("title") or re.sub(r"^Goose\s*-\s*", "", stem, flags=re.IGNORECASE)
    tnum_raw = tags.get("track", "00").split("/")[0]
    tnum = f"{int(tnum_raw):02d}" if tnum_raw.isdigit() else "00"
    m_alb = re.match(r"^(\d{4})[/-](\d{2})[/-](\d{2})\s+(.+)$", album)
    if m_alb:
        y, mo, d, venue_raw = m_alb.groups()
        return f"{y}-{mo}-{d}", venue_raw.strip(), tnum, song_raw.strip()

    date_tag = tags.get("date", "2026-00-00")
    return date_tag, "Unknown_Venue", tnum, song_raw.strip()


def _short_venue_slug(venue: str) -> str:
    """Short readable venue token (e.g. 'Asheville', 'Red_Rocks', 'Nashville')."""
    v = venue.lower()
    for key, label in (
        ("asheville", "Asheville"),
        ("st. augustine", "St_Augustine"),
        ("red rocks", "Red_Rocks"),
        ("nashville", "Nashville"),
        ("merriweather", "Merriweather"),
        ("charleston", "Charleston"),
        ("virginia beach", "Virginia_Beach"),
    ):
        if key in v:
            return label
    return _clean_part(venue)[:24]


def audit_and_ingest(
    source_dir: Path,
    out_dir: Path,
    *,
    min_duration_sec: float = 480.0,
    dry_run: bool = False,
    compute_audio_stats: bool = True,
) -> list[TrackAuditRow]:
    assert source_dir.exists(), f"Source directory does not exist: {source_dir}"
    flacs = sorted(source_dir.rglob("*.flac"))
    assert flacs, f"No .flac files found under {source_dir}"

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Clean stale files in out_dir before recreating deterministic links
        for existing in list(out_dir.glob("*.flac")):
            existing.unlink()

    rows: list[TrackAuditRow] = []
    seen_names: set[str] = set()
    for f in flacs:
        info = sf.info(str(f))
        date_str, venue_raw, tnum, song_raw = _parse_metadata(f)
        v_slug = _short_venue_slug(venue_raw)
        s_slug = _clean_part(song_raw)
        canonical_name = f"{date_str}__{v_slug}__{tnum}_{s_slug}.flac"
        assert canonical_name not in seen_names, f"Duplicate canonical filename: {canonical_name}"
        seen_names.add(canonical_name)

        # Predict exact track_id using real build_track_id convention
        synthetic_path = out_dir.resolve() / canonical_name
        track_id = build_track_id(synthetic_path)

        low_title = f"{song_raw} {f.name}".lower()
        unseen_hit = next((u for u in UNSEEN_BENCHMARK_TITLES if u in low_title), None)

        peak_db = 0.0
        rms_db = -120.0
        crest_db = 0.0
        clips = 0
        sm_db = -120.0
        span_db = 0.0
        ultra_db: float | None = None

        if compute_audio_stats:
            audio, sr = sf.read(str(f), dtype="float32", always_2d=True)
            assert sr == info.samplerate
            peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(audio))), 1e-12)))
            clips = int(np.sum(np.abs(audio) >= 0.9999))
            rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(audio**2))), 1e-12)))
            crest_db = peak_db - rms_db
            if info.channels == 2:
                l_ch, r_ch = audio[:, 0], audio[:, 1]
                side = float(np.sqrt(np.mean(((l_ch - r_ch) * 0.5) ** 2)))
                mid = float(np.sqrt(np.mean(((l_ch + r_ch) * 0.5) ** 2)))
                sm_db = float(20.0 * np.log10(max(side, 1e-12) / max(mid, 1e-12)))
            win = sr * 15
            if len(audio) >= win:
                wdb = [
                    float(
                        20.0
                        * np.log10(
                            max(float(np.sqrt(np.mean(audio[i * win : (i + 1) * win] ** 2))), 1e-12)
                        )
                    )
                    for i in range(len(audio) // win)
                ]
                p10, p90 = np.percentile(wdb, [10, 90])
                span_db = float(p90 - p10)
            if sr >= 88200 and len(audio) >= sr * 20:
                mid0 = len(audio) // 2
                seg = np.mean(audio[mid0 : mid0 + sr * 5].astype(np.float64), axis=1)
                spec = np.abs(np.fft.rfft(seg)) ** 2
                freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
                e_aud = float(np.sum(spec[(freqs >= 1000) & (freqs <= 20000)])) + 1e-18
                e_ult = float(np.sum(spec[(freqs > 22000) & (freqs <= 44000)])) + 1e-18
                ultra_db = round(float(10.0 * np.log10(e_ult / e_aud)), 1)

        if info.channels != 2:
            status, reason = "reject_corrupt", f"channels={info.channels} != 2"
        elif unseen_hit is not None:
            status, reason = "skip_unseen", f"matches unseen-8 benchmark title '{unseen_hit}'"
        elif info.duration < min_duration_sec:
            status = "skip_short"
            reason = f"duration {info.duration / 60:.1f}m < {min_duration_sec / 60:.1f}m"
        else:
            status, reason = "keep", "ok"
            if not dry_run:
                dst = out_dir / canonical_name
                try:
                    os.link(f, dst)
                except OSError:
                    shutil.copy2(f, dst)

        rows.append(
            TrackAuditRow(
                source_rel=str(f.relative_to(source_dir)),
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
                ultrasonic_db=ultra_db,
                status=status,
                reason=reason,
            )
        )

    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Curate and audit 2026 pure 4-piece Cotter FLACs.")
    p.add_argument("--source-dir", type=Path, default=Path("audio/batch_2026"))
    p.add_argument("--out-dir", type=Path, default=Path("audio/raw_flac_cotter26"))
    p.add_argument("--min-duration-sec", type=float, default=480.0)
    p.add_argument("--fast", action="store_true", help="Skip sample-level stats (header/tag only).")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    rows = audit_and_ingest(
        args.source_dir,
        args.out_dir,
        min_duration_sec=args.min_duration_sec,
        dry_run=args.dry_run,
        compute_audio_stats=not args.fast,
    )

    kept = [r for r in rows if r.status == "keep"]
    unseen = [r for r in rows if r.status == "skip_unseen"]
    short = [r for r in rows if r.status == "skip_short"]
    corrupt = [r for r in rows if r.status == "reject_corrupt"]

    print(
        f"{'[DRY-RUN] ' if args.dry_run else ''}Curated {len(kept)}/{len(rows)} tracks "
        f"({sum(r.duration_sec for r in kept) / 3600:.2f} hrs, "
        f"{sum(r.size_mb for r in kept) / 1000:.2f} GB) -> {args.out_dir}"
    )
    print(
        f"  Excluded unseen-8: {len(unseen)} | "
        f"short (<{args.min_duration_sec / 60:.0f}m): {len(short)} | corrupt: {len(corrupt)}"
    )
    print("\n--- KEPT TRACKS (sorted by canonical name) ---")
    for idx, r in enumerate(sorted(kept, key=lambda x: x.canonical_name), start=1):
        m, s = divmod(int(round(r.duration_sec)), 60)
        print(
            f"{idx:2d}. {r.canonical_name:56s} | {m:2d}:{s:02d} | "
            f"{r.sample_rate // 1000}k/{r.subtype} | tid={r.track_id}"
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
