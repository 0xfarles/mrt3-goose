#!/usr/bin/env python3
"""Fetch YouTube jam/backing tracks for Real Loops curation + chord identification.

For each URL (or local video file via `--local-file`), saves under `<out-dir>/<videoId>/`:
  - `<videoId>.<ext>`         Downloaded video+audio (capped <=720p for fast crisp chord text)
  - `audio_48k.wav`           48 kHz / 2-ch stereo PCM_24 WAV (ready for mrt3-demix / Real Loops)
  - `meta.json`               Title, channel, duration, chapters, and full YouTube description
  - `frames/f_MMmSSs.jpg`     Interval screenshots every `--interval` seconds (default 15 s)
  - `unique_frames/`          Deduplicated frames (removes repeated static slides automatically)
  - `contact_sheet.jpg`       Labeled 3-column grid of unique frames for 1-glance chord reading

Examples:
  uv run python scripts/fetch_jam_track.py "https://youtu.be/-fmrxy7VxEI"
  uv run python scripts/fetch_jam_track.py --interval 10 "URL1" "URL2"
  uv run python scripts/fetch_jam_track.py --urls-file audio/hitlist/urls.txt --interval 15
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

SR = 48_000
YT_ID_RE = re.compile(
    r"(?:v=|youtu\.be/|youtube\.com/(?:shorts|embed)/)([A-Za-z0-9_-]{11})"
)


def extract_video_id(url: str) -> str:
    m = YT_ID_RE.search(url)
    if m:
        return m.group(1)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", url).strip("_")
    return slug[-24:] or "track"


def yt_dlp_cmd_prefix() -> list[str]:
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    if shutil.which("uvx"):
        return ["uvx", "yt-dlp"]
    raise RuntimeError(
        "Neither `yt-dlp` nor `uvx` was found on PATH. Install via `brew install yt-dlp` or `uv`."
    )


def download_video(url: str, track_dir: Path, video_id: str, max_height: int) -> tuple[Path, dict[str, Any]]:
    track_dir.mkdir(parents=True, exist_ok=True)
    prefix = yt_dlp_cmd_prefix()
    out_tmpl = str(track_dir / f"{video_id}.%(ext)s")
    fmt = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best"
    cmd = [
        *prefix,
        "--no-playlist",
        "--write-info-json",
        "-f",
        fmt,
        "--merge-output-format",
        "mkv",
        "-o",
        out_tmpl,
        url,
    ]
    print(f"  [DL] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    # Locate downloaded media file
    media_candidates = [
        p
        for p in sorted(track_dir.glob(f"{video_id}.*"))
        if p.suffix.lower() in {".mkv", ".mp4", ".webm", ".m4a", ".mov"}
    ]
    assert media_candidates, f"Download finished but no media file found in {track_dir}"
    media_path = media_candidates[0]

    info_json = track_dir / f"{video_id}.info.json"
    raw_info: dict[str, Any] = json.loads(info_json.read_text()) if info_json.is_file() else {}
    meta = {
        "videoId": raw_info.get("id") or video_id,
        "url": url,
        "title": raw_info.get("title") or video_id,
        "channel": raw_info.get("channel") or raw_info.get("uploader") or "",
        "durationSec": raw_info.get("duration"),
        "chapters": raw_info.get("chapters") or [],
        "description": raw_info.get("description") or "",
        "mediaFile": media_path.name,
    }
    (track_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return media_path, meta


def extract_audio_48k(media_path: Path, out_wav: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(SR),
        "-c:a",
        "pcm_s24le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    info = sf.info(out_wav)
    assert info.samplerate == SR and info.channels == 2, f"Invalid 48k stereo WAV: {info}"


def probe_duration_sec(media_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def fmt_ts(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 60:02d}m{s % 60:02d}s"


def has_video_stream(media_path: Path) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return out == "video"


def extract_interval_frames(
    media_path: Path,
    track_dir: Path,
    interval_sec: float,
    dedup_threshold: float,
) -> tuple[list[tuple[float, Path]], list[tuple[float, Path]]]:
    if not has_video_stream(media_path):
        print(f"  [INFO] No video stream in {media_path.name} (audio-only); skipping frame extraction.")
        return [], []
    frames_dir = track_dir / "frames"
    uniq_dir = track_dir / "unique_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    if uniq_dir.exists():
        shutil.rmtree(uniq_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    uniq_dir.mkdir(parents=True, exist_ok=True)

    # Extract 1 frame every `interval_sec` seconds via ffmpeg fps filter
    tmp_pat = str(frames_dir / "raw_%05d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-map",
        "0:v:0",
        "-vf",
        f"fps=1/{interval_sec:g}",
        "-q:v",
        "2",
        tmp_pat,
    ]
    subprocess.run(cmd, check=True)

    raw_files = sorted(frames_dir.glob("raw_*.jpg"))
    all_frames: list[tuple[float, Path]] = []
    for idx, rf in enumerate(raw_files):
        # ffmpeg fps=1/N samples centered at (idx + 0.5) * N or idx * N; label cleanly from 0
        t_sec = idx * interval_sec
        dst = frames_dir / f"f_{idx:03d}_{fmt_ts(t_sec)}.jpg"
        rf.rename(dst)
        all_frames.append((t_sec, dst))

    # Deduplicate near-identical static slides using downsampled grayscale MAD
    unique_frames: list[tuple[float, Path]] = []
    kept_thumbs: list[np.ndarray] = []
    for t_sec, fp in all_frames:
        with Image.open(fp) as im:
            thumb = np.asarray(im.convert("L").resize((160, 90)), dtype=np.float32)
        if any(float(np.mean(np.abs(thumb - prev))) < dedup_threshold for prev in kept_thumbs):
            continue
        kept_thumbs.append(thumb)
        dst = uniq_dir / fp.name
        shutil.copy2(fp, dst)
        unique_frames.append((t_sec, dst))

    # Build crisp 3-column labeled contact sheet from unique frames (up to 36 tiles)
    build_contact_sheet(unique_frames[:36], track_dir / "contact_sheet.jpg")
    return all_frames, unique_frames


def build_contact_sheet(frames: list[tuple[float, Path]], out_path: Path, cols: int = 3) -> None:
    if not frames:
        return
    tile_w, tile_h = 480, 270
    pad = 8
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * tile_w + (cols + 1) * pad, rows * tile_h + (rows + 1) * pad),
        color=(18, 20, 24),
    )
    draw = ImageDraw.Draw(sheet)
    for idx, (t_sec, fp) in enumerate(frames):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + pad)
        with Image.open(fp) as im:
            resized = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(resized, (x, y))
        label = f"#{idx + 1}  {int(t_sec) // 60:02d}:{int(t_sec) % 60:02d}"
        draw.rectangle([x + 6, y + 6, x + 98, y + 26], fill=(0, 0, 0))
        draw.text((x + 12, y + 10), label, fill=(255, 220, 90))
    sheet.save(out_path, quality=90)


def process_one_url(
    url: str,
    out_dir: Path,
    interval_sec: float,
    max_height: int,
    dedup_threshold: float,
    force: bool,
    frames_only: bool,
    dry_run: bool,
) -> None:
    vid = extract_video_id(url)
    track_dir = out_dir / vid
    print(f"\n=== {vid} ({url}) ===")
    if dry_run:
        print(f"  [DRY-RUN] Would download & extract frames every {interval_sec:g}s -> {track_dir}")
        return

    existing_media = [
        p
        for p in sorted(track_dir.glob(f"{vid}.*"))
        if p.suffix.lower() in {".mkv", ".mp4", ".webm", ".m4a", ".mov"}
    ] if track_dir.is_dir() else []

    if frames_only:
        assert existing_media, f"--frames-only specified but no media found in {track_dir}"
        media_path = existing_media[0]
    elif existing_media and not force:
        media_path = existing_media[0]
        print(f"  [SKIP-DL] Already downloaded: {media_path.name} (pass --force to re-download)")
    else:
        media_path, meta = download_video(url, track_dir, vid, max_height)
        print(f"  [META] Title: {meta['title']} | Channel: {meta['channel']}")

    wav_path = track_dir / "audio_48k.wav"
    if not wav_path.is_file() or force:
        extract_audio_48k(media_path, wav_path)
    dur_s = probe_duration_sec(media_path)
    all_f, uniq_f = extract_interval_frames(media_path, track_dir, interval_sec, dedup_threshold)
    print(
        f"  [DONE] dur={dur_s:.1f}s | audio_48k.wav ok | "
        f"frames={len(all_f)} (every {interval_sec:g}s) | unique_slides={len(uniq_f)} | "
        f"sheet={track_dir / 'contact_sheet.jpg'}"
    )


def process_local_file(
    local_path: Path,
    out_dir: Path,
    video_id: str,
    interval_sec: float,
    dedup_threshold: float,
    force: bool,
) -> None:
    assert local_path.is_file(), f"Local file not found: {local_path}"
    vid = video_id or local_path.stem
    track_dir = out_dir / vid
    track_dir.mkdir(parents=True, exist_ok=True)
    wav_path = track_dir / "audio_48k.wav"
    if not wav_path.is_file() or force:
        extract_audio_48k(local_path, wav_path)
    dur_s = probe_duration_sec(local_path)
    all_f, uniq_f = extract_interval_frames(local_path, track_dir, interval_sec, dedup_threshold)
    print(
        f"[DONE] {vid} | dur={dur_s:.1f}s | frames={len(all_f)} (every {interval_sec:g}s) "
        f"| unique_slides={len(uniq_f)} | sheet={track_dir / 'contact_sheet.jpg'}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download YouTube jam tracks + extract interval & unique chord-chart frames."
    )
    ap.add_argument("urls", nargs="*", help="One or more YouTube URLs to fetch.")
    ap.add_argument(
        "--urls-file",
        type=Path,
        default=None,
        help="Optional text file with one URL per line (# comments ignored).",
    )
    ap.add_argument(
        "--local-file",
        type=Path,
        default=None,
        help="Extract 48k WAV + interval/unique frames from an existing local video file.",
    )
    ap.add_argument("--id", type=str, default="", help="Override folder ID when using --local-file.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("audio/hitlist"),
        help="Output root directory (default: audio/hitlist).",
    )
    ap.add_argument(
        "--interval",
        type=float,
        default=15.0,
        help="Seconds between extracted video frames (default: 15).",
    )
    ap.add_argument(
        "--max-height",
        type=int,
        default=720,
        help="Max video height in pixels for yt-dlp (default: 720).",
    )
    ap.add_argument(
        "--dedup-threshold",
        type=float,
        default=3.5,
        help="Mean pixel abs diff (0-255) below which consecutive slides are deduplicated (default: 3.5).",
    )
    ap.add_argument("--force", action="store_true", help="Re-download media and re-extract WAV.")
    ap.add_argument(
        "--frames-only",
        action="store_true",
        help="Skip downloading and re-extract frames/contact sheet from existing media.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print planned actions without downloading.")
    args = ap.parse_args()

    if args.local_file is not None:
        process_local_file(
            args.local_file,
            args.out_dir,
            args.id,
            args.interval,
            args.dedup_threshold,
            args.force,
        )
        return 0

    urls: list[str] = list(args.urls)
    if args.urls_file is not None:
        assert args.urls_file.is_file(), f"URLs file not found: {args.urls_file}"
        for line in args.urls_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)

    if not urls:
        ap.error("Provide at least one YouTube URL, --urls-file, or --local-file.")

    for url in urls:
        process_one_url(
            url=url,
            out_dir=args.out_dir,
            interval_sec=args.interval,
            max_height=args.max_height,
            dedup_threshold=args.dedup_threshold,
            force=args.force,
            frames_only=args.frames_only,
            dry_run=args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
