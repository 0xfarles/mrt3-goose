"""CLI for inspecting FLAC/WAV files for 48 kHz stereo PCM readiness."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from mrt3_goose.audio import AudioMetadata, discover_audio_files, inspect_audio


def _format_duration(seconds: float) -> str:
    total_sec = int(round(seconds))
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-inspect-flac",
        description=(
            "Inspect lossless FLAC/WAV files via soundfile for sample rate, bit depth, "
            "channels, duration, and 48 kHz stereo resampling requirements."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more FLAC/WAV files or directories (searched recursively).",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Decode audio in chunks to also compute peak and RMS dBFS.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of a formatted table.",
    )
    return parser


def _print_table(records: list[AudioMetadata], show_stats: bool) -> None:
    if not records:
        print("No supported lossless audio files (.flac, .wav) found.")
        return

    headers = ["File", "SR (Hz)", "Subtype", "Ch", "Duration", "Needs 48k", "Stereo OK"]
    if show_stats:
        headers.extend(["Peak dBFS", "RMS dBFS"])

    rows: list[list[str]] = []
    for rec in records:
        row = [
            Path(rec.path).name,
            str(rec.sample_rate),
            rec.subtype,
            str(rec.channels),
            _format_duration(rec.duration_sec),
            "YES" if rec.needs_resample_to_48k else "no",
            "no" if rec.needs_stereo_fix else "yes",
        ]
        if show_stats:
            row.append(f"{rec.peak_dbfs:.1f}" if rec.peak_dbfs is not None else "-")
            row.append(f"{rec.rms_dbfs:.1f}" if rec.rms_dbfs is not None else "-")
        rows.append(row)

    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt.format(*r))

    total_sec = sum(r.duration_sec for r in records)
    need_48k = sum(1 for r in records if r.needs_resample_to_48k)
    need_stereo = sum(1 for r in records if r.needs_stereo_fix)
    print(
        f"\nSummary: {len(records)} files | total={total_sec / 60.0:.1f} min "
        f"({total_sec / 3600.0:.2f} h) | needs_48k_resample={need_48k} | "
        f"needs_stereo_fix={need_stereo}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    files = discover_audio_files(args.inputs)
    records = [inspect_audio(p, compute_stats=args.stats) for p in files]

    if args.as_json:
        payload = {
            "count": len(records),
            "total_duration_sec": sum(r.duration_sec for r in records),
            "needs_resample_count": sum(1 for r in records if r.needs_resample_to_48k),
            "needs_stereo_fix_count": sum(1 for r in records if r.needs_stereo_fix),
            "files": [r.to_dict() for r in records],
        }
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        _print_table(records, show_stats=args.stats)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
