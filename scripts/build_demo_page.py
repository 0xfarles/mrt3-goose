#!/usr/bin/env python3
"""Build a static GitHub Pages showcase player (`docs/demo/`) from eval renders.

Examples:
  # Build the hidden Stage A showcase from configs/demo_showcase.yaml:
  uv run python scripts/build_demo_page.py --config configs/demo_showcase.yaml

  # Rebuild as a public (indexable) page or switch to local WAV preview:
  uv run python scripts/build_demo_page.py --config configs/demo_showcase.yaml --public
  uv run python scripts/build_demo_page.py --out-dir data/demo_preview --audio-format wav
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from mrt3_goose.export.demo_page import build_demo_showcase, load_demo_showcase_config


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Build static synchronized A/B HTML showcase page from Gate 4 or mrt3-eval renders."
        )
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("configs/demo_showcase.yaml"),
        help="YAML showcase manifest (default: configs/demo_showcase.yaml).",
    )
    ap.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Override source directory containing Gate 4 wavs/ or mrt3-eval eval_manifest.json.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override output directory (default from YAML, e.g. docs/demo).",
    )
    ap.add_argument(
        "--audio-format",
        choices=["mp3", "wav"],
        default=None,
        help="Override output audio format (`mp3` for GitHub Pages, `wav` for local preview).",
    )
    ap.add_argument(
        "--bitrate",
        type=str,
        default=None,
        help="Override MP3 bitrate (e.g. 128k, 160k, 192k).",
    )
    ap.add_argument(
        "--public",
        action="store_true",
        help="Remove `noindex, nofollow` meta tag and Unlisted Preview badge.",
    )
    args = ap.parse_args()

    cfg = load_demo_showcase_config(args.config)
    overrides: dict[str, object] = {}
    if args.source_dir is not None:
        overrides["source_dir"] = args.source_dir
    if args.out_dir is not None:
        overrides["out_dir"] = args.out_dir
    if args.audio_format is not None:
        overrides["audio_format"] = args.audio_format
    if args.bitrate is not None:
        overrides["mp3_bitrate"] = args.bitrate
    if args.public:
        overrides["hidden"] = False
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)

    summary = build_demo_showcase(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
