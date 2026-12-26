"""CLI entrypoint for the two-stage audio-separator demixing cascade."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from mrt3_goose.config import DEFAULT_DEMIX_CONFIG_PATH, load_demix_config
from mrt3_goose.demix.pipeline import demix_batch
from mrt3_goose.demix.registry import list_supported_models


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-demix",
        description=(
            "Two-stage lossless demixing cascade (vocals/rhythm -> guitar/keys) "
            "using python-audio-separator with 48 kHz stereo PCM parity."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input FLAC/WAV file(s) or directories (searched recursively).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/stems"),
        help="Root output directory for per-track 48 kHz stereo stem folders.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional root directory used to build relative show/track IDs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_DEMIX_CONFIG_PATH,
        help="Path to demix YAML configuration file.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="standard",
        help="Separation profile defined in config YAML (e.g., standard, strict).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "mps", "cuda", "cpu"],
        default=None,
        help="Override compute device from config YAML.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override directory for cached audio-separator checkpoints.",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable native float16 inference (for debugging numerical issues).",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Keep Stage 1 intermediate stems under <track_dir>/_intermediates.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate checkpoints and print planned actions without running models.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run separation even if verified stems already exist for this profile.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Query installed audio-separator registry (optional --filter) and exit.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        dest="model_filter",
        help="Case-insensitive substring filter used with --list-models.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print batch results as JSON to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        entries = list_supported_models()
        needle = args.model_filter.strip().lower()
        shown = 0
        for filename, entry in sorted(entries.items()):
            hay = f"{entry.architecture} {filename} {entry.friendly_name} {entry.stems}".lower()
            if needle and needle not in hay:
                continue
            stems_str = ",".join(entry.stems) if entry.stems else "-"
            print(
                f"[{entry.architecture:6s}] {filename:58s} | "
                f"stems={stems_str} | {entry.friendly_name}"
            )
            shown += 1
        print(f"\nTotal matching checkpoints: {shown} (of {len(entries)} installed)")
        return 0

    if not args.inputs:
        parser.error(
            "Provide at least one input FLAC/WAV file or directory (or use --list-models)."
        )

    cfg = load_demix_config(args.config)
    runtime = cfg.runtime
    if args.device is not None:
        runtime = replace(runtime, device=args.device)
    if args.model_dir is not None:
        runtime = replace(runtime, model_file_dir=str(args.model_dir))
    if args.no_fp16:
        runtime = replace(runtime, use_native_fp16=False)
    if args.keep_intermediates:
        runtime = replace(runtime, keep_intermediates=True)
    cfg = replace(cfg, runtime=runtime)

    results = demix_batch(
        inputs=args.inputs,
        out_dir=args.out_dir,
        cfg=cfg,
        profile_name=args.profile,
        data_root=args.data_root,
        dry_run=args.dry_run,
        force=args.force,
    )

    if args.as_json:
        json.dump([r.to_dict() for r in results], sys.stdout, indent=2)
        sys.stdout.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
