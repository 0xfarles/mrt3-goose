"""CLI entrypoint for locked multi-stem Rubber Band pitch-shift augmentation."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from mrt3_goose.augment.pitch_shift import augment_slices
from mrt3_goose.config import DEFAULT_AUGMENT_CONFIG_PATH, load_augment_config

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-augment",
        description=(
            "Generate locked multi-stem Rubber Band pitch-shifted 48 kHz stereo slices "
            "(±1, ±2 semitones) with exact sample-count parity across all 4 stems."
        ),
    )
    parser.add_argument(
        "slice_dirs",
        nargs="+",
        type=Path,
        help="Curated slice directory (or parent directory containing slice folders).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination root for augmented slice folders (defaults to config out_dir).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_AUGMENT_CONFIG_PATH,
        help="Path to augmentation YAML config.",
    )
    parser.add_argument(
        "--semitones",
        nargs="+",
        type=float,
        default=None,
        help="Override non-zero semitone shifts (e.g. --semitones -2 -1 1 2).",
    )
    parser.add_argument(
        "--crispness",
        type=int,
        default=None,
        help="Override Rubber Band crispness [0..6].",
    )
    parser.add_argument(
        "--preserve-formant",
        action="store_true",
        default=None,
        help="Enable Rubber Band formant preservation (-F).",
    )
    parser.add_argument(
        "--keep-drums-pitch",
        action="store_true",
        help=(
            "Keep drums unshifted while shifting bass/guitar/other (default shifts all 4 "
            "stems with identical Rubber Band parameters per AGENTS.md Rule 3.4)."
        ),
    )
    parser.add_argument(
        "--qa-manifest",
        type=Path,
        default=None,
        help="Optional qa_manifest.json for bucket filtering & track/energy metadata propagation.",
    )
    parser.add_argument(
        "--audit-decisions",
        type=Path,
        default=None,
        help="Optional audit_decisions.json exported from the HTML ear-audit UI.",
    )
    parser.add_argument(
        "--include-yellow",
        action="store_true",
        help="Also include QA 'yellow' slices when filtering by qa_manifest.json.",
    )
    parser.add_argument(
        "--rubberband-bin",
        type=str,
        default=None,
        help="Path or name of rubberband CLI executable (default: rubberband).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help=(
            "Parallel Rubber Band subprocess workers per slice "
            "(default: min(8, cpu_count); up to 16 saturates all 4 shifts x 4 stems)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate 48 kHz parity and print planned augmentations without running Rubber Band.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-generate augmented slices even if verified 48 kHz outputs already exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_augment_config(args.config)
    if args.semitones is not None:
        cfg = replace(cfg, semitones=tuple(float(s) for s in args.semitones))
    if args.crispness is not None:
        cfg = replace(cfg, crispness=int(args.crispness))
    if args.preserve_formant:
        cfg = replace(cfg, preserve_formant=True)
    if args.keep_drums_pitch:
        cfg = replace(cfg, shift_drums=False)
    if args.rubberband_bin is not None:
        cfg = replace(cfg, rubberband_bin=args.rubberband_bin)
    if args.include_yellow and "yellow" not in cfg.include_buckets:
        cfg = replace(cfg, include_buckets=(*cfg.include_buckets, "yellow"))

    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(cfg.out_dir)
    records, manifest_path = augment_slices(
        slice_inputs=args.slice_dirs,
        out_dir=out_dir,
        cfg=cfg,
        qa_manifest_path=args.qa_manifest,
        audit_decisions_path=args.audit_decisions,
        workers=args.workers,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )

    total_min = sum(r.duration_sec for r in records) / 60.0
    n_aug = sum(1 for r in records if r.status == "augmented")
    n_skip = sum(1 for r in records if r.status == "skipped")
    n_dry = sum(1 for r in records if r.status == "dry_run")
    print(
        f"Augment complete: {len(records)} variants ({total_min:.2f} min) | "
        f"augmented={n_aug} skipped={n_skip} dry_run={n_dry}"
    )
    if manifest_path is not None:
        print(f"Augment manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
