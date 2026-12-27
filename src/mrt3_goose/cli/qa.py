"""CLI entrypoint for vocal-free slicing, dual-metric bleed scoring, and HTML audit generation."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from mrt3_goose.audio import (
    TARGET_SAMPLE_RATE,
    read_strict_48k_stereo,
    verify_stems_on_disk,
    write_pcm_48k,
)
from mrt3_goose.config import DEFAULT_QA_CONFIG_PATH, load_qa_config
from mrt3_goose.qa.audit_html import build_audit_html, extract_worst_5s_clips
from mrt3_goose.qa.bleed import BleedReport, score_slice_bleed, write_qa_manifests
from mrt3_goose.qa.slicer import slice_vocal_free_segments

logger = logging.getLogger(__name__)

REQUIRED_QA_STEMS = ("vocals", "drums", "bass", "guitar", "other")


def _discover_stem_dirs(inputs: Sequence[Path]) -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Stem directory does not exist: {p}")
        if not p.is_dir():
            raise ValueError(f"Expected a stem directory, got file: {p}")
        if all((p / f"{s}.wav").exists() for s in REQUIRED_QA_STEMS):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                dirs.append(p)
        else:
            for child in sorted(p.rglob("vocals.wav")):
                cand = child.parent
                if all((cand / f"{s}.wav").exists() for s in REQUIRED_QA_STEMS):
                    rc = cand.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        dirs.append(cand)
    return dirs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-qa",
        description=(
            "Run vocal-free instrumental slicing (1-4 min), dual-metric guitar-to-keys "
            "bleed scoring, and zero-dependency worst-5s HTML audit UI generation."
        ),
    )
    parser.add_argument(
        "stem_dirs",
        nargs="+",
        type=Path,
        help="Demixed track stem folder(s) or a parent directory containing them.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/qa"),
        help="Output directory for qa_manifest.{csv,json}, audit/index.html, and optional slices.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_QA_CONFIG_PATH,
        help="Path to QA YAML configuration file.",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=None,
        help="Override slicer minimum duration in seconds (e.g., 45 or 60).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Override slicer maximum duration in seconds (default 240).",
    )
    parser.add_argument(
        "--write-slices",
        action="store_true",
        help="Write curated 48 kHz stereo slice stems (drums/bass/guitar/other) to out_dir/slices.",
    )
    return parser


def run_qa_pipeline(
    stem_dirs: Sequence[Path],
    out_dir: Path,
    cfg,
    *,
    write_slices: bool = False,
) -> tuple[list[BleedReport], Path, Path, Path]:
    """Run slicing, bleed scoring, worst-5s clip extraction, and HTML audit generation."""
    track_dirs = _discover_stem_dirs(stem_dirs)
    if not track_dirs:
        raise FileNotFoundError(
            f"No complete demixed stem directories found under {[str(p) for p in stem_dirs]}."
        )

    out_dir = Path(out_dir)
    audit_dir = out_dir / "audit"
    clips_dir = audit_dir / "clips"
    slices_dir = out_dir / "slices"

    reports: list[BleedReport] = []
    for tdir in track_dirs:
        track_id = tdir.name
        stem_paths = {name: tdir / f"{name}.wav" for name in REQUIRED_QA_STEMS}
        ok, frames, reason = verify_stems_on_disk(stem_paths, expected_sr=TARGET_SAMPLE_RATE)
        if not ok:
            raise ValueError(f"Track '{track_id}' failed 48 kHz parity check: {reason}")

        vocals = read_strict_48k_stereo(stem_paths["vocals"])
        drums = read_strict_48k_stereo(stem_paths["drums"])
        bass = read_strict_48k_stereo(stem_paths["bass"])
        guitar = read_strict_48k_stereo(stem_paths["guitar"])
        other = read_strict_48k_stereo(stem_paths["other"])

        # Accompaniment + guitar instrumental energy for vocal-free & silence gating
        instrumental = (
            drums.astype(np.float64)
            + bass.astype(np.float64)
            + guitar.astype(np.float64)
            + other.astype(np.float64)
        ).astype(np.float32)

        segments = slice_vocal_free_segments(
            track_id=track_id,
            vocals=vocals,
            accompaniment=instrumental,
            cfg=cfg.slicer,
        )
        logger.info(
            "Track %s (%.1f min): found %d vocal-free slices (%.1f min curated)",
            track_id,
            frames / float(TARGET_SAMPLE_RATE) / 60.0,
            len(segments),
            sum(s.duration_sec for s in segments) / 60.0,
        )

        for seg in segments:
            a, b = seg.start_sample, seg.end_sample
            g_seg = guitar[a:b]
            o_seg = other[a:b]
            d_seg = drums[a:b]
            b_seg = bass[a:b]
            rep = score_slice_bleed(
                seg, g_seg, o_seg, cfg.bleed, drums_slice=d_seg, bass_slice=b_seg
            )
            reports.append(rep)

            extract_worst_5s_clips(
                rep,
                guitar_slice=g_seg,
                other_slice=o_seg,
                clips_dir=clips_dir,
                window_sec=cfg.bleed.worst_window_sec,
            )

            if write_slices:
                s_out = slices_dir / rep.slice_id
                write_pcm_48k(s_out / "drums.wav", drums[a:b], subtype="PCM_24")
                write_pcm_48k(s_out / "bass.wav", bass[a:b], subtype="PCM_24")
                write_pcm_48k(s_out / "guitar.wav", g_seg, subtype="PCM_24")
                write_pcm_48k(s_out / "other.wav", o_seg, subtype="PCM_24")

    csv_path, json_path = write_qa_manifests(reports, out_dir=out_dir, cfg=cfg.bleed)
    if reports:
        silent_other_cnt = sum(
            1 for r in reports if r.other_rms_dbfs < cfg.bleed.buckets.min_other_rms_dbfs
        )
        if silent_other_cnt > 0:
            pct = 100.0 * silent_other_cnt / len(reports)
            log_fn = logger.error if pct >= 25.0 else logger.warning
            log_fn(
                "Dead-stem guardrail triggered on %d/%d slices (%.1f%%) with "
                "other_rms_dbfs < %.1f dBFS (flagged red). Verify demix Stage 2 / dereverb!",
                silent_other_cnt,
                len(reports),
                pct,
                cfg.bleed.buckets.min_other_rms_dbfs,
            )
        active_keys_cnt = sum(1 for r in reports if r.other_rms_dbfs >= -45.0)
        active_keys_pct = 100.0 * active_keys_cnt / len(reports)
        logger.info(
            "Active-keys coverage: %d/%d slices (%.1f%%) have other_rms_dbfs >= -45.0 dBFS.",
            active_keys_cnt,
            len(reports),
            active_keys_pct,
        )
        if len(reports) >= 4 and active_keys_pct < 15.0:
            logger.error(
                "Batch-level dead-keys guardrail: only %d/%d slices (%.1f%%) have active keys "
                ">= -45.0 dBFS! Verify demix Stage 2 / dereverb before training.",
                active_keys_cnt,
                len(reports),
                active_keys_pct,
            )
    html_path = build_audit_html(
        reports,
        audit_dir=audit_dir,
        dataset_id=out_dir.resolve().name,
        thresholds=asdict(cfg.bleed.buckets),
    )
    return reports, csv_path, json_path, html_path


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_qa_config(args.config)
    slicer = cfg.slicer
    if args.min_duration is not None:
        slicer = replace(slicer, min_duration_sec=args.min_duration)
    if args.max_duration is not None:
        slicer = replace(slicer, max_duration_sec=args.max_duration)
    cfg = replace(cfg, slicer=slicer)

    reports, csv_path, json_path, html_path = run_qa_pipeline(
        stem_dirs=args.stem_dirs,
        out_dir=args.out_dir,
        cfg=cfg,
        write_slices=args.write_slices,
    )

    g_cnt = sum(1 for r in reports if r.bucket == "green")
    y_cnt = sum(1 for r in reports if r.bucket == "yellow")
    r_cnt = sum(1 for r in reports if r.bucket == "red")
    total_min = sum(r.duration_sec for r in reports) / 60.0
    print(
        f"QA complete: {len(reports)} slices ({total_min:.1f} min) | "
        f"green={g_cnt} yellow={y_cnt} red={r_cnt}"
    )
    print(f"Manifest CSV : {csv_path}")
    print(f"Manifest JSON: {json_path}")
    print(f"Audit HTML   : {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
