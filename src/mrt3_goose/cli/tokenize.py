"""CLI entrypoint for offline SpectroStream + MusicCoCa pre-tokenization sharding."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from mrt3_goose.config import DEFAULT_TOKENIZE_CONFIG_PATH, load_tokenize_config
from mrt3_goose.tokenize.codecs import (
    MusicCoCaStyleEncoder,
    create_spectrostream_encoder,
    resolve_codec_backend,
)
from mrt3_goose.tokenize.sharder import shard_slices

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-tokenize",
        description=(
            "Pre-tokenize curated 48 kHz stereo slices into compact .npz token shards "
            "using frozen SpectroStream (MLX on Apple Silicon, JAX on CUDA/CPU) and MusicCoCa."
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
        help="Destination directory for .npz token shards (defaults to config out_dir).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TOKENIZE_CONFIG_PATH,
        help="Path to tokenization YAML config.",
    )
    parser.add_argument(
        "--qa-manifest",
        type=Path,
        default=None,
        help="Optional qa_manifest.json for bucket filtering & slice metadata enrichment.",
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
        "--backend",
        choices=("auto", "mlx", "jax"),
        default=None,
        help="Override SpectroStream backend (default: config value, usually 'auto').",
    )
    parser.add_argument(
        "--magenta-home",
        type=Path,
        default=None,
        help="Override Magenta RT asset root (default: ~/Documents/Magenta/magenta-rt-v3).",
    )
    parser.add_argument(
        "--encoder-weights",
        type=Path,
        default=None,
        help=(
            "Explicit path to spectrostream_encoder_step.mlxfn (mlx) "
            "or encoder.safetensors (jax)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Explicit path to quantizer.safetensors or mrt3_base.safetensors (jax backend).",
    )
    parser.add_argument(
        "--style-workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help=(
            "Parallel CPU threads for MusicCoCa TFLite style window encoding "
            "(default: min(16, cpu_count))."
        ),
    )
    parser.add_argument(
        "--demix-profile",
        type=str,
        default=None,
        help="Demix profile name to record in shard metadata (e.g. 'standard').",
    )
    parser.add_argument(
        "--other-gain-db",
        type=float,
        default=None,
        help="Optional scalar dB gain applied to `other` stem in role sums (default: 0.0).",
    )
    parser.add_argument(
        "--mix-attenuation-db",
        type=float,
        default=None,
        help=(
            "Uniform dB attenuation applied identically to all role mixes for headroom "
            "(default: 0.0; prevents clipping when using positive --other-gain-db)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate 48 kHz parity and print planned shard work without loading codecs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-tokenize slices even if a verified .npz shard already exists.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_tokenize_config(args.config)
    if args.backend is not None:
        cfg = replace(cfg, backend=args.backend)
    if args.demix_profile is not None:
        cfg = replace(cfg, demix_profile=args.demix_profile)
    if args.other_gain_db is not None:
        cfg = replace(cfg, other_gain_db=float(args.other_gain_db))
    if args.mix_attenuation_db is not None:
        cfg = replace(cfg, mix_attenuation_db=float(args.mix_attenuation_db))
    if args.include_yellow and "yellow" not in cfg.include_buckets:
        cfg = replace(cfg, include_buckets=(*cfg.include_buckets, "yellow"))

    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(cfg.out_dir)

    ss_encoder = None
    style_encoder = None
    if not args.dry_run:
        resolved_backend = resolve_codec_backend(cfg.backend)
        logger.info("Initializing frozen codecs (SpectroStream backend=%s)...", resolved_backend)
        ss_encoder = create_spectrostream_encoder(
            resolved_backend,
            magenta_home=args.magenta_home,
            encoder_weights_path=args.encoder_weights,
            quantizer_weights_path=args.checkpoint,
        )
        style_encoder = MusicCoCaStyleEncoder(
            magenta_home=args.magenta_home,
            workers=args.style_workers,
        )
        logger.info("MusicCoCa style encoder initialized with workers=%d.", style_encoder.workers)

    try:
        records, manifest_path = shard_slices(
            slice_inputs=args.slice_dirs,
            out_dir=out_dir,
            cfg=cfg,
            spectrostream_encoder=ss_encoder,
            style_encoder=style_encoder,
            qa_manifest_path=args.qa_manifest,
            audit_decisions_path=args.audit_decisions,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
    finally:
        if style_encoder is not None:
            style_encoder.close()

    total_min = sum(r.duration_sec for r in records) / 60.0
    n_tok = sum(1 for r in records if r.status == "tokenized")
    n_skip = sum(1 for r in records if r.status == "skipped")
    n_dry = sum(1 for r in records if r.status == "dry_run")
    print(
        f"Tokenize complete: {len(records)} slices ({total_min:.2f} min) | "
        f"tokenized={n_tok} skipped={n_skip} dry_run={n_dry}"
    )
    if manifest_path is not None:
        print(f"Shards manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
