#!/usr/bin/env python3
"""Export curated Goose Accomp-Only prompts & glide ramps to Hello A2A user presets.

Writes native Hello A2A `<preset_id>.json` files into:
    ~/Documents/Magenta/magenta-rt-v3/a2a_presets/
and ladder/glide manifests into:
    ~/Documents/Magenta/magenta-rt-v3/a2a_presets/ladders/<ladder_id>.json

Hello A2A's `HelloA2aController.mm` only scans top-level `*.json` files inside
`a2a_presets/`, so ladder manifests in `ladders/` remain invisible to Hello A2A
while being discovered automatically by `com.mrt3:mrt-core`'s `PresetStore`.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import yaml

from mrt3_goose.export.a2a_presets import (
    DEFAULT_PRESETS_DIR,
    MUSICCOCA_VOCAB_SIZE,
    NUM_MUSICCOCA_TOKENS,
    SAFE_ID_RE,
    VALID_ROLES,
    LiveMusicCoCaEncoder,
    StyleEncoder,
    atomic_write_json,
    build_preset_payload,
    export_gain_ladder_from_slice,
    export_preset_packs,
    l2_normalize,
    load_rung_audio,
    prepare_musiccoca_10s_mono_16k,
    sample_piecewise_glide,
    slerp_unit,
    validate_preset_id,
    validate_roles,
    validate_tokens,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_PRESETS_DIR",
    "MUSICCOCA_VOCAB_SIZE",
    "NUM_MUSICCOCA_TOKENS",
    "SAFE_ID_RE",
    "VALID_ROLES",
    "LiveMusicCoCaEncoder",
    "StyleEncoder",
    "atomic_write_json",
    "build_preset_payload",
    "export_gain_ladder_from_slice",
    "export_preset_packs",
    "l2_normalize",
    "load_rung_audio",
    "prepare_musiccoca_10s_mono_16k",
    "sample_piecewise_glide",
    "slerp_unit",
    "validate_preset_id",
    "validate_roles",
    "validate_tokens",
]

logger = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path("configs/a2a_preset_packs.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export curated Goose Accomp-Only ladders & glide ramps to Hello A2A presets."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PRESETS_DIR)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--glide-steps", type=int, default=None)
    parser.add_argument(
        "--no-glide", action="store_true", help="Skip generating glide_* stepping stones."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Encode and validate without writing files."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    encoder = LiveMusicCoCaEncoder(lazy=False)
    summary = export_preset_packs(
        config,
        out_dir=args.out_dir,
        encoder=encoder,
        repo_root=args.repo_root,
        glide_steps_override=args.glide_steps,
        no_glide=args.no_glide,
        dry_run=args.dry_run,
    )
    elapsed = time.perf_counter() - t0
    logger.info(
        "Export complete in %.1fs: %d presets across %d ladders (dry_run=%s) -> %s",
        elapsed,
        summary["preset_count"],
        summary["ladder_count"],
        summary["dry_run"],
        summary["out_dir"],
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
