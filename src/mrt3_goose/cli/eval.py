"""CLI entrypoint for Gate 4 ear-first batch evaluation and HTML A/B listening UI."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from mrt3_goose.export.batch_eval import (
    EvalModelSpec,
    EvalRenderSettings,
    run_batch_eval,
)
from mrt3_goose.tokenize.alignment import ROLE_NAMES

logger = logging.getLogger(__name__)


def _parse_model_spec(raw: str) -> EvalModelSpec:
    """Parse either `label=mlxfn_name` or bare `mlxfn_name`."""
    if "=" in raw:
        label, mlxfn_name = raw.split("=", 1)
        label, mlxfn_name = label.strip(), mlxfn_name.strip()
        if not label or not mlxfn_name:
            raise argparse.ArgumentTypeError(
                f"Invalid --models entry '{raw}'. Expected 'mlxfn_name' or 'label=mlxfn_name'."
            )
        return EvalModelSpec(label=label, mlxfn_name=mlxfn_name)
    cleaned = raw.strip()
    if not cleaned:
        raise argparse.ArgumentTypeError("Model name cannot be empty.")
    return EvalModelSpec(label=cleaned, mlxfn_name=cleaned)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-eval",
        description=(
            "Gate 4 Ear-First Batch Eval: render held-out Goose guitar solos and dry user "
            "guitar clips across candidate .mlxfn models and generate a local HTML A/B player."
        ),
    )
    parser.add_argument(
        "guitar_inputs",
        nargs="+",
        type=Path,
        help="Guitar .wav/.flac file(s) or directory containing held-out guitar clips.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        type=_parse_model_spec,
        help=(
            "Exported .mlxfn model names under models_dir (optionally 'Label=mlxfn_name'), "
            "e.g. --models Base=mrt3_base Gate3=mrt3_goose_gate3_s400."
        ),
    )
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=ROLE_NAMES,
        default=["bass+drums+other"],
        help="Target accompaniment roles to render (default: bass+drums+other).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval/latest"),
        help="Destination folder for rendered 48 kHz WAVs and index.html A/B player.",
    )
    parser.add_argument(
        "--style-prompt",
        type=str,
        default="jam band funk rock live electric guitar groove",
        help="MusicCoCa text prompt for style conditioning (use '' to disable).",
    )
    parser.add_argument(
        "--style-audio",
        type=Path,
        default=None,
        help="Optional reference audio file for MusicCoCa style conditioning (overrides prompt).",
    )
    parser.add_argument(
        "--style-rvq-levels",
        type=int,
        default=4,
        help="Active MusicCoCa RVQ levels (default: 4, matching Hello A2A; pass 6 or 12 for more).",
    )
    parser.add_argument(
        "--use-style-mapper",
        action="store_true",
        help="Enable MusicCoCa text->audio mapper (off by default, matching Hello A2A).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--cfg-musiccoca", type=float, default=1.4)
    parser.add_argument("--cfg-audio", type=float, default=0.6)
    parser.add_argument("--cfg-role", type=float, default=3.6)
    parser.add_argument(
        "--dad-alpha",
        type=float,
        default=1.0,
        help="DistanceAwareDropout Coherence alpha (default: 1.0, matching Hello A2A).",
    )
    parser.add_argument(
        "--accomp-delay-frames",
        type=int,
        default=7,
        help=(
            "Frames (40 ms each) to delay generated accomp for beat alignment "
            "(default: 7 = 280 ms)."
        ),
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=None,
        help="Optional max clip duration in seconds for quick auditioning.",
    )
    parser.add_argument(
        "--magenta-home",
        type=Path,
        default=None,
        help="Override Magenta RT asset root (default: ~/Documents/Magenta/magenta-rt-v3).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned eval renders without loading MLX models.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-render existing WAV outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = EvalRenderSettings(
        temperature=args.temperature,
        top_k=args.top_k,
        cfg_musiccoca=args.cfg_musiccoca,
        cfg_audio=args.cfg_audio,
        cfg_role=args.cfg_role,
        dad_alpha=args.dad_alpha,
        style_rvq_levels=args.style_rvq_levels,
        use_style_mapper=args.use_style_mapper,
        style_prompt=args.style_prompt if args.style_prompt else None,
        style_audio_path=args.style_audio,
        max_duration_sec=args.max_duration_sec,
        accomp_delay_frames=args.accomp_delay_frames,
    )
    results, html_path = run_batch_eval(
        guitar_inputs=args.guitar_inputs,
        models=args.models,
        roles=args.roles,
        out_dir=args.out_dir,
        settings=settings,
        magenta_home=args.magenta_home,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )

    print(
        f"Eval complete: {len(results)} renders "
        f"(rendered={sum(1 for r in results if r.status == 'rendered')}, "
        f"skipped={sum(1 for r in results if r.status == 'skipped')}, "
        f"dry_run={sum(1 for r in results if r.status == 'dry_run')})"
    )
    if html_path is not None:
        print(f"Open HTML A/B Ear-Eval Player: open {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
