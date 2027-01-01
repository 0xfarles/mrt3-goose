"""CLI entrypoint for merging LoRA adapters and exporting Hello A2A `.mlxfn` models."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from mrt3_goose.export.merge_export import DEFAULT_EXPORT_BITS, merge_and_export_mlxfn

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-export",
        description=(
            "Merge a trained LoRA adapter into mrt3_base.safetensors and export a quantized "
            "Apple Silicon .mlxfn bundle for Hello A2A (defaults to 8-bit for M5 Pro)."
        ),
    )
    parser.add_argument(
        "--output-name",
        required=True,
        type=str,
        help=(
            "Exported model name (writes <output-dir>/<output-name>/<output-name>.mlxfn). "
            "Auto-prefixed with 'mrt3_' for Hello A2A discovery unless --exact-name is passed."
        ),
    )
    parser.add_argument(
        "--exact-name",
        action="store_true",
        help="Do not auto-prepend 'mrt3_' to --output-name (note: Hello A2A hides non-mrt3_ dirs).",
    )
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        default=None,
        help=(
            "Path to base mrt3_base.safetensors "
            "(default: <magenta-home>/checkpoints/mrt3_base.safetensors)."
        ),
    )
    parser.add_argument(
        "--lora",
        type=Path,
        default=None,
        help="Path to trained LoRA adapter .safetensors (omit to export unadapted base model).",
    )
    parser.add_argument(
        "--lora-strength",
        type=float,
        default=1.0,
        help="Adapter merge strength in (0, 2] (default: 1.0; e.g. 0.5 for lighter Goose flavor).",
    )
    parser.add_argument(
        "--lora-late",
        type=Path,
        default=None,
        help="Optional late LoRA .safetensors for fp32 trajectory/submodule blending with --lora.",
    )
    parser.add_argument(
        "--lambda-attn",
        type=float,
        default=None,
        help="Interpolation weight in [0, 1] from --lora (0) to --lora-late (1) on attention.",
    )
    parser.add_argument(
        "--lambda-ffn",
        type=float,
        default=None,
        help="Interpolation weight in [0, 1] from --lora (0) to --lora-late (1) on FFN layers.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(2, 3, 4, 5, 6, 8, 16, 32),
        default=DEFAULT_EXPORT_BITS,
        help="Quantization bit width (default: 8 for M5 Pro; use 4 --group-size 64 for base M5).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help=(
            "Quantization group size "
            "(default: 64 for 8-bit, 32 for 4-bit; pass 64 for 4-bit g64)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for exported .mlxfn bundles "
            "(default: ~/Documents/Magenta/magenta-rt-v3/models)."
        ),
    )
    parser.add_argument(
        "--reference-model-dir",
        type=Path,
        default=None,
        help=(
            "Reference Hello A2A model directory to mirror signature metadata from "
            "(default: <magenta-home>/models/mrt3_base)."
        ),
    )
    parser.add_argument(
        "--magenta-home",
        type=Path,
        default=None,
        help="Override Magenta RT asset root (default: ~/Documents/Magenta/magenta-rt-v3).",
    )
    parser.add_argument(
        "--num-cfgs",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="Override number of CFG negative passes (default: mirrored from reference model).",
    )
    parser.add_argument(
        "--dad-alpha",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override DAD alpha inference control flag (default: mirrored from reference model).",
    )
    parser.add_argument(
        "--logit-guidance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override unified batch=1+2 logit-guidance export flag (default: mirrored).",
    )
    parser.add_argument(
        "--output-tokens",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override intermediate SpectroStream token output flag (default: mirrored).",
    )
    parser.add_argument(
        "--merged-ckpt-out",
        type=Path,
        default=None,
        help="Optional persistent path to save the merged full-precision .safetensors checkpoint.",
    )
    parser.add_argument(
        "--keep-merged-ckpt",
        action="store_true",
        help="Keep the temporary merged .safetensors next to the exported model.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate checkpoint, LoRA adapter, and mirrored signature without exporting.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.base_ckpt is not None:
        base_ckpt = Path(args.base_ckpt)
    elif args.magenta_home is not None:
        base_ckpt = Path(args.magenta_home) / "checkpoints" / "mrt3_base.safetensors"
    else:
        from magenta_rt import paths as mrt_paths

        base_ckpt = Path(mrt_paths.checkpoints_dir()) / "mrt3_base.safetensors"

    output_name = args.output_name.strip()
    if not args.exact_name and output_name and not output_name.startswith("mrt3_"):
        prefixed = f"mrt3_{output_name}"
        logger.warning(
            "Hello A2A filters models to 'mrt3_*' (MagentaModelDownloader.mm); "
            "prefixing --output-name '%s' -> '%s' (pass --exact-name to override).",
            output_name,
            prefixed,
        )
        output_name = prefixed

    summary = merge_and_export_mlxfn(
        base_ckpt_path=base_ckpt,
        lora_adapter_path=args.lora,
        output_name=output_name,
        lora_strength=args.lora_strength,
        lora_late_adapter_path=args.lora_late,
        lambda_attn=args.lambda_attn,
        lambda_ffn=args.lambda_ffn,
        output_dir=args.output_dir,
        magenta_home=args.magenta_home,
        bits=args.bits,
        group_size=args.group_size,
        reference_model_dir=args.reference_model_dir,
        num_cfgs=args.num_cfgs,
        dad_alpha=args.dad_alpha,
        logit_guidance=args.logit_guidance,
        output_tokens=args.output_tokens,
        merged_ckpt_path=args.merged_ckpt_out,
        keep_merged_ckpt=args.keep_merged_ckpt,
        dry_run=args.dry_run,
    )

    if summary.dry_run:
        print(
            f"Export dry-run OK: {summary.output_name} "
            f"({summary.bits}-bit g{summary.group_size}, strength={summary.lora_strength:.2f}) | "
            f"num_cfgs={summary.signature.num_cfgs} dad_alpha={summary.signature.dad_alpha} "
            f"logit_guidance={summary.signature.logit_guidance}"
        )
    else:
        print(
            f"Export complete ({summary.elapsed_sec:.1f}s, "
            f"strength={summary.lora_strength:.2f}): {summary.mlxfn_path}\n"
            f"State metadata: {summary.state_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
