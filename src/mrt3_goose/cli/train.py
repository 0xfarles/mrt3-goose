"""CLI entrypoint for JAX/Flax MRT3 LoRA SFT training."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from mrt3_goose.config import DEFAULT_TRAIN_CONFIG_PATH, load_train_config
from mrt3_goose.train.dataset import load_holdout_manifest
from mrt3_goose.train.loop import run_lora_training

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-train",
        description=(
            "Fine-tune Magenta RealTime 3 (A2A) temporal decoder via functional JAX/Flax LoRA "
            "on pre-tokenized 25 Hz .npz shards."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TRAIN_CONFIG_PATH,
        help="Path to LoRA training YAML config (e.g. configs/train_lora_default.yaml).",
    )
    parser.add_argument(
        "--shards-dir",
        nargs="+",
        type=Path,
        default=None,
        help="One or more .npz shard files or directories (defaults to config shards_dir).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to frozen mrt3_base.safetensors checkpoint (required unless --micro).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for LoRA checkpoints and JSONL metrics.",
    )
    parser.add_argument(
        "--micro",
        action="store_true",
        help="Run on MagentaRTA2AMicro (2 layers, 64d) for fast local CPU smoke tests.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Exact crash resume from an existing run/checkpoints dir or matching latest adapter.",
    )
    parser.add_argument(
        "--init-from-lora",
        type=Path,
        default=None,
        help="Initialize step-0 LoRA weights from an existing .safetensors with fresh AdamW state.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override maximum optimizer steps.",
    )
    parser.add_argument(
        "--window-frames",
        type=int,
        default=None,
        help="Override training crop length in 25 Hz frames (e.g. 500=20s, 1000=40s).",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Override micro-batch size per gradient accumulation step.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Override gradient accumulation steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override peak learning rate.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Override LoRA rank (alpha scales proportionally if --alpha omitted).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Override LoRA alpha.",
    )
    parser.add_argument(
        "--target-scope",
        choices=(
            "depth_decoder",
            "temporal_decoder",
            "temporal_decoder_and_depth",
            "temporal_decoder_and_encoder",
            "all_transformers",
        ),
        default=None,
        help="Override LoRA target scope (default: temporal_decoder).",
    )
    parser.add_argument(
        "--no-self-attn",
        action="store_true",
        help="Freeze self-attention projections (adapt cross-attention + FFN only).",
    )
    parser.add_argument(
        "--no-cross-attn",
        action="store_true",
        help="Freeze cross-attention projections (preserve live guitar/encoder listening).",
    )
    parser.add_argument(
        "--style-mask-prob",
        type=float,
        default=None,
        help="Override style modality masking probability during training.",
    )
    parser.add_argument(
        "--guitar-mask-prob",
        type=float,
        default=None,
        help="Override input-guitar modality masking probability during training.",
    )
    parser.add_argument(
        "--role-mask-prob",
        type=float,
        default=None,
        help="Override target-role modality masking probability during training.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=None,
        help="Override checkpoint save cadence in steps.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Override validation eval cadence in steps.",
    )
    parser.add_argument(
        "--dad-alpha",
        type=float,
        default=None,
        help=(
            "Override DistanceAwareDropout alpha during training "
            "(e.g. 1.0 matches Hello A2A; defaults to eval_dad_alpha if unset)."
        ),
    )
    parser.add_argument(
        "--eval-dad-alpha",
        type=float,
        default=None,
        help=(
            "Override DistanceAwareDropout alpha during validation/step-0 anchor "
            "(e.g. 1.0 to validate at Hello A2A defaults when training at 0.9)."
        ),
    )
    parser.add_argument(
        "--decoder-token-dropout",
        type=float,
        default=None,
        help="Override past-decoder token corruption prob (decoupled from stochastic dropout).",
    )
    parser.add_argument(
        "--max-shifted-prob",
        type=float,
        default=None,
        help="Cap total sampling mass assigned to pitch-shifted (__p+-N) shards (e.g. 0.5 or 0.0).",
    )
    parser.add_argument(
        "--cfg-plain",
        action="store_true",
        help="Train at plain-conditional CFG point (0, 0, 0) to test distilled guidance retention.",
    )
    parser.add_argument(
        "--style-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=None,
        help="Override style CFG sampling range (e.g. 0.6 2.6).",
    )
    parser.add_argument(
        "--audio-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=None,
        help="Override input-audio CFG sampling range (e.g. 0.3 1.4).",
    )
    parser.add_argument(
        "--role-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=None,
        help="Override target-role CFG sampling range (e.g. 2.0 4.0).",
    )
    parser.add_argument(
        "--style-suffix-prob-k4",
        type=float,
        default=None,
        help="Override probability of masking style RVQ levels to Hello A2A default k=4.",
    )
    parser.add_argument(
        "--style-suffix-prob-k6",
        type=float,
        default=None,
        help="Override probability of masking style RVQ levels to k=6.",
    )
    parser.add_argument(
        "--style-suffix-prob-k12",
        type=float,
        default=None,
        help="Override probability of keeping all 12 style RVQ levels.",
    )
    parser.add_argument(
        "--frozen-style-prob",
        type=float,
        default=None,
        help=(
            "Probability of replacing time-varying style tokens with one constant disjoint "
            "style window from the same shard (matches Hello A2A frozen 10s prompt)."
        ),
    )
    parser.add_argument(
        "--explicit-val-tracks",
        nargs="+",
        type=str,
        default=None,
        help="Explicit canonical track_ids to hold out for validation (overrides random split).",
    )
    parser.add_argument(
        "--holdout-manifest",
        type=Path,
        default=None,
        help="YAML holdout manifest pinning explicit validation tracks across scaling runs.",
    )
    parser.add_argument(
        "--dropout",
        dest="dropout_override",
        action="store_true",
        default=None,
        help="Force dropout_enabled=True (pairs cleanly with --dad-alpha 1.0 for 0.1 dropout).",
    )
    parser.add_argument(
        "--no-dropout",
        dest="dropout_override",
        action="store_false",
        help="Force dropout_enabled=False.",
    )
    parser.add_argument(
        "--compute-dtype",
        choices=("float32", "bfloat16", "float16"),
        default=None,
        help="Override forward compute dtype.",
    )
    parser.add_argument(
        "--no-remat",
        action="store_true",
        help="Disable per-transformer-block gradient checkpointing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override PRNG seed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate shards, split, and schedule without allocating weights or training.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_train_config(args.config)
    lora = cfg.lora
    data = cfg.data
    optim = cfg.optim
    loop = cfg.loop

    if args.rank is not None:
        new_alpha = args.alpha if args.alpha is not None else float(args.rank * 2)
        lora = replace(lora, rank=args.rank, alpha=new_alpha)
    elif args.alpha is not None:
        lora = replace(lora, alpha=args.alpha)
    if args.target_scope is not None:
        lora = replace(lora, target_scope=args.target_scope)
    if args.no_self_attn:
        lora = replace(lora, include_self_attention=False)
    if args.no_cross_attn:
        lora = replace(lora, include_cross_attention=False)

    if args.window_frames is not None:
        data = replace(data, window_frames=args.window_frames)
    if args.max_shifted_prob is not None:
        data = replace(data, max_shifted_prob=args.max_shifted_prob)
    if args.cfg_plain:
        data = replace(
            data,
            style_range=(0.0, 0.0),
            audio_range=(0.0, 0.0),
            role_range=(0.0, 0.0),
        )
    if args.style_range is not None:
        data = replace(data, style_range=(float(args.style_range[0]), float(args.style_range[1])))
    if args.audio_range is not None:
        data = replace(data, audio_range=(float(args.audio_range[0]), float(args.audio_range[1])))
    if args.role_range is not None:
        data = replace(data, role_range=(float(args.role_range[0]), float(args.role_range[1])))
    suffix_updates: dict[str, float] = {}
    if args.style_suffix_prob_k4 is not None:
        suffix_updates["style_suffix_prob_k4"] = float(args.style_suffix_prob_k4)
    if args.style_suffix_prob_k6 is not None:
        suffix_updates["style_suffix_prob_k6"] = float(args.style_suffix_prob_k6)
    if args.style_suffix_prob_k12 is not None:
        suffix_updates["style_suffix_prob_k12"] = float(args.style_suffix_prob_k12)
    if suffix_updates:
        data = replace(data, **suffix_updates)
    if args.frozen_style_prob is not None:
        data = replace(data, frozen_style_prob=float(args.frozen_style_prob))
    if args.holdout_manifest is not None:
        hm = load_holdout_manifest(args.holdout_manifest)
        data = replace(data, explicit_val_tracks=hm["all"], allow_missing_explicit_val=True)
    if args.explicit_val_tracks is not None:
        data = replace(
            data,
            explicit_val_tracks=tuple(args.explicit_val_tracks),
            allow_missing_explicit_val=False,
        )
    if args.style_mask_prob is not None:
        data = replace(data, style_mask_prob=args.style_mask_prob)
    if args.guitar_mask_prob is not None:
        data = replace(data, guitar_mask_prob=args.guitar_mask_prob)
    if args.role_mask_prob is not None:
        data = replace(data, role_mask_prob=args.role_mask_prob)
    if args.lr is not None:
        min_lr = min(optim.min_learning_rate, args.lr)
        optim = replace(optim, learning_rate=args.lr, min_learning_rate=min_lr)

    if args.max_steps is not None:
        loop = replace(loop, max_steps=args.max_steps)
    if args.save_every is not None:
        loop = replace(loop, save_every=args.save_every)
    if args.eval_every is not None:
        loop = replace(loop, eval_every=args.eval_every)
    if args.micro_batch_size is not None:
        loop = replace(loop, micro_batch_size=args.micro_batch_size)
    if args.grad_accum_steps is not None:
        loop = replace(loop, grad_accum_steps=args.grad_accum_steps)
    if args.dad_alpha is not None:
        loop = replace(loop, dad_alpha=args.dad_alpha)
    if args.eval_dad_alpha is not None:
        loop = replace(loop, eval_dad_alpha=args.eval_dad_alpha)
    if args.dropout_override is not None:
        loop = replace(loop, dropout_enabled=args.dropout_override)
    if args.decoder_token_dropout is not None:
        loop = replace(loop, decoder_token_dropout_prob=args.decoder_token_dropout)
    if args.compute_dtype is not None:
        loop = replace(loop, compute_dtype=args.compute_dtype)
    elif args.micro:
        # Micro CPU smoke runs default cleanly to float32 unless user explicitly set dtype
        loop = replace(loop, compute_dtype="float32", base_param_dtype="float32")
    if args.no_remat:
        loop = replace(loop, remat=False)
    if args.seed is not None:
        loop = replace(loop, seed=args.seed)

    shard_inputs = list(args.shards_dir) if args.shards_dir else [Path(cfg.shards_dir)]
    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(cfg.loop.out_dir)
    cfg = replace(
        cfg,
        shards_dir=",".join(str(p) for p in shard_inputs),
        lora=lora,
        data=data,
        optim=optim,
        loop=replace(loop, out_dir=str(out_dir)),
    )

    result = run_lora_training(
        cfg,
        shard_inputs=shard_inputs,
        checkpoint_path=args.checkpoint,
        out_dir=out_dir,
        micro=args.micro,
        resume_from=args.resume_from,
        init_from_lora=args.init_from_lora,
        dry_run=args.dry_run,
    )

    if result.dry_run:
        print(
            f"Dry-run OK: train_shards={result.num_train_shards}, "
            f"val_shards={result.num_val_shards}, max_steps={cfg.loop.max_steps}"
        )
    else:
        print(
            f"Train complete: steps={result.start_step}->{result.final_step} | "
            f"loss {result.initial_loss:.4f} -> {result.final_loss:.4f} | "
            f"elapsed={result.elapsed_sec:.2f}s | adapter={result.latest_adapter_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
