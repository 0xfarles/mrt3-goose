"""CLI entrypoint for Gate 2 streaming-vs-parallel logit-parity verification."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    INPUT_RVQ_LEVELS,
    LOOKAHEAD_FRAMES,
    ROLE_NAMES,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    align_input_and_target,
    encode_target_unique_tokens,
    expand_style_windows_to_frames,
    pack_encoder_inputs,
)
from mrt3_goose.tokenize.sharder import load_token_shard
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    compare_parallel_vs_streaming,
    init_a2a_params,
    load_depthformer_params_from_checkpoint,
)
from mrt3_goose.train.lora import LoRAConfig, init_lora_params

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrt3-verify-parity",
        description=(
            "Gate 2 Logit-Parity Verifier: compares parallel teacher_forced_forward() "
            "(with zeroed LoRA B=0) against official StreamingEncoderDecoderSampler.step()."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to full mrt3_base.safetensors checkpoint. Omit to run MagentaRTA2AMicro.",
    )
    parser.add_argument(
        "--shard",
        type=Path,
        default=None,
        help=(
            "Optional pre-tokenized .npz slice shard to feed real tokens "
            "instead of synthetic ones."
        ),
    )
    parser.add_argument(
        "--role",
        choices=ROLE_NAMES,
        default="bass+drums+other",
        help="Target role to test when --shard is provided (default: bass+drums+other).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=250,
        help="Number of 25 Hz frames to compare (default: 250 = 10 seconds = 5x 50-frame window).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help=(
            "Compute dtype (default: float32 with highest IEEE matmul precision so CUDA TF32 "
            "and 7-bit bfloat16 ULP noise do not mask real parity bugs)."
        ),
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help=(
            "Max allowed absolute logit difference "
            "(default: 1e-4 for float32, 1.0 for bfloat16)."
        ),
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="Rank of zero-initialized LoRA adapters attached to parallel forward pass.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic tokens / model init.",
    )
    return parser


def _build_inputs(
    *,
    shard_path: Path | None,
    role: str,
    num_frames: int,
    seed: int,
) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    if shard_path is not None:
        shard = load_token_shard(shard_path)
        if role not in shard.role_tokens:
            raise KeyError(
                f"Role '{role}' not found in shard {shard_path}. "
                f"Available: {sorted(shard.role_tokens.keys())}"
            )
        guitar_aligned, target_aligned = align_input_and_target(
            shard.guitar_tokens,
            shard.role_tokens[role],
            lookahead_frames=shard.lookahead_frames,
        )
        t_use = min(num_frames, int(guitar_aligned.shape[0]))
        guitar_aligned = guitar_aligned[:t_use]
        target_aligned = target_aligned[:t_use]
        style_frames = expand_style_windows_to_frames(
            shard.style_tokens,
            num_frames=t_use,
            style_hop_frames=shard.style_hop_frames,
        )
        source_2d = pack_encoder_inputs(
            style_tokens=style_frames,
            guitar_tokens=guitar_aligned,
            role_id=role,
            cfg_musiccoca=1.4,
            cfg_audio=0.6,
            cfg_role=3.6,
        )
        target_2d = encode_target_unique_tokens(target_aligned)
    else:
        raw_len = num_frames + LOOKAHEAD_FRAMES
        raw_guitar = rng.integers(
            0, CODEBOOK_SIZE, size=(raw_len, INPUT_RVQ_LEVELS), dtype=np.int32
        )
        raw_target = rng.integers(
            0, CODEBOOK_SIZE, size=(raw_len, TARGET_RVQ_LEVELS), dtype=np.int32
        )
        guitar_aligned, target_aligned = align_input_and_target(
            raw_guitar, raw_target, lookahead_frames=LOOKAHEAD_FRAMES
        )
        style_frames = rng.integers(
            0, CODEBOOK_SIZE, size=(num_frames, STYLE_RVQ_LEVELS), dtype=np.int32
        )
        # Vary CFG tokens across frames to exercise all encoder channels
        cfg_mc = np.linspace(-1.0, 4.0, num_frames)
        cfg_aud = np.linspace(0.0, 2.0, num_frames)
        cfg_role = np.linspace(-1.0, 4.0, num_frames)
        source_2d = pack_encoder_inputs(
            style_tokens=style_frames,
            guitar_tokens=guitar_aligned,
            role_id=role,
            cfg_musiccoca=cfg_mc,
            cfg_audio=cfg_aud,
            cfg_role=cfg_role,
        )
        target_2d = encode_target_unique_tokens(target_aligned)

    return (
        jnp.asarray(source_2d[None, :, :], dtype=jnp.int32),
        jnp.asarray(target_2d[None, :, :], dtype=jnp.int32),
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    micro = args.checkpoint is None
    dtype_str = args.dtype or "float32"
    if dtype_str == "float32":
        # Prevent NVIDIA Ampere/Ada/Hopper GPUs from downgrading float32 matmuls to 10-bit TF32
        jax.config.update("jax_default_matmul_precision", "highest")
    compute_dtype = jnp.float32 if dtype_str == "float32" else jnp.bfloat16
    atol = args.atol if args.atol is not None else (1e-4 if dtype_str == "float32" else 1.0)

    t0 = time.perf_counter()
    model = build_a2a_encoder_decoder(
        micro=micro,
        compute_dtype=compute_dtype,
        param_dtype=jnp.float32,
    )
    if micro:
        logger.info("Building MagentaRTA2AMicro (compute_dtype=%s)...", dtype_str)
        params = init_a2a_params(model, jax.random.PRNGKey(args.seed))
    else:
        logger.info(
            "Loading full MagentaRTA2A checkpoint %s (compute_dtype=%s)...",
            args.checkpoint,
            dtype_str,
        )
        params = load_depthformer_params_from_checkpoint(args.checkpoint)

    lora_cfg = LoRAConfig(rank=args.lora_rank, alpha=float(args.lora_rank * 2), dtype=dtype_str)
    lora_params = init_lora_params(params, lora_cfg, jax.random.PRNGKey(args.seed + 1))

    source_tokens, target_unique = _build_inputs(
        shard_path=args.shard,
        role=args.role,
        num_frames=args.frames,
        seed=args.seed,
    )
    logger.info(
        "Running Gate 2 parity over T=%d frames (%.1fs @ 25 Hz) with %d zeroed LoRA targets...",
        int(source_tokens.shape[1]),
        int(source_tokens.shape[1]) / 25.0,
        len(lora_params),
    )

    report = compare_parallel_vs_streaming(
        model,
        params,
        source_tokens,
        target_unique,
        lora_params=lora_params,
        lora_cfg=lora_cfg,
        atol=atol,
        rng_key=jax.random.PRNGKey(args.seed + 2),
    )
    elapsed = time.perf_counter() - t0

    status = "PASS" if report.passed else "FAIL"
    print(f"Gate 2 Logit-Parity [{status}] ({elapsed:.2f}s)")
    print(f"  Frames tested        : {report.num_frames} ({report.num_frames / 25.0:.1f}s)")
    print(f"  Tolerance (atol)     : {report.atol:.2e}")
    print(
        f"  Temporal max/mean err: {report.temporal_max_abs_diff:.3e} / "
        f"{report.temporal_mean_abs_diff:.3e}"
    )
    print(
        f"  Logits   max/mean err: {report.logits_max_abs_diff:.3e} / "
        f"{report.logits_mean_abs_diff:.3e}"
    )
    print(
        "  50-frame block maxes : "
        + ", ".join(f"b{i}={v:.2e}" for i, v in enumerate(report.window_block_max_abs_diff))
    )
    print(
        "  Per-RVQ logit maxes  : "
        + ", ".join(f"q{q}={v:.2e}" for q, v in enumerate(report.per_rvq_max_abs_diff))
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
