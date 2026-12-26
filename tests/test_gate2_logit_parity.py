"""Gate 2 — 10-Second (250-Frame) Streaming vs. Parallel Logit-Parity Unit Tests.

Verifies AGENTS.md Gate 2 before any GPU training:
- Feeds an identical 10-second (250-frame = 5x the 50-frame sliding-window horizon!)
  8-frame-aligned tokenized clip through:
    (a) Official upstream `StreamingEncoderDecoderSampler.step()` with `FORCED_OUTPUT_CONSTANT`
    (b) Parallel `teacher_forced_forward()` with zeroed LoRA (`B = 0`)
- Exercises full production A2A attention/mask mechanics (`max_past_horizon = 50`, RoPE,
  attention sink scalars, `DistanceAwareDropout(0.999, 0.9, eval_weighting=True)`,
  24-channel branched MusicCoCa + regular embedder, 12 RVQ Depthformer, `soft_cap_logits = 30.0`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    INPUT_RVQ_LEVELS,
    LOOKAHEAD_FRAMES,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    align_input_and_target,
    encode_target_unique_tokens,
    pack_encoder_inputs,
)
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    compare_parallel_vs_streaming,
    init_a2a_params,
    streaming_teacher_forced_reference,
    teacher_forced_forward,
)
from mrt3_goose.train.lora import LoRAConfig, apply_lora_deltas, init_lora_params


def _make_aligned_a2a_clip(
    num_frames: int,
    *,
    seed: int,
    include_masked_frames: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Generate a realistic 8-frame-aligned A2A (source, target_unique) pair."""
    rng = np.random.default_rng(seed)
    raw_len = num_frames + LOOKAHEAD_FRAMES
    raw_guitar = rng.integers(0, CODEBOOK_SIZE, size=(raw_len, INPUT_RVQ_LEVELS), dtype=np.int32)
    raw_target = rng.integers(0, CODEBOOK_SIZE, size=(raw_len, TARGET_RVQ_LEVELS), dtype=np.int32)

    guitar_aligned, target_aligned = align_input_and_target(
        raw_guitar, raw_target, lookahead_frames=LOOKAHEAD_FRAMES
    )
    style_frames = rng.integers(
        0, CODEBOOK_SIZE, size=(num_frames, STYLE_RVQ_LEVELS), dtype=np.int32
    )
    role_ids = rng.integers(0, 7, size=(num_frames,), dtype=np.int32)

    if include_masked_frames and num_frames >= 20:
        # Inject masked (-1) tokens across style, guitar, and role to test dropout-row handling
        style_frames[10:15, :] = -1
        guitar_aligned[20:23, :] = -1
        role_ids[30:35] = -1

    cfg_mc = np.linspace(-1.0, 4.0, num_frames)
    cfg_aud = np.linspace(0.0, 2.0, num_frames)
    cfg_role = np.linspace(4.0, -1.0, num_frames)

    source = pack_encoder_inputs(
        style_tokens=style_frames,
        guitar_tokens=guitar_aligned,
        role_id=role_ids,
        cfg_musiccoca=cfg_mc,
        cfg_audio=cfg_aud,
        cfg_role=cfg_role,
    )
    target_unique = encode_target_unique_tokens(target_aligned)
    return (
        jnp.asarray(source[None, :, :], dtype=jnp.int32),
        jnp.asarray(target_unique[None, :, :], dtype=jnp.int32),
    )


def test_gate2_10s_250_frames_streaming_vs_parallel_logit_parity() -> None:
    """CRITICAL Gate 2: 250-frame (10s = 5x 50-frame window) parity with zeroed LoRA (B = 0)."""
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    params = init_a2a_params(model, jax.random.PRNGKey(2026))

    lora_cfg = LoRAConfig(rank=8, alpha=16.0, target_scope="temporal_decoder", dtype="float32")
    lora_params = init_lora_params(params, lora_cfg, jax.random.PRNGKey(2027))

    source_tokens, target_unique = _make_aligned_a2a_clip(250, seed=42, include_masked_frames=True)

    report = compare_parallel_vs_streaming(
        model,
        params,
        source_tokens,
        target_unique,
        lora_params=lora_params,
        lora_cfg=lora_cfg,
        atol=1e-4,
        window_block_size=50,
        rng_key=jax.random.PRNGKey(2028),
    )

    assert report.num_frames == 250
    assert report.num_codebooks == 12
    assert len(report.window_block_max_abs_diff) == 5  # 5 x 50-frame sliding windows
    assert report.passed, (
        f"Gate 2 FAILED: temporal_max={report.temporal_max_abs_diff:.3e}, "
        f"logits_max={report.logits_max_abs_diff:.3e}, "
        f"blocks={report.window_block_max_abs_diff}"
    )
    assert report.temporal_max_abs_diff < 1e-4
    assert report.logits_max_abs_diff < 1e-4
    assert all(v < 1e-4 for v in report.window_block_max_abs_diff)
    assert all(v < 1e-4 for v in report.per_rvq_max_abs_diff)


def test_gate2_nonzero_lora_matches_merged_streaming_across_window_boundary() -> None:
    """Non-zero LoRA (B != 0) shifts logits and matches LoRA-merged streaming past frame 50."""
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    params = init_a2a_params(model, jax.random.PRNGKey(101))

    lora_cfg = LoRAConfig(rank=4, alpha=8.0, target_scope="temporal_decoder", dtype="float32")
    lora_zero = init_lora_params(params, lora_cfg, jax.random.PRNGKey(102))

    # Perturb B != 0 across all temporal decoder adapters
    keys = jax.random.split(jax.random.PRNGKey(103), len(lora_zero))
    lora_nonzero = {
        k: {
            "A": pair["A"],
            "B": jax.random.normal(sk, pair["B"].shape, dtype=jnp.float32) * 0.05,
        }
        for (k, pair), sk in zip(lora_zero.items(), keys, strict=True)
    }

    # 65 frames strictly crosses the 50-frame local sliding-window boundary
    source_tokens, target_unique = _make_aligned_a2a_clip(65, seed=99, include_masked_frames=False)

    par_lora = teacher_forced_forward(
        model,
        params,
        source_tokens,
        target_unique,
        training=False,
        lora_params=lora_nonzero,
        lora_cfg=lora_cfg,
    )
    ref_base = streaming_teacher_forced_reference(
        model, params, source_tokens, target_unique, rng_key=jax.random.PRNGKey(104)
    )
    merged_params = apply_lora_deltas(params, lora_nonzero, lora_cfg)
    ref_merged = streaming_teacher_forced_reference(
        model, merged_params, source_tokens, target_unique, rng_key=jax.random.PRNGKey(104)
    )

    # LoRA must strictly move logits away from base
    diff_vs_base = float(jnp.max(jnp.abs(par_lora.depth_logits - ref_base.depth_logits)))
    assert diff_vs_base > 1e-3, f"Non-zero LoRA produced negligible logit change: {diff_vs_base}"

    # Parallel + LoRA must match Streaming + merged weights across the 50-frame boundary
    diff_vs_merged = float(jnp.max(jnp.abs(par_lora.depth_logits - ref_merged.depth_logits)))
    assert diff_vs_merged < 1e-4, f"LoRA parallel vs merged streaming drift: {diff_vs_merged}"


def test_decoder_past_token_corruption_responsiveness_guard() -> None:
    """Verify training-only past-decoder token corruption alters temporal outputs cleanly."""
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    params = init_a2a_params(model, jax.random.PRNGKey(500))
    source_tokens, target_unique = _make_aligned_a2a_clip(24, seed=501, include_masked_frames=False)

    # At eval (training=False), corruption probability is ignored (deterministic)
    eval_clean = teacher_forced_forward(
        model, params, source_tokens, target_unique, training=False, decoder_token_dropout_prob=0.0
    )
    eval_with_prob = teacher_forced_forward(
        model, params, source_tokens, target_unique, training=False, decoder_token_dropout_prob=0.9
    )
    np.testing.assert_array_equal(
        np.asarray(eval_clean.depth_logits),
        np.asarray(eval_with_prob.depth_logits),
    )

    # At training=True with identical dropout RNG, past-token corruption alters temporal outputs
    rngs_train = {
        "dropout": jax.random.PRNGKey(700),
        "corrupt": jax.random.PRNGKey(701),
    }
    train_clean = teacher_forced_forward(
        model,
        params,
        source_tokens,
        target_unique,
        training=True,
        rngs=rngs_train,
        decoder_token_dropout_prob=0.0,
    )
    train_corrupt = teacher_forced_forward(
        model,
        params,
        source_tokens,
        target_unique,
        training=True,
        rngs=rngs_train,
        decoder_token_dropout_prob=0.5,
    )
    # Step t=0 sees SOS (unchanged), while t >= 1 sees corrupted past target frames!
    t0_diff = float(
        jnp.max(jnp.abs(train_clean.temporal_outputs[:, 0] - train_corrupt.temporal_outputs[:, 0]))
    )
    later_diff = float(
        jnp.max(
            jnp.abs(train_clean.temporal_outputs[:, 1:] - train_corrupt.temporal_outputs[:, 1:])
        )
    )
    assert t0_diff < 1e-5, f"Expected t=0 (SOS) unaffected by past corruption, got {t0_diff}"
    assert later_diff > 1e-3, (
        f"Expected t>=1 temporal outputs to change under corruption, got {later_diff}"
    )
    assert bool(jnp.isfinite(train_corrupt.loss))

    # Decoupled mode: training=False (deterministic DistanceAwareDropout) + explicit 'corrupt' RNG
    decoupled = teacher_forced_forward(
        model,
        params,
        source_tokens,
        target_unique,
        training=False,
        rngs={"corrupt": jax.random.PRNGKey(701)},
        decoder_token_dropout_prob=0.5,
    )
    dec_t0 = float(
        jnp.max(jnp.abs(eval_clean.temporal_outputs[:, 0] - decoupled.temporal_outputs[:, 0]))
    )
    dec_later = float(
        jnp.max(jnp.abs(eval_clean.temporal_outputs[:, 1:] - decoupled.temporal_outputs[:, 1:]))
    )
    assert dec_t0 < 1e-5
    assert dec_later > 1e-3


def test_gate2_dad_alpha_1_0_and_temporal_plus_depth_lora_parity() -> None:
    """Verify Gate 2 parity at Hello A2A's dad_alpha=1.0 and temporal_decoder_and_depth scope."""
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    params = init_a2a_params(model, jax.random.PRNGKey(800))

    lora_cfg = LoRAConfig(
        rank=4, alpha=8.0, target_scope="temporal_decoder_and_depth", dtype="float32"
    )
    lora_zero = init_lora_params(params, lora_cfg, jax.random.PRNGKey(801))
    # Confirm depth_body adapters are included while encoder remains frozen
    assert any("depth_body" in k for k in lora_zero)
    assert any("temporal_body" in k for k in lora_zero)
    assert not any(k.startswith("params/encoder/") for k in lora_zero)

    keys = jax.random.split(jax.random.PRNGKey(802), len(lora_zero))
    lora_nonzero = {
        k: {
            "A": pair["A"],
            "B": jax.random.normal(sk, pair["B"].shape, dtype=jnp.float32) * 0.05,
        }
        for (k, pair), sk in zip(lora_zero.items(), keys, strict=True)
    }

    source_tokens, target_unique = _make_aligned_a2a_clip(65, seed=803, include_masked_frames=False)

    # Confirm dad_alpha=1.0 strictly differs from default dad_alpha=0.9
    out_09 = teacher_forced_forward(
        model, params, source_tokens, target_unique, training=False, dad_alpha=0.9
    )
    out_10 = teacher_forced_forward(
        model, params, source_tokens, target_unique, training=False, dad_alpha=1.0
    )
    assert float(jnp.max(jnp.abs(out_10.depth_logits - out_09.depth_logits))) > 1e-3

    # Verify streaming vs parallel parity at dad_alpha=1.0 with non-zero temporal+depth LoRA
    par_10 = teacher_forced_forward(
        model,
        params,
        source_tokens,
        target_unique,
        training=False,
        lora_params=lora_nonzero,
        lora_cfg=lora_cfg,
        dad_alpha=1.0,
    )
    merged = apply_lora_deltas(params, lora_nonzero, lora_cfg)
    ref_10 = streaming_teacher_forced_reference(
        model, merged, source_tokens, target_unique, rng_key=jax.random.PRNGKey(804), dad_alpha=1.0
    )
    assert float(jnp.max(jnp.abs(par_10.depth_logits - ref_10.depth_logits))) < 1e-4
