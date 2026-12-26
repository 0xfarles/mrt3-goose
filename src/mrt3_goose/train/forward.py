"""Teacher-forced JAX/Flax MRT3 forward pass and Gate 2 streaming parity reference.

Wraps upstream `third_party/magenta-realtime` (`MagentaRTA2A`, `EncoderDecoder`,
`StreamingEncoderDecoderSampler`) without modifying upstream code:
- Avoids upstream's broken `EncoderDecoder.encode()` (`encoder.layer` -> `AttributeError`)
  by invoking `encoder.body.layer(source, training=training)` directly.
- Supports functional parameter-space LoRA (`apply_lora_deltas`) and training-time
  past-decoder token corruption (responsiveness guard per AGENTS.md Section 5).
- Provides `streaming_teacher_forced_reference()` executing the official upstream
  `StreamingEncoderDecoderSampler.step()` with `FORCED_OUTPUT_CONSTANT` frame-by-frame
  for Gate 2 logit-parity verification across multiple 50-frame sliding-window horizons.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax.linen as nn
import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import optax
import sequence_layers.jax as sl
from magenta_rt.config import DROPOUT_ALPHA_CONSTANT, ModelSpec
from magenta_rt.jax import depthformer
from magenta_rt.jax import model as mrt_model

from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    ENCODER_NUM_CHANNELS,
    NUM_RESERVED_TOKENS,
    TARGET_RVQ_LEVELS,
    TARGET_VOCAB_SIZE,
)
from mrt3_goose.train.lora import LoRAConfig, LoRAPair, apply_lora_deltas


class MagentaRTA2AMicro(mrt_model.MagentaRTA2A):
    """Compact `MagentaRTA2A` architecture preserving 100% of production attention/token contracts.

    Keeps full `max_past_horizon = 50` (encoder, temporal self-attn, temporal cross-attn),
    `use_rope = True`, `use_attention_sink_scalars = True`, `attention_per_dim_scale = False`,
    `DistanceAwareDropout(rate=0.999, alpha=0.9, eval_weighting=True)`, exact 24-channel
    branched MusicCoCa + regular embedder, 12 RVQ codebooks, `sos_id = 0`, and
    `soft_cap_logits = 30.0` so Gate 2 exercises every production mask/RoPE/cache path on CPU.
    """

    encoder_size: ModelSpec = ModelSpec(
        num_layers=2,
        model_dims=64,
        hidden_dims=128,
        num_heads=4,
        dim_per_head=16,
        ffn_use_gated_activation=False,
    )
    decoder_temporal_size: ModelSpec = ModelSpec(
        num_layers=2,
        model_dims=64,
        hidden_dims=128,
        num_heads=4,
        dim_per_head=16,
        ffn_use_gated_activation=False,
    )
    decoder_depth_size: ModelSpec = ModelSpec(
        num_layers=2,
        model_dims=32,
        hidden_dims=64,
        num_heads=2,
        dim_per_head=16,
        ffn_use_gated_activation=False,
    )
    compute_dtype: sl.DType = jnp.float32
    param_dtype: sl.DType = jnp.float32


@dataclass(frozen=True)
class ForwardOutputs:
    """Outputs returned by `teacher_forced_forward`."""

    loss: jax.Array  # scalar float32
    per_rvq_loss: jax.Array  # (12,) float32
    temporal_outputs: jax.Array  # (B, T, D_temporal)
    depth_logits: jax.Array  # (B, T, 12, V) float32 (after soft_cap_logits)


@dataclass(frozen=True)
class StreamingReferenceOutputs:
    """Outputs captured from official upstream `StreamingEncoderDecoderSampler.step()`."""

    temporal_outputs: jax.Array  # (B, T, D_temporal)
    depth_logits: jax.Array  # (B, T, 12, V) float32 (after soft_cap_logits)
    forced_samples: jax.Array  # (B, T, 12) int32


@dataclass(frozen=True)
class ParityReport:
    """Gate 2 streaming-vs-parallel logit-parity comparison summary."""

    batch_size: int
    num_frames: int
    num_codebooks: int
    atol: float
    temporal_max_abs_diff: float
    temporal_mean_abs_diff: float
    logits_max_abs_diff: float
    logits_mean_abs_diff: float
    per_rvq_max_abs_diff: tuple[float, ...]
    window_block_max_abs_diff: tuple[float, ...]
    passed: bool


def build_a2a_encoder_decoder(
    *,
    micro: bool = False,
    compute_dtype: Any = jnp.float32,
    param_dtype: Any = jnp.float32,
    model_overrides: Mapping[str, Any] | None = None,
) -> depthformer.EncoderDecoder:
    """Instantiate upstream `MagentaRTA2A` (or `MagentaRTA2AMicro`) `EncoderDecoder`."""
    base_cls = MagentaRTA2AMicro if micro else mrt_model.MagentaRTA2A
    attrs: dict[str, Any] = {
        "compute_dtype": compute_dtype,
        "param_dtype": param_dtype,
    }
    if model_overrides:
        attrs.update(model_overrides)
    spec_cls = type(f"{base_cls.__name__}Configured", (base_cls,), attrs)
    spec = spec_cls()
    return spec.depthformer_config().make()


def _init_encoder_decoder_method(
    module: depthformer.EncoderDecoder,
    source: sl.Sequence,
    target: sl.Sequence,
) -> Any:
    """Safe init helper bypassing upstream `EncoderDecoder.encode()` bug (`encoder.layer`)."""
    encoded = module.encoder.body.layer(source, training=False)
    constants: dict[str, Any] = {}
    if module.config.conditioning_name is not None:
        constants[module.config.conditioning_name] = encoded
    return module.decoder.layer_with_emits(target, training=False, constants=constants)


def init_a2a_params(
    model: depthformer.EncoderDecoder,
    rng_key: jax.Array,
    *,
    seq_len: int = 4,
) -> dict[str, Any]:
    """Initialize unboxed Flax parameters matching safetensors layout for `EncoderDecoder`."""
    k_params, k_rand = jax.random.split(rng_key)
    dummy_src = sl.Sequence.from_values(
        jnp.full((1, seq_len, ENCODER_NUM_CHANNELS), 7, dtype=jnp.int32)
    )
    dummy_tgt = sl.Sequence.from_values(
        jnp.broadcast_to(
            (NUM_RESERVED_TOKENS + jnp.arange(TARGET_RVQ_LEVELS, dtype=jnp.int32) * CODEBOOK_SIZE)[
                None, None, :
            ],
            (1, seq_len, TARGET_RVQ_LEVELS),
        )
    )
    variables = model.init(
        {"params": k_params, "random": k_rand},
        dummy_src,
        dummy_tgt,
        method=_init_encoder_decoder_method,
    )
    return nn.unbox(variables)


def load_depthformer_params_from_checkpoint(
    checkpoint_path: Path,
    *,
    param_dtype: Any | None = None,
) -> dict[str, Any]:
    """Load `EncoderDecoder` params from `mrt3_base.safetensors` (or depthformer-only file)."""
    import safetensors.flax as safetensors_flax

    flat_weights = safetensors_flax.load_file(str(checkpoint_path))
    nested = flaxtu.unflatten_dict({tuple(k.split("/")): v for k, v in flat_weights.items()})
    if "params" not in nested:
        raise KeyError(
            f"Expected top-level 'params' key in {checkpoint_path}, got {list(nested.keys())}"
        )
    params_root = nested["params"]
    if "depthformer" in params_root:
        df_params = params_root["depthformer"]
    elif "encoder" in params_root and "decoder" in params_root:
        df_params = params_root
    else:
        raise KeyError(
            f"Could not find 'depthformer' or ('encoder', 'decoder') in {checkpoint_path}."
        )
    if param_dtype is not None:
        df_params = jax.tree.map(
            lambda x: x.astype(param_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
            df_params,
        )
    return {"params": df_params}


def _apply_decoder_past_token_corruption(
    target_unique_tokens: jax.Array,
    *,
    dropout_prob: float,
    rng_key: jax.Array,
    mode: str = "random_token",
    sos_id: int = 0,
) -> jax.Array:
    """Corrupt past target tokens fed to temporal decoder to prevent auto-looping.

    Only alters tokens fed as *past* context into the temporal decoder; the ground-truth
    target labels and intra-frame Depthformer inputs remain clean.
    """
    assert 0.0 <= dropout_prob <= 1.0
    if dropout_prob == 0.0:
        return target_unique_tokens

    k_mask, k_tok = jax.random.split(rng_key)
    corrupt_mask = jax.random.bernoulli(k_mask, p=dropout_prob, shape=target_unique_tokens.shape)
    if mode == "sos":
        replacement = jnp.full_like(target_unique_tokens, sos_id)
    elif mode == "random_token":
        raw_rand = jax.random.randint(
            k_tok,
            shape=target_unique_tokens.shape,
            minval=0,
            maxval=CODEBOOK_SIZE,
            dtype=jnp.int32,
        )
        offsets = (
            NUM_RESERVED_TOKENS + jnp.arange(TARGET_RVQ_LEVELS, dtype=jnp.int32) * CODEBOOK_SIZE
        )
        replacement = raw_rand + offsets[None, None, :]
    else:
        raise ValueError(f"Unsupported decoder corruption mode '{mode}'.")
    return jnp.where(corrupt_mask, replacement, target_unique_tokens)


def compute_rvq_cross_entropy_loss(
    depth_logits: jax.Array,
    target_unique_tokens: jax.Array,
    *,
    valid_mask: jax.Array | None = None,
    mask_invalid_codebook_logits: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute scalar and per-RVQ cross-entropy loss over `(B, T, 12, V)` logits.

    Args:
      depth_logits: Float logits of shape `(B, T, 12, V)`.
      target_unique_tokens: Integer unique target codes of shape `(B, T, 12)` in `[6, 12293]`.
      valid_mask: Optional boolean mask of shape `(B, T)` selecting valid timesteps.
      mask_invalid_codebook_logits: If True, masks out logits outside each RVQ level's valid
        codebook slice `[6 + q*1024, 6 + (q+1)*1024)` before softmax (matching inference).
        If False, computes exact full-vocab CE matching upstream `EncoderDecoder.__call__`.
    """
    logits_f32 = depth_logits.astype(jnp.float32)
    num_codebooks = logits_f32.shape[2]
    vocab_size = logits_f32.shape[3]

    if mask_invalid_codebook_logits:
        vocab_idx = jnp.arange(vocab_size, dtype=jnp.int32)[None, :]  # (1, V)
        q_idx = jnp.arange(num_codebooks, dtype=jnp.int32)[:, None]  # (Q, 1)
        lo = NUM_RESERVED_TOKENS + q_idx * CODEBOOK_SIZE
        hi = lo + CODEBOOK_SIZE
        in_range = (vocab_idx >= lo) & (vocab_idx < hi)  # (Q, V)
        large_neg = depthformer.get_large_negative_number(jnp.float32)
        logits_f32 = jnp.where(in_range[None, None, :, :], logits_f32, large_neg)

    # (B, T, Q)
    token_ce = optax.softmax_cross_entropy_with_integer_labels(
        logits=logits_f32,
        labels=target_unique_tokens,
    )
    if valid_mask is not None:
        mask_f32 = valid_mask.astype(jnp.float32)[..., None]  # (B, T, 1)
        denom = jnp.maximum(jnp.sum(mask_f32), 1.0)
        per_rvq_loss = jnp.sum(token_ce * mask_f32, axis=(0, 1)) / denom
        total_loss = jnp.mean(per_rvq_loss)
    else:
        per_rvq_loss = jnp.mean(token_ce, axis=(0, 1))
        total_loss = jnp.mean(per_rvq_loss)
    return total_loss, per_rvq_loss


def _run_transformer_with_remat(
    transformer_mod: Any,
    x: sl.Sequence,
    *,
    training: bool,
    constants: dict[str, Any] | None,
) -> sl.Sequence:
    """Apply `nn.remat` gradient checkpointing around every transformer block `x_layers_i`."""
    for child in transformer_mod.layers:
        remat_block = nn.remat(
            lambda mod, seq, c: mod.layer(seq, training=training, constants=c),
            prevent_cse=False,
        )
        x = remat_block(child, x, constants)
    return x


def _run_serial_with_transformer_remat(
    serial_mod: Any,
    x: sl.Sequence,
    *,
    training: bool,
    constants: dict[str, Any] | None = None,
) -> sl.Sequence:
    """Execute a `sl.Serial` body with per-block `nn.remat` on nested `SLTransformer` modules."""
    for child in serial_mod.layers:
        if getattr(child, "name", None) == "transformer" and hasattr(child, "layers"):
            x = _run_transformer_with_remat(
                child,
                x,
                training=training,
                constants=constants,
            )
        else:
            x = child.layer(x, training=training, constants=constants)
    return x


def _parallel_teacher_forced_method(
    module: depthformer.EncoderDecoder,
    source_seq: sl.Sequence,
    target_seq: sl.Sequence,
    temporal_target_seq: sl.Sequence,
    training: bool,
    use_remat: bool = False,
    dad_alpha: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Parallel teacher-forced forward pass returning `(temporal_outputs, depth_logits)`."""
    # 1. Encoder pass (bypasses upstream EncoderDecoder.encode() bug calling encoder.layer)
    if use_remat:
        encoded = _run_serial_with_transformer_remat(
            module.encoder.body,
            source_seq,
            training=training,
            constants=None,
        )
    else:
        encoded = module.encoder.body.layer(source_seq, training=training)

    constants: dict[str, Any] = {}
    if module.config.conditioning_name is not None:
        constants[module.config.conditioning_name] = encoded
    if dad_alpha is not None:
        constants[DROPOUT_ALPHA_CONSTANT] = jnp.asarray(dad_alpha, dtype=jnp.float32)

    decoder = module.decoder
    batch_size = target_seq.shape[0]
    sos_id = decoder.config.sos_id

    # 2. Left-pad targets by 1 SOS frame:
    #    - temporal_inputs at step t observes SOS (t=0) or target[t-1] (t>=1)
    #      (optionally corrupted via temporal_target_seq during training).
    #    - depth_inputs at step t observes temporal_outputs[t] followed by clean target[t, 0..10].
    padded_temporal = temporal_target_seq.pad_time(
        pad_left=1,
        pad_right=0,
        valid=True,
        pad_value=sos_id,
    )
    embedded_temporal: sl.Sequence = decoder.embedder(padded_temporal, training=training)
    temporal_inputs = embedded_temporal.apply_values(jnp.mean, axis=-2)[:, :-1]

    if use_remat:
        temporal_outputs = _run_serial_with_transformer_remat(
            decoder.temporal_body,
            temporal_inputs,
            training=training,
            constants=constants,
        )
    else:
        temporal_outputs = decoder.temporal_body.layer(
            temporal_inputs,
            training=training,
            constants=constants,
        )

    # Reuse clean embeddings directly when no past-token corruption is active
    if temporal_target_seq is target_seq:
        clean_target_emb = embedded_temporal.values[:, 1:, :-1]
    else:
        padded_clean = target_seq.pad_time(
            pad_left=1,
            pad_right=0,
            valid=True,
            pad_value=sos_id,
        )
        embedded_clean: sl.Sequence = decoder.embedder(padded_clean, training=training)
        clean_target_emb = embedded_clean.values[:, 1:, :-1]

    # 3. 6-layer Depthformer predicting all 12 RVQ codebooks at each frame t
    depth_inputs = sl.Sequence.from_values(
        jnp.concatenate(
            [
                temporal_outputs.values[..., None, :],
                clean_target_emb,
            ],
            axis=-2,
        )
    )
    flat_depth_inputs = depthformer._flatten_batch_time(depth_inputs)
    if use_remat:
        flat_depth_outputs = _run_serial_with_transformer_remat(
            decoder.depth_body,
            flat_depth_inputs,
            training=training,
            constants=None,
        )
    else:
        flat_depth_outputs = decoder.depth_body(flat_depth_inputs, training=training)
    depth_outputs = depthformer._unflatten_batch_time(
        flat_depth_outputs,
        batch_size=batch_size,
    )

    if decoder.config.soft_cap_logits is not None:
        cap = decoder.config.soft_cap_logits
        depth_outputs = depth_outputs.apply_values(lambda v: jnp.tanh(v / cap) * cap)

    return temporal_outputs.values, depth_outputs.values.astype(jnp.float32)


def teacher_forced_forward(
    model: depthformer.EncoderDecoder,
    params: Mapping[str, Any],
    source_tokens: jax.Array,
    target_unique_tokens: jax.Array,
    *,
    training: bool = False,
    rngs: Mapping[str, jax.Array] | None = None,
    lora_params: Mapping[str, LoRAPair] | None = None,
    lora_cfg: LoRAConfig | None = None,
    valid_mask: jax.Array | None = None,
    decoder_token_dropout_prob: float = 0.0,
    decoder_corruption_mode: str = "random_token",
    mask_invalid_codebook_logits: bool = False,
    remat: bool = False,
    dad_alpha: float | None = None,
) -> ForwardOutputs:
    """Run parallel teacher-forced forward pass with optional functional LoRA.

    Args:
      model: Upstream `EncoderDecoder` built by `build_a2a_encoder_decoder`.
      params: Unboxed Flax parameter dict `{'params': ...}` for `EncoderDecoder`.
      source_tokens: `(B, T, 24)` `int32` packed encoder inputs (already shifted by `+7`/`+6`).
      target_unique_tokens: `(B, T, 12)` `int32` unique target codes in `[6, 12293]`,
        already 8-frame look-ahead aligned (`target[t] == accomp[t + 8]`).
      training: Enables stochastic dropout (including `DistanceAwareDropout`) and optional
        past-decoder token corruption.
      rngs: PRNG dict (needs `'dropout'` when `training=True`; optional `'corrupt'` for
        past-decoder token corruption).
      lora_params: Optional functional LoRA adapters from `init_lora_params`.
      lora_cfg: Required when `lora_params` is provided.
      valid_mask: Optional `(B, T)` bool mask for padded batches.
      decoder_token_dropout_prob: Probability of corrupting past target tokens fed to the
        temporal decoder when `training=True` (responsiveness guard per AGENTS.md Section 5).
      decoder_corruption_mode: `"random_token"` or `"sos"`.
      mask_invalid_codebook_logits: Restrict CE softmax per codebook to its 1024-token range.
    """
    assert source_tokens.ndim == 3 and source_tokens.shape[-1] == ENCODER_NUM_CHANNELS, (
        f"Expected source_tokens shape (B, T, {ENCODER_NUM_CHANNELS}), got {source_tokens.shape}"
    )
    assert target_unique_tokens.ndim == 3 and target_unique_tokens.shape[-1] == TARGET_RVQ_LEVELS, (
        f"Expected target_unique_tokens shape (B, T, {TARGET_RVQ_LEVELS}), "
        f"got {target_unique_tokens.shape}"
    )
    assert source_tokens.shape[:2] == target_unique_tokens.shape[:2], (
        f"Batch/time mismatch: source={source_tokens.shape}, target={target_unique_tokens.shape}"
    )
    if valid_mask is not None:
        assert valid_mask.shape == source_tokens.shape[:2], (
            f"Expected valid_mask shape {source_tokens.shape[:2]}, got {valid_mask.shape}"
        )

    eff_params: Mapping[str, Any] = params
    if lora_params is not None:
        if lora_cfg is None:
            raise ValueError("lora_cfg must be provided when lora_params is not None.")
        eff_params = apply_lora_deltas(params, lora_params, lora_cfg)

    mask_bt = (
        jnp.asarray(valid_mask, dtype=jnp.bool_)
        if valid_mask is not None
        else jnp.ones(source_tokens.shape[:2], dtype=jnp.bool_)
    )
    source_seq = sl.Sequence(jnp.asarray(source_tokens, dtype=jnp.int32), mask_bt)
    target_int = jnp.asarray(target_unique_tokens, dtype=jnp.int32)
    target_seq = sl.Sequence(target_int, mask_bt)

    # Past-decoder token corruption can run either during training=True OR decoupled
    # during training=False when an explicit 'corrupt' PRNG key is supplied (avoiding
    # DistanceAwareDropout's stochastic 1/keep_prob variance spikes while keeping the
    # exposure-bias responsiveness guard active).
    apply_corruption = decoder_token_dropout_prob > 0.0 and (
        training or (rngs is not None and "corrupt" in rngs)
    )
    if apply_corruption:
        if rngs is None or ("corrupt" not in rngs and "dropout" not in rngs):
            raise ValueError(
                "rngs with 'corrupt' or 'dropout' key is required when "
                "decoder_token_dropout_prob > 0 and training=True."
            )
        corrupt_key = (
            rngs["corrupt"]
            if "corrupt" in rngs
            else jax.random.fold_in(rngs["dropout"], 7919)
        )
        corrupted = _apply_decoder_past_token_corruption(
            target_int,
            dropout_prob=decoder_token_dropout_prob,
            rng_key=corrupt_key,
            mode=decoder_corruption_mode,
            sos_id=model.config.decoder.sos_id,
        )
        temporal_target_seq = sl.Sequence(corrupted, mask_bt)
    else:
        temporal_target_seq = target_seq

    apply_rngs = {k: v for k, v in rngs.items() if k != "corrupt"} if rngs is not None else None
    if apply_rngs is not None and not apply_rngs:
        apply_rngs = None
    temporal_outputs, depth_logits = model.apply(
        eff_params,
        source_seq,
        target_seq,
        temporal_target_seq,
        training,
        remat,
        dad_alpha,
        rngs=apply_rngs,
        method=_parallel_teacher_forced_method,
    )

    loss, per_rvq_loss = compute_rvq_cross_entropy_loss(
        depth_logits,
        target_int,
        valid_mask=valid_mask,
        mask_invalid_codebook_logits=mask_invalid_codebook_logits,
    )
    return ForwardOutputs(
        loss=loss,
        per_rvq_loss=per_rvq_loss,
        temporal_outputs=temporal_outputs,
        depth_logits=depth_logits,
    )


def _sampler_init_state_method(
    module: depthformer.EncoderDecoder,
    batch_size: int,
    input_spec: sl.ChannelSpec,
    constants: dict[str, Any],
) -> sl.State:
    return module.sampler.get_initial_state(
        batch_size,
        input_spec,
        training=False,
        constants=constants,
    )


def _sampler_step_method(
    module: depthformer.EncoderDecoder,
    x_step: sl.Sequence,
    state: sl.State,
    constants: dict[str, Any],
) -> tuple[sl.Sequence, sl.State]:
    return module.sampler.step(
        x_step,
        state,
        training=False,
        constants=constants,
    )


def streaming_teacher_forced_reference(
    model: depthformer.EncoderDecoder,
    params: Mapping[str, Any],
    source_tokens: jax.Array,
    target_unique_tokens: jax.Array,
    *,
    rng_key: jax.Array | None = None,
    lora_params: Mapping[str, LoRAPair] | None = None,
    lora_cfg: LoRAConfig | None = None,
    dad_alpha: float | None = None,
) -> StreamingReferenceOutputs:
    """Run upstream `StreamingEncoderDecoderSampler.step()` frame-by-frame with forced targets.

    This is the exact streaming inference reference for Gate 2:
    - Initializes encoder + decoder KV caches via `sampler.get_initial_state(...)`.
    - Steps frame-by-frame for `t = 0 .. T - 1` passing `FORCED_OUTPUT_CONSTANT = target[:, t, :]`.
    - Captures sowed `temporal_outputs` and all 12 RVQ `depth_logits` via
      `mutable=['intermediates']`, applying `soft_cap_logits` (which upstream sows
      just prior to soft-capping).
    """
    assert source_tokens.ndim == 3 and source_tokens.shape[-1] == ENCODER_NUM_CHANNELS
    assert target_unique_tokens.ndim == 3 and target_unique_tokens.shape[-1] == TARGET_RVQ_LEVELS
    assert source_tokens.shape[:2] == target_unique_tokens.shape[:2]

    eff_params: Mapping[str, Any] = params
    if lora_params is not None:
        if lora_cfg is None:
            raise ValueError("lora_cfg must be provided when lora_params is not None.")
        eff_params = apply_lora_deltas(params, lora_params, lora_cfg)

    batch_size, num_frames, _ = source_tokens.shape
    num_codebooks = model.config.decoder.num_codebooks
    soft_cap = model.config.decoder.soft_cap_logits

    src_arr = jnp.asarray(source_tokens, dtype=jnp.int32)
    tgt_arr = jnp.asarray(target_unique_tokens, dtype=jnp.int32)
    key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
    input_spec = sl.ChannelSpec(shape=(ENCODER_NUM_CHANNELS,), dtype=jnp.int32)

    state = model.apply(
        eff_params,
        batch_size,
        input_spec,
        {},
        rngs={"random": key},
        method=_sampler_init_state_method,
    )

    temp_const = jnp.ones((batch_size,), dtype=jnp.float32)

    @jax.jit
    def _jit_step(p, x_vals, forced_vals, st, step_rng):
        x_seq = sl.Sequence(x_vals, jnp.ones((batch_size, 1), dtype=jnp.bool_))
        constants = {
            "temperature": temp_const,
            "top_k": None,
            depthformer.FORCED_OUTPUT_CONSTANT: forced_vals,
        }
        if dad_alpha is not None:
            constants[DROPOUT_ALPHA_CONSTANT] = jnp.asarray(dad_alpha, dtype=jnp.float32)
        (sample_seq, new_state), mutable = model.apply(
            p,
            x_seq,
            st,
            constants,
            rngs={"random": step_rng},
            mutable=["intermediates"],
            method=_sampler_step_method,
        )
        dec_inter = mutable["intermediates"]["decoder"]
        # temporal_outputs: tuple of 1 array (B, 1, D)
        t_out = dec_inter["temporal_outputs"][0][:, 0, :]
        # depth_logits: tuple of 12 arrays, each (B, 1, V) -> (B, 12, V)
        raw_logits = jnp.stack(
            [arr[:, 0, :] for arr in dec_inter["depth_logits"]], axis=1
        )
        if soft_cap is not None:
            raw_logits = jnp.tanh(raw_logits / soft_cap) * soft_cap
        return sample_seq.values[:, 0, :], new_state, t_out, raw_logits.astype(jnp.float32)

    temporal_list = []
    logits_list = []
    samples_list = []

    for t in range(num_frames):
        step_rng = jax.random.fold_in(key, t)
        sample_t, state, t_out, logits_t = _jit_step(
            eff_params,
            src_arr[:, t : t + 1, :],
            tgt_arr[:, t, :],
            state,
            step_rng,
        )
        temporal_list.append(t_out)
        logits_list.append(logits_t)
        samples_list.append(sample_t)

    temporal_outputs = jnp.stack(temporal_list, axis=1)  # (B, T, D)
    depth_logits = jnp.stack(logits_list, axis=1)  # (B, T, 12, V)
    forced_samples = jnp.stack(samples_list, axis=1)  # (B, T, 12)

    assert depth_logits.shape == (
        batch_size,
        num_frames,
        num_codebooks,
        TARGET_VOCAB_SIZE,
    ), depth_logits.shape
    assert bool(jnp.array_equal(forced_samples, tgt_arr)), (
        "Streaming sampler did not echo FORCED_OUTPUT_CONSTANT verbatim!"
    )

    return StreamingReferenceOutputs(
        temporal_outputs=temporal_outputs,
        depth_logits=depth_logits,
        forced_samples=forced_samples,
    )


def compare_parallel_vs_streaming(
    model: depthformer.EncoderDecoder,
    params: Mapping[str, Any],
    source_tokens: jax.Array,
    target_unique_tokens: jax.Array,
    *,
    lora_params: Mapping[str, LoRAPair] | None = None,
    lora_cfg: LoRAConfig | None = None,
    atol: float = 1e-4,
    temporal_rtol: float = 1e-6,
    window_block_size: int = 50,
    rng_key: jax.Array | None = None,
    dad_alpha: float | None = None,
) -> ParityReport:
    """Execute Gate 2 comparison between parallel teacher forcing and streaming reference."""
    par = teacher_forced_forward(
        model,
        params,
        source_tokens,
        target_unique_tokens,
        training=False,
        lora_params=lora_params,
        lora_cfg=lora_cfg,
        dad_alpha=dad_alpha,
    )
    ref = streaming_teacher_forced_reference(
        model,
        params,
        source_tokens,
        target_unique_tokens,
        rng_key=rng_key,
        dad_alpha=dad_alpha,
    )

    par_t = np.asarray(jax.device_get(par.temporal_outputs), dtype=np.float32)
    ref_t = np.asarray(jax.device_get(ref.temporal_outputs), dtype=np.float32)
    t_diff = np.abs(par_t - ref_t)
    l_diff = np.abs(
        np.asarray(jax.device_get(par.depth_logits), dtype=np.float32)
        - np.asarray(jax.device_get(ref.depth_logits), dtype=np.float32)
    )

    t_max = float(np.max(t_diff))
    t_mean = float(np.mean(t_diff))
    l_max = float(np.max(l_diff))
    l_mean = float(np.mean(l_diff))
    per_rvq_max = tuple(float(np.max(l_diff[:, :, q, :])) for q in range(l_diff.shape[2]))

    num_frames = int(source_tokens.shape[1])
    block_maxes: list[float] = []
    for start in range(0, num_frames, window_block_size):
        end = min(num_frames, start + window_block_size)
        block_maxes.append(float(np.max(l_diff[:, start:end, :, :])))

    # Unnormalized 2.3B residual stream activations can reach ~10^3 where 1 fp32 ULP is ~1.2e-4,
    # so temporal_outputs uses combined (atol + temporal_rtol * |ref|) while depth_logits stays
    # strictly bounded by absolute `atol`.
    temporal_ok = bool(np.all(t_diff <= (atol + temporal_rtol * np.abs(ref_t))))
    passed = (
        np.isfinite(t_max)
        and np.isfinite(l_max)
        and temporal_ok
        and l_max <= atol
    )
    return ParityReport(
        batch_size=int(source_tokens.shape[0]),
        num_frames=num_frames,
        num_codebooks=int(l_diff.shape[2]),
        atol=float(atol),
        temporal_max_abs_diff=t_max,
        temporal_mean_abs_diff=t_mean,
        logits_max_abs_diff=l_max,
        logits_mean_abs_diff=l_mean,
        per_rvq_max_abs_diff=per_rvq_max,
        window_block_max_abs_diff=tuple(block_maxes),
        passed=passed,
    )
