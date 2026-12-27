"""Reusable full-length validation chunking and logit-space knob diagnostics.

Provides:
- `compute_logit_knob_metrics_jax`: computes KL divergence, mean-centered logit RMS/L2/MAE
  deltas, and predictive Shannon entropies in float32 (separating probability sharpening
  from true hidden-state knob attenuation).
- `build_shard_chunks`: tiles an entire 8-frame-aligned shard into fixed-length padded chunks
  with boolean `valid_mask` so full-length validation runs in a single JAX JIT compilation.
- `load_frozen_val_slices` & `summarize_val_coverage`: locks exact slice-ID validation sets
  (e.g. `val_v1_frozen`) separate from newly recovered slices (`val_v2_extra`) and logs
  exact shard/track/duration coverage.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    INPUT_RVQ_LEVELS,
    MASK_TOKEN_RAW,
    NUM_RESERVED_TOKENS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    align_input_and_target,
    encode_target_unique_tokens,
    expand_style_windows_to_frames,
    pack_encoder_inputs,
)
from mrt3_goose.train.dataset import LoadedShard


def _slice_valid_rvq_logits(logits: jax.Array) -> jax.Array:
    """Slice `(B, T, Q, V)` MRT3 logits strictly to each RVQ level's 1,024 valid entries.

    At inference time, codebook `q` only ever samples from `[6 + q*1024, 6 + (q+1)*1024)`.
    Slicing before centering/softmax prevents the 91.7% dead unsampled vocab entries from
    diluting logit-space deltas. Leaves smaller synthetic vocab tensors unchanged.
    """
    q_count = int(logits.shape[2])
    vocab_size = int(logits.shape[3])
    needed = NUM_RESERVED_TOKENS + q_count * CODEBOOK_SIZE
    if vocab_size < needed:
        return logits
    slices = [
        logits[
            :,
            :,
            q,
            NUM_RESERVED_TOKENS + q * CODEBOOK_SIZE : NUM_RESERVED_TOKENS + (q + 1) * CODEBOOK_SIZE,
        ]
        for q in range(q_count)
    ]
    return jnp.stack(slices, axis=2)


def compute_logit_knob_metrics_jax(
    logits_p: jax.Array,
    logits_q: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    slice_valid_codebook: bool = True,
) -> dict[str, jax.Array]:
    """Compute float32 KL, centered logit delta (RMS/L2/MAE), and entropies.

    Args:
      logits_p: Logits `(B, T, Q, V)` at condition P (e.g. higher knob value).
      logits_q: Logits `(B, T, Q, V)` at condition Q (e.g. lower knob value).
      valid_mask: Optional boolean mask `(B, T)` over valid timesteps.
      slice_valid_codebook: If True and `V >= 6 + Q*1024`, slice each level `q` to its
        1,024 active codebook logits before softmax and mean-centering.

    Returns:
      Dict of scalar float32 JAX arrays: `kl`, `logit_rms`, `logit_l2`, `logit_mae`,
      `entropy_p`, `entropy_q`.
    """
    p = logits_p.astype(jnp.float32)
    q = logits_q.astype(jnp.float32)
    if slice_valid_codebook:
        p = _slice_valid_rvq_logits(p)
        q = _slice_valid_rvq_logits(q)
    lp = jax.nn.log_softmax(p, axis=-1)
    lq = jax.nn.log_softmax(q, axis=-1)
    probs_p = jnp.exp(lp)
    probs_q = jnp.exp(lq)

    kl_tok = jnp.sum(probs_p * (lp - lq), axis=-1)  # (B, T, Q)
    ent_p_tok = -jnp.sum(probs_p * lp, axis=-1)
    ent_q_tok = -jnp.sum(probs_q * lq, axis=-1)

    # Mean-center across vocab so arbitrary constant per-token logit shifts cancel out
    p_c = p - jnp.mean(p, axis=-1, keepdims=True)
    q_c = q - jnp.mean(q, axis=-1, keepdims=True)
    diff = p_c - q_c
    sq = diff * diff
    logit_rms_tok = jnp.sqrt(jnp.mean(sq, axis=-1))
    logit_l2_tok = jnp.sqrt(jnp.sum(sq, axis=-1))
    logit_mae_tok = jnp.mean(jnp.abs(diff), axis=-1)

    def _reduce(tok_arr: jax.Array) -> jax.Array:
        if valid_mask is None:
            return jnp.mean(tok_arr)
        m = valid_mask.astype(jnp.float32)[..., None]  # (B, T, 1)
        denom = jnp.maximum(jnp.sum(m) * float(tok_arr.shape[-1]), 1.0)
        return jnp.sum(tok_arr * m) / denom

    return {
        "kl": _reduce(kl_tok),
        "logit_rms": _reduce(logit_rms_tok),
        "logit_l2": _reduce(logit_l2_tok),
        "logit_mae": _reduce(logit_mae_tok),
        "entropy_p": _reduce(ent_p_tok),
        "entropy_q": _reduce(ent_q_tok),
    }


def compute_per_frame_rvq_ce_jax(
    depth_logits: jax.Array,
    target_unique_tokens: jax.Array,
    *,
    slice_valid_codebook: bool = True,
) -> jax.Array:
    """Return float32 per-frame cross-entropy `(B, T)` over active 1,024-entry RVQ codebooks.

    Does not touch any sequence `valid_mask`, so callers can slice `(B, T)` cleanly into
    arbitrary position bands (e.g., `0:50`, `50:250`, `250:500`, `500:1000`) after one
    full-context forward pass.
    """
    logits = depth_logits.astype(jnp.float32)
    q_count = int(logits.shape[2])
    vocab_size = int(logits.shape[3])
    needed = NUM_RESERVED_TOKENS + q_count * CODEBOOK_SIZE
    if slice_valid_codebook and vocab_size >= needed:
        logits = _slice_valid_rvq_logits(logits)
        offsets = (
            NUM_RESERVED_TOKENS + jnp.arange(q_count, dtype=jnp.int32) * CODEBOOK_SIZE
        )
        labels = target_unique_tokens.astype(jnp.int32) - offsets[None, None, :]
    else:
        labels = target_unique_tokens.astype(jnp.int32)
    token_ce = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=labels)
    return jnp.mean(token_ce, axis=-1)  # (B, T)


def compute_banded_ce_jax(
    depth_logits: jax.Array,
    target_unique_tokens: jax.Array,
    bands: Sequence[tuple[int, int]],
    *,
    slice_valid_codebook: bool = True,
) -> tuple[jax.Array, ...]:
    """Return per-band mean cross-entropy scalars for each `(lo, hi)` frame interval."""
    per_frame = compute_per_frame_rvq_ce_jax(
        depth_logits,
        target_unique_tokens,
        slice_valid_codebook=slice_valid_codebook,
    )
    return tuple(jnp.mean(per_frame[:, lo:hi]) for lo, hi in bands)


def compute_banded_knob_metrics_jax(
    logits_p: jax.Array,
    logits_q: jax.Array,
    bands: Sequence[tuple[int, int]],
    *,
    slice_valid_codebook: bool = True,
) -> tuple[dict[str, jax.Array], ...]:
    """Compute per-band KL, sqrt(KL), active-1024 logit RMS/MAE, and entropies in float32."""
    p = logits_p.astype(jnp.float32)
    q = logits_q.astype(jnp.float32)
    if slice_valid_codebook:
        p = _slice_valid_rvq_logits(p)
        q = _slice_valid_rvq_logits(q)
    lp = jax.nn.log_softmax(p, axis=-1)
    lq = jax.nn.log_softmax(q, axis=-1)
    probs_p = jnp.exp(lp)
    probs_q = jnp.exp(lq)

    kl_tok = jnp.sum(probs_p * (lp - lq), axis=-1)  # (B, T, Q)
    ent_p_tok = -jnp.sum(probs_p * lp, axis=-1)
    ent_q_tok = -jnp.sum(probs_q * lq, axis=-1)

    p_c = p - jnp.mean(p, axis=-1, keepdims=True)
    q_c = q - jnp.mean(q, axis=-1, keepdims=True)
    diff = p_c - q_c
    logit_rms_tok = jnp.sqrt(jnp.mean(diff * diff, axis=-1))
    logit_mae_tok = jnp.mean(jnp.abs(diff), axis=-1)

    out: list[dict[str, jax.Array]] = []
    for lo, hi in bands:
        kl_b = jnp.mean(kl_tok[:, lo:hi, :])
        out.append(
            {
                "kl": kl_b,
                "sqrt_kl": jnp.sqrt(jnp.maximum(kl_b, 0.0)),
                "logit_rms": jnp.mean(logit_rms_tok[:, lo:hi, :]),
                "logit_mae": jnp.mean(logit_mae_tok[:, lo:hi, :]),
                "entropy_p": jnp.mean(ent_p_tok[:, lo:hi, :]),
                "entropy_q": jnp.mean(ent_q_tok[:, lo:hi, :]),
            }
        )
    return tuple(out)


def _tile_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[0] >= target_len:
        return arr[:target_len]
    reps = int(np.ceil(target_len / max(1, arr.shape[0])))
    tiled = np.concatenate([arr] * reps, axis=0)
    return tiled[:target_len]


def build_shard_chunks(
    loaded: LoadedShard,
    role: str,
    chunk_frames: int,
    cfg_tuple: tuple[float, float, float],
    *,
    full_length: bool = True,
    style_rvq_levels: int = 4,
    mask_guitar: bool = False,
    override_guitar_tokens: np.ndarray | None = None,
    override_style_tokens: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Tile a shard into fixed-size padded chunks `(src, tgt, valid_mask, n_valid)`.

    Right-pads short trailing chunks to `chunk_frames` with `valid_mask=False` so a single
    JIT-compiled forward pass handles every chunk with zero recompilation.
    """
    assert chunk_frames > 0
    sh = loaded.shard
    ga, ta = align_input_and_target(
        sh.guitar_tokens, sh.role_tokens[role], lookahead_frames=sh.lookahead_frames
    )
    total_frames = int(ga.shape[0])
    assert total_frames > 0

    g_full = (
        _tile_to_length(override_guitar_tokens, total_frames)
        if override_guitar_tokens is not None
        else ga
    )
    if override_style_tokens is not None:
        st_full = _tile_to_length(override_style_tokens, total_frames).copy()
    else:
        st_full = expand_style_windows_to_frames(
            sh.style_tokens, num_frames=total_frames, style_hop_frames=sh.style_hop_frames
        ).copy()

    k_style = max(0, min(STYLE_RVQ_LEVELS, int(style_rvq_levels)))
    if k_style < STYLE_RVQ_LEVELS:
        st_full[:, k_style:] = MASK_TOKEN_RAW

    starts = list(range(0, total_frames, chunk_frames)) if full_length else [0]
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

    for s0 in starts:
        s1 = min(s0 + chunk_frames, total_frames)
        n_valid = s1 - s0
        if n_valid <= 0:
            continue

        g_seg = g_full[s0:s1]
        t_seg = ta[s0:s1]
        st_seg = st_full[s0:s1]

        if n_valid < chunk_frames:
            g_pad = np.full((chunk_frames, INPUT_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
            t_pad = np.zeros((chunk_frames, TARGET_RVQ_LEVELS), dtype=np.int32)
            st_pad = np.full((chunk_frames, STYLE_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
            mask = np.zeros((chunk_frames,), dtype=np.bool_)
            g_pad[:n_valid] = g_seg
            t_pad[:n_valid] = t_seg
            st_pad[:n_valid] = st_seg
            mask[:n_valid] = True
            g_use, t_use, st_use = g_pad, t_pad, st_pad
        else:
            mask = np.ones((chunk_frames,), dtype=np.bool_)
            g_use, t_use, st_use = g_seg, t_seg, st_seg

        src = pack_encoder_inputs(
            style_tokens=st_use,
            guitar_tokens=g_use,
            role_id=role,
            cfg_musiccoca=cfg_tuple[0],
            cfg_audio=cfg_tuple[1],
            cfg_role=cfg_tuple[2],
            mask_guitar=mask_guitar,
        )
        tgt = encode_target_unique_tokens(t_use)
        chunks.append((src[None], tgt[None], mask[None], n_valid))

    return chunks


def load_frozen_val_slices(path: Path) -> dict[str, set[str]]:
    """Load frozen slice-ID sets from a YAML manifest (e.g. `configs/val_v1_frozen.yaml`)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in frozen val slices manifest {path}.")

    def _s(key: str) -> set[str]:
        vals = raw.get(key) or []
        return {str(v).strip() for v in vals if str(v).strip()}

    legacy = _s("legacy_2022_val_slices")
    ha = _s("holdout_a_slices")
    hb = _s("holdout_b_slices")
    extra = _s("slices")
    all_s = legacy | ha | hb | extra
    if not all_s:
        raise ValueError(f"Frozen val slices manifest {path} contains 0 slice IDs.")
    return {
        "all": all_s,
        "legacy_2022_val": legacy,
        "holdout_a": ha,
        "holdout_b": hb,
    }


def summarize_val_coverage(shards: Sequence[LoadedShard]) -> dict[str, object]:
    """Summarize shard count, track count, total aligned duration, and per-track breakdown."""
    tracks: dict[str, dict[str, float]] = {}
    for s in shards:
        rec = tracks.setdefault(s.track_id, {"slices": 0, "sec": 0.0})
        rec["slices"] += 1
        rec["sec"] += float(s.aligned_duration_sec)
    total_sec = sum(float(s.aligned_duration_sec) for s in shards)
    return {
        "num_shards": len(shards),
        "num_tracks": len(tracks),
        "total_sec": round(total_sec, 1),
        "per_track": {
            tid: {"slices": int(r["slices"]), "sec": round(r["sec"], 1)}
            for tid, r in sorted(tracks.items())
        },
    }
