"""Pure-NumPy 8-frame look-ahead alignment and MRT3 A2A encoder/target token packing.

All constants and offset math strictly match upstream `third_party/magenta-realtime`:
- `magenta_rt/config.py`: `MUSICCOCA`, `INPUT_SPECTROSTREAM`, `ROLE`, `SPECTROSTREAM`,
  and the three `CFG_CONDITIONING_A2A_*` token configs.
- `magenta_rt/jax/system.py`: `discretize_cfg`, `convert_from_unique_codes`,
  `MagentaRTSystem._build_conditioning`.
- `examples/hello_a2a/HelloA2aProcessor.h`: `kTokenContentLeadFrames = 8` (320 ms at 25 Hz).

Zero JAX or MLX imports so this module stays fast and usable across CPU/MLX/CUDA workers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrt3_goose.audio import TARGET_SAMPLE_RATE

# ---------------------------------------------------------------------------
# Upstream MRT3 A2A codec & framing constants
# ---------------------------------------------------------------------------

FRAME_RATE_HZ: int = 25
FRAME_SAMPLES: int = TARGET_SAMPLE_RATE // FRAME_RATE_HZ  # 1920 samples = 40 ms
assert FRAME_SAMPLES == 1920, f"Expected 1920 samples/frame at 48 kHz / 25 Hz, got {FRAME_SAMPLES}"

# Mandatory 8-frame (320 ms) look-ahead anticipation contract (HelloA2aProcessor.h:172-190)
LOOKAHEAD_FRAMES: int = 8

INPUT_RVQ_LEVELS: int = 8
TARGET_RVQ_LEVELS: int = 12
STYLE_RVQ_LEVELS: int = 12
CODEBOOK_SIZE: int = 1024

NUM_RESERVED_TOKENS: int = 6
SOS_TOKEN_ID: int = 0
MASK_TOKEN_RAW: int = -1
DROPOUT_TOKEN_ID: int = NUM_RESERVED_TOKENS  # Row 6 in embedding tables with dropout_prob != None

# Asymmetric encoder offsets from magenta_rt/config.py (TokensConfig.token_offset):
#   - Channels with dropout_prob != None (style, guitar, role): offset = 6 + 1 = +7
#     so raw -1 -> 6 (mask/dropout token), raw 0 -> 7, ..., raw (K-1) -> 6 + K.
#   - Channels with dropout_prob == None (3 CFG tokens): offset = 6 + 0 = +6
#     so raw 0 -> 6, ..., raw (K-1) -> 5 + K.
DROPOUT_CHANNEL_OFFSET: int = NUM_RESERVED_TOKENS + 1  # +7
NO_DROPOUT_CHANNEL_OFFSET: int = NUM_RESERVED_TOKENS  # +6

# Target unique vocabulary: [6, 6 + 12 * 1024) = [6, 12293]
TARGET_VOCAB_SIZE: int = NUM_RESERVED_TOKENS + TARGET_RVQ_LEVELS * CODEBOOK_SIZE  # 12294

# Total encoder channel width: 12 (style) + 8 (guitar) + 1 (role) + 3 (CFG) = 24
ENCODER_NUM_CHANNELS: int = STYLE_RVQ_LEVELS + INPUT_RVQ_LEVELS + 1 + 3
assert ENCODER_NUM_CHANNELS == 24

# Exact role ordering baked into MagentaRTA2A checkpoints (magenta_rt/config.py:ROLE_NAMES)
ROLE_NAMES: tuple[str, ...] = (
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
)
ROLE_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ROLE_NAMES)}
ROLE_STEM_COMPONENTS: dict[str, tuple[str, ...]] = {
    name: tuple(name.split("+")) for name in ROLE_NAMES
}
ROLE_SHARD_KEYS: dict[str, str] = {
    name: f"role_{name.replace('+', '_')}" for name in ROLE_NAMES
}

# Exact CFG discretization grids from magenta_rt/config.py
CFG_MUSICCOCA_MIN: float = -1.0
CFG_MUSICCOCA_STEP: float = 0.2
CFG_MUSICCOCA_CODEBOOK_SIZE: int = 26  # [-1.0, 4.0], raw bins 0..25 -> encoded 6..31

CFG_AUDIO_MIN: float = 0.0
CFG_AUDIO_STEP: float = 0.1
CFG_AUDIO_CODEBOOK_SIZE: int = 21  # [0.0, 2.0], raw bins 0..20 -> encoded 6..26

CFG_ROLE_MIN: float = -1.0
CFG_ROLE_STEP: float = 0.2
CFG_ROLE_CODEBOOK_SIZE: int = 26  # [-1.0, 4.0], raw bins 0..25 -> encoded 6..31


@dataclass(frozen=True)
class GuidanceSample:
    """One sampled training guidance tuple covering live MRT3 A2A knobs."""

    cfg_musiccoca: float
    cfg_audio: float
    cfg_role: float
    mask_style: bool = False
    mask_guitar: bool = False
    mask_role: bool = False


def role_to_id(role: int | str) -> int:
    """Resolve a canonical role name or integer ID to a validated integer in [0, 6]."""
    if isinstance(role, str):
        if role not in ROLE_NAME_TO_ID:
            raise ValueError(
                f"Unknown role '{role}'. Expected one of {ROLE_NAMES}."
            )
        return ROLE_NAME_TO_ID[role]
    if isinstance(role, (int, np.integer)):
        val = int(role)
        if val < -1 or val >= len(ROLE_NAMES):
            raise ValueError(
                f"Role ID {val} out of valid range [-1, {len(ROLE_NAMES) - 1}]."
            )
        return val
    raise TypeError(f"Expected role as str or int, got {type(role).__name__}.")


def align_input_and_target(
    guitar_tokens: np.ndarray,
    target_tokens: np.ndarray,
    *,
    lookahead_frames: int = LOOKAHEAD_FRAMES,
    trim_edge_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Align 25 Hz guitar encoder tokens and accompaniment target tokens with 8-frame look-ahead.

    Contract (AGENTS.md Section 5 & HelloA2aProcessor.h `kTokenContentLeadFrames = 8`):
    - Let `L` be the shared raw frame count of `guitar_tokens` and `target_tokens`.
    - After trimming `trim_edge_frames` from both ends, aligned length is:
        `T = L - 2 * trim_edge_frames - lookahead_frames`
    - At decoder step `t` (`0 <= t < T`):
        * Encoder observes `guitar_aligned[t] = guitar_tokens[trim + t, :8]`
        * Depthformer predicts `target_aligned[t] = target_tokens[trim + t + lookahead_frames, :12]`
      Inside `MultivariateDecoder.layer_with_emits`, left-padding targets by 1 SOS token
      feeds `SOS` at `t=0` and `target[trim + t + lookahead_frames - 1]` at `t >= 1` into
      the temporal decoder while cross-attention observes guitar through frame `trim + t`.
    """
    guitar = np.asarray(guitar_tokens)
    target = np.asarray(target_tokens)

    assert guitar.ndim == 2, f"Expected 2D guitar_tokens (L, Q_in), got {guitar.shape}"
    assert target.ndim == 2, f"Expected 2D target_tokens (L, Q_tgt), got {target.shape}"
    assert guitar.shape[0] == target.shape[0], (
        f"Frame-count parity violation: guitar has {guitar.shape[0]} frames, "
        f"target has {target.shape[0]} frames."
    )
    assert guitar.shape[1] >= INPUT_RVQ_LEVELS, (
        f"guitar_tokens needs >= {INPUT_RVQ_LEVELS} RVQ levels, got {guitar.shape[1]}"
    )
    assert target.shape[1] >= TARGET_RVQ_LEVELS, (
        f"target_tokens needs >= {TARGET_RVQ_LEVELS} RVQ levels, got {target.shape[1]}"
    )
    assert lookahead_frames >= 0, f"lookahead_frames must be >= 0, got {lookahead_frames}"
    assert trim_edge_frames >= 0, f"trim_edge_frames must be >= 0, got {trim_edge_frames}"

    total_frames = int(guitar.shape[0])
    aligned_frames = total_frames - 2 * trim_edge_frames - lookahead_frames
    if aligned_frames <= 0:
        raise ValueError(
            f"Sequence length L={total_frames} is too short for "
            f"trim_edge_frames={trim_edge_frames} and lookahead_frames={lookahead_frames} "
            f"(yields {aligned_frames} frames)."
        )

    g_end = total_frames - trim_edge_frames - lookahead_frames
    t_start = trim_edge_frames + lookahead_frames
    t_end = total_frames - trim_edge_frames
    g_slice = np.ascontiguousarray(
        guitar[trim_edge_frames:g_end, :INPUT_RVQ_LEVELS],
        dtype=np.int32,
    )
    t_slice = np.ascontiguousarray(
        target[t_start:t_end, :TARGET_RVQ_LEVELS],
        dtype=np.int32,
    )

    assert g_slice.shape == (aligned_frames, INPUT_RVQ_LEVELS), g_slice.shape
    assert t_slice.shape == (aligned_frames, TARGET_RVQ_LEVELS), t_slice.shape
    assert int(g_slice.min()) >= 0 and int(g_slice.max()) < CODEBOOK_SIZE, (
        f"guitar_tokens out of bounds [0, {CODEBOOK_SIZE - 1}]: "
        f"min={g_slice.min()}, max={g_slice.max()}"
    )
    assert int(t_slice.min()) >= 0 and int(t_slice.max()) < CODEBOOK_SIZE, (
        f"target_tokens out of bounds [0, {CODEBOOK_SIZE - 1}]: "
        f"min={t_slice.min()}, max={t_slice.max()}"
    )
    return g_slice, t_slice


def encode_target_unique_tokens(raw_target_tokens: np.ndarray) -> np.ndarray:
    """Convert raw 12-RVQ target codes in [0, 1023] to Depthformer unique codes in [6, 12293].

    Formula: `unique[..., q] = 6 + q * 1024 + raw[..., q]` for `q in 0..11`.
    """
    raw = np.asarray(raw_target_tokens, dtype=np.int32)
    assert raw.ndim >= 1 and raw.shape[-1] == TARGET_RVQ_LEVELS, (
        f"Expected last dim == {TARGET_RVQ_LEVELS}, got shape {raw.shape}"
    )
    assert raw.size > 0, "raw_target_tokens cannot be empty."
    assert int(raw.min()) >= 0 and int(raw.max()) < CODEBOOK_SIZE, (
        f"raw_target_tokens out of [0, {CODEBOOK_SIZE - 1}]: "
        f"min={raw.min()}, max={raw.max()}"
    )

    offsets = NUM_RESERVED_TOKENS + np.arange(TARGET_RVQ_LEVELS, dtype=np.int32) * CODEBOOK_SIZE
    unique = raw + offsets
    assert int(unique.min()) >= NUM_RESERVED_TOKENS
    assert int(unique.max()) < TARGET_VOCAB_SIZE
    return np.ascontiguousarray(unique, dtype=np.int32)


def decode_target_unique_tokens(unique_tokens: np.ndarray) -> np.ndarray:
    """Invert Depthformer unique target codes in [6, 12293] back to raw [0, 1023] codes.

    Verifies that every codebook slot `q` strictly lies in its own unique range
    `[6 + q * 1024, 6 + (q + 1) * 1024)`.
    """
    unique = np.asarray(unique_tokens, dtype=np.int32)
    assert unique.ndim >= 1 and unique.shape[-1] == TARGET_RVQ_LEVELS, (
        f"Expected last dim == {TARGET_RVQ_LEVELS}, got shape {unique.shape}"
    )
    assert unique.size > 0, "unique_tokens cannot be empty."
    assert int(unique.min()) >= NUM_RESERVED_TOKENS and int(unique.max()) < TARGET_VOCAB_SIZE, (
        f"unique_tokens out of [{NUM_RESERVED_TOKENS}, {TARGET_VOCAB_SIZE - 1}]: "
        f"min={unique.min()}, max={unique.max()}"
    )

    shifted = unique - NUM_RESERVED_TOKENS
    expected_q = np.arange(TARGET_RVQ_LEVELS, dtype=np.int32)
    actual_q = shifted // CODEBOOK_SIZE
    assert np.all(actual_q == expected_q), (
        "Unique target tokens contain out-of-codebook IDs for at least one RVQ level."
    )
    raw = shifted % CODEBOOK_SIZE
    return np.ascontiguousarray(raw, dtype=np.int32)


def discretize_cfg_token(
    value: float,
    step: float,
    codebook_size: int,
    cfg_min: float = -1.0,
) -> int:
    """Map a float CFG scale to its raw discrete bin index in `[0, codebook_size - 1]`.

    Matches `magenta_rt.jax.system.discretize_cfg(value, step, codebook_size - 1, cfg_min)`.
    """
    assert step > 0.0, f"CFG step must be > 0, got {step}"
    assert codebook_size >= 1, f"codebook_size must be >= 1, got {codebook_size}"
    max_bin = codebook_size - 1
    max_value = cfg_min + step * max_bin
    clamped = max(cfg_min, min(max_value, float(value)))
    bin_index = int(round((clamped - cfg_min) / step))
    return max(0, min(max_bin, bin_index))


def expand_style_windows_to_frames(
    style_windows: np.ndarray,
    num_frames: int,
    style_hop_frames: int,
    *,
    frame_offset: int = 0,
) -> np.ndarray:
    """Expand `(W, 12)` sliding-window MusicCoCa tokens to `(num_frames, 12)` at 25 Hz.

    Each frame `f = frame_offset + t` maps to window `min(f // style_hop_frames, W - 1)`.
    """
    windows = np.asarray(style_windows, dtype=np.int32)
    assert windows.ndim == 2 and windows.shape[1] == STYLE_RVQ_LEVELS, (
        f"Expected style_windows shape (W, {STYLE_RVQ_LEVELS}), got {windows.shape}"
    )
    assert windows.shape[0] > 0, "style_windows cannot be empty."
    assert num_frames > 0, f"num_frames must be > 0, got {num_frames}"
    assert style_hop_frames > 0, f"style_hop_frames must be > 0, got {style_hop_frames}"
    assert frame_offset >= 0, f"frame_offset must be >= 0, got {frame_offset}"

    frame_indices = np.arange(frame_offset, frame_offset + num_frames, dtype=np.int64)
    win_indices = np.minimum(frame_indices // style_hop_frames, windows.shape[0] - 1)
    return np.ascontiguousarray(windows[win_indices], dtype=np.int32)


def _broadcast_cfg_channel(
    values: float | np.ndarray,
    num_frames: int,
    *,
    step: float,
    codebook_size: int,
    cfg_min: float,
) -> np.ndarray:
    if np.ndim(values) == 0:
        token = discretize_cfg_token(float(values), step, codebook_size, cfg_min)
        return np.full((num_frames, 1), token + NO_DROPOUT_CHANNEL_OFFSET, dtype=np.int32)

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    assert arr.shape == (num_frames,), (
        f"Expected per-frame CFG array of length {num_frames}, got {arr.shape}"
    )
    tokens = np.array(
        [
            discretize_cfg_token(float(v), step, codebook_size, cfg_min)
            + NO_DROPOUT_CHANNEL_OFFSET
            for v in arr
        ],
        dtype=np.int32,
    )
    return tokens[:, None]


def pack_encoder_inputs(
    *,
    style_tokens: np.ndarray | None,
    guitar_tokens: np.ndarray | None,
    role_id: int | str | np.ndarray | None,
    cfg_musiccoca: float | np.ndarray = 1.4,
    cfg_audio: float | np.ndarray = 0.6,
    cfg_role: float | np.ndarray = 3.6,
    num_frames: int | None = None,
    mask_style: bool = False,
    mask_guitar: bool = False,
    mask_role: bool = False,
) -> np.ndarray:
    """Pack raw A2A conditioning tokens into the exact 24-channel `int32` encoder matrix.

    Channel layout & offsets (matching `MagentaRTA2A.input_configs`):
      - `0:12`  : `mulan_tokens_25hz` (`+7` offset, valid `[6, 1030]`, mask=`6`)
      - `12:20` : `input_soundstream_tokens` (`+7` offset, valid `[6, 1030]`, mask=`6`)
      - `20:21` : `role_tokens` (`+7` offset, valid `[6, 13]`, mask=`6`)
      - `21:22` : `cfg_conditioning_mulan_tokens` (`+6` offset, valid `[6, 31]`)
      - `22:23` : `cfg_conditioning_audio_tokens` (`+6` offset, valid `[6, 26]`)
      - `23:24` : `cfg_conditioning_role_tokens` (`+6` offset, valid `[6, 31]`)
    """
    if num_frames is None:
        if guitar_tokens is not None:
            num_frames = int(np.asarray(guitar_tokens).shape[0])
        elif style_tokens is not None and np.asarray(style_tokens).ndim == 2:
            num_frames = int(np.asarray(style_tokens).shape[0])
        elif isinstance(role_id, np.ndarray) and role_id.ndim == 1:
            num_frames = int(role_id.shape[0])
        else:
            raise ValueError(
                "Cannot infer num_frames: provide num_frames or a 2D guitar/style sequence."
            )
    assert num_frames > 0, f"num_frames must be > 0, got {num_frames}"

    # 1. Style (MusicCoCa) channels 0:12 -> +7 offset
    if style_tokens is None or mask_style:
        style_raw = np.full((num_frames, STYLE_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
    else:
        st = np.asarray(style_tokens, dtype=np.int32)
        if st.ndim == 1:
            assert st.shape == (STYLE_RVQ_LEVELS,), (
                f"Expected 1D style_tokens shape ({STYLE_RVQ_LEVELS},), got {st.shape}"
            )
            style_raw = np.broadcast_to(st[None, :], (num_frames, STYLE_RVQ_LEVELS)).copy()
        elif st.ndim == 2:
            assert st.shape == (num_frames, STYLE_RVQ_LEVELS), (
                f"Expected 2D style_tokens shape ({num_frames}, {STYLE_RVQ_LEVELS}), got {st.shape}"
            )
            style_raw = st
        else:
            raise ValueError(f"Expected 1D or 2D style_tokens, got shape {st.shape}")
    assert int(style_raw.min()) >= MASK_TOKEN_RAW and int(style_raw.max()) < CODEBOOK_SIZE, (
        f"style_tokens out of [-1, {CODEBOOK_SIZE - 1}]: "
        f"min={style_raw.min()}, max={style_raw.max()}"
    )
    style_enc = style_raw + DROPOUT_CHANNEL_OFFSET

    # 2. Input audio (guitar) channels 12:20 -> +7 offset
    if guitar_tokens is None or mask_guitar:
        guitar_raw = np.full((num_frames, INPUT_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
    else:
        gt = np.asarray(guitar_tokens, dtype=np.int32)
        assert gt.ndim == 2 and gt.shape == (num_frames, INPUT_RVQ_LEVELS), (
            f"Expected guitar_tokens shape ({num_frames}, {INPUT_RVQ_LEVELS}), got {gt.shape}"
        )
        guitar_raw = gt
    assert int(guitar_raw.min()) >= MASK_TOKEN_RAW and int(guitar_raw.max()) < CODEBOOK_SIZE, (
        f"guitar_tokens out of [-1, {CODEBOOK_SIZE - 1}]: "
        f"min={guitar_raw.min()}, max={guitar_raw.max()}"
    )
    guitar_enc = guitar_raw + DROPOUT_CHANNEL_OFFSET

    # 3. Role channel 20:21 -> +7 offset
    if role_id is None or mask_role:
        role_raw = np.full((num_frames, 1), MASK_TOKEN_RAW, dtype=np.int32)
    elif isinstance(role_id, (int, np.integer, str)):
        rid = role_to_id(role_id)
        role_raw = np.full((num_frames, 1), rid, dtype=np.int32)
    else:
        r_arr = np.asarray(role_id, dtype=np.int32)
        if r_arr.ndim == 1:
            assert r_arr.shape == (num_frames,), (
                f"Expected 1D role_id length {num_frames}, got {r_arr.shape}"
            )
            role_raw = r_arr[:, None]
        elif r_arr.ndim == 2:
            assert r_arr.shape == (num_frames, 1), (
                f"Expected 2D role_id shape ({num_frames}, 1), got {r_arr.shape}"
            )
            role_raw = r_arr
        else:
            raise ValueError(f"Unexpected role_id shape {r_arr.shape}")
    assert int(role_raw.min()) >= MASK_TOKEN_RAW and int(role_raw.max()) < len(ROLE_NAMES), (
        f"role_id out of [-1, {len(ROLE_NAMES) - 1}]: "
        f"min={role_raw.min()}, max={role_raw.max()}"
    )
    role_enc = role_raw + DROPOUT_CHANNEL_OFFSET

    # 4. CFG conditioning channels 21:24 -> +6 offset (no dropout token!)
    cfg_mc_enc = _broadcast_cfg_channel(
        cfg_musiccoca,
        num_frames,
        step=CFG_MUSICCOCA_STEP,
        codebook_size=CFG_MUSICCOCA_CODEBOOK_SIZE,
        cfg_min=CFG_MUSICCOCA_MIN,
    )
    cfg_aud_enc = _broadcast_cfg_channel(
        cfg_audio,
        num_frames,
        step=CFG_AUDIO_STEP,
        codebook_size=CFG_AUDIO_CODEBOOK_SIZE,
        cfg_min=CFG_AUDIO_MIN,
    )
    cfg_role_enc = _broadcast_cfg_channel(
        cfg_role,
        num_frames,
        step=CFG_ROLE_STEP,
        codebook_size=CFG_ROLE_CODEBOOK_SIZE,
        cfg_min=CFG_ROLE_MIN,
    )

    packed = np.concatenate(
        [style_enc, guitar_enc, role_enc, cfg_mc_enc, cfg_aud_enc, cfg_role_enc],
        axis=-1,
    )
    assert packed.shape == (num_frames, ENCODER_NUM_CHANNELS), packed.shape
    assert packed.dtype == np.int32

    # Final per-channel vocabulary bounds assertions matching MagentaRTA2A embedder tables
    assert int(packed[:, 0:12].min()) >= DROPOUT_TOKEN_ID and int(packed[:, 0:12].max()) <= 1030
    assert int(packed[:, 12:20].min()) >= DROPOUT_TOKEN_ID and int(packed[:, 12:20].max()) <= 1030
    assert int(packed[:, 20:21].min()) >= DROPOUT_TOKEN_ID and int(packed[:, 20:21].max()) <= 13
    assert int(packed[:, 21:22].min()) >= NO_DROPOUT_CHANNEL_OFFSET
    assert int(packed[:, 21:22].max()) <= 31
    assert int(packed[:, 22:23].min()) >= NO_DROPOUT_CHANNEL_OFFSET
    assert int(packed[:, 22:23].max()) <= 26
    assert int(packed[:, 23:24].min()) >= NO_DROPOUT_CHANNEL_OFFSET
    assert int(packed[:, 23:24].max()) <= 31
    return np.ascontiguousarray(packed, dtype=np.int32)


def sample_training_guidance(
    rng: np.random.Generator,
    *,
    style_range: tuple[float, float] = (-1.0, 4.0),
    audio_range: tuple[float, float] = (0.0, 2.0),
    role_range: tuple[float, float] = (-1.0, 4.0),
    style_mask_prob: float = 0.15,
    guitar_mask_prob: float = 0.05,
    role_mask_prob: float = 0.20,
) -> GuidanceSample:
    """Sample diverse guidance scales and conditioning dropout flags for training.

    Enforces AGENTS.md Section 5 ("Keep Live Knobs Responsive") by varying all three
    guidance scales across their operating ranges rather than freezing a single tuple.
    """
    assert style_range[0] <= style_range[1]
    assert audio_range[0] <= audio_range[1]
    assert role_range[0] <= role_range[1]
    assert 0.0 <= style_mask_prob <= 1.0
    assert 0.0 <= guitar_mask_prob <= 1.0
    assert 0.0 <= role_mask_prob <= 1.0

    # Sample uniformly on the exact discrete bins within the requested ranges
    mc_lo = discretize_cfg_token(
        style_range[0], CFG_MUSICCOCA_STEP, CFG_MUSICCOCA_CODEBOOK_SIZE, CFG_MUSICCOCA_MIN
    )
    mc_hi = discretize_cfg_token(
        style_range[1], CFG_MUSICCOCA_STEP, CFG_MUSICCOCA_CODEBOOK_SIZE, CFG_MUSICCOCA_MIN
    )
    aud_lo = discretize_cfg_token(
        audio_range[0], CFG_AUDIO_STEP, CFG_AUDIO_CODEBOOK_SIZE, CFG_AUDIO_MIN
    )
    aud_hi = discretize_cfg_token(
        audio_range[1], CFG_AUDIO_STEP, CFG_AUDIO_CODEBOOK_SIZE, CFG_AUDIO_MIN
    )
    role_lo = discretize_cfg_token(
        role_range[0], CFG_ROLE_STEP, CFG_ROLE_CODEBOOK_SIZE, CFG_ROLE_MIN
    )
    role_hi = discretize_cfg_token(
        role_range[1], CFG_ROLE_STEP, CFG_ROLE_CODEBOOK_SIZE, CFG_ROLE_MIN
    )

    cfg_mc = round(CFG_MUSICCOCA_MIN + CFG_MUSICCOCA_STEP * int(rng.integers(mc_lo, mc_hi + 1)), 4)
    cfg_aud = round(CFG_AUDIO_MIN + CFG_AUDIO_STEP * int(rng.integers(aud_lo, aud_hi + 1)), 4)
    cfg_role = round(CFG_ROLE_MIN + CFG_ROLE_STEP * int(rng.integers(role_lo, role_hi + 1)), 4)

    return GuidanceSample(
        cfg_musiccoca=cfg_mc,
        cfg_audio=cfg_aud,
        cfg_role=cfg_role,
        mask_style=bool(rng.random() < style_mask_prob),
        mask_guitar=bool(rng.random() < guitar_mask_prob),
        mask_role=bool(rng.random() < role_mask_prob),
    )
