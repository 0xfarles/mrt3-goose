"""Hardened offline MLX execution, typed Performance schedule compiler, & Run 1 parity suite (M1).

Implements Review Findings #5 & #6 and Gate A/B protocol invariants:
  1. Typed Performance schedule compiler (`compile_performance_schedule`) that writes canonical
     `controls.jsonl`, requires explicit 3-key `cfg_scales` (`musiccoca`, `audio`, `role`) on
     every step (never inheriting `mlx_bench_core`'s `audio: 0.6` default), and rejects any
     unknown or unsupported control field loudly.
  2. Direct argument-level verification (`verify_mlxfn_step_args`) against `mrt._build_mlxfn_args`
     at boundary steps `(399, 400, 524, 525)`.
  3. Full binary & state SHA-256 digests (`mlxfn`, initial state safetensors, SpectroStream
     step encoder + state, MusicCoCa TFLite files) bound into content-hashed cache keys.
  4. Shared-prefix verification driven by the **earliest actual effective divergence** across
     input tokens, PCM, nominal priming guard, and Performance `cfg_scales` schedules.
  5. Strict on-disk PCM16 WAV + `(T, 12)` codebook parity checks (bypassing caches on repeats).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, read_audio_stereo_48k
from mrt3_goose.experiments.fingerprint import (
    ENCODER_PRIMING_GUARD_SEC,
    derive_earliest_effective_divergence_sec,
)
from mrt3_goose.experiments.schema import (
    CONTROLS_SCHEMA,
    atomic_write_json,
    atomic_write_text,
    canonical_json_bytes,
    sha256_array,
    sha256_file,
    sha256_json,
    sha256_pcm_48k,
)


def expected_prng_key_u32(seed: int) -> list[int]:
    """Exact uint32 `(1, 2)` key produced by `mx.random.key(int(seed))` (pure CPU, no MLX)."""
    s = int(seed)
    assert not isinstance(seed, bool) and 0 <= s < (1 << 64), (
        f"MLX uint64 seed out of range: {seed}"
    )
    return [int((s >> 32) & 0xFFFFFFFF), int(s & 0xFFFFFFFF)]

RENDER_CACHE_SCHEMA = "mrt3.mlx.render_cache.v1"
FRAME_HOP_SAMPLES = 1920
CODEBOOK_VOCAB_SIZE = 1024
PACKED_TOKEN_OFFSET = 7
PACKED_MASK_TOKEN = PACKED_TOKEN_OFFSET - 1  # raw -1 + 7 = 6
PACKED_COND_WIDTH = 21  # 12 style + 8 audio + 1 role

CFG_BIN_SPECS: dict[str, tuple[float, float, float, int]] = {
    # (min_val, max_val, step, num_bins) matching magenta_rt/config.py & export.py float32 binning
    "musiccoca": (-1.0, 4.0, 0.2, 26),
    "audio": (0.0, 2.0, 0.1, 21),
    "role": (-1.0, 4.0, 0.2, 26),
}


def expected_cfg_bins(cfg_scales: dict[str, Any]) -> dict[str, int]:
    """Compute analytical expected float32 CFG bin indices (distinct from observed float args)."""
    validated = validate_cfg_scales(cfg_scales, context="expected_cfg_bins")
    out: dict[str, int] = {}
    for key, (lo, hi, step, n_bins) in CFG_BIN_SPECS.items():
        val = float(np.float32(validated[key]))
        clamped = float(np.clip(np.float32(val), np.float32(lo), np.float32(hi)))
        idx = int(np.rint((np.float32(clamped) - np.float32(lo)) / np.float32(step)))
        out[key] = max(0, min(n_bins - 1, idx))
    return out


def build_expected_packed_conditioning(
    *,
    guitar_tokens: np.ndarray,
    style_codes_raw: list[int],
    style_rvq_levels: int,
    role: str,
    token_offset: int = PACKED_TOKEN_OFFSET,
) -> np.ndarray:
    """Build expected `(T, 21)` int32 packed conditioning matrix (`raw + token_offset`)."""
    from magenta_rt.config import ROLE_NAMES

    toks = np.asarray(guitar_tokens, dtype=np.int32)
    assert toks.ndim == 2 and toks.shape[1] == 8, f"Expected (T, 8) guide tokens, got {toks.shape}"
    assert int(toks.min()) >= 0 and int(toks.max()) < CODEBOOK_VOCAB_SIZE
    num_frames = int(toks.shape[0])

    k = int(style_rvq_levels)
    assert 0 <= k <= 12
    style_12 = [int(x) for x in style_codes_raw[:k]] + [-1] * (12 - k)
    for v in style_12[:k]:
        assert 0 <= v < CODEBOOK_VOCAB_SIZE, f"Style token out of range: {v}"
    role_raw = -1 if str(role).strip().lower() == "auto" else int(ROLE_NAMES.index(str(role)))

    raw = np.empty((num_frames, PACKED_COND_WIDTH), dtype=np.int32)
    raw[:, :12] = np.asarray(style_12, dtype=np.int32)[None, :]
    raw[:, 12:20] = toks
    raw[:, 20] = role_raw
    return np.ascontiguousarray(raw + int(token_offset), dtype=np.int32)


def verify_packed_conditioning_rows(
    packed_rows: np.ndarray,
    *,
    guitar_tokens: np.ndarray,
    style_codes_raw: list[int],
    style_rvq_levels: int,
    role: str,
    token_offset: int = PACKED_TOKEN_OFFSET,
) -> dict[str, Any]:
    """Strictly verify `(T, 21)` packed conditioning rows entering the model vs expected IDs."""
    arr = np.asarray(packed_rows)
    assert np.issubdtype(arr.dtype, np.integer), f"Packed conditioning non-integer: {arr.dtype}"
    arr_i32 = np.asarray(arr, dtype=np.int32)
    expected = build_expected_packed_conditioning(
        guitar_tokens=guitar_tokens,
        style_codes_raw=style_codes_raw,
        style_rvq_levels=style_rvq_levels,
        role=role,
        token_offset=token_offset,
    )
    assert arr_i32.shape == expected.shape, (
        f"Packed conditioning shape {arr_i32.shape} != expected {expected.shape}"
    )
    if not np.array_equal(arr_i32, expected):
        diffs = np.argwhere(arr_i32 != expected)
        r0, c0 = int(diffs[0, 0]), int(diffs[0, 1])
        raise AssertionError(
            f"Packed conditioning mismatch at step {r0}, slot {c0}: "
            f"got {int(arr_i32[r0, c0])}, expected {int(expected[r0, c0])}"
        )
    return {
        "shape": list(arr_i32.shape),
        "packed_cond_sha256": sha256_array(arr_i32),
        "token_offset": int(token_offset),
        "active_style_slots_packed": [int(x) for x in arr_i32[0, : int(style_rvq_levels)]],
        "masked_style_slots_packed": [int(x) for x in arr_i32[0, int(style_rvq_levels) : 12]],
        "role_slot_packed": int(arr_i32[0, 20]),
    }


def verify_call_trace_against_schedule(
    *,
    call_trace_path: Path,
    guitar_tokens: np.ndarray,
    style_codes_raw: list[int],
    schedule: dict[str, Any],
    expected_seed: int,
    expected_call_trace_file_sha256: str | None = None,
    expected_packed_cond_file_sha256: str | None = None,
) -> tuple[dict[str, Any], Path, np.ndarray]:
    """Strictly verify call_trace.json + packed.npy against seed, PRNG key, packed rows, & steps.

    Validates native packed array shape and integer dtype before any cast, verifies the observed
    PRNG key matches `expected_prng_key_u32(expected_seed)`, and verifies all `num_frames` observed
    scalar rows match the compiled Performance schedule.
    """
    ct_path = Path(call_trace_path)
    assert ct_path.is_file(), f"Missing required model call trace: {ct_path}"
    if expected_call_trace_file_sha256 is not None:
        got_ct_sha = sha256_file(ct_path)
        assert got_ct_sha == str(expected_call_trace_file_sha256), (
            f"Call trace file digest mismatch for {ct_path}: "
            f"{got_ct_sha} != {expected_call_trace_file_sha256}"
        )

    doc = json.loads(ct_path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict), f"Malformed call trace JSON object: {ct_path}"
    assert doc.get("schema") == "mrt3.mlx.call_trace.v1", (
        f"Unexpected call trace schema {doc.get('schema')!r} in {ct_path}"
    )

    num_frames = int(schedule["num_frames"])
    raw_nf = doc.get("num_frames")
    assert isinstance(raw_nf, int) and not isinstance(raw_nf, bool) and raw_nf == num_frames, (
        f"Call trace num_frames {raw_nf!r} != expected {num_frames}"
    )
    raw_seed = doc.get("seed")
    assert (
        isinstance(raw_seed, int)
        and not isinstance(raw_seed, bool)
        and raw_seed == int(expected_seed)
    ), f"Call trace seed {raw_seed!r} != expected {int(expected_seed)}"

    prng_u32 = doc.get("prng_key_u32")
    exp_key = expected_prng_key_u32(int(expected_seed))
    assert (
        isinstance(prng_u32, list)
        and len(prng_u32) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in prng_u32)
        and prng_u32 == exp_key
    ), f"Call trace prng_key_u32 {prng_u32!r} != expected {exp_key} for seed={int(expected_seed)}"

    packed_path = ct_path.with_suffix(".packed.npy")
    assert packed_path.is_file(), f"Missing required packed conditioning array: {packed_path}"
    if expected_packed_cond_file_sha256 is not None:
        got_pk_sha = sha256_file(packed_path)
        assert got_pk_sha == str(expected_packed_cond_file_sha256), (
            f"Packed conditioning file digest mismatch for {packed_path}: "
            f"{got_pk_sha} != {expected_packed_cond_file_sha256}"
        )

    raw_packed = np.load(packed_path)
    assert np.issubdtype(raw_packed.dtype, np.integer), (
        f"Packed conditioning array non-integer dtype {raw_packed.dtype} in {packed_path}"
    )
    assert raw_packed.shape == (num_frames, PACKED_COND_WIDTH), (
        f"Packed conditioning native shape {raw_packed.shape} != "
        f"({num_frames}, {PACKED_COND_WIDTH}) in {packed_path}"
    )
    assert doc.get("packed_cond_shape") == [num_frames, PACKED_COND_WIDTH], (
        f"Call trace packed_cond_shape {doc.get('packed_cond_shape')!r} != "
        f"[{num_frames}, {PACKED_COND_WIDTH}]"
    )
    verify_packed_conditioning_rows(
        raw_packed,
        guitar_tokens=guitar_tokens,
        style_codes_raw=style_codes_raw,
        style_rvq_levels=int(schedule["style_rvq_levels"]),
        role=str(schedule["role"]),
    )
    packed_i32 = np.ascontiguousarray(raw_packed, dtype=np.int32)
    assert sha256_array(packed_i32) == str(doc.get("packed_cond_sha256") or ""), (
        f"Packed conditioning digest mismatch in {ct_path}"
    )

    obs = doc.get("observed_scalars_by_step")
    assert isinstance(obs, dict), f"Missing observed_scalars_by_step dict in {ct_path}"
    expected_keys = {str(i) for i in range(num_frames)}
    assert set(obs.keys()) == expected_keys, (
        f"Call trace observed_scalars_by_step covers {len(obs)} steps, "
        f"expected exact {num_frames} steps (0..{num_frames - 1})"
    )
    obs_sha = doc.get("observed_scalars_sha256")
    assert isinstance(obs_sha, str) and obs_sha == sha256_json(obs), (
        f"Call trace observed_scalars_sha256 mismatch in {ct_path}"
    )

    cfg_per_frame = schedule["cfg_scales_per_frame"]
    exp_temp = float(schedule["temperature"])
    exp_topk = int(schedule["top_k"])
    exp_dad = float(schedule["dad_alpha"])
    has_dad = bool(doc.get("signature_has_dad_alpha", False))

    for i in range(num_frames):
        row = obs[str(i)]
        assert isinstance(row, dict), f"Step {i} observed scalar entry is not a dict"
        got_temp = row.get("temperature")
        assert isinstance(got_temp, (int, float)) and not isinstance(got_temp, bool), (
            f"Step {i} invalid temperature {got_temp!r}"
        )
        assert abs(float(got_temp) - exp_temp) <= 1e-5, (
            f"Step {i} observed temperature {got_temp} != expected {exp_temp}"
        )
        got_topk = row.get("top_k")
        assert (
            isinstance(got_topk, int)
            and not isinstance(got_topk, bool)
            and got_topk == exp_topk
        ), f"Step {i} observed top_k {got_topk!r} != expected {exp_topk}"
        got_dad = row.get("dad_alpha")
        if has_dad or got_dad is not None:
            assert isinstance(got_dad, (int, float)) and not isinstance(got_dad, bool), (
                f"Step {i} invalid dad_alpha {got_dad!r}"
            )
            assert abs(float(got_dad) - exp_dad) <= 1e-5, (
                f"Step {i} observed dad_alpha {got_dad} != expected {exp_dad}"
            )
        exp_cfg = cfg_per_frame[i]
        for k in ("musiccoca", "audio", "role"):
            got_v = row.get(k)
            assert isinstance(got_v, (int, float)) and not isinstance(got_v, bool), (
                f"Step {i} invalid CFG scalar {k}={got_v!r}"
            )
            assert abs(float(got_v) - float(exp_cfg[k])) <= 1e-5, (
                f"Step {i} observed {k} scale {got_v} != expected {exp_cfg[k]}"
            )

    return doc, packed_path, packed_i32


def hash_mlx_state_template(state_list: list[Any] | tuple[Any, ...]) -> str:
    """Compute a canonical SHA-256 over every tensor's index, dtype, shape, and raw bytes."""
    import hashlib

    h = hashlib.sha256()
    h.update(f"count={len(state_list)};".encode())
    for idx, item in enumerate(state_list):
        arr = np.ascontiguousarray(np.asarray(item))
        h.update(f"{idx}:{arr.dtype}:{arr.shape}:".encode())
        h.update(arr.tobytes())
    return h.hexdigest()

DEFAULT_MODEL_NAME = "mrt3_goose_cotter26_r64_drop0_s0400_b8"
DEFAULT_ROLE = "bass+drums+other"
DEFAULT_DAD_ALPHA = 1.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = 30
DEFAULT_STYLE_RVQ_LEVELS = 4
REQUIRED_CFG_KEYS: frozenset[str] = frozenset({"musiccoca", "audio", "role"})
ALLOWED_SCHEDULE_FIELDS: frozenset[str] = frozenset(
    {
        "num_frames",
        "baseline_cfg",
        "window_audio_cfg",
        "window_start_step",
        "window_end_step",
        "role",
        "dad_alpha",
        "temperature",
        "top_k",
        "style_rvq_levels",
    }
)
STEP_SEC_25HZ = 0.04


def validate_cfg_scales(cfg: dict[str, Any], *, context: str = "cfg_scales") -> dict[str, float]:
    """Require exact 3-key CFG dict `{musiccoca, audio, role}` with finite floats."""
    if not isinstance(cfg, dict):
        raise ValueError(f"{context} must be a dict, got {type(cfg).__name__}")
    keys = set(cfg.keys())
    unknown = keys - REQUIRED_CFG_KEYS
    if unknown:
        raise ValueError(f"{context} contains unknown/unsupported keys: {sorted(unknown)}")
    missing = REQUIRED_CFG_KEYS - keys
    if missing:
        raise ValueError(
            f"{context} missing required CFG keys {sorted(missing)} "
            "(never rely on implicit system defaults)"
        )
    out: dict[str, float] = {}
    for k in ("musiccoca", "audio", "role"):
        val = float(cfg[k])
        if not np.isfinite(val):
            raise ValueError(f"{context}[{k!r}] must be finite, got {cfg[k]!r}")
        out[k] = round(val, 6)
    return out


def compile_performance_schedule(
    spec: dict[str, Any],
    *,
    controls_out_path: Path | None = None,
) -> dict[str, Any]:
    """Compile a typed Performance schedule spec into per-frame CFG steps & canonical JSONL.

    Rejects any unknown/ignored control field loudly. Every emitted step explicitly specifies
    all three `cfg_scales` keys (`musiccoca`, `audio`, `role`).
    """
    unknown = set(spec.keys()) - ALLOWED_SCHEDULE_FIELDS
    if unknown:
        raise ValueError(
            f"Unsupported/ignored fields in Performance schedule spec: {sorted(unknown)}"
        )

    num_frames = int(spec["num_frames"])
    if num_frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {num_frames}")

    base_cfg = validate_cfg_scales(spec["baseline_cfg"], context="baseline_cfg")
    win_start = int(spec.get("window_start_step", 400))
    win_end = int(spec.get("window_end_step", 525))
    if not (0 <= win_start <= win_end <= num_frames):
        raise ValueError(f"Invalid window [{win_start}, {win_end}) for num_frames={num_frames}")

    win_audio_raw = spec.get("window_audio_cfg", base_cfg["audio"])
    win_audio = round(float(win_audio_raw), 6)
    if not np.isfinite(win_audio):
        raise ValueError(f"window_audio_cfg must be finite, got {win_audio_raw!r}")

    role = str(spec.get("role", DEFAULT_ROLE))
    dad_alpha = round(float(spec.get("dad_alpha", DEFAULT_DAD_ALPHA)), 6)
    temperature = round(float(spec.get("temperature", DEFAULT_TEMPERATURE)), 6)
    top_k = int(spec.get("top_k", DEFAULT_TOP_K))
    style_rvq_levels = int(spec.get("style_rvq_levels", DEFAULT_STYLE_RVQ_LEVELS))
    if dad_alpha != 1.0:
        raise ValueError(
            f"Slice A requires dad_alpha=1.0 (AGENTS.md §5 invariant), got {dad_alpha}"
        )
    if not (1 <= style_rvq_levels <= 12):
        raise ValueError(f"style_rvq_levels must be in [1, 12], got {style_rvq_levels}")

    cfg_per_frame: list[dict[str, float]] = []
    rows: list[dict[str, Any]] = []
    for step in range(num_frames):
        in_win = win_start <= step < win_end
        step_cfg = {
            "musiccoca": base_cfg["musiccoca"],
            "audio": win_audio if in_win else base_cfg["audio"],
            "role": base_cfg["role"],
        }
        cfg_per_frame.append(step_cfg)
        rows.append(
            {
                "schema": CONTROLS_SCHEMA,
                "step": step,
                "t_sec": round(step * STEP_SEC_25HZ, 4),
                "cfg_scales": step_cfg,
                "role": role,
                "dad_alpha": dad_alpha,
                "temperature": temperature,
                "top_k": top_k,
                "style_rvq_levels": style_rvq_levels,
            }
        )

    jsonl_text = "\n".join(canonical_json_bytes(r).decode("utf-8") for r in rows) + "\n"
    controls_sha = sha256_json(rows)
    if controls_out_path is not None:
        atomic_write_text(controls_out_path, jsonl_text)

    first_cfg_change = win_start if win_audio != base_cfg["audio"] else None
    return {
        "schema": CONTROLS_SCHEMA,
        "num_frames": num_frames,
        "baseline_cfg": base_cfg,
        "window_start_step": win_start,
        "window_end_step": win_end,
        "window_audio_cfg": win_audio,
        "first_cfg_change_step": first_cfg_change,
        "role": role,
        "dad_alpha": dad_alpha,
        "temperature": temperature,
        "top_k": top_k,
        "style_rvq_levels": style_rvq_levels,
        "controls_sha256": controls_sha,
        "cfg_scales_per_frame": cfg_per_frame,
        "controls_path": str(controls_out_path) if controls_out_path is not None else None,
    }


def verify_mlxfn_step_args(
    mrt: Any,
    *,
    guitar_tokens: np.ndarray,
    style_codes_raw: list[int],
    schedule: dict[str, Any],
    check_steps: tuple[int, ...] = (399, 400, 524, 525),
    verify_packed_conditioning: bool = True,
) -> dict[str, Any]:
    """Verify exact packed `(1, 1, 21)` conditioning & numeric scalar args at key steps.

    Matches `MagentaRTSystemA2AMlxfn._build_graph_args`:
      - args[0] = packed `(1, 1, 21)` int32 conditioning (`style_12 + audio_8 + role_1 + offset`)
      - args[1] = temperature, args[2] = top_k
      - if signature_has_dad_alpha == 'true': args[3] = dad_alpha, scale_offset = 4 else 3
      - args[scale_offset + 0] = musiccoca, +1 = audio, +2 = role
    Distinguishes observed float scalar inputs from analytically expected float32 CFG bins.
    """
    from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES

    has_dad = str(mrt.metadata.get("signature_has_dad_alpha", "false")).lower() == "true"
    num_scales = int(mrt.metadata.get("signature_num_float_scales", 3))
    assert num_scales >= 3, f"Expected >= 3 float CFG scales, got {num_scales}"
    scale_offset = 4 if has_dad else 3
    token_offset = int(getattr(mrt, "_TOKEN_OFFSET", PACKED_TOKEN_OFFSET))

    style_k = int(schedule["style_rvq_levels"])
    style_toks = mrt._style_tokens(style_codes_raw, style_k)
    role_name = str(schedule["role"])
    role_tok = None if role_name.strip().lower() == "auto" else [ROLE_NAMES.index(role_name)]
    cfg_per_frame = schedule["cfg_scales_per_frame"]
    temp = float(schedule["temperature"])
    top_k = int(schedule["top_k"])

    expected_packed_all = build_expected_packed_conditioning(
        guitar_tokens=guitar_tokens,
        style_codes_raw=style_codes_raw,
        style_rvq_levels=style_k,
        role=role_name,
        token_offset=token_offset,
    )

    verified: dict[str, dict[str, Any]] = {}
    expected_bins: dict[str, dict[str, int]] = {}
    packed_by_step: dict[str, list[int]] = {}
    for step in check_steps:
        assert 0 <= step < len(cfg_per_frame), f"Step {step} out of range for schedule"
        cond: dict[str, Any] = {
            MUSICCOCA.key: style_toks,
            INPUT_SPECTROSTREAM.key: [int(v) for v in guitar_tokens[step, :8]],
        }
        if role_tok is not None:
            cond[ROLE.key] = role_tok
        cur_cfg = cfg_per_frame[step]
        args = mrt._build_mlxfn_args(cond, cur_cfg, temp, top_k)

        packed_raw = np.asarray(args[0])
        assert np.issubdtype(packed_raw.dtype, np.integer), (
            f"step {step}: packed conditioning non-integer dtype {packed_raw.dtype}"
        )
        assert tuple(packed_raw.shape) in {(1, 1, PACKED_COND_WIDTH), (1, PACKED_COND_WIDTH)}, (
            f"step {step}: unexpected packed conditioning shape {packed_raw.shape}"
        )
        packed_vec = np.asarray(packed_raw, dtype=np.int32).reshape(PACKED_COND_WIDTH)
        if verify_packed_conditioning:
            exp_vec = expected_packed_all[step]
            if not np.array_equal(packed_vec, exp_vec):
                bad = int(np.flatnonzero(packed_vec != exp_vec)[0])
                raise AssertionError(
                    f"step {step}: packed conditioning mismatch at slot {bad}: "
                    f"got {int(packed_vec[bad])}, expected {int(exp_vec[bad])}"
                )
        packed_by_step[str(step)] = [int(x) for x in packed_vec]

        def _scalar(x: Any) -> float:
            return float(np.asarray(x).reshape(-1)[0])

        got_temp = _scalar(args[1])
        got_topk = int(round(_scalar(args[2])))
        got_music = _scalar(args[scale_offset + 0])
        got_audio = _scalar(args[scale_offset + 1])
        got_role = _scalar(args[scale_offset + 2])
        got_dad = _scalar(args[3]) if has_dad else None

        assert abs(got_temp - temp) <= 1e-5, f"step {step}: temp {got_temp} != {temp}"
        assert got_topk == top_k, f"step {step}: top_k {got_topk} != {top_k}"
        if has_dad and got_dad is not None:
            assert abs(got_dad - float(schedule["dad_alpha"])) <= 1e-5
        assert abs(got_music - cur_cfg["musiccoca"]) <= 1e-5, (
            f"step {step}: musiccoca {got_music} != {cur_cfg['musiccoca']}"
        )
        assert abs(got_audio - cur_cfg["audio"]) <= 1e-5, (
            f"step {step}: audio {got_audio} != {cur_cfg['audio']}"
        )
        assert abs(got_role - cur_cfg["role"]) <= 1e-5, (
            f"step {step}: role {got_role} != {cur_cfg['role']}"
        )
        verified[str(step)] = {
            "musiccoca": round(got_music, 6),
            "audio": round(got_audio, 6),
            "role": round(got_role, 6),
            "dad_alpha": round(got_dad, 6) if got_dad is not None else None,
            "temperature": round(got_temp, 6),
            "top_k": got_topk,
        }
        expected_bins[str(step)] = expected_cfg_bins(cur_cfg)

    return {
        "scale_offset": scale_offset,
        "token_offset": token_offset,
        "signature_has_dad_alpha": has_dad,
        "signature_num_float_scales": num_scales,
        "checked_steps": list(check_steps),
        "packed_conditioning_verified": bool(verify_packed_conditioning),
        "verified_args_by_step": verified,
        "observed_scalars_by_step": verified,
        "expected_cfg_bins_by_step": expected_bins,
        "packed_rows_by_step": packed_by_step,
    }


def compute_earliest_actual_divergence(
    *,
    tokens_a: np.ndarray,
    tokens_b: np.ndarray,
    pcm_a: np.ndarray | None = None,
    pcm_b: np.ndarray | None = None,
    cfg_per_frame_a: list[dict[str, float]] | None = None,
    cfg_per_frame_b: list[dict[str, float]] | None = None,
    nominal_intervention_sec: float = 16.0,
    encoder_priming_guard_sec: float = ENCODER_PRIMING_GUARD_SEC,
) -> dict[str, Any]:
    """Derive exact earliest actual effective divergence across input tokens, PCM, & CFG schedules.

    Ensures shared-prefix verification and causal clock cutoffs strictly use the earliest actual
    effective divergence (never hardcoding step 400 when SpectroStream priming diverges at 399).
    """
    assert tokens_a.shape == tokens_b.shape and tokens_a.ndim == 2
    tok_diffs = np.flatnonzero(np.any(tokens_a != tokens_b, axis=1))
    first_tok_step = int(tok_diffs[0]) if tok_diffs.size else None
    last_tok_step = int(tok_diffs[-1]) if tok_diffs.size else None
    changed_tok_steps = int(tok_diffs.size)

    first_pcm_sample: int | None = None
    if pcm_a is not None and pcm_b is not None:
        assert pcm_a.shape == pcm_b.shape
        pcm_diffs = np.flatnonzero(np.any(pcm_a != pcm_b, axis=1))
        first_pcm_sample = int(pcm_diffs[0]) if pcm_diffs.size else None

    first_cfg_step: int | None = None
    if cfg_per_frame_a is not None and cfg_per_frame_b is not None:
        assert len(cfg_per_frame_a) == len(cfg_per_frame_b)
        for idx, (ca, cb) in enumerate(zip(cfg_per_frame_a, cfg_per_frame_b, strict=True)):
            if ca != cb:
                first_cfg_step = idx
                break

    # Strict output-prefix equality bound across ALL conditioning inputs fed to MLX step loop
    actual_step_candidates: dict[str, int] = {}
    if first_tok_step is not None:
        actual_step_candidates["first_input_token_diff_step"] = first_tok_step
    if first_cfg_step is not None:
        actual_step_candidates["first_cfg_diff_step"] = first_cfg_step
    if actual_step_candidates:
        gov_step_src, earliest_actual_step = min(
            actual_step_candidates.items(), key=lambda kv: kv[1]
        )
    else:
        gov_step_src, earliest_actual_step = "none", int(tokens_a.shape[0])

    # Causal clock cutoff (also incorporates encoder priming guard & PCM sample divergence)
    cutoff_info = derive_earliest_effective_divergence_sec(
        nominal_intervention_sec=nominal_intervention_sec,
        observed_first_token_diff_step=first_tok_step,
        observed_first_pcm_diff_sample=first_pcm_sample,
        encoder_priming_guard_sec=encoder_priming_guard_sec,
    )
    if first_cfg_step is not None:
        cfg_sec = round(first_cfg_step * STEP_SEC_25HZ, 4)
        if cfg_sec < float(cutoff_info["effective_divergence_sec"]):
            cutoff_info["effective_divergence_sec"] = cfg_sec
            cutoff_info["governing_source"] = "first_cfg_diff_sec"
        cutoff_info["candidates_sec"]["first_cfg_diff_sec"] = cfg_sec

    return {
        "first_input_token_diff_step": first_tok_step,
        "last_input_token_diff_step": last_tok_step,
        "changed_input_token_steps": changed_tok_steps,
        "first_pcm_diff_sample": first_pcm_sample,
        "first_cfg_diff_step": first_cfg_step,
        "earliest_actual_effective_step": earliest_actual_step,
        "earliest_actual_effective_step_source": gov_step_src,
        "causal_cutoff": cutoff_info,
    }


def build_controls_rows(schedule: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str]:
    """Build canonical per-step control rows, JSONL text, and recomputed SHA-256 digest."""
    cfg_per_frame = schedule["cfg_scales_per_frame"]
    num_frames = int(schedule["num_frames"])
    if len(cfg_per_frame) != num_frames:
        raise ValueError(
            f"Schedule cfg_scales_per_frame length {len(cfg_per_frame)} != num_frames {num_frames}"
        )
    role = str(schedule["role"])
    dad_alpha = round(float(schedule["dad_alpha"]), 6)
    temperature = round(float(schedule["temperature"]), 6)
    top_k = int(schedule["top_k"])
    style_rvq_levels = int(schedule["style_rvq_levels"])
    rows: list[dict[str, Any]] = []
    for idx, raw_cfg in enumerate(cfg_per_frame):
        step_cfg = validate_cfg_scales(raw_cfg, context=f"cfg_scales_per_frame[{idx}]")
        rows.append(
            {
                "schema": CONTROLS_SCHEMA,
                "step": idx,
                "t_sec": round(idx * STEP_SEC_25HZ, 4),
                "cfg_scales": step_cfg,
                "role": role,
                "dad_alpha": dad_alpha,
                "temperature": temperature,
                "top_k": top_k,
                "style_rvq_levels": style_rvq_levels,
            }
        )
    jsonl_text = "\n".join(canonical_json_bytes(r).decode("utf-8") for r in rows) + "\n"
    return rows, jsonl_text, sha256_json(rows)


def compute_code_snapshot_digest(repo_root: Path | None = None) -> dict[str, Any]:
    """Compute a deterministic SHA-256 over the actual runner/experiment source files on disk.

    Identifies dirty or untracked code cleanly (unlike `git rev-parse HEAD` alone).
    """
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    tracked_paths: list[Path] = []
    exp_dir = root / "src/mrt3_goose/experiments"
    if exp_dir.is_dir():
        tracked_paths.extend(
            p
            for p in exp_dir.rglob("*.py")
            if p.is_file() and "__pycache__" not in p.parts
        )
    for rel in (
        "src/mrt3_goose/export/mlx_bench_core.py",
        "scripts/mrt3_experiments.py",
    ):
        cand = root / rel
        if cand.is_file():
            tracked_paths.append(cand)

    entries: list[dict[str, str]] = []
    for p in sorted(set(tracked_paths), key=lambda x: x.relative_to(root).as_posix()):
        entries.append(
            {
                "path": p.relative_to(root).as_posix(),
                "sha256": sha256_file(p),
            }
        )

    git_rev = "unknown"
    git_dirty: bool | None = None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        git_rev = proc.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        git_dirty = bool(st.stdout.strip())
    except Exception:
        pass

    return {
        "mrt3_goose_git_commit": git_rev,
        "mrt3_goose_git_dirty": git_dirty,
        "code_snapshot_sha256": sha256_json(entries),
        "code_snapshot_file_count": len(entries),
    }


def collect_runtime_digests(
    mlxfn_name: str,
    *,
    magenta_home: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Hash all MLX weights, state, SpectroStream, MusicCoCa binaries & actual code snapshot."""
    from magenta_rt import paths as mrt_paths

    if magenta_home is not None:
        mrt_paths.set_magenta_home(Path(magenta_home).expanduser())

    models_dir = Path(mrt_paths.models_dir())
    model_dir = models_dir / mlxfn_name
    assert model_dir.is_dir(), f"Missing MLX model directory: {model_dir}"
    model_files: dict[str, str] = {}
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.suffix in (".mlxfn", ".safetensors", ".json"):
            model_files[p.name] = sha256_file(p)
    assert f"{mlxfn_name}.mlxfn" in model_files, f"Missing {mlxfn_name}.mlxfn in {model_dir}"

    ss_dir = Path(mrt_paths.spectrostream_dir())
    ss_files: dict[str, str] = {}
    for fname in (
        "spectrostream_encoder_step.mlxfn",
        "spectrostream_encoder_step_state.safetensors",
    ):
        p = ss_dir / fname
        assert p.is_file(), f"Missing SpectroStream artifact: {p}"
        ss_files[fname] = sha256_file(p)

    mc_dir = Path(mrt_paths.magenta_home()) / "resources" / "musiccoca"
    mc_files: dict[str, str] = {}
    for fname in (
        "audio_preprocessor.tflite",
        "music_encoder.tflite",
        "pretrained_vector_quantizer.tflite",
    ):
        p = mc_dir / fname
        if p.is_file():
            mc_files[fname] = sha256_file(p)

    code_snap = compute_code_snapshot_digest(repo_root)
    return {
        "mlxfn_name": mlxfn_name,
        "priming_policy": "zero_initial_state_step_encoder_1frame_discard",
        "model_files_sha256": model_files,
        "spectrostream_files_sha256": ss_files,
        "musiccoca_files_sha256": mc_files,
        "mrt3_goose_git_commit": code_snap["mrt3_goose_git_commit"],
        "mrt3_goose_git_dirty": code_snap["mrt3_goose_git_dirty"],
        "code_snapshot_sha256": code_snap["code_snapshot_sha256"],
        "code_snapshot_file_count": code_snap["code_snapshot_file_count"],
    }


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp.npy"
    try:
        np.save(tmp, arr)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class OfflineMlxDriver:
    """Content-hashed offline MLX encoder/renderer with strict cache identity verification."""

    def __init__(
        self,
        *,
        mlxfn_name: str = DEFAULT_MODEL_NAME,
        magenta_home: Path | None = None,
        repo_root: Path | None = None,
        max_new_renders: int | None = None,
        budget_ledger_path: Path | None = None,
    ) -> None:
        self.mlxfn_name = mlxfn_name
        self.magenta_home = Path(magenta_home).expanduser() if magenta_home else None
        self.repo_root = Path(repo_root).resolve() if repo_root else None
        self.max_new_renders = max_new_renders
        self.budget_ledger_path = (
            Path(budget_ledger_path).resolve() if budget_ledger_path is not None else None
        )
        self.new_renders_used = self._load_spent_budget_from_ledger()
        self._runner: Any = None
        self._digests: dict[str, Any] | None = None

    def _load_spent_budget_from_ledger(self) -> int:
        """Count all previously reserved/dispatched/failed/completed render slots on disk."""
        if self.budget_ledger_path is None or not self.budget_ledger_path.is_file():
            return 0
        # Deduplicate by reservation_id so status updates (dispatched -> failed/completed)
        # count exactly once per dispatched render attempt.
        reservations: dict[str, dict[str, Any]] = {}
        for line in self.budget_ledger_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            rid = str(rec["reservation_id"])
            reservations[rid] = rec
        return len(reservations)

    def _append_budget_event(self, rec: dict[str, Any]) -> None:
        if self.budget_ledger_path is None:
            return
        self.budget_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json_bytes(rec).decode("utf-8") + "\n"
        with self.budget_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def _reserve_render_slot(
        self,
        *,
        take_stem: str,
        cache_key_sha256: str,
        miss_reason: str | None,
        reservation_id: str | None = None,
        worker_session_id: str | None = None,
    ) -> str:
        """Enforce budget and charge a slot BEFORE dispatching MLX (kept spent on failure)."""
        if self.budget_ledger_path is not None:
            self.new_renders_used = max(
                self.new_renders_used, self._load_spent_budget_from_ledger()
            )
        if self.max_new_renders is not None and self.new_renders_used >= self.max_new_renders:
            raise RuntimeError(
                f"MLX render budget exhausted ({self.new_renders_used}/{self.max_new_renders}) "
                f"after cache miss ({miss_reason}) for {take_stem}."
            )
        res_id = (
            str(reservation_id)
            if reservation_id
            else f"slot_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        )
        if self.budget_ledger_path is not None and self.budget_ledger_path.is_file():
            for ln in self.budget_ledger_path.read_text(encoding="utf-8").splitlines():
                if ln.strip() and json.loads(ln).get("reservation_id") == res_id:
                    raise RuntimeError(f"Duplicate reservation_id in budget ledger: {res_id}")
        # Charge BEFORE invoking the fallible runner so failed/interrupted dispatches still count!
        self.new_renders_used += 1
        ev: dict[str, Any] = {
            "reservation_id": res_id,
            "status": "dispatched",
            "take_stem": take_stem,
            "cache_key_sha256": cache_key_sha256,
            "miss_reason": miss_reason,
            "slot_number": self.new_renders_used,
            "timestamp": time.time(),
        }
        if worker_session_id is not None:
            ev["worker_session_id"] = str(worker_session_id)
        self._append_budget_event(ev)
        return res_id

    def record_recovered_interruption(
        self,
        *,
        reservation_id: str,
        take_stem: str,
        cache_key_sha256: str,
        error_type: str = "InterruptedWorker",
        error_message: str = "Recovered provably interrupted dispatch",
    ) -> None:
        """Resolve an orphaned dispatched reservation exactly once, keeping the slot charged."""
        if self.budget_ledger_path is None:
            return
        assert self.budget_ledger_path.is_file(), (
            f"Cannot recover reservation {reservation_id}: ledger missing"
        )
        dispatched_ev: dict[str, Any] | None = None
        for ln in self.budget_ledger_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("reservation_id") == reservation_id:
                if ev.get("status") == "dispatched":
                    dispatched_ev = ev
                elif ev.get("status") in {"completed", "failed"}:
                    raise RuntimeError(
                        f"Reservation {reservation_id} already has terminal status "
                        f"{ev.get('status')}"
                    )
        if dispatched_ev is None:
            raise RuntimeError(
                f"Cannot recover reservation {reservation_id}: no dispatched event in ledger"
            )
        assert dispatched_ev.get("take_stem") == take_stem, (
            f"Reservation {reservation_id} take_stem mismatch during recovery"
        )
        assert dispatched_ev.get("cache_key_sha256") == cache_key_sha256, (
            f"Reservation {reservation_id} cache_key_sha256 mismatch during recovery"
        )
        self._append_budget_event(
            {
                "reservation_id": reservation_id,
                "status": "failed",
                "take_stem": take_stem,
                "cache_key_sha256": cache_key_sha256,
                "error_type": error_type,
                "error_message": error_message,
                "recovered": True,
                "timestamp": time.time(),
            }
        )

    def runtime_digests(self) -> dict[str, Any]:
        if self._digests is None:
            self._digests = collect_runtime_digests(
                self.mlxfn_name,
                magenta_home=self.magenta_home,
                repo_root=self.repo_root,
            )
        return self._digests

    def _get_runner(self) -> Any:
        if self._runner is None:
            from mrt3_goose.export.mlx_bench_core import FrontierMlxRunner

            self._runner = FrontierMlxRunner(magenta_home=self.magenta_home)
        return self._runner

    def get_system(self, dad_alpha: float = DEFAULT_DAD_ALPHA) -> Any:
        return self._get_runner().get_system(self.mlxfn_name, dad_alpha)

    def encode_model_send(self, clip_key: str, model_send_48k: np.ndarray) -> np.ndarray:
        """Encode 48 kHz stereo float32 Model Send PCM to `(T, 8)` int32 SpectroStream tokens."""
        arr = np.ascontiguousarray(model_send_48k, dtype=np.float32)
        assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS
        assert np.isfinite(arr).all()
        mrt = self.get_system(DEFAULT_DAD_ALPHA)
        # Key by exact PCM hash so distinct inputs can never collide in memory cache
        key = f"{clip_key}::{sha256_pcm_48k(arr)[:16]}"
        toks = self._get_runner().encode_guitar_tokens(key, arr, mrt)
        raw = np.asarray(toks)
        assert np.issubdtype(raw.dtype, np.integer), f"Encoder returned non-integer {raw.dtype}"
        assert raw.ndim == 2 and raw.shape[1] == 8
        assert int(raw.min()) >= 0 and int(raw.max()) < CODEBOOK_VOCAB_SIZE
        out = np.asarray(raw, dtype=np.int32)
        assert np.array_equal(out.astype(np.int64), raw.astype(np.int64))
        return out

    def encode_model_send_fresh(
        self,
        model_send_48k: np.ndarray,
        *,
        expected_num_frames: int | None = None,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Uncached fresh SpectroStream encode bypassing `_encoded_cache`, with template check.

        Validates the vendored encoder's raw int64 output shape & `[0, 1024)` range BEFORE
        lossless int32 conversion and asserts `mrt._encoder[1]` template immutability.
        """
        arr = np.ascontiguousarray(model_send_48k, dtype=np.float32)
        assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS
        assert np.isfinite(arr).all()
        mrt = self.get_system(DEFAULT_DAD_ALPHA)

        enc_before: str | None = None
        if getattr(mrt, "_encoder", None) is not None:
            enc_before = hash_mlx_state_template(mrt._encoder[1])

        t0 = time.perf_counter()
        if hasattr(mrt, "_encode_stream"):
            from magenta_rt import audio as mrt_audio
            from magenta_rt.mlx.system import A2AStreamState

            wf = mrt_audio.Waveform(arr, TARGET_SAMPLE_RATE)
            fresh_state = A2AStreamState(
                model_state=list(mrt._initial_state),
                encoder_state=None,
                pending_samples=None,
                encoder_primed=False,
            )
            raw_toks = np.asarray(mrt._encode_stream(wf, fresh_state))
        else:
            # Test double path: bypass cache via unique ephemeral nonce key
            nonce_key = f"fresh__{uuid.uuid4().hex}"
            raw_toks = np.asarray(self._get_runner().encode_guitar_tokens(nonce_key, arr, mrt))
        elapsed = round(time.perf_counter() - t0, 4)

        enc_after: str | None = None
        if getattr(mrt, "_encoder", None) is not None:
            enc_after = hash_mlx_state_template(mrt._encoder[1])
            if enc_before is not None:
                assert enc_after == enc_before, (
                    f"SpectroStream step-encoder initial state template mutated: "
                    f"{enc_before} != {enc_after}"
                )

        assert np.issubdtype(raw_toks.dtype, np.integer), (
            f"Vendored encoder returned non-integer dtype: {raw_toks.dtype}"
        )
        assert raw_toks.ndim == 2 and raw_toks.shape[1] == 8, (
            f"Vendored encoder returned unexpected shape {raw_toks.shape}"
        )
        if expected_num_frames is not None:
            assert int(raw_toks.shape[0]) == int(expected_num_frames), (
                f"Vendored encoder frame count {raw_toks.shape[0]} != {expected_num_frames}"
            )
        min_v = int(raw_toks.min())
        max_v = int(raw_toks.max())
        assert min_v >= 0 and max_v < CODEBOOK_VOCAB_SIZE, (
            f"Vendored encoder tokens out of [0, {CODEBOOK_VOCAB_SIZE}): [{min_v}, {max_v}]"
        )
        out_i32 = np.ascontiguousarray(raw_toks, dtype=np.int32)
        assert np.array_equal(out_i32.astype(np.int64), raw_toks.astype(np.int64)), (
            "Lossless int64 -> int32 token conversion failed"
        )
        meta = {
            "raw_dtype": str(raw_toks.dtype),
            "shape": list(out_i32.shape),
            "tokens_sha256": sha256_array(out_i32),
            "pcm_sha256": sha256_pcm_48k(arr),
            "encode_elapsed_sec": elapsed,
            "encoder_template_sha256": enc_after,
            "bypassed_encode_cache": True,
        }
        return out_i32, elapsed, meta

    def build_cache_key(
        self,
        *,
        guitar_tokens: np.ndarray,
        style_codes_raw: list[int],
        schedule: dict[str, Any],
        seed: int,
    ) -> dict[str, Any]:
        dig = self.runtime_digests()
        toks_8 = np.asarray(guitar_tokens[:, :8], dtype=np.int32)
        if toks_8.ndim != 2 or toks_8.shape[1] != 8:
            raise ValueError(f"Expected guitar_tokens shape (T, 8), got {toks_8.shape}")
        if toks_8.shape[0] != int(schedule["num_frames"]):
            raise ValueError(
                f"guitar_tokens frames {toks_8.shape[0]} != schedule num_frames "
                f"{schedule['num_frames']}"
            )
        if int(toks_8.min()) < 0 or int(toks_8.max()) >= CODEBOOK_VOCAB_SIZE:
            raise ValueError("guitar_tokens values out of [0, 1024) codebook range")

        # Always recompute effective controls digest directly from the submitted per-step rows!
        _rows, _jsonl_text, effective_controls_sha = build_controls_rows(schedule)
        payload = {
            "mlxfn_name": self.mlxfn_name,
            "model_files_sha256": dig["model_files_sha256"],
            "spectrostream_files_sha256": dig["spectrostream_files_sha256"],
            "musiccoca_files_sha256": dig["musiccoca_files_sha256"],
            "priming_policy": dig["priming_policy"],
            "guitar_tokens_sha256": sha256_array(toks_8),
            "style_codes_k": [int(x) for x in style_codes_raw[: int(schedule["style_rvq_levels"])]],
            "style_rvq_levels": int(schedule["style_rvq_levels"]),
            "controls_sha256": effective_controls_sha,
            "num_frames": int(schedule["num_frames"]),
            "seed": int(seed),
            "mrt3_goose_git_commit": dig["mrt3_goose_git_commit"],
            "code_snapshot_sha256": dig.get("code_snapshot_sha256"),
        }
        return {"cache_key_sha256": sha256_json(payload), "cache_key_inputs": payload}

    @staticmethod
    def _verify_output_artifacts(
        *,
        wav_path: Path,
        q0_path: Path,
        all_path: Path,
        num_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, str, str, str]:
        """Verify PCM16 stereo 48 kHz WAV and `(T, 12)` int32 codebooks strictly."""
        expected_samples = int(num_frames) * FRAME_HOP_SAMPLES
        info = sf.info(str(wav_path))
        if (
            info.format != "WAV"
            or info.subtype != "PCM_16"
            or int(info.samplerate) != TARGET_SAMPLE_RATE
            or int(info.channels) != TARGET_CHANNELS
            or int(info.frames) != expected_samples
        ):
            raise ValueError(
                f"Invalid render WAV format/dims in {wav_path}: format={info.format}, "
                f"subtype={info.subtype}, sr={info.samplerate}, ch={info.channels}, "
                f"frames={info.frames} (expected {expected_samples})"
            )

        disk_pcm, sr = read_audio_stereo_48k(wav_path)
        if sr != TARGET_SAMPLE_RATE or disk_pcm.shape != (expected_samples, TARGET_CHANNELS):
            raise ValueError(f"Decoded PCM shape/sr mismatch in {wav_path}")
        if not np.isfinite(disk_pcm).all():
            raise ValueError(f"Non-finite decoded PCM in {wav_path}")

        all_raw = np.load(all_path)
        if not np.issubdtype(all_raw.dtype, np.integer):
            raise ValueError(f"Non-integer codebooks dtype {all_raw.dtype} in {all_path}")
        all_codes = np.asarray(all_raw, dtype=np.int32)
        if all_codes.shape != (num_frames, 12):
            raise ValueError(f"Codebook shape {all_codes.shape} != ({num_frames}, 12)")
        if int(all_codes.min()) < 0 or int(all_codes.max()) >= CODEBOOK_VOCAB_SIZE:
            raise ValueError(
                f"Codebook values out of [0, {CODEBOOK_VOCAB_SIZE}) in {all_path}: "
                f"[{int(all_codes.min())}, {int(all_codes.max())}]"
            )

        q0_raw = np.load(q0_path)
        if not np.issubdtype(q0_raw.dtype, np.integer):
            raise ValueError(f"Non-integer q0 dtype {q0_raw.dtype} in {q0_path}")
        q0 = np.asarray(q0_raw, dtype=np.int32)
        if q0.shape != (num_frames,) or not np.array_equal(all_codes[:, 0], q0):
            raise ValueError(f"q0 mismatch against all_codes[:, 0] in {q0_path}")

        return (
            disk_pcm,
            all_codes,
            q0,
            sha256_file(wav_path),
            sha256_pcm_48k(disk_pcm),
            sha256_array(all_codes),
            sha256_file(all_path),
            sha256_file(q0_path),
        )

    def _try_load_verified_cache(
        self,
        *,
        render_cache_path: Path,
        wav_path: Path,
        q0_path: Path,
        all_path: Path,
        input_tokens_path: Path,
        controls_path: Path,
        controls_text: str,
        cache_info: dict[str, Any],
        guitar_tokens_sha: str,
        num_frames: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Accept a render cache hit ONLY if full cache key AND all on-disk hashes verify."""
        required = (render_cache_path, wav_path, q0_path, all_path, controls_path)
        missing = [p.name for p in required if not p.is_file()]
        if missing:
            return None, f"missing_files:{','.join(missing)}"
        try:
            saved = json.loads(render_cache_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, f"corrupt_cache_manifest:{exc}"

        if saved.get("schema") != RENDER_CACHE_SCHEMA:
            return None, f"schema_mismatch:{saved.get('schema')}"
        if saved.get("cache_key_sha256") != cache_info["cache_key_sha256"]:
            return None, "cache_key_sha256_mismatch"
        if saved.get("cache_key_inputs") != cache_info["cache_key_inputs"]:
            return None, "cache_key_inputs_mismatch"

        # Verify controls JSONL file matches exact submitted controls bytes and trusted hash
        try:
            if controls_path.read_text(encoding="utf-8") != controls_text:
                return None, "controls_content_mismatch"
            if sha256_file(controls_path) != saved.get("controls_file_sha256"):
                return None, "controls_file_sha256_mismatch"
        except Exception as exc:
            return None, f"controls_read_error:{exc}"

        # Require non-empty input-token digest AND verified input_tokens.npy for this schema!
        saved_inp_sha = saved.get("input_tokens_file_sha256")
        if not isinstance(saved_inp_sha, str) or not saved_inp_sha.strip():
            return None, "missing_input_tokens_file_sha256"
        if saved.get("guitar_tokens_sha256") != guitar_tokens_sha:
            return None, "guitar_tokens_sha256_mismatch"
        if not input_tokens_path.is_file():
            return None, "missing_input_tokens_file"
        if sha256_file(input_tokens_path) != saved_inp_sha:
            return None, "input_tokens_file_sha256_mismatch"
        try:
            inp_raw = np.load(input_tokens_path)
            if not np.issubdtype(inp_raw.dtype, np.integer):
                return None, f"input_tokens_non_integer_dtype:{inp_raw.dtype}"
            inp_arr = np.asarray(inp_raw, dtype=np.int32)
            if inp_arr.shape != (num_frames, 8):
                return None, f"input_tokens_shape_mismatch:{inp_arr.shape}"
            if int(inp_arr.min()) < 0 or int(inp_arr.max()) >= CODEBOOK_VOCAB_SIZE:
                return None, "input_tokens_out_of_range"
            if sha256_array(inp_arr) != guitar_tokens_sha:
                return None, "input_tokens_array_mismatch"
        except Exception as exc:
            return None, f"input_tokens_read_error:{exc}"

        # Verify WAV format/dims, WAV file hash, decoded PCM hash, and codebook hashes/range
        try:
            (
                disk_pcm,
                all_codes,
                _q0,
                wav_sha,
                pcm_sha,
                toks_sha,
                all_file_sha,
                q0_file_sha,
            ) = self._verify_output_artifacts(
                wav_path=wav_path,
                q0_path=q0_path,
                all_path=all_path,
                num_frames=num_frames,
            )
        except Exception as exc:
            return None, f"artifact_validation_failed:{exc}"

        if wav_sha != saved.get("wav_file_sha256"):
            return None, "wav_file_sha256_mismatch"
        if pcm_sha != saved.get("pcm_sha256"):
            return None, "pcm_sha256_mismatch"
        if toks_sha != saved.get("tokens_sha256"):
            return None, "tokens_sha256_mismatch"
        if all_file_sha != saved.get("all_tokens_file_sha256"):
            return None, "all_tokens_file_sha256_mismatch"
        if q0_file_sha != saved.get("q0_file_sha256"):
            return None, "q0_file_sha256_mismatch"

        return (
            {
                "wav_path": wav_path,
                "q0_path": q0_path,
                "all_tokens_path": all_path,
                "input_tokens_path": input_tokens_path if input_tokens_path.is_file() else None,
                "controls_path": controls_path,
                "render_cache_path": render_cache_path,
                "wav_file_sha256": wav_sha,
                "pcm_sha256": pcm_sha,
                "tokens_sha256": toks_sha,
                "guitar_tokens_sha256": guitar_tokens_sha,
                "controls_sha256": cache_info["cache_key_inputs"]["controls_sha256"],
                "cached": True,
                "cache_miss_reason": None,
                "elapsed_sec": 0.0,
                "frames": int(disk_pcm.shape[0]),
                "num_steps_25hz": int(all_codes.shape[0]),
                "disk_pcm": disk_pcm,
                "all_codes": all_codes,
                "cache_key": cache_info,
            },
            None,
        )

    def verify_cached_take(
        self,
        *,
        guitar_tokens: np.ndarray,
        style_codes_raw: list[int],
        schedule: dict[str, Any],
        seed: int,
        out_dir: Path,
        take_stem: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Strictly read-only cache integrity check for an already-completed take.

        NEVER reserves budget, NEVER writes controls/input tokens/sidecars, and NEVER
        invokes the MLX runner. Returns `(cached_result, None)` when all on-disk files,
        digests, input tokens, controls, and runtime digests verify, or `(None, reason)`.
        """
        num_frames = int(schedule["num_frames"])
        toks_8 = np.ascontiguousarray(np.asarray(guitar_tokens[:, :8], dtype=np.int32))
        guitar_tokens_sha = sha256_array(toks_8)

        _rows, controls_text, _effective_controls_sha = build_controls_rows(schedule)
        cache_info = self.build_cache_key(
            guitar_tokens=toks_8,
            style_codes_raw=style_codes_raw,
            schedule=schedule,
            seed=seed,
        )

        return self._try_load_verified_cache(
            render_cache_path=out_dir / f"{take_stem}.render_cache.json",
            wav_path=out_dir / f"{take_stem}.wav",
            q0_path=out_dir / f"{take_stem}.npy",
            all_path=out_dir / f"{take_stem}_all.npy",
            input_tokens_path=out_dir / f"{take_stem}_input_tokens.npy",
            controls_path=out_dir / f"{take_stem}.controls.jsonl",
            controls_text=controls_text,
            cache_info=cache_info,
            guitar_tokens_sha=guitar_tokens_sha,
            num_frames=num_frames,
        )

    def render_take(
        self,
        *,
        guitar_tokens: np.ndarray,
        style_codes_raw: list[int],
        schedule: dict[str, Any],
        seed: int,
        out_dir: Path,
        take_stem: str,
        bypass_cache: bool = False,
        reservation_id: str | None = None,
        worker_session_id: str | None = None,
        capture_call_trace: bool = False,
    ) -> dict[str, Any]:
        """Render one deterministic batch-1 MLX take -> PCM16 WAV + `(T, 12)` codes."""
        num_frames = int(schedule["num_frames"])
        toks_8 = np.ascontiguousarray(np.asarray(guitar_tokens[:, :8], dtype=np.int32))
        guitar_tokens_sha = sha256_array(toks_8)

        _rows, controls_text, effective_controls_sha = build_controls_rows(schedule)
        cache_info = self.build_cache_key(
            guitar_tokens=toks_8,
            style_codes_raw=style_codes_raw,
            schedule=schedule,
            seed=seed,
        )

        wav_path = out_dir / f"{take_stem}.wav"
        q0_path = out_dir / f"{take_stem}.npy"
        all_path = out_dir / f"{take_stem}_all.npy"
        input_tokens_path = out_dir / f"{take_stem}_input_tokens.npy"
        controls_path = out_dir / f"{take_stem}.controls.jsonl"
        render_cache_path = out_dir / f"{take_stem}.render_cache.json"
        call_trace_path = (out_dir / f"{take_stem}.call_trace.json") if capture_call_trace else None

        # 1. Read-only strict cache check BEFORE writing any file or invoking MLX!
        miss_reason = "bypass_cache"
        if not bypass_cache:
            cached_res, miss_reason = self._try_load_verified_cache(
                render_cache_path=render_cache_path,
                wav_path=wav_path,
                q0_path=q0_path,
                all_path=all_path,
                input_tokens_path=input_tokens_path,
                controls_path=controls_path,
                controls_text=controls_text,
                cache_info=cache_info,
                guitar_tokens_sha=guitar_tokens_sha,
                num_frames=num_frames,
            )
            if cached_res is not None:
                cached_res["reservation_id"] = None
                return cached_res

        # 2. Reserve & charge render budget BEFORE launching any fallible setup or MLX execution!
        res_id = self._reserve_render_slot(
            take_stem=take_stem,
            cache_key_sha256=cache_info["cache_key_sha256"],
            miss_reason=miss_reason,
            reservation_id=reservation_id,
            worker_session_id=worker_session_id,
        )

        # Catch BaseException (incl. KeyboardInterrupt!) across ALL fallible post-reservation
        # setup (directory/controls/token writes, runner init), render, inner-cache rejection,
        # output verification, call-trace checks, and sidecar persistence so every charged
        # reservation gets exactly ONE terminal event ('completed' ONLY after verified artifacts
        # exist on disk; 'failed' on any exception).
        call_trace_doc: dict[str, Any] | None = None
        packed_cond_rows: np.ndarray | None = None
        packed_cond_path: Path | None = None
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(controls_path, controls_text)
            _atomic_save_npy(input_tokens_path, toks_8)

            runner = self._get_runner()
            render_kwargs: dict[str, Any] = {
                "mlxfn_name": self.mlxfn_name,
                "dad_alpha": float(schedule["dad_alpha"]),
                "guitar_tokens": toks_8,
                "style": [int(x) for x in style_codes_raw[: int(schedule["style_rvq_levels"])]],
                "role": str(schedule["role"]),
                "cfg_scales": schedule["baseline_cfg"],
                "cfg_scales_per_frame": schedule["cfg_scales_per_frame"],
                "temperature": float(schedule["temperature"]),
                "top_k": int(schedule["top_k"]),
                "seed": int(seed),
                "style_rvq_levels": int(schedule["style_rvq_levels"]),
                "out_wav_path": wav_path,
                "out_q0_path": q0_path,
                "out_all_tokens_path": all_path,
                "overwrite": True,
            }
            if call_trace_path is not None:
                render_kwargs["out_call_trace_path"] = call_trace_path
            _, q0_ret, inner_cached, elapsed = runner.render_batch1(**render_kwargs)
            if bool(inner_cached):
                raise RuntimeError(
                    f"Inner runner returned a cached hit (inner_cached=True) on charged "
                    f"uncached dispatch for {take_stem} (overwrite=True required)."
                )
            # Strictly verify newly written PCM16 WAV and (T, 12) codebooks on disk
            (
                disk_pcm,
                all_codes,
                q0_disk,
                wav_sha,
                pcm_sha,
                toks_sha,
                all_file_sha,
                q0_file_sha,
            ) = self._verify_output_artifacts(
                wav_path=wav_path,
                q0_path=q0_path,
                all_path=all_path,
                num_frames=num_frames,
            )
            assert np.array_equal(q0_disk, np.asarray(q0_ret, dtype=np.int32)), (
                f"Runner returned q0 differing from on-disk {q0_path}"
            )

            if call_trace_path is not None:
                call_trace_doc, packed_cond_path, packed_cond_rows = (
                    verify_call_trace_against_schedule(
                        call_trace_path=call_trace_path,
                        guitar_tokens=toks_8,
                        style_codes_raw=style_codes_raw,
                        schedule=schedule,
                        expected_seed=int(seed),
                    )
                )

            # Persist verified render cache sidecar atomically BEFORE marking ledger completed!
            cache_sidecar: dict[str, Any] = {
                "schema": RENDER_CACHE_SCHEMA,
                "cache_key_sha256": cache_info["cache_key_sha256"],
                "cache_key_inputs": cache_info["cache_key_inputs"],
                "wav_file_sha256": wav_sha,
                "pcm_sha256": pcm_sha,
                "tokens_sha256": toks_sha,
                "all_tokens_file_sha256": all_file_sha,
                "q0_file_sha256": q0_file_sha,
                "input_tokens_file_sha256": sha256_file(input_tokens_path),
                "guitar_tokens_sha256": guitar_tokens_sha,
                "controls_file_sha256": sha256_file(controls_path),
                "controls_sha256": effective_controls_sha,
                "frames": int(disk_pcm.shape[0]),
                "num_steps_25hz": int(all_codes.shape[0]),
            }
            if call_trace_path is not None and call_trace_doc is not None and packed_cond_path:
                cache_sidecar["call_trace_file_sha256"] = sha256_file(call_trace_path)
                cache_sidecar["packed_cond_file_sha256"] = sha256_file(packed_cond_path)
                cache_sidecar["packed_cond_sha256"] = str(call_trace_doc["packed_cond_sha256"])
                cache_sidecar["observed_scalars_sha256"] = str(
                    call_trace_doc["observed_scalars_sha256"]
                )
                cache_sidecar["prng_key_u32"] = list(call_trace_doc["prng_key_u32"])
            atomic_write_json(render_cache_path, cache_sidecar)
        except BaseException as exc:
            # Slot remains permanently spent on failure or interruption (incl. KeyboardInterrupt)!
            fail_ev: dict[str, Any] = {
                "reservation_id": res_id,
                "status": "failed",
                "take_stem": take_stem,
                "cache_key_sha256": cache_info["cache_key_sha256"],
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "timestamp": time.time(),
            }
            if worker_session_id is not None:
                fail_ev["worker_session_id"] = str(worker_session_id)
            self._append_budget_event(fail_ev)
            raise

        comp_ev: dict[str, Any] = {
            "reservation_id": res_id,
            "status": "completed",
            "take_stem": take_stem,
            "cache_key_sha256": cache_info["cache_key_sha256"],
            "elapsed_sec": round(float(elapsed), 3),
            "timestamp": time.time(),
        }
        if worker_session_id is not None:
            comp_ev["worker_session_id"] = str(worker_session_id)
        self._append_budget_event(comp_ev)

        res_dict: dict[str, Any] = {
            "reservation_id": res_id,
            "worker_session_id": worker_session_id,
            "wav_path": wav_path,
            "q0_path": q0_path,
            "all_tokens_path": all_path,
            "input_tokens_path": input_tokens_path,
            "controls_path": controls_path,
            "render_cache_path": render_cache_path,
            "wav_file_sha256": wav_sha,
            "pcm_sha256": pcm_sha,
            "tokens_sha256": toks_sha,
            "guitar_tokens_sha256": guitar_tokens_sha,
            "controls_sha256": effective_controls_sha,
            "cached": False,
            "cache_miss_reason": miss_reason,
            "elapsed_sec": round(float(elapsed), 3),
            "frames": int(disk_pcm.shape[0]),
            "num_steps_25hz": int(all_codes.shape[0]),
            "disk_pcm": disk_pcm,
            "all_codes": all_codes,
            "cache_key": cache_info,
        }
        if call_trace_path is not None and call_trace_doc is not None and packed_cond_path:
            res_dict.update(
                {
                    "call_trace_path": call_trace_path,
                    "call_trace_file_sha256": sha256_file(call_trace_path),
                    "packed_cond_path": packed_cond_path,
                    "packed_cond_file_sha256": sha256_file(packed_cond_path),
                    "packed_cond_sha256": str(call_trace_doc["packed_cond_sha256"]),
                    "packed_cond_rows": np.asarray(packed_cond_rows, dtype=np.int32),
                    "observed_scalars_sha256": str(call_trace_doc["observed_scalars_sha256"]),
                    "prng_key_u32": list(call_trace_doc["prng_key_u32"]),
                    "call_trace": call_trace_doc,
                }
            )
        return res_dict
