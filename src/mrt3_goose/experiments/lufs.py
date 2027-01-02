"""Pure-Python ITU-R BS.1770-4 integrated LUFS and 4x oversampled true-peak measurement at 48 kHz.

Zero external binary (ffmpeg) dependency in core scoring and blind packaging. Enforces
AGENTS.md 48 kHz stereo float PCM invariants loudly on every call.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, resample_poly

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE

# ITU-R BS.1770-4 48 kHz biquad K-weighting coefficients (pre-filter shelf + RLB HPF)
_B1_48K = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_A1_48K = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_B2_48K = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_A2_48K = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)

_BLOCK_SAMPLES_48K = 19_200  # 400 ms at 48 kHz
_HOP_SAMPLES_48K = 4_800  # 100 ms (75% overlap) at 48 kHz
_ABS_GATE_LUFS = -70.0
_REL_GATE_OFFSET_LU = -10.0


def _validate_stereo_48k(
    audio_48k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> np.ndarray:
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"ITU-R BS.1770-4 coefficients require 48000 Hz audio, got {sample_rate} Hz"
    )
    arr = np.asarray(audio_48k, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2), got {arr.shape}"
    )
    assert arr.shape[0] > 0, "Audio array cannot be empty"
    assert np.isfinite(arr).all(), "Audio contains NaN or Inf values"
    return arr


def k_weight_48k_f64(audio_48k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Apply double-precision ITU-R BS.1770-4 K-weighting to 48 kHz stereo audio."""
    x = _validate_stereo_48k(audio_48k, sample_rate=sample_rate)
    stage1 = lfilter(_B1_48K, _A1_48K, x, axis=0)
    stage2 = lfilter(_B2_48K, _A2_48K, stage1, axis=0)
    return np.ascontiguousarray(stage2, dtype=np.float64)


def integrated_lufs_48k(
    audio_48k: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> float | None:
    """Compute ITU-R BS.1770-4 gated integrated loudness in LUFS, or `None` if gated silent."""
    y = k_weight_48k_f64(audio_48k, sample_rate=sample_rate)
    n = y.shape[0]
    sq = y * y  # (N, 2)

    if n < _BLOCK_SAMPLES_48K:
        # Short excerpt fallback (< 400 ms): single ungated block against -70 LUFS absolute floor
        z_sum = float(np.sum(np.mean(sq, axis=0)))
        if z_sum <= 0.0:
            return None
        l_val = -0.691 + 10.0 * np.log10(z_sum)
        return round(float(l_val), 3) if l_val > _ABS_GATE_LUFS else None

    n_blocks = 1 + (n - _BLOCK_SAMPLES_48K) // _HOP_SAMPLES_48K
    # Exact O(N) block mean-square via cumulative sum per channel
    csum = np.zeros((n + 1, TARGET_CHANNELS), dtype=np.float64)
    np.cumsum(sq, axis=0, out=csum[1:])
    starts = np.arange(n_blocks, dtype=np.int64) * _HOP_SAMPLES_48K
    ends = starts + _BLOCK_SAMPLES_48K
    block_ms = (csum[ends] - csum[starts]) / float(_BLOCK_SAMPLES_48K)  # (B, 2)
    # G_L = G_R = 1.0 for 2-channel stereo
    z_blocks = np.sum(block_ms, axis=1)

    with np.errstate(divide="ignore"):
        l_blocks = np.where(z_blocks > 0.0, -0.691 + 10.0 * np.log10(z_blocks), -np.inf)

    abs_mask = l_blocks > _ABS_GATE_LUFS
    if not np.any(abs_mask):
        return None

    z_abs_mean = float(np.mean(z_blocks[abs_mask]))
    if z_abs_mean <= 0.0:
        return None
    gamma_r = (-0.691 + 10.0 * np.log10(z_abs_mean)) + _REL_GATE_OFFSET_LU

    rel_mask = abs_mask & (l_blocks > gamma_r)
    if not np.any(rel_mask):
        return None

    z_rel_mean = float(np.mean(z_blocks[rel_mask]))
    if z_rel_mean <= 0.0:
        return None
    return round(float(-0.691 + 10.0 * np.log10(z_rel_mean)), 3)


def true_peak_dbfs_48k(
    audio_48k: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    oversample: int = 4,
) -> float:
    """Compute 4x polyphase-oversampled inter-sample true peak in dBTP."""
    x = _validate_stereo_48k(audio_48k, sample_rate=sample_rate)
    assert oversample >= 1
    if oversample == 1 or x.shape[0] < 16:
        peak = float(np.max(np.abs(x)))
    else:
        up = resample_poly(x, up=oversample, down=1, axis=0)
        peak = float(max(float(np.max(np.abs(x))), float(np.max(np.abs(up)))))
    return round(float(20.0 * np.log10(max(peak, 1e-12))), 3)


def compute_loudness_match_gain_db(
    audio_48k: np.ndarray,
    *,
    target_lufs: float = -21.0,
    max_true_peak_dbtp: float = -1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> dict[str, float | bool | None]:
    """Compute constant gain to reach `target_lufs` without exceeding `max_true_peak_dbtp`."""
    lufs = integrated_lufs_48k(audio_48k, sample_rate=sample_rate)
    tp_db = true_peak_dbfs_48k(audio_48k, sample_rate=sample_rate)
    if lufs is None:
        return {
            "measured_lufs": None,
            "measured_true_peak_dbtp": tp_db,
            "applied_gain_db": 0.0,
            "expected_lufs": None,
            "expected_true_peak_dbtp": tp_db,
            "peak_limited": False,
        }
    desired_gain = float(target_lufs) - float(lufs)
    headroom_cap = float(max_true_peak_dbtp) - float(tp_db)
    peak_limited = desired_gain > headroom_cap
    applied_gain = min(desired_gain, headroom_cap)
    return {
        "measured_lufs": round(float(lufs), 3),
        "measured_true_peak_dbtp": round(float(tp_db), 3),
        "applied_gain_db": round(float(applied_gain), 3),
        "expected_lufs": round(float(lufs + applied_gain), 3),
        "expected_true_peak_dbtp": round(float(tp_db + applied_gain), 3),
        "peak_limited": bool(peak_limited),
    }
