"""Shared synthetic 48 kHz stereo fixtures for Gate 1 unit tests (CPU-only, zero downloads)."""

from __future__ import annotations

import numpy as np

from mrt3_goose.audio import TARGET_SAMPLE_RATE


def make_harmonic_stereo(
    duration_sec: float,
    freqs_hz: list[float],
    *,
    amp: float = 0.25,
    mod_hz: float = 0.0,
    pan: float = 0.0,
    sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Generate a deterministic stereo harmonic signal at `sr` Hz with shape (N, 2)."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    wave = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs_hz):
        weight = 1.0 / (idx + 1)
        wave += weight * np.sin(2.0 * np.pi * f * t + 0.37 * idx)
    peak = np.max(np.abs(wave)) + 1e-12
    wave = (wave / peak) * amp
    if mod_hz > 0.0:
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * mod_hz * t)
        wave = wave * env

    left_gain = np.sqrt(0.5 * (1.0 - pan))
    right_gain = np.sqrt(0.5 * (1.0 + pan))
    stereo = np.stack([wave * left_gain, wave * right_gain], axis=1)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def make_synthetic_guitar_and_keys(
    duration_sec: float = 60.0,
    *,
    sr: int = TARGET_SAMPLE_RATE,
    keys_rest_ranges: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create distinct synthetic guitar & keys 48 kHz stereo stems with keys-resting windows.

    Guitar uses harmonics around 587/880/1318/1760/2637 Hz (> -16 dBFS).
    Keys uses distinct harmonics around 329.6/415.3/493.9/659.3/987.8 Hz and rests
    during `keys_rest_ranges` so asymmetric silent-region leakage is well-defined.
    """
    guitar = make_harmonic_stereo(
        duration_sec,
        freqs_hz=[587.33, 880.0, 1318.51, 1760.0, 2637.02],
        amp=0.75,
        mod_hz=1.7,
        pan=-0.25,
        sr=sr,
    )
    keys = make_harmonic_stereo(
        duration_sec,
        freqs_hz=[329.63, 415.30, 493.88, 659.25, 987.77],
        amp=0.22,
        mod_hz=0.85,
        pan=0.25,
        sr=sr,
    )

    if keys_rest_ranges is None:
        keys_rest_ranges = [
            (duration_sec * 0.20, duration_sec * 0.35),
            (duration_sec * 0.65, duration_sec * 0.80),
        ]
    for start_s, end_s in keys_rest_ranges:
        a = max(0, int(round(start_s * sr)))
        b = min(keys.shape[0], int(round(end_s * sr)))
        keys[a:b] = 0.0

    return guitar, keys
