"""Multi-model STFT ensembling (avg_fft / min_fft) compliant with AGENTS.md Rule 3.6.

Strictly combines neural separation outputs via linear sum, weighted avg_fft, or min_fft.
NO custom FFT spectral subtractors, Wiener filters, or static midrange notches.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import istft, stft

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE


def _validate_signals(signals: Sequence[np.ndarray]) -> tuple[int, list[np.ndarray]]:
    if not signals:
        raise ValueError("combine requires at least one stereo signal.")
    ref_shape = signals[0].shape
    assert len(ref_shape) == 2 and ref_shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2), got {ref_shape}"
    )
    assert ref_shape[0] > 0, "Cannot combine empty signals."
    validated: list[np.ndarray] = []
    for idx, sig in enumerate(signals):
        assert sig.shape == ref_shape, (
            f"Signal {idx} shape {sig.shape} does not match reference shape {ref_shape}"
        )
        assert np.isfinite(sig).all(), f"Signal {idx} contains non-finite values."
        validated.append(np.ascontiguousarray(sig, dtype=np.float32))
    return int(ref_shape[0]), validated


def sum_keys_stems(
    piano: np.ndarray | None,
    other: np.ndarray | None,
) -> np.ndarray:
    """Linearly sum 6-stem piano + other into Goose's keys/other stem (zero phase smear)."""
    if piano is None and other is None:
        raise ValueError("At least one of 'piano' or 'other' stems must be present.")
    if piano is None:
        assert other is not None
        assert other.ndim == 2 and other.shape[1] == TARGET_CHANNELS
        return np.ascontiguousarray(other, dtype=np.float32)
    if other is None:
        assert piano.ndim == 2 and piano.shape[1] == TARGET_CHANNELS
        return np.ascontiguousarray(piano, dtype=np.float32)
    assert piano.shape == other.shape, (
        f"piano {piano.shape} and other {other.shape} must have exact sample-count parity"
    )
    return np.ascontiguousarray(
        (piano.astype(np.float64) + other.astype(np.float64)).astype(np.float32)
    )


def _match_length(x: np.ndarray, target_len: int) -> np.ndarray:
    if x.shape[0] > target_len:
        return x[:target_len]
    if x.shape[0] < target_len:
        return np.pad(x, (0, target_len - x.shape[0]), mode="constant")
    return x


def combine_avg_fft(
    signals: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    n_fft: int = 4096,
    hop_length: int = 1024,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Combine multiple neural estimates via weighted STFT magnitude & phase averaging."""
    n_samples, sigs = _validate_signals(signals)
    if len(sigs) == 1:
        return sigs[0].copy()

    if weights is None:
        norm_w = np.full(len(sigs), 1.0 / len(sigs), dtype=np.float64)
    else:
        if len(weights) != len(sigs):
            raise ValueError(f"weights length {len(weights)} != signals length {len(sigs)}")
        w_arr = np.asarray(weights, dtype=np.float64)
        if np.any(w_arr <= 0):
            raise ValueError("All ensemble weights must be > 0.")
        norm_w = w_arr / np.sum(w_arr)

    noverlap = n_fft - hop_length
    out = np.empty((n_samples, TARGET_CHANNELS), dtype=np.float32)
    for ch in range(TARGET_CHANNELS):
        specs = [
            stft(
                s[:, ch],
                fs=sample_rate,
                window="hann",
                nperseg=n_fft,
                noverlap=noverlap,
                boundary="zeros",
                padded=True,
            )[2]
            for s in sigs
        ]
        weighted_mag = sum(w * np.abs(z) for w, z in zip(norm_w, specs, strict=True))
        weighted_complex = sum(w * z for w, z in zip(norm_w, specs, strict=True))
        phase = np.angle(weighted_complex)
        combined_spec = weighted_mag * np.exp(1j * phase)
        _, recon = istft(
            combined_spec,
            fs=sample_rate,
            window="hann",
            nperseg=n_fft,
            noverlap=noverlap,
            boundary=True,
        )
        out[:, ch] = _match_length(recon, n_samples).astype(np.float32)

    assert np.isfinite(out).all(), "Non-finite values produced by combine_avg_fft."
    return out


def combine_min_fft(
    signals: Sequence[np.ndarray],
    n_fft: int = 4096,
    hop_length: int = 1024,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Combine multiple neural estimates via per-TF-bin minimum magnitude (primary model phase).

    Suppresses bleed that leaks through only one neural model architecture while preserving
    coherent primary-model phase without custom spectral subtraction or Wiener filtering.
    """
    n_samples, sigs = _validate_signals(signals)
    if len(sigs) == 1:
        return sigs[0].copy()

    noverlap = n_fft - hop_length
    out = np.empty((n_samples, TARGET_CHANNELS), dtype=np.float32)
    for ch in range(TARGET_CHANNELS):
        specs = [
            stft(
                s[:, ch],
                fs=sample_rate,
                window="hann",
                nperseg=n_fft,
                noverlap=noverlap,
                boundary="zeros",
                padded=True,
            )[2]
            for s in sigs
        ]
        mags = np.stack([np.abs(z) for z in specs], axis=0)
        min_mag = np.min(mags, axis=0)
        primary_phase = np.angle(specs[0])
        combined_spec = min_mag * np.exp(1j * primary_phase)
        _, recon = istft(
            combined_spec,
            fs=sample_rate,
            window="hann",
            nperseg=n_fft,
            noverlap=noverlap,
            boundary=True,
        )
        out[:, ch] = _match_length(recon, n_samples).astype(np.float32)

    assert np.isfinite(out).all(), "Non-finite values produced by combine_min_fft."
    return out


def combine_stems(
    signals: Sequence[np.ndarray],
    strategy: str,
    weights: Sequence[float] | None = None,
    n_fft: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    """Dispatch neural multi-model combining according to validated config strategy."""
    if strategy == "direct":
        _, sigs = _validate_signals(signals)
        return sigs[0].copy()
    if strategy == "avg_fft":
        return combine_avg_fft(signals, weights=weights, n_fft=n_fft, hop_length=hop_length)
    if strategy == "min_fft":
        return combine_min_fft(signals, n_fft=n_fft, hop_length=hop_length)
    raise ValueError(f"Unsupported combine strategy '{strategy}'.")
