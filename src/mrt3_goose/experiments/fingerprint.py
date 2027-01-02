"""Frozen `extractor_v1` musical fingerprint, legacy timing reproduction, and causal Y scoring.

Implements MRT3_EXPERIMENTATION_PREPLAN.md §6 + Review Findings #1 and #3:
  1. Independently reproduces `data/eval/suggest_release/timing.json` to published precision
     without ever modifying the golden file, and adds an independently versioned
     `release_bars_2_4` window on beats `[44, 56)`.
  2. Extracts gain-invariant straight-16 & triplet-12 soft slot patterns, beat-anchored
     offbeat swing distributions, tempo/pulse confidence (0.5x/1.0x/2.0x), density/space,
     BS.1770-4 LUFS dynamics/texture, beat-synchronous harmonic chroma & low-pitch confidence,
     and health flags via `musiccoca_gates`.
  3. Enforces unified dBFS/LUFS/flux near-silence abstention and strict causal baseline
     protection (including the predeclared Run 2 bar-8 -> bar-4 fallback rule and strict
     all-bars-required availability for primary metric `Y`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, stft

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, rms_dbfs
from mrt3_goose.experiments.lufs import integrated_lufs_48k, true_peak_dbfs_48k
from mrt3_goose.experiments.schema import EXTRACTOR_VERSION, FINGERPRINT_SCHEMA, sha256_pcm_48k
from mrt3_goose.export.musiccoca_gates import compute_audio_health_stats, is_drone_vs_reference

FLUX_SR_HZ = 200  # 5 ms hop at 48 kHz (240 samples)
FLUX_NPERSEG = 960  # 20 ms Hann window at 48 kHz
FLUX_NOVERLAP = 720  # 5 ms hop (960 - 720 = 240 samples)
# Actual locally sliced bar support is strictly [bar_start, bar_end) (0 ms leakage outside slice);
# BAR_LOCAL_CAUSAL_GUARD_SEC adds a 15 ms boundary/STFT-half-window guard (10 ms + 5 ms).
CAUSAL_STFT_HALF_WIN_SEC = 0.015
BAR_LOCAL_CAUSAL_GUARD_SEC = CAUSAL_STFT_HALF_WIN_SEC
# Un-sliced clip-level flux (e.g. legacy 3x3 sensitivity smoothing width=0.035 s) extends 155 ms.
UNSLICED_FLUX_SUPPORT_MARGIN_SEC = 0.155
CAUSAL_SMOOTH_MAX_RADIUS_SEC = UNSLICED_FLUX_SUPPORT_MARGIN_SEC
# Default 2-frame (80 ms at 25 Hz) SpectroStream encoder priming/receptive-field guard for Run 2
# (coherence_pilot s1337 first diverges at step 399 = 15.96 s for a 16.00 s audio intervention).
ENCODER_PRIMING_GUARD_SEC = 0.080
SILENCE_RMS_DBFS_THRESH = -60.0
SILENCE_LUFS_THRESH = -60.0
SILENCE_FLUX_FLOOR = 1e-6
MIN_ATTACKS_PER_BAR = 2
ATTACK_PEAK_MIN_HEIGHT_NORM = 1.60
ATTACK_PEAK_MIN_PROMINENCE = 0.45
ATTACK_PEAK_REL_MAX_FLOOR = 0.22
ATTACK_PEAK_MIN_MAG_RATIO = 0.04

BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("full", 40.0, 14_000.0),
    ("low", 40.0, 300.0),
    ("mid", 300.0, 3_000.0),
    ("high", 3_000.0, 14_000.0),
)

_NOTE_TO_PC: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "9": (0, 2, 4, 7, 10),
    "13": (0, 2, 4, 7, 9, 10),
    "maj7": (0, 4, 7, 11),
    "maj9": (0, 2, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10),
    "m9": (0, 2, 3, 7, 10),
    "sus4": (0, 5, 7),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
}


def _validate_audio(audio_48k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    assert sample_rate == TARGET_SAMPLE_RATE, f"Expected 48000 Hz, got {sample_rate}"
    arr = np.asarray(audio_48k, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2), got {arr.shape}"
    )
    assert arr.shape[0] > 0, "Audio cannot be empty"
    return arr


def compute_multiband_flux_200hz(audio_48k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 20 ms Hann / 5 ms hop positive magnitude flux pooled across stereo channels.

    Returns `(times_sec[T], flux_4xT)` with row order `(full, low, mid, high)`.
    """
    arr = _validate_audio(audio_48k)
    f, t, z = stft(arr.T, TARGET_SAMPLE_RATE, nperseg=FLUX_NPERSEG, noverlap=FLUX_NOVERLAP)
    delta = np.maximum(0.0, np.diff(np.abs(z), axis=-1, prepend=0.0)).mean(axis=0)
    bands = np.array(
        [delta[(lo <= f) & (f < hi)].sum(axis=0) for _, lo, hi in BANDS_HZ],
        dtype=np.float64,
    )
    return np.asarray(t, dtype=np.float64), bands


# ------------------------------------------------------------------ Legacy reproduction


def _legacy_window_score(
    t: np.ndarray,
    y: np.ndarray,
    phase: float,
    beat_start: int,
    beat_count: int,
    width: float = 0.025,
) -> dict[str, list[float]]:
    times = phase + np.arange(beat_start, beat_start + beat_count, dtype=np.float64) * 0.5
    grid = np.array([0.0, 0.25, 1.0 / 3.0], dtype=np.float64)
    idx = np.round((times[:, None] + grid[None, :]) * float(FLUX_SR_HZ)).astype(int)
    z = gaussian_filter1d(y, width * float(FLUX_SR_HZ), axis=-1)
    v = z[:, idx].mean(axis=1)
    region = y[:, (t >= times[0] - 0.05) & (t < times[-1] + 0.45)]
    floor = region.mean(axis=1)
    assert np.all(floor > 1e-8), "Legacy scoring window fell below floor"
    return {
        "late_minus_straight": ((v[:, 2] - v[:, 1]) / floor).round(3).tolist(),
        "beat_over_mean": (v[:, 0] / floor).round(3).tolist(),
    }


def compute_legacy_release_timing(
    pcm_by_seed_arm: Mapping[int, Mapping[str, np.ndarray]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Independently reproduce `suggest_release/timing.json` + versioned `release_bars_2_4`.

    Returns `(reproduced_legacy_dict, release_bars_2_4_dict)`.
    """
    legacy_out: dict[str, Any] = {}
    bars_2_4_out: dict[str, Any] = {}

    for seed in sorted(pcm_by_seed_arm.keys()):
        arm_pcms = pcm_by_seed_arm[seed]
        assert "off" in arm_pcms, f"Missing 'off' reference arm for seed {seed}"
        arms_legacy: dict[str, Any] = {}
        arms_b24: dict[str, Any] = {}
        phase: float | None = None

        for arm in ("off", "straight", "swing"):
            if arm not in arm_pcms:
                continue
            x = _validate_audio(arm_pcms[arm])
            assert np.isfinite(x).all(), f"Non-finite samples in {seed}_{arm}"
            t, y = compute_multiband_flux_200hz(x)
            if arm == "off":
                period = y[0, 400:3000].reshape(-1, 100).mean(axis=0)
                smooth = gaussian_filter1d(period, 5, mode="wrap")
                phase = float((int(np.argmax(smooth[15:86])) + 15) / float(FLUX_SR_HZ))
            assert phase is not None
            entry: dict[str, Any] = {
                "phase": phase,
                "peak": round(float(np.abs(x).max()), 4),
            }
            for label, b_start, b_count in (
                ("prefix", 4, 26),
                ("cue", 32, 8),
                ("early", 40, 16),
                ("late", 56, 16),
            ):
                entry[label] = _legacy_window_score(t, y, phase, b_start, b_count)

            for width in (0.015, 0.025, 0.035):
                for shift in (-0.015, 0, 0.015):
                    entry[f"{width}_{shift}"] = [
                        _legacy_window_score(t, y, phase + shift, b_s, b_n, width)[
                            "late_minus_straight"
                        ][0]
                        for b_s, b_n in ((32, 8), (40, 16), (56, 16))
                    ]
            arms_legacy[arm] = entry

            # Independently versioned release bars 2-4 window: beats [44, 56)
            b24_entry: dict[str, Any] = {
                "phase": phase,
                "beat_start": 44,
                "beat_count": 12,
                "release_bars_2_4": _legacy_window_score(t, y, phase, 44, 12),
                "sensitivity": {},
            }
            for width in (0.015, 0.025, 0.035):
                for shift in (-0.015, 0, 0.015):
                    b24_entry["sensitivity"][f"{width}_{shift}"] = _legacy_window_score(
                        t, y, phase + shift, 44, 12, width
                    )["late_minus_straight"][0]
            arms_b24[arm] = b24_entry

        legacy_out[str(seed)] = arms_legacy
        b24_summary: dict[str, Any] = {"arms": arms_b24}
        if "swing" in arms_b24 and "straight" in arms_b24:
            sw = arms_b24["swing"]["release_bars_2_4"]["late_minus_straight"][0]
            st = arms_b24["straight"]["release_bars_2_4"]["late_minus_straight"][0]
            sens_diffs = [
                round(
                    arms_b24["swing"]["sensitivity"][k] - arms_b24["straight"]["sensitivity"][k],
                    3,
                )
                for k in arms_b24["swing"]["sensitivity"]
            ]
            b24_summary["swing_minus_straight_full"] = round(sw - st, 3)
            b24_summary["sensitivity_range"] = [min(sens_diffs), max(sens_diffs)]
            b24_summary["sign_consistent"] = bool(
                all(d > 0 for d in sens_diffs) or all(d < 0 for d in sens_diffs)
            )
        bars_2_4_out[str(seed)] = b24_summary

    return legacy_out, bars_2_4_out


def verify_legacy_timing_match(
    reproduced: Mapping[str, Any],
    golden: Mapping[str, Any],
) -> list[str]:
    """Return a list of human-readable mismatches against `suggest_release/timing.json`."""
    mismatches: list[str] = []

    def _walk(path: str, a: Any, b: Any) -> None:
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            if set(a.keys()) != set(b.keys()):
                mismatches.append(
                    f"{path}: key mismatch got={sorted(a.keys())} expected={sorted(b.keys())}"
                )
                return
            for k in sorted(a.keys()):
                _walk(f"{path}.{k}" if path else str(k), a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                mismatches.append(f"{path}: len mismatch {len(a)} != {len(b)}")
                return
            for i, (va, vb) in enumerate(zip(a, b, strict=True)):
                _walk(f"{path}[{i}]", va, vb)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(float(a) - float(b)) > 1e-6:
                mismatches.append(f"{path}: got {a} != expected {b}")
        elif a != b:
            mismatches.append(f"{path}: got {a!r} != expected {b!r}")

    _walk("", reproduced, golden)
    return mismatches


# ------------------------------------------------------------------ Causal clock & helpers


def derive_earliest_effective_divergence_sec(
    nominal_intervention_sec: float,
    *,
    observed_first_token_diff_step: int | None = None,
    observed_first_pcm_diff_sample: int | None = None,
    encoder_priming_guard_sec: float = ENCODER_PRIMING_GUARD_SEC,
    step_sec: float = 0.04,
) -> dict[str, Any]:
    """Derive the safe causal cutoff from nominal intervention, encoder priming, & observed diffs.

    SpectroStream's strided convolutional receptive field can reflect an audio change at 16.000 s
    as early as step 399 (15.960 s, observed on `coherence_pilot` s1337). Therefore the safe
    cutoff takes the minimum of `(nominal - encoder_priming_guard_sec)` and any observed earliest
    token/PCM divergence across arms.
    """
    candidates: dict[str, float] = {
        "nominal_minus_priming_guard_sec": float(nominal_intervention_sec)
        - float(encoder_priming_guard_sec),
    }
    if observed_first_token_diff_step is not None:
        candidates["observed_first_token_diff_sec"] = (
            float(observed_first_token_diff_step) * float(step_sec)
        )
    if observed_first_pcm_diff_sample is not None:
        candidates["observed_first_pcm_diff_sec"] = float(observed_first_pcm_diff_sample) / float(
            TARGET_SAMPLE_RATE
        )
    governing_source, cutoff_sec = min(candidates.items(), key=lambda kv: kv[1])
    cutoff_sec = max(0.0, cutoff_sec)
    return {
        "nominal_intervention_sec": round(float(nominal_intervention_sec), 4),
        "encoder_priming_guard_sec": round(float(encoder_priming_guard_sec), 4),
        "observed_first_token_diff_step": observed_first_token_diff_step,
        "observed_first_pcm_diff_sample": observed_first_pcm_diff_sample,
        "candidates_sec": {k: round(v, 4) for k, v in candidates.items()},
        "governing_source": governing_source,
        "effective_divergence_sec": round(cutoff_sec, 4),
    }


def fit_causal_prefix_phase(
    audio_48k: np.ndarray,
    *,
    bpm: float = 120.0,
    prefix_start_sec: float = 2.0,
    earliest_divergence_sec: float = 16.0,
    max_search_offset_sec: float | None = None,
    clock_mode: str = "common_prefix",
    reference_arm: str | None = None,
    common_prefix_verified: bool | None = None,
    clock_note: str | None = None,
) -> dict[str, Any]:
    """Fit constant output beat-phase offset strictly inside `[prefix_start, divergence - margin)`.

    Slices raw PCM strictly before `earliest_divergence_sec - CAUSAL_STFT_HALF_WIN_SEC` prior to
    computing STFT and wrapped beat folding so replacing any sample at `>= earliest_divergence_sec`
    leaves the fitted phase bit-identical.
    """
    arr = _validate_audio(audio_48k)
    assert bpm > 0.0
    beat_sec = 60.0 / float(bpm)
    beat_bins = int(round(beat_sec * FLUX_SR_HZ))
    assert beat_bins >= 10, f"BPM {bpm} too fast for 200 Hz phase fit"

    safe_end_sec = min(
        float(arr.shape[0]) / float(TARGET_SAMPLE_RATE),
        float(earliest_divergence_sec) - CAUSAL_STFT_HALF_WIN_SEC,
    )
    end_sample = int(math.floor(safe_end_sec * TARGET_SAMPLE_RATE))
    start_sample = max(0, int(math.ceil(prefix_start_sec * TARGET_SAMPLE_RATE)))
    prov = {
        "clock_mode": clock_mode,
        "reference_arm": reference_arm,
        "common_prefix_verified": (
            bool(common_prefix_verified)
            if common_prefix_verified is not None
            else (clock_mode == "common_prefix")
        ),
        "fit_window_sec": [round(float(prefix_start_sec), 4), round(max(0.0, safe_end_sec), 4)],
        "earliest_divergence_sec_used": round(float(earliest_divergence_sec), 4),
        "phase_fit_stft_guard_sec": CAUSAL_STFT_HALF_WIN_SEC,
        "clock_note": clock_note,
    }
    if end_sample - start_sample < int(round(4.0 * beat_sec * TARGET_SAMPLE_RATE)):
        return {
            "phase_sec": 0.0,
            "confidence": 0.0,
            "ambiguous": True,
            "reason": "prefix_too_short",
            "safe_end_sec": round(safe_end_sec, 4),
            **prov,
        }

    prefix_pcm = arr[:end_sample]
    if rms_dbfs(prefix_pcm[start_sample:end_sample]) < SILENCE_RMS_DBFS_THRESH:
        return {
            "phase_sec": 0.0,
            "confidence": 0.0,
            "ambiguous": True,
            "reason": "silent_prefix",
            "safe_end_sec": round(safe_end_sec, 4),
            **prov,
        }

    t, bands = compute_multiband_flux_200hz(prefix_pcm)
    # Keep frames strictly inside [prefix_start_sec, safe_end_sec - 0.015]
    valid = (t >= prefix_start_sec) & (t <= safe_end_sec - CAUSAL_STFT_HALF_WIN_SEC)
    f_full = bands[0, valid]
    n_beats = int(f_full.size // beat_bins)
    if n_beats < 4:
        return {
            "phase_sec": 0.0,
            "confidence": 0.0,
            "ambiguous": True,
            "reason": "too_few_prefix_beats",
            "safe_end_sec": round(safe_end_sec, 4),
            **prov,
        }

    folded = f_full[: n_beats * beat_bins].reshape(n_beats, beat_bins).mean(axis=0)
    # Compensate start frame offset relative to integer beat boundaries
    t0 = float(t[np.flatnonzero(valid)[0]])
    shift_bins = int(round((t0 % beat_sec) * FLUX_SR_HZ)) % beat_bins
    folded = np.roll(folded, shift_bins)
    smooth = gaussian_filter1d(folded, sigma=max(2.0, 0.025 * FLUX_SR_HZ), mode="wrap")

    if max_search_offset_sec is not None:
        lo_bin = 0
        hi_bin = min(beat_bins, int(round(max_search_offset_sec * FLUX_SR_HZ)) + 1)
        best_bin = int(np.argmax(smooth[lo_bin:hi_bin])) + lo_bin
    else:
        best_bin = int(np.argmax(smooth))

    mean_s = float(np.mean(smooth)) + 1e-12
    peak_s = float(smooth[best_bin])
    # Second distinct peak at least 1/4 beat away to catch half-beat ambiguity
    dist_idx = np.minimum(
        np.abs(np.arange(beat_bins) - best_bin),
        beat_bins - np.abs(np.arange(beat_bins) - best_bin),
    )
    away = smooth[dist_idx >= max(4, beat_bins // 4)]
    second_peak = float(np.max(away)) if away.size else 0.0
    contrast_ratio = (peak_s - second_peak) / (peak_s + 1e-12)
    peak_over_mean = peak_s / mean_s
    confidence = float(np.clip(0.5 * (peak_over_mean - 1.0) + 0.5 * contrast_ratio, 0.0, 1.0))
    ambiguous = bool(peak_over_mean < 1.25 or contrast_ratio < 0.06)

    phase_sec = round(float(best_bin) / float(FLUX_SR_HZ), 4)
    return {
        "phase_sec": phase_sec,
        "confidence": round(confidence, 4),
        "peak_over_mean": round(peak_over_mean, 4),
        "contrast_ratio": round(contrast_ratio, 4),
        "ambiguous": ambiguous,
        "reason": "ambiguous_phase" if ambiguous else "ok",
        "prefix_start_sec": round(float(prefix_start_sec), 4),
        "safe_end_sec": round(float(safe_end_sec), 4),
        "n_prefix_beats": n_beats,
        **prov,
    }


def _chord_template(symbol: str) -> np.ndarray | None:
    m = re.match(r"^([A-G][#b]?)(.*)$", symbol.strip())
    if not m:
        return None
    root_str, qual = m.group(1), m.group(2).strip()
    if root_str not in _NOTE_TO_PC:
        return None
    root_pc = _NOTE_TO_PC[root_str]
    intervals = _CHORD_INTERVALS.get(qual)
    if intervals is None:
        # Fallback to minor vs major triad if unknown extension
        intervals = (0, 3, 7) if qual.startswith("m") and not qual.startswith("maj") else (0, 4, 7)
    vec = np.zeros(12, dtype=np.float64)
    for iv in intervals:
        vec[(root_pc + iv) % 12] = 1.0
    return vec / np.linalg.norm(vec)


def _soft_slot_histogram(
    flux_bar: np.ndarray,
    t_rel_sec: np.ndarray,
    bar_sec: float,
    n_slots: int,
    *,
    sigma_slots: float = 0.28,
) -> tuple[np.ndarray, float]:
    """Pool 200 Hz attack flux onto `n_slots` circular bar slots via Gaussian kernel weights."""
    pos_slots = (t_rel_sec / max(bar_sec, 1e-9)) * float(n_slots)
    centers = np.arange(n_slots, dtype=np.float64)[None, :]
    # Circular wrapped distance in slot units
    diff = np.abs(pos_slots[:, None] - centers)
    cdist = np.minimum(diff, float(n_slots) - diff)
    weights = np.exp(-0.5 * (cdist / sigma_slots) ** 2)
    weights = weights / np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)
    hist = flux_bar @ weights  # (n_slots,)

    nearest = np.min(cdist, axis=1)
    tot_f = float(np.sum(flux_bar)) + 1e-12
    grid_dist = float(np.sum(flux_bar * nearest) / tot_f)
    return hist.astype(np.float64), round(grid_dist, 4)


def _l2_normalize_or_none(vec: np.ndarray, min_norm: float = 1e-9) -> list[float] | None:
    norm = float(np.linalg.norm(vec))
    if norm <= min_norm or not np.isfinite(norm):
        return None
    return [round(float(x / norm), 6) for x in vec]


def _bar_chroma_12(mono_48k: np.ndarray) -> np.ndarray:
    """Compute percussive-resistant 12-bin chroma via temporal-median STFT power (80-2500 Hz)."""
    if mono_48k.size < 1024:
        return np.zeros(12, dtype=np.float64)
    n_fft = min(4096, mono_48k.size)
    freqs, _, z = stft(
        mono_48k.astype(np.float64),
        fs=TARGET_SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft // 2,
        boundary=None,
        padded=False,
    )
    # Temporal median suppresses brief broadband drum transients while preserving sustained harmony
    pwr = np.median(np.abs(z) ** 2, axis=1)
    mask = (freqs >= 80.0) & (freqs <= 2500.0)
    f_c = freqs[mask]
    p_c = pwr[mask]
    midi = np.round(69.0 + 12.0 * np.log2(f_c / 440.0)).astype(np.int32)
    pcs = midi % 12
    chroma = np.zeros(12, dtype=np.float64)
    for pc in range(12):
        idx = pcs == pc
        if np.any(idx):
            chroma[pc] = float(np.sum(p_c[idx]))
    # Remove flat broadband noise floor before L2 normalization
    chroma = np.maximum(0.0, chroma - float(np.percentile(chroma, 25)))
    norm = float(np.linalg.norm(chroma))
    return chroma / norm if norm > 1e-12 else np.zeros(12, dtype=np.float64)


def _bar_low_pitch_conf(mono_48k: np.ndarray) -> tuple[int | None, float]:
    """Low-register (40-260 Hz) autocorrelation pitch class & confidence."""
    if mono_48k.size < 2400:
        return None, 0.0
    dec = 12  # 48 kHz -> 4 kHz
    n = mono_48k.size // dec
    y = mono_48k[: n * dec].reshape(n, dec).mean(axis=1).astype(np.float64)
    y = y - float(np.mean(y))
    energy = float(np.sum(y * y))
    if energy <= 1e-9:
        return None, 0.0
    sr_d = TARGET_SAMPLE_RATE // dec
    lo_lag = int(sr_d / 260.0)
    hi_lag = min(n - 2, int(sr_d / 38.0))
    if hi_lag <= lo_lag + 2:
        return None, 0.0
    ac = np.correlate(y, y, mode="full")[n - 1 :]
    region = ac[lo_lag : hi_lag + 1] / (energy + 1e-12)
    pk = int(np.argmax(region))
    conf = float(np.clip(region[pk], 0.0, 1.0))
    if conf < 0.35:
        return None, round(conf, 4)
    f0 = float(sr_d) / float(lo_lag + pk)
    midi = 69.0 + 12.0 * np.log2(max(f0, 20.0) / 440.0)
    return int(round(midi)) % 12, round(conf, 4)


def _bar_spectral_texture(mono_48k: np.ndarray) -> dict[str, float]:
    if mono_48k.size < 1024:
        return {
            "centroid_hz": 0.0,
            "low_ratio": 0.0,
            "mid_ratio": 0.0,
            "high_ratio": 0.0,
            "high_band_flatness": 0.0,
        }
    n_fft = min(4096, mono_48k.size)
    freqs, _, z = stft(
        mono_48k.astype(np.float64),
        fs=TARGET_SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft // 2,
        boundary=None,
        padded=False,
    )
    mag = np.mean(np.abs(z), axis=1)
    pwr = np.mean(np.abs(z) ** 2, axis=1) + 1e-18
    tot_p = float(np.sum(pwr))
    tot_m = float(np.sum(mag)) + 1e-12
    centroid = float(np.sum(freqs * mag) / tot_m)
    low_r = float(np.sum(pwr[(freqs >= 40.0) & (freqs < 300.0)]) / tot_p)
    mid_r = float(np.sum(pwr[(freqs >= 300.0) & (freqs < 3000.0)]) / tot_p)
    hi_r = float(np.sum(pwr[(freqs >= 3000.0) & (freqs <= 14000.0)]) / tot_p)
    hi_slice = pwr[(freqs >= 4000.0) & (freqs <= 16000.0)]
    if hi_slice.size > 0:
        flatness = float(np.exp(np.mean(np.log(hi_slice))) / (float(np.mean(hi_slice)) + 1e-18))
    else:
        flatness = 0.0
    return {
        "centroid_hz": round(centroid, 1),
        "low_ratio": round(low_r, 4),
        "mid_ratio": round(mid_r, 4),
        "high_ratio": round(hi_r, 4),
        "high_band_flatness": round(flatness, 4),
    }


def _pulse_periodicity(
    flux_full: np.ndarray,
    beat_sec: float,
) -> dict[str, Any]:
    """Evaluate autocorrelation confidence at 0.5x, 1.0x (nominal), and 2.0x tempo rates."""
    lag_nom = int(round(beat_sec * FLUX_SR_HZ))
    lag_dbl = max(2, int(round(0.5 * beat_sec * FLUX_SR_HZ)))
    lag_half = int(round(2.0 * beat_sec * FLUX_SR_HZ))
    x = flux_full - float(np.mean(flux_full))
    denom = float(np.dot(x, x))
    if denom <= 1e-12 or flux_full.size <= lag_nom + 4:
        return {
            "conf_double": 0.0,
            "conf_nominal": 0.0,
            "conf_half": 0.0,
            "preferred_tempo_ratio": None,
            "ambiguous_pulse": True,
        }

    def _ac_at(lag: int) -> float:
        if lag <= 0 or lag >= x.size - 2:
            return 0.0
        # Allow +/- 2 frames (10 ms) micro-jitter window around exact lag
        lo = max(1, lag - 2)
        hi = min(x.size - 2, lag + 2)
        best = -1.0
        for lg in range(lo, hi + 1):
            a = x[:-lg]
            b = x[lg:]
            d = float(np.linalg.norm(a) * np.linalg.norm(b))
            val = float(np.dot(a, b) / d) if d > 1e-12 else 0.0
            if val > best:
                best = val
        return round(float(np.clip(best, 0.0, 1.0)), 4)

    c_dbl = _ac_at(lag_dbl)
    c_nom = _ac_at(lag_nom)
    c_half = _ac_at(lag_half)

    # Prefer nominal 1.0x whenever strong; avoid spurious 0.5x flips unless nominal collapses
    if max(c_dbl, c_nom, c_half) < 0.25:
        pref: float | None = None
        amb = True
    elif c_nom >= 0.35 or c_nom >= 0.70 * c_half:
        pref = 1.0
        amb = False
    elif c_half > c_nom + 0.20 and c_half >= 0.45:
        pref = 0.5
        amb = False
    elif c_dbl > c_nom + 0.20 and c_dbl >= 0.45:
        pref = 2.0
        amb = False
    else:
        pref = 1.0
        amb = True

    return {
        "conf_double": c_dbl,
        "conf_nominal": c_nom,
        "conf_half": c_half,
        "preferred_tempo_ratio": pref,
        "ambiguous_pulse": amb,
    }


def _extract_bar_v1(
    bar_idx_1based: int,
    bar_audio: np.ndarray,
    *,
    bar_start_sec: float,
    bar_sec: float,
    beats_per_bar: int,
    chord_symbol: str | None,
) -> dict[str, Any]:
    """Extract all locally causal v1 features strictly inside one bar's audio slice."""
    beat_sec = bar_sec / float(beats_per_bar)
    bar_rms = rms_dbfs(bar_audio)
    bar_peak = float(np.max(np.abs(bar_audio)))
    bar_peak_db = round(float(20.0 * np.log10(max(bar_peak, 1e-12))), 3)
    bar_crest_db = round(float(bar_peak_db - bar_rms), 3)
    bar_lufs = integrated_lufs_48k(bar_audio)
    bar_tp = true_peak_dbfs_48k(bar_audio)

    f_stft, t_rel, z_stft = stft(
        bar_audio.T, TARGET_SAMPLE_RATE, nperseg=FLUX_NPERSEG, noverlap=FLUX_NOVERLAP
    )
    mag_stft = np.abs(z_stft)
    delta_stft = np.maximum(0.0, np.diff(mag_stft, axis=-1, prepend=mag_stft[..., :1])).mean(axis=0)
    bands = np.array(
        [delta_stft[(lo <= f_stft) & (f_stft < hi)].sum(axis=0) for _, lo, hi in BANDS_HZ],
        dtype=np.float64,
    )
    full_band_mask = (BANDS_HZ[0][1] <= f_stft) & (f_stft < BANDS_HZ[0][2])
    mean_mag_full = float(np.mean(mag_stft.mean(axis=0)[full_band_mask].sum(axis=0))) + 1e-12

    valid_t = t_rel < bar_sec
    t_rel = np.asarray(t_rel[valid_t], dtype=np.float64)
    bands = bands[:, valid_t]
    f_full, f_low, f_mid, f_high = bands[0], bands[1], bands[2], bands[3]
    # Zero frame-0 boundary transient from zero-padded STFT window edge on sustained audio
    if f_full.size > 1:
        f_full[0] = 0.0
        f_low[0] = 0.0
        f_mid[0] = 0.0
        f_high[0] = 0.0
    mean_flux = float(np.mean(f_full)) if f_full.size else 0.0
    max_flux = float(np.max(f_full)) if f_full.size else 0.0

    is_silent = bool(
        bar_rms < SILENCE_RMS_DBFS_THRESH
        or bar_lufs is None
        or bar_lufs < SILENCE_LUFS_THRESH
        or mean_flux < SILENCE_FLUX_FLOOR
    )

    mono = np.mean(bar_audio.astype(np.float64), axis=1)
    texture = _bar_spectral_texture(mono)
    chroma = _bar_chroma_12(mono)
    low_pc, low_pc_conf = _bar_low_pitch_conf(mono)
    chord_match: float | None = None
    out_of_chord_ratio: float | None = None
    if chord_symbol is not None and not is_silent:
        tmpl = _chord_template(chord_symbol)
        if tmpl is not None and float(np.linalg.norm(chroma)) > 1e-9:
            chord_match = round(float(np.dot(chroma, tmpl)), 4)
            in_tones = tmpl > 0.0
            in_e = float(np.sum(chroma[in_tones] ** 2))
            tot_e = float(np.sum(chroma**2)) + 1e-12
            out_of_chord_ratio = round(float(1.0 - in_e / tot_e), 4)

    # Scale-invariant attack peak detection on 10 ms smoothed flux (suppresses chord beating)
    if not is_silent and mean_flux > 0.0 and max_flux > 0.0:
        smooth_10ms = gaussian_filter1d(f_full, sigma=2.0, mode="nearest")
        mean_sm = float(np.mean(smooth_10ms)) + 1e-12
        norm_flux = smooth_10ms / mean_sm
        max_sm_norm = float(np.max(norm_flux))
        min_height_norm = max(
            ATTACK_PEAK_MIN_HEIGHT_NORM,
            ATTACK_PEAK_REL_MAX_FLOOR * max_sm_norm,
        )
        cand_peaks, _ = find_peaks(
            norm_flux,
            height=min_height_norm,
            prominence=ATTACK_PEAK_MIN_PROMINENCE,
            distance=8,
        )
        peaks_idx = np.array(
            [
                p
                for p in cand_peaks
                if (smooth_10ms[p] / mean_mag_full) >= ATTACK_PEAK_MIN_MAG_RATIO
            ],
            dtype=np.int64,
        )
    else:
        norm_flux = np.zeros_like(f_full)
        peaks_idx = np.empty((0,), dtype=np.int64)

    attack_count = int(peaks_idx.size)
    attack_times_rel = [round(float(t_rel[i]), 4) for i in peaks_idx]

    abstain_reason: str | None = None
    if is_silent:
        abstain_reason = "silent"
    elif attack_count < MIN_ATTACKS_PER_BAR:
        abstain_reason = "too_few_attacks"

    # Soft slot patterns (straight-16 and triplet-12) for full & mid bands
    raw_16, gdist_16 = _soft_slot_histogram(f_full, t_rel, bar_sec, 16)
    raw_12, gdist_12 = _soft_slot_histogram(f_full, t_rel, bar_sec, 12)
    raw_16_low, _ = _soft_slot_histogram(f_low, t_rel, bar_sec, 16)
    raw_16_mid, _ = _soft_slot_histogram(f_mid, t_rel, bar_sec, 16)
    raw_16_high, _ = _soft_slot_histogram(f_high, t_rel, bar_sec, 16)

    if abstain_reason is None:
        pat_16_norm = _l2_normalize_or_none(raw_16)
        pat_12_norm = _l2_normalize_or_none(raw_12)
        pat_16_low_norm = _l2_normalize_or_none(raw_16_low)
        pat_16_mid_norm = _l2_normalize_or_none(raw_16_mid)
        pat_16_high_norm = _l2_normalize_or_none(raw_16_high)
    else:
        pat_16_norm = pat_12_norm = None
        pat_16_low_norm = pat_16_mid_norm = pat_16_high_norm = None

    # Beat-anchored offbeat swing distribution & whole-band beat offset in ms
    beat_offsets_ms: list[float] = []
    offbeat_fracs: list[float] = []
    offbeat_weights: list[float] = []
    legacy_late_minus_straight: float | None = None

    if abstain_reason is None:
        # Beat-anchored search separates whole-band shift from true late offbeats (Challenge 5)
        for b in range(beats_per_bar):
            b_nom = b * beat_sec
            # Find strongest attack near nominal beat ([-0.20, +0.25] beat)
            b_mask = (t_rel >= b_nom - 0.20 * beat_sec) & (t_rel <= b_nom + 0.25 * beat_sec)
            b_indices = np.flatnonzero(b_mask)
            if b_indices.size == 0:
                continue
            b_pk_rel = int(b_indices[int(np.argmax(norm_flux[b_indices]))])
            if norm_flux[b_pk_rel] >= 1.6:
                b_anchor = float(t_rel[b_pk_rel])
                beat_offsets_ms.append((b_anchor - b_nom) * 1000.0)
            else:
                b_anchor = b_nom

            # Search offbeat interior [0.35, 0.80] beat AFTER the beat's own anchor
            ob_lo = b_anchor + 0.35 * beat_sec
            ob_hi = min(bar_sec, b_anchor + 0.80 * beat_sec)
            ob_mask = (t_rel >= ob_lo) & (t_rel <= ob_hi)
            ob_indices = np.flatnonzero(ob_mask)
            if ob_indices.size == 0:
                continue
            ob_pk = int(ob_indices[int(np.argmax(norm_flux[ob_indices]))])
            if norm_flux[ob_pk] >= 1.8:
                frac = (float(t_rel[ob_pk]) - b_anchor) / beat_sec
                offbeat_fracs.append(frac)
                offbeat_weights.append(float(f_full[ob_pk]))

        # Bar-local legacy-style late(2/3) minus straight(1/2) offbeat contrast
        z_bar = gaussian_filter1d(f_full, sigma=0.025 * FLUX_SR_HZ, mode="nearest")
        late_vals = []
        str_vals = []
        for b in range(beats_per_bar):
            idx_s = min(z_bar.size - 1, int(round((b + 0.5) * beat_sec * FLUX_SR_HZ)))
            idx_l = min(z_bar.size - 1, int(round((b + 2.0 / 3.0) * beat_sec * FLUX_SR_HZ)))
            str_vals.append(float(z_bar[idx_s]))
            late_vals.append(float(z_bar[idx_l]))
        legacy_late_minus_straight = round(
            float((np.mean(late_vals) - np.mean(str_vals)) / (mean_flux + 1e-12)), 4
        )

    if offbeat_fracs:
        ob_arr = np.asarray(offbeat_fracs, dtype=np.float64)
        w_arr = np.asarray(offbeat_weights, dtype=np.float64)
        swing_summary: dict[str, Any] = {
            "median_frac": round(float(np.median(ob_arr)), 4),
            "mean_frac": round(float(np.average(ob_arr, weights=w_arr)), 4),
            "iqr_frac": round(float(np.percentile(ob_arr, 75) - np.percentile(ob_arr, 25)), 4),
            "sample_count": len(offbeat_fracs),
            "missing_beats": beats_per_bar - len(offbeat_fracs),
            "late_minus_straight": legacy_late_minus_straight,
            "abstain_reason": None,
        }
    else:
        swing_summary = {
            "median_frac": None,
            "mean_frac": None,
            "iqr_frac": None,
            "sample_count": 0,
            "missing_beats": beats_per_bar,
            "late_minus_straight": legacy_late_minus_straight,
            "abstain_reason": abstain_reason or "no_offbeats",
        }

    # Density & space
    if attack_count >= 2:
        gaps_sec = np.diff(np.asarray(attack_times_rel, dtype=np.float64))
        max_gap_sec = round(float(np.max(gaps_sec)), 4)
        mean_gap_sec = round(float(np.mean(gaps_sec)), 4)
    else:
        max_gap_sec = round(float(bar_sec), 4)
        mean_gap_sec = None

    # Sustained occupancy: fraction of 5 ms frames > -40 dBFS (relative to bar RMS - 15 dB)
    frame_hop = 240
    nf = bar_audio.shape[0] // frame_hop
    if nf > 0 and not is_silent:
        blk = bar_audio[: nf * frame_hop].reshape(nf, frame_hop, 2).astype(np.float64)
        f_rms_db = 10.0 * np.log10(np.mean(blk * blk, axis=(1, 2)) + 1e-12)
        sustained_occ = round(float(np.mean(f_rms_db > max(-55.0, bar_rms - 12.0))), 4)
    else:
        sustained_occ = 0.0

    hi_vs_low = (
        round(float(np.sum(f_high) / (float(np.sum(f_low)) + 1e-12)), 4) if not is_silent else None
    )
    beat_offset_med_ms = round(float(np.median(beat_offsets_ms)), 2) if beat_offsets_ms else None

    return {
        "bar_index_1based": bar_idx_1based,
        "start_sec": round(bar_start_sec, 4),
        "end_sec": round(bar_start_sec + bar_sec, 4),
        "available": abstain_reason is None,
        "abstain_reason": abstain_reason,
        "is_silent": is_silent,
        "attack_count": attack_count,
        "attacks_per_beat": round(float(attack_count) / float(beats_per_bar), 3),
        "attack_times_rel_sec": attack_times_rel,
        "beat_offset_median_ms": beat_offset_med_ms,
        "flux_mean_full": round(mean_flux, 6),
        "pattern_16_raw": [round(float(x), 6) for x in raw_16],
        "pattern_16_norm": pat_16_norm,
        "pattern_16_low_norm": pat_16_low_norm,
        "pattern_16_mid_norm": pat_16_mid_norm,
        "pattern_16_high_norm": pat_16_high_norm,
        "grid_dist_16": gdist_16,
        "pattern_12_raw": [round(float(x), 6) for x in raw_12],
        "pattern_12_norm": pat_12_norm,
        "grid_dist_12": gdist_12,
        "swing": swing_summary,
        "density_space": {
            "attacks_per_beat": round(float(attack_count) / float(beats_per_bar), 3),
            "max_gap_sec": max_gap_sec,
            "mean_gap_sec": mean_gap_sec,
            "sustained_occupancy": sustained_occ,
            "high_vs_low_flux_ratio": hi_vs_low,
        },
        "dynamics_texture": {
            "rms_dbfs": round(float(bar_rms), 3),
            "peak_dbfs": bar_peak_db,
            "crest_db": bar_crest_db,
            "integrated_lufs": bar_lufs,
            "true_peak_dbtp": bar_tp,
            **texture,
        },
        "harmony": {
            "chroma_12": [round(float(x), 5) for x in chroma],
            "intended_chord": chord_symbol,
            "chord_match_score": chord_match,
            "out_of_chord_ratio": out_of_chord_ratio,
            "low_pitch_class": low_pc,
            "low_pitch_conf": low_pc_conf,
        },
    }


def extract_fingerprint_v1(
    audio_48k: np.ndarray,
    *,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    phase_sec: float = 0.0,
    phase_info: dict[str, Any] | None = None,
    chord_schedule: Sequence[str | None] | None = None,
    raw_q0: np.ndarray | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> dict[str, Any]:
    """Extract the frozen `extractor_v1` fingerprint from 48 kHz stereo PCM."""
    arr = _validate_audio(audio_48k, sample_rate=sample_rate)
    nonfinite = not bool(np.isfinite(arr).all())
    if nonfinite:
        return {
            "schema": FINGERPRINT_SCHEMA,
            "extractor_version": EXTRACTOR_VERSION,
            "valid": False,
            "health": {"nonfinite": True, "silent": False, "overload_peak_ge_0dbfs": False},
            "bars": [],
        }

    n_samples = int(arr.shape[0])
    dur_sec = float(n_samples) / float(sample_rate)
    bar_sec = float(beats_per_bar) * (60.0 / float(bpm))
    beat_sec = 60.0 / float(bpm)

    # Clip-level health & dynamics
    clip_rms = rms_dbfs(arr)
    clip_peak = float(np.max(np.abs(arr)))
    clip_peak_db = round(float(20.0 * np.log10(max(clip_peak, 1e-12))), 3)
    clip_lufs = integrated_lufs_48k(arr, sample_rate=sample_rate)
    clip_tp = true_peak_dbfs_48k(arr, sample_rate=sample_rate)
    clip_silent = bool(
        clip_rms < SILENCE_RMS_DBFS_THRESH or clip_lufs is None or clip_lufs < SILENCE_LUFS_THRESH
    )

    # Phase collapse check (L vs R correlation)
    l_ch = arr[:, 0].astype(np.float64)
    r_ch = arr[:, 1].astype(np.float64)
    lr_denom = float(np.linalg.norm(l_ch) * np.linalg.norm(r_ch))
    lr_corr = round(float(np.dot(l_ch, r_ch) / lr_denom), 4) if lr_denom > 1e-12 else 0.0
    phase_collapse = bool(not clip_silent and lr_corr < -0.5)

    health_stats = compute_audio_health_stats(arr, raw_q0=raw_q0, sample_rate=sample_rate)
    drone_flag, drone_why = is_drone_vs_reference(health_stats)

    # Whole-clip periodicity (strictly tagged non-causal summary; bars below are locally causal)
    _, full_bands = compute_multiband_flux_200hz(arr)
    pulse = _pulse_periodicity(full_bands[0], beat_sec=beat_sec)

    # Extract complete 1-indexed bars strictly within [0, dur_sec]
    bars: list[dict[str, Any]] = []
    bar_idx = 1
    while True:
        b_start = float(phase_sec) + float(bar_idx - 1) * bar_sec
        b_end = b_start + bar_sec
        if b_end > dur_sec + 1e-6:
            break
        s0 = max(0, int(round(b_start * sample_rate)))
        s1 = min(n_samples, int(round(b_end * sample_rate)))
        if s1 - s0 < int(round(0.98 * bar_sec * sample_rate)):
            break
        chord_sym = chord_schedule[(bar_idx - 1) % len(chord_schedule)] if chord_schedule else None
        bars.append(
            _extract_bar_v1(
                bar_idx,
                arr[s0:s1],
                bar_start_sec=b_start,
                bar_sec=bar_sec,
                beats_per_bar=beats_per_bar,
                chord_symbol=chord_sym,
            )
        )
        bar_idx += 1

    return {
        "schema": FINGERPRINT_SCHEMA,
        "extractor_version": EXTRACTOR_VERSION,
        "valid": True,
        "pcm_sha256": sha256_pcm_48k(arr, sample_rate=sample_rate),
        "sample_rate": sample_rate,
        "channels": TARGET_CHANNELS,
        "frames": n_samples,
        "duration_sec": round(dur_sec, 4),
        "grid": {
            "bpm": float(bpm),
            "beats_per_bar": int(beats_per_bar),
            "bar_sec": round(bar_sec, 6),
            "phase_sec": round(float(phase_sec), 4),
            "phase_fit": phase_info,
        },
        "time_support": {
            "bar_feature_slicing": "strictly_local_bar_pcm_[s0,s1)",
            "bar_local_leakage_sec": 0.0,
            "bar_boundary_guard_sec": BAR_LOCAL_CAUSAL_GUARD_SEC,
            "phase_fit_slicing": "strictly_prefix_pcm_[0,end_sample)",
            "phase_fit_stft_guard_sec": CAUSAL_STFT_HALF_WIN_SEC,
            "unsliced_legacy_flux_margin_sec": UNSLICED_FLUX_SUPPORT_MARGIN_SEC,
            "default_encoder_priming_guard_sec": ENCODER_PRIMING_GUARD_SEC,
            "noncausal_fields": [
                "pulse_noncausal_clip_summary",
                "clip_summary",
                "health",
            ],
        },
        "clip_summary": {
            "rms_dbfs": round(float(clip_rms), 3),
            "peak_dbfs": clip_peak_db,
            "integrated_lufs": clip_lufs,
            "true_peak_dbtp": clip_tp,
            "lr_correlation": lr_corr,
            "num_complete_bars": len(bars),
            "num_available_bars": sum(1 for b in bars if b["available"]),
        },
        "pulse_noncausal_clip_summary": {**pulse, "uses_future_samples": True},
        "health": {
            "nonfinite": False,
            "silent": clip_silent,
            "overload_peak_ge_0dbfs": bool(clip_peak >= 1.0),
            "phase_collapse": phase_collapse,
            "drone_or_squeal_flag": bool(drone_flag),
            "drone_or_squeal_reason": drone_why,
            "tonal_peak_hi_pct": health_stats.tonal_peak_hi_pct,
            "tonal_peak_hi_freq_hz": health_stats.tonal_peak_hi_freq_hz,
            "unique_q0": health_stats.unique_q0,
            "top1_q0_pct": health_stats.top1_q0_pct,
            "max_repeat_run": health_stats.max_repeat_run,
        },
        "bars": bars,
    }


# ------------------------------------------------------------------ Paired comparison & causal Y


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 1.0
    sim = float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))
    return round(float(1.0 - sim), 6)


def select_causal_reference_pairs_4bar(
    *,
    phase_sec: float,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    earliest_divergence_sec: float = 16.0,
    obs_bars_1based: tuple[int, ...] = (12, 13, 14),
) -> dict[str, Any]:
    """Predeclared causal reference-bar selector for 4-bar loops (Review Finding #3).

    Nominal pairs are `(12->8, 13->5, 14->6)`. If Bar 8's required time window
    `[bar8_start, bar8_end + CAUSAL_STFT_HALF_WIN_SEC]` crosses `earliest_divergence_sec`,
    deterministically substitute Bar 4 (`12->4, 13->5, 14->6`) uniformly across all arms.
    """
    bar_sec = float(beats_per_bar) * (60.0 / float(bpm))
    bar8_end_sec = float(phase_sec) + 8.0 * bar_sec
    bar8_causal_safe = bool((bar8_end_sec + CAUSAL_STFT_HALF_WIN_SEC) <= earliest_divergence_sec)
    pairs: list[tuple[int, int]] = []
    for obs_b in obs_bars_1based:
        mod = ((obs_b - 1) % 4) + 1  # 1..4
        if mod == 4:
            ref_b = 8 if bar8_causal_safe else 4
        else:
            ref_b = 4 + mod  # 5, 6, 7
        pairs.append((obs_b, ref_b))
    return {
        "pairs": pairs,
        "bar8_end_sec": round(bar8_end_sec, 4),
        "earliest_divergence_sec": round(float(earliest_divergence_sec), 4),
        "causal_margin_sec": BAR_LOCAL_CAUSAL_GUARD_SEC,
        "bar_feature_slicing": "strictly_local_bar_pcm_[s0,s1)",
        "bar_local_leakage_sec": 0.0,
        "unsliced_legacy_flux_margin_sec": UNSLICED_FLUX_SUPPORT_MARGIN_SEC,
        "bar8_causal_safe": bar8_causal_safe,
        "rule": "nominal_bars_5_to_8" if bar8_causal_safe else "causal_safe_fallback_bars_4_5_6",
    }


def compute_primary_y_from_fingerprint(
    fp: Mapping[str, Any],
    *,
    earliest_divergence_sec: float = 16.0,
    obs_bars_1based: tuple[int, ...] = (12, 13, 14),
    pattern_key: str = "pattern_16_norm",
) -> dict[str, Any]:
    """Compute Run 2 primary metric `Y` with strict causal ref selection & all-bars availability.

    If the fingerprint is invalid, the fitted clock phase is ambiguous, OR ANY required
    observation or reference bar is missing, silent, or abstained, returns `available=False`
    and `y=None` (NEVER averages only surviving bars and NEVER scores an ambiguous grid as 0.0).
    """
    if not bool(fp.get("valid", True)):
        return {
            "available": False,
            "y": None,
            "unavailable_reason": "invalid_fingerprint",
            "pattern_key": pattern_key,
            "reference_plan": None,
            "per_pair": [],
        }

    grid = fp["grid"]
    ref_plan = select_causal_reference_pairs_4bar(
        phase_sec=float(grid["phase_sec"]),
        bpm=float(grid["bpm"]),
        beats_per_bar=int(grid["beats_per_bar"]),
        earliest_divergence_sec=earliest_divergence_sec,
        obs_bars_1based=obs_bars_1based,
    )

    phase_fit = grid.get("phase_fit")
    if isinstance(phase_fit, Mapping) and bool(phase_fit.get("ambiguous")):
        raw_reason = str(phase_fit.get("reason") or "ambiguous_phase")
        reason = raw_reason if "ambiguous" in raw_reason else f"ambiguous_phase:{raw_reason}"
        return {
            "available": False,
            "y": None,
            "unavailable_reason": reason,
            "pattern_key": pattern_key,
            "reference_plan": ref_plan,
            "per_pair": [],
        }

    by_bar = {int(b["bar_index_1based"]): b for b in fp["bars"]}
    per_pair: list[dict[str, Any]] = []
    unavailable_reasons: list[str] = []

    for obs_idx, ref_idx in ref_plan["pairs"]:
        b_obs = by_bar.get(obs_idx)
        b_ref = by_bar.get(ref_idx)
        if b_obs is None:
            reason = f"missing_obs_bar_{obs_idx}"
            unavailable_reasons.append(reason)
            per_pair.append(
                {"obs_bar": obs_idx, "ref_bar": ref_idx, "distance": None, "reason": reason}
            )
            continue
        if b_ref is None:
            reason = f"missing_ref_bar_{ref_idx}"
            unavailable_reasons.append(reason)
            per_pair.append(
                {"obs_bar": obs_idx, "ref_bar": ref_idx, "distance": None, "reason": reason}
            )
            continue
        if not b_obs["available"] or b_obs.get(pattern_key) is None:
            reason = f"obs_bar_{obs_idx}_{b_obs.get('abstain_reason') or 'unavailable'}"
            unavailable_reasons.append(reason)
            per_pair.append(
                {"obs_bar": obs_idx, "ref_bar": ref_idx, "distance": None, "reason": reason}
            )
            continue
        if not b_ref["available"] or b_ref.get(pattern_key) is None:
            reason = f"ref_bar_{ref_idx}_{b_ref.get('abstain_reason') or 'unavailable'}"
            unavailable_reasons.append(reason)
            per_pair.append(
                {"obs_bar": obs_idx, "ref_bar": ref_idx, "distance": None, "reason": reason}
            )
            continue
        dist = cosine_distance(b_obs[pattern_key], b_ref[pattern_key])
        per_pair.append({"obs_bar": obs_idx, "ref_bar": ref_idx, "distance": dist, "reason": "ok"})

    if unavailable_reasons:
        return {
            "available": False,
            "y": None,
            "unavailable_reason": "; ".join(unavailable_reasons),
            "pattern_key": pattern_key,
            "reference_plan": ref_plan,
            "per_pair": per_pair,
        }

    mean_y = round(float(np.mean([p["distance"] for p in per_pair])), 6)
    return {
        "available": True,
        "y": mean_y,
        "unavailable_reason": None,
        "pattern_key": pattern_key,
        "reference_plan": ref_plan,
        "per_pair": per_pair,
    }


def classify_exploratory_destination(
    cand_pattern: Sequence[float] | None,
    ref_a: Sequence[float] | None,
    ref_b: Sequence[float] | None,
    *,
    min_ab_sep: float = 0.15,
    min_target_sim: float = 0.75,
    min_margin: float = 0.15,
    third_pocket_max_sim: float = 0.65,
) -> dict[str, Any]:
    """Uncalibrated exploratory destination label (A / B / third_pocket / indeterminate).

    Explicitly tagged `exploratory=True` and excluded from primary ranking until calibrated.
    Never forces `B` by elimination when `A`/`B` are indistinguishable or `cand` is a third feel.
    """
    if cand_pattern is None or ref_a is None or ref_b is None:
        return {
            "exploratory": True,
            "label": "indeterminate",
            "reason": "missing_pattern",
            "sim_a": None,
            "sim_b": None,
            "ab_separation": None,
        }
    ab_sep = cosine_distance(ref_a, ref_b)
    sim_a = round(1.0 - cosine_distance(cand_pattern, ref_a), 6)
    sim_b = round(1.0 - cosine_distance(cand_pattern, ref_b), 6)
    if ab_sep < min_ab_sep:
        label, reason = "indeterminate", "indistinguishable_ab_references"
    elif sim_b >= min_target_sim and (sim_b - sim_a) >= min_margin:
        label, reason = "B", "matched_B_with_margin"
    elif sim_a >= min_target_sim and (sim_a - sim_b) >= min_margin:
        label, reason = "A", "matched_A_with_margin"
    elif sim_a < third_pocket_max_sim and sim_b < third_pocket_max_sim:
        label, reason = "third_pocket", "diverged_from_both_A_and_B"
    else:
        label, reason = "indeterminate", "insufficient_margin"
    return {
        "exploratory": True,
        "label": label,
        "reason": reason,
        "sim_a": sim_a,
        "sim_b": sim_b,
        "ab_separation": ab_sep,
    }


def classify_exploratory_persistence(
    bar_distances: Sequence[float | None],
    *,
    change_thresh: float = 0.25,
    settle_bars: int = 3,
) -> dict[str, Any]:
    """Distinguish transient fill/punctuation from multi-bar sustained change (exploratory)."""
    longest_run = 0
    cur_run = 0
    changed_bars = 0
    for d in bar_distances:
        if d is not None and d >= change_thresh:
            changed_bars += 1
            cur_run += 1
            if cur_run > longest_run:
                longest_run = cur_run
        else:
            cur_run = 0
    return {
        "exploratory": True,
        "changed_bars": changed_bars,
        "longest_run": longest_run,
        "sustained_change": bool(longest_run >= settle_bars),
        "punctuation_only": bool(0 < longest_run < settle_bars),
        "settle_bars_rule": settle_bars,
        "change_thresh": change_thresh,
    }


def compute_paired_block_contrasts(
    arm_y_results: Mapping[str, Mapping[str, Any]],
    *,
    arm_keys: tuple[str, str, str, str] = (
        "drums0_in12",
        "drums12_in12",
        "drums0_in06",
        "drums12_in06",
    ),
) -> dict[str, Any]:
    """Compute paired 2x2 block contrasts while strictly propagating unavailability as `None`.

    Arms are `(u_hi, d_hi, u_lo, d_lo)` corresponding to:
      - `u_hi`: drums unchanged (0 dB), input_strength 1.2
      - `d_hi`: drums ducked (-12 dB), input_strength 1.2
      - `u_lo`: drums unchanged (0 dB), input_strength 0.6
      - `d_lo`: drums ducked (-12 dB), input_strength 0.6

    If any arm required by a contrast is missing, unavailable, or has `y is None` (including
    ambiguous clock phase or any abstained bar), that contrast returns `available=False, value=None`
    with explicit upstream reasons.
    """
    u_hi, d_hi, u_lo, d_lo = arm_keys

    def _get(name: str) -> tuple[float | None, str | None]:
        res = arm_y_results.get(name)
        if not isinstance(res, Mapping):
            return None, f"{name}:missing_arm"
        if not bool(res.get("available")) or res.get("y") is None:
            why = str(res.get("unavailable_reason") or "unavailable")
            return None, f"{name}:{why}"
        return float(res["y"]), None

    vals: dict[str, float | None] = {}
    reasons: dict[str, str | None] = {}
    for k in arm_keys:
        vals[k], reasons[k] = _get(k)

    def _diff(a: str, b: str) -> dict[str, Any]:
        missing = [reasons[x] for x in (a, b) if reasons[x] is not None]
        if missing or vals[a] is None or vals[b] is None:
            return {
                "available": False,
                "value": None,
                "unavailable_reason": "; ".join(m for m in missing if m is not None),
            }
        return {
            "available": True,
            "value": round(float(vals[a]) - float(vals[b]), 6),
            "unavailable_reason": None,
        }

    drum_hi = _diff(d_hi, u_hi)
    drum_lo = _diff(d_lo, u_lo)
    input_u = _diff(u_lo, u_hi)
    input_d = _diff(d_lo, d_hi)

    all_missing = [reasons[x] for x in arm_keys if reasons[x] is not None]
    if (
        all_missing
        or not drum_lo["available"]
        or not drum_hi["available"]
        or drum_lo["value"] is None
        or drum_hi["value"] is None
    ):
        interaction = {
            "available": False,
            "value": None,
            "unavailable_reason": "; ".join(m for m in all_missing if m is not None),
        }
    else:
        interaction = {
            "available": True,
            "value": round(float(drum_lo["value"]) - float(drum_hi["value"]), 6),
            "unavailable_reason": None,
        }

    return {
        "arms": {
            k: {
                "available": reasons[k] is None and vals[k] is not None,
                "y": vals[k],
                "unavailable_reason": reasons[k],
            }
            for k in arm_keys
        },
        "drum_effect_in12": drum_hi,
        "drum_effect_in06": drum_lo,
        "input_effect_drums0": input_u,
        "input_effect_drums12": input_d,
        "interaction": interaction,
    }
