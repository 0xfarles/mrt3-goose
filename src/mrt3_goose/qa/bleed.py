"""Dual-metric guitar-to-keys bleed scoring, worst-5s localization, and green/yellow/red buckets.

Implements AGENTS.md Section 4 bleed metrics (never broadband RMS envelope correlation):
1. Fine-bin STFT magnitude coherence in the 300 Hz - 4 kHz collision band.
2. Asymmetric silent-region leakage RMS (other energy during frames where guitar > -20 dBFS).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import stft

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, frame_rms_dbfs, rms_dbfs
from mrt3_goose.config import BleedBucketsConfig, BleedConfig
from mrt3_goose.qa.slicer import SliceSegment


@dataclass(frozen=True)
class BleedReport:
    """Bleed QA scores and worst-5s window metadata for one curated slice."""

    slice_id: str
    track_id: str
    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float
    duration_sec: float
    vocal_rms_dbfs: float
    music_rms_dbfs: float
    energy_state: str
    stft_coherence: float
    silent_leakage_dbfs: float
    guitar_median_active_dbfs: float
    leakage_to_guitar_db: float
    guitar_active_ratio: float
    reverse_stft_coherence: float
    reverse_silent_leakage_dbfs: float
    other_active_ratio: float
    other_rms_dbfs: float
    guitar_rms_dbfs: float
    bleed_direction: str  # "guitar->other" | "other->guitar" | "silent_other"
    worst_5s_start_sec: float
    worst_5s_end_sec: float
    worst_5s_coherence: float
    worst_5s_leakage_dbfs: float
    worst_5s_score: float
    composite_score: float
    bucket: str  # "green" | "yellow" | "red"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _compute_band_coherence(
    g_mag: np.ndarray,
    o_mag: np.ndarray,
    eps: float,
) -> float:
    """Guitar-energy-weighted fine-bin STFT magnitude coherence in [0, 1].

    Args:
        g_mag: shape (C, F, T) non-negative STFT magnitudes for guitar in 300Hz-4kHz.
        o_mag: shape (C, F, T) non-negative STFT magnitudes for other in 300Hz-4kHz.
        eps: noise-floor amplitude gate to prevent silence from inflating coherence.
    """
    if g_mag.shape[-1] == 0 or g_mag.shape[-2] == 0:
        return 0.0

    # Compute per-channel and average so hard-panned guitar bleed never cancels out
    ch_scores: list[float] = []
    eps_sq = eps * eps
    for ch in range(g_mag.shape[0]):
        g = g_mag[ch].astype(np.float64)
        o = o_mag[ch].astype(np.float64)
        g_pow = np.mean(g * g, axis=1)  # (F,)
        o_pow = np.mean(o * o, axis=1)  # (F,)
        cross = np.mean(g * o, axis=1)  # (F,)

        # Gate out bins below noise floor so digital silence never produces false coherence
        active = g_pow > eps_sq
        if not np.any(active):
            ch_scores.append(0.0)
            continue

        denom = np.maximum(o_pow[active], g_pow[active]) + eps_sq
        gamma = np.clip(cross[active] / denom, 0.0, 1.0)
        weights = g_pow[active]
        ch_scores.append(float(np.sum(weights * gamma) / (np.sum(weights) + 1e-18)))

    return float(np.clip(np.mean(ch_scores), 0.0, 1.0))


def _compute_silent_leakage(
    guitar_db: np.ndarray,
    other_db: np.ndarray,
    guitar_active_dbfs: float,
    quantile: float,
) -> tuple[float, float, float, float]:
    """Compute asymmetric silent-region leakage RMS while guitar > guitar_active_dbfs.

    Returns:
        (silent_leakage_dbfs, guitar_median_active_dbfs, leakage_to_guitar_db, active_ratio)
    """
    if guitar_db.size == 0:
        return -120.0, -120.0, 0.0, 0.0
    loud_mask = guitar_db > guitar_active_dbfs
    active_ratio = float(np.mean(loud_mask))
    if not np.any(loud_mask):
        return -120.0, float(np.max(guitar_db)), -120.0, 0.0

    g_loud = guitar_db[loud_mask]
    o_during_loud = other_db[loud_mask]
    leak_db = float(np.quantile(o_during_loud, quantile))
    g_med_db = float(np.median(g_loud))
    rel_db = leak_db - g_med_db
    return leak_db, g_med_db, rel_db, active_ratio


def classify_bucket(
    stft_coherence: float,
    silent_leakage_dbfs: float,
    buckets: BleedBucketsConfig,
    *,
    reverse_stft_coherence: float = 0.0,
    other_rms_dbfs: float | None = None,
) -> str:
    """Bucket slice into green (auto-keep), yellow (review), or red (auto-drop).

    Checks BOTH guitar->other bleed, reverse other->guitar bleed (keys/clav/organ
    leaking into the guitar input stem), and a dead-stem guardrail preventing silent
    `other.wav` stems (< `min_other_rms_dbfs`) from falsely passing as `green`.
    High silent_leakage_dbfs alone (with low spectral coherence) often means continuous
    organ/synth chords without rests during a peak, so it routes to `yellow` (ear-check)
    rather than auto-dropping as `red`.
    """
    if other_rms_dbfs is not None and other_rms_dbfs < buckets.min_other_rms_dbfs:
        return "red"
    if (
        stft_coherence >= buckets.red_min_coherence
        or (
            silent_leakage_dbfs >= buckets.red_min_leakage_dbfs
            and stft_coherence >= buckets.green_max_coherence
        )
        or reverse_stft_coherence >= buckets.red_min_reverse_coherence
    ):
        return "red"
    # Continuous clean keys (Rhodes/organ/synth pads under a guitar solo) often sit
    # around -30..-40 dBFS without resting below -42 dBFS. When fine-bin spectral
    # coherence is very low (<= 0.15) and leakage stays below the red ceiling,
    # classify as clean green rather than trapping clean keys jams in yellow.
    leakage_clean = (
        silent_leakage_dbfs <= buckets.green_max_leakage_dbfs
        or (stft_coherence <= 0.15 and silent_leakage_dbfs < buckets.red_min_leakage_dbfs)
    )
    if (
        stft_coherence <= buckets.green_max_coherence
        and leakage_clean
        and reverse_stft_coherence <= buckets.green_max_reverse_coherence
    ):
        return "green"
    return "yellow"


def _composite_bleed_score(
    coherence: float,
    leakage_dbfs: float,
    buckets: BleedBucketsConfig,
    *,
    reverse_coherence: float = 0.0,
) -> tuple[float, str]:
    """Bidirectional composite bleed score and dominant direction for ranking/worst-5s."""
    coh_norm = max(0.0, coherence / max(buckets.red_min_coherence, 1e-6))
    leak_span = max(buckets.red_min_leakage_dbfs - buckets.green_max_leakage_dbfs, 1.0)
    leak_norm = max(0.0, (leakage_dbfs - buckets.green_max_leakage_dbfs) / leak_span)
    fwd_score = float(0.60 * coh_norm + 0.40 * leak_norm)
    rev_score = float(max(0.0, reverse_coherence / max(buckets.red_min_reverse_coherence, 1e-6)))
    if rev_score > fwd_score:
        return rev_score, "other->guitar"
    return fwd_score, "guitar->other"


def score_slice_bleed(
    segment: SliceSegment,
    guitar_slice: np.ndarray,
    other_slice: np.ndarray,
    cfg: BleedConfig,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> BleedReport:
    """Score guitar-to-keys bleed on a 48 kHz stereo slice and locate the worst 5s window."""
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )
    assert guitar_slice.ndim == 2 and guitar_slice.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo guitar (N, 2), got {guitar_slice.shape}"
    )
    assert other_slice.shape == guitar_slice.shape, (
        f"Sample-count parity required: guitar {guitar_slice.shape} != other {other_slice.shape}"
    )

    n_samples = int(guitar_slice.shape[0])
    noverlap = cfg.n_fft - cfg.hop_length

    # Compute fine-bin STFT for both channels in 300 Hz - 4 kHz collision band
    g_mags: list[np.ndarray] = []
    o_mags: list[np.ndarray] = []
    freqs: np.ndarray | None = None
    times: np.ndarray | None = None
    for ch in range(TARGET_CHANNELS):
        f_axis, t_axis, zg = stft(
            guitar_slice[:, ch],
            fs=sample_rate,
            window="hann",
            nperseg=cfg.n_fft,
            noverlap=noverlap,
            boundary=None,
            padded=False,
        )
        _, _, zo = stft(
            other_slice[:, ch],
            fs=sample_rate,
            window="hann",
            nperseg=cfg.n_fft,
            noverlap=noverlap,
            boundary=None,
            padded=False,
        )
        freqs = f_axis
        times = t_axis
        g_mags.append(np.abs(zg).astype(np.float32))
        o_mags.append(np.abs(zo).astype(np.float32))

    assert freqs is not None and times is not None
    band_mask = (freqs >= cfg.freq_min_hz) & (freqs <= cfg.freq_max_hz)
    g_band = np.stack([m[band_mask] for m in g_mags], axis=0)  # (2, F_band, T)
    o_band = np.stack([m[band_mask] for m in o_mags], axis=0)  # (2, F_band, T)

    # Hann-windowed STFT amplitude of a full-scale sine is ~0.5
    eps = 0.5 * (10.0 ** (cfg.noise_floor_dbfs / 20.0))

    # Aligned frame-level broadband RMS for asymmetric silent-region leakage
    g_db = frame_rms_dbfs(guitar_slice, frame_samples=cfg.n_fft, hop_samples=cfg.hop_length)
    o_db = frame_rms_dbfs(other_slice, frame_samples=cfg.n_fft, hop_samples=cfg.hop_length)
    n_frames = min(g_band.shape[2], g_db.shape[0])
    g_band = g_band[:, :, :n_frames]
    o_band = o_band[:, :, :n_frames]
    g_db = g_db[:n_frames]
    o_db = o_db[:n_frames]

    coherence = _compute_band_coherence(g_band, o_band, eps=eps)
    silent_leak_db, g_med_db, leak_to_g_db, active_ratio = _compute_silent_leakage(
        g_db,
        o_db,
        guitar_active_dbfs=cfg.guitar_active_dbfs,
        quantile=cfg.silent_region_quantile,
    )
    rev_coherence = _compute_band_coherence(o_band, g_band, eps=eps)
    rev_silent_leak_db, _, _, other_active_ratio = _compute_silent_leakage(
        o_db,
        g_db,
        guitar_active_dbfs=cfg.other_active_dbfs,
        quantile=cfg.silent_region_quantile,
    )

    # Locate the single worst 5-second bleed window across BOTH directions inside this slice
    hop_sec = cfg.hop_length / float(sample_rate)
    win_frames = max(1, int(round(cfg.worst_window_sec / hop_sec)))
    step_frames = max(1, int(round(cfg.worst_window_hop_sec / hop_sec)))
    slice_dur_sec = n_samples / float(sample_rate)

    best_start_sec = 0.0
    best_end_sec = min(cfg.worst_window_sec, slice_dur_sec)
    best_coh = max(coherence, rev_coherence)
    best_leak_db = silent_leak_db
    best_score = -1.0

    if n_frames <= win_frames:
        best_score, _ = _composite_bleed_score(
            coherence, silent_leak_db, cfg.buckets, reverse_coherence=rev_coherence
        )
    else:
        max_start_frame = n_frames - win_frames
        candidates = list(range(0, max_start_frame + 1, step_frames))
        if candidates[-1] != max_start_frame:
            candidates.append(max_start_frame)

        for f0 in candidates:
            f1 = f0 + win_frames
            w_coh = _compute_band_coherence(
                g_band[:, :, f0:f1],
                o_band[:, :, f0:f1],
                eps=eps,
            )
            w_rev_coh = _compute_band_coherence(
                o_band[:, :, f0:f1],
                g_band[:, :, f0:f1],
                eps=eps,
            )
            w_leak, _, _, w_active = _compute_silent_leakage(
                g_db[f0:f1],
                o_db[f0:f1],
                guitar_active_dbfs=cfg.guitar_active_dbfs,
                quantile=cfg.silent_region_quantile,
            )
            w_rev_leak, _, _, w_other_active = _compute_silent_leakage(
                o_db[f0:f1],
                g_db[f0:f1],
                guitar_active_dbfs=cfg.other_active_dbfs,
                quantile=cfg.silent_region_quantile,
            )
            w_score, w_dir = _composite_bleed_score(
                w_coh, w_leak, cfg.buckets, reverse_coherence=w_rev_coh
            )
            # Slightly prefer windows where the source stem is actually active
            if w_dir == "guitar->other" and w_active == 0.0:
                w_score *= 0.25
            elif w_dir == "other->guitar" and w_other_active == 0.0:
                w_score *= 0.5
            if w_score > best_score:
                best_score = w_score
                best_coh = w_rev_coh if w_dir == "other->guitar" else w_coh
                best_leak_db = w_rev_leak if w_dir == "other->guitar" else w_leak
                best_start_sec = min(
                    f0 * hop_sec,
                    max(0.0, slice_dur_sec - cfg.worst_window_sec),
                )
                best_end_sec = min(best_start_sec + cfg.worst_window_sec, slice_dur_sec)

    other_rms = rms_dbfs(other_slice)
    guitar_rms = rms_dbfs(guitar_slice)
    composite, bleed_direction = _composite_bleed_score(
        coherence, silent_leak_db, cfg.buckets, reverse_coherence=rev_coherence
    )
    if other_rms < cfg.buckets.min_other_rms_dbfs:
        bleed_direction = "silent_other"
    bucket = classify_bucket(
        coherence,
        silent_leak_db,
        cfg.buckets,
        reverse_stft_coherence=rev_coherence,
        other_rms_dbfs=other_rms,
    )

    return BleedReport(
        slice_id=segment.slice_id,
        track_id=segment.track_id,
        start_sample=segment.start_sample,
        end_sample=segment.end_sample,
        start_sec=segment.start_sec,
        end_sec=segment.end_sec,
        duration_sec=segment.duration_sec,
        vocal_rms_dbfs=segment.vocal_rms_dbfs,
        music_rms_dbfs=segment.music_rms_dbfs,
        energy_state=segment.energy_state,
        stft_coherence=round(coherence, 4),
        silent_leakage_dbfs=round(silent_leak_db, 2),
        guitar_median_active_dbfs=round(g_med_db, 2),
        leakage_to_guitar_db=round(leak_to_g_db, 2),
        guitar_active_ratio=round(active_ratio, 4),
        reverse_stft_coherence=round(rev_coherence, 4),
        reverse_silent_leakage_dbfs=round(rev_silent_leak_db, 2),
        other_active_ratio=round(other_active_ratio, 4),
        other_rms_dbfs=round(other_rms, 2),
        guitar_rms_dbfs=round(guitar_rms, 2),
        bleed_direction=bleed_direction,
        worst_5s_start_sec=round(best_start_sec, 3),
        worst_5s_end_sec=round(best_end_sec, 3),
        worst_5s_coherence=round(best_coh, 4),
        worst_5s_leakage_dbfs=round(best_leak_db, 2),
        worst_5s_score=round(max(best_score, 0.0), 4),
        composite_score=round(composite, 4),
        bucket=bucket,
    )


def rank_bleed_reports(reports: Sequence[BleedReport]) -> list[BleedReport]:
    """Sort slice reports worst-bleed-first (red -> yellow -> green, then composite_score desc)."""
    bucket_order = {"red": 0, "yellow": 1, "green": 2}
    return sorted(
        reports,
        key=lambda r: (
            bucket_order.get(r.bucket, 3),
            -r.composite_score,
            -r.stft_coherence,
            -r.silent_leakage_dbfs,
        ),
    )


def write_qa_manifests(
    reports: Sequence[BleedReport],
    out_dir: Path,
    cfg: BleedConfig,
) -> tuple[Path, Path]:
    """Write ranked qa_manifest.csv and qa_manifest.json."""
    ranked = rank_bleed_reports(reports)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "qa_manifest.json"
    csv_path = out_dir / "qa_manifest.csv"

    bucket_counts = {b: sum(1 for r in ranked if r.bucket == b) for b in ("green", "yellow", "red")}
    energy_counts = {
        e: sum(1 for r in ranked if r.energy_state == e)
        for e in ("groove", "build", "quiet", "peak")
    }
    payload = {
        "total_slices": len(ranked),
        "total_duration_sec": round(sum(r.duration_sec for r in ranked), 2),
        "bucket_counts": bucket_counts,
        "energy_state_counts": energy_counts,
        "thresholds": asdict(cfg.buckets),
        "slices": [r.to_dict() for r in ranked],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    fieldnames = list(BleedReport.__dataclass_fields__.keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rep in ranked:
            writer.writerow(rep.to_dict())

    return csv_path, json_path
