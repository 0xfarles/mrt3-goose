"""Vocal-free instrumental slicer (1-4 min, hard min 45-60s) with energy-state tagging."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, frame_rms_dbfs, rms_dbfs
from mrt3_goose.config import SlicerConfig


@dataclass(frozen=True)
class SliceSegment:
    """A continuous vocal-free instrumental slice aligned to 48 kHz sample boundaries."""

    slice_id: str
    track_id: str
    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float
    duration_sec: float
    vocal_rms_dbfs: float
    music_rms_dbfs: float
    energy_state: str  # "groove" | "build" | "quiet" | "peak"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _bridge_short_false_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Fill False gaps of length <= max_gap_frames that sit between True runs."""
    if max_gap_frames <= 0 or mask.size == 0:
        return mask.copy()
    out = mask.copy()
    n = out.size
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            has_left = i > 0 and out[i - 1]
            has_right = j < n and out[j]
            if has_left and has_right and (j - i) <= max_gap_frames:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _dilate_asymmetric(mask: np.ndarray, pad_before: int, pad_after: int) -> np.ndarray:
    """Expand True runs backward by pad_before frames and forward by pad_after frames."""
    if mask.size == 0 or (pad_before == 0 and pad_after == 0):
        return mask.copy()
    n = mask.size
    out = mask.copy()
    true_idx = np.flatnonzero(mask)
    if true_idx.size == 0:
        return out
    # Find contiguous True runs to dilate in O(runs) rather than O(N * pad)
    breaks = np.flatnonzero(np.diff(true_idx) > 1)
    run_starts = np.concatenate(([true_idx[0]], true_idx[breaks + 1]))
    run_ends = np.concatenate((true_idx[breaks], [true_idx[-1]]))
    for s, e in zip(run_starts, run_ends, strict=True):
        lo = max(0, int(s) - pad_before)
        hi = min(n, int(e) + 1 + pad_after)
        out[lo:hi] = True
    return out


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open [start_frame, end_frame) intervals for contiguous True runs."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def classify_energy_state(
    accompaniment: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    reference_db: float | None = None,
) -> str:
    """Tag a slice into one of AGENTS.md's four energy states: quiet, peak, build, groove.

    When `reference_db` (the parent track's median active instrumental RMS) is provided,
    `quiet` and `peak` are classified relative to that recording's mastering level so
    loud live soundboard FLACs (~-13.5 dBFS) still populate spacious `quiet` pockets and
    dynamic `build` arcs instead of collapsing into peak/groove only.
    """
    frame_samples = int(round(0.5 * sample_rate))
    hop_samples = int(round(0.25 * sample_rate))
    f_db = frame_rms_dbfs(accompaniment, frame_samples=frame_samples, hop_samples=hop_samples)
    if f_db.size == 0:
        return "quiet"

    mean_db = float(np.mean(f_db))
    p10 = float(np.percentile(f_db, 10))
    p90 = float(np.percentile(f_db, 90))
    spread_db = p90 - p10

    # Linear energy trend (end minus start across slice)
    if f_db.size >= 4:
        x = np.linspace(0.0, 1.0, f_db.size, dtype=np.float64)
        slope_db = float(np.polyfit(x, f_db.astype(np.float64), 1)[0])
    else:
        slope_db = 0.0

    if reference_db is not None:
        rel_db = mean_db - float(reference_db)
        if mean_db <= -26.0 or (rel_db <= -1.0 and slope_db < 1.3):
            return "quiet"
        if slope_db >= 1.4 or (spread_db >= 3.5 and slope_db >= 1.0):
            return "build"
        if rel_db >= 1.0 and spread_db < 4.0:
            return "peak"
        return "groove"

    if mean_db <= -26.0:
        return "quiet"
    if slope_db >= 4.0 or (spread_db >= 9.0 and slope_db >= 2.0):
        return "build"
    if mean_db >= -13.5 and spread_db < 8.5:
        return "peak"
    return "groove"


def slice_vocal_free_segments(
    track_id: str,
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    cfg: SlicerConfig,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> list[SliceSegment]:
    """Find continuous vocal-free instrumental stretches bounded by [min_duration, max_duration]."""
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )
    assert vocals.ndim == 2 and vocals.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo vocals (N, 2), got {vocals.shape}"
    )
    assert accompaniment.shape == vocals.shape, (
        f"Exact sample-count parity required: vocals {vocals.shape} != accomp {accompaniment.shape}"
    )

    n_samples = int(vocals.shape[0])
    frame_samples = max(1, int(round((cfg.frame_ms / 1000.0) * sample_rate)))
    hop_samples = max(1, int(round((cfg.hop_ms / 1000.0) * sample_rate)))
    hop_sec = hop_samples / float(sample_rate)

    vocal_db = frame_rms_dbfs(vocals, frame_samples=frame_samples, hop_samples=hop_samples)
    music_db = frame_rms_dbfs(accompaniment, frame_samples=frame_samples, hop_samples=hop_samples)
    if vocal_db.size == 0:
        return []

    vocal_active = vocal_db > cfg.vocal_threshold_dbfs
    bridge_frames = int(round(cfg.bridge_vocal_gap_sec / hop_sec))
    vocal_bridged = _bridge_short_false_gaps(vocal_active, max_gap_frames=bridge_frames)

    pad_before_frames = int(round(cfg.pad_before_vocal_sec / hop_sec))
    pad_after_frames = int(round(cfg.pad_after_vocal_sec / hop_sec))
    vocal_masked = _dilate_asymmetric(
        vocal_bridged,
        pad_before=pad_before_frames,
        pad_after=pad_after_frames,
    )

    # Bridge brief musical stops (< 1.5s) so funk breaks don't fragment a continuous jam
    music_active = music_db >= cfg.min_music_dbfs
    music_bridged = _bridge_short_false_gaps(
        music_active,
        max_gap_frames=max(1, int(round(1.5 / hop_sec))),
    )

    valid_mask = (~vocal_masked) & music_bridged
    raw_runs = _contiguous_true_runs(valid_mask)

    # Track-level active instrumental median for mastering-invariant quiet/peak energy tagging
    active_music_db = music_db[music_active]
    track_ref_db = float(np.median(active_music_db)) if active_music_db.size > 0 else None

    min_samples = int(round(cfg.min_duration_sec * sample_rate))
    max_samples = int(round(cfg.max_duration_sec * sample_rate))

    slices: list[SliceSegment] = []
    slice_idx = 0
    for f_start, f_end in raw_runs:
        s_start = f_start * hop_samples
        s_end = min(n_samples, (f_end - 1) * hop_samples + frame_samples)
        run_len = s_end - s_start
        if run_len < min_samples:
            continue

        # Balanced splitting for long jams > max_duration_sec
        if run_len <= max_samples:
            sub_intervals = [(s_start, s_end)]
        else:
            n_parts = int(math.ceil(run_len / float(max_samples)))
            part_len = run_len // n_parts
            if part_len < min_samples:
                # Fall back to fixed max_samples chunks dropping only undersized tail
                sub_intervals = []
                cursor = s_start
                while cursor + min_samples <= s_end:
                    nxt = min(cursor + max_samples, s_end)
                    if nxt - cursor >= min_samples:
                        sub_intervals.append((cursor, nxt))
                    cursor = nxt
            else:
                sub_intervals = []
                for k in range(n_parts):
                    a = s_start + k * part_len
                    b = s_end if k == n_parts - 1 else (s_start + (k + 1) * part_len)
                    if b - a >= min_samples:
                        sub_intervals.append((a, b))

        for a, b in sub_intervals:
            slice_idx += 1
            dur_sec = (b - a) / float(sample_rate)
            v_rms = rms_dbfs(vocals[a:b])
            m_rms = rms_dbfs(accompaniment[a:b])
            state = classify_energy_state(
                accompaniment[a:b],
                sample_rate=sample_rate,
                reference_db=track_ref_db,
            )
            slices.append(
                SliceSegment(
                    slice_id=f"{track_id}__s{slice_idx:03d}",
                    track_id=track_id,
                    start_sample=int(a),
                    end_sample=int(b),
                    start_sec=round(a / float(sample_rate), 3),
                    end_sec=round(b / float(sample_rate), 3),
                    duration_sec=round(dur_sec, 3),
                    vocal_rms_dbfs=round(v_rms, 2),
                    music_rms_dbfs=round(m_rms, 2),
                    energy_state=state,
                )
            )

    return slices
