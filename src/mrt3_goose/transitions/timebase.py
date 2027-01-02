"""Authoritative original-sample common timebase, deterministic conversions, and fingerprinting.

Rounding & shift conventions (Section 2 of pilot brief):
1. `orig_sample` (int, 0-indexed at the source recording's `orig_sr`) is authoritative.
2. `sample_48k`: symmetric half-up rational `round_half_up(orig_sample * 48000 / orig_sr)`.
3. `seconds`: `orig_sample / float(orig_sr)` (float64).
4. `frame_25hz_floor`: `sample_48k // 1920` (40 ms SpectroStream frame containing the sample),
   `frame_25hz_nearest`: `round_half_up(sample_48k / 1920)`,
   `frame_residual_48k`: `sample_48k - frame_25hz_floor * 1920` (`0..1919`).
5. The 8-frame (320 ms) MRT3 prediction look-ahead shift is NEVER applied in the miner index;
   it is deferred to model training/export where it is applied once (`cue[t] = Cue(t + 8)`).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

ANALYSIS_VERSION = "0.1.1-followup"
TARGET_SR_48K = 48_000
FRAME_25HZ_SAMPLES_48K = 1_920
DEFERRED_LOOKAHEAD_FRAMES = 8

ROUNDING_SPEC: dict[str, str] = {
    "authoritative_unit": "orig_sample (int at orig_sr)",
    "sample_48k": "symmetric_half_up_rational: sign(x) * ((|x| * 48000 + orig_sr // 2) // orig_sr)",
    "orig_from_48k": "symmetric_half_up_rational: sign(s) * ((|s| * orig_sr + 24000) // 48000)",
    "seconds": "orig_sample / float(orig_sr)",
    "frame_25hz_floor": "sample_48k // 1920 (containing 40 ms frame)",
    "frame_25hz_nearest": "symmetric_half_up_rational(sample_48k / 1920)",
    "lookahead_8_frames": "deferred_not_applied_in_index",
}


def _div_round_half_up(num: int, den: int) -> int:
    """Exact integer symmetric half-up division `round(num / den)` without float drift."""
    assert den > 0, f"Denominator must be positive, got {den}"
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


def orig_to_48k(orig_sample: int, orig_sr: int) -> int:
    """Convert authoritative `orig_sample` at `orig_sr` to 48 kHz sample index."""
    assert orig_sr > 0, f"orig_sr must be > 0, got {orig_sr}"
    if orig_sr == TARGET_SR_48K:
        return int(orig_sample)
    return _div_round_half_up(int(orig_sample) * TARGET_SR_48K, int(orig_sr))


def s48k_to_orig(sample_48k: int, orig_sr: int) -> int:
    """Convert 48 kHz sample index back to `orig_sample` at `orig_sr`."""
    assert orig_sr > 0, f"orig_sr must be > 0, got {orig_sr}"
    if orig_sr == TARGET_SR_48K:
        return int(sample_48k)
    return _div_round_half_up(int(sample_48k) * int(orig_sr), TARGET_SR_48K)


def orig_to_seconds(orig_sample: int, orig_sr: int) -> float:
    """Convert authoritative `orig_sample` at `orig_sr` to seconds."""
    assert orig_sr > 0, f"orig_sr must be > 0, got {orig_sr}"
    return float(orig_sample) / float(orig_sr)


def seconds_to_orig(seconds: float, orig_sr: int) -> int:
    """Convert seconds to nearest authoritative `orig_sample`."""
    assert orig_sr > 0, f"orig_sr must be > 0, got {orig_sr}"
    return int(round(float(seconds) * float(orig_sr)))


def s48k_to_frame25(sample_48k: int) -> tuple[int, int, int]:
    """Return `(frame_floor, frame_nearest, residual_samples_48k)` for a 48 kHz sample."""
    s = int(sample_48k)
    f_floor = s // FRAME_25HZ_SAMPLES_48K
    f_near = _div_round_half_up(s, FRAME_25HZ_SAMPLES_48K)
    residual = s - f_floor * FRAME_25HZ_SAMPLES_48K
    return f_floor, f_near, residual


@dataclass(frozen=True)
class TimePoint:
    """Canonical multi-representation timestamp anchored to `orig_sample`."""

    orig_sample: int
    orig_sr: int
    sample_48k: int
    seconds: float
    frame_25hz_floor: int
    frame_25hz_nearest: int
    frame_residual_48k: int
    local_bar: int | None = None
    local_beat_in_bar: float | None = None
    grid_interpolated: bool = False
    lookahead_shift_applied: bool = False

    @classmethod
    def from_orig(
        cls,
        orig_sample: int,
        orig_sr: int,
        *,
        local_bar: int | None = None,
        local_beat_in_bar: float | None = None,
        grid_interpolated: bool = False,
    ) -> TimePoint:
        s48 = orig_to_48k(orig_sample, orig_sr)
        sec = orig_to_seconds(orig_sample, orig_sr)
        f_fl, f_nr, res = s48k_to_frame25(s48)
        return cls(
            orig_sample=int(orig_sample),
            orig_sr=int(orig_sr),
            sample_48k=s48,
            seconds=round(sec, 6),
            frame_25hz_floor=f_fl,
            frame_25hz_nearest=f_nr,
            frame_residual_48k=res,
            local_bar=local_bar,
            local_beat_in_bar=(
                round(float(local_beat_in_bar), 4) if local_beat_in_bar is not None else None
            ),
            grid_interpolated=bool(grid_interpolated),
            lookahead_shift_applied=False,
        )

    @classmethod
    def from_48k(
        cls,
        sample_48k: int,
        orig_sr: int,
        *,
        local_bar: int | None = None,
        local_beat_in_bar: float | None = None,
        grid_interpolated: bool = False,
    ) -> TimePoint:
        orig_s = s48k_to_orig(sample_48k, orig_sr)
        return cls.from_orig(
            orig_s,
            orig_sr,
            local_bar=local_bar,
            local_beat_in_bar=local_beat_in_bar,
            grid_interpolated=grid_interpolated,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_audio_fingerprint(path: Path) -> dict[str, Any]:
    """Fast content + header fingerprint (`< 2 ms` per file) for cache invalidation."""
    p = Path(path)
    assert p.is_file(), f"Audio file does not exist: {p}"
    stat = p.stat()
    info = sf.info(str(p))
    h = hashlib.sha256()
    header = f"{stat.st_size}:{info.samplerate}:{info.channels}:{info.frames}:{info.subtype}"
    h.update(header.encode("utf-8"))
    chunk_bytes = 65_536
    size = stat.st_size
    with p.open("rb") as fh:
        h.update(fh.read(chunk_bytes))
        if size > chunk_bytes * 2:
            fh.seek(size // 2)
            h.update(fh.read(chunk_bytes))
        if size > chunk_bytes:
            fh.seek(max(0, size - chunk_bytes))
            h.update(fh.read(chunk_bytes))
    return {
        "sha256_fast": h.hexdigest()[:24],
        "size_bytes": int(stat.st_size),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "subtype": str(info.subtype),
        "duration_sec": round(float(info.frames) / float(info.samplerate), 4),
    }


def compute_stem_dir_fingerprint(stem_dir: Path) -> dict[str, Any]:
    """Fingerprint a 4-stem or 6-stem directory and verify stem parity."""
    d = Path(stem_dir)
    assert d.is_dir(), f"Stem directory does not exist: {d}"
    stems: dict[str, dict[str, Any]] = {}
    h = hashlib.sha256()
    for name in ("drums", "bass", "guitar", "other", "vocals", "mix"):
        for ext in (".flac", ".wav"):
            cand = d / f"{name}{ext}"
            if cand.is_file():
                fp = compute_audio_fingerprint(cand)
                fp["filename"] = cand.name
                stems[name] = fp
                h.update(f"{name}:{fp['sha256_fast']}:{fp['frames']}".encode())
                break
    core = [stems[k]["frames"] for k in ("drums", "bass", "guitar", "other") if k in stems]
    parity_ok = len(core) == 4 and len(set(core)) == 1
    sr_set = {stems[k]["sample_rate"] for k in stems}
    return {
        "sha256_fast": h.hexdigest()[:24],
        "parity_ok": parity_ok,
        "frames_48k": core[0] if core else 0,
        "sample_rates": sorted(sr_set),
        "available_stems": sorted(stems.keys()),
        "stems": stems,
    }
