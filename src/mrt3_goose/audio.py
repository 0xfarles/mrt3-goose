"""Lossless 48 kHz stereo PCM audio utilities enforcing AGENTS.md invariants.

Invariants enforced by runtime assertions:
- Every stem/slice written to disk is 48,000 Hz, 2-channel stereo PCM via soundfile.
- Never calls librosa.load(); all reading/writing uses soundfile + soxr VHQ resampling.
- Exact sample-count parity across all stems of a track/slice.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 48_000
TARGET_CHANNELS = 2
SUPPORTED_AUDIO_EXTENSIONS = frozenset({".flac", ".wav"})
DEFAULT_MAX_PARITY_DELTA_SAMPLES = 4_800  # 100 ms at 48 kHz


@dataclass(frozen=True)
class AudioMetadata:
    """Lossless header (and optional loudness) metadata for an audio file."""

    path: str
    format: str
    subtype: str
    bit_depth: int | None
    sample_rate: int
    channels: int
    frames: int
    duration_sec: float
    needs_resample_to_48k: bool
    needs_stereo_fix: bool
    peak_dbfs: float | None = None
    rms_dbfs: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _subtype_to_bit_depth(subtype: str) -> int | None:
    upper = subtype.upper()
    if "PCM_16" in upper:
        return 16
    if "PCM_24" in upper:
        return 24
    if "PCM_32" in upper or "FLOAT" in upper:
        return 32
    if "DOUBLE" in upper:
        return 64
    if "PCM_S8" in upper or "PCM_U8" in upper:
        return 8
    return None


def slugify_name(name: str) -> str:
    """Convert arbitrary file/show names (spaces, commas, apostrophes) into safe IDs."""
    cleaned = name.strip().lower()
    cleaned = cleaned.replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = cleaned.strip("_")
    return cleaned or "track"


def build_track_id(audio_path: Path, data_root: Path | None = None) -> str:
    """Generate a deterministic filesystem- and URL-safe track ID."""
    resolved = audio_path.resolve()
    stem_slug = slugify_name(resolved.stem)
    if data_root is not None:
        try:
            rel = resolved.relative_to(data_root.resolve())
            if len(rel.parts) > 1:
                parent_slug = "__".join(slugify_name(p) for p in rel.parts[:-1])
                return f"{parent_slug}__{stem_slug}"
            return stem_slug
        except ValueError:
            pass
    parent_name = resolved.parent.name
    if parent_name and parent_name.lower() not in {"audio", "raw_flac", "data", "."}:
        return f"{slugify_name(parent_name)}__{stem_slug}"
    return stem_slug


def discover_audio_files(inputs: Sequence[Path]) -> list[Path]:
    """Recursively discover supported lossless audio files, ignoring non-audio assets."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw_path in inputs:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio input path does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                raise ValueError(
                    f"Unsupported audio file extension '{path.suffix}' for {path}. "
                    f"Expected one of {sorted(SUPPORTED_AUDIO_EXTENSIONS)}."
                )
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(path)
        elif path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if not candidate.is_file():
                    continue
                if candidate.name.startswith("."):
                    continue
                if candidate.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                    continue
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(candidate)
    return found


def rms_dbfs(audio: np.ndarray, eps: float = 1e-12) -> float:
    """Compute broadband RMS level in dBFS for a float audio array."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    return float(20.0 * np.log10(max(rms, eps)))


def frame_rms_dbfs(
    audio: np.ndarray,
    frame_samples: int,
    hop_samples: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute per-frame stereo RMS energy in dBFS without dropping partial tails."""
    assert audio.ndim == 2 and audio.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2), got {audio.shape}"
    )
    assert frame_samples > 0 and hop_samples > 0, "frame_samples and hop_samples must be positive"
    n_samples = audio.shape[0]
    if n_samples == 0:
        return np.empty((0,), dtype=np.float32)

    power = np.mean(np.square(audio.astype(np.float64)), axis=1)
    if n_samples < frame_samples:
        pad = frame_samples - n_samples
        power = np.pad(power, (0, pad), mode="constant")
        n_samples = frame_samples

    n_frames = 1 + (n_samples - frame_samples) // hop_samples
    # Cumulative sum gives exact O(N) windowed mean power
    csum = np.empty(n_samples + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(power, out=csum[1:])
    starts = np.arange(n_frames, dtype=np.int64) * hop_samples
    ends = starts + frame_samples
    mean_power = np.maximum((csum[ends] - csum[starts]) / frame_samples, 0.0)
    rms = np.sqrt(mean_power)
    return (20.0 * np.log10(np.maximum(rms, eps))).astype(np.float32)


def inspect_audio(path: Path, compute_stats: bool = False) -> AudioMetadata:
    """Inspect a FLAC/WAV file via soundfile without decoding unless --stats is requested."""
    info = sf.info(str(path))
    peak_db: float | None = None
    rms_db: float | None = None

    if compute_stats and info.frames > 0:
        peak = 0.0
        sum_sq = 0.0
        total_elems = 0
        for block in sf.blocks(str(path), blocksize=65536, dtype="float64", always_2d=True):
            block_peak = float(np.max(np.abs(block)))
            if block_peak > peak:
                peak = block_peak
            sum_sq += float(np.sum(np.square(block)))
            total_elems += block.size
        peak_db = float(20.0 * np.log10(max(peak, 1e-12)))
        rms_db = float(20.0 * np.log10(max(np.sqrt(sum_sq / max(total_elems, 1)), 1e-12)))

    return AudioMetadata(
        path=str(path),
        format=info.format,
        subtype=info.subtype,
        bit_depth=_subtype_to_bit_depth(info.subtype),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        frames=int(info.frames),
        duration_sec=float(info.duration),
        needs_resample_to_48k=(int(info.samplerate) != TARGET_SAMPLE_RATE),
        needs_stereo_fix=(int(info.channels) != TARGET_CHANNELS),
        peak_dbfs=peak_db,
        rms_dbfs=rms_db,
    )


def read_audio_stereo_48k(
    path: Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    allow_mono_duplicate: bool = True,
) -> tuple[np.ndarray, int]:
    """Read audio via soundfile, enforce 2-channel stereo, and VHQ-resample to 48 kHz."""
    assert target_sr == TARGET_SAMPLE_RATE, (
        f"AGENTS.md invariant violation: target_sr must be {TARGET_SAMPLE_RATE}, got {target_sr}"
    )
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert data.ndim == 2, f"Expected 2D audio array from soundfile, got {data.shape}"
    if data.shape[0] == 0:
        raise ValueError(f"Audio file {path} contains 0 samples.")
    if not np.isfinite(data).all():
        raise ValueError(f"Audio file {path} contains NaN or Inf samples.")

    channels = data.shape[1]
    if channels == 1:
        if not allow_mono_duplicate:
            raise ValueError(f"Audio file {path} is mono (1ch) and allow_mono_duplicate=False.")
        logger.warning("Duplicating mono audio %s to 2-channel stereo.", path)
        data = np.repeat(data, 2, axis=1)
    elif channels != TARGET_CHANNELS:
        raise ValueError(
            f"Unsupported channel count {channels} in {path}; expected 2-channel stereo "
            f"(refusing silent multi-channel downmix)."
        )

    if sr != target_sr:
        logger.info("Resampling %s from %d Hz -> %d Hz via soxr VHQ.", path, sr, target_sr)
        data = soxr.resample(data, sr, target_sr, quality="VHQ").astype(np.float32, copy=False)

    assert data.ndim == 2 and data.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2) after read/resample, got {data.shape}"
    )
    assert np.isfinite(data).all(), f"Non-finite samples produced after resampling {path}"
    return np.ascontiguousarray(data, dtype=np.float32), target_sr


def read_strict_48k_stereo(path: Path) -> np.ndarray:
    """Read an already-canonical 48 kHz stereo PCM file, failing loudly on any mismatch."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert sr == TARGET_SAMPLE_RATE, (
        f"Expected {TARGET_SAMPLE_RATE} Hz audio at {path}, got {sr} Hz"
    )
    assert data.ndim == 2 and data.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2) at {path}, got {data.shape}"
    )
    assert data.shape[0] > 0, f"Empty audio file: {path}"
    assert np.isfinite(data).all(), f"Non-finite samples in {path}"
    return np.ascontiguousarray(data, dtype=np.float32)


def write_pcm_48k(
    path: Path,
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    subtype: str = "PCM_24",
) -> None:
    """Atomically write 48 kHz 2-channel stereo PCM via soundfile with strict assertions."""
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"AGENTS.md invariant: sample_rate must be {TARGET_SAMPLE_RATE}, got {sample_rate}"
    )
    assert audio.ndim == 2 and audio.shape[1] == TARGET_CHANNELS, (
        f"AGENTS.md invariant violation: audio must be stereo (N, 2), got {audio.shape}"
    )
    assert audio.shape[0] > 0, f"Refusing to write empty audio to {path}"
    assert np.isfinite(audio).all(), f"Refusing to write non-finite audio to {path}"

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp{out_path.suffix}")
    try:
        sf.write(
            str(tmp_path),
            np.ascontiguousarray(audio, dtype=np.float32),
            sample_rate,
            subtype=subtype,
        )
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def enforce_sample_parity(
    stems: Mapping[str, np.ndarray],
    target_samples: int | None = None,
    max_delta_samples: int = DEFAULT_MAX_PARITY_DELTA_SAMPLES,
) -> dict[str, np.ndarray]:
    """Deterministically pad or trim stems to exact sample-count parity.

    Raises ValueError if any stem deviates from target_samples by more than max_delta_samples.
    """
    if not stems:
        raise ValueError("Cannot enforce sample parity on an empty stem dictionary.")

    for name, arr in stems.items():
        assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
            f"Stem '{name}' must be stereo (N, 2), got {arr.shape}"
        )
        assert arr.shape[0] > 0, f"Stem '{name}' is empty"
        assert np.isfinite(arr).all(), f"Stem '{name}' contains non-finite values"

    if target_samples is None:
        if "mix" in stems:
            target_samples = int(stems["mix"].shape[0])
        else:
            target_samples = max(int(arr.shape[0]) for arr in stems.values())
    assert target_samples > 0, f"target_samples must be > 0, got {target_samples}"

    aligned: dict[str, np.ndarray] = {}
    for name, arr in stems.items():
        n = int(arr.shape[0])
        delta = n - target_samples
        if abs(delta) > max_delta_samples:
            raise ValueError(
                f"Stem '{name}' length {n} deviates from target {target_samples} by "
                f"{delta:+d} samples (exceeds max_delta_samples={max_delta_samples})."
            )
        if delta > 0:
            fixed = np.ascontiguousarray(arr[:target_samples], dtype=np.float32)
        elif delta < 0:
            pad_width = ((0, -delta), (0, 0))
            fixed = np.ascontiguousarray(
                np.pad(arr, pad_width, mode="constant", constant_values=0.0),
                dtype=np.float32,
            )
        else:
            fixed = np.ascontiguousarray(arr, dtype=np.float32)

        assert fixed.shape == (target_samples, TARGET_CHANNELS), (
            f"Parity assertion failed for stem '{name}': {fixed.shape} != ({target_samples}, 2)"
        )
        aligned[name] = fixed

    return aligned


def verify_stems_on_disk(
    stem_paths: Mapping[str, Path],
    expected_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[bool, int, str]:
    """Header-verify that all expected stems exist, are 48 kHz stereo, and have identical length."""
    expected_frames: int | None = None
    for name, path in stem_paths.items():
        if not path.exists():
            return False, 0, f"missing stem '{name}' at {path}"
        try:
            info = sf.info(str(path))
        except Exception as exc:
            return False, 0, f"unreadable stem '{name}' at {path}: {exc}"
        if int(info.samplerate) != expected_sr:
            return (
                False,
                0,
                f"stem '{name}' has SR={info.samplerate} Hz (expected {expected_sr} Hz)",
            )
        if int(info.channels) != TARGET_CHANNELS:
            return (
                False,
                0,
                f"stem '{name}' has channels={info.channels} (expected {TARGET_CHANNELS})",
            )
        if int(info.frames) <= 0:
            return False, 0, f"stem '{name}' has 0 frames"
        if expected_frames is None:
            expected_frames = int(info.frames)
        elif int(info.frames) != expected_frames:
            return (
                False,
                0,
                f"stem '{name}' frame mismatch: {info.frames} != {expected_frames}",
            )
    return True, int(expected_frames or 0), "ok"
