"""Versioned schemas, canonical SHA-256 hashing, and atomic I/O for MRT3 experiments."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE

EXTRACTOR_VERSION = "v1.0.1"
STUDY_SCHEMA = "mrt3.experiment.study.v1"
TRIAL_SCHEMA = "mrt3.experiment.trial.v1"
ATTEMPT_SCHEMA = "mrt3.experiment.attempt.v1"
CONTROLS_SCHEMA = "mrt3.experiment.controls.v1"
FINGERPRINT_SCHEMA = "mrt3.experiment.fingerprint.v1"
COMPARISON_SCHEMA = "mrt3.experiment.comparison.v1"
JUDGMENT_SCHEMA = "mrt3.experiment.judgment.v1"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` deterministically for stable SHA-256 hashing."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    p = Path(path)
    assert p.is_file(), f"Cannot hash missing file: {p}"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{c.dtype}:{c.shape}:".encode())
    h.update(c.tobytes())
    return h.hexdigest()


def sha256_pcm_48k(audio_48k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
    """Hash canonical 48 kHz stereo float32 PCM including sample rate, dtype, and shape."""
    assert sample_rate == TARGET_SAMPLE_RATE, f"Expected 48000 Hz, got {sample_rate}"
    arr = np.ascontiguousarray(audio_48k, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, 2), got {arr.shape}"
    )
    assert arr.shape[0] > 0, "Cannot hash empty PCM array"
    assert np.isfinite(arr).all(), "Cannot hash non-finite PCM array"
    h = hashlib.sha256()
    h.update(f"pcm_f32:{sample_rate}:{arr.shape[0]}:{arr.shape[1]}:".encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def relpath_str(path: Path, repo_root: Path | None = None) -> str:
    """Return a clean repo-relative string when under `repo_root`, else redacted home path."""
    p = Path(path)
    if repo_root is not None:
        try:
            return str(p.resolve().relative_to(Path(repo_root).resolve()))
        except ValueError:
            pass
    home = str(Path.home())
    raw = str(p)
    if raw.startswith(home):
        return "~" + raw[len(home) :]
    return raw


def atomic_write_text(path: Path, text: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.{uuid.uuid4().hex[:10]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out


def atomic_write_json(path: Path, payload: Any) -> Path:
    rendered = json.dumps(payload, indent=2, default=_json_default, allow_nan=False) + "\n"
    return atomic_write_text(path, rendered)


@dataclass(frozen=True)
class LegacyTakeRecord:
    """Normalized metadata and provenance for one saved pilot WAV under `data/eval/`."""

    take_id: str
    pilot: str
    arm: str
    seed: int
    wav_relpath: str
    wav_file_sha256: str
    pcm_sha256: str
    sample_rate: int
    channels: int
    frames: int
    duration_sec: float
    num_steps_25hz: int
    tokens_relpath: str | None
    tokens_sha256: str | None
    tokens_shape: list[int] | None
    model_name: str | None
    role: str | None
    style_codes_raw: list[int] | None
    style_rvq_levels: int | None
    cfg_scales: dict[str, float] | None
    dad_alpha_schedule: dict[str, float] | None
    temperature: float | None
    top_k: int | None
    prompt_source: str | None
    guide_track_source: str | None
    guitar_tokens_sha256: str | None
    duplicate_of: str | None = None
    missing_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrefixCheckResult:
    """Observed vs. required shared output-prefix bounds within one `(pilot, seed)` group."""

    pilot: str
    seed: int
    scope: str
    arm_a: str
    arm_b: str
    required_prefix_steps: int | None
    observed_first_token_diff_step: int | None
    observed_first_pcm_diff_sample: int | None
    passed: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
