"""Shared Hello A2A MusicCoCa preset encoder, atomic JSON writer, and ladder builder.

Single source of truth used by both `scripts/export_a2a_presets.py` and
`src/mrt3_goose/prompts/server.py` (Prompt Roulette):

- Enforces exact 10.0 s (480,000 samples @ 48 kHz) single-clip input to MusicCoCa
  (crops longer audio to the first 10 s and loop-tiles shorter audio, matching
  `HelloA2a` / `MagentaAudioFile.mm:72-80`).
- Resamples 48 kHz stereo -> 16 kHz mono via `soxr` VHQ (matching offline training
  shards in `src/mrt3_goose/tokenize/codecs.py`, zero `resampy` skew).
- Writes Hello A2A native `<id>.json` files atomically via unique dot-prefixed temp
  files (ignored by both Hello A2A and Java `PresetStore`).
- Builds calibrated 3-rung gain ladders (`-12 / -6 / 0 dB`) + SLERP stepping stones
  from any demixed `(slice_dir, start_sec)` pocket in one call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soxr

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    read_audio_stereo_48k,
    slugify_name,
)
from mrt3_goose.export.mlx_bench_core import load_stem_window

DEFAULT_PRESETS_DIR = Path.home() / "Documents" / "Magenta" / "magenta-rt-v3" / "a2a_presets"
VALID_ROLES = ("bass", "drums", "other")
NUM_MUSICCOCA_TOKENS = 12
MUSICCOCA_VOCAB_SIZE = 1024
MUSICCOCA_SAMPLE_RATE = 16_000
MUSICCOCA_CLIP_SEC = 10.0
MUSICCOCA_CLIP_SAMPLES_48K = int(round(MUSICCOCA_CLIP_SEC * TARGET_SAMPLE_RATE))  # 480_000
MUSICCOCA_CLIP_SAMPLES_16K = int(round(MUSICCOCA_CLIP_SEC * MUSICCOCA_SAMPLE_RATE))  # 160_000
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


class StyleEncoder(Protocol):
    """Minimal protocol satisfied by `LiveMusicCoCaEncoder` and deterministic test doubles."""

    def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
        """Encode 48 kHz stereo float32 audio into a 1-D MusicCoCa style embedding."""
        ...

    def tokenize(self, embedding: np.ndarray) -> list[int]:
        """Quantize a MusicCoCa embedding into 12 raw RVQ token IDs in `[0, 1023]`."""
        ...


def prepare_musiccoca_10s_mono_16k(wav_48k_stereo: np.ndarray) -> np.ndarray:
    """Convert 48 kHz stereo audio to exact 10.0 s (160,000 samples) 16 kHz mono via `soxr` VHQ.

    Matches both Hello A2A's single-clip 10 s framing (`MagentaAudioFile.mm:72-80`: crop if
    longer than 10 s, loop-tile if shorter) and offline training shard preprocessing
    (`tokenize/codecs.py:436-440`: stereo mean -> `soxr` VHQ 48 kHz -> 16 kHz, no hidden
    normalization or fade-in/out).
    """
    arr = np.asarray(wav_48k_stereo, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo (N, {TARGET_CHANNELS}) audio at 48 kHz, got {arr.shape}"
    )
    assert arr.shape[0] > 0, "Cannot encode empty audio array"
    assert np.isfinite(arr).all(), "Non-finite samples passed to MusicCoCa encoder"

    n_samples = int(arr.shape[0])
    if n_samples > MUSICCOCA_CLIP_SAMPLES_48K:
        clip_48k = arr[:MUSICCOCA_CLIP_SAMPLES_48K]
    elif n_samples < MUSICCOCA_CLIP_SAMPLES_48K:
        reps = (MUSICCOCA_CLIP_SAMPLES_48K + n_samples - 1) // n_samples
        clip_48k = np.tile(arr, (reps, 1))[:MUSICCOCA_CLIP_SAMPLES_48K]
    else:
        clip_48k = arr

    mono_48k = np.mean(clip_48k.astype(np.float64), axis=1).astype(np.float32)
    mono_16k = soxr.resample(
        mono_48k, TARGET_SAMPLE_RATE, MUSICCOCA_SAMPLE_RATE, quality="VHQ"
    ).astype(np.float32, copy=False)

    # Guard against +/-1 sample resampler rounding so embed_batch_audio always sees 1 clip.
    if mono_16k.shape[0] > MUSICCOCA_CLIP_SAMPLES_16K:
        mono_16k = mono_16k[:MUSICCOCA_CLIP_SAMPLES_16K]
    elif mono_16k.shape[0] < MUSICCOCA_CLIP_SAMPLES_16K:
        pad = MUSICCOCA_CLIP_SAMPLES_16K - mono_16k.shape[0]
        assert pad <= 64, f"Unexpected 16 kHz resampler shortfall: {mono_16k.shape[0]}"
        mono_16k = np.pad(mono_16k, (0, pad), mode="constant")

    assert mono_16k.shape == (MUSICCOCA_CLIP_SAMPLES_16K,)
    assert np.isfinite(mono_16k).all()
    return np.ascontiguousarray(mono_16k, dtype=np.float32)


class LiveMusicCoCaEncoder:
    """Thread-safe lazy standalone MusicCoCa wrapper aligned with training shard preprocessing."""

    def __init__(self, *, lazy: bool = True) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._mrt_audio: Any = None
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from magenta_rt import audio as mrt_audio
            from magenta_rt import musiccoca

            self._mrt_audio = mrt_audio
            self._model = musiccoca.MusicCoCa()

    def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
        """Encode 48 kHz stereo audio into a single 10 s MusicCoCa embedding (1-D float32)."""
        mono_16k = prepare_musiccoca_10s_mono_16k(wav_48k)
        with self._lock:
            self._ensure_loaded()
            wf = self._mrt_audio.Waveform(mono_16k[:, None], sample_rate=MUSICCOCA_SAMPLE_RATE)
            emb = self._model.embed_batch_audio(
                [wf],
                hop_length=MUSICCOCA_CLIP_SEC,
                pool_across_time=False,
                pad_end=True,
            )
        assert emb.ndim == 3 and emb.shape[0] == 1 and emb.shape[1] == 1, (
            f"Expected single-clip (1, 1, D) MusicCoCa embedding, got {emb.shape}"
        )
        return np.asarray(emb[0, 0], dtype=np.float32).reshape(-1)

    def tokenize(self, embedding: np.ndarray) -> list[int]:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        with self._lock:
            self._ensure_loaded()
            raw = self._model.tokenize(vec).tolist()
        return validate_tokens(raw)

    def encode_tokens(self, wav_48k: np.ndarray) -> list[int]:
        """Convenience helper: 48 kHz stereo -> 12 validated MusicCoCa RVQ token IDs."""
        return self.tokenize(self.embed_audio(wav_48k))


def validate_preset_id(preset_id: str) -> str:
    """Verify preset ID is safe for Hello A2A (`dirForPresetId:` rejects `/` and leading `.`)."""
    assert SAFE_ID_RE.match(preset_id), (
        f"Invalid preset ID {preset_id!r}: must match {SAFE_ID_RE.pattern}"
    )
    return preset_id


def validate_roles(roles: list[str] | tuple[str, ...]) -> list[str]:
    """Validate and preserve canonical role order (`bass`, `drums`, `other`)."""
    out: list[str] = []
    for role in roles:
        assert role in VALID_ROLES, f"Unknown role {role!r}; expected subset of {VALID_ROLES}"
        if role not in out:
            out.append(role)
    return out


def validate_tokens(tokens: list[Any]) -> list[int]:
    """Assert 12 integer MusicCoCa RVQ token IDs strictly in `[0, 1023]`."""
    ints = [int(t) for t in tokens]
    assert len(ints) == NUM_MUSICCOCA_TOKENS, (
        f"Expected {NUM_MUSICCOCA_TOKENS} MusicCoCa tokens, got {len(ints)}"
    )
    for idx, tok in enumerate(ints):
        assert 0 <= tok < MUSICCOCA_VOCAB_SIZE, (
            f"Token[{idx}]={tok} out of bounds [0, {MUSICCOCA_VOCAB_SIZE - 1}]"
        )
    return ints


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v))
    assert norm > 1e-12, "Cannot normalize zero-norm MusicCoCa embedding"
    return (v / norm).astype(np.float32)


def slerp_unit(e0: np.ndarray, e1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two unit-norm style embeddings."""
    u0 = l2_normalize(e0).astype(np.float64)
    u1 = l2_normalize(e1).astype(np.float64)
    a = float(np.clip(alpha, 0.0, 1.0))
    dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    if dot > 0.9995:
        return l2_normalize((1.0 - a) * u0 + a * u1)
    theta = float(np.arccos(dot))
    sin_theta = float(np.sin(theta))
    w0 = float(np.sin((1.0 - a) * theta) / sin_theta)
    w1 = float(np.sin(a * theta) / sin_theta)
    return l2_normalize(w0 * u0 + w1 * u1)


def sample_piecewise_glide_with_indices(
    rung_embeddings: list[np.ndarray],
    encoder: StyleEncoder,
    *,
    num_steps: int,
    compare_k: int = 4,
) -> tuple[list[list[int]], list[int]]:
    """Sample smooth SLERP stepping stones and return `(stone_tokens, rung_stone_indices)`.

    Each entry in `rung_stone_indices` gives the index into `stone_tokens` corresponding
    to that rung's embedding position along the piecewise path so `GlideEngine.jumpToRung`
    maps directly to the true stepping stone instead of guessing from energy.
    """
    assert len(rung_embeddings) >= 2, "Need at least 2 rungs to build a glide ramp"
    assert num_steps >= 2, f"num_steps must be >= 2, got {num_steps}"

    probe_count = max(65, num_steps * 6)
    segments = len(rung_embeddings) - 1
    unique_steps: list[list[int]] = []
    unique_pos: list[float] = []
    for i in range(probe_count):
        pos = (i / (probe_count - 1)) * segments
        seg_idx = min(int(pos), segments - 1)
        local_alpha = pos - seg_idx
        emb = slerp_unit(rung_embeddings[seg_idx], rung_embeddings[seg_idx + 1], local_alpha)
        toks = validate_tokens(encoder.tokenize(emb))
        if not unique_steps or unique_steps[-1][:compare_k] != toks[:compare_k]:
            unique_steps.append(toks)
            unique_pos.append(pos)

    end_toks = validate_tokens(encoder.tokenize(rung_embeddings[-1]))
    if unique_steps[-1][:compare_k] != end_toks[:compare_k]:
        unique_steps.append(end_toks)
        unique_pos.append(float(segments))
    else:
        unique_steps[-1] = end_toks
        unique_pos[-1] = float(segments)

    if len(unique_steps) <= num_steps:
        selected_steps = unique_steps
        selected_pos = unique_pos
    else:
        indices = np.round(np.linspace(0, len(unique_steps) - 1, num_steps)).astype(int)
        dedup_idx: list[int] = []
        for idx in indices.tolist():
            if not dedup_idx or dedup_idx[-1] != idx:
                dedup_idx.append(idx)
        selected_steps = [unique_steps[i] for i in dedup_idx]
        selected_pos = [unique_pos[i] for i in dedup_idx]

    rung_stone_indices: list[int] = []
    for r_idx in range(len(rung_embeddings)):
        target_pos = float(r_idx)
        best_i = min(range(len(selected_pos)), key=lambda i: abs(selected_pos[i] - target_pos))
        rung_stone_indices.append(int(best_i))
    return selected_steps, rung_stone_indices


def sample_piecewise_glide(
    rung_embeddings: list[np.ndarray],
    encoder: StyleEncoder,
    *,
    num_steps: int,
    compare_k: int = 4,
) -> list[list[int]]:
    """Sample smooth SLERP stepping stones across a sequence of rung embeddings."""
    stones, _ = sample_piecewise_glide_with_indices(
        rung_embeddings, encoder, num_steps=num_steps, compare_k=compare_k
    )
    return stones


def build_preset_payload(
    title: str,
    tokens: list[int],
    roles: list[str] | tuple[str, ...],
    created: float,
    *,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Hello A2A native `<id>.json` payload matching `HelloA2aController.mm`."""
    payload: dict[str, Any] = {
        "title": title,
        "tokens": validate_tokens(tokens),
        "roles": validate_roles(roles),
        "created": round(float(created), 3),
    }
    if provenance:
        payload["provenance"] = provenance
    return payload


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via a unique dot-prefixed temp file (invisible to Hello A2A)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:10]}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def load_rung_audio(
    rung: dict[str, Any], *, default_window_sec: float, repo_root: Path
) -> np.ndarray:
    """Load un-normalized, un-faded 48 kHz stereo Accomp-Only float audio for MusicCoCa."""
    window_sec = float(rung.get("window_sec", default_window_sec))
    gain_db = float(rung.get("gain_db", 0.0))
    target_rms_dbfs = rung.get("target_rms_dbfs")
    target_rms = float(target_rms_dbfs) if target_rms_dbfs is not None else None

    if "wav_path" in rung:
        wav_path = Path(rung["wav_path"])
        if not wav_path.is_absolute():
            wav_path = repo_root / wav_path
        wav, sr = read_audio_stereo_48k(wav_path)
        assert sr == TARGET_SAMPLE_RATE, f"Expected {TARGET_SAMPLE_RATE} Hz, got {sr}"
        start_s = int(round(float(rung.get("start_sec", 0.0)) * TARGET_SAMPLE_RATE))
        n_s = int(round(window_sec * TARGET_SAMPLE_RATE))
        end_s = min(wav.shape[0], start_s + n_s)
        seg = np.ascontiguousarray(wav[start_s:end_s], dtype=np.float32)
        assert seg.shape[0] >= TARGET_SAMPLE_RATE, f"Audio window too short: {seg.shape[0]} samples"
        if target_rms is not None:
            cur = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)
            seg = seg * float((10.0 ** (target_rms / 20.0)) / cur)
        if gain_db != 0.0:
            seg = seg * float(10.0 ** (gain_db / 20.0))
        return np.ascontiguousarray(seg, dtype=np.float32)

    slice_dir = Path(rung["slice_dir"])
    if not slice_dir.is_absolute():
        slice_dir = repo_root / slice_dir
    return load_stem_window(
        slice_dir,
        ("bass", "drums", "other"),
        float(rung["start_sec"]),
        window_sec,
        gain_db=gain_db,
        target_rms_dbfs=target_rms,
        peak_ceiling=1e9,  # Do not apply window-dependent peak clamping before MusicCoCa
    )


def export_preset_packs(
    config: dict[str, Any],
    *,
    out_dir: Path,
    encoder: StyleEncoder,
    repo_root: Path,
    glide_steps_override: int | None = None,
    no_glide: bool = False,
    dry_run: bool = False,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Encode configured ladders + glide ramps and write Hello A2A presets & manifests."""
    default_roles = validate_roles(list(config.get("default_roles", VALID_ROLES)))
    default_window_sec = float(config.get("default_window_sec", MUSICCOCA_CLIP_SEC))
    default_glide_steps = int(config.get("default_glide_steps", 15))
    base_ts = float(now_ts if now_ts is not None else time.time())

    written_presets: dict[str, dict[str, Any]] = {}
    written_ladders: dict[str, dict[str, Any]] = {}
    emb_cache: dict[str, np.ndarray] = {}

    ladders_dir = out_dir / "ladders"
    tick = 0

    for ladder_cfg in config.get("ladders", []):
        ladder_id = validate_preset_id(str(ladder_cfg["id"]))
        ladder_title = str(ladder_cfg["title"])
        ladder_desc = str(ladder_cfg.get("description", ""))
        ladder_roles = validate_roles(list(ladder_cfg.get("roles", default_roles)))
        ladder_rungs_out: list[dict[str, Any]] = []
        rung_embeddings: list[np.ndarray] = []

        for rung_cfg in ladder_cfg["rungs"]:
            preset_id = validate_preset_id(str(rung_cfg["preset_id"]))
            rung_roles = validate_roles(list(rung_cfg.get("roles", ladder_roles)))
            if preset_id in emb_cache:
                emb = emb_cache[preset_id]
            else:
                wav = load_rung_audio(
                    rung_cfg, default_window_sec=default_window_sec, repo_root=repo_root
                )
                emb = l2_normalize(encoder.embed_audio(wav))
                emb_cache[preset_id] = emb
            rung_embeddings.append(emb)

            if preset_id not in written_presets:
                toks = validate_tokens(encoder.tokenize(emb))
                prov = {
                    "source": "a2a_preset_exporter",
                    "ladder_id": ladder_id,
                    "rung_id": str(rung_cfg["id"]),
                    "slice_dir": str(rung_cfg.get("slice_dir", "")),
                    "wav_path": str(rung_cfg.get("wav_path", "")),
                    "start_sec": round(float(rung_cfg.get("start_sec", 0.0)), 3),
                    "gain_db": round(float(rung_cfg.get("gain_db", 0.0)), 2),
                    "resampler": "soxr_vhq_16k",
                }
                payload = build_preset_payload(
                    title=str(rung_cfg["title"]),
                    tokens=toks,
                    roles=rung_roles,
                    created=base_ts + tick,
                    provenance=prov,
                )
                tick += 1
                written_presets[preset_id] = payload
                if not dry_run:
                    atomic_write_json(out_dir / f"{preset_id}.json", payload)

            ladder_rungs_out.append(
                {
                    "id": str(rung_cfg["id"]),
                    "label": str(rung_cfg["label"]),
                    "subtitle": str(rung_cfg.get("subtitle", "")),
                    "presetId": preset_id,
                    "energy": float(rung_cfg["energy"]),
                }
            )

        glide_ids: list[str] = []
        requested_steps = (
            0
            if no_glide
            else int(
                glide_steps_override
                if glide_steps_override is not None
                else ladder_cfg.get("glide_steps", default_glide_steps)
            )
        )
        if requested_steps >= 2 and len(rung_embeddings) >= 2:
            stone_tokens, rung_stone_indices = sample_piecewise_glide_with_indices(
                rung_embeddings, encoder, num_steps=requested_steps
            )
            for r_out, s_idx in zip(ladder_rungs_out, rung_stone_indices, strict=True):
                r_out["stepIndex"] = int(s_idx)
            for idx, toks in enumerate(stone_tokens):
                stone_id = validate_preset_id(f"glide_{ladder_id}_s{idx:02d}")
                payload = build_preset_payload(
                    title=f"[Glide] {ladder_title} ({idx + 1}/{len(stone_tokens)})",
                    tokens=toks,
                    roles=ladder_roles,
                    created=base_ts + tick,
                    provenance={
                        "source": "a2a_preset_exporter",
                        "ladder_id": ladder_id,
                        "glide_step": idx,
                        "glide_total": len(stone_tokens),
                    },
                )
                tick += 1
                written_presets[stone_id] = payload
                glide_ids.append(stone_id)
                if not dry_run:
                    atomic_write_json(out_dir / f"{stone_id}.json", payload)

        manifest = {
            "schemaVersion": 1,
            "id": ladder_id,
            "title": ladder_title,
            "description": ladder_desc,
            "rungs": ladder_rungs_out,
            "glideSteps": glide_ids,
        }
        written_ladders[ladder_id] = manifest
        if not dry_run:
            atomic_write_json(ladders_dir / f"{ladder_id}.json", manifest)

    return {
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "preset_count": len(written_presets),
        "ladder_count": len(written_ladders),
        "presets": list(written_presets.keys()),
        "ladders": {k: len(v["glideSteps"]) for k, v in written_ladders.items()},
    }


def export_gain_ladder_from_slice(
    slice_dir: Path,
    *,
    start_sec: float,
    title: str,
    out_dir: Path,
    encoder: StyleEncoder,
    label_slug: str = "",
    glide_steps: int = 15,
    roles: list[str] | tuple[str, ...] = VALID_ROLES,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Build a calibrated 3-rung (`-12 / -6 / 0 dB`) gain ladder + glide stones from one pocket."""
    sdir = Path(slice_dir).resolve()
    key = f"{sdir}|{start_sec:.3f}"
    short_hash = hashlib.sha1(key.encode("utf-8")).hexdigest()[:6]
    base_slug = slugify_name(label_slug or title)[:24] or "pocket"
    # Keep ladder_id <= 40 chars so `glide_<ladder_id>_s14` stays strictly <= 64 chars.
    ladder_id = validate_preset_id(f"rl_{base_slug}_{short_hash}")
    cfg = {
        "default_roles": list(roles),
        "default_window_sec": MUSICCOCA_CLIP_SEC,
        "default_glide_steps": int(glide_steps),
        "ladders": [
            {
                "id": ladder_id,
                "title": f"{title} (Gain Ladder)",
                "description": (
                    f"Built from Prompt Roulette pocket ({sdir.name} @ {start_sec:.1f}s) "
                    "using calibrated -12 / -6 / 0 dB gain rungs + SLERP glide stones."
                ),
                "glide_steps": int(glide_steps),
                "rungs": [
                    {
                        "id": "quiet",
                        "label": "Quiet",
                        "subtitle": "-12 dB",
                        "preset_id": f"{ladder_id}_q",
                        "title": f"{title} — Quiet (-12 dB)",
                        "energy": 0.15,
                        "slice_dir": str(sdir),
                        "start_sec": float(start_sec),
                        "gain_db": -12.0,
                    },
                    {
                        "id": "groove",
                        "label": "Groove",
                        "subtitle": "-6 dB",
                        "preset_id": f"{ladder_id}_g",
                        "title": f"{title} — Groove (-6 dB)",
                        "energy": 0.52,
                        "slice_dir": str(sdir),
                        "start_sec": float(start_sec),
                        "gain_db": -6.0,
                    },
                    {
                        "id": "peak",
                        "label": "Peak",
                        "subtitle": "0 dB",
                        "preset_id": f"{ladder_id}_p",
                        "title": f"{title} — Peak (0 dB)",
                        "energy": 0.95,
                        "slice_dir": str(sdir),
                        "start_sec": float(start_sec),
                        "gain_db": 0.0,
                    },
                ],
            }
        ],
    }
    summary = export_preset_packs(
        cfg,
        out_dir=out_dir,
        encoder=encoder,
        repo_root=sdir.parent,
        now_ts=now_ts,
    )
    return {
        **summary,
        "ladder_id": ladder_id,
        "ladder_title": f"{title} (Gain Ladder)",
        "manifest_path": str((out_dir / "ladders" / f"{ladder_id}.json").resolve()),
        "rung_preset_ids": [f"{ladder_id}_q", f"{ladder_id}_g", f"{ladder_id}_p"],
    }
