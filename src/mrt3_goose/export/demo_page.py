"""Static GitHub Pages showcase builder using the Gate 4 synchronized A/B HTML player.

Supports building a self-contained static demo site (works both on GitHub Pages over HTTP
and locally via `file://`) from either:
  1. `gate4`: `scripts/eval_gate4_musiccoca.py` output WAV directories (including automatic
     exact multi-model algebraic recovery of the clean input guitar stem when not saved
     separately, or explicit per-clip guitar WAV/FLAC paths).
  2. `batch_eval`: `mrt3-eval` (`run_batch_eval`) output directories containing
     `eval_manifest.json` and `clips/*.wav` (e.g. dry user DI guitar recordings).

Audio assets are transcoded to lightweight 48 kHz stereo MP3s (via `ffmpeg`) for fast web
streaming, or copied as 48 kHz stereo WAVs when `audio_format="wav"`. Pages default to
`hidden=True` (`noindex, nofollow`) so drafts can live unlisted under `docs/demo/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    read_audio_stereo_48k,
    slugify_name,
    write_pcm_48k,
)
from mrt3_goose.tokenize.alignment import FRAME_SAMPLES

DEFAULT_DEMO_BITRATE = "160k"
DEFAULT_GATE4_DELAY_FRAMES = 7


@dataclass(frozen=True)
class DemoBadge:
    """Short metric or status pill displayed next to a model (hidden in Blind Mode)."""

    text: str
    tone: str = ""  # "", "pass", "warn", "accent"


@dataclass(frozen=True)
class DemoModelSpec:
    """One model tab in the showcase A/B player."""

    key: str
    label: str
    short_desc: str = ""
    badges: tuple[DemoBadge, ...] = ()


@dataclass(frozen=True)
class DemoClipSpec:
    """One selectable input clip (full-band or solo role) in the showcase."""

    clip_id: str
    label: str
    tag: str = ""
    description: str = ""
    clip_type: str = "full_band"  # "full_band" | "role"
    role: str = "bass+drums+other"
    guitar_source_clip_id: str | None = None
    guitar_audio_path: str | None = None


@dataclass(frozen=True)
class DemoShowcaseConfig:
    """Declarative configuration for building a static HTML showcase page."""

    title: str
    subtitle: str
    source_type: str  # "gate4" | "batch_eval"
    source_dir: Path
    out_dir: Path
    models: tuple[DemoModelSpec, ...]
    clips: tuple[DemoClipSpec, ...]
    seeds: tuple[int, ...] = (42,)
    default_model_key: str | None = None
    audio_format: str = "mp3"  # "mp3" | "wav"
    mp3_bitrate: str = DEFAULT_DEMO_BITRATE
    hidden: bool = True
    gate4_accomp_delay_frames: int = DEFAULT_GATE4_DELAY_FRAMES
    about_paragraphs: tuple[str, ...] = field(default_factory=tuple)
    write_nojekyll_parent: bool = True


def load_demo_showcase_config(config_path: Path) -> DemoShowcaseConfig:
    """Load a `DemoShowcaseConfig` from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Demo showcase YAML must be a mapping: {config_path}")

    models = tuple(
        DemoModelSpec(
            key=str(m["key"]),
            label=str(m["label"]),
            short_desc=str(m.get("short_desc", "")),
            badges=tuple(
                DemoBadge(text=str(b["text"]), tone=str(b.get("tone", "")))
                for b in m.get("badges", [])
            ),
        )
        for m in raw["models"]
    )
    clips = tuple(
        DemoClipSpec(
            clip_id=str(c["clip_id"]),
            label=str(c["label"]),
            tag=str(c.get("tag", "")),
            description=str(c.get("description", "")),
            clip_type=str(c.get("clip_type", "full_band")),
            role=str(c.get("role", "bass+drums+other")),
            guitar_source_clip_id=(
                str(c["guitar_source_clip_id"]) if c.get("guitar_source_clip_id") else None
            ),
            guitar_audio_path=(
                str(c["guitar_audio_path"]) if c.get("guitar_audio_path") else None
            ),
        )
        for c in raw["clips"]
    )
    seeds = tuple(int(s) for s in raw.get("seeds", [42]))
    about = tuple(str(p) for p in raw.get("about_paragraphs", []))

    return DemoShowcaseConfig(
        title=str(raw["title"]),
        subtitle=str(raw.get("subtitle", "")),
        source_type=str(raw["source_type"]),
        source_dir=Path(raw["source_dir"]),
        out_dir=Path(raw["out_dir"]),
        models=models,
        clips=clips,
        seeds=seeds,
        default_model_key=(
            str(raw["default_model_key"]) if raw.get("default_model_key") else None
        ),
        audio_format=str(raw.get("audio_format", "mp3")).lower(),
        mp3_bitrate=str(raw.get("mp3_bitrate", DEFAULT_DEMO_BITRATE)),
        hidden=bool(raw.get("hidden", True)),
        gate4_accomp_delay_frames=int(
            raw.get("gate4_accomp_delay_frames", DEFAULT_GATE4_DELAY_FRAMES)
        ),
        about_paragraphs=about,
        write_nojekyll_parent=bool(raw.get("write_nojekyll_parent", True)),
    )


def recover_gate4_guitar_stem(
    mix_and_accomp_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    accomp_delay_frames: int = DEFAULT_GATE4_DELAY_FRAMES,
    guitar_weight: float = 0.7,
    accomp_weight: float = 0.9,
) -> np.ndarray:
    """Recover the exact 48 kHz stereo input guitar stem from >=2 Gate 4 `(G2_mix, G2)` pairs.

    `eval_gate4_musiccoca.py` constructs `mix = scale_i * (0.7 * g + 0.9 * shift(a_i, delay))`.
    Solving `m_0 = (s_0/s_k) * m_k + (0.9 * s_0) * a_0_shift - (0.9 * s_0) * a_k_shift`
    across multiple candidate models recovers exact per-model normalization scales `s_i`
    and yields the common guitar waveform `g` to within 16-bit quantization noise (`~-95 dB`),
    with median aggregation across models eliminating isolated PCM_16 clip impulses.
    """
    if len(mix_and_accomp_pairs) < 2:
        raise ValueError(
            "recover_gate4_guitar_stem requires at least 2 (mix, accomp) model pairs."
        )
    assert accomp_delay_frames >= 0
    delay_samples = int(accomp_delay_frames) * FRAME_SAMPLES

    shifted_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    min_len = min(min(m.shape[0], a.shape[0]) for m, a in mix_and_accomp_pairs)
    assert min_len > 0, "Empty audio array passed to recover_gate4_guitar_stem."
    for m, a in mix_and_accomp_pairs:
        assert m.ndim == 2 and m.shape[1] == TARGET_CHANNELS
        assert a.ndim == 2 and a.shape[1] == TARGET_CHANNELS
        if delay_samples > 0:
            a_s = np.concatenate(
                [np.zeros((delay_samples, TARGET_CHANNELS), dtype=np.float64), a.astype(np.float64)],
                axis=0,
            )[:min_len]
        else:
            a_s = a[:min_len].astype(np.float64)
        shifted_pairs.append((m[:min_len].astype(np.float64), a_s))

    m0, a0 = shifted_pairs[0]
    estimates: list[np.ndarray] = []
    for mk, ak in shifted_pairs[1:]:
        ok = (
            (np.abs(a0).ravel() < 0.99)
            & (np.abs(ak).ravel() < 0.99)
            & (np.abs(m0).ravel() < 0.99)
            & (np.abs(mk).ravel() < 0.99)
        )
        if int(np.sum(ok)) < 1000:
            ok = np.ones(m0.size, dtype=bool)
        design = np.column_stack([mk.ravel()[ok], a0.ravel()[ok], ak.ravel()[ok]])
        coef, _, _, _ = np.linalg.lstsq(design, m0.ravel()[ok], rcond=None)
        if abs(coef[0]) < 1e-6 or abs(coef[1]) < 1e-6:
            continue
        s0 = float(coef[1]) / float(accomp_weight)
        sk = s0 / float(coef[0])
        if not estimates:
            estimates.append((m0 / s0 - accomp_weight * a0) / guitar_weight)
        estimates.append((mk / sk - accomp_weight * ak) / guitar_weight)

    if not estimates:
        raise RuntimeError(
            "Could not solve valid mix scales for Gate 4 guitar recovery "
            "(all model accompaniments may be identical or silent)."
        )

    guitar = np.median(np.stack(estimates, axis=0), axis=0)
    peak = float(np.max(np.abs(guitar))) if guitar.size else 0.0
    if peak > 0.98:
        guitar = guitar * (0.98 / peak)
    return np.ascontiguousarray(guitar, dtype=np.float32)


def transcode_audio_for_web(
    src_wav: Path,
    dst_path: Path,
    *,
    audio_format: str = "mp3",
    mp3_bitrate: str = DEFAULT_DEMO_BITRATE,
) -> Path:
    """Convert a 48 kHz stereo PCM audio file into web-ready `.mp3` or `.wav`."""
    fmt = audio_format.lower()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "wav":
        audio, sr = read_audio_stereo_48k(src_wav)
        assert sr == TARGET_SAMPLE_RATE
        write_pcm_48k(dst_path, audio, subtype="PCM_16")
        return dst_path

    if fmt != "mp3":
        raise ValueError(f"Unsupported demo audio_format='{audio_format}'. Expected 'mp3' or 'wav'.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "ffmpeg is required to transcode demo audio to MP3. "
            "Install ffmpeg (`brew install ffmpeg`) or use `--audio-format wav`."
        )

    tmp_dst = dst_path.with_suffix(".tmp.mp3")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_wav),
        "-vn",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-c:a",
        "libmp3lame",
        "-b:a",
        str(mp3_bitrate),
        "-map_metadata",
        "-1",
        str(tmp_dst),
    ]
    subprocess.run(cmd, check=True)
    if not tmp_dst.exists() or tmp_dst.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced empty MP3 for {src_wav} -> {dst_path}")
    os.replace(tmp_dst, dst_path)
    return dst_path


def _write_array_for_web(
    audio_48k_stereo: np.ndarray,
    dst_path: Path,
    *,
    audio_format: str,
    mp3_bitrate: str,
) -> Path:
    """Write an in-memory 48 kHz stereo float32 array to `.mp3` or `.wav`."""
    if audio_format.lower() == "wav":
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_48k(dst_path, audio_48k_stereo, subtype="PCM_16")
        return dst_path
    with tempfile.TemporaryDirectory(prefix="mrt3_demo_") as td:
        tmp_wav = Path(td) / "source.wav"
        write_pcm_48k(tmp_wav, audio_48k_stereo, subtype="PCM_16")
        return transcode_audio_for_web(
            tmp_wav,
            dst_path,
            audio_format=audio_format,
            mp3_bitrate=mp3_bitrate,
        )


def _audio_duration_sec(path: Path) -> float:
    audio, sr = read_audio_stereo_48k(path)
    return round(float(audio.shape[0]) / float(sr), 2)


def _build_from_gate4(
    cfg: DemoShowcaseConfig,
    audio_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Collect and transcode assets from a Gate 4 `wavs/` directory."""
    wav_dir = cfg.source_dir / "wavs" if (cfg.source_dir / "wavs").is_dir() else cfg.source_dir
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"Gate 4 wavs directory not found: {wav_dir}")

    ext = "mp3" if cfg.audio_format == "mp3" else "wav"
    guitar_rel_by_clip: dict[str, str] = {}
    clip_payloads: list[dict[str, Any]] = []

    # Pass 1: Build full-band clips first so solo-role clips can share recovered guitar audio
    ordered_clips = sorted(
        enumerate(cfg.clips),
        key=lambda pair: (0 if pair[1].clip_type == "full_band" else 1, pair[0]),
    )
    ordered_results: dict[int, dict[str, Any]] = {}

    for orig_idx, clip in ordered_clips:
        clip_slug = slugify_name(clip.label)
        duration_sec = 0.0
        tracks: dict[str, dict[str, dict[str, str]]] = {}

        if clip.clip_type == "full_band":
            # Export per-model mix & band assets across seeds
            seed0 = cfg.seeds[0]
            recovery_pairs: list[tuple[np.ndarray, np.ndarray]] = []

            for seed in cfg.seeds:
                seed_key = str(seed)
                tracks[seed_key] = {}
                for model in cfg.models:
                    model_slug = slugify_name(model.key)
                    mix_src = wav_dir / f"{model.key}__G2_mix__{clip.clip_id}__s{seed}.wav"
                    band_src = wav_dir / f"{model.key}__G2__{clip.clip_id}__s{seed}.wav"
                    if not mix_src.is_file():
                        raise FileNotFoundError(f"Missing Gate 4 mix WAV: {mix_src}")
                    if not band_src.is_file():
                        raise FileNotFoundError(f"Missing Gate 4 band WAV: {band_src}")

                    if duration_sec == 0.0:
                        duration_sec = _audio_duration_sec(mix_src)

                    if seed == seed0 and clip.guitar_audio_path is None:
                        m_arr, _ = read_audio_stereo_48k(mix_src)
                        a_arr, _ = read_audio_stereo_48k(band_src)
                        recovery_pairs.append((m_arr, a_arr))

                    mix_name = f"{clip_slug}__{model_slug}__s{seed}__mix.{ext}"
                    band_name = f"{clip_slug}__{model_slug}__s{seed}__band.{ext}"
                    transcode_audio_for_web(
                        mix_src,
                        audio_dir / mix_name,
                        audio_format=cfg.audio_format,
                        mp3_bitrate=cfg.mp3_bitrate,
                    )
                    transcode_audio_for_web(
                        band_src,
                        audio_dir / band_name,
                        audio_format=cfg.audio_format,
                        mp3_bitrate=cfg.mp3_bitrate,
                    )
                    tracks[seed_key][model.key] = {
                        "mix": f"audio/{mix_name}",
                        "band": f"audio/{band_name}",
                    }

            # Guitar input audio (explicit path if provided, else algebraic multi-model recovery)
            guitar_name = f"{clip_slug}__guitar.{ext}"
            if clip.guitar_audio_path is not None:
                g_path = Path(clip.guitar_audio_path)
                g_arr, sr = read_audio_stereo_48k(g_path)
                target_n = int(round(duration_sec * sr))
                g_trim = g_arr[: min(g_arr.shape[0], target_n)]
                _write_array_for_web(
                    g_trim,
                    audio_dir / guitar_name,
                    audio_format=cfg.audio_format,
                    mp3_bitrate=cfg.mp3_bitrate,
                )
                guitar_rel = f"audio/{guitar_name}"
            elif len(recovery_pairs) >= 2:
                g_rec = recover_gate4_guitar_stem(
                    recovery_pairs,
                    accomp_delay_frames=cfg.gate4_accomp_delay_frames,
                )
                _write_array_for_web(
                    g_rec,
                    audio_dir / guitar_name,
                    audio_format=cfg.audio_format,
                    mp3_bitrate=cfg.mp3_bitrate,
                )
                guitar_rel = f"audio/{guitar_name}"
            else:
                guitar_rel = ""

            if guitar_rel:
                guitar_rel_by_clip[clip.clip_id] = guitar_rel

            ordered_results[orig_idx] = {
                "clip_id": clip.clip_id,
                "slug": clip_slug,
                "label": clip.label,
                "tag": clip.tag,
                "description": clip.description,
                "clip_type": "full_band",
                "role": clip.role,
                "duration_sec": duration_sec,
                "guitar_src": guitar_rel or None,
                "modes": (["mix", "band", "guitar"] if guitar_rel else ["mix", "band"]),
                "tracks": tracks,
            }

        elif clip.clip_type == "role":
            seed_key = str(cfg.seeds[0])
            tracks[seed_key] = {}
            for model in cfg.models:
                model_slug = slugify_name(model.key)
                # Support both old `MODEL__ROLE_drums__clip.wav` and seeded `...__s42.wav`
                cand_unseeded = wav_dir / f"{model.key}__{clip.clip_id}.wav"
                cand_seeded = wav_dir / f"{model.key}__{clip.clip_id}__s{cfg.seeds[0]}.wav"
                role_src = cand_unseeded if cand_unseeded.is_file() else cand_seeded
                if not role_src.is_file():
                    raise FileNotFoundError(
                        f"Missing Gate 4 role WAV: tried {cand_unseeded} and {cand_seeded}"
                    )
                if duration_sec == 0.0:
                    duration_sec = _audio_duration_sec(role_src)
                band_name = f"{clip_slug}__{model_slug}__band.{ext}"
                transcode_audio_for_web(
                    role_src,
                    audio_dir / band_name,
                    audio_format=cfg.audio_format,
                    mp3_bitrate=cfg.mp3_bitrate,
                )
                tracks[seed_key][model.key] = {"band": f"audio/{band_name}"}

            guitar_rel = ""
            if clip.guitar_audio_path is not None:
                g_arr, sr = read_audio_stereo_48k(Path(clip.guitar_audio_path))
                target_n = int(round(duration_sec * sr))
                guitar_name = f"{clip_slug}__guitar.{ext}"
                _write_array_for_web(
                    g_arr[: min(g_arr.shape[0], target_n)],
                    audio_dir / guitar_name,
                    audio_format=cfg.audio_format,
                    mp3_bitrate=cfg.mp3_bitrate,
                )
                guitar_rel = f"audio/{guitar_name}"
            elif clip.guitar_source_clip_id and clip.guitar_source_clip_id in guitar_rel_by_clip:
                guitar_rel = guitar_rel_by_clip[clip.guitar_source_clip_id]

            ordered_results[orig_idx] = {
                "clip_id": clip.clip_id,
                "slug": clip_slug,
                "label": clip.label,
                "tag": clip.tag,
                "description": clip.description,
                "clip_type": "role",
                "role": clip.role,
                "duration_sec": duration_sec,
                "guitar_src": guitar_rel or None,
                "modes": (["band", "guitar"] if guitar_rel else ["band"]),
                "tracks": tracks,
            }
        else:
            raise ValueError(f"Unknown clip_type '{clip.clip_type}' for clip '{clip.clip_id}'.")

    for i in range(len(cfg.clips)):
        clip_payloads.append(ordered_results[i])
    return clip_payloads, guitar_rel_by_clip


def _build_from_batch_eval(
    cfg: DemoShowcaseConfig,
    audio_dir: Path,
) -> list[dict[str, Any]]:
    """Collect and transcode assets from a `mrt3-eval` (`run_batch_eval`) directory."""
    manifest_path = cfg.source_dir / "eval_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"mrt3-eval manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("entries", [])
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in entries:
        # Index by both model_slug and model_label for ergonomic YAML specs
        by_key[(entry["clip_id"], entry["role"], entry["model_slug"])] = entry
        by_key[(entry["clip_id"], entry["role"], entry["model_label"])] = entry

    ext = "mp3" if cfg.audio_format == "mp3" else "wav"
    seed_key = str(cfg.seeds[0])
    clip_payloads: list[dict[str, Any]] = []

    for clip in cfg.clips:
        clip_slug = slugify_name(clip.label)
        duration_sec = 0.0
        guitar_rel: str | None = None
        tracks: dict[str, dict[str, dict[str, str]]] = {seed_key: {}}

        for model in cfg.models:
            entry = by_key.get((clip.clip_id, clip.role, model.key)) or by_key.get(
                (clip.clip_id, clip.role, slugify_name(model.key))
            )
            if entry is None:
                raise FileNotFoundError(
                    f"Missing batch_eval entry for clip='{clip.clip_id}', "
                    f"role='{clip.role}', model='{model.key}' in {manifest_path}"
                )
            model_slug = slugify_name(model.key)
            mix_src = cfg.source_dir / entry["mix_wav_rel"]
            band_src = cfg.source_dir / entry["accomp_wav_rel"]
            guitar_src = cfg.source_dir / entry["guitar_wav_rel"]

            if duration_sec == 0.0:
                duration_sec = round(float(entry.get("duration_sec", _audio_duration_sec(mix_src))), 2)

            if guitar_rel is None and guitar_src.is_file():
                guitar_name = f"{clip_slug}__guitar.{ext}"
                transcode_audio_for_web(
                    guitar_src,
                    audio_dir / guitar_name,
                    audio_format=cfg.audio_format,
                    mp3_bitrate=cfg.mp3_bitrate,
                )
                guitar_rel = f"audio/{guitar_name}"

            mix_name = f"{clip_slug}__{model_slug}__mix.{ext}"
            band_name = f"{clip_slug}__{model_slug}__band.{ext}"
            transcode_audio_for_web(
                mix_src,
                audio_dir / mix_name,
                audio_format=cfg.audio_format,
                mp3_bitrate=cfg.mp3_bitrate,
            )
            transcode_audio_for_web(
                band_src,
                audio_dir / band_name,
                audio_format=cfg.audio_format,
                mp3_bitrate=cfg.mp3_bitrate,
            )
            tracks[seed_key][model.key] = {
                "mix": f"audio/{mix_name}",
                "band": f"audio/{band_name}",
            }

        modes = ["mix", "band", "guitar"] if guitar_rel else ["mix", "band"]
        clip_payloads.append(
            {
                "clip_id": clip.clip_id,
                "slug": clip_slug,
                "label": clip.label,
                "tag": clip.tag,
                "description": clip.description,
                "clip_type": clip.clip_type,
                "role": clip.role,
                "duration_sec": duration_sec,
                "guitar_src": guitar_rel,
                "modes": modes,
                "tracks": tracks,
            }
        )

    return clip_payloads


_SHOWCASE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
__ROBOTS_META__<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --panel-alt: #1f2430;
    --border: #2c3344;
    --text: #e6ebf5;
    --muted: #93a0b8;
    --green: #2ecc71;
    --amber: #f5b041;
    --accent: #58a6ff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 22px 22px 52px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    font-size: 14px;
    line-height: 1.5;
    max-width: 1020px;
    margin-inline: auto;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
    margin-bottom: 18px;
  }
  .title-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  h1 { margin: 0; font-size: 21px; letter-spacing: -0.01em; }
  .subtitle { color: var(--muted); font-size: 13px; margin-top: 5px; max-width: 680px; }
  .draft-pill {
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, monospace;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid rgba(245, 176, 65, 0.45);
    color: #fcd34d;
    background: rgba(245, 176, 65, 0.08);
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 16px;
  }
  .section-title {
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; }
  button {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 13px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
    transition: border-color 0.12s ease, background-color 0.12s ease;
  }
  button:hover { border-color: var(--accent); }
  button.active {
    background: var(--accent);
    color: #09131f;
    border-color: var(--accent);
    font-weight: 700;
  }
  button.blind-on {
    background: var(--amber);
    color: #161108;
    border-color: var(--amber);
    font-weight: 700;
  }
  button.small { padding: 6px 11px; font-size: 12.5px; }
  .clip-tag {
    display: inline-block;
    margin-left: 6px;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.08);
    color: var(--muted);
  }
  button.active .clip-tag {
    background: rgba(9, 19, 31, 0.18);
    color: #09131f;
  }
  .clip-desc {
    margin-top: 10px;
    color: var(--muted);
    font-size: 12.5px;
  }
  .player-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 15px;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }
  .row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .now-title { font-size: 15.5px; font-weight: 600; }
  .now-desc { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; }
  .badge {
    font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, monospace;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: #131722;
    color: var(--text);
  }
  .badge.pass { border-color: rgba(46, 204, 113, 0.5); color: #7ef2ad; }
  .badge.warn { border-color: rgba(245, 176, 65, 0.5); color: #fcd34d; }
  .badge.accent { border-color: rgba(88, 166, 255, 0.55); color: #93c5fd; }
  .monitor-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .seg { display: flex; flex-wrap: wrap; gap: 6px; }
  audio { width: 100%; height: 42px; }
  .hint {
    color: var(--muted);
    font-size: 12px;
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
  }
  kbd {
    background: #10131b;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 11px;
    color: var(--text);
  }
  details.about {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
  }
  details.about summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--muted);
    font-size: 13px;
    list-style: none;
  }
  details.about summary::-webkit-details-marker { display: none; }
  details.about summary::before { content: "▸ "; color: var(--accent); }
  details.about[open] summary::before { content: "▾ "; }
  details.about .about-body {
    margin-top: 10px;
    color: var(--muted);
    font-size: 13px;
  }
  details.about .about-body p { margin: 0 0 8px; }
  details.about .about-body p:last-child { margin-bottom: 0; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<header>
  <div>
    <div class="title-row">
      <h1 id="pageTitle"></h1>
      <span id="draftPill" class="draft-pill hidden">Unlisted Preview</span>
    </div>
    <div class="subtitle" id="pageSubtitle"></div>
  </div>
  <div class="tabs">
    <button id="btnBlind">Blind Mode: OFF (B)</button>
    <button id="btnLoop" class="active">Loop: ON (L)</button>
    <button id="btnSeed" class="hidden"></button>
  </div>
</header>

<div class="card">
  <div class="section-title">
    <span>1. Choose Input Clip</span>
    <span id="clipMeta" class="badge"></span>
  </div>
  <div class="tabs" id="clipTabs"></div>
  <div class="clip-desc" id="clipDesc"></div>
</div>

<div class="card">
  <div class="section-title">
    <span>2. Switch Model (Preserves Exact Playback Position)</span>
  </div>
  <div class="tabs" id="modelTabs"></div>
  <div style="height: 12px"></div>
  <div class="player-box">
    <div class="row">
      <div>
        <div class="now-title" id="nowTitle">—</div>
        <div class="now-desc" id="nowDesc"></div>
      </div>
      <div class="badges" id="nowBadges"></div>
    </div>

    <div class="monitor-bar">
      <div class="seg" id="modeButtons"></div>
    </div>

    <audio id="audio" controls preload="auto"></audio>

    <div class="hint" id="hotkeyHint"></div>
  </div>
</div>

<details class="about hidden" id="aboutSection">
  <summary>How this works &amp; listening guide</summary>
  <div class="about-body" id="aboutBody"></div>
</details>

<script>
const SHOWCASE = __SHOWCASE_JSON__;

const MODE_LABELS = {
  mix: "Mix: Guitar + Band (M)",
  band: "Band Only — AI Output (A)",
  guitar: "Guitar Input Only (G)"
};

const defaultModelIdx = Math.max(
  0,
  SHOWCASE.models.findIndex(m => m.key === SHOWCASE.default_model_key)
);

let state = {
  clipIdx: 0,
  modelIdx: defaultModelIdx,
  mode: "mix",
  seedIdx: 0,
  loop: true,
  blind: false,
  blindOrder: SHOWCASE.models.map((_, i) => i)
};

const prefetchedUrls = new Set();

function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function letterFor(pos) {
  return String.fromCharCode(65 + pos);
}

function currentClip() {
  return SHOWCASE.clips[state.clipIdx];
}

function currentModel() {
  return SHOWCASE.models[state.modelIdx];
}

function currentSeedKey() {
  const clip = currentClip();
  const desired = String(SHOWCASE.seeds[state.seedIdx] ?? SHOWCASE.seeds[0]);
  if (clip.tracks[desired]) return desired;
  return Object.keys(clip.tracks)[0];
}

function ensureValidMode() {
  const clip = currentClip();
  if (!clip.modes.includes(state.mode)) {
    state.mode = clip.modes[0];
  }
}

function resolveAudioUrl() {
  const clip = currentClip();
  ensureValidMode();
  if (state.mode === "guitar") {
    return clip.guitar_src || "";
  }
  const seedKey = currentSeedKey();
  const model = currentModel();
  const modelEntry = (clip.tracks[seedKey] || {})[model.key] || {};
  return modelEntry[state.mode] || modelEntry.band || modelEntry.mix || "";
}

function warmCacheForCurrentClip() {
  if (window.location.protocol === "file:") return;
  const clip = currentClip();
  const seedKey = currentSeedKey();
  const urls = [];
  if (clip.guitar_src) urls.push(clip.guitar_src);
  const seedTracks = clip.tracks[seedKey] || {};
  Object.values(seedTracks).forEach(entry => {
    if (entry.mix) urls.push(entry.mix);
    if (entry.band) urls.push(entry.band);
  });
  urls.forEach(u => {
    if (!u || prefetchedUrls.has(u)) return;
    prefetchedUrls.add(u);
    fetch(u).catch(() => {});
  });
}

function renderStaticChrome() {
  document.getElementById("pageTitle").textContent = SHOWCASE.title;
  document.getElementById("pageSubtitle").textContent = SHOWCASE.subtitle;
  if (SHOWCASE.hidden) {
    document.getElementById("draftPill").classList.remove("hidden");
  }
  const nModels = SHOWCASE.models.length;
  const seedHint = SHOWCASE.seeds.length > 1 ? '<span><kbd>S</kbd> Toggle Seed</span>' : '';
  document.getElementById("hotkeyHint").innerHTML =
    `<span><kbd>Space</kbd> Play / Pause</span>` +
    `<span><kbd>1</kbd>–<kbd>${nModels}</kbd> Switch Model</span>` +
    `<span><kbd>M</kbd> Mix</span>` +
    `<span><kbd>A</kbd> Band Only</span>` +
    `<span><kbd>G</kbd> Guitar Input</span>` +
    `<span><kbd>L</kbd> Loop</span>` +
    `${seedHint}` +
    `<span><kbd>B</kbd> Blind A/B</span>` +
    `<span><kbd>J</kbd>/<kbd>K</kbd> Next/Prev Clip</span>`;

  if (SHOWCASE.about_paragraphs && SHOWCASE.about_paragraphs.length > 0) {
    const body = document.getElementById("aboutBody");
    body.innerHTML = "";
    SHOWCASE.about_paragraphs.forEach(text => {
      const p = document.createElement("p");
      p.textContent = text;
      body.appendChild(p);
    });
    document.getElementById("aboutSection").classList.remove("hidden");
  }
}

function renderControls() {
  const clip = currentClip();
  ensureValidMode();

  const clipTabs = document.getElementById("clipTabs");
  clipTabs.innerHTML = "";
  SHOWCASE.clips.forEach((c, i) => {
    const b = document.createElement("button");
    b.textContent = c.label;
    if (c.tag) {
      const tag = document.createElement("span");
      tag.className = "clip-tag";
      tag.textContent = c.tag;
      b.appendChild(tag);
    }
    if (i === state.clipIdx) b.classList.add("active");
    b.onclick = () => {
      state.clipIdx = i;
      renderControls();
      loadTrack(false);
    };
    clipTabs.appendChild(b);
  });

  document.getElementById("clipMeta").textContent =
    `${clip.role} · ${Number(clip.duration_sec).toFixed(1)}s`;
  document.getElementById("clipDesc").textContent = clip.description || "";

  const modelTabs = document.getElementById("modelTabs");
  modelTabs.innerHTML = "";
  const indices = state.blind ? state.blindOrder : SHOWCASE.models.map((_, i) => i);
  indices.forEach((mIdx, pos) => {
    const m = SHOWCASE.models[mIdx];
    const b = document.createElement("button");
    b.textContent = state.blind
      ? `${pos + 1}. Candidate ${letterFor(pos)}`
      : `${pos + 1}. ${m.label}`;
    if (mIdx === state.modelIdx) b.classList.add("active");
    b.onclick = () => {
      state.modelIdx = mIdx;
      renderControls();
      loadTrack(true);
    };
    modelTabs.appendChild(b);
  });

  const modeButtons = document.getElementById("modeButtons");
  modeButtons.innerHTML = "";
  clip.modes.forEach(mode => {
    const b = document.createElement("button");
    b.className = "small" + (state.mode === mode ? " active" : "");
    b.textContent = MODE_LABELS[mode] || mode;
    b.onclick = () => {
      state.mode = mode;
      renderControls();
      loadTrack(true);
    };
    modeButtons.appendChild(b);
  });

  const btnBlind = document.getElementById("btnBlind");
  btnBlind.textContent = state.blind
    ? "Blind Mode: ON — Reveal (B)"
    : "Blind Mode: OFF (B)";
  btnBlind.className = state.blind ? "blind-on" : "";

  const btnLoop = document.getElementById("btnLoop");
  btnLoop.textContent = `Loop: ${state.loop ? "ON" : "OFF"} (L)`;
  btnLoop.className = state.loop ? "active" : "";

  const btnSeed = document.getElementById("btnSeed");
  if (SHOWCASE.seeds.length > 1 && Object.keys(clip.tracks).length > 1) {
    btnSeed.classList.remove("hidden");
    btnSeed.textContent = `Seed: ${currentSeedKey()} (S)`;
  } else {
    btnSeed.classList.add("hidden");
  }
}

function loadTrack(preserveTime) {
  const audio = document.getElementById("audio");
  audio.loop = state.loop;
  const wasPlaying = !audio.paused && !audio.ended;
  const prevTime = preserveTime ? audio.currentTime : 0;

  const clip = currentClip();
  const model = currentModel();
  const pos = state.blindOrder.indexOf(state.modelIdx);
  const displayName = state.mode === "guitar"
    ? "Isolated Guitar Input (Fed to All Models)"
    : (state.blind ? `Candidate ${letterFor(pos)}` : model.label);

  const modeShort =
    state.mode === "mix" ? "Guitar + Band"
    : state.mode === "band" ? "Band Only"
    : "Guitar Input";
  const seedSuffix = (SHOWCASE.seeds.length > 1 && Object.keys(clip.tracks).length > 1 && state.mode !== "guitar")
    ? ` · seed ${currentSeedKey()}`
    : "";

  document.getElementById("nowTitle").textContent = `${clip.label} — ${displayName}`;
  document.getElementById("nowDesc").textContent =
    state.mode === "guitar"
      ? "Dry isolated electric guitar input only — switch back to Mix or Band Only to hear the AI rhythm section."
      : (state.blind
          ? `${modeShort}${seedSuffix} · Blind mode active (press B to reveal)`
          : `${modeShort}${seedSuffix}${model.short_desc ? " · " + model.short_desc : ""}`);

  const badgesEl = document.getElementById("nowBadges");
  badgesEl.innerHTML = "";
  if (!state.blind && state.mode !== "guitar" && model.badges) {
    model.badges.forEach(b => {
      const s = document.createElement("span");
      s.className = `badge ${b.tone || ""}`.trim();
      s.textContent = b.text;
      badgesEl.appendChild(s);
    });
  }

  const nextUrl = resolveAudioUrl();
  if (audio.getAttribute("data-src") !== nextUrl) {
    audio.setAttribute("data-src", nextUrl);
    audio.src = nextUrl;
    audio.load();
    audio.onloadedmetadata = () => {
      if (preserveTime && prevTime > 0 && prevTime < (audio.duration || Infinity) - 0.1) {
        audio.currentTime = prevTime;
      }
      if (wasPlaying) {
        audio.play().catch(() => {});
      }
    };
  }
  warmCacheForCurrentClip();
}

document.getElementById("btnBlind").onclick = () => {
  state.blind = !state.blind;
  if (state.blind) {
    state.blindOrder = shuffle(SHOWCASE.models.map((_, i) => i));
  }
  renderControls();
  loadTrack(true);
};

document.getElementById("btnLoop").onclick = () => {
  state.loop = !state.loop;
  document.getElementById("audio").loop = state.loop;
  renderControls();
};

document.getElementById("btnSeed").onclick = () => {
  if (SHOWCASE.seeds.length <= 1) return;
  state.seedIdx = (state.seedIdx + 1) % SHOWCASE.seeds.length;
  renderControls();
  loadTrack(false);
};

document.addEventListener("keydown", ev => {
  if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
  const audio = document.getElementById("audio");
  const clip = currentClip();
  if (ev.code === "Space") {
    ev.preventDefault();
    audio.paused ? audio.play().catch(() => {}) : audio.pause();
  } else if (ev.code === "KeyB") {
    document.getElementById("btnBlind").click();
  } else if (ev.code === "KeyL") {
    document.getElementById("btnLoop").click();
  } else if (ev.code === "KeyS" && SHOWCASE.seeds.length > 1) {
    document.getElementById("btnSeed").click();
  } else if (ev.code === "KeyM" && clip.modes.includes("mix")) {
    state.mode = "mix"; renderControls(); loadTrack(true);
  } else if (ev.code === "KeyA" && clip.modes.includes("band")) {
    state.mode = "band"; renderControls(); loadTrack(true);
  } else if (ev.code === "KeyG" && clip.modes.includes("guitar")) {
    state.mode = "guitar"; renderControls(); loadTrack(true);
  } else if (ev.code === "KeyJ") {
    state.clipIdx = (state.clipIdx + 1) % SHOWCASE.clips.length;
    renderControls(); loadTrack(false);
  } else if (ev.code === "KeyK") {
    state.clipIdx = (state.clipIdx - 1 + SHOWCASE.clips.length) % SHOWCASE.clips.length;
    renderControls(); loadTrack(false);
  } else if (ev.key >= "1" && ev.key <= "9") {
    const pos = parseInt(ev.key, 10) - 1;
    const indices = state.blind ? state.blindOrder : SHOWCASE.models.map((_, i) => i);
    if (pos < indices.length) {
      state.modelIdx = indices[pos];
      renderControls();
      loadTrack(true);
    }
  }
});

renderStaticChrome();
renderControls();
loadTrack(false);
</script>
</body>
</html>
"""


def build_demo_showcase(cfg: DemoShowcaseConfig) -> dict[str, Any]:
    """Build a static GitHub Pages showcase directory (`index.html`, `manifest.json`, `audio/`)."""
    if not cfg.models:
        raise ValueError("DemoShowcaseConfig requires at least one model.")
    if not cfg.clips:
        raise ValueError("DemoShowcaseConfig requires at least one clip.")

    out_dir = Path(cfg.out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale generated audio files from previous builds so git stays clean
    for old in audio_dir.glob("*"):
        if old.is_file() and old.suffix.lower() in {".mp3", ".wav"}:
            old.unlink()

    if cfg.source_type == "gate4":
        clip_payloads, _ = _build_from_gate4(cfg, audio_dir)
    elif cfg.source_type == "batch_eval":
        clip_payloads = _build_from_batch_eval(cfg, audio_dir)
    else:
        raise ValueError(
            f"Unsupported source_type='{cfg.source_type}'. Expected 'gate4' or 'batch_eval'."
        )

    default_key = cfg.default_model_key or cfg.models[-1].key
    if default_key not in {m.key for m in cfg.models}:
        default_key = cfg.models[-1].key

    manifest: dict[str, Any] = {
        "title": cfg.title,
        "subtitle": cfg.subtitle,
        "hidden": cfg.hidden,
        "audio_format": cfg.audio_format,
        "seeds": list(cfg.seeds),
        "default_model_key": default_key,
        "about_paragraphs": list(cfg.about_paragraphs),
        "models": [
            {
                "key": m.key,
                "label": m.label,
                "short_desc": m.short_desc,
                "badges": [asdict(b) for b in m.badges],
            }
            for m in cfg.models
        ],
        "clips": clip_payloads,
    }

    manifest_path = out_dir / "manifest.json"
    tmp_manifest = out_dir / "manifest.tmp.json"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    robots_meta = (
        '<meta name="robots" content="noindex, nofollow, noarchive" />\n'
        if cfg.hidden
        else ""
    )
    escaped_title = (
        cfg.title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    # Prevent accidental `</script>` closing tags inside embedded JSON
    safe_json = json.dumps(manifest).replace("</", "<\\/")
    html = (
        _SHOWCASE_HTML_TEMPLATE.replace("__ROBOTS_META__", robots_meta)
        .replace("__PAGE_TITLE__", escaped_title)
        .replace("__SHOWCASE_JSON__", safe_json)
    )
    html_path = out_dir / "index.html"
    tmp_html = out_dir / "index.tmp.html"
    tmp_html.write_text(html, encoding="utf-8")
    os.replace(tmp_html, html_path)

    if cfg.write_nojekyll_parent and out_dir.parent.name == "docs":
        nojekyll = out_dir.parent / ".nojekyll"
        if not nojekyll.exists():
            nojekyll.write_text("", encoding="utf-8")

    audio_files = sorted(audio_dir.glob(f"*.{cfg.audio_format}"))
    total_bytes = sum(p.stat().st_size for p in audio_files)
    return {
        "out_dir": str(out_dir),
        "index_html": str(html_path),
        "manifest_json": str(manifest_path),
        "num_models": len(cfg.models),
        "num_clips": len(clip_payloads),
        "num_audio_files": len(audio_files),
        "total_audio_mb": round(total_bytes / (1024 * 1024), 2),
        "hidden": cfg.hidden,
    }
