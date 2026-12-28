#!/usr/bin/env python3
"""Export curated Goose Accomp-Only prompts & glide ramps to Hello A2A user presets.

Writes native Hello A2A `<preset_id>.json` files into:
    ~/Documents/Magenta/magenta-rt-v3/a2a_presets/
and ladder/glide manifests into:
    ~/Documents/Magenta/magenta-rt-v3/a2a_presets/ladders/<ladder_id>.json

Hello A2A's `HelloA2aController.mm` only scans top-level `*.json` files inside
`a2a_presets/`, so ladder manifests in `ladders/` remain invisible to Hello A2A
while being discovered automatically by `com.mrt3goose:mrt-core`'s `PresetStore`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k
from mrt3_goose.export.mlx_bench_core import load_stem_window

logger = logging.getLogger(__name__)

DEFAULT_PRESETS_DIR = Path.home() / "Documents" / "Magenta" / "magenta-rt-v3" / "a2a_presets"
DEFAULT_CONFIG_PATH = Path("configs/a2a_preset_packs.yaml")
VALID_ROLES = ("bass", "drums", "other")
NUM_MUSICCOCA_TOKENS = 12
MUSICCOCA_VOCAB_SIZE = 1024
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


class StyleEncoder(Protocol):
    """Minimal protocol satisfied by `magenta_rt.musiccoca.MusicCoCa` and test doubles."""

    def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
        """Encode 48 kHz stereo float32 audio into a 1-D MusicCoCa style embedding."""
        ...

    def tokenize(self, embedding: np.ndarray) -> list[int]:
        """Quantize a MusicCoCa embedding into 12 raw RVQ token IDs in `[0, 1023]`."""
        ...


class LiveMusicCoCaEncoder:
    """Standalone MusicCoCa wrapper (loads only MusicCoCa, not the 2.3B LM)."""

    def __init__(self) -> None:
        from magenta_rt import audio as mrt_audio
        from magenta_rt.mlx import musiccoca

        self._mrt_audio = mrt_audio
        self._model = musiccoca.MusicCoCa()

    def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
        assert wav_48k.ndim == 2 and wav_48k.shape[1] == 2, (
            f"Expected stereo (N, 2) audio, got {wav_48k.shape}"
        )
        emb = self._model.embed(
            self._mrt_audio.Waveform(
                np.ascontiguousarray(wav_48k, dtype=np.float32), TARGET_SAMPLE_RATE
            ),
            pool_across_time=True,
            use_mapper=False,
            seed=0,
        )
        assert not isinstance(emb, list)
        return np.asarray(emb, dtype=np.float32).reshape(-1)

    def tokenize(self, embedding: np.ndarray) -> list[int]:
        raw = self._model.tokenize(np.asarray(embedding, dtype=np.float32)).tolist()
        return validate_tokens(raw)


def validate_preset_id(preset_id: str) -> str:
    """Verify preset ID is safe for Hello A2A (`dirForPresetId:` rejects `/` and leading `.`)."""
    assert SAFE_ID_RE.match(preset_id), (
        f"Invalid preset ID {preset_id!r}: must match {SAFE_ID_RE.pattern}"
    )
    return preset_id


def validate_roles(roles: list[str]) -> list[str]:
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


def sample_piecewise_glide(
    rung_embeddings: list[np.ndarray],
    encoder: StyleEncoder,
    *,
    num_steps: int,
    compare_k: int = 4,
) -> list[list[int]]:
    """Sample smooth SLERP stepping stones across a sequence of rung embeddings.

    Probes a fine grid along the piecewise embedding path, deduplicates adjacent
    states that share identical coarse (`compare_k`) tokens, and resamples evenly
    to at most `num_steps` stepping stones (always preserving the start and end).
    """
    assert len(rung_embeddings) >= 2, "Need at least 2 rungs to build a glide ramp"
    assert num_steps >= 2, f"num_steps must be >= 2, got {num_steps}"

    probe_count = max(65, num_steps * 6)
    segments = len(rung_embeddings) - 1
    unique_steps: list[list[int]] = []
    for i in range(probe_count):
        pos = (i / (probe_count - 1)) * segments
        seg_idx = min(int(pos), segments - 1)
        local_alpha = pos - seg_idx
        emb = slerp_unit(rung_embeddings[seg_idx], rung_embeddings[seg_idx + 1], local_alpha)
        toks = validate_tokens(encoder.tokenize(emb))
        if not unique_steps or unique_steps[-1][:compare_k] != toks[:compare_k]:
            unique_steps.append(toks)

    # Always ensure exact final endpoint is last
    end_toks = validate_tokens(encoder.tokenize(rung_embeddings[-1]))
    if unique_steps[-1][:compare_k] != end_toks[:compare_k]:
        unique_steps.append(end_toks)
    else:
        unique_steps[-1] = end_toks

    if len(unique_steps) <= num_steps:
        return unique_steps

    # Evenly subsample preserving index 0 and index -1
    indices = np.round(np.linspace(0, len(unique_steps) - 1, num_steps)).astype(int)
    dedup_idx: list[int] = []
    for idx in indices.tolist():
        if not dedup_idx or dedup_idx[-1] != idx:
            dedup_idx.append(idx)
    return [unique_steps[i] for i in dedup_idx]


def load_rung_audio(
    rung: dict[str, Any], *, default_window_sec: float, repo_root: Path
) -> np.ndarray:
    """Load 48 kHz stereo Accomp-Only audio for a rung (from slice_dir or wav_path)."""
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
        peak = float(np.max(np.abs(seg)))
        if peak > 0.95:
            seg = seg * (0.95 / peak)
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
    )


def build_preset_payload(
    title: str, tokens: list[int], roles: list[str], created: float
) -> dict[str, Any]:
    """Build Hello A2A native `<id>.json` payload matching `HelloA2aController.mm`."""
    return {
        "title": title,
        "tokens": validate_tokens(tokens),
        "roles": validate_roles(roles),
        "created": round(float(created), 3),
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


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
    """Encode configured Goose ladders + glide ramps and write Hello A2A presets & manifests."""
    default_roles = validate_roles(list(config.get("default_roles", VALID_ROLES)))
    default_window_sec = float(config.get("default_window_sec", 10.0))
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
                payload = build_preset_payload(
                    title=str(rung_cfg["title"]),
                    tokens=toks,
                    roles=rung_roles,
                    created=base_ts + tick,
                )
                tick += 1
                written_presets[preset_id] = payload
                if not dry_run:
                    _atomic_write_json(out_dir / f"{preset_id}.json", payload)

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
            stone_tokens = sample_piecewise_glide(
                rung_embeddings, encoder, num_steps=requested_steps
            )
            for idx, toks in enumerate(stone_tokens):
                stone_id = validate_preset_id(f"glide_{ladder_id}_s{idx:02d}")
                payload = build_preset_payload(
                    title=f"[Glide] {ladder_title} ({idx + 1}/{len(stone_tokens)})",
                    tokens=toks,
                    roles=ladder_roles,
                    created=base_ts + tick,
                )
                tick += 1
                written_presets[stone_id] = payload
                glide_ids.append(stone_id)
                if not dry_run:
                    _atomic_write_json(out_dir / f"{stone_id}.json", payload)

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
            _atomic_write_json(ladders_dir / f"{ladder_id}.json", manifest)

    return {
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "preset_count": len(written_presets),
        "ladder_count": len(written_ladders),
        "presets": list(written_presets.keys()),
        "ladders": {k: len(v["glideSteps"]) for k, v in written_ladders.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export curated Goose Accomp-Only ladders & glide ramps to Hello A2A presets."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PRESETS_DIR)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--glide-steps", type=int, default=None)
    parser.add_argument(
        "--no-glide", action="store_true", help="Skip generating glide_* stepping stones."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Encode and validate without writing files."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    encoder = LiveMusicCoCaEncoder()
    summary = export_preset_packs(
        config,
        out_dir=args.out_dir,
        encoder=encoder,
        repo_root=args.repo_root,
        glide_steps_override=args.glide_steps,
        no_glide=args.no_glide,
        dry_run=args.dry_run,
    )
    elapsed = time.perf_counter() - t0
    logger.info(
        "Export complete in %.1fs: %d presets across %d ladders (dry_run=%s) -> %s",
        elapsed,
        summary["preset_count"],
        summary["ladder_count"],
        summary["dry_run"],
        summary["out_dir"],
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
