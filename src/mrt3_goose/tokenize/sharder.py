"""Offline pre-tokenization sharder producing compact `.npz` shards from 48 kHz slices.

Consumes curated 48 kHz stereo slice directories (`drums.wav`, `bass.wav`, `guitar.wav`,
`other.wav`), linearly sums all 7 MRT3 A2A role mixes at exact sample-count parity, runs
frozen SpectroStream + MusicCoCa once, and stores compact `uint16` `.npz` shards with
`--dry-run`, resumable skipping, and explicit processed duration / throughput logging.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.audio import (
    TARGET_SAMPLE_RATE,
    read_strict_48k_stereo,
    verify_stems_on_disk,
)
from mrt3_goose.config import TokenizeConfig
from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    FRAME_RATE_HZ,
    FRAME_SAMPLES,
    INPUT_RVQ_LEVELS,
    ROLE_SHARD_KEYS,
    ROLE_STEM_COMPONENTS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
)
from mrt3_goose.tokenize.codecs import (
    SpectroStreamEncoderProtocol,
    StyleEncoderProtocol,
)

logger = logging.getLogger(__name__)

REQUIRED_SLICE_STEMS: tuple[str, ...] = ("drums", "bass", "guitar", "other")
_PITCH_SUFFIX_RE = re.compile(r"__p[+-]\d+(?:d\d+)?$")


@dataclass(frozen=True)
class SliceCandidate:
    """One curated slice directory paired with optional QA & audit metadata."""

    slice_id: str
    slice_dir: Path
    track_id: str
    energy_state: str
    bucket: str
    audit_decision: str | None
    qa_metrics: dict[str, Any]


@dataclass(frozen=True)
class ShardRecord:
    """Summary metadata for a written or skipped `.npz` token shard."""

    slice_id: str
    track_id: str
    shard_path: str
    status: str  # "tokenized" | "skipped" | "dry_run"
    energy_state: str
    bucket: str
    num_samples: int
    num_frames: int
    aligned_frames: int
    duration_sec: float
    num_style_windows: int
    elapsed_sec: float


@dataclass(frozen=True)
class TokenShard:
    """In-memory view of a pre-tokenized `.npz` slice shard."""

    slice_id: str
    guitar_tokens: np.ndarray  # (L, 8) int32
    role_tokens: dict[str, np.ndarray]  # role_name -> (L, 12) int32
    style_tokens: np.ndarray  # (W, 12) int32
    style_hop_frames: int
    lookahead_frames: int
    metadata: dict[str, Any]


def discover_slice_dirs(inputs: Sequence[Path]) -> list[Path]:
    """Discover slice directories containing `drums.wav`, `bass.wav`, `guitar.wav`, `other.wav`."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Slice path does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Expected a directory of slice stems, got file: {path}")
        if all((path / f"{stem}.wav").exists() for stem in REQUIRED_SLICE_STEMS):
            rp = path.resolve()
            if rp not in seen:
                seen.add(rp)
                dirs.append(path)
        else:
            for marker in sorted(path.rglob("guitar.wav")):
                cand = marker.parent
                if all((cand / f"{stem}.wav").exists() for stem in REQUIRED_SLICE_STEMS):
                    rc = cand.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        dirs.append(cand)
    return dirs


def _load_qa_manifest(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    slices = raw.get("slices", []) if isinstance(raw, dict) else raw
    result: dict[str, dict[str, Any]] = {}
    for item in slices:
        if isinstance(item, dict) and "slice_id" in item:
            result[str(item["slice_id"])] = item
    return result


def _load_audit_decisions(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("decisions", []) if isinstance(raw, dict) else raw
    result: dict[str, str] = {}
    for item in items:
        if isinstance(item, dict) and item.get("slice_id") and item.get("decision"):
            result[str(item["slice_id"])] = str(item["decision"])
    return result


def select_slice_candidates(
    slice_inputs: Sequence[Path],
    cfg: TokenizeConfig,
    *,
    qa_manifest_path: Path | None = None,
    audit_decisions_path: Path | None = None,
) -> tuple[list[SliceCandidate], list[tuple[str, str]]]:
    """Filter discovered slice directories using optional QA manifest and audit decisions.

    Decision precedence:
      1. Explicit audit decision (`audit_decisions.json`) overrides QA bucket:
         keep iff `decision in cfg.include_audit_decisions`.
      2. Otherwise, if `qa_manifest.json` is supplied, keep iff `bucket in cfg.include_buckets`.
      3. If neither file is supplied, keep all discovered slice directories.
    """
    dirs = discover_slice_dirs(slice_inputs)
    qa_map = _load_qa_manifest(qa_manifest_path)
    dec_map = _load_audit_decisions(audit_decisions_path)

    selected: list[SliceCandidate] = []
    excluded: list[tuple[str, str]] = []

    for sdir in dirs:
        slice_id = sdir.name
        qa_info = qa_map.get(slice_id, {})
        bucket = str(qa_info.get("bucket", "unscored"))
        parent_slice_id = _PITCH_SUFFIX_RE.sub("", slice_id)
        decision = dec_map.get(slice_id)
        if decision is None and parent_slice_id != slice_id:
            decision = dec_map.get(parent_slice_id)

        if decision is not None:
            if decision not in cfg.include_audit_decisions:
                excluded.append((slice_id, f"audit_decision={decision}"))
                continue
        elif qa_manifest_path is not None:
            if slice_id not in qa_map:
                excluded.append((slice_id, "missing_from_qa_manifest"))
                continue
            if bucket not in cfg.include_buckets:
                excluded.append((slice_id, f"qa_bucket={bucket}"))
                continue

        track_id = str(qa_info.get("track_id", slice_id.rsplit("__s", 1)[0]))
        energy_state = str(qa_info.get("energy_state", "unknown"))
        selected.append(
            SliceCandidate(
                slice_id=slice_id,
                slice_dir=sdir,
                track_id=track_id,
                energy_state=energy_state,
                bucket=bucket,
                audit_decision=decision,
                qa_metrics=dict(qa_info),
            )
        )
    return selected, excluded


def mix_role_stems(
    stems: Mapping[str, np.ndarray],
    role_name: str,
    *,
    other_gain_db: float = 0.0,
    mix_attenuation_db: float = 0.0,
) -> np.ndarray:
    """Linearly sum canonical 48 kHz stereo stems for a given MRT3 A2A role.

    Strictly preserves exact sample-count parity and avoids any independent timing
    edits or destructive post-DSP (AGENTS.md Rules 3.3, 3.4, 3.6). When
    `other_gain_db != 0.0` or `mix_attenuation_db != 0.0`, applies uniform linear gains
    across every role (never per-role/per-slice peak rescaling) and fails loudly if the
    boosted mix clips above `0.999` so all roles remain level-consistent.
    """
    if role_name not in ROLE_STEM_COMPONENTS:
        raise ValueError(f"Unknown role '{role_name}'.")
    components = ROLE_STEM_COMPONENTS[role_name]
    ref_shape = stems[components[0]].shape
    acc = np.zeros(ref_shape, dtype=np.float64)
    other_scale = 10.0 ** (float(other_gain_db) / 20.0) if other_gain_db != 0.0 else 1.0
    mix_scale = 10.0 ** (-float(mix_attenuation_db) / 20.0) if mix_attenuation_db != 0.0 else 1.0
    for comp in components:
        arr = stems[comp]
        assert arr.shape == ref_shape, (
            f"Parity violation in role '{role_name}': stem '{comp}' has shape {arr.shape}, "
            f"expected {ref_shape}."
        )
        if comp == "other" and other_scale != 1.0:
            acc += arr.astype(np.float64) * other_scale
        else:
            acc += arr.astype(np.float64)
    if mix_scale != 1.0:
        acc *= mix_scale
    if (other_scale != 1.0 or mix_scale != 1.0) and acc.size:
        peak = float(np.max(np.abs(acc)))
        if peak > 0.999:
            need_db = float(20.0 * np.log10(peak / 0.98))
            raise ValueError(
                f"Role '{role_name}' clipped at peak={peak:.4f} with "
                f"other_gain_db={other_gain_db}, mix_attenuation_db={mix_attenuation_db}. "
                f"Re-run with a uniform --mix-attenuation-db >= {mix_attenuation_db + need_db:.2f} "
                "so all roles share one consistent level."
            )
    mixed = np.ascontiguousarray(acc, dtype=np.float32)
    assert np.isfinite(mixed).all(), f"Non-finite values produced while mixing role '{role_name}'."
    return mixed


def verify_existing_shard(
    shard_path: Path,
    *,
    expected_roles: Sequence[str],
    expected_frames: int,
    expected_other_gain_db: float | None = None,
    expected_mix_attenuation_db: float | None = None,
    expected_lookahead_frames: int | None = None,
    expected_style_hop_frames: int | None = None,
) -> tuple[bool, str, int]:
    """Verify an existing `.npz` shard has all required keys, shapes, bounds, and gain settings."""
    if not shard_path.exists():
        return False, "missing", 0
    try:
        with np.load(shard_path, allow_pickle=False) as data:
            keys = set(data.files)
            required = {
                "guitar_tokens",
                "style_tokens",
                "style_hop_frames",
                "lookahead_frames",
                "metadata_json",
                *(ROLE_SHARD_KEYS[r] for r in expected_roles),
            }
            missing = required - keys
            if missing:
                return False, f"missing keys {sorted(missing)}", 0

            meta = json.loads(str(np.asarray(data["metadata_json"]).item()))
            if expected_other_gain_db is not None:
                got_og = float(meta.get("other_gain_db", 0.0))
                if abs(got_og - float(expected_other_gain_db)) > 1e-6:
                    return (
                        False,
                        f"gain mismatch: shard other_gain_db={got_og} != "
                        f"requested {expected_other_gain_db}",
                        0,
                    )
            if expected_mix_attenuation_db is not None:
                got_ma = float(meta.get("mix_attenuation_db", 0.0))
                if abs(got_ma - float(expected_mix_attenuation_db)) > 1e-6:
                    return (
                        False,
                        f"gain mismatch: shard mix_attenuation_db={got_ma} != "
                        f"requested {expected_mix_attenuation_db}",
                        0,
                    )
            if expected_lookahead_frames is not None:
                got_la = int(np.asarray(data["lookahead_frames"]).item())
                if got_la != int(expected_lookahead_frames):
                    return (
                        False,
                        f"alignment mismatch: shard lookahead_frames={got_la} != "
                        f"requested {expected_lookahead_frames}",
                        0,
                    )
            if expected_style_hop_frames is not None:
                got_sh = int(np.asarray(data["style_hop_frames"]).item())
                if got_sh != int(expected_style_hop_frames):
                    return (
                        False,
                        f"alignment mismatch: shard style_hop_frames={got_sh} != "
                        f"requested {expected_style_hop_frames}",
                        0,
                    )

            guitar = data["guitar_tokens"]
            if guitar.shape != (expected_frames, INPUT_RVQ_LEVELS):
                return (
                    False,
                    f"guitar_tokens shape {guitar.shape} != "
                    f"({expected_frames}, {INPUT_RVQ_LEVELS})",
                    0,
                )
            if int(guitar.max()) >= CODEBOOK_SIZE:
                return False, "guitar_tokens out of codebook range", 0

            for role in expected_roles:
                rkey = ROLE_SHARD_KEYS[role]
                arr = data[rkey]
                if arr.shape != (expected_frames, TARGET_RVQ_LEVELS):
                    return (
                        False,
                        f"{rkey} shape {arr.shape} != ({expected_frames}, {TARGET_RVQ_LEVELS})",
                        0,
                    )
                if int(arr.max()) >= CODEBOOK_SIZE:
                    return False, f"{rkey} out of codebook range", 0

            style = data["style_tokens"]
            if style.ndim != 2 or style.shape[0] < 1 or style.shape[1] != STYLE_RVQ_LEVELS:
                return False, f"invalid style_tokens shape {style.shape}", 0
            if int(style.max()) >= CODEBOOK_SIZE:
                return False, "style_tokens out of codebook range", 0

            return True, "ok", int(style.shape[0])
    except Exception as exc:
        return False, f"corrupt shard ({exc})", 0


def load_token_shard(shard_path: Path) -> TokenShard:
    """Load a pre-tokenized `.npz` shard into a validated `TokenShard`."""
    path = Path(shard_path)
    with np.load(path, allow_pickle=False) as data:
        guitar = np.asarray(data["guitar_tokens"], dtype=np.int32)
        style = np.asarray(data["style_tokens"], dtype=np.int32)
        style_hop_frames = int(np.asarray(data["style_hop_frames"]).item())
        lookahead_frames = int(np.asarray(data["lookahead_frames"]).item())
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))

        role_tokens: dict[str, np.ndarray] = {}
        for role_name, shard_key in ROLE_SHARD_KEYS.items():
            if shard_key in data.files:
                arr = np.asarray(data[shard_key], dtype=np.int32)
                assert arr.shape == (guitar.shape[0], TARGET_RVQ_LEVELS), (
                    f"{path}: {shard_key} shape {arr.shape} != "
                    f"({guitar.shape[0]}, {TARGET_RVQ_LEVELS})"
                )
                role_tokens[role_name] = arr

    assert guitar.ndim == 2 and guitar.shape[1] == INPUT_RVQ_LEVELS, guitar.shape
    assert style.ndim == 2 and style.shape[1] == STYLE_RVQ_LEVELS, style.shape
    assert role_tokens, f"Shard {path} contains no role token arrays."
    return TokenShard(
        slice_id=str(metadata.get("slice_id", path.stem)),
        guitar_tokens=guitar,
        role_tokens=role_tokens,
        style_tokens=style,
        style_hop_frames=style_hop_frames,
        lookahead_frames=lookahead_frames,
        metadata=metadata,
    )


def _save_npz_atomic(out_path: Path, arrays: Mapping[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.npz")
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def shard_slices(
    slice_inputs: Sequence[Path],
    out_dir: Path,
    cfg: TokenizeConfig,
    *,
    spectrostream_encoder: SpectroStreamEncoderProtocol | None,
    style_encoder: StyleEncoderProtocol | None,
    qa_manifest_path: Path | None = None,
    audit_decisions_path: Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> tuple[list[ShardRecord], Path | None]:
    """Pre-tokenize curated 48 kHz stereo slices into compact `.npz` shards.

    Supports `--dry-run`, resumable skipping of already-valid shards, and explicit
    logging of processed audio duration and elapsed time (AGENTS.md Section 7).
    """
    candidates, excluded = select_slice_candidates(
        slice_inputs,
        cfg,
        qa_manifest_path=qa_manifest_path,
        audit_decisions_path=audit_decisions_path,
    )
    if excluded:
        logger.info("Filtered out %d slices via QA/audit rules.", len(excluded))
        for sid, reason in excluded:
            logger.debug("  excluded %s (%s)", sid, reason)

    if not candidates:
        raise FileNotFoundError(
            "No eligible 48 kHz stereo slice directories selected for tokenization."
        )

    out_dir = Path(out_dir)
    style_hop_frames = int(round(cfg.style_hop_sec * FRAME_RATE_HZ))
    assert style_hop_frames > 0

    records: list[ShardRecord] = []
    t_total_start = time.perf_counter()
    total_audio_sec = 0.0
    processed_audio_sec = 0.0

    for idx, cand in enumerate(candidates, start=1):
        stem_paths = {name: cand.slice_dir / f"{name}.wav" for name in REQUIRED_SLICE_STEMS}
        ok, num_samples, reason = verify_stems_on_disk(
            stem_paths, expected_sr=TARGET_SAMPLE_RATE
        )
        if not ok:
            raise ValueError(f"Slice '{cand.slice_id}' failed 48 kHz parity check: {reason}")

        num_frames = num_samples // FRAME_SAMPLES
        aligned_frames = num_frames - 2 * cfg.trim_edge_frames - cfg.lookahead_frames
        if aligned_frames <= 0:
            raise ValueError(
                f"Slice '{cand.slice_id}' is too short ({num_frames} frames) for "
                f"trim_edge_frames={cfg.trim_edge_frames} and lookahead={cfg.lookahead_frames}."
            )

        duration_sec = num_samples / float(TARGET_SAMPLE_RATE)
        total_audio_sec += duration_sec
        shard_path = out_dir / f"{cand.slice_id}.npz"

        if not overwrite:
            valid, verify_reason, existing_style_wins = verify_existing_shard(
                shard_path,
                expected_roles=cfg.roles,
                expected_frames=num_frames,
                expected_other_gain_db=cfg.other_gain_db,
                expected_mix_attenuation_db=cfg.mix_attenuation_db,
                expected_lookahead_frames=cfg.lookahead_frames,
                expected_style_hop_frames=style_hop_frames,
            )
            if not valid and (
                verify_reason.startswith("gain mismatch")
                or verify_reason.startswith("alignment mismatch")
            ):
                kind = (
                    "mix settings"
                    if verify_reason.startswith("gain mismatch")
                    else "alignment settings"
                )
                raise ValueError(
                    f"Existing shard '{shard_path}' has incompatible {kind} "
                    f"({verify_reason}). Use a separate --out-dir or pass --overwrite."
                )
            if valid:
                logger.info(
                    "[%d/%d] SKIP valid shard %s (%.1fs, %d frames)",
                    idx,
                    len(candidates),
                    cand.slice_id,
                    duration_sec,
                    num_frames,
                )
                records.append(
                    ShardRecord(
                        slice_id=cand.slice_id,
                        track_id=cand.track_id,
                        shard_path=str(shard_path),
                        status="skipped",
                        energy_state=cand.energy_state,
                        bucket=cand.bucket,
                        num_samples=num_samples,
                        num_frames=num_frames,
                        aligned_frames=aligned_frames,
                        duration_sec=round(duration_sec, 3),
                        num_style_windows=existing_style_wins,
                        elapsed_sec=0.0,
                    )
                )
                continue

        if dry_run:
            logger.info(
                "[%d/%d] DRY-RUN %s (%.1fs, %d frames, aligned=%d, roles=%d) -> %s",
                idx,
                len(candidates),
                cand.slice_id,
                duration_sec,
                num_frames,
                aligned_frames,
                len(cfg.roles),
                shard_path,
            )
            records.append(
                ShardRecord(
                    slice_id=cand.slice_id,
                    track_id=cand.track_id,
                    shard_path=str(shard_path),
                    status="dry_run",
                    energy_state=cand.energy_state,
                    bucket=cand.bucket,
                    num_samples=num_samples,
                    num_frames=num_frames,
                    aligned_frames=aligned_frames,
                    duration_sec=round(duration_sec, 3),
                    num_style_windows=max(
                        1, int(np.ceil(duration_sec / cfg.style_hop_sec))
                    ),
                    elapsed_sec=0.0,
                )
            )
            continue

        assert spectrostream_encoder is not None and style_encoder is not None, (
            "spectrostream_encoder and style_encoder are required when dry_run=False."
        )

        t0 = time.perf_counter()
        stems = {name: read_strict_48k_stereo(path) for name, path in stem_paths.items()}
        # Re-assert exact sample parity across all 4 loaded stems
        for name, arr in stems.items():
            assert arr.shape == (num_samples, 2), (
                f"Slice '{cand.slice_id}' stem '{name}' shape mismatch: "
                f"{arr.shape} != ({num_samples}, 2)"
            )

        guitar_tokens = spectrostream_encoder.encode(
            stems["guitar"], num_rvq=INPUT_RVQ_LEVELS
        )
        assert guitar_tokens.shape == (num_frames, INPUT_RVQ_LEVELS)

        arrays: dict[str, Any] = {
            "guitar_tokens": np.ascontiguousarray(guitar_tokens, dtype=np.uint16),
        }

        full_accomp_audio: np.ndarray | None = None
        for role_name in cfg.roles:
            role_audio = mix_role_stems(
                stems,
                role_name,
                other_gain_db=cfg.other_gain_db,
                mix_attenuation_db=cfg.mix_attenuation_db,
            )
            if role_name == "bass+drums+other":
                full_accomp_audio = role_audio
            role_codes = spectrostream_encoder.encode(
                role_audio, num_rvq=TARGET_RVQ_LEVELS
            )
            assert role_codes.shape == (num_frames, TARGET_RVQ_LEVELS)
            arrays[ROLE_SHARD_KEYS[role_name]] = np.ascontiguousarray(
                role_codes, dtype=np.uint16
            )

        if full_accomp_audio is None:
            full_accomp_audio = mix_role_stems(
                stems,
                "bass+drums+other",
                other_gain_db=cfg.other_gain_db,
                mix_attenuation_db=cfg.mix_attenuation_db,
            )

        style_tokens = style_encoder.encode_audio_windows(
            full_accomp_audio,
            clip_sec=cfg.style_clip_sec,
            hop_sec=cfg.style_hop_sec,
        )
        assert style_tokens.ndim == 2 and style_tokens.shape[1] == STYLE_RVQ_LEVELS

        metadata = {
            "slice_id": cand.slice_id,
            "track_id": cand.track_id,
            "energy_state": cand.energy_state,
            "bucket": cand.bucket,
            "audit_decision": cand.audit_decision,
            "sample_rate": TARGET_SAMPLE_RATE,
            "frame_rate_hz": FRAME_RATE_HZ,
            "frame_samples": FRAME_SAMPLES,
            "num_samples": num_samples,
            "num_frames": num_frames,
            "aligned_frames": aligned_frames,
            "duration_sec": round(duration_sec, 4),
            "lookahead_frames": cfg.lookahead_frames,
            "trim_edge_frames": cfg.trim_edge_frames,
            "roles": list(cfg.roles),
            "style_clip_sec": cfg.style_clip_sec,
            "style_hop_sec": cfg.style_hop_sec,
            "style_hop_frames": style_hop_frames,
            "num_style_windows": int(style_tokens.shape[0]),
            "codec_backend": spectrostream_encoder.backend_name,
            "demix_profile": cfg.demix_profile,
            "other_gain_db": float(cfg.other_gain_db),
            "mix_attenuation_db": float(cfg.mix_attenuation_db),
            "other_rms_dbfs": cand.qa_metrics.get("other_rms_dbfs"),
            "target_other_to_sum_db": cand.qa_metrics.get("target_other_to_sum_db"),
            "other_bass_coherence": cand.qa_metrics.get("other_bass_coherence"),
            "other_bass_excess_coherence": cand.qa_metrics.get("other_bass_excess_coherence"),
            "other_drums_coherence": cand.qa_metrics.get("other_drums_coherence"),
            "other_drums_excess_coherence": cand.qa_metrics.get("other_drums_excess_coherence"),
            "other_sub120_pct": cand.qa_metrics.get("other_sub120_pct"),
            "excluded_roles": list(cand.qa_metrics.get("excluded_roles") or ()),
        }
        arrays["style_tokens"] = np.ascontiguousarray(style_tokens, dtype=np.uint16)
        arrays["style_hop_frames"] = np.asarray(style_hop_frames, dtype=np.int32)
        arrays["lookahead_frames"] = np.asarray(cfg.lookahead_frames, dtype=np.int32)
        arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))

        _save_npz_atomic(shard_path, arrays)
        elapsed = time.perf_counter() - t0
        processed_audio_sec += duration_sec

        logger.info(
            "[%d/%d] TOKENIZED %s | %.1fs audio (%d frames, %d roles, %d style wins) "
            "in %.2fs (%.2fx RT)",
            idx,
            len(candidates),
            cand.slice_id,
            duration_sec,
            num_frames,
            len(cfg.roles),
            style_tokens.shape[0],
            elapsed,
            duration_sec / max(elapsed, 1e-6),
        )
        records.append(
            ShardRecord(
                slice_id=cand.slice_id,
                track_id=cand.track_id,
                shard_path=str(shard_path),
                status="tokenized",
                energy_state=cand.energy_state,
                bucket=cand.bucket,
                num_samples=num_samples,
                num_frames=num_frames,
                aligned_frames=aligned_frames,
                duration_sec=round(duration_sec, 3),
                num_style_windows=int(style_tokens.shape[0]),
                elapsed_sec=round(elapsed, 3),
            )
        )

    total_elapsed = time.perf_counter() - t_total_start
    logger.info(
        "Sharding summary: total=%d (tokenized=%d, skipped=%d, dry_run=%d) | "
        "selected_audio=%.2f min | processed_audio=%.2f min | elapsed=%.2fs",
        len(records),
        sum(1 for r in records if r.status == "tokenized"),
        sum(1 for r in records if r.status == "skipped"),
        sum(1 for r in records if r.status == "dry_run"),
        total_audio_sec / 60.0,
        processed_audio_sec / 60.0,
        total_elapsed,
    )

    manifest_path: Path | None = None
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "shards_manifest.json"
        payload = {
            "total_shards": len(records),
            "total_duration_sec": round(total_audio_sec, 3),
            "processed_duration_sec": round(processed_audio_sec, 3),
            "elapsed_sec": round(total_elapsed, 3),
            "lookahead_frames": cfg.lookahead_frames,
            "trim_edge_frames": cfg.trim_edge_frames,
            "roles": list(cfg.roles),
            "shards": [asdict(r) for r in records],
        }
        tmp_manifest = manifest_path.with_suffix(".tmp.json")
        tmp_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

    return records, manifest_path
