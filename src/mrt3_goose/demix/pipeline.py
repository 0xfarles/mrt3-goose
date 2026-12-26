"""Two-stage lossless demixing cascade with --dry-run, resumable skipping, and timing logs."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from mrt3_goose.audio import (
    TARGET_SAMPLE_RATE,
    build_track_id,
    discover_audio_files,
    enforce_sample_parity,
    inspect_audio,
    read_audio_stereo_48k,
    verify_stems_on_disk,
    write_pcm_48k,
)
from mrt3_goose.config import DemixConfig, DemixProfileConfig
from mrt3_goose.demix.ensemble import combine_stems, sum_keys_stems
from mrt3_goose.demix.registry import validate_checkpoints
from mrt3_goose.demix.separator import AudioSeparatorBackend, SeparationBackend

logger = logging.getLogger(__name__)

REQUIRED_OUTPUT_STEMS = ("mix", "vocals", "drums", "bass", "guitar", "other")
MANIFEST_FILENAME = "demix_manifest.json"


@dataclass(frozen=True)
class TrackDemixResult:
    track_id: str
    source_path: str
    output_dir: str
    profile: str
    status: str  # "processed" | "skipped" | "dry_run"
    audio_duration_sec: float
    elapsed_sec: float
    sample_count: int
    device: str
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def profile_fingerprint(cfg: DemixConfig, profile: DemixProfileConfig) -> str:
    """Stable hash of the separation recipe so config changes invalidate stale skips."""
    payload = {
        "target_sample_rate": cfg.target_sample_rate,
        "output_subtype": cfg.output_subtype,
        "profile": profile.name,
        "stage1_vocals": profile.stage1_vocals.model,
        "stage1_rhythm": profile.stage1_rhythm.model,
        "stage2_models": list(profile.stage2_guitar_keys.models),
        "stage2_weights": list(profile.stage2_guitar_keys.weights or []),
        "guitar_strategy": profile.stage2_guitar_keys.guitar_strategy,
        "other_strategy": profile.stage2_guitar_keys.other_strategy,
        "dereverb_enabled": profile.dereverb_other.enabled,
        "dereverb_model": profile.dereverb_other.model if profile.dereverb_other.enabled else None,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _expected_stem_paths(track_dir: Path) -> dict[str, Path]:
    return {name: track_dir / f"{name}.wav" for name in REQUIRED_OUTPUT_STEMS}


def is_track_complete(
    track_dir: Path,
    expected_profile: str,
    expected_fingerprint: str,
) -> tuple[bool, int, str]:
    """Check whether a track already has verified 48 kHz parity stems for this profile."""
    manifest_path = track_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return False, 0, "no manifest"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, 0, f"unreadable manifest: {exc}"

    if manifest.get("profile") != expected_profile:
        return (
            False,
            0,
            f"profile mismatch ({manifest.get('profile')} != {expected_profile})",
        )
    if manifest.get("config_fingerprint") != expected_fingerprint:
        return False, 0, "config fingerprint changed"

    ok, frames, reason = verify_stems_on_disk(_expected_stem_paths(track_dir))
    if not ok:
        return False, 0, reason
    return True, frames, "already complete and verified"


def _require_stem(stems: dict[str, Path], key: str, stage: str) -> Path:
    if key not in stems:
        raise KeyError(
            f"{stage} expected stem '{key}', got {sorted(stems.keys())}."
        )
    return stems[key]


def demix_single_track(
    audio_path: Path,
    out_dir: Path,
    cfg: DemixConfig,
    profile_name: str = "standard",
    *,
    data_root: Path | None = None,
    backend: SeparationBackend | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_registry_check: bool = False,
) -> TrackDemixResult:
    """Run the full two-stage demix cascade on a single lossless track."""
    profile = cfg.get_profile(profile_name)
    if not skip_registry_check:
        validate_checkpoints(profile.all_checkpoints())

    track_id = build_track_id(audio_path, data_root=data_root)
    track_dir = Path(out_dir) / track_id
    fp = profile_fingerprint(cfg, profile)
    meta = inspect_audio(audio_path, compute_stats=False)

    if not force:
        done, existing_frames, reason = is_track_complete(track_dir, profile.name, fp)
        if done:
            logger.info(
                "[SKIP] %s (%.1fs, %d frames @ 48kHz) — %s",
                track_id,
                meta.duration_sec,
                existing_frames,
                reason,
            )
            return TrackDemixResult(
                track_id=track_id,
                source_path=str(audio_path.resolve()),
                output_dir=str(track_dir),
                profile=profile.name,
                status="skipped",
                audio_duration_sec=meta.duration_sec,
                elapsed_sec=0.0,
                sample_count=existing_frames,
                device=cfg.runtime.device,
                reason=reason,
            )

    if dry_run:
        logger.info(
            "[DRY-RUN] %s | src=%dHz %s %dch (%.1fs) | profile=%s | models=%s -> %s",
            track_id,
            meta.sample_rate,
            meta.subtype,
            meta.channels,
            meta.duration_sec,
            profile.name,
            profile.all_checkpoints(),
            track_dir,
        )
        return TrackDemixResult(
            track_id=track_id,
            source_path=str(audio_path.resolve()),
            output_dir=str(track_dir),
            profile=profile.name,
            status="dry_run",
            audio_duration_sec=meta.duration_sec,
            elapsed_sec=0.0,
            sample_count=int(round(meta.duration_sec * TARGET_SAMPLE_RATE)),
            device=cfg.runtime.device,
            reason="dry-run",
        )

    sep_backend = backend if backend is not None else AudioSeparatorBackend(cfg.runtime)
    t0 = time.perf_counter()

    # Read & canonicalize source to 48 kHz stereo PCM
    mix_48k, sr = read_audio_stereo_48k(audio_path, target_sr=cfg.target_sample_rate)
    assert sr == TARGET_SAMPLE_RATE
    target_samples = int(mix_48k.shape[0])
    duration_sec = target_samples / float(TARGET_SAMPLE_RATE)

    if cfg.runtime.keep_intermediates:
        work_dir = track_dir / "_intermediates"
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        # Place temp intermediates on the same filesystem as out_dir (avoids small /tmp tmpfs
        # ENOSPC failures on Vast.ai / RunPod Docker containers during long 20-35 min jams).
        tmp_root = Path(out_dir) / "_tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=f"mrt3_demix_{track_id}_", dir=tmp_root))

    try:
        canonical_mix_path = work_dir / "00_canonical_mix_48k.wav"
        write_pcm_48k(canonical_mix_path, mix_48k, subtype=cfg.output_subtype)

        # Stage 1a: Strip vocals from full mix
        s1a_dir = work_dir / "stage1a_vocals"
        s1a_stems = sep_backend.separate_file(
            canonical_mix_path,
            profile.stage1_vocals.model,
            s1a_dir,
        )
        vocals_path = _require_stem(s1a_stems, "vocals", "Stage 1a")
        inst_path = _require_stem(s1a_stems, "instrumental", "Stage 1a")

        # Stage 1b: Strip drums & bass from instrumental -> clean guitar+keys residual
        s1b_dir = work_dir / "stage1b_rhythm"
        s1b_stems = sep_backend.separate_file(
            inst_path,
            profile.stage1_rhythm.model,
            s1b_dir,
        )
        drums_path = _require_stem(s1b_stems, "drums", "Stage 1b")
        bass_path = _require_stem(s1b_stems, "bass", "Stage 1b")
        residual_path = _require_stem(s1b_stems, "other", "Stage 1b")

        # Stage 2: Split guitar vs keys/other on the clean guitar+keys residual
        s2_cfg = profile.stage2_guitar_keys
        guitar_candidates: list[np.ndarray] = []
        other_candidates: list[np.ndarray] = []

        for idx, model_name in enumerate(s2_cfg.models):
            s2_dir = work_dir / f"stage2_model_{idx}"
            s2_stems = sep_backend.separate_file(residual_path, model_name, s2_dir)
            guitar_path = _require_stem(s2_stems, "guitar", f"Stage 2 ({model_name})")
            piano_path = s2_stems.get("piano")
            other_path = s2_stems.get("other")
            if piano_path is None and other_path is None:
                raise KeyError(
                    f"Stage 2 ({model_name}) produced neither 'piano' nor 'other' stems; "
                    f"got {sorted(s2_stems.keys())}."
                )

            g_arr, _ = read_audio_stereo_48k(guitar_path)
            part_map: dict[str, np.ndarray] = {"guitar": g_arr}
            if piano_path is not None:
                part_map["piano"], _ = read_audio_stereo_48k(piano_path)
            if other_path is not None:
                part_map["other"], _ = read_audio_stereo_48k(other_path)

            aligned_parts = enforce_sample_parity(
                part_map,
                target_samples=target_samples,
                max_delta_samples=cfg.max_parity_delta_samples,
            )
            guitar_candidates.append(aligned_parts["guitar"])
            other_candidates.append(
                sum_keys_stems(aligned_parts.get("piano"), aligned_parts.get("other"))
            )
            if not cfg.runtime.keep_intermediates:
                shutil.rmtree(s2_dir, ignore_errors=True)

        guitar_48k = combine_stems(
            guitar_candidates,
            strategy=s2_cfg.guitar_strategy,
            weights=s2_cfg.weights,
            n_fft=s2_cfg.stft_n_fft,
            hop_length=s2_cfg.stft_hop_length,
        )
        other_48k = combine_stems(
            other_candidates,
            strategy=s2_cfg.other_strategy,
            weights=s2_cfg.weights,
            n_fft=s2_cfg.stft_n_fft,
            hop_length=s2_cfg.stft_hop_length,
        )

        # Optional lightweight neural dereverb on `other`
        if profile.dereverb_other.enabled:
            pre_dereverb_path = work_dir / "stage2_other_pre_dereverb.wav"
            write_pcm_48k(pre_dereverb_path, other_48k, subtype=cfg.output_subtype)
            dereverb_dir = work_dir / "stage2_dereverb"
            dv_stems = sep_backend.separate_file(
                pre_dereverb_path,
                profile.dereverb_other.model,
                dereverb_dir,
            )
            dry_path = _require_stem(dv_stems, "noreverb", "Stage 2 dereverb")
            other_48k, _ = read_audio_stereo_48k(dry_path)

        # Read Stage 1 outputs to 48 kHz stereo & enforce strict sample-count parity across all 6
        vocals_48k, _ = read_audio_stereo_48k(vocals_path)
        drums_48k, _ = read_audio_stereo_48k(drums_path)
        bass_48k, _ = read_audio_stereo_48k(bass_path)

        final_stems = enforce_sample_parity(
            {
                "mix": mix_48k,
                "vocals": vocals_48k,
                "drums": drums_48k,
                "bass": bass_48k,
                "guitar": guitar_48k,
                "other": other_48k,
            },
            target_samples=target_samples,
            max_delta_samples=cfg.max_parity_delta_samples,
        )

        track_dir.mkdir(parents=True, exist_ok=True)
        out_paths = _expected_stem_paths(track_dir)
        for name, arr in final_stems.items():
            write_pcm_48k(out_paths[name], arr, subtype=cfg.output_subtype)

        ok, verified_frames, reason = verify_stems_on_disk(out_paths)
        assert ok and verified_frames == target_samples, (
            f"Post-write stem parity verification failed for {track_id}: {reason}"
        )

        elapsed_sec = time.perf_counter() - t0
        rtf = elapsed_sec / max(duration_sec, 1e-6)
        manifest = {
            "track_id": track_id,
            "source_path": str(audio_path.resolve()),
            "source_metadata": meta.to_dict(),
            "profile": profile.name,
            "config_fingerprint": fp,
            "checkpoints": profile.all_checkpoints(),
            "device": sep_backend.resolved_device,
            "sample_rate": TARGET_SAMPLE_RATE,
            "channels": 2,
            "subtype": cfg.output_subtype,
            "sample_count": target_samples,
            "duration_sec": duration_sec,
            "elapsed_sec": round(elapsed_sec, 3),
            "real_time_factor": round(rtf, 3),
            "created_utc": datetime.now(UTC).isoformat(),
            "stems": {k: v.name for k, v in out_paths.items()},
        }
        manifest_path = track_dir / MANIFEST_FILENAME
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        logger.info(
            "[DONE] %s | audio=%.1fs | elapsed=%.1fs | RTF=%.2fx | device=%s | samples=%d",
            track_id,
            duration_sec,
            elapsed_sec,
            rtf,
            sep_backend.resolved_device,
            target_samples,
        )
        return TrackDemixResult(
            track_id=track_id,
            source_path=str(audio_path.resolve()),
            output_dir=str(track_dir),
            profile=profile.name,
            status="processed",
            audio_duration_sec=duration_sec,
            elapsed_sec=elapsed_sec,
            sample_count=target_samples,
            device=sep_backend.resolved_device,
        )
    finally:
        if not cfg.runtime.keep_intermediates and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def demix_batch(
    inputs: Sequence[Path],
    out_dir: Path,
    cfg: DemixConfig,
    profile_name: str = "standard",
    *,
    data_root: Path | None = None,
    backend: SeparationBackend | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_registry_check: bool = False,
) -> list[TrackDemixResult]:
    """Discover lossless tracks and run the resumable two-stage demix cascade."""
    profile = cfg.get_profile(profile_name)
    if not skip_registry_check:
        validate_checkpoints(profile.all_checkpoints())

    files = discover_audio_files(inputs)
    if not files:
        logger.warning("No supported lossless audio files found in %s", list(inputs))
        return []

    shared_backend = backend
    if not dry_run and shared_backend is None:
        shared_backend = AudioSeparatorBackend(cfg.runtime)

    t_batch = time.perf_counter()
    results: list[TrackDemixResult] = []
    for audio_file in files:
        res = demix_single_track(
            audio_file,
            out_dir=out_dir,
            cfg=cfg,
            profile_name=profile_name,
            data_root=data_root,
            backend=shared_backend,
            dry_run=dry_run,
            force=force,
            skip_registry_check=True,  # already validated once upfront
        )
        results.append(res)

    batch_elapsed = time.perf_counter() - t_batch
    processed_audio = sum(r.audio_duration_sec for r in results if r.status == "processed")
    processed_count = sum(1 for r in results if r.status == "processed")
    skipped_count = sum(1 for r in results if r.status == "skipped")
    dry_count = sum(1 for r in results if r.status == "dry_run")
    logger.info(
        "Batch summary: total=%d | processed=%d (%.1f min audio) | skipped=%d | "
        "dry_run=%d | elapsed=%.1fs",
        len(results),
        processed_count,
        processed_audio / 60.0,
        skipped_count,
        dry_count,
        batch_elapsed,
    )
    return results
