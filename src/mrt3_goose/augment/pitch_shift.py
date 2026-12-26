"""Locked multi-stem Rubber Band pitch-shift augmentation (AGENTS.md Rule 3.4).

Invariants enforced:
- Every input and output stem is 48,000 Hz, 2-channel stereo PCM via soundfile.
- Zero `librosa.load()` usage; zero independent time-stretching (`-t 1.0` locked).
- All 4 stems (`drums`, `bass`, `guitar`, `other`) are processed with identical
  Rubber Band parameters (unless `--keep-drums-pitch` is explicitly set) and must
  pass strict sample-count parity against the original slice length.
- Emits an `augment_manifest.json` compatible with `mrt3-tokenize --qa-manifest`
  that preserves `track_id`, `energy_state`, and `bucket` so pitch-shifted copies
  never leak across train/val splits.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    enforce_sample_parity,
    read_strict_48k_stereo,
    verify_stems_on_disk,
    write_pcm_48k,
)
from mrt3_goose.config import AugmentConfig, TokenizeConfig
from mrt3_goose.tokenize.sharder import REQUIRED_SLICE_STEMS, select_slice_candidates

logger = logging.getLogger(__name__)


class PitchShifterProtocol(Protocol):
    """Protocol for 48 kHz stereo pitch-shift backends (Rubber Band or test mock)."""

    def shift(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        semitones: float,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        """Return pitch-shifted 48 kHz stereo `(N', 2)` float32 audio with zero time-stretch."""


@dataclass(frozen=True)
class AugmentRecord:
    """Summary metadata for one augmented slice written, skipped, or planned."""

    slice_id: str
    parent_slice_id: str
    track_id: str
    pitch_shift_semitones: float
    out_dir: str
    status: str  # "augmented" | "skipped" | "dry_run"
    energy_state: str
    bucket: str
    audit_decision: str | None
    num_samples: int
    duration_sec: float
    max_raw_delta_samples: int
    elapsed_sec: float


def format_semitone_tag(semitones: float) -> str:
    """Format a non-zero semitone shift into a filesystem-safe suffix (e.g. `p+1`, `p-2`)."""
    val = float(semitones)
    if val == 0.0:
        raise ValueError("Semitone shift must be non-zero.")
    formatted = f"{val:+g}".replace(".", "d")
    return f"p{formatted}"


class RubberBandPitchShifter:
    """Subprocess wrapper invoking the `rubberband` CLI with locked time ratio (`-t 1.0`)."""

    def __init__(
        self,
        *,
        binary: str = "rubberband",
        crispness: int = 5,
        preserve_formant: bool = False,
    ) -> None:
        if not (0 <= crispness <= 6):
            raise ValueError(f"Rubber Band crispness must be in [0, 6], got {crispness}.")
        self.binary = binary
        self.crispness = int(crispness)
        self.preserve_formant = bool(preserve_formant)
        self._resolved_bin: str | None = None

    def resolve_binary(self) -> str:
        """Locate the `rubberband` CLI binary or fail loudly with install instructions."""
        if self._resolved_bin is not None:
            return self._resolved_bin
        found = shutil.which(self.binary)
        if found is None:
            raise RuntimeError(
                f"Rubber Band CLI '{self.binary}' not found on PATH.\n"
                "Install it before running pitch-shift augmentation:\n"
                "  macOS (Homebrew): brew install rubberband\n"
                "  Ubuntu/Vast.ai  : sudo apt-get update && sudo apt-get install -y rubberband-cli"
            )
        self._resolved_bin = found
        return found

    def build_command(self, in_wav: Path, out_wav: Path, *, semitones: float) -> list[str]:
        """Build deterministic Rubber Band CLI flags (identical across all 4 stems)."""
        cmd = [
            self.resolve_binary(),
            "-t",
            "1.0",  # Strictly locked 1:1 time ratio (AGENTS.md Rule 3.4)
            "-p",
            f"{float(semitones):g}",
            "-c",
            str(self.crispness),
        ]
        if self.preserve_formant:
            cmd.append("-F")
        cmd.extend([str(in_wav), str(out_wav)])
        return cmd

    def shift(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        semitones: float,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        """Pitch-shift 48 kHz stereo PCM via lossless float WAV round-trip through Rubber Band."""
        assert sample_rate == TARGET_SAMPLE_RATE, (
            f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz."
        )
        assert audio_48k_stereo.ndim == 2 and audio_48k_stereo.shape[1] == TARGET_CHANNELS, (
            f"Expected stereo shape (N, 2), got {audio_48k_stereo.shape}"
        )
        assert float(semitones) != 0.0, "Refusing 0-semitone no-op pitch shift."

        with tempfile.TemporaryDirectory(prefix="mrt3_rb_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            in_wav = tmp_root / "in.wav"
            out_wav = tmp_root / "out.wav"
            write_pcm_48k(in_wav, audio_48k_stereo, sample_rate=sample_rate, subtype="FLOAT")
            cmd = self.build_command(in_wav, out_wav, semitones=semitones)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not out_wav.exists():
                raise RuntimeError(
                    f"Rubber Band failed (exit={proc.returncode}) for cmd={cmd}:\n"
                    f"stdout={proc.stdout.strip()}\nstderr={proc.stderr.strip()}"
                )
            shifted = read_strict_48k_stereo(out_wav)
        return shifted


def shift_slice_stems(
    slice_dir: Path,
    out_dir: Path,
    *,
    semitones: Sequence[float] = (-2.0, -1.0, 1.0, 2.0),
    shifter: PitchShifterProtocol | None = None,
    shift_drums: bool = True,
    max_parity_delta_samples: int = 256,
    output_subtype: str = "PCM_24",
    workers: int = 1,
    dry_run: bool = False,
    overwrite: bool = False,
    slice_id: str | None = None,
    track_id: str | None = None,
    energy_state: str = "unknown",
    bucket: str = "unscored",
    audit_decision: str | None = None,
) -> list[AugmentRecord]:
    """Pitch-shift all 4 stems of one curated 48 kHz stereo slice with locked parity.

    Each non-zero semitone shift produces `<out_dir>/<slice_id>__p<shift>/` containing
    48 kHz stereo `drums.wav`, `bass.wav`, `guitar.wav`, and `other.wav` with exact
    sample-count parity matching the source slice.
    """
    slice_dir = Path(slice_dir)
    out_dir = Path(out_dir)
    resolved_slice_id = slice_id or slice_dir.name
    resolved_track_id = track_id or resolved_slice_id.rsplit("__s", 1)[0]

    stem_paths = {name: slice_dir / f"{name}.wav" for name in REQUIRED_SLICE_STEMS}
    ok, orig_samples, reason = verify_stems_on_disk(stem_paths, expected_sr=TARGET_SAMPLE_RATE)
    if not ok:
        raise ValueError(
            f"Input slice '{resolved_slice_id}' failed 48 kHz stereo parity check: {reason}"
        )

    if workers <= 0:
        raise ValueError(f"workers must be >= 1, got {workers}.")

    duration_sec = orig_samples / float(TARGET_SAMPLE_RATE)
    records_by_idx: dict[int, AugmentRecord] = {}
    pending_shifts: list[tuple[int, float, str, Path, dict[str, Path]]] = []

    for idx, raw_st in enumerate(semitones):
        st = float(raw_st)
        tag = format_semitone_tag(st)
        aug_slice_id = f"{resolved_slice_id}__{tag}"
        aug_dir = out_dir / aug_slice_id
        aug_stem_paths = {name: aug_dir / f"{name}.wav" for name in REQUIRED_SLICE_STEMS}

        if not overwrite:
            aug_ok, aug_frames, _ = verify_stems_on_disk(
                aug_stem_paths, expected_sr=TARGET_SAMPLE_RATE
            )
            if aug_ok and aug_frames == orig_samples:
                logger.info(
                    "SKIP existing pitch-shifted slice %s (%.1fs, %d samples)",
                    aug_slice_id,
                    duration_sec,
                    orig_samples,
                )
                records_by_idx[idx] = AugmentRecord(
                    slice_id=aug_slice_id,
                    parent_slice_id=resolved_slice_id,
                    track_id=resolved_track_id,
                    pitch_shift_semitones=st,
                    out_dir=str(aug_dir),
                    status="skipped",
                    energy_state=energy_state,
                    bucket=bucket,
                    audit_decision=audit_decision,
                    num_samples=orig_samples,
                    duration_sec=round(duration_sec, 3),
                    max_raw_delta_samples=0,
                    elapsed_sec=0.0,
                )
                continue

        if dry_run:
            logger.info(
                "DRY-RUN pitch-shift %s (%+g st, shift_drums=%s, %.1fs) -> %s",
                aug_slice_id,
                st,
                shift_drums,
                duration_sec,
                aug_dir,
            )
            records_by_idx[idx] = AugmentRecord(
                slice_id=aug_slice_id,
                parent_slice_id=resolved_slice_id,
                track_id=resolved_track_id,
                pitch_shift_semitones=st,
                out_dir=str(aug_dir),
                status="dry_run",
                energy_state=energy_state,
                bucket=bucket,
                audit_decision=audit_decision,
                num_samples=orig_samples,
                duration_sec=round(duration_sec, 3),
                max_raw_delta_samples=0,
                elapsed_sec=0.0,
            )
            continue

        pending_shifts.append((idx, st, aug_slice_id, aug_dir, aug_stem_paths))

    if pending_shifts:
        if shifter is None:
            raise ValueError("A PitchShifterProtocol backend is required when dry_run=False.")

        loaded_stems = {name: read_strict_48k_stereo(p) for name, p in stem_paths.items()}
        for name, arr in loaded_stems.items():
            assert arr.shape == (orig_samples, TARGET_CHANNELS), (
                f"Slice '{resolved_slice_id}' stem '{name}' shape mismatch: "
                f"{arr.shape} != ({orig_samples}, {TARGET_CHANNELS})"
            )

        def _shift_one_stem(stem_name: str, semitone_val: float) -> np.ndarray:
            if stem_name == "drums" and not shift_drums:
                return loaded_stems[stem_name].copy()
            out_arr = shifter.shift(
                loaded_stems[stem_name],
                semitones=semitone_val,
                sample_rate=TARGET_SAMPLE_RATE,
            )
            assert out_arr.ndim == 2 and out_arr.shape[1] == TARGET_CHANNELS, (
                f"Shifted stem '{stem_name}' is not 2-channel stereo: {out_arr.shape}"
            )
            return out_arr

        # Run all pending (semitone, stem) Rubber Band subprocesses in parallel when workers > 1
        # while holding only one slice in RAM at a time.
        t_batch_start = time.perf_counter()
        raw_results: dict[tuple[int, str], np.ndarray] = {}
        if workers == 1:
            for idx, st, _, _, _ in pending_shifts:
                for name in REQUIRED_SLICE_STEMS:
                    raw_results[(idx, name)] = _shift_one_stem(name, st)
        else:
            max_w = min(workers, len(pending_shifts) * len(REQUIRED_SLICE_STEMS))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                future_map = {
                    pool.submit(_shift_one_stem, name, st): (idx, name)
                    for idx, st, _, _, _ in pending_shifts
                    for name in REQUIRED_SLICE_STEMS
                }
                for fut, key in future_map.items():
                    raw_results[key] = fut.result()

        batch_elapsed = time.perf_counter() - t_batch_start
        per_shift_elapsed = batch_elapsed / max(len(pending_shifts), 1)

        for idx, st, aug_slice_id, aug_dir, aug_stem_paths in pending_shifts:
            shifted_raw = {name: raw_results[(idx, name)] for name in REQUIRED_SLICE_STEMS}
            max_raw_delta = max(
                abs(int(arr.shape[0]) - orig_samples) for arr in shifted_raw.values()
            )
            aligned = enforce_sample_parity(
                shifted_raw,
                target_samples=orig_samples,
                max_delta_samples=max_parity_delta_samples,
            )

            aug_dir.mkdir(parents=True, exist_ok=True)
            for name, arr in aligned.items():
                write_pcm_48k(
                    aug_stem_paths[name],
                    arr,
                    sample_rate=TARGET_SAMPLE_RATE,
                    subtype=output_subtype,
                )

            post_ok, post_frames, post_reason = verify_stems_on_disk(
                aug_stem_paths, expected_sr=TARGET_SAMPLE_RATE
            )
            assert post_ok and post_frames == orig_samples, (
                f"Post-write parity failure for {aug_slice_id}: {post_reason} "
                f"(frames={post_frames}, expected={orig_samples})"
            )

            logger.info(
                "AUGMENTED %s (%+g st, %.1fs, max_raw_delta=%d samples, workers=%d) in %.2fs",
                aug_slice_id,
                st,
                duration_sec,
                max_raw_delta,
                workers,
                per_shift_elapsed,
            )
            records_by_idx[idx] = AugmentRecord(
                slice_id=aug_slice_id,
                parent_slice_id=resolved_slice_id,
                track_id=resolved_track_id,
                pitch_shift_semitones=st,
                out_dir=str(aug_dir),
                status="augmented",
                energy_state=energy_state,
                bucket=bucket,
                audit_decision=audit_decision,
                num_samples=orig_samples,
                duration_sec=round(duration_sec, 3),
                max_raw_delta_samples=max_raw_delta,
                elapsed_sec=round(per_shift_elapsed, 3),
            )

    return [records_by_idx[i] for i in range(len(semitones))]


def augment_slices(
    slice_inputs: Sequence[Path],
    out_dir: Path,
    cfg: AugmentConfig,
    *,
    shifter: PitchShifterProtocol | None = None,
    qa_manifest_path: Path | None = None,
    audit_decisions_path: Path | None = None,
    workers: int = 1,
    dry_run: bool = False,
    overwrite: bool = False,
) -> tuple[list[AugmentRecord], Path | None]:
    """Batch-augment curated 48 kHz stereo slices and emit a tokenize-compatible manifest."""
    filter_cfg = TokenizeConfig(
        include_buckets=cfg.include_buckets,
        include_audit_decisions=cfg.include_audit_decisions,
    )
    candidates, excluded = select_slice_candidates(
        slice_inputs,
        filter_cfg,
        qa_manifest_path=qa_manifest_path,
        audit_decisions_path=audit_decisions_path,
    )
    if excluded:
        logger.info("Filtered out %d slices via QA/audit rules.", len(excluded))
    if not candidates:
        raise FileNotFoundError(
            "No eligible 48 kHz stereo slice directories selected for pitch-shift augmentation."
        )

    backend: PitchShifterProtocol | None = shifter
    if not dry_run and backend is None:
        rb = RubberBandPitchShifter(
            binary=cfg.rubberband_bin,
            crispness=cfg.crispness,
            preserve_formant=cfg.preserve_formant,
        )
        rb.resolve_binary()
        backend = rb

    t_total = time.perf_counter()
    all_records: list[AugmentRecord] = []
    for idx, cand in enumerate(candidates, start=1):
        logger.info(
            "[%d/%d] Processing slice %s (track=%s, state=%s)",
            idx,
            len(candidates),
            cand.slice_id,
            cand.track_id,
            cand.energy_state,
        )
        recs = shift_slice_stems(
            cand.slice_dir,
            out_dir,
            semitones=cfg.semitones,
            shifter=backend,
            shift_drums=cfg.shift_drums,
            max_parity_delta_samples=cfg.max_parity_delta_samples,
            output_subtype=cfg.output_subtype,
            workers=workers,
            dry_run=dry_run,
            overwrite=overwrite,
            slice_id=cand.slice_id,
            track_id=cand.track_id,
            energy_state=cand.energy_state,
            bucket=cand.bucket,
            audit_decision=cand.audit_decision,
        )
        all_records.extend(recs)

    total_elapsed = time.perf_counter() - t_total
    total_audio_min = sum(r.duration_sec for r in all_records) / 60.0
    processed_audio_min = sum(r.duration_sec for r in all_records if r.status == "augmented") / 60.0
    logger.info(
        "Augment summary: total=%d (augmented=%d, skipped=%d, dry_run=%d) | "
        "total_audio=%.2f min | processed_audio=%.2f min | elapsed=%.2fs",
        len(all_records),
        sum(1 for r in all_records if r.status == "augmented"),
        sum(1 for r in all_records if r.status == "skipped"),
        sum(1 for r in all_records if r.status == "dry_run"),
        total_audio_min,
        processed_audio_min,
        total_elapsed,
    )

    manifest_path: Path | None = None
    if not dry_run:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "augment_manifest.json"
        # Top-level `slices` list is directly consumable by `mrt3-tokenize --qa-manifest`
        slices_entries: list[dict[str, Any]] = []
        for rec in all_records:
            slices_entries.append(
                {
                    "slice_id": rec.slice_id,
                    "parent_slice_id": rec.parent_slice_id,
                    "track_id": rec.track_id,
                    "pitch_shift_semitones": rec.pitch_shift_semitones,
                    "energy_state": rec.energy_state,
                    "bucket": rec.bucket,
                    "audit_decision": rec.audit_decision,
                    "duration_sec": rec.duration_sec,
                    "num_samples": rec.num_samples,
                    "out_dir": rec.out_dir,
                    "status": rec.status,
                    "max_raw_delta_samples": rec.max_raw_delta_samples,
                    "elapsed_sec": rec.elapsed_sec,
                }
            )
        payload = {
            "total_augmented_slices": len(all_records),
            "semitones": list(cfg.semitones),
            "shift_drums": cfg.shift_drums,
            "crispness": cfg.crispness,
            "preserve_formant": cfg.preserve_formant,
            "total_duration_sec": round(sum(r.duration_sec for r in all_records), 3),
            "processed_duration_sec": round(
                sum(r.duration_sec for r in all_records if r.status == "augmented"), 3
            ),
            "elapsed_sec": round(total_elapsed, 3),
            "slices": slices_entries,
            "records": [asdict(r) for r in all_records],
        }
        tmp_manifest = manifest_path.with_suffix(".tmp.json")
        tmp_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

    return all_records, manifest_path
