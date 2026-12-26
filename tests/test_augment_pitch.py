"""Milestone 3 unit tests for locked multi-stem pitch-shift augmentation (Rule 3.4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE, verify_stems_on_disk, write_pcm_48k
from mrt3_goose.augment.pitch_shift import (
    RubberBandPitchShifter,
    augment_slices,
    format_semitone_tag,
    shift_slice_stems,
)
from mrt3_goose.config import (
    DEFAULT_AUGMENT_CONFIG_PATH,
    AugmentConfig,
    TokenizeConfig,
    load_augment_config,
)
from mrt3_goose.tokenize.sharder import REQUIRED_SLICE_STEMS, select_slice_candidates


class _MockPitchShifter:
    """Deterministic shifter simulating realistic per-call Rubber Band edge-sample deltas."""

    def __init__(self, delta_cycle: tuple[int, ...] = (0, 2, -5, 7)) -> None:
        self.delta_cycle = delta_cycle
        self.calls: list[tuple[tuple[int, ...], float, int]] = []

    def shift(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        semitones: float,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray:
        assert sample_rate == TARGET_SAMPLE_RATE
        assert audio_48k_stereo.ndim == 2 and audio_48k_stereo.shape[1] == 2
        idx = len(self.calls)
        self.calls.append((audio_48k_stereo.shape, float(semitones), sample_rate))

        delta = self.delta_cycle[idx % len(self.delta_cycle)]
        # Mild deterministic phase/amplitude tweak keyed by semitone shift
        scale = 0.9 + 0.02 * semitones
        out = (audio_48k_stereo * scale).astype(np.float32)
        if delta > 0:
            out = np.concatenate([out, np.zeros((delta, 2), dtype=np.float32)], axis=0)
        elif delta < 0:
            out = out[:delta]
        return np.ascontiguousarray(out, dtype=np.float32)


def _write_slice(slice_dir: Path, n_samples: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for stem in REQUIRED_SLICE_STEMS:
        arr = (0.15 * rng.standard_normal((n_samples, 2))).astype(np.float32)
        write_pcm_48k(slice_dir / f"{stem}.wav", arr, subtype="PCM_24")


def test_load_augment_config_default_yaml() -> None:
    cfg = load_augment_config(DEFAULT_AUGMENT_CONFIG_PATH)
    assert cfg.sample_rate == TARGET_SAMPLE_RATE
    assert cfg.semitones == (-2.0, -1.0, 1.0, 2.0)
    assert cfg.shift_drums is True
    assert cfg.max_parity_delta_samples == 256
    assert format_semitone_tag(1.0) == "p+1"
    assert format_semitone_tag(-2.0) == "p-2"


def test_shift_slice_stems_locked_parity_dry_run_resume_and_manifest_propagation(
    tmp_path: Path,
) -> None:
    slices_root = tmp_path / "slices"
    orig_samples = TARGET_SAMPLE_RATE * 2  # 2.0 s @ 48 kHz
    _write_slice(slices_root / "show1_trackA__s001", orig_samples, seed=10)
    _write_slice(slices_root / "show1_trackA__s002", orig_samples, seed=11)

    qa_manifest = tmp_path / "qa_manifest.json"
    qa_manifest.write_text(
        json.dumps(
            {
                "slices": [
                    {
                        "slice_id": "show1_trackA__s001",
                        "track_id": "show1_trackA",
                        "energy_state": "groove",
                        "bucket": "green",
                    },
                    {
                        "slice_id": "show1_trackA__s002",
                        "track_id": "show1_trackA",
                        "energy_state": "peak",
                        "bucket": "red",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = AugmentConfig(semitones=(-1.0, 2.0), shift_drums=True, max_parity_delta_samples=32)
    out_dir = tmp_path / "augmented"

    # 1. Dry-run filters to green s001 only and writes nothing
    dry_recs, dry_manifest = augment_slices(
        [slices_root],
        out_dir,
        cfg,
        shifter=None,
        qa_manifest_path=qa_manifest,
        dry_run=True,
    )
    assert dry_manifest is None
    assert [r.slice_id for r in dry_recs] == [
        "show1_trackA__s001__p-1",
        "show1_trackA__s001__p+2",
    ]
    assert all(r.status == "dry_run" for r in dry_recs)
    assert not out_dir.exists()

    # 2. Real augmentation run with mock Rubber Band returning +/- edge sample deltas
    shifter = _MockPitchShifter(delta_cycle=(0, 3, -5, 7))
    recs, manifest_path = augment_slices(
        [slices_root],
        out_dir,
        cfg,
        shifter=shifter,
        qa_manifest_path=qa_manifest,
        dry_run=False,
    )
    assert manifest_path is not None and manifest_path.exists()
    assert len(recs) == 2
    assert all(r.status == "augmented" for r in recs)
    # 2 shifts * 4 stems (including drums per Rule 3.4) = 8 calls
    assert len(shifter.calls) == 8
    assert [c[1] for c in shifter.calls[:4]] == [-1.0, -1.0, -1.0, -1.0]
    assert [c[1] for c in shifter.calls[4:]] == [2.0, 2.0, 2.0, 2.0]

    for rec in recs:
        aug_dir = Path(rec.out_dir)
        ok, n_frames, reason = verify_stems_on_disk(
            {s: aug_dir / f"{s}.wav" for s in REQUIRED_SLICE_STEMS},
            expected_sr=TARGET_SAMPLE_RATE,
        )
        assert ok, f"Disk parity check failed for {rec.slice_id}: {reason}"
        assert n_frames == orig_samples
        assert rec.max_raw_delta_samples == 7
        assert rec.track_id == "show1_trackA"
        assert rec.energy_state == "groove"

    # Verify emitted augment_manifest.json is directly consumable by mrt3-tokenize selection
    candidates, excluded = select_slice_candidates(
        [out_dir],
        TokenizeConfig(),
        qa_manifest_path=manifest_path,
    )
    assert not excluded
    assert len(candidates) == 2
    assert all(c.track_id == "show1_trackA" and c.energy_state == "groove" for c in candidates)

    # Dropping parent slice in audit_decisions.json must also exclude its __p+-N shifted copies
    drop_dec = tmp_path / "drop_parent.json"
    drop_dec.write_text(
        json.dumps({"decisions": [{"slice_id": "show1_trackA__s001", "decision": "drop"}]}),
        encoding="utf-8",
    )
    kept_after_drop, excl_after_drop = select_slice_candidates(
        [out_dir],
        TokenizeConfig(),
        qa_manifest_path=manifest_path,
        audit_decisions_path=drop_dec,
    )
    assert kept_after_drop == []
    assert len(excl_after_drop) == 2
    assert all(reason == "audit_decision=drop" for _, reason in excl_after_drop)

    # 3. Resumable re-run skips all verified outputs with ZERO shifter calls
    shifter2 = _MockPitchShifter()
    resumed, _ = augment_slices(
        [slices_root],
        out_dir,
        cfg,
        shifter=shifter2,
        qa_manifest_path=qa_manifest,
        dry_run=False,
    )
    assert [r.status for r in resumed] == ["skipped", "skipped"]
    assert len(shifter2.calls) == 0


def test_shift_slice_stems_fails_loudly_when_drift_exceeds_tolerance(tmp_path: Path) -> None:
    slice_dir = tmp_path / "trackB__s001"
    orig_samples = TARGET_SAMPLE_RATE
    _write_slice(slice_dir, orig_samples, seed=21)

    bad_shifter = _MockPitchShifter(delta_cycle=(512,))
    with pytest.raises(ValueError, match="exceeds max_delta_samples"):
        shift_slice_stems(
            slice_dir,
            tmp_path / "out",
            semitones=(1.0,),
            shifter=bad_shifter,
            max_parity_delta_samples=256,
        )


def test_rubberband_shifter_command_locks_time_ratio_and_reports_missing_binary() -> None:
    missing = RubberBandPitchShifter(binary="rubberband_definitely_not_installed_xyz")
    with pytest.raises(RuntimeError, match="brew install rubberband"):
        missing.resolve_binary()

    # Override resolved binary to inspect deterministic CLI flags
    rb = RubberBandPitchShifter(binary="rubberband", crispness=5, preserve_formant=True)
    rb._resolved_bin = "/usr/local/bin/rubberband"
    cmd = rb.build_command(Path("in.wav"), Path("out.wav"), semitones=-2.0)
    assert cmd == [
        "/usr/local/bin/rubberband",
        "-t",
        "1.0",
        "-p",
        "-2",
        "-c",
        "5",
        "-F",
        "in.wav",
        "out.wav",
    ]


def test_parallel_workers_preserves_order_and_exact_sample_parity(tmp_path: Path) -> None:
    """Multi-threaded workers=8 matches sequential parity and deterministic record order."""
    slice_dir = tmp_path / "show2_trackZ__s001"
    orig_samples = TARGET_SAMPLE_RATE
    _write_slice(slice_dir, orig_samples, seed=99)

    shifter = _MockPitchShifter(delta_cycle=(0, 4, -3, 6))
    recs = shift_slice_stems(
        slice_dir,
        tmp_path / "out_parallel",
        semitones=(-2.0, -1.0, 1.0, 2.0),
        shifter=shifter,
        workers=8,
    )
    assert [r.pitch_shift_semitones for r in recs] == [-2.0, -1.0, 1.0, 2.0]
    assert len(shifter.calls) == 16
    for rec in recs:
        aug_dir = Path(rec.out_dir)
        ok, n_frames, reason = verify_stems_on_disk(
            {s: aug_dir / f"{s}.wav" for s in REQUIRED_SLICE_STEMS},
            expected_sr=TARGET_SAMPLE_RATE,
        )
        assert ok, f"Parallel parity failed: {reason}"
        assert n_frames == orig_samples
