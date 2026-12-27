"""Gate 1 tests for dual-metric bleed scorer monotonicity, worst-5s localization, and buckets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.config import load_qa_config
from mrt3_goose.qa.bleed import (
    rank_bleed_reports,
    score_slice_bleed,
    write_qa_manifests,
)
from mrt3_goose.qa.slicer import SliceSegment
from tests.conftest import make_harmonic_stereo, make_synthetic_guitar_and_keys


def _dummy_segment(slice_id: str, duration_sec: float) -> SliceSegment:
    n = int(round(duration_sec * TARGET_SAMPLE_RATE))
    return SliceSegment(
        slice_id=slice_id,
        track_id="synth_track",
        start_sample=0,
        end_sample=n,
        start_sec=0.0,
        end_sec=duration_sec,
        duration_sec=duration_sec,
        vocal_rms_dbfs=-90.0,
        music_rms_dbfs=-16.0,
        energy_state="groove",
    )


def test_bleed_metrics_are_strictly_monotonic_with_injected_guitar_bleed() -> None:
    cfg = load_qa_config().bleed
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=20.0)
    seg = _dummy_segment("mono_test", 20.0)

    alphas = [0.0, 0.05, 0.15, 0.40]
    coherences: list[float] = []
    leakages: list[float] = []
    buckets: list[str] = []

    for alpha in alphas:
        other = (clean_keys + alpha * guitar).astype(np.float32)
        rep = score_slice_bleed(seg, guitar, other, cfg)
        coherences.append(rep.stft_coherence)
        leakages.append(rep.silent_leakage_dbfs)
        buckets.append(rep.bucket)

    for i in range(len(alphas) - 1):
        assert coherences[i] < coherences[i + 1], (
            f"stft_coherence not monotonic for alphas {alphas}: {coherences}"
        )
        assert leakages[i] < leakages[i + 1], (
            f"silent_leakage_dbfs not monotonic for alphas {alphas}: {leakages}"
        )

    assert buckets[0] == "green"
    assert buckets[-1] == "red"


def test_fine_bin_coherence_rejects_broadband_funk_accent_false_positive() -> None:
    """Simultaneous broadband groove accents on distinct harmonics must not false-trigger bleed."""
    cfg = load_qa_config().bleed
    sr = TARGET_SAMPLE_RATE
    dur = 12.0
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Shared sharp funk 8th-note gate envelope (100% broadband RMS correlation!)
    funk_gate = (np.sin(2.0 * np.pi * 2.0 * t) > 0.2).astype(np.float32)[:, None]

    guitar = make_harmonic_stereo(dur, [587.33, 880.0, 1760.0], amp=0.35) * funk_gate
    keys = make_harmonic_stereo(dur, [329.63, 493.88, 987.77], amp=0.25) * funk_gate
    rep = score_slice_bleed(_dummy_segment("funk_test", dur), guitar, keys, cfg)

    assert rep.stft_coherence < 0.15, (
        f"Fine-bin coherence falsely triggered on synchronized funk accents: {rep.stft_coherence}"
    )


def test_continuous_clean_organ_routes_to_yellow_not_red() -> None:
    """Loud continuous clean keys with low coherence must not be auto-dropped as red."""
    cfg = load_qa_config().bleed
    dur = 12.0
    guitar = make_harmonic_stereo(dur, [587.33, 880.0, 1760.0], amp=0.75)
    # Continuous loud organ chord with NO rests (~-18 dBFS) and zero guitar bleed
    organ = make_harmonic_stereo(dur, [329.63, 415.30, 493.88, 659.25], amp=0.30)
    rep = score_slice_bleed(_dummy_segment("organ_peak", dur), guitar, organ, cfg)

    assert rep.stft_coherence < cfg.buckets.green_max_coherence
    assert rep.silent_leakage_dbfs > cfg.buckets.red_min_leakage_dbfs
    assert rep.bucket == "yellow"


def test_worst_5s_window_localization_finds_injected_burst() -> None:
    cfg = load_qa_config().bleed
    sr = TARGET_SAMPLE_RATE
    dur = 45.0
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=dur)
    other = clean_keys.copy()

    # Inject a strong 5-second bleed burst at t = 22.0s .. 27.0s
    a, b = int(22.0 * sr), int(27.0 * sr)
    other[a:b] = (other[a:b] + 0.55 * guitar[a:b]).astype(np.float32)

    rep = score_slice_bleed(_dummy_segment("burst_test", dur), guitar, other, cfg)
    assert abs(rep.worst_5s_start_sec - 22.0) <= 1.0, (
        f"Expected worst_5s_start_sec near 22.0s, got {rep.worst_5s_start_sec}s"
    )
    assert rep.worst_5s_coherence > rep.stft_coherence


def test_manifest_ranking_and_csv_json_output(tmp_path: Path) -> None:
    cfg = load_qa_config().bleed
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=15.0)
    r_green = score_slice_bleed(_dummy_segment("s_clean", 15.0), guitar, clean_keys, cfg)
    r_red = score_slice_bleed(
        _dummy_segment("s_bleed", 15.0),
        guitar,
        (clean_keys + 0.5 * guitar).astype(np.float32),
        cfg,
    )

    ranked = rank_bleed_reports([r_green, r_red])
    assert ranked[0].slice_id == "s_bleed" and ranked[0].bucket == "red"
    assert ranked[1].slice_id == "s_clean" and ranked[1].bucket == "green"

    csv_path, json_path = write_qa_manifests([r_green, r_red], out_dir=tmp_path, cfg=cfg)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total_slices"] == 2
    assert payload["bucket_counts"]["red"] == 1
    assert payload["bucket_counts"]["green"] == 1
    assert payload["slices"][0]["slice_id"] == "s_bleed"

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["slice_id"] == "s_bleed"


def test_reverse_bleed_catches_keys_leaking_into_guitar_stem() -> None:
    """Keys leaking into guitar.wav (other->guitar) must be detected and localized cleanly."""
    cfg = load_qa_config().bleed
    sr = TARGET_SAMPLE_RATE
    dur = 35.0
    clean_guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=dur)
    seg = _dummy_segment("rev_bleed_test", dur)

    clean_rep = score_slice_bleed(seg, clean_guitar, clean_keys, cfg)
    assert clean_rep.bucket == "green"
    assert clean_rep.reverse_stft_coherence < cfg.buckets.green_max_reverse_coherence

    # Monotonic increase in reverse_stft_coherence when keys bleed into guitar
    rev_cohs: list[float] = []
    buckets: list[str] = []
    for alpha in (0.0, 0.20, 0.55):
        guitar_dirty = (clean_guitar + alpha * clean_keys).astype(np.float32)
        rep = score_slice_bleed(seg, guitar_dirty, clean_keys, cfg)
        rev_cohs.append(rep.reverse_stft_coherence)
        buckets.append(rep.bucket)

    assert rev_cohs[0] < rev_cohs[1] < rev_cohs[2], f"Non-monotonic reverse coherence: {rev_cohs}"
    assert buckets[0] == "green"
    assert buckets[-1] in ("yellow", "red")

    # Localized 5-second keys-in-guitar burst at t = 15..20s is accurately found
    guitar_burst = clean_guitar.copy()
    guitar_burst[15 * sr : 20 * sr] += 0.65 * clean_keys[15 * sr : 20 * sr]
    burst_rep = score_slice_bleed(_dummy_segment("rev_burst", dur), guitar_burst, clean_keys, cfg)
    assert burst_rep.bleed_direction == "other->guitar"
    assert abs(burst_rep.worst_5s_start_sec - 15.0) <= 1.0, (
        f"Expected reverse burst near 15.0s, got {burst_rep.worst_5s_start_sec}s"
    )


def test_dead_silent_other_stem_never_passes_as_green() -> None:
    """Dead/erased `other.wav` (< -70 dBFS) must trigger the red guardrail, never green."""
    cfg = load_qa_config().bleed
    dur = 12.0
    guitar = make_harmonic_stereo(dur, [587.33, 880.0, 1760.0], amp=0.35)
    dead_other = make_harmonic_stereo(dur, [329.63, 493.88], amp=1e-4)  # ~-85 dBFS digital silence
    rep = score_slice_bleed(_dummy_segment("dead_other_test", dur), guitar, dead_other, cfg)

    assert rep.other_rms_dbfs < cfg.buckets.min_other_rms_dbfs
    assert rep.bleed_direction == "silent_other"
    assert rep.bucket == "red"


def test_quiet_forward_bleed_does_not_false_trigger_reverse_coherence() -> None:
    """Faint forward guitar bleed in quiet `other` must never inflate reverse_stft_coherence."""
    cfg = load_qa_config().bleed
    dur = 12.0
    guitar = make_harmonic_stereo(dur, [587.33, 880.0, 1760.0], amp=0.45)
    # 5% faint guitar residue in `other` (~-40 dBFS) with zero reverse bleed
    faint_bleed_other = (0.05 * guitar).astype(np.float32)
    rep = score_slice_bleed(_dummy_segment("quiet_fwd", dur), guitar, faint_bleed_other, cfg)

    assert rep.stft_coherence < 0.10
    assert rep.reverse_stft_coherence < 0.10, (
        f"Quiet forward bleed falsely inflated reverse_stft_coherence: {rep.reverse_stft_coherence}"
    )
    # Clean bass/drums slices with quiet non-dead keys remain green (recorded in other_rms_dbfs)
    assert rep.other_rms_dbfs > cfg.buckets.min_other_rms_dbfs
    assert rep.bucket == "green"


def test_worst_5s_window_coherence_blocks_ghost_and_aligns_audit_clip() -> None:
    """Localized 5s guitar ghost blocks green AND aligns worst_5s clip to that exact burst."""
    cfg = load_qa_config().bleed
    sr = TARGET_SAMPLE_RATE
    dur = 45.0
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=dur)
    other = clean_keys.copy()
    # Add a loud continuous clean organ pad at t=0..15s (high leakage, zero coherence)
    organ = make_harmonic_stereo(15.0, [329.63, 415.30, 493.88], amp=0.35)
    other[: 15 * sr] = (other[: 15 * sr] + organ).astype(np.float32)

    # Inject a localized 5s guitar ghost at t=30..35s (whole-slice avg < 0.25, 5s peak > 0.25)
    a, b = int(30.0 * sr), int(35.0 * sr)
    other[a:b] = (other[a:b] + 0.35 * guitar[a:b]).astype(np.float32)

    rep = score_slice_bleed(_dummy_segment("local_ghost", dur), guitar, other, cfg)
    assert rep.stft_coherence < cfg.buckets.green_max_coherence
    assert rep.max_5s_coherence is not None
    assert rep.max_5s_coherence > cfg.buckets.green_max_worst_5s_coherence
    assert rep.bucket in ("yellow", "red")
    # Audit window MUST point to the 30..35s ghost that gated the bucket, not the 0..15s organ
    assert abs(rep.worst_5s_start_sec - 30.0) <= 1.0, (
        f"Expected audit clip aligned to gating ghost at 30s, got {rep.worst_5s_start_sec}s"
    )
    assert rep.worst_5s_coherence == pytest.approx(rep.max_5s_coherence, abs=1e-4)


def test_target_sum_rms_and_band_balance_recorded_when_rhythm_stems_supplied() -> None:
    """QA bleed report logs drums/bass/target-sum RMS and relative dB per band."""
    cfg = load_qa_config().bleed
    dur = 12.0
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=dur)
    bass = make_harmonic_stereo(dur, [82.41, 110.0], amp=0.30)
    drums = make_harmonic_stereo(dur, [65.0, 220.0, 4500.0], amp=0.25)

    rep = score_slice_bleed(
        _dummy_segment("target_stats", dur),
        guitar,
        clean_keys,
        cfg,
        drums_slice=drums,
        bass_slice=bass,
    )
    assert rep.drums_rms_dbfs is not None
    assert rep.bass_rms_dbfs is not None
    assert rep.target_sum_rms_dbfs is not None
    assert rep.target_other_to_sum_db is not None
    assert rep.target_bass_db is not None and rep.target_bass_db <= 0.0
    assert rep.target_mid_db is not None and rep.target_mid_db <= 0.0
    assert rep.target_high_db is not None and rep.target_high_db <= 0.0


def test_continuous_clean_goose_keys_pad_passes_green() -> None:
    """Steady clean keys pad (~-33 dBFS floor, zero spectral bleed) must pass as green."""
    cfg = load_qa_config().bleed
    dur = 12.0
    guitar = make_harmonic_stereo(dur, [587.33, 880.0, 1760.0], amp=0.45)
    clean_pad = make_harmonic_stereo(dur, [329.63, 415.30, 493.88, 659.25], amp=0.05)  # ~-33 dBFS
    rep = score_slice_bleed(_dummy_segment("clean_pad", dur), guitar, clean_pad, cfg)

    assert rep.stft_coherence < 0.15
    assert -40.0 < rep.silent_leakage_dbfs < -30.0
    assert rep.bucket == "green"
