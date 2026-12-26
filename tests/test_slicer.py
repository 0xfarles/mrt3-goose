"""Gate 1 tests for vocal-free slicing bounds (45-60s min, 240s max), bridging, and energy tags."""

from __future__ import annotations

import numpy as np

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.config import SlicerConfig
from mrt3_goose.qa.slicer import classify_energy_state, slice_vocal_free_segments
from tests.conftest import make_harmonic_stereo


def test_vocal_free_slicer_bounds_bridging_and_balanced_splitting() -> None:
    sr = TARGET_SAMPLE_RATE
    total_sec = 360.0
    n = int(total_sec * sr)

    # Full-track instrumental accompaniment except 0..5s dead intro silence
    accomp = make_harmonic_stereo(total_sec, [220.0, 330.0, 440.0], amp=0.25, mod_hz=1.0)
    accomp[: 5 * sr] = 0.0

    vocals = np.zeros((n, 2), dtype=np.float32)
    vocal_tone = make_harmonic_stereo(total_sec, [300.0, 600.0], amp=0.30)

    # Verse 1: 5..20s and 22..35s (2s breath gap must be bridged, not treated as instrumental)
    vocals[5 * sr : 20 * sr] = vocal_tone[5 * sr : 20 * sr]
    vocals[22 * sr : 35 * sr] = vocal_tone[22 * sr : 35 * sr]
    # Short 25s instrumental break: 35..60s (must be dropped because < 60s min_duration)
    # Chorus: 60..75s
    vocals[60 * sr : 75 * sr] = vocal_tone[60 * sr : 75 * sr]
    # Long 285s vocal-free jam: 75..360s -> after 2.0s post-pad (~77..360s = 283s),
    # must split into 2 balanced slices each inside [60s, 240s].

    cfg = SlicerConfig(min_duration_sec=60.0, max_duration_sec=240.0)
    slices = slice_vocal_free_segments("test_track", vocals, accomp, cfg)

    assert len(slices) == 2
    for s in slices:
        assert 60.0 <= s.duration_sec <= 240.0
        assert s.start_sec >= 76.5  # respects pad_after_vocal_sec=2.0
        assert s.vocal_rms_dbfs < -60.0
        assert s.energy_state in {"groove", "build", "quiet", "peak"}

    # Verify balanced split rather than 240s + tiny stub
    assert abs(slices[0].duration_sec - slices[1].duration_sec) < 2.0


def test_slicer_respects_45s_hard_floor() -> None:
    total_sec = 55.0
    accomp = make_harmonic_stereo(total_sec, [220.0, 440.0], amp=0.25)
    vocals = np.zeros_like(accomp)

    dropped = slice_vocal_free_segments("t", vocals, accomp, SlicerConfig(min_duration_sec=60.0))
    assert len(dropped) == 0
    kept = slice_vocal_free_segments("t", vocals, accomp, SlicerConfig(min_duration_sec=45.0))
    assert len(kept) == 1
    assert kept[0].duration_sec == 55.0


def test_classify_energy_state_distinguishes_four_states() -> None:
    sr = TARGET_SAMPLE_RATE
    dur = 12.0
    quiet = make_harmonic_stereo(dur, [220.0, 440.0], amp=0.02)
    peak = make_harmonic_stereo(dur, [220.0, 440.0], amp=0.55)
    groove = make_harmonic_stereo(dur, [220.0, 440.0], amp=0.16)

    # Build ramps smoothly from quiet (-30 dBFS) to peak (-10 dBFS)
    base = make_harmonic_stereo(dur, [220.0, 440.0], amp=1.0)
    ramp = np.linspace(0.03, 0.45, int(dur * sr), dtype=np.float32)[:, None]
    build = base * ramp

    assert classify_energy_state(quiet) == "quiet"
    assert classify_energy_state(peak) == "peak"
    assert classify_energy_state(groove) == "groove"
    assert classify_energy_state(build) == "build"


def test_track_relative_energy_tagging_handles_loud_live_soundboards() -> None:
    """Loud live soundboards (~-13.5 dBFS ref) must still populate quiet, groove, build, peak."""
    sr = TARGET_SAMPLE_RATE
    dur = 12.0
    ref_db = -13.5
    # make_harmonic_stereo with 2 freqs has RMS ~ 20*log10(amp) - 7.8 dB
    quiet_sbd = make_harmonic_stereo(dur, [220.0, 440.0], amp=0.36)  # ~-16.7 dBFS (rel -3.2 dB)
    groove_sbd = make_harmonic_stereo(dur, [220.0, 440.0], amp=0.52)  # ~-13.5 dBFS (rel 0.0 dB)
    peak_sbd = make_harmonic_stereo(dur, [220.0, 440.0], amp=0.68)  # ~-11.2 dBFS (rel +2.3 dB)
    base = make_harmonic_stereo(dur, [220.0, 440.0], amp=1.0)
    ramp = np.linspace(0.36, 0.68, int(dur * sr), dtype=np.float32)[:, None]
    build_sbd = base * ramp

    assert classify_energy_state(quiet_sbd, reference_db=ref_db) == "quiet"
    assert classify_energy_state(groove_sbd, reference_db=ref_db) == "groove"
    assert classify_energy_state(peak_sbd, reference_db=ref_db) == "peak"
    assert classify_energy_state(build_sbd, reference_db=ref_db) == "build"
