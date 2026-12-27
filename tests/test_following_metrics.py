"""Unit tests for offline Following Score (chroma/onset/dynamics + switch) and FLAC prompts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.export.following_metrics import (
    score_following_lock,
    score_switch_response,
)
from mrt3_goose.prompts.window_scorer import (
    SOURCE_DEMIXED_ACCOMP,
    render_snippet_48k,
    resolve_demixed_stem_paths,
    score_demixed_slice_windows,
)
from tests.conftest import make_harmonic_stereo


def _make_pulsed_clip(
    dur: float,
    freqs: list[float],
    bpm: float,
    swell_phase: float,
) -> np.ndarray:
    sr = TARGET_SAMPLE_RATE
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_hz = bpm / 60.0
    # Sharp rhythmic pulse + slow phrase dynamics swell
    pulse = np.maximum(0.0, np.sin(2.0 * np.pi * beat_hz * t)) ** 4
    swell = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.12 * t + swell_phase))
    env = (0.15 + 0.85 * pulse) * swell
    sig = make_harmonic_stereo(dur, freqs, amp=0.4) * env.astype(np.float32)[:, None]
    return np.ascontiguousarray(sig, dtype=np.float32)


def test_following_lock_separates_locked_from_unrelated_accompaniment() -> None:
    dur = 12.0
    # Two contrasting keys, tempos, and phrase dynamic swells
    g_a = _make_pulsed_clip(dur, [261.63, 329.63, 392.00], bpm=96.0, swell_phase=0.0)
    g_b = _make_pulsed_clip(dur, [369.99, 466.16, 554.37], bpm=132.0, swell_phase=np.pi)

    # Locked accompaniment tracks same harmony (one octave down), beat, and swell
    a_locked = _make_pulsed_clip(dur, [130.81, 164.81, 196.00], bpm=96.0, swell_phase=0.0)
    b_locked = _make_pulsed_clip(dur, [185.00, 233.08, 277.18], bpm=132.0, swell_phase=np.pi)

    guitars = {"clip_a": g_a, "clip_b": g_b}
    lock_good = score_following_lock(guitars, {"clip_a__s42": a_locked, "clip_b__s42": b_locked})
    lock_swapped = score_following_lock(guitars, {"clip_a__s42": b_locked, "clip_b__s42": a_locked})

    assert lock_good.onset_lock > 0.3
    assert lock_good.onset_positive_rate == 1.0
    assert lock_good.onset_wins == 2
    assert lock_good.chroma_lock > 0.5
    assert lock_good.dynamics_lock > 0.5
    assert lock_good.clip_length_reliable is False  # 12s < 30s reliability floor
    assert lock_swapped.onset_lock < 0.0
    assert lock_swapped.onset_wins == 0

    # Verify known 7-frame look-ahead offset is compensated cleanly while keeping max_lag=5 tight
    shift = 7 * 1920
    a_lead7 = np.concatenate([a_locked[shift:], np.zeros((shift, 2), dtype=np.float32)], axis=0)
    b_lead7 = np.concatenate([b_locked[shift:], np.zeros((shift, 2), dtype=np.float32)], axis=0)
    lock_comp = score_following_lock(
        guitars,
        {"clip_a__s42": a_lead7, "clip_b__s42": b_lead7},
        accomp_delay_frames=7,
        max_lag_frames=5,
    )
    assert lock_comp.onset_lock > 0.3
    assert lock_comp.chroma_lock > 0.5
    assert lock_comp.accomp_delay_frames == 7
    assert lock_comp.max_lag_frames == 5


def test_switch_response_measures_fast_transition_and_flags_stubborn_drone() -> None:
    dur_half = 10.0
    g_a = make_harmonic_stereo(dur_half, [261.63, 329.63, 392.00], amp=0.35)  # C major
    g_b = make_harmonic_stereo(dur_half, [369.99, 466.16, 554.37], amp=0.35)  # F# major

    # Responsive accompaniment switches 0.8s after guitar switches at t=10s
    sr = TARGET_SAMPLE_RATE
    delay = int(0.8 * sr)
    a_long = make_harmonic_stereo(dur_half + 1.0, [130.81, 164.81, 196.00], amp=0.35)
    b_long = make_harmonic_stereo(dur_half, [185.00, 233.08, 277.18], amp=0.35)
    responsive = np.concatenate(
        [a_long[: int(dur_half * sr) + delay], b_long[: int(dur_half * sr) - delay]],
        axis=0,
    )

    res_good = score_switch_response("a_to_b", g_a, g_b, responsive, switch_sec=10.0)
    assert res_good.pre_a_minus_b > 0.4
    assert res_good.post_b_minus_a > 0.4
    assert res_good.switch_gain > 0.8
    assert res_good.reaction_sec is not None and 0.5 <= res_good.reaction_sec <= 2.5

    # Stubborn accompaniment ignores the switch and stays in C major
    stubborn = make_harmonic_stereo(2.0 * dur_half, [130.81, 164.81, 196.00], amp=0.35)
    res_bad = score_switch_response("a_to_b_stubborn", g_a, g_b, stubborn, switch_sec=10.0)
    assert res_bad.post_b_minus_a < -0.3
    assert res_bad.reaction_sec is None


def test_prompt_roulette_resolves_and_scores_flac_demixed_slices(tmp_path: Path) -> None:
    sdir = tmp_path / "raw_flac_stagea__2023_06_21_04_elizabeth__s001"
    sdir.mkdir(parents=True)
    dur = 14.0
    bass = make_harmonic_stereo(dur, [82.41, 110.0], amp=0.25)
    drums = make_harmonic_stereo(dur, [65.0, 220.0], amp=0.20)
    other = make_harmonic_stereo(dur, [329.63, 493.88, 659.25], amp=0.20)
    for name, arr in (("bass", bass), ("drums", drums), ("other", other)):
        sf.write(
            str(sdir / f"{name}.flac"),
            arr,
            TARGET_SAMPLE_RATE,
            format="FLAC",
            subtype="PCM_24",
        )

    resolved = resolve_demixed_stem_paths(sdir)
    assert resolved is not None
    assert all(p.suffix == ".flac" for p in resolved.values())

    info, windows = score_demixed_slice_windows(sdir, window_sec=10.0, hop_sec=2.0)
    assert info.year == 2023
    assert len(windows) >= 1

    clip = render_snippet_48k(
        sdir, source_mode=SOURCE_DEMIXED_ACCOMP, start_sec=1.0, duration_sec=10.0
    )
    assert clip.shape == (10 * TARGET_SAMPLE_RATE, 2)
