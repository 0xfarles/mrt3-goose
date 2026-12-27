"""Unit tests for MusicCoCa G2 (guitar-only lock), G3 (prompt steerability), and audio health."""

from __future__ import annotations

import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.export.musiccoca_gates import (
    AudioHealthStats,
    compute_audio_health_stats,
    cosine_similarity,
    is_drone_vs_reference,
    score_g2_guitar_accompaniment,
    score_g3_prompt_steerability,
)
from tests.conftest import make_harmonic_stereo


class _SyntheticSpectralEmbedder:
    """Fast deterministic embedder mapping low/mid/high spectral bands to 3D unit vectors."""

    _PROMPT_VECTORS = {
        "bass heavy groove": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "midrange keys pad": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "bright cymbal peak": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }

    def embed_audio_48k(self, audio_48k_stereo: np.ndarray) -> np.ndarray:
        stats = compute_audio_health_stats(audio_48k_stereo)
        vec = np.array([stats.bass_pct, stats.mid_pct, stats.high_pct], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_text(self, text: str) -> np.ndarray:
        return self._PROMPT_VECTORS[text]


def test_audio_health_stats_and_cosine_similarity() -> None:
    bass = make_harmonic_stereo(2.0, [90.0, 140.0], amp=0.30)
    keys = make_harmonic_stereo(2.0, [600.0, 1100.0], amp=0.20)
    q0 = np.array([10, 10, 10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32)

    s_bass = compute_audio_health_stats(bass, raw_q0=q0)
    s_keys = compute_audio_health_stats(keys)
    assert s_bass.bass_pct > 95.0
    assert s_keys.mid_pct > 95.0
    assert s_bass.unique_q0 == 8
    assert s_bass.top1_q0_pct == pytest.approx(30.0, abs=1e-3)
    assert s_bass.repeat_q0_pct == pytest.approx(22.22, abs=0.05)
    assert s_bass.max_repeat_run == 3
    assert s_bass.bass_db is not None and s_bass.bass_db > -0.5
    assert s_keys.mid_db is not None and s_keys.mid_db > -0.5
    assert "uq0=" in s_bass.summary_str()
    assert "rep=" in s_bass.summary_str()
    assert "run=" in s_bass.summary_str()

    # Calibrated drone detector: real-music range does not false-flag, stuck run/collapse does
    ref_real = AudioHealthStats(
        rms_dbfs=-17.5,
        bass_pct=90.0,
        mid_pct=8.0,
        high_pct=2.0,
        unique_q0=91,
        top1_q0_pct=14.7,
        repeat_q0_pct=25.0,
        max_repeat_run=8,
    )
    healthy_cand = AudioHealthStats(
        rms_dbfs=-16.5,
        bass_pct=88.0,
        mid_pct=10.0,
        high_pct=2.0,
        unique_q0=85,
        top1_q0_pct=18.5,
        repeat_q0_pct=22.0,
        max_repeat_run=7,
    )
    flagged_ok, _ = is_drone_vs_reference(healthy_cand, ref_real)
    assert flagged_ok is False

    stalled_cand = AudioHealthStats(
        rms_dbfs=-15.0,
        bass_pct=96.0,
        mid_pct=3.0,
        high_pct=1.0,
        unique_q0=30,
        top1_q0_pct=52.0,
        repeat_q0_pct=75.0,
        max_repeat_run=30,
    )
    flagged_bad, reason = is_drone_vs_reference(stalled_cand, ref_real)
    assert flagged_bad is True
    assert "top1" in reason and "run" in reason

    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_g2_guitar_accompaniment_passes_when_candidate_matches_real_goose_closer() -> None:
    embedder = _SyntheticSpectralEmbedder()
    # Real Goose accompaniment has rich bass + midrange keys
    real_c1 = (
        make_harmonic_stereo(2.0, [110.0], amp=0.25)
        + make_harmonic_stereo(2.0, [800.0], amp=0.25)
    ).astype(np.float32)
    real_c2 = make_harmonic_stereo(2.0, [750.0, 1200.0], amp=0.25)

    # Base drifts bright/mismatched; candidate matches reference balance closely
    base_c1 = make_harmonic_stereo(2.0, [4000.0], amp=0.25)
    base_c2 = make_harmonic_stereo(2.0, [90.0], amp=0.25)
    cand_c1 = real_c1.copy()
    cand_c2 = real_c2.copy()

    res = score_g2_guitar_accompaniment(
        model_label="goose_2022_s800",
        reference_accomp_by_clip={"c1": real_c1, "c2": real_c2},
        base_accomp_by_clip={"c1": base_c1, "c2": base_c2},
        candidate_accomp_by_clip={"c1": cand_c1, "c2": cand_c2},
        embedder=embedder,
    )
    assert res.passed is True
    assert res.wins == 2 and res.total == 2
    assert res.candidate_mean > 0.99
    assert res.delta > 0.5


def test_g3_prompt_steerability_catches_prompt_collapse_and_passes_steerable_adapter() -> None:
    embedder = _SyntheticSpectralEmbedder()
    prompts = ("bass heavy groove", "midrange keys pad", "bright cymbal peak")

    bass_wav = make_harmonic_stereo(2.0, [100.0], amp=0.3)
    mid_wav = make_harmonic_stereo(2.0, [900.0], amp=0.3)
    high_wav = make_harmonic_stereo(2.0, [5000.0], amp=0.3)

    base_map = {
        prompts[0]: bass_wav,
        prompts[1]: mid_wav,
        prompts[2]: high_wav,
    }

    # Steerable candidate follows all 3 prompts cleanly -> PASS with high contrast margin
    good = score_g3_prompt_steerability(
        model_label="steerable_ckpt",
        prompts=prompts,
        base_audio_by_prompt=base_map,
        candidate_audio_by_prompt=base_map,
        embedder=embedder,
        max_regression=0.03,
    )
    assert good.passed is True
    assert good.mean_contrast_margin > 0.9

    # Collapsed candidate ignores prompt and always plays bass drone -> FAIL
    collapsed = score_g3_prompt_steerability(
        model_label="collapsed_ckpt",
        prompts=prompts,
        base_audio_by_prompt=base_map,
        candidate_audio_by_prompt={p: bass_wav for p in prompts},
        embedder=embedder,
        max_regression=0.03,
    )
    assert collapsed.passed is False
    assert collapsed.delta < -0.5
    assert collapsed.mean_contrast_margin == pytest.approx(0.0, abs=1e-3)


def test_audio_health_enforces_48k_stereo_invariant() -> None:
    mono = np.zeros((TARGET_SAMPLE_RATE,), dtype=np.float32)
    with pytest.raises(AssertionError, match="stereo"):
        compute_audio_health_stats(mono)
    with pytest.raises(AssertionError, match="48000"):
        compute_audio_health_stats(np.zeros((1000, 2), dtype=np.float32), sample_rate=44100)
