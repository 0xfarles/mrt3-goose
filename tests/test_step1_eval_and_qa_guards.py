"""Unit tests for Step 1 eval & QA guard upgrades (excluded roles, logit deltas, squeal check)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.config import TrainDataConfig
from mrt3_goose.export.musiccoca_gates import (
    AudioHealthStats,
    compute_audio_health_stats,
    compute_tonal_peak_hi,
    is_drone_vs_reference,
    select_active_role_clips,
)
from mrt3_goose.tokenize.alignment import (
    INPUT_RVQ_LEVELS,
    ROLE_SHARD_KEYS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
)
from mrt3_goose.train.dataset import ShardBatchSampler, load_shards
from mrt3_goose.train.diagnostics import (
    build_shard_chunks,
    compute_logit_knob_metrics_jax,
    load_frozen_val_slices,
    summarize_val_coverage,
)
from tests.conftest import make_harmonic_stereo


def _write_synthetic_shard(
    path: Path,
    *,
    slice_id: str,
    track_id: str,
    num_frames: int = 320,
    excluded_roles: list[str] | None = None,
) -> Path:
    rng = np.random.default_rng(abs(hash(slice_id)) % (2**32))
    arrays: dict[str, object] = {
        "guitar_tokens": rng.integers(
            0, 1024, size=(num_frames, INPUT_RVQ_LEVELS), dtype=np.uint16
        ),
        "style_tokens": rng.integers(0, 1024, size=(5, STYLE_RVQ_LEVELS), dtype=np.uint16),
        "style_hop_frames": np.asarray(125, dtype=np.int32),
        "lookahead_frames": np.asarray(8, dtype=np.int32),
    }
    for rkey in ROLE_SHARD_KEYS.values():
        arrays[rkey] = rng.integers(0, 1024, size=(num_frames, TARGET_RVQ_LEVELS), dtype=np.uint16)
    meta = {
        "slice_id": slice_id,
        "track_id": track_id,
        "energy_state": "groove",
        "excluded_roles": list(excluded_roles or []),
    }
    arrays["metadata_json"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    return path


def test_load_shards_and_sampler_respect_excluded_roles_but_keep_full_band(tmp_path: Path) -> None:
    sp = _write_synthetic_shard(
        tmp_path / "t1__s001.npz",
        slice_id="t1__s001",
        track_id="t1",
        excluded_roles=["other", "drums+other", "bass+drums+other"],
    )
    loaded = load_shards([sp])
    assert len(loaded) == 1
    avail = set(loaded[0].available_roles)
    assert "other" not in avail
    assert "drums+other" not in avail
    # Full-band accompaniment must never be excluded
    assert "bass+drums+other" in avail
    assert {"bass", "drums", "bass+drums", "bass+other"}.issubset(avail)

    sampler = ShardBatchSampler(loaded, TrainDataConfig(window_frames=100))
    rng = np.random.default_rng(7)
    sampled_roles: set[str] = set()
    for _ in range(60):
        batch = sampler.sample_batch(batch_size=4, rng=rng)
        sampled_roles.update(batch.roles)
    assert "other" not in sampled_roles
    assert "drums+other" not in sampled_roles
    assert "bass+drums+other" in sampled_roles


def test_logit_knob_metrics_separate_sharpening_from_attenuation() -> None:
    rng = np.random.default_rng(123)
    lg0 = jnp.asarray(rng.normal(0.0, 1.0, size=(1, 12, 4, 64)), dtype=jnp.float32)
    delta = jnp.asarray(rng.normal(0.0, 0.4, size=(1, 12, 4, 64)), dtype=jnp.float32)
    lg1 = lg0 + delta

    # Constant additive offset must produce zero KL and zero centered logit delta
    m_shift = compute_logit_knob_metrics_jax(lg0 + 7.5, lg0)
    assert float(m_shift["kl"]) == pytest.approx(0.0, abs=1e-6)
    assert float(m_shift["logit_rms"]) == pytest.approx(0.0, abs=1e-5)
    assert float(m_shift["logit_mae"]) == pytest.approx(0.0, abs=1e-5)

    m_base = compute_logit_knob_metrics_jax(lg1, lg0)
    # Pure probability sharpening (2x logits): entropy drops, logit_rms doubles!
    m_sharp = compute_logit_knob_metrics_jax(2.0 * lg1, 2.0 * lg0)
    assert float(m_sharp["entropy_p"]) < float(m_base["entropy_p"]) - 0.5
    assert float(m_sharp["logit_rms"]) == pytest.approx(2.0 * float(m_base["logit_rms"]), rel=1e-4)

    # True knob attenuation (0.5x delta): logit_rms halves while base entropy is unchanged!
    m_atten = compute_logit_knob_metrics_jax(lg0 + 0.5 * delta, lg0)
    assert float(m_atten["logit_rms"]) == pytest.approx(0.5 * float(m_base["logit_rms"]), rel=1e-4)
    assert float(m_atten["entropy_q"]) == pytest.approx(float(m_base["entropy_q"]), abs=1e-5)

    # Valid mask ignores padded tail timesteps cleanly
    lg1_corrupt_tail = lg1.at[:, 6:, :, :].set(lg0[:, 6:, :, :] + 50.0)
    mask = jnp.array([[True] * 6 + [False] * 6])
    m_masked = compute_logit_knob_metrics_jax(lg1_corrupt_tail, lg0, valid_mask=mask)
    m_first6 = compute_logit_knob_metrics_jax(lg1[:, :6], lg0[:, :6])
    assert float(m_masked["logit_rms"]) == pytest.approx(float(m_first6["logit_rms"]), rel=1e-5)
    assert float(m_masked["kl"]) == pytest.approx(float(m_first6["kl"]), rel=1e-5)


def test_logit_knob_metrics_slice_active_1024_codebook_on_full_mrt3_vocab() -> None:
    """Dead unsampled entries outside `[6 + q*1024, 6 + (q+1)*1024)` must have zero effect."""
    rng = np.random.default_rng(99)
    full_v = 12294
    lg0 = np.asarray(rng.normal(0.0, 1.0, size=(1, 2, 12, full_v)), dtype=np.float32)
    lg1 = lg0.copy()
    # Huge perturbations ONLY in dead unsampled vocab indices (reserved 0..5 and other levels)
    lg1[:, :, :, :6] += 25.0
    for q in range(12):
        other_q = (q + 1) % 12
        lo = 6 + other_q * 1024
        lg1[:, :, q, lo : lo + 1024] += 15.0

    m = compute_logit_knob_metrics_jax(jnp.asarray(lg1), jnp.asarray(lg0))
    assert float(m["kl"]) == pytest.approx(0.0, abs=1e-6)
    assert float(m["logit_rms"]) == pytest.approx(0.0, abs=1e-6)
    assert float(m["logit_l2"]) == pytest.approx(0.0, abs=1e-6)
    assert float(m["logit_mae"]) == pytest.approx(0.0, abs=1e-6)


def test_build_shard_chunks_tiles_full_length_with_fixed_padding(tmp_path: Path) -> None:
    sp = _write_synthetic_shard(
        tmp_path / "long__s001.npz", slice_id="long__s001", track_id="long", num_frames=608
    )
    loaded = load_shards([sp])[0]
    assert loaded.aligned_frames == 600

    chunks = build_shard_chunks(
        loaded, "bass+drums+other", chunk_frames=250, cfg_tuple=(0.0, 0.0, 0.0)
    )
    assert [c[3] for c in chunks] == [250, 250, 100]
    for src, tgt, mask, nv in chunks:
        assert src.shape == (1, 250, 24)
        assert tgt.shape == (1, 250, 12)
        assert mask.shape == (1, 250)
        assert int(mask.sum()) == nv
    assert not bool(chunks[-1][2][0, 100:].any())

    cov = summarize_val_coverage([loaded])
    assert cov["num_shards"] == 1
    assert cov["num_tracks"] == 1
    assert cov["total_sec"] == 24.0


def test_frozen_val_v1_manifest_loads_exact_32_stage_a_slices() -> None:
    frozen = load_frozen_val_slices(Path("configs/val_v1_frozen.yaml"))
    assert len(frozen["all"]) == 32
    assert len(frozen["legacy_2022_val"]) == 3
    assert len(frozen["holdout_a"]) == 8
    assert len(frozen["holdout_b"]) == 21


def test_tonal_peak_hi_catches_3730hz_squeal_and_passes_clean_keys() -> None:
    dur = 4.0
    clean_keys = make_harmonic_stereo(dur, [261.63, 329.63, 392.0, 523.25], amp=0.25)
    pct_clean, _ = compute_tonal_peak_hi(clean_keys, sample_rate=TARGET_SAMPLE_RATE)
    assert pct_clean < 5.0

    # Piercing 3.73 kHz sine whistle (simulating c00_s100@0.50 solo keys ring)
    squeal = make_harmonic_stereo(dur, [3730.0], amp=0.25)
    pct_sq, hz_sq = compute_tonal_peak_hi(squeal, sample_rate=TARGET_SAMPLE_RATE)
    assert pct_sq > 95.0
    assert hz_sq is not None and abs(hz_sq - 3730.0) < 40.0

    # Even with 100% unique RVQ-0 tokens (drifting pitch), is_drone_vs_reference catches squeal!
    unique_q0 = np.arange(100, dtype=np.int32)
    st_sq = compute_audio_health_stats(squeal, raw_q0=unique_q0)
    st_ref = compute_audio_health_stats(clean_keys, raw_q0=unique_q0)
    flagged, reason = is_drone_vs_reference(st_sq, st_ref)
    assert flagged and "squeal" in reason
    assert not is_drone_vs_reference(st_ref, st_ref)[0]


def test_select_active_role_clips_skips_resting_keys() -> None:
    def _st(rms: float) -> AudioHealthStats:
        return AudioHealthStats(rms_dbfs=rms, bass_pct=20.0, mid_pct=65.0, high_pct=15.0)

    stats = {
        "rockdale_resting": _st(-40.7),
        "elizabeth_active": _st(-21.5),
        "jive_lee_active": _st(-24.0),
        "creatures_active": _st(-26.5),
        "drive_active": _st(-19.8),
        "quiet_extra": _st(-31.0),
    }
    picked, met = select_active_role_clips(stats, min_rms_dbfs=-28.0, max_clips=4)
    assert met is True
    assert picked == ["drive_active", "elizabeth_active", "jive_lee_active", "creatures_active"]
    assert "rockdale_resting" not in picked

    # Fallback when all clips are below threshold still returns loudest with met=False
    quiet_only = {"a": stats["rockdale_resting"], "b": stats["quiet_extra"]}
    picked_q, met_q = select_active_role_clips(quiet_only, min_rms_dbfs=-28.0, max_clips=4)
    assert met_q is False
    assert picked_q == ["b", "a"]
