"""Unit tests for frontier benchmark repairs (bootstrap, switch, t80, manifests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.export.following_metrics import (
    compute_switch_t80_sec,
    paired_track_bootstrap,
    score_following_lock_detailed,
    score_switch_response_full,
)


def _pulse_train_stereo(
    dur_sec: float, freq_hz: float, pulse_hz: float, *, amp: float = 0.25, phase: float = 0.0
) -> np.ndarray:
    n = int(round(dur_sec * TARGET_SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / TARGET_SAMPLE_RATE
    env = np.maximum(0.0, np.sin(2.0 * np.pi * pulse_hz * t + phase)) ** 8
    sig = amp * env * np.sin(2.0 * np.pi * freq_hz * t)
    return np.stack([sig, sig], axis=1).astype(np.float32)


def test_paired_track_bootstrap_clusters_tracks() -> None:
    arm_a = {"c1": 0.20, "c2": 0.22, "c3": 0.18, "c4": 0.24, "c5": 0.19, "c6": 0.21}
    arm_b = {"c1": 0.15, "c2": 0.16, "c3": 0.14, "c4": 0.18, "c5": 0.15, "c6": 0.16}
    c2t = {"c1": "t1", "c2": "t1", "c3": "t2", "c4": "t2", "c5": "t3", "c6": "t3"}
    res = paired_track_bootstrap(arm_a, arm_b, c2t, n_boot=500, seed=42)
    assert res.num_clips == 6
    assert res.num_tracks == 3
    assert res.wins_a_gt_b == 6
    assert res.mean_diff == pytest.approx(0.05, abs=1e-4)
    assert res.boot_ci_low > 0.0
    assert res.boot_ci_high >= res.boot_ci_low


def test_score_following_lock_detailed_matches_aggregate() -> None:
    g1 = _pulse_train_stereo(8.0, 220.0, 2.0)
    g2 = _pulse_train_stereo(8.0, 330.0, 3.1)
    summary, per_clip = score_following_lock_detailed(
        {"c1": g1, "c2": g2},
        {"c1": g1, "c2": g2},
        accomp_delay_frames=0,
    )
    assert set(per_clip.keys()) == {"c1", "c2"}
    assert per_clip["c1"].onset_lock > 0.5
    assert summary.onset_lock == pytest.approx(
        0.5 * (per_clip["c1"].onset_lock + per_clip["c2"].onset_lock), abs=1e-3
    )


def test_score_switch_response_full_onset_and_divergence() -> None:
    # Guitar A: 220 Hz (A3) at 2.0 Hz pulse; Guitar B: 311 Hz (Eb4) at 3.3 Hz pulse
    ga = _pulse_train_stereo(30.0, 220.0, 2.0)
    gb = _pulse_train_stereo(30.0, 311.13, 3.3)
    sw = int(15.0 * TARGET_SAMPLE_RATE)
    accomp = np.concatenate([ga[:sw], gb[sw:]], axis=0)

    q_un = np.arange(750, dtype=np.int32) % 1024
    q_sp = q_un.copy()
    q_sp[375:425] = (q_sp[375:425] + 7) % 1024  # diverges immediately at frame 375 (15s)

    res = score_switch_response_full(
        "test_pair",
        ga,
        gb,
        accomp,
        switch_sec=15.0,
        accomp_delay_frames=0,
        q0_spliced=q_sp,
        q0_unspliced_a=q_un,
    )
    assert res.switch_gain > 0.5
    assert res.post_onset_b_minus_a > 0.5
    assert res.pre_token_match_rate == 1.0
    assert res.div_1s == 1.0
    assert res.div_2s == 1.0


def test_compute_switch_t80_sec_up_and_down() -> None:
    sr = TARGET_SAMPLE_RATE
    quiet = _pulse_train_stereo(45.0, 220.0, 2.0, amp=0.05)
    peak = _pulse_train_stereo(45.0, 220.0, 2.0, amp=0.25)
    sw = int(20.0 * sr)
    ramp_end = int(24.0 * sr)

    # Upward switch peaking 4s after switch
    sw_up = quiet.copy()
    sw_up[sw:ramp_end] = quiet[sw:ramp_end] * 0.5 + peak[sw:ramp_end] * 0.5
    sw_up[ramp_end:] = peak[ramp_end:]
    r_up = compute_switch_t80_sec(sw_up, quiet, peak, switch_sec=20.0)
    assert r_up["steady_delta_db"] > 10.0
    assert r_up["t80_sec"] is not None and 2.0 <= r_up["t80_sec"] <= 6.0
    assert abs(r_up["last10s_gap_to_target_db"]) < 0.2

    # Downward release
    sw_dn = peak.copy()
    sw_dn[ramp_end:] = quiet[ramp_end:]
    r_dn = compute_switch_t80_sec(sw_dn, peak, quiet, switch_sec=20.0)
    assert r_dn["steady_delta_db"] < -10.0
    assert r_dn["t80_sec"] is not None and 2.5 <= r_dn["t80_sec"] <= 6.0


def test_frontier_yaml_manifests_valid_schema() -> None:
    c24 = yaml.safe_load(Path("configs/bench_clips_24.yaml").read_text(encoding="utf-8"))
    assert len(c24["clips"]) == 24
    assert len({c["clip_id"] for c in c24["clips"]}) == 24
    track_counts: dict[str, int] = {}
    for c in c24["clips"]:
        track_counts[c["track_id"]] = track_counts.get(c["track_id"], 0) + 1
    assert max(track_counts.values()) <= 2
    assert len(c24["switch_pairs"]) == 12
    cids = {c["clip_id"] for c in c24["clips"]}
    for sp in c24["switch_pairs"]:
        assert sp["clip_a"] in cids and sp["clip_b"] in cids
        assert sp["clip_a"] != sp["clip_b"]

    lad = yaml.safe_load(Path("configs/bench_prompt_ladders.yaml").read_text(encoding="utf-8"))
    assert len(lad["a1_existing_pairs"]) == 2
    assert len(lad["a2_generalize_pairs"]) == 4
    assert sum(1 for p in lad["a2_generalize_pairs"] if p["split"] == "holdout") == 2
    assert len(lad["a4_four_rung_ladder"]["rungs"]) == 4
