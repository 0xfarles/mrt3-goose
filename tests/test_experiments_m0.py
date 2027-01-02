"""CPU-only unit and local-data verification tests for Milestone M0 (Run 0)."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.experiments.catalog import ExperimentCatalog
from mrt3_goose.experiments.challenges import run_synthetic_challenges
from mrt3_goose.experiments.fingerprint import (
    compute_legacy_release_timing,
    compute_paired_block_contrasts,
    compute_primary_y_from_fingerprint,
    derive_earliest_effective_divergence_sec,
    extract_fingerprint_v1,
    fit_causal_prefix_phase,
    select_causal_reference_pairs_4bar,
    verify_legacy_timing_match,
)
from mrt3_goose.experiments.lufs import (
    compute_loudness_match_gain_db,
    integrated_lufs_48k,
    true_peak_dbfs_48k,
)
from mrt3_goose.experiments.prompt_selector import (
    ANCHOR_A_EXPECTED_K4,
    ANCHOR_A_SLICE_REL,
    build_prompt_shortlist,
    make_recording_group_id,
)
from mrt3_goose.experiments.schema import EXTRACTOR_VERSION, sha256_pcm_48k
from mrt3_goose.experiments.store import ExperimentStore

SR = TARGET_SAMPLE_RATE


def test_m0_modules_have_no_mlx_import() -> None:
    """Core M0 experiment modules must stay CPU-only with zero top-level MLX import."""
    assert "mlx" not in sys.modules
    assert "mlx.core" not in sys.modules


def test_lufs_reference_sine_and_silence_and_true_peak() -> None:
    t = np.arange(2 * SR, dtype=np.float64) / float(SR)
    # Dual-channel 997 Hz sine at -20 dBFS peak (amp = 0.1) -> -20.00 LUFS per ITU-R BS.1770-4
    amp = 10.0 ** (-20.0 / 20.0)
    sine = (amp * np.sin(2.0 * np.pi * 997.0 * t)).astype(np.float32)
    stereo = np.stack([sine, sine], axis=1)

    lufs = integrated_lufs_48k(stereo)
    tp = true_peak_dbfs_48k(stereo)
    assert lufs is not None
    assert abs(lufs - (-20.0)) < 0.05, f"Unexpected 997 Hz LUFS: {lufs}"
    assert abs(tp - (-20.0)) < 0.15, f"Unexpected true peak: {tp}"

    # Pure silence and -80 dBFS below BS.1770 absolute gate return None
    assert integrated_lufs_48k(np.zeros_like(stereo)) is None
    assert integrated_lufs_48k((stereo * 1e-4).astype(np.float32)) is None

    # Gain calculation respects -1.0 dBTP headroom ceiling
    loud_res = compute_loudness_match_gain_db(stereo, target_lufs=-21.0, max_true_peak_dbtp=-1.0)
    assert loud_res["peak_limited"] is False
    assert abs(float(loud_res["expected_lufs"]) - (-21.0)) < 0.02

    # High-crest impulse near 0 dBFS gets peak-limited rather than clipping
    impulse = np.zeros_like(stereo)
    impulse[SR // 2 : SR // 2 + 1200] = (
        0.85 * np.sin(2.0 * np.pi * 1000.0 * np.arange(1200) / float(SR))[:, None]
    )
    imp_res = compute_loudness_match_gain_db(impulse, target_lufs=-10.0, max_true_peak_dbtp=-1.0)
    assert imp_res["peak_limited"] is True
    assert float(imp_res["expected_true_peak_dbtp"]) <= -0.99


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available on PATH")
def test_lufs_matches_ffmpeg_ebur128_within_0_15_lu() -> None:
    rng = np.random.default_rng(1234)
    # 4-second filtered broadband noise + tonal signal
    t = np.arange(4 * SR, dtype=np.float64) / float(SR)
    tone = 0.08 * np.sin(2.0 * np.pi * 440.0 * t) + 0.05 * np.sin(2.0 * np.pi * 1200.0 * t)
    noise = 0.03 * rng.standard_normal((4 * SR, 2))
    stereo = np.ascontiguousarray(tone[:, None] + noise, dtype=np.float32)

    py_lufs = integrated_lufs_48k(stereo)
    assert py_lufs is not None

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-f",
            "f32le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        input=stereo.astype("<f4").tobytes(),
        capture_output=True,
        check=True,
    )
    ff_lufs = float(re.findall(r"I:\s+([-0-9.]+) LUFS", proc.stderr.decode())[-1])
    assert abs(py_lufs - ff_lufs) <= 0.15, f"LUFS mismatch: py={py_lufs} vs ffmpeg={ff_lufs}"


def test_all_11_synthetic_challenges_pass(tmp_path: Path) -> None:
    res = run_synthetic_challenges(failure_pages_dir=tmp_path / "failures")
    assert res["total"] == 11
    assert res["passed"] == 11, (
        f"Failed challenges: {[o for o in res['outcomes'] if not o['passed']]}"
    )
    assert res["all_passed"] is True
    assert res["summary_metrics"]["false_alarms"] == 0
    assert res["summary_metrics"]["misses"] == 0
    assert res["summary_metrics"]["abstention_coverage"] == 1.0
    assert res["failure_pages"] == []


def test_equal_half_beat_peaks_must_not_score_as_unchanged() -> None:
    """Gate A regression #1: ambiguous half-beat timing abstains & propagates; clear stays 0."""
    # Equal impulses every 250 ms leave two indistinguishable beat origins at 120 BPM.
    stereo = np.zeros((29 * SR, 2), dtype=np.float32)
    stereo[6000::12000] = 0.5
    fit = fit_causal_prefix_phase(stereo, bpm=120.0)
    assert fit["ambiguous"] is True
    fp = extract_fingerprint_v1(stereo, bpm=120.0, phase_sec=fit["phase_sec"], phase_info=fit)
    result = compute_primary_y_from_fingerprint(fp)
    assert result["available"] is False and result["y"] is None, result
    assert "ambiguous" in str(result.get("unavailable_reason"))

    # Positive control: clear 120 BPM beat-anchored groove with identical bars yields valid Y=0.0
    from mrt3_goose.experiments.challenges import _render_pattern_bars

    clear = _render_pattern_bars(num_bars=15, bpm=120.0, shift_sec=0.0)[: 29 * SR]
    clear_fit = fit_causal_prefix_phase(clear, bpm=120.0)
    assert clear_fit["ambiguous"] is False
    clear_fp = extract_fingerprint_v1(
        clear, bpm=120.0, phase_sec=clear_fit["phase_sec"], phase_info=clear_fit
    )
    clear_res = compute_primary_y_from_fingerprint(clear_fp)
    assert clear_res["available"] is True and clear_res["y"] == 0.0

    # Dependent block contrasts MUST propagate unavailable -> None
    contrasts = compute_paired_block_contrasts(
        {
            "drums0_in12": clear_res,
            "drums12_in12": result,
            "drums0_in06": clear_res,
            "drums12_in06": clear_res,
        }
    )
    assert contrasts["drum_effect_in12"]["available"] is False
    assert contrasts["drum_effect_in12"]["value"] is None
    assert "ambiguous" in str(contrasts["drum_effect_in12"]["unavailable_reason"])
    assert contrasts["interaction"]["available"] is False
    assert contrasts["interaction"]["value"] is None
    assert contrasts["drum_effect_in06"]["available"] is True
    assert contrasts["drum_effect_in06"]["value"] == 0.0


def test_derive_earliest_effective_divergence_accounts_for_priming() -> None:
    """Run 2 safe cutoff uses earliest of nominal-priming, observed token diff, & PCM diff."""
    eff = derive_earliest_effective_divergence_sec(
        16.0, observed_first_token_diff_step=399, observed_first_pcm_diff_sample=766094
    )
    assert eff["effective_divergence_sec"] == 15.92
    # Even at phase_sec=0.0, bar 8 (ending at 16.00 s) crosses 15.92 s -> causal fallback (4,5,6)
    plan = select_causal_reference_pairs_4bar(
        phase_sec=0.0, bpm=120.0, earliest_divergence_sec=eff["effective_divergence_sec"]
    )
    assert plan["bar8_causal_safe"] is False
    assert plan["pairs"] == [(12, 4), (13, 5), (14, 6)]

    # Earlier observed divergence (e.g. step 390 = 15.60 s) governs over nominal priming guard
    eff_early = derive_earliest_effective_divergence_sec(16.0, observed_first_token_diff_step=390)
    assert eff_early["governing_source"] == "observed_first_token_diff_sec"
    assert eff_early["effective_divergence_sec"] == 15.6


def test_causal_reference_bar_selector_and_strict_y_availability() -> None:
    # Phase = 0.235 s pushes bar 8 end to 16.235 s > 16.0 s -> must fall back to bars 4, 5, 6
    plan_fallback = select_causal_reference_pairs_4bar(
        phase_sec=0.235, bpm=120.0, earliest_divergence_sec=16.0
    )
    assert plan_fallback["bar8_causal_safe"] is False
    assert plan_fallback["pairs"] == [(12, 4), (13, 5), (14, 6)]

    # Phase = 0.0 s with divergence at 16.05 s leaves bar 8 strictly causal -> uses 8, 5, 6
    plan_safe = select_causal_reference_pairs_4bar(
        phase_sec=0.0, bpm=120.0, earliest_divergence_sec=16.05
    )
    assert plan_safe["bar8_causal_safe"] is True
    assert plan_safe["pairs"] == [(12, 8), (13, 5), (14, 6)]

    # Short clip missing bar 14 returns Y=None (never averages only bars 12 and 13!)
    short = np.zeros((25 * SR, 2), dtype=np.float32)
    fp = extract_fingerprint_v1(short, bpm=120.0, phase_sec=0.0)
    y_res = compute_primary_y_from_fingerprint(fp, earliest_divergence_sec=16.0)
    assert y_res["available"] is False
    assert y_res["y"] is None
    assert "missing_obs_bar_14" in str(y_res["unavailable_reason"])


def test_experiment_store_preserves_judgments_across_reindex(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "index.sqlite")
    store.upsert_study("s1", "mrt3.experiment.study.v1", {"ok": True})
    store.save_judgment(
        study_id="s1",
        clip_id="exp_01234567",
        pocket_verdict="new_groove",
        persistence_verdict="3_bars",
        notes="tight pocket",
    )
    assert store.is_session_revealed("s1") is False

    # Upsert fingerprints & overwrite study -> saved judgment remains untouched
    store.upsert_fingerprint(
        study_id="s1",
        take_id="t1",
        extractor_version=EXTRACTOR_VERSION,
        pcm_sha256="a" * 64,
        payload={"valid": True},
    )
    judgments = store.list_judgments("s1")
    assert len(judgments) == 1
    assert judgments[0]["pocket_verdict"] == "new_groove"
    assert store.is_session_revealed("s1") is False

    store.mark_session_revealed("s1", {"by": "test"})
    assert store.is_session_revealed("s1") is True


def test_global_catalog_cross_study_immutability_failures_duplicates_and_rebuild(
    tmp_path: Path,
) -> None:
    """Verify durable records, immutability, versioned analyses, failures, duplicates & rebuild."""
    exp_root = tmp_path / "experiments"
    cat = ExperimentCatalog(exp_root, repo_root=tmp_path)

    cat.register_study("study_a", {"milestone": "M0", "desc": "first study"})
    cat.register_study("study_b", {"milestone": "M3", "desc": "second study"})
    cat.write_trials(
        "study_a",
        [
            {
                "trial_id": "t_a1",
                "pilot": "suggest_release",
                "arm": "off",
                "seed": 42,
                "status": "completed",
            },
            {
                "trial_id": "t_a2",
                "pilot": "coherence_pilot",
                "arm": "100_100_off",
                "seed": 42,
                "status": "completed",
            },
        ],
    )
    cat.write_trials(
        "study_b",
        [
            {"trial_id": "t_b1", "pilot": "run2", "arm": "A", "seed": 42, "status": "completed"},
            {"trial_id": "t_b2", "pilot": "run2", "arm": "B", "seed": 42, "status": "failed"},
        ],
    )

    shared_pcm = "1" * 64
    cat.record_attempt(
        study_id="study_a",
        trial_id="t_a1",
        attempt_id="att_a1",
        manifest={
            "status": "completed",
            "pilot": "suggest_release",
            "arm": "off",
            "seed": 42,
            "model_name": "cotter_s0400",
            "prompt_k4": [634, 805, 809, 565],
            "pcm_sha256": shared_pcm,
            "wav_relpath": "data/eval/suggest_release/42_off.wav",
            "created_at": 100.0,
        },
    )
    # Immutability check: rewriting same attempt_id with mutated payload MUST raise FileExistsError
    with pytest.raises(FileExistsError):
        cat.record_attempt(
            study_id="study_a",
            trial_id="t_a1",
            attempt_id="att_a1",
            manifest={
                "status": "completed",
                "pilot": "suggest_release",
                "arm": "MUTATED",
                "seed": 42,
                "pcm_sha256": shared_pcm,
            },
        )

    # Within-study duplicate
    cat.record_attempt(
        study_id="study_a",
        trial_id="t_a2",
        attempt_id="att_a2",
        manifest={
            "status": "completed",
            "pilot": "coherence_pilot",
            "arm": "100_100_off",
            "seed": 42,
            "model_name": "cotter_s0400",
            "pcm_sha256": shared_pcm,
            "created_at": 101.0,
        },
    )
    # Cross-study duplicate
    cat.record_attempt(
        study_id="study_b",
        trial_id="t_b1",
        attempt_id="att_b1",
        manifest={
            "status": "completed",
            "pilot": "run2",
            "arm": "A",
            "seed": 42,
            "model_name": "cotter_s0400",
            "pcm_sha256": shared_pcm,
            "created_at": 200.0,
        },
    )
    # Failed attempt
    cat.record_attempt(
        study_id="study_b",
        trial_id="t_b2",
        attempt_id="att_b2_fail",
        manifest={
            "status": "failed",
            "pilot": "run2",
            "arm": "B",
            "seed": 42,
            "pcm_sha256": None,
            "failure": {
                "code": "overload_latched",
                "stage": "drive_render",
                "message": "Master overload latched at frame 4800",
            },
            "created_at": 201.0,
        },
    )

    # Versioned analyses: v1.0.0 and v1.1.0 coexist on the same attempt without clobbering
    cat.record_analysis(
        study_id="study_a",
        trial_id="t_a1",
        attempt_id="att_a1",
        extractor_version="v1.0.0",
        fingerprint_payload={
            "pcm_sha256": shared_pcm,
            "valid": True,
            "clip_summary": {
                "rms_dbfs": -21.0,
                "integrated_lufs": -20.5,
                "num_complete_bars": 16,
                "num_available_bars": 16,
            },
            "health": {"drone_or_squeal_flag": False, "silent": False},
        },
        primary_y=0.12,
    )
    cat.record_analysis(
        study_id="study_a",
        trial_id="t_a1",
        attempt_id="att_a1",
        extractor_version="v1.1.0",
        fingerprint_payload={
            "pcm_sha256": shared_pcm,
            "valid": True,
            "clip_summary": {
                "rms_dbfs": -21.0,
                "integrated_lufs": -20.5,
                "num_complete_bars": 16,
                "num_available_bars": 16,
            },
            "health": {"drone_or_squeal_flag": False, "silent": False},
        },
        primary_y=0.14,
    )
    cat.record_comparison(
        study_id="study_b",
        comparison_id="block_a_s42",
        extractor_version="v1.0.0",
        payload={"interaction": 0.08},
    )
    cat.record_judgment(
        study_id="study_b",
        clip_id="exp_deadbeef",
        attempt_id="att_b1",
        trial_id="t_b1",
        pocket_verdict="new_groove",
        persistence_verdict="3_bars",
        notes="independent judgment survives catalog deletion",
    )
    cat.record_session_reveal("study_b", metadata={"completed": 1})

    before = cat.summary()
    before_ids = cat.identity_snapshot()
    assert before["studies_count"] == 2
    assert before["trials_count"] == 4
    assert before["attempts_count"] == 4
    assert before["unique_pcm_count"] == 1
    assert before["duplicates_count"] == 2
    assert before["cross_study_duplicates_count"] == 1
    assert before["failures_count"] == 1
    assert before["comparisons_count"] == 1
    assert before["judgments_count"] == 1
    assert before["analyses_by_extractor"] == {"v1.0.0": 1, "v1.1.0": 1}

    # Delete catalog.sqlite completely and prove 100% lossless rebuild from durable records!
    cat.db_path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(str(cat.db_path) + suffix).unlink(missing_ok=True)
    assert not cat.db_path.exists()

    rebuilt_cat = ExperimentCatalog(exp_root, repo_root=tmp_path)
    after = rebuilt_cat.rebuild_from_disk()
    after_ids = rebuilt_cat.identity_snapshot()
    assert after == before
    assert after_ids == before_ids
    assert rebuilt_cat.is_session_revealed("study_b") is True

    # Cross-study queries, failure filter, duplicate filter, and replay bundle
    non_dup = rebuilt_cat.query_attempts(exclude_duplicates=True, status="completed")
    assert [r["attempt_id"] for r in non_dup] == ["att_a1"]
    fails = rebuilt_cat.list_failures()
    assert len(fails) == 1 and fails[0]["failure_code"] == "overload_latched"
    cross_dups = rebuilt_cat.list_duplicates(cross_study_only=True)
    assert len(cross_dups) == 1 and cross_dups[0]["duplicate_attempt_id"] == "att_b1"
    replay = rebuilt_cat.get_replay_bundle("att_b1")
    assert replay["duplicate_relation"]["canonical_attempt_id"] == "att_a1"
    assert len(replay["judgments"]) == 1 and replay["judgments"][0]["clip_id"] == "exp_deadbeef"
    replay_a1 = rebuilt_cat.get_replay_bundle("att_a1")
    assert [a["extractor_version"] for a in replay_a1["analyses"]] == ["v1.0.0", "v1.1.0"]


def _save_scoped_study(cat: ExperimentCatalog, sid: str, digit: str) -> Path:
    cat.register_study(sid, {"description": sid})
    cat.write_trials(sid, [{"trial_id": "ref"}])
    cat.record_attempt(
        study_id=sid,
        trial_id="ref",
        attempt_id="take_1",
        manifest={"status": "completed", "pcm_sha256": digit * 64, "created_at": 10.0},
    )
    return cat.record_analysis(
        study_id=sid,
        trial_id="ref",
        attempt_id="take_1",
        extractor_version="v1",
        fingerprint_payload={"valid": True, "pcm_sha256": digit * 64},
    )


def test_two_studies_cannot_silently_merge_during_indexing_or_rebuild(tmp_path: Path) -> None:
    """Gate A regression #2: repeated local IDs across studies stay strictly distinct."""
    cat = ExperimentCatalog(tmp_path / "experiments")
    _save_scoped_study(cat, "one", "a")
    _save_scoped_study(cat, "two", "b")
    cat.record_comparison(
        study_id="one", comparison_id="cmp_x", extractor_version="v1", payload={"v": 1}
    )
    cat.record_comparison(
        study_id="two", comparison_id="cmp_x", extractor_version="v1", payload={"v": 2}
    )
    cat.record_judgment(
        study_id="one", clip_id="c1", attempt_id="take_1", trial_id="ref", pocket_verdict="same"
    )
    cat.record_judgment(
        study_id="two", clip_id="c1", attempt_id="take_1", trial_id="ref", pocket_verdict="changed"
    )

    before_ids = cat.identity_snapshot()
    for stats in (cat.summary(), cat.rebuild_from_disk()):
        assert stats["studies_count"] == 2
        assert stats["trials_count"] == 2, stats
        assert stats["attempts_count"] == 2
        assert stats["analyses_by_extractor"]["v1"] == 2
        assert stats["unique_pcm_count"] == 2
        assert stats["comparisons_count"] == 2
        assert stats["judgments_count"] == 2

    assert cat.identity_snapshot() == before_ids

    # Bare attempt_id across two studies MUST raise ValueError rather than picking arbitrarily
    with pytest.raises(ValueError, match="Ambiguous attempt_id"):
        cat.get_replay_bundle("take_1")

    r_one = cat.get_replay_bundle("take_1", study_id="one")
    r_two = cat.get_replay_bundle("take_1", study_id="two")
    assert r_one["study_id"] == r_one["attempt_manifest"]["study_id"] == "one"
    assert r_one["trial_record"]["study_id"] == "one"
    assert r_one["attempt_manifest"]["pcm_sha256"] == "a" * 64
    assert [j["pocket_verdict"] for j in r_one["judgments"]] == ["same"]
    assert r_two["study_id"] == r_two["attempt_manifest"]["study_id"] == "two"
    assert r_two["trial_record"]["study_id"] == "two"
    assert r_two["attempt_manifest"]["pcm_sha256"] == "b" * 64
    assert [j["pocket_verdict"] for j in r_two["judgments"]] == ["changed"]


def test_published_analysis_and_comparison_cannot_change_in_place(tmp_path: Path) -> None:
    """Gate A regression #3: identical writes are idempotent; conflicting writes raise & keep."""
    cat = ExperimentCatalog(tmp_path / "experiments")
    existing = _save_scoped_study(cat, "one", "a")
    original = existing.read_bytes()

    # Identical re-write is idempotent
    same = cat.record_analysis(
        study_id="one",
        trial_id="ref",
        attempt_id="take_1",
        extractor_version="v1",
        fingerprint_payload={"valid": True, "pcm_sha256": "a" * 64},
    )
    assert same == existing
    assert existing.read_bytes() == original

    # Conflicting re-write to the SAME version MUST fail and preserve disk bytes
    with pytest.raises(FileExistsError):
        cat.record_analysis(
            study_id="one",
            trial_id="ref",
            attempt_id="take_1",
            extractor_version="v1",
            fingerprint_payload={"valid": False, "pcm_sha256": "a" * 64},
        )
    assert existing.read_bytes() == original, "An existing analysis version was overwritten"

    # New extractor_version revision coexists without altering v1
    v2 = cat.record_analysis(
        study_id="one",
        trial_id="ref",
        attempt_id="take_1",
        extractor_version="v2",
        fingerprint_payload={"valid": False, "pcm_sha256": "a" * 64},
    )
    assert v2 != existing and existing.read_bytes() == original

    # Comparisons are also version-scoped & immutable on disk
    cmp_v1 = cat.record_comparison(
        study_id="one", comparison_id="summary", extractor_version="v1", payload={"score": 1}
    )
    cmp_orig = cmp_v1.read_bytes()
    assert "v1" in cmp_v1.parts
    # Idempotent repeat succeeds
    assert (
        cat.record_comparison(
            study_id="one", comparison_id="summary", extractor_version="v1", payload={"score": 1}
        )
        == cmp_v1
    )
    # Conflicting write to same version raises & preserves original bytes
    with pytest.raises(FileExistsError):
        cat.record_comparison(
            study_id="one", comparison_id="summary", extractor_version="v1", payload={"score": 999}
        )
    assert cmp_v1.read_bytes() == cmp_orig
    # Different extractor_version persists separately
    cmp_v2 = cat.record_comparison(
        study_id="one", comparison_id="summary", extractor_version="v2", payload={"score": 2}
    )
    assert cmp_v2 != cmp_v1 and cmp_v1.read_bytes() == cmp_orig
    assert cat.rebuild_from_disk()["comparisons_count"] == 2


def test_prompt_selector_recording_independence_and_dedup(tmp_path: Path) -> None:
    # Create synthetic repo layout with Anchor A + 3 candidate slices (2 sharing recording group!)
    anchor_dir = tmp_path / ANCHOR_A_SLICE_REL
    t = np.arange(40 * SR, dtype=np.float64) / float(SR)

    def _write_slice(d: Path, freq: float) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for idx, stem in enumerate(("bass", "drums", "other")):
            sig = (0.06 * np.sin(2.0 * np.pi * (freq + idx * 55.0) * t)).astype(np.float32)
            write_pcm_48k(d / f"{stem}.wav", np.stack([sig, sig], axis=1), subtype="PCM_16")

    _write_slice(anchor_dir, 110.0)
    cand1 = tmp_path / "data/slices/show1_song1_s001"
    cand1_dup = tmp_path / "data/slices/show1_song1_s002"
    cand2 = tmp_path / "data/slices/show2_song2_s001"
    cand3 = tmp_path / "data/slices/show3_song3_s001"
    _write_slice(cand1, 140.0)
    _write_slice(cand1_dup, 145.0)
    _write_slice(cand2, 180.0)
    _write_slice(cand3, 220.0)

    db_path = tmp_path / "prompt_index.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE tracks (
            track_id TEXT PRIMARY KEY, source_mode TEXT, source_path TEXT, mtime_ns INTEGER,
            duration_sec REAL, sample_rate INTEGER, year INTEGER,
            show_date TEXT, venue TEXT, song TEXT
        );
        CREATE TABLE windows (
            window_id INTEGER PRIMARY KEY AUTOINCREMENT, track_id TEXT, start_sec REAL,
            duration_sec REAL, vibe TEXT, quality_score REAL, pulse_score REAL, bpm REAL,
            rms_dbfs REAL, rms_std_db REAL, rms_slope_db REAL, bass_pct REAL, mid_pct REAL,
            high_pct REAL, spectral_flatness REAL, keys_active INTEGER, keys_rel_db REAL,
            dismissed INTEGER, roll_count INTEGER
        );
        """
    )
    rows = [
        ("t1", str(cand1), "2024-06-01", "Song Alpha", "quiet", 0.85, 118.0),
        ("t1b", str(cand1_dup), "2024-06-01", "Song Alpha", "quiet", 0.80, 119.0),
        ("t2", str(cand2), "2024-07-02", "Song Beta", "groove", 0.82, 122.0),
        ("t3", str(cand3), "2024-08-03", "Song Gamma", "build", 0.78, 115.0),
    ]
    for tid, sp, sd, song, vibe, qual, bpm in rows:
        conn.execute(
            "INSERT INTO tracks VALUES (?,?,?,?,?,?,?,?,?,?)",
            (tid, "demixed_accomp", sp, 1, 40.0, 48000, 2024, sd, "Venue", song),
        )
        conn.execute(
            "INSERT INTO windows (track_id, start_sec, duration_sec, vibe, quality_score, "
            "pulse_score, bpm, rms_dbfs, rms_std_db, rms_slope_db, bass_pct, mid_pct, high_pct, "
            "spectral_flatness, keys_active, keys_rel_db, dismissed, roll_count) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                tid,
                5.0,
                10.0,
                vibe,
                qual,
                0.5,
                bpm,
                -18.0,
                1.0,
                0.0,
                30.0,
                50.0,
                20.0,
                0.1,
                1,
                -3.0,
                0,
                0,
            ),
        )
    conn.commit()
    conn.close()

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.n = 0

        def encoder_files_sha256(self) -> dict[str, str]:
            return {"fake.tflite": "0" * 64}

        def encode_12_codes(self, audio_48k: np.ndarray) -> list[int]:
            self.n += 1
            if self.n == 1:
                return list(ANCHOR_A_EXPECTED_K4) + [1, 2, 3, 4, 5, 6, 7, 8]
            return [100 + self.n, 200, 300, 400, 5, 6, 7, 8, 9, 10, 11, 12]

    out = build_prompt_shortlist(
        repo_root=tmp_path,
        prompt_db_path=db_path,
        encode_musiccoca=True,
        max_contrast_b=2,
        max_reserve_c=1,
        tokenizer=_FakeTokenizer(),
    )
    assert out["musiccoca_verified"] is True
    assert out["provisional"] is False
    assert out["anchor_A"]["anchor_k4_verified_exact"] is True
    assert out["pool_audit"]["exclusions"]["duplicate_recording_group"] == 1
    assert len(out["contrast_B_candidates"]) == 2
    assert len(out["reserve_C_candidates_sealed"]) == 1
    b_groups = {c["recording_group_id"] for c in out["contrast_B_candidates"]}
    c_groups = {c["recording_group_id"] for c in out["reserve_C_candidates_sealed"]}
    assert b_groups.isdisjoint(c_groups)
    assert out["anchor_A"]["recording_group_id"] not in (b_groups | c_groups)
    assert make_recording_group_id("2026-04-10", "Big Modern!") == "2026-04-10::big modern"


@pytest.mark.skipif(
    not Path("data/eval/suggest_release/timing.json").is_file(),
    reason="Local legacy pilot WAVs under data/eval/ not present",
)
def test_real_legacy_48_wavs_and_timing_reproduction() -> None:
    from mrt3_goose.experiments.legacy_import import load_legacy_pilots as _load

    corpus = _load(Path("data/eval"), repo_root=Path("."), strict_counts=True)
    assert len(corpus.takes) == 48
    assert corpus.unique_pcm_count == 42
    assert len(corpus.duplicate_pairs) == 6
    assert all(c.passed for c in corpus.prefix_checks)

    # Confirm exact observed first diffs documented in Review Finding #1
    by_key = {(c.pilot, c.seed, c.scope): c for c in corpus.prefix_checks}
    assert (
        by_key[
            ("coherence_pilot", 42, "all_12_conditions_vs_100_100_off")
        ].observed_first_token_diff_step
        == 401
    )
    assert (
        by_key[
            ("coherence_pilot", 1337, "all_12_conditions_vs_100_100_off")
        ].observed_first_token_diff_step
        == 399
    )
    assert (
        by_key[("jfugue_pilot", 42, "overall_all_arms_observed")].observed_first_token_diff_step
        == 205
    )
    assert (
        by_key[("groove_pilot", 42, "overall_all_arms_observed")].observed_first_token_diff_step
        == 6
    )

    # Independent reproduction of suggest_release/timing.json
    sr_pcms: dict[int, dict[str, np.ndarray]] = {}
    for rec in corpus.takes:
        if rec.pilot == "suggest_release":
            sr_pcms.setdefault(rec.seed, {})[rec.arm] = corpus.pcm_by_take_id[rec.take_id]
    repro, b24 = compute_legacy_release_timing(sr_pcms)
    golden = json.loads(Path("data/eval/suggest_release/timing.json").read_text("utf-8"))
    assert verify_legacy_timing_match(repro, golden) == []
    assert b24["42"]["arms"]["swing"]["beat_start"] == 44
    assert b24["42"]["arms"]["swing"]["beat_count"] == 12

    # Explicitly select suggest_release/42_off by take_id (no `or True`)
    takes_by_id = {r.take_id: r for r in corpus.takes}
    assert sha256_pcm_48k(sr_pcms[42]["off"]) == takes_by_id["suggest_release/42_off"].pcm_sha256

    # Gate A regression #4 (importer level): guide tracks are never indexed as style prompts
    for rec in corpus.takes:
        if rec.pilot in ("groove_pilot", "jfugue_pilot"):
            setup = json.loads((Path("data/eval") / rec.pilot / "setup.json").read_text("utf-8"))
            assert rec.prompt_source is None, f"{rec.take_id} fabricated prompt_source"
            assert rec.guide_track_source == setup["track"]
            assert rec.style_codes_raw == [634, 805, 809, 565]
            assert "prompt_source" in rec.missing_fields


@pytest.mark.skipif(
    not Path("data/eval/experiments/run0_fingerprint_v1_rev2/trials.jsonl").is_file(),
    reason="Superseded corrected Run 0 study not yet generated",
)
def test_guide_track_is_not_the_style_prompt_in_corrected_run0_study() -> None:
    """Gate A regression #4 (artifact & catalog level) + preserved prior study check."""
    corrected = Path("data/eval/experiments/run0_fingerprint_v1_rev2")
    rows = [json.loads(line) for line in (corrected / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 48
    conflated = []
    for row in rows:
        if row["pilot"] in ("groove_pilot", "jfugue_pilot"):
            setup = json.loads((Path("data/eval") / row["pilot"] / "setup.json").read_text())
            if row.get("prompt_id") == setup["track"] or row.get("prompt_id") is not None:
                conflated.append(row["trial_id"])
            assert row.get("guide_track_source") == setup["track"]
            assert row.get("prompt_k4") == [634, 805, 809, 565]
    assert not conflated, f"{len(conflated)} guide tracks incorrectly indexed as style prompts"

    # Verify Groove pilot clock provenance is explicitly tagged reference_arm_descriptive
    inv = json.loads((corrected / "legacy_inventory.json").read_text("utf-8"))
    clocks = {(c["pilot"], c["seed"]): c for c in inv["summary"]["clock_provenance"]}
    for seed in (42, 1337):
        gclk = clocks[("groove_pilot", seed)]
        assert gclk["clock_mode"] == "reference_arm_descriptive"
        assert gclk["common_prefix_verified"] is False
        assert gclk["earliest_effective_divergence_step"] == 6
        assert sorted(gclk["arms_violating_common_prefix"]) == ["half", "pad"]

    # Verify preserved prior study stays distinct alongside corrected study in catalog
    if Path("data/eval/experiments/run0_fingerprint_v1/design.json").is_file():
        cat = ExperimentCatalog(
            Path("data/eval/experiments"), repo_root=Path("."), read_only=True
        )
        stats = cat.summary()
        study_ids = {s["study_id"] for s in stats["studies"]}
        assert {"run0_fingerprint_v1", "run0_fingerprint_v1_rev2"}.issubset(study_ids)
        assert stats["trials_count"] >= 96
        assert stats["attempts_count"] >= 96
