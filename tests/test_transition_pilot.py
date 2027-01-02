"""Unit tests for the isolated MRT3 Transition & Groove Pilot (Section 5 of pilot brief).

Covers:
1. Authoritative original-sample <-> 48 kHz / seconds / 25 Hz conversions & deferred 8-frame shift.
2. Half/double-time tracker octave ambiguity & short silence gap interpolation.
3. Duplicate merging & strict train/holdout split isolation.
4. Resumable cache invalidation & independent human annotation recovery across reruns.
5. Synthetic 48 kHz 4-stem fixtures:
   - Pure gain step (+5 dB) with identical rhythm -> NO fill, NO sustained feel change.
   - 1-bar tom/snare fill + hat drop returning to identical pocket -> `fill_return` (`MARK`).
   - Sustained pattern switch at equal level without fill (stable guitar) -> `change_without_fill`.
6. Playback WAV link verification & localhost HTTP blind-audition endpoints.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.transitions.audition_server import (
    PilotAuditionService,
    verify_all_playback_links,
)
from mrt3_goose.transitions.beat_grid import (
    _normalize_octave_and_interpolate_gaps,
    build_beat_and_bar_grid,
)
from mrt3_goose.transitions.detectors import detect_transitions_on_source
from mrt3_goose.transitions.features import extract_bar_features
from mrt3_goose.transitions.inventory import ContiguousStemSource, PerformanceRecord
from mrt3_goose.transitions.store import TransitionPilotStore, build_pilot_listening_queue
from mrt3_goose.transitions.timebase import (
    ANALYSIS_VERSION,
    DEFERRED_LOOKAHEAD_FRAMES,
    FRAME_25HZ_SAMPLES_48K,
    TARGET_SR_48K,
    TimePoint,
    compute_stem_dir_fingerprint,
    orig_to_48k,
    s48k_to_orig,
)


def _synth_hit(sr: int, dur_s: float, freq_hz: float, noise_mix: float = 0.0) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.exp(-t / max(0.008, dur_s * 0.22))
    tone = np.sin(2.0 * np.pi * freq_hz * t)
    if noise_mix > 0.0:
        rng = np.random.default_rng(int(freq_hz * 10))
        tone = (1.0 - noise_mix) * tone + noise_mix * rng.standard_normal(n)
    mono = (tone * env).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _place(buf: np.ndarray, pos: int, hit: np.ndarray, gain: float = 1.0) -> None:
    if pos < 0 or pos >= len(buf):
        return
    end = min(len(buf), pos + len(hit))
    buf[pos:end] += gain * hit[: end - pos]


def _make_synthetic_4stem_clip(
    *,
    n_bars: int = 22,
    bpm: float = 120.0,
    mode: str,
) -> dict[str, np.ndarray]:
    """Synthesize deterministic 48 kHz stereo 4-stem fixtures for detector falsification tests."""
    sr = TARGET_SR_48K
    beat_samps = int(round((60.0 / bpm) * sr))  # 24,000 samples @ 120 BPM
    bar_samps = 4 * beat_samps  # 96,000 samples (2.0 s/bar)
    sub16 = bar_samps // 16
    total = n_bars * bar_samps

    drums = np.zeros((total, 2), dtype=np.float32)
    bass = np.zeros((total, 2), dtype=np.float32)
    other = np.zeros((total, 2), dtype=np.float32)
    guitar = np.zeros((total, 2), dtype=np.float32)

    kick_hit = _synth_hit(sr, 0.09, 62.0)
    snare_hit = _synth_hit(sr, 0.08, 420.0, noise_mix=0.45)
    tom_hit = _synth_hit(sr, 0.085, 195.0, noise_mix=0.10)
    hat_hit = _synth_hit(sr, 0.035, 8200.0, noise_mix=0.75)
    crash_hit = _synth_hit(sr, 0.55, 6400.0, noise_mix=0.85)
    bass_note = _synth_hit(sr, 0.28, 82.41)  # E2
    keys_chord = _synth_hit(sr, 0.35, 329.63)
    gtr_chop = _synth_hit(sr, 0.14, 659.25)

    pivot_bar = 10
    for b in range(n_bars):
        b0 = b * bar_samps
        gain = 2.05 if (mode == "gain_only" and b >= pivot_bar) else 1.0  # +6.2 dB step

        # Guitar stays 100% steady 8th-note comping across the entire clip in all modes
        for s in range(0, 16, 2):
            _place(guitar, b0 + s * sub16, gtr_chop, gain=0.16 * gain)

        if mode == "fill_return" and b == pivot_bar - 1:
            # First half bar 9: normal groove; second half (8..15): tom+snare 16th fill, no hats!
            _place(drums, b0 + 0 * sub16, kick_hit, gain=0.55)
            _place(drums, b0 + 4 * sub16, snare_hit, gain=0.50)
            for s in (0, 2, 4, 6):
                _place(drums, b0 + s * sub16, hat_hit, gain=0.22)
            for s in range(8, 16):
                _place(drums, b0 + s * sub16, tom_hit, gain=0.62)
                if s % 2 == 1:
                    _place(drums, b0 + s * sub16, snare_hit, gain=0.58)
            for q in range(4):
                _place(bass, b0 + q * beat_samps, bass_note, gain=0.40)
            _place(other, b0, keys_chord, gain=0.22)
            continue

        if mode == "fill_return" and b == pivot_bar:
            _place(drums, b0, crash_hit, gain=0.18)

        if mode == "pattern_switch_no_fill" and b >= pivot_bar:
            # Equal-level sustained new feel: half-time snare on Beat 3 (slot 8), syncopated
            # off-beat bass (2, 6, 10, 14), sparse hats (0, 8), scaled for ~0 dB level delta!
            _place(drums, b0 + 0 * sub16, kick_hit, gain=0.66)
            _place(drums, b0 + 10 * sub16, kick_hit, gain=0.52)
            _place(drums, b0 + 8 * sub16, snare_hit, gain=0.72)  # Half-time Beat 3 backbeat
            for s in (0, 8):
                _place(drums, b0 + s * sub16, hat_hit, gain=0.22)
            for s in (2, 6, 10, 14):
                _place(bass, b0 + s * sub16, bass_note, gain=0.44)
            _place(other, b0 + 4 * sub16, keys_chord, gain=0.25)
            _place(other, b0 + 12 * sub16, keys_chord, gain=0.25)
        else:
            # Standard straight 4/4 pocket with clear Beat-1 downbeat emphasis (Beat 1 > Beat 3)
            _place(drums, b0 + 0 * sub16, kick_hit, gain=0.68 * gain)
            _place(drums, b0 + 8 * sub16, kick_hit, gain=0.36 * gain)
            _place(drums, b0 + 4 * sub16, snare_hit, gain=0.50 * gain)
            _place(drums, b0 + 12 * sub16, snare_hit, gain=0.50 * gain)
            for s in range(0, 16, 2):
                _place(drums, b0 + s * sub16, hat_hit, gain=0.20 * gain)
            _place(bass, b0 + 0 * beat_samps, bass_note, gain=0.52 * gain)
            for q in range(1, 4):
                _place(bass, b0 + q * beat_samps, bass_note, gain=0.30 * gain)
            _place(other, b0, keys_chord, gain=0.28 * gain)

    return {"drums": drums, "bass": bass, "other": other, "guitar": guitar}


def _make_dummy_perf_and_source(
    tmp_path: Path, stems: dict[str, np.ndarray], *, split: str = "train", orig_sr: int = 48_000
) -> tuple[PerformanceRecord, ContiguousStemSource]:
    sdir = tmp_path / "stems" / f"perf_{split}__s001"
    sdir.mkdir(parents=True, exist_ok=True)
    for k, arr in stems.items():
        sf.write(str(sdir / f"{k}.wav"), arr, TARGET_SR_48K, subtype="PCM_16")
    fp = compute_stem_dir_fingerprint(sdir)
    n48 = len(stems["drums"])
    orig_total = s48k_to_orig(n48, orig_sr)
    src = ContiguousStemSource(
        source_id=sdir.name,
        performance_id=f"goose__2026-01-01__synthetic_{split}",
        track_id=f"perf_{split}",
        kind="slice_stems",
        stem_dir=str(sdir.relative_to(tmp_path)),
        orig_sr=orig_sr,
        start_sample_48k=0,
        end_sample_48k=n48,
        orig_start_sample=0,
        orig_end_sample=orig_total,
        duration_sec=round(n48 / float(TARGET_SR_48K), 3),
        qa_bucket="green",
        qa_provenance={"bucket": "green"},
        offset_verified=True,
        fingerprint=fp,
    )
    perf = PerformanceRecord(
        performance_id=src.performance_id,
        band="goose",
        era="cotter_2026",
        show_date="2026-01-01",
        venue="Synthetic Lab",
        song=f"Synthetic {split}",
        song_slug=f"synthetic_{split}",
        split=split,
        holdout_reason="test_holdout" if split != "train" else None,
        primary_track_id=src.track_id,
        grouped_track_ids=[src.track_id, f"{src.track_id}_dup48k"],
        authoritative_mix_path=None,
        duplicate_mix_paths=[],
        orig_sr=orig_sr,
        orig_total_samples=orig_total,
        duration_sec=src.duration_sec,
        mix_fingerprint={},
        slice_stems=[src],
    )
    return perf, src


def test_timebase_sample_frame_conversions_and_deferred_lookahead() -> None:
    """Section 2 & 5: exact rational 96k / 48k / 44.1k conversions & unshifted 25 Hz frames."""
    assert DEFERRED_LOOKAHEAD_FRAMES == 8
    # 96 kHz -> 48 kHz exact 2:1 even on 45-minute (>2.5e8 sample) recordings
    orig_96 = 259_200_001  # 2700.0000104 s
    tp_96 = TimePoint.from_orig(orig_96, 96_000, local_bar=12, local_beat_in_bar=2.5)
    assert tp_96.sample_48k == 129_600_001
    assert tp_96.frame_25hz_floor == 129_600_001 // FRAME_25HZ_SAMPLES_48K
    assert tp_96.frame_residual_48k == 1
    assert tp_96.lookahead_shift_applied is False

    # 44.1 kHz <-> 48 kHz round-trip within <= 1 sample
    for s48 in (0, 1920, 7_461_600, 48_000 * 600 + 333):
        orig_44 = s48k_to_orig(s48, 44_100)
        back_48 = orig_to_48k(orig_44, 44_100)
        assert abs(back_48 - s48) <= 1


def test_duplicate_performance_grouping_and_adjacent_event_merging(tmp_path: Path) -> None:
    """Section 1 & 5: duplicate 96k/48k mixes group into 1 performance; adjacent hits merge."""
    from mrt3_goose.transitions.inventory import build_corpus_inventory

    # Create a miniature repo layout with both a 96 kHz original and a 48 kHz duplicate mix
    (tmp_path / "configs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "audio" / "raw_flac_cotter26").mkdir(parents=True)
    (tmp_path / "audio" / "raw_flac_cotter26_48k").mkdir(parents=True)

    cname = "2026-04-10__Asheville__08_Elmeg_The_Wise.flac"
    sf.write(
        str(tmp_path / "audio" / "raw_flac_cotter26" / cname),
        np.zeros((96_000 * 2, 2), dtype=np.float32),
        96_000,
    )
    sf.write(
        str(tmp_path / "audio" / "raw_flac_cotter26_48k" / cname),
        np.zeros((48_000 * 2, 2), dtype=np.float32),
        48_000,
    )
    manifest = [
        {
            "canonical_name": cname,
            "track_id": "raw_flac_cotter26__2026_04_10_asheville_08_elmeg_the_wise",
            "date": "2026-04-10",
            "venue": "Asheville",
            "song": "Elmeg The Wise",
            "status": "keep",
        }
    ]
    (tmp_path / "data" / "cotter2026_ingest_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    inv = build_corpus_inventory(tmp_path)
    assert len(inv) == 1
    rec = inv["goose__2026-04-10__elmeg_the_wise"]
    assert rec.orig_sr == 96_000
    assert rec.authoritative_mix_path == f"audio/raw_flac_cotter26/{cname}"
    assert f"audio/raw_flac_cotter26_48k/{cname}" in rec.duplicate_mix_paths

    # Adjacent 2-bar fill trigger merges cleanly into single peak candidate with provenance
    stems = _make_synthetic_4stem_clip(n_bars=22, bpm=120.0, mode="fill_return")
    # Also add a secondary fill in bar 8 so bars 9 & 10 are adjacent fill candidates
    sub16 = (4 * int(round((60.0 / 120.0) * TARGET_SR_48K))) // 16
    tom_hit = _synth_hit(TARGET_SR_48K, 0.085, 195.0, noise_mix=0.10)
    b8 = 8 * 16 * sub16
    for s in range(8, 16):
        _place(stems["drums"], b8 + s * sub16, tom_hit, gain=0.50)

    perf, src = _make_dummy_perf_and_source(tmp_path, stems)
    mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    grid, _ = build_beat_and_bar_grid(
        source_id=src.source_id,
        orig_sr=perf.orig_sr,
        offset_48k_in_recording=0,
        mix_mono_48k=mix_m,
        drums_mono_48k=stems["drums"].mean(axis=1),
        bass_mono_48k=stems["bass"].mean(axis=1),
        harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
    )
    feats, _ = extract_bar_features(
        grid=grid, offset_48k_in_recording=0, stems_48k=stems, mix_48k=None
    )
    cands, stats = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf,
        source=src,
        source_tier="M1_slice_stems",
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )
    assert stats["adjacent_overlap_merges"] >= 1
    fill_cands = [c for c in cands if c.pilot_group == "fill_return"]
    assert len(fill_cands) == 1
    assert "merged_adjacent_candidate" in fill_cands[0].inferred_outcomes


def test_half_double_time_ambiguity_and_short_gap_interpolation() -> None:
    """Section 2 & 5: tracker 2x/0.5x octave flips and <=2-bar gap interpolation."""
    # Steady 120 BPM = 50 frames per beat at 100 Hz
    true_beats = list(range(0, 20 * 50, 50))
    # Inject a doubled beat (+25 frames) around beat 6, a half-time skip (missing beat 10),
    # and a 2-beat silence gap (missing beats 14 & 15 with zero onset energy)
    corrupted = (
        true_beats[:6]
        + [true_beats[5] + 25, true_beats[6]]
        + true_beats[7:10]
        + [true_beats[11], true_beats[12], true_beats[13]]
        + [true_beats[16], true_beats[17], true_beats[18], true_beats[19]]
    )
    oenv = np.ones(1100, dtype=np.float32) * 0.8
    # Zero out onset energy during the silence gap around beats 14-15 (frames 700..750)
    oenv[685:765] = 0.0

    cleaned, amb_idx, interp_idx = _normalize_octave_and_interpolate_gaps(
        np.asarray(corrupted, dtype=np.int64), oenv
    )
    ibis = np.diff(cleaned)
    assert np.all((ibis >= 45) & (ibis <= 55)), f"Expected normalized ~50-frame IBIs, got {ibis}"
    assert len(amb_idx) >= 1, "Expected tempo_ambiguity_flag on 2x/0.5x tracker glitch"
    assert len(interp_idx) >= 2, "Expected interpolated beats across 2-beat silence gap"


def test_synthetic_fixture_gain_only_step_is_not_feel_change_or_fill(tmp_path: Path) -> None:
    """Section 5 fixture 1: +5 dB step with identical pattern -> unfilled step, NO feel change."""
    stems = _make_synthetic_4stem_clip(n_bars=22, bpm=120.0, mode="gain_only")
    perf, src = _make_dummy_perf_and_source(tmp_path, stems)
    mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    grid, _ = build_beat_and_bar_grid(
        source_id=src.source_id,
        orig_sr=perf.orig_sr,
        offset_48k_in_recording=0,
        mix_mono_48k=mix_m,
        drums_mono_48k=stems["drums"].mean(axis=1),
        bass_mono_48k=stems["bass"].mean(axis=1),
        harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
    )
    feats, _ = extract_bar_features(
        grid=grid, offset_48k_in_recording=0, stems_48k=stems, mix_48k=None
    )
    cands, _ = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf,
        source=src,
        source_tier="M1_slice_stems",
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )
    step_cands = [c for c in cands if c.recorded_observations["delta_level_db"] >= 3.5]
    assert len(step_cands) >= 1, "Expected unfilled +5 dB gain step to be detected"
    for sc in step_cands:
        assert sc.inferred_outcomes["fill_present"] is False
        assert sc.inferred_outcomes["sustained_feel_changed"] is False


def test_synthetic_fixture_one_bar_fill_returning_to_same_groove(tmp_path: Path) -> None:
    """Section 5 fixture 2: 1-bar tom/snare fill + hat drop back to same pocket -> fill_return."""
    stems = _make_synthetic_4stem_clip(n_bars=22, bpm=120.0, mode="fill_return")
    perf, src = _make_dummy_perf_and_source(tmp_path, stems)
    mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    grid, _ = build_beat_and_bar_grid(
        source_id=src.source_id,
        orig_sr=perf.orig_sr,
        offset_48k_in_recording=0,
        mix_mono_48k=mix_m,
        drums_mono_48k=stems["drums"].mean(axis=1),
        bass_mono_48k=stems["bass"].mean(axis=1),
        harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
    )
    feats, _ = extract_bar_features(
        grid=grid, offset_48k_in_recording=0, stems_48k=stems, mix_48k=None
    )
    cands, stats = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf,
        source=src,
        source_tier="M1_slice_stems",
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )
    fill_ret = [c for c in cands if c.pilot_group == "fill_return"]
    assert len(fill_ret) >= 1, (
        f"Expected fill_return candidate, got {[c.pilot_group for c in cands]}"
    )
    best = fill_ret[0]
    assert best.inferred_outcomes["fill_present"] is True
    assert best.inferred_outcomes["sustained_feel_changed"] is False
    assert best.inferred_outcomes["provisional_fable_cue"] == "MARK"
    assert stats["two_by_two_comparable_level"]["fill_present__groove_retained"] >= 1


def test_synthetic_fixture_sustained_pattern_switch_equal_level_without_fill(
    tmp_path: Path,
) -> None:
    """Section 5 fixture 3: equal-level switch w/o fill & stable gtr -> change_without_fill."""
    stems = _make_synthetic_4stem_clip(n_bars=22, bpm=120.0, mode="pattern_switch_no_fill")
    perf, src = _make_dummy_perf_and_source(tmp_path, stems)
    mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    grid, _ = build_beat_and_bar_grid(
        source_id=src.source_id,
        orig_sr=perf.orig_sr,
        offset_48k_in_recording=0,
        mix_mono_48k=mix_m,
        drums_mono_48k=stems["drums"].mean(axis=1),
        bass_mono_48k=stems["bass"].mean(axis=1),
        harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
    )
    feats, _ = extract_bar_features(
        grid=grid, offset_48k_in_recording=0, stems_48k=stems, mix_48k=None
    )
    cands, stats = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf,
        source=src,
        source_tier="M1_slice_stems",
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )
    no_fill_chg = [c for c in cands if c.pilot_group == "change_without_fill"]
    diag = [(c.bar_index, c.pilot_group, c.recorded_observations["delta_level_db"]) for c in cands]
    assert len(no_fill_chg) >= 1, f"Expected change_without_fill candidate, got {diag}"
    best = no_fill_chg[0]
    assert best.inferred_outcomes["fill_present"] is False
    assert best.inferred_outcomes["sustained_feel_changed"] is True
    assert best.inferred_outcomes["persists_4_bars"] is True
    assert best.inferred_outcomes["confounders"]["guitar_rhythm_stable"] is True
    assert abs(float(best.recorded_observations["delta_level_db"])) <= 1.5
    assert stats["two_by_two_comparable_level"]["fill_absent__groove_changed"] >= 1


def test_split_isolation_cache_invalidation_annotation_recovery_and_playback_links(
    tmp_path: Path,
) -> None:
    """Section 5: holdout isolation, cache invalidation, annotation survival, & HTTP WAV links."""
    stems = _make_synthetic_4stem_clip(n_bars=30, bpm=120.0, mode="fill_return")
    perf_train, src_train = _make_dummy_perf_and_source(tmp_path, stems, split="train")
    perf_ho, src_ho = _make_dummy_perf_and_source(tmp_path, stems, split="holdout")

    store = TransitionPilotStore(tmp_path / "work" / "pilot_index.sqlite")
    store.upsert_performance(perf_train)
    store.upsert_performance(perf_ho)

    mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    grid, _ = build_beat_and_bar_grid(
        source_id=src_train.source_id,
        orig_sr=perf_train.orig_sr,
        offset_48k_in_recording=0,
        mix_mono_48k=mix_m,
        drums_mono_48k=stems["drums"].mean(axis=1),
        bass_mono_48k=stems["bass"].mean(axis=1),
        harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
    )
    feats, _ = extract_bar_features(
        grid=grid, offset_48k_in_recording=0, stems_48k=stems, mix_48k=None
    )
    cands_tr, stats_tr = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf_train,
        source=src_train,
        source_tier="M1_slice_stems",
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )
    cands_ho, stats_ho = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf_ho,
        source=src_ho,
        source_tier="M1_slice_stems",
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )

    store.save_source_analysis(
        source_id=src_train.source_id,
        performance_id=perf_train.performance_id,
        source_tier="M1_slice_stems",
        fingerprint_sha="sha_v1",
        grid_dict=grid.to_dict(),
        stats_dict=stats_tr,
        candidates=cands_tr,
        analysis_version=ANALYSIS_VERSION,
    )
    store.save_source_analysis(
        source_id=src_ho.source_id,
        performance_id=perf_ho.performance_id,
        source_tier="M1_slice_stems",
        fingerprint_sha="sha_ho",
        grid_dict=grid.to_dict(),
        stats_dict=stats_ho,
        candidates=cands_ho,
        analysis_version=ANALYSIS_VERSION,
    )

    # 1. Cache hit & invalidation checks
    assert store.is_source_cached(src_train.source_id, "sha_v1", ANALYSIS_VERSION) is True
    assert store.is_source_cached(src_train.source_id, "sha_modified", ANALYSIS_VERSION) is False
    assert store.is_source_cached(src_train.source_id, "sha_v1", "0.2.0-bumped") is False

    # 2. Split isolation: holdout candidates excluded from queue, and direct holdout save blocked
    all_c = store.load_candidates()
    queue, _ = build_pilot_listening_queue(
        performances=[perf_train, perf_ho],
        m1_candidates=all_c,
        m2_candidates=[],
        grids_by_source={src_train.source_id: grid.to_dict()},
        num_random_excerpts=1,
    )
    assert len(queue) >= 2
    assert all(q["split"] == "train" for q in queue)
    assert all(q["performance_id"] == perf_train.performance_id for q in queue)
    with pytest.raises(AssertionError, match="Holdout leakage blocked"):
        store.save_listening_queue([{**queue[0], "split": "holdout"}])

    store.save_listening_queue(queue)

    # 3. Independent annotation recovery across full detector rerun (deletes & rewrites candidates!)
    q0 = queue[0]
    store.save_annotation(
        performance_id=q0["performance_id"],
        anchor_orig_sample=int(q0["anchor_orig_sample"]),
        orig_sr=int(q0["orig_sr"]),
        verdict="accept",
        relabel_group="fill_return",
        relabel_cue="MARK",
        meter_note="4_4_ok",
        onset_correction_ms=-28.5,
        blind_revealed=True,
        notes="Crisp tom fill back to groove",
        candidate_id_hint=q0["candidate_id"],
        queue_id_hint=q0["queue_id"],
    )
    # Rerun save_source_analysis (wipes & replaces `candidates` rows for src_train)
    store.save_source_analysis(
        source_id=src_train.source_id,
        performance_id=perf_train.performance_id,
        source_tier="M1_slice_stems",
        fingerprint_sha="sha_v2",
        grid_dict=grid.to_dict(),
        stats_dict=stats_tr,
        candidates=cands_tr,
        analysis_version=ANALYSIS_VERSION,
    )
    recovered_q = store.load_listening_queue()
    anns0 = recovered_q[0]["matched_annotations"]
    assert len(anns0) == 1
    assert anns0[0]["verdict"] == "accept"
    assert anns0[0]["onset_correction_ms"] == pytest.approx(-28.5)
    assert anns0[0]["notes"] == "Crisp tom fill back to groove"

    # 4. Programmatic link verification + in-memory HTTP handler dispatch (sandbox-safe, 0 sockets)
    service = PilotAuditionService(tmp_path, store)
    link_rep = verify_all_playback_links(service)
    assert link_rep["all_ok"] is True and link_rep["links_checked"] >= 4

    from mrt3_goose.transitions.audition_server import make_audition_handler

    handler_cls = make_audition_handler(service)

    def _dispatch_raw_http(raw_req: bytes) -> tuple[int, bytes]:
        rfile = io.BytesIO(raw_req)
        wfile = io.BytesIO()

        class _DummySock:
            def makefile(self, mode: str, *args: object, **kwargs: object) -> io.BytesIO:
                return rfile if "r" in mode else wfile

            def sendall(self, data: bytes) -> None:
                wfile.write(data)

        handler_cls(_DummySock(), ("127.0.0.1", 0), None)  # type: ignore[arg-type]
        raw_resp = wfile.getvalue()
        head, body = raw_resp.split(b"\r\n\r\n", 1)
        status_code = int(head.splitlines()[0].split()[1])
        return status_code, body

    st_root, body_root = _dispatch_raw_http(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
    assert st_root == 200 and b"Strict Blind Lock Active" in body_root

    wav_path = f"/api/audio?queue_id={q0['queue_id']}&span=quick&bus=band_gtr_m6&click=1"
    st_wav, body_wav = _dispatch_raw_http(
        f"GET {wav_path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
    )
    assert st_wav == 200
    info = sf.info(io.BytesIO(body_wav))
    assert info.samplerate == TARGET_SR_48K and info.channels == 2 and info.frames > 48_000

    ann_bytes = json.dumps(
        {
            "performance_id": q0["performance_id"],
            "anchor_orig_sample": q0["anchor_orig_sample"] + 480,
            "orig_sr": q0["orig_sr"],
            "verdict": "accept",
            "notes": "updated over HTTP",
        }
    ).encode("utf-8")
    post_req = (
        b"POST /api/annotate HTTP/1.1\r\nHost: localhost\r\n"
        + f"Content-Length: {len(ann_bytes)}\r\n\r\n".encode()
        + ann_bytes
    )
    st_post, body_post = _dispatch_raw_http(post_req)
    assert st_post == 200 and json.loads(body_post.decode("utf-8"))["ok"] is True


def test_opaque_blind_lock_6field_ratings_port_8788_and_clock_diagnostics(
    tmp_path: Path,
) -> None:
    """0.1.1 follow-up: opaque IDs, server-side blind redaction, 6 fields, port 8788, & clock."""
    from mrt3_goose.transitions.audition_server import DEFAULT_AUDITION_PORT, make_audition_handler
    from mrt3_goose.transitions.diagnostics import score_bar_against_true_downbeats

    assert DEFAULT_AUDITION_PORT == 8788

    # 1. Verify downbeat scorer separates exact downbeat, wrong phase, wrong beat, and 2x/0.5x
    true_dbs = [2.0, 4.0, 6.0, 8.0]  # 120 BPM -> beat=0.5s, bar=2.0s
    assert (
        score_bar_against_true_downbeats(
            pred_downbeat_sec=4.012, pred_bpm=120.2, true_downbeats_sec=true_dbs, true_bpm=120.0
        )["outcome"]
        == "correct_downbeat"
    )
    assert (
        score_bar_against_true_downbeats(
            pred_downbeat_sec=5.005, pred_bpm=120.0, true_downbeats_sec=true_dbs, true_bpm=120.0
        )["outcome"]
        == "wrong_bar_phase"
    )
    assert (
        score_bar_against_true_downbeats(
            pred_downbeat_sec=4.750, pred_bpm=120.0, true_downbeats_sec=true_dbs, true_bpm=120.0
        )["outcome"]
        == "wrong_beat"
    )
    assert (
        score_bar_against_true_downbeats(
            pred_downbeat_sec=4.000, pred_bpm=240.0, true_downbeats_sec=true_dbs, true_bpm=120.0
        )["outcome"]
        == "half_or_double_tempo"
    )

    # 2. Verify 4-arm clock flags preserve independent raw trackers & provisional feel fields exist
    stems = _make_synthetic_4stem_clip(n_bars=26, bpm=120.0, mode="pattern_switch_no_fill")
    perf, src = _make_dummy_perf_and_source(tmp_path, stems, split="train")
    mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    for lpc, sltp in ((False, False), (True, False), (False, True), (True, True)):
        g_arm, _ = build_beat_and_bar_grid(
            source_id=src.source_id,
            orig_sr=perf.orig_sr,
            offset_48k_in_recording=0,
            mix_mono_48k=mix_m,
            drums_mono_48k=stems["drums"].mean(axis=1),
            bass_mono_48k=stems["bass"].mean(axis=1),
            harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
            local_phase_continuity=lpc,
            shared_local_tempo_prior=sltp,
        )
        assert len(g_arm.raw_drums_beats_48k) > 10
        assert len(g_arm.raw_mix_independent_beats_48k) > 10

    feats, _ = extract_bar_features(
        grid=g_arm, offset_48k_in_recording=0, stems_48k=stems, mix_48k=None
    )
    cands, stats = detect_transitions_on_source(
        repo_root=tmp_path,
        perf=perf,
        source=src,
        source_tier="M1_slice_stems",
        grid=g_arm,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
    )
    chg = [c for c in cands if c.pilot_group == "change_without_fill"][0]
    assert "provisional_feel_subbucket" in chg.inferred_outcomes
    assert "outcome_lasts_4_bars_after_landing" in chg.inferred_outcomes
    assert chg.inferred_outcomes["arrival_shape"] in ("exact_downbeat", "gradual_shift")
    assert len(stats["comparable_change_records"]) >= 1

    # 3. Verify server-side blind redaction BEFORE rating and full unlock AFTER 6-field rating
    store = TransitionPilotStore(tmp_path / "blind_work" / "pilot_index.sqlite")
    store.upsert_performance(perf)
    store.save_source_analysis(
        source_id=src.source_id,
        performance_id=perf.performance_id,
        source_tier="M1_slice_stems",
        fingerprint_sha="sha_blind",
        grid_dict=g_arm.to_dict(),
        stats_dict=stats,
        candidates=cands,
        analysis_version=ANALYSIS_VERSION,
    )
    q_items, _ = build_pilot_listening_queue(
        performances=[perf],
        m1_candidates=store.load_candidates(),
        m2_candidates=[],
        grids_by_source={src.source_id: g_arm.to_dict()},
        num_random_excerpts=1,
    )
    store.save_listening_queue(q_items)
    for it in q_items:
        assert it["queue_id"].startswith(("clip_", "exc_"))
        assert "synthetic" not in it["queue_id"]

    service = PilotAuditionService(tmp_path, store)
    handler_cls = make_audition_handler(service)

    def _dispatch(raw_req: bytes) -> tuple[int, bytes]:
        rf, wf = io.BytesIO(raw_req), io.BytesIO()

        class _Sock:
            def makefile(self, mode: str, *a: object, **kw: object) -> io.BytesIO:
                return rf if "r" in mode else wf

            def sendall(self, data: bytes) -> None:
                wf.write(data)

        handler_cls(_Sock(), ("127.0.0.1", 0), None)  # type: ignore[arg-type]
        head, body = wf.getvalue().split(b"\r\n\r\n", 1)
        return int(head.splitlines()[0].split()[1]), body

    _, q_body_pre = _dispatch(b"GET /api/queue HTTP/1.1\r\nHost: localhost\r\n\r\n")
    pre_items = json.loads(q_body_pre.decode("utf-8"))["items"]
    clip_pre = next(x for x in pre_items if x["queue_kind"] == "curated_candidate")
    assert clip_pre["is_rated"] is False
    for forbidden in ("song", "band", "performance_id", "source_id", "target_group", "candidate"):
        assert forbidden not in clip_pre

    # Requesting click=1 & meta_only=1 while unrated MUST force click=False and hide T* marker
    m_url_pre = f"/api/audio?queue_id={clip_pre['queue_id']}&span=persistence&click=1&meta_only=1"
    _, m_body_pre = _dispatch(f"GET {m_url_pre} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
    meta_pre = json.loads(m_body_pre.decode("utf-8"))
    assert meta_pre["click"] is False
    assert meta_pre["marker_sec_in_clip"] is None
    assert meta_pre["bar_lines_sec_in_clip"] == []
    assert meta_pre["requested_post_bars"] >= 6

    # Submit 6-field blind rating by opaque queue_id ONLY -> unlocks prediction & click!
    rate_payload = json.dumps(
        {
            "queue_id": clip_pre["queue_id"],
            "span": "persistence",
            "verdict": "accept",
            "setup_fill": "none",
            "arrival_rating": "exact_downbeat",
            "pocket_change": "sustained_new_pocket",
            "persistence_rating": "4_plus_bars",
            "first_audible_change_sec": 16.02,
            "listener_confidence": "high",
            "notes": "Blind half-time switch",
        }
    ).encode("utf-8")
    st_rate, _ = _dispatch(
        b"POST /api/annotate HTTP/1.1\r\nHost: localhost\r\n"
        + f"Content-Length: {len(rate_payload)}\r\n\r\n".encode()
        + rate_payload
    )
    assert st_rate == 200

    _, q_body_post = _dispatch(b"GET /api/queue HTTP/1.1\r\nHost: localhost\r\n\r\n")
    post_items = json.loads(q_body_post.decode("utf-8"))["items"]
    clip_post = next(x for x in post_items if x["queue_id"] == clip_pre["queue_id"])
    assert clip_post["is_rated"] is True
    assert clip_post["candidate"]["pilot_group"] in ("change_without_fill", "controls")
    saved_ann = clip_post["matched_annotations"][0]
    assert saved_ann["setup_fill"] == "none"
    assert saved_ann["pocket_change"] == "sustained_new_pocket"
    assert saved_ann["persistence_rating"] == "4_plus_bars"
    assert saved_ann["first_audible_change_sec"] == pytest.approx(16.02)
    assert saved_ann["listener_confidence"] == "high"
    assert "Blind half-time switch" in saved_ann["raw_rating_json"]

    _, m_body_post = _dispatch(f"GET {m_url_pre} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
    meta_post = json.loads(m_body_post.decode("utf-8"))
    assert meta_post["click"] is True
    assert meta_post["marker_sec_in_clip"] is not None
    assert len(meta_post["bar_lines_sec_in_clip"]) >= 8
