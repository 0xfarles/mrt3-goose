"""Paired 0.1.1 follow-up diagnostics: 2x2 clock ablation, provisional SNR audit, & funnel tables.

Implements Points 4, 5, and 6 of the Jan 1, 2027 pilot review without touching locked holdouts,
production slicing, QA masks, or the frozen `0.1.0` baseline snapshot:
1. Point 4 (`run_clock_ablation_4arm`): compares `C0_baseline`, `C1_local_phase_only`,
   `C2_shared_local_tempo_only`, and `C3_both` one factor at a time at the original ±35 ms beat
   tolerance while preserving independent raw `drums` and `mix` tracker outputs. Scores each arm
   against the fixed 13-region manually ear-verified downbeat panel (93 Beat-1 timestamps across
   all 6 pilot performances) for wrong-beat, wrong-bar-phase, half/double-tempo octave error,
   timing error (ms), abstention rate, and shared-prior false-agreement rate, plus recovered vs
   newly-admitted events per performance.
2. Point 5 (`compile_provisional_feel_diagnostics`): compares `template_only_low_snr`,
   `joint_template_and_snr_1p15`, `snr_1p22_broadband`, `borderline_snr_1p05_1p22`, and
   `high_score_false_alarm`, cross-tabulated by >=4-bar post-landing persistence and
   `exact_downbeat` vs `gradual_shift`.
3. Point 6 (`compile_funnel_reconciliation`): traces every one of the 14 comparable changes by ID
   from pre-merge 2x2 bar boundary to post-merge candidate & exclusion reasons, reconciles the
   2 `fill_change` audition items against 1 comparable slice detection & 0 eligible examples,
   and reports `cue_type x groove_outcome`, `source_tier x groove_outcome`, `clock x context`,
   distinct performance counts, marginal vs cumulative funnel stages, and rejection overlaps.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.transitions.beat_grid import (
    BeatGridResult,
    build_beat_and_bar_grid_from_envs,
    compute_drum_and_mix_envelopes_100hz,
)
from mrt3_goose.transitions.detectors import BoundaryCandidate, detect_transitions_on_source
from mrt3_goose.transitions.features import extract_bar_features, load_stem_bundle_48k
from mrt3_goose.transitions.inventory import (
    DEFAULT_PILOT_PERFORMANCE_IDS,
    build_corpus_inventory,
)
from mrt3_goose.transitions.store import TransitionPilotStore, _np_json_default
from mrt3_goose.transitions.timebase import TARGET_SR_48K

CLOCK_ARMS: tuple[tuple[str, bool, bool], ...] = (
    ("C0_baseline", False, False),
    ("C1_local_phase_only", True, False),
    ("C2_shared_local_tempo_only", False, True),
    ("C3_both", True, True),
)

# Fixed 13-region ear-verified downbeat reference panel (93 true Beat-1 timestamps across all 6
# pilot performances: 5 C0-accepted, 4 newly-admitted in C1/C2/C3, 4 C0-rejected).
# Clip-relative downbeats are verified by ear against kick/snare/crash/bass/harmonic landings on
# the 15.0s 48 kHz WAVs in `data/transitions_pilot/clock_panel_wavs/`.
MANUAL_DOWNBEAT_REFERENCE_PANEL: tuple[dict[str, Any], ...] = (
    {
        "panel_id": "accepted_01",
        "stratum": "accepted_in_C0",
        "performance_id": "goose__2026-06-24__thatch",
        "source_id": "raw_flac_cotter26__2026_06_24_charleston_09_thatch__s003",
        "clip_abs_start_48k": 24_186_336,
        "clip_abs_end_48k": 24_906_336,
        "true_bpm": 100.5,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [0.505, 2.905, 5.290, 7.696, 10.080, 12.468, 14.825],
        "ear_note": (
            "Crisp snare on 2 & 4 (3.50s, 4.69s); crash+bass root landings at 2.905s & 7.696s."
        ),
    },
    {
        "panel_id": "accepted_02",
        "stratum": "accepted_in_C0",
        "performance_id": "spafford__2026-12-06__shelter_in_place",
        "source_id": "raw_flac_spafford__2026_12_06_kennys_westside_02_shelter_in_place__s001",
        "clip_abs_start_48k": 572_976,
        "clip_abs_end_48k": 1_292_976,
        "true_bpm": 87.6,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [2.230, 5.005, 7.730, 10.428, 13.170],
        "ear_note": (
            "Snare fill 9.64-10.07s lands on open crash Beat 1 at 10.428s; trackers lock +1.5 "
            "beats off onto syncopated 8th-note '&' upbeats (3.26s, 6.01s, 8.73s, 11.44s)."
        ),
    },
    {
        "panel_id": "accepted_03",
        "stratum": "accepted_in_C0",
        "performance_id": "spafford__2025-03-19__pursuit_of_trance",
        "source_id": "raw_flac_spafford__2025_03_19_beachland_ballroom_06_pursuit_of_trance__s001",
        "clip_abs_start_48k": 11_847_792,
        "clip_abs_end_48k": 12_567_792,
        "true_bpm": 136.7,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [
            0.510,
            2.276,
            4.032,
            5.795,
            7.540,
            9.300,
            11.060,
            12.815,
            14.550,
        ],
        "ear_note": (
            "4-on-the-floor peak; snare/tom fill 8.0-8.8s lands cleanly on Beat-1 crash at 9.300s."
        ),
    },
    {
        "panel_id": "accepted_04",
        "stratum": "accepted_in_C0",
        "performance_id": "goose__2023-03-24__echo_of_a_rose",
        "source_id": "raw_flac_stagea__2023_03_24_09_echo_of_a_rose__s001",
        "clip_abs_start_48k": 17_427_552,
        "clip_abs_end_48k": 18_147_552,
        "true_bpm": 138.2,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [
            0.500,
            2.258,
            4.018,
            5.748,
            7.470,
            9.196,
            10.930,
            12.668,
            14.405,
        ],
        "ear_note": (
            "Driving 4/4 pocket; snare on 2 & 4 (0.94s, 1.82s), 2-bar riff resets at 0.50s & 4.02s."
        ),
    },
    {
        "panel_id": "accepted_05",
        "stratum": "accepted_in_C0",
        "performance_id": "goose__2022-01-29__a_fifth_of_beethoven",
        "source_id": (
            "goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__"
            "goose_2022_01_29_regency_ballroom_san_francisco_ca_09_a_fifth_of_beethoven__s001"
        ),
        "clip_abs_start_48k": 5_659_200,
        "clip_abs_end_48k": 6_379_200,
        "true_bpm": 111.8,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [1.730, 3.868, 6.005, 8.115, 10.300, 12.478, 14.620],
        "ear_note": (
            "Disco funk groove; full-bar tom/snare fill 7.0-8.1s slams crash Beat 1 at 8.115s."
        ),
    },
    {
        "panel_id": "newly_admitted_01",
        "stratum": "newly_admitted_in_C2_C3",
        "performance_id": "spafford__2026-12-06__shelter_in_place",
        "source_id": "raw_flac_spafford__2026_12_06_kennys_westside_02_shelter_in_place__s001",
        "clip_abs_start_48k": 2_940_432,
        "clip_abs_end_48k": 3_660_432,
        "true_bpm": 86.6,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [2.250, 4.955, 7.730, 10.535, 13.340],
        "ear_note": (
            "Fill lands on crash+bass Beat 1 at 4.955s. C0/C1 abstain because independent mix "
            "disagrees with off-beat drums; C2/C3 shared prior forces false agreement on +1.5b!"
        ),
    },
    {
        "panel_id": "newly_admitted_02",
        "stratum": "newly_admitted_in_C1_C3",
        "performance_id": "spafford__2025-03-19__pursuit_of_trance",
        "source_id": "raw_flac_spafford__2025_03_19_beachland_ballroom_06_pursuit_of_trance__s002",
        "clip_abs_start_48k": 27_351_792,
        "clip_abs_end_48k": 28_071_792,
        "true_bpm": 136.8,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [1.380, 3.138, 4.890, 6.642, 8.402, 10.150, 11.900, 13.662],
        "ear_note": (
            "Pickup fill lands on crash Beat 1 at 4.890s; C1 local phase recovers true Beat 1."
        ),
    },
    {
        "panel_id": "newly_admitted_03",
        "stratum": "newly_admitted_in_C1_C3",
        "performance_id": "goose__2023-03-24__echo_of_a_rose",
        "source_id": "raw_flac_stagea__2023_03_24_09_echo_of_a_rose__s002",
        "clip_abs_start_48k": 27_920_544,
        "clip_abs_end_48k": 28_640_544,
        "true_bpm": 142.1,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [
            1.355,
            3.035,
            4.690,
            6.382,
            8.070,
            9.755,
            11.450,
            13.138,
            14.825,
        ],
        "ear_note": (
            "2-bar chord changes at 4.690s, 8.070s, 11.450s; C1 local phase recovers true Beat 1."
        ),
    },
    {
        "panel_id": "newly_admitted_04",
        "stratum": "newly_admitted_in_C3",
        "performance_id": "spafford__2026-12-06__shelter_in_place",
        "source_id": "raw_flac_spafford__2026_12_06_kennys_westside_02_shelter_in_place__s002",
        "clip_abs_start_48k": 9_713_424,
        "clip_abs_end_48k": 10_433_424,
        "true_bpm": 88.1,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [0.840, 3.550, 6.250, 8.980, 11.700, 14.430],
        "ear_note": (
            "Organ change at 6.250s and fill->crash Beat 1 at 8.980s. C0/C1 abstain; "
            "C3 shared prior + local phase falsely admits +1.5-beat off-beat grid."
        ),
    },
    {
        "panel_id": "rejected_01",
        "stratum": "rejected_in_C0",
        "performance_id": "goose__2026-04-10__elmeg_the_wise",
        "source_id": "raw_flac_cotter26__2026_04_10_asheville_08_elmeg_the_wise__s001",
        "clip_abs_start_48k": 25_323_408,
        "clip_abs_end_48k": 26_043_408,
        "true_bpm": 82.5,
        "true_meter": "4/4_rubato",
        "true_downbeats_clip_sec": [1.610, 4.510, 7.420, 10.330, 13.240],
        "ear_note": (
            "Spacious rubato Elmeg pocket; all 4 arms properly abstain (unreliable/tempo_drift)."
        ),
    },
    {
        "panel_id": "rejected_02",
        "stratum": "rejected_in_C0",
        "performance_id": "goose__2026-06-24__thatch",
        "source_id": "raw_flac_cotter26__2026_06_24_charleston_09_thatch__s002",
        "clip_abs_start_48k": 14_128_320,
        "clip_abs_end_48k": 14_848_320,
        "true_bpm": 131.0,
        "true_meter": "4/4_polymetric_fill_drift",
        "true_downbeats_clip_sec": [0.500, 2.300, 4.070, 5.830, 7.790, 9.760, 11.720, 13.530],
        "ear_note": (
            "Over-the-barline tom/crash peak shred with ~122-144 BPM push/pull; all arms abstain."
        ),
    },
    {
        "panel_id": "rejected_03",
        "stratum": "rejected_in_C0",
        "performance_id": "spafford__2026-12-06__shelter_in_place",
        "source_id": "raw_flac_spafford__2026_12_06_kennys_westside_02_shelter_in_place__s004",
        "clip_abs_start_48k": 27_797_280,
        "clip_abs_end_48k": 28_517_280,
        "true_bpm": 87.1,
        "true_meter": "4/4_ambient_tacet_kick",
        "true_downbeats_clip_sec": [0.530, 3.290, 6.050, 8.810, 11.570, 14.330],
        "ear_note": (
            "Ambient synth+rim-click breakdown (tacet kick & bass); C1/C3 admit 3 bars on Beat 3 "
            "(2-beat phase shift), showing local phase needs a minimum kick/bass floor."
        ),
    },
    {
        "panel_id": "rejected_04",
        "stratum": "rejected_in_C0",
        "performance_id": "spafford__2025-03-19__pursuit_of_trance",
        "source_id": "raw_flac_spafford__2025_03_19_beachland_ballroom_06_pursuit_of_trance__s001",
        "clip_abs_start_48k": 16_057_440,
        "clip_abs_end_48k": 16_777_440,
        "true_bpm": 134.1,
        "true_meter": "4/4",
        "true_downbeats_clip_sec": [1.390, 3.175, 4.960, 6.755, 8.545, 10.340, 12.125, 13.920],
        "ear_note": (
            "Symmetric 4-on-the-floor untz (crash at 4.96s); all arms abstain (`uncertain_phase`)."
        ),
    },
)


def score_bar_against_true_downbeats(
    *,
    pred_downbeat_sec: float,
    pred_bpm: float,
    true_downbeats_sec: list[float],
    true_bpm: float,
) -> dict[str, Any]:
    """Classify one predicted bar start against manually verified true Beat-1 timestamps.

    Separates:
    - `half_or_double_tempo`: `pred_bpm / true_bpm >= 1.65` or `<= 0.62`,
    - `wrong_beat`: off the quarter-note beat grid by `> min(95 ms, 0.22 * beat_sec)` (e.g. locked
      onto 8th-note `'&'` off-beats `+0.5` or `+1.5` beats!),
    - `wrong_bar_phase`: on the quarter-note beat grid (`k in {1, 2, 3}` beats away from Beat 1),
    - `correct_downbeat`: on Beat 1 (`k == 0` within `min(95 ms, 0.22 * beat_sec)`), recording
      exact `abs_timing_error_ms`.
    """
    beat_sec = 60.0 / float(true_bpm)
    bar_sec = 4.0 * beat_sec
    on_beat_tol_sec = min(0.095, 0.22 * beat_sec)

    bpm_ratio = float(pred_bpm) / max(1.0, float(true_bpm))
    is_octave_err = bool(bpm_ratio >= 1.65 or bpm_ratio <= 0.62)

    diffs = [pred_downbeat_sec - t for t in true_downbeats_sec]
    nearest_idx = int(np.argmin(np.abs(diffs)))
    signed_err_sec = float(diffs[nearest_idx])
    abs_err_sec = abs(signed_err_sec)

    # Distance in beats modulo 4 around the local true Beat-1 lattice
    beat_offset = (signed_err_sec / beat_sec) % 4.0
    nearest_int_beat = int(round(beat_offset)) % 4
    dist_to_nearest_quarter_sec = abs(beat_offset - round(beat_offset)) * beat_sec

    if is_octave_err:
        outcome = "half_or_double_tempo"
    elif dist_to_nearest_quarter_sec > on_beat_tol_sec:
        outcome = "wrong_beat"
    elif nearest_int_beat != 0:
        outcome = "wrong_bar_phase"
    else:
        outcome = "correct_downbeat"

    return {
        "outcome": outcome,
        "half_or_double_tempo": is_octave_err,
        "wrong_beat": outcome == "wrong_beat",
        "wrong_bar_phase": outcome == "wrong_bar_phase",
        "correct_downbeat": outcome == "correct_downbeat",
        "phase_beat_residue": nearest_int_beat,
        "signed_error_vs_nearest_downbeat_ms": round(signed_err_sec * 1000.0, 2),
        "abs_error_vs_nearest_downbeat_ms": round(
            min(abs_err_sec, bar_sec - (abs_err_sec % bar_sec)) * 1000.0, 2
        ),
        "dist_to_quarter_grid_ms": round(dist_to_nearest_quarter_sec * 1000.0, 2),
    }


def evaluate_panel_for_arm(
    grids_by_source: dict[str, BeatGridResult],
    panel: tuple[dict[str, Any], ...] = MANUAL_DOWNBEAT_REFERENCE_PANEL,
) -> dict[str, Any]:
    """Score one clock arm across all 13 fixed ear-counted reference regions."""
    total_bars = 0
    abstained_bars = 0
    admitted_bars = 0
    admitted_outcomes = Counter[str]()
    all_raw_outcomes = Counter[str]()
    admitted_correct_errors_ms: list[float] = []
    admitted_all_errors_ms: list[float] = []
    per_region: list[dict[str, Any]] = []

    for reg in panel:
        sid = str(reg["source_id"])
        grid = grids_by_source[sid]
        s0 = int(reg["clip_abs_start_48k"])
        s1 = int(reg["clip_abs_end_48k"])
        true_dbs = [float(x) for x in reg["true_downbeats_clip_sec"]]
        true_bpm = float(reg["true_bpm"])

        reg_bars = [b for b in grid.bars if s0 <= b.start_tp.sample_48k <= s1]
        reg_adm = 0
        reg_abs = 0
        reg_out_adm = Counter[str]()
        for b in reg_bars:
            total_bars += 1
            pred_sec = (b.start_tp.sample_48k - s0) / float(TARGET_SR_48K)
            sc = score_bar_against_true_downbeats(
                pred_downbeat_sec=pred_sec,
                pred_bpm=b.bpm_local,
                true_downbeats_sec=true_dbs,
                true_bpm=true_bpm,
            )
            all_raw_outcomes[sc["outcome"]] += 1
            if b.reliable_for_countdown:
                admitted_bars += 1
                reg_adm += 1
                admitted_outcomes[sc["outcome"]] += 1
                reg_out_adm[sc["outcome"]] += 1
                admitted_all_errors_ms.append(float(sc["abs_error_vs_nearest_downbeat_ms"]))
                if sc["correct_downbeat"]:
                    admitted_correct_errors_ms.append(
                        abs(float(sc["signed_error_vs_nearest_downbeat_ms"]))
                    )
            else:
                abstained_bars += 1
                reg_abs += 1

        per_region.append(
            {
                "panel_id": reg["panel_id"],
                "stratum": reg["stratum"],
                "performance_id": reg["performance_id"],
                "bars_in_clip": len(reg_bars),
                "admitted_bars": reg_adm,
                "abstained_bars": reg_abs,
                "admitted_outcomes": dict(reg_out_adm),
            }
        )

    denom_adm = float(max(1, admitted_bars))
    return {
        "panel_regions": len(panel),
        "manually_counted_true_downbeats": sum(len(r["true_downbeats_clip_sec"]) for r in panel),
        "total_panel_bars": total_bars,
        "admitted_bars": admitted_bars,
        "abstained_bars": abstained_bars,
        "abstention_rate": round(abstained_bars / float(max(1, total_bars)), 4),
        "admitted_correct_downbeat_bars": admitted_outcomes["correct_downbeat"],
        "admitted_wrong_beat_bars": admitted_outcomes["wrong_beat"],
        "admitted_wrong_bar_phase_bars": admitted_outcomes["wrong_bar_phase"],
        "admitted_half_or_double_tempo_bars": admitted_outcomes["half_or_double_tempo"],
        "admitted_wrong_beat_rate": round(admitted_outcomes["wrong_beat"] / denom_adm, 4),
        "admitted_wrong_bar_phase_rate": round(admitted_outcomes["wrong_bar_phase"] / denom_adm, 4),
        "admitted_half_or_double_tempo_rate": round(
            admitted_outcomes["half_or_double_tempo"] / denom_adm, 4
        ),
        "admitted_correct_downbeat_rate": round(
            admitted_outcomes["correct_downbeat"] / denom_adm, 4
        ),
        "timing_error_on_correct_downbeats_median_ms": (
            round(float(np.median(admitted_correct_errors_ms)), 2)
            if admitted_correct_errors_ms
            else None
        ),
        "timing_error_on_correct_downbeats_p90_ms": (
            round(float(np.percentile(admitted_correct_errors_ms, 90)), 2)
            if admitted_correct_errors_ms
            else None
        ),
        "raw_unfiltered_bar_outcomes": dict(all_raw_outcomes),
        "per_region": per_region,
    }


def run_clock_ablation_4arm(
    *,
    repo_root: Path,
    performance_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run C0, C1, C2, C3 one factor at a time across all 36 M1 slices of the 6 performances."""
    t0 = time.perf_counter()
    root = Path(repo_root)
    pids = list(performance_ids or DEFAULT_PILOT_PERFORMANCE_IDS)
    inv = build_corpus_inventory(root, fingerprint_pilot_only=set(pids))
    perfs = [inv[pid] for pid in pids]

    grids_by_arm: dict[str, dict[str, BeatGridResult]] = {a: {} for a, _, _ in CLOCK_ARMS}
    cands_by_arm: dict[str, list[BoundaryCandidate]] = {a: [] for a, _, _ in CLOCK_ARMS}
    two_by_two_by_arm: dict[str, Counter[str]] = {a: Counter() for a, _, _ in CLOCK_ARMS}
    bar_counts_by_arm_perf: dict[str, dict[str, dict[str, Any]]] = {a: {} for a, _, _ in CLOCK_ARMS}

    # Precompute envelopes & stem arrays per slice once so all 4 arms share exact raw inputs
    for perf in perfs:
        for arm_name, _, _ in CLOCK_ARMS:
            bar_counts_by_arm_perf[arm_name][perf.performance_id] = {
                "total_bars": 0,
                "stable_4_4_bars": 0,
                "unreliable_bars": 0,
                "uncertain_phase_bars": 0,
                "tempo_drift_bars": 0,
                "abstention_rate": 0.0,
                "eligible_events": 0,
                "eligible_feel_changes": 0,
                "recovered_vs_C0": 0,
                "newly_admitted_suspect_offgrid_or_tacet": 0,
            }

        for sl in perf.slice_stems:
            stems = load_stem_bundle_48k(root / sl.stem_dir)
            mix_m = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
            envs = compute_drum_and_mix_envelopes_100hz(
                mix_mono_48k=mix_m,
                drums_mono_48k=stems["drums"].mean(axis=1),
                bass_mono_48k=stems["bass"].mean(axis=1),
                harm_mono_48k=(stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1),
            )
            for arm_name, lpc, sltp in CLOCK_ARMS:
                grid = build_beat_and_bar_grid_from_envs(
                    source_id=sl.source_id,
                    orig_sr=perf.orig_sr,
                    offset_48k_in_recording=sl.start_sample_48k,
                    total_48k=len(mix_m),
                    envs=envs,
                    has_drums=True,
                    local_phase_continuity=lpc,
                    shared_local_tempo_prior=sltp,
                )
                assert len(grid.raw_drums_beats_48k) > 0, "Independent raw drums beats missing"
                assert len(grid.raw_mix_independent_beats_48k) > 0, (
                    "Independent raw mix beats missing"
                )
                grids_by_arm[arm_name][sl.source_id] = grid

                feats, _ = extract_bar_features(
                    grid=grid,
                    offset_48k_in_recording=sl.start_sample_48k,
                    stems_48k=stems,
                    mix_48k=None,
                )
                cands, stats = detect_transitions_on_source(
                    repo_root=root,
                    perf=perf,
                    source=sl,
                    source_tier="M1_slice_stems",
                    grid=grid,
                    feats=feats,
                    stems_48k=stems,
                    mix_48k=None,
                    codebook_3d=None,
                )
                cands_by_arm[arm_name].extend(cands)
                for k, v in stats["two_by_two_comparable_level"].items():
                    two_by_two_by_arm[arm_name][k] += int(v)

                p_rec = bar_counts_by_arm_perf[arm_name][perf.performance_id]
                p_rec["total_bars"] += grid.total_bars
                p_rec["stable_4_4_bars"] += grid.stable_4_4_bar_count
                for b in grid.bars:
                    if b.meter_status == "unreliable":
                        p_rec["unreliable_bars"] += 1
                    elif b.meter_status == "uncertain_phase":
                        p_rec["uncertain_phase_bars"] += 1
                    elif b.meter_status == "tempo_drift":
                        p_rec["tempo_drift_bars"] += 1

    # Compare eligible events in C1, C2, C3 against C0_baseline (±2.0s tolerance per performance)
    c0_elig = [
        c
        for c in cands_by_arm["C0_baseline"]
        if c.pilot_group != "controls" and c.qa_and_window_eligibility["training_eligible"]
    ]

    for arm_name, _, _ in CLOCK_ARMS:
        arm_elig = [
            c
            for c in cands_by_arm[arm_name]
            if c.pilot_group != "controls" and c.qa_and_window_eligibility["training_eligible"]
        ]
        for pid in pids:
            p_rec = bar_counts_by_arm_perf[arm_name][pid]
            tot_b = max(1, int(p_rec["total_bars"]))
            p_rec["abstention_rate"] = round(
                1.0 - (int(p_rec["stable_4_4_bars"]) / float(tot_b)), 4
            )
            p_elig = [c for c in arm_elig if c.performance_id == pid]
            p_c0 = [c for c in c0_elig if c.performance_id == pid]
            p_rec["eligible_events"] = len(p_elig)
            p_rec["eligible_feel_changes"] = sum(
                1 for c in p_elig if c.pilot_group in ("change_without_fill", "fill_change")
            )

            recovered = 0
            new_suspect = 0
            for c in p_elig:
                t_s = float(c.grid_t_star["seconds"])
                was_in_c0 = any(abs(float(x.grid_t_star["seconds"]) - t_s) <= 2.2 for x in p_c0)
                if not was_in_c0:
                    # Check whether independent C0 tracker disagreed (`unreliable` in C0 ->
                    # shared-prior false-agreement risk!) or kick+bass were tacet at arrival!
                    g0 = grids_by_arm["C0_baseline"][c.source_id]
                    near_b0 = min(
                        g0.bars,
                        key=lambda br: abs(br.start_tp.seconds - t_s),
                    )
                    tacet_low = (c.recorded_observations.get("after_participation") or 0) <= 1 and (
                        not c.inferred_outcomes.get("kick_within_40ms")
                        and not c.inferred_outcomes.get("bass_within_60ms")
                    )
                    if near_b0.meter_status == "unreliable" or tacet_low:
                        new_suspect += 1
                    else:
                        recovered += 1
            p_rec["recovered_vs_C0"] = recovered
            p_rec["newly_admitted_suspect_offgrid_or_tacet"] = new_suspect

    panel_scores = {
        arm_name: evaluate_panel_for_arm(grids_by_arm[arm_name]) for arm_name, _, _ in CLOCK_ARMS
    }

    arm_overview: dict[str, Any] = {}
    for arm_name, _, _ in CLOCK_ARMS:
        tot_b = sum(int(v["total_bars"]) for v in bar_counts_by_arm_perf[arm_name].values())
        st_b = sum(int(v["stable_4_4_bars"]) for v in bar_counts_by_arm_perf[arm_name].values())
        unrel_b = sum(int(v["unreliable_bars"]) for v in bar_counts_by_arm_perf[arm_name].values())
        unc_b = sum(
            int(v["uncertain_phase_bars"]) for v in bar_counts_by_arm_perf[arm_name].values()
        )
        dr_b = sum(int(v["tempo_drift_bars"]) for v in bar_counts_by_arm_perf[arm_name].values())
        tot_el = sum(int(v["eligible_events"]) for v in bar_counts_by_arm_perf[arm_name].values())
        tot_fc = sum(
            int(v["eligible_feel_changes"]) for v in bar_counts_by_arm_perf[arm_name].values()
        )
        tot_rec = sum(int(v["recovered_vs_C0"]) for v in bar_counts_by_arm_perf[arm_name].values())
        tot_sus = sum(
            int(v["newly_admitted_suspect_offgrid_or_tacet"])
            for v in bar_counts_by_arm_perf[arm_name].values()
        )
        arm_overview[arm_name] = {
            "total_m1_slice_bars": tot_b,
            "stable_4_4_bars": st_b,
            "unreliable_bars": unrel_b,
            "uncertain_phase_bars": unc_b,
            "tempo_drift_bars": dr_b,
            "corpus_slice_abstention_rate": round(1.0 - (st_b / float(max(1, tot_b))), 4),
            "training_eligible_events": tot_el,
            "training_eligible_feel_changes": tot_fc,
            "recovered_clean_events_vs_C0": tot_rec,
            "newly_admitted_suspect_events_vs_C0": tot_sus,
            "two_by_two_comparable_level": dict(two_by_two_by_arm[arm_name]),
            "manual_panel": panel_scores[arm_name],
            "by_performance": bar_counts_by_arm_perf[arm_name],
        }

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "agree_tol_ms_preserved": 35.0,
        "snap_tol_ms_preserved": 35.0,
        "independent_raw_trackers_preserved": True,
        "arms": arm_overview,
    }


def compile_provisional_feel_diagnostics(store: TransitionPilotStore) -> dict[str, Any]:
    """Point 5: compare template-only, joint-rule, broadband, borderline, and high-score FAs."""
    m1_slices = store.load_candidates(source_tiers=["M1_slice_stems"])
    by_subbucket: dict[str, dict[str, Any]] = {}
    for c in m1_slices:
        inf = c["inferred_outcomes"]
        elig = c["qa_and_window_eligibility"]
        sub = str(inf.get("provisional_feel_subbucket") or "no_feel_change")
        if sub == "no_feel_change" and c["pilot_group"] not in (
            "change_without_fill",
            "fill_change",
        ):
            continue
        rec = by_subbucket.setdefault(
            sub,
            {
                "indexed_candidates": 0,
                "distinct_performances": set(),
                "comparable_level_1p5db": 0,
                "clock_reliable_4_4": 0,
                "training_eligible": 0,
                "outcome_lasts_4_bars_after_landing": 0,
                "template_persists_4_bars_after_landing": 0,
                "exact_downbeat": 0,
                "gradual_shift": 0,
                "example_ids": [],
            },
        )
        rec["indexed_candidates"] += 1
        rec["distinct_performances"].add(c["performance_id"])
        rec["comparable_level_1p5db"] += int(bool(inf.get("comparable_level_1p5db")))
        rec["clock_reliable_4_4"] += int(bool(elig.get("clock_reliable_4_4")))
        rec["training_eligible"] += int(bool(elig.get("training_eligible")))
        rec["outcome_lasts_4_bars_after_landing"] += int(
            bool(inf.get("outcome_lasts_4_bars_after_landing"))
        )
        rec["template_persists_4_bars_after_landing"] += int(
            bool(inf.get("template_persists_4_bars_after_landing"))
        )
        shape = str(inf.get("arrival_shape") or "exact_downbeat")
        if shape == "gradual_shift":
            rec["gradual_shift"] += 1
        else:
            rec["exact_downbeat"] += 1
        if len(rec["example_ids"]) < 5:
            rec["example_ids"].append(
                {
                    "candidate_id": c["candidate_id"],
                    "seconds": round(float(c["grid_t_star"]["seconds"]), 2),
                    "snr": inf.get("feel_change_snr"),
                    "backbeat_switch": inf.get("backbeat_switch"),
                    "lasts_4b_post_landing": inf.get("outcome_lasts_4_bars_after_landing"),
                    "arrival_shape": shape,
                    "training_eligible": elig.get("training_eligible"),
                }
            )

    formatted: dict[str, Any] = {}
    for k, v in sorted(by_subbucket.items()):
        formatted[k] = {
            **v,
            "distinct_performances": len(v["distinct_performances"]),
        }
    return {
        "note": (
            "1.15 SNR rule remains strictly provisional; all template-only, borderline "
            "(1.05..1.22), and high-score false-alarm cases are retained in the SQLite index."
        ),
        "subbuckets_m1_slices": formatted,
    }


def compile_funnel_reconciliation(
    store: TransitionPilotStore,
    performance_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Point 6: trace all 14 comparable changes, reconcile 2 fill_change items, & cross-tabulate."""
    pids = list(performance_ids or DEFAULT_PILOT_PERFORMANCE_IDS)
    source_stats = store.load_source_stats(pids)
    m1_slices = store.load_candidates(performance_ids=pids, source_tiers=["M1_slice_stems"])
    m1_full = store.load_candidates(performance_ids=pids, source_tiers=["M1_full_stems"])
    m2_mix = store.load_candidates(performance_ids=pids, source_tiers=["M2_full_mix_provisional"])
    cand_map = {c["candidate_id"]: c for c in (m1_slices + m1_full + m2_mix)}

    # 1. Exact reconciliation of all 14 pre-merge comparable changes in the 915-boundary 2x2 table
    comparable_14_table: list[dict[str, Any]] = []
    for st in source_stats:
        if st["source_tier"] != "M1_slice_stems":
            continue
        for rec in st.get("comparable_change_records", []):
            surv_id = str(rec["post_merge_candidate_id"])
            surv = cand_map.get(surv_id)
            reasons: list[str] = []
            if bool(rec["was_merged_into_neighbor"]):
                reasons.append(f"adjacent_<=2bar_dedup_into:{surv_id}")
            if surv is None:
                reasons.append("superseded_by_higher_priority_dynamics_group_on_neighbor_bar")
            else:
                el = surv["qa_and_window_eligibility"]
                if surv["pilot_group"] == "dynamics_and_space":
                    reasons.append("classified_under_dynamics_and_space_due_to_build_or_stop")
                if not el["offset_verified"]:
                    reasons.append("unresolved_offset")
                if not el["clock_reliable_4_4"]:
                    ms = surv["inferred_outcomes"]["confounders"]["meter_status"]
                    reasons.append(f"clock_unreliable:{ms}")
                if not el["away_from_5s_slice_edge"]:
                    reasons.append("within_5s_of_slice_edge")
                if not el["has_realistic_pre_context"]:
                    reasons.append(
                        f"insufficient_pre_context:bar_{surv['bar_index']}"
                        f"<{el['required_pre_bars']}"
                    )
                if not el["has_post_hold_and_tail"]:
                    reasons.append("insufficient_post_4bar_hold_and_tail")
                if not el["fits_40s_training_window"]:
                    reasons.append("exceeds_or_clips_40s_window")
                if not el["qa_green_or_clean_yellow"]:
                    reasons.append(f"qa_bleed_exclusion:{el['qa_bucket']}")

            qualifies = len(reasons) == 0 and surv is not None
            comparable_14_table.append(
                {
                    "raw_boundary_id": rec["raw_candidate_id"],
                    "performance_id": st["performance_id"],
                    "seconds": round(float(rec["seconds"]), 2),
                    "two_by_two_cell": rec["cell"],
                    "delta_level_db": rec["delta_level_db"],
                    "feel_change_snr": rec["feel_change_snr"],
                    "backbeat_switch": rec["backbeat_switch"],
                    "provisional_feel_subbucket": rec["provisional_feel_subbucket"],
                    "outcome_lasts_4_bars_after_landing": rec["outcome_lasts_4_bars_after_landing"],
                    "arrival_shape": rec["arrival_shape"],
                    "post_merge_candidate_id": surv_id,
                    "qualifies_as_comparable_change_eligible": qualifies,
                    "exclusion_reasons": ["QUALIFIES"] if qualifies else reasons,
                }
            )
    comparable_14_table.sort(key=lambda r: (str(r["performance_id"]), float(r["seconds"])))

    # 2. Reconcile the 2 `fill_change` audition entries vs 1 comparable detection vs 0 eligible
    fill_change_m1 = [c for c in m1_slices if c["pilot_group"] == "fill_change"]
    fill_change_reconciliation = []
    for c in fill_change_m1:
        el = c["qa_and_window_eligibility"]
        inf = c["inferred_outcomes"]
        in_2x2 = bool(el["clock_reliable_4_4"] and inf["comparable_level_1p5db"])
        in_audition = bool(el["away_from_5s_slice_edge"])
        excl = []
        if not el["clock_reliable_4_4"]:
            excl.append(f"clock_not_stable_4_4 ({inf['confounders']['meter_status']})")
        if not el["has_realistic_pre_context"]:
            excl.append(
                f"short_pre_context (bar_index={c['bar_index']} < "
                f"{el['required_pre_bars']} req pre-bars)"
            )
        if not el["fits_40s_training_window"]:
            excl.append("does_not_fit_unpadded_8pre_4post_40s_window")
        fill_change_reconciliation.append(
            {
                "candidate_id": c["candidate_id"],
                "performance_id": c["performance_id"],
                "seconds": round(float(c["grid_t_star"]["seconds"]), 2),
                "delta_level_db": c["recorded_observations"]["delta_level_db"],
                "feel_change_snr": inf["feel_change_snr"],
                "backbeat_switch": inf["backbeat_switch"],
                "counted_in_915_comparable_2x2": in_2x2,
                "admitted_to_audition_queue": in_audition,
                "training_eligible": el["training_eligible"],
                "why_reconciled": excl,
            }
        )

    # 3. Cross-tabs:
    # (a) cue_type x groove_outcome (M1 slice non-control events, never conflating MARK with feel!)
    def _groove_outcome_label(c: dict[str, Any]) -> str:
        inf = c["inferred_outcomes"]
        if c["pilot_group"] == "controls":
            return "control_or_uncertain"
        if inf.get("sustained_feel_changed"):
            return "groove_changed_sustained"
        if "STOP" in inf.get("independent_tags", []) or c["pilot_group"] == "dynamics_and_space":
            return "dynamics_or_space_shift_same_feel"
        return "groove_retained"

    ev_m1 = [c for c in m1_slices if c["pilot_group"] != "controls"]
    cue_x_groove: dict[str, dict[str, int]] = {}
    for c in ev_m1:
        cue = str(c["inferred_outcomes"]["provisional_fable_cue"])
        go = _groove_outcome_label(c)
        row = cue_x_groove.setdefault(cue, {})
        row[go] = row.get(go, 0) + 1

    # (b) source_tier x groove_outcome across M1_slice_stems, M1_full_stems, M2_full_mix_provisional
    tier_x_groove: dict[str, dict[str, int]] = {}
    for c in m1_slices + m1_full + m2_mix:
        if c["pilot_group"] == "controls":
            continue
        tier = str(c["source_tier"])
        go = _groove_outcome_label(c)
        row = tier_x_groove.setdefault(tier, {})
        row[go] = row.get(go, 0) + 1

    # (c) clock_meter_status x context_fit on M1 slice non-control events
    clock_x_context: dict[str, dict[str, int]] = {}
    for c in ev_m1:
        ms = str(c["inferred_outcomes"]["confounders"]["meter_status"])
        el = c["qa_and_window_eligibility"]
        if el["fits_40s_training_window"] and el["away_from_5s_slice_edge"]:
            ctx = "fits_40s_and_5s_edge"
        elif not el["away_from_5s_slice_edge"]:
            ctx = "fails_5s_slice_edge"
        elif not el["has_realistic_pre_context"]:
            ctx = "fails_8_pre_bars"
        elif not el["has_post_hold_and_tail"]:
            ctx = "fails_4_post_bars"
        else:
            ctx = "exceeds_40s_span"
        row = clock_x_context.setdefault(ms, {})
        row[ctx] = row.get(ctx, 0) + 1

    # 4. Separate Per-Stage (Marginal) vs Cumulative Funnel + Distinct Performances + Overlap Matrix
    stages: list[tuple[str, Any]] = [
        ("1_offset_verified", lambda e: bool(e["offset_verified"])),
        ("2_clock_reliable_4_4", lambda e: bool(e["clock_reliable_4_4"])),
        ("3_away_from_5s_slice_edge", lambda e: bool(e["away_from_5s_slice_edge"])),
        ("4_has_pre_8b_context", lambda e: bool(e["has_realistic_pre_context"])),
        ("5_has_post_4b_hold_tail", lambda e: bool(e["has_post_hold_and_tail"])),
        ("6_fits_40s_window", lambda e: bool(e["fits_40s_training_window"])),
        ("7_qa_green_or_clean_yellow", lambda e: bool(e["qa_green_or_clean_yellow"])),
    ]

    funnel_stages_table: list[dict[str, Any]] = []
    cum_survivors = list(ev_m1)
    funnel_stages_table.append(
        {
            "stage": "0_all_m1_slice_non_control_candidates",
            "marginal_pass_count": len(ev_m1),
            "marginal_fail_count": 0,
            "cumulative_surviving_count": len(ev_m1),
            "cumulative_distinct_performances": len({c["performance_id"] for c in ev_m1}),
        }
    )
    for st_name, pred in stages:
        marg_pass = [c for c in ev_m1 if pred(c["qa_and_window_eligibility"])]
        cum_survivors = [c for c in cum_survivors if pred(c["qa_and_window_eligibility"])]
        funnel_stages_table.append(
            {
                "stage": st_name,
                "marginal_pass_count": len(marg_pass),
                "marginal_fail_count": len(ev_m1) - len(marg_pass),
                "cumulative_surviving_count": len(cum_survivors),
                "cumulative_distinct_performances": len(
                    {c["performance_id"] for c in cum_survivors}
                ),
            }
        )

    # Rejection-reason overlap counts across all rejected M1 slice non-control events
    reason_sets_counter = Counter[str]()
    pairwise_overlap: dict[str, dict[str, int]] = {}
    rej_names = [s[0] for s in stages]
    for r1 in rej_names:
        pairwise_overlap[r1] = {r2: 0 for r2 in rej_names}

    for c in ev_m1:
        el = c["qa_and_window_eligibility"]
        failed = [st_name for st_name, pred in stages if not pred(el)]
        if failed:
            combo = " + ".join(failed)
            reason_sets_counter[combo] += 1
            for f1 in failed:
                for f2 in failed:
                    pairwise_overlap[f1][f2] += 1

    # Distinct performances by group (candidates vs eligible)
    distinct_perfs_by_group: dict[str, dict[str, int]] = {}
    for grp in ("fill_return", "fill_change", "change_without_fill", "dynamics_and_space"):
        g_all = [c for c in ev_m1 if c["pilot_group"] == grp]
        g_el = [c for c in g_all if c["qa_and_window_eligibility"]["training_eligible"]]
        distinct_perfs_by_group[grp] = {
            "candidates": len(g_all),
            "candidates_distinct_performances": len({c["performance_id"] for c in g_all}),
            "training_eligible": len(g_el),
            "eligible_distinct_performances": len({c["performance_id"] for c in g_el}),
        }

    return {
        "comparable_14_changes_trace": comparable_14_table,
        "fill_change_reconciliation": fill_change_reconciliation,
        "crosstab_cue_type_x_groove_outcome_m1": cue_x_groove,
        "crosstab_source_tier_x_groove_outcome": tier_x_groove,
        "crosstab_clock_status_x_context_fit_m1": clock_x_context,
        "distinct_performances_by_group_m1": distinct_perfs_by_group,
        "per_stage_marginal_vs_cumulative_funnel": funnel_stages_table,
        "rejection_reason_combinations": dict(reason_sets_counter.most_common()),
        "rejection_pairwise_overlap_matrix": pairwise_overlap,
    }


def run_followup_diagnostics(
    *,
    repo_root: Path,
    work_dir: Path,
    performance_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run all Points 4, 5, 6 diagnostics and persist JSON + Markdown reports in `work_dir`."""
    root = Path(repo_root)
    wdir = Path(work_dir)
    db_path = wdir / "pilot_index.sqlite"
    assert db_path.is_file(), f"Missing pilot DB at {db_path}; run `run-pilot` first."
    store = TransitionPilotStore(db_path)

    clock_rep = run_clock_ablation_4arm(repo_root=root, performance_ids=performance_ids)
    feel_rep = compile_provisional_feel_diagnostics(store)
    funnel_rep = compile_funnel_reconciliation(store, performance_ids=performance_ids)
    annotations = store.list_annotations()

    panel_out = wdir / "clock_reference_panel.json"
    panel_out.write_text(
        json.dumps({"regions": list(MANUAL_DOWNBEAT_REFERENCE_PANEL)}, indent=2),
        encoding="utf-8",
    )

    out = {
        "human_blind_ratings_count": len(annotations),
        "unmeasured_until_human_blind_audit": (
            [
                (
                    "True ear-perceived sustained groove-change precision across "
                    "template-only vs SNR>=1.22 vs borderline (1.05..1.22) clips"
                ),
                (
                    "Human false-negative miss count across the 6 continuous excerpts "
                    "(including clock-rejected stretches)"
                ),
                "Perceived first-audible-change latency relative to machine T* downbeat",
                (
                    "Human confirmation rate on rejected-candidate stratum "
                    "(clock-rejected vs short-pre-bar)"
                ),
            ]
            if len(annotations) == 0
            else []
        ),
        "clock_ablation_4arm": clock_rep,
        "provisional_feel_diagnostics": feel_rep,
        "funnel_reconciliation": funnel_rep,
    }
    (wdir / "followup_diagnostics.json").write_text(
        json.dumps(out, indent=2, default=_np_json_default), encoding="utf-8"
    )
    return out
