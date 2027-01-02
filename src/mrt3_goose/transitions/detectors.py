"""Two independent transition searches (Setup/Landing & Sustained Feel Change) + 2x2 table.

Implements Section 3 of the pilot brief and Fable Max §§4.2, 7.3–7.8:
1. `search_setup_and_landing`: drum pattern departures from preceding 4-bar template, tom/snare
   activity, hat withdrawal, coordinated landings (including missed landings and fills without
   crashes), dropouts/stops, space -> re-entry, unfilled level steps, and 8–24 bar gradual builds.
2. `search_sustained_feel_change`: scans EVERY reliable bar boundary regardless of fill or gain,
   comparing 4 stable bars before the setup against 4 bars after the arrival bar (arrival bar
   excluded) on level-invariant drum/bass/subdivision/space/participation vectors relative to
   within-window variation, checking 2/4/8-bar persistence and confounders (`harmonic_change`,
   `guitar_alone`, `guitar_rhythm_stable`, `crowd/mix_edit`, `tracker_octave_flip`).
3. Strictly separates `recorded_observations`, `inferred_outcomes`, and `future_host_commands`,
   attaches MusicCoCa style provenance (flagging privileged post-`T*` landing prompts), and
   evaluates 40-second training-window eligibility & QA survival.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import theilslopes

from mrt3_goose.transitions.beat_grid import BeatGridResult
from mrt3_goose.transitions.features import BarFeatureSummary, measure_stem_attacks_near_boundary
from mrt3_goose.transitions.inventory import ContiguousStemSource, PerformanceRecord
from mrt3_goose.transitions.timebase import (
    DEFERRED_LOOKAHEAD_FRAMES,
    FRAME_25HZ_SAMPLES_48K,
    TARGET_SR_48K,
    TimePoint,
    s48k_to_orig,
)

SLICE_EDGE_MARGIN_SEC = 5.0
COMPARABLE_LEVEL_DB = 1.5
PEAK_DROP_LEVEL_DB = 4.5


def classify_provisional_fable_level_cue(delta_db: float, *, fill_present: bool) -> str:
    """Provisional Fable §4.2 boundaries at ±1.5 and ±4.5 dB (`MARK` reserved for fills)."""
    if delta_db >= PEAK_DROP_LEVEL_DB:
        return "PEAK"
    if delta_db >= COMPARABLE_LEVEL_DB:
        return "LIFT"
    if delta_db <= -PEAK_DROP_LEVEL_DB:
        return "DROP"
    if delta_db <= -COMPARABLE_LEVEL_DB:
        return "RELEASE"
    return "MARK" if fill_present else "STEADY"


def _groove_vector(b: BarFeatureSummary) -> np.ndarray:
    """Level-invariant groove representation on the common (16 + 12 + scalar) grid."""
    sub_flag = 1.0 if b.preferred_subdivision == "triplet_12" else 0.0
    art = float(b.articulated_energy_ratio) if b.articulated_energy_ratio is not None else 0.5
    d_act = 0.35 * float(bool(b.drums_active)) if b.drums_active is not None else 0.35
    b_act = 0.35 * float(bool(b.bass_active)) if b.bass_active is not None else 0.35
    o_act = 0.35 * float(bool(b.other_active)) if b.other_active is not None else 0.35
    return np.concatenate(
        [
            1.15 * np.asarray(b.kick_16_norm, dtype=np.float64),
            1.35 * np.asarray(b.snare_16_norm, dtype=np.float64),
            0.75 * np.asarray(b.hats_16_norm, dtype=np.float64),
            1.00 * np.asarray(b.bass_16_norm, dtype=np.float64),
            0.65 * np.asarray(b.drums_12_norm, dtype=np.float64),
            np.array(
                [0.60 * sub_flag, 0.80 * b.bass_offbeat_ratio, 0.70 * art, d_act, b_act, o_act],
                dtype=np.float64,
            ),
        ]
    )


def _mean_pairwise_dist(vecs: list[np.ndarray]) -> float:
    if len(vecs) < 2:
        return 0.0
    dists: list[float] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            dists.append(float(np.linalg.norm(vecs[i] - vecs[j])))
    return float(np.mean(dists)) if dists else 0.0


def build_musiccoca_provenance(
    *,
    repo_root: Path,
    source: ContiguousStemSource | None,
    perf: PerformanceRecord,
    t_star_48k: int,
    pre_bars_start_48k: int,
    post_bars_end_48k: int,
    codebook_3d: np.ndarray | None,
) -> dict[str, Any]:
    """Attach pre-computed MusicCoCa shard tokens/dequantized vectors or reproducible manifest."""
    shard_rel = source.shard_path if source is not None else None
    slice_start_48k = source.start_sample_48k if source is not None else 0
    windows_out: list[dict[str, Any]] = []
    has_shard_tokens = False

    if shard_rel is not None and (repo_root / shard_rel).is_file() and source is not None:
        z = np.load(str(repo_root / shard_rel), allow_pickle=False)
        if "style_tokens" in z.files:
            has_shard_tokens = True
            st_toks = np.asarray(z["style_tokens"], dtype=np.int32)
            hop_fr = int(z["style_hop_frames"]) if "style_hop_frames" in z.files else 125
            hop_48k = hop_fr * FRAME_25HZ_SAMPLES_48K  # 5.0 s = 240,000 samples
            win_48k = 10 * TARGET_SR_48K  # 10.0 s = 480,000 samples
            for w_idx in range(st_toks.shape[0]):
                w_s48 = slice_start_48k + w_idx * hop_48k
                w_e48 = min(source.end_sample_48k, w_s48 + win_48k)
                if w_e48 < pre_bars_start_48k or w_s48 > post_bars_end_48k:
                    continue
                tok_list = [int(x) for x in st_toks[w_idx].tolist()]
                # A style window extending past T* carries privileged future landing information!
                is_priv = bool(w_e48 > t_star_48k + int(0.15 * TARGET_SR_48K))
                dequant_norm: float | None = None
                dequant_head8: list[float] | None = None
                if codebook_3d is not None and codebook_3d.shape[0] >= 12:
                    vec = np.sum(
                        [codebook_3d[lvl, tok_list[lvl]] for lvl in range(12)],
                        axis=0,
                    ).astype(np.float32)
                    dequant_norm = round(float(np.linalg.norm(vec)), 4)
                    dequant_head8 = [round(float(v), 5) for v in vec[:8]]
                windows_out.append(
                    {
                        "window_index": w_idx,
                        "orig_span": [
                            s48k_to_orig(w_s48, perf.orig_sr),
                            s48k_to_orig(w_e48, perf.orig_sr),
                        ],
                        "span_sec": [
                            round(w_s48 / float(TARGET_SR_48K), 3),
                            round(w_e48 / float(TARGET_SR_48K), 3),
                        ],
                        "tokens_12": tok_list,
                        "pre_quant_vector_status": (
                            "rvq_12lvl_dequantized_sum_available"
                            if dequant_head8 is not None
                            else "raw_float_unextracted_tokens_only"
                        ),
                        "dequant_vec_l2_norm": dequant_norm,
                        "dequant_vec_preview8": dequant_head8,
                        "is_privileged_landing_info": is_priv,
                    }
                )

    pre_cue_safe_48k = max(slice_start_48k, t_star_48k - 10 * TARGET_SR_48K)
    landing_priv_end_48k = t_star_48k + 10 * TARGET_SR_48K
    return {
        "has_pretokenized_shard": has_shard_tokens,
        "shard_path": shard_rel,
        "encoder_revision": "magenta_rt_musiccoca_v1_tflite",
        "resampler": "soxr_vhq_16k",
        "gain_treatment": "unweighted_accompaniment_sum_0dB"
        if source is not None
        else "raw_mix_provisional",
        "window_duration_sec": 10.0,
        "window_hop_sec": 5.0,
        "windows": windows_out,
        "reproducible_extraction_manifest": {
            "source_id": source.source_id if source is not None else f"{perf.performance_id}__mix",
            "stem_dir": source.stem_dir if source is not None else None,
            "mix_path": perf.authoritative_mix_path,
            "causal_pre_setup_10s_orig_span": [
                s48k_to_orig(pre_cue_safe_48k, perf.orig_sr),
                s48k_to_orig(t_star_48k, perf.orig_sr),
            ],
            "privileged_landing_10s_orig_span": [
                s48k_to_orig(t_star_48k, perf.orig_sr),
                s48k_to_orig(landing_priv_end_48k, perf.orig_sr),
            ],
            "warning": (
                "Prompts overlapping >= T* contain privileged landing outcome information "
                "and MUST NOT be fed during anticipation evaluation."
            ),
        },
    }


@dataclass
class BoundaryCandidate:
    """Unified boundary record combining Search 1 (Setup/Landing) & Search 2 (Feel Change)."""

    candidate_id: str
    performance_id: str
    source_id: str
    source_tier: str  # "M1_slice_stems" | "M1_full_stems" | "M2_full_mix_provisional"
    band: str
    era: str
    show_date: str
    song: str
    split: str
    bar_index: int
    bpm_local: float
    grid_t_star: dict[str, Any]
    regression_t_star: dict[str, Any]
    # Strict three-way conceptual separation (§3)
    recorded_observations: dict[str, Any]
    inferred_outcomes: dict[str, Any]
    future_host_commands: dict[str, Any]
    musiccoca_provenance: dict[str, Any]
    qa_and_window_eligibility: dict[str, Any]
    pilot_group: str  # fill_return | fill_change | change_without_fill | dynamics_and_space | ...
    priority_score: float
    m2_match_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_40s_window_and_qa(
    *,
    bar_idx: int,
    setup_bars: float,
    grid: BeatGridResult,
    source: ContiguousStemSource | None,
    is_mix_only: bool,
) -> dict[str, Any]:
    """Check every QA rule and 40s (1,000-frame) realistic context + hold + tail fit (§5, §7.8)."""
    bars = grid.bars
    bar = bars[bar_idx]
    bpm = bar.bpm_local
    req_pre_bars = 6 if bpm < 80.0 else 8
    req_post_bars = 4  # 2-bar post-landing cue hold + 2-bar neutral KV settlement tail
    has_pre_bars = bar_idx >= req_pre_bars
    has_post_bars = (bar_idx + req_post_bars) < len(bars)

    t_star_48k = bar.start_tp.sample_48k
    if source is not None:
        src_s0 = source.start_sample_48k
        src_s1 = source.end_sample_48k
        qa_bucket = source.qa_bucket
        bleed_flag = source.bleed_flag
        worst_5s = source.qa_provenance.get("worst_5s_start_sec")
    else:
        src_s0 = 0
        src_s1 = bars[-1].end_tp.sample_48k if bars else 0
        qa_bucket = "mix_only_unbucketed"
        bleed_flag = False
        worst_5s = None

    edge_48k = int(round(SLICE_EDGE_MARGIN_SEC * TARGET_SR_48K))
    away_from_slice_edge = (t_star_48k - src_s0 >= edge_48k) and (src_s1 - t_star_48k >= edge_48k)

    if has_pre_bars and has_post_bars:
        win_s0 = bars[bar_idx - req_pre_bars].start_tp.sample_48k
        win_s1 = bars[bar_idx + req_post_bars].start_tp.sample_48k
        req_span_sec = (win_s1 - win_s0) / float(TARGET_SR_48K)
        fits_40s = req_span_sec <= 40.0 and win_s0 >= src_s0 and win_s1 <= src_s1
    else:
        win_s0 = bars[max(0, bar_idx - req_pre_bars)].start_tp.sample_48k
        win_s1 = bars[min(len(bars) - 1, bar_idx + req_post_bars - 1)].end_tp.sample_48k
        req_span_sec = (win_s1 - win_s0) / float(TARGET_SR_48K)
        fits_40s = False

    # Yellow worst-5s bleed overlap check against [T* - req_pre_bars, T* + req_post_bars]
    bleed_overlaps_window = False
    if qa_bucket == "yellow" and worst_5s is not None and source is not None:
        w5_s0 = source.start_sample_48k + int(round(float(worst_5s) * TARGET_SR_48K))
        w5_s1 = w5_s0 + 5 * TARGET_SR_48K
        bleed_overlaps_window = not (w5_s1 <= win_s0 or w5_s0 >= win_s1)
    elif qa_bucket == "red":
        bleed_overlaps_window = True

    clock_ok = bool(bar.reliable_for_countdown)
    offset_ok = True if source is None else not source.unresolved_offset_flag
    qa_green_or_clean_yellow = (
        not is_mix_only
        and qa_bucket in ("green", "yellow", "full_track_unbucketed")
        and not bleed_overlaps_window
    )
    training_eligible = (
        not is_mix_only
        and clock_ok
        and offset_ok
        and away_from_slice_edge
        and has_pre_bars
        and has_post_bars
        and fits_40s
        and qa_green_or_clean_yellow
    )

    return {
        "is_mix_only_provisional": is_mix_only,
        "clock_reliable_4_4": clock_ok,
        "offset_verified": offset_ok,
        "away_from_5s_slice_edge": away_from_slice_edge,
        "has_realistic_pre_context": has_pre_bars,
        "has_post_hold_and_tail": has_post_bars,
        "required_pre_bars": req_pre_bars,
        "required_post_bars": req_post_bars,
        "required_context_span_sec": round(req_span_sec, 2),
        "fits_40s_training_window": fits_40s,
        "qa_bucket": qa_bucket,
        "bleed_flag": bleed_flag,
        "worst_5s_bleed_overlaps_window": bleed_overlaps_window,
        "qa_green_or_clean_yellow": qa_green_or_clean_yellow,
        "training_eligible": training_eligible,
        "setup_bars": setup_bars,
    }


def detect_transitions_on_source(
    *,
    repo_root: Path,
    perf: PerformanceRecord,
    source: ContiguousStemSource | None,
    source_tier: str,
    grid: BeatGridResult,
    feats: list[BarFeatureSummary],
    stems_48k: dict[str, np.ndarray] | None,
    mix_48k: np.ndarray | None,
    codebook_3d: np.ndarray | None = None,
) -> tuple[list[BoundaryCandidate], dict[str, Any]]:
    """Run Search 1 (Setup/Landing) & Search 2 (Sustained Feel Change) across `grid.bars`."""
    is_mix_only = stems_48k is None
    n_bars = len(grid.bars)
    assert len(feats) == n_bars

    if n_bars < 10:
        return [], {"boundary_opportunities": 0, "two_by_two_comparable_level": {}}

    # Precompute drum excess D_b across all bars with >= 4 preceding bars so we can z-score D_b
    d_excess_arr = np.zeros(n_bars, dtype=np.float64)
    tom_excess_arr = np.zeros(n_bars, dtype=np.float64)
    snare_h2_excess_arr = np.zeros(n_bars, dtype=np.float64)
    hat_drop_arr = np.zeros(n_bars, dtype=np.float64)

    for b in range(4, n_bars):
        # Bar `b - 1` is the potential lead-in bar setting up downbeat `b` (`T* = start of bar b`)
        lead = b - 1
        if lead < 4:
            continue
        pre_slice = feats[lead - 4 : lead]
        cur_f = feats[lead]
        tpl_k = np.median([x.kick_16_raw for x in pre_slice], axis=0)
        tpl_s = np.median([x.snare_16_raw for x in pre_slice], axis=0)
        tpl_t = np.median([x.toms_16_raw for x in pre_slice], axis=0)
        tpl_h = np.median([x.hats_16_raw for x in pre_slice], axis=0)

        p_h1 = (
            np.asarray(cur_f.kick_16_raw[:8])
            + 1.3 * np.asarray(cur_f.snare_16_raw[:8])
            + 1.5 * np.asarray(cur_f.toms_16_raw[:8])
        )
        g_h1 = tpl_k[:8] + 1.3 * tpl_s[:8] + 1.5 * tpl_t[:8]
        p_h2 = (
            np.asarray(cur_f.kick_16_raw[8:])
            + 1.3 * np.asarray(cur_f.snare_16_raw[8:])
            + 1.5 * np.asarray(cur_f.toms_16_raw[8:])
        )
        g_h2 = tpl_k[8:] + 1.3 * tpl_s[8:] + 1.5 * tpl_t[8:]
        # Gain-normalize lead bar by its first-half groove level so a pure whole-bar gain step
        # (unfilled step) does not masquerade as a second-half drum fill departure.
        h1_gain = (float(np.sum(p_h1)) + 1e-4) / (float(np.sum(g_h1)) + 1e-4)
        h1_gain = float(np.clip(h1_gain, 0.5, 3.0))
        denom = float(np.sum(tpl_k + tpl_s + tpl_t + 0.5 * tpl_h)) * h1_gain + 1e-6
        d_excess_arr[b] = float(np.sum(np.maximum(0.0, p_h2 - g_h2 * h1_gain))) / denom

        if not is_mix_only:
            med_toms = float(np.median([x.tom_onsets_bar or 0.0 for x in pre_slice]))
            tom_excess_arr[b] = float((cur_f.tom_onsets_bar or 0.0) - med_toms)
            med_sn = float(np.median([x.snare_onsets_h2 or 0.0 for x in pre_slice]))
            snare_h2_excess_arr[b] = float((cur_f.snare_onsets_h2 or 0.0) - med_sn)
            hat_drop_arr[b] = float(cur_f.hat_drop_h2_db or 0.0)

    valid_d = d_excess_arr[5:]
    d_mean = float(np.mean(valid_d)) if len(valid_d) > 0 else 0.0
    d_std = max(float(np.std(valid_d)), 0.035) if len(valid_d) > 0 else 1.0

    groove_vecs = [_groove_vector(f) for f in feats]
    levels_db = [
        float(f.accomp_l_bar_db if f.accomp_l_bar_db is not None else f.mix_provisional_l_bar_db)
        for f in feats
    ]

    two_by_two = {
        "fill_present__groove_retained": 0,
        "fill_present__groove_changed": 0,
        "fill_absent__groove_changed": 0,
        "fill_absent__groove_retained": 0,
        "non_comparable_level_gt_1p5db": 0,
        "unknown_or_unreliable": 0,
    }

    candidates: list[BoundaryCandidate] = []
    ordinary_controls: list[BoundaryCandidate] = []
    boundary_opportunities = 0
    src_id = source.source_id if source is not None else f"{perf.performance_id}__full_mix"

    for b in range(5, n_bars - 2):
        bar = grid.bars[b]
        f_arr = feats[b]
        boundary_opportunities += 1

        # --- SEARCH 1: Setup & Landing at bar boundary `b` (`T* = bar.start_tp`) ---
        d_z = (d_excess_arr[b] - d_mean) / d_std
        t_ex = tom_excess_arr[b]
        s_ex = snare_h2_excess_arr[b]
        h_dr = hat_drop_arr[b]

        if not is_mix_only:
            is_fill_cand = bool(
                (d_z >= 1.35 and (t_ex >= 1.5 or s_ex >= 2.0 or h_dr >= 5.0)) or d_z >= 2.25
            )
        else:
            is_fill_cand = bool(d_z >= 1.95)

        # Backwards setup length (0.5, 1.0, or 2.0 bars)
        setup_bars = 0.0
        if is_fill_cand:
            prev_dz = (d_excess_arr[b - 1] - d_mean) / d_std if b - 1 >= 5 else 0.0
            if prev_dz >= 1.2:
                setup_bars = 2.0
            elif d_z >= 1.8:
                setup_bars = 1.0
            else:
                setup_bars = 0.5

        setup_start_idx = max(0, b - int(np.ceil(setup_bars))) if setup_bars > 0 else b
        pre_lo = max(0, setup_start_idx - 4)
        pre_hi = setup_start_idx
        if pre_hi - pre_lo < 3:
            two_by_two["unknown_or_unreliable"] += 1
            continue

        # Fable §7.4 level delta: median of 4 bars pre-setup vs median of bars +1 & +2 (`b`, `b+1`)
        l_pre = float(np.median(levels_db[pre_lo:pre_hi]))
        l_post2 = float(np.median(levels_db[b : min(n_bars, b + 2)]))
        delta_db = round(l_post2 - l_pre, 3)

        # Gradual build check over 8, 12, 16, 24 bars ending at `b`
        best_build: dict[str, Any] | None = None
        for w_bars in (24, 16, 12, 8):
            if b - w_bars < 0:
                continue
            seg_l = np.asarray(levels_db[b - w_bars : b + 1], dtype=np.float64)
            slope, _, _, _ = theilslopes(seg_l, np.arange(len(seg_l), dtype=np.float64))
            rise_db = float(slope * w_bars)
            two_bar_diffs = seg_l[2::2] - seg_l[:-2:2]
            non_neg_frac = float(np.mean(two_bar_diffs >= -0.35)) if len(two_bar_diffs) > 0 else 0.0
            dens_ok = True
            if not is_mix_only:
                d0 = float(
                    np.mean(
                        [
                            feats[j].drums_onset_per_beat or 0.0
                            for j in range(b - w_bars, b - w_bars + 3)
                        ]
                    )
                )
                d1 = float(np.mean([feats[j].drums_onset_per_beat or 0.0 for j in range(b - 3, b)]))
                dens_ok = d1 >= d0 * 0.90
            if rise_db >= 4.5 and non_neg_frac >= 0.70 and dens_ok:
                best_build = {
                    "build_bars": w_bars,
                    "build_start_bar": b - w_bars,
                    "build_start_orig_sample": grid.bars[b - w_bars].start_tp.orig_sample,
                    "theil_sen_rise_db": round(rise_db, 2),
                    "non_negative_2bar_share": round(non_neg_frac, 3),
                    "meets_fable_6db_gate": bool(rise_db >= 6.0),
                }
                break

        # Stop / breakdown / space -> re-entry tags (relative thresholds, drums & bass only)
        is_stop = False
        is_space_reentry = False
        is_breakdown = False
        if not is_mix_only:
            is_stop = bool(not f_arr.drums_active and not f_arr.bass_active)
            pre2_sparse = all(
                (not feats[j].drums_active and not feats[j].bass_active)
                or ((feats[j].drums_onset_per_beat or 0.0) < 0.35)
                for j in range(max(0, b - 2), b)
            )
            arr_full = (f_arr.accomp_participation_count or 0) >= 2 and bool(f_arr.drums_active)
            is_space_reentry = bool(pre2_sparse and arr_full and delta_db >= 1.5)
            pre_d_dens = float(
                np.median([feats[j].drums_onset_per_beat or 0.0 for j in range(pre_lo, pre_hi)])
            )
            post_d_dens = float(
                np.median(
                    [feats[j].drums_onset_per_beat or 0.0 for j in range(b, min(n_bars, b + 4))]
                )
            )
            is_breakdown = bool(
                delta_db <= -PEAK_DROP_LEVEL_DB
                and (
                    not f_arr.drums_active
                    or not f_arr.bass_active
                    or post_d_dens <= 0.55 * pre_d_dens
                )
            )

        is_unfilled_step = bool(
            not is_fill_cand
            and abs(delta_db) >= 3.0
            and b + 4 <= n_bars
            and all(
                abs(levels_db[j] - l_pre) >= 2.0
                and np.sign(levels_db[j] - l_pre) == np.sign(delta_db)
                for j in range(b, min(n_bars, b + 4))
            )
        )

        # --- SEARCH 2: Sustained Feel Change (4 bars pre-setup vs 4 bars AFTER arrival bar `b`) ---
        has_4_after_arrival = (b + 5) <= n_bars
        feel_changed = False
        feel_snr = 0.0
        between_dist = 0.0
        within_pre = 0.0
        within_post = 0.0
        persists_2b = False
        persists_4b = False
        persists_8b = False
        snr_1p15_persists_4b = False
        tpl_persists_4b_after_landing = False
        outcome_lasts_4b_after_landing = False
        returns_to_old = False
        backbeat_switch: str | None = None
        guitar_alone = False
        guitar_stable = False
        harmonic_driven = False
        crowd_or_wash = False
        provisional_feel_subbucket = "no_feel_change"
        downbeat_step_ratio = 0.0
        pre_drift_ratio = 0.0

        if has_4_after_arrival:
            w_pre_vecs = groove_vecs[pre_lo:pre_hi]
            w_post_vecs = groove_vecs[b + 1 : b + 5]  # Skips arrival bar `b` per brief §3!
            mu_pre = np.mean(w_pre_vecs, axis=0)
            mu_post = np.mean(w_post_vecs, axis=0)
            diff_vec = mu_post - mu_pre
            between_dist = float(np.linalg.norm(diff_vec))
            within_pre = _mean_pairwise_dist(w_pre_vecs)
            within_post = _mean_pairwise_dist(w_post_vecs)
            noise_floor = 0.5 * (within_pre + within_post) + 0.12
            feel_snr = between_dist / noise_floor

            # Measure exact-downbeat step sharpness vs gradual multi-bar drift
            step_b0 = float(np.linalg.norm(groove_vecs[b] - groove_vecs[b - 1]))
            step_b1 = float(np.linalg.norm(groove_vecs[b + 1] - groove_vecs[b]))
            downbeat_step_ratio = round(max(step_b0, step_b1) / max(between_dist, 0.15), 3)
            if between_dist > 1e-6:
                pre_proj = float(np.dot(groove_vecs[b - 1] - mu_pre, diff_vec)) / (
                    between_dist * between_dist
                )
                pre_drift_ratio = round(float(np.clip(pre_proj, -1.0, 2.0)), 3)

            # Persistence at 2, 4, and 8 bars after arrival
            mu_post2 = np.mean(groove_vecs[b + 1 : b + 3], axis=0)
            d2 = float(np.linalg.norm(mu_post2 - mu_pre)) / noise_floor
            post_stable = within_post <= max(within_pre * 1.55, 0.85)
            persists_2b = d2 >= 1.18
            persists_4b = feel_snr >= 1.22 and post_stable
            snr_1p15_persists_4b = feel_snr >= 1.15 and post_stable
            if b + 9 <= n_bars:
                mu_post8 = np.mean(groove_vecs[b + 5 : b + 9], axis=0)
                d8_from_pre = float(np.linalg.norm(mu_post8 - mu_pre)) / noise_floor
                d8_from_post = float(np.linalg.norm(mu_post8 - mu_post)) / noise_floor
                persists_8b = persists_4b and (d8_from_pre >= 1.10)
                returns_to_old = bool(
                    d2 >= 1.18 and d8_from_pre < 0.75 and d8_from_post > d8_from_pre
                )
            else:
                returns_to_old = bool(persists_2b and not persists_4b)

            # Backbeat switch vs tracker tempo octave flip
            pre_tpls = [grid.bars[j].backbeat_template for j in range(pre_lo, pre_hi)]
            post_tpls = [grid.bars[j].backbeat_template for j in range(b + 1, b + 5)]
            pre_dom = "halftime_b3" if pre_tpls.count("halftime_b3") >= 3 else "standard_b2b4"
            post_dom = "halftime_b3" if post_tpls.count("halftime_b3") >= 3 else "standard_b2b4"
            pre_bpm = float(np.median([grid.bars[j].bpm_local for j in range(pre_lo, pre_hi)]))
            post_bpm = float(np.median([grid.bars[j].bpm_local for j in range(b + 1, b + 5)]))
            bpm_change_pct = abs(post_bpm - pre_bpm) * 100.0 / max(pre_bpm, 1.0)
            if pre_dom != post_dom and bpm_change_pct < 4.0 and not bar.tempo_ambiguity_flag:
                backbeat_switch = f"{pre_dom}__to__{post_dom}"
                tpl_persists_4b_after_landing = bool(
                    len(post_tpls) >= 4 and post_tpls.count(post_dom) == 4
                )

            # Confounders: harmonic shift, guitar-alone, stable guitar rhythm, wash/crowd
            ch_pre = np.mean([feats[j].harmonic_chroma_12 for j in range(pre_lo, pre_hi)], axis=0)
            ch_post = np.mean([feats[j].harmonic_chroma_12 for j in range(b + 1, b + 5)], axis=0)
            ch_cos = float(
                np.dot(ch_pre, ch_post)
                / ((np.linalg.norm(ch_pre) * np.linalg.norm(ch_post)) + 1e-9)
            )
            harmonic_driven = ch_cos < 0.72

            if not is_mix_only:
                g_pre = np.mean([feats[j].guitar_16_norm for j in range(pre_lo, pre_hi)], axis=0)
                g_post = np.mean([feats[j].guitar_16_norm for j in range(b + 1, b + 5)], axis=0)
                g_dist = float(np.linalg.norm(g_post - g_pre))
                g_l_diff = abs(
                    float(np.median([feats[j].guitar_rms_db or -80.0 for j in range(b + 1, b + 5)]))
                    - float(
                        np.median([feats[j].guitar_rms_db or -80.0 for j in range(pre_lo, pre_hi)])
                    )
                )
                guitar_stable = bool(g_dist <= 0.42 and g_l_diff <= 2.2)
                guitar_alone = bool(g_dist >= 0.55 and feel_snr < 1.12)
                fl_pre = float(
                    np.median([feats[j].high_band_flatness or 0.0 for j in range(pre_lo, pre_hi)])
                )
                fl_post = float(
                    np.median([feats[j].high_band_flatness or 0.0 for j in range(b, b + 3)])
                )
                crowd_or_wash = bool((fl_post - fl_pre) >= 0.14)

            feel_changed = bool(
                post_stable
                and not guitar_alone
                and not bar.tempo_ambiguity_flag
                and (persists_4b or backbeat_switch is not None)
            )
            outcome_lasts_4b_after_landing = bool(
                persists_4b or tpl_persists_4b_after_landing or snr_1p15_persists_4b
            )

            # Provisional feel sub-rule bucketing (Point 5: keep 1.15 rule provisional & keep
            # uncertain borderline / high-score false-alarm cases in index!)
            clean_feel_gate = (
                post_stable
                and not guitar_alone
                and not bar.tempo_ambiguity_flag
                and not returns_to_old
            )
            if backbeat_switch is not None and feel_snr >= 1.15 and clean_feel_gate:
                provisional_feel_subbucket = "joint_template_and_snr_1p15"
            elif backbeat_switch is None and persists_4b and clean_feel_gate:
                provisional_feel_subbucket = "snr_1p22_broadband"
            elif (
                backbeat_switch is not None
                and feel_snr < 1.15
                and post_stable
                and not guitar_alone
                and not bar.tempo_ambiguity_flag
            ):
                provisional_feel_subbucket = "template_only_low_snr"
            elif (
                backbeat_switch is None
                and (1.05 <= feel_snr < 1.22)
                and post_stable
                and not guitar_alone
                and not bar.tempo_ambiguity_flag
            ):
                provisional_feel_subbucket = "borderline_snr_1p05_1p22"
            elif feel_snr >= 1.22 and (
                not post_stable
                or returns_to_old
                or guitar_alone
                or crowd_or_wash
                or bar.tempo_ambiguity_flag
            ):
                provisional_feel_subbucket = "high_score_false_alarm"
            else:
                provisional_feel_subbucket = "no_feel_change"

        uncertain_feel_case = provisional_feel_subbucket == "borderline_snr_1p05_1p22"
        high_score_fa_case = provisional_feel_subbucket == "high_score_false_alarm"

        # Separate gradual changes from events with an exact downbeat
        if (
            best_build is not None
            and not is_fill_cand
            and not is_stop
            and abs(levels_db[b] - levels_db[b - 1]) < 2.2
        ):
            arrival_shape = "gradual_shift"
        elif (
            (feel_changed or uncertain_feel_case)
            and not is_fill_cand
            and not is_stop
            and not is_unfilled_step
            and pre_drift_ratio >= 0.42
            and downbeat_step_ratio < 0.72
        ):
            arrival_shape = "gradual_shift"
        elif (
            is_fill_cand
            or feel_changed
            or uncertain_feel_case
            or is_stop
            or is_space_reentry
            or is_breakdown
            or is_unfilled_step
        ):
            arrival_shape = "exact_downbeat"
        else:
            arrival_shape = "steady"

        cand_id_here = f"{src_id}__bar{b:04d}"

        # Update 2x2 table across comparable-level (`|delta_db| <= 1.5 dB`) reliable boundaries
        if not bar.reliable_for_countdown or not has_4_after_arrival:
            two_by_two["unknown_or_unreliable"] += 1
        elif abs(delta_db) > COMPARABLE_LEVEL_DB:
            two_by_two["non_comparable_level_gt_1p5db"] += 1
        else:
            if is_fill_cand and not feel_changed:
                two_by_two["fill_present__groove_retained"] += 1
            elif is_fill_cand and feel_changed:
                two_by_two["fill_present__groove_changed"] += 1
                two_by_two.setdefault("_comparable_change_records", []).append(  # type: ignore[attr-defined]
                    {
                        "raw_candidate_id": cand_id_here,
                        "bar_index": b,
                        "seconds": bar.start_tp.seconds,
                        "cell": "fill_present__groove_changed",
                        "delta_level_db": delta_db,
                        "feel_change_snr": round(feel_snr, 3),
                        "backbeat_switch": backbeat_switch,
                        "provisional_feel_subbucket": provisional_feel_subbucket,
                        "outcome_lasts_4_bars_after_landing": outcome_lasts_4b_after_landing,
                        "arrival_shape": arrival_shape,
                    }
                )
            elif (not is_fill_cand) and feel_changed:
                two_by_two["fill_absent__groove_changed"] += 1
                two_by_two.setdefault("_comparable_change_records", []).append(  # type: ignore[attr-defined]
                    {
                        "raw_candidate_id": cand_id_here,
                        "bar_index": b,
                        "seconds": bar.start_tp.seconds,
                        "cell": "fill_absent__groove_changed",
                        "delta_level_db": delta_db,
                        "feel_change_snr": round(feel_snr, 3),
                        "backbeat_switch": backbeat_switch,
                        "provisional_feel_subbucket": provisional_feel_subbucket,
                        "outcome_lasts_4_bars_after_landing": outcome_lasts_4b_after_landing,
                        "arrival_shape": arrival_shape,
                    }
                )
            else:
                two_by_two["fill_absent__groove_retained"] += 1

        # Decide whether to emit a Candidate (or keep as a Control / uncertain index sample)
        is_interesting = (
            is_fill_cand
            or feel_changed
            or uncertain_feel_case
            or high_score_fa_case
            or best_build is not None
            or is_unfilled_step
            or is_breakdown
            or is_stop
            or is_space_reentry
            or bar.tempo_ambiguity_flag
            or crowd_or_wash
            or guitar_alone
        )
        # Keep deterministic subset of dead-steady ordinary boundaries as Controls
        is_ordinary_control = (
            not is_interesting
            and bar.reliable_for_countdown
            and has_4_after_arrival
            and abs(delta_db) <= 0.8
            and feel_snr <= 0.85
            and (b % 11 == 0)
        )
        if not is_interesting and not is_ordinary_control:
            continue

        # Measure non-circular stem attacks near regression grid downbeat
        attacks = measure_stem_attacks_near_boundary(
            regression_grid_48k=bar.regression_start_48k,
            offset_48k_in_recording=grid.offset_48k_in_recording,
            orig_sr=perf.orig_sr,
            stems_48k=stems_48k,
            mix_48k=mix_48k,
        )
        if not is_mix_only:
            kick_hit = bool(
                attacks["drums_kick"]["detected"]
                and abs(float(attacks["drums_kick"]["offset_ms_vs_regression_grid"])) <= 40.0
            )
            bass_hit = bool(
                attacks["bass"]["detected"]
                and abs(float(attacks["bass"]["offset_ms_vs_regression_grid"])) <= 60.0
            )
        else:
            kick_hit = bool(
                attacks["mix_low_provisional"]["detected"]
                and abs(float(attacks["mix_low_provisional"]["offset_ms_vs_regression_grid"]))
                <= 45.0
            )
            bass_hit = kick_hit

        crash_hit = bool(f_arr.crash_at_bar_start)
        landing_cues = int(crash_hit) + int(kick_hit) + int(bass_hit)
        missed_landing = bool(is_fill_cand and landing_cues == 0)
        fill_no_crash = bool(is_fill_cand and not crash_hit)
        fill_conf = (
            float(
                np.clip(
                    0.25 * min(3.0, max(0.0, d_z))
                    + 0.12 * landing_cues
                    + (0.10 if t_ex >= 1.5 else 0.0)
                    + (0.08 if h_dr >= 5.0 else 0.0),
                    0.0,
                    1.0,
                )
            )
            if is_fill_cand
            else 0.0
        )

        fable_cue = classify_provisional_fable_level_cue(delta_db, fill_present=is_fill_cand)
        indep_tags: list[str] = []
        if is_stop:
            indep_tags.append("STOP")
        if is_space_reentry:
            indep_tags.append("RE_ENTRY")
        if backbeat_switch == "standard_b2b4__to__halftime_b3":
            indep_tags.append("HALF_TIME")
        elif backbeat_switch == "halftime_b3__to__standard_b2b4":
            indep_tags.append("DOUBLE_TIME")
        if best_build is not None:
            indep_tags.append("GRADUAL_BUILD")
        if is_unfilled_step:
            indep_tags.append("UNFILLED_STEP")
        if missed_landing:
            indep_tags.append("MISSED_LANDING")
        if fill_no_crash:
            indep_tags.append("FILL_NO_CRASH")
        if arrival_shape == "gradual_shift":
            indep_tags.append("GRADUAL_SHIFT")

        # Assign primary pilot audition group (§4)
        has_primary_musical_event = (
            is_fill_cand
            or feel_changed
            or best_build is not None
            or is_breakdown
            or is_stop
            or is_space_reentry
        )
        is_control_case = (
            is_ordinary_control
            or bar.tempo_ambiguity_flag
            or bar.meter_status == "unreliable"
            or ((crowd_or_wash or guitar_alone) and not has_primary_musical_event)
            or (bar.meter_status != "stable_4_4" and not has_primary_musical_event)
            or ((uncertain_feel_case or high_score_fa_case) and not has_primary_musical_event)
        )
        if is_control_case:
            p_group = "controls"
            prio = (
                0.50
                + 0.25 * float(bar.tempo_ambiguity_flag or crowd_or_wash or guitar_alone)
                + 0.20 * float(uncertain_feel_case or high_score_fa_case)
            )
        elif (
            best_build is not None
            or is_breakdown
            or is_stop
            or is_space_reentry
            or abs(delta_db) >= 2.8
        ):
            p_group = "dynamics_and_space"
            build_bonus = (best_build["theil_sen_rise_db"] / 10.0) if best_build else 0.0
            prio = (
                0.65
                + build_bonus
                + 0.35 * float(is_stop or is_space_reentry or is_breakdown)
                + 0.08 * abs(delta_db)
            )
        elif is_fill_cand and feel_changed:
            p_group = "fill_change"
            prio = (
                0.70
                + 0.35 * fill_conf
                + 0.30 * min(2.5, feel_snr)
                + (0.35 if abs(delta_db) <= COMPARABLE_LEVEL_DB else 0.0)
                + (0.20 if guitar_stable else 0.0)
            )
        elif (not is_fill_cand) and feel_changed:
            p_group = "change_without_fill"
            prio = (
                0.75
                + 0.40 * min(2.5, feel_snr)
                + (0.45 if abs(delta_db) <= COMPARABLE_LEVEL_DB else 0.0)
                + (0.30 if guitar_stable else 0.0)
                - (0.15 if harmonic_driven else 0.0)
            )
        elif is_fill_cand and not feel_changed:
            p_group = "fill_return"
            prio = (
                0.70
                + 0.45 * fill_conf
                + (0.35 if abs(delta_db) <= COMPARABLE_LEVEL_DB else 0.0)
                - 0.10 * feel_snr
            )
        else:
            p_group = "controls"
            prio = 0.40

        elig = evaluate_40s_window_and_qa(
            bar_idx=b,
            setup_bars=setup_bars,
            grid=grid,
            source=source,
            is_mix_only=is_mix_only,
        )
        mc_prov = build_musiccoca_provenance(
            repo_root=repo_root,
            source=source,
            perf=perf,
            t_star_48k=bar.start_tp.sample_48k,
            pre_bars_start_48k=grid.bars[pre_lo].start_tp.sample_48k,
            post_bars_end_48k=grid.bars[min(n_bars - 1, b + 4)].end_tp.sample_48k,
            codebook_3d=codebook_3d,
        )
        reg_tp = TimePoint.from_48k(
            bar.regression_start_48k,
            perf.orig_sr,
            local_bar=b,
            local_beat_in_bar=1.0,
            grid_interpolated=bar.interpolated,
        )

        rec_obs = {
            "level_unit": "LKFS_K_weighted_dB_accompaniment"
            if not is_mix_only
            else "LKFS_K_weighted_dB_mix_provisional",
            "l_pre_4bar_median_db": round(l_pre, 3),
            "l_post_2bar_median_db": round(l_post2, 3),
            "delta_level_db": delta_db,
            "drum_excess_h2_raw": round(float(d_excess_arr[b]), 4),
            "drum_excess_z": round(float(d_z), 3),
            "tom_excess_onsets": None if is_mix_only else round(float(t_ex), 2),
            "snare_h2_excess_onsets": None if is_mix_only else round(float(s_ex), 2),
            "hat_drop_h2_db": None if is_mix_only else round(float(h_dr), 2),
            "crash_step_db": f_arr.crash_step_db,
            "observed_stem_attacks": attacks,
            "pre_window_bars": [pre_lo, pre_hi],
            "post_feel_window_bars": [b + 1, min(n_bars, b + 5)],
            "before_subdivision": feats[pre_hi - 1].preferred_subdivision,
            "after_subdivision": feats[min(n_bars - 1, b + 1)].preferred_subdivision,
            "before_participation": feats[pre_hi - 1].accomp_participation_count,
            "after_participation": f_arr.accomp_participation_count,
            "before_root_pc": feats[pre_hi - 1].local_root_pc,
            "after_root_pc": f_arr.local_root_pc,
            "guitar_rms_pre_db": feats[pre_hi - 1].guitar_rms_db,
            "guitar_rms_post_db": f_arr.guitar_rms_db,
            "sub_bass_share_arrival": f_arr.sub_bass_share,
            "high_band_flatness_arrival": f_arr.high_band_flatness,
            "unavailable_fields": list(f_arr.unavailable_fields),
        }
        inf_out = {
            "fill_present": is_fill_cand,
            "fill_confidence": round(fill_conf, 3),
            "setup_bars": setup_bars,
            "setup_start_orig_sample": grid.bars[setup_start_idx].start_tp.orig_sample,
            "landing_cue_count": landing_cues,
            "crash_detected": crash_hit,
            "kick_within_40ms": kick_hit,
            "bass_within_60ms": bass_hit,
            "missed_landing": missed_landing,
            "fill_without_crash": fill_no_crash,
            "sustained_feel_changed": feel_changed,
            "feel_change_snr": round(feel_snr, 3),
            "provisional_feel_subbucket": provisional_feel_subbucket,
            "uncertain_feel_case": uncertain_feel_case,
            "high_score_false_alarm": high_score_fa_case,
            "between_window_dist": round(between_dist, 4),
            "within_pre_variation": round(within_pre, 4),
            "within_post_variation": round(within_post, 4),
            "persists_2_bars": persists_2b,
            "persists_4_bars": persists_4b,
            "persists_8_bars": persists_8b,
            "snr_1p15_persists_4_bars_after_landing": snr_1p15_persists_4b,
            "template_persists_4_bars_after_landing": tpl_persists_4b_after_landing,
            "outcome_lasts_4_bars_after_landing": outcome_lasts_4b_after_landing,
            "arrival_shape": arrival_shape,
            "downbeat_step_ratio": downbeat_step_ratio,
            "pre_drift_ratio": pre_drift_ratio,
            "returns_to_old_feel": returns_to_old,
            "backbeat_switch": backbeat_switch,
            "gradual_build": best_build,
            "provisional_fable_cue": fable_cue,
            "independent_tags": indep_tags,
            "comparable_level_1p5db": bool(abs(delta_db) <= COMPARABLE_LEVEL_DB),
            "confounders": {
                "harmonic_change_driven": harmonic_driven,
                "guitar_alone_driven": guitar_alone,
                "guitar_rhythm_stable": guitar_stable,
                "crowd_or_cymbal_wash": crowd_or_wash,
                "tracker_tempo_ambiguity": bar.tempo_ambiguity_flag,
                "meter_status": bar.meter_status,
                "phase_margin": bar.phase_margin,
            },
        }
        fut_cmd = {
            "schema": "fable_v1_provisional_host_schedule",
            "note": "Future host command representation ONLY — never used as an observed feature.",
            "cue_type": fable_cue if fable_cue != "STEADY" else None,
            "t_star_orig_sample": bar.start_tp.orig_sample,
            "t_star_frame_25hz_unshifted": bar.start_tp.frame_25hz_nearest,
            "export_lookahead_frames_to_apply_once_later": DEFERRED_LOOKAHEAD_FRAMES,
        }

        cand = BoundaryCandidate(
            candidate_id=cand_id_here,
            performance_id=perf.performance_id,
            source_id=src_id,
            source_tier=source_tier,
            band=perf.band,
            era=perf.era,
            show_date=perf.show_date,
            song=perf.song,
            split=perf.split,
            bar_index=b,
            bpm_local=bar.bpm_local,
            grid_t_star=bar.start_tp.to_dict(),
            regression_t_star=reg_tp.to_dict(),
            recorded_observations=rec_obs,
            inferred_outcomes=inf_out,
            future_host_commands=fut_cmd,
            musiccoca_provenance=mc_prov,
            qa_and_window_eligibility=elig,
            pilot_group=p_group,
            priority_score=round(prio, 4),
        )
        if is_ordinary_control:
            ordinary_controls.append(cand)
        else:
            candidates.append(cand)

    comp_change_records: list[dict[str, Any]] = two_by_two.pop(  # type: ignore[assignment]
        "_comparable_change_records", []
    )

    # Deduplicate nearby (<= 2 bars) multi-triggers of the same group (keep sharpest boundary!)
    candidates.sort(key=lambda c: c.bar_index)
    deduped: list[BoundaryCandidate] = []
    overlap_pairs = 0
    merge_map: dict[str, str] = {}
    for c in candidates:
        assert np.isfinite(c.priority_score), f"Non-finite priority_score on {c.candidate_id}"
        if (
            deduped
            and c.pilot_group == deduped[-1].pilot_group
            and (c.bar_index - deduped[-1].bar_index) <= 2
        ):
            overlap_pairs += 1
            prev_c = deduped[-1]
            if c.priority_score > prev_c.priority_score:
                absorbed_list = list(prev_c.inferred_outcomes.get("merged_adjacent_candidates", []))
                absorbed_list.append(prev_c.candidate_id)
                c.inferred_outcomes["merged_adjacent_candidate"] = prev_c.candidate_id
                c.inferred_outcomes["merged_adjacent_candidates"] = absorbed_list
                for aid in absorbed_list:
                    merge_map[aid] = c.candidate_id
                deduped[-1] = c
            else:
                absorbed_list = list(prev_c.inferred_outcomes.get("merged_adjacent_candidates", []))
                absorbed_list.append(c.candidate_id)
                prev_c.inferred_outcomes["merged_adjacent_candidate"] = c.candidate_id
                prev_c.inferred_outcomes["merged_adjacent_candidates"] = absorbed_list
                merge_map[c.candidate_id] = prev_c.candidate_id
        else:
            deduped.append(c)

    for rec in comp_change_records:
        raw_cid = str(rec["raw_candidate_id"])
        rec["post_merge_candidate_id"] = merge_map.get(raw_cid, raw_cid)
        rec["was_merged_into_neighbor"] = raw_cid in merge_map

    # Keep up to 3 clean ordinary controls per source so the browser has genuine negative controls
    deduped.extend(ordinary_controls[:3])
    deduped.sort(key=lambda c: c.bar_index)

    stats = {
        "source_id": src_id,
        "source_tier": source_tier,
        "total_bars": n_bars,
        "boundary_opportunities": boundary_opportunities,
        "raw_candidates_before_adjacent_merge": len(candidates),
        "adjacent_overlap_merges": overlap_pairs,
        "retained_candidates_plus_controls": len(deduped),
        "two_by_two_comparable_level": two_by_two,
        "comparable_change_records": comp_change_records,
        "merge_map": merge_map,
    }
    return deduped, stats
