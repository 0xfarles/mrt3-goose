"""Deterministic synthetic 48 kHz stereo challenge suite for `extractor_v1` (Run 0 Gate A).

Implements all 10 required challenges from MRT3_EXPERIMENTATION_PREPLAN.md §6 plus
Review Finding #3 (explicit pass/fail criteria, tolerances, abstention rules, causal
bar-8 protection check, coverage/false-alarm/miss counters, and per-failure diagnostic pages).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.experiments.fingerprint import (
    classify_exploratory_destination,
    classify_exploratory_persistence,
    compute_paired_block_contrasts,
    compute_primary_y_from_fingerprint,
    cosine_distance,
    extract_fingerprint_v1,
    fit_causal_prefix_phase,
)
from mrt3_goose.experiments.schema import atomic_write_text

SR = TARGET_SAMPLE_RATE


@dataclass(frozen=True)
class ChallengeOutcome:
    """Result for one deterministic synthetic scorer challenge."""

    challenge_id: str
    title: str
    passed: bool
    expected_rule: str
    measured: dict[str, Any]
    first_disagreement_bar: int | None = None
    failure_detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ Deterministic synth helpers


def _synth_kick(length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / float(SR)
    freq = 55.0 + 110.0 * np.exp(-t * 42.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(SR)
    sig = 0.9 * np.exp(-t * 14.0) * np.sin(phase)
    return np.stack([sig, sig], axis=1).astype(np.float32)


def _synth_snare(length: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64) / float(SR)
    body = 0.55 * np.exp(-t * 24.0) * np.sin(2.0 * np.pi * 210.0 * t)
    tone = 0.45 * np.exp(-t * 28.0) * np.sin(2.0 * np.pi * 680.0 * t)
    snap = 0.45 * np.exp(-t * 32.0) * rng.standard_normal(length)
    sig = body + tone + snap
    return np.stack([sig * 0.98, sig * 1.02], axis=1).astype(np.float32)


def _synth_hat(length: int, seed: int = 23) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64) / float(SR)
    noise = rng.standard_normal(length)
    # High-frequency metallic modulation (6.5 kHz + 9.2 kHz)
    mod = np.sin(2.0 * np.pi * 6500.0 * t) + 0.6 * np.sin(2.0 * np.pi * 9200.0 * t)
    sig = 0.35 * np.exp(-t * 65.0) * noise * mod
    return np.stack([sig * 1.04, sig * 0.96], axis=1).astype(np.float32)


def _place_hit(buf: np.ndarray, sample_idx: int, hit: np.ndarray, gain: float = 1.0) -> None:
    if sample_idx < 0 or sample_idx >= buf.shape[0]:
        return
    end = min(buf.shape[0], sample_idx + hit.shape[0])
    buf[sample_idx:end] += gain * hit[: end - sample_idx]


def _scale_rms(x: np.ndarray, target_db: float) -> np.ndarray:
    cur = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    tgt = 10.0 ** (float(target_db) / 20.0)
    return (x.astype(np.float64) * (tgt / cur)).astype(np.float32)


def _render_pattern_bars(
    *,
    num_bars: int,
    bpm: float = 120.0,
    kick_beats: tuple[float, ...] = (0.0, 2.0),
    snare_beats: tuple[float, ...] = (1.0, 3.0),
    hat_beats: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
    shift_sec: float = 0.0,
    target_rms_db: float = -18.0,
    bar_overrides: dict[int, dict[str, tuple[float, ...]]] | None = None,
) -> np.ndarray:
    beat_sec = 60.0 / float(bpm)
    bar_sec = 4.0 * beat_sec
    n_total = int(round(num_bars * bar_sec * SR))
    buf = np.zeros((n_total, 2), dtype=np.float32)
    kick = _synth_kick(int(0.18 * SR))
    snare = _synth_snare(int(0.16 * SR))
    hat = _synth_hat(int(0.08 * SR))

    for b in range(num_bars):
        ov = (bar_overrides or {}).get(b, {})
        kb = ov.get("kick", kick_beats)
        sb = ov.get("snare", snare_beats)
        hb = ov.get("hat", hat_beats)
        base_sec = b * bar_sec + shift_sec
        for pos in kb:
            _place_hit(buf, int(round((base_sec + pos * beat_sec) * SR)), kick, 1.0)
        for pos in sb:
            _place_hit(buf, int(round((base_sec + pos * beat_sec) * SR)), snare, 0.85)
        for pos in hb:
            _place_hit(buf, int(round((base_sec + pos * beat_sec) * SR)), hat, 0.6)
    return _scale_rms(buf, target_rms_db)


def _render_chord_pad(
    *,
    num_bars: int,
    bpm: float = 120.0,
    midi_notes: tuple[int, ...] = (57, 60, 64, 67),  # Am7
    target_rms_db: float = -22.0,
) -> np.ndarray:
    bar_sec = 4.0 * (60.0 / float(bpm))
    n_total = int(round(num_bars * bar_sec * SR))
    t = np.arange(n_total, dtype=np.float64) / float(SR)
    sig_l = np.zeros(n_total, dtype=np.float64)
    sig_r = np.zeros(n_total, dtype=np.float64)
    for m in midi_notes:
        f_hz = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
        sig_l += np.sin(2.0 * np.pi * f_hz * t)
        sig_r += np.sin(2.0 * np.pi * (f_hz * 1.0005) * t + 0.3)
    # Smooth 50 ms edge fade so no artificial boundary transient
    fade = int(0.05 * SR)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
    sig_l[:fade] *= ramp
    sig_r[:fade] *= ramp
    sig_l[-fade:] *= ramp[::-1]
    sig_r[-fade:] *= ramp[::-1]
    return _scale_rms(np.stack([sig_l, sig_r], axis=1).astype(np.float32), target_rms_db)


# ------------------------------------------------------------------ 10 Required Challenges


def _max_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        return max((_max_numeric_diff(a[k], b[k]) for k in a if k in b), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float(abs(len(a) - len(b))) + 1.0
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    return 0.0


def run_synthetic_challenges(
    *,
    failure_pages_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute all 10 deterministic synthetic challenges and return full scorecard."""
    outcomes: list[ChallengeOutcome] = []
    false_alarms = 0
    misses = 0
    abstention_expected_total = 0
    abstention_correct = 0

    # --- Challenge 1: Same samples, renamed or duplicated ---
    base_groove = _render_pattern_bars(num_bars=4)
    fp_a = extract_fingerprint_v1(base_groove, bpm=120.0)
    fp_b = extract_fingerprint_v1(base_groove.copy(), bpm=120.0)
    dup_hash = fp_a["pcm_sha256"] == fp_b["pcm_sha256"]
    max_diff = _max_numeric_diff(fp_a["bars"], fp_b["bars"])
    c1_ok = bool(dup_hash and max_diff == 0.0)
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C01_duplicate_invariance",
            title="Same samples renamed or duplicated",
            passed=c1_ok,
            expected_rule="pcm_sha256 identical AND max numeric bar diff == 0.0",
            measured={"pcm_sha256_equal": dup_hash, "max_bar_numeric_diff": max_diff},
            failure_detail="" if c1_ok else f"dup={dup_hash}, max_diff={max_diff}",
        )
    )

    # --- Challenge 2: Gain scaling within headroom + near-silence abstention ---
    quiet_copy = (base_groove * (10.0 ** (-6.0 / 20.0))).astype(np.float32)
    loud_copy = (base_groove * (10.0 ** (+6.0 / 20.0))).astype(np.float32)
    near_silent = _scale_rms(base_groove, -70.0)
    fp_q = extract_fingerprint_v1(quiet_copy, bpm=120.0)
    fp_l = extract_fingerprint_v1(loud_copy, bpm=120.0)
    fp_s = extract_fingerprint_v1(near_silent, bpm=120.0)

    d_rms_q = fp_q["clip_summary"]["rms_dbfs"] - fp_a["clip_summary"]["rms_dbfs"]
    d_rms_l = fp_l["clip_summary"]["rms_dbfs"] - fp_a["clip_summary"]["rms_dbfs"]
    sim_q = 1.0 - cosine_distance(
        fp_a["bars"][1]["pattern_16_norm"], fp_q["bars"][1]["pattern_16_norm"]
    )
    sim_l = 1.0 - cosine_distance(
        fp_a["bars"][1]["pattern_16_norm"], fp_l["bars"][1]["pattern_16_norm"]
    )
    atk_match = (
        fp_a["bars"][1]["attack_count"]
        == fp_q["bars"][1]["attack_count"]
        == fp_l["bars"][1]["attack_count"]
    )
    silent_abstained = all(
        b["is_silent"]
        and not b["available"]
        and b["pattern_16_norm"] is None
        and b["abstain_reason"] == "silent"
        for b in fp_s["bars"]
    )
    abstention_expected_total += 1
    if silent_abstained:
        abstention_correct += 1
    else:
        false_alarms += 1
    c2_ok = bool(
        abs(d_rms_q + 6.0) <= 0.1
        and abs(d_rms_l - 6.0) <= 0.1
        and sim_q >= 0.999
        and sim_l >= 0.999
        and atk_match
        and silent_abstained
    )
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C02_gain_invariance_and_silence",
            title="Gain scaling (+/-6 dB) and near-silence (-70 dBFS) abstention",
            passed=c2_ok,
            expected_rule=(
                "|dRMS - dGain| <= 0.1 dB, pattern sim >= 0.999, exact attack count, "
                "and -70 dBFS abstains with reason='silent'"
            ),
            measured={
                "d_rms_minus6": round(d_rms_q, 3),
                "d_rms_plus6": round(d_rms_l, 3),
                "pattern_sim_minus6": round(sim_q, 6),
                "pattern_sim_plus6": round(sim_l, 6),
                "attack_count_equal": atk_match,
                "near_silence_abstained": silent_abstained,
            },
            failure_detail="" if c2_ok else "Gain scaling or silence abstention failed",
        )
    )

    # --- Challenge 3: Different attack positions at equal RMS ---
    alt_groove = _render_pattern_bars(
        num_bars=4,
        kick_beats=(0.75, 2.75),
        snare_beats=(1.5, 3.5),
        hat_beats=(0.25, 1.25, 2.25, 3.25),
        target_rms_db=-18.0,
    )
    fp_alt = extract_fingerprint_v1(alt_groove, bpm=120.0)
    d_rms_eq = abs(fp_alt["clip_summary"]["rms_dbfs"] - fp_a["clip_summary"]["rms_dbfs"])
    dist_alt = cosine_distance(
        fp_a["bars"][1]["pattern_16_norm"], fp_alt["bars"][1]["pattern_16_norm"]
    )
    c3_ok = bool(d_rms_eq <= 0.05 and dist_alt >= 0.50)
    if not c3_ok:
        misses += 1
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C03_rhythm_change_equal_rms",
            title="Different attack positions at equal RMS",
            passed=c3_ok,
            expected_rule="|dRMS| <= 0.05 dB AND straight-16 cosine distance >= 0.50",
            measured={"abs_delta_rms_db": round(d_rms_eq, 4), "pattern_16_distance": dist_alt},
            failure_detail="" if c3_ok else f"dRMS={d_rms_eq}, dist={dist_alt}",
        )
    )

    # --- Challenge 4: 1-bar fill + return vs. 4-bar sustained change ---
    fill_ov = {
        4: {
            "kick": (0.0, 0.75, 1.75, 2.75),
            "snare": (0.5, 1.25, 1.5, 2.25, 2.5, 3.25, 3.5, 3.75),
            "hat": (0.0, 2.0),
        }
    }
    fill_audio = _render_pattern_bars(num_bars=8, bar_overrides=fill_ov)
    sust_ov = {
        b: {
            "kick": (0.75, 2.75),
            "snare": (1.5, 3.5),
            "hat": (0.25, 1.25, 2.25, 3.25),
        }
        for b in range(4, 8)
    }
    sust_audio = _render_pattern_bars(num_bars=8, bar_overrides=sust_ov)
    fp_fill = extract_fingerprint_v1(fill_audio, bpm=120.0)
    fp_sust = extract_fingerprint_v1(sust_audio, bpm=120.0)
    ref_p = fp_fill["bars"][1]["pattern_16_norm"]
    d_fill = [cosine_distance(fp_fill["bars"][i]["pattern_16_norm"], ref_p) for i in range(4, 8)]
    d_sust = [cosine_distance(fp_sust["bars"][i]["pattern_16_norm"], ref_p) for i in range(4, 8)]
    p_fill = classify_exploratory_persistence(d_fill)
    p_sust = classify_exploratory_persistence(d_sust)
    c4_ok = bool(
        p_fill["punctuation_only"]
        and not p_fill["sustained_change"]
        and p_sust["sustained_change"]
        and not p_sust["punctuation_only"]
    )
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C04_fill_vs_sustained",
            title="Fill then immediate return vs. sustained 4-bar change",
            passed=c4_ok,
            expected_rule=(
                "Fill+return -> punctuation_only=True, sustained=False; "
                "4-bar change -> sustained=True (exploratory)"
            ),
            measured={
                "fill_bar_distances": d_fill,
                "fill_class": p_fill,
                "sustained_bar_distances": d_sust,
                "sustained_class": p_sust,
            },
            failure_detail="" if c4_ok else "Failed to separate punctuation from sustained pocket",
        )
    )

    # --- Challenge 5: Straight eighths, swung eighths (2/3), and pure +40 ms phase shift ---
    str_8 = _render_pattern_bars(
        num_bars=4,
        hat_beats=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
    )
    swg_8 = _render_pattern_bars(
        num_bars=4,
        hat_beats=(0.0, 2 / 3, 1.0, 1 + 2 / 3, 2.0, 2 + 2 / 3, 3.0, 3 + 2 / 3),
    )
    shifted_8 = _render_pattern_bars(
        num_bars=4,
        hat_beats=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
        shift_sec=0.040,
    )
    fp_str = extract_fingerprint_v1(str_8, bpm=120.0)
    fp_swg = extract_fingerprint_v1(swg_8, bpm=120.0)
    fp_shf = extract_fingerprint_v1(shifted_8, bpm=120.0)

    lms_delta = (
        fp_swg["bars"][1]["swing"]["late_minus_straight"]
        - fp_str["bars"][1]["swing"]["late_minus_straight"]
    )
    ob_str = fp_str["bars"][1]["swing"]["median_frac"]
    ob_swg = fp_swg["bars"][1]["swing"]["median_frac"]
    ob_shf = fp_shf["bars"][1]["swing"]["median_frac"]
    off_str_ms = fp_str["bars"][1]["beat_offset_median_ms"]
    off_shf_ms = fp_shf["bars"][1]["beat_offset_median_ms"]
    d_off_ms = (off_shf_ms or 0.0) - (off_str_ms or 0.0)
    c5_ok = bool(
        lms_delta >= 0.50
        and ob_swg is not None
        and ob_swg >= 0.60
        and ob_str is not None
        and ob_shf is not None
        and abs(ob_shf - ob_str) <= 0.04
        and 30.0 <= d_off_ms <= 50.0
    )
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C05_swing_vs_phase_shift",
            title="Straight vs. swung eighths vs. pure +40 ms whole-band shift",
            passed=c5_ok,
            expected_rule=(
                "Swing delta late_minus_straight >= 0.50 & offbeat_frac >= 0.60; "
                "+40 ms shift keeps |delta offbeat_frac| <= 0.04 & beat_offset in [30, 50] ms"
            ),
            measured={
                "swing_minus_straight_lms": round(lms_delta, 4),
                "offbeat_frac_straight": ob_str,
                "offbeat_frac_swing": ob_swg,
                "offbeat_frac_shifted": ob_shf,
                "delta_beat_offset_ms": round(d_off_ms, 2),
            },
            failure_detail="" if c5_ok else "Failed to separate swing from whole-band phase shift",
        )
    )

    # --- Challenge 6: Snare moves to beat 3 while 8th hats stay constant (no BPM halving) ---
    snare_24 = _render_pattern_bars(num_bars=4, snare_beats=(1.0, 3.0))
    snare_3 = _render_pattern_bars(num_bars=4, snare_beats=(2.0,))
    fp_s24 = extract_fingerprint_v1(snare_24, bpm=120.0)
    fp_s3 = extract_fingerprint_v1(snare_3, bpm=120.0)
    mid_dist = cosine_distance(
        fp_s24["bars"][1]["pattern_16_mid_norm"], fp_s3["bars"][1]["pattern_16_mid_norm"]
    )
    tempo_ratio_s3 = fp_s3["pulse_noncausal_clip_summary"]["preferred_tempo_ratio"]
    c6_ok = bool(mid_dist >= 0.35 and tempo_ratio_s3 == 1.0)
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C06_backbeat_move_no_octave_flip",
            title="Snare moves to beat 3 while 8th hats stay constant",
            passed=c6_ok,
            expected_rule=(
                "mid-band straight-16 cosine distance >= 0.35 & preferred_tempo_ratio == 1.0"
            ),
            measured={
                "mid_band_pattern_distance": mid_dist,
                "pulse_snare3": fp_s3["pulse_noncausal_clip_summary"],
            },
            failure_detail="" if c6_ok else f"mid_dist={mid_dist}, tempo_ratio={tempo_ratio_s3}",
        )
    )

    # --- Challenge 7: Pad alone, silence, sparse guitar, noisy transients ---
    pad_only = _render_chord_pad(num_bars=4, midi_notes=(57, 60, 64, 67))
    pure_silence = np.zeros_like(pad_only)
    rng_noise = np.random.default_rng(777)
    noisy = _scale_rms(rng_noise.standard_normal(pad_only.shape).astype(np.float32), -20.0)
    # Sparse single-note pluck once per bar (1 attack/bar < MIN_ATTACKS_PER_BAR=2)
    sparse = np.zeros_like(pad_only)
    pluck = _synth_kick(int(0.10 * SR))
    for b in range(4):
        _place_hit(sparse, int(round((b * 2.0 + 0.1) * SR)), pluck, 0.5)

    fp_pad = extract_fingerprint_v1(pad_only, bpm=120.0)
    fp_sil = extract_fingerprint_v1(pure_silence, bpm=120.0)
    fp_noi = extract_fingerprint_v1(noisy, bpm=120.0)
    fp_spr = extract_fingerprint_v1(sparse, bpm=120.0)

    pad_abstained = all(not b["available"] for b in fp_pad["bars"][1:])
    sil_abstained = all(not b["available"] and b["is_silent"] for b in fp_sil["bars"])
    spr_abstained = all(not b["available"] for b in fp_spr["bars"])
    noi_weak_pulse = fp_noi["pulse_noncausal_clip_summary"]["conf_nominal"] < 0.35

    abstention_expected_total += 3
    for flag in (pad_abstained, sil_abstained, spr_abstained):
        if flag:
            abstention_correct += 1
        else:
            false_alarms += 1
    if not noi_weak_pulse:
        false_alarms += 1

    c7_ok = bool(pad_abstained and sil_abstained and spr_abstained and noi_weak_pulse)
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C07_abstention_non_rhythmic_inputs",
            title="Pad alone, silence, sparse guitar, and uncorrelated noise",
            passed=c7_ok,
            expected_rule=(
                "Pad (bars 2-4), silence, and 1-hit/bar sparse input abstain (available=False); "
                "white noise has nominal pulse confidence < 0.35"
            ),
            measured={
                "pad_bars_2_4_abstained": pad_abstained,
                "silence_abstained": sil_abstained,
                "sparse_abstained": spr_abstained,
                "noise_conf_nominal": fp_noi["pulse_noncausal_clip_summary"]["conf_nominal"],
            },
            failure_detail=""
            if c7_ok
            else "Fabricated rhythmic grid or pulse on non-rhythmic input",
        )
    )

    # --- Challenge 8: Identical attacks, matching Am7 vs. wrong F#maj7 harmony ---
    pad_am7 = _render_chord_pad(num_bars=4, midi_notes=(57, 60, 64, 67), target_rms_db=-20.0)
    pad_fsmaj7 = _render_chord_pad(num_bars=4, midi_notes=(54, 58, 61, 65), target_rms_db=-20.0)
    mix_am7 = (base_groove + pad_am7).astype(np.float32)
    mix_wrong = (base_groove + pad_fsmaj7).astype(np.float32)
    fp_good_h = extract_fingerprint_v1(mix_am7, bpm=120.0, chord_schedule=["Am7"])
    fp_bad_h = extract_fingerprint_v1(mix_wrong, bpm=120.0, chord_schedule=["Am7"])
    rhythm_sim_h = 1.0 - cosine_distance(
        fp_good_h["bars"][1]["pattern_16_norm"], fp_bad_h["bars"][1]["pattern_16_norm"]
    )
    cm_good = fp_good_h["bars"][1]["harmony"]["chord_match_score"]
    cm_bad = fp_bad_h["bars"][1]["harmony"]["chord_match_score"]
    harm_drop = (cm_good or 0.0) - (cm_bad or 0.0)
    c8_ok = bool(rhythm_sim_h >= 0.98 and harm_drop >= 0.30)
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C08_same_rhythm_wrong_harmony",
            title="Same rhythmic attacks with matching vs. wrong harmony",
            passed=c8_ok,
            expected_rule="Rhythm cosine similarity >= 0.98 AND chord_match_score drop >= 0.30",
            measured={
                "rhythm_sim": round(rhythm_sim_h, 5),
                "chord_match_am7": cm_good,
                "chord_match_fsmaj7_vs_am7": cm_bad,
                "harmonic_drop": round(harm_drop, 4),
            },
            failure_detail="" if c8_ok else f"rhythm_sim={rhythm_sim_h}, harm_drop={harm_drop}",
        )
    )

    # --- Challenge 9: Half-time, third pocket C, and indistinguishable A/B ---
    pocket_a = extract_fingerprint_v1(
        _render_pattern_bars(num_bars=4, kick_beats=(0.0, 2.0), snare_beats=(1.0, 3.0)),
        bpm=120.0,
    )["bars"][1]["pattern_16_norm"]
    pocket_b = extract_fingerprint_v1(
        _render_pattern_bars(
            num_bars=4,
            kick_beats=(0.0,),
            snare_beats=(2.0,),
            hat_beats=(0.0, 1.0, 2.0, 3.0),
        ),
        bpm=120.0,
    )["bars"][1]["pattern_16_norm"]
    pocket_c = extract_fingerprint_v1(
        _render_pattern_bars(
            num_bars=4,
            kick_beats=(0.75, 2.75),
            snare_beats=(1.5, 3.5),
            hat_beats=(0.25, 1.25, 2.25, 3.25),
        ),
        bpm=120.0,
    )["bars"][1]["pattern_16_norm"]
    cls_third = classify_exploratory_destination(pocket_c, pocket_a, pocket_b)
    cls_indist = classify_exploratory_destination(pocket_a, pocket_a, pocket_a)
    c9_ok = bool(cls_third["label"] == "third_pocket" and cls_indist["label"] == "indeterminate")
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C09_third_pocket_and_indistinguishable_ab",
            title="Half-time, third pocket C, and indistinguishable A/B",
            passed=c9_ok,
            expected_rule=(
                "Third pocket C -> label='third_pocket' (never forced to B); "
                "identical A/B -> label='indeterminate'"
            ),
            measured={"third_pocket_result": cls_third, "indistinguishable_ab_result": cls_indist},
            failure_detail="" if c9_ok else "Forced B by elimination or missed indeterminate A/B",
        )
    )

    # --- Challenge 10: Causal baseline & bar-8 protection (Review Finding #3) ---
    # Construct 14-bar (28 s) signal with +235 ms output shift (matching legacy pilot phase!)
    full_28s_a = _render_pattern_bars(num_bars=15, bpm=120.0, shift_sec=0.235)[: 29 * SR]
    full_28s_b = full_28s_a.copy()
    # Replace EVERYTHING from 16.000 s onward with loud harsh bursts
    burst_rng = np.random.default_rng(999)
    full_28s_b[16 * SR :] = (0.85 * burst_rng.standard_normal(full_28s_b[16 * SR :].shape)).astype(
        np.float32
    )

    ph_a = fit_causal_prefix_phase(full_28s_a, bpm=120.0, earliest_divergence_sec=16.0)
    ph_b = fit_causal_prefix_phase(full_28s_b, bpm=120.0, earliest_divergence_sec=16.0)
    fp_ca = extract_fingerprint_v1(
        full_28s_a, bpm=120.0, phase_sec=ph_a["phase_sec"], phase_info=ph_a
    )
    fp_cb = extract_fingerprint_v1(
        full_28s_b, bpm=120.0, phase_sec=ph_b["phase_sec"], phase_info=ph_b
    )
    y_ca = compute_primary_y_from_fingerprint(fp_ca, earliest_divergence_sec=16.0)
    y_cb = compute_primary_y_from_fingerprint(fp_cb, earliest_divergence_sec=16.0)

    # Verify phase fit is bit-identical, bar8 triggered causal fallback to bars (4,5,6),
    # and every selected reference bar (4, 5, 6) has 0.0 diff between A and B!
    ref_plan_a = y_ca["reference_plan"]
    assert y_cb["reference_plan"] == ref_plan_a
    ref_bars_used = sorted({r for _, r in ref_plan_a["pairs"]})
    by_bar_ca = {b["bar_index_1based"]: b for b in fp_ca["bars"]}
    by_bar_cb = {b["bar_index_1based"]: b for b in fp_cb["bars"]}
    ref_max_diff = max(_max_numeric_diff(by_bar_ca[rb], by_bar_cb[rb]) for rb in ref_bars_used)
    # Also confirm that Bar 8 WOULD have been contaminated (proving why fallback is required!)
    bar8_diff = _max_numeric_diff(by_bar_ca[8], by_bar_cb[8])
    phase_identical = ph_a["phase_sec"] == ph_b["phase_sec"]
    fallback_triggered = (not ref_plan_a["bar8_causal_safe"]) and ref_bars_used == [4, 5, 6]
    # Also verify strict all-bars-required availability: silencing bar 13 makes Y unavailable!
    full_sil_b13 = full_28s_a.copy()
    s13_0 = int(round((ph_a["phase_sec"] + 12 * 2.0) * SR))
    s13_1 = int(round((ph_a["phase_sec"] + 13 * 2.0) * SR))
    full_sil_b13[s13_0:s13_1] = 0.0
    fp_sil13 = extract_fingerprint_v1(
        full_sil_b13, bpm=120.0, phase_sec=ph_a["phase_sec"], phase_info=ph_a
    )
    y_sil13 = compute_primary_y_from_fingerprint(fp_sil13, earliest_divergence_sec=16.0)
    strict_y_unavail = (not y_sil13["available"]) and (y_sil13["y"] is None)

    c10_ok = bool(
        phase_identical
        and fallback_triggered
        and ref_max_diff == 0.0
        and bar8_diff > 0.0
        and strict_y_unavail
    )
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C10_causal_prefix_and_bar8_protection",
            title="Causal prefix invariance, bar-8 fallback, and strict Y availability",
            passed=c10_ok,
            expected_rule=(
                "Replacing >=16 s audio keeps prefix phase identical, triggers bar-8->bar-4 "
                "fallback with 0.0 diff on ref bars (4,5,6), & silent obs bar yields Y=None"
            ),
            measured={
                "phase_a_sec": ph_a["phase_sec"],
                "phase_b_sec": ph_b["phase_sec"],
                "bar8_causal_safe": ref_plan_a["bar8_causal_safe"],
                "selected_ref_bars": ref_bars_used,
                "selected_ref_bars_max_diff": ref_max_diff,
                "unprotected_bar8_diff": round(bar8_diff, 4),
                "silenced_bar13_y_unavailable": strict_y_unavail,
                "y_sil13_reason": y_sil13["unavailable_reason"],
            },
            first_disagreement_bar=None if c10_ok else 8,
            failure_detail="" if c10_ok else "Causal leakage or missing strict Y unavailability",
        )
    )

    # --- Challenge 11: Ambiguous half-beat timing abstains vs. clear identical timing -> 0.0 ---
    ambig_stereo = np.zeros((29 * SR, 2), dtype=np.float32)
    ambig_stereo[6000::12000] = 0.5  # Equal impulses every 250 ms at 120 BPM (half-beat ambiguity)
    ambig_fit = fit_causal_prefix_phase(ambig_stereo, bpm=120.0, earliest_divergence_sec=16.0)
    fp_ambig = extract_fingerprint_v1(
        ambig_stereo,
        bpm=120.0,
        phase_sec=float(ambig_fit["phase_sec"]),
        phase_info=ambig_fit,
    )
    y_ambig = compute_primary_y_from_fingerprint(fp_ambig, earliest_divergence_sec=16.0)

    # Clear positive control: unambiguous 120 BPM groove with identical bars 4..14 -> valid Y == 0.0
    clear_same = _render_pattern_bars(num_bars=15, bpm=120.0, shift_sec=0.0)[: 29 * SR]
    clear_fit = fit_causal_prefix_phase(clear_same, bpm=120.0, earliest_divergence_sec=16.0)
    fp_clear = extract_fingerprint_v1(
        clear_same,
        bpm=120.0,
        phase_sec=float(clear_fit["phase_sec"]),
        phase_info=clear_fit,
    )
    y_clear = compute_primary_y_from_fingerprint(fp_clear, earliest_divergence_sec=16.0)

    # Verify unavailable ambiguous arm propagates None through paired block contrasts
    contrasts_with_ambig = compute_paired_block_contrasts(
        {
            "drums0_in12": y_clear,
            "drums12_in12": y_ambig,
            "drums0_in06": y_clear,
            "drums12_in06": y_clear,
        }
    )
    abstention_expected_total += 1
    ambig_abstained = (
        bool(ambig_fit["ambiguous"])
        and (not y_ambig["available"])
        and (y_ambig["y"] is None)
        and ("ambiguous" in str(y_ambig.get("unavailable_reason") or ""))
    )
    if ambig_abstained:
        abstention_correct += 1
    else:
        false_alarms += 1
    propagated_none = (
        (not contrasts_with_ambig["drum_effect_in12"]["available"])
        and (contrasts_with_ambig["drum_effect_in12"]["value"] is None)
        and (not contrasts_with_ambig["interaction"]["available"])
        and (contrasts_with_ambig["interaction"]["value"] is None)
        and bool(contrasts_with_ambig["drum_effect_in06"]["available"])
        and contrasts_with_ambig["drum_effect_in06"]["value"] == 0.0
    )
    clear_zero_ok = (
        (not bool(clear_fit["ambiguous"]))
        and bool(y_clear["available"])
        and y_clear["y"] == 0.0
    )
    c11_ok = bool(ambig_abstained and propagated_none and clear_zero_ok)
    outcomes.append(
        ChallengeOutcome(
            challenge_id="C11_ambiguous_timing_vs_clear_zero",
            title="Ambiguous half-beat timing abstains & propagates vs. clear unchanged Y=0.0",
            passed=c11_ok,
            expected_rule=(
                "Equal 250 ms impulses -> ambiguous=True, Y=None with 'ambiguous' reason, "
                "dependent contrasts=None; clear identical 120 BPM groove -> available=True, Y=0.0"
            ),
            measured={
                "ambig_flag": ambig_fit["ambiguous"],
                "ambig_y_available": y_ambig["available"],
                "ambig_y": y_ambig["y"],
                "ambig_reason": y_ambig["unavailable_reason"],
                "interaction_propagated_none": contrasts_with_ambig["interaction"]["value"] is None,
                "clear_flag_ambiguous": clear_fit["ambiguous"],
                "clear_y_available": y_clear["available"],
                "clear_y": y_clear["y"],
            },
            failure_detail=(
                "" if c11_ok else "Ambiguous timing scored as valid zero or clear zero failed"
            ),
        )
    )

    # Optionally emit per-failure diagnostic Markdown pages
    failure_pages: list[str] = []
    if failure_pages_dir is not None:
        for o in outcomes:
            if not o.passed:
                page_path = failure_pages_dir / f"failure_{o.challenge_id}.md"
                md = (
                    f"# Scorer Challenge Failure — {o.challenge_id}\n\n"
                    f"- **Title:** {o.title}\n"
                    f"- **Expected:** {o.expected_rule}\n"
                    f"- **First Disagreement Bar:** {o.first_disagreement_bar}\n"
                    f"- **Detail:** {o.failure_detail}\n\n"
                    f"## Measured\n```json\n{o.measured}\n```\n"
                )
                atomic_write_text(page_path, md)
                failure_pages.append(str(page_path))

    passed_count = sum(1 for o in outcomes if o.passed)
    return {
        "total": len(outcomes),
        "passed": passed_count,
        "failed": len(outcomes) - passed_count,
        "all_passed": passed_count == len(outcomes),
        "summary_metrics": {
            "abstention_coverage": round(abstention_correct / max(1, abstention_expected_total), 4),
            "false_alarms": false_alarms,
            "misses": misses,
        },
        "failure_pages": failure_pages,
        "outcomes": [o.to_dict() for o in outcomes],
    }
