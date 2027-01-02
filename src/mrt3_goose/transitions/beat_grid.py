"""Dual-source beat/bar tracking, octave-ambiguity handling, and 8-bar local 4/4 phase voting.

Key invariants (Section 2 of pilot brief & Fable Max §7.2):
1. Processes long audio in overlapping 30-second windows (15-second hop, keeping window centers)
   so chunk boundaries and gradual live tempo drift are stitched cleanly.
2. Compares `mix` (or 4-stem sum) beat estimates against `drums` beat estimates where stems exist;
   confirms beats agreeing within ±35 ms.
3. Preserves three distinct timestamps per beat:
   - `unsnapped_48k`: raw tracker beat placement,
   - `refined_48k`: onset-peak refinement within ±35 ms on kick+snare,
   - `regression_grid_48k`: local 4-bar linear-regression beat grid (NEVER snapped to that beat's
     own kick, so observed kick/crash/bass attack offsets can be verified without circularity!).
4. Scores the 4 local 4/4 downbeat phase hypotheses over sliding 8-bar windows (hop 2 bars)
   using tracker evidence, kick+bass coincidence, backbeat alternatives (`standard_b2b4` vs
   `halftime_b3`), crash steps, and 50 Hz harmonic chroma novelty, storing `phase_margin`.
5. Distinguishes backbeat feel switches from doubled/halved tracker tempos (`tempo_ambiguity_flag`),
   interpolates across gaps <= 2 bars (`interpolated=True`), and flags unreliable clocks so they
   remain visible in the browser (`Controls`) while excluded from countdown training examples.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mrt3_goose.transitions.timebase import TARGET_SR_48K, TimePoint

HOP_10MS_48K = 480  # 10 ms at 48 kHz (100 Hz envelope rate)
SNAP_TOL_MS = 35.0
AGREE_TOL_MS = 35.0
MAX_NEIGHBOR_BAR_DRIFT_PCT = 4.0


@dataclass
class BarRecord:
    """One local 4/4 bar on the common timebase with phase vote & reliability diagnostics."""

    bar_index: int
    start_tp: TimePoint
    end_tp: TimePoint
    regression_start_48k: int
    unsnapped_beats_48k: list[int]
    refined_beats_48k: list[int]
    regression_beats_48k: list[int]
    bpm_local: float
    drift_pct_vs_prev: float
    confirmed_beats: int
    phase_winner: int
    phase_runner_up: int
    phase_margin: float
    backbeat_template: str  # "standard_b2b4" | "halftime_b3"
    meter_status: str  # "stable_4_4" | "uncertain_phase" | "tempo_drift" | "unreliable"
    interpolated: bool = False
    tempo_ambiguity_flag: bool = False
    reliable_for_countdown: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BeatGridResult:
    """Complete beat & bar grid for one contiguous stem source or full-mix recording."""

    source_id: str
    clock_source: str  # "dual_mix_and_drums" | "mix_only_provisional"
    orig_sr: int
    offset_48k_in_recording: int
    median_bpm: float
    mean_beat_agreement_ms: float | None
    beat_confirmation_rate: float
    tempo_ambiguity_count: int
    interpolated_bar_count: int
    stable_4_4_bar_count: int
    total_bars: int
    bars: list[BarRecord] = field(default_factory=list)
    clock_arm: str = "C0_baseline"
    raw_drums_beats_48k: list[int] = field(default_factory=list)
    raw_mix_independent_beats_48k: list[int] = field(default_factory=list)
    raw_mix_shared_prior_beats_48k: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _band_onset_envelope_100hz(
    mono_48k: np.ndarray, low_hz: float | None, high_hz: float | None
) -> np.ndarray:
    """Compute a 100 Hz (10 ms hop) half-wave rectified RMS-derivative onset envelope."""
    nyq = TARGET_SR_48K / 2.0
    x64 = mono_48k.astype(np.float64, copy=False)
    if low_hz is None and high_hz is not None:
        sos = butter(4, high_hz / nyq, btype="low", output="sos")
        y = sosfiltfilt(sos, x64)
    elif low_hz is not None and high_hz is None:
        sos = butter(4, low_hz / nyq, btype="high", output="sos")
        y = sosfiltfilt(sos, x64)
    elif low_hz is not None and high_hz is not None:
        sos = butter(4, [low_hz / nyq, high_hz / nyq], btype="band", output="sos")
        y = sosfiltfilt(sos, x64)
    else:
        y = x64

    n_frames = max(1, len(y) // HOP_10MS_48K)
    trimmed = y[: n_frames * HOP_10MS_48K].reshape(n_frames, HOP_10MS_48K)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-12)
    log_rms = np.log1p(20.0 * rms)
    onset = np.maximum(0.0, np.diff(log_rms, prepend=0.0))
    mean_v = float(np.mean(onset))
    return (onset / (mean_v + 1e-9)).astype(np.float32)


def compute_drum_and_mix_envelopes_100hz(
    *,
    mix_mono_48k: np.ndarray,
    drums_mono_48k: np.ndarray | None,
    bass_mono_48k: np.ndarray | None,
    harm_mono_48k: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Compute standardized 100 Hz envelopes for beat tracking and 8-bar phase voting."""
    src_perc = drums_mono_48k if drums_mono_48k is not None else mix_mono_48k
    kick = _band_onset_envelope_100hz(src_perc, None, 110.0)
    snare = _band_onset_envelope_100hz(src_perc, 200.0, 1800.0)
    hats_crash = _band_onset_envelope_100hz(src_perc, 4000.0, 12000.0)
    bass_env = (
        _band_onset_envelope_100hz(bass_mono_48k, 35.0, 220.0)
        if bass_mono_48k is not None
        else kick
    )
    mix_low = _band_onset_envelope_100hz(mix_mono_48k, None, 150.0)
    mix_mid = _band_onset_envelope_100hz(mix_mono_48k, 200.0, 2500.0)
    mix_hi = _band_onset_envelope_100hz(mix_mono_48k, 4000.0, 12000.0)
    mix_oenv = (0.45 * mix_low + 0.40 * mix_mid + 0.15 * mix_hi).astype(np.float32)
    drums_oenv = (0.50 * kick + 0.40 * snare + 0.10 * hats_crash).astype(np.float32)

    # 50 Hz -> 100 Hz upsampled harmonic chroma novelty
    harm_src = harm_mono_48k if harm_mono_48k is not None else mix_mono_48k
    n_frames = len(mix_oenv)
    if len(harm_src) >= TARGET_SR_48K * 2:
        chroma = librosa.feature.chroma_stft(
            y=harm_src.astype(np.float32),
            sr=TARGET_SR_48K,
            n_fft=4096,
            hop_length=HOP_10MS_48K * 2,
        )
        cnorm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)
        dots = np.sum(cnorm[:, 1:] * cnorm[:, :-1], axis=0)
        nov_50 = np.concatenate(([0.0], np.maximum(0.0, 1.0 - dots)))
        nov_100 = np.repeat(nov_50, 2)[:n_frames]
        if len(nov_100) < n_frames:
            nov_100 = np.pad(nov_100, (0, n_frames - len(nov_100)))
    else:
        nov_100 = np.zeros(n_frames, dtype=np.float32)

    return {
        "mix_oenv": mix_oenv,
        "drums_oenv": drums_oenv,
        "kick": kick,
        "snare": snare,
        "hats_crash": hats_crash,
        "bass": bass_env,
        "chroma_novelty": (nov_100 / (float(np.mean(nov_100)) + 1e-9)).astype(np.float32),
    }


def _fold_tempo_range(bpm: float) -> float:
    out = float(bpm)
    if out <= 0.0:
        return 115.0
    while out < 72.0:
        out *= 2.0
    while out > 152.0:
        out *= 0.5
    return out


def _track_beats_windowed_100hz(
    oenv_100hz: np.ndarray,
    start_bpm: float = 115.0,
    *,
    use_window_local_tempo: bool = False,
    external_window_bpms: list[float] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Track beat frames (100 Hz) in 30s windows with 15s hop, keeping window centers."""
    n_frames = len(oenv_100hz)
    if n_frames < 200:
        return np.array([], dtype=np.int64), []

    global_tempo, _ = librosa.beat.beat_track(
        onset_envelope=oenv_100hz,
        sr=100,
        hop_length=1,
        start_bpm=start_bpm,
        tightness=100,
    )
    prior_bpm = _fold_tempo_range(float(np.atleast_1d(global_tempo)[0]))

    win = 3000  # 30.0 s at 100 Hz
    hop = 1500  # 15.0 s at 100 Hz
    if n_frames <= win + 500:
        w_bpm = (
            external_window_bpms[0]
            if (external_window_bpms and len(external_window_bpms) > 0)
            else prior_bpm
        )
        _, beats = librosa.beat.beat_track(
            onset_envelope=oenv_100hz,
            sr=100,
            hop_length=1,
            start_bpm=w_bpm,
            tightness=100,
            trim=False,
        )
        return np.asarray(beats, dtype=np.int64), [w_bpm]

    kept_beats: list[int] = []
    used_bpms: list[float] = []
    starts = list(range(0, max(1, n_frames - win + 1), hop))
    if starts[-1] + win < n_frames:
        starts.append(max(0, n_frames - win))

    for idx, s0 in enumerate(starts):
        s1 = min(n_frames, s0 + win)
        if external_window_bpms is not None and idx < len(external_window_bpms):
            w_bpm = float(external_window_bpms[idx])
        elif use_window_local_tempo:
            loc_t, _ = librosa.beat.beat_track(
                onset_envelope=oenv_100hz[s0:s1],
                sr=100,
                hop_length=1,
                start_bpm=prior_bpm,
                tightness=100,
            )
            w_bpm = _fold_tempo_range(float(np.atleast_1d(loc_t)[0]))
        else:
            w_bpm = prior_bpm
        used_bpms.append(w_bpm)

        _, b_local = librosa.beat.beat_track(
            onset_envelope=oenv_100hz[s0:s1],
            sr=100,
            hop_length=1,
            start_bpm=w_bpm,
            tightness=100,
            trim=False,
        )
        b_global = np.asarray(b_local, dtype=np.int64) + s0
        keep_lo = 0 if idx == 0 else s0 + 750
        keep_hi = n_frames if idx == len(starts) - 1 else s0 + 2250
        sel = b_global[(b_global >= keep_lo) & (b_global < keep_hi)]
        for bf in sel:
            if kept_beats and abs(int(bf) - kept_beats[-1]) < int(round(30.0 / w_bpm * 100)):
                continue
            kept_beats.append(int(bf))

    return np.asarray(sorted(kept_beats), dtype=np.int64), used_bpms


def _normalize_octave_and_interpolate_gaps(
    beats_100hz: np.ndarray, oenv_100hz: np.ndarray
) -> tuple[np.ndarray, set[int], set[int]]:
    """Resolve 2x / 0.5x tracker tempo flips and interpolate short gaps (<= 2 bars = 8 beats).

    Returns `(clean_beats_100hz, ambiguity_beat_indices, interpolated_beat_indices)`.
    """
    if len(beats_100hz) < 8:
        return beats_100hz, set(), set()

    ibis = np.diff(beats_100hz).astype(np.float64)
    med_ibi = float(np.median(ibis))
    # Fold global median IBI into [70, 152] BPM -> [39.5, 85.7] frames at 100 Hz
    while med_ibi < 39.5:
        med_ibi *= 2.0
    while med_ibi > 85.7:
        med_ibi *= 0.5

    out: list[int] = [int(beats_100hz[0])]
    ambiguity_idx: set[int] = set()
    interp_idx: set[int] = set()

    i = 1
    while i < len(beats_100hz):
        cur = int(beats_100hz[i])
        dt = cur - out[-1]
        ratio = dt / med_ibi
        if ratio < 0.65:
            # Sub-beat tick: if the next beat lands cleanly on ~1x IBI, drop the ornament tick
            # silently; otherwise mark genuine 2x tracker tempo ambiguity.
            has_on_grid_next = (
                i + 1 < len(beats_100hz)
                and 0.82 <= (int(beats_100hz[i + 1]) - out[-1]) / med_ibi <= 1.18
            )
            if not has_on_grid_next:
                ambiguity_idx.add(len(out))
            i += 1
            continue
        if 1.75 <= ratio <= 2.25:
            # Could be half-time tracker flip OR a 1-beat silence gap
            mid = int(round(0.5 * (out[-1] + cur)))
            local_e = float(np.mean(oenv_100hz[max(0, mid - 5) : min(len(oenv_100hz), mid + 6)]))
            if local_e >= 0.35:
                ambiguity_idx.add(len(out))
            else:
                interp_idx.add(len(out))
            out.append(mid)
            out.append(cur)
            i += 1
            continue
        if 2.25 < ratio <= 9.0:
            # Silence / stop-time gap up to ~2 bars (8 beats): interpolate evenly
            base_beat = out[-1]
            n_steps = max(2, int(round(ratio)))
            for k in range(1, n_steps):
                interp_b = int(round(base_beat + k * (dt / float(n_steps))))
                interp_idx.add(len(out))
                out.append(interp_b)
            out.append(cur)
            i += 1
            continue
        out.append(cur)
        i += 1

    return np.asarray(out, dtype=np.int64), ambiguity_idx, interp_idx


def _refine_beats_to_peaks_48k(
    beats_100hz: np.ndarray,
    perc_env_100hz: np.ndarray,
    total_samples_48k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(unsnapped_48k, refined_48k)` snapping within ±35 ms (3.5 frames @ 100 Hz)."""
    unsnapped_48k = np.clip(beats_100hz * HOP_10MS_48K, 0, max(0, total_samples_48k - 1))
    rad = int(round(SNAP_TOL_MS / 10.0))  # 4 frames = ±40 ms coarse, clamped to ±35 ms
    max_shift_48k = int(round((SNAP_TOL_MS / 1000.0) * TARGET_SR_48K))
    refined_48k = unsnapped_48k.copy()
    n_env = len(perc_env_100hz)
    for idx, bf in enumerate(beats_100hz):
        lo = max(0, int(bf) - rad)
        hi = min(n_env, int(bf) + rad + 1)
        if hi <= lo:
            continue
        pk = lo + int(np.argmax(perc_env_100hz[lo:hi]))
        # Parabolic sub-frame interpolation around peak
        sub = float(pk)
        if 0 < pk < n_env - 1:
            y0, y1, y2 = (
                float(perc_env_100hz[pk - 1]),
                float(perc_env_100hz[pk]),
                float(perc_env_100hz[pk + 1]),
            )
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9 and y1 >= y0 and y1 >= y2:
                sub = float(pk) + 0.5 * (y0 - y2) / denom
        cand_48k = int(round(sub * HOP_10MS_48K))
        delta = max(-max_shift_48k, min(max_shift_48k, cand_48k - int(unsnapped_48k[idx])))
        refined_48k[idx] = max(0, min(total_samples_48k - 1, int(unsnapped_48k[idx]) + delta))
    return unsnapped_48k, refined_48k


def _vote_bar_phases_8bar(
    beats_100hz: np.ndarray,
    envs: dict[str, np.ndarray],
    *,
    apply_global_bias: bool = True,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Vote across phases `p in {0, 1, 2, 3}` on sliding 8-bar windows (32 beats, hop 8 beats).

    Returns `(global_phase, per_beat_winner, per_beat_runner_up, per_beat_margin, per_beat_tpl)`.
    """
    n_beats = len(beats_100hz)
    n_env = len(envs["kick"])
    idx = np.clip(beats_100hz, 0, max(0, n_env - 1))

    def _sample_win(arr: np.ndarray) -> np.ndarray:
        out = np.zeros(n_beats, dtype=np.float64)
        for j, f in enumerate(idx):
            lo = max(0, int(f) - 2)
            hi = min(len(arr), int(f) + 3)
            out[j] = float(np.max(arr[lo:hi])) if hi > lo else 0.0
        return out

    k_b = _sample_win(envs["kick"])
    s_b = _sample_win(envs["snare"])
    c_b = _sample_win(envs["hats_crash"])
    ba_b = _sample_win(envs["bass"])
    ch_b = _sample_win(envs["chroma_novelty"])
    tr_b = _sample_win(envs["mix_oenv"])

    def _score_slice(lo_b: int, hi_b: int) -> tuple[np.ndarray, list[str]]:
        scores = np.zeros(4, dtype=np.float64)
        tpls: list[str] = []
        for p in range(4):
            b1 = np.arange(lo_b + p, hi_b, 4)
            b1 = b1[b1 + 3 < hi_b]
            if len(b1) == 0:
                tpls.append("standard_b2b4")
                continue
            b2 = b1 + 1
            b3 = b1 + 2
            b4 = b1 + 3
            kick_bass_s = float(np.mean(np.log1p(k_b[b1] + 0.6 * ba_b[b1])))
            sn_std = float(np.mean(np.log1p(0.5 * (s_b[b2] + s_b[b4]))))
            sn_ht = float(np.mean(np.log1p(s_b[b3])))
            sn_b1 = float(np.mean(np.log1p(s_b[b1])))
            if sn_ht > sn_std * 1.12:
                backbeat_s = sn_ht - 0.5 * sn_b1
                tpls.append("halftime_b3")
            else:
                backbeat_s = sn_std - 0.5 * sn_b1
                tpls.append("standard_b2b4")
            crash_s = 0.25 * float(np.mean(np.log1p(c_b[b1])))
            chroma_s = 0.30 * float(np.mean(np.log1p(ch_b[b1])))
            tracker_s = 0.15 * float(np.mean(np.log1p(tr_b[b1])))
            scores[p] = 1.0 * kick_bass_s + 1.15 * backbeat_s + crash_s + chroma_s + tracker_s
        return scores, tpls

    global_scores, global_tpls = _score_slice(0, n_beats)
    g_order = np.argsort(-global_scores)
    global_phase = int(g_order[0])

    win_beats = 32  # 8 bars
    hop_beats = 8  # 2 bars
    acc_scores = np.zeros((n_beats, 4), dtype=np.float64)
    acc_weights = np.zeros(n_beats, dtype=np.float64)
    tpl_votes = np.zeros((n_beats, 2), dtype=np.float64)  # col 0: std, col 1: ht

    if n_beats < win_beats:
        acc_scores[:, :] = global_scores[None, :]
        acc_weights[:] = 1.0
        if global_tpls[global_phase] == "halftime_b3":
            tpl_votes[:, 1] = 1.0
        else:
            tpl_votes[:, 0] = 1.0
    else:
        for s0 in range(0, n_beats - win_beats + 1, hop_beats):
            s1 = min(n_beats, s0 + win_beats)
            sc, tpls = _score_slice(s0, s1)
            acc_scores[s0:s1, :] += sc[None, :]
            acc_weights[s0:s1] += 1.0
            win_p = int(np.argmax(sc))
            col = 1 if tpls[win_p] == "halftime_b3" else 0
            tpl_votes[s0:s1, col] += 1.0
        tail_mask = acc_weights == 0
        if np.any(tail_mask):
            acc_scores[tail_mask, :] = global_scores[None, :]
            acc_weights[tail_mask] = 1.0

    norm_scores = acc_scores / np.maximum(1.0, acc_weights[:, None])
    if apply_global_bias:
        # Baseline whole-source global-phase tie-breaker (0.025)
        norm_scores[:, global_phase] += 0.025
    order = np.argsort(-norm_scores, axis=1)
    winners = order[:, 0].astype(np.int32)
    runners = order[:, 1].astype(np.int32)
    margins = (
        norm_scores[np.arange(n_beats), winners] - norm_scores[np.arange(n_beats), runners]
    ).astype(np.float64)
    tpl_list = [
        "halftime_b3" if tpl_votes[i, 1] > tpl_votes[i, 0] else "standard_b2b4"
        for i in range(n_beats)
    ]
    return global_phase, winners, runners, margins, tpl_list


def _build_local_phase_bar_starts(
    n_beats: int,
    global_phase: int,
    win_ph: np.ndarray,
    margins: np.ndarray,
    *,
    local_phase_continuity: bool,
) -> list[tuple[int, bool]]:
    """Return `[(beat_start_i0, is_locally_phase_consistent), ...]`.

    - When `local_phase_continuity=False` (`C0`/`C2` baseline): fixed 4-beat stride from
      `global_phase`, requiring `win_ph[i0] == global_phase` and `margin >= 0.015`.
    - When `local_phase_continuity=True` (`C1`/`C3`): tracks local 8-bar phase `win_ph` and
      re-anchors bar boundaries smoothly when a confident new local phase (`margin >= 0.035`
      sustained over >= 4 beats) takes over after an odd turnaround or vocal break.
    """
    if not local_phase_continuity:
        out: list[tuple[int, bool]] = []
        for i0 in range(global_phase, n_beats - 4, 4):
            ok = int(win_ph[i0]) == global_phase and float(margins[i0]) >= 0.015
            out.append((i0, ok))
        return out

    # Start from the first confident local phase if beat 0 is a weak/ambiguous intro pickup
    cur_p = int(win_ph[0]) if len(win_ph) > 0 else global_phase
    if len(margins) > 0 and float(margins[0]) < 0.015:
        for j in range(min(len(win_ph), 32)):
            if float(margins[j]) >= 0.018:
                cur_p = int(win_ph[j])
                break
    i0 = cur_p
    out_loc: list[tuple[int, bool]] = []
    while i0 + 4 < n_beats:
        cand_p = int(win_ph[i0])
        cand_m = float(margins[i0])
        if (
            cand_p != cur_p
            and cand_m >= 0.018
            and i0 + 16 < n_beats
            and all(int(win_ph[i0 + k]) == cand_p for k in (4, 8, 12))
        ):
            # Re-align to new sustained local phase at next matching beat index `>= i0`
            shift = (cand_p - (i0 % 4)) % 4
            if shift > 0 and i0 + shift + 4 < n_beats:
                i0 = i0 + shift
            cur_p = cand_p
            out_loc.append((i0, False))  # Turnaround transition bar marked uncertain
            i0 += 4
            continue
        ok = (int(win_ph[i0]) == cur_p) and (cand_m >= 0.015)
        out_loc.append((i0, ok))
        i0 += 4
    return out_loc


def build_beat_and_bar_grid_from_envs(
    *,
    source_id: str,
    orig_sr: int,
    offset_48k_in_recording: int,
    total_48k: int,
    envs: dict[str, np.ndarray],
    has_drums: bool,
    local_phase_continuity: bool = False,
    shared_local_tempo_prior: bool = False,
) -> BeatGridResult:
    """Build beat/bar grid from precomputed 100 Hz envelopes under any factorial clock arm."""
    if not local_phase_continuity and not shared_local_tempo_prior:
        clock_arm = "C0_baseline"
    elif local_phase_continuity and not shared_local_tempo_prior:
        clock_arm = "C1_local_phase_only"
    elif not local_phase_continuity and shared_local_tempo_prior:
        clock_arm = "C2_shared_local_tempo_only"
    else:
        clock_arm = "C3_both"

    clock_source = "dual_mix_and_drums" if has_drums else "mix_only_provisional"
    primary_oenv = envs["drums_oenv"] if has_drums else envs["mix_oenv"]

    # Always preserve independent raw tracker outputs!
    raw_indep_primary, _ = _track_beats_windowed_100hz(primary_oenv, use_window_local_tempo=False)
    raw_indep_mix, _ = (
        _track_beats_windowed_100hz(envs["mix_oenv"], use_window_local_tempo=False)
        if has_drums
        else (raw_indep_primary, [])
    )

    if shared_local_tempo_prior:
        joint_oenv = (
            (0.5 * envs["drums_oenv"] + 0.5 * envs["mix_oenv"]).astype(np.float32)
            if has_drums
            else primary_oenv
        )
        _, win_bpms = _track_beats_windowed_100hz(joint_oenv, use_window_local_tempo=True)
        raw_primary, _ = _track_beats_windowed_100hz(primary_oenv, external_window_bpms=win_bpms)
    else:
        raw_primary = raw_indep_primary
        win_bpms = []

    beats_100hz, amb_set, interp_set = _normalize_octave_and_interpolate_gaps(
        raw_primary, primary_oenv
    )

    raw_drums_48k_list = (
        [offset_48k_in_recording + int(b * HOP_10MS_48K) for b in raw_indep_primary.tolist()]
        if has_drums
        else []
    )
    raw_mix_indep_48k_list = [
        offset_48k_in_recording + int(b * HOP_10MS_48K) for b in raw_indep_mix.tolist()
    ]

    if len(beats_100hz) < 8:
        return BeatGridResult(
            source_id=source_id,
            clock_source=clock_source,
            orig_sr=orig_sr,
            offset_48k_in_recording=offset_48k_in_recording,
            median_bpm=0.0,
            mean_beat_agreement_ms=None,
            beat_confirmation_rate=0.0,
            tempo_ambiguity_count=0,
            interpolated_bar_count=0,
            stable_4_4_bar_count=0,
            total_bars=0,
            bars=[],
            clock_arm=clock_arm,
            raw_drums_beats_48k=raw_drums_48k_list,
            raw_mix_independent_beats_48k=raw_mix_indep_48k_list,
        )

    perc_snap_env = 0.55 * envs["kick"] + 0.45 * envs["snare"]
    unsnapped_48k, refined_48k = _refine_beats_to_peaks_48k(beats_100hz, perc_snap_env, total_48k)

    confirmed_mask = np.ones(len(beats_100hz), dtype=bool)
    agree_ms_list: list[float] = []
    raw_mix_shared_48k_list: list[int] | None = None
    if has_drums:
        if shared_local_tempo_prior:
            mix_beats_100, _ = _track_beats_windowed_100hz(
                envs["mix_oenv"], external_window_bpms=win_bpms
            )
            raw_mix_shared_48k_list = [
                offset_48k_in_recording + int(b * HOP_10MS_48K) for b in mix_beats_100.tolist()
            ]
        else:
            mix_beats_100 = raw_indep_mix

        if len(mix_beats_100) > 0:
            _, mix_refined_48k = _refine_beats_to_peaks_48k(
                mix_beats_100, 0.55 * envs["mix_oenv"] + 0.45 * envs["kick"], total_48k
            )
            tol_48k = int(round((AGREE_TOL_MS / 1000.0) * TARGET_SR_48K))
            for i, b_s in enumerate(refined_48k):
                idx_near = int(np.argmin(np.abs(mix_refined_48k - b_s)))
                diff_s = abs(int(mix_refined_48k[idx_near]) - int(b_s))
                agree_ms_list.append(diff_s * 1000.0 / float(TARGET_SR_48K))
                confirmed_mask[i] = diff_s <= tol_48k
        else:
            confirmed_mask[:] = False
    else:
        for i, bf in enumerate(beats_100hz):
            lo = max(0, int(bf) - 2)
            hi = min(len(primary_oenv), int(bf) + 3)
            confirmed_mask[i] = i not in interp_set and float(np.max(primary_oenv[lo:hi])) >= 0.25

    reg_beats_48k = unsnapped_48k.copy()
    for i in range(len(unsnapped_48k)):
        if i >= 8:
            lo = max(0, i - 16)
            xs = np.arange(lo, i, dtype=np.float64)
            ys = refined_48k[lo:i].astype(np.float64)
            slope, intercept = np.polyfit(xs, ys, 1)
            reg_beats_48k[i] = int(round(slope * float(i) + intercept))
        elif len(unsnapped_48k) >= 8:
            xs = np.arange(1, min(len(unsnapped_48k), 13), dtype=np.float64)
            ys = refined_48k[1 : min(len(unsnapped_48k), 13)].astype(np.float64)
            slope, intercept = np.polyfit(xs, ys, 1)
            reg_beats_48k[i] = int(round(slope * float(i) + intercept))

    global_phase, win_ph, run_ph, margins, tpls = _vote_bar_phases_8bar(
        beats_100hz, envs, apply_global_bias=not local_phase_continuity
    )
    bar_starts_info = _build_local_phase_bar_starts(
        len(beats_100hz),
        global_phase,
        win_ph,
        margins,
        local_phase_continuity=local_phase_continuity,
    )

    raw_bars: list[dict[str, Any]] = []
    prev_dur_48k: int | None = None
    for b_idx, (i0, phase_consistent) in enumerate(bar_starts_info):
        s_start_local = int(refined_48k[i0])
        s_end_local = int(refined_48k[i0 + 4])
        dur_48k = max(1, s_end_local - s_start_local)
        bpm_loc = 4.0 * 60.0 * TARGET_SR_48K / float(dur_48k)
        drift_pct = (
            abs(dur_48k - prev_dur_48k) * 100.0 / float(prev_dur_48k)
            if prev_dur_48k is not None
            else 0.0
        )
        prev_dur_48k = dur_48k

        b_range = range(i0, i0 + 4)
        conf_cnt = int(sum(1 for j in b_range if confirmed_mask[j]))
        is_interp = any(j in interp_set for j in range(i0, i0 + 5))
        is_amb = any(j in amb_set for j in range(i0, i0 + 5))
        loc_win = int(win_ph[i0])
        loc_run = int(run_ph[i0])
        loc_margin = float(margins[i0])

        raw_bars.append(
            {
                "bar_index": b_idx,
                "i0": i0,
                "s_start_local": s_start_local,
                "s_end_local": s_end_local,
                "bpm_loc": bpm_loc,
                "drift_pct": drift_pct,
                "conf_cnt": conf_cnt,
                "is_interp": is_interp,
                "is_amb": is_amb,
                "loc_win": loc_win,
                "loc_run": loc_run,
                "loc_margin": loc_margin,
                "phase_consistent": phase_consistent,
                "tpl": tpls[i0],
            }
        )

    n_bars = len(raw_bars)
    consistent_flags = np.array([rb["phase_consistent"] for rb in raw_bars], dtype=bool)
    stable_8bar = np.zeros(n_bars, dtype=bool)
    run_start = 0
    while run_start < n_bars:
        if not consistent_flags[run_start]:
            run_start += 1
            continue
        run_end = run_start
        while run_end < n_bars and consistent_flags[run_end]:
            run_end += 1
        if (run_end - run_start) >= 8:
            stable_8bar[run_start:run_end] = True
        run_start = run_end

    bars_out: list[BarRecord] = []
    for b_idx, rb in enumerate(raw_bars):
        i0 = rb["i0"]
        if rb["conf_cnt"] < 3:
            m_status = "unreliable"
        elif rb["drift_pct"] > MAX_NEIGHBOR_BAR_DRIFT_PCT:
            m_status = "tempo_drift"
        elif not stable_8bar[b_idx]:
            m_status = "uncertain_phase"
        else:
            m_status = "stable_4_4"

        reliable_cd = (
            m_status == "stable_4_4"
            and not rb["is_interp"]
            and rb["drift_pct"] <= MAX_NEIGHBOR_BAR_DRIFT_PCT
            and has_drums
        )
        abs_start_48k = offset_48k_in_recording + rb["s_start_local"]
        abs_end_48k = offset_48k_in_recording + rb["s_end_local"]
        start_tp = TimePoint.from_48k(
            abs_start_48k,
            orig_sr,
            local_bar=b_idx,
            local_beat_in_bar=1.0,
            grid_interpolated=rb["is_interp"],
        )
        end_tp = TimePoint.from_48k(
            abs_end_48k,
            orig_sr,
            local_bar=b_idx + 1,
            local_beat_in_bar=1.0,
            grid_interpolated=rb["is_interp"],
        )
        bars_out.append(
            BarRecord(
                bar_index=b_idx,
                start_tp=start_tp,
                end_tp=end_tp,
                regression_start_48k=offset_48k_in_recording + int(reg_beats_48k[i0]),
                unsnapped_beats_48k=[
                    offset_48k_in_recording + int(unsnapped_48k[j]) for j in range(i0, i0 + 4)
                ],
                refined_beats_48k=[
                    offset_48k_in_recording + int(refined_48k[j]) for j in range(i0, i0 + 4)
                ],
                regression_beats_48k=[
                    offset_48k_in_recording + int(reg_beats_48k[j]) for j in range(i0, i0 + 4)
                ],
                bpm_local=round(rb["bpm_loc"], 2),
                drift_pct_vs_prev=round(rb["drift_pct"], 2),
                confirmed_beats=rb["conf_cnt"],
                phase_winner=rb["loc_win"],
                phase_runner_up=rb["loc_run"],
                phase_margin=round(rb["loc_margin"], 4),
                backbeat_template=rb["tpl"],
                meter_status=m_status,
                interpolated=rb["is_interp"],
                tempo_ambiguity_flag=rb["is_amb"],
                reliable_for_countdown=reliable_cd,
            )
        )

    bpms = [b.bpm_local for b in bars_out if 50.0 <= b.bpm_local <= 200.0]
    return BeatGridResult(
        source_id=source_id,
        clock_source=clock_source,
        orig_sr=orig_sr,
        offset_48k_in_recording=offset_48k_in_recording,
        median_bpm=round(float(np.median(bpms)), 2) if bpms else 0.0,
        mean_beat_agreement_ms=(round(float(np.mean(agree_ms_list)), 2) if agree_ms_list else None),
        beat_confirmation_rate=round(float(np.mean(confirmed_mask)), 4),
        tempo_ambiguity_count=sum(1 for b in bars_out if b.tempo_ambiguity_flag),
        interpolated_bar_count=sum(1 for b in bars_out if b.interpolated),
        stable_4_4_bar_count=sum(1 for b in bars_out if b.meter_status == "stable_4_4"),
        total_bars=len(bars_out),
        bars=bars_out,
        clock_arm=clock_arm,
        raw_drums_beats_48k=raw_drums_48k_list,
        raw_mix_independent_beats_48k=raw_mix_indep_48k_list,
        raw_mix_shared_prior_beats_48k=raw_mix_shared_48k_list,
    )


def build_beat_and_bar_grid(
    *,
    source_id: str,
    orig_sr: int,
    offset_48k_in_recording: int,
    mix_mono_48k: np.ndarray,
    drums_mono_48k: np.ndarray | None = None,
    bass_mono_48k: np.ndarray | None = None,
    harm_mono_48k: np.ndarray | None = None,
    local_phase_continuity: bool = False,
    shared_local_tempo_prior: bool = False,
) -> tuple[BeatGridResult, dict[str, np.ndarray]]:
    """Build common beat/bar grid with dual-source validation and 8-bar local 4/4 phase votes."""
    total_48k = len(mix_mono_48k)
    envs = compute_drum_and_mix_envelopes_100hz(
        mix_mono_48k=mix_mono_48k,
        drums_mono_48k=drums_mono_48k,
        bass_mono_48k=bass_mono_48k,
        harm_mono_48k=harm_mono_48k,
    )
    grid = build_beat_and_bar_grid_from_envs(
        source_id=source_id,
        orig_sr=orig_sr,
        offset_48k_in_recording=offset_48k_in_recording,
        total_48k=total_48k,
        envs=envs,
        has_drums=drums_mono_48k is not None,
        local_phase_continuity=local_phase_continuity,
        shared_local_tempo_prior=shared_local_tempo_prior,
    )
    return grid, envs
