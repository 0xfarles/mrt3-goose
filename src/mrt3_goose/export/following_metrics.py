"""Offline free-running guitar-following metrics for Gate 4 evaluation (FOLLOWING_PLAN.md Step 2).

Measures how tightly generated accompaniment locks onto the driving guitar using **onset
lock** as the primary validated metric (with `chroma` and `dynamics` recorded strictly as
secondary diagnostics):
- **Onset lock (primary — rhythm/pocket):** Normalized cross-correlation of positive
  log-spectral flux within a tight micro-timing window (`±5` frames = `±200 ms`, never
  widened to `±12` where steady beats false-match at wrong subdivisions), after shifting
  accompaniment by the known look-ahead offset (`accomp_delay_frames`: `7` for offline MRT3
  renders, `8` for look-ahead-shifted shard references, `0` for aligned raw stems).
  Empirical check on 43 real Stage A tracks at 45 s: `89%` win rate vs random tracks and
  `87%` even against a different section of the exact same performance.
- **Chroma lock (secondary diagnostic — key/harmony):** 12-bin pitch-class cosine similarity
  over jointly active frames (primarily useful for key-change / switch tests).
- **Dynamics lock (secondary diagnostic — loudness):** Pearson correlation of smoothed RMS
  dBFS envelopes (recorded for completeness; NOT averaged into the headline score because
  live jam-band dynamics often trade space inversely with lead guitar).
- **Switch Test:** Splices guitar A into guitar B at `switch_sec` and measures reaction
  latency and harmonic shift.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import stft

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE

FRAME_HOP_SAMPLES: int = 1920  # 25 Hz (40 ms/frame), matching MRT3 SpectroStream framing
STFT_N_FFT: int = 4096
MIN_RELIABLE_CLIP_SEC: float = 30.0


@dataclass(frozen=True)
class PairFollowingSim:
    """Raw similarity between one guitar clip and one accompaniment clip."""

    onset: float
    chroma: float
    dynamics: float


@dataclass(frozen=True)
class FollowingLockSummary:
    """Aggregate following lock (`self - unrelated_other`) with `onset_lock` as primary metric."""

    num_clips: int
    min_clip_sec: float
    clip_length_reliable: bool
    accomp_delay_frames: int
    max_lag_frames: int
    onset_self: float
    onset_other: float
    onset_lock: float
    onset_positive_rate: float
    onset_wins: int
    chroma_self: float
    chroma_other: float
    chroma_lock: float
    dynamics_self: float
    dynamics_other: float
    dynamics_lock: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def summary_str(self) -> str:
        short_tag = "" if self.clip_length_reliable else f" [SHORT:{self.min_clip_sec:.0f}s<30s]"
        return (
            f"onset_lock={self.onset_lock:+.4f} "
            f"(pos={100.0 * self.onset_positive_rate:4.0f}% {self.onset_wins}/{self.num_clips}, "
            f"d={self.accomp_delay_frames}f lag=±{self.max_lag_frames}) "
            f"[diag: chroma={self.chroma_lock:+.4f} dyn={self.dynamics_lock:+.4f}]{short_tag}"
        )


@dataclass(frozen=True)
class SwitchTestResult:
    """Reaction timing and harmonic shift when guitar switches from A to B."""

    pair_id: str
    switch_sec: float
    pre_a_minus_b: float
    post_b_minus_a: float
    switch_gain: float
    reaction_sec: float | None
    reaction_ctrl_sec: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PerClipFollowingLock:
    """Per-clip self vs unrelated-other following similarities."""

    clip_id: str
    onset_self: float
    onset_other: float
    onset_lock: float
    chroma_self: float
    chroma_other: float
    chroma_lock: float
    dynamics_self: float
    dynamics_other: float
    dynamics_lock: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairedBootstrapStats:
    """Paired clip-level delta with track-clustered bootstrap 95% CI and track-level stats."""

    num_clips: int
    num_tracks: int
    mean_a: float
    mean_b: float
    mean_diff: float
    se_diff: float
    t_stat: float
    wins_a_gt_b: int
    boot_ci_low: float
    boot_ci_high: float
    track_se_diff: float = 0.0
    track_t_stat: float = 0.0
    leave_one_track_out_min: float = 0.0
    leave_one_track_out_max: float = 0.0
    exact_sign_flip_p: float | None = None
    per_track_diffs: dict[str, float] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ExtendedSwitchResult:
    """Chroma switch, post-splice onset preference, and common-seed token divergence."""

    pair_id: str
    switch_sec: float
    pre_a_minus_b: float
    post_b_minus_a: float
    switch_gain: float
    reaction_sec: float | None
    post_onset_b: float
    post_onset_a: float
    post_onset_b_minus_a: float
    div_1s: float | None = None
    div_2s: float | None = None
    pre_token_match_rate: float | None = None
    reaction_ctrl_sec: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _to_mono_48k(audio_48k_stereo: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz."
    )
    arr = np.asarray(audio_48k_stereo, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo shape (N, {TARGET_CHANNELS}), got {arr.shape}"
    )
    assert arr.shape[0] >= STFT_N_FFT, (
        f"Audio too short for 4096-pt following STFT: {arr.shape[0]} samples"
    )
    return np.mean(arr.astype(np.float64), axis=1)


def _extract_25hz_features(
    audio_48k_stereo: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(chroma[T,12], onset[T], rms_db[T], active_mask[T])` on a 25 Hz (40 ms) grid."""
    mono = _to_mono_48k(audio_48k_stereo, sample_rate=sample_rate)
    freqs, _, z = stft(
        mono,
        fs=sample_rate,
        window="hann",
        nperseg=STFT_N_FFT,
        noverlap=STFT_N_FFT - FRAME_HOP_SAMPLES,
        boundary=None,
        padded=False,
    )
    mag = np.abs(z).astype(np.float64)  # (F, T)
    n_t = int(mag.shape[1])

    # 1. Frame-level smoothed RMS dBFS (secondary diagnostic)
    rms_db = np.empty((n_t,), dtype=np.float64)
    for t_i in range(n_t):
        s0 = t_i * FRAME_HOP_SAMPLES
        seg = mono[s0 : s0 + STFT_N_FFT]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        rms_db[t_i] = float(np.clip(20.0 * np.log10(rms + 1e-12), -60.0, 0.0))
    if n_t >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        rms_db = np.convolve(np.pad(rms_db, 1, mode="edge"), kernel, mode="valid")
    active_mask = rms_db > -50.0

    # 2. 12-bin pitch-class chroma (80 Hz - 4000 Hz)
    c_mask = (freqs >= 80.0) & (freqs <= 4000.0)
    c_freqs = freqs[c_mask]
    c_pow = mag[c_mask, :] ** 2  # (F_c, T)
    midi = np.round(69.0 + 12.0 * np.log2(c_freqs / 440.0)).astype(np.int32)
    pitch_class = midi % 12
    chroma = np.zeros((n_t, 12), dtype=np.float64)
    for pc in range(12):
        idx = pitch_class == pc
        if np.any(idx):
            chroma[:, pc] = np.sum(c_pow[idx, :], axis=0)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = np.where(norms > 1e-12, chroma / np.maximum(norms, 1e-12), 0.0)

    # 3. Positive log-spectral flux onset envelope (100 Hz - 8000 Hz)
    o_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    log_mag = np.log1p(100.0 * mag[o_mask, :])
    flux = np.zeros((n_t,), dtype=np.float64)
    if n_t >= 2:
        diff = np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1])
        flux[1:] = np.mean(diff, axis=0)

    return chroma, flux, rms_db, active_mask


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 4 or b.size < 4:
        return 0.0
    ac = a - float(np.mean(a))
    bc = b - float(np.mean(b))
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(ac, bc) / denom, -1.0, 1.0))


def _max_lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int) -> float:
    n = min(a.size, b.size)
    if n <= 2 * max_lag + 4:
        return _pearson(a[:n], b[:n])
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            c = _pearson(a[:n], b[:n])
        elif lag > 0:
            c = _pearson(a[: n - lag], b[lag:n])
        else:
            c = _pearson(a[-lag:n], b[: n + lag])
        if c > best:
            best = c
    return float(best)


def _align_feature_pair(
    gf: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    af: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    accomp_delay_frames: int,
    skip_start_frames: int,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Shift `accomp` right by `accomp_delay_frames` (compensating look-ahead lead) & trim."""
    g_chr, g_ons, g_dyn, g_act = gf
    a_chr, a_ons, a_dyn, a_act = af
    d = max(0, int(accomp_delay_frames))
    # When accomp leads guitar by d frames, guitar[d + t] aligns with accomp[t]
    g_chr, g_ons, g_dyn, g_act = g_chr[d:], g_ons[d:], g_dyn[d:], g_act[d:]
    n = min(g_chr.shape[0], a_chr.shape[0])
    s0 = min(skip_start_frames, max(0, n - 10))
    return (
        (g_chr[s0:n], g_ons[s0:n], g_dyn[s0:n], g_act[s0:n]),
        (a_chr[s0:n], a_ons[s0:n], a_dyn[s0:n], a_act[s0:n]),
    )


def score_guitar_accomp_pair(
    guitar_48k: np.ndarray,
    accomp_48k: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    accomp_delay_frames: int = 0,
    max_lag_frames: int = 5,
    skip_start_frames: int = 12,
) -> PairFollowingSim:
    """Compute onset (primary), chroma, and dynamics similarity for one aligned pair."""
    gf = _extract_25hz_features(guitar_48k, sample_rate=sample_rate)
    af = _extract_25hz_features(accomp_48k, sample_rate=sample_rate)
    (g_chr, g_ons, g_dyn, g_act), (a_chr, a_ons, a_dyn, a_act) = _align_feature_pair(
        gf,
        af,
        accomp_delay_frames=accomp_delay_frames,
        skip_start_frames=skip_start_frames,
    )
    both_act = g_act & a_act
    if np.any(both_act):
        chroma_sim = float(np.mean(np.sum(g_chr[both_act] * a_chr[both_act], axis=1)))
    else:
        chroma_sim = 0.0
    onset_sim = _max_lag_corr(g_ons, a_ons, max_lag=max_lag_frames)
    dynamics_sim = _max_lag_corr(g_dyn, a_dyn, max_lag=max_lag_frames)
    return PairFollowingSim(onset=onset_sim, chroma=chroma_sim, dynamics=dynamics_sim)


def _base_clip_id(key: str) -> str:
    return key.rsplit("__s", 1)[0] if "__s" in key else key


def score_following_lock_detailed(
    guitar_by_clip: Mapping[str, np.ndarray],
    accomp_by_clip: Mapping[str, np.ndarray],
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    accomp_delay_frames: int = 0,
    max_lag_frames: int = 5,
    skip_start_frames: int = 12,
) -> tuple[FollowingLockSummary, dict[str, PerClipFollowingLock]]:
    """Score `self_sim - mean_unrelated_guitar_sim` returning both aggregate and per-clip dicts."""
    keys = sorted(accomp_by_clip.keys())
    assert keys, "accomp_by_clip cannot be empty."

    g_feats = {
        gk: _extract_25hz_features(gw, sample_rate=sample_rate) for gk, gw in guitar_by_clip.items()
    }
    a_feats = {
        ak: _extract_25hz_features(aw, sample_rate=sample_rate) for ak, aw in accomp_by_clip.items()
    }
    min_samples = min(
        min(int(gw.shape[0]) for gw in guitar_by_clip.values()),
        min(int(aw.shape[0]) for aw in accomp_by_clip.values()),
    )
    min_clip_sec = min_samples / float(sample_rate)

    def _sim_from_feats(gf, af) -> PairFollowingSim:
        (g_chr, g_ons, g_dyn, g_act), (a_chr, a_ons, a_dyn, a_act) = _align_feature_pair(
            gf,
            af,
            accomp_delay_frames=accomp_delay_frames,
            skip_start_frames=skip_start_frames,
        )
        both = g_act & a_act
        c_sim = float(np.mean(np.sum(g_chr[both] * a_chr[both], axis=1))) if np.any(both) else 0.0
        o_sim = _max_lag_corr(g_ons, a_ons, max_lag=max_lag_frames)
        d_sim = _max_lag_corr(g_dyn, a_dyn, max_lag=max_lag_frames)
        return PairFollowingSim(onset=o_sim, chroma=c_sim, dynamics=d_sim)

    g_keys = sorted(g_feats.keys())
    self_o, other_o, onset_wins = [], [], 0
    self_c, other_c = [], []
    self_d, other_d = [], []
    per_clip: dict[str, PerClipFollowingLock] = {}

    for ak in keys:
        gk_self = ak if ak in g_feats else _base_clip_id(ak)
        if gk_self not in g_feats:
            raise KeyError(f"Could not find driving guitar for '{ak}' in {g_keys}.")
        sim_self = _sim_from_feats(g_feats[gk_self], a_feats[ak])
        self_o.append(sim_self.onset)
        self_c.append(sim_self.chroma)
        self_d.append(sim_self.dynamics)

        unrelated = [gk for gk in g_keys if _base_clip_id(gk) != _base_clip_id(gk_self)]
        if unrelated:
            sims = [_sim_from_feats(g_feats[gk], a_feats[ak]) for gk in unrelated]
            o_oth = float(np.mean([s.onset for s in sims]))
            c_oth = float(np.mean([s.chroma for s in sims]))
            d_oth = float(np.mean([s.dynamics for s in sims]))
        else:
            o_oth = c_oth = d_oth = 0.0
        other_o.append(o_oth)
        other_c.append(c_oth)
        other_d.append(d_oth)
        if sim_self.onset > o_oth:
            onset_wins += 1
        per_clip[ak] = PerClipFollowingLock(
            clip_id=ak,
            onset_self=round(sim_self.onset, 5),
            onset_other=round(o_oth, 5),
            onset_lock=round(sim_self.onset - o_oth, 5),
            chroma_self=round(sim_self.chroma, 5),
            chroma_other=round(c_oth, 5),
            chroma_lock=round(sim_self.chroma - c_oth, 5),
            dynamics_self=round(sim_self.dynamics, 5),
            dynamics_other=round(d_oth, 5),
            dynamics_lock=round(sim_self.dynamics - d_oth, 5),
        )

    mo_s, mo_o = float(np.mean(self_o)), float(np.mean(other_o))
    mc_s, mc_o = float(np.mean(self_c)), float(np.mean(other_c))
    md_s, md_o = float(np.mean(self_d)), float(np.mean(other_d))
    summary = FollowingLockSummary(
        num_clips=len(keys),
        min_clip_sec=round(min_clip_sec, 1),
        clip_length_reliable=bool(min_clip_sec >= MIN_RELIABLE_CLIP_SEC),
        accomp_delay_frames=int(accomp_delay_frames),
        max_lag_frames=int(max_lag_frames),
        onset_self=round(mo_s, 4),
        onset_other=round(mo_o, 4),
        onset_lock=round(mo_s - mo_o, 4),
        onset_positive_rate=round(onset_wins / max(1, len(keys)), 4),
        onset_wins=onset_wins,
        chroma_self=round(mc_s, 4),
        chroma_other=round(mc_o, 4),
        chroma_lock=round(mc_s - mc_o, 4),
        dynamics_self=round(md_s, 4),
        dynamics_other=round(md_o, 4),
        dynamics_lock=round(md_s - md_o, 4),
    )
    return summary, per_clip


def score_following_lock(
    guitar_by_clip: Mapping[str, np.ndarray],
    accomp_by_clip: Mapping[str, np.ndarray],
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    accomp_delay_frames: int = 0,
    max_lag_frames: int = 5,
    skip_start_frames: int = 12,
) -> FollowingLockSummary:
    """Score `self_sim - mean_unrelated_guitar_sim` with `onset_lock` as the primary metric.

    Compensates known look-ahead offset via `accomp_delay_frames` (`7` for offline MRT3 renders,
    `8` for look-ahead-shifted shard references, `0` for aligned raw stems) while keeping
    `max_lag_frames=5` tight (`±200 ms`) to avoid wrong-subdivision beat matches.
    """
    summary, _ = score_following_lock_detailed(
        guitar_by_clip,
        accomp_by_clip,
        sample_rate=sample_rate,
        accomp_delay_frames=accomp_delay_frames,
        max_lag_frames=max_lag_frames,
        skip_start_frames=skip_start_frames,
    )
    return summary


def paired_track_bootstrap(
    arm_a_scores: Mapping[str, float],
    arm_b_scores: Mapping[str, float],
    clip_to_track: Mapping[str, str],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> PairedBootstrapStats:
    """Compute paired clip-level delta `(A - B)` with track-clustered 95% bootstrap CI."""
    common = sorted(set(arm_a_scores.keys()) & set(arm_b_scores.keys()))
    assert len(common) >= 2, f"Need at least 2 paired clips, got {len(common)}."
    vals_a = np.asarray([float(arm_a_scores[c]) for c in common], dtype=np.float64)
    vals_b = np.asarray([float(arm_b_scores[c]) for c in common], dtype=np.float64)
    diffs = vals_a - vals_b
    mean_diff = float(np.mean(diffs))
    se_diff = float(np.std(diffs, ddof=1) / np.sqrt(len(common)))
    t_stat = float(mean_diff / se_diff) if se_diff > 1e-12 else 0.0
    wins = int(np.sum(diffs > 0.0))

    by_track: dict[str, list[float]] = {}
    for c, d in zip(common, diffs, strict=True):
        tid = clip_to_track.get(c, c)
        by_track.setdefault(tid, []).append(float(d))
    track_keys = sorted(by_track.keys())
    track_arrays = [np.asarray(by_track[t], dtype=np.float64) for t in track_keys]
    per_track_means = np.asarray([float(np.mean(a)) for a in track_arrays], dtype=np.float64)
    per_track_map = {
        tk: round(float(m), 5) for tk, m in zip(track_keys, per_track_means, strict=True)
    }

    n_tracks = len(track_arrays)
    if n_tracks >= 2:
        track_se = float(np.std(per_track_means, ddof=1) / np.sqrt(n_tracks))
        track_t = float(np.mean(per_track_means) / track_se) if track_se > 1e-12 else 0.0
        loo_means = [
            float(np.mean(np.concatenate([track_arrays[j] for j in range(n_tracks) if j != i])))
            for i in range(n_tracks)
        ]
        loo_min = float(min(loo_means))
        loo_max = float(max(loo_means))
    else:
        track_se = 0.0
        track_t = 0.0
        loo_min = mean_diff
        loo_max = mean_diff

    sign_flip_p: float | None = None
    if 1 <= n_tracks <= 16:
        obs_abs = abs(float(np.mean(per_track_means)))
        n_perm = 1 << n_tracks
        bits = (np.arange(n_perm, dtype=np.uint32)[:, None] >> np.arange(n_tracks)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = np.abs((signs @ per_track_means) / float(n_tracks))
        sign_flip_p = round(float(np.mean(perm_means >= obs_abs - 1e-12)), 5)

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty((n_boot,), dtype=np.float64)
    for b_i in range(n_boot):
        draw = rng.integers(0, n_tracks, size=n_tracks)
        sampled = np.concatenate([track_arrays[idx] for idx in draw])
        boot_means[b_i] = float(np.mean(sampled))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return PairedBootstrapStats(
        num_clips=len(common),
        num_tracks=n_tracks,
        mean_a=round(float(np.mean(vals_a)), 5),
        mean_b=round(float(np.mean(vals_b)), 5),
        mean_diff=round(mean_diff, 5),
        se_diff=round(se_diff, 5),
        t_stat=round(t_stat, 3),
        wins_a_gt_b=wins,
        boot_ci_low=round(float(ci_lo), 5),
        boot_ci_high=round(float(ci_hi), 5),
        track_se_diff=round(track_se, 5),
        track_t_stat=round(track_t, 3),
        leave_one_track_out_min=round(loo_min, 5),
        leave_one_track_out_max=round(loo_max, 5),
        exact_sign_flip_p=sign_flip_p,
        per_track_diffs=per_track_map,
    )


def score_switch_response_full(
    pair_id: str,
    guitar_a_48k: np.ndarray,
    guitar_b_48k: np.ndarray,
    accomp_48k: np.ndarray,
    *,
    switch_sec: float = 20.0,
    accomp_delay_frames: int = 7,
    max_lag_frames: int = 5,
    sample_rate: int = TARGET_SAMPLE_RATE,
    window_frames: int = 50,
    sustain_frames: int = 25,
    q0_spliced: np.ndarray | None = None,
    q0_unspliced_a: np.ndarray | None = None,
    accomp_unspliced_a_48k: np.ndarray | None = None,
) -> ExtendedSwitchResult:
    """Measure chroma switch, post-splice onset preference (B - A), and coarse-token divergence."""
    base = score_switch_response(
        pair_id=pair_id,
        guitar_a_48k=guitar_a_48k,
        guitar_b_48k=guitar_b_48k,
        accomp_48k=accomp_48k,
        switch_sec=switch_sec,
        accomp_delay_frames=accomp_delay_frames,
        sample_rate=sample_rate,
        window_frames=window_frames,
        sustain_frames=sustain_frames,
        accomp_unspliced_a_48k=accomp_unspliced_a_48k,
    )

    _, ga_ons, _, _ = _extract_25hz_features(guitar_a_48k, sample_rate=sample_rate)
    _, gb_ons, _, _ = _extract_25hz_features(guitar_b_48k, sample_rate=sample_rate)
    _, ac_ons, _, _ = _extract_25hz_features(accomp_48k, sample_rate=sample_rate)
    if accomp_delay_frames > 0:
        ac_ons = np.concatenate([np.zeros((int(accomp_delay_frames),), dtype=np.float64), ac_ons])[
            : ac_ons.shape[0]
        ]

    n_min = min(ga_ons.size, gb_ons.size, ac_ons.size)
    sw_frame = int(round(switch_sec * 25.0))
    post_lo = min(sw_frame + 50, max(0, n_min - 25))
    post_ons_b = _max_lag_corr(gb_ons[post_lo:n_min], ac_ons[post_lo:n_min], max_lag=max_lag_frames)
    post_ons_a = _max_lag_corr(ga_ons[post_lo:n_min], ac_ons[post_lo:n_min], max_lag=max_lag_frames)

    div_1s: float | None = None
    div_2s: float | None = None
    pre_match: float | None = None
    if q0_spliced is not None and q0_unspliced_a is not None:
        qs = np.asarray(q0_spliced, dtype=np.int32).reshape(-1)
        qu = np.asarray(q0_unspliced_a, dtype=np.int32).reshape(-1)
        n_q = min(qs.size, qu.size)
        assert n_q >= sw_frame + 50, f"Token stream too short ({n_q}) for switch at {sw_frame}."
        if sw_frame > 0:
            pre_match = round(float(np.mean(qs[:sw_frame] == qu[:sw_frame])), 4)
        div_1s = round(
            float(np.mean(qs[sw_frame : sw_frame + 25] != qu[sw_frame : sw_frame + 25])), 4
        )
        div_2s = round(
            float(np.mean(qs[sw_frame : sw_frame + 50] != qu[sw_frame : sw_frame + 50])), 4
        )

    return ExtendedSwitchResult(
        pair_id=base.pair_id,
        switch_sec=base.switch_sec,
        pre_a_minus_b=base.pre_a_minus_b,
        post_b_minus_a=base.post_b_minus_a,
        switch_gain=base.switch_gain,
        reaction_sec=base.reaction_sec,
        post_onset_b=round(post_ons_b, 5),
        post_onset_a=round(post_ons_a, 5),
        post_onset_b_minus_a=round(post_ons_b - post_ons_a, 5),
        div_1s=div_1s,
        div_2s=div_2s,
        pre_token_match_rate=pre_match,
        reaction_ctrl_sec=base.reaction_ctrl_sec,
    )


def compute_switch_t80_sec(
    switched_wav_48k: np.ndarray,
    steady_start_wav_48k: np.ndarray,
    steady_target_wav_48k: np.ndarray,
    *,
    switch_sec: float = 20.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    win_sec: float = 2.0,
    hop_sec: float = 0.2,
    sustain_windows: int = 3,
    min_ref_sep_db: float = 1.0,
) -> dict[str, float | bool | str | None]:
    """Compute seconds after `switch_sec` to reach 80% of matched-seed steady RMS lift.

    Preserves legacy `t80_sec` (window-midpoint against global `[switch_sec, end)` threshold)
    while adding control-referenced `t80_ctrl_onset_sec` (stamped at window onset `hit_pos - s_sw`)
    computed on aligned window differences `(switched_db(t) - steady_start_db(t))` relative to
    `median_t(steady_target_db(t) - steady_start_db(t))` so natural guitar swells shared with the
    stay-at-A control never false-trigger a reaction.
    """

    def _rms_db(x: np.ndarray) -> float:
        x64 = x.astype(np.float64)
        return float(20.0 * np.log10(np.sqrt(np.mean(x64 * x64)) + 1e-12))

    s_sw = int(round(switch_sec * sample_rate))
    n_min = min(
        switched_wav_48k.shape[0], steady_start_wav_48k.shape[0], steady_target_wav_48k.shape[0]
    )
    win_n = int(round(win_sec * sample_rate))
    hop_n = max(1, int(round(hop_sec * sample_rate)))
    assert n_min > s_sw + win_n, "Audio too short after switch_sec."

    start_db = _rms_db(steady_start_wav_48k[s_sw:n_min])
    target_db = _rms_db(steady_target_wav_48k[s_sw:n_min])
    steady_delta = target_db - start_db

    # Last-10s comparison against static target (kill criterion check)
    tail_s0 = max(s_sw, n_min - int(round(10.0 * sample_rate)))
    realized_last10_db = _rms_db(switched_wav_48k[tail_s0:n_min])
    target_last10_db = _rms_db(steady_target_wav_48k[tail_s0:n_min])

    t80_sec: float | None = None
    if abs(steady_delta) >= 0.5:
        thresh = start_db + 0.80 * steady_delta
        run = 0
        pos = s_sw
        while pos + win_n <= n_min:
            cur_db = _rms_db(switched_wav_48k[pos : pos + win_n])
            reached = cur_db >= thresh if steady_delta > 0 else cur_db <= thresh
            if reached:
                run += 1
                if run >= sustain_windows:
                    hit_pos = pos - (sustain_windows - 1) * hop_n
                    t80_sec = round((hit_pos - s_sw + 0.5 * win_n) / float(sample_rate), 2)
                    break
            else:
                run = 0
            pos += hop_n

    # Control-referenced aligned-window differential timing (window-onset timestamp convention)
    win_starts: list[int] = []
    sw_diffs: list[float] = []
    ref_diffs: list[float] = []
    pos = s_sw
    while pos + win_n <= n_min:
        d_sw = _rms_db(switched_wav_48k[pos : pos + win_n])
        d_st = _rms_db(steady_start_wav_48k[pos : pos + win_n])
        d_tg = _rms_db(steady_target_wav_48k[pos : pos + win_n])
        win_starts.append(pos)
        sw_diffs.append(d_sw - d_st)
        ref_diffs.append(d_tg - d_st)
        pos += hop_n

    ref_sep_db = float(np.median(ref_diffs)) if ref_diffs else 0.0
    indeterminate = bool(abs(ref_sep_db) < float(min_ref_sep_db))
    t80_ctrl_onset_sec: float | None = None
    if not indeterminate:
        sign = 1.0 if ref_sep_db > 0.0 else -1.0
        req_mag = 0.80 * abs(ref_sep_db)
        run = 0
        for idx_w, d_val in enumerate(sw_diffs):
            if sign * d_val >= req_mag:
                run += 1
                if run >= sustain_windows:
                    first_idx = idx_w - sustain_windows + 1
                    hit_pos = win_starts[first_idx]
                    t80_ctrl_onset_sec = round((hit_pos - s_sw) / float(sample_rate), 2)
                    break
            else:
                run = 0

    return {
        "start_steady_db": round(start_db, 2),
        "target_steady_db": round(target_db, 2),
        "steady_delta_db": round(steady_delta, 2),
        "realized_last10s_db": round(realized_last10_db, 2),
        "target_last10s_db": round(target_last10_db, 2),
        "last10s_gap_to_target_db": round(realized_last10_db - target_last10_db, 2),
        "t80_sec": t80_sec,
        "ref_window_median_delta_db": round(ref_sep_db, 2),
        "indeterminate": indeterminate,
        "t80_ctrl_onset_sec": t80_ctrl_onset_sec,
        "window_sec": round(win_sec, 2),
        "timestamp_convention": "window_onset_for_t80_ctrl_onset_sec__window_center_for_t80_sec",
    }


def score_switch_response(
    pair_id: str,
    guitar_a_48k: np.ndarray,
    guitar_b_48k: np.ndarray,
    accomp_48k: np.ndarray,
    *,
    switch_sec: float = 10.0,
    accomp_delay_frames: int = 0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    window_frames: int = 50,
    sustain_frames: int = 25,
    accomp_unspliced_a_48k: np.ndarray | None = None,
    min_pre_a_pref: float = 0.02,
    min_switch_gain: float = 0.02,
) -> SwitchTestResult:
    """Measure how quickly and decisively accompaniment switches from guitar A to guitar B."""
    ga_chr, _, _, ga_act = _extract_25hz_features(guitar_a_48k, sample_rate=sample_rate)
    gb_chr, _, _, gb_act = _extract_25hz_features(guitar_b_48k, sample_rate=sample_rate)
    ac_chr, _, _, _ = _extract_25hz_features(accomp_48k, sample_rate=sample_rate)
    if accomp_delay_frames > 0:
        # Pad front of accomp timeline by delay so frame indices align with guitar switch_sec
        pad = np.zeros((int(accomp_delay_frames), 12), dtype=np.float64)
        ac_chr = np.concatenate([pad, ac_chr], axis=0)[: ac_chr.shape[0]]

    sw_frame = int(round(switch_sec * 25.0))
    a_slice = ga_chr[: max(1, min(sw_frame, ga_chr.shape[0]))]
    a_act = ga_act[: a_slice.shape[0]]
    b_lo = min(sw_frame, max(0, gb_chr.shape[0] - 25))
    b_slice = gb_chr[b_lo:]
    b_act = gb_act[b_lo:]

    prof_a = np.mean(a_slice[a_act], axis=0) if np.any(a_act) else np.mean(ga_chr, axis=0)
    prof_b = np.mean(b_slice[b_act], axis=0) if np.any(b_act) else np.mean(gb_chr, axis=0)
    prof_a = prof_a / max(float(np.linalg.norm(prof_a)), 1e-12)
    prof_b = prof_b / max(float(np.linalg.norm(prof_b)), 1e-12)

    def _smooth_causal(arr: np.ndarray, width: int) -> np.ndarray:
        w_eff = max(1, min(width, arr.size))
        csum = np.cumsum(np.insert(arr, 0, 0.0))
        out = np.empty_like(arr)
        for idx in range(arr.size):
            lo = max(0, idx - w_eff + 1)
            out[idx] = (csum[idx + 1] - csum[lo]) / float(idx - lo + 1)
        return out

    sim_a = ac_chr @ prof_a
    sim_b = ac_chr @ prof_b
    diff_b_minus_a = sim_b - sim_a
    smoothed = _smooth_causal(diff_b_minus_a, window_frames)

    pre_lo = min(50, max(0, sw_frame - 25))
    pre_hi = min(sw_frame, diff_b_minus_a.size)
    post_lo = min(sw_frame + 50, diff_b_minus_a.size)

    pre_a_minus_b = float(-np.mean(diff_b_minus_a[pre_lo:pre_hi])) if pre_hi > pre_lo else 0.0
    post_b_minus_a = (
        float(np.mean(diff_b_minus_a[post_lo:])) if post_lo < diff_b_minus_a.size else 0.0
    )
    sw_gain = pre_a_minus_b + post_b_minus_a

    reaction_sec: float | None = None
    run = 0
    for t_i in range(sw_frame, smoothed.size):
        if smoothed[t_i] > 0.0:
            run += 1
            if run >= sustain_frames:
                first_hit = t_i - sustain_frames + 1
                reaction_sec = round((first_hit - sw_frame) / 25.0, 2)
                break
        else:
            run = 0

    reaction_ctrl_sec: float | None = None
    if pre_a_minus_b >= float(min_pre_a_pref) and sw_gain >= float(min_switch_gain):
        if accomp_unspliced_a_48k is not None:
            ctrl_chr, _, _, _ = _extract_25hz_features(
                accomp_unspliced_a_48k, sample_rate=sample_rate
            )
            if accomp_delay_frames > 0:
                pad_c = np.zeros((int(accomp_delay_frames), 12), dtype=np.float64)
                ctrl_chr = np.concatenate([pad_c, ctrl_chr], axis=0)[: ctrl_chr.shape[0]]
            ctrl_diff = (ctrl_chr @ prof_b) - (ctrl_chr @ prof_a)
            n_c = min(diff_b_minus_a.size, ctrl_diff.size)
            rel_series = _smooth_causal(diff_b_minus_a[:n_c] - ctrl_diff[:n_c], window_frames)
            post_ctrl_gain = (
                float(np.mean(diff_b_minus_a[post_lo:n_c] - ctrl_diff[post_lo:n_c]))
                if post_lo < n_c
                else sw_gain
            )
            thresh_ctrl = max(float(min_switch_gain), 0.50 * post_ctrl_gain)
            need_positive_b = smoothed[:n_c] > 0.0
        else:
            rel_series = smoothed + pre_a_minus_b
            thresh_ctrl = max(float(min_switch_gain), 0.50 * sw_gain)
            need_positive_b = smoothed > 0.0

        if post_b_minus_a > 0.0 and thresh_ctrl > 0.0:
            run_c = 0
            for t_i in range(sw_frame, rel_series.size):
                if rel_series[t_i] >= thresh_ctrl and bool(need_positive_b[t_i]):
                    run_c += 1
                    if run_c >= sustain_frames:
                        first_hit = t_i - sustain_frames + 1
                        reaction_ctrl_sec = round((first_hit - sw_frame) / 25.0, 2)
                        break
                else:
                    run_c = 0

    return SwitchTestResult(
        pair_id=pair_id,
        switch_sec=round(switch_sec, 2),
        pre_a_minus_b=round(pre_a_minus_b, 4),
        post_b_minus_a=round(post_b_minus_a, 4),
        switch_gain=round(sw_gain, 4),
        reaction_sec=reaction_sec,
        reaction_ctrl_sec=reaction_ctrl_sec,
    )
