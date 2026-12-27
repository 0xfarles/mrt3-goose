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
    keys = sorted(accomp_by_clip.keys())
    assert keys, "accomp_by_clip cannot be empty."

    g_feats = {
        gk: _extract_25hz_features(gw, sample_rate=sample_rate)
        for gk, gw in guitar_by_clip.items()
    }
    a_feats = {
        ak: _extract_25hz_features(aw, sample_rate=sample_rate)
        for ak, aw in accomp_by_clip.items()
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

    mo_s, mo_o = float(np.mean(self_o)), float(np.mean(other_o))
    mc_s, mc_o = float(np.mean(self_c)), float(np.mean(other_c))
    md_s, md_o = float(np.mean(self_d)), float(np.mean(other_d))
    return FollowingLockSummary(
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
) -> SwitchTestResult:
    """Measure how quickly and decisively accompaniment switches from guitar A to guitar B."""
    ga_chr, _, _, ga_act = _extract_25hz_features(guitar_a_48k, sample_rate=sample_rate)
    gb_chr, _, _, gb_act = _extract_25hz_features(guitar_b_48k, sample_rate=sample_rate)
    ac_chr, _, _, _ = _extract_25hz_features(accomp_48k, sample_rate=sample_rate)
    if accomp_delay_frames > 0:
        # Pad front of accomp timeline by delay so frame indices align with guitar switch_sec
        pad = np.zeros((int(accomp_delay_frames), 12), dtype=np.float64)
        ac_chr = np.concatenate([pad, ac_chr], axis=0)[: ac_chr.shape[0]]

    prof_a = np.mean(ga_chr[ga_act], axis=0) if np.any(ga_act) else np.mean(ga_chr, axis=0)
    prof_b = np.mean(gb_chr[gb_act], axis=0) if np.any(gb_act) else np.mean(gb_chr, axis=0)
    prof_a = prof_a / max(float(np.linalg.norm(prof_a)), 1e-12)
    prof_b = prof_b / max(float(np.linalg.norm(prof_b)), 1e-12)

    sim_a = ac_chr @ prof_a
    sim_b = ac_chr @ prof_b
    diff_b_minus_a = sim_b - sim_a

    w = max(1, min(window_frames, diff_b_minus_a.size))
    csum = np.cumsum(np.insert(diff_b_minus_a, 0, 0.0))
    smoothed = np.empty_like(diff_b_minus_a)
    for t_i in range(diff_b_minus_a.size):
        lo = max(0, t_i - w + 1)
        smoothed[t_i] = (csum[t_i + 1] - csum[lo]) / float(t_i - lo + 1)

    sw_frame = int(round(switch_sec * 25.0))
    pre_lo = min(50, max(0, sw_frame - 25))
    pre_hi = min(sw_frame, diff_b_minus_a.size)
    post_lo = min(sw_frame + 50, diff_b_minus_a.size)

    pre_a_minus_b = float(-np.mean(diff_b_minus_a[pre_lo:pre_hi])) if pre_hi > pre_lo else 0.0
    post_b_minus_a = (
        float(np.mean(diff_b_minus_a[post_lo:])) if post_lo < diff_b_minus_a.size else 0.0
    )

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

    return SwitchTestResult(
        pair_id=pair_id,
        switch_sec=round(switch_sec, 2),
        pre_a_minus_b=round(pre_a_minus_b, 4),
        post_b_minus_a=round(post_b_minus_a, 4),
        switch_gain=round(pre_a_minus_b + post_b_minus_a, 4),
        reaction_sec=reaction_sec,
    )
