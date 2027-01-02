"""Multi-stem 48 kHz audio loading, K-weighted level, straight/triplet slot patterns, & attacks.

Enforces AGENTS.md §3 DSP invariants:
- Never calls `librosa.load()`; reads exclusively via `soundfile` and resamples non-48 kHz
  raw mixes exclusively via `soxr` (`VHQ`).
- Asserts exact 48 kHz stereo shape `(N, 2)` and exact sample-count parity across stems.
- Keeps `guitar` strictly separate from `accompaniment` (`drums + bass + other`).
- Labels `other` conservatively (`other_provisional_keys`) and flags unavailable measurements
  on mix-only (`M2`) passes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, find_peaks, lfilter, sosfiltfilt

from mrt3_goose.transitions.beat_grid import HOP_10MS_48K, BeatGridResult
from mrt3_goose.transitions.timebase import TARGET_SR_48K, TimePoint


def read_stereo_resampled_48k(
    path: Path,
    *,
    start_orig: int = 0,
    frames_orig: int | None = None,
) -> tuple[np.ndarray, int]:
    """Read stereo audio via `soundfile` and resample to 48 kHz stereo via `soxr` VHQ if needed."""
    p = Path(path)
    assert p.is_file(), f"Missing audio file: {p}"
    info = sf.info(str(p))
    orig_sr = int(info.samplerate)
    audio, sr = sf.read(
        str(p),
        start=max(0, int(start_orig)),
        frames=-1 if frames_orig is None else int(frames_orig),
        dtype="float32",
        always_2d=True,
    )
    assert sr == orig_sr
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    if orig_sr != TARGET_SR_48K:
        audio_48k = soxr.resample(audio, orig_sr, TARGET_SR_48K, quality="VHQ").astype(
            np.float32, copy=False
        )
    else:
        audio_48k = np.ascontiguousarray(audio, dtype=np.float32)

    assert audio_48k.ndim == 2 and audio_48k.shape[1] == 2, (
        f"Expected 48 kHz stereo (N, 2), got {audio_48k.shape}"
    )
    return audio_48k, orig_sr


def load_stem_bundle_48k(stem_dir: Path) -> dict[str, np.ndarray]:
    """Load `drums`, `bass`, `guitar`, `other` (+ optional `vocals`) and assert 48 kHz parity."""
    d = Path(stem_dir)
    assert d.is_dir(), f"Missing stem directory: {d}"
    stems: dict[str, np.ndarray] = {}
    for name in ("drums", "bass", "guitar", "other", "vocals"):
        for ext in (".flac", ".wav"):
            fp = d / f"{name}{ext}"
            if fp.is_file():
                arr, sr = sf.read(str(fp), dtype="float32", always_2d=True)
                assert sr == TARGET_SR_48K, f"Expected 48000 Hz stem {fp}, got {sr}"
                assert arr.ndim == 2 and arr.shape[1] == 2, (
                    f"Expected stereo (N, 2) for {fp}, got {arr.shape}"
                )
                stems[name] = arr
                break
    for req in ("drums", "bass", "guitar", "other"):
        assert req in stems, f"Missing required stem '{req}' in {d}"
    expected_len = len(stems["drums"])
    for k, arr in stems.items():
        assert len(arr) == expected_len, (
            f"Sample-count parity violation in {d}: drums={expected_len} vs {k}={len(arr)}"
        )
    return stems


def k_weight_48k(stereo_48k: np.ndarray) -> np.ndarray:
    """Apply ITU-R BS.1770-4 48 kHz K-weighting (stage 1 pre-filter shelf + stage 2 RLB HPF)."""
    # Official ITU-R BS.1770-4 48 kHz biquad coefficients
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
    stage1 = lfilter(b1, a1, stereo_48k.astype(np.float64), axis=0)
    stage2 = lfilter(b2, a2, stage1, axis=0)
    return stage2.astype(np.float32)


def _lkfs_db(k_weighted_seg: np.ndarray) -> float:
    """Compute BS.1770 K-weighted mean-square level in dB (`-0.691 + 10*log10(sum_ch_ms)`)."""
    if len(k_weighted_seg) == 0:
        return -100.0
    ms_per_ch = np.mean(k_weighted_seg.astype(np.float64) ** 2, axis=0)
    energy = float(np.sum(ms_per_ch))
    if energy <= 1e-12:
        return -100.0
    return float(-0.691 + 10.0 * np.log10(energy))


def _rms_db(seg: np.ndarray) -> float:
    if len(seg) == 0:
        return -100.0
    ms = float(np.mean(seg.astype(np.float64) ** 2))
    return float(10.0 * np.log10(max(ms, 1e-12)))


@dataclass
class BarFeatureSummary:
    """Multi-stem and accompaniment summary for one bar on straight(16) and triplet(12) grids."""

    bar_index: int
    is_mix_only_provisional: bool
    unavailable_fields: list[str]
    # Level summaries (accompaniment = drums + bass + other ONLY; None when mix-only)
    accomp_l_bar_db: float | None
    accomp_l_halfbar_db: list[float] | None
    accomp_l_beat_db: list[float] | None
    mix_provisional_l_bar_db: float
    # Accompaniment texture & loudness-cheat reference features
    articulated_energy_ratio: float | None
    sub_bass_share: float | None
    high_band_flatness: float | None
    # Per-stem levels, densities, and relative active flags
    drums_rms_db: float | None
    bass_rms_db: float | None
    other_provisional_rms_db: float | None
    guitar_rms_db: float | None
    drums_onset_per_beat: float | None
    bass_onset_per_beat: float | None
    other_onset_per_beat: float | None
    guitar_onset_per_beat: float | None
    other_centroid_hz: float | None
    guitar_centroid_hz: float | None
    drums_active: bool | None
    bass_active: bool | None
    other_active: bool | None
    guitar_active: bool | None
    accomp_participation_count: int | None
    # Drum sub-band fill & crash features
    tom_onsets_bar: float | None
    snare_onsets_h2: float | None
    hat_drop_h2_db: float | None
    crash_at_bar_start: bool
    crash_step_db: float
    # Bass pitch & root confidence
    bass_beat_pcs: list[int | None]
    bass_pitch_conf: float | None
    local_root_pc: int | None
    # Straight(16) and Triplet(12) slot patterns (L2-normalized for level invariance, plus raw)
    kick_16_raw: list[float]
    snare_16_raw: list[float]
    toms_16_raw: list[float]
    hats_16_raw: list[float]
    kick_16_norm: list[float]
    snare_16_norm: list[float]
    hats_16_norm: list[float]
    bass_16_norm: list[float]
    guitar_16_norm: list[float]
    drums_12_norm: list[float]
    bass_12_norm: list[float]
    q_err_straight_16: float
    q_err_triplet_12: float
    preferred_subdivision: str  # "straight_16" | "triplet_12"
    bass_offbeat_ratio: float
    harmonic_chroma_12: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slot_aggregate(
    env_100hz: np.ndarray, f0: int, f1: int, n_slots: int
) -> tuple[np.ndarray, float]:
    """Pool `env_100hz[f0:f1]` onto `n_slots` equal slots and measure intra-slot spread error."""
    span = max(1, f1 - f0)
    edges = np.linspace(f0, f1, n_slots + 1)
    vec = np.zeros(n_slots, dtype=np.float64)
    err_acc = 0.0
    tot_w = 0.0
    n_env = len(env_100hz)
    for s in range(n_slots):
        a = max(0, min(n_env, int(np.floor(edges[s]))))
        b = max(a + 1, min(n_env, int(np.ceil(edges[s + 1]))))
        seg = env_100hz[a:b]
        if len(seg) == 0:
            continue
        vec[s] = float(np.mean(seg))
        center = 0.5 * (edges[s] + edges[s + 1])
        coords = np.arange(a, b, dtype=np.float64) + 0.5
        slot_w = max(1e-6, (edges[s + 1] - edges[s]))
        w = np.maximum(0.0, seg.astype(np.float64))
        err_acc += float(np.sum(w * (np.abs(coords - center) / slot_w)))
        tot_w += float(np.sum(w))
    q_err = err_acc / (tot_w + 1e-9) if span >= n_slots else 0.5
    return vec, q_err


def _l2_norm_list(v: np.ndarray) -> list[float]:
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return [0.0] * len(v)
    return [round(float(x / n), 5) for x in v]


def _estimate_bass_pitch_pc(mono_seg_48k: np.ndarray) -> tuple[int | None, float]:
    """Estimate bass fundamental pitch class (`40-260 Hz`) and autocorrelation confidence."""
    if len(mono_seg_48k) < 2400:
        return None, 0.0
    # Decimate 48k -> 4k by boxcar averaging (anti-aliased below 260 Hz)
    dec = 12
    n = len(mono_seg_48k) // dec
    y = mono_seg_48k[: n * dec].reshape(n, dec).mean(axis=1).astype(np.float64)
    y = y - np.mean(y)
    energy = float(np.sum(y * y))
    if energy <= 1e-9:
        return None, 0.0
    sr_d = TARGET_SR_48K // dec  # 4000 Hz
    min_lag = int(sr_d / 260.0)  # ~15
    max_lag = min(n - 2, int(sr_d / 38.0))  # ~105
    if max_lag <= min_lag + 2:
        return None, 0.0
    ac = np.correlate(y, y, mode="full")[n - 1 :]
    region = ac[min_lag : max_lag + 1] / (energy + 1e-12)
    pk_rel = int(np.argmax(region))
    conf = float(np.clip(region[pk_rel], 0.0, 1.0))
    if conf < 0.35:
        return None, round(conf, 3)
    lag = float(min_lag + pk_rel)
    f0 = float(sr_d) / lag
    midi = 69.0 + 12.0 * np.log2(max(f0, 20.0) / 440.0)
    pc = int(round(midi)) % 12
    return pc, round(conf, 3)


def _spectral_centroid_hz(mono_seg_48k: np.ndarray) -> float:
    if len(mono_seg_48k) < 512:
        return 0.0
    win = np.hanning(min(len(mono_seg_48k), 4096))
    seg = mono_seg_48k[: len(win)] * win
    mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / TARGET_SR_48K)
    tot = float(np.sum(mag))
    return round(float(np.sum(freqs * mag) / (tot + 1e-12)), 1)


def _sub_share_and_hi_flatness(mono_seg_48k: np.ndarray) -> tuple[float, float]:
    """Return `(energy_<80Hz / total, spectral_flatness_>5kHz)` for loudness-cheat checks."""
    if len(mono_seg_48k) < 1024:
        return 0.0, 0.0
    n_fft = 4096
    hop = 2048
    if len(mono_seg_48k) < n_fft:
        padded = np.pad(mono_seg_48k, (0, n_fft - len(mono_seg_48k)))
        frames = padded[None, :]
    else:
        n_fr = 1 + (len(mono_seg_48k) - n_fft) // hop
        frames = np.lib.stride_tricks.as_strided(
            mono_seg_48k,
            shape=(n_fr, n_fft),
            strides=(mono_seg_48k.strides[0] * hop, mono_seg_48k.strides[0]),
        )
    win = np.hanning(n_fft)[None, :]
    pwr = np.mean((np.abs(np.fft.rfft(frames * win, axis=1)) ** 2), axis=0) + 1e-15
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / TARGET_SR_48K)
    sub_share = float(np.sum(pwr[freqs < 80.0]) / np.sum(pwr))
    hi = pwr[(freqs >= 5000.0) & (freqs <= 16000.0)]
    geom = float(np.exp(np.mean(np.log(hi))))
    arith = float(np.mean(hi))
    flatness = geom / (arith + 1e-15)
    return round(sub_share, 4), round(flatness, 4)


def extract_bar_features(
    *,
    grid: BeatGridResult,
    offset_48k_in_recording: int,
    stems_48k: dict[str, np.ndarray] | None,
    mix_48k: np.ndarray | None,
) -> tuple[list[BarFeatureSummary], dict[str, np.ndarray]]:
    """Extract per-bar, half-bar, beat, and straight/triplet slot features across `grid.bars`."""
    is_mix_only = stems_48k is None
    if not is_mix_only:
        assert stems_48k is not None
        drums = stems_48k["drums"]
        bass = stems_48k["bass"]
        other = stems_48k["other"]
        guitar = stems_48k["guitar"]
        accomp = drums + bass + other
        full_mix = accomp + guitar
        accomp_kw = k_weight_48k(accomp)
        mix_kw = k_weight_48k(full_mix)

        drums_m = drums.mean(axis=1)
        bass_m = bass.mean(axis=1)
        other_m = other.mean(axis=1)
        guitar_m = guitar.mean(axis=1)
        accomp_m = accomp.mean(axis=1)
        harm_m = (bass + other + guitar).mean(axis=1)
    else:
        assert mix_48k is not None
        full_mix = mix_48k
        mix_kw = k_weight_48k(full_mix)
        accomp_kw = None
        drums_m = full_mix.mean(axis=1)
        bass_m = drums_m
        other_m = drums_m
        guitar_m = drums_m
        accomp_m = drums_m
        harm_m = drums_m

    nyq = TARGET_SR_48K / 2.0

    def _env100(
        sig: np.ndarray, lo: float | None, hi: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        x64 = sig.astype(np.float64, copy=False)
        if lo is None and hi is not None:
            sos = butter(4, hi / nyq, btype="low", output="sos")
            y = sosfiltfilt(sos, x64)
        elif lo is not None and hi is None:
            sos = butter(4, lo / nyq, btype="high", output="sos")
            y = sosfiltfilt(sos, x64)
        elif lo is not None and hi is not None:
            sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
            y = sosfiltfilt(sos, x64)
        else:
            y = x64
        nf = max(1, len(y) // HOP_10MS_48K)
        tr = y[: nf * HOP_10MS_48K].reshape(nf, HOP_10MS_48K)
        rms = np.sqrt(np.mean(tr.astype(np.float64) ** 2, axis=1) + 1e-12)
        oenv = np.maximum(0.0, np.diff(np.log1p(25.0 * rms), prepend=0.0))
        oenv = oenv / (float(np.mean(oenv)) + 1e-9)
        return rms.astype(np.float32), oenv.astype(np.float32)

    _, kick_env = _env100(drums_m, None, 110.0)
    _, snare_env = _env100(drums_m, 200.0, 1800.0)
    _, tom_raw_env = _env100(drums_m, 110.0, 400.0)
    hat_rms, hat_env = _env100(drums_m, 6000.0, None)
    crash_rms, crash_env = _env100(drums_m, 4000.0, 12000.0)
    _, bass_env = _env100(bass_m, 35.0, 240.0)
    _, other_env = _env100(other_m, 180.0, 5000.0)
    _, guitar_env = _env100(guitar_m, 180.0, 5000.0)
    accomp_rms100, accomp_env = _env100(accomp_m, None, None)

    # Fable §7.3 tom rule: 110-400 Hz onset energy NOT within ±20 ms (±2 frames) of a kick peak
    kick_peaks = kick_env > (float(np.percentile(kick_env, 82)) + 0.35)
    kick_mask = (
        np.convolve(kick_peaks.astype(np.int32), np.ones(5, dtype=np.int32), mode="same") > 0
    )
    tom_env = np.where(kick_mask, 0.0, tom_raw_env).astype(np.float32)

    # 50 Hz chroma for harmonic context
    chroma_50 = librosa.feature.chroma_stft(
        y=harm_m.astype(np.float32),
        sr=TARGET_SR_48K,
        n_fft=4096,
        hop_length=HOP_10MS_48K * 2,
    )

    total_len = len(full_mix)
    raw_stem_levels: list[dict[str, float]] = []
    prelim: list[dict[str, Any]] = []

    for bar in grid.bars:
        s0 = max(0, min(total_len, bar.start_tp.sample_48k - offset_48k_in_recording))
        s1 = max(s0 + 1, min(total_len, bar.end_tp.sample_48k - offset_48k_in_recording))
        smid = (s0 + s1) // 2
        f0 = s0 // HOP_10MS_48K
        f1 = max(f0 + 1, s1 // HOP_10MS_48K)
        fmid = (f0 + f1) // 2

        mix_l_bar = _lkfs_db(mix_kw[s0:s1])
        if not is_mix_only and accomp_kw is not None and stems_48k is not None:
            acc_l_bar = round(_lkfs_db(accomp_kw[s0:s1]), 3)
            acc_l_h = [
                round(_lkfs_db(accomp_kw[s0:smid]), 3),
                round(_lkfs_db(accomp_kw[smid:s1]), 3),
            ]
            beats_loc = [
                max(0, min(total_len, b_s - offset_48k_in_recording))
                for b_s in bar.refined_beats_48k
            ] + [s1]
            acc_l_b = [
                round(
                    _lkfs_db(accomp_kw[beats_loc[k] : max(beats_loc[k] + 1, beats_loc[k + 1])]), 3
                )
                for k in range(4)
            ]
            d_rms = round(_rms_db(stems_48k["drums"][s0:s1]), 3)
            b_rms = round(_rms_db(stems_48k["bass"][s0:s1]), 3)
            o_rms = round(_rms_db(stems_48k["other"][s0:s1]), 3)
            g_rms = round(_rms_db(stems_48k["guitar"][s0:s1]), 3)

            # Articulated energy ratio: ±40 ms (±4 frames @ 100 Hz) around accompaniment onsets
            acc_seg_env = accomp_env[f0:f1]
            acc_seg_e = (accomp_rms100[f0:f1].astype(np.float64)) ** 2
            peaks = acc_seg_env > 1.25
            art_mask = (
                np.convolve(peaks.astype(np.int32), np.ones(9, dtype=np.int32), mode="same") > 0
                if len(peaks) > 0
                else np.zeros(0, dtype=bool)
            )
            art_ratio = (
                round(float(np.sum(acc_seg_e[art_mask]) / (np.sum(acc_seg_e) + 1e-15)), 4)
                if len(acc_seg_e) > 0
                else 0.0
            )
            sub_sh, hi_fl = _sub_share_and_hi_flatness(accomp_m[s0:s1])
            o_cent = _spectral_centroid_hz(other_m[s0:s1])
            g_cent = _spectral_centroid_hz(guitar_m[s0:s1])

            # Bass pitch class per beat
            b_pcs: list[int | None] = []
            b_confs: list[float] = []
            for k in range(4):
                pc, cf = _estimate_bass_pitch_pc(
                    bass_m[beats_loc[k] : max(beats_loc[k] + 1, beats_loc[k + 1])]
                )
                b_pcs.append(pc)
                b_confs.append(cf)
            b_conf_mean = round(float(np.mean(b_confs)), 3)
        else:
            acc_l_bar = None
            acc_l_h = None
            acc_l_b = None
            d_rms = b_rms = o_rms = g_rms = None
            art_ratio = sub_sh = hi_fl = None
            o_cent = g_cent = None
            b_pcs = [None, None, None, None]
            b_conf_mean = None

        raw_stem_levels.append(
            {
                "drums": d_rms if d_rms is not None else -100.0,
                "bass": b_rms if b_rms is not None else -100.0,
                "other": o_rms if o_rms is not None else -100.0,
                "guitar": g_rms if g_rms is not None else -100.0,
            }
        )

        # Crash test at bar start: >= 8 dB peak step AND >= 5 dB sustained mean lift over Beat 1
        beat_frames_100 = max(6, (f1 - f0) // 4)
        pre_c = crash_rms[max(0, f0 - beat_frames_100) : max(1, f0 - 1)]
        b1_c = crash_rms[f0 : min(len(crash_rms), f0 + beat_frames_100)]
        pre_db = 20.0 * np.log10(float(np.median(pre_c)) + 1e-6) if len(pre_c) > 0 else -90.0
        b1_pk_db = 20.0 * np.log10(float(np.max(b1_c)) + 1e-6) if len(b1_c) > 0 else -90.0
        b1_mean_db = 20.0 * np.log10(float(np.mean(b1_c)) + 1e-6) if len(b1_c) > 0 else -90.0
        crash_step = round(float(b1_pk_db - pre_db), 2)
        crash_ok = bool(crash_step >= 8.0 and (b1_mean_db - pre_db) >= 5.0)

        # Hat drop in 2nd half of bar (dB)
        h1_hat = float(np.mean(hat_rms[f0:fmid])) if fmid > f0 else 1e-9
        h2_hat = float(np.mean(hat_rms[fmid:f1])) if f1 > fmid else 1e-9
        hat_drop_db = round(float(20.0 * np.log10((h1_hat + 1e-9) / (h2_hat + 1e-9))), 2)

        # Peak-based onset counts (minimum 40 ms spacing = 4 frames at 100 Hz)
        tom_pks, _ = find_peaks(tom_env[f0:f1], height=1.4, distance=4)
        sn_h2_pks, _ = find_peaks(snare_env[fmid:f1], height=1.4, distance=4)
        tom_cnt = float(len(tom_pks))
        sn_h2_cnt = float(len(sn_h2_pks))
        d_dens = round(float(np.sum((kick_env[f0:f1] + snare_env[f0:f1]) > 2.2)) / 4.0, 3)
        b_dens = round(float(np.sum(bass_env[f0:f1] > 1.5)) / 4.0, 3)
        o_dens = round(float(np.sum(other_env[f0:f1] > 1.5)) / 4.0, 3)
        g_dens = round(float(np.sum(guitar_env[f0:f1] > 1.5)) / 4.0, 3)

        # Straight 16 & Triplet 12 slot patterns
        k16, qe_k16 = _slot_aggregate(kick_env, f0, f1, 16)
        s16, qe_s16 = _slot_aggregate(snare_env, f0, f1, 16)
        t16, _ = _slot_aggregate(tom_env, f0, f1, 16)
        h16, qe_h16 = _slot_aggregate(hat_env, f0, f1, 16)
        b16, _ = _slot_aggregate(bass_env, f0, f1, 16)
        g16, _ = _slot_aggregate(guitar_env, f0, f1, 16)

        d_comb_env = 0.45 * kick_env + 0.40 * snare_env + 0.15 * hat_env
        _, qe_16 = _slot_aggregate(d_comb_env, f0, f1, 16)
        d12, qe_12 = _slot_aggregate(d_comb_env, f0, f1, 12)
        b12, _ = _slot_aggregate(bass_env, f0, f1, 12)
        pref_sub = "triplet_12" if qe_12 < qe_16 * 0.93 else "straight_16"

        downbeat_slots = float(b16[0] + b16[4] + b16[8] + b16[12])
        tot_b16 = float(np.sum(b16)) + 1e-9
        bass_offbeat = round(float(1.0 - downbeat_slots / tot_b16), 4)

        c0 = max(0, f0 // 2)
        c1 = max(c0 + 1, min(chroma_50.shape[1], f1 // 2))
        ch_vec = np.mean(chroma_50[:, c0:c1], axis=1) if c1 > c0 else np.zeros(12)

        prelim.append(
            {
                "bar_index": bar.bar_index,
                "acc_l_bar": acc_l_bar,
                "acc_l_h": acc_l_h,
                "acc_l_b": acc_l_b,
                "mix_l_bar": round(mix_l_bar, 3),
                "art_ratio": art_ratio,
                "sub_sh": sub_sh,
                "hi_fl": hi_fl,
                "d_rms": d_rms,
                "b_rms": b_rms,
                "o_rms": o_rms,
                "g_rms": g_rms,
                "d_dens": None if is_mix_only else d_dens,
                "b_dens": None if is_mix_only else b_dens,
                "o_dens": None if is_mix_only else o_dens,
                "g_dens": None if is_mix_only else g_dens,
                "o_cent": o_cent,
                "g_cent": g_cent,
                "tom_cnt": None if is_mix_only else tom_cnt,
                "sn_h2_cnt": None if is_mix_only else sn_h2_cnt,
                "hat_drop_db": None if is_mix_only else hat_drop_db,
                "crash_ok": crash_ok,
                "crash_step": crash_step,
                "b_pcs": b_pcs,
                "b_conf_mean": b_conf_mean,
                "k16": k16,
                "s16": s16,
                "t16": t16,
                "h16": h16,
                "b16": b16,
                "g16": g16,
                "d12": d12,
                "b12": b12,
                "qe_16": round(qe_16, 4),
                "qe_12": round(qe_12, 4),
                "pref_sub": pref_sub,
                "bass_offbeat": bass_offbeat,
                "ch_vec": _l2_norm_list(ch_vec),
            }
        )

    # Trailing 30-second (~15 bars) relative stem-active flags + 4-bar local bass root PC
    summaries: list[BarFeatureSummary] = []
    n_bars = len(prelim)
    unavail = (
        [
            "accomp_l_bar_db",
            "stem_rms_db",
            "stem_active_flags",
            "accomp_participation_count",
            "bass_pitch_class",
            "separate_guitar_descriptors",
        ]
        if is_mix_only
        else []
    )
    for idx, pr in enumerate(prelim):
        if not is_mix_only:
            lo_w = max(0, idx - 15)
            hi_w = max(idx + 1, min(n_bars, lo_w + 15))
            acts: dict[str, bool] = {}
            for sk in ("drums", "bass", "other", "guitar"):
                med = float(np.median([raw_stem_levels[j][sk] for j in range(lo_w, hi_w)]))
                cur = raw_stem_levels[idx][sk]
                acts[sk] = bool(cur > -65.0 and cur >= (med - 20.0))
            part_cnt = int(acts["drums"]) + int(acts["bass"]) + int(acts["other"])

            # Local bass root = most common beat-1 pitch class over next 4 bars
            b1_pcs = [
                prelim[j]["b_pcs"][0]
                for j in range(idx, min(n_bars, idx + 4))
                if prelim[j]["b_pcs"][0] is not None
            ]
            if not b1_pcs:
                b1_pcs = [p for p in pr["b_pcs"] if p is not None]
            root_pc = Counter(b1_pcs).most_common(1)[0][0] if b1_pcs else None
        else:
            acts = {"drums": None, "bass": None, "other": None, "guitar": None}  # type: ignore[dict-item]
            part_cnt = None
            root_pc = None

        summaries.append(
            BarFeatureSummary(
                bar_index=pr["bar_index"],
                is_mix_only_provisional=is_mix_only,
                unavailable_fields=list(unavail),
                accomp_l_bar_db=pr["acc_l_bar"],
                accomp_l_halfbar_db=pr["acc_l_h"],
                accomp_l_beat_db=pr["acc_l_b"],
                mix_provisional_l_bar_db=pr["mix_l_bar"],
                articulated_energy_ratio=pr["art_ratio"],
                sub_bass_share=pr["sub_sh"],
                high_band_flatness=pr["hi_fl"],
                drums_rms_db=pr["d_rms"],
                bass_rms_db=pr["b_rms"],
                other_provisional_rms_db=pr["o_rms"],
                guitar_rms_db=pr["g_rms"],
                drums_onset_per_beat=pr["d_dens"],
                bass_onset_per_beat=pr["b_dens"],
                other_onset_per_beat=pr["o_dens"],
                guitar_onset_per_beat=pr["g_dens"],
                other_centroid_hz=pr["o_cent"],
                guitar_centroid_hz=pr["g_cent"],
                drums_active=acts["drums"],
                bass_active=acts["bass"],
                other_active=acts["other"],
                guitar_active=acts["guitar"],
                accomp_participation_count=part_cnt,
                tom_onsets_bar=pr["tom_cnt"],
                snare_onsets_h2=pr["sn_h2_cnt"],
                hat_drop_h2_db=pr["hat_drop_db"],
                crash_at_bar_start=pr["crash_ok"],
                crash_step_db=pr["crash_step"],
                bass_beat_pcs=pr["b_pcs"],
                bass_pitch_conf=pr["b_conf_mean"],
                local_root_pc=root_pc,
                kick_16_raw=[round(float(x), 4) for x in pr["k16"]],
                snare_16_raw=[round(float(x), 4) for x in pr["s16"]],
                toms_16_raw=[round(float(x), 4) for x in pr["t16"]],
                hats_16_raw=[round(float(x), 4) for x in pr["h16"]],
                kick_16_norm=_l2_norm_list(pr["k16"]),
                snare_16_norm=_l2_norm_list(pr["s16"]),
                hats_16_norm=_l2_norm_list(pr["h16"]),
                bass_16_norm=_l2_norm_list(pr["b16"]),
                guitar_16_norm=_l2_norm_list(pr["g16"]),
                drums_12_norm=_l2_norm_list(pr["d12"]),
                bass_12_norm=_l2_norm_list(pr["b12"]),
                q_err_straight_16=pr["qe_16"],
                q_err_triplet_12=pr["qe_12"],
                preferred_subdivision=pr["pref_sub"],
                bass_offbeat_ratio=pr["bass_offbeat"],
                harmonic_chroma_12=pr["ch_vec"],
            )
        )

    fine_envs = {
        "kick": kick_env,
        "snare": snare_env,
        "toms": tom_env,
        "hats": hat_env,
        "crash": crash_env,
        "bass": bass_env,
        "other": other_env,
        "guitar": guitar_env,
    }
    return summaries, fine_envs


def measure_stem_attacks_near_boundary(
    *,
    regression_grid_48k: int,
    offset_48k_in_recording: int,
    orig_sr: int,
    stems_48k: dict[str, np.ndarray] | None,
    mix_48k: np.ndarray | None,
    search_ms: float = 110.0,
) -> dict[str, dict[str, Any]]:
    """Measure observed attacks per stem relative to the non-circular `regression_grid_48k`."""
    rad = int(round((search_ms / 1000.0) * TARGET_SR_48K))
    center_loc = regression_grid_48k - offset_48k_in_recording
    nyq = TARGET_SR_48K / 2.0

    def _find_attack(mono: np.ndarray, lo_hz: float | None, hi_hz: float | None) -> dict[str, Any]:
        lo = max(0, center_loc - rad)
        hi = min(len(mono), center_loc + rad)
        if hi - lo < 480:
            return {"detected": False, "offset_ms_vs_regression_grid": None, "timepoint": None}
        pad_lo = max(0, lo - 960)
        pad_hi = min(len(mono), hi + 960)
        seg = mono[pad_lo:pad_hi].astype(np.float64)
        if lo_hz is None and hi_hz is not None:
            sos = butter(3, hi_hz / nyq, btype="low", output="sos")
            seg = sosfiltfilt(sos, seg)
        elif lo_hz is not None and hi_hz is None:
            sos = butter(3, lo_hz / nyq, btype="high", output="sos")
            seg = sosfiltfilt(sos, seg)
        elif lo_hz is not None and hi_hz is not None:
            sos = butter(3, [lo_hz / nyq, hi_hz / nyq], btype="band", output="sos")
            seg = sosfiltfilt(sos, seg)
        # 2 ms (96-sample) smoothed energy derivative at full 48 kHz sample resolution
        ker = np.ones(96, dtype=np.float64) / 96.0
        env = np.sqrt(np.convolve(seg * seg, ker, mode="same") + 1e-12)
        deriv = np.maximum(0.0, env[48:] - env[:-48])
        rel_lo = lo - pad_lo
        rel_hi = min(len(deriv), hi - pad_lo)
        if rel_hi <= rel_lo:
            return {"detected": False, "offset_ms_vs_regression_grid": None, "timepoint": None}
        win_d = deriv[rel_lo:rel_hi]
        pk_i = int(np.argmax(win_d))
        pk_val = float(win_d[pk_i])
        med_val = float(np.median(deriv)) + 1e-9
        snr = pk_val / med_val
        if snr < 2.4 or pk_val < 1e-4:
            return {
                "detected": False,
                "snr_ratio": round(snr, 2),
                "offset_ms_vs_regression_grid": None,
                "timepoint": None,
            }
        obs_loc_48k = lo + pk_i + 24
        obs_abs_48k = offset_48k_in_recording + obs_loc_48k
        offset_ms = (obs_abs_48k - regression_grid_48k) * 1000.0 / float(TARGET_SR_48K)
        tp = TimePoint.from_48k(obs_abs_48k, orig_sr)
        return {
            "detected": True,
            "snr_ratio": round(snr, 2),
            "offset_ms_vs_regression_grid": round(offset_ms, 2),
            "timepoint": tp.to_dict(),
        }

    if stems_48k is not None:
        dm = stems_48k["drums"].mean(axis=1)
        bm = stems_48k["bass"].mean(axis=1)
        om = stems_48k["other"].mean(axis=1)
        gm = stems_48k["guitar"].mean(axis=1)
        return {
            "drums_kick": _find_attack(dm, None, 110.0),
            "drums_snare": _find_attack(dm, 200.0, 1800.0),
            "drums_crash": _find_attack(dm, 4000.0, 12000.0),
            "bass": _find_attack(bm, 35.0, 240.0),
            "other_provisional": _find_attack(om, 180.0, 5000.0),
            "guitar": _find_attack(gm, 180.0, 5000.0),
        }
    assert mix_48k is not None
    mm = mix_48k.mean(axis=1)
    return {
        "mix_low_provisional": _find_attack(mm, None, 130.0),
        "mix_mid_provisional": _find_attack(mm, 200.0, 2500.0),
        "mix_high_provisional": _find_attack(mm, 4000.0, 12000.0),
    }
