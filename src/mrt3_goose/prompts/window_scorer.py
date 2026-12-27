"""Fast DSP 10-second window scorer, vibe classifier, onset snapper, and 48 kHz WAV slicer.

Enforces AGENTS.md audio invariants:
- Never calls librosa.load(); all reading/writing uses soundfile + soxr VHQ resampling.
- Demixed accompaniment mode asserts exact 48 kHz stereo & sample-count parity across stems.
- Every rendered/exported snippet is strictly 48,000 Hz, 2-channel stereo PCM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy import signal

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    build_track_id,
    read_strict_48k_stereo,
)

DEFAULT_WINDOW_SEC = 10.0
DEFAULT_HOP_SEC = 2.5
DEFAULT_FADE_MS = 10.0
SOURCE_DEMIXED_ACCOMP = "demixed_accomp"
SOURCE_RAW_FLAC = "raw_flac"
VALID_VIBES = ("quiet", "groove", "build", "peak")


@dataclass(frozen=True)
class TrackInfo:
    """Normalized metadata extracted from a Goose FLAC path or demixed QA slice directory."""

    track_id: str
    source_mode: str
    source_path: str
    duration_sec: float
    sample_rate: int
    year: int | None
    show_date: str
    venue: str
    song: str


@dataclass(frozen=True)
class ScoredWindow:
    """A single candidate 10-second musical window inside a track."""

    start_sec: float
    duration_sec: float
    vibe: str
    quality_score: float
    pulse_score: float
    bpm: float
    rms_dbfs: float
    rms_std_db: float
    rms_slope_db: float
    bass_pct: float
    mid_pct: float
    high_pct: float
    spectral_flatness: float
    keys_active: bool
    keys_rel_db: float | None


_DATE_RE = re.compile(r"(20[12]\d)[-_](\d{2})[-_](\d{2})")
_YEAR_RE = re.compile(r"\b(20[12]\d)\b")
_GOO_SHORT_RE = re.compile(r"goo(\d{2})(\d{2})(\d{2})d\d+[_-](\d+)[_-](.+)", re.IGNORECASE)


def _clean_song_title(raw: str) -> str:
    s = raw.strip()
    # Strip trailing slice suffixes like __s001
    s = re.sub(r"__s\d+$", "", s, flags=re.IGNORECASE)
    # Strip leading track numbers like "04 ", "04 - ", "04_", "d1t04 - "
    s = re.sub(r"^(?:d\d+t)?\d{1,3}\s*[-_.]+\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\d{1,2}\s+", "", s)
    # Strip bracketed format tags
    s = re.sub(r"[\[(]\s*(?:flac|16-48|24-48|16-44|sbd|aud)[^\])]*[\])]", "", s, flags=re.I)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" -_")
    if not s:
        return "Unknown Track"
    # Title-case if all lowercase
    if s == s.lower():
        s = " ".join(w.capitalize() for w in s.split())
    return s


def _clean_venue(raw: str) -> str:
    v = raw.strip()
    v = re.sub(r"^Goose\s*[-–]\s*", "", v, flags=re.IGNORECASE)
    v = re.sub(r"20[12]\d[-_]\d{2}[-_]\d{2}\s*", "", v)
    v = re.sub(r"[\[(]\s*(?:flac\d*|16-48|24-48|16-44|sbd|aud)[^\])]*[\])]", "", v, flags=re.I)
    v = re.sub(r"\bflac\d*\b", "", v, flags=re.IGNORECASE)
    v = v.replace("_", " ")
    v = re.sub(r"\s+", " ", v).strip(" -_,")
    if v and v == v.lower():
        v = " ".join(w.capitalize() if len(w) > 2 else w.upper() for w in v.split())
    return v or "Unknown Venue"


def parse_goose_track_meta(
    path: Path,
    *,
    source_mode: str,
    duration_sec: float,
    sample_rate: int,
    root_dir: Path | None = None,
) -> TrackInfo:
    """Parse year, show date, venue, and clean song title from Goose filenames/folders."""
    p = Path(path)
    full_str = str(p)
    stem = p.name if p.is_dir() else p.stem
    parent_name = p.parent.name if p.parent else ""

    # 1. Extract date & year
    show_date = ""
    year: int | None = None
    m_date = _DATE_RE.search(stem) or _DATE_RE.search(parent_name) or _DATE_RE.search(full_str)
    if m_date:
        yr, mo, dy = m_date.group(1), m_date.group(2), m_date.group(3)
        year = int(yr)
        show_date = f"{yr}-{mo}-{dy}"
    else:
        m_goo = _GOO_SHORT_RE.search(stem)
        if m_goo:
            yr = f"20{m_goo.group(1)}"
            year = int(yr)
            show_date = f"{yr}-{m_goo.group(2)}-{m_goo.group(3)}"
        else:
            m_yr = _YEAR_RE.search(full_str)
            if m_yr:
                year = int(m_yr.group(1))
                show_date = str(year)

    # 2. Extract venue & song
    venue = ""
    song = ""
    if source_mode == SOURCE_DEMIXED_ACCOMP:
        # e.g. goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__..._02_rockdale__s001
        parts = stem.split("__")
        if len(parts) >= 2:
            venue = _clean_venue(parts[0])
            song_part = parts[-2] if re.fullmatch(r"s\d+", parts[-1], flags=re.I) else parts[-1]
            # Strip repeated venue/date prefix inside song_part
            m_goo = _GOO_SHORT_RE.search(song_part)
            if m_goo:
                song = _clean_song_title(m_goo.group(5))
            else:
                # Take the LAST _NN_ track-number boundary (skips YYYY_MM_DD digits)
                matches = list(re.finditer(r"[_-](\d{2})[_-]", song_part))
                if matches:
                    song = _clean_song_title(song_part[matches[-1].end() :])
                else:
                    song = _clean_song_title(song_part)
        else:
            song = _clean_song_title(stem)
            venue = _clean_venue(parent_name)
    else:
        # Raw FLAC patterns:
        # A) "Goose - 2022-02-07 The Elm, Bozeman, MT - 09 Crosseyed and Painless"
        # B) Parent "Goose - 2023-09-24 Cascade Equinox Festival..." / file "04 Into The Myst"
        # C) "2022-01-30__goo220130d1_04_Wysteria_Lane"
        m_goo = _GOO_SHORT_RE.search(stem)
        if m_goo:
            song = _clean_song_title(m_goo.group(5))
            venue = _clean_venue(parent_name)
        elif " - " in stem:
            dash_parts = [seg.strip() for seg in stem.split(" - ") if seg.strip()]
            song = _clean_song_title(dash_parts[-1])
            venue_candidate = " - ".join(dash_parts[:-1])
            venue = _clean_venue(venue_candidate)
            if venue == "Unknown Venue":
                venue = _clean_venue(parent_name)
        else:
            song_part = stem.split("__")[-1]
            song = _clean_song_title(song_part)
            venue = _clean_venue(parent_name)

    if source_mode == SOURCE_DEMIXED_ACCOMP:
        track_id = f"demix__{build_track_id(p, data_root=root_dir)}"
    else:
        track_id = f"raw__{build_track_id(p, data_root=root_dir)}"

    return TrackInfo(
        track_id=track_id,
        source_mode=source_mode,
        source_path=str(p.resolve()),
        duration_sec=float(duration_sec),
        sample_rate=int(sample_rate),
        year=year,
        show_date=show_date or "Unknown",
        venue=venue or "Unknown Venue",
        song=song or "Unknown Track",
    )


def _compute_dsp_features(
    mono: np.ndarray,
    sr: int,
    *,
    other_mono: np.ndarray | None,
    window_sec: float,
    hop_sec: float,
    edge_guard_sec: float,
    is_demixed: bool,
    max_windows: int,
    min_spacing_sec: float,
) -> list[ScoredWindow]:
    """Core vectorized STFT + onset-autocorrelation window scorer."""
    n_samples = int(mono.shape[0])
    total_sec = n_samples / float(sr)
    if total_sec < window_sec:
        return []

    # Fast single-pass STFT at 2x decimated mono (~22-24 kHz, Nyquist 11-12 kHz;
    # covers all bass/mid/high/applause bands while cutting scan time ~2.5x).
    # Snippet rendering always reads full-rate native stereo audio via soundfile.
    mono_an = mono[::2].astype(np.float32, copy=False)
    sr_an = sr / 2.0
    n_fft = 1024
    hop = 512
    freqs, _times, zxx = signal.stft(
        mono_an,
        fs=sr_an,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary=None,
        padded=False,
    )
    if zxx.shape[1] < 16:
        return []

    mag = np.abs(zxx).astype(np.float32)
    power = mag * mag
    fps = sr_an / float(hop)

    # Per-frame broadband RMS (dBFS) directly from waveform
    frame_samples = hop
    n_frames = mag.shape[1]
    sq = np.square(mono_an[: n_frames * frame_samples].astype(np.float64))
    sq_frames = sq.reshape(n_frames, frame_samples).mean(axis=1)
    frame_db = (10.0 * np.log10(np.maximum(sq_frames, 1e-12))).astype(np.float32)

    other_sq_frames: np.ndarray | None = None
    if other_mono is not None:
        other_an = other_mono[::2]
        if other_an.shape[0] >= n_frames * frame_samples:
            o_sq = np.square(other_an[: n_frames * frame_samples].astype(np.float64))
            other_sq_frames = o_sq.reshape(n_frames, frame_samples).mean(axis=1)

    # Track-relative active median RMS so mastered loud soundboards classify groove vs peak cleanly
    active_frame_db = frame_db[frame_db > -40.0]
    track_median_db = float(np.median(active_frame_db)) if active_frame_db.size > 0 else -18.0

    # Frequency band masks
    bass_mask = (freqs >= 20.0) & (freqs < 250.0)
    mid_mask = (freqs >= 250.0) & (freqs < 2500.0)
    high_mask = (freqs >= 2500.0) & (freqs <= min(11000.0, sr_an * 0.48))
    flat_mask = (freqs >= 1000.0) & (freqs <= min(8000.0, sr_an * 0.45))

    bass_p = power[bass_mask].sum(axis=0)
    mid_p = power[mid_mask].sum(axis=0)
    high_p = power[high_mask].sum(axis=0)
    flat_p = power[flat_mask].sum(axis=0)

    # Spectral flatness (geometric mean / arithmetic mean) in 1–8 kHz catches crowd applause
    flat_band = np.maximum(power[flat_mask], 1e-18)
    geo_mean = np.exp(np.mean(np.log(flat_band), axis=0))
    arith_mean = np.mean(flat_band, axis=0)
    frame_flatness = (geo_mean / np.maximum(arith_mean, 1e-18)).astype(np.float32)

    # Log-compressed spectral flux onset envelope for pocket/pulse & downbeat snapping
    log_mag = np.log1p(10.0 * mag)
    flux = np.zeros(n_frames, dtype=np.float32)
    flux[1:] = np.maximum(log_mag[:, 1:] - log_mag[:, :-1], 0.0).mean(axis=0)

    win_frames = int(round(window_sec * fps))
    hop_frames = max(1, int(round(hop_sec * fps)))
    if n_frames < win_frames:
        return []

    # Apply boundary guard only when track has ample room beyond 1 window
    eff_guard = edge_guard_sec if total_sec >= (window_sec + 2.0 * edge_guard_sec + 5.0) else 0.0
    min_start_f = int(round(eff_guard * fps))
    max_start_f = n_frames - win_frames - int(round(eff_guard * fps))
    if max_start_f < min_start_f:
        min_start_f = 0
        max_start_f = n_frames - win_frames

    # Lag range for 70–170 BPM rhythmic pulse autocorrelation
    min_lag = max(2, int(round(fps * 60.0 / 170.0)))
    max_lag = min(win_frames // 2, int(round(fps * 60.0 / 70.0)))

    candidates: list[ScoredWindow] = []
    for f0 in range(min_start_f, max_start_f + 1, hop_frames):
        f1 = f0 + win_frames
        w_sq = sq_frames[f0:f1]
        w_db = frame_db[f0:f1]

        rms_db = float(10.0 * np.log10(max(float(w_sq.mean()), 1e-12)))
        silent_frac = float(np.mean(w_db < -45.0))
        if rms_db < -34.0 or silent_frac > 0.20:
            continue

        # Band percentages
        b_sum = float(bass_p[f0:f1].sum())
        m_sum = float(mid_p[f0:f1].sum())
        h_sum = float(high_p[f0:f1].sum())
        f_sum = float(flat_p[f0:f1].sum())
        tot_p = b_sum + m_sum + h_sum + 1e-18
        bass_pct = 100.0 * b_sum / tot_p
        mid_pct = 100.0 * m_sum / tot_p
        high_pct = 100.0 * h_sum / tot_p
        flat_energy_pct = 100.0 * f_sum / tot_p
        # Only measure 1-8 kHz flatness as noise/applause when that band carries real energy
        flatness = float(np.median(frame_flatness[f0:f1])) if flat_energy_pct >= 15.0 else 0.05

        # Pulse strength & BPM from locally-detrended onset-flux autocorrelation
        # (local mean removal prevents silence->noise step edges from faking periodic pulse)
        w_flux = flux[f0:f1]
        k_smooth = max(5, int(round(fps * 0.75)))
        kernel = np.ones(k_smooth, dtype=np.float32) / float(k_smooth)
        local_bg = np.convolve(w_flux, kernel, mode="same")
        flux_hp = w_flux - local_bg
        flux_centered = flux_hp - float(flux_hp.mean())
        denom = float(np.dot(flux_centered, flux_centered))
        pulse_score = 0.0
        bpm = 110.0
        if denom > 1e-9 and max_lag > min_lag:
            ac = np.correlate(flux_centered, flux_centered, mode="full")[win_frames - 1 :]
            ac_norm = ac / denom
            seg = ac_norm[min_lag : max_lag + 1]
            best_rel = int(np.argmax(seg))
            pulse_score = float(np.clip(seg[best_rel], 0.0, 1.0))
            best_lag = min_lag + best_rel
            bpm = float(60.0 * fps / best_lag)

        # Hard reject crowd applause / banter / dead tuning on raw tracks
        if not is_demixed:
            if flatness > 0.45 or bass_pct < 8.0 or high_pct > 55.0:
                continue
            if flatness > 0.36 and pulse_score < 0.25:
                continue
            if bass_pct < 14.0 and pulse_score < 0.20:
                continue
            if high_pct > 40.0 and pulse_score < 0.18:
                continue

        # Energy stability & 10s slope (1-second bins to suppress snare micro-spikes)
        sec_bins = np.array_split(w_db, 10)
        sec_means = np.array([float(b.mean()) for b in sec_bins], dtype=np.float64)
        rms_std_db = float(np.std(sec_means))
        x_idx = np.arange(len(sec_means), dtype=np.float64)
        slope_per_sec = float(np.polyfit(x_idx, sec_means, 1)[0])
        rms_slope_db = slope_per_sec * 10.0

        # Keys presence (exact in demixed mode; mid-band tonal proxy in raw mode)
        keys_rel_db: float | None = None
        if other_sq_frames is not None:
            o_mean = float(other_sq_frames[f0:f1].mean())
            o_db = float(10.0 * np.log10(max(o_mean, 1e-12)))
            keys_rel_db = o_db - rms_db
            keys_active = (o_db > -33.0) and (keys_rel_db > -16.0)
        else:
            keys_active = (mid_pct >= 22.0) and (flatness < 0.28)

        # Track-relative vibe classification (handles varied soundboard mastering loudness cleanly)
        rel_db = rms_db - track_median_db
        if rms_db < -22.5 or rel_db <= -3.2:
            vibe = "quiet"
        elif rms_slope_db >= 2.2 and rms_db >= -25.0:
            vibe = "build"
        elif (rel_db >= 1.8 and rms_db >= -16.5) or (rms_db >= -11.5 and high_pct >= 6.0):
            vibe = "peak"
        else:
            vibe = "groove"

        # Composite quality score in [0, 1]
        pulse_comp = float(np.clip(pulse_score / 0.55, 0.0, 1.0))
        stability_comp = float(np.clip(1.0 - max(rms_std_db - 1.0, 0.0) / 6.0, 0.0, 1.0))
        # Prefer balanced bass+mid body (avoid sub-only mud or thin high hiss)
        bal_comp = float(
            np.clip(min(bass_pct / 25.0, 1.0) * min(mid_pct / 18.0, 1.0), 0.0, 1.0)
        )
        tonal_comp = float(np.clip(1.0 - max(flatness - 0.12, 0.0) / 0.35, 0.0, 1.0))
        loud_comp = float(np.clip((rms_db + 30.0) / 18.0, 0.0, 1.0))
        keys_bonus = 0.08 if keys_active else 0.0

        if vibe == "quiet":
            # Quiet passages don't need heavy drum pulse to be great atmospheric prompts
            quality = (
                0.35 * tonal_comp
                + 0.30 * bal_comp
                + 0.25 * stability_comp
                + 0.10 * pulse_comp
            )
        elif vibe == "build":
            slope_comp = float(np.clip(rms_slope_db / 5.0, 0.0, 1.0))
            quality = 0.35 * pulse_comp + 0.30 * slope_comp + 0.20 * bal_comp + 0.15 * tonal_comp
        else:
            quality = (
                0.40 * pulse_comp
                + 0.22 * bal_comp
                + 0.18 * tonal_comp
                + 0.12 * stability_comp
                + 0.08 * loud_comp
            )
        quality = float(np.clip(quality + keys_bonus, 0.0, 1.0))

        # Snap start within ±0.5s to strongest local onset transient ("snap to the 1")
        snap_rad = max(1, int(round(0.5 * fps)))
        lo_f = max(0, f0 - snap_rad)
        hi_f = min(n_frames - win_frames, f0 + snap_rad)
        snapped_f = f0
        if hi_f > lo_f:
            local_flux = flux[lo_f : hi_f + 1]
            snapped_f = lo_f + int(np.argmax(local_flux))
        start_sec = float(snapped_f) / fps
        if start_sec + window_sec > total_sec:
            start_sec = max(0.0, total_sec - window_sec)

        candidates.append(
            ScoredWindow(
                start_sec=round(start_sec, 3),
                duration_sec=float(window_sec),
                vibe=vibe,
                quality_score=round(quality, 4),
                pulse_score=round(pulse_score, 4),
                bpm=round(bpm, 1),
                rms_dbfs=round(rms_db, 2),
                rms_std_db=round(rms_std_db, 2),
                rms_slope_db=round(rms_slope_db, 2),
                bass_pct=round(bass_pct, 1),
                mid_pct=round(mid_pct, 1),
                high_pct=round(high_pct, 1),
                spectral_flatness=round(flatness, 4),
                keys_active=bool(keys_active),
                keys_rel_db=round(keys_rel_db, 2) if keys_rel_db is not None else None,
            )
        )

    if not candidates:
        return []

    # Greedy non-overlapping top-K with vibe diversity pass first (pick best of each vibe if strong)
    selected: list[ScoredWindow] = []
    by_score = sorted(candidates, key=lambda w: w.quality_score, reverse=True)

    def _far_enough(cand: ScoredWindow) -> bool:
        return all(abs(cand.start_sec - s.start_sec) >= min_spacing_sec for s in selected)

    # First reserve top window per vibe (when score >= 0.42) so long jams expose varied pockets
    for target_vibe in VALID_VIBES:
        if len(selected) >= max_windows:
            break
        for cand in by_score:
            if cand.vibe == target_vibe and cand.quality_score >= 0.42 and _far_enough(cand):
                selected.append(cand)
                break

    # Fill remaining slots by highest composite score
    for cand in by_score:
        if len(selected) >= max_windows:
            break
        if _far_enough(cand):
            selected.append(cand)

    selected.sort(key=lambda w: w.start_sec)
    return selected


def score_raw_audio_windows(
    audio_path: Path,
    *,
    root_dir: Path | None = None,
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
    edge_guard_sec: float = 12.0,
    max_windows: int = 10,
    min_spacing_sec: float = 12.5,
) -> tuple[TrackInfo, list[ScoredWindow]]:
    """Score candidate 10-second windows directly from a raw FLAC/WAV file via soundfile."""
    path = Path(audio_path)
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert data.ndim == 2 and data.shape[0] > 0, f"Invalid audio array from {path}: {data.shape}"
    duration_sec = float(data.shape[0]) / float(sr)
    mono = data.mean(axis=1)
    info = parse_goose_track_meta(
        path,
        source_mode=SOURCE_RAW_FLAC,
        duration_sec=duration_sec,
        sample_rate=int(sr),
        root_dir=root_dir,
    )
    windows = _compute_dsp_features(
        mono,
        int(sr),
        other_mono=None,
        window_sec=window_sec,
        hop_sec=hop_sec,
        edge_guard_sec=edge_guard_sec,
        is_demixed=False,
        max_windows=max_windows,
        min_spacing_sec=min_spacing_sec,
    )
    return info, windows


def resolve_demixed_stem_paths(slice_dir: Path) -> dict[str, Path] | None:
    """Resolve `(bass, drums, other)` stem files supporting both `.wav` and `.flac`."""
    sdir = Path(slice_dir)
    resolved: dict[str, Path] = {}
    for stem in ("bass", "drums", "other"):
        for ext in (".wav", ".flac"):
            cand = sdir / f"{stem}{ext}"
            if cand.is_file():
                resolved[stem] = cand
                break
        if stem not in resolved:
            return None
    return resolved


def score_demixed_slice_windows(
    slice_dir: Path,
    *,
    root_dir: Path | None = None,
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
    edge_guard_sec: float = 1.0,
    max_windows: int = 8,
    min_spacing_sec: float = 11.0,
) -> tuple[TrackInfo, list[ScoredWindow]]:
    """Score candidate 10-second guitar-free accompaniment windows from a demixed QA slice dir."""
    sdir = Path(slice_dir)
    stems = resolve_demixed_stem_paths(sdir)
    if stems is None:
        raise FileNotFoundError(
            f"Expected bass/drums/other (.wav or .flac) stems inside {sdir}"
        )
    bass = read_strict_48k_stereo(stems["bass"])
    drums = read_strict_48k_stereo(stems["drums"])
    other = read_strict_48k_stereo(stems["other"])
    assert len(bass) == len(drums) == len(other), (
        f"Stem sample-count parity violation in {sdir}: "
        f"bass={len(bass)}, drums={len(drums)}, other={len(other)}"
    )
    accomp = bass + drums + other
    duration_sec = float(len(accomp)) / float(TARGET_SAMPLE_RATE)
    info = parse_goose_track_meta(
        sdir,
        source_mode=SOURCE_DEMIXED_ACCOMP,
        duration_sec=duration_sec,
        sample_rate=TARGET_SAMPLE_RATE,
        root_dir=root_dir,
    )
    windows = _compute_dsp_features(
        accomp.mean(axis=1),
        TARGET_SAMPLE_RATE,
        other_mono=other.mean(axis=1),
        window_sec=window_sec,
        hop_sec=hop_sec,
        edge_guard_sec=edge_guard_sec,
        is_demixed=True,
        max_windows=max_windows,
        min_spacing_sec=min_spacing_sec,
    )
    return info, windows


def _read_slice_stereo_native(
    path: Path, start_sec: float, duration_sec: float
) -> tuple[np.ndarray, int]:
    """Read only the requested [start_sec, start_sec + duration_sec] slice using soundfile seek."""
    with sf.SoundFile(str(path), mode="r") as fh:
        sr = int(fh.samplerate)
        total_frames = int(fh.frames)
        want_frames = max(1, int(round(duration_sec * sr)))
        start_frame = int(round(max(0.0, start_sec) * sr))
        if start_frame + want_frames > total_frames:
            start_frame = max(0, total_frames - want_frames)
        fh.seek(start_frame)
        audio = fh.read(want_frames, dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError(f"Empty audio read from {path} at start_sec={start_sec}")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] != TARGET_CHANNELS:
        raise ValueError(f"Expected 2-channel stereo in {path}, got {audio.shape[1]} channels")
    return np.ascontiguousarray(audio, dtype=np.float32), sr


def render_snippet_48k(
    source_path: Path,
    *,
    source_mode: str,
    start_sec: float,
    duration_sec: float = DEFAULT_WINDOW_SEC,
    other_gain_db: float = 0.0,
    fade_ms: float = DEFAULT_FADE_MS,
) -> np.ndarray:
    """Slice exact [start_sec, start_sec + duration_sec] and return canonical 48 kHz stereo PCM.

    Applies VHQ soxr resampling when source SR != 48 kHz and smooth cosine fade-in/out.
    """
    p = Path(source_path)
    if source_mode == SOURCE_DEMIXED_ACCOMP:
        stems = resolve_demixed_stem_paths(p)
        if stems is None:
            raise FileNotFoundError(f"Missing bass/drums/other (.wav or .flac) stems in {p}")
        bass, sr_b = _read_slice_stereo_native(stems["bass"], start_sec, duration_sec)
        drums, sr_d = _read_slice_stereo_native(stems["drums"], start_sec, duration_sec)
        other, sr_o = _read_slice_stereo_native(stems["other"], start_sec, duration_sec)
        assert sr_b == sr_d == sr_o == TARGET_SAMPLE_RATE, (
            f"Demixed stems must be 48 kHz; got {(sr_b, sr_d, sr_o)} in {p}"
        )
        assert bass.shape == drums.shape == other.shape, (
            f"Stem slice shape mismatch in {p}: {bass.shape}, {drums.shape}, {other.shape}"
        )
        other_scale = float(10.0 ** (other_gain_db / 20.0))
        audio = bass + drums + other * other_scale
        sr = TARGET_SAMPLE_RATE
    elif source_mode == SOURCE_RAW_FLAC:
        audio, sr = _read_slice_stereo_native(p, start_sec, duration_sec)
    else:
        raise ValueError(f"Unknown source_mode '{source_mode}'")

    if sr != TARGET_SAMPLE_RATE:
        audio = soxr.resample(audio, sr, TARGET_SAMPLE_RATE, quality="VHQ").astype(
            np.float32, copy=False
        )

    # Enforce exact frame count for requested duration when source had enough audio
    target_frames = int(round(duration_sec * TARGET_SAMPLE_RATE))
    if audio.shape[0] > target_frames:
        audio = audio[:target_frames]
    elif 0 < target_frames - audio.shape[0] <= 256:
        # Tiny soxr rounding tail -> pad with silence to exact sample count
        pad = target_frames - audio.shape[0]
        audio = np.pad(audio, ((0, pad), (0, 0)), mode="constant")

    # Prevent clipping while preserving natural dynamics
    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        audio = audio * (0.98 / peak)

    # Smooth cosine fade-in / fade-out (default 10 ms) to prevent clicks in Hello A2A
    fade_samples = min(int(round(fade_ms * 1e-3 * TARGET_SAMPLE_RATE)), audio.shape[0] // 4)
    if fade_samples > 1:
        t_ramp = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
        ramp = (0.5 - 0.5 * np.cos(t_ramp))[:, None]
        audio = audio.copy()
        audio[:fade_samples] *= ramp
        audio[-fade_samples:] *= ramp[::-1]

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    assert audio.ndim == 2 and audio.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo (N, 2), got {audio.shape}"
    )
    assert np.isfinite(audio).all(), f"Non-finite audio produced for {source_path}"
    return audio
