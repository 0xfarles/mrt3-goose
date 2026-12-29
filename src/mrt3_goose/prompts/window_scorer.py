"""Fast DSP 10-second window scorer, vibe classifier, onset snapper, and 48 kHz WAV slicer.

Enforces AGENTS.md audio invariants:
- Never calls librosa.load(); all reading/writing uses soundfile + soxr VHQ resampling.
- Demixed accompaniment mode asserts exact 48 kHz stereo & sample-count parity across stems.
- Every rendered/exported snippet is strictly 48,000 Hz, 2-channel stereo PCM.
- Un-normalized, un-faded float mixes (`render_snippet_raw_48k`) feed MusicCoCa; peak ceiling
  and cosine fades (`render_snippet_48k`) are applied only for audition playback and saved WAVs.
"""

from __future__ import annotations

import hashlib
import logging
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

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SEC = 10.0
DEFAULT_HOP_SEC = 2.5
DEFAULT_FADE_MS = 10.0
ANALYSIS_SAMPLE_RATE = 24_000  # Fixed analysis SR across 44.1 / 48 / 96 kHz sources
SOURCE_DEMIXED_ACCOMP = "demixed_accomp"
SOURCE_RAW_FLAC = "raw_flac"
VALID_VIBES = ("quiet", "groove", "build", "peak")

_DATASET_FOLDER_RE = re.compile(
    r"^(?:audio|data|qa|slices|flac_slices(?:_yellow)?|raw_flac(?:_[a-z0-9]+)?|"
    r"batch(?:_[a-z0-9]+)?|stagea(?:_plus)?(?:_prep)?|cotter\d*(?:_prep)?|20[12]\d)$",
    re.IGNORECASE,
)
_ACRONYM_MAP: dict[str, str] = {
    "sos": "SOS",
    "emg": "EMG",
    "good2b": "Good2B",
    "ii": "II",
    "iii": "III",
    "pt": "Pt.",
    "st": "St.",
    "ny": "NY",
    "ca": "CA",
    "co": "CO",
    "mt": "MT",
    "oh": "OH",
    "or": "OR",
    "tn": "TN",
    "nc": "NC",
    "fl": "FL",
    "va": "VA",
    "ne": "NE",
    "ma": "MA",
    "pa": "PA",
    "tx": "TX",
    "il": "IL",
    "wa": "WA",
    "nj": "NJ",
    "ct": "CT",
    "ga": "GA",
    "sc": "SC",
    "md": "MD",
    "dc": "DC",
    "az": "AZ",
    "nv": "NV",
    "ut": "UT",
    "mi": "MI",
    "mn": "MN",
    "wi": "WI",
    "mo": "MO",
    "in": "IN",
    "ky": "KY",
    "vt": "VT",
    "me": "ME",
    "nh": "NH",
    "ri": "RI",
    "la": "LA",
}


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


def _smart_title_case(text: str, *, is_venue: bool = False) -> str:
    all_lower = text == text.lower()
    words = text.split()
    out: list[str] = []
    for idx, w in enumerate(words):
        lw = w.lower()
        if lw in _ACRONYM_MAP:
            # Avoid turning the preposition "in" into Indiana unless it's the final word of a venue
            if lw == "in" and not (is_venue and idx == len(words) - 1):
                out.append("In" if (all_lower and idx == 0) else w)
            elif all_lower or lw in ("sos", "emg", "good2b"):
                out.append(_ACRONYM_MAP[lw])
            else:
                out.append(w)
        elif all_lower:
            out.append(w.capitalize())
        else:
            out.append(w)
    return " ".join(out)


def _is_dataset_tag(raw: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return not cleaned or bool(_DATASET_FOLDER_RE.fullmatch(cleaned))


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
    return _smart_title_case(s, is_venue=False)


def _clean_venue(raw: str) -> str:
    v = raw.strip()
    if _is_dataset_tag(v):
        return "Live Soundboard"
    v = re.sub(r"^20[12]\d[-_]\d{2}[-_]\d{2}(?:__|\s*[-–]\s*|\s+)", "", v)
    v = re.sub(r"^Goose\s*[-–_]?\s*", "", v, flags=re.IGNORECASE)
    v = re.sub(r"20[12]\d[-_]\d{2}[-_]\d{2}\s*", "", v)
    v = re.sub(r"[\[(]\s*(?:flac\d*|16-48|24-48|16-44|sbd|aud)[^\])]*[\])]", "", v, flags=re.I)
    v = re.sub(r"\bflac\d*\b", "", v, flags=re.IGNORECASE)
    v = v.replace("_", " ")
    v = re.sub(r"\s+", " ", v).strip(" -_,")
    if not v or v.isdigit() or _is_dataset_tag(v):
        return "Live Soundboard"
    return _smart_title_case(v, is_venue=True)


def _split_date_venue_track_song(slug: str) -> tuple[str, str]:
    """Extract `(venue, song)` from slugs like `2026_04_18_st_augustine_08_good2b`."""
    s = re.sub(r"^goose[_-]+", "", slug.strip(), flags=re.IGNORECASE)
    m_date = _DATE_RE.search(s)
    rest = s[m_date.end() :].lstrip("_- ") if m_date else s
    m_goo = _GOO_SHORT_RE.search(rest)
    if m_goo:
        return "", _clean_song_title(m_goo.group(5))
    # Match last _NN_ track-number separator
    matches = list(re.finditer(r"(?:^|[_-])(\d{2})[_-]", rest))
    if matches:
        m_last = matches[-1]
        venue_raw = rest[: m_last.start()].strip("_- ")
        song_raw = rest[m_last.end() :].strip("_- ")
        venue = _clean_venue(venue_raw) if venue_raw else ""
        if venue == "Live Soundboard":
            venue = ""
        return venue, _clean_song_title(song_raw)
    return "", _clean_song_title(rest)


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
        parts = [seg for seg in stem.split("__") if seg]
        if parts and re.fullmatch(r"s\d+", parts[-1], flags=re.I):
            parts = parts[:-1]
        if parts and _is_dataset_tag(parts[0]):
            parts = parts[1:]

        if len(parts) >= 2:
            venue = _clean_venue(parts[0])
            inner_venue, song = _split_date_venue_track_song(parts[-1])
            if venue == "Live Soundboard" and inner_venue:
                venue = inner_venue
        elif len(parts) == 1:
            inner_venue, song = _split_date_venue_track_song(parts[0])
            venue = inner_venue or _clean_venue(parent_name)
        else:
            song = _clean_song_title(stem)
            venue = _clean_venue(parent_name)
    else:
        # Raw FLAC patterns:
        # A) "2026-04-10__Asheville__09_Big_Modern" (DATE__Venue__NN_Song)
        # B) "2024-06-10__Goose - 2024-06-10 Steelhouse, Omaha, NE - 13 Arcadia"
        # C) "Goose - 2022-02-07 The Elm, Bozeman, MT - 09 Crosseyed and Painless"
        # D) Parent "Goose - 2023-09-24 Cascade Equinox..." / file "04 Into The Myst"
        # E) "2023-04-22__13 - Feel It Now" / "2022-06-15__06 Madhuvan"
        # F) "2022-01-30__goo220130d1_04_Wysteria_Lane"
        parts = stem.split("__")
        m_goo = _GOO_SHORT_RE.search(stem)
        if m_goo:
            song = _clean_song_title(m_goo.group(5))
            venue = _clean_venue(parent_name)
        elif len(parts) >= 3 and _DATE_RE.fullmatch(parts[0].strip()):
            venue = _clean_venue(parts[1])
            song = _clean_song_title("__".join(parts[2:]))
        elif len(parts) == 2 and _DATE_RE.fullmatch(parts[0].strip()):
            rhs = parts[1].strip()
            if " - " in rhs and re.match(r"^(?:Goose\s*-\s*)?20[12]\d", rhs, flags=re.I):
                dash_parts = [seg.strip() for seg in rhs.split(" - ") if seg.strip()]
                song = _clean_song_title(dash_parts[-1])
                venue = _clean_venue(" - ".join(dash_parts[:-1]))
            else:
                song = _clean_song_title(rhs)
                venue = _clean_venue(parent_name)
        elif " - " in stem:
            dash_parts = [seg.strip() for seg in stem.split(" - ") if seg.strip()]
            song = _clean_song_title(dash_parts[-1])
            venue_candidate = " - ".join(dash_parts[:-1])
            venue = _clean_venue(venue_candidate)
            if venue == "Live Soundboard":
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
        venue=venue or "Live Soundboard",
        song=song or "Unknown Track",
    )


def _tie_break_jitter(start_sec: float) -> float:
    """Deterministic tiny tie-breaker in [0, 1e-4) so equal scores never default to earliest."""
    digest = hashlib.sha1(f"{start_sec:.3f}".encode()).digest()
    return (int.from_bytes(digest[:4], "big") / float(2**32)) * 1e-4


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
    """Core vectorized STFT + onset-autocorrelation window scorer at a fixed 24 kHz analysis SR."""
    n_samples = int(mono.shape[0])
    total_sec = n_samples / float(sr)
    if total_sec < window_sec:
        return []

    # Fixed 24 kHz anti-aliased analysis SR via soxr HQ (identical bin width & FPS across
    # 44.1 / 48 / 96 kHz inputs; snippet rendering always reads full-rate native stereo audio).
    if sr != ANALYSIS_SAMPLE_RATE:
        mono_an = soxr.resample(
            mono.astype(np.float32, copy=False), sr, ANALYSIS_SAMPLE_RATE, quality="HQ"
        ).astype(np.float32, copy=False)
    else:
        mono_an = mono.astype(np.float32, copy=False)
    sr_an = float(ANALYSIS_SAMPLE_RATE)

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
    del zxx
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
        if sr != ANALYSIS_SAMPLE_RATE:
            other_an = soxr.resample(
                other_mono.astype(np.float32, copy=False), sr, ANALYSIS_SAMPLE_RATE, quality="HQ"
            ).astype(np.float32, copy=False)
        else:
            other_an = other_mono.astype(np.float32, copy=False)
        if other_an.shape[0] >= n_frames * frame_samples:
            o_sq = np.square(other_an[: n_frames * frame_samples].astype(np.float64))
            other_sq_frames = o_sq.reshape(n_frames, frame_samples).mean(axis=1)

    # Track-relative active median RMS so mastered loud soundboards classify groove vs peak cleanly
    active_frame_db = frame_db[frame_db > -42.0]
    track_median_db = float(np.median(active_frame_db)) if active_frame_db.size > 0 else -18.0

    # Frequency band masks (consistent across all source rates at 24 kHz analysis SR)
    bass_mask = (freqs >= 20.0) & (freqs < 250.0)
    mid_mask = (freqs >= 250.0) & (freqs < 2500.0)
    high_mask = (freqs >= 2500.0) & (freqs <= 11000.0)
    flat_mask = (freqs >= 1000.0) & (freqs <= 8000.0)

    bass_p = power[bass_mask].sum(axis=0)
    mid_p = power[mid_mask].sum(axis=0)
    high_p = power[high_mask].sum(axis=0)

    # True spectral flatness (geometric / arithmetic mean) in 1-8 kHz
    flat_band = np.maximum(power[flat_mask], 1e-18)
    geo_mean = np.exp(np.mean(np.log(flat_band), axis=0))
    arith_mean = np.mean(flat_band, axis=0)
    frame_flatness = (geo_mean / np.maximum(arith_mean, 1e-18)).astype(np.float32)

    # Log-compressed spectral flux (gamma=1000 lifts typical 0.001-0.01 mid/high magnitudes)
    log_mag = np.log1p(1000.0 * mag)
    del mag
    flux = np.zeros(n_frames, dtype=np.float32)
    flux[1:] = np.maximum(log_mag[:, 1:] - log_mag[:, :-1], 0.0).mean(axis=0)
    del log_mag

    win_frames = int(round(window_sec * fps))
    hop_frames = max(1, int(round(hop_sec * fps)))
    if n_frames < win_frames:
        return []

    eff_guard = edge_guard_sec if total_sec >= (window_sec + 2.0 * edge_guard_sec + 5.0) else 0.0
    min_start_f = int(round(eff_guard * fps))
    max_start_f = n_frames - win_frames - int(round(eff_guard * fps))
    if max_start_f < min_start_f:
        min_start_f = 0
        max_start_f = n_frames - win_frames

    # Lag range for 70-170 BPM rhythmic pulse autocorrelation
    min_lag = max(2, int(round(fps * 60.0 / 170.0)))
    max_lag = min(win_frames // 2, int(round(fps * 60.0 / 70.0)))

    # Accompaniment sums sit ~4.5 dB below mastered full mixes (D8)
    db_shift = -4.5 if is_demixed else 0.0
    min_rms_gate = -36.0 if is_demixed else -34.0

    candidates: list[ScoredWindow] = []
    for f0 in range(min_start_f, max_start_f + 1, hop_frames):
        f1 = f0 + win_frames
        w_sq = sq_frames[f0:f1]
        w_db = frame_db[f0:f1]

        rms_db = float(10.0 * np.log10(max(float(w_sq.mean()), 1e-12)))
        silent_frac = float(np.mean(w_db < (-48.0 if is_demixed else -45.0)))
        if rms_db < min_rms_gate or silent_frac > 0.20:
            continue

        # Band percentages
        b_sum = float(bass_p[f0:f1].sum())
        m_sum = float(mid_p[f0:f1].sum())
        h_sum = float(high_p[f0:f1].sum())
        tot_p = b_sum + m_sum + h_sum + 1e-18
        bass_pct = 100.0 * b_sum / tot_p
        mid_pct = 100.0 * m_sum / tot_p
        high_pct = 100.0 * h_sum / tot_p
        flatness = float(np.median(frame_flatness[f0:f1]))

        # Pulse strength & BPM from locally-detrended onset-flux autocorrelation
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
            if flatness > 0.34 and pulse_score < 0.25:
                continue
            if bass_pct < 14.0 and pulse_score < 0.20:
                continue
            if high_pct > 38.0 and pulse_score < 0.18:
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
            keys_active = (mid_pct >= 26.0) and (flatness < 0.22)

        # Source-calibrated vibe classification (D8: demixed sits ~4.5 dB lower than mastered mix)
        rel_db = rms_db - track_median_db
        quiet_abs = -22.5 + db_shift
        peak_abs_rel = -16.5 + db_shift
        peak_abs_hi = -11.5 + db_shift
        build_abs = -25.0 + db_shift

        if rms_db < quiet_abs or rel_db <= -3.0:
            vibe = "quiet"
        elif (rel_db >= 1.6 and rms_db >= peak_abs_rel) or (
            rms_db >= peak_abs_hi and high_pct >= 3.5
        ):
            vibe = "peak"
        elif rms_slope_db >= 2.0 and rms_db >= build_abs:
            vibe = "build"
        else:
            vibe = "groove"

        # Non-saturating continuous quality score in [0, 1) (B3: avoids 1.00 saturation plateau)
        pulse_comp = float(np.clip(pulse_score, 0.0, 1.0))
        stability_comp = float(np.exp(-max(rms_std_db - 0.8, 0.0) / 4.5))
        # Smooth spectral body score peaking when bass & mid both carry real musical weight
        bal_comp = float(
            np.tanh(bass_pct / 35.0) * np.tanh(mid_pct / 25.0)
        )
        tonal_comp = float(np.clip(1.0 - max(flatness - 0.06, 0.0) / 0.40, 0.0, 1.0))
        loud_comp = float(np.clip((rms_db - (-32.0 + db_shift)) / 24.0, 0.0, 1.0))

        if vibe == "quiet":
            quality = (
                0.35 * tonal_comp
                + 0.30 * bal_comp
                + 0.25 * stability_comp
                + 0.10 * pulse_comp
            )
        elif vibe == "build":
            slope_comp = float(np.tanh(max(rms_slope_db, 0.0) / 4.5))
            quality = 0.38 * pulse_comp + 0.32 * slope_comp + 0.18 * bal_comp + 0.12 * tonal_comp
        else:
            quality = (
                0.44 * pulse_comp
                + 0.20 * bal_comp
                + 0.16 * tonal_comp
                + 0.12 * stability_comp
                + 0.08 * loud_comp
            )
        quality = float(np.clip(quality, 0.0, 0.9999))

        # Snap start within +/-0.5s to strongest local onset transient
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

    # Time-stratified non-overlapping selection (B3): covers full track arc instead of intros
    selected: list[ScoredWindow] = []

    def _far_enough(cand: ScoredWindow) -> bool:
        return all(abs(cand.start_sec - s.start_sec) >= min_spacing_sec for s in selected)

    def _rank_key(w: ScoredWindow) -> float:
        return w.quality_score + _tie_break_jitter(w.start_sec)

    min_t = min(c.start_sec for c in candidates)
    max_t = max(c.start_sec for c in candidates)
    span_t = max_t - min_t
    n_strata = max(1, min(max_windows, int(span_t // max(min_spacing_sec, 1.0)) + 1))

    if n_strata >= 2 and span_t > 0.0:
        edges = np.linspace(min_t, max_t + 1e-6, n_strata + 1)
        # Pick the best candidate inside each time stratum
        stratum_best: list[ScoredWindow] = []
        for s_idx in range(n_strata):
            lo_t, hi_t = float(edges[s_idx]), float(edges[s_idx + 1])
            bucket = [c for c in candidates if lo_t <= c.start_sec < hi_t]
            if bucket:
                stratum_best.append(max(bucket, key=_rank_key))
        # Admit highest-scoring stratum representatives first so boundary conflicts pick best
        for cand in sorted(stratum_best, key=_rank_key, reverse=True):
            if len(selected) >= max_windows:
                break
            if _far_enough(cand):
                selected.append(cand)

    # Fill any remaining slots with vibe diversity, then top composite scores
    by_score = sorted(candidates, key=_rank_key, reverse=True)
    present_vibes = {s.vibe for s in selected}
    for target_vibe in VALID_VIBES:
        if len(selected) >= max_windows:
            break
        if target_vibe in present_vibes:
            continue
        for cand in by_score:
            if cand.vibe == target_vibe and cand.quality_score >= 0.35 and _far_enough(cand):
                selected.append(cand)
                present_vibes.add(target_vibe)
                break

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
    mono = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
    del data  # Release stereo buffer immediately to keep worker RSS low on 96 kHz files (B13)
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
    duration_sec = float(len(bass)) / float(TARGET_SAMPLE_RATE)
    accomp_mono = np.ascontiguousarray((bass + drums + other).mean(axis=1), dtype=np.float32)
    other_mono = np.ascontiguousarray(other.mean(axis=1), dtype=np.float32)
    del bass, drums, other
    info = parse_goose_track_meta(
        sdir,
        source_mode=SOURCE_DEMIXED_ACCOMP,
        duration_sec=duration_sec,
        sample_rate=TARGET_SAMPLE_RATE,
        root_dir=root_dir,
    )
    windows = _compute_dsp_features(
        accomp_mono,
        TARGET_SAMPLE_RATE,
        other_mono=other_mono,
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
        logger.warning("Mono input %s duplicated to stereo for snippet render", path)
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] != TARGET_CHANNELS:
        raise ValueError(f"Expected 2-channel stereo in {path}, got {audio.shape[1]} channels")
    return np.ascontiguousarray(audio, dtype=np.float32), sr


def render_snippet_raw_48k(
    source_path: Path,
    *,
    source_mode: str,
    start_sec: float,
    duration_sec: float = DEFAULT_WINDOW_SEC,
    other_gain_db: float = 0.0,
) -> np.ndarray:
    """Slice exact [start_sec, start_sec + duration_sec] -> un-normalized, un-faded 48 kHz stereo.

    Enforces exact stem header sample-count parity before reading in `demixed_accomp` mode.
    Use this raw float mix for MusicCoCa encoding (D3); use `render_snippet_48k` for audition
    streaming and saved WAV files.
    """
    p = Path(source_path)
    if source_mode == SOURCE_DEMIXED_ACCOMP:
        stems = resolve_demixed_stem_paths(p)
        if stems is None:
            raise FileNotFoundError(f"Missing bass/drums/other (.wav or .flac) stems in {p}")
        # Verify full-file header parity & 48 kHz stereo before seeking (D11)
        hdrs = {k: sf.info(str(sp)) for k, sp in stems.items()}
        for k, h in hdrs.items():
            assert h.samplerate == TARGET_SAMPLE_RATE and h.channels == TARGET_CHANNELS, (
                f"Stem '{k}' in {p} must be 48 kHz stereo; got {h.samplerate} Hz, {h.channels} ch"
            )
        frame_counts = {k: int(h.frames) for k, h in hdrs.items()}
        assert len(set(frame_counts.values())) == 1, (
            f"Stem sample-count parity violation in {p}: {frame_counts}"
        )

        bass, sr_b = _read_slice_stereo_native(stems["bass"], start_sec, duration_sec)
        drums, sr_d = _read_slice_stereo_native(stems["drums"], start_sec, duration_sec)
        other, sr_o = _read_slice_stereo_native(stems["other"], start_sec, duration_sec)
        assert sr_b == sr_d == sr_o == TARGET_SAMPLE_RATE
        assert bass.shape == drums.shape == other.shape, (
            f"Stem slice shape mismatch in {p}: {bass.shape}, {drums.shape}, {other.shape}"
        )
        other_scale = float(10.0 ** (other_gain_db / 20.0))
        audio = (
            bass.astype(np.float64)
            + drums.astype(np.float64)
            + other.astype(np.float64) * other_scale
        ).astype(np.float32)
        sr = TARGET_SAMPLE_RATE
    elif source_mode == SOURCE_RAW_FLAC:
        audio, sr = _read_slice_stereo_native(p, start_sec, duration_sec)
    else:
        raise ValueError(f"Unknown source_mode '{source_mode}'")

    if sr != TARGET_SAMPLE_RATE:
        audio = soxr.resample(audio, sr, TARGET_SAMPLE_RATE, quality="VHQ").astype(
            np.float32, copy=False
        )

    target_frames = int(round(duration_sec * TARGET_SAMPLE_RATE))
    if audio.shape[0] > target_frames:
        audio = audio[:target_frames]
    elif 0 < target_frames - audio.shape[0] <= 256:
        pad = target_frames - audio.shape[0]
        audio = np.pad(audio, ((0, pad), (0, 0)), mode="constant")

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    assert audio.ndim == 2 and audio.shape[1] == TARGET_CHANNELS, (
        f"Expected stereo (N, 2), got {audio.shape}"
    )
    assert np.isfinite(audio).all(), f"Non-finite audio produced for {source_path}"
    return audio


def render_snippet_48k(
    source_path: Path,
    *,
    source_mode: str,
    start_sec: float,
    duration_sec: float = DEFAULT_WINDOW_SEC,
    other_gain_db: float = 0.0,
    fade_ms: float = DEFAULT_FADE_MS,
) -> np.ndarray:
    """Slice exact [start_sec, start_sec + duration_sec] -> canonical 48 kHz stereo WAV audio.

    Applies peak ceiling safety (0.98) and smooth cosine fade-in/out for clean playback/WAV export.
    """
    audio = render_snippet_raw_48k(
        source_path,
        source_mode=source_mode,
        start_sec=start_sec,
        duration_sec=duration_sec,
        other_gain_db=other_gain_db,
    )

    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        audio = audio * (0.98 / peak)

    fade_samples = min(int(round(fade_ms * 1e-3 * TARGET_SAMPLE_RATE)), audio.shape[0] // 4)
    if fade_samples > 1:
        t_ramp = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
        ramp = (0.5 - 0.5 * np.cos(t_ramp))[:, None]
        audio = audio.copy()
        audio[:fade_samples] *= ramp
        audio[-fade_samples:] *= ramp[::-1]

    return np.ascontiguousarray(audio, dtype=np.float32)
