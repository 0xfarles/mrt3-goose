#!/usr/bin/env python3
"""Phase 1 local feasibility probe for Spafford soundboard FLACs (MacBook M5 / zero cloud spend).

Audits lossless source quality, runs side-by-side A/B two-stage demixing (`standard` vs.
`strict_clean_guitar`) via `mrt3_goose.demix.pipeline`, runs vocal-free slicing & dual-metric
bleed QA via `mrt3_goose.cli.qa`, checks for vocal-slicer peak false-cuts and keys ducking,
and outputs links to both worst-5s HTML ear-audit UIs with a clear GO / TUNE / NO-GO summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    discover_audio_files,
    frame_rms_dbfs,
    read_strict_48k_stereo,
)
from mrt3_goose.cli.qa import run_qa_pipeline
from mrt3_goose.config import (
    DEFAULT_DEMIX_CONFIG_PATH,
    DEFAULT_QA_CONFIG_PATH,
    SlicerConfig,
    load_demix_config,
    load_qa_config,
)
from mrt3_goose.demix.pipeline import demix_batch
from mrt3_goose.demix.separator import SeparationBackend
from mrt3_goose.qa.bleed import BleedReport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceAudioAudit:
    """Lossless source integrity, loudness, stereo width, dynamics, and Vorbis tags."""

    path: str
    filename: str
    format: str
    subtype: str
    sample_rate: int
    channels: int
    frames: int
    duration_sec: float
    size_mb: float
    peak_dbfs: float
    rms_dbfs: float
    crest_db: float
    clipped_samples: int
    clipped_pct: float
    side_mid_db: float
    rms_15s_p10_dbfs: float
    rms_15s_p50_dbfs: float
    rms_15s_p90_dbfs: float
    rms_15s_span_db: float
    rms_15s_min_dbfs: float
    rms_15s_max_dbfs: float
    hf_air_16k_20k_db: float | None
    ultrasonic_22k_44k_db: float | None
    tags: dict[str, str]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        return d


@dataclass(frozen=True)
class VocalPeakLeakageDiag:
    """Diagnostic checking whether loud instrumental peaks falsely trigger the vocal slicer."""

    total_duration_sec: float
    vocal_active_sec: float
    vocal_active_pct: float
    loud_music_sec: float
    vocal_during_loud_music_sec: float
    short_peak_bleed_events: int
    short_peak_bleed_sec: float
    median_vocal_to_music_in_short_events_db: float | None
    peak_leakage_risk: str  # "low" | "moderate" | "high"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ProfileProbeSummary:
    """End-to-end demix + QA summary for a single separation profile."""

    profile: str
    raw_duration_min: float
    curated_duration_min: float
    yield_pct: float
    slice_count: int
    buckets: dict[str, int]
    green_duration_min: float
    green_pct_of_curated: float
    energy_states: dict[str, int]
    median_stft_coherence: float | None
    max_stft_coherence: float | None
    median_reverse_coherence: float | None
    max_worst_5s_coherence: float | None
    median_other_rms_dbfs: float | None
    median_target_other_to_sum_db: float | None
    median_guitar_rms_dbfs: float | None
    median_drums_rms_dbfs: float | None
    median_bass_rms_dbfs: float | None
    vocal_peak_diag: VocalPeakLeakageDiag | None
    stems_dir: str
    qa_dir: str
    audit_html: str

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        if self.vocal_peak_diag is not None:
            d["vocal_peak_diag"] = self.vocal_peak_diag.to_dict()
        return d


@dataclass(frozen=True)
class ProbeVerdict:
    """Automated GO / TUNE / NO_GO gate recommendation for Phase 1."""

    status: str  # "GO" | "TUNE" | "NO_GO" | "DRY_RUN"
    recommended_profile: str | None
    keys_ducking_delta_db: float | None
    coherence_reduction: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


def _read_vorbis_tags(path: Path) -> dict[str, str]:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-show_entries",
                "format_tags",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    tags = data.get("format", {}).get("tags", {}) or {}
    return {str(k).lower(): str(v).strip() for k, v in tags.items()}


def audit_source_audio(path: Path) -> SourceAudioAudit:
    """Audit lossless source audio via soundfile without calling librosa."""
    p = Path(path)
    info = sf.info(str(p))
    audio, sr = sf.read(str(p), dtype="float32", always_2d=True)
    assert sr == int(info.samplerate), f"Header SR mismatch: {sr} != {info.samplerate}"
    assert audio.shape[0] > 0, f"Empty audio file: {p}"
    assert np.isfinite(audio).all(), f"Non-finite samples detected in {p}"

    peak = float(np.max(np.abs(audio)))
    peak_db = float(20.0 * np.log10(max(peak, 1e-12)))
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))
    crest_db = peak_db - rms_db
    clips = int(np.sum(np.abs(audio) >= 0.9999))
    clipped_pct = 100.0 * clips / float(audio.size)

    if info.channels == 2:
        l_ch = audio[:, 0].astype(np.float64)
        r_ch = audio[:, 1].astype(np.float64)
        side = float(np.sqrt(np.mean(np.square((l_ch - r_ch) * 0.5))))
        mid = float(np.sqrt(np.mean(np.square((l_ch + r_ch) * 0.5))))
        sm_db = float(20.0 * np.log10(max(side, 1e-12) / max(mid, 1e-12)))
    else:
        sm_db = -120.0

    # Dynamic span across 15s windows (fall back to whole track for short synthetic fixtures)
    win = sr * 15
    if len(audio) >= win:
        wdb = [
            float(
                20.0
                * np.log10(
                    max(
                        float(
                            np.sqrt(
                                np.mean(np.square(audio[i * win : (i + 1) * win].astype(np.float64)))
                            )
                        ),
                        1e-12,
                    )
                )
            )
            for i in range(len(audio) // win)
        ]
    else:
        wdb = [rms_db]
    p10, p50, p90 = [float(x) for x in np.percentile(wdb, [10, 50, 90])]

    hf_air_db: float | None = None
    ultra_db: float | None = None
    if len(audio) >= sr * 2:
        seg_len = min(len(audio), sr * 5)
        mid0 = max(0, (len(audio) - seg_len) // 2)
        seg = np.mean(audio[mid0 : mid0 + seg_len].astype(np.float64), axis=1)
        spec = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        e_aud = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 16000.0)])) + 1e-18
        if sr >= 40000:
            hi_top = min(20000.0, sr * 0.5)
            e_air = float(np.sum(spec[(freqs > 16000.0) & (freqs <= hi_top)])) + 1e-18
            hf_air_db = round(float(10.0 * np.log10(e_air / e_aud)), 1)
        if sr >= 88200:
            e_aud20 = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 20000.0)])) + 1e-18
            e_ult = float(np.sum(spec[(freqs > 22000.0) & (freqs <= 44000.0)])) + 1e-18
            ultra_db = round(float(10.0 * np.log10(e_ult / e_aud20)), 1)

    warnings: list[str] = []
    if info.channels != TARGET_CHANNELS:
        warnings.append(f"non-stereo channels={info.channels} (expected 2)")
    if info.samplerate < 44100:
        warnings.append(f"low sample_rate={info.samplerate} Hz (< 44100 Hz)")
    if clipped_pct >= 0.01:
        warnings.append(f"heavy clipping: {clips} samples ({clipped_pct:.4f}%)")
    if crest_db < 8.0:
        warnings.append(f"low crest factor ({crest_db:.2f} dB < 8.0 dB: heavily brickwalled)")
    if info.channels == 2 and sm_db < -20.0:
        warnings.append(f"narrow/near-mono stereo width (side/mid={sm_db:.2f} dB)")
    if hf_air_db is not None and hf_air_db < -40.0:
        warnings.append(
            f"steep HF rolloff above 16 kHz ({hf_air_db:.1f} dB: possible lossy transcode)"
        )

    return SourceAudioAudit(
        path=str(p),
        filename=p.name,
        format=str(info.format),
        subtype=str(info.subtype),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        frames=int(info.frames),
        duration_sec=round(float(info.duration), 2),
        size_mb=round(p.stat().st_size / 1e6, 2),
        peak_dbfs=round(peak_db, 2),
        rms_dbfs=round(rms_db, 2),
        crest_db=round(crest_db, 2),
        clipped_samples=clips,
        clipped_pct=round(clipped_pct, 5),
        side_mid_db=round(sm_db, 2),
        rms_15s_p10_dbfs=round(p10, 2),
        rms_15s_p50_dbfs=round(p50, 2),
        rms_15s_p90_dbfs=round(p90, 2),
        rms_15s_span_db=round(p90 - p10, 2),
        rms_15s_min_dbfs=round(float(min(wdb)), 2),
        rms_15s_max_dbfs=round(float(max(wdb)), 2),
        hf_air_16k_20k_db=hf_air_db,
        ultrasonic_22k_44k_db=ultra_db,
        tags=_read_vorbis_tags(p),
        warnings=tuple(warnings),
    )


def diagnose_vocal_peak_leakage(
    vocals: np.ndarray,
    instrumental: np.ndarray,
    slicer_cfg: SlicerConfig,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    loud_music_dbfs: float = -14.0,
    short_event_max_sec: float = 1.5,
) -> VocalPeakLeakageDiag:
    """Measure whether short loud-peak bleed bursts trip the fixed vocal slicer threshold.

    Distinguishes sustained singing from brief (<= 1.5s) cymbal/guitar/sax bleed spikes crossing
    `vocal_threshold_dbfs` during loud (`> -14 dBFS`) band peaks.
    """
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )
    assert vocals.shape == instrumental.shape and vocals.ndim == 2 and vocals.shape[1] == 2, (
        f"Exact stereo parity required: vocals={vocals.shape}, instrumental={instrumental.shape}"
    )

    frame_samples = max(1, int(round((slicer_cfg.frame_ms / 1000.0) * sample_rate)))
    hop_samples = max(1, int(round((slicer_cfg.hop_ms / 1000.0) * sample_rate)))
    hop_sec = hop_samples / float(sample_rate)

    vocal_db = frame_rms_dbfs(vocals, frame_samples=frame_samples, hop_samples=hop_samples)
    music_db = frame_rms_dbfs(instrumental, frame_samples=frame_samples, hop_samples=hop_samples)
    total_sec = vocals.shape[0] / float(sample_rate)
    if vocal_db.size == 0:
        return VocalPeakLeakageDiag(
            total_duration_sec=round(total_sec, 2),
            vocal_active_sec=0.0,
            vocal_active_pct=0.0,
            loud_music_sec=0.0,
            vocal_during_loud_music_sec=0.0,
            short_peak_bleed_events=0,
            short_peak_bleed_sec=0.0,
            median_vocal_to_music_in_short_events_db=None,
            peak_leakage_risk="low",
        )

    v_act = vocal_db > slicer_cfg.vocal_threshold_dbfs
    loud_m = music_db > loud_music_dbfs
    v_loud = v_act & loud_m

    # Find contiguous vocal-active runs and identify short spikes occurring inside loud music
    padded = np.concatenate(([False], v_act, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    short_max_frames = max(1, int(round(short_event_max_sec / hop_sec)))
    short_events = 0
    short_frames = 0
    rel_ratios: list[float] = []
    for s, e in zip(starts, ends, strict=True):
        run_len = int(e - s)
        if run_len <= short_max_frames and float(np.mean(loud_m[s:e])) >= 0.5:
            # Low vocal-to-music ratio (<-12 dB) during a brief burst strongly indicates bleed
            rel_db = float(np.median(vocal_db[s:e] - music_db[s:e]))
            if rel_db <= -12.0:
                short_events += 1
                short_frames += run_len
                rel_ratios.append(rel_db)

    short_sec = short_frames * hop_sec
    if short_events >= 10 or short_sec >= 8.0:
        risk = "high"
    elif short_events >= 4 or short_sec >= 3.0:
        risk = "moderate"
    else:
        risk = "low"

    return VocalPeakLeakageDiag(
        total_duration_sec=round(total_sec, 2),
        vocal_active_sec=round(float(np.sum(v_act)) * hop_sec, 2),
        vocal_active_pct=round(100.0 * float(np.mean(v_act)), 2),
        loud_music_sec=round(float(np.sum(loud_m)) * hop_sec, 2),
        vocal_during_loud_music_sec=round(float(np.sum(v_loud)) * hop_sec, 2),
        short_peak_bleed_events=short_events,
        short_peak_bleed_sec=round(short_sec, 2),
        median_vocal_to_music_in_short_events_db=(
            round(float(statistics.median(rel_ratios)), 2) if rel_ratios else None
        ),
        peak_leakage_risk=risk,
    )


def _safe_median(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(float(statistics.median(clean)), 4) if clean else None


def _summarize_profile(
    profile: str,
    raw_duration_sec: float,
    reports: Sequence[BleedReport],
    vocal_peak_diag: VocalPeakLeakageDiag | None,
    stems_dir: Path,
    qa_dir: Path,
    audit_html: Path,
) -> ProfileProbeSummary:
    raw_min = raw_duration_sec / 60.0
    curated_sec = sum(r.duration_sec for r in reports)
    curated_min = curated_sec / 60.0
    yield_pct = (100.0 * curated_sec / raw_duration_sec) if raw_duration_sec > 0 else 0.0

    buckets = {"green": 0, "yellow": 0, "red": 0}
    energy_states = {"quiet": 0, "groove": 0, "build": 0, "peak": 0}
    green_sec = 0.0
    for r in reports:
        buckets[r.bucket] = buckets.get(r.bucket, 0) + 1
        energy_states[r.energy_state] = energy_states.get(r.energy_state, 0) + 1
        if r.bucket == "green":
            green_sec += r.duration_sec

    green_min = green_sec / 60.0
    green_pct = (100.0 * green_sec / curated_sec) if curated_sec > 0 else 0.0

    return ProfileProbeSummary(
        profile=profile,
        raw_duration_min=round(raw_min, 2),
        curated_duration_min=round(curated_min, 2),
        yield_pct=round(yield_pct, 1),
        slice_count=len(reports),
        buckets=buckets,
        green_duration_min=round(green_min, 2),
        green_pct_of_curated=round(green_pct, 1),
        energy_states=energy_states,
        median_stft_coherence=_safe_median([r.stft_coherence for r in reports]),
        max_stft_coherence=(
            round(max(r.stft_coherence for r in reports), 4) if reports else None
        ),
        median_reverse_coherence=_safe_median([r.reverse_stft_coherence for r in reports]),
        max_worst_5s_coherence=(
            round(max(r.worst_5s_coherence for r in reports), 4) if reports else None
        ),
        median_other_rms_dbfs=_safe_median([r.other_rms_dbfs for r in reports]),
        median_target_other_to_sum_db=_safe_median([r.target_other_to_sum_db for r in reports]),
        median_guitar_rms_dbfs=_safe_median([r.guitar_rms_dbfs for r in reports]),
        median_drums_rms_dbfs=_safe_median([r.drums_rms_dbfs for r in reports]),
        median_bass_rms_dbfs=_safe_median([r.bass_rms_dbfs for r in reports]),
        vocal_peak_diag=vocal_peak_diag,
        stems_dir=str(stems_dir),
        qa_dir=str(qa_dir),
        audit_html=str(audit_html),
    )


def evaluate_probe_verdict(
    audits: Sequence[SourceAudioAudit],
    summaries: Sequence[ProfileProbeSummary],
) -> ProbeVerdict:
    """Apply Phase 1 Go / Tune / No-Go gate criteria across audited source & demix profiles."""
    if not summaries:
        return ProbeVerdict(
            status="DRY_RUN",
            recommended_profile=None,
            keys_ducking_delta_db=None,
            coherence_reduction=None,
            reasons=("Dry-run completed (no separation executed).",),
        )

    reasons: list[str] = []
    source_blockers = [w for a in audits for w in a.warnings]
    for w in source_blockers:
        reasons.append(f"Source warning: {w}")

    by_name = {s.profile: s for s in summaries}
    ducking_delta_db: float | None = None
    coh_reduction: float | None = None
    if "standard" in by_name and "strict_clean_guitar" in by_name:
        s_std = by_name["standard"]
        s_str = by_name["strict_clean_guitar"]
        if (
            s_std.median_other_rms_dbfs is not None
            and s_str.median_other_rms_dbfs is not None
        ):
            ducking_delta_db = round(
                s_str.median_other_rms_dbfs - s_std.median_other_rms_dbfs, 2
            )
        if (
            s_std.median_stft_coherence is not None
            and s_str.median_stft_coherence is not None
        ):
            coh_reduction = round(
                s_std.median_stft_coherence - s_str.median_stft_coherence, 4
            )

    def _profile_passes(s: ProfileProbeSummary) -> tuple[bool, list[str]]:
        issues: list[str] = []
        if s.slice_count == 0 or s.yield_pct < 50.0:
            issues.append(f"yield {s.yield_pct:.1f}% < 50.0% ({s.slice_count} slices)")
        if s.green_pct_of_curated < 60.0:
            issues.append(f"green share {s.green_pct_of_curated:.1f}% < 60.0%")
        if s.median_other_rms_dbfs is None or s.median_other_rms_dbfs < -34.0:
            issues.append(f"median other_rms_dbfs={s.median_other_rms_dbfs} < -34.0 dBFS")
        if s.median_target_other_to_sum_db is None or s.median_target_other_to_sum_db < -14.0:
            issues.append(
                f"median other_to_sum={s.median_target_other_to_sum_db} < -14.0 dB"
            )
        return (len(issues) == 0), issues

    # Rank profiles: passing first, then green minutes, then lower coherence, then louder keys
    ranked: list[tuple[int, float, float, float, ProfileProbeSummary, list[str]]] = []
    for s in summaries:
        ok, issues = _profile_passes(s)
        coh = s.median_stft_coherence if s.median_stft_coherence is not None else 1.0
        o_rms = s.median_other_rms_dbfs if s.median_other_rms_dbfs is not None else -120.0
        ranked.append((1 if ok else 0, s.green_duration_min, -coh, o_rms, s, issues))
    ranked.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)

    best_ok, _, _, _, best, best_issues = ranked[0]
    if best.vocal_peak_diag is not None and best.vocal_peak_diag.peak_leakage_risk == "high":
        reasons.append(
            f"High vocal-slicer peak-leakage risk ({best.vocal_peak_diag.short_peak_bleed_events} "
            f"short peak bursts totaling {best.vocal_peak_diag.short_peak_bleed_sec:.1f}s); "
            "consider calibrating vocal_threshold_dbfs."
        )

    if best_ok and not source_blockers:
        status = "GO"
        reasons.append(
            f"Profile '{best.profile}' cleared all automated Phase 1 gates "
            f"(yield={best.yield_pct:.1f}%, green={best.green_pct_of_curated:.1f}%, "
            f"median_other={best.median_other_rms_dbfs:.1f} dBFS, "
            f"median_coh={best.median_stft_coherence:.3f}). "
            "Complete 2-minute worst-5s HTML ear-audit to confirm!"
        )
    elif best.slice_count > 0 and best.curated_duration_min > 0:
        status = "TUNE"
        reasons.append(
            f"Best profile '{best.profile}' needs calibration or ear inspection: "
            + "; ".join(best_issues or ["source quality warnings"])
        )
    else:
        status = "NO_GO"
        reasons.append("Zero usable vocal-free slices recovered across tested profiles.")

    return ProbeVerdict(
        status=status,
        recommended_profile=best.profile,
        keys_ducking_delta_db=ducking_delta_db,
        coherence_reduction=coh_reduction,
        reasons=tuple(reasons),
    )


def run_probe(
    inputs: Sequence[Path],
    *,
    out_dir: Path = Path("data/spafford_probe"),
    profiles: Sequence[str] = ("standard", "strict_clean_guitar"),
    device: str = "auto",
    demix_config_path: Path = DEFAULT_DEMIX_CONFIG_PATH,
    qa_config_path: Path = DEFAULT_QA_CONFIG_PATH,
    dry_run: bool = False,
    force: bool = False,
    backend_factory=None,
    skip_registry_check: bool = False,
) -> dict[str, object]:
    """Run the full Phase 1 local Spafford probe across source audit, A/B demix, and QA."""
    files = discover_audio_files(inputs)
    if not files:
        raise FileNotFoundError(f"No FLAC/WAV files found under {[str(p) for p in inputs]}")

    audits = [audit_source_audio(f) for f in files]
    raw_total_sec = sum(a.duration_sec for a in audits)

    demix_cfg = load_demix_config(demix_config_path)
    demix_cfg = replace(demix_cfg, runtime=replace(demix_cfg.runtime, device=device))
    qa_cfg = load_qa_config(qa_config_path)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[ProfileProbeSummary] = []
    dry_run_plans: dict[str, list[dict[str, object]]] = {}

    for prof in profiles:
        stems_dir = out_dir / f"stems_{prof}"
        qa_dir = out_dir / f"qa_{prof}"
        backend: SeparationBackend | None = (
            backend_factory(prof, demix_cfg) if backend_factory is not None else None
        )
        demix_results = demix_batch(
            inputs=files,
            out_dir=stems_dir,
            cfg=demix_cfg,
            profile_name=prof,
            backend=backend,
            dry_run=dry_run,
            force=force,
            skip_registry_check=skip_registry_check,
        )
        if dry_run:
            dry_run_plans[prof] = [r.to_dict() for r in demix_results]
            continue

        reports, _csv_path, _json_path, html_path = run_qa_pipeline(
            stem_dirs=[stems_dir],
            out_dir=qa_dir,
            cfg=qa_cfg,
            write_slices=True,
        )

        # Compute vocal-slicer peak-leakage diagnostic across demixed tracks
        v_diags: list[VocalPeakLeakageDiag] = []
        for res in demix_results:
            tdir = Path(res.output_dir)
            vocals = read_strict_48k_stereo(tdir / "vocals.wav")
            drums = read_strict_48k_stereo(tdir / "drums.wav")
            bass = read_strict_48k_stereo(tdir / "bass.wav")
            guitar = read_strict_48k_stereo(tdir / "guitar.wav")
            other = read_strict_48k_stereo(tdir / "other.wav")
            instrumental = (
                drums.astype(np.float64)
                + bass.astype(np.float64)
                + guitar.astype(np.float64)
                + other.astype(np.float64)
            ).astype(np.float32)
            v_diags.append(diagnose_vocal_peak_leakage(vocals, instrumental, qa_cfg.slicer))

        agg_vdiag: VocalPeakLeakageDiag | None = None
        if len(v_diags) == 1:
            agg_vdiag = v_diags[0]
        elif len(v_diags) > 1:
            tot_dur = sum(d.total_duration_sec for d in v_diags)
            tot_vact = sum(d.vocal_active_sec for d in v_diags)
            tot_loud = sum(d.loud_music_sec for d in v_diags)
            tot_vloud = sum(d.vocal_during_loud_music_sec for d in v_diags)
            tot_ev = sum(d.short_peak_bleed_events for d in v_diags)
            tot_ev_sec = sum(d.short_peak_bleed_sec for d in v_diags)
            med_rels = [
                d.median_vocal_to_music_in_short_events_db
                for d in v_diags
                if d.median_vocal_to_music_in_short_events_db is not None
            ]
            risk = "high" if any(d.peak_leakage_risk == "high" for d in v_diags) else (
                "moderate" if any(d.peak_leakage_risk == "moderate" for d in v_diags) else "low"
            )
            agg_vdiag = VocalPeakLeakageDiag(
                total_duration_sec=round(tot_dur, 2),
                vocal_active_sec=round(tot_vact, 2),
                vocal_active_pct=round(100.0 * tot_vact / max(tot_dur, 1e-6), 2),
                loud_music_sec=round(tot_loud, 2),
                vocal_during_loud_music_sec=round(tot_vloud, 2),
                short_peak_bleed_events=tot_ev,
                short_peak_bleed_sec=round(tot_ev_sec, 2),
                median_vocal_to_music_in_short_events_db=(
                    round(float(statistics.median(med_rels)), 2) if med_rels else None
                ),
                peak_leakage_risk=risk,
            )

        summaries.append(
            _summarize_profile(
                profile=prof,
                raw_duration_sec=raw_total_sec,
                reports=reports,
                vocal_peak_diag=agg_vdiag,
                stems_dir=stems_dir,
                qa_dir=qa_dir,
                audit_html=html_path,
            )
        )

    verdict = evaluate_probe_verdict(audits, summaries)
    payload: dict[str, object] = {
        "dry_run": dry_run,
        "device": device,
        "source_audits": [a.to_dict() for a in audits],
        "profiles": [s.to_dict() for s in summaries],
        "verdict": verdict.to_dict(),
    }
    if dry_run:
        payload["dry_run_plans"] = dry_run_plans

    summary_path = out_dir / "probe_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["summary_json"] = str(summary_path)
    return payload


def _print_probe_report(payload: dict[str, object]) -> None:
    print("\n" + "=" * 78)
    print(" SPAFFORD PHASE 1 LOCAL FEASIBILITY PROBE")
    print("=" * 78)
    for a in payload["source_audits"]:  # type: ignore[union-attr]
        print(
            f"\n[SOURCE] {a['filename']} | {a['sample_rate']} Hz {a['subtype']} {a['channels']}ch "
            f"| {a['duration_sec'] / 60:.2f} min ({a['size_mb']:.1f} MB)"
        )
        print(
            f"  Levels   : peak={a['peak_dbfs']:.2f} dBFS | rms={a['rms_dbfs']:.2f} dBFS | "
            f"crest={a['crest_db']:.2f} dB | clips={a['clipped_samples']}"
        )
        print(
            f"  Stereo   : side/mid={a['side_mid_db']:.2f} dB | "
            f"15s RMS={a['rms_15s_min_dbfs']:.1f}..{a['rms_15s_max_dbfs']:.1f} dBFS "
            f"(span p90-p10={a['rms_15s_span_db']:.1f} dB)"
        )
        if a["warnings"]:
            print(f"  WARNINGS : {', '.join(a['warnings'])}")

    profiles = payload.get("profiles", [])
    if profiles:
        print("\n" + "-" * 78)
        print(
            f"{'Profile':20s} | {'Yield':7s} | {'G/Y/R':9s} | {'MedCoh':6s} | "
            f"{'RevCoh':6s} | {'Max5s':6s} | {'OtherRMS':8s} | {'O/Sum':6s}"
        )
        print("-" * 78)
        for s in profiles:  # type: ignore[union-attr]
            b = s["buckets"]
            gyr = f"{b.get('green', 0)}/{b.get('yellow', 0)}/{b.get('red', 0)}"
            mc = f"{s['median_stft_coherence']:.3f}" if s["median_stft_coherence"] is not None else "n/a"
            rc = f"{s['median_reverse_coherence']:.3f}" if s["median_reverse_coherence"] is not None else "n/a"
            w5 = f"{s['max_worst_5s_coherence']:.3f}" if s["max_worst_5s_coherence"] is not None else "n/a"
            orms = f"{s['median_other_rms_dbfs']:.1f}dB" if s["median_other_rms_dbfs"] is not None else "n/a"
            osum = f"{s['median_target_other_to_sum_db']:.1f}dB" if s["median_target_other_to_sum_db"] is not None else "n/a"
            print(
                f"{s['profile']:20s} | {s['yield_pct']:5.1f}%  | {gyr:9s} | "
                f"{mc:6s} | {rc:6s} | {w5:6s} | {orms:8s} | {osum:6s}"
            )
            vd = s.get("vocal_peak_diag")
            if vd:
                print(
                    f"  -> energy={s['energy_states']} | vocal_active={vd['vocal_active_pct']:.1f}% "
                    f"| peak_bleed_events={vd['short_peak_bleed_events']} "
                    f"({vd['short_peak_bleed_sec']:.1f}s, risk={vd['peak_leakage_risk']})"
                )
            print(f"  -> Ear-audit HTML: {s['audit_html']}")

    v = payload["verdict"]  # type: ignore[index]
    print("\n" + "-" * 78)
    print(f"VERDICT: {v['status']}  (recommended profile: {v['recommended_profile']})")
    if v["keys_ducking_delta_db"] is not None:
        print(
            f"  A/B Delta (strict_clean_guitar - standard): "
            f"keys RMS {v['keys_ducking_delta_db']:+.2f} dB | "
            f"coherence reduction {v['coherence_reduction']:+.4f}"
        )
    for r in v["reasons"]:
        print(f"  * {r}")
    print(f"Summary JSON: {payload['summary_json']}")
    print("=" * 78 + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run local Phase 1 A/B demix + QA feasibility probe on Spafford FLAC(s)."
    )
    p.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input Spafford FLAC/WAV file(s) or directory (e.g., audio/spafford_2026/).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/spafford_probe"),
        help="Output directory for probe stems, QA reports, HTML audits, and summary JSON.",
    )
    p.add_argument(
        "--profiles",
        nargs="+",
        default=["standard", "strict_clean_guitar"],
        help="Demix profiles from demix_default.yaml to compare side-by-side.",
    )
    p.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Compute device for local audio-separator inference.",
    )
    p.add_argument("--demix-config", type=Path, default=DEFAULT_DEMIX_CONFIG_PATH)
    p.add_argument("--qa-config", type=Path, default=DEFAULT_QA_CONFIG_PATH)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    payload = run_probe(
        inputs=args.inputs,
        out_dir=args.out_dir,
        profiles=tuple(args.profiles),
        device=args.device,
        demix_config_path=args.demix_config,
        qa_config_path=args.qa_config,
        dry_run=args.dry_run,
        force=args.force,
    )
    _print_probe_report(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
