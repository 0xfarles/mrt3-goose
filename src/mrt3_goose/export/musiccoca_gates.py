"""Tier-1 MusicCoCa G2/G3 & DSP audio-health gates for Gate 4 checkpoint triage.

Inspired by LvW-Music-RT's held-out MusicCoCa gates and tailored for MRT3-Goose:
- **G2 (Guitar-Only Goose Lock):** Render held-out Goose guitar with style MASKED
  (`[-1]*12`) so *only* the live guitar steers the rhythm section, then score
  MusicCoCa cosine similarity between the generated accompaniment and the real
  demixed Goose accompaniment (`candidate_mean >= base_mean`).
- **G3 (Prompt-Knob Steerability):** Render contrasting text prompts and verify
  (a) MusicCoCa audio-to-text cosine similarity does not regress beyond
  `max_regression` (default `0.03`) vs. `mrt3_base`, and (b) each prompt's audio
  scores higher on its own prompt than on competing prompts (`contrast_margin > 0`).
- **Audio Health DSP Stats:** RMS dBFS, `bass / mid / high` spectral energy %, and
  optional `q0` token diversity / top-1 repetition % to catch dead stems or drone loops.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import soxr
from scipy.signal import stft

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, rms_dbfs
from mrt3_goose.tokenize.codecs import MUSICCOCA_SAMPLE_RATE

DEFAULT_G3_GOOSE_PROMPTS: tuple[str, ...] = (
    "funky jam band groove with clavinet, bass, and drums",
    "ambient spacey electric piano and Rhodes pad",
    "high energy live rock peak with driving drums and bass",
)


@runtime_checkable
class MusicCoCaEmbedderProtocol(Protocol):
    """Protocol for L2-normalized MusicCoCa audio & text embedding backends."""

    def embed_audio_48k(self, audio_48k_stereo: np.ndarray) -> np.ndarray:
        """Embed canonical `(N, 2)` 48 kHz stereo float32 audio into a 1D embedding."""
        ...

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a text prompt into the shared contrastive embedding space (no mapper)."""
        ...


class MusicCoCaEmbeddingBackend:
    """Real MusicCoCa TFLite embedder using strict 48 kHz -> 16 kHz `soxr` VHQ resampling."""

    def __init__(
        self,
        resource_dir: Path | None = None,
        *,
        magenta_home: Path | None = None,
    ) -> None:
        if resource_dir is None:
            if magenta_home is not None:
                home = Path(magenta_home).expanduser()
            else:
                from magenta_rt import paths as mrt_paths

                home = Path(mrt_paths.magenta_home())
            resource_dir = home / "resources" / "musiccoca"
        self.resource_dir = Path(resource_dir)
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.resource_dir.exists():
            raise FileNotFoundError(
                f"MusicCoCa resource directory not found at {self.resource_dir}."
            )
        from magenta_rt.musiccoca import MusicCoCa

        self._model = MusicCoCa(resource_dir=self.resource_dir, lazy=True)

    def embed_audio_48k(self, audio_48k_stereo: np.ndarray) -> np.ndarray:
        arr = _validate_audio_48k(audio_48k_stereo)
        mono_48k = np.mean(arr.astype(np.float64), axis=1).astype(np.float32)
        mono_16k = soxr.resample(
            mono_48k, TARGET_SAMPLE_RATE, MUSICCOCA_SAMPLE_RATE, quality="VHQ"
        ).astype(np.float32, copy=False)
        assert mono_16k.ndim == 1 and mono_16k.shape[0] > 0

        self._ensure_loaded()
        from magenta_rt.audio import Waveform

        wf = Waveform(mono_16k[:, None], sample_rate=MUSICCOCA_SAMPLE_RATE)
        emb = self._model.embed_batch_audio(
            [wf],
            pool_across_time=True,
            pad_end=True,
        )[0]
        return np.asarray(emb, dtype=np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        emb = self._model.embed_batch_text([text], use_mapper=False)[0]
        return np.asarray(emb, dtype=np.float32)


@dataclass(frozen=True)
class AudioHealthStats:
    """Tier-1 DSP loudness, spectral balance (% and rel dB), and RVQ-0 repetition metrics."""

    rms_dbfs: float
    bass_pct: float
    mid_pct: float
    high_pct: float
    unique_q0: int | None = None
    top1_q0_pct: float | None = None
    bass_db: float | None = None
    mid_db: float | None = None
    high_db: float | None = None
    repeat_q0_pct: float | None = None
    max_repeat_run: int | None = None
    tonal_peak_hi_pct: float | None = None
    tonal_peak_hi_freq_hz: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def summary_str(self) -> str:
        band_db = ""
        if self.bass_db is not None and self.mid_db is not None and self.high_db is not None:
            band_db = f" ({self.bass_db:5.1f}/{self.mid_db:5.1f}/{self.high_db:5.1f}dB)"
        base = (
            f"rms={self.rms_dbfs:5.1f}dB "
            f"b/m/h={self.bass_pct:4.1f}/{self.mid_pct:4.1f}/{self.high_pct:4.1f}%{band_db}"
        )
        sq = ""
        if self.tonal_peak_hi_pct is not None and self.tonal_peak_hi_pct >= 15.0:
            hz = f"@{self.tonal_peak_hi_freq_hz:.0f}Hz" if self.tonal_peak_hi_freq_hz else ""
            sq = f" sq={self.tonal_peak_hi_pct:4.1f}%{hz}"
        if self.unique_q0 is not None and self.top1_q0_pct is not None:
            rep = ""
            if self.repeat_q0_pct is not None and self.max_repeat_run is not None:
                rep = f" rep={self.repeat_q0_pct:4.1f}% run={self.max_repeat_run:2d}"
            return f"{base} uq0={self.unique_q0:3d} top1={self.top1_q0_pct:4.1f}%{rep}{sq}"
        return f"{base}{sq}"


def compute_tonal_peak_hi(
    audio_48k_stereo: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    min_freq_hz: float = 1500.0,
    energy_thresh: float = 0.25,
    n_fft: int = 2048,
    hop_length: int = 1024,
) -> tuple[float, float | None]:
    """Measure % of active STFT frames dominated by one narrowband peak above `min_freq_hz`.

    Catches drifting high-pitched synth/whistle squeals that evade RVQ-0 repeat-token checks
    because their pitch moves across codebooks. With `n_fft=2048` at 48 kHz (23.4 Hz/bin),
    a ±1 bin window covers ~±23 Hz around the peak bin. Real live keys typically sit at 0–8%.
    """
    arr = _validate_audio_48k(audio_48k_stereo)
    mono = np.mean(arr.astype(np.float64), axis=1)
    if mono.shape[0] < n_fft:
        return 0.0, None
    freqs, _, z = stft(
        mono,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary=None,
        padded=False,
    )
    pow_ft = np.abs(z) ** 2
    tot_t = np.sum(pow_ft, axis=0)
    active_mask = tot_t > 1e-10
    if not np.any(active_mask):
        return 0.0, None

    hi_idx = np.where(freqs >= min_freq_hz)[0]
    if hi_idx.size == 0:
        return 0.0, None
    hi_pow = pow_ft[hi_idx, :]
    peak_local = np.argmax(hi_pow, axis=0)
    peak_global = hi_idx[peak_local]

    squeal_count = 0
    active_count = 0
    peak_freqs: list[float] = []
    hi_start = int(hi_idx[0])
    max_bin = pow_ft.shape[0] - 1
    for t_i in range(pow_ft.shape[1]):
        if not bool(active_mask[t_i]):
            continue
        active_count += 1
        k = int(peak_global[t_i])
        lo = max(hi_start, k - 1)
        hi = min(max_bin, k + 1)
        frac = float(np.sum(pow_ft[lo : hi + 1, t_i])) / float(tot_t[t_i])
        if frac > energy_thresh:
            squeal_count += 1
            peak_freqs.append(float(freqs[k]))

    pct = round(100.0 * squeal_count / max(1, active_count), 2)
    med_hz = round(float(np.median(peak_freqs)), 1) if peak_freqs else None
    return pct, med_hz


def select_active_role_clips(
    ref_stats_by_clip: Mapping[str, AudioHealthStats],
    *,
    min_rms_dbfs: float = -28.0,
    max_clips: int = 4,
) -> tuple[list[str], bool]:
    """Pick up to `max_clips` held-out clips where the real role stem is genuinely active.

    Returns `(selected_clip_ids, met_threshold)` sorted loudest-first so solo-role probes
    (e.g. `other`) never test exclusively on passages where the real player is resting.
    """
    if not ref_stats_by_clip or max_clips <= 0:
        return [], False
    ranked = sorted(
        ref_stats_by_clip.items(),
        key=lambda kv: (-kv[1].rms_dbfs, kv[0]),
    )
    active = [cid for cid, st in ranked if st.rms_dbfs >= min_rms_dbfs]
    if active:
        return active[:max_clips], True
    return [cid for cid, _ in ranked[:max_clips]], False


def is_drone_vs_reference(
    cand: AudioHealthStats,
    ref: AudioHealthStats | None = None,
    *,
    squeal_threshold_pct: float = 30.0,
) -> tuple[bool, str]:
    """Calibrated drone/collapse/squeal detector comparing candidate stats vs real reference.

    Avoids false-flagging real jam-band grooves (which legitimately sit at top1=14-23%,
    repeat=25%, max_run=6-10 frames, tonal_peak_hi=0-8%) while catching autoregressive
    stalls, dead stems, excess repetition, and drifting high-frequency synth squeals.
    """
    reasons: list[str] = []
    if cand.rms_dbfs < -40.0:
        reasons.append("silent")
    if cand.unique_q0 is not None and cand.top1_q0_pct is not None:
        if ref is not None and ref.unique_q0 is not None and ref.top1_q0_pct is not None:
            top1_lim = max(25.0, ref.top1_q0_pct + 12.0)
            uq0_lim = min(60, max(35, int(round(0.60 * ref.unique_q0))))
            run_lim = (
                max(16, 2 * ref.max_repeat_run) if ref.max_repeat_run is not None else 18
            )
        else:
            top1_lim = 25.0
            uq0_lim = 55
            run_lim = 18

        if cand.top1_q0_pct >= 45.0 or cand.top1_q0_pct >= top1_lim:
            reasons.append(f"top1>={top1_lim:.0f}%")
        if cand.unique_q0 < uq0_lim:
            reasons.append(f"uq0<{uq0_lim}")
        if cand.max_repeat_run is not None and (
            cand.max_repeat_run >= 25 or cand.max_repeat_run >= run_lim
        ):
            reasons.append(f"run>={run_lim}")
    if cand.tonal_peak_hi_pct is not None:
        ref_sq = (
            ref.tonal_peak_hi_pct
            if (ref is not None and ref.tonal_peak_hi_pct is not None)
            else 0.0
        )
        sq_lim = max(squeal_threshold_pct, ref_sq + 20.0)
        if cand.tonal_peak_hi_pct >= sq_lim:
            reasons.append(f"squeal>={sq_lim:.0f}%")
    return (bool(reasons), ",".join(reasons))


@dataclass(frozen=True)
class G2ClipScore:
    """Per-clip G2 guitar-only accompaniment similarity vs. real reference."""

    clip_id: str
    base_sim: float
    candidate_sim: float
    delta: float


@dataclass(frozen=True)
class G2GateResult:
    """Aggregate G2 (guitar-only Goose lock) comparison against `mrt3_base`."""

    model_label: str
    base_mean: float
    candidate_mean: float
    delta: float
    wins: int
    total: int
    passed: bool
    clips: tuple[G2ClipScore, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_label": self.model_label,
            "base_mean": self.base_mean,
            "candidate_mean": self.candidate_mean,
            "delta": self.delta,
            "wins": self.wins,
            "total": self.total,
            "passed": self.passed,
            "clips": [asdict(c) for c in self.clips],
        }


@dataclass(frozen=True)
class G3PromptScore:
    """Per-prompt G3 text-to-audio steerability score and off-prompt contrast margin."""

    prompt: str
    base_sim: float
    candidate_sim: float
    delta: float
    candidate_contrast_margin: float


@dataclass(frozen=True)
class G3GateResult:
    """Aggregate G3 (prompt-knob steerability) non-regression check vs. `mrt3_base`."""

    model_label: str
    base_mean: float
    candidate_mean: float
    delta: float
    max_regression: float
    mean_contrast_margin: float
    passed: bool
    prompts: tuple[G3PromptScore, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_label": self.model_label,
            "base_mean": self.base_mean,
            "candidate_mean": self.candidate_mean,
            "delta": self.delta,
            "max_regression": self.max_regression,
            "mean_contrast_margin": self.mean_contrast_margin,
            "passed": self.passed,
            "prompts": [asdict(p) for p in self.prompts],
        }


def _validate_audio_48k(audio_48k_stereo: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio_48k_stereo, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected 48 kHz stereo audio shape (N, {TARGET_CHANNELS}), got {arr.shape}"
    )
    assert arr.shape[0] > 0, "Audio array cannot be empty."
    assert np.isfinite(arr).all(), "Audio contains NaN or Inf values."
    return arr


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1] between two 1D embedding vectors."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    assert va.shape == vb.shape and va.size > 0, (
        f"Embedding shape mismatch: {va.shape} vs {vb.shape}"
    )
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def compute_audio_health_stats(
    audio_48k_stereo: np.ndarray,
    *,
    raw_q0: np.ndarray | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> AudioHealthStats:
    """Compute RMS dBFS, bass/mid/high spectral band %, and optional RVQ-0 diversity."""
    assert sample_rate == TARGET_SAMPLE_RATE, (
        f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz."
    )
    arr = _validate_audio_48k(audio_48k_stereo)
    level_db = rms_dbfs(arr)
    mono = np.mean(arr.astype(np.float64), axis=1)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / float(sample_rate))
    total = float(np.sum(spec)) + 1e-18

    bass_frac = float(np.sum(spec[freqs < 250.0])) / total
    mid_frac = float(np.sum(spec[(freqs >= 250.0) & (freqs < 2000.0)])) / total
    high_frac = float(np.sum(spec[freqs >= 2000.0])) / total
    bass_pct = 100.0 * bass_frac
    mid_pct = 100.0 * mid_frac
    high_pct = 100.0 * high_frac
    bass_db = float(10.0 * np.log10(bass_frac + 1e-12))
    mid_db = float(10.0 * np.log10(mid_frac + 1e-12))
    high_db = float(10.0 * np.log10(high_frac + 1e-12))

    unique_q0: int | None = None
    top1_q0_pct: float | None = None
    repeat_q0_pct: float | None = None
    max_repeat_run: int | None = None
    if raw_q0 is not None:
        q0 = np.asarray(raw_q0).ravel()
        assert q0.size > 0, "raw_q0 cannot be empty."
        vals, counts = np.unique(q0, return_counts=True)
        unique_q0 = int(vals.size)
        top1_q0_pct = round(100.0 * float(np.max(counts)) / float(q0.size), 2)
        if q0.size >= 2:
            same_prev = q0[1:] == q0[:-1]
            repeat_q0_pct = round(100.0 * float(np.mean(same_prev)), 2)
            max_run = 1
            cur_run = 1
            for is_same in same_prev:
                if bool(is_same):
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    cur_run = 1
            max_repeat_run = int(max_run)
        else:
            repeat_q0_pct = 0.0
            max_repeat_run = 1

    tonal_hi_pct, tonal_hi_hz = compute_tonal_peak_hi(arr, sample_rate=sample_rate)

    return AudioHealthStats(
        rms_dbfs=round(level_db, 2),
        bass_pct=round(bass_pct, 2),
        mid_pct=round(mid_pct, 2),
        high_pct=round(high_pct, 2),
        unique_q0=unique_q0,
        top1_q0_pct=top1_q0_pct,
        bass_db=round(bass_db, 2),
        mid_db=round(mid_db, 2),
        high_db=round(high_db, 2),
        repeat_q0_pct=repeat_q0_pct,
        max_repeat_run=max_repeat_run,
        tonal_peak_hi_pct=tonal_hi_pct,
        tonal_peak_hi_freq_hz=tonal_hi_hz,
    )


def score_g2_guitar_accompaniment(
    *,
    model_label: str,
    reference_accomp_by_clip: Mapping[str, np.ndarray],
    base_accomp_by_clip: Mapping[str, np.ndarray],
    candidate_accomp_by_clip: Mapping[str, np.ndarray],
    embedder: MusicCoCaEmbedderProtocol,
) -> G2GateResult:
    """Score G2 (style-masked, guitar-only accompaniment similarity to real Goose stems)."""
    clip_ids = sorted(reference_accomp_by_clip.keys())
    if not clip_ids:
        raise ValueError("G2 requires at least one held-out clip.")

    clip_scores: list[G2ClipScore] = []
    for cid in clip_ids:
        if cid not in base_accomp_by_clip or cid not in candidate_accomp_by_clip:
            raise KeyError(
                f"Clip '{cid}' missing from base or candidate accompaniment maps."
            )
        ref_emb = embedder.embed_audio_48k(reference_accomp_by_clip[cid])
        base_emb = embedder.embed_audio_48k(base_accomp_by_clip[cid])
        cand_emb = embedder.embed_audio_48k(candidate_accomp_by_clip[cid])

        b_sim = cosine_similarity(base_emb, ref_emb)
        c_sim = cosine_similarity(cand_emb, ref_emb)
        clip_scores.append(
            G2ClipScore(
                clip_id=cid,
                base_sim=round(b_sim, 4),
                candidate_sim=round(c_sim, 4),
                delta=round(c_sim - b_sim, 4),
            )
        )

    base_mean = float(np.mean([c.base_sim for c in clip_scores]))
    cand_mean = float(np.mean([c.candidate_sim for c in clip_scores]))
    wins = sum(1 for c in clip_scores if c.candidate_sim >= c.base_sim)
    return G2GateResult(
        model_label=model_label,
        base_mean=round(base_mean, 4),
        candidate_mean=round(cand_mean, 4),
        delta=round(cand_mean - base_mean, 4),
        wins=wins,
        total=len(clip_scores),
        passed=bool(cand_mean >= base_mean),
        clips=tuple(clip_scores),
    )


def score_g3_prompt_steerability(
    *,
    model_label: str,
    prompts: Sequence[str],
    base_audio_by_prompt: Mapping[str, np.ndarray],
    candidate_audio_by_prompt: Mapping[str, np.ndarray],
    embedder: MusicCoCaEmbedderProtocol,
    max_regression: float = 0.03,
) -> G3GateResult:
    """Score G3 (text-prompt steerability non-regression + cross-prompt contrast margin)."""
    prompt_list = list(prompts)
    if not prompt_list:
        raise ValueError("G3 requires at least one style prompt.")

    text_embs = {p: embedder.embed_text(p) for p in prompt_list}
    cand_audio_embs: dict[str, np.ndarray] = {}
    base_audio_embs: dict[str, np.ndarray] = {}
    for p in prompt_list:
        if p not in base_audio_by_prompt or p not in candidate_audio_by_prompt:
            raise KeyError(f"Prompt '{p}' missing from base or candidate audio maps.")
        base_audio_embs[p] = embedder.embed_audio_48k(base_audio_by_prompt[p])
        cand_audio_embs[p] = embedder.embed_audio_48k(candidate_audio_by_prompt[p])

    prompt_scores: list[G3PromptScore] = []
    for p in prompt_list:
        b_sim = cosine_similarity(base_audio_embs[p], text_embs[p])
        c_sim = cosine_similarity(cand_audio_embs[p], text_embs[p])
        others = [
            cosine_similarity(cand_audio_embs[p], text_embs[q])
            for q in prompt_list
            if q != p
        ]
        margin = c_sim - float(np.mean(others)) if others else 0.0
        prompt_scores.append(
            G3PromptScore(
                prompt=p,
                base_sim=round(b_sim, 4),
                candidate_sim=round(c_sim, 4),
                delta=round(c_sim - b_sim, 4),
                candidate_contrast_margin=round(margin, 4),
            )
        )

    base_mean = float(np.mean([s.base_sim for s in prompt_scores]))
    cand_mean = float(np.mean([s.candidate_sim for s in prompt_scores]))
    mean_margin = float(np.mean([s.candidate_contrast_margin for s in prompt_scores]))
    return G3GateResult(
        model_label=model_label,
        base_mean=round(base_mean, 4),
        candidate_mean=round(cand_mean, 4),
        delta=round(cand_mean - base_mean, 4),
        max_regression=float(max_regression),
        mean_contrast_margin=round(mean_margin, 4),
        passed=bool(cand_mean >= base_mean - max_regression),
        prompts=tuple(prompt_scores),
    )
