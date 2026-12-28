#!/usr/bin/env python3
"""Local Apple Silicon MLX benchmark suite (zero cloud GPU cost).

Runs three focused, resumable evaluations comparing Stock MRT3 (`mrt3_base`) against
Stage A+ Depth r=64 (`mrt3_goose_stageAplus_depth_r64_s3200_b8`) under real Hello A2A
8-bit MLX inference:

  Part 1 (45s Onset-Lock & Knob/Coherence Sweep):
    8 held-out non-training songs (45.0s each) with an active style prompt. Compares
    Real Band ceiling, Stock MRT3 default, Stage A+ default, Stage A+ Coherence 80%
    (`dad_alpha=0.96`), Stage A+ Input 60% (`cfg_audio=1.2`), and Coherence 80% + Input 60%.
    Measures 45s onsets-only following lock (both full 45s and warm 15-45s), full DSP
    health, and early-vs-late drift.

  Part 2 (Styled vs. Unstyled Solo-Role Audit):
    Exact 4 Gate 4 active-keys/active-drums clips (15.0s x 2 seeds = 8 renders/arm) across
    `other` and `drums` for BOTH Stock MRT3 and Stage A+ Depth under three conditions:
      - `styled_a2a`: active style prompt + cfg=(1.4, 0.6, 3.6) (real Hello A2A usage)
      - `masked_cfg14`: style=None + cfg=(1.4, 0.6, 3.6) (exact Gate 4 probe)
      - `masked_cfg00`: style=None + cfg=(0.0, 0.6, 3.6) (clean unstyled)
    Resolves whether solo-`other` squeals and silent solo-`drums` are a probe artifact or
    a fine-tune regression relative to Stock MRT3.

  Part 3 (Quiet vs. Peak Prompt Lift Test):
    4 held-out 25.0s guitar clips driven by identical guitar input while swapping real
    guitar-free Goose `Accomp Only` 10s audio prompts (`quiet` vs `peak` pairs, including
    a same-song pair) across Stock MRT3 and Stage A+ Depth. Measures whether prompt
    switching reliably lifts output RMS, midrange/high energy, spectral centroid, and
    onset flux/density.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import stft

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    read_audio_stereo_48k,
    write_pcm_48k,
)
from mrt3_goose.export.following_metrics import (
    FRAME_HOP_SAMPLES,
    score_following_lock,
)
from mrt3_goose.export.musiccoca_gates import (
    AudioHealthStats,
    compute_audio_health_stats,
    is_drone_vs_reference,
)

logger = logging.getLogger(__name__)

DEFAULT_TEXT_PROMPT = "jam band funk rock live electric guitar groove"

_SLICE_ROOT = "data/stageA_prep/flac_slices"

# 8 strictly held-out non-training songs (exact lossless stem dirs + start offset in sec)
HELDOUT_8_SPECS: tuple[tuple[str, str, float], ...] = (
    ("rockdale", f"{_SLICE_ROOT}/raw_flac_stagea__2023_03_24_01_rockdale__s001", 60.0),
    ("creatures", f"{_SLICE_ROOT}/raw_flac_stagea__2023_10_27_04_creatures__s001", 10.0),
    ("elizabeth", f"{_SLICE_ROOT}/raw_flac_stagea__2023_06_21_04_elizabeth__s001", 0.0),
    ("jive_lee", f"{_SLICE_ROOT}/raw_flac_stagea__2023_06_27_06_jive_lee__s001", 0.0),
    ("so_ready", f"{_SLICE_ROOT}/raw_flac_stagea__2023_07_01_07_so_ready__s001", 25.0),
    ("butter_rum", f"{_SLICE_ROOT}/raw_flac_stagea__2023_11_18_02_butter_rum__s001", 0.0),
    (
        "factory_fiction",
        f"{_SLICE_ROOT}/raw_flac_stagea__2023_10_06_goose_2023_10_06_red_rocks_amphitheatre_morrison_co_13_factory_fiction__s001",
        0.0,
    ),
    ("arrow", f"{_SLICE_ROOT}/raw_flac_stagea__2023_03_26_13_arrow__s001", 0.0),
)

# Exact 4 active-keys / active-drums held-out clips used in Gate 4 (0.0s -> 15.0s)
ROLE_4_SPECS: tuple[tuple[str, str, float], ...] = (
    ("madhuvan__s001", f"{_SLICE_ROOT}/raw_flac_stagea__2023_04_01_07_madhuvan__s001", 0.0),
    ("so_ready__s002", f"{_SLICE_ROOT}/raw_flac_stagea__2023_07_01_07_so_ready__s002", 0.0),
    ("elizabeth__s003", f"{_SLICE_ROOT}/raw_flac_stagea__2023_06_21_04_elizabeth__s003", 0.0),
    ("all_i_need__s004", f"{_SLICE_ROOT}/raw_flac_stagea__2023_03_26_01_all_i_need__s004", 0.0),
)

# Real guitar-free Goose `Accomp Only` 10.0s prompt pairs from Prompt Roulette index
PROMPT_LIFT_SPECS: tuple[tuple[str, str, str, str, float], ...] = (
    # (prompt_id, pair_name, level, slice_dir, start_sec)
    (
        "pair1_quiet_lead_the_way",
        "pair1_ltw_vs_redbird",
        "quiet",
        "data/stageA_prep/flac_slices/raw_flac_stagea__2023_06_30_04_lead_the_way__s002",
        38.8,
    ),
    (
        "pair1_peak_red_bird",
        "pair1_ltw_vs_redbird",
        "peak",
        "data/stageA_prep/flac_slices/raw_flac_stagea__2023_04_01_09_red_bird__s003",
        162.9,
    ),
    (
        "pair2_quiet_feel_it_now",
        "pair2_same_song_fin",
        "quiet",
        "data/stageA_prep/flac_slices/raw_flac_stagea__2023_04_22_13_feel_it_now__s003",
        63.1,
    ),
    (
        "pair2_peak_feel_it_now",
        "pair2_same_song_fin",
        "peak",
        "data/stageA_prep/flac_slices/raw_flac_stagea__2023_04_22_13_feel_it_now__s003",
        100.6,
    ),
)

LIFT_CLIP_IDS: tuple[str, ...] = ("rockdale", "elizabeth", "so_ready", "arrow")


def _load_stem_window(
    slice_dir: Path,
    stem_names: tuple[str, ...],
    start_sec: float,
    dur_sec: float,
) -> np.ndarray:
    """Load and sum 48 kHz stereo stems over `[start_sec, start_sec + dur_sec)`."""
    n_start = int(round(start_sec * TARGET_SAMPLE_RATE))
    n_len = int(round(dur_sec * TARGET_SAMPLE_RATE))
    acc: np.ndarray | None = None
    for sname in stem_names:
        p = slice_dir / f"{sname}.flac"
        if not p.exists():
            p = slice_dir / f"{sname}.wav"
        arr, sr = read_audio_stereo_48k(p)
        assert sr == TARGET_SAMPLE_RATE
        assert arr.shape[0] >= n_start + n_len, (
            f"{p} too short ({arr.shape[0] / sr:.2f}s) for [{start_sec}, {start_sec + dur_sec}]"
        )
        seg = arr[n_start : n_start + n_len].astype(np.float64)
        acc = seg if acc is None else acc + seg
    assert acc is not None
    peak = float(np.max(np.abs(acc)))
    if peak > 0.99:
        acc = acc * (0.99 / peak)
    return np.ascontiguousarray(acc, dtype=np.float32)


def _compute_intensity_features(audio_48k: np.ndarray) -> dict[str, float]:
    """Compute loudness, spectral brightness, and rhythmic onset intensity metrics."""
    x64 = audio_48k.astype(np.float64)
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(x64 * x64)) + 1e-12))
    peak_db = float(20.0 * np.log10(np.max(np.abs(x64)) + 1e-12))
    mono = np.mean(x64, axis=1)

    # Full-clip spectral bands & centroid via STFT
    freqs, _, z = stft(
        mono,
        fs=TARGET_SAMPLE_RATE,
        window="hann",
        nperseg=4096,
        noverlap=4096 - FRAME_HOP_SAMPLES,
        boundary=None,
        padded=False,
    )
    mag = np.abs(z).astype(np.float64)
    pow_ft = mag * mag
    pow_f = np.sum(pow_ft, axis=1)
    tot = float(np.sum(pow_f)) + 1e-12
    sub_pct = float(100.0 * np.sum(pow_f[freqs < 250.0]) / tot)
    mid_pct = float(100.0 * np.sum(pow_f[(freqs >= 250.0) & (freqs < 4000.0)]) / tot)
    hi_pct = float(100.0 * np.sum(pow_f[freqs >= 4000.0]) / tot)
    mid_db = rms_db + float(10.0 * np.log10(mid_pct / 100.0 + 1e-12))
    hi_db = rms_db + float(10.0 * np.log10(hi_pct / 100.0 + 1e-12))

    # Active-frame weighted spectral centroid (Hz)
    mag_sum_t = np.sum(mag, axis=0)
    active = mag_sum_t > 1e-6
    if np.any(active):
        centroid_t = (freqs @ mag[:, active]) / mag_sum_t[active]
        centroid_hz = float(np.mean(centroid_t))
    else:
        centroid_hz = 0.0

    # Positive log-spectral flux (100 - 8000 Hz): rhythmic onset intensity
    o_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    log_mag = np.log1p(100.0 * mag[o_mask, :])
    if log_mag.shape[1] >= 2:
        flux = np.mean(np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1]), axis=0)
        flux_mean = float(np.mean(flux))
        flux_p90 = float(np.percentile(flux, 90))
        # Onset rate: local peaks above 1.5x median flux (per second, at 25 Hz)
        thresh = max(0.02, 1.5 * float(np.median(flux)))
        peaks = (flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > thresh)
        onset_rate_hz = float(np.sum(peaks) / max(1e-6, len(flux) / 25.0))
    else:
        flux_mean = flux_p90 = onset_rate_hz = 0.0

    return {
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "mid_250_4k_db": round(mid_db, 2),
        "hi_4k_plus_db": round(hi_db, 2),
        "sub_pct": round(sub_pct, 1),
        "mid_pct": round(mid_pct, 1),
        "hi_pct": round(hi_pct, 1),
        "centroid_hz": round(centroid_hz, 1),
        "onset_flux_mean": round(flux_mean, 4),
        "onset_flux_p90": round(flux_p90, 4),
        "onset_rate_hz": round(onset_rate_hz, 2),
    }


class MlxfnBenchRunner:
    """Caches MLX models, pre-encoded guitar token streams, and style embeddings."""

    def __init__(self, magenta_home: Path | None = None) -> None:
        self.magenta_home = magenta_home
        self._systems: dict[tuple[str, float], Any] = {}
        self._encoded_cache: dict[str, np.ndarray] = {}
        self._style_cache: dict[tuple[str, str], Any] = {}

    def get_system(self, mlxfn_name: str, dad_alpha: float) -> Any:
        key = (mlxfn_name, round(float(dad_alpha), 4))
        if key not in self._systems:
            from magenta_rt import MagentaRTA2AMlxfn
            from magenta_rt import paths as mrt_paths

            if self.magenta_home is not None:
                mrt_paths.set_magenta_home(self.magenta_home)

            logger.info("Loading MLX model %s (dad_alpha=%.2f)...", mlxfn_name, dad_alpha)
            self._systems[key] = MagentaRTA2AMlxfn(
                size="mrt3_base",
                mlxfn_name=mlxfn_name,
                temperature=1.0,
                top_k=30,
                dad_alpha=float(dad_alpha),
                cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
            )
        return self._systems[key]

    def encode_guitar_tokens(
        self, clip_key: str, guitar_48k: np.ndarray, any_mrt: Any
    ) -> np.ndarray:
        if clip_key not in self._encoded_cache:
            from magenta_rt import audio as mrt_audio
            from magenta_rt.mlx.system import A2AStreamState

            wf = mrt_audio.Waveform(
                np.ascontiguousarray(guitar_48k, dtype=np.float32), TARGET_SAMPLE_RATE
            )
            st = A2AStreamState(model_state=list(any_mrt._initial_state))
            toks = any_mrt._encode_stream(wf, st)
            assert toks.ndim == 2 and toks.shape[1] == 8, toks.shape
            self._encoded_cache[clip_key] = toks
        return self._encoded_cache[clip_key]

    def get_style(
        self,
        style_key: str,
        mrt: Any,
        *,
        text: str | None = None,
        audio_48k: np.ndarray | None = None,
    ) -> Any:
        cache_key = (mrt.metadata.get("signature_cond_size", "21"), style_key)
        if cache_key not in self._style_cache:
            from magenta_rt import audio as mrt_audio

            if audio_48k is not None:
                wf = mrt_audio.Waveform(
                    np.ascontiguousarray(audio_48k, dtype=np.float32), TARGET_SAMPLE_RATE
                )
                self._style_cache[cache_key] = mrt.embed_style(wf)
            elif text is not None:
                self._style_cache[cache_key] = mrt.embed_style(text, use_mapper=False)
            else:
                self._style_cache[cache_key] = None
        return self._style_cache[cache_key]

    def render_with_tokens(
        self,
        *,
        mlxfn_name: str,
        dad_alpha: float,
        guitar_tokens: np.ndarray,
        style: Any,
        role: str,
        cfg_scales: dict[str, float],
        seed: int,
        style_rvq_levels: int = 4,
        out_wav_path: Path,
        out_q0_path: Path,
        overwrite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        """Generate 48 kHz stereo audio + raw RVQ-0 token stream with disk caching."""
        if not overwrite and out_wav_path.exists() and out_q0_path.exists():
            wav, sr = read_audio_stereo_48k(out_wav_path)
            assert sr == TARGET_SAMPLE_RATE
            q0 = np.load(out_q0_path).astype(np.int32)
            return wav, q0, True, 0.0

        import mlx.core as mx
        from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES

        from mrt3_goose.export.mlx_bench_core import seed_initial_state

        mrt = self.get_system(mlxfn_name, dad_alpha)
        assert mrt._output_tokens, f"{mlxfn_name} was exported without output_tokens=true"

        state, _ = seed_initial_state(mrt._initial_state, seed=int(seed), batch_size=1)
        conditioning = {
            MUSICCOCA.key: mrt._style_tokens(style, style_rvq_levels),
            ROLE.key: [ROLE_NAMES.index(role)],
        }

        audio_frames: list[np.ndarray] = []
        q0_tokens: list[int] = []
        t0 = time.perf_counter()
        for t_idx in range(guitar_tokens.shape[0]):
            conditioning[INPUT_SPECTROSTREAM.key] = [int(v) for v in guitar_tokens[t_idx, :8]]
            args = mrt._build_mlxfn_args(conditioning, cfg_scales, 1.0, 30)
            outputs = mrt._fn(args + state)
            mx.eval(outputs)
            audio_frames.append(np.array(outputs[0]))  # (1, 2, 1920) int16
            tok_flat = np.array(outputs[1]).reshape(-1)
            q0_tokens.append(int(tok_flat[0]))
            state = list(outputs[mrt._num_extra_outputs :])
        elapsed = time.perf_counter() - t0

        samples = np.concatenate(audio_frames, axis=-1)[0].T  # (samples, 2)
        wav = np.ascontiguousarray(samples.astype(np.float32) / 32768.0, dtype=np.float32)
        q0 = np.asarray(q0_tokens, dtype=np.int32)
        assert wav.ndim == 2 and wav.shape[1] == TARGET_CHANNELS
        assert int(q0.min()) >= 0 and int(q0.max()) < 1024, (
            f"Unexpected raw_q0 range [{q0.min()}, {q0.max()}] — expected [0, 1023]."
        )

        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        out_q0_path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_48k(out_wav_path, wav, subtype="PCM_16")
        np.save(out_q0_path, q0)
        return wav, q0, False, elapsed


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class Part1Arm:
    label: str
    mlxfn_name: str
    cfg_audio: float
    dad_alpha: float


def run_part1(
    runner: MlxfnBenchRunner,
    out_dir: Path,
    *,
    stock_model: str,
    candidate_model: str,
    seconds: float = 45.0,
    seed: int = 42,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Part 1: 45-second onset-lock & knob/coherence sweep on 8 held-out songs."""
    arms = [
        Part1Arm("Stock_def", stock_model, 0.6, 1.00),
        Part1Arm("StageAPlus_def", candidate_model, 0.6, 1.00),
        Part1Arm("StageAPlus_coh80", candidate_model, 0.6, 0.96),
        Part1Arm("StageAPlus_in12", candidate_model, 1.2, 1.00),
        Part1Arm("StageAPlus_coh80_in12", candidate_model, 1.2, 0.96),
    ]
    if dry_run:
        logger.info(
            "DRY-RUN Part 1: %d arms x %d clips (%.1fs each) = %d renders",
            len(arms),
            len(HELDOUT_8_SPECS),
            seconds,
            len(arms) * len(HELDOUT_8_SPECS),
        )
        return {"dry_run": True, "planned_renders": len(arms) * len(HELDOUT_8_SPECS)}

    part_dir = out_dir / "part1_45s_following"
    guitar_by_clip: dict[str, np.ndarray] = {}
    real_band_by_clip: dict[str, np.ndarray] = {}
    real_ref_health: dict[str, AudioHealthStats] = {}

    for cid, sdir_str, start_sec in HELDOUT_8_SPECS:
        sdir = Path(sdir_str)
        guitar_by_clip[cid] = _load_stem_window(sdir, ("guitar",), start_sec, seconds)
        real_band = _load_stem_window(sdir, ("bass", "drums", "other"), start_sec, seconds)
        real_band_by_clip[cid] = real_band
        real_ref_health[cid] = compute_audio_health_stats(real_band)

    # Real-band ceiling (0-frame delay since stems are sample-aligned)
    real_full = score_following_lock(
        guitar_by_clip, real_band_by_clip, accomp_delay_frames=0, max_lag_frames=5
    )
    warm_s0 = int(15.0 * TARGET_SAMPLE_RATE)
    real_warm = score_following_lock(
        {k: v[warm_s0:] for k, v in guitar_by_clip.items()},
        {k: v[warm_s0:] for k, v in real_band_by_clip.items()},
        accomp_delay_frames=0,
        max_lag_frames=5,
        skip_start_frames=0,
    )
    logger.info("Part 1 REAL BAND (45s): %s", real_full.summary_str())
    logger.info("Part 1 REAL BAND (warm 15-45s): %s", real_warm.summary_str())

    # Pre-encode guitar tokens once using first loaded system
    first_mrt = runner.get_system(arms[0].mlxfn_name, arms[0].dad_alpha)
    style_emb = runner.get_style("default_text", first_mrt, text=DEFAULT_TEXT_PROMPT)
    guitar_tokens: dict[str, np.ndarray] = {
        cid: runner.encode_guitar_tokens(f"p1_{cid}_{seconds}", gw, first_mrt)
        for cid, gw in guitar_by_clip.items()
    }

    arm_reports: dict[str, Any] = {
        "REAL_BAND": {
            "following_full_45s": real_full.to_dict(),
            "following_warm_15_45s": real_warm.to_dict(),
            "mean_rms_dbfs": round(
                float(np.mean([st.rms_dbfs for st in real_ref_health.values()])), 2
            ),
        }
    }

    for arm in arms:
        accomp_by_clip: dict[str, np.ndarray] = {}
        clip_health: dict[str, Any] = {}
        drone_flags = 0
        squeal_flags = 0
        total_sec = 0.0
        for cid, _, _ in HELDOUT_8_SPECS:
            wav_p = part_dir / "wavs" / f"{arm.label}__{cid}__s{seed}.wav"
            q0_p = part_dir / "q0" / f"{arm.label}__{cid}__s{seed}.npy"
            wav, q0, skipped, el = runner.render_with_tokens(
                mlxfn_name=arm.mlxfn_name,
                dad_alpha=arm.dad_alpha,
                guitar_tokens=guitar_tokens[cid],
                style=style_emb,
                role="bass+drums+other",
                cfg_scales={"musiccoca": 1.4, "audio": arm.cfg_audio, "role": 3.6},
                seed=seed,
                style_rvq_levels=4,
                out_wav_path=wav_p,
                out_q0_path=q0_p,
                overwrite=overwrite,
            )
            total_sec += el
            accomp_by_clip[cid] = wav
            st = compute_audio_health_stats(wav, raw_q0=q0)
            is_dr, reason = is_drone_vs_reference(st, real_ref_health[cid])
            if is_dr:
                drone_flags += 1
            if "squeal" in reason:
                squeal_flags += 1

            # Early (0-20s) vs Late (25-45s) drift check
            st_e = compute_audio_health_stats(wav[: 20 * TARGET_SAMPLE_RATE], raw_q0=q0[:500])
            st_l = compute_audio_health_stats(wav[25 * TARGET_SAMPLE_RATE :], raw_q0=q0[625:])
            intens = _compute_intensity_features(wav)
            clip_health[cid] = {
                **st.to_dict(),
                "drone_flagged": is_dr,
                "drone_reason": reason,
                "early_uq0": st_e.unique_q0,
                "late_uq0": st_l.unique_q0,
                "early_top1": st_e.top1_q0_pct,
                "late_top1": st_l.top1_q0_pct,
                "mid_250_4k_db": intens["mid_250_4k_db"],
                "peak_dbfs": intens["peak_dbfs"],
                "skipped": skipped,
            }
            tag = "SKIP" if skipped else f"{el:.1f}s"
            dr_str = f" [DRONE:{reason}]" if is_dr else ""
            logger.info(
                "[P1] %-21s %-15s (%s) | %s%s",
                arm.label,
                cid,
                tag,
                st.summary_str(),
                dr_str,
            )

        fl_full = score_following_lock(
            guitar_by_clip, accomp_by_clip, accomp_delay_frames=7, max_lag_frames=5
        )
        # Warm 15-45s: align accomp by 7 frames (13,440 samples) before slicing 15s-45s
        d_samp = 7 * FRAME_HOP_SAMPLES
        warm_g = {k: v[warm_s0:] for k, v in guitar_by_clip.items()}
        warm_a = {}
        for k, a in accomp_by_clip.items():
            a_pad = np.concatenate(
                [np.zeros((d_samp, TARGET_CHANNELS), dtype=np.float32), a], axis=0
            )[: guitar_by_clip[k].shape[0]]
            warm_a[k] = a_pad[warm_s0:]
        fl_warm = score_following_lock(
            warm_g, warm_a, accomp_delay_frames=0, max_lag_frames=5, skip_start_frames=0
        )

        arm_reports[arm.label] = {
            "config": asdict(arm),
            "render_sec": round(total_sec, 1),
            "following_full_45s": fl_full.to_dict(),
            "following_warm_15_45s": fl_warm.to_dict(),
            "drone_flags": drone_flags,
            "squeal_flags": squeal_flags,
            "mean_rms_dbfs": round(
                float(np.mean([v["rms_dbfs"] for v in clip_health.values()])), 2
            ),
            "mean_mid_250_4k_db": round(
                float(np.mean([v["mid_250_4k_db"] for v in clip_health.values()])), 2
            ),
            "mean_peak_dbfs": round(
                float(np.mean([v["peak_dbfs"] for v in clip_health.values()])), 2
            ),
            "clips": clip_health,
        }
        logger.info(
            "==> [P1 SUMMARY] %-21s | full45s: %s | warm15-45s: %s | drones=%d/8",
            arm.label,
            fl_full.summary_str(),
            fl_warm.summary_str(),
            drone_flags,
        )

    out_payload = {
        "seconds": seconds,
        "seed": seed,
        "prompt": DEFAULT_TEXT_PROMPT,
        "arms": arm_reports,
    }
    _atomic_write_json(part_dir / "part1_report.json", out_payload)
    return out_payload


def run_part2(
    runner: MlxfnBenchRunner,
    out_dir: Path,
    *,
    stock_model: str,
    candidate_model: str,
    seconds: float = 15.0,
    seeds: tuple[int, ...] = (42, 1337),
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Part 2: Styled vs. unstyled solo-role audit (Stock MRT3 vs Stage A+ Depth)."""
    models = [("Stock", stock_model), ("StageAPlus", candidate_model)]
    conditions = [
        ("styled_a2a", True, {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}),
        ("masked_cfg14", False, {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}),
        ("masked_cfg00", False, {"musiccoca": 0.0, "audio": 0.6, "role": 3.6}),
    ]
    roles = ("other", "drums")
    planned = len(models) * len(conditions) * len(roles) * len(ROLE_4_SPECS) * len(seeds)
    if dry_run:
        logger.info("DRY-RUN Part 2: %d renders (%.1fs each)", planned, seconds)
        return {"dry_run": True, "planned_renders": planned}

    part_dir = out_dir / "part2_solo_roles"
    guitar_by_clip: dict[str, np.ndarray] = {}
    ref_stats: dict[str, dict[str, AudioHealthStats]] = {"other": {}, "drums": {}}
    for cid, sdir_str, start_sec in ROLE_4_SPECS:
        sdir = Path(sdir_str)
        guitar_by_clip[cid] = _load_stem_window(sdir, ("guitar",), start_sec, seconds)
        for role in roles:
            ref_wav = _load_stem_window(sdir, (role,), start_sec, seconds)
            ref_stats[role][cid] = compute_audio_health_stats(ref_wav)

    first_mrt = runner.get_system(stock_model, 1.0)
    style_emb = runner.get_style("default_text", first_mrt, text=DEFAULT_TEXT_PROMPT)
    guitar_tokens = {
        cid: runner.encode_guitar_tokens(f"p2_{cid}_{seconds}", gw, first_mrt)
        for cid, gw in guitar_by_clip.items()
    }

    summary_table: dict[str, Any] = {}
    details: dict[str, Any] = {}

    for m_label, m_name in models:
        for cond_label, use_style, cfg in conditions:
            arm_key = f"{m_label}__{cond_label}"
            summary_table[arm_key] = {}
            details[arm_key] = {}
            for role in roles:
                flagged = 0
                squeal_cnt = 0
                silent_cnt = 0
                sq_vals: list[float] = []
                rms_vals: list[float] = []
                uq0_vals: list[int] = []
                role_items: dict[str, Any] = {}
                for cid, _, _ in ROLE_4_SPECS:
                    for seed in seeds:
                        rkey = f"{cid}__s{seed}"
                        wav_p = part_dir / "wavs" / f"{arm_key}__{role}__{rkey}.wav"
                        q0_p = part_dir / "q0" / f"{arm_key}__{role}__{rkey}.npy"
                        wav, q0, skipped, el = runner.render_with_tokens(
                            mlxfn_name=m_name,
                            dad_alpha=1.0,
                            guitar_tokens=guitar_tokens[cid],
                            style=style_emb if use_style else None,
                            role=role,
                            cfg_scales=cfg,
                            seed=seed,
                            style_rvq_levels=4,
                            out_wav_path=wav_p,
                            out_q0_path=q0_p,
                            overwrite=overwrite,
                        )
                        st = compute_audio_health_stats(wav, raw_q0=q0)
                        is_dr, reason = is_drone_vs_reference(st, ref_stats[role][cid])
                        if is_dr:
                            flagged += 1
                        if "squeal" in reason:
                            squeal_cnt += 1
                        if "silent" in reason:
                            silent_cnt += 1
                        if st.tonal_peak_hi_pct is not None:
                            sq_vals.append(st.tonal_peak_hi_pct)
                        rms_vals.append(st.rms_dbfs)
                        if st.unique_q0 is not None:
                            uq0_vals.append(st.unique_q0)
                        role_items[rkey] = {
                            **st.to_dict(),
                            "drone_flagged": is_dr,
                            "drone_reason": reason,
                        }
                        dr_str = f" [FLAG:{reason}]" if is_dr else ""
                        logger.info(
                            "[P2] %-24s %-5s %-22s | %s%s",
                            arm_key,
                            role,
                            rkey,
                            st.summary_str(),
                            dr_str,
                        )

                total_n = len(ROLE_4_SPECS) * len(seeds)
                summary_table[arm_key][role] = {
                    "total": total_n,
                    "flagged": flagged,
                    "squeal_flagged": squeal_cnt,
                    "silent_flagged": silent_cnt,
                    "sq_over_25_cnt": sum(1 for v in sq_vals if v > 25.0),
                    "mean_tonal_peak_hi_pct": round(float(np.mean(sq_vals)), 2),
                    "mean_rms_dbfs": round(float(np.mean(rms_vals)), 2),
                    "min_rms_dbfs": round(float(np.min(rms_vals)), 2),
                    "min_unique_q0": int(min(uq0_vals)) if uq0_vals else None,
                }
                details[arm_key][role] = role_items
                logger.info(
                    "==> [P2 SUMMARY] %-24s %-5s | flagged=%d/%d squeal=%d/%d (sq>25=%d) "
                    "silent=%d/%d mean_sq=%.1f%% min_rms=%.1fdB min_uq0=%s",
                    arm_key,
                    role,
                    flagged,
                    total_n,
                    squeal_cnt,
                    total_n,
                    summary_table[arm_key][role]["sq_over_25_cnt"],
                    silent_cnt,
                    total_n,
                    summary_table[arm_key][role]["mean_tonal_peak_hi_pct"],
                    summary_table[arm_key][role]["min_rms_dbfs"],
                    summary_table[arm_key][role]["min_unique_q0"],
                )

    out_payload = {
        "seconds": seconds,
        "seeds": list(seeds),
        "reference_stats": {
            role: {cid: st.to_dict() for cid, st in d.items()} for role, d in ref_stats.items()
        },
        "summary": summary_table,
        "details": details,
    }
    _atomic_write_json(part_dir / "part2_report.json", out_payload)
    return out_payload


def run_part3(
    runner: MlxfnBenchRunner,
    out_dir: Path,
    *,
    stock_model: str,
    candidate_model: str,
    seconds: float = 25.0,
    seed: int = 42,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Part 3: Quiet vs. Peak Goose `Accomp Only` prompt lift test on identical guitar."""
    models = [("Stock", stock_model), ("StageAPlus", candidate_model)]
    planned = len(models) * len(PROMPT_LIFT_SPECS) * len(LIFT_CLIP_IDS)
    if dry_run:
        logger.info("DRY-RUN Part 3: %d renders (%.1fs each)", planned, seconds)
        return {"dry_run": True, "planned_renders": planned}

    part_dir = out_dir / "part3_prompt_lift"
    spec_map = {cid: (sdir, s0) for cid, sdir, s0 in HELDOUT_8_SPECS}
    guitar_by_clip = {
        cid: _load_stem_window(Path(spec_map[cid][0]), ("guitar",), spec_map[cid][1], seconds)
        for cid in LIFT_CLIP_IDS
    }

    first_mrt = runner.get_system(stock_model, 1.0)
    guitar_tokens = {
        cid: runner.encode_guitar_tokens(f"p3_{cid}_{seconds}", gw, first_mrt)
        for cid, gw in guitar_by_clip.items()
    }

    # Build & save the exact 10s guitar-free Accomp Only prompts and measure their own intensity
    prompt_embs: dict[str, Any] = {}
    prompt_meta: dict[str, Any] = {}
    for pid, pair_name, level, sdir_str, start_sec in PROMPT_LIFT_SPECS:
        pwav = _load_stem_window(Path(sdir_str), ("bass", "drums", "other"), start_sec, 10.0)
        p_out = part_dir / "prompts" / f"{pid}.wav"
        p_out.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_48k(p_out, pwav, subtype="PCM_16")
        prompt_embs[pid] = runner.get_style(pid, first_mrt, audio_48k=pwav)
        prompt_meta[pid] = {
            "pair": pair_name,
            "level": level,
            "source_slice": Path(sdir_str).name,
            "start_sec": start_sec,
            "prompt_intensity": _compute_intensity_features(pwav),
        }
        logger.info(
            "[P3 PROMPT] %-26s | rms=%.1fdB mid=%.1fdB hi=%.1fdB cent=%.0fHz flux=%.4f",
            pid,
            prompt_meta[pid]["prompt_intensity"]["rms_dbfs"],
            prompt_meta[pid]["prompt_intensity"]["mid_250_4k_db"],
            prompt_meta[pid]["prompt_intensity"]["hi_4k_plus_db"],
            prompt_meta[pid]["prompt_intensity"]["centroid_hz"],
            prompt_meta[pid]["prompt_intensity"]["onset_flux_mean"],
        )

    results_by_model: dict[str, Any] = {}
    for m_label, m_name in models:
        per_prompt: dict[str, dict[str, Any]] = {}
        for pid, _, _, _, _ in PROMPT_LIFT_SPECS:
            per_prompt[pid] = {}
            for cid in LIFT_CLIP_IDS:
                wav_p = part_dir / "wavs" / f"{m_label}__{pid}__{cid}__s{seed}.wav"
                q0_p = part_dir / "q0" / f"{m_label}__{pid}__{cid}__s{seed}.npy"
                wav, q0, skipped, el = runner.render_with_tokens(
                    mlxfn_name=m_name,
                    dad_alpha=1.0,
                    guitar_tokens=guitar_tokens[cid],
                    style=prompt_embs[pid],
                    role="bass+drums+other",
                    cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
                    seed=seed,
                    style_rvq_levels=4,
                    out_wav_path=wav_p,
                    out_q0_path=q0_p,
                    overwrite=overwrite,
                )
                intens = _compute_intensity_features(wav)
                st = compute_audio_health_stats(wav, raw_q0=q0)
                per_prompt[pid][cid] = {
                    **intens,
                    "unique_q0": st.unique_q0,
                    "top1_q0_pct": st.top1_q0_pct,
                }
                logger.info(
                    "[P3] %-10s %-26s %-10s | rms=%5.1fdB mid=%5.1fdB hi=%5.1fdB "
                    "cent=%4.0fHz flux=%.4f onsets=%.2f/s",
                    m_label,
                    pid,
                    cid,
                    intens["rms_dbfs"],
                    intens["mid_250_4k_db"],
                    intens["hi_4k_plus_db"],
                    intens["centroid_hz"],
                    intens["onset_flux_mean"],
                    intens["onset_rate_hz"],
                )

        # Pairwise Peak minus Quiet deltas
        pair_deltas: dict[str, Any] = {}
        pairs = [
            ("pair1_ltw_vs_redbird", "pair1_quiet_lead_the_way", "pair1_peak_red_bird"),
            ("pair2_same_song_fin", "pair2_quiet_feel_it_now", "pair2_peak_feel_it_now"),
        ]
        metrics_keys = (
            "rms_dbfs",
            "mid_250_4k_db",
            "hi_4k_plus_db",
            "centroid_hz",
            "onset_flux_mean",
            "onset_rate_hz",
        )
        for pair_name, q_id, p_id in pairs:
            q_means = {
                k: round(float(np.mean([per_prompt[q_id][c][k] for c in LIFT_CLIP_IDS])), 4)
                for k in metrics_keys
            }
            p_means = {
                k: round(float(np.mean([per_prompt[p_id][c][k] for c in LIFT_CLIP_IDS])), 4)
                for k in metrics_keys
            }
            deltas = {k: round(p_means[k] - q_means[k], 4) for k in metrics_keys}
            rms_wins = sum(
                1
                for c in LIFT_CLIP_IDS
                if per_prompt[p_id][c]["rms_dbfs"] > per_prompt[q_id][c]["rms_dbfs"]
            )
            mid_wins = sum(
                1
                for c in LIFT_CLIP_IDS
                if per_prompt[p_id][c]["mid_250_4k_db"] > per_prompt[q_id][c]["mid_250_4k_db"]
            )
            flux_wins = sum(
                1
                for c in LIFT_CLIP_IDS
                if per_prompt[p_id][c]["onset_flux_mean"] > per_prompt[q_id][c]["onset_flux_mean"]
            )
            pair_deltas[pair_name] = {
                "quiet_mean": q_means,
                "peak_mean": p_means,
                "peak_minus_quiet": deltas,
                "wins_out_of_4": {"rms": rms_wins, "mid_db": mid_wins, "onset_flux": flux_wins},
            }
            logger.info(
                "==> [P3 LIFT] %-10s %-20s | dRMS=%+.2fdB (%d/4) dMid=%+.2fdB (%d/4) "
                "dHi=%+.2fdB dCent=%+.0fHz dFlux=%+.4f (%d/4)",
                m_label,
                pair_name,
                deltas["rms_dbfs"],
                rms_wins,
                deltas["mid_250_4k_db"],
                mid_wins,
                deltas["hi_4k_plus_db"],
                deltas["centroid_hz"],
                deltas["onset_flux_mean"],
                flux_wins,
            )

        results_by_model[m_label] = {"per_prompt": per_prompt, "pair_deltas": pair_deltas}

    out_payload = {
        "seconds": seconds,
        "seed": seed,
        "clips": list(LIFT_CLIP_IDS),
        "prompts": prompt_meta,
        "models": results_by_model,
    }
    _atomic_write_json(part_dir / "part3_report.json", out_payload)
    return out_payload


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    ap = argparse.ArgumentParser(description="Local Apple Silicon MLX benchmark suite.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval/mlx_bench_stageAplus"),
        help="Output directory for cached WAVs, q0 tokens, and JSON reports.",
    )
    ap.add_argument(
        "--stock-model",
        type=str,
        default="mrt3_base",
    )
    ap.add_argument(
        "--candidate-model",
        type=str,
        default="mrt3_goose_stageAplus_depth_r64_s3200_b8",
    )
    ap.add_argument(
        "--parts",
        nargs="+",
        type=int,
        choices=(1, 2, 3),
        default=[3, 2, 1],
        help="Which benchmark parts to run in order (default: 3 2 1, fastest first).",
    )
    ap.add_argument("--magenta-home", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    runner = MlxfnBenchRunner(magenta_home=args.magenta_home)
    combined: dict[str, Any] = {
        "stock_model": args.stock_model,
        "candidate_model": args.candidate_model,
        "parts_run": list(args.parts),
    }

    t_all = time.perf_counter()
    for p_num in args.parts:
        logger.info("================ STARTING PART %d ================", p_num)
        if p_num == 1:
            combined["part1"] = run_part1(
                runner,
                args.out_dir,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
        elif p_num == 2:
            combined["part2"] = run_part2(
                runner,
                args.out_dir,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
        elif p_num == 3:
            combined["part3"] = run_part3(
                runner,
                args.out_dir,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )

    combined["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    if not args.dry_run:
        _atomic_write_json(args.out_dir / "bench_summary.json", combined)
    logger.info("ALL REQUESTED PARTS DONE in %.1fs!", combined["total_elapsed_sec"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
