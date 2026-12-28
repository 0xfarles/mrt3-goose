#!/usr/bin/env python3
"""Zero-training Frontier Bets benchmark suite (local Apple Silicon MLX, $0 cloud cost).

Implements the measurement repairs and Top 3 zero-training bets from `DEEP_RESEARCH_REPORT.md`:

  --verify-mlx   Fast 15-second sanity gate asserting real `state_62` PRNG seeding
                 (identical repeat on same seed, distinct tokens on different seeds)
                 and batch=2 guitar-only logit-guidance dispatch on installed `.mlxfn`.

  --parts:
    seed_sd      Repair #1 baseline: 8 Part 1 clips x 4 seeds x {Stock_def, StageAPlus_def}
                 at 45s (64 renders) to measure seed SD of every metric.
    bet1         Prompt Ladder falsification (A1 replicate, A2 generalize incl. holdout pairs,
                 A3 level-vs-content gain controls, A4 4-rung held-out ladder, A5 20s switch
                 t80_sec build & release; ~320 renders).
    bet3         Guitar-Only Batch-2 Logit Guidance on the installed `.mlxfn` export
                 (Stage 1: 8 clips x 2 seeds + 6 cross-key switch pairs x 2 seeds; 172 renders).
    bet2         Input recalibration & 24-clip seeded audit with Goose Accomp-Only groove prompt
                 (Core 24x4x3=288, Switch 12x4x3=144, Dose-Response 24x2x2=96, plus optional
                 `--dry-dir` for dry DI guitar takes).

Every render is cached on disk (`wavs/` + `q0/`) and every part writes an atomic JSON report
immediately upon finishing so overnight runs are 100% resumable.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    discover_audio_files,
    read_audio_stereo_48k,
)
from mrt3_goose.export.following_metrics import (
    FRAME_HOP_SAMPLES,
    compute_switch_t80_sec,
    paired_track_bootstrap,
    score_following_lock_detailed,
    score_switch_response_full,
)
from mrt3_goose.export.mlx_bench_core import (
    FrontierMlxRunner,
    atomic_write_json,
    compute_intensity_features,
    compute_windowed_intensity,
    load_stem_window,
)
from mrt3_goose.export.musiccoca_gates import (
    AudioHealthStats,
    compute_audio_health_stats,
    is_drone_vs_reference,
)

logger = logging.getLogger(__name__)

DEFAULT_TEXT_PROMPT = "jam band funk rock live electric guitar groove"
DEFAULT_SEEDS: tuple[int, ...] = (42, 1337, 2024, 7)


def _align_warm_slice(
    guitar_by_clip: dict[str, np.ndarray],
    accomp_by_clip: dict[str, np.ndarray],
    *,
    delay_frames: int = 7,
    warm_start_sec: float = 15.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    d_samp = delay_frames * FRAME_HOP_SAMPLES
    warm_s0 = int(round(warm_start_sec * TARGET_SAMPLE_RATE))
    warm_g = {k: v[warm_s0:] for k, v in guitar_by_clip.items()}
    warm_a: dict[str, np.ndarray] = {}
    for k, a in accomp_by_clip.items():
        if d_samp > 0:
            a_pad = np.concatenate(
                [np.zeros((d_samp, TARGET_CHANNELS), dtype=np.float32), a], axis=0
            )[: guitar_by_clip[k].shape[0]]
        else:
            a_pad = a[: guitar_by_clip[k].shape[0]]
        warm_a[k] = a_pad[warm_s0:]
    return warm_g, warm_a


def _splice_guitar_pair(
    guitar_a: np.ndarray, guitar_b: np.ndarray, switch_sec: float
) -> np.ndarray:
    """Splice guitar A `[0, switch_sec)` into guitar B `[switch_sec, end)` with 10 ms crossfade."""
    n = min(guitar_a.shape[0], guitar_b.shape[0])
    sw = int(round(switch_sec * TARGET_SAMPLE_RATE))
    assert 0 < sw < n, f"Invalid switch_sec={switch_sec} for length {n / TARGET_SAMPLE_RATE:.2f}s"
    out = np.concatenate([guitar_a[:sw], guitar_b[sw:n]], axis=0).astype(np.float32)
    xf = min(480, sw, n - sw)  # 10 ms smooth boundary
    if xf > 0:
        ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
        out[sw - xf // 2 : sw - xf // 2 + xf] = (
            guitar_a[sw - xf // 2 : sw - xf // 2 + xf] * (1.0 - ramp)
            + guitar_b[sw - xf // 2 : sw - xf // 2 + xf] * ramp
        )
    return np.ascontiguousarray(out, dtype=np.float32)


def verify_mlx_mechanics(
    runner: FrontierMlxRunner,
    candidate_model: str,
    clips_cfg: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Verify Repair #1 (real MLX seeding) and Bet 3 (batch-2 guitar-only CFG dispatch)."""
    c0 = clips_cfg["clips"][0]
    g_wav = load_stem_window(Path(c0["slice_dir"]), ("guitar",), float(c0["start_sec"]), 3.0)
    mrt = runner.get_system(candidate_model, 1.0)
    g_toks = runner.encode_guitar_tokens(f"verify_{c0['clip_id']}_3s", g_wav, mrt)
    style = runner.get_style("verify_text", mrt, text=DEFAULT_TEXT_PROMPT)
    vdir = out_dir / "verify_mlx"

    # 1. Batch-1 repeatability & seed divergence
    _, q42_a, _, t1 = runner.render_batch1(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
        seed=42,
        out_wav_path=vdir / "b1_s42a.wav",
        out_q0_path=vdir / "b1_s42a.npy",
        overwrite=True,
    )
    _, q42_b, _, _ = runner.render_batch1(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
        seed=42,
        out_wav_path=vdir / "b1_s42b.wav",
        out_q0_path=vdir / "b1_s42b.npy",
        overwrite=True,
    )
    _, q1337, _, _ = runner.render_batch1(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
        seed=1337,
        out_wav_path=vdir / "b1_s1337.wav",
        out_q0_path=vdir / "b1_s1337.npy",
        overwrite=True,
    )
    assert np.array_equal(q42_a, q42_b), "FAIL: Same seed did NOT repeat bit-for-bit!"
    diff_seed_rate = float(np.mean(q42_a != q1337))
    assert diff_seed_rate > 0.25, (
        f"FAIL: Different seeds produced nearly identical tokens (diff={diff_seed_rate:.3f})!"
    )

    # 2. Batch-2 dispatch, repeatability, and s=0 vs s=1.0 divergence
    _, qb2_s0_a, _, tm_s0 = runner.render_batch2_guitar_cfg(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 0.0, "audio": 0.0, "role": 0.0},
        coarse_style=0.0,
        fine_style=0.0,
        cutoff=3.0,
        seed=42,
        out_wav_path=vdir / "b2_s0a.wav",
        out_q0_path=vdir / "b2_s0a.npy",
        overwrite=True,
    )
    _, qb2_s0_b, _, _ = runner.render_batch2_guitar_cfg(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 0.0, "audio": 0.0, "role": 0.0},
        coarse_style=0.0,
        fine_style=0.0,
        cutoff=3.0,
        seed=42,
        out_wav_path=vdir / "b2_s0b.wav",
        out_q0_path=vdir / "b2_s0b.npy",
        overwrite=True,
    )
    _, qb2_s1, _, tm_s1 = runner.render_batch2_guitar_cfg(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 0.0, "audio": 0.0, "role": 0.0},
        coarse_style=-1.0,
        fine_style=-1.0,
        cutoff=3.0,
        seed=42,
        out_wav_path=vdir / "b2_s1.wav",
        out_q0_path=vdir / "b2_s1.npy",
        overwrite=True,
    )
    _, qb2_s0_1337, _, _ = runner.render_batch2_guitar_cfg(
        mlxfn_name=candidate_model,
        dad_alpha=1.0,
        guitar_tokens=g_toks,
        style=style,
        cfg_scales={"musiccoca": 0.0, "audio": 0.0, "role": 0.0},
        coarse_style=0.0,
        fine_style=0.0,
        cutoff=3.0,
        seed=1337,
        out_wav_path=vdir / "b2_s0_1337.wav",
        out_q0_path=vdir / "b2_s0_1337.npy",
        overwrite=True,
    )
    assert np.array_equal(qb2_s0_a, qb2_s0_b), "FAIL: Batch-2 same seed did not repeat!"
    b2_seed_diff = float(np.mean(qb2_s0_a != qb2_s0_1337))
    b2_cfg_diff = float(np.mean(qb2_s0_a != qb2_s1))
    assert b2_seed_diff > 0.25, f"FAIL: Batch-2 seeds did not diverge ({b2_seed_diff:.3f})!"
    assert b2_cfg_diff > 0.15, f"FAIL: Batch-2 s=1.0 did not alter tokens ({b2_cfg_diff:.3f})!"

    res = {
        "batch1_same_seed_exact": True,
        "batch1_diff_seed_token_diff": round(diff_seed_rate, 4),
        "batch1_3s_sec": round(t1, 2),
        "batch2_same_seed_exact": True,
        "batch2_diff_seed_token_diff": round(b2_seed_diff, 4),
        "batch2_s0_vs_s1_token_diff": round(b2_cfg_diff, 4),
        "batch2_s0_timing": tm_s0,
        "batch2_s1_timing": tm_s1,
    }
    atomic_write_json(vdir / "verify_report.json", res)
    logger.info("VERIFY-MLX PASS: %s", res)
    return res


def run_seed_sd(
    runner: FrontierMlxRunner,
    out_dir: Path,
    clips_cfg: dict[str, Any],
    *,
    stock_model: str,
    candidate_model: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Repair #1 baseline: 8 Part 1 clips x 4 seeds x {Stock_def, StageAPlus_def} (64 renders)."""
    clips_8 = clips_cfg["clips"][:8]
    seconds = float(clips_cfg.get("seconds", 45.0))
    arms = [("Stock_def", stock_model), ("StageAPlus_def", candidate_model)]
    planned = len(arms) * len(clips_8) * len(seeds)
    if dry_run:
        logger.info("DRY-RUN seed_sd: %d renders (%.1fs)", planned, seconds)
        return {"dry_run": True, "planned_renders": planned}

    part_dir = out_dir / "seed_sd"
    guitar_by_clip: dict[str, np.ndarray] = {}
    clip_to_track: dict[str, str] = {}
    real_ref: dict[str, AudioHealthStats] = {}
    for c in clips_8:
        cid = c["clip_id"]
        clip_to_track[cid] = c["track_id"]
        sdir = Path(c["slice_dir"])
        st_sec = float(c["start_sec"])
        guitar_by_clip[cid] = load_stem_window(sdir, ("guitar",), st_sec, seconds)
        real_band = load_stem_window(sdir, ("bass", "drums", "other"), st_sec, seconds)
        real_ref[cid] = compute_audio_health_stats(real_band)

    first_mrt = runner.get_system(stock_model, 1.0)
    style = runner.get_style("default_text", first_mrt, text=DEFAULT_TEXT_PROMPT)
    gtoks = {
        cid: runner.encode_guitar_tokens(f"s45_{cid}", gw, first_mrt)
        for cid, gw in guitar_by_clip.items()
    }

    arm_data: dict[str, Any] = {}
    for arm_label, m_name in arms:
        per_seed_full: dict[str, dict[str, Any]] = {}
        per_seed_warm: dict[str, dict[str, Any]] = {}
        per_clip_seed_rows: dict[str, dict[str, Any]] = {c["clip_id"]: {} for c in clips_8}
        total_sec = 0.0
        for sd in seeds:
            accomp_s: dict[str, np.ndarray] = {}
            health_s: dict[str, Any] = {}
            for c in clips_8:
                cid = c["clip_id"]
                wav, q0, skipped, el = runner.render_batch1(
                    mlxfn_name=m_name,
                    dad_alpha=1.0,
                    guitar_tokens=gtoks[cid],
                    style=style,
                    cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
                    seed=sd,
                    out_wav_path=part_dir / "wavs" / f"{arm_label}__{cid}__s{sd}.wav",
                    out_q0_path=part_dir / "q0" / f"{arm_label}__{cid}__s{sd}.npy",
                    overwrite=overwrite,
                )
                total_sec += el
                accomp_s[cid] = wav
                hst = compute_audio_health_stats(wav, raw_q0=q0)
                is_dr, reason = is_drone_vs_reference(hst, real_ref[cid])
                intens = compute_intensity_features(wav)
                health_s[cid] = {
                    "rms_dbfs": hst.rms_dbfs,
                    "mid_250_4k_db": intens["mid_250_4k_db"],
                    "unique_q0": hst.unique_q0,
                    "drone_flagged": is_dr,
                    "drone_reason": reason,
                }
                logger.info(
                    "[SEED_SD] %-14s %-15s s=%-4d (%s) | rms=%.1f uq0=%s%s",
                    arm_label,
                    cid,
                    sd,
                    "SKIP" if skipped else f"{el:.1f}s",
                    hst.rms_dbfs,
                    hst.unique_q0,
                    f" [DRONE:{reason}]" if is_dr else "",
                )
            sf_sum, sf_pc = score_following_lock_detailed(
                guitar_by_clip, accomp_s, accomp_delay_frames=7, max_lag_frames=5
            )
            wg, wa = _align_warm_slice(guitar_by_clip, accomp_s, delay_frames=7)
            sw_sum, sw_pc = score_following_lock_detailed(
                wg, wa, accomp_delay_frames=0, max_lag_frames=5, skip_start_frames=0
            )
            per_seed_full[str(sd)] = sf_sum.to_dict()
            per_seed_warm[str(sd)] = sw_sum.to_dict()
            for cid in guitar_by_clip:
                per_clip_seed_rows[cid][str(sd)] = {
                    "full_onset_lock": sf_pc[cid].onset_lock,
                    "warm_onset_lock": sw_pc[cid].onset_lock,
                    "full_chroma_lock": sf_pc[cid].chroma_lock,
                    "warm_chroma_lock": sw_pc[cid].chroma_lock,
                    **health_s[cid],
                }

        # Compute within-clip seed SD and seed-averaged clip scores
        def _agg(
            metric: str, rows: dict[str, dict[str, Any]] = per_clip_seed_rows
        ) -> dict[str, Any]:
            clip_means: dict[str, float] = {}
            clip_sds: list[float] = []
            for cid, sdict in rows.items():
                vals = [float(sdict[str(s)][metric]) for s in seeds]
                clip_means[cid] = round(float(np.mean(vals)), 5)
                if len(vals) >= 2:
                    clip_sds.append(float(np.std(vals, ddof=1)))
            seed_means = [
                float(np.mean([rows[cid][str(s)][metric] for cid in rows])) for s in seeds
            ]
            return {
                "grand_mean": round(float(np.mean(list(clip_means.values()))), 5),
                "mean_within_clip_seed_sd": round(float(np.mean(clip_sds)), 5) if clip_sds else 0.0,
                "arm_mean_seed_sd": (
                    round(float(np.std(seed_means, ddof=1)), 5) if len(seed_means) >= 2 else 0.0
                ),
                "clip_means": clip_means,
            }

        arm_data[arm_label] = {
            "render_sec": round(total_sec, 1),
            "per_seed_full": per_seed_full,
            "per_seed_warm": per_seed_warm,
            "summary": {
                m: _agg(m)
                for m in (
                    "full_onset_lock",
                    "warm_onset_lock",
                    "full_chroma_lock",
                    "warm_chroma_lock",
                    "rms_dbfs",
                    "mid_250_4k_db",
                )
            },
            "per_clip_per_seed": per_clip_seed_rows,
        }

    paired = {
        m: paired_track_bootstrap(
            arm_data["StageAPlus_def"]["summary"][m]["clip_means"],
            arm_data["Stock_def"]["summary"][m]["clip_means"],
            clip_to_track,
        ).to_dict()
        for m in ("full_onset_lock", "warm_onset_lock", "warm_chroma_lock")
    }
    payload = {
        "seeds": list(seeds),
        "seconds": seconds,
        "arms": arm_data,
        "paired_stageAplus_minus_stock": paired,
    }
    atomic_write_json(part_dir / "seed_sd_report.json", payload)
    logger.info("==> [SEED_SD DONE] paired warm_onset: %s", paired["warm_onset_lock"])
    return payload


def run_bet1_prompt_ladder(
    runner: FrontierMlxRunner,
    out_dir: Path,
    clips_cfg: dict[str, Any],
    ladder_cfg: dict[str, Any],
    *,
    stock_model: str,
    candidate_model: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Bet 1: Full A1-A5 Prompt Ladder falsification suite."""
    clip_lookup = {c["clip_id"]: c for c in clips_cfg["clips"]}
    lift_cids: list[str] = list(ladder_cfg["clips"])
    short_sec = float(ladder_cfg.get("duration_short_sec", 25.0))
    long_sec = float(ladder_cfg.get("duration_long_sec", 45.0))
    switch_sec = float(ladder_cfg.get("switch_sec", 20.0))
    seeds_4 = tuple(seeds[:4])
    seeds_2 = tuple(seeds[:2])

    a1_pairs = list(ladder_cfg["a1_existing_pairs"])
    a2_pairs = list(ladder_cfg["a2_generalize_pairs"])
    a3_cfg = ladder_cfg["a3_level_control"]
    a4_cfg = ladder_cfg["a4_four_rung_ladder"]
    a5_pair_ids = list(ladder_cfg["a5_switch_pairs"])

    planned = (
        len(a1_pairs) * 2 * len(lift_cids) * len(seeds_4)  # A1 StageA+ 45s
        + len(a1_pairs) * 2 * len(lift_cids) * len(seeds_2)  # A1 Stock 25s
        + len(a2_pairs) * 2 * len(lift_cids) * len(seeds_2)  # A2 generalize 25s
        + len(a3_cfg["gain_sweep_db"]) * len(lift_cids) * len(seeds_2)  # A3 gain sweep
        + len(a3_cfg["gain_matched_pairs"]) * 2 * len(lift_cids) * len(seeds_2)  # A3 matched RMS
        + len(a4_cfg["rungs"]) * len(lift_cids) * len(seeds_2)  # A4 4-rung
        + len(a5_pair_ids) * 2 * len(lift_cids) * len(seeds_4)  # A5 switch 45s
    )
    if dry_run:
        logger.info("DRY-RUN bet1: ~%d renders across A1-A5", planned)
        return {"dry_run": True, "planned_renders": planned}

    part_dir = out_dir / "bet1_prompt_ladder"
    cfg_def = {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}
    first_mrt = runner.get_system(candidate_model, 1.0)

    # Pre-encode 25s & 45s guitars + real refs
    gtoks_25: dict[str, np.ndarray] = {}
    gtoks_45: dict[str, np.ndarray] = {}
    real_ref_25: dict[str, AudioHealthStats] = {}
    real_ref_45: dict[str, AudioHealthStats] = {}
    for cid in lift_cids:
        c = clip_lookup[cid]
        sdir = Path(c["slice_dir"])
        st_sec = float(c["start_sec"])
        g25 = load_stem_window(sdir, ("guitar",), st_sec, short_sec)
        g45 = load_stem_window(sdir, ("guitar",), st_sec, long_sec)
        gtoks_25[cid] = runner.encode_guitar_tokens(f"b1_25_{cid}", g25, first_mrt)
        gtoks_45[cid] = runner.encode_guitar_tokens(f"b1_45_{cid}", g45, first_mrt)
        real_ref_25[cid] = compute_audio_health_stats(
            load_stem_window(sdir, ("bass", "drums", "other"), st_sec, short_sec)
        )
        real_ref_45[cid] = compute_audio_health_stats(
            load_stem_window(sdir, ("bass", "drums", "other"), st_sec, long_sec)
        )

    prompt_meta: dict[str, dict[str, Any]] = {}

    def _embed_prompt(
        key: str,
        spec: dict[str, Any],
        *,
        gain_db: float = 0.0,
        target_rms_dbfs: float | None = None,
    ) -> Any:
        wav = load_stem_window(
            Path(spec["slice_dir"]),
            ("bass", "drums", "other"),
            float(spec["start_sec"]),
            10.0,
            gain_db=gain_db,
            target_rms_dbfs=target_rms_dbfs,
        )
        if key not in prompt_meta:
            prompt_meta[key] = {
                "slice": Path(spec["slice_dir"]).name,
                "start_sec": float(spec["start_sec"]),
                "gain_db": gain_db,
                "target_rms_dbfs": target_rms_dbfs,
                "intensity": compute_intensity_features(wav),
            }
        return runner.get_style(f"b1_{key}", first_mrt, audio_48k=wav)

    def _eval_prompt_grid(
        stage: str,
        model_tag: str,
        mlxfn_name: str,
        prompt_key: str,
        style_emb: Any,
        *,
        use_45s: bool,
        run_seeds: tuple[int, ...],
    ) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], np.ndarray]]:
        gtoks = gtoks_45 if use_45s else gtoks_25
        refs = real_ref_45 if use_45s else real_ref_25
        dur_tag = "45s" if use_45s else "25s"
        out_rows: dict[str, dict[str, Any]] = {}
        wav_cache: dict[tuple[str, int], np.ndarray] = {}
        for cid in lift_cids:
            out_rows[cid] = {}
            for sd in run_seeds:
                wav, q0, skipped, el = runner.render_batch1(
                    mlxfn_name=mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=gtoks[cid],
                    style=style_emb,
                    cfg_scales=cfg_def,
                    seed=sd,
                    out_wav_path=part_dir
                    / "wavs"
                    / f"{stage}__{model_tag}__{prompt_key}__{cid}__{dur_tag}__s{sd}.wav",
                    out_q0_path=part_dir
                    / "q0"
                    / f"{stage}__{model_tag}__{prompt_key}__{cid}__{dur_tag}__s{sd}.npy",
                    overwrite=overwrite,
                )
                wav_cache[(cid, sd)] = wav
                feats = compute_intensity_features(wav)
                hst = compute_audio_health_stats(wav, raw_q0=q0)
                is_dr, reason = is_drone_vs_reference(hst, refs[cid])
                out_rows[cid][str(sd)] = {
                    **feats,
                    "unique_q0": hst.unique_q0,
                    "drone_flagged": is_dr,
                    "drone_reason": reason,
                    "under_1_onset_hz": bool(feats["onset_rate_hz"] < 1.0),
                }
                logger.info(
                    "[B1-%s] %-10s %-26s %-10s s=%-4d (%s) | rms=%.2f mid=%.2f onsets=%.2f/s%s",
                    stage,
                    model_tag,
                    prompt_key,
                    cid,
                    sd,
                    "SKIP" if skipped else f"{el:.1f}s",
                    feats["rms_dbfs"],
                    feats["mid_250_4k_db"],
                    feats["onset_rate_hz"],
                    f" [DRONE:{reason}]" if is_dr else "",
                )
        return out_rows, wav_cache

    def _summarize_pair(
        q_rows: dict[str, dict[str, Any]],
        p_rows: dict[str, dict[str, Any]],
        run_seeds: tuple[int, ...],
    ) -> dict[str, Any]:
        clip_deltas_rms: list[float] = []
        clip_deltas_mid: list[float] = []
        clip_deltas_ons: list[float] = []
        quiet_dropouts = 0
        quiet_total = 0
        for cid in lift_cids:
            q_rms = float(np.mean([q_rows[cid][str(s)]["rms_dbfs"] for s in run_seeds]))
            p_rms = float(np.mean([p_rows[cid][str(s)]["rms_dbfs"] for s in run_seeds]))
            q_mid = float(np.mean([q_rows[cid][str(s)]["mid_250_4k_db"] for s in run_seeds]))
            p_mid = float(np.mean([p_rows[cid][str(s)]["mid_250_4k_db"] for s in run_seeds]))
            q_ons = float(np.mean([q_rows[cid][str(s)]["onset_rate_hz"] for s in run_seeds]))
            p_ons = float(np.mean([p_rows[cid][str(s)]["onset_rate_hz"] for s in run_seeds]))
            clip_deltas_rms.append(p_rms - q_rms)
            clip_deltas_mid.append(p_mid - q_mid)
            clip_deltas_ons.append(p_ons - q_ons)
            for s in run_seeds:
                quiet_total += 1
                if q_rows[cid][str(s)]["under_1_onset_hz"]:
                    quiet_dropouts += 1
        se_rms = float(np.std(clip_deltas_rms, ddof=1) / np.sqrt(len(clip_deltas_rms)))
        return {
            "delta_rms_db": round(float(np.mean(clip_deltas_rms)), 3),
            "se_rms_db": round(se_rms, 3),
            "delta_mid_db": round(float(np.mean(clip_deltas_mid)), 3),
            "delta_onset_rate_hz": round(float(np.mean(clip_deltas_ons)), 3),
            "wins_rms_out_of_4": int(sum(d > 0 for d in clip_deltas_rms)),
            "quiet_under_1hz_frac": round(quiet_dropouts / max(1, quiet_total), 3),
            "per_clip_delta_rms": {
                cid: round(d, 3) for cid, d in zip(lift_cids, clip_deltas_rms, strict=True)
            },
        }

    # --- A1: Replicate existing 2 pairs (StageA+ 45s x 4 seeds; Stock 25s x 2 seeds) ---
    a1_out: dict[str, Any] = {"StageAPlus": {}, "Stock": {}}
    a1_steady_wavs: dict[str, dict[tuple[str, int], np.ndarray]] = {}
    a1_styles: dict[str, Any] = {}
    for pair in a1_pairs:
        pid = pair["pair_id"]
        sq = _embed_prompt(pair["quiet"]["prompt_id"], pair["quiet"])
        sp = _embed_prompt(pair["peak"]["prompt_id"], pair["peak"])
        a1_styles[f"{pid}__quiet"] = sq
        a1_styles[f"{pid}__peak"] = sp

        q_ap, w_q = _eval_prompt_grid(
            "A1",
            "StageAPlus",
            candidate_model,
            pair["quiet"]["prompt_id"],
            sq,
            use_45s=True,
            run_seeds=seeds_4,
        )
        p_ap, w_p = _eval_prompt_grid(
            "A1",
            "StageAPlus",
            candidate_model,
            pair["peak"]["prompt_id"],
            sp,
            use_45s=True,
            run_seeds=seeds_4,
        )
        a1_steady_wavs[f"{pid}__quiet"] = w_q
        a1_steady_wavs[f"{pid}__peak"] = w_p
        a1_out["StageAPlus"][pid] = {
            "summary": _summarize_pair(q_ap, p_ap, seeds_4),
            "quiet": q_ap,
            "peak": p_ap,
        }

        q_st, _ = _eval_prompt_grid(
            "A1",
            "Stock",
            stock_model,
            pair["quiet"]["prompt_id"],
            sq,
            use_45s=False,
            run_seeds=seeds_2,
        )
        p_st, _ = _eval_prompt_grid(
            "A1",
            "Stock",
            stock_model,
            pair["peak"]["prompt_id"],
            sp,
            use_45s=False,
            run_seeds=seeds_2,
        )
        a1_out["Stock"][pid] = {
            "summary": _summarize_pair(q_st, p_st, seeds_2),
            "quiet": q_st,
            "peak": p_st,
        }

    # --- A2: Generalize across 4 new same-jam pairs (2 holdout + 2 train, keys_active=1) ---
    a2_out: dict[str, Any] = {}
    for pair in a2_pairs:
        pid = pair["pair_id"]
        sq = _embed_prompt(pair["quiet"]["prompt_id"], pair["quiet"])
        sp = _embed_prompt(pair["peak"]["prompt_id"], pair["peak"])
        q_ap, _ = _eval_prompt_grid(
            "A2",
            "StageAPlus",
            candidate_model,
            pair["quiet"]["prompt_id"],
            sq,
            use_45s=False,
            run_seeds=seeds_2,
        )
        p_ap, _ = _eval_prompt_grid(
            "A2",
            "StageAPlus",
            candidate_model,
            pair["peak"]["prompt_id"],
            sp,
            use_45s=False,
            run_seeds=seeds_2,
        )
        a2_out[pid] = {
            "split": pair["split"],
            "summary": _summarize_pair(q_ap, p_ap, seeds_2),
            "quiet": q_ap,
            "peak": p_ap,
        }

    # --- A3: Level vs Content controls ---
    a3_sweep: dict[str, Any] = {}
    for gdb in a3_cfg["gain_sweep_db"]:
        gkey = f"a3_gain_{int(gdb):+d}db".replace("+", "p").replace("-", "m")
        emb = _embed_prompt(gkey, a3_cfg["gain_sweep_prompt"], gain_db=float(gdb))
        rows, _ = _eval_prompt_grid(
            "A3", "StageAPlus", candidate_model, gkey, emb, use_45s=False, run_seeds=seeds_2
        )
        mean_rms = float(
            np.mean([rows[cid][str(s)]["rms_dbfs"] for cid in lift_cids for s in seeds_2])
        )
        mean_mid = float(
            np.mean([rows[cid][str(s)]["mid_250_4k_db"] for cid in lift_cids for s in seeds_2])
        )
        mean_ons = float(
            np.mean([rows[cid][str(s)]["onset_rate_hz"] for cid in lift_cids for s in seeds_2])
        )
        a3_sweep[f"{gdb:+.1f}dB"] = {
            "mean_rms_dbfs": round(mean_rms, 3),
            "mean_mid_250_4k_db": round(mean_mid, 3),
            "mean_onset_rate_hz": round(mean_ons, 3),
            "per_clip": rows,
        }

    a3_matched: dict[str, Any] = {}
    tgt_rms = float(a3_cfg["gain_matched_target_rms_dbfs"])
    a1_lookup = {p["pair_id"]: p for p in a1_pairs}
    for pid in a3_cfg["gain_matched_pairs"]:
        pair = a1_lookup[pid]
        sq_m = _embed_prompt(
            f"a3m_{pair['quiet']['prompt_id']}", pair["quiet"], target_rms_dbfs=tgt_rms
        )
        sp_m = _embed_prompt(
            f"a3m_{pair['peak']['prompt_id']}", pair["peak"], target_rms_dbfs=tgt_rms
        )
        q_m, _ = _eval_prompt_grid(
            "A3M",
            "StageAPlus",
            candidate_model,
            f"a3m_{pair['quiet']['prompt_id']}",
            sq_m,
            use_45s=False,
            run_seeds=seeds_2,
        )
        p_m, _ = _eval_prompt_grid(
            "A3M",
            "StageAPlus",
            candidate_model,
            f"a3m_{pair['peak']['prompt_id']}",
            sp_m,
            use_45s=False,
            run_seeds=seeds_2,
        )
        a3_matched[pid] = {
            "target_rms_dbfs": tgt_rms,
            "summary": _summarize_pair(q_m, p_m, seeds_2),
            "quiet": q_m,
            "peak": p_m,
        }

    # --- A4: 4-Rung Held-Out Ladder ordering ---
    a4_rungs_out: dict[str, Any] = {}
    rung_order = [r["rung"] for r in a4_cfg["rungs"]]
    for rspec in a4_cfg["rungs"]:
        rname = rspec["rung"]
        emb = _embed_prompt(rspec["prompt_id"], rspec)
        rows, _ = _eval_prompt_grid(
            "A4",
            "StageAPlus",
            candidate_model,
            rspec["prompt_id"],
            emb,
            use_45s=False,
            run_seeds=seeds_2,
        )
        per_clip_rms = {
            cid: round(float(np.mean([rows[cid][str(s)]["rms_dbfs"] for s in seeds_2])), 3)
            for cid in lift_cids
        }
        a4_rungs_out[rname] = {
            "mean_rms_dbfs": round(float(np.mean(list(per_clip_rms.values()))), 3),
            "mean_onset_rate_hz": round(
                float(
                    np.mean(
                        [rows[cid][str(s)]["onset_rate_hz"] for cid in lift_cids for s in seeds_2]
                    )
                ),
                3,
            ),
            "per_clip_rms": per_clip_rms,
            "per_clip": rows,
        }
    # Check kill criterion: out-of-order rungs >= 2 steps apart
    oop_clips = 0
    for cid in lift_cids:
        vals = [a4_rungs_out[r]["per_clip_rms"][cid] for r in rung_order]
        bad = any(vals[j] <= vals[i] for i in range(len(vals)) for j in range(i + 2, len(vals)))
        if bad:
            oop_clips += 1

    # --- A5: Mid-stream 45s prompt switch at 20s (quiet->peak and peak->quiet) ---
    a5_out: dict[str, Any] = {}
    sw_frame = int(round(switch_sec * 25.0))
    for pid in a5_pair_ids:
        tok_q = first_mrt._style_tokens(a1_styles[f"{pid}__quiet"], 4)
        tok_p = first_mrt._style_tokens(a1_styles[f"{pid}__peak"], 4)
        a5_out[pid] = {}
        for direction, tok_start, tok_end, k_start, k_end in [
            ("quiet_to_peak", tok_q, tok_p, f"{pid}__quiet", f"{pid}__peak"),
            ("peak_to_quiet", tok_p, tok_q, f"{pid}__peak", f"{pid}__quiet"),
        ]:
            t80_list: list[float] = []
            gap_list: list[float] = []
            dir_rows: dict[str, dict[str, Any]] = {}
            for cid in lift_cids:
                n_f = gtoks_45[cid].shape[0]
                sched = [tok_start if f < sw_frame else tok_end for f in range(n_f)]
                dir_rows[cid] = {}
                for sd in seeds_4:
                    wav, q0, skipped, el = runner.render_batch1(
                        mlxfn_name=candidate_model,
                        dad_alpha=1.0,
                        guitar_tokens=gtoks_45[cid],
                        style_tokens_per_frame=sched,
                        cfg_scales=cfg_def,
                        seed=sd,
                        out_wav_path=part_dir
                        / "wavs"
                        / f"A5__{pid}__{direction}__{cid}__s{sd}.wav",
                        out_q0_path=part_dir / "q0" / f"A5__{pid}__{direction}__{cid}__s{sd}.npy",
                        overwrite=overwrite,
                    )
                    t80_info = compute_switch_t80_sec(
                        wav,
                        a1_steady_wavs[k_start][(cid, sd)],
                        a1_steady_wavs[k_end][(cid, sd)],
                        switch_sec=switch_sec,
                    )
                    hst = compute_audio_health_stats(wav, raw_q0=q0)
                    is_dr, reason = is_drone_vs_reference(hst, real_ref_45[cid])
                    if t80_info["t80_sec"] is not None:
                        t80_list.append(float(t80_info["t80_sec"]))
                    gap_list.append(float(t80_info["last10s_gap_to_target_db"]))
                    dir_rows[cid][str(sd)] = {
                        **t80_info,
                        "windowed_5s": compute_windowed_intensity(wav, window_sec=5.0),
                        "drone_flagged": is_dr,
                        "drone_reason": reason,
                    }
                    logger.info(
                        "[B1-A5] %-20s %-13s %-10s s=%-4d (%s) | t80=%s gap10s=%+.2fdB",
                        pid,
                        direction,
                        cid,
                        sd,
                        "SKIP" if skipped else f"{el:.1f}s",
                        t80_info["t80_sec"],
                        t80_info["last10s_gap_to_target_db"],
                    )
            a5_out[pid][direction] = {
                "reached_t80_count": len(t80_list),
                "total_renders": len(lift_cids) * len(seeds_4),
                "median_t80_sec": round(float(np.median(t80_list)), 2) if t80_list else None,
                "mean_last10s_gap_db": round(float(np.mean(gap_list)), 2),
                "per_clip_per_seed": dir_rows,
            }

    # Aggregate same-jam lift across all 5 same-jam pairs (A1 pair2 + A2 4 pairs)
    same_jam_deltas = [a1_out["StageAPlus"]["pair2_same_song_fin"]["summary"]["delta_rms_db"]] + [
        a2_out[p["pair_id"]]["summary"]["delta_rms_db"] for p in a2_pairs
    ]
    same_jam_mean = float(np.mean(same_jam_deltas))
    same_jam_se = float(np.std(same_jam_deltas, ddof=1) / np.sqrt(len(same_jam_deltas)))
    holdout_deltas = [
        a2_out[p["pair_id"]]["summary"]["delta_rms_db"] for p in a2_pairs if p["split"] == "holdout"
    ]

    verdict = {
        "same_jam_mean_lift_db": round(same_jam_mean, 3),
        "same_jam_se_db": round(same_jam_se, 3),
        "holdout_pairs_mean_lift_db": round(float(np.mean(holdout_deltas)), 3),
        "passes_3db_lift_gate": bool(same_jam_mean >= 3.0 and same_jam_mean >= 2.0 * same_jam_se),
        "a4_out_of_order_clips": oop_clips,
        "passes_4rung_order_gate": bool(oop_clips <= 1),
    }

    payload = {
        "prompt_metadata": prompt_meta,
        "A1_replicate": a1_out,
        "A2_generalize": a2_out,
        "A3_level_control": {"gain_sweep": a3_sweep, "gain_matched": a3_matched},
        "A4_four_rung_ladder": {
            "ladder_id": a4_cfg["ladder_id"],
            "rungs": a4_rungs_out,
            "out_of_order_clips": oop_clips,
        },
        "A5_switch": a5_out,
        "verdict": verdict,
    }
    atomic_write_json(part_dir / "bet1_report.json", payload)
    logger.info("==> [BET 1 DONE] verdict=%s", verdict)
    return payload


def run_bet3_guitar_cfg(
    runner: FrontierMlxRunner,
    out_dir: Path,
    clips_cfg: dict[str, Any],
    *,
    stock_model: str,
    candidate_model: str,
    seeds: tuple[int, ...] = (42, 1337),
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Bet 3 (Stage 1): Guitar-only batch-2 logit guidance on the already-installed `.mlxfn`."""
    clips_8 = clips_cfg["clips"][:8]
    clip_lookup = {c["clip_id"]: c for c in clips_8}
    clip_to_track = {c["clip_id"]: c["track_id"] for c in clips_8}
    sw_pairs_6 = clips_cfg["switch_pairs"][:6]
    seconds = float(clips_cfg.get("seconds", 45.0))
    switch_sec = float(clips_cfg.get("switch_sec", 20.0))
    run_seeds = tuple(seeds[:2])

    # (label, mlxfn_name, coarse, fine, cutoff, run_switch)
    arms: list[tuple[str, str, float, float, float, bool]] = [
        ("StageAPlus_s00", candidate_model, 0.0, 0.0, 3.0, True),
        ("StageAPlus_s05", candidate_model, -0.5, -0.5, 3.0, True),
        ("StageAPlus_s10", candidate_model, -1.0, -1.0, 3.0, True),
        ("StageAPlus_s15", candidate_model, -1.5, -1.5, 3.0, True),
        ("StageAPlus_split15", candidate_model, -1.5, 0.0, 3.0, True),
        ("Stock_s00", stock_model, 0.0, 0.0, 3.0, False),
        ("Stock_s10", stock_model, -1.0, -1.0, 3.0, False),
    ]
    planned = len(arms) * len(clips_8) * len(run_seeds) + sum(1 for a in arms if a[5]) * len(
        sw_pairs_6
    ) * len(run_seeds)
    if dry_run:
        logger.info("DRY-RUN bet3: %d renders (%.1fs batch=2)", planned, seconds)
        return {"dry_run": True, "planned_renders": planned}

    part_dir = out_dir / "bet3_guitar_cfg"
    guitar_by_clip: dict[str, np.ndarray] = {}
    real_ref: dict[str, AudioHealthStats] = {}
    for c in clips_8:
        cid = c["clip_id"]
        sdir = Path(c["slice_dir"])
        st_sec = float(c["start_sec"])
        guitar_by_clip[cid] = load_stem_window(sdir, ("guitar",), st_sec, seconds)
        real_ref[cid] = compute_audio_health_stats(
            load_stem_window(sdir, ("bass", "drums", "other"), st_sec, seconds)
        )

    first_mrt = runner.get_system(candidate_model, 1.0)
    # Use the Bet 2 Goose Accomp-Only groove prompt so both tone and prompt match live play
    gp = clips_cfg["bet2_groove_prompt"]
    groove_wav = load_stem_window(
        Path(gp["slice_dir"]),
        ("bass", "drums", "other"),
        float(gp["start_sec"]),
        float(gp["duration_sec"]),
    )
    style = runner.get_style(f"b3_{gp['prompt_id']}", first_mrt, audio_48k=groove_wav)
    gtoks = {
        cid: runner.encode_guitar_tokens(f"b3_{cid}", gw, first_mrt)
        for cid, gw in guitar_by_clip.items()
    }

    # Pre-build & encode 6 spliced cross-key switch guitars
    sw_gtoks: dict[str, np.ndarray] = {}
    for sp in sw_pairs_6:
        pid = sp["pair_id"]
        sg = _splice_guitar_pair(
            guitar_by_clip[sp["clip_a"]], guitar_by_clip[sp["clip_b"]], switch_sec
        )
        sw_gtoks[pid] = runner.encode_guitar_tokens(f"b3_sw_{pid}", sg, first_mrt)

    cfg_zero = {"musiccoca": 0.0, "audio": 0.0, "role": 0.0}
    arms_out: dict[str, Any] = {}

    for label, m_name, coarse, fine, cutoff, do_sw in arms:
        per_clip_seed: dict[str, dict[str, Any]] = {cid: {} for cid in clip_lookup}
        unspliced_q0: dict[tuple[str, int], np.ndarray] = {}
        step_means: list[float] = []
        step_p95s: list[float] = []
        drones = 0
        squeals = 0
        silents = 0

        for sd in run_seeds:
            accomp_s: dict[str, np.ndarray] = {}
            health_s: dict[str, Any] = {}
            for cid in clip_lookup:
                wav, q0, skipped, tm = runner.render_batch2_guitar_cfg(
                    mlxfn_name=m_name,
                    dad_alpha=1.0,
                    guitar_tokens=gtoks[cid],
                    style=style,
                    cfg_scales=cfg_zero,
                    coarse_style=coarse,
                    fine_style=fine,
                    cutoff=cutoff,
                    seed=sd,
                    out_wav_path=part_dir / "wavs" / f"{label}__{cid}__s{sd}.wav",
                    out_q0_path=part_dir / "q0" / f"{label}__{cid}__s{sd}.npy",
                    overwrite=overwrite,
                )
                unspliced_q0[(cid, sd)] = q0
                accomp_s[cid] = wav
                step_means.append(float(tm["mean_step_ms"]))
                step_p95s.append(float(tm["p95_step_ms"]))
                hst = compute_audio_health_stats(wav, raw_q0=q0)
                is_dr, reason = is_drone_vs_reference(hst, real_ref[cid])
                if is_dr:
                    drones += 1
                if "squeal" in reason:
                    squeals += 1
                if "silent" in reason:
                    silents += 1
                intens = compute_intensity_features(wav)
                health_s[cid] = {
                    "rms_dbfs": hst.rms_dbfs,
                    "mid_250_4k_db": intens["mid_250_4k_db"],
                    "unique_q0": hst.unique_q0,
                    "drone_flagged": is_dr,
                    "drone_reason": reason,
                    "mean_step_ms": tm["mean_step_ms"],
                    "p95_step_ms": tm["p95_step_ms"],
                }
                logger.info(
                    "[B3] %-18s %-15s s=%-4d (%s) | %.1fms/st (p95 %.1f) mid=%.1f%s",
                    label,
                    cid,
                    sd,
                    "SKIP" if skipped else f"{tm['total_sec']:.1f}s",
                    tm["mean_step_ms"],
                    tm["p95_step_ms"],
                    intens["mid_250_4k_db"],
                    f" [DRONE:{reason}]" if is_dr else "",
                )

            _, sf_pc = score_following_lock_detailed(
                guitar_by_clip, accomp_s, accomp_delay_frames=7, max_lag_frames=5
            )
            wg, wa = _align_warm_slice(guitar_by_clip, accomp_s, delay_frames=7)
            _, sw_pc = score_following_lock_detailed(
                wg, wa, accomp_delay_frames=0, max_lag_frames=5, skip_start_frames=0
            )
            for cid in clip_lookup:
                per_clip_seed[cid][str(sd)] = {
                    "full_onset_lock": sf_pc[cid].onset_lock,
                    "warm_onset_lock": sw_pc[cid].onset_lock,
                    "warm_chroma_lock": sw_pc[cid].chroma_lock,
                    **health_s[cid],
                }

        clip_warm_means = {
            cid: round(
                float(np.mean([per_clip_seed[cid][str(s)]["warm_onset_lock"] for s in run_seeds])),
                5,
            )
            for cid in clip_lookup
        }
        clip_full_means = {
            cid: round(
                float(np.mean([per_clip_seed[cid][str(s)]["full_onset_lock"] for s in run_seeds])),
                5,
            )
            for cid in clip_lookup
        }
        mean_mid = float(
            np.mean(
                [
                    per_clip_seed[cid][str(s)]["mid_250_4k_db"]
                    for cid in clip_lookup
                    for s in run_seeds
                ]
            )
        )

        # Switch pairs
        sw_out: dict[str, Any] = {}
        if do_sw:
            sw_gains, sw_ons_prefs, sw_div1, sw_div2, sw_reacts = [], [], [], [], []
            for sp in sw_pairs_6:
                pid = sp["pair_id"]
                ca, cb = sp["clip_a"], sp["clip_b"]
                sw_out[pid] = {}
                for sd in run_seeds:
                    wav, q0, skipped, tm = runner.render_batch2_guitar_cfg(
                        mlxfn_name=m_name,
                        dad_alpha=1.0,
                        guitar_tokens=sw_gtoks[pid],
                        style=style,
                        cfg_scales=cfg_zero,
                        coarse_style=coarse,
                        fine_style=fine,
                        cutoff=cutoff,
                        seed=sd,
                        out_wav_path=part_dir / "wavs" / f"{label}__SW_{pid}__s{sd}.wav",
                        out_q0_path=part_dir / "q0" / f"{label}__SW_{pid}__s{sd}.npy",
                        overwrite=overwrite,
                    )
                    swr = score_switch_response_full(
                        pair_id=pid,
                        guitar_a_48k=guitar_by_clip[ca],
                        guitar_b_48k=guitar_by_clip[cb],
                        accomp_48k=wav,
                        switch_sec=switch_sec,
                        accomp_delay_frames=7,
                        q0_spliced=q0,
                        q0_unspliced_a=unspliced_q0[(ca, sd)],
                    )
                    sw_out[pid][str(sd)] = swr.to_dict()
                    sw_gains.append(swr.switch_gain)
                    sw_ons_prefs.append(swr.post_onset_b_minus_a)
                    if swr.div_1s is not None:
                        sw_div1.append(swr.div_1s)
                    if swr.div_2s is not None:
                        sw_div2.append(swr.div_2s)
                    if swr.reaction_sec is not None:
                        sw_reacts.append(swr.reaction_sec)
            sw_summary = {
                "mean_switch_gain": round(float(np.mean(sw_gains)), 4),
                "mean_post_onset_b_minus_a": round(float(np.mean(sw_ons_prefs)), 4),
                "mean_div_1s": round(float(np.mean(sw_div1)), 4) if sw_div1 else None,
                "mean_div_2s": round(float(np.mean(sw_div2)), 4) if sw_div2 else None,
                "median_reaction_sec": round(float(np.median(sw_reacts)), 2) if sw_reacts else None,
                "reaction_hit_rate": round(len(sw_reacts) / max(1, len(sw_gains)), 3),
                "per_pair": sw_out,
            }
        else:
            sw_summary = None

        arms_out[label] = {
            "coarse": coarse,
            "fine": fine,
            "cutoff": cutoff,
            "mean_full_onset_lock": round(float(np.mean(list(clip_full_means.values()))), 5),
            "mean_warm_onset_lock": round(float(np.mean(list(clip_warm_means.values()))), 5),
            "clip_warm_means": clip_warm_means,
            "clip_full_means": clip_full_means,
            "mean_mid_250_4k_db": round(mean_mid, 2),
            "drone_flags": drones,
            "squeal_flags": squeals,
            "silent_flags": silents,
            "total_renders": len(clip_lookup) * len(run_seeds),
            "mean_step_ms": round(float(np.mean(step_means)), 2),
            "p95_step_ms": round(float(np.max(step_p95s)), 2),
            "switch": sw_summary,
            "per_clip_per_seed": per_clip_seed,
        }

    # Paired comparisons vs s=0
    paired_vs_s0 = {}
    for arm_name in ("StageAPlus_s05", "StageAPlus_s10", "StageAPlus_s15", "StageAPlus_split15"):
        paired_vs_s0[arm_name] = paired_track_bootstrap(
            arms_out[arm_name]["clip_warm_means"],
            arms_out["StageAPlus_s00"]["clip_warm_means"],
            clip_to_track,
        ).to_dict()
    paired_vs_s0["Stock_s10_vs_s00"] = paired_track_bootstrap(
        arms_out["Stock_s10"]["clip_warm_means"],
        arms_out["Stock_s00"]["clip_warm_means"],
        clip_to_track,
    ).to_dict()

    payload = {
        "seeds": list(run_seeds),
        "seconds": seconds,
        "groove_prompt": gp["prompt_id"],
        "arms": arms_out,
        "paired_warm_onset_vs_s0": paired_vs_s0,
    }
    atomic_write_json(part_dir / "bet3_stage1_report.json", payload)
    logger.info("==> [BET 3 DONE] s10 vs s00 warm_onset: %s", paired_vs_s0["StageAPlus_s10"])
    return payload


def run_bet2_seeded_audit(
    runner: FrontierMlxRunner,
    out_dir: Path,
    clips_cfg: dict[str, Any],
    *,
    stock_model: str,
    candidate_model: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    dry_dir: Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Bet 2: 24-clip seeded Input audit (Core, 12-pair Switch, Dose-Response, optional Dry DI)."""
    clips_24 = clips_cfg["clips"]
    clip_lookup = {c["clip_id"]: c for c in clips_24}
    clip_to_track = {c["clip_id"]: c["track_id"] for c in clips_24}
    sw_pairs_12 = clips_cfg["switch_pairs"]
    seconds = float(clips_cfg.get("seconds", 45.0))
    switch_sec = float(clips_cfg.get("switch_sec", 20.0))
    seeds_4 = tuple(seeds[:4])
    seeds_2 = tuple(seeds[:2])

    core_arms = [
        ("Stock_in06", stock_model, 0.6),
        ("Stock_in12", stock_model, 1.2),
        ("StageAPlus_in06", candidate_model, 0.6),
        ("StageAPlus_in12", candidate_model, 1.2),
    ]
    dose_arms = [
        ("StageAPlus_in09", candidate_model, 0.9),
        ("StageAPlus_in20", candidate_model, 2.0),
    ]

    dry_files: list[Path] = discover_audio_files([dry_dir]) if dry_dir and dry_dir.exists() else []
    planned = (
        len(core_arms) * len(clips_24) * len(seeds_4)
        + len(core_arms) * len(sw_pairs_12) * len(seeds_4)
        + len(dose_arms) * len(clips_24) * len(seeds_2)
        + len(core_arms) * len(dry_files) * len(seeds_4)
    )
    if dry_run:
        logger.info("DRY-RUN bet2: %d renders (dry_files=%d)", planned, len(dry_files))
        return {"dry_run": True, "planned_renders": planned, "dry_files": len(dry_files)}

    part_dir = out_dir / "bet2_seeded_audit"
    guitar_by_clip: dict[str, np.ndarray] = {}
    real_band_by_clip: dict[str, np.ndarray] = {}
    real_ref: dict[str, AudioHealthStats] = {}
    guitar_rms_list: list[float] = []
    for c in clips_24:
        cid = c["clip_id"]
        sdir = Path(c["slice_dir"])
        st_sec = float(c["start_sec"])
        gw = load_stem_window(sdir, ("guitar",), st_sec, seconds)
        rb = load_stem_window(sdir, ("bass", "drums", "other"), st_sec, seconds)
        guitar_by_clip[cid] = gw
        real_band_by_clip[cid] = rb
        real_ref[cid] = compute_audio_health_stats(rb)
        guitar_rms_list.append(
            float(20.0 * np.log10(np.sqrt(np.mean(gw.astype(np.float64) ** 2)) + 1e-12))
        )
    median_guitar_rms_db = float(np.median(guitar_rms_list))

    # Real Band reference on all 24 clips
    rb_full_sum, rb_full_pc = score_following_lock_detailed(
        guitar_by_clip, real_band_by_clip, accomp_delay_frames=0, max_lag_frames=5
    )
    rb_wg, rb_wa = _align_warm_slice(guitar_by_clip, real_band_by_clip, delay_frames=0)
    rb_warm_sum, rb_warm_pc = score_following_lock_detailed(
        rb_wg, rb_wa, accomp_delay_frames=0, max_lag_frames=5, skip_start_frames=0
    )

    first_mrt = runner.get_system(stock_model, 1.0)
    gp = clips_cfg["bet2_groove_prompt"]
    groove_wav = load_stem_window(
        Path(gp["slice_dir"]),
        ("bass", "drums", "other"),
        float(gp["start_sec"]),
        float(gp["duration_sec"]),
    )
    style = runner.get_style(f"b2_{gp['prompt_id']}", first_mrt, audio_48k=groove_wav)
    gtoks = {
        cid: runner.encode_guitar_tokens(f"b2_{cid}", gw, first_mrt)
        for cid, gw in guitar_by_clip.items()
    }
    sw_gtoks = {
        sp["pair_id"]: runner.encode_guitar_tokens(
            f"b2_sw_{sp['pair_id']}",
            _splice_guitar_pair(
                guitar_by_clip[sp["clip_a"]], guitar_by_clip[sp["clip_b"]], switch_sec
            ),
            first_mrt,
        )
        for sp in sw_pairs_12
    }

    arms_out: dict[str, Any] = {
        "REAL_BAND": {
            "full_summary": rb_full_sum.to_dict(),
            "warm_summary": rb_warm_sum.to_dict(),
            "clip_warm_means": {cid: rb_warm_pc[cid].onset_lock for cid in clip_lookup},
        }
    }
    unspliced_q0_all: dict[tuple[str, str, int], np.ndarray] = {}

    def _run_stems_arm(
        label: str, m_name: str, cfg_audio: float, run_seeds: tuple[int, ...]
    ) -> dict[str, Any]:
        per_clip_seed: dict[str, dict[str, Any]] = {cid: {} for cid in clip_lookup}
        drones = 0
        squeals = 0
        total_sec = 0.0
        for sd in run_seeds:
            accomp_s: dict[str, np.ndarray] = {}
            health_s: dict[str, Any] = {}
            for cid in clip_lookup:
                wav, q0, skipped, el = runner.render_batch1(
                    mlxfn_name=m_name,
                    dad_alpha=1.0,
                    guitar_tokens=gtoks[cid],
                    style=style,
                    cfg_scales={"musiccoca": 1.4, "audio": cfg_audio, "role": 3.6},
                    seed=sd,
                    out_wav_path=part_dir / "wavs" / f"{label}__{cid}__s{sd}.wav",
                    out_q0_path=part_dir / "q0" / f"{label}__{cid}__s{sd}.npy",
                    overwrite=overwrite,
                )
                total_sec += el
                unspliced_q0_all[(label, cid, sd)] = q0
                accomp_s[cid] = wav
                hst = compute_audio_health_stats(wav, raw_q0=q0)
                is_dr, reason = is_drone_vs_reference(hst, real_ref[cid])
                if is_dr:
                    drones += 1
                if "squeal" in reason:
                    squeals += 1
                intens = compute_intensity_features(wav)
                st_l = compute_audio_health_stats(wav[25 * TARGET_SAMPLE_RATE :], raw_q0=q0[625:])
                health_s[cid] = {
                    "rms_dbfs": hst.rms_dbfs,
                    "mid_250_4k_db": intens["mid_250_4k_db"],
                    "unique_q0": hst.unique_q0,
                    "late_uq0": st_l.unique_q0,
                    "max_repeat_run": hst.max_repeat_run,
                    "tonal_peak_hi_pct": hst.tonal_peak_hi_pct,
                    "drone_flagged": is_dr,
                    "drone_reason": reason,
                }
                logger.info(
                    "[B2-CORE] %-16s %-22s s=%-4d (%s) | rms=%.1f l_uq0=%s%s",
                    label,
                    cid,
                    sd,
                    "SKIP" if skipped else f"{el:.1f}s",
                    hst.rms_dbfs,
                    st_l.unique_q0,
                    f" [DRONE:{reason}]" if is_dr else "",
                )
            _, sf_pc = score_following_lock_detailed(
                guitar_by_clip, accomp_s, accomp_delay_frames=7, max_lag_frames=5
            )
            wg, wa = _align_warm_slice(guitar_by_clip, accomp_s, delay_frames=7)
            _, sw_pc = score_following_lock_detailed(
                wg, wa, accomp_delay_frames=0, max_lag_frames=5, skip_start_frames=0
            )
            for cid in clip_lookup:
                per_clip_seed[cid][str(sd)] = {
                    "full_onset_lock": sf_pc[cid].onset_lock,
                    "warm_onset_lock": sw_pc[cid].onset_lock,
                    "warm_chroma_lock": sw_pc[cid].chroma_lock,
                    **health_s[cid],
                }
        clip_warm_means = {
            cid: round(
                float(np.mean([per_clip_seed[cid][str(s)]["warm_onset_lock"] for s in run_seeds])),
                5,
            )
            for cid in clip_lookup
        }
        clip_full_means = {
            cid: round(
                float(np.mean([per_clip_seed[cid][str(s)]["full_onset_lock"] for s in run_seeds])),
                5,
            )
            for cid in clip_lookup
        }
        return {
            "cfg_audio": cfg_audio,
            "seeds": list(run_seeds),
            "render_sec": round(total_sec, 1),
            "mean_full_onset_lock": round(float(np.mean(list(clip_full_means.values()))), 5),
            "mean_warm_onset_lock": round(float(np.mean(list(clip_warm_means.values()))), 5),
            "clip_warm_means": clip_warm_means,
            "clip_full_means": clip_full_means,
            "drone_flags": drones,
            "squeal_flags": squeals,
            "total_renders": len(clip_lookup) * len(run_seeds),
            "per_clip_per_seed": per_clip_seed,
        }

    # 1. Core 3 arms (24 x 4 = 96 renders each) + incremental checkpoint save!
    for label, m_name, ca in core_arms:
        arms_out[label] = _run_stems_arm(label, m_name, ca, seeds_4)
        atomic_write_json(part_dir / "bet2_partial_report.json", {"arms": arms_out})

    # 2. Switch 12 pairs on Core 3 arms (12 x 4 = 48 renders each)
    switch_out: dict[str, Any] = {}
    for label, m_name, ca in core_arms:
        pair_rows: dict[str, dict[str, Any]] = {}
        pair_gain_means: dict[str, float] = {}
        pair_ons_means: dict[str, float] = {}
        pair_div1_means: dict[str, float] = {}
        pair_div2_means: dict[str, float] = {}
        for sp in sw_pairs_12:
            pid = sp["pair_id"]
            ca_id, cb_id = sp["clip_a"], sp["clip_b"]
            pair_rows[pid] = {}
            gs, os_, d1s, d2s = [], [], [], []
            for sd in seeds_4:
                wav, q0, skipped, el = runner.render_batch1(
                    mlxfn_name=m_name,
                    dad_alpha=1.0,
                    guitar_tokens=sw_gtoks[pid],
                    style=style,
                    cfg_scales={"musiccoca": 1.4, "audio": ca, "role": 3.6},
                    seed=sd,
                    out_wav_path=part_dir / "wavs" / f"{label}__SW_{pid}__s{sd}.wav",
                    out_q0_path=part_dir / "q0" / f"{label}__SW_{pid}__s{sd}.npy",
                    overwrite=overwrite,
                )
                swr = score_switch_response_full(
                    pair_id=pid,
                    guitar_a_48k=guitar_by_clip[ca_id],
                    guitar_b_48k=guitar_by_clip[cb_id],
                    accomp_48k=wav,
                    switch_sec=switch_sec,
                    accomp_delay_frames=7,
                    q0_spliced=q0,
                    q0_unspliced_a=unspliced_q0_all[(label, ca_id, sd)],
                )
                pair_rows[pid][str(sd)] = swr.to_dict()
                gs.append(swr.switch_gain)
                os_.append(swr.post_onset_b_minus_a)
                if swr.div_1s is not None:
                    d1s.append(swr.div_1s)
                if swr.div_2s is not None:
                    d2s.append(swr.div_2s)
                logger.info(
                    "[B2-SW]   %-16s %-26s s=%-4d (%s) | gain=%+.3f ons=%+.3f d1=%.2f d2=%.2f",
                    label,
                    pid,
                    sd,
                    "SKIP" if skipped else f"{el:.1f}s",
                    swr.switch_gain,
                    swr.post_onset_b_minus_a,
                    swr.div_1s or 0.0,
                    swr.div_2s or 0.0,
                )
            pair_gain_means[pid] = round(float(np.mean(gs)), 5)
            pair_ons_means[pid] = round(float(np.mean(os_)), 5)
            pair_div1_means[pid] = round(float(np.mean(d1s)), 5)
            pair_div2_means[pid] = round(float(np.mean(d2s)), 5)
        switch_out[label] = {
            "mean_switch_gain": round(float(np.mean(list(pair_gain_means.values()))), 4),
            "mean_post_onset_b_minus_a": round(float(np.mean(list(pair_ons_means.values()))), 4),
            "mean_div_1s": round(float(np.mean(list(pair_div1_means.values()))), 4),
            "mean_div_2s": round(float(np.mean(list(pair_div2_means.values()))), 4),
            "pair_gain_means": pair_gain_means,
            "pair_ons_means": pair_ons_means,
            "pair_div1_means": pair_div1_means,
            "pair_div2_means": pair_div2_means,
            "per_pair_per_seed": pair_rows,
        }
        atomic_write_json(
            part_dir / "bet2_partial_report.json", {"arms": arms_out, "switch": switch_out}
        )

    # 3. Dose-response (24 x 2 = 48 renders each)
    for label, m_name, ca in dose_arms:
        arms_out[label] = _run_stems_arm(label, m_name, ca, seeds_2)

    # 4. Optional Dry DI Guitar stratum
    dry_out: dict[str, Any] | None = None
    if dry_files:
        dry_guitars: dict[str, np.ndarray] = {}
        dry_gains: dict[str, float] = {}
        n_samp = int(round(seconds * TARGET_SAMPLE_RATE))
        for p in dry_files:
            gw, sr = read_audio_stereo_48k(p)
            assert sr == TARGET_SAMPLE_RATE and gw.shape[1] == TARGET_CHANNELS
            assert gw.shape[0] >= n_samp, f"Dry guitar {p} shorter than {seconds}s."
            seg = gw[:n_samp].astype(np.float64)
            cur_rms = float(20.0 * np.log10(np.sqrt(np.mean(seg * seg)) + 1e-12))
            gain_db = median_guitar_rms_db - cur_rms
            seg = seg * (10.0 ** (gain_db / 20.0))
            pk = float(np.max(np.abs(seg)))
            if pk > 0.98:
                seg = seg * (0.98 / pk)
            dry_guitars[p.stem] = np.ascontiguousarray(seg, dtype=np.float32)
            dry_gains[p.stem] = round(gain_db, 2)
        dry_gtoks = {
            cid: runner.encode_guitar_tokens(f"b2_dry_{cid}", gw, first_mrt)
            for cid, gw in dry_guitars.items()
        }
        dry_arms: dict[str, Any] = {}
        for label, m_name, ca in core_arms:
            pc_seed: dict[str, dict[str, Any]] = {cid: {} for cid in dry_guitars}
            for sd in seeds_4:
                acc_s: dict[str, np.ndarray] = {}
                for cid in dry_guitars:
                    wav, q0, _, _ = runner.render_batch1(
                        mlxfn_name=m_name,
                        dad_alpha=1.0,
                        guitar_tokens=dry_gtoks[cid],
                        style=style,
                        cfg_scales={"musiccoca": 1.4, "audio": ca, "role": 3.6},
                        seed=sd,
                        out_wav_path=part_dir / "wavs" / f"DRY_{label}__{cid}__s{sd}.wav",
                        out_q0_path=part_dir / "q0" / f"DRY_{label}__{cid}__s{sd}.npy",
                        overwrite=overwrite,
                    )
                    acc_s[cid] = wav
                wg, wa = _align_warm_slice(dry_guitars, acc_s, delay_frames=7)
                _, sw_pc = score_following_lock_detailed(
                    wg, wa, accomp_delay_frames=0, max_lag_frames=5, skip_start_frames=0
                )
                for cid in dry_guitars:
                    pc_seed[cid][str(sd)] = {"warm_onset_lock": sw_pc[cid].onset_lock}
            cmeans = {
                cid: round(
                    float(np.mean([pc_seed[cid][str(s)]["warm_onset_lock"] for s in seeds_4])), 5
                )
                for cid in dry_guitars
            }
            dry_arms[label] = {
                "mean_warm_onset_lock": round(float(np.mean(list(cmeans.values()))), 5),
                "clip_warm_means": cmeans,
                "per_clip_per_seed": pc_seed,
            }
        dry_out = {
            "target_rms_dbfs": round(median_guitar_rms_db, 2),
            "applied_gain_db": dry_gains,
            "arms": dry_arms,
        }

    # Paired bootstrap contrasts
    pair_to_track = {sp["pair_id"]: sp["pair_id"] for sp in sw_pairs_12}
    paired_core = {
        "in06_vs_stock": paired_track_bootstrap(
            arms_out["StageAPlus_in06"]["clip_warm_means"],
            arms_out["Stock_in06"]["clip_warm_means"],
            clip_to_track,
        ).to_dict(),
        "in12_vs_stock": paired_track_bootstrap(
            arms_out["StageAPlus_in12"]["clip_warm_means"],
            arms_out["Stock_in06"]["clip_warm_means"],
            clip_to_track,
        ).to_dict(),
        "in12_vs_stock12": paired_track_bootstrap(
            arms_out["StageAPlus_in12"]["clip_warm_means"],
            arms_out["Stock_in12"]["clip_warm_means"],
            clip_to_track,
        ).to_dict(),
        "stock12_vs_stock06": paired_track_bootstrap(
            arms_out["Stock_in12"]["clip_warm_means"],
            arms_out["Stock_in06"]["clip_warm_means"],
            clip_to_track,
        ).to_dict(),
        "in12_vs_in06": paired_track_bootstrap(
            arms_out["StageAPlus_in12"]["clip_warm_means"],
            arms_out["StageAPlus_in06"]["clip_warm_means"],
            clip_to_track,
        ).to_dict(),
        "switch_gain_in12_vs_stock": paired_track_bootstrap(
            switch_out["StageAPlus_in12"]["pair_gain_means"],
            switch_out["Stock_in06"]["pair_gain_means"],
            pair_to_track,
        ).to_dict(),
        "switch_gain_in12_vs_stock12": paired_track_bootstrap(
            switch_out["StageAPlus_in12"]["pair_gain_means"],
            switch_out["Stock_in12"]["pair_gain_means"],
            pair_to_track,
        ).to_dict(),
        "switch_ons_in12_vs_stock": paired_track_bootstrap(
            switch_out["StageAPlus_in12"]["pair_ons_means"],
            switch_out["Stock_in06"]["pair_ons_means"],
            pair_to_track,
        ).to_dict(),
        "switch_ons_in12_vs_stock12": paired_track_bootstrap(
            switch_out["StageAPlus_in12"]["pair_ons_means"],
            switch_out["Stock_in12"]["pair_ons_means"],
            pair_to_track,
        ).to_dict(),
        "switch_div2_in12_vs_stock12": paired_track_bootstrap(
            switch_out["StageAPlus_in12"]["pair_div2_means"],
            switch_out["Stock_in12"]["pair_div2_means"],
            pair_to_track,
        ).to_dict(),
    }

    payload = {
        "seeds": list(seeds_4),
        "seconds": seconds,
        "groove_prompt": gp["prompt_id"],
        "median_guitar_rms_dbfs": round(median_guitar_rms_db, 2),
        "arms": arms_out,
        "switch": switch_out,
        "paired_contrasts": paired_core,
        "dry_guitar": dry_out,
    }
    atomic_write_json(part_dir / "bet2_report.json", payload)
    logger.info("==> [BET 2 DONE] in12 vs stock warm_onset: %s", paired_core["in12_vs_stock"])
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Frontier Bets zero-training local MLX benchmark suite."
    )
    p.add_argument(
        "--parts",
        nargs="+",
        choices=["seed_sd", "bet1", "bet3", "bet2"],
        default=["seed_sd", "bet1", "bet3", "bet2"],
        help="Ordered frontier stages to execute.",
    )
    p.add_argument(
        "--verify-mlx", action="store_true", help="Run fast real-seed + batch-2 dispatch check."
    )
    p.add_argument("--stock-model", default="mrt3_base")
    p.add_argument("--candidate-model", default="mrt3_goose_stageAplus_depth_r64_s3200_b8")
    p.add_argument("--clips-manifest", type=Path, default=Path("configs/bench_clips_24.yaml"))
    p.add_argument(
        "--prompt-manifest", type=Path, default=Path("configs/bench_prompt_ladders.yaml")
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument(
        "--dry-dir", type=Path, default=None, help="Optional dir of 48 kHz stereo dry DI takes."
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/eval/mlx_frontier_bets"))
    p.add_argument("--magenta-home", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args()
    clips_cfg = yaml.safe_load(args.clips_manifest.read_text(encoding="utf-8"))
    ladder_cfg = yaml.safe_load(args.prompt_manifest.read_text(encoding="utf-8"))
    runner = FrontierMlxRunner(magenta_home=args.magenta_home)
    seeds = tuple(int(s) for s in args.seeds)

    t0 = time.perf_counter()
    if args.verify_mlx:
        verify_mlx_mechanics(runner, args.candidate_model, clips_cfg, args.out_dir)

    for part in args.parts:
        if part == "seed_sd":
            run_seed_sd(
                runner,
                args.out_dir,
                clips_cfg,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                seeds=seeds,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
        elif part == "bet1":
            run_bet1_prompt_ladder(
                runner,
                args.out_dir,
                clips_cfg,
                ladder_cfg,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                seeds=seeds,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
        elif part == "bet3":
            run_bet3_guitar_cfg(
                runner,
                args.out_dir,
                clips_cfg,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                seeds=seeds,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
        elif part == "bet2":
            run_bet2_seeded_audit(
                runner,
                args.out_dir,
                clips_cfg,
                stock_model=args.stock_model,
                candidate_model=args.candidate_model,
                seeds=seeds,
                dry_dir=args.dry_dir,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )

    logger.info("All requested frontier parts completed in %.1fs.", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
