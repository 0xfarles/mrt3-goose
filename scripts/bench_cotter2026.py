#!/usr/bin/env python3
"""Symmetric local Apple Silicon MLX benchmark for Pure 4-Piece Cotter 2026 & Combined adapters.

Evaluates Stock MRT3, Stage A+ (Ben era), Pure Cotter 2026 (`drop1` and `drop0`), and
Combined Ben+Cotter 2026 on 10 strictly held-out 45.0s Cotter 2026 clips across all 5
locked holdout tracks, driven by a strictly non-holdout Cotter 2026 Accomp-Only groove
prompt (`0 dB`, `10.0s`, `Style 1.4 k=4`, `Coherence 1.0`, `Role 3.6`).

Measures:
  1. Guitar-following lock (`warm` 15-45s, `full` 0-45s, `cold` 0-15s) with paired
     track-clustered bootstrap CIs vs Stock (matched Input) and Stage A+.
  2. Full DSP audio health (drones, squeals, silence, RMS, crest factor).
  3. MusicCoCa style & era similarity (clip-matched real Cotter 2026 accomp cosine,
     Cotter 2026 centroid vs Ben Stage A+ centroid).

All renders are cached on disk (`wavs/` + `q0/`) and reports are written atomically so
runs are 100% resumable.
"""

from __future__ import annotations

import argparse
import gc
import logging
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE
from mrt3_goose.export.a2a_presets import LiveMusicCoCaEncoder
from mrt3_goose.export.following_metrics import (
    FRAME_HOP_SAMPLES,
    paired_track_bootstrap,
    score_following_lock_detailed,
)
from mrt3_goose.export.mlx_bench_core import (
    FrontierMlxRunner,
    atomic_write_json,
    load_stem_window,
)
from mrt3_goose.export.musiccoca_gates import (
    compute_audio_health_stats,
    is_drone_vs_reference,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    mlxfn_name: str
    cfg_audio: float
    cfg_style: float = 1.4
    cfg_role: float = 3.6
    dad_alpha: float = 1.0
    style_rvq_levels: int = 4


ALL_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("Stock_in06", "mrt3_base", cfg_audio=0.6),
    ArmSpec("Stock_in12", "mrt3_base", cfg_audio=1.2),
    ArmSpec("StageAPlus_in12", "mrt3_goose_stageAplus_depth_r64_s3200_b8", cfg_audio=1.2),
    ArmSpec("Cotter26_drop1_in06", "mrt3_goose_cotter26_r64_drop1_s2400_b8", cfg_audio=0.6),
    ArmSpec("Cotter26_drop0_in06", "mrt3_goose_cotter26_r64_drop0_s2400_b8", cfg_audio=0.6),
    ArmSpec("Cotter26_drop0_in12", "mrt3_goose_cotter26_r64_drop0_s2400_b8", cfg_audio=1.2),
    ArmSpec("Cotter26_drop0_s0400_in06", "mrt3_goose_cotter26_r64_drop0_s0400_b8", cfg_audio=0.6),
    ArmSpec("Cotter26_drop0_s0400_in12", "mrt3_goose_cotter26_r64_drop0_s0400_b8", cfg_audio=1.2),
    ArmSpec("Combined_in12", "mrt3_goose_combined_ben_cotter26_r64_s3200_b8", cfg_audio=1.2),
)


def _align_window(
    guitar_by_clip: Mapping[str, np.ndarray],
    accomp_by_clip: Mapping[str, np.ndarray],
    *,
    delay_frames: int,
    start_sec: float,
    end_sec: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    d_samp = int(delay_frames) * FRAME_HOP_SAMPLES
    s0 = int(round(start_sec * TARGET_SAMPLE_RATE))
    s1 = None if end_sec is None else int(round(end_sec * TARGET_SAMPLE_RATE))
    out_g: dict[str, np.ndarray] = {}
    out_a: dict[str, np.ndarray] = {}
    for cid, g in guitar_by_clip.items():
        a = accomp_by_clip[cid]
        if d_samp > 0:
            a_pad = np.concatenate(
                [np.zeros((d_samp, TARGET_CHANNELS), dtype=np.float32), a], axis=0
            )[: g.shape[0]]
        else:
            a_pad = a[: g.shape[0]]
        out_g[cid] = g[s0:s1]
        out_a[cid] = a_pad[s0:s1]
    return out_g, out_a


def _embed_warm_30s(encoder: LiveMusicCoCaEncoder, wav_48k: np.ndarray) -> np.ndarray:
    """Mean-pooled unit-norm MusicCoCa embedding across three 10s chunks of `[15:45]`."""
    s15 = int(round(15.0 * TARGET_SAMPLE_RATE))
    win = int(round(10.0 * TARGET_SAMPLE_RATE))
    vecs: list[np.ndarray] = []
    for k in range(3):
        lo = s15 + k * win
        hi = lo + win
        if hi <= wav_48k.shape[0]:
            v = encoder.embed_audio(wav_48k[lo:hi])
            n = float(np.linalg.norm(v))
            if n > 1e-12:
                vecs.append(v / n)
    assert vecs, f"Clip too short for warm 30s MusicCoCa embedding: {wav_48k.shape}"
    mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
    return (mean_v / max(float(np.linalg.norm(mean_v)), 1e-12)).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    )


def _release_mlx_models(runner: FrontierMlxRunner) -> None:
    runner._systems.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_cotter2026.py",
        description="Symmetric local MLX benchmark for Pure Cotter 2026 & Combined adapters.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/bench_cotter2026.yaml"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval/mlx_bench_cotter2026"),
    )
    p.add_argument(
        "--report-name",
        type=str,
        default="cotter2026_bench_report.json",
        help="Output JSON filename inside --out-dir.",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 1337],
    )
    p.add_argument(
        "--arms",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of arm IDs to run.",
    )
    p.add_argument(
        "--clips-limit",
        type=int,
        default=None,
        help="Optional limit on number of clips (for smoke tests).",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dur_sec = float(cfg["seconds"])
    clips = list(cfg["clips"])
    if args.clips_limit is not None:
        clips = clips[: args.clips_limit]

    arm_map = {a.arm_id: a for a in ALL_ARMS}
    if args.arms:
        arms = [arm_map[aid] for aid in args.arms]
    else:
        arms = list(ALL_ARMS)

    prompt_cfg = cfg["cotter26_groove_prompt"]
    prompt_dir = Path(prompt_cfg["slice_dir"])
    assert prompt_dir.is_dir(), f"Missing prompt slice_dir: {prompt_dir}"

    clip_to_track = {c["clip_id"]: c["track_id"] for c in clips}
    guitar_by_clip: dict[str, np.ndarray] = {}
    real_accomp_by_clip: dict[str, np.ndarray] = {}
    for c in clips:
        cid = c["clip_id"]
        sdir = Path(c["slice_dir"])
        t0 = float(c["start_sec"])
        guitar_by_clip[cid] = load_stem_window(sdir, ("guitar",), t0, dur_sec)
        real_accomp_by_clip[cid] = load_stem_window(
            sdir, ("bass", "drums", "other"), t0, dur_sec
        )

    prompt_wav = load_stem_window(
        prompt_dir,
        ("bass", "drums", "other"),
        float(prompt_cfg["start_sec"]),
        float(prompt_cfg["duration_sec"]),
    )

    if args.dry_run:
        n_renders = len(clips) * len(args.seeds) * len(arms)
        print(
            f"Dry-run OK: {len(clips)} clips x {len(args.seeds)} seeds x {len(arms)} arms = "
            f"{n_renders} renders | prompt={prompt_cfg['prompt_id']} | out_dir={args.out_dir}"
        )
        return 0

    out_dir: Path = args.out_dir
    wav_root = out_dir / "wavs"
    q0_root = out_dir / "q0"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real band reference ceiling + audio health + MusicCoCa centroids
    real_full_sum, real_full_clips = score_following_lock_detailed(
        guitar_by_clip, real_accomp_by_clip, accomp_delay_frames=0
    )
    rw_g, rw_a = _align_window(guitar_by_clip, real_accomp_by_clip, delay_frames=0, start_sec=15.0)
    real_warm_sum, real_warm_clips = score_following_lock_detailed(
        rw_g, rw_a, accomp_delay_frames=0
    )
    rc_g, rc_a = _align_window(
        guitar_by_clip, real_accomp_by_clip, delay_frames=0, start_sec=0.0, end_sec=15.0
    )
    real_cold_sum, _ = score_following_lock_detailed(rc_g, rc_a, accomp_delay_frames=0)

    real_health_by_clip = {
        cid: compute_audio_health_stats(wav) for cid, wav in real_accomp_by_clip.items()
    }

    logger.info("Computing MusicCoCa reference embeddings (Cotter 2026 + Ben Stage A+)...")
    mc_enc = LiveMusicCoCaEncoder(lazy=False)
    real_cotter_embs: dict[str, np.ndarray] = {
        cid: _embed_warm_30s(mc_enc, wav) for cid, wav in real_accomp_by_clip.items()
    }
    cotter_centroid = np.mean(np.stack(list(real_cotter_embs.values()), axis=0), axis=0)
    cotter_centroid = cotter_centroid / max(float(np.linalg.norm(cotter_centroid)), 1e-12)

    ben_embs: list[np.ndarray] = []
    for bdir_str in cfg.get("ben_reference_slices", []):
        bdir = Path(bdir_str)
        if bdir.is_dir():
            bw = load_stem_window(bdir, ("bass", "drums", "other"), 0.0, 45.0)
            ben_embs.append(_embed_warm_30s(mc_enc, bw))
    ben_centroid = None
    if ben_embs:
        ben_centroid = np.mean(np.stack(ben_embs, axis=0), axis=0)
        ben_centroid = ben_centroid / max(float(np.linalg.norm(ben_centroid)), 1e-12)
        logger.info(
            "Cotter26 vs Ben centroid cosine = %.4f (%d Ben ref slices)",
            _cosine(cotter_centroid, ben_centroid),
            len(ben_embs),
        )

    # 2. Render & score arm-by-arm (grouping by model to avoid RAM bloat)
    runner = FrontierMlxRunner()
    encoded_guitar: dict[str, np.ndarray] = {}
    prompt_style_cache: dict[str, Any] = {}

    arms_by_model: dict[str, list[ArmSpec]] = {}
    for arm in arms:
        arms_by_model.setdefault(arm.mlxfn_name, []).append(arm)

    arm_reports: dict[str, dict[str, Any]] = {}
    per_clip_warm_by_arm: dict[str, dict[str, float]] = {}
    per_clip_full_by_arm: dict[str, dict[str, float]] = {}
    per_clip_cold_by_arm: dict[str, dict[str, float]] = {}
    per_clip_cos_real_by_arm: dict[str, dict[str, float]] = {}

    t_bench_start = time.perf_counter()
    for mlxfn_name, model_arms in arms_by_model.items():
        mrt = runner.get_system(mlxfn_name, model_arms[0].dad_alpha)
        if not encoded_guitar:
            logger.info("Encoding %d guitar clips via SpectroStream...", len(clips))
            for c in clips:
                cid = c["clip_id"]
                encoded_guitar[cid] = runner.encode_guitar_tokens(cid, guitar_by_clip[cid], mrt)
        style_obj = prompt_style_cache.get(mlxfn_name)
        if style_obj is None:
            style_obj = runner.get_style(
                prompt_cfg["prompt_id"], mrt, audio_48k=prompt_wav
            )
            prompt_style_cache[mlxfn_name] = style_obj

        for arm in model_arms:
            logger.info(
                "=== ARM %s (%s, audio=%.2f, style=%.2f k=%d, alpha=%.2f) ===",
                arm.arm_id,
                arm.mlxfn_name,
                arm.cfg_audio,
                arm.cfg_style,
                arm.style_rvq_levels,
                arm.dad_alpha,
            )
            cfg_scales = {
                "musiccoca": arm.cfg_style,
                "audio": arm.cfg_audio,
                "role": arm.cfg_role,
            }
            seed_warm_locks: list[float] = []
            seed_full_locks: list[float] = []
            seed_cold_locks: list[float] = []
            clip_warm_acc: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
            clip_full_acc: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
            clip_cold_acc: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
            clip_cos_real_acc: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
            clip_cos_cotter_acc: list[float] = []
            clip_cos_ben_acc: list[float] = []

            drones = 0
            squeals = 0
            silents = 0
            flagged_reasons: list[str] = []
            rms_vals: list[float] = []
            crest_vals: list[float] = []
            bass_pcts: list[float] = []
            mid_pcts: list[float] = []
            high_pcts: list[float] = []
            cached_n = 0
            rendered_n = 0
            total_render_sec = 0.0

            for seed in args.seeds:
                seed_wavs: dict[str, np.ndarray] = {}
                for c in clips:
                    cid = c["clip_id"]
                    w_path = wav_root / arm.arm_id / f"{cid}__s{seed}.wav"
                    q_path = q0_root / arm.arm_id / f"{cid}__s{seed}.npy"
                    wav, q0, was_cached, dt = runner.render_batch1(
                        mlxfn_name=arm.mlxfn_name,
                        dad_alpha=arm.dad_alpha,
                        guitar_tokens=encoded_guitar[cid],
                        style=style_obj,
                        role="bass+drums+other",
                        cfg_scales=cfg_scales,
                        seed=seed,
                        style_rvq_levels=arm.style_rvq_levels,
                        out_wav_path=w_path,
                        out_q0_path=q_path,
                        overwrite=args.overwrite,
                    )
                    if was_cached:
                        cached_n += 1
                    else:
                        rendered_n += 1
                        total_render_sec += dt
                    seed_wavs[cid] = wav

                    h = compute_audio_health_stats(wav, raw_q0=q0)
                    flagged, reason = is_drone_vs_reference(h, real_health_by_clip[cid])
                    if flagged:
                        flagged_reasons.append(f"{cid}__s{seed}:{reason}")
                        if "squeal" in reason:
                            squeals += 1
                        if "silent" in reason:
                            silents += 1
                        if any(k in reason for k in ("top1", "uq0", "run")):
                            drones += 1
                    rms_vals.append(float(h.rms_dbfs))
                    bass_pcts.append(float(h.bass_pct))
                    mid_pcts.append(float(h.mid_pct))
                    high_pcts.append(float(h.high_pct))
                    peak = float(np.max(np.abs(wav)))
                    rms_lin = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
                    crest_vals.append(float(20.0 * np.log10(max(peak, 1e-12) / rms_lin)))

                    emb = _embed_warm_30s(mc_enc, wav)
                    clip_cos_real_acc[cid].append(_cosine(emb, real_cotter_embs[cid]))
                    clip_cos_cotter_acc.append(_cosine(emb, cotter_centroid))
                    if ben_centroid is not None:
                        clip_cos_ben_acc.append(_cosine(emb, ben_centroid))

                full_s, full_pc = score_following_lock_detailed(
                    guitar_by_clip, seed_wavs, accomp_delay_frames=7
                )
                wg, wa = _align_window(
                    guitar_by_clip, seed_wavs, delay_frames=7, start_sec=15.0
                )
                warm_s, warm_pc = score_following_lock_detailed(
                    wg, wa, accomp_delay_frames=0
                )
                cg, ca = _align_window(
                    guitar_by_clip, seed_wavs, delay_frames=7, start_sec=0.0, end_sec=15.0
                )
                cold_s, cold_pc = score_following_lock_detailed(cg, ca, accomp_delay_frames=0)

                seed_warm_locks.append(float(warm_s.onset_lock))
                seed_full_locks.append(float(full_s.onset_lock))
                seed_cold_locks.append(float(cold_s.onset_lock))
                for pc in warm_pc.values():
                    clip_warm_acc[pc.clip_id].append(float(pc.onset_lock))
                for pc in full_pc.values():
                    clip_full_acc[pc.clip_id].append(float(pc.onset_lock))
                for pc in cold_pc.values():
                    clip_cold_acc[pc.clip_id].append(float(pc.onset_lock))

            n_tot = len(clips) * len(args.seeds)
            per_clip_warm = {cid: float(np.mean(vs)) for cid, vs in clip_warm_acc.items()}
            per_clip_full = {cid: float(np.mean(vs)) for cid, vs in clip_full_acc.items()}
            per_clip_cold = {cid: float(np.mean(vs)) for cid, vs in clip_cold_acc.items()}
            per_clip_cos_real = {
                cid: float(np.mean(vs)) for cid, vs in clip_cos_real_acc.items()
            }
            per_clip_warm_by_arm[arm.arm_id] = per_clip_warm
            per_clip_full_by_arm[arm.arm_id] = per_clip_full
            per_clip_cold_by_arm[arm.arm_id] = per_clip_cold
            per_clip_cos_real_by_arm[arm.arm_id] = per_clip_cos_real

            cos_cotter = float(np.mean(clip_cos_cotter_acc))
            cos_ben = float(np.mean(clip_cos_ben_acc)) if clip_cos_ben_acc else None
            era_delta = (cos_cotter - cos_ben) if cos_ben is not None else None

            arm_reports[arm.arm_id] = {
                "spec": asdict(arm),
                "n_renders": n_tot,
                "rendered_new": rendered_n,
                "cached": cached_n,
                "mean_render_sec": round(total_render_sec / max(1, rendered_n), 2),
                "warm_onset_lock": round(float(np.mean(seed_warm_locks)), 5),
                "full_onset_lock": round(float(np.mean(seed_full_locks)), 5),
                "cold_onset_lock": round(float(np.mean(seed_cold_locks)), 5),
                "drone_count": drones,
                "squeal_count": squeals,
                "silent_count": silents,
                "flagged_count": len(flagged_reasons),
                "flagged_reasons": flagged_reasons,
                "rms_dbfs": round(float(np.mean(rms_vals)), 2),
                "crest_db": round(float(np.mean(crest_vals)), 2),
                "bass_pct": round(float(np.mean(bass_pcts)), 1),
                "mid_pct": round(float(np.mean(mid_pcts)), 1),
                "high_pct": round(float(np.mean(high_pcts)), 1),
                "cos_to_real_clip": round(float(np.mean(list(per_clip_cos_real.values()))), 5),
                "cos_to_cotter26_centroid": round(cos_cotter, 5),
                "cos_to_ben_centroid": round(cos_ben, 5) if cos_ben is not None else None,
                "era_cotter_minus_ben": round(era_delta, 5) if era_delta is not None else None,
                "per_clip_warm_onset_lock": {k: round(v, 5) for k, v in per_clip_warm.items()},
                "per_clip_cold_onset_lock": {k: round(v, 5) for k, v in per_clip_cold.items()},
                "per_clip_cos_real": {k: round(v, 5) for k, v in per_clip_cos_real.items()},
            }
            logger.info(
                "  -> %s | warm=%+.4f full=%+.4f cold=%+.4f | drones=%d/%d squeals=%d | "
                "cos_real=%.4f era(C-B)=%+.4f | rms=%.1f dB (%.1fs/clip)",
                arm.arm_id,
                arm_reports[arm.arm_id]["warm_onset_lock"],
                arm_reports[arm.arm_id]["full_onset_lock"],
                arm_reports[arm.arm_id]["cold_onset_lock"],
                drones,
                n_tot,
                squeals,
                arm_reports[arm.arm_id]["cos_to_real_clip"],
                era_delta or 0.0,
                arm_reports[arm.arm_id]["rms_dbfs"],
                arm_reports[arm.arm_id]["mean_render_sec"],
            )

            # Flush incremental progress after every arm
            atomic_write_json(
                out_dir / args.report_name,
                {
                    "status": "in_progress",
                    "clips": [c["clip_id"] for c in clips],
                    "seeds": list(args.seeds),
                    "prompt": prompt_cfg,
                    "real_band": {
                        "warm_onset_lock": round(float(real_warm_sum.onset_lock), 5),
                        "full_onset_lock": round(float(real_full_sum.onset_lock), 5),
                        "cold_onset_lock": round(float(real_cold_sum.onset_lock), 5),
                        "rms_dbfs": round(
                            float(np.mean([h.rms_dbfs for h in real_health_by_clip.values()])), 2
                        ),
                        "bass_pct": round(
                            float(np.mean([h.bass_pct for h in real_health_by_clip.values()])), 1
                        ),
                        "mid_pct": round(
                            float(np.mean([h.mid_pct for h in real_health_by_clip.values()])), 1
                        ),
                        "high_pct": round(
                            float(np.mean([h.high_pct for h in real_health_by_clip.values()])), 1
                        ),
                    },
                    "arms": arm_reports,
                },
            )

        _release_mlx_models(runner)

    # 3. Paired track-clustered bootstrap comparisons
    comparisons: dict[str, dict[str, Any]] = {}
    pairs = [
        ("Cotter26_drop0_in06", "Cotter26_drop1_in06"),
        ("Cotter26_drop0_in06", "Stock_in06"),
        ("Cotter26_drop0_in12", "Stock_in12"),
        ("Cotter26_drop0_in12", "StageAPlus_in12"),
        ("Cotter26_drop0_in12", "Cotter26_drop0_in06"),
        ("Cotter26_drop0_s0400_in12", "Cotter26_drop0_s0400_in06"),
        ("Cotter26_drop0_s0400_in12", "Cotter26_drop0_in12"),
        ("Cotter26_drop0_s0400_in06", "Cotter26_drop0_in06"),
        ("Cotter26_drop0_s0400_in12", "Stock_in12"),
        ("Cotter26_drop0_s0400_in06", "Stock_in06"),
        ("Stock_in12", "Stock_in06"),
        ("Combined_in12", "Stock_in12"),
        ("Combined_in12", "StageAPlus_in12"),
        ("Combined_in12", "Cotter26_drop0_in12"),
        ("StageAPlus_in12", "Stock_in12"),
    ]
    for a_id, b_id in pairs:
        if a_id in per_clip_warm_by_arm and b_id in per_clip_warm_by_arm:
            comparisons[f"{a_id}__vs__{b_id}"] = {
                "warm_onset": asdict(
                    paired_track_bootstrap(
                        per_clip_warm_by_arm[a_id], per_clip_warm_by_arm[b_id], clip_to_track
                    )
                ),
                "full_onset": asdict(
                    paired_track_bootstrap(
                        per_clip_full_by_arm[a_id], per_clip_full_by_arm[b_id], clip_to_track
                    )
                ),
                "cold_onset": asdict(
                    paired_track_bootstrap(
                        per_clip_cold_by_arm[a_id], per_clip_cold_by_arm[b_id], clip_to_track
                    )
                ),
                "cos_real_clip": asdict(
                    paired_track_bootstrap(
                        per_clip_cos_real_by_arm[a_id],
                        per_clip_cos_real_by_arm[b_id],
                        clip_to_track,
                    )
                ),
            }

    final_report = {
        "status": "complete",
        "elapsed_sec": round(time.perf_counter() - t_bench_start, 1),
        "clips": [c["clip_id"] for c in clips],
        "seeds": list(args.seeds),
        "prompt": prompt_cfg,
        "real_band": {
            "warm_onset_lock": round(float(real_warm_sum.onset_lock), 5),
            "full_onset_lock": round(float(real_full_sum.onset_lock), 5),
            "cold_onset_lock": round(float(real_cold_sum.onset_lock), 5),
            "rms_dbfs": round(
                float(np.mean([h.rms_dbfs for h in real_health_by_clip.values()])), 2
            ),
            "bass_pct": round(
                float(np.mean([h.bass_pct for h in real_health_by_clip.values()])), 1
            ),
            "mid_pct": round(
                float(np.mean([h.mid_pct for h in real_health_by_clip.values()])), 1
            ),
            "high_pct": round(
                float(np.mean([h.high_pct for h in real_health_by_clip.values()])), 1
            ),
            "per_clip_warm_onset_lock": {
                pc.clip_id: round(float(pc.onset_lock), 5) for pc in real_warm_clips.values()
            },
            "per_clip_full_onset_lock": {
                pc.clip_id: round(float(pc.onset_lock), 5) for pc in real_full_clips.values()
            },
        },
        "arms": arm_reports,
        "paired_comparisons": comparisons,
    }
    atomic_write_json(out_dir / args.report_name, final_report)
    logger.info(
        "Cotter 2026 MLX benchmark complete in %.1fs -> %s",
        final_report["elapsed_sec"],
        out_dir / args.report_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
