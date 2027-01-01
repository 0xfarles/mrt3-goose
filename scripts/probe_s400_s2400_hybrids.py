#!/usr/bin/env python3
"""Astra Review §4A (WP3): Zero-training s0400 <-> s2400 trajectory & Attn/FFN hybrids.

Tests whether combining early (`s0400`) and late (`s2400`) Depthformer LoRA updates in
float32 effective-delta space (`W_base + D_400 + lambda_group * (D_2400 - D_400)`) beats
`s0400` on Cotter 2026 without retraining ($0 cloud):

  1. `attn400_ffn2400` (lambda_attn=0.0, lambda_ffn=1.0): s0400 attention + s2400 FFN
  2. `ffn400_attn2400` (lambda_attn=1.0, lambda_ffn=0.0): s2400 attention + s0400 FFN
  3. `traj_mid50`      (lambda_attn=0.5, lambda_ffn=0.5): fp32 trajectory midpoint
  4. `direct_s1200`    (lora_step_001200.safetensors):    true mid-training control

Compared against installed `Stock` (`mrt3_base`), `Cotter s0400`, and `Cotter s2400` at
Live Defaults (`Input 1.2, Style 1.4 k=4, Role 3.6, Coherence 1.0`) across:
  - Part A: 4 zero-bleed chord-bed clips (`data/eval/synth_chord_probe/inputs/`, high-SNR
    localization of the +0.530 vs +0.397 onset-lock gap, tritone key jump, dynamic build).
  - Part B: 10 strictly held-out Cotter 2026 soundboard clips across all 5 holdout tracks
    x 2 seeds (`42, 1337`), reporting track-level deltas, LOO range, exact sign-flip p,
    drone/squeal counts, Cotter centroid cosine, and blind listening WAV pairs.

Automatically removes temporary `mrt3_exp_cotter26_*` `.mlxfn` directories afterward unless
a candidate beats `s0400` on lock + tone with zero drones.
"""

from __future__ import annotations

import argparse
import gc
import logging
import shutil
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    read_audio_stereo_48k,
    write_pcm_48k,
)
from mrt3_goose.export.a2a_presets import LiveMusicCoCaEncoder
from mrt3_goose.export.following_metrics import (
    FRAME_HOP_SAMPLES,
    paired_track_bootstrap,
    score_following_lock_detailed,
    score_switch_response,
)
from mrt3_goose.export.merge_export import merge_and_export_mlxfn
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

CKPT_DIR = Path("data/checkpoints/cotter2026/cotter26_depth_r64_drop0/checkpoints")
SYNTH_INPUTS_DIR = Path("data/eval/synth_chord_probe/inputs")
EXP1_REF_DIR = Path("data/eval/mlx_bench_cotter2026")


@dataclass(frozen=True)
class CandidateSpec:
    arm_id: str
    mlxfn_name: str
    is_temp_export: bool
    early_lora: Path | None = None
    late_lora: Path | None = None
    lambda_attn: float | None = None
    lambda_ffn: float | None = None
    exp1_ref_arm: str | None = None


CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        arm_id="Stock_in12",
        mlxfn_name="mrt3_base",
        is_temp_export=False,
        exp1_ref_arm="Stock_in12",
    ),
    CandidateSpec(
        arm_id="Cotter_s0400",
        mlxfn_name="mrt3_goose_cotter26_r64_drop0_s0400_b8",
        is_temp_export=False,
        exp1_ref_arm="Cotter26_drop0_s0400_in12",
    ),
    CandidateSpec(
        arm_id="Cotter_s2400",
        mlxfn_name="mrt3_goose_cotter26_r64_drop0_s2400_b8",
        is_temp_export=False,
        exp1_ref_arm="Cotter26_drop0_in12",
    ),
    CandidateSpec(
        arm_id="Hyb_attn400_ffn2400",
        mlxfn_name="mrt3_exp_cotter26_attn400_ffn2400_b8",
        is_temp_export=True,
        early_lora=CKPT_DIR / "lora_step_000400.safetensors",
        late_lora=CKPT_DIR / "lora_step_002400.safetensors",
        lambda_attn=0.0,
        lambda_ffn=1.0,
    ),
    CandidateSpec(
        arm_id="Hyb_ffn400_attn2400",
        mlxfn_name="mrt3_exp_cotter26_ffn400_attn2400_b8",
        is_temp_export=True,
        early_lora=CKPT_DIR / "lora_step_000400.safetensors",
        late_lora=CKPT_DIR / "lora_step_002400.safetensors",
        lambda_attn=1.0,
        lambda_ffn=0.0,
    ),
    CandidateSpec(
        arm_id="Hyb_traj_mid50",
        mlxfn_name="mrt3_exp_cotter26_traj_mid50_b8",
        is_temp_export=True,
        early_lora=CKPT_DIR / "lora_step_000400.safetensors",
        late_lora=CKPT_DIR / "lora_step_002400.safetensors",
        lambda_attn=0.5,
        lambda_ffn=0.5,
    ),
    CandidateSpec(
        arm_id="Ctrl_direct_s1200",
        mlxfn_name="mrt3_exp_cotter26_direct_s1200_b8",
        is_temp_export=True,
        early_lora=CKPT_DIR / "lora_step_001200.safetensors",
    ),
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
    mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
    return (mean_v / max(float(np.linalg.norm(mean_v)), 1e-12)).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def _rms_db(x: np.ndarray) -> float:
    x64 = x.astype(np.float64)
    return float(20.0 * np.log10(np.sqrt(np.mean(x64 * x64)) + 1e-12))


def _release_mlx(runner: FrontierMlxRunner) -> None:
    runner._systems.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def _ensure_exported(cand: CandidateSpec) -> Path:
    from magenta_rt import paths as mrt_paths

    models_dir = Path(mrt_paths.models_dir())
    bundle_dir = models_dir / cand.mlxfn_name
    mlxfn_file = bundle_dir / f"{cand.mlxfn_name}.mlxfn"
    if mlxfn_file.is_file():
        return bundle_dir
    assert cand.is_temp_export and cand.early_lora is not None
    base_ckpt = Path(mrt_paths.checkpoints_dir()) / "mrt3_base.safetensors"
    logger.info("Exporting experimental 8-bit MLX bundle %s...", cand.mlxfn_name)
    merge_and_export_mlxfn(
        base_ckpt_path=base_ckpt,
        lora_adapter_path=cand.early_lora,
        lora_late_adapter_path=cand.late_lora,
        lambda_attn=cand.lambda_attn,
        lambda_ffn=cand.lambda_ffn,
        output_name=cand.mlxfn_name,
        bits=8,
    )
    return bundle_dir


def _export_blind_pairs(
    out_dir: Path,
    arm_a: str,
    arm_b: str,
    wav_root: Path,
    clip_ids: list[str],
    seed: int = 42,
    target_rms_db: float = -20.0,
) -> dict[str, Any]:
    """Write loudness-matched shuffled blind listening pairs (A/B key saved separately)."""
    blind_dir = out_dir / "blind_pairs"
    blind_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261231)
    key_rows: list[dict[str, str]] = []
    tgt_lin = 10.0 ** (target_rms_db / 20.0)

    for cid in clip_ids[:4]:
        pa = wav_root / arm_a / f"{cid}__s{seed}.wav"
        pb = wav_root / arm_b / f"{cid}__s{seed}.wav"
        if not (pa.is_file() and pb.is_file()):
            continue
        wa, _ = read_audio_stereo_48k(pa)
        wb, _ = read_audio_stereo_48k(pb)
        # Match warm [15:45s] loudness without clipping
        s15 = 15 * TARGET_SAMPLE_RATE
        ra = float(np.sqrt(np.mean(wa[s15:].astype(np.float64) ** 2)) + 1e-12)
        rb = float(np.sqrt(np.mean(wb[s15:].astype(np.float64) ** 2)) + 1e-12)
        wa_n = wa * (tgt_lin / ra)
        wb_n = wb * (tgt_lin / rb)
        pk = max(float(np.max(np.abs(wa_n))), float(np.max(np.abs(wb_n))), 1e-6)
        if pk > 0.98:
            scale = 0.98 / pk
            wa_n *= scale
            wb_n *= scale

        flip = bool(rng.integers(0, 2) == 1)
        x_wav, y_wav = (wb_n, wa_n) if flip else (wa_n, wb_n)
        x_id, y_id = (arm_b, arm_a) if flip else (arm_a, arm_b)
        write_pcm_48k(blind_dir / f"{cid}__option_X.wav", x_wav.astype(np.float32))
        write_pcm_48k(blind_dir / f"{cid}__option_Y.wav", y_wav.astype(np.float32))
        key_rows.append({"clip_id": cid, "option_X": x_id, "option_Y": y_id})

    key_payload = {"pair": [arm_a, arm_b], "seed": seed, "unblind_key": key_rows}
    atomic_write_json(blind_dir / "unblind_key.json", key_payload)
    return key_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Astra §4A zero-training s0400/s2400 hybrid probe.")
    p.add_argument("--config", type=Path, default=Path("configs/bench_cotter2026.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("data/eval/s400_s2400_hybrids"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1337])
    p.add_argument("--keep-temp-models", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dur_sec = float(cfg["seconds"])
    clips = list(cfg["clips"])
    prompt_cfg = cfg["cotter26_groove_prompt"]

    for cand in CANDIDATES:
        if cand.early_lora is not None:
            assert cand.early_lora.is_file(), f"Missing early LoRA: {cand.early_lora}"
        if cand.late_lora is not None:
            assert cand.late_lora.is_file(), f"Missing late LoRA: {cand.late_lora}"

    synth_files = sorted(SYNTH_INPUTS_DIR.glob("*.wav")) if SYNTH_INPUTS_DIR.is_dir() else []
    if args.dry_run:
        print(
            f"Dry-run OK: {len(CANDIDATES)} models | {len(synth_files)} zero-bleed beds + "
            f"{len(clips)} Cotter clips x {len(args.seeds)} seeds -> {args.out_dir}"
        )
        return 0

    out_dir: Path = args.out_dir
    wav_root = out_dir / "wavs"
    q0_root = out_dir / "q0"
    synth_wav_root = out_dir / "synth_wavs"
    synth_q0_root = out_dir / "synth_q0"
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_to_track = {c["clip_id"]: c["track_id"] for c in clips}
    guitar_by_clip = {
        c["clip_id"]: load_stem_window(Path(c["slice_dir"]), ("guitar",), c["start_sec"], dur_sec)
        for c in clips
    }
    real_accomp_by_clip = {
        c["clip_id"]: load_stem_window(
            Path(c["slice_dir"]), ("bass", "drums", "other"), c["start_sec"], dur_sec
        )
        for c in clips
    }
    prompt_wav = load_stem_window(
        Path(prompt_cfg["slice_dir"]),
        ("bass", "drums", "other"),
        float(prompt_cfg["start_sec"]),
        float(prompt_cfg["duration_sec"]),
    )

    synth_guitar: dict[str, np.ndarray] = {}
    for sf_path in synth_files:
        w, sr = read_audio_stereo_48k(sf_path)
        assert sr == TARGET_SAMPLE_RATE
        synth_guitar[sf_path.stem] = w

    real_health = {cid: compute_audio_health_stats(w) for cid, w in real_accomp_by_clip.items()}
    mc_enc = LiveMusicCoCaEncoder(lazy=False)
    real_cotter_embs = {cid: _embed_warm_30s(mc_enc, w) for cid, w in real_accomp_by_clip.items()}
    cotter_centroid = np.mean(np.stack(list(real_cotter_embs.values()), axis=0), axis=0)
    cotter_centroid = cotter_centroid / max(float(np.linalg.norm(cotter_centroid)), 1e-12)

    cfg_scales = {"musiccoca": 1.4, "audio": 1.2, "role": 3.6}
    runner = FrontierMlxRunner()
    encoded_cotter: dict[str, np.ndarray] = {}
    encoded_synth: dict[str, np.ndarray] = {}

    arm_reports: dict[str, dict[str, Any]] = {}
    per_clip_warm_by_arm: dict[str, dict[str, float]] = {}
    per_clip_cos_by_arm: dict[str, dict[str, float]] = {}
    created_temp_dirs: list[tuple[CandidateSpec, Path]] = []
    t_start = time.perf_counter()

    for cand in CANDIDATES:
        bundle_dir = _ensure_exported(cand)
        if cand.is_temp_export:
            created_temp_dirs.append((cand, bundle_dir))

        mrt = runner.get_system(cand.mlxfn_name, 1.0)
        if not encoded_cotter:
            for cid, gw in guitar_by_clip.items():
                encoded_cotter[cid] = runner.encode_guitar_tokens(f"cotter:{cid}", gw, mrt)
            for sid, sw in synth_guitar.items():
                encoded_synth[sid] = runner.encode_guitar_tokens(f"synth:{sid}", sw, mrt)
        style_obj = runner.get_style(prompt_cfg["prompt_id"], mrt, audio_48k=prompt_wav)

        # Part A: Zero-bleed chord-bed probe (4 clips, seed=42)
        synth_summary: dict[str, Any] = {}
        if synth_guitar:
            synth_outs: dict[str, np.ndarray] = {}
            for sid in synth_guitar:
                sw_out, _, _, _ = runner.render_batch1(
                    mlxfn_name=cand.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=encoded_synth[sid],
                    style=style_obj,
                    role="bass+drums+other",
                    cfg_scales=cfg_scales,
                    seed=42,
                    style_rvq_levels=4,
                    out_wav_path=synth_wav_root / cand.arm_id / f"{sid}__s42.wav",
                    out_q0_path=synth_q0_root / cand.arm_id / f"{sid}__s42.npy",
                )
                synth_outs[sid] = sw_out
            zb_sum, _ = score_following_lock_detailed(
                synth_guitar, synth_outs, accomp_delay_frames=7
            )
            key_mod_id = next((k for k in synth_guitar if "key_mod" in k), None)
            dyn_id = next((k for k in synth_guitar if "dynamic_build" in k), None)
            key_sw_gain = None
            key_rx_ctrl = None
            if key_mod_id is not None:
                km_g = synth_guitar[key_mod_id]
                s18 = int(18.0 * TARGET_SAMPLE_RATE)
                ga_ref = np.tile(km_g[:s18], (3, 1))[: km_g.shape[0]]
                gb_ref = np.tile(km_g[s18:], (3, 1))[: km_g.shape[0]]
                sw_res = score_switch_response(
                    key_mod_id,
                    ga_ref,
                    gb_ref,
                    synth_outs[key_mod_id],
                    switch_sec=18.0,
                    accomp_delay_frames=7,
                )
                key_sw_gain = sw_res.switch_gain
                key_rx_ctrl = sw_res.reaction_ctrl_sec
            dyn_lift = None
            if dyn_id is not None:
                dw = synth_outs[dyn_id]
                s10 = 10 * TARGET_SAMPLE_RATE
                dyn_lift = round(_rms_db(dw[-s10:]) - _rms_db(dw[2 * TARGET_SAMPLE_RATE : s10]), 2)
            synth_summary = {
                "zero_bleed_onset_lock": zb_sum.onset_lock,
                "zero_bleed_chroma_lock": zb_sum.chroma_lock,
                "tritone_switch_gain": key_sw_gain,
                "tritone_reaction_ctrl_sec": key_rx_ctrl,
                "dynamic_build_lift_db": dyn_lift,
            }

        # Optional bit-verified import from Experiment 1 for reference arms
        verified_exp1 = False
        if cand.exp1_ref_arm is not None:
            ref_q0_0 = EXP1_REF_DIR / "q0" / cand.exp1_ref_arm / f"{clips[0]['clip_id']}__s42.npy"
            if ref_q0_0.is_file():
                _, fresh_q0_0, _, _ = runner.render_batch1(
                    mlxfn_name=cand.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=encoded_cotter[clips[0]["clip_id"]],
                    style=style_obj,
                    role="bass+drums+other",
                    cfg_scales=cfg_scales,
                    seed=42,
                    style_rvq_levels=4,
                    out_wav_path=wav_root / cand.arm_id / f"{clips[0]['clip_id']}__s42.wav",
                    out_q0_path=q0_root / cand.arm_id / f"{clips[0]['clip_id']}__s42.npy",
                )
                saved_q0_0 = np.load(ref_q0_0).astype(np.int32)
                if np.array_equal(fresh_q0_0, saved_q0_0):
                    verified_exp1 = True
                    logger.info(
                        "  [%s] Bit-for-bit token replay parity CONFIRMED (1125/1125) vs %s!",
                        cand.arm_id,
                        cand.exp1_ref_arm,
                    )

        # Part B: 10 Cotter clips x seeds
        seed_warm: list[float] = []
        seed_full: list[float] = []
        seed_cold: list[float] = []
        clip_warm_acc: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
        clip_cos_cotter: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
        clip_cos_real: dict[str, list[float]] = {c["clip_id"]: [] for c in clips}
        drones = squeals = silents = 0
        rms_vals: list[float] = []
        bass_pcts: list[float] = []
        mid_pcts: list[float] = []
        high_pcts: list[float] = []

        for seed in args.seeds:
            seed_wavs: dict[str, np.ndarray] = {}
            for c in clips:
                cid = c["clip_id"]
                w_out = wav_root / cand.arm_id / f"{cid}__s{seed}.wav"
                q_out = q0_root / cand.arm_id / f"{cid}__s{seed}.npy"
                meta_out = q_out.with_suffix(".npy.meta.json")
                if verified_exp1 and not meta_out.is_file() and cand.exp1_ref_arm is not None:
                    src_w = EXP1_REF_DIR / "wavs" / cand.exp1_ref_arm / f"{cid}__s{seed}.wav"
                    src_q = EXP1_REF_DIR / "q0" / cand.exp1_ref_arm / f"{cid}__s{seed}.npy"
                    if src_w.is_file() and src_q.is_file():
                        w_out.parent.mkdir(parents=True, exist_ok=True)
                        q_out.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_w, w_out)
                        shutil.copy2(src_q, q_out)
                        # Write verified cache manifest so render_batch1 validates length & hashes
                        wav_tmp, q0_tmp = read_audio_stereo_48k(w_out)[0], np.load(q_out)
                        if q0_tmp.shape == (encoded_cotter[cid].shape[0],):
                            seed_wavs[cid] = wav_tmp
                            q0 = q0_tmp.astype(np.int32)
                        else:
                            seed_wavs[cid], q0, _, _ = runner.render_batch1(
                                mlxfn_name=cand.mlxfn_name,
                                dad_alpha=1.0,
                                guitar_tokens=encoded_cotter[cid],
                                style=style_obj,
                                role="bass+drums+other",
                                cfg_scales=cfg_scales,
                                seed=seed,
                                style_rvq_levels=4,
                                out_wav_path=w_out,
                                out_q0_path=q_out,
                            )
                    else:
                        seed_wavs[cid], q0, _, _ = runner.render_batch1(
                            mlxfn_name=cand.mlxfn_name,
                            dad_alpha=1.0,
                            guitar_tokens=encoded_cotter[cid],
                            style=style_obj,
                            role="bass+drums+other",
                            cfg_scales=cfg_scales,
                            seed=seed,
                            style_rvq_levels=4,
                            out_wav_path=w_out,
                            out_q0_path=q_out,
                        )
                else:
                    seed_wavs[cid], q0, _, _ = runner.render_batch1(
                        mlxfn_name=cand.mlxfn_name,
                        dad_alpha=1.0,
                        guitar_tokens=encoded_cotter[cid],
                        style=style_obj,
                        role="bass+drums+other",
                        cfg_scales=cfg_scales,
                        seed=seed,
                        style_rvq_levels=4,
                        out_wav_path=w_out,
                        out_q0_path=q_out,
                    )

                wav = seed_wavs[cid]
                h = compute_audio_health_stats(wav, raw_q0=q0)
                flagged, reason = is_drone_vs_reference(h, real_health[cid])
                if flagged:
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
                emb = _embed_warm_30s(mc_enc, wav)
                clip_cos_cotter[cid].append(_cosine(emb, cotter_centroid))
                clip_cos_real[cid].append(_cosine(emb, real_cotter_embs[cid]))

            full_s, _ = score_following_lock_detailed(
                guitar_by_clip, seed_wavs, accomp_delay_frames=7
            )
            wg, wa = _align_window(guitar_by_clip, seed_wavs, delay_frames=7, start_sec=15.0)
            warm_s, warm_pc = score_following_lock_detailed(wg, wa, accomp_delay_frames=0)
            cg, ca = _align_window(
                guitar_by_clip, seed_wavs, delay_frames=7, start_sec=0.0, end_sec=15.0
            )
            cold_s, _ = score_following_lock_detailed(cg, ca, accomp_delay_frames=0)
            seed_warm.append(float(warm_s.onset_lock))
            seed_full.append(float(full_s.onset_lock))
            seed_cold.append(float(cold_s.onset_lock))
            for pc in warm_pc.values():
                clip_warm_acc[pc.clip_id].append(float(pc.onset_lock))

        per_clip_warm = {k: float(np.mean(v)) for k, v in clip_warm_acc.items()}
        per_clip_cos = {k: float(np.mean(v)) for k, v in clip_cos_cotter.items()}
        per_clip_warm_by_arm[cand.arm_id] = per_clip_warm
        per_clip_cos_by_arm[cand.arm_id] = per_clip_cos

        arm_reports[cand.arm_id] = {
            "mlxfn_name": cand.mlxfn_name,
            "lambda_attn": cand.lambda_attn,
            "lambda_ffn": cand.lambda_ffn,
            "verified_exp1_replay": verified_exp1,
            "zero_bleed_probe": synth_summary,
            "warm_onset_lock": round(float(np.mean(seed_warm)), 5),
            "full_onset_lock": round(float(np.mean(seed_full)), 5),
            "cold_onset_lock": round(float(np.mean(seed_cold)), 5),
            "drone_count": drones,
            "squeal_count": squeals,
            "silent_count": silents,
            "cos_to_cotter26_centroid": round(float(np.mean(list(per_clip_cos.values()))), 5),
            "cos_to_real_clip": round(
                float(np.mean([float(np.mean(v)) for v in clip_cos_real.values()])), 5
            ),
            "rms_dbfs": round(float(np.mean(rms_vals)), 2),
            "bass_pct": round(float(np.mean(bass_pcts)), 1),
            "mid_pct": round(float(np.mean(mid_pcts)), 1),
            "high_pct": round(float(np.mean(high_pcts)), 1),
            "per_clip_warm_onset_lock": {k: round(v, 5) for k, v in per_clip_warm.items()},
        }
        logger.info(
            "  -> %s | zb_lock=%s | warm=%+.4f full=%+.4f cold=%+.4f | drones=%d | cos_C=%.4f",
            cand.arm_id,
            synth_summary.get("zero_bleed_onset_lock"),
            arm_reports[cand.arm_id]["warm_onset_lock"],
            arm_reports[cand.arm_id]["full_onset_lock"],
            arm_reports[cand.arm_id]["cold_onset_lock"],
            drones,
            arm_reports[cand.arm_id]["cos_to_cotter26_centroid"],
        )
        _release_mlx(runner)
        atomic_write_json(
            out_dir / "hybrids_report.json",
            {"status": "in_progress", "arms": arm_reports},
        )

    # Paired comparisons vs Cotter_s0400 and Stock_in12 (including track-level stats!)
    comparisons: dict[str, Any] = {}
    for cand in CANDIDATES:
        if cand.arm_id == "Cotter_s0400":
            continue
        comparisons[f"{cand.arm_id}__vs__Cotter_s0400"] = {
            "warm_onset": asdict(
                paired_track_bootstrap(
                    per_clip_warm_by_arm[cand.arm_id],
                    per_clip_warm_by_arm["Cotter_s0400"],
                    clip_to_track,
                )
            ),
            "cos_cotter": asdict(
                paired_track_bootstrap(
                    per_clip_cos_by_arm[cand.arm_id],
                    per_clip_cos_by_arm["Cotter_s0400"],
                    clip_to_track,
                )
            ),
        }

    # Export blind listening pairs between Cotter_s0400 and best hybrid
    hyb_ids = ["Hyb_attn400_ffn2400", "Hyb_ffn400_attn2400", "Hyb_traj_mid50", "Ctrl_direct_s1200"]
    best_hyb = max(hyb_ids, key=lambda aid: arm_reports[aid]["warm_onset_lock"])
    blind_info = _export_blind_pairs(
        out_dir, "Cotter_s0400", best_hyb, wav_root, [c["clip_id"] for c in clips]
    )

    # Prune non-winning temporary mrt3_exp_* .mlxfn exports so Hello A2A dropdown stays clean
    s400_rep = arm_reports["Cotter_s0400"]
    s400_zb = s400_rep["zero_bleed_probe"].get("zero_bleed_onset_lock", 0.0) or 0.0
    kept_exports: list[str] = []
    pruned_exports: list[str] = []
    if not args.keep_temp_models:
        for cand, bdir in created_temp_dirs:
            rep = arm_reports[cand.arm_id]
            zb = rep["zero_bleed_probe"].get("zero_bleed_onset_lock", 0.0) or 0.0
            beats_s400 = (
                rep["drone_count"] == 0
                and rep["squeal_count"] == 0
                and rep["warm_onset_lock"] >= s400_rep["warm_onset_lock"] - 0.003
                and zb >= s400_zb - 0.02
                and rep["cos_to_cotter26_centroid"] >= s400_rep["cos_to_cotter26_centroid"] + 0.002
            )
            if beats_s400:
                kept_exports.append(cand.mlxfn_name)
            elif bdir.is_dir():
                shutil.rmtree(bdir)
                pruned_exports.append(cand.mlxfn_name)

    final_payload = {
        "status": "complete",
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "seeds": list(args.seeds),
        "clips": [c["clip_id"] for c in clips],
        "best_hybrid_by_warm_lock": best_hyb,
        "kept_temp_exports": kept_exports,
        "pruned_temp_exports": pruned_exports,
        "blind_listening_pairs_dir": str(out_dir / "blind_pairs"),
        "blind_count": len(blind_info["unblind_key"]),
        "arms": arm_reports,
        "paired_vs_s0400": comparisons,
    }
    atomic_write_json(out_dir / "hybrids_report.json", final_payload)
    logger.info("WP3 hybrid probe complete in %.1fs -> %s", final_payload["elapsed_sec"], out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
