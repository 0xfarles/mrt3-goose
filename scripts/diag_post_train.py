#!/usr/bin/env python3
"""Post-train diagnostic suite (fp32, full-length validation, logit-space knob deltas).

Runs forward-only checks in **float32** against `mrt3_base` and candidate LoRAs:
1. Finding #1 (Guidance Knob Sensitivity — KL + Logit-Space L2/RMS/MAE + Entropy):
   Computes both token-level KL divergence AND mean-centered logit-space deltas + predictive
   entropy across all validation shards, separating probability sharpening from true
   hidden-state knob attenuation.
2. Finding #2 (`dad_alpha` Sensitivity): Compares val loss (overall, coarse, fine) at
   `dad_alpha=1.0` (Hello A2A default) vs `dad_alpha=0.9`.
3. Finding #4 (Full-Length Validation CE + Guitar Listening vs Style-Swap):
   Scores **ALL validation shards at full length** (frame-weighted across tiled chunks with
   fixed padded length for single-compile speed) across `plain0` & `guided` CE, Holdout A
   vs Holdout B, and optionally frozen slice-ID set (`val_v1_frozen`) vs newly recovered
   validation slices (`val_v2_extra`).
4. Finding #6 (PAIRED Original vs Rubber Band ±1/±2 Pitch-Shift Base Loss): Groups val
   shards strictly by parent `slice_id`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mrt3_goose.tokenize.alignment import expand_style_windows_to_frames
from mrt3_goose.train.dataset import (
    LoadedShard,
    is_pitch_shifted_shard,
    load_holdout_manifest,
    load_shards,
    split_shards_by_track,
)
from mrt3_goose.train.diagnostics import (
    build_shard_chunks,
    compute_logit_knob_metrics_jax,
    load_frozen_val_slices,
    summarize_val_coverage,
)
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    load_depthformer_params_from_checkpoint,
    teacher_forced_forward,
)
from mrt3_goose.train.lora import (
    apply_lora_deltas,
    load_lora_safetensors,
    scaled_lora_config,
)

_PITCH_SUFFIX_RE = re.compile(r"__p[+-]\d+(?:d\d+)?$")


def _pitch_bucket(slice_id: str) -> str:
    if not is_pitch_shifted_shard(slice_id):
        return "orig"
    if "__p+1" in slice_id or "__p-1" in slice_id:
        return "pm1"
    if "__p+2" in slice_id or "__p-2" in slice_id:
        return "pm2"
    return "other_shift"


def _parent_slice_id(slice_id: str) -> str:
    return _PITCH_SUFFIX_RE.sub("", slice_id.strip())


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Post-train diagnostics (fp32, full-length val, logit-space knob deltas)."
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--explicit-val-tracks", nargs="+", type=str, default=None)
    ap.add_argument("--holdout-manifest", type=Path, default=None)
    ap.add_argument(
        "--frozen-val-slices",
        type=Path,
        default=None,
        help="Optional YAML of frozen slice IDs (e.g. configs/val_v1_frozen.yaml) so v1 "
        "slices and any newly added val slices (v2_extra) are reported separately.",
    )
    ap.add_argument("--adapters", nargs="*", default=[], help="label=path/to/lora.safetensors")
    ap.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[1.0],
        help="LoRA strength multipliers in (0, 2] to sweep per adapter (default: 1.0).",
    )
    ap.add_argument("--window-frames", type=int, default=250, help="Frames per tiled chunk (10s)")
    ap.add_argument(
        "--max-val-windows",
        type=int,
        default=0,
        help="Optional cap on validation shards (0 = ALL validation shards, default: 0).",
    )
    ap.add_argument(
        "--first-window-only",
        action="store_true",
        help="Only evaluate first chunk of each shard (smoke mode; default tiles full length).",
    )
    ap.add_argument(
        "--full-length-all-probes",
        action="store_true",
        help="Also tile full length on knob-KL/dad_alpha/shuffle sweeps (default uses 1st chunk "
        "across ALL val shards for fast knob sweeps and full length for val CE & holdouts).",
    )
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    ap.add_argument(
        "--dad-alphas",
        type=float,
        nargs="*",
        default=[],
        help="Optional Coherence dad_alpha values (e.g. 1.0 0.98 0.96 0.94) to sweep guided "
        "CE, mask_delta, and g_shuf (FOLLOWING_PLAN.md Step 2.4).",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dtype = jnp.float32 if args.dtype == "float32" else jnp.bfloat16
    bp = load_depthformer_params_from_checkpoint(args.checkpoint, param_dtype=dtype)
    model = build_a2a_encoder_decoder(compute_dtype=dtype, param_dtype=dtype)

    @jax.jit
    def fwd_loss(params, src, tgt, valid_mask, dad_alpha_val):
        out = teacher_forced_forward(
            model, params, src, tgt, training=False, valid_mask=valid_mask, dad_alpha=dad_alpha_val
        )
        return out.loss, out.per_rvq_loss

    @jax.jit
    def fwd_knob_pair(params, src0, src1, tgt, valid_mask):
        out0 = teacher_forced_forward(
            model, params, src0, tgt, training=False, valid_mask=valid_mask, dad_alpha=1.0
        )
        out1 = teacher_forced_forward(
            model, params, src1, tgt, training=False, valid_mask=valid_mask, dad_alpha=1.0
        )
        return compute_logit_knob_metrics_jax(out1.depth_logits, out0.depth_logits, valid_mask)

    all_shards = load_shards(args.shards_dir, respect_excluded_roles=False)
    explicit_val: tuple[str, ...] = ()
    holdout_buckets: dict[str, set[str]] = {}
    if args.holdout_manifest is not None:
        hm = load_holdout_manifest(args.holdout_manifest)
        explicit_val = hm["all"]
        for k in ("holdout_a_unseen_titles", "holdout_b_seen_titles_unseen_dates"):
            if hm[k]:
                holdout_buckets[k] = set(hm[k])
    if args.explicit_val_tracks is not None:
        explicit_val = tuple(args.explicit_val_tracks)

    _, val_shards = split_shards_by_track(
        all_shards,
        val_fraction=0.15,
        seed=42,
        explicit_val_tracks=explicit_val,
        allow_missing_explicit_val=bool(args.holdout_manifest is not None),
    )
    val_orig = [s for s in val_shards if not is_pitch_shifted_shard(s.slice_id)]
    full_val_shards = list(val_orig or val_shards)
    probe_shards = (
        full_val_shards[: args.max_val_windows]
        if args.max_val_windows > 0
        else list(full_val_shards)
    )
    full_val_len = not bool(args.first_window_only)
    full_probe_len = bool(args.full_length_all_probes) and full_val_len

    for bname, bset in holdout_buckets.items():
        matched = [s for s in full_val_shards if s.track_id in bset]
        if not matched:
            raise ValueError(
                f"Holdout bucket '{bname}' matched 0 validation shards "
                f"(expected tracks from {args.holdout_manifest})."
            )

    frozen_sets: dict[str, set[str]] | None = None
    if args.frozen_val_slices is not None:
        frozen_sets = load_frozen_val_slices(args.frozen_val_slices)

    def _eval_per_shard_ce(
        params,
        shards_seq: Sequence[LoadedShard],
        role: str,
        cfg_tuple: tuple[float, float, float],
        *,
        full_length: bool,
        dad_alpha_val: float = 1.0,
        mask_guitar: bool = False,
        override_guitar_by_idx: dict[int, np.ndarray] | None = None,
        override_style_by_idx: dict[int, np.ndarray] | None = None,
    ) -> dict[str, tuple[float, float, float, float]]:
        """Return `{slice_id: (loss, coarse, fine, n_frames)}` in one pass over `shards_seq`."""
        per_shard: dict[str, tuple[float, float, float, float]] = {}
        for idx_s, sh in enumerate(shards_seq):
            og = override_guitar_by_idx.get(idx_s) if override_guitar_by_idx else None
            os_tok = override_style_by_idx.get(idx_s) if override_style_by_idx else None
            chunks = build_shard_chunks(
                sh,
                role,
                args.window_frames,
                cfg_tuple,
                full_length=full_length,
                mask_guitar=mask_guitar,
                override_guitar_tokens=og,
                override_style_tokens=os_tok,
            )
            tot_w = 0.0
            sum_l = 0.0
            sum_c = 0.0
            sum_f = 0.0
            for src, tgt, mask, n_valid in chunks:
                l_val, rvq = fwd_loss(
                    params,
                    jnp.asarray(src, dtype=jnp.int32),
                    jnp.asarray(tgt, dtype=jnp.int32),
                    jnp.asarray(mask, dtype=jnp.bool_),
                    dad_alpha_val,
                )
                w = float(n_valid)
                sum_l += float(l_val) * w
                sum_c += float(jnp.mean(rvq[:4])) * w
                sum_f += float(jnp.mean(rvq[4:])) * w
                tot_w += w
            if tot_w > 0.0:
                per_shard[sh.slice_id] = (sum_l / tot_w, sum_c / tot_w, sum_f / tot_w, tot_w)
        return per_shard

    def _agg_ce(
        per_shard: dict[str, tuple[float, float, float, float]],
        subset: Sequence[LoadedShard],
    ) -> tuple[float, float, float]:
        tot_w = 0.0
        sum_l = 0.0
        sum_c = 0.0
        sum_f = 0.0
        for sh in subset:
            rec = per_shard.get(sh.slice_id)
            if rec is None:
                continue
            l_v, c_v, f_v, w = rec
            sum_l += l_v * w
            sum_c += c_v * w
            sum_f += f_v * w
            tot_w += w
        if tot_w <= 0.0:
            return 0.0, 0.0, 0.0
        return sum_l / tot_w, sum_c / tot_w, sum_f / tot_w

    def _eval_weighted_ce(
        params,
        shards_seq: Sequence[LoadedShard],
        role: str,
        cfg_tuple: tuple[float, float, float],
        *,
        full_length: bool,
        dad_alpha_val: float = 1.0,
        mask_guitar: bool = False,
        override_guitar_by_idx: dict[int, np.ndarray] | None = None,
        override_style_by_idx: dict[int, np.ndarray] | None = None,
    ) -> tuple[float, float, float]:
        ps = _eval_per_shard_ce(
            params,
            shards_seq,
            role,
            cfg_tuple,
            full_length=full_length,
            dad_alpha_val=dad_alpha_val,
            mask_guitar=mask_guitar,
            override_guitar_by_idx=override_guitar_by_idx,
            override_style_by_idx=override_style_by_idx,
        )
        return _agg_ce(ps, shards_seq)

    # Pre-build cyclic donor maps (strictly from a DIFFERENT track when possible)
    n_probe = len(probe_shards)
    donor_guitar: dict[int, np.ndarray] = {}
    donor_style: dict[int, np.ndarray] = {}
    if n_probe >= 2:
        for idx_s, sh in enumerate(probe_shards):
            donor = None
            for step in range(1, n_probe):
                cand = probe_shards[(idx_s + step) % n_probe]
                if cand.track_id != sh.track_id:
                    donor = cand.shard
                    break
            if donor is None:
                donor = probe_shards[(idx_s + 1) % n_probe].shard
            donor_guitar[idx_s] = donor.guitar_tokens
            donor_style[idx_s] = expand_style_windows_to_frames(
                donor.style_tokens,
                num_frames=donor.guitar_tokens.shape[0],
                style_hop_frames=donor.style_hop_frames,
            )

    specs: list[tuple[str, Path | None, float]] = [("BASE", None, 1.0)]
    show_strength_tag = len(args.strengths) > 1 or any(abs(s - 1.0) > 1e-9 for s in args.strengths)
    for spec in args.adapters:
        label, path_str = spec.split("=", 1)
        for strength in args.strengths:
            tag = f"{label.strip()}@{strength:.2f}" if show_strength_tag else label.strip()
            specs.append((tag, Path(path_str.strip()), float(strength)))

    # Coverage metadata so every report clearly documents exact validation audio evaluated
    val_coverage: dict[str, object] = {
        "full_length_val_ce": full_val_len,
        "full_length_all_probes": full_probe_len,
        "chunk_frames": args.window_frames,
        "all_val_orig": summarize_val_coverage(full_val_shards),
        "probe_shards": summarize_val_coverage(probe_shards),
    }
    for bname, bset in holdout_buckets.items():
        val_coverage[bname] = summarize_val_coverage(
            [s for s in full_val_shards if s.track_id in bset]
        )
    if frozen_sets is not None:
        v1_shards = [s for s in full_val_shards if s.slice_id in frozen_sets["all"]]
        v2_extra = [s for s in full_val_shards if s.slice_id not in frozen_sets["all"]]
        val_coverage["val_v1_frozen"] = summarize_val_coverage(v1_shards)
        if v2_extra:
            val_coverage["val_v2_extra"] = summarize_val_coverage(v2_extra)
    else:
        v1_shards = []
        v2_extra = []

    results: dict[str, object] = {
        "dtype": args.dtype,
        "val_coverage": val_coverage,
        "finding1_knob_kl": {},
        "finding1_knob_logit_delta": {},
        "finding1_knob_entropy": {},
        "finding2_dad_alpha": {},
        "finding2_dad_alpha_listening": {},
        "finding4_input_listening": {},
        "finding6_pitch_shift_paired": {},
    }

    sweeps = {
        "in_role_2.0_4.0": ((1.4, 0.6, 2.0), (1.4, 0.6, 4.0)),
        "in_audio_0.3_1.4": ((1.4, 0.3, 3.6), (1.4, 1.4, 3.6)),
        "in_audio_0.3_1.6": ((1.4, 0.3, 3.6), (1.4, 1.6, 3.6)),
        "in_style_0.6_2.6": ((0.6, 0.6, 3.6), (2.6, 0.6, 3.6)),
        "all_0_vs_def": ((0.0, 0.0, 0.0), (1.4, 0.6, 3.6)),
        "audio_0_vs_2": ((1.4, 0.0, 3.6), (1.4, 2.0, 3.6)),
        "ctrl_audio_adj": ((1.4, 0.6, 3.6), (1.4, 0.7, 3.6)),
    }

    print(
        f"Probing {len(specs)} models ({args.dtype}, {n_probe} val shards, "
        f"{val_coverage['all_val_orig']['total_sec']}s aligned, full_val={full_val_len})...",
        flush=True,
    )
    for idx_m, (label, adapter_path, strength) in enumerate(specs, start=1):
        if adapter_path is None:
            params = bp
        else:
            lp, lcfg = load_lora_safetensors(adapter_path)
            eff_cfg = scaled_lora_config(lcfg, strength)
            params = apply_lora_deltas(bp, lp, eff_cfg)

        # Finding #1: Distilled CFG Knob Sensitivity (KL + Logit L2/RMS/MAE + Entropy)
        kl_res: dict[str, float] = {}
        logit_res: dict[str, dict[str, float]] = {}
        ent_res: dict[str, dict[str, float]] = {}
        for sname, (c0, c1) in sweeps.items():
            w_tot = 0.0
            sums = {
                k: 0.0
                for k in ("kl", "logit_rms", "logit_l2", "logit_mae", "entropy_p", "entropy_q")
            }
            for sh in probe_shards:
                ch0 = build_shard_chunks(
                    sh, "bass+drums+other", args.window_frames, c0, full_length=full_probe_len
                )
                ch1 = build_shard_chunks(
                    sh, "bass+drums+other", args.window_frames, c1, full_length=full_probe_len
                )
                for (src0, tgt, mask, nv), (src1, _, _, _) in zip(ch0, ch1, strict=True):
                    m_out = fwd_knob_pair(
                        params,
                        jnp.asarray(src0, dtype=jnp.int32),
                        jnp.asarray(src1, dtype=jnp.int32),
                        jnp.asarray(tgt, dtype=jnp.int32),
                        jnp.asarray(mask, dtype=jnp.bool_),
                    )
                    fw = float(nv)
                    for k in sums:
                        sums[k] += float(m_out[k]) * fw
                    w_tot += fw
            inv = 1.0 / max(w_tot, 1.0)
            kl_res[sname] = round(sums["kl"] * inv, 5)
            logit_res[sname] = {
                "rms": round(sums["logit_rms"] * inv, 5),
                "l2": round(sums["logit_l2"] * inv, 4),
                "mae": round(sums["logit_mae"] * inv, 5),
            }
            ent_res[sname] = {
                "ent_hi": round(sums["entropy_p"] * inv, 4),
                "ent_lo": round(sums["entropy_q"] * inv, 4),
            }
        results["finding1_knob_kl"][label] = kl_res
        results["finding1_knob_logit_delta"][label] = logit_res
        results["finding1_knob_entropy"][label] = ent_res

        # Finding #2: dad_alpha 1.0 vs 0.9 across ALL val shards
        alpha_res: dict[str, dict[str, float]] = {}
        for alpha in (1.0, 0.9):
            l_val, c_val, f_val = _eval_weighted_ce(
                params,
                probe_shards,
                "bass+drums+other",
                (1.4, 0.6, 3.6),
                full_length=full_probe_len,
                dad_alpha_val=alpha,
            )
            alpha_res[f"alpha_{alpha:.1f}"] = {
                "loss": round(l_val, 4),
                "coarse": round(c_val, 4),
                "fine": round(f_val, 4),
            }
        results["finding2_dad_alpha"][label] = alpha_res

        # Optional Coherence (dad_alpha) listening sweep: guided CE, mask_delta, g_shuf
        if args.dad_alphas:
            dad_listen: dict[str, dict[str, float]] = {}
            for da in args.dad_alphas:
                da_real, _, _ = _eval_weighted_ce(
                    params,
                    probe_shards,
                    "bass+drums+other",
                    (1.4, 0.6, 3.6),
                    full_length=full_probe_len,
                    dad_alpha_val=float(da),
                )
                da_mask, _, _ = _eval_weighted_ce(
                    params,
                    probe_shards,
                    "bass+drums+other",
                    (1.4, 0.6, 3.6),
                    full_length=full_probe_len,
                    dad_alpha_val=float(da),
                    mask_guitar=True,
                )
                da_shuf = da_real
                if n_probe >= 2:
                    da_shuf, _, _ = _eval_weighted_ce(
                        params,
                        probe_shards,
                        "bass+drums+other",
                        (1.4, 0.6, 3.6),
                        full_length=full_probe_len,
                        dad_alpha_val=float(da),
                        override_guitar_by_idx=donor_guitar,
                    )
                dad_listen[f"alpha_{da:.2f}"] = {
                    "guided_real_ce": round(da_real, 4),
                    "guided_mask_delta": round(da_mask - da_real, 4),
                    "guided_shuf_delta": round(da_shuf - da_real, 4) if n_probe >= 2 else 0.0,
                }
            results["finding2_dad_alpha_listening"][label] = dad_listen

        # Finding #4: Full-Length Validation CE (computed ONCE per shard!) + Listening Deltas
        listen_res: dict[str, float] = {}
        p0_per_shard = _eval_per_shard_ce(
            params,
            full_val_shards,
            "bass+drums+other",
            (0.0, 0.0, 0.0),
            full_length=full_val_len,
        )
        g_per_shard = _eval_per_shard_ce(
            params,
            full_val_shards,
            "bass+drums+other",
            (1.4, 0.6, 3.6),
            full_length=full_val_len,
        )
        for cfg_name, cfg_tup, cached_ps in (
            ("plain0", (0.0, 0.0, 0.0), p0_per_shard),
            ("guided", (1.4, 0.6, 3.6), g_per_shard),
        ):
            l_real_full, _, _ = _agg_ce(cached_ps, full_val_shards)
            listen_res[f"{cfg_name}_real_ce"] = round(l_real_full, 4)

            # Mask / shuffle / style-swap deltas on matched probe length across probe shards
            l_real_probe = (
                _agg_ce(cached_ps, probe_shards)[0]
                if full_probe_len == full_val_len
                else _eval_weighted_ce(
                    params, probe_shards, "bass+drums+other", cfg_tup, full_length=full_probe_len
                )[0]
            )
            l_mask, _, _ = _eval_weighted_ce(
                params,
                probe_shards,
                "bass+drums+other",
                cfg_tup,
                full_length=full_probe_len,
                mask_guitar=True,
            )
            listen_res[f"{cfg_name}_mask_delta"] = round(l_mask - l_real_probe, 4)
            if n_probe >= 2:
                l_shuf, _, _ = _eval_weighted_ce(
                    params,
                    probe_shards,
                    "bass+drums+other",
                    cfg_tup,
                    full_length=full_probe_len,
                    override_guitar_by_idx=donor_guitar,
                )
                l_sswap, _, _ = _eval_weighted_ce(
                    params,
                    probe_shards,
                    "bass+drums+other",
                    cfg_tup,
                    full_length=full_probe_len,
                    override_style_by_idx=donor_style,
                )
                listen_res[f"{cfg_name}_shuf_delta"] = round(l_shuf - l_real_probe, 4)
                listen_res[f"{cfg_name}_style_swap_delta"] = round(l_sswap - l_real_probe, 4)
            else:
                listen_res[f"{cfg_name}_shuf_delta"] = 0.0
                listen_res[f"{cfg_name}_style_swap_delta"] = 0.0

        # Aggregate full-length Holdout A vs Holdout B from single cached pass (0 extra passes!)
        for bname, bset in holdout_buckets.items():
            b_shards = [s for s in full_val_shards if s.track_id in bset]
            if b_shards:
                lb, _, _ = _agg_ce(p0_per_shard, b_shards)
                listen_res[f"{bname}_p0_ce"] = round(lb, 4)

        # Aggregate frozen v1 vs newly recovered v2_extra from single cached pass (0 extra passes!)
        if frozen_sets is not None:
            if v1_shards:
                lv1, _, _ = _agg_ce(p0_per_shard, v1_shards)
                listen_res["val_v1_frozen_p0_ce"] = round(lv1, 4)
                for sub_k, sub_name in (
                    ("holdout_a", "v1_holdout_a"),
                    ("holdout_b", "v1_holdout_b"),
                ):
                    sub_s = [s for s in v1_shards if s.slice_id in frozen_sets[sub_k]]
                    if sub_s:
                        lsub, _, _ = _agg_ce(p0_per_shard, sub_s)
                        listen_res[f"{sub_name}_p0_ce"] = round(lsub, 4)
            if v2_extra:
                lv2, _, _ = _agg_ce(p0_per_shard, v2_extra)
                listen_res["val_v2_extra_p0_ce"] = round(lv2, 4)

        results["finding4_input_listening"][label] = listen_res
        aud_rms = logit_res["in_audio_0.3_1.4"]["rms"]
        aud_ent = ent_res["in_audio_0.3_1.4"]["ent_hi"]
        print(
            f"  [{idx_m:2d}/{len(specs)}] {label:22s} | aud_KL={kl_res['in_audio_0.3_1.4']:.4f} "
            f"aud_lgRMS={aud_rms:.4f} H={aud_ent:.3f} | "
            f"p0_ce={listen_res['plain0_real_ce']:.4f} "
            f"g_shuf={listen_res['guided_shuf_delta']:+.4f} "
            f"g_sswap={listen_res['guided_style_swap_delta']:+.4f}",
            flush=True,
        )

        if adapter_path is not None:
            del params, lp
            gc.collect()

    print(
        f"\n=== [FINDING #1] KNOB SENSITIVITY KL & LOGIT-SPACE RMS ({args.dtype}) ===",
        flush=True,
    )
    for label, _, _ in specs:
        kl_res = results["finding1_knob_kl"][label]
        lg_res = results["finding1_knob_logit_delta"][label]
        en_res = results["finding1_knob_entropy"][label]
        print(
            f"  {label:22s} | KL: role={kl_res['in_role_2.0_4.0']:.4f} "
            f"aud={kl_res['in_audio_0.3_1.4']:.4f} aud16={kl_res['in_audio_0.3_1.6']:.4f} "
            f"sty={kl_res['in_style_0.6_2.6']:.4f} | "
            f"lgRMS: role={lg_res['in_role_2.0_4.0']['rms']:.4f} "
            f"aud={lg_res['in_audio_0.3_1.4']['rms']:.4f} "
            f"sty={lg_res['in_style_0.6_2.6']['rms']:.4f} | "
            f"H={en_res['in_audio_0.3_1.4']['ent_hi']:.3f}",
            flush=True,
        )

    print("\n=== [FINDING #2] VAL LOSS AT dad_alpha=1.0 (Hello A2A) vs 0.9 ===", flush=True)
    for label, _, _ in specs:
        alpha_res = results["finding2_dad_alpha"][label]
        a10, a09 = alpha_res["alpha_1.0"], alpha_res["alpha_0.9"]
        print(
            f"  {label:22s} | alpha=1.0: loss={a10['loss']:.4f} "
            f"(c={a10['coarse']:.4f} f={a10['fine']:.4f}) "
            f"| alpha=0.9: loss={a09['loss']:.4f} "
            f"(c={a09['coarse']:.4f} f={a09['fine']:.4f})",
            flush=True,
        )

    print(
        "\n=== [FINDING #4] FULL-LENGTH VAL CE & GUITAR LISTENING vs STYLE-SWAP ===",
        flush=True,
    )
    for label, _, _ in specs:
        listen_res = results["finding4_input_listening"][label]
        extra_h = ""
        if "holdout_a_unseen_titles_p0_ce" in listen_res:
            extra_h += f" | HA={listen_res['holdout_a_unseen_titles_p0_ce']:.4f}"
        if "holdout_b_seen_titles_unseen_dates_p0_ce" in listen_res:
            extra_h += f" HB={listen_res['holdout_b_seen_titles_unseen_dates_p0_ce']:.4f}"
        if "val_v1_frozen_p0_ce" in listen_res:
            extra_h += f" | v1={listen_res['val_v1_frozen_p0_ce']:.4f}"
        if "val_v2_extra_p0_ce" in listen_res:
            extra_h += f" v2+={listen_res['val_v2_extra_p0_ce']:.4f}"
        print(
            f"  {label:22s} | plain0: ce={listen_res['plain0_real_ce']:.4f} "
            f"g_shuf={listen_res['plain0_shuf_delta']:+.4f} "
            f"s_swap={listen_res['plain0_style_swap_delta']:+.4f} "
            f"| guided: ce={listen_res['guided_real_ce']:.4f} "
            f"g_shuf={listen_res['guided_shuf_delta']:+.4f} "
            f"s_swap={listen_res['guided_style_swap_delta']:+.4f}{extra_h}",
            flush=True,
        )

    # --- Finding #6: PAIRED Frozen mrt3_base Loss by Pitch Variant (same parent slices!) ---
    print(
        "\n=== [FINDING #6] PAIRED BASE LOSS BY PITCH VARIANT (same parent slices) ===",
        flush=True,
    )
    grouped: dict[str, dict[str, list[LoadedShard]]] = {}
    for s in val_shards:
        pid = _parent_slice_id(s.slice_id)
        b = _pitch_bucket(s.slice_id)
        if b in ("orig", "pm1", "pm2"):
            grouped.setdefault(pid, {}).setdefault(b, []).append(s)

    paired_parents = [
        pid
        for pid, bmap in sorted(grouped.items())
        if all(k in bmap for k in ("orig", "pm1", "pm2"))
    ]
    if args.max_val_windows > 0:
        paired_parents = paired_parents[: args.max_val_windows]
    print(f"  Paired validation parent slices: {len(paired_parents)}", flush=True)

    for role in ("bass+drums+other", "drums", "bass", "other"):
        row: dict[str, float] = {}
        parts = []
        for b in ("orig", "pm1", "pm2"):
            if not paired_parents:
                continue
            parent_means = []
            for pid in paired_parents:
                l_b, _, _ = _eval_weighted_ce(
                    bp,
                    grouped[pid][b],
                    role,
                    (0.0, 0.0, 0.0),
                    full_length=full_probe_len,
                )
                parent_means.append(l_b)
            row[b] = round(float(np.mean(parent_means)), 4)
            parts.append(f"{b}={row[b]:.4f}")
        results["finding6_pitch_shift_paired"][role] = row
        deltas = ""
        if "orig" in row and "pm1" in row and "pm2" in row:
            d1 = row["pm1"] - row["orig"]
            d2 = row["pm2"] - row["orig"]
            deltas = f" | pm1-orig={d1:+.4f} pm2-orig={d2:+.4f}"
        print(f"  {role:16s} | " + "  ".join(parts) + deltas, flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved diagnostics -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
