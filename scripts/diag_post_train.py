#!/usr/bin/env python3
"""Fast post-train diagnostic suite addressing REVIEW.md Findings #1, #2, and #6.

Runs forward-only checks (~1-2 GPU minutes on A100) against `mrt3_base` and candidate LoRAs:
1. Finding #1 (Guidance Knob Sensitivity KL): Computes mean token-level KL divergence
   between teacher-forced logits at plain `(0,0,0)` vs guided `(1.4,0.6,3.6)`, plus
   single-knob sweeps (`audio 0->2`, `role 0->3.6`, `style 0->2.6`), checking whether
   fine-tuning preserved or flattened distilled guidance.
2. Finding #6 (Original vs Rubber Band ±1/±2 Pitch-Shift Base Loss): Measures frozen
   `mrt3_base` CE loss split by pitch variant (`orig`, `±1`, `±2`) across `drums`,
   `bass+drums+other`, `bass`, and `other`.
3. Finding #2 (`dad_alpha` Sensitivity): Compares val loss (overall, coarse, fine) at
   `dad_alpha=1.0` (Hello A2A default) vs `dad_alpha=0.9` (training eval default).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mrt3_goose.tokenize.alignment import (
    MASK_TOKEN_RAW,
    align_input_and_target,
    encode_target_unique_tokens,
    expand_style_windows_to_frames,
    pack_encoder_inputs,
)
from mrt3_goose.train.dataset import (
    is_pitch_shifted_shard,
    load_shards,
    split_shards_by_track,
)
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    load_depthformer_params_from_checkpoint,
    teacher_forced_forward,
)
from mrt3_goose.train.lora import apply_lora_deltas, load_lora_safetensors


def _kl_logits(logits_p: jax.Array, logits_q: jax.Array) -> float:
    """Mean KL(softmax(p) || softmax(q)) across (B, T, 12) codebooks in nats."""
    lp = jax.nn.log_softmax(logits_p.astype(jnp.float32), axis=-1)
    lq = jax.nn.log_softmax(logits_q.astype(jnp.float32), axis=-1)
    p = jnp.exp(lp)
    kl = jnp.sum(p * (lp - lq), axis=-1)
    return float(jnp.mean(kl))


def _make_window(loaded, role: str, window_frames: int, cfg_tuple: tuple[float, float, float]):
    sh = loaded.shard
    ga, ta = align_input_and_target(sh.guitar_tokens, sh.role_tokens[role], lookahead_frames=8)
    w = min(window_frames, ga.shape[0])
    st = expand_style_windows_to_frames(
        sh.style_tokens, num_frames=w, style_hop_frames=sh.style_hop_frames
    ).copy()
    st[:, 4:] = MASK_TOKEN_RAW  # Match Hello A2A default 4 style tokens
    src = pack_encoder_inputs(
        style_tokens=st,
        guitar_tokens=ga[:w],
        role_id=role,
        cfg_musiccoca=cfg_tuple[0],
        cfg_audio=cfg_tuple[1],
        cfg_role=cfg_tuple[2],
    )
    tgt = encode_target_unique_tokens(ta[:w])
    return jnp.asarray(src[None], dtype=jnp.int32), jnp.asarray(tgt[None], dtype=jnp.int32)


def _pitch_bucket(slice_id: str) -> str:
    if not is_pitch_shifted_shard(slice_id):
        return "orig"
    if "__p+1" in slice_id or "__p-1" in slice_id:
        return "pm1"
    if "__p+2" in slice_id or "__p-2" in slice_id:
        return "pm2"
    return "other_shift"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Post-train REVIEW.md Findings #1, #2, #6 diagnostics."
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--adapters", nargs="*", default=[], help="label=path/to/lora.safetensors")
    ap.add_argument("--window-frames", type=int, default=250, help="Frames per probe window (10s)")
    ap.add_argument("--max-val-windows", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    bp = load_depthformer_params_from_checkpoint(args.checkpoint, param_dtype=jnp.bfloat16)
    model = build_a2a_encoder_decoder(compute_dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    @jax.jit
    def fwd_logits(params, src, tgt, dad_alpha_val):
        out = teacher_forced_forward(
            model, params, src, tgt, training=False, dad_alpha=dad_alpha_val
        )
        return out.loss, out.per_rvq_loss, out.depth_logits

    all_shards = load_shards([args.shards_dir])
    _, val_shards = split_shards_by_track(all_shards, val_fraction=0.15, seed=42)
    val_orig = [s for s in val_shards if not is_pitch_shifted_shard(s.slice_id)]
    probe_shards = (val_orig or val_shards)[: args.max_val_windows]

    models: list[tuple[str, dict]] = [("BASE", bp)]
    for spec in args.adapters:
        label, path_str = spec.split("=", 1)
        lp, lcfg = load_lora_safetensors(Path(path_str.strip()))
        models.append((label.strip(), apply_lora_deltas(bp, lp, lcfg)))

    results: dict[str, object] = {
        "finding1_knob_kl": {},
        "finding2_dad_alpha": {},
        "finding6_pitch_shift": {},
    }

    # --- Finding #1: Distilled CFG Knob Sensitivity KL ---
    print(
        "=== [FINDING #1] DISTILLED CFG KNOB SENSITIVITY KL (nats, higher = stronger knobs) ===",
        flush=True,
    )
    sweeps = {
        "all_0_vs_default": ((0.0, 0.0, 0.0), (1.4, 0.6, 3.6)),
        "audio_0_vs_2": ((1.4, 0.0, 3.6), (1.4, 2.0, 3.6)),
        "role_0_vs_3.6": ((1.4, 0.6, 0.0), (1.4, 0.6, 3.6)),
        "style_0_vs_2.6": ((0.0, 0.6, 3.6), (2.6, 0.6, 3.6)),
    }
    for label, params in models:
        kl_res: dict[str, float] = {}
        for sname, (c0, c1) in sweeps.items():
            kls = []
            for sh in probe_shards:
                src0, tgt = _make_window(sh, "bass+drums+other", args.window_frames, c0)
                src1, _ = _make_window(sh, "bass+drums+other", args.window_frames, c1)
                _, _, lg0 = fwd_logits(params, src0, tgt, 1.0)
                _, _, lg1 = fwd_logits(params, src1, tgt, 1.0)
                kls.append(_kl_logits(lg1, lg0))
            kl_res[sname] = round(float(np.mean(kls)), 5)
        results["finding1_knob_kl"][label] = kl_res
        print(
            f"  {label:12s} | all(0->def)={kl_res['all_0_vs_default']:.4f} "
            f"| audio(0->2)={kl_res['audio_0_vs_2']:.4f} "
            f"| role(0->3.6)={kl_res['role_0_vs_3.6']:.4f} "
            f"| style(0->2.6)={kl_res['style_0_vs_2.6']:.4f}",
            flush=True,
        )

    # --- Finding #2: dad_alpha 1.0 (Hello A2A) vs 0.9 (eval_weighting default) ---
    print("\n=== [FINDING #2] VAL LOSS AT dad_alpha=1.0 (Hello A2A) vs 0.9 ===", flush=True)
    for label, params in models:
        alpha_res: dict[str, dict[str, float]] = {}
        for alpha in (1.0, 0.9):
            ls, cs, fs = [], [], []
            for sh in probe_shards:
                src, tgt = _make_window(sh, "bass+drums+other", args.window_frames, (1.4, 0.6, 3.6))
                l_val, rvq, _ = fwd_logits(params, src, tgt, alpha)
                ls.append(float(l_val))
                cs.append(float(jnp.mean(rvq[:4])))
                fs.append(float(jnp.mean(rvq[4:])))
            alpha_res[f"alpha_{alpha:.1f}"] = {
                "loss": round(float(np.mean(ls)), 4),
                "coarse": round(float(np.mean(cs)), 4),
                "fine": round(float(np.mean(fs)), 4),
            }
        results["finding2_dad_alpha"][label] = alpha_res
        a10, a09 = alpha_res["alpha_1.0"], alpha_res["alpha_0.9"]
        print(
            f"  {label:12s} | alpha=1.0: loss={a10['loss']:.4f} "
            f"(c={a10['coarse']:.4f} f={a10['fine']:.4f}) "
            f"| alpha=0.9: loss={a09['loss']:.4f} "
            f"(c={a09['coarse']:.4f} f={a09['fine']:.4f})",
            flush=True,
        )

    # --- Finding #6: Frozen mrt3_base Loss Split by Original vs ±1 / ±2 Pitch Shift ---
    print("\n=== [FINDING #6] FROZEN BASE LOSS BY PITCH VARIANT (orig vs ±1 vs ±2) ===", flush=True)
    by_bucket: dict[str, list] = {"orig": [], "pm1": [], "pm2": []}
    for s in val_shards:
        b = _pitch_bucket(s.slice_id)
        if b in by_bucket and len(by_bucket[b]) < 8:
            by_bucket[b].append(s)
    for role in ("bass+drums+other", "drums", "bass", "other"):
        row: dict[str, float] = {}
        parts = []
        for b in ("orig", "pm1", "pm2"):
            if not by_bucket[b]:
                continue
            ls = []
            for sh in by_bucket[b]:
                src, tgt = _make_window(sh, role, args.window_frames, (0.0, 0.0, 0.0))
                l_val, _, _ = fwd_logits(bp, src, tgt, 1.0)
                ls.append(float(l_val))
            row[b] = round(float(np.mean(ls)), 4)
            parts.append(f"{b}={row[b]:.4f}(n={len(ls)})")
        results["finding6_pitch_shift"][role] = row
        delta_pm2 = (
            f" | pm2-orig={row['pm2'] - row['orig']:+.4f}"
            if "orig" in row and "pm2" in row
            else ""
        )
        print(f"  {role:16s} | " + "  ".join(parts) + delta_pm2, flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved diagnostics -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
