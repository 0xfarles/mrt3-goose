#!/usr/bin/env python3
"""Fast post-train diagnostic suite addressing REVIEW.md Findings #1, #2, and #6.

Runs forward-only checks in **float32** (~1-2 GPU minutes on 80 GB A100, zero bf16 logit
quantization noise) against `mrt3_base` and candidate LoRAs:
1. Finding #1 (Guidance Knob Sensitivity KL): Computes mean token-level KL divergence
   between teacher-forced logits across BOTH in-range trained sweeps (`role 2.0 vs 4.0`,
   `audio 0.3 vs 1.4`, `style 0.6 vs 2.6`) AND plain-vs-guided sweeps (`(0,0,0) vs
   (1.4,0.6,3.6)`, `audio 0 vs 2`), plus an adjacent-bin sanity control (`audio 0.6 vs 0.7`).
2. Finding #6 (PAIRED Original vs Rubber Band ±1/±2 Pitch-Shift Base Loss): Groups val
   shards strictly by parent `slice_id` so `orig`, `±1`, and `±2` are evaluated on the
   exact same parent slices across `bass+drums+other`, `drums`, `bass`, and `other`.
3. Finding #2 (`dad_alpha` Sensitivity): Compares val loss (overall, coarse, fine) at
   `dad_alpha=1.0` (Hello A2A default) vs `dad_alpha=0.9` (training eval default).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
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
from mrt3_goose.train.lora import (
    apply_lora_deltas,
    load_lora_safetensors,
    scaled_lora_config,
)

_PITCH_SUFFIX_RE = re.compile(r"__p[+-]\d+(?:d\d+)?$")


def _kl_logits(logits_p: jax.Array, logits_q: jax.Array) -> float:
    """Mean KL(softmax(p) || softmax(q)) across (B, T, 12) codebooks in nats."""
    lp = jax.nn.log_softmax(logits_p.astype(jnp.float32), axis=-1)
    lq = jax.nn.log_softmax(logits_q.astype(jnp.float32), axis=-1)
    p = jnp.exp(lp)
    kl = jnp.sum(p * (lp - lq), axis=-1)
    return float(jnp.mean(kl))


def _make_window(
    loaded,
    role: str,
    window_frames: int,
    cfg_tuple: tuple[float, float, float],
    *,
    mask_guitar: bool = False,
    override_guitar_tokens: np.ndarray | None = None,
):
    sh = loaded.shard
    ga, ta = align_input_and_target(sh.guitar_tokens, sh.role_tokens[role], lookahead_frames=8)
    w = min(window_frames, ga.shape[0])
    if override_guitar_tokens is not None:
        g_in = override_guitar_tokens[:w]
    else:
        g_in = ga[:w]
    st = expand_style_windows_to_frames(
        sh.style_tokens, num_frames=w, style_hop_frames=sh.style_hop_frames
    ).copy()
    st[:, 4:] = MASK_TOKEN_RAW  # Match Hello A2A default 4 style tokens
    src = pack_encoder_inputs(
        style_tokens=st,
        guitar_tokens=g_in,
        role_id=role,
        cfg_musiccoca=cfg_tuple[0],
        cfg_audio=cfg_tuple[1],
        cfg_role=cfg_tuple[2],
        mask_guitar=mask_guitar,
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


def _parent_slice_id(slice_id: str) -> str:
    return _PITCH_SUFFIX_RE.sub("", slice_id.strip())


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Post-train REVIEW.md Findings #1, #2, #6 diagnostics (fp32, paired)."
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--adapters", nargs="*", default=[], help="label=path/to/lora.safetensors")
    ap.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[1.0],
        help="LoRA strength multipliers in (0, 2] to sweep per adapter (default: 1.0).",
    )
    ap.add_argument("--window-frames", type=int, default=250, help="Frames per probe window (10s)")
    ap.add_argument("--max-val-windows", type=int, default=8)
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dtype = jnp.float32 if args.dtype == "float32" else jnp.bfloat16
    bp = load_depthformer_params_from_checkpoint(args.checkpoint, param_dtype=dtype)
    model = build_a2a_encoder_decoder(compute_dtype=dtype, param_dtype=dtype)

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

    specs: list[tuple[str, Path | None, float]] = [("BASE", None, 1.0)]
    show_strength_tag = len(args.strengths) > 1 or any(abs(s - 1.0) > 1e-9 for s in args.strengths)
    for spec in args.adapters:
        label, path_str = spec.split("=", 1)
        for strength in args.strengths:
            tag = f"{label.strip()}@{strength:.2f}" if show_strength_tag else label.strip()
            specs.append((tag, Path(path_str.strip()), float(strength)))

    results: dict[str, object] = {
        "dtype": args.dtype,
        "finding1_knob_kl": {},
        "finding2_dad_alpha": {},
        "finding4_input_listening": {},
        "finding6_pitch_shift_paired": {},
    }

    sweeps = {
        # In-range trained sweeps (tests flattening directly inside the trained manifold)
        "in_role_2.0_4.0": ((1.4, 0.6, 2.0), (1.4, 0.6, 4.0)),
        "in_audio_0.3_1.4": ((1.4, 0.3, 3.6), (1.4, 1.4, 3.6)),
        "in_style_0.6_2.6": ((0.6, 0.6, 3.6), (2.6, 0.6, 3.6)),
        # Plain conditional vs guided defaults
        "all_0_vs_def": ((0.0, 0.0, 0.0), (1.4, 0.6, 3.6)),
        "audio_0_vs_2": ((1.4, 0.0, 3.6), (1.4, 2.0, 3.6)),
        # Adjacent-bin noise-floor control
        "ctrl_audio_adj": ((1.4, 0.6, 3.6), (1.4, 0.7, 3.6)),
    }

    # Evaluate one candidate at a time so GPU VRAM stays O(1) across any number of adapters
    n_probe = len(probe_shards)
    print(f"Probing {len(specs)} models ({args.dtype}, {n_probe} val windows)...", flush=True)
    for idx_m, (label, adapter_path, strength) in enumerate(specs, start=1):
        if adapter_path is None:
            params = bp
        else:
            lp, lcfg = load_lora_safetensors(adapter_path)
            eff_cfg = scaled_lora_config(lcfg, strength)
            params = apply_lora_deltas(bp, lp, eff_cfg)

        # Finding #1: Distilled CFG Knob Sensitivity KL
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

        # Finding #2: dad_alpha 1.0 vs 0.9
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

        # Finding #4: Input-Listening Delta + plain0/guided CE
        listen_res: dict[str, float] = {}
        for cfg_name, cfg_tup in (("plain0", (0.0, 0.0, 0.0)), ("guided", (1.4, 0.6, 3.6))):
            real_ces, d_mask, d_shuf = [], [], []
            for idx, sh in enumerate(probe_shards):
                src_real, tgt = _make_window(sh, "bass+drums+other", args.window_frames, cfg_tup)
                src_mask, _ = _make_window(
                    sh, "bass+drums+other", args.window_frames, cfg_tup, mask_guitar=True
                )
                l_real, _, _ = fwd_logits(params, src_real, tgt, 1.0)
                l_mask, _, _ = fwd_logits(params, src_mask, tgt, 1.0)
                real_ces.append(float(l_real))
                d_mask.append(float(l_mask) - float(l_real))
                if n_probe >= 2:
                    other_sh = probe_shards[(idx + 1) % n_probe].shard
                    if other_sh.guitar_tokens.shape[0] >= src_real.shape[1]:
                        src_shuf, _ = _make_window(
                            sh,
                            "bass+drums+other",
                            args.window_frames,
                            cfg_tup,
                            override_guitar_tokens=other_sh.guitar_tokens,
                        )
                        l_shuf, _, _ = fwd_logits(params, src_shuf, tgt, 1.0)
                        d_shuf.append(float(l_shuf) - float(l_real))
            listen_res[f"{cfg_name}_real_ce"] = round(float(np.mean(real_ces)), 4)
            listen_res[f"{cfg_name}_mask_delta"] = round(float(np.mean(d_mask)), 4)
            listen_res[f"{cfg_name}_shuf_delta"] = (
                round(float(np.mean(d_shuf)), 4) if d_shuf else 0.0
            )
        results["finding4_input_listening"][label] = listen_res
        print(
            f"  [{idx_m:2d}/{len(specs)}] {label:22s} | aud_KL={kl_res['in_audio_0.3_1.4']:.4f} "
            f"sty_KL={kl_res['in_style_0.6_2.6']:.4f} | "
            f"p0_ce={listen_res['plain0_real_ce']:.4f} "
            f"g_mask={listen_res['guided_mask_delta']:+.4f} "
            f"g_shuf={listen_res['guided_shuf_delta']:+.4f}",
            flush=True,
        )

        if adapter_path is not None:
            del params, lp
            gc.collect()

    print(
        f"\n=== [FINDING #1] DISTILLED CFG KNOB SENSITIVITY KL ({args.dtype}, nats) ===",
        flush=True,
    )
    for label, _, _ in specs:
        kl_res = results["finding1_knob_kl"][label]
        print(
            f"  {label:22s} | IN-RANGE role={kl_res['in_role_2.0_4.0']:.4f} "
            f"aud={kl_res['in_audio_0.3_1.4']:.4f} sty={kl_res['in_style_0.6_2.6']:.4f} "
            f"| 0->def={kl_res['all_0_vs_def']:.4f} aud0->2={kl_res['audio_0_vs_2']:.4f} "
            f"| ctrl={kl_res['ctrl_audio_adj']:.5f}",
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
        "\n=== [FINDING #4] GUITAR LISTENING DELTA (CE_masked/shuf - CE_real, higher=listens) ===",
        flush=True,
    )
    for label, _, _ in specs:
        listen_res = results["finding4_input_listening"][label]
        print(
            f"  {label:22s} | plain0: ce={listen_res['plain0_real_ce']:.4f} "
            f"mask_d={listen_res['plain0_mask_delta']:+.4f} "
            f"shuf_d={listen_res['plain0_shuf_delta']:+.4f} "
            f"| guided: ce={listen_res['guided_real_ce']:.4f} "
            f"mask_d={listen_res['guided_mask_delta']:+.4f} "
            f"shuf_d={listen_res['guided_shuf_delta']:+.4f}",
            flush=True,
        )

    # --- Finding #6: PAIRED Frozen mrt3_base Loss by Pitch Variant (same parent slices!) ---
    print(
        "\n=== [FINDING #6] PAIRED BASE LOSS BY PITCH VARIANT (same parent slices) ===",
        flush=True,
    )
    grouped: dict[str, dict[str, list]] = {}
    for s in val_shards:
        pid = _parent_slice_id(s.slice_id)
        b = _pitch_bucket(s.slice_id)
        if b in ("orig", "pm1", "pm2"):
            grouped.setdefault(pid, {}).setdefault(b, []).append(s)

    paired_parents = [
        pid
        for pid, bmap in sorted(grouped.items())
        if all(k in bmap for k in ("orig", "pm1", "pm2"))
    ][: args.max_val_windows]
    print(f"  Paired validation parent slices: {len(paired_parents)}", flush=True)

    for role in ("bass+drums+other", "drums", "bass", "other"):
        row: dict[str, float] = {}
        parts = []
        for b in ("orig", "pm1", "pm2"):
            if not paired_parents:
                continue
            parent_means = []
            for pid in paired_parents:
                ls = []
                for sh in grouped[pid][b]:
                    src, tgt = _make_window(sh, role, args.window_frames, (0.0, 0.0, 0.0))
                    l_val, _, _ = fwd_logits(bp, src, tgt, 1.0)
                    ls.append(float(l_val))
                parent_means.append(float(np.mean(ls)))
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
