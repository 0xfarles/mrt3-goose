#!/usr/bin/env python3
"""Position-banded guitar-dependence & Input-knob check at full 1,000-frame (40s) context.

Tests whether fine-tuned models retain base-level guitar dependence once the 50-frame (2s)
temporal decoder attention window is full (`50–250`, `250–500`, `500–1000`) compared to cold
start (`0–50`), and whether lowering Coherence (`dad_alpha=0.96`) specifically lifts late-band
guitar dependence.

Supports stacked sequential adapters in one run against `mrt3_base.safetensors`:
  --adapters \\
    old22_s600=path/to/old22.safetensors \\
    sA_d_s1400=path/to/s1400.safetensors \\
    c00_s100@0.50=path/to/s1400.safetensors@1.0+path/to/c00_s100.safetensors@0.50
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mrt3_goose.train.dataset import (
    is_pitch_shifted_shard,
    load_holdout_manifest,
    load_shards,
    split_shards_by_track,
)
from mrt3_goose.train.diagnostics import (
    build_shard_chunks,
    compute_banded_ce_jax,
    compute_banded_knob_metrics_jax,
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


def parse_adapter_spec(spec: str) -> tuple[str, list[tuple[Path, float]]]:
    """Parse `label=path1[@s1][+path2[@s2]...]` into `(label, [(Path, strength), ...])`."""
    if "=" not in spec:
        raise ValueError(f"Adapter spec must be 'label=path[@strength][+...]': got '{spec}'")
    label, rhs = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Empty adapter label in '{spec}'")
    chain: list[tuple[Path, float]] = []
    for part in rhs.split("+"):
        part = part.strip()
        if not part:
            continue
        if "@" in part:
            p_str, s_str = part.rsplit("@", 1)
            strength = float(s_str)
        else:
            p_str, strength = part, 1.0
        chain.append((Path(p_str.strip()), strength))
    if not chain:
        raise ValueError(f"No adapter path found in '{spec}'")
    return label, chain


def parse_bands(raw_bands: list[str], window_frames: int) -> list[tuple[int, int]]:
    """Parse `lo:hi` frame intervals, dropping bands extending beyond `window_frames`."""
    parsed: list[tuple[int, int]] = []
    for item in raw_bands:
        lo_s, hi_s = item.split(":", 1)
        lo, hi = int(lo_s), int(hi_s)
        if not (0 <= lo < hi):
            raise ValueError(f"Invalid band '{item}': expected 0 <= lo < hi.")
        if hi <= window_frames:
            parsed.append((lo, hi))
    if not parsed:
        raise ValueError(f"No bands fit within window_frames={window_frames}: {raw_bands}")
    return parsed


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Position-banded guitar-dependence & knob diagnostic at 1,000-frame context."
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--holdout-manifest", type=Path, default=None)
    ap.add_argument("--frozen-val-slices", type=Path, default=None)
    ap.add_argument(
        "--adapters",
        nargs="*",
        default=[],
        help="Adapter specs: label=path[@strength][+path2[@strength2]...]",
    )
    ap.add_argument(
        "--window-frames",
        type=int,
        default=1000,
        help="Unpadded window length in 25 Hz frames (default: 1000 = 40s).",
    )
    ap.add_argument(
        "--bands",
        nargs="+",
        default=["0:50", "50:250", "250:500", "500:1000"],
        help="Frame bands lo:hi (default: 0:50 50:250 250:500 500:1000).",
    )
    ap.add_argument(
        "--dad-alphas",
        type=float,
        nargs="+",
        default=[1.0, 0.96],
        help="Coherence dad_alpha values to evaluate (default: 1.0 0.96).",
    )
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    bands = parse_bands(args.bands, args.window_frames)
    band_labels = [f"{lo}_{hi}" for lo, hi in bands]
    dtype = jnp.float32 if args.dtype == "float32" else jnp.bfloat16

    all_shards = load_shards(args.shards_dir, respect_excluded_roles=False)
    explicit_val: tuple[str, ...] = ()
    if args.holdout_manifest is not None:
        explicit_val = load_holdout_manifest(args.holdout_manifest)["all"]
    _, val_shards = split_shards_by_track(
        all_shards,
        val_fraction=0.15,
        seed=42,
        explicit_val_tracks=explicit_val,
        allow_missing_explicit_val=bool(args.holdout_manifest is not None),
    )
    val_orig = [s for s in val_shards if not is_pitch_shifted_shard(s.slice_id)]
    if args.frozen_val_slices is not None:
        fset = load_frozen_val_slices(args.frozen_val_slices)["all"]
        val_orig = [s for s in val_orig if s.slice_id in fset]

    if not val_orig:
        raise ValueError("No original validation shards available for position-band probe.")
    too_short = [
        (s.slice_id, s.aligned_frames)
        for s in val_orig
        if s.aligned_frames < args.window_frames
    ]
    if too_short:
        raise ValueError(
            f"{len(too_short)} val shards shorter than window_frames={args.window_frames}: "
            f"{too_short[:5]}. Pass a smaller --window-frames."
        )

    # Cross-track donors (same logic as diag_post_train.py)
    n_val = len(val_orig)
    donor_guitar: dict[int, np.ndarray] = {}
    if n_val >= 2:
        for idx_s, sh in enumerate(val_orig):
            donor = None
            for step in range(1, n_val):
                cand = val_orig[(idx_s + step) % n_val]
                if cand.track_id != sh.track_id:
                    donor = cand.shard
                    break
            if donor is None:
                donor = val_orig[(idx_s + 1) % n_val].shard
            donor_guitar[idx_s] = donor.guitar_tokens

    bp = load_depthformer_params_from_checkpoint(args.checkpoint, param_dtype=dtype)
    model = build_a2a_encoder_decoder(compute_dtype=dtype, param_dtype=dtype)

    @jax.jit
    def fwd_banded_ce(params, src, tgt, dad_alpha_val):
        out = teacher_forced_forward(
            model, params, src, tgt, training=False, dad_alpha=dad_alpha_val
        )
        return compute_banded_ce_jax(out.depth_logits, tgt, bands, slice_valid_codebook=True)

    @jax.jit
    def fwd_banded_knob(params, src0, src1, tgt, dad_alpha_val):
        out0 = teacher_forced_forward(
            model, params, src0, tgt, training=False, dad_alpha=dad_alpha_val
        )
        out1 = teacher_forced_forward(
            model, params, src1, tgt, training=False, dad_alpha=dad_alpha_val
        )
        return compute_banded_knob_metrics_jax(
            out1.depth_logits, out0.depth_logits, bands, slice_valid_codebook=True
        )

    specs: list[tuple[str, list[tuple[Path, float]]]] = [("BASE", [])]
    for raw_spec in args.adapters:
        specs.append(parse_adapter_spec(raw_spec))

    # Pre-build all unpadded first-chunk inputs once
    inputs_cache: dict[str, list[tuple[jax.Array, jax.Array]]] = {}

    def _build_set(cfg_tuple, *, mask_guitar=False, use_donor=False):
        key = f"{cfg_tuple}_{mask_guitar}_{use_donor}"
        if key not in inputs_cache:
            items: list[tuple[jax.Array, jax.Array]] = []
            for idx_s, sh in enumerate(val_orig):
                og = donor_guitar.get(idx_s) if use_donor else None
                src, tgt, mask, nv = build_shard_chunks(
                    sh,
                    "bass+drums+other",
                    args.window_frames,
                    cfg_tuple,
                    full_length=False,
                    mask_guitar=mask_guitar,
                    override_guitar_tokens=og,
                )[0]
                assert nv == args.window_frames and bool(mask.all()), (
                    f"Expected unpadded {args.window_frames} frames, got {nv}"
                )
                items.append((jnp.asarray(src, dtype=jnp.int32), jnp.asarray(tgt, dtype=jnp.int32)))
            inputs_cache[key] = items
        return inputs_cache[key]

    p0_real_in = _build_set((0.0, 0.0, 0.0))
    p0_mask_in = _build_set((0.0, 0.0, 0.0), mask_guitar=True)
    p0_shuf_in = _build_set((0.0, 0.0, 0.0), use_donor=True)
    gd_real_in = _build_set((1.4, 0.6, 3.6))
    gd_mask_in = _build_set((1.4, 0.6, 3.6), mask_guitar=True)
    gd_shuf_in = _build_set((1.4, 0.6, 3.6), use_donor=True)
    aud_lo_in = _build_set((1.4, 0.3, 3.6))
    aud_hi_in = _build_set((1.4, 1.4, 3.6))

    results: dict[str, object] = {
        "dtype": args.dtype,
        "window_frames": args.window_frames,
        "bands": [list(b) for b in bands],
        "dad_alphas": [float(a) for a in args.dad_alphas],
        "val_coverage": summarize_val_coverage(val_orig),
        "by_dad_alpha": {},
    }

    print(
        f"Position-banded probe: {len(specs)} models x {n_val} unpadded {args.window_frames}-frame "
        f"val shards x bands={band_labels} x dad_alphas={args.dad_alphas} ({args.dtype})",
        flush=True,
    )

    for da in args.dad_alphas:
        da_key = f"alpha_{da:.2f}"
        results["by_dad_alpha"][da_key] = {}

    def _mean_banded(p_cur, da_cur: float, in_list):
        acc = np.zeros((len(bands),), dtype=np.float64)
        for src, tgt in in_list:
            vals = fwd_banded_ce(p_cur, src, tgt, da_cur)
            acc += np.array([float(v) for v in vals], dtype=np.float64)
        return acc / float(len(in_list))

    for idx_m, (label, chain) in enumerate(specs, start=1):
        params = bp
        for apath, strength in chain:
            lp, lcfg = load_lora_safetensors(apath)
            eff_cfg = scaled_lora_config(lcfg, strength)
            params = apply_lora_deltas(params, lp, eff_cfg)
            del lp

        for da in args.dad_alphas:
            da_key = f"alpha_{da:.2f}"
            p0_r = _mean_banded(params, float(da), p0_real_in)
            p0_m = _mean_banded(params, float(da), p0_mask_in)
            p0_s = _mean_banded(params, float(da), p0_shuf_in)
            gd_r = _mean_banded(params, float(da), gd_real_in)
            gd_m = _mean_banded(params, float(da), gd_mask_in)
            gd_s = _mean_banded(params, float(da), gd_shuf_in)

            knob_keys = ("kl", "sqrt_kl", "logit_rms", "logit_mae", "entropy_p", "entropy_q")
            knob_sums = [{k: 0.0 for k in knob_keys} for _ in bands]
            for (src0, tgt), (src1, _) in zip(aud_lo_in, aud_hi_in, strict=True):
                b_out = fwd_banded_knob(params, src0, src1, tgt, float(da))
                for bi, bm in enumerate(b_out):
                    for k in knob_sums[bi]:
                        knob_sums[bi][k] += float(bm[k])

            per_band: dict[str, dict[str, float]] = {}
            for bi, blab in enumerate(band_labels):
                ks = {k: v / float(n_val) for k, v in knob_sums[bi].items()}
                per_band[blab] = {
                    "plain0_ce": round(float(p0_r[bi]), 4),
                    "plain0_mask_delta": round(float(p0_m[bi] - p0_r[bi]), 4),
                    "plain0_shuf_delta": round(float(p0_s[bi] - p0_r[bi]), 4),
                    "guided_ce": round(float(gd_r[bi]), 4),
                    "guided_mask_delta": round(float(gd_m[bi] - gd_r[bi]), 4),
                    "guided_shuf_delta": round(float(gd_s[bi] - gd_r[bi]), 4),
                    "in_audio_kl": round(ks["kl"], 5),
                    "in_audio_sqrt_kl": round(ks["sqrt_kl"], 5),
                    "in_audio_logit_rms": round(ks["logit_rms"], 5),
                    "in_audio_logit_mae": round(ks["logit_mae"], 5),
                    "entropy_hi": round(ks["entropy_p"], 4),
                    "entropy_lo": round(ks["entropy_q"], 4),
                }
            results["by_dad_alpha"][da_key][label] = per_band
            shuf_str = " ".join(
                f"{bl}={per_band[bl]['guided_shuf_delta']:+.4f}" for bl in band_labels
            )
            kl_str = " ".join(f"{bl}={per_band[bl]['in_audio_kl']:.4f}" for bl in band_labels)
            print(
                f"  [{idx_m}/{len(specs)}] {label:16s} ({da_key}) | "
                f"g_shuf: {shuf_str} | aud_KL: {kl_str}",
                flush=True,
            )

        if chain:
            del params
            gc.collect()

    # Print crisp ratio summary vs BASE per dad_alpha & band
    for da in args.dad_alphas:
        da_key = f"alpha_{da:.2f}"
        base_b = results["by_dad_alpha"][da_key]["BASE"]
        print(f"\n=== POSITION-BANDED RATIOS vs BASE ({da_key}) ===", flush=True)
        for label, _ in specs:
            mb = results["by_dad_alpha"][da_key][label]
            parts = []
            for bl in band_labels:
                r_shuf = mb[bl]["guided_shuf_delta"] / max(base_b[bl]["guided_shuf_delta"], 1e-6)
                r_sqkl = mb[bl]["in_audio_sqrt_kl"] / max(base_b[bl]["in_audio_sqrt_kl"], 1e-6)
                r_rms = mb[bl]["in_audio_logit_rms"] / max(base_b[bl]["in_audio_logit_rms"], 1e-6)
                parts.append(
                    f"{bl}: shuf={mb[bl]['guided_shuf_delta']:+.4f}({100*r_shuf:4.0f}%) "
                    f"sqKL={100*r_sqkl:4.0f}% lgRMS={100*r_rms:4.0f}%"
                )
            print(f"  {label:16s} | " + " | ".join(parts), flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved position-banded diagnostics -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
