#!/usr/bin/env python3
"""Gate 4 Cloud/Local Checkpoint Triage: G2 (guitar-only Goose lock) + G3 (prompt health) + WAVs.

Evaluates `mrt3_base` and candidate LoRA checkpoints in JAX directly on A100/CPU (before
exporting `.mlxfn` bundles) using:
- G2: Style-masked held-out Goose guitar -> accompaniment vs. real Goose accompaniment
  (MusicCoCa cosine similarity + Tier-1 DSP stats).
- G3: 3 contrasting Goose text prompts -> generated audio vs. prompt text embedding
  (MusicCoCa cosine similarity + cross-prompt contrast margin).
- Role check (`bass+drums+other`, `other`, `drums`) saving 15s WAVs for Tier-2 listening.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import safetensors.flax as sff
import sequence_layers.jax as sl
from magenta_rt.config import DROPOUT_ALPHA_CONSTANT
from magenta_rt.jax import spectrostream as jax_ss

from mrt3_goose.audio import write_pcm_48k
from mrt3_goose.export.musiccoca_gates import (
    DEFAULT_G3_GOOSE_PROMPTS,
    AudioHealthStats,
    MusicCoCaEmbeddingBackend,
    compute_audio_health_stats,
    is_drone_vs_reference,
    score_g2_guitar_accompaniment,
    score_g3_prompt_steerability,
)
from mrt3_goose.tokenize.alignment import (
    ENCODER_NUM_CHANNELS,
    INPUT_RVQ_LEVELS,
    MASK_TOKEN_RAW,
    decode_target_unique_tokens,
    pack_encoder_inputs,
)
from mrt3_goose.tokenize.codecs import MusicCoCaStyleEncoder
from mrt3_goose.tokenize.sharder import load_token_shard
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    load_depthformer_params_from_checkpoint,
)
from mrt3_goose.train.lora import (
    apply_lora_deltas,
    load_lora_safetensors,
    scaled_lora_config,
)


class _CachingEmbedder:
    """Memoizes MusicCoCa embeddings across candidates for identical WAV arrays and prompts."""

    def __init__(self, inner: MusicCoCaEmbeddingBackend) -> None:
        self._inner = inner
        self._audio: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
        self._text: dict[str, np.ndarray] = {}

    def embed_audio_48k(self, audio_48k_stereo: np.ndarray) -> np.ndarray:
        key = (id(audio_48k_stereo), audio_48k_stereo.shape)
        if key not in self._audio:
            self._audio[key] = self._inner.embed_audio_48k(audio_48k_stereo)
        return self._audio[key]

    def embed_text(self, text: str) -> np.ndarray:
        if text not in self._text:
            self._text[text] = self._inner.embed_text(text)
        return self._text[text]


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 4 MusicCoCa G2/G3 + DSP checkpoint triage.")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to mrt3_base.safetensors")
    ap.add_argument("--magenta-home", type=Path, required=True, help="Magenta RT assets root")
    ap.add_argument(
        "--heldout-shards",
        type=Path,
        nargs="+",
        required=True,
        help="One or more held-out .npz shards containing guitar_tokens & role_bass_drums_other.",
    )
    ap.add_argument(
        "--adapters",
        nargs="+",
        required=True,
        help="Candidate adapters as `label=path/to/lora.safetensors`.",
    )
    ap.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[1.0],
        help="LoRA strength multipliers in (0, 2] to sweep per adapter (default: 1.0).",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON + WAVs")
    ap.add_argument(
        "--seconds", type=float, default=15.0, help="Seconds per G2 eval render (default 15)"
    )
    ap.add_argument("--g3-seconds", type=float, default=10.0, help="Seconds per G3 prompt clip")
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 1337],
        help="Random seeds per G2 render (default: 42 1337 for multi-seed variance check).",
    )
    ap.add_argument(
        "--dad-alpha",
        type=float,
        default=1.0,
        help="DistanceAwareDropout alpha constant during sampling (default: 1.0 = Hello A2A).",
    )
    ap.add_argument(
        "--style-rvq-levels",
        type=int,
        default=4,
        help="Active MusicCoCa style RVQ levels for G3 prompts (default: 4 = Hello A2A).",
    )
    ap.add_argument(
        "--use-style-mapper",
        action="store_true",
        help="Enable MusicCoCa text->audio mapper for G3 (default: False = Hello A2A).",
    )
    ap.add_argument(
        "--extra-roles",
        nargs="*",
        default=["other", "drums"],
        help="Extra solo roles to render on the first held-out clip for drone/silence triage.",
    )
    ap.add_argument(
        "--accomp-delay-frames",
        type=int,
        default=7,
        help="Measured frames by which offline accomp leads guitar (default: 7 = 280 ms).",
    )
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    bp = load_depthformer_params_from_checkpoint(args.checkpoint, param_dtype=jnp.bfloat16)
    model = build_a2a_encoder_decoder(compute_dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    ss_cfg = jax_ss.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=12,
        encoded_truncation_level=12,
        use_unique_codes=False,
    )
    ss_model = ss_cfg.make()
    flat = sff.load_file(str(args.checkpoint))
    nested = flaxtu.unflatten_dict({tuple(k.split("/")): v for k, v in flat.items()})
    ss_params = {
        "params": {
            "quantizer": nested["params"]["soundstream"]["quantizer"],
            "decoder": nested["params"]["soundstream"]["decoder"],
        }
    }

    @jax.jit
    def decode_codes(codes_t_q: jnp.ndarray) -> jnp.ndarray:
        seq = sl.Sequence(codes_t_q[None, :, :], jnp.ones((1, codes_t_q.shape[0]), dtype=jnp.bool_))
        return ss_model.apply(
            ss_params, seq, training=False, method=ss_model.codes_to_waveform
        ).values[0]

    def init_state(p, seed: int = 0):
        return model.apply(
            p,
            1,
            sl.ChannelSpec(shape=(ENCODER_NUM_CHANNELS,), dtype=jnp.int32),
            {},
            rngs={"random": jax.random.PRNGKey(int(seed))},
            method=lambda m, b, s, c: m.sampler.get_initial_state(
                b, s, training=False, constants=c
            ),
        )

    @jax.jit
    def step_fn(p, x_vals, st, rng):
        x_seq = sl.Sequence(x_vals, jnp.ones((1, 1), dtype=jnp.bool_))
        consts = {
            "temperature": jnp.array([1.0], dtype=jnp.float32),
            "top_k": jnp.array([30], dtype=jnp.int32),
            DROPOUT_ALPHA_CONSTANT: jnp.array([args.dad_alpha], dtype=jnp.float32),
        }
        out_seq, new_st = model.apply(
            p,
            x_seq,
            st,
            consts,
            rngs={"random": rng},
            method=lambda m, x, s, c: m.sampler.step(x, s, training=False, constants=c),
        )
        return out_seq.values[0, 0], new_st

    def run_stream(params, src_t_24: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        src = jnp.asarray(src_t_24[None], dtype=jnp.int32)
        state = init_state(params, seed=seed)
        key = jax.random.PRNGKey(seed)
        toks = []
        for t in range(src_t_24.shape[0]):
            tok, state = step_fn(params, src[:, t : t + 1, :], state, jax.random.fold_in(key, t))
            toks.append(np.asarray(tok))
        raw = decode_target_unique_tokens(np.stack(toks, axis=0))
        wav = np.asarray(decode_codes(jnp.asarray(raw, dtype=jnp.int32)), dtype=np.float32)
        return wav, raw

    style_enc = MusicCoCaStyleEncoder(magenta_home=args.magenta_home)
    embedder = _CachingEmbedder(MusicCoCaEmbeddingBackend(magenta_home=args.magenta_home))

    n_g2 = int(round(args.seconds * 25))
    n_g3 = int(round(args.g3_seconds * 25))

    # Load held-out shards and decode real reference accompaniment + guitar WAVs
    heldout = [load_token_shard(p) for p in args.heldout_shards]
    ref_accomp: dict[str, np.ndarray] = {}
    ref_stats: dict[str, AudioHealthStats] = {}
    ref_role_stats: dict[str, AudioHealthStats] = {}
    guitar_in: dict[str, np.ndarray] = {}
    guitar_wav: dict[str, np.ndarray] = {}
    for sh_idx, sh in enumerate(heldout):
        cid = sh.slice_id[-36:]
        n_use = min(n_g2, sh.guitar_tokens.shape[0] - 8)
        guitar_in[cid] = sh.guitar_tokens[:n_use]
        real_bdo = sh.role_tokens["bass+drums+other"][8 : 8 + n_use]
        ref_accomp[cid] = np.asarray(
            decode_codes(jnp.asarray(real_bdo, dtype=jnp.int32)), dtype=np.float32
        )
        ref_st = compute_audio_health_stats(ref_accomp[cid], raw_q0=real_bdo[:, 0])
        ref_stats[cid] = ref_st
        print(f"[REF] REAL_GOOSE  {cid:42s} | {ref_st.summary_str()}", flush=True)
        if sh_idx == 0:
            for role in args.extra_roles:
                if role in sh.role_tokens:
                    real_r = sh.role_tokens[role][8 : 8 + n_use]
                    r_wav = np.asarray(
                        decode_codes(jnp.asarray(real_r, dtype=jnp.int32)), dtype=np.float32
                    )
                    r_st = compute_audio_health_stats(r_wav, raw_q0=real_r[:, 0])
                    ref_role_stats[role] = r_st
                    print(f"[REF] REAL_GOOSE  {role:42s} | {r_st.summary_str()}", flush=True)
        guitar_wav[cid] = np.asarray(
            decode_codes(jnp.asarray(sh.guitar_tokens[:n_use], dtype=jnp.int32)), dtype=np.float32
        )

    def _mix_guitar_and_accomp(g_w: np.ndarray, a_w: np.ndarray) -> np.ndarray:
        delay_samples = max(0, int(args.accomp_delay_frames) * 1920)
        if delay_samples > 0:
            a_aligned = np.concatenate(
                [np.zeros((delay_samples, 2), dtype=np.float32), a_w], axis=0
            )[: g_w.shape[0]]
        else:
            a_aligned = a_w[: g_w.shape[0]]
        n = min(g_w.shape[0], a_aligned.shape[0])
        mix = 0.7 * g_w[:n] + 0.9 * a_aligned[:n]
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 0.98:
            mix = mix * (0.98 / peak)
        return mix.astype(np.float32)

    # Pre-encode G3 text prompt tokens (default k=4, use_mapper=False matching Hello A2A)
    g3_prompt_tokens: dict[str, np.ndarray] = {}
    k_style = max(1, min(12, int(args.style_rvq_levels)))
    for prompt in DEFAULT_G3_GOOSE_PROMPTS:
        tok = style_enc.encode_text(prompt, use_mapper=bool(args.use_style_mapper)).astype(np.int32)
        if k_style < 12:
            tok[k_style:] = MASK_TOKEN_RAW
        g3_prompt_tokens[prompt] = np.tile(tok[None, :], (n_g3, 1))

    candidates: list[tuple[str, Path | None, float]] = [("BASE", None, 1.0)]
    show_strength_tag = len(args.strengths) > 1 or any(abs(s - 1.0) > 1e-9 for s in args.strengths)
    for spec in args.adapters:
        label, path_str = spec.split("=", 1)
        for strength in args.strengths:
            tag = f"{label.strip()}@{strength:.2f}" if show_strength_tag else label.strip()
            candidates.append((tag, Path(path_str.strip()), float(strength)))

    g2_by_model: dict[str, dict[str, np.ndarray]] = {}
    g3_by_model: dict[str, dict[str, np.ndarray]] = {}
    dsp_summary: dict[str, dict[str, dict[str, object]]] = {}
    ref_accomp_seeded: dict[str, np.ndarray] = {}
    first_cid = next(iter(guitar_in))
    for cid, rw in ref_accomp.items():
        for seed in args.seeds:
            ref_accomp_seeded[f"{cid}__s{seed}"] = rw

    for label, adapter_path, strength in candidates:
        if adapter_path is None:
            params = bp
        else:
            lp, lcfg = load_lora_safetensors(adapter_path)
            eff_cfg = scaled_lora_config(lcfg, strength)
            params = apply_lora_deltas(bp, lp, eff_cfg)

        g2_by_model[label] = {}
        g3_by_model[label] = {}
        dsp_summary[label] = {}

        # G2: Style-masked guitar-only accompaniment across every seed
        for idx, (cid, g_tok) in enumerate(guitar_in.items()):
            st_masked = np.full((g_tok.shape[0], 12), MASK_TOKEN_RAW, dtype=np.int32)
            src = pack_encoder_inputs(
                style_tokens=st_masked,
                guitar_tokens=g_tok,
                role_id="bass+drums+other",
                cfg_musiccoca=1.4,
                cfg_audio=0.6,
                cfg_role=3.6,
                mask_style=True,
            )
            for seed in args.seeds:
                key = f"{cid}__s{seed}"
                wav, raw = run_stream(params, src, seed=seed + idx)
                g2_by_model[label][key] = wav
                st = compute_audio_health_stats(wav, raw_q0=raw[:, 0])
                st_dict: dict[str, object] = dict(st.to_dict())
                drift_str = ""
                if raw.shape[0] >= 750 and wav.shape[0] >= 30 * 48000:
                    st_early = compute_audio_health_stats(wav[: 15 * 48000], raw_q0=raw[:375, 0])
                    st_late = compute_audio_health_stats(wav[-15 * 48000 :], raw_q0=raw[-375:, 0])
                    st_dict["early_15s"] = st_early.to_dict()
                    st_dict["late_15s"] = st_late.to_dict()
                    drift_str = (
                        f" | drift uq0={st_early.unique_q0}->{st_late.unique_q0}"
                        f" top1={st_early.top1_q0_pct:.1f}->{st_late.top1_q0_pct:.1f}%"
                    )
                dsp_summary[label][f"G2__{key}"] = st_dict
                write_pcm_48k(wav_dir / f"{label}__G2__{key}.wav", wav, subtype="PCM_16")
                write_pcm_48k(
                    wav_dir / f"{label}__G2_mix__{key}.wav",
                    _mix_guitar_and_accomp(guitar_wav[cid], wav),
                    subtype="PCM_16",
                )
                is_dr, dr_reason = is_drone_vs_reference(st, ref_stats.get(cid))
                st_dict["drone_flagged"] = is_dr
                st_dict["drone_reason"] = dr_reason
                flag = f" [DRONE:{dr_reason}]" if is_dr else ""
                print(
                    f"[G2] {label:12s} {key:42s} | {st.summary_str()}{drift_str}{flag}",
                    flush=True,
                )

        # Extra solo roles on the first held-out clip (catches siren/drone keys & dead drums)
        for role_idx, role in enumerate(args.extra_roles):
            g_tok = guitar_in[first_cid]
            st_masked = np.full((g_tok.shape[0], 12), MASK_TOKEN_RAW, dtype=np.int32)
            src = pack_encoder_inputs(
                style_tokens=st_masked,
                guitar_tokens=g_tok,
                role_id=role,
                cfg_musiccoca=1.4,
                cfg_audio=0.6,
                cfg_role=3.6,
                mask_style=True,
            )
            seed0 = args.seeds[0]
            wav, raw = run_stream(params, src, seed=seed0 + 50 + role_idx)
            st = compute_audio_health_stats(wav, raw_q0=raw[:, 0])
            is_dr, dr_reason = is_drone_vs_reference(st, ref_role_stats.get(role))
            r_dict: dict[str, object] = dict(st.to_dict())
            r_dict["drone_flagged"] = is_dr
            r_dict["drone_reason"] = dr_reason
            dsp_summary[label][f"ROLE_{role}__{first_cid}"] = r_dict
            write_pcm_48k(
                wav_dir / f"{label}__ROLE_{role}__{first_cid}.wav", wav, subtype="PCM_16"
            )
            flag = f" [DRONE:{dr_reason}]" if is_dr else ""
            print(f"[RL] {label:12s} {role:16s} | {st.summary_str()}{flag}", flush=True)

        # G3: Text-prompt steerability (no input audio, matching LvW-Music-RT G3)
        masked_guitar = np.full((n_g3, INPUT_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
        seed0 = args.seeds[0]
        for p_idx, prompt in enumerate(DEFAULT_G3_GOOSE_PROMPTS):
            src = pack_encoder_inputs(
                style_tokens=g3_prompt_tokens[prompt],
                guitar_tokens=masked_guitar,
                role_id="bass+drums+other",
                cfg_musiccoca=1.4,
                cfg_audio=0.6,
                cfg_role=3.6,
                mask_guitar=True,
            )
            wav, raw = run_stream(params, src, seed=seed0 + 100 + p_idx)
            g3_by_model[label][prompt] = wav
            st = compute_audio_health_stats(wav, raw_q0=raw[:, 0])
            dsp_summary[label][f"G3_prompt_{p_idx}"] = st.to_dict()
            write_pcm_48k(wav_dir / f"{label}__G3_p{p_idx}.wav", wav, subtype="PCM_16")

    report: dict[str, object] = {
        "dad_alpha": args.dad_alpha,
        "style_rvq_levels": k_style,
        "use_style_mapper": bool(args.use_style_mapper),
        "seeds": list(args.seeds),
        "prompts": list(DEFAULT_G3_GOOSE_PROMPTS),
        "heldout_clips": sorted(guitar_in.keys()),
        "reference_dsp_health": {
            "G2": {cid: st.to_dict() for cid, st in ref_stats.items()},
            "ROLES": {r: st.to_dict() for r, st in ref_role_stats.items()},
        },
        "dsp_health": dsp_summary,
        "gates": {},
    }

    print(
        f"\n=== GATE 4 MUSICCOCA G2 (dad_alpha={args.dad_alpha}) & G3 (k={k_style}) ===",
        flush=True,
    )
    for label, _, _ in candidates:
        if label == "BASE":
            continue
        g2_res = score_g2_guitar_accompaniment(
            model_label=label,
            reference_accomp_by_clip=ref_accomp_seeded,
            base_accomp_by_clip=g2_by_model["BASE"],
            candidate_accomp_by_clip=g2_by_model[label],
            embedder=embedder,
        )
        g3_res = score_g3_prompt_steerability(
            model_label=label,
            prompts=DEFAULT_G3_GOOSE_PROMPTS,
            base_audio_by_prompt=g3_by_model["BASE"],
            candidate_audio_by_prompt=g3_by_model[label],
            embedder=embedder,
            max_regression=0.03,
        )
        report["gates"][label] = {"G2": g2_res.to_dict(), "G3": g3_res.to_dict()}
        print(
            f"  {label:10s} | "
            f"G2={g2_res.candidate_mean:.4f} (base {g2_res.base_mean:.4f}, "
            f"delta {g2_res.delta:+.4f}, wins {g2_res.wins}/{g2_res.total}, "
            f"{'PASS' if g2_res.passed else 'FAIL'}) | "
            f"G3={g3_res.candidate_mean:.4f} (base {g3_res.base_mean:.4f}, "
            f"delta {g3_res.delta:+.4f}, margin {g3_res.mean_contrast_margin:+.4f}, "
            f"{'PASS' if g3_res.passed else 'FAIL'})",
            flush=True,
        )

    out_json = out_dir / "gate4_musiccoca_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
