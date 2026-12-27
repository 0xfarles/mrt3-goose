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

from mrt3_goose.audio import read_audio_stereo_48k, write_pcm_48k
from mrt3_goose.export.following_metrics import (
    score_following_lock,
    score_switch_response,
)
from mrt3_goose.export.musiccoca_gates import (
    DEFAULT_G3_GOOSE_PROMPTS,
    AudioHealthStats,
    MusicCoCaEmbeddingBackend,
    compute_audio_health_stats,
    is_drone_vs_reference,
    score_g2_guitar_accompaniment,
    score_g3_prompt_steerability,
    select_active_role_clips,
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
        "--role-shards",
        type=Path,
        nargs="+",
        default=None,
        help="Optional held-out .npz shards for solo-role probes (e.g. active-keys val shards; "
        "defaults to --heldout-shards when omitted).",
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
        help="Extra solo roles to render across active held-out clips and all seeds.",
    )
    ap.add_argument(
        "--max-role-clips",
        type=int,
        default=4,
        help="Max active held-out clips per extra solo role (default: 4, across all seeds).",
    )
    ap.add_argument(
        "--role-min-other-rms-dbfs",
        type=float,
        default=-28.0,
        help="Min real `other` stem RMS dBFS for solo-keys clip selection (skips resting keys).",
    )
    ap.add_argument(
        "--role-min-drums-rms-dbfs",
        type=float,
        default=-30.0,
        help="Minimum real `drums` stem RMS dBFS for solo-drums clip selection.",
    )
    ap.add_argument(
        "--accomp-delay-frames",
        type=int,
        default=7,
        help="Measured frames by which offline accomp leads guitar (default: 7 = 280 ms).",
    )
    ap.add_argument(
        "--switch-test-pairs",
        type=int,
        default=0,
        help="Optional guitar A->B 10s splice switch tests per model (default: 0).",
    )
    ap.add_argument(
        "--raw-guitar-wavs",
        type=Path,
        nargs="*",
        default=None,
        help="Optional 48 kHz guitar WAV/FLAC studies (encoded with SpectroStream for lock).",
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

    # Load held-out shards (for G2) and optional separate role shards (for active solo-role probes)
    heldout = [load_token_shard(p) for p in args.heldout_shards]
    role_pool = [load_token_shard(p) for p in args.role_shards] if args.role_shards else heldout
    ref_accomp: dict[str, np.ndarray] = {}
    ref_stats: dict[str, AudioHealthStats] = {}
    ref_role_stats: dict[str, dict[str, AudioHealthStats]] = {r: {} for r in args.extra_roles}
    guitar_in: dict[str, np.ndarray] = {}
    role_guitar_in: dict[str, np.ndarray] = {}
    guitar_wav: dict[str, np.ndarray] = {}
    for sh in heldout:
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
        guitar_wav[cid] = np.asarray(
            decode_codes(jnp.asarray(sh.guitar_tokens[:n_use], dtype=jnp.int32)), dtype=np.float32
        )

    # Optional user raw guitar studies (e.g. FOLLOWING_PLAN.md Step 1 four DI/amped studies)
    raw_study_guitar_in: dict[str, np.ndarray] = {}
    raw_study_guitar_wav: dict[str, np.ndarray] = {}
    if args.raw_guitar_wavs:
        from mrt3_goose.tokenize.codecs import JaxSpectroStreamEncoder

        ss_enc = JaxSpectroStreamEncoder(checkpoint_path=args.checkpoint)
        for wp in args.raw_guitar_wavs:
            w_audio = read_audio_stereo_48k(wp)
            max_samples = int(round(args.seconds * 48000))
            w_trim = w_audio[: min(w_audio.shape[0], max_samples)]
            w_tok = ss_enc.encode(w_trim, num_rvq=INPUT_RVQ_LEVELS).astype(np.int32)
            sid = f"study__{wp.stem[-28:]}"
            raw_study_guitar_in[sid] = w_tok
            raw_study_guitar_wav[sid] = w_trim[: w_tok.shape[0] * 1920]
            print(
                f"[STUDY] Loaded raw guitar study '{sid}' ({w_tok.shape[0] / 25.0:.1f}s)",
                flush=True,
            )

    for sh in role_pool:
        cid = sh.slice_id[-36:]
        n_use = min(n_g2, sh.guitar_tokens.shape[0] - 8)
        role_guitar_in[cid] = sh.guitar_tokens[:n_use]
        for role in args.extra_roles:
            if role in sh.role_tokens:
                real_r = sh.role_tokens[role][8 : 8 + n_use]
                r_wav = np.asarray(
                    decode_codes(jnp.asarray(real_r, dtype=jnp.int32)), dtype=np.float32
                )
                r_st = compute_audio_health_stats(r_wav, raw_q0=real_r[:, 0])
                ref_role_stats[role][cid] = r_st
                print(
                    f"[REF] REAL_GOOSE  {role}:{cid:36s} | {r_st.summary_str()}",
                    flush=True,
                )

    role_min_rms = {
        "other": float(args.role_min_other_rms_dbfs),
        "drums": float(args.role_min_drums_rms_dbfs),
    }
    role_clips_selected: dict[str, list[str]] = {}
    role_clips_met_threshold: dict[str, bool] = {}
    for role in args.extra_roles:
        min_db = role_min_rms.get(role, -30.0)
        selected_cids, met_thresh = select_active_role_clips(
            ref_role_stats.get(role, {}),
            min_rms_dbfs=min_db,
            max_clips=int(args.max_role_clips),
        )
        if not selected_cids and role_guitar_in:
            selected_cids = list(role_guitar_in.keys())[: int(args.max_role_clips)]
        role_clips_selected[role] = selected_cids
        role_clips_met_threshold[role] = bool(met_thresh)
        status_note = "" if met_thresh else f" (WARN: none >= {min_db:.1f} dBFS, using loudest)"
        rms_str = ", ".join(
            f"{c}({ref_role_stats[role][c].rms_dbfs:.1f}dB)"
            for c in selected_cids
            if c in ref_role_stats.get(role, {})
        )
        print(
            f"[ROLE_CLIPS] {role:8s} ({len(selected_cids)} clips x {len(args.seeds)} seeds)"
            f"{status_note}: {rms_str}",
            flush=True,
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
    study_by_model: dict[str, dict[str, np.ndarray]] = {}
    switch_by_model: dict[str, list[dict[str, object]]] = {}
    dsp_summary: dict[str, dict[str, dict[str, object]]] = {}
    role_summary: dict[str, dict[str, dict[str, object]]] = {}
    ref_accomp_seeded: dict[str, np.ndarray] = {}
    for cid, rw in ref_accomp.items():
        for seed in args.seeds:
            ref_accomp_seeded[f"{cid}__s{seed}"] = rw

    # Pre-select switch test pairs (A -> B at 10s) if requested
    switch_pairs: list[tuple[str, str]] = []
    if int(args.switch_test_pairs) > 0 and len(guitar_in) >= 2:
        g_cids = sorted(guitar_in.keys())
        for i in range(min(int(args.switch_test_pairs), len(g_cids))):
            a_cid = g_cids[i]
            b_cid = g_cids[(i + 1) % len(g_cids)]
            switch_pairs.append((a_cid, b_cid))

    for label, adapter_path, strength in candidates:
        if adapter_path is None:
            params = bp
        else:
            lp, lcfg = load_lora_safetensors(adapter_path)
            eff_cfg = scaled_lora_config(lcfg, strength)
            params = apply_lora_deltas(bp, lp, eff_cfg)

        g2_by_model[label] = {}
        g3_by_model[label] = {}
        study_by_model[label] = {}
        switch_by_model[label] = []
        dsp_summary[label] = {}
        role_summary[label] = {}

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

        # Extra solo roles across active held-out clips & all seeds (squeals/drones/dead stems)
        for role_idx, role in enumerate(args.extra_roles):
            sel_cids = role_clips_selected.get(role, [])
            flagged_cnt = 0
            squeal_cnt = 0
            sq_vals: list[float] = []
            rms_vals: list[float] = []
            uq0_vals: list[int] = []
            for clip_idx, cid in enumerate(sel_cids):
                g_tok = role_guitar_in[cid]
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
                ref_r = ref_role_stats.get(role, {}).get(cid)
                for seed in args.seeds:
                    rkey = f"{cid}__s{seed}"
                    wav, raw = run_stream(params, src, seed=seed + 50 + role_idx * 17 + clip_idx)
                    st = compute_audio_health_stats(wav, raw_q0=raw[:, 0])
                    is_dr, dr_reason = is_drone_vs_reference(st, ref_r)
                    r_dict: dict[str, object] = dict(st.to_dict())
                    r_dict["drone_flagged"] = is_dr
                    r_dict["drone_reason"] = dr_reason
                    dsp_summary[label][f"ROLE_{role}__{rkey}"] = r_dict
                    write_pcm_48k(
                        wav_dir / f"{label}__ROLE_{role}__{rkey}.wav", wav, subtype="PCM_16"
                    )
                    if is_dr:
                        flagged_cnt += 1
                    if "squeal" in dr_reason:
                        squeal_cnt += 1
                    if st.tonal_peak_hi_pct is not None:
                        sq_vals.append(st.tonal_peak_hi_pct)
                    rms_vals.append(st.rms_dbfs)
                    if st.unique_q0 is not None:
                        uq0_vals.append(st.unique_q0)
                    flag = f" [DRONE:{dr_reason}]" if is_dr else ""
                    print(
                        f"[RL] {label:12s} {role}:{rkey:36s} | {st.summary_str()}{flag}",
                        flush=True,
                    )
            tot_r = len(sel_cids) * len(args.seeds)
            role_summary[label][role] = {
                "total": tot_r,
                "flagged": flagged_cnt,
                "squeal_flagged": squeal_cnt,
                "mean_tonal_peak_hi_pct": round(float(np.mean(sq_vals)), 2) if sq_vals else 0.0,
                "mean_rms_dbfs": round(float(np.mean(rms_vals)), 2) if rms_vals else -120.0,
                "min_unique_q0": min(uq0_vals) if uq0_vals else 0,
            }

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

        # Optional raw user guitar studies (render + save mix for listening & lock scoring)
        for s_idx, (sid, g_tok) in enumerate(raw_study_guitar_in.items()):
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
                key = f"{sid}__s{seed}"
                wav, raw = run_stream(params, src, seed=seed + 200 + s_idx)
                study_by_model[label][key] = wav
                write_pcm_48k(wav_dir / f"{label}__STUDY__{key}.wav", wav, subtype="PCM_16")
                write_pcm_48k(
                    wav_dir / f"{label}__STUDY_mix__{key}.wav",
                    _mix_guitar_and_accomp(raw_study_guitar_wav[sid], wav),
                    subtype="PCM_16",
                )

        # Optional 10s guitar A -> B switch response test
        sw_frames = 250  # 10s pre + 10s post
        for p_idx, (a_cid, b_cid) in enumerate(switch_pairs):
            ga = guitar_in[a_cid]
            gb = guitar_in[b_cid]
            if ga.shape[0] < sw_frames or gb.shape[0] < sw_frames:
                continue
            g_spliced = np.concatenate([ga[:sw_frames], gb[:sw_frames]], axis=0)
            st_masked = np.full((g_spliced.shape[0], 12), MASK_TOKEN_RAW, dtype=np.int32)
            src = pack_encoder_inputs(
                style_tokens=st_masked,
                guitar_tokens=g_spliced,
                role_id="bass+drums+other",
                cfg_musiccoca=1.4,
                cfg_audio=0.6,
                cfg_role=3.6,
                mask_style=True,
            )
            for seed in args.seeds:
                wav, _ = run_stream(params, src, seed=seed + 300 + p_idx)
                sw_res = score_switch_response(
                    f"{a_cid}__to__{b_cid}__s{seed}",
                    guitar_wav[a_cid][: sw_frames * 1920],
                    guitar_wav[b_cid][: sw_frames * 1920],
                    wav,
                    switch_sec=10.0,
                    accomp_delay_frames=int(args.accomp_delay_frames),
                )
                switch_by_model[label].append(sw_res.to_dict())

    # Free-running Following Lock (onset primary, tight ±5 lag, compensated look-ahead delay)
    following_lock: dict[str, dict[str, object]] = {}
    if len(guitar_wav) >= 2:
        # ref_accomp comes from sh.role_tokens[8 : 8 + n_use], leading guitar_wav by 8 frames
        ref_lock = score_following_lock(
            guitar_wav, ref_accomp, accomp_delay_frames=8, max_lag_frames=5
        )
        following_lock["REAL_GOOSE"] = ref_lock.to_dict()
        print(
            "\n=== FOLLOWING LOCK (onset primary, tight ±5 lag, delay-compensated) ===",
            flush=True,
        )
        print(f"  {'REAL_GOOSE':18s} | {ref_lock.summary_str()}", flush=True)
        for label, _, _ in candidates:
            m_lock = score_following_lock(
                guitar_wav,
                g2_by_model[label],
                accomp_delay_frames=int(args.accomp_delay_frames),
                max_lag_frames=5,
            )
            following_lock[label] = m_lock.to_dict()
            print(f"  {label:18s} | {m_lock.summary_str()}", flush=True)

    study_following_lock: dict[str, dict[str, object]] = {}
    if len(raw_study_guitar_wav) >= 2:
        for label, _, _ in candidates:
            s_lock = score_following_lock(
                raw_study_guitar_wav,
                study_by_model[label],
                accomp_delay_frames=int(args.accomp_delay_frames),
                max_lag_frames=5,
            )
            study_following_lock[label] = s_lock.to_dict()

    report: dict[str, object] = {
        "dad_alpha": args.dad_alpha,
        "style_rvq_levels": k_style,
        "use_style_mapper": bool(args.use_style_mapper),
        "seeds": list(args.seeds),
        "prompts": list(DEFAULT_G3_GOOSE_PROMPTS),
        "heldout_clips": sorted(guitar_in.keys()),
        "role_clips_selected": role_clips_selected,
        "role_clips_met_threshold": role_clips_met_threshold,
        "reference_dsp_health": {
            "G2": {cid: st.to_dict() for cid, st in ref_stats.items()},
            "ROLES": {
                r: {cid: st.to_dict() for cid, st in cdict.items()}
                for r, cdict in ref_role_stats.items()
            },
        },
        "following_lock": following_lock,
        "study_following_lock": study_following_lock,
        "switch_test": switch_by_model,
        "role_summary": role_summary,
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
