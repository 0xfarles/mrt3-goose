"""Regression tests for Astra's MRT3 Jam Engine review findings (WP1 + WP3) and E1-E4 hooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.flax as safetensors_flax

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.config import (
    TrainConfig,
    TrainDataConfig,
    TrainLoopConfig,
    TrainLoRASpec,
    TrainOptimConfig,
)
from mrt3_goose.export.following_metrics import (
    FRAME_HOP_SAMPLES,
    compute_switch_t80_sec,
    paired_track_bootstrap,
    score_switch_response,
)
from mrt3_goose.export.mlx_bench_core import FrontierMlxRunner
from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    INPUT_RVQ_LEVELS,
    LOOKAHEAD_FRAMES,
    ROLE_NAMES,
    ROLE_SHARD_KEYS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
)
from mrt3_goose.tokenize.sharder import verify_existing_shard
from mrt3_goose.train.dataset import (
    build_deterministic_eval_batches,
    load_shards,
    summarize_eval_batches,
)
from mrt3_goose.train.forward import build_a2a_encoder_decoder, init_a2a_params
from mrt3_goose.train.loop import run_lora_training
from mrt3_goose.train.lora import (
    LoRAConfig,
    classify_lora_kernel_group,
    init_lora_params,
    load_lora_safetensors,
    merge_hybrid_lora_to_safetensors,
    merge_lora_to_safetensors,
)


def _write_synthetic_shard(
    path: Path,
    *,
    slice_id: str,
    track_id: str,
    num_frames: int = 80,
    lookahead_frames: int = LOOKAHEAD_FRAMES,
    style_hop_frames: int = 125,
    other_gain_db: float = 0.0,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    arrays: dict[str, Any] = {
        "guitar_tokens": rng.integers(
            0, CODEBOOK_SIZE, size=(num_frames, INPUT_RVQ_LEVELS), dtype=np.uint16
        ),
        "style_tokens": rng.integers(
            0, CODEBOOK_SIZE, size=(3, STYLE_RVQ_LEVELS), dtype=np.uint16
        ),
        "style_hop_frames": np.asarray(style_hop_frames, dtype=np.int32),
        "lookahead_frames": np.asarray(lookahead_frames, dtype=np.int32),
        "metadata_json": np.asarray(
            json.dumps(
                {
                    "slice_id": slice_id,
                    "track_id": track_id,
                    "energy_state": "groove",
                    "num_frames": num_frames,
                    "aligned_frames": num_frames - lookahead_frames,
                    "lookahead_frames": lookahead_frames,
                    "other_gain_db": other_gain_db,
                    "mix_attenuation_db": 0.0,
                    "roles": list(ROLE_NAMES),
                }
            )
        ),
    }
    for r_name in ROLE_NAMES:
        arrays[ROLE_SHARD_KEYS[r_name]] = rng.integers(
            0, CODEBOOK_SIZE, size=(num_frames, TARGET_RVQ_LEVELS), dtype=np.uint16
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def test_eval_batches_role_and_track_balance_and_microbatch_invariance(tmp_path: Path) -> None:
    """Astra §1 Probe 1: 19 shards x 7 roles w/ 16 eval slots must cover full-band + all tracks."""
    shards_dir = tmp_path / "shards"
    # 5 held-out tracks totaling 19 shards (mirroring Cotter 2026's exact validation shard count)
    counts_per_track = [5, 5, 4, 3, 2]
    idx = 0
    for t_i, count in enumerate(counts_per_track):
        tid = f"track_{t_i:02d}"
        for s_i in range(1, count + 1):
            sid = f"{tid}__s{s_i:03d}"
            _write_synthetic_shard(
                shards_dir / f"{sid}.npz",
                slice_id=sid,
                track_id=tid,
                num_frames=80,
                seed=500 + idx,
            )
            idx += 1

    val_shards = load_shards([shards_dir])
    assert len(val_shards) == 19
    cfg = TrainDataConfig(window_frames=32, eval_num_batches=8)

    batches_b2 = build_deterministic_eval_batches(
        val_shards, cfg, batch_size=2, num_batches=8
    )
    cov = summarize_eval_batches(batches_b2, val_shards, expected_roles=cfg.roles)
    assert cov["num_examples"] == 16
    assert cov["tracks_covered"] == 5
    assert cov["role_counts"]["bass+drums+other"] == 10
    assert cov["missing_roles"] == []
    for r in cfg.roles:
        if r != "bass+drums+other":
            assert cov["role_counts"][r] == 1

    # Benchmark panel must stay bit-identical when micro_batch_size changes (4x4 == 8x2 == 16)
    batches_b4 = build_deterministic_eval_batches(
        val_shards, cfg, batch_size=4, num_batches=4
    )
    flat_sids_b2 = [sid for eb in batches_b2 for sid in eb.slice_ids]
    flat_sids_b4 = [sid for eb in batches_b4 for sid in eb.slice_ids]
    flat_roles_b2 = [r for eb in batches_b2 for r in eb.roles]
    flat_roles_b4 = [r for eb in batches_b4 for r in eb.roles]
    assert flat_sids_b2 == flat_sids_b4
    assert flat_roles_b2 == flat_roles_b4
    src_b2 = np.concatenate([eb.source_tokens for eb in batches_b2], axis=0)
    src_b4 = np.concatenate([eb.source_tokens for eb in batches_b4], axis=0)
    tgt_b2 = np.concatenate([eb.target_unique_tokens for eb in batches_b2], axis=0)
    tgt_b4 = np.concatenate([eb.target_unique_tokens for eb in batches_b4], axis=0)
    np.testing.assert_array_equal(src_b2, src_b4)
    np.testing.assert_array_equal(tgt_b2, tgt_b4)


def test_resume_rejects_early_step_mismatch_supports_init_and_exact_rng_parity(
    tmp_path: Path,
) -> None:
    """Astra §1 Probe 2: step-2 adapter must not silently pair with step-6 optimizer/state."""
    shards_dir = tmp_path / "shards"
    for i in range(3):
        _write_synthetic_shard(
            shards_dir / f"tr{i}__s001.npz",
            slice_id=f"tr{i}__s001",
            track_id=f"tr{i}",
            num_frames=72,
            seed=700 + i,
        )

    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    base_params = init_a2a_params(model, jax.random.PRNGKey(901))

    def _make_cfg(out_dir: Path, max_steps: int, save_every: int = 2) -> TrainConfig:
        return TrainConfig(
            shards_dir=str(shards_dir),
            lora=TrainLoRASpec(rank=4, alpha=8.0, target_scope="depth_decoder", dtype="float32"),
            data=TrainDataConfig(window_frames=24, val_fraction=0.0, roles=("bass+drums+other",)),
            optim=TrainOptimConfig(learning_rate=5e-3, min_learning_rate=5e-4, warmup_steps=2),
            loop=TrainLoopConfig(
                max_steps=max_steps,
                micro_batch_size=2,
                grad_accum_steps=1,
                compute_dtype="float32",
                base_param_dtype="float32",
                remat=False,
                dropout_enabled=False,
                decoder_token_dropout_prob=0.0,
                log_every=2,
                eval_every=6,
                save_every=save_every,
                seed=42,
                out_dir=str(out_dir),
            ),
        )

    # 1. Uninterrupted 6-step reference run (saves steps 2, 4, 6)
    dir_full = tmp_path / "run_full"
    run_lora_training(
        _make_cfg(dir_full, max_steps=6, save_every=2),
        shard_inputs=[shards_dir],
        out_dir=dir_full,
        micro=True,
        preloaded_base_params=base_params,
    )
    step2_ckpt = dir_full / "checkpoints" / "lora_step_000002.safetensors"
    step6_ckpt = dir_full / "checkpoints" / "lora_step_000006.safetensors"
    assert step2_ckpt.is_file() and step6_ckpt.is_file()

    # 2. Attempting --resume-from on step-2 file when train_state.json is at step 6 MUST fail
    with pytest.raises(ValueError, match="--init-from-lora"):
        run_lora_training(
            _make_cfg(tmp_path / "bad_resume", max_steps=10),
            shard_inputs=[shards_dir],
            micro=True,
            resume_from=step2_ckpt,
            preloaded_base_params=base_params,
        )

    # 3. Warm-starting with init_from_lora starts cleanly at step 0 with fresh AdamW
    dir_warm = tmp_path / "run_warm"
    res_warm = run_lora_training(
        _make_cfg(dir_warm, max_steps=2, save_every=2),
        shard_inputs=[shards_dir],
        out_dir=dir_warm,
        micro=True,
        init_from_lora=step2_ckpt,
        preloaded_base_params=base_params,
    )
    assert res_warm.start_step == 0 and res_warm.final_step == 2

    # 4. Exact crash-recovery resume (steps 1..3 -> save -> resume 3..6 with constant LR)
    #    must match the uninterrupted 1..6 run bit-for-bit (sampler RNG + AdamW).
    const_opt = TrainOptimConfig(learning_rate=2e-3, min_learning_rate=2e-3, warmup_steps=0)
    dir_c_full = tmp_path / "const_full"
    cfg_c6 = _make_cfg(dir_c_full, max_steps=6, save_every=3)
    cfg_c6 = TrainConfig(
        shards_dir=cfg_c6.shards_dir,
        lora=cfg_c6.lora,
        data=cfg_c6.data,
        optim=const_opt,
        loop=cfg_c6.loop,
    )
    run_lora_training(
        cfg_c6,
        shard_inputs=[shards_dir],
        out_dir=dir_c_full,
        micro=True,
        preloaded_base_params=base_params,
    )

    dir_c_res = tmp_path / "const_res"
    cfg_c3 = _make_cfg(dir_c_res, max_steps=3, save_every=3)
    cfg_c3 = TrainConfig(
        shards_dir=cfg_c3.shards_dir,
        lora=cfg_c3.lora,
        data=cfg_c3.data,
        optim=const_opt,
        loop=cfg_c3.loop,
    )
    run_lora_training(
        cfg_c3,
        shard_inputs=[shards_dir],
        out_dir=dir_c_res,
        micro=True,
        preloaded_base_params=base_params,
    )
    cfg_c3_to_6 = _make_cfg(dir_c_res, max_steps=6, save_every=3)
    cfg_c3_to_6 = TrainConfig(
        shards_dir=cfg_c3_to_6.shards_dir,
        lora=cfg_c3_to_6.lora,
        data=cfg_c3_to_6.data,
        optim=const_opt,
        loop=cfg_c3_to_6.loop,
    )
    res_split = run_lora_training(
        cfg_c3_to_6,
        shard_inputs=[shards_dir],
        out_dir=dir_c_res,
        micro=True,
        resume_from=dir_c_res,
        preloaded_base_params=base_params,
    )
    assert res_split.start_step == 3 and res_split.final_step == 6

    lp_full, _ = load_lora_safetensors(dir_c_full / "checkpoints" / "lora_step_000006.safetensors")
    lp_res, _ = load_lora_safetensors(dir_c_res / "checkpoints" / "lora_step_000006.safetensors")
    for k in lp_full:
        np.testing.assert_allclose(
            np.asarray(lp_full[k]["A"]), np.asarray(lp_res[k]["A"]), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(lp_full[k]["B"]), np.asarray(lp_res[k]["B"]), atol=1e-6
        )


def test_timing_metrics_reject_phantom_reactions_and_report_track_stats() -> None:
    """Astra §1 Probe 3 & §2 Statistics: reject constant-B 0.0s switch & shared-swell 1.0s t80."""
    sr = TARGET_SAMPLE_RATE
    dur_sec = 20.0
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr

    def _stereo_tone(freq_hz: float, amp: np.ndarray | float = 0.25) -> np.ndarray:
        sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
        return np.stack([sig, sig], axis=1)

    guitar_a = _stereo_tone(220.0)  # A3
    guitar_b = _stereo_tone(277.18)  # C#4 (distinct pitch class)

    # 1a. Constant B output before and after 10.0s cue -> switch_gain ~ 0, reaction_ctrl_sec is None
    const_b_accomp = _stereo_tone(277.18)
    sw_phantom = score_switch_response(
        "const_b", guitar_a, guitar_b, const_b_accomp, switch_sec=10.0
    )
    assert abs(sw_phantom.switch_gain) < 0.02
    assert sw_phantom.reaction_ctrl_sec is None

    # 1b. Genuine A -> B accompaniment switch at 10.4s -> finite reaction_ctrl_sec
    sw_idx = int(10.4 * sr)
    true_sw_accomp = np.concatenate([guitar_a[:sw_idx], guitar_b[sw_idx:]], axis=0)
    sw_real = score_switch_response(
        "real_ab",
        guitar_a,
        guitar_b,
        true_sw_accomp,
        switch_sec=10.0,
        accomp_unspliced_a_48k=guitar_a,
    )
    assert sw_real.switch_gain > 0.5
    assert sw_real.reaction_ctrl_sec is not None and 0.3 <= sw_real.reaction_ctrl_sec <= 2.5

    # 2a. Prompt t80 counterexample: switched == stay-at-A control, both sharing a natural swell
    env_swell = np.where(t < 12.5, 0.08, 0.24)
    stay_a = _stereo_tone(220.0, amp=env_swell)
    switched_same = stay_a.copy()
    steady_target = _stereo_tone(220.0, amp=env_swell * (10.0 ** (4.0 / 20.0)))

    res_no_change = compute_switch_t80_sec(
        switched_same, stay_a, steady_target, switch_sec=10.0
    )
    assert res_no_change["indeterminate"] is False
    assert res_no_change["t80_ctrl_onset_sec"] is None

    # 2b. Genuine instantaneous +4 dB step at 10.0s -> t80_ctrl_onset_sec == 0.0s
    sw_s = int(10.0 * sr)
    switched_step = np.concatenate([stay_a[:sw_s], steady_target[sw_s:]], axis=0)
    res_step = compute_switch_t80_sec(
        switched_step, stay_a, steady_target, switch_sec=10.0
    )
    assert res_step["t80_ctrl_onset_sec"] == 0.0

    # 2c. Indeterminate when steady_target ~= steady_start
    res_indet = compute_switch_t80_sec(stay_a, stay_a, stay_a, switch_sec=10.0)
    assert res_indet["indeterminate"] is True
    assert res_indet["t80_ctrl_onset_sec"] is None

    # 3. Track-level stats & exact 5-track sign-flip minimum p-value = 2/32 = 0.0625
    arm_a = {f"t{k}__s{s}": 0.20 + 0.01 * k for k in range(5) for s in (1, 2)}
    arm_b = {f"t{k}__s{s}": 0.10 + 0.01 * k for k in range(5) for s in (1, 2)}
    c2t = {f"t{k}__s{s}": f"t{k}" for k in range(5) for s in (1, 2)}
    stats = paired_track_bootstrap(arm_a, arm_b, c2t)
    assert stats.num_clips == 10 and stats.num_tracks == 5
    assert stats.exact_sign_flip_p == pytest.approx(2.0 / 32.0, abs=1e-5)
    assert stats.per_track_diffs is not None and len(stats.per_track_diffs) == 5
    assert stats.leave_one_track_out_min == pytest.approx(0.10, abs=1e-5)


def test_render_cache_and_shard_verifier_reject_mismatched_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra §1 Probe 4: cache & shard verifier reject mismatched model, length, or alignment."""
    # 1. Shard verifier rejects lookahead=0 or style_hop=250 when 8 and 125 are expected
    bad_shard = tmp_path / "bad_shard.npz"
    _write_synthetic_shard(
        bad_shard,
        slice_id="bad__s001",
        track_id="bad",
        num_frames=80,
        lookahead_frames=0,
        style_hop_frames=250,
    )
    ok_la, reason_la, _ = verify_existing_shard(
        bad_shard,
        expected_roles=ROLE_NAMES,
        expected_frames=80,
        expected_lookahead_frames=8,
        expected_style_hop_frames=125,
    )
    assert not ok_la and "lookahead_frames=0" in reason_la

    # 2. Render cache invalidates stale/unmanifested 1-frame file or model/knob/temp change
    # Use NumPy arrays + stub mx.eval / seed_initial_state so unit tests never require a Metal GPU.
    import mlx.core as mx

    import mrt3_goose.export.mlx_bench_core as bench_mod

    monkeypatch.setattr(mx, "eval", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        bench_mod,
        "seed_initial_state",
        lambda st, seed, batch_size=1: (list(st), 0),
    )

    class _FakeMrt:
        _output_tokens = True
        _num_extra_outputs = 2
        metadata = {"signature_cond_size": "21"}

        def __init__(self, tag_val: int) -> None:
            self.tag_val = tag_val
            self._initial_state = [np.zeros((1, 2), dtype=np.uint32)]
            self.calls: list[tuple[dict[str, Any], dict[str, float], float, int]] = []

        def _style_tokens(self, style: Any, k: int) -> list[int]:
            return [1] * k + [-1] * (12 - k)

        def _build_mlxfn_args(
            self,
            cond: dict[str, Any],
            cfg: dict[str, float],
            temp: float,
            top_k: int,
        ) -> list[Any]:
            self.calls.append((dict(cond), dict(cfg), temp, top_k))
            return []

        def _fn(self, args_and_state: list[Any]) -> list[Any]:
            pcm = np.full((1, 2, FRAME_HOP_SAMPLES), self.tag_val * 100, dtype=np.int16)
            toks = np.array([[self.tag_val + i for i in range(12)]], dtype=np.int32)
            return [pcm, toks, *args_and_state]

    runner = FrontierMlxRunner(magenta_home=tmp_path)
    fake_a = _FakeMrt(tag_val=3)
    fake_b = _FakeMrt(tag_val=9)
    monkeypatch.setattr(
        runner,
        "get_system",
        lambda name, alpha: fake_a if name == "mrt3_model_a" else fake_b,
    )

    out_wav = tmp_path / "cache" / "clip.wav"
    out_q0 = tmp_path / "cache" / "clip.npy"
    out_all = tmp_path / "cache" / "clip_all12.npy"

    # Plant an unmanifested 1-frame file (Astra's synthetic 1-frame stale cache probe)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    write_pcm_48k(out_wav, np.zeros((FRAME_HOP_SAMPLES, TARGET_CHANNELS), dtype=np.float32))
    np.save(out_q0, np.array([99], dtype=np.int32))

    gtoks = np.zeros((4, 8), dtype=np.int32)
    cfg = {"musiccoca": 1.4, "audio": 1.2, "role": 3.6}

    # Missing .meta.json -> must NOT return stale 1-frame file; must render 4 frames!
    wav1, q0_1, cached1, _ = runner.render_batch1(
        mlxfn_name="mrt3_model_a",
        dad_alpha=1.0,
        guitar_tokens=gtoks,
        cfg_scales=cfg,
        temperature=0.8,
        top_k=16,
        role_per_frame=["auto", "bass+drums+other", "auto", "drums"],
        seed=42,
        out_wav_path=out_wav,
        out_q0_path=out_q0,
        out_all_tokens_path=out_all,
    )
    assert cached1 is False
    assert q0_1.shape == (4,) and int(q0_1[0]) == 3
    assert wav1.shape == (4 * FRAME_HOP_SAMPLES, 2)
    assert np.load(out_all).shape == (4, 12)
    # Verify Auto omitted ROLE key on frame 0 while frame 1 included ROLE
    from magenta_rt.config import ROLE

    assert ROLE.key not in fake_a.calls[0][0]
    assert ROLE.key in fake_a.calls[1][0]
    assert fake_a.calls[0][2] == pytest.approx(0.8) and fake_a.calls[0][3] == 16

    # Exact repeat -> cache hit!
    _, q0_hit, cached_hit, _ = runner.render_batch1(
        mlxfn_name="mrt3_model_a",
        dad_alpha=1.0,
        guitar_tokens=gtoks,
        cfg_scales=cfg,
        temperature=0.8,
        top_k=16,
        role_per_frame=["auto", "bass+drums+other", "auto", "drums"],
        seed=42,
        out_wav_path=out_wav,
        out_q0_path=out_q0,
        out_all_tokens_path=out_all,
    )
    assert cached_hit is True
    np.testing.assert_array_equal(q0_hit, q0_1)

    # Different model name with SAME output paths -> must invalidate cache and render model B!
    _, q0_b, cached_b, _ = runner.render_batch1(
        mlxfn_name="mrt3_model_b",
        dad_alpha=1.0,
        guitar_tokens=gtoks,
        cfg_scales=cfg,
        temperature=0.8,
        top_k=16,
        role_per_frame=["auto", "bass+drums+other", "auto", "drums"],
        seed=42,
        out_wav_path=out_wav,
        out_q0_path=out_q0,
        out_all_tokens_path=out_all,
    )
    assert cached_b is False and int(q0_b[0]) == 9


def test_hybrid_lora_fp32_endpoints_submodule_split_and_no_cross_terms(tmp_path: Path) -> None:
    """Astra §4A: fp32 D_400 + lambda*(D_2400 - D_400) endpoints, Attn/FFN split, no cross-terms."""
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    base_params = init_a2a_params(model, jax.random.PRNGKey(111))
    flat_base = {
        "params/depthformer/" + "/".join(k[1:]): v
        for k, v in flaxtu.flatten_dict(base_params).items()
    }
    base_ckpt = tmp_path / "base.safetensors"
    safetensors_flax.save_file(flat_base, str(base_ckpt))

    cfg = LoRAConfig(rank=4, alpha=8.0, target_scope="depth_decoder", dtype="float32")
    early = init_lora_params(base_params, cfg, jax.random.PRNGKey(222))
    late = init_lora_params(base_params, cfg, jax.random.PRNGKey(333))
    # Populate non-zero B matrices with distinct values so D_early != D_late and cross-terms exist
    rng = np.random.default_rng(444)
    early = {
        k: {
            "A": jnp.asarray(rng.standard_normal(v["A"].shape), dtype=jnp.float32),
            "B": jnp.asarray(rng.standard_normal(v["B"].shape), dtype=jnp.float32),
        }
        for k, v in early.items()
    }
    late = {
        k: {
            "A": jnp.asarray(rng.standard_normal(v["A"].shape), dtype=jnp.float32),
            "B": jnp.asarray(rng.standard_normal(v["B"].shape), dtype=jnp.float32),
        }
        for k, v in late.items()
    }

    ref_early = tmp_path / "ref_early.safetensors"
    ref_late = tmp_path / "ref_late.safetensors"
    merge_lora_to_safetensors(base_ckpt, early, cfg, ref_early)
    merge_lora_to_safetensors(base_ckpt, late, cfg, ref_late)
    fe = safetensors_flax.load_file(str(ref_early))
    fl = safetensors_flax.load_file(str(ref_late))

    # 1. Exact endpoint parity at (0, 0) and (1, 1)
    hyb_00 = tmp_path / "hyb_00.safetensors"
    hyb_11 = tmp_path / "hyb_11.safetensors"
    s00 = merge_hybrid_lora_to_safetensors(
        base_ckpt, early, cfg, late, cfg, hyb_00, lambda_attn=0.0, lambda_ffn=0.0
    )
    merge_hybrid_lora_to_safetensors(
        base_ckpt, early, cfg, late, cfg, hyb_11, lambda_attn=1.0, lambda_ffn=1.0
    )
    assert s00["attention_tensors"] > 0 and s00["ffn_tensors"] > 0
    f00 = safetensors_flax.load_file(str(hyb_00))
    f11 = safetensors_flax.load_file(str(hyb_11))
    for k in fe:
        np.testing.assert_array_equal(np.asarray(f00[k]), np.asarray(fe[k]))
        np.testing.assert_array_equal(np.asarray(f11[k]), np.asarray(fl[k]))

    # 2. Submodule surgery: Attn @ early (0.0) + FFN @ late (1.0)
    hyb_af = tmp_path / "hyb_attn0_ffn1.safetensors"
    merge_hybrid_lora_to_safetensors(
        base_ckpt, early, cfg, late, cfg, hyb_af, lambda_attn=0.0, lambda_ffn=1.0
    )
    faf = safetensors_flax.load_file(str(hyb_af))
    for k in early:
        target_k = k if k in faf else f"params/depthformer/{k.removeprefix('params/')}"
        grp = classify_lora_kernel_group(target_k)
        if grp == "attention":
            np.testing.assert_array_equal(np.asarray(faf[target_k]), np.asarray(fe[target_k]))
        else:
            np.testing.assert_array_equal(np.asarray(faf[target_k]), np.asarray(fl[target_k]))

    # 3. Midpoint (0.5, 0.5) equals exact 0.5*(fe + fl) and avoids naive factor-average cross-terms
    hyb_mid = tmp_path / "hyb_mid.safetensors"
    merge_hybrid_lora_to_safetensors(
        base_ckpt, early, cfg, late, cfg, hyb_mid, lambda_attn=0.5, lambda_ffn=0.5
    )
    fmid = safetensors_flax.load_file(str(hyb_mid))
    naive = {
        k: {
            "A": 0.5 * (early[k]["A"] + late[k]["A"]),
            "B": 0.5 * (early[k]["B"] + late[k]["B"]),
        }
        for k in early
    }
    naive_ckpt = tmp_path / "naive_mid.safetensors"
    merge_lora_to_safetensors(base_ckpt, naive, cfg, naive_ckpt)
    fnaive = safetensors_flax.load_file(str(naive_ckpt))

    saw_cross_term_diff = False
    for k in early:
        target_k = k if k in fmid else f"params/depthformer/{k.removeprefix('params/')}"
        expected_mid = 0.5 * (np.asarray(fe[target_k]) + np.asarray(fl[target_k]))
        np.testing.assert_allclose(np.asarray(fmid[target_k]), expected_mid, atol=1e-6)
        if not np.allclose(np.asarray(fmid[target_k]), np.asarray(fnaive[target_k]), atol=1e-3):
            saw_cross_term_diff = True
    assert saw_cross_term_diff
