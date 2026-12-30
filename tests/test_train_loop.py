"""Milestone 3 unit tests for dataset sampling, remat parity, and micro Gate 3 LoRA training."""

from __future__ import annotations

import json
from pathlib import Path

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.flax as safetensors_flax

from mrt3_goose.config import (
    DEFAULT_GATE3_CONFIG_PATH,
    DEFAULT_TRAIN_CONFIG_PATH,
    TrainConfig,
    TrainDataConfig,
    TrainLoopConfig,
    TrainLoRASpec,
    TrainOptimConfig,
    load_train_config,
)
from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    DROPOUT_TOKEN_ID,
    INPUT_RVQ_LEVELS,
    LOOKAHEAD_FRAMES,
    ROLE_NAMES,
    ROLE_SHARD_KEYS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    decode_target_unique_tokens,
    encode_target_unique_tokens,
    pack_encoder_inputs,
)
from mrt3_goose.train.dataset import (
    ShardBatchSampler,
    apply_style_suffix_mask,
    build_deterministic_eval_batches,
    canonical_track_id,
    compute_energy_sampling_weights,
    load_shards,
    split_shards_by_track,
)
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    init_a2a_params,
    load_depthformer_params_from_checkpoint,
    teacher_forced_forward,
)
from mrt3_goose.train.loop import run_lora_training
from mrt3_goose.train.lora import (
    LoRAConfig,
    init_lora_params,
    load_lora_safetensors,
    merge_lora_to_safetensors,
)


def _write_synthetic_shard(
    out_path: Path,
    *,
    slice_id: str,
    track_id: str | None,
    energy_state: str,
    num_frames: int,
    seed: int,
    style_hop_frames: int = 25,
) -> Path:
    rng = np.random.default_rng(seed)
    guitar = rng.integers(0, CODEBOOK_SIZE, size=(num_frames, INPUT_RVQ_LEVELS), dtype=np.uint16)
    arrays: dict[str, object] = {
        "guitar_tokens": guitar,
        "style_tokens": rng.integers(
            0, CODEBOOK_SIZE, size=(max(1, num_frames // style_hop_frames + 1), STYLE_RVQ_LEVELS),
            dtype=np.uint16,
        ),
        "style_hop_frames": np.asarray(style_hop_frames, dtype=np.int32),
        "lookahead_frames": np.asarray(LOOKAHEAD_FRAMES, dtype=np.int32),
    }
    for r_idx, role_name in enumerate(ROLE_NAMES):
        # Deterministic learnable pattern: role target correlates cleanly with guitar + role offset
        base_code = (guitar[:, :1].astype(np.int32) + r_idx * 37) % CODEBOOK_SIZE
        q_off = (np.arange(TARGET_RVQ_LEVELS, dtype=np.int32) * 19)[None, :]
        role_codes = ((base_code + q_off) % CODEBOOK_SIZE).astype(np.uint16)
        arrays[ROLE_SHARD_KEYS[role_name]] = role_codes

    meta = {
        "slice_id": slice_id,
        "energy_state": energy_state,
        "num_frames": num_frames,
        "aligned_frames": num_frames - LOOKAHEAD_FRAMES,
        "lookahead_frames": LOOKAHEAD_FRAMES,
        "roles": list(ROLE_NAMES),
    }
    if track_id is not None:
        meta["track_id"] = track_id
    arrays["metadata_json"] = np.asarray(json.dumps(meta))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return out_path


def test_load_train_configs_default_and_gate3_yamls() -> None:
    default_cfg = load_train_config(DEFAULT_TRAIN_CONFIG_PATH)
    assert default_cfg.lora.rank == 32
    assert default_cfg.lora.target_scope == "depth_decoder"
    assert default_cfg.data.window_frames == 1000
    assert default_cfg.data.energy_weights == {
        "groove": 0.40,
        "build": 0.30,
        "quiet": 0.15,
        "peak": 0.15,
    }
    assert default_cfg.data.style_range == (0.0, 0.0)
    assert default_cfg.data.audio_range == (0.0, 0.0)
    assert default_cfg.data.role_range == (0.0, 0.0)
    assert default_cfg.data.style_mask_prob == pytest.approx(0.10)
    assert default_cfg.data.guitar_mask_prob == pytest.approx(0.10)
    assert default_cfg.data.role_mask_prob == pytest.approx(0.10)
    assert default_cfg.data.style_suffix_prob_k4 == pytest.approx(0.50)
    assert default_cfg.data.style_suffix_prob_k6 == pytest.approx(0.15)
    assert default_cfg.data.max_shifted_prob == pytest.approx(0.0)
    assert default_cfg.loop.remat is True
    assert default_cfg.loop.dad_alpha == pytest.approx(1.0)
    assert default_cfg.loop.eval_dad_alpha == pytest.approx(1.0)
    assert default_cfg.loop.dropout_enabled is False
    assert default_cfg.loop.decoder_token_dropout_prob == 0.0

    gate3_cfg = load_train_config(DEFAULT_GATE3_CONFIG_PATH)
    assert gate3_cfg.data.val_fraction == 0.0
    assert gate3_cfg.loop.max_steps == 400
    assert gate3_cfg.loop.decoder_token_dropout_prob == 0.0
    assert gate3_cfg.loop.remat is True


def test_dataset_track_level_split_prevents_slice_and_pitch_leakage(tmp_path: Path) -> None:
    assert canonical_track_id("show1_so_ready__s001__p+2") == "show1_so_ready"
    assert canonical_track_id("show1_so_ready__s002__p-1") == "show1_so_ready"

    shards_dir = tmp_path / "shards"
    specs = [
        ("trackA__s001", "trackA", "groove"),
        ("trackA__s001__p+1", None, "groove"),  # Fallback canonical_track_id -> trackA
        ("trackA__s002__p-2", "trackA", "peak"),
        ("trackB__s001", "trackB", "build"),
        ("trackB__s001__p+2", "trackB", "build"),
        ("trackC__s001", "trackC", "quiet"),
        ("trackD__s001", "trackD", "groove"),
    ]
    for i, (sid, tid, st) in enumerate(specs):
        _write_synthetic_shard(
            shards_dir / f"{sid}.npz",
            slice_id=sid,
            track_id=tid,
            energy_state=st,
            num_frames=80,
            seed=100 + i,
        )

    loaded = load_shards([shards_dir])
    train_s, val_s = split_shards_by_track(loaded, val_fraction=0.25, seed=42)
    assert len(train_s) > 0 and len(val_s) > 0
    train_tracks = {s.track_id for s in train_s}
    val_tracks = {s.track_id for s in val_s}
    assert train_tracks.isdisjoint(val_tracks)
    assert len(train_s) + len(val_s) == len(loaded)

    # Single-track dataset gracefully returns empty val split (Gate 3)
    only_a = [s for s in loaded if s.track_id == "trackA"]
    tr1, va1 = split_shards_by_track(only_a, val_fraction=0.2, seed=42)
    assert len(tr1) == len(only_a) and va1 == []


def test_dataset_energy_balance_all_7_roles_8frame_alignment_and_style_masking(
    tmp_path: Path,
) -> None:
    shards_dir = tmp_path / "shards"
    # Unbalanced counts/lengths across all 4 states
    shard_specs = [
        ("t1__s001", "t1", "groove", 120, 1),
        ("t1__s002", "t1", "groove", 240, 2),
        ("t2__s001", "t2", "build", 90, 3),
        ("t3__s001", "t3", "quiet", 90, 4),
        ("t4__s001", "t4", "peak", 90, 5),
    ]
    for sid, tid, st, n_frames, seed in shard_specs:
        _write_synthetic_shard(
            shards_dir / f"{sid}.npz",
            slice_id=sid,
            track_id=tid,
            energy_state=st,
            num_frames=n_frames,
            seed=seed,
        )

    loaded = load_shards([shards_dir])
    cfg = TrainDataConfig(
        window_frames=64,
        style_range=(-1.0, 4.0),
        audio_range=(0.0, 2.0),
        role_range=(-1.0, 4.0),
    )
    probs = compute_energy_sampling_weights(loaded, cfg.energy_weights)
    by_state: dict[str, float] = {}
    for s, p in zip(loaded, probs, strict=True):
        by_state[s.energy_state] = by_state.get(s.energy_state, 0.0) + float(p)
    assert by_state["groove"] == pytest.approx(0.40, abs=1e-6)
    assert by_state["build"] == pytest.approx(0.30, abs=1e-6)
    assert by_state["quiet"] == pytest.approx(0.15, abs=1e-6)
    assert by_state["peak"] == pytest.approx(0.15, abs=1e-6)

    # Subset re-normalization (e.g. only groove + peak present)
    subset = [s for s in loaded if s.energy_state in ("groove", "peak")]
    sub_probs = compute_energy_sampling_weights(subset, cfg.energy_weights)
    sub_by_state: dict[str, float] = {}
    for s, p in zip(subset, sub_probs, strict=True):
        sub_by_state[s.energy_state] = sub_by_state.get(s.energy_state, 0.0) + float(p)
    assert sub_by_state["groove"] == pytest.approx(0.40 / 0.55, abs=1e-6)
    assert sub_by_state["peak"] == pytest.approx(0.15 / 0.55, abs=1e-6)

    # Verify MusicCoCa suffix masking hits k=6, k=12, and random k
    rng_mask = np.random.default_rng(7)
    dummy_style = np.full((16, STYLE_RVQ_LEVELS), 100, dtype=np.int32)
    ks = [
        apply_style_suffix_mask(dummy_style, rng_mask, prob_k6=0.50, prob_k12=0.35)[1]
        for _ in range(300)
    ]
    assert ks.count(6) > 100
    assert ks.count(12) > 70
    assert any(1 <= k < 12 and k != 6 for k in ks)

    # Sample batches and verify all 7 roles, CFG diversity, and exact 8-frame lookahead alignment
    sampler = ShardBatchSampler(loaded, cfg)
    rng = np.random.default_rng(123)
    seen_roles: set[str] = set()
    seen_k6 = False
    seen_k12 = False
    seen_style_drop = False
    cfg_mc_tokens: set[int] = set()

    for _ in range(40):
        batch = sampler.sample_batch(rng, batch_size=4)
        assert batch.source_tokens.shape == (4, 64, 24)
        assert batch.target_unique_tokens.shape == (4, 64, 12)
        assert batch.valid_mask.shape == (4, 64)
        assert bool(np.all(batch.valid_mask))
        seen_roles.update(batch.roles)
        for b in range(4):
            st_enc = batch.source_tokens[b, :, 0:12]
            if np.all(st_enc == DROPOUT_TOKEN_ID):
                seen_style_drop = True
            elif (
                np.all(st_enc[:, :6] > DROPOUT_TOKEN_ID)
                and np.all(st_enc[:, 6:] == DROPOUT_TOKEN_ID)
            ):
                seen_k6 = True
            elif np.all(st_enc > DROPOUT_TOKEN_ID):
                seen_k12 = True
            cfg_mc_tokens.add(int(batch.source_tokens[b, 0, 21]))

    assert seen_roles == set(ROLE_NAMES)
    assert seen_k6 and seen_k12 and seen_style_drop
    assert len(cfg_mc_tokens) >= 10

    # Deterministic eval batches verify exact 8-frame lookahead against shard raw arrays
    single_shard_cfg = TrainDataConfig(window_frames=32, roles=("bass+drums+other",))
    eval_batches = build_deterministic_eval_batches(
        [loaded[0]], single_shard_cfg, batch_size=1, num_batches=1, style_rvq_levels=6
    )
    eb = eval_batches[0]
    # Unshift guitar (+7) and decode target unique tokens
    g_raw = eb.source_tokens[0, :, 12:20] - 7
    t_raw = decode_target_unique_tokens(eb.target_unique_tokens[0])
    # Style levels 6..11 must be masked to row 6 (Hello A2A default)
    assert np.all(eb.source_tokens[0, :, 6:12] == DROPOUT_TOKEN_ID)
    # Find start offset matching g_raw inside shard.guitar_tokens and confirm target == +8
    full_g = loaded[0].shard.guitar_tokens
    full_t = loaded[0].shard.role_tokens["bass+drums+other"]
    matched_starts = [
        s for s in range(loaded[0].aligned_frames - 32 + 1)
        if np.array_equal(full_g[s : s + 32], g_raw)
    ]
    assert len(matched_starts) == 1
    s0 = matched_starts[0]
    np.testing.assert_array_equal(t_raw, full_t[s0 + LOOKAHEAD_FRAMES : s0 + LOOKAHEAD_FRAMES + 32])

    # Short shard (< window_frames) pads cleanly with valid_mask
    short_cfg = TrainDataConfig(window_frames=200)
    short_sampler = ShardBatchSampler([loaded[2]], short_cfg)  # 90 raw -> 82 aligned < 200
    short_batch = short_sampler.sample_batch(np.random.default_rng(9), batch_size=2)
    assert int(np.sum(short_batch.valid_mask[0])) == 82
    assert bool(np.all(short_batch.valid_mask[0, :82]))
    assert bool(np.all(~short_batch.valid_mask[0, 82:]))


def test_remat_matches_non_remat_logits_and_lora_gradients() -> None:
    """Verify per-transformer-block `remat=True` matches `remat=False` logits and grads."""
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    params = init_a2a_params(model, jax.random.PRNGKey(300))
    lora_cfg = LoRAConfig(rank=4, alpha=8.0, target_scope="all_transformers", dtype="float32")
    lora_params = init_lora_params(params, lora_cfg, jax.random.PRNGKey(301))

    rng = np.random.default_rng(302)
    src = jnp.asarray(
        pack_encoder_inputs(
            style_tokens=rng.integers(
                0, CODEBOOK_SIZE, size=(20, STYLE_RVQ_LEVELS), dtype=np.int32
            ),
            guitar_tokens=rng.integers(
                0, CODEBOOK_SIZE, size=(20, INPUT_RVQ_LEVELS), dtype=np.int32
            ),
            role_id="bass+drums+other",
        )[None, :, :]
    )
    tgt = jnp.asarray(
        encode_target_unique_tokens(
            rng.integers(0, CODEBOOK_SIZE, size=(20, TARGET_RVQ_LEVELS), dtype=np.int32)
        )[None, :, :]
    )

    for training in (False, True):
        rngs = (
            {"dropout": jax.random.PRNGKey(400), "corrupt": jax.random.PRNGKey(401)}
            if training
            else None
        )

        def _loss(lp, use_remat, _tr=training, _rngs=rngs):
            out = teacher_forced_forward(
                model,
                params,
                src,
                tgt,
                training=_tr,
                rngs=_rngs,
                lora_params=lp,
                lora_cfg=lora_cfg,
                decoder_token_dropout_prob=0.15 if _tr else 0.0,
                remat=use_remat,
            )
            return out.loss, out.depth_logits

        (l0, logits0), g0 = jax.value_and_grad(_loss, has_aux=True)(lora_params, False)
        (l1, logits1), g1 = jax.value_and_grad(_loss, has_aux=True)(lora_params, True)

        assert abs(float(l0 - l1)) < 1e-6
        assert float(jnp.max(jnp.abs(logits0 - logits1))) < 1e-5
        max_grad_diff = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(jax.tree.leaves(g0), jax.tree.leaves(g1), strict=True)
        )
        assert max_grad_diff < 1e-5, f"remat grad mismatch (training={training}): {max_grad_diff}"


def test_micro_gate3_overfit_resume_and_merged_safetensors_parity(tmp_path: Path) -> None:
    """Fast CPU Gate 3: overfit a repeating 64-frame motif on Micro, resume, and verify merge."""
    shards_dir = tmp_path / "shards"
    # Repeating 4-frame rhythmic motif so even a random-init 32d depth head can overfit cleanly
    motif_len = 4
    num_frames = 72  # 64 aligned frames after 8-frame lookahead
    rng_motif = np.random.default_rng(77)
    g_motif = rng_motif.integers(
        0, CODEBOOK_SIZE, size=(motif_len, INPUT_RVQ_LEVELS), dtype=np.uint16
    )
    guitar_rep = np.tile(g_motif, (num_frames // motif_len, 1))
    t_motif = rng_motif.integers(
        0, CODEBOOK_SIZE, size=(motif_len, TARGET_RVQ_LEVELS), dtype=np.uint16
    )
    target_rep = np.tile(t_motif, (num_frames // motif_len, 1))
    arrays: dict[str, object] = {
        "guitar_tokens": guitar_rep,
        "style_tokens": np.tile(
            rng_motif.integers(0, CODEBOOK_SIZE, size=(1, STYLE_RVQ_LEVELS), dtype=np.uint16),
            (3, 1),
        ),
        "style_hop_frames": np.asarray(25, dtype=np.int32),
        "lookahead_frames": np.asarray(LOOKAHEAD_FRAMES, dtype=np.int32),
        "metadata_json": np.asarray(
            json.dumps(
                {
                    "slice_id": "so_ready__s001",
                    "track_id": "so_ready",
                    "energy_state": "groove",
                    "num_frames": num_frames,
                    "aligned_frames": num_frames - LOOKAHEAD_FRAMES,
                    "lookahead_frames": LOOKAHEAD_FRAMES,
                    "roles": list(ROLE_NAMES),
                }
            )
        ),
    }
    for role_name in ROLE_NAMES:
        arrays[ROLE_SHARD_KEYS[role_name]] = target_rep
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / "so_ready__s001.npz"
    np.savez_compressed(shard_path, **arrays)

    # Pre-init fixed micro base params and also write a micro mrt3_base.safetensors for merge check
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    base_params = init_a2a_params(model, jax.random.PRNGKey(800))
    flat_base = {
        "params/depthformer/" + "/".join(k[1:]): v
        for k, v in flaxtu.flatten_dict(base_params).items()
    }
    base_ckpt = tmp_path / "mrt3_base_micro.safetensors"
    safetensors_flax.save_file(flat_base, str(base_ckpt))

    out_dir = tmp_path / "gate3_run"
    data_cfg = TrainDataConfig(
        window_frames=24,
        val_fraction=0.0,
        roles=("bass+drums+other",),
        style_range=(1.4, 1.4),
        audio_range=(0.6, 0.6),
        role_range=(3.6, 3.6),
        style_mask_prob=0.0,
        guitar_mask_prob=0.0,
        role_mask_prob=0.0,
        style_suffix_prob_k4=0.0,
        style_suffix_prob_k6=1.0,
        style_suffix_prob_k12=0.0,
    )

    # 1. Dry-run works without running any step
    cfg_part1 = TrainConfig(
        shards_dir=str(shards_dir),
        lora=TrainLoRASpec(rank=8, alpha=32.0, target_scope="temporal_decoder", dtype="float32"),
        data=data_cfg,
        optim=TrainOptimConfig(learning_rate=1e-2, min_learning_rate=1e-3, warmup_steps=3),
        loop=TrainLoopConfig(
            max_steps=12,
            micro_batch_size=2,
            grad_accum_steps=2,
            compute_dtype="float32",
            base_param_dtype="float32",
            remat=True,
            dropout_enabled=False,
            decoder_token_dropout_prob=0.0,
            mask_invalid_codebook_logits=True,
            log_every=4,
            eval_every=12,
            save_every=12,
            seed=42,
            out_dir=str(out_dir),
        ),
    )
    dry_res = run_lora_training(cfg_part1, shard_inputs=[shard_path], micro=True, dry_run=True)
    assert dry_res.dry_run is True
    assert dry_res.num_train_shards == 1 and dry_res.num_val_shards == 0

    # 2. Train steps 1..12
    res1 = run_lora_training(
        cfg_part1,
        shard_inputs=[shard_path],
        out_dir=out_dir,
        micro=True,
        preloaded_base_params=base_params,
    )
    assert res1.final_step == 12
    assert res1.initial_loss is not None and res1.final_loss is not None
    assert res1.final_loss < res1.initial_loss - 0.3
    assert res1.latest_adapter_path is not None and res1.latest_adapter_path.exists()
    assert (out_dir / "checkpoints" / "opt_state_latest.npz").exists()

    # 3. Resume steps 12..25
    cfg_part2 = TrainConfig(
        shards_dir=str(shards_dir),
        lora=cfg_part1.lora,
        data=data_cfg,
        optim=cfg_part1.optim,
        loop=TrainLoopConfig(
            max_steps=25,
            micro_batch_size=2,
            grad_accum_steps=2,
            compute_dtype="float32",
            base_param_dtype="float32",
            remat=True,
            dropout_enabled=False,
            decoder_token_dropout_prob=0.0,
            mask_invalid_codebook_logits=True,
            log_every=5,
            eval_every=25,
            save_every=25,
            seed=42,
            out_dir=str(out_dir),
        ),
    )
    res2 = run_lora_training(
        cfg_part2,
        shard_inputs=[shard_path],
        out_dir=out_dir,
        micro=True,
        resume_from=out_dir,
        preloaded_base_params=base_params,
    )
    assert res2.start_step == 12 and res2.final_step == 25
    assert res2.final_loss is not None and res2.final_loss < res1.final_loss
    assert res2.final_loss < res1.initial_loss - 0.6
    assert res2.metrics_path is not None and res2.metrics_path.exists()

    # 4. Merge final adapter into base_ckpt and verify identical eval loss to unmerged LoRA
    assert res2.latest_adapter_path is not None
    loaded_lora, loaded_lora_cfg = load_lora_safetensors(res2.latest_adapter_path)
    merged_ckpt = tmp_path / "mrt3_merged_micro.safetensors"
    merge_summary = merge_lora_to_safetensors(base_ckpt, loaded_lora, loaded_lora_cfg, merged_ckpt)
    assert merge_summary["merged_tensors"] == 20
    assert merge_summary["max_abs_delta"] > 1e-4

    merged_params = load_depthformer_params_from_checkpoint(merged_ckpt)
    eval_batch = build_deterministic_eval_batches(
        load_shards([shard_path]), data_cfg, batch_size=1, num_batches=1
    )[0]
    src_e = jnp.asarray(eval_batch.source_tokens, dtype=jnp.int32)
    tgt_e = jnp.asarray(eval_batch.target_unique_tokens, dtype=jnp.int32)

    out_unmerged = teacher_forced_forward(
        model, base_params, src_e, tgt_e, training=False,
        lora_params=loaded_lora, lora_cfg=loaded_lora_cfg,
        mask_invalid_codebook_logits=True,
    )
    out_merged = teacher_forced_forward(
        model, merged_params, src_e, tgt_e, training=False,
        mask_invalid_codebook_logits=True,
    )
    assert abs(float(out_unmerged.loss - out_merged.loss)) < 1e-5

    # 5. Quick bfloat16 base + fp32 LoRA smoke check (matches Vast.ai cloud precision recipe)
    cfg_bf16 = TrainConfig(
        shards_dir=str(shards_dir),
        lora=TrainLoRASpec(rank=4, alpha=8.0, target_scope="temporal_decoder", dtype="float32"),
        data=data_cfg,
        optim=TrainOptimConfig(learning_rate=1e-3, min_learning_rate=1e-4, warmup_steps=1),
        loop=TrainLoopConfig(
            max_steps=2,
            micro_batch_size=1,
            grad_accum_steps=1,
            compute_dtype="bfloat16",
            base_param_dtype="bfloat16",
            remat=True,
            dropout_enabled=True,
            decoder_token_dropout_prob=0.15,
            log_every=1,
            eval_every=2,
            save_every=2,
            seed=7,
            out_dir=str(tmp_path / "bf16_smoke"),
        ),
    )
    res_bf16 = run_lora_training(
        cfg_bf16,
        shard_inputs=[shard_path],
        out_dir=tmp_path / "bf16_smoke",
        micro=True,
    )
    assert res_bf16.final_step == 2
    assert res_bf16.final_loss is not None and np.isfinite(res_bf16.final_loss)


def test_sampler_avoids_silent_keys_roles_on_dual_guitar_shards(tmp_path: Path) -> None:
    """Keys-bearing roles remap to `bass+drums` when `role_other` is silent (Peter on guitar)."""
    shards_dir = tmp_path / "shards"
    p = _write_synthetic_shard(
        shards_dir / "t_sil__s001.npz",
        slice_id="t_sil__s001",
        track_id="t_sil",
        energy_state="groove",
        num_frames=80,
        seed=55,
    )
    # Overwrite role_other with 100% silence token (q0 == 681) simulating a dual-guitar jam
    with np.load(p, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    arrays["role_other"] = np.full_like(arrays["role_other"], 681)
    np.savez_compressed(p, **arrays)

    loaded = load_shards([shards_dir])
    cfg = TrainDataConfig(
        window_frames=32,
        roles=("other", "bass+other", "drums+other", "bass+drums+other", "bass+drums"),
        role_weights={
            "other": 0.25,
            "bass+other": 0.25,
            "drums+other": 0.25,
            "bass+drums+other": 0.24,
            "bass+drums": 0.01,
        },
    )
    sampler = ShardBatchSampler(loaded, cfg)
    batch = sampler.sample_batch(np.random.default_rng(1), batch_size=16)
    assert all(r == "bass+drums" for r in batch.roles)


def test_sampler_caps_pitch_shifted_shard_probability(tmp_path: Path) -> None:
    """Verify max_shifted_prob caps Rubber Band pitch-shifted shard mass cleanly."""
    shards_dir = tmp_path / "shards"
    names = ["t1__s001", "t1__s001__p+1", "t1__s001__p-1", "t1__s001__p+2", "t1__s001__p-2"]
    for i, sid in enumerate(names):
        _write_synthetic_shard(
            shards_dir / f"{sid}.npz",
            slice_id=sid,
            track_id="t1",
            energy_state="groove",
            num_frames=80,
            seed=90 + i,
        )
    loaded = load_shards([shards_dir])

    # Uncapped: 4/5 = 80% shifted
    s_uncapped = ShardBatchSampler(
        loaded, TrainDataConfig(window_frames=32, max_shifted_prob=None)
    )
    shifted_idx = [i for i, s in enumerate(loaded) if "__p" in s.slice_id]
    assert float(np.sum(s_uncapped.shard_probs[shifted_idx])) == pytest.approx(0.80, abs=1e-6)

    # Capped at 0.50: 50% originals, 50% shifted
    s_half = ShardBatchSampler(loaded, TrainDataConfig(window_frames=32, max_shifted_prob=0.50))
    assert float(np.sum(s_half.shard_probs[shifted_idx])) == pytest.approx(0.50, abs=1e-6)

    # Disabled (0.0 — also the default): 100% originals
    s_orig = ShardBatchSampler(loaded, TrainDataConfig(window_frames=32))
    assert float(np.sum(s_orig.shard_probs[shifted_idx])) == pytest.approx(0.0, abs=1e-9)

    # Validation batches must evaluate strictly on original (unshifted) slices when present
    # and default to plain conditional knobs (0.0, 0.0, 0.0) matching training distribution.
    eval_batches = build_deterministic_eval_batches(
        loaded, TrainDataConfig(window_frames=32), batch_size=2, num_batches=3
    )
    assert all("__p" not in sid for eb in eval_batches for sid in eb.slice_ids)
    from mrt3_goose.train.dataset import pack_encoder_inputs

    # Verify default eval knobs encode (0.0, 0.0, 0.0) CFG channels (channels 21..23)
    zero_packed = pack_encoder_inputs(
        style_tokens=np.zeros((32, 12), dtype=np.int32),
        guitar_tokens=np.zeros((32, 8), dtype=np.int32),
        role_id="bass+drums+other",
        cfg_musiccoca=0.0,
        cfg_audio=0.0,
        cfg_role=0.0,
    )
    for eb in eval_batches:
        assert np.all(eb.source_tokens[:, :, 21] == zero_packed[0, 21])
        assert np.all(eb.source_tokens[:, :, 22] == zero_packed[0, 22])
        assert np.all(eb.source_tokens[:, :, 23] == zero_packed[0, 23])


def test_training_logs_step0_base_val_and_per_rvq_losses(tmp_path: Path) -> None:
    """Step-0 validation anchor and 12-level per_rvq_loss are logged cleanly."""
    shards_dir = tmp_path / "shards"
    for i, tid in enumerate(("trA", "trB")):
        _write_synthetic_shard(
            shards_dir / f"{tid}__s001.npz",
            slice_id=f"{tid}__s001",
            track_id=tid,
            energy_state="groove",
            num_frames=64,
            seed=200 + i,
        )
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    base_params = init_a2a_params(model, jax.random.PRNGKey(210))
    out_dir = tmp_path / "run_step0"
    cfg = TrainConfig(
        shards_dir=str(shards_dir),
        lora=TrainLoRASpec(
            rank=4, alpha=8.0, target_scope="temporal_decoder_and_depth", dtype="float32"
        ),
        data=TrainDataConfig(window_frames=24, val_fraction=0.5, eval_num_batches=1),
        optim=TrainOptimConfig(learning_rate=1e-3, min_learning_rate=1e-4, warmup_steps=1),
        loop=TrainLoopConfig(
            max_steps=2,
            micro_batch_size=1,
            grad_accum_steps=1,
            compute_dtype="float32",
            base_param_dtype="float32",
            remat=True,
            dad_alpha=1.0,
            dropout_enabled=False,
            decoder_token_dropout_prob=0.10,
            log_every=1,
            eval_every=2,
            save_every=2,
            out_dir=str(out_dir),
        ),
    )
    res = run_lora_training(
        cfg,
        shard_inputs=[shards_dir],
        out_dir=out_dir,
        micro=True,
        preloaded_base_params=base_params,
    )
    assert res.metrics_path is not None
    rows = [json.loads(line) for line in res.metrics_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["step"] == 0
    assert "val_loss" in rows[0] and len(rows[0]["val_per_rvq_loss"]) == 12
    assert rows[0]["dad_alpha"] == 1.0
    assert rows[0]["eval_dad_alpha"] == 1.0
    assert len(rows[-1]["per_rvq_loss"]) == 12
    assert len(rows[-1]["val_per_rvq_loss"]) == 12


def test_eval_dad_alpha_decouples_validation_from_training_dad_alpha(tmp_path: Path) -> None:
    """Training at dad_alpha=0.9 with eval_dad_alpha=1.0 matches dad_alpha=1.0 at step 0."""
    shards_dir = tmp_path / "shards"
    for i, tid in enumerate(("trA", "trB")):
        _write_synthetic_shard(
            shards_dir / f"{tid}__s001.npz",
            slice_id=f"{tid}__s001",
            track_id=tid,
            energy_state="groove",
            num_frames=64,
            seed=250 + i,
        )
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    base_params = init_a2a_params(model, jax.random.PRNGKey(260))

    def _run(tag: str, *, dropout: bool, dad_alpha: float, eval_dad_alpha: float | None) -> dict:
        out_dir = tmp_path / tag
        cfg = TrainConfig(
            shards_dir=str(shards_dir),
            lora=TrainLoRASpec(rank=4, alpha=8.0, target_scope="temporal_decoder", dtype="float32"),
            data=TrainDataConfig(window_frames=24, val_fraction=0.5, eval_num_batches=1),
            optim=TrainOptimConfig(learning_rate=1e-3, min_learning_rate=1e-4, warmup_steps=1),
            loop=TrainLoopConfig(
                max_steps=1,
                micro_batch_size=1,
                grad_accum_steps=1,
                compute_dtype="float32",
                base_param_dtype="float32",
                remat=False,
                dad_alpha=dad_alpha,
                eval_dad_alpha=eval_dad_alpha,
                dropout_enabled=dropout,
                decoder_token_dropout_prob=0.0,
                log_every=1,
                eval_every=1,
                save_every=1,
                seed=42,
                out_dir=str(out_dir),
            ),
        )
        res = run_lora_training(
            cfg,
            shard_inputs=[shards_dir],
            out_dir=out_dir,
            micro=True,
            preloaded_base_params=base_params,
        )
        assert res.metrics_path is not None
        return json.loads(res.metrics_path.read_text(encoding="utf-8").splitlines()[0])

    row_a10 = _run("a10", dropout=False, dad_alpha=1.0, eval_dad_alpha=None)
    row_a09_eval10 = _run("a09_eval10", dropout=True, dad_alpha=0.9, eval_dad_alpha=1.0)
    assert row_a10["eval_dad_alpha"] == 1.0
    assert row_a09_eval10["dad_alpha"] == 0.9
    assert row_a09_eval10["eval_dad_alpha"] == 1.0
    assert row_a09_eval10["val_loss"] == pytest.approx(row_a10["val_loss"], abs=1e-6)


def test_apply_style_suffix_mask_supports_hello_a2a_k4() -> None:
    """prob_k4=1.0 deterministically masks RVQ levels 4..11 to match Hello A2A default k=4."""
    from mrt3_goose.tokenize.alignment import MASK_TOKEN_RAW
    from mrt3_goose.train.dataset import apply_style_suffix_mask

    style = np.arange(120, dtype=np.int32).reshape(10, 12)
    masked, k = apply_style_suffix_mask(
        style, np.random.default_rng(0), prob_k4=1.0, prob_k6=0.0, prob_k12=0.0
    )
    assert k == 4
    np.testing.assert_array_equal(masked[:, :4], style[:, :4])
    assert np.all(masked[:, 4:] == MASK_TOKEN_RAW)
