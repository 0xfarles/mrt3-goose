"""Milestone 2 unit tests for functional LoRA discovery, zero-init no-op, and safetensors merge."""

from __future__ import annotations

from pathlib import Path

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.flax as safetensors_flax

from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    INPUT_RVQ_LEVELS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    encode_target_unique_tokens,
    pack_encoder_inputs,
)
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    init_a2a_params,
    load_depthformer_params_from_checkpoint,
    teacher_forced_forward,
)
from mrt3_goose.train.lora import (
    LoRAConfig,
    apply_lora_deltas,
    count_lora_parameters,
    find_lora_targets,
    init_lora_params,
    load_lora_safetensors,
    merge_lora_to_safetensors,
    save_lora_safetensors,
    scaled_lora_config,
)


def test_find_lora_targets_matches_all_10_production_temporal_layers() -> None:
    """Verify exact discovery across all 10 production MagentaRTA2A temporal decoder layers."""
    # Construct a lightweight mock pytree matching real mrt3_base.safetensors key paths & shapes
    flat_prod: dict[tuple[str, ...], jnp.ndarray] = {}
    for layer_idx in range(10):
        base = (
            "params",
            "depthformer",
            "decoder",
            "temporal_body",
            "transformer",
            f"x_layers_{layer_idx}",
        )
        for attn in ("self_attention", "cross_attention"):
            for proj in ("query_projection", "key_projection", "value_projection"):
                flat_prod[(*base, attn, "attention", proj, "kernel")] = jnp.zeros(
                    (3072, 24, 128), dtype=jnp.float32
                )
            flat_prod[(*base, attn, "output_projection", "kernel")] = jnp.zeros(
                (3072, 24, 128), dtype=jnp.float32
            )
            flat_prod[(*base, attn, "pre_norm", "scale")] = jnp.ones((3072,), dtype=jnp.float32)
        flat_prod[(*base, "ffn", "ffn_layer1", "kernel")] = jnp.zeros(
            (3072, 8192), dtype=jnp.float32
        )
        flat_prod[(*base, "ffn", "ffn_layer2", "kernel")] = jnp.zeros(
            (8192, 3072), dtype=jnp.float32
        )
        flat_prod[(*base, "ffn", "ffn_layer1", "bias")] = jnp.zeros((8192,), dtype=jnp.float32)

    # Also include encoder & depth_body kernels that MUST be ignored for scope="temporal_decoder"
    enc_ffn = (
        "params",
        "depthformer",
        "encoder",
        "body",
        "transformer",
        "x_layers_0",
        "ffn",
        "ffn_layer1",
        "kernel",
    )
    depth_ffn = (
        "params",
        "depthformer",
        "decoder",
        "depth_body",
        "transformer",
        "x_layers_0",
        "ffn",
        "ffn_layer1",
        "kernel",
    )
    flat_prod[enc_ffn] = jnp.zeros((3072, 8192), dtype=jnp.float32)
    flat_prod[depth_ffn] = jnp.zeros((1024, 4096), dtype=jnp.float32)

    nested = flaxtu.unflatten_dict(flat_prod)
    cfg = LoRAConfig(rank=16, alpha=32.0, target_scope="temporal_decoder", dtype="bfloat16")
    targets = find_lora_targets(nested, cfg)

    # 10 layers * (4 self-attn + 4 cross-attn + 2 FFN) = 100 exact target kernels
    assert len(targets) == 100
    assert all("temporal_body" in k for k in targets)
    assert not any("depth_body" in k for k in targets)
    assert not any("encoder" in k for k in targets)


def test_lora_zero_init_noop_and_autodiff_gradient() -> None:
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    params = init_a2a_params(model, jax.random.PRNGKey(0))
    cfg = LoRAConfig(rank=8, alpha=16.0, target_scope="temporal_decoder", dtype="float32")
    lora_params = init_lora_params(params, cfg, jax.random.PRNGKey(1))

    # 2 micro layers * 10 target kernels = 20 adapters
    assert len(lora_params) == 20
    assert count_lora_parameters(lora_params) > 0
    for pair in lora_params.values():
        assert bool(jnp.all(pair["B"] == 0.0))
        assert float(jnp.linalg.norm(pair["A"])) > 0.0

    # Applying B=0 LoRA must be an exact bit-level no-op
    eff = apply_lora_deltas(params, lora_params, cfg)
    flat_base = flaxtu.flatten_dict(params)
    flat_eff = flaxtu.flatten_dict(eff)
    assert set(flat_base.keys()) == set(flat_eff.keys())
    for k in flat_base:
        np.testing.assert_array_equal(np.asarray(flat_eff[k]), np.asarray(flat_base[k]))

    # Verify JAX gradients flow cleanly into B matrices during teacher-forced loss
    rng = np.random.default_rng(11)
    src = jnp.asarray(
        pack_encoder_inputs(
            style_tokens=rng.integers(
                0, CODEBOOK_SIZE, size=(8, STYLE_RVQ_LEVELS), dtype=np.int32
            ),
            guitar_tokens=rng.integers(
                0, CODEBOOK_SIZE, size=(8, INPUT_RVQ_LEVELS), dtype=np.int32
            ),
            role_id="bass+drums+other",
        )[None, :, :]
    )
    tgt = jnp.asarray(
        encode_target_unique_tokens(
            rng.integers(0, CODEBOOK_SIZE, size=(8, TARGET_RVQ_LEVELS), dtype=np.int32)
        )[None, :, :]
    )

    def loss_fn(lp):
        return teacher_forced_forward(
            model, params, src, tgt, training=False, lora_params=lp, lora_cfg=cfg
        ).loss

    grads = jax.grad(loss_fn)(lora_params)
    b_grad_norms = [float(jnp.linalg.norm(g["B"])) for g in grads.values()]
    assert all(np.isfinite(n) for n in b_grad_norms)
    assert any(n > 1e-6 for n in b_grad_norms), "Expected non-zero gradients into LoRA B matrices"


def test_lora_save_load_and_safetensors_merge_preserves_keys_dtypes_and_logits(
    tmp_path: Path,
) -> None:
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    df_params = init_a2a_params(model, jax.random.PRNGKey(2))

    # Build a mrt3_base.safetensors-shaped checkpoint containing BOTH depthformer + soundstream
    flat_df = {
        "params/depthformer/" + "/".join(k[1:]): v
        for k, v in flaxtu.flatten_dict(df_params).items()
    }
    # Add mock soundstream tensors (including bfloat16!) to confirm untouched preservation
    flat_df["params/soundstream/quantizer/embedding"] = jnp.ones((64, 1024, 4), dtype=jnp.float32)
    flat_df["params/soundstream/decoder/dummy_bf16"] = jnp.ones((4, 4), dtype=jnp.bfloat16)

    base_ckpt = tmp_path / "mrt3_base_micro.safetensors"
    safetensors_flax.save_file(flat_df, str(base_ckpt))

    cfg = LoRAConfig(rank=4, alpha=8.0, target_scope="temporal_decoder", dtype="float32")
    lora_params = init_lora_params(df_params, cfg, jax.random.PRNGKey(3))

    # Populate non-zero B matrices
    rng_b = jax.random.split(jax.random.PRNGKey(99), len(lora_params))
    trained_lora = {
        k: {
            "A": pair["A"],
            "B": jax.random.normal(sk, pair["B"].shape, dtype=jnp.float32) * 0.05,
        }
        for (k, pair), sk in zip(lora_params.items(), rng_b, strict=True)
    }

    # 1. Save / load LoRA adapter round-trip
    adapter_path = tmp_path / "adapter.safetensors"
    save_lora_safetensors(trained_lora, cfg, adapter_path)
    loaded_lora, loaded_cfg = load_lora_safetensors(adapter_path)
    assert loaded_cfg == cfg
    assert set(loaded_lora.keys()) == set(trained_lora.keys())
    for k in trained_lora:
        np.testing.assert_array_equal(
            np.asarray(loaded_lora[k]["A"]), np.asarray(trained_lora[k]["A"])
        )
        np.testing.assert_array_equal(
            np.asarray(loaded_lora[k]["B"]), np.asarray(trained_lora[k]["B"])
        )

    # 2. Merge LoRA (keyed without 'depthformer/') into base_ckpt (keyed with 'depthformer/')
    merged_ckpt = tmp_path / "mrt3_goose_merged.safetensors"
    summary = merge_lora_to_safetensors(base_ckpt, loaded_lora, loaded_cfg, merged_ckpt)
    assert summary["merged_tensors"] == 20
    assert summary["total_tensors"] == len(flat_df)
    assert summary["max_abs_delta"] > 1e-4

    # Verify exact key/shape/dtype parity + untouched soundstream & encoder weights
    merged_flat = safetensors_flax.load_file(str(merged_ckpt))
    assert set(merged_flat.keys()) == set(flat_df.keys())
    for k, base_arr in flat_df.items():
        assert merged_flat[k].shape == base_arr.shape
        assert merged_flat[k].dtype == base_arr.dtype
        if "soundstream" in k or "/encoder/" in k or "/depth_body/" in k:
            np.testing.assert_array_equal(
                np.asarray(merged_flat[k], dtype=np.float32),
                np.asarray(base_arr, dtype=np.float32),
            )

    # 3. Verify merged checkpoint produces identical logits to unmerged base + LoRA
    merged_df_params = load_depthformer_params_from_checkpoint(merged_ckpt)
    rng = np.random.default_rng(77)
    src = jnp.asarray(
        pack_encoder_inputs(
            style_tokens=rng.integers(
                0, CODEBOOK_SIZE, size=(12, STYLE_RVQ_LEVELS), dtype=np.int32
            ),
            guitar_tokens=rng.integers(
                0, CODEBOOK_SIZE, size=(12, INPUT_RVQ_LEVELS), dtype=np.int32
            ),
            role_id="drums+other",
        )[None, :, :]
    )
    tgt = jnp.asarray(
        encode_target_unique_tokens(
            rng.integers(0, CODEBOOK_SIZE, size=(12, TARGET_RVQ_LEVELS), dtype=np.int32)
        )[None, :, :]
    )

    out_base = teacher_forced_forward(model, df_params, src, tgt, training=False)
    out_unmerged = teacher_forced_forward(
        model, df_params, src, tgt, training=False, lora_params=trained_lora, lora_cfg=cfg
    )
    out_merged = teacher_forced_forward(model, merged_df_params, src, tgt, training=False)

    # Non-zero LoRA strictly changes logits relative to base
    base_vs_lora = float(jnp.max(jnp.abs(out_unmerged.depth_logits - out_base.depth_logits)))
    assert base_vs_lora > 1e-3, f"Expected non-zero LoRA delta, got {base_vs_lora}"

    # Merged checkpoint matches unmerged functional LoRA to floating-point precision
    merged_vs_unmerged = float(
        jnp.max(jnp.abs(out_merged.depth_logits - out_unmerged.depth_logits))
    )
    assert merged_vs_unmerged < 1e-5, f"Merged vs unmerged logit drift: {merged_vs_unmerged}"


def test_scaled_lora_config_and_half_strength_merge(tmp_path: Path) -> None:
    cfg = LoRAConfig(rank=4, alpha=8.0, target_scope="temporal_decoder", dtype="float32")
    assert scaled_lora_config(cfg, 1.0) == cfg
    half_cfg = scaled_lora_config(cfg, 0.5)
    assert half_cfg.alpha == pytest.approx(4.0)
    assert half_cfg.rank == cfg.rank

    for bad in (0.0, -0.5, 2.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="strength"):
            scaled_lora_config(cfg, bad)

    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    df_params = init_a2a_params(model, jax.random.PRNGKey(12))
    flat_df = {
        "params/depthformer/" + "/".join(k[1:]): v
        for k, v in flaxtu.flatten_dict(df_params).items()
    }
    base_ckpt = tmp_path / "base.safetensors"
    safetensors_flax.save_file(flat_df, str(base_ckpt))

    lora_zero = init_lora_params(df_params, cfg, jax.random.PRNGKey(13))
    keys = jax.random.split(jax.random.PRNGKey(14), len(lora_zero))
    trained = {
        k: {
            "A": pair["A"],
            "B": jax.random.normal(sk, pair["B"].shape, dtype=jnp.float32) * 0.05,
        }
        for (k, pair), sk in zip(lora_zero.items(), keys, strict=True)
    }

    ckpt_full = tmp_path / "merged_100.safetensors"
    ckpt_half = tmp_path / "merged_050.safetensors"
    merge_lora_to_safetensors(base_ckpt, trained, cfg, ckpt_full)
    merge_lora_to_safetensors(base_ckpt, trained, half_cfg, ckpt_half)

    full_flat = safetensors_flax.load_file(str(ckpt_full))
    half_flat = safetensors_flax.load_file(str(ckpt_half))
    max_half_err = 0.0
    max_delta_seen = 0.0
    for k, base_arr in flat_df.items():
        d_full = np.asarray(full_flat[k], dtype=np.float32) - np.asarray(base_arr, dtype=np.float32)
        d_half = np.asarray(half_flat[k], dtype=np.float32) - np.asarray(base_arr, dtype=np.float32)
        max_delta_seen = max(max_delta_seen, float(np.max(np.abs(d_full))))
        max_half_err = max(max_half_err, float(np.max(np.abs(d_half - 0.5 * d_full))))
    assert max_delta_seen > 1e-4
    assert max_half_err < 1e-6
