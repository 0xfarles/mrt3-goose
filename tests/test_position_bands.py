"""Unit tests for position-banded guitar-dependence & active-1024 per-frame CE diagnostics."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mrt3_goose.tokenize.alignment import CODEBOOK_SIZE, NUM_RESERVED_TOKENS, TARGET_RVQ_LEVELS
from mrt3_goose.train.diagnostics import (
    compute_banded_ce_jax,
    compute_banded_knob_metrics_jax,
    compute_per_frame_rvq_ce_jax,
)
from mrt3_goose.train.forward import compute_rvq_cross_entropy_loss


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "diag_position_bands", Path("scripts/diag_position_bands.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_per_frame_rvq_ce_matches_masked_full_vocab_loss_on_12294_vocab() -> None:
    rng = np.random.default_rng(7)
    full_v = NUM_RESERVED_TOKENS + TARGET_RVQ_LEVELS * CODEBOOK_SIZE
    logits = jnp.asarray(
        rng.normal(0.0, 1.5, size=(1, 20, TARGET_RVQ_LEVELS, full_v)), dtype=jnp.float32
    )
    raw = rng.integers(0, CODEBOOK_SIZE, size=(1, 20, TARGET_RVQ_LEVELS), dtype=np.int32)
    offsets = NUM_RESERVED_TOKENS + np.arange(TARGET_RVQ_LEVELS, dtype=np.int32) * CODEBOOK_SIZE
    tgt_unique = jnp.asarray(raw + offsets[None, None, :], dtype=jnp.int32)

    pf = compute_per_frame_rvq_ce_jax(logits, tgt_unique, slice_valid_codebook=True)
    assert pf.shape == (1, 20)
    ref_loss, _ = compute_rvq_cross_entropy_loss(
        logits, tgt_unique, mask_invalid_codebook_logits=True
    )
    assert float(jnp.mean(pf)) == pytest.approx(float(ref_loss), abs=1e-5)


def test_banded_ce_and_knob_metrics_strictly_isolate_position_bands() -> None:
    rng = np.random.default_rng(11)
    bands = [(0, 4), (4, 10), (10, 16)]
    lg0 = jnp.asarray(rng.normal(0.0, 1.0, size=(1, 16, 4, 64)), dtype=jnp.float32)
    lg1 = lg0 + jnp.asarray(rng.normal(0.0, 0.3, size=(1, 16, 4, 64)), dtype=jnp.float32)
    tgt = jnp.asarray(rng.integers(0, 64, size=(1, 16, 4)), dtype=jnp.int32)

    ce_base = compute_banded_ce_jax(lg0, tgt, bands, slice_valid_codebook=False)
    # Perturb ONLY frames [10:16] -> bands 0:4 and 4:10 must stay bit-identical
    lg0_mod = lg0.at[:, 10:16, :, :].set(lg0[:, 10:16, :, :] * 2.5 + 1.0)
    ce_mod = compute_banded_ce_jax(lg0_mod, tgt, bands, slice_valid_codebook=False)
    assert float(ce_mod[0]) == pytest.approx(float(ce_base[0]), abs=1e-6)
    assert float(ce_mod[1]) == pytest.approx(float(ce_base[1]), abs=1e-6)
    assert abs(float(ce_mod[2]) - float(ce_base[2])) > 0.1

    kb_base = compute_banded_knob_metrics_jax(lg1, lg0, bands, slice_valid_codebook=False)
    lg1_mod = lg1.at[:, 10:16, :, :].set(lg0[:, 10:16, :, :])
    kb_mod = compute_banded_knob_metrics_jax(lg1_mod, lg0, bands, slice_valid_codebook=False)
    assert float(kb_mod[0]["kl"]) == pytest.approx(float(kb_base[0]["kl"]), abs=1e-6)
    assert float(kb_mod[1]["logit_rms"]) == pytest.approx(float(kb_base[1]["logit_rms"]), abs=1e-6)
    assert float(kb_mod[2]["kl"]) == pytest.approx(0.0, abs=1e-6)
    assert float(kb_mod[2]["sqrt_kl"]) == pytest.approx(0.0, abs=1e-6)
    assert float(kb_base[0]["sqrt_kl"]) == pytest.approx(
        float(np.sqrt(float(kb_base[0]["kl"]))), abs=1e-6
    )


def test_parse_adapter_spec_and_bands() -> None:
    mod = _load_script_module()
    lbl, ch = mod.parse_adapter_spec("sA_d=a/b.safetensors")
    assert lbl == "sA_d" and ch == [(Path("a/b.safetensors"), 1.0)]

    lbl2, ch2 = mod.parse_adapter_spec("c00@0.50=s1.safetensors@1.0+s2.safetensors@0.50")
    assert lbl2 == "c00@0.50"
    assert ch2 == [(Path("s1.safetensors"), 1.0), (Path("s2.safetensors"), 0.5)]

    assert mod.parse_bands(["0:50", "50:250", "250:500", "500:1000"], 1000) == [
        (0, 50),
        (50, 250),
        (250, 500),
        (500, 1000),
    ]
    assert mod.parse_bands(["0:50", "50:250", "250:500", "500:1000"], 500) == [
        (0, 50),
        (50, 250),
        (250, 500),
    ]
