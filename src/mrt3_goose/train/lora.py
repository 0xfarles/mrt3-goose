"""Pure functional parameter-space LoRA for JAX/Flax MRT3 (`sequence-layers`) checkpoints.

Targets `MagentaRTA2A` temporal decoder self-attention (`q/k/v/out`), cross-attention
(`q/k/v/out`), and FFN (`ffn_layer1`, `ffn_layer2`) projection kernels without mutating
upstream `third_party/magenta-realtime` modules.

Parameterization for a target kernel `W` of shape `S` (either 2D `(M, N)` or 3D `(D, H, U)`):
- Flatten `W` to 2D `(M, N)` where `M = S[0]` and `N = prod(S[1:])`.
- `A` has shape `(M, rank)` initialized with scaled normal `N(0, init_std)`.
- `B` has shape `(rank, N)` initialized to **exact zeros** (`jnp.zeros`).
- Effective weight: `W_eff = W_base + (A @ B).reshape(S) * (alpha / rank)`.
  At initialization (`B == 0`), `W_eff == W_base` identically (required for Gate 2 parity).
- Weight merge writes an atomic `.safetensors` copy preserving 100% of upstream tensor
  keys, shapes, and dtypes for direct consumption by `mrt mlx export`.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import flax.linen as nn
import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np

VALID_TARGET_SCOPES = frozenset(
    {
        "depth_decoder",
        "temporal_decoder",
        "temporal_decoder_and_depth",
        "temporal_decoder_and_encoder",
        "all_transformers",
    }
)

_SELF_ATTN_KERNEL_SUFFIXES: tuple[tuple[str, ...], ...] = (
    ("self_attention", "attention", "query_projection", "kernel"),
    ("self_attention", "attention", "key_projection", "kernel"),
    ("self_attention", "attention", "value_projection", "kernel"),
    ("self_attention", "output_projection", "kernel"),
)
_CROSS_ATTN_KERNEL_SUFFIXES: tuple[tuple[str, ...], ...] = (
    ("cross_attention", "attention", "query_projection", "kernel"),
    ("cross_attention", "attention", "key_projection", "kernel"),
    ("cross_attention", "attention", "value_projection", "kernel"),
    ("cross_attention", "output_projection", "kernel"),
)
_FFN_KERNEL_SUFFIXES: tuple[tuple[str, ...], ...] = (
    ("ffn", "ffn_layer1", "kernel"),
    ("ffn", "ffn_layer2", "kernel"),
)


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for functional parameter-space LoRA adapters on MRT3."""

    rank: int = 16
    alpha: float = 32.0
    target_scope: str = "temporal_decoder"
    include_self_attention: bool = True
    include_cross_attention: bool = True
    include_ffn: bool = True
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {self.rank}.")
        if self.alpha <= 0.0:
            raise ValueError(f"LoRA alpha must be > 0, got {self.alpha}.")
        if self.target_scope not in VALID_TARGET_SCOPES:
            raise ValueError(
                f"Invalid target_scope '{self.target_scope}'. "
                f"Expected one of {sorted(VALID_TARGET_SCOPES)}."
            )
        if not (
            self.include_self_attention or self.include_cross_attention or self.include_ffn
        ):
            raise ValueError(
                "At least one of self_attention, cross_attention, or ffn must be enabled."
            )
        if self.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"Unsupported LoRA dtype '{self.dtype}'.")

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)

    @property
    def jnp_dtype(self) -> jnp.dtype:
        return {
            "float32": jnp.float32,
            "bfloat16": jnp.bfloat16,
            "float16": jnp.float16,
        }[self.dtype]


# Type alias for one LoRA adapter leaf dict: {"A": array(M, r), "B": array(r, N)}
LoRAPair = dict[str, jax.Array]


def scaled_lora_config(cfg: LoRAConfig, strength: float) -> LoRAConfig:
    """Return a copy of `cfg` whose effective LoRA scale is multiplied by `strength`.

    Accepts finite `strength` in `(0.0, 2.0]`. Strength `1.0` returns an equal config.
    """
    val = float(strength)
    if not math.isfinite(val) or not (0.0 < val <= 2.0):
        raise ValueError(
            f"LoRA strength must be a finite float in (0, 2], got {strength!r}."
        )
    if val == 1.0:
        return cfg
    return replace(cfg, alpha=float(cfg.alpha) * val)


def _normalize_path_for_matching(key_path: tuple[str, ...]) -> tuple[str, ...]:
    """Strip leading 'params' and optional 'depthformer' wrapper to get canonical relative path."""
    parts = key_path
    if parts and parts[0] == "params":
        parts = parts[1:]
    if parts and parts[0] == "depthformer":
        parts = parts[1:]
    return parts


def _matches_lora_target(key_path: tuple[str, ...], cfg: LoRAConfig) -> bool:
    rel = _normalize_path_for_matching(key_path)
    if len(rel) < 5:
        return False

    # Identify which transformer module this parameter lives under
    in_temporal_decoder = (
        len(rel) >= 4
        and rel[0] == "decoder"
        and rel[1] == "temporal_body"
        and rel[2] == "transformer"
        and rel[3].startswith("x_layers_")
    )
    in_encoder = (
        len(rel) >= 4
        and rel[0] == "encoder"
        and rel[1] == "body"
        and rel[2] == "transformer"
        and rel[3].startswith("x_layers_")
    )
    in_depth_decoder = (
        len(rel) >= 4
        and rel[0] == "decoder"
        and rel[1] == "depth_body"
        and rel[2] == "transformer"
        and rel[3].startswith("x_layers_")
    )

    if cfg.target_scope == "depth_decoder":
        if not in_depth_decoder:
            return False
    elif cfg.target_scope == "temporal_decoder":
        if not in_temporal_decoder:
            return False
    elif cfg.target_scope == "temporal_decoder_and_depth":
        if not (in_temporal_decoder or in_depth_decoder):
            return False
    elif cfg.target_scope == "temporal_decoder_and_encoder":
        if not (in_temporal_decoder or in_encoder):
            return False
    elif cfg.target_scope == "all_transformers":
        if not (in_temporal_decoder or in_encoder or in_depth_decoder):
            return False
    else:
        return False

    suffix = rel[4:]
    allowed: list[tuple[str, ...]] = []
    if cfg.include_self_attention:
        allowed.extend(_SELF_ATTN_KERNEL_SUFFIXES)
    if cfg.include_cross_attention:
        allowed.extend(_CROSS_ATTN_KERNEL_SUFFIXES)
    if cfg.include_ffn:
        allowed.extend(_FFN_KERNEL_SUFFIXES)
    return suffix in allowed


def _unbox_leaf(val: Any) -> jax.Array:
    if isinstance(val, nn.Partitioned):
        return val.unbox()
    return val


def find_lora_targets(
    params: Mapping[str, Any],
    cfg: LoRAConfig,
) -> dict[tuple[str, ...], tuple[int, ...]]:
    """Locate all target projection kernels in a nested Flax params pytree.

    Returns an ordered mapping `{key_tuple: kernel_shape}` and asserts non-empty match
    and valid 2D/3D projection shapes.
    """
    flat = flaxtu.flatten_dict(params)
    targets: dict[tuple[str, ...], tuple[int, ...]] = {}
    for key_path in sorted(flat.keys()):
        if not _matches_lora_target(key_path, cfg):
            continue
        leaf = _unbox_leaf(flat[key_path])
        shape = tuple(int(d) for d in leaf.shape)
        assert len(shape) in (2, 3), (
            f"Expected 2D or 3D projection kernel at {'/'.join(key_path)}, got shape {shape}"
        )
        targets[key_path] = shape

    assert targets, (
        f"LoRA target discovery found 0 matching kernels for scope='{cfg.target_scope}'. "
        f"Sample keys: {['/'.join(k) for k in sorted(flat.keys())[:10]]}"
    )
    return targets


def _flatten_kernel_dims(shape: tuple[int, ...]) -> tuple[int, int]:
    assert len(shape) in (2, 3), f"Expected 2D/3D kernel shape, got {shape}"
    m = int(shape[0])
    n = int(math.prod(shape[1:]))
    return m, n


def init_lora_params(
    base_params: Mapping[str, Any],
    cfg: LoRAConfig,
    rng_key: jax.Array,
) -> dict[str, LoRAPair]:
    """Initialize functional LoRA parameters (`A` ~ scaled normal, `B` = exact zeros).

    Keys are slash-delimited paths (`'/'.join(key_tuple)`) matching `find_lora_targets`.
    """
    targets = find_lora_targets(base_params, cfg)
    subkeys = jax.random.split(rng_key, len(targets))
    dtype = cfg.jnp_dtype

    lora_params: dict[str, LoRAPair] = {}
    for (key_path, shape), subkey in zip(targets.items(), subkeys, strict=True):
        m, n = _flatten_kernel_dims(shape)
        init_std = 1.0 / math.sqrt(float(m))
        a_mat = (jax.random.normal(subkey, (m, cfg.rank), dtype=jnp.float32) * init_std).astype(
            dtype
        )
        b_mat = jnp.zeros((cfg.rank, n), dtype=dtype)
        lora_params["/".join(key_path)] = {"A": a_mat, "B": b_mat}
    return lora_params


def count_lora_parameters(lora_params: Mapping[str, LoRAPair]) -> int:
    """Count total trainable scalar parameters across all LoRA adapters."""
    total = 0
    for pair in lora_params.values():
        total += int(pair["A"].size) + int(pair["B"].size)
    return total


def _compute_lora_delta(
    pair: LoRAPair,
    target_shape: tuple[int, ...],
    scale: float,
    target_dtype: jnp.dtype,
) -> jax.Array:
    a_mat = pair["A"]
    b_mat = pair["B"]
    m, n = _flatten_kernel_dims(target_shape)
    assert a_mat.ndim == 2 and b_mat.ndim == 2, (
        f"Expected 2D LoRA matrices, got A={a_mat.shape}, B={b_mat.shape}"
    )
    assert a_mat.shape[0] == m and b_mat.shape[1] == n and a_mat.shape[1] == b_mat.shape[0], (
        f"LoRA shape mismatch for kernel {target_shape}: A={a_mat.shape}, B={b_mat.shape}"
    )
    # Accumulate matmul in float32 for precision, then cast to base weight dtype
    delta_2d = jnp.matmul(a_mat.astype(jnp.float32), b_mat.astype(jnp.float32)) * jnp.asarray(
        scale, dtype=jnp.float32
    )
    return delta_2d.reshape(target_shape).astype(target_dtype)


def apply_lora_deltas(
    base_params: Mapping[str, Any],
    lora_params: Mapping[str, LoRAPair],
    cfg: LoRAConfig,
) -> dict[str, Any]:
    """Return a new Flax params pytree with LoRA deltas functionally added to target kernels.

    Does not mutate `base_params`. Supports JAX autodiff (`jax.grad` w.r.t. `lora_params`)
    and works seamlessly whether `base_params` has a `depthformer/` prefix or not.
    """
    if not lora_params:
        return dict(base_params)

    flat_base = dict(flaxtu.flatten_dict(base_params))
    # Build lookup by both exact path and canonical normalized path (handles depthformer prefix)
    norm_to_base_key: dict[tuple[str, ...], tuple[str, ...]] = {}
    for k in flat_base:
        norm_to_base_key[_normalize_path_for_matching(k)] = k

    scale = cfg.scale
    matched_count = 0
    for lora_key_str, pair in lora_params.items():
        lora_key = tuple(lora_key_str.split("/"))
        if lora_key in flat_base:
            base_key = lora_key
        else:
            norm_key = _normalize_path_for_matching(lora_key)
            if norm_key not in norm_to_base_key:
                raise KeyError(
                    f"LoRA key '{lora_key_str}' (normalized '{'/'.join(norm_key)}') "
                    "not found in base_params."
                )
            base_key = norm_to_base_key[norm_key]

        base_leaf = flat_base[base_key]
        is_partitioned = isinstance(base_leaf, nn.Partitioned)
        w_base = base_leaf.unbox() if is_partitioned else base_leaf
        delta = _compute_lora_delta(
            pair,
            target_shape=tuple(int(d) for d in w_base.shape),
            scale=scale,
            target_dtype=w_base.dtype,
        )
        w_eff = w_base + delta
        flat_base[base_key] = base_leaf.replace_boxed(w_eff) if is_partitioned else w_eff
        matched_count += 1

    assert matched_count == len(lora_params), (
        f"Only {matched_count}/{len(lora_params)} LoRA adapters applied."
    )
    return flaxtu.unflatten_dict(flat_base)


def save_lora_safetensors(
    lora_params: Mapping[str, LoRAPair],
    cfg: LoRAConfig,
    out_path: Path,
) -> Path:
    """Atomically save LoRA adapter weights and config metadata to a `.safetensors` file."""
    import safetensors.flax as safetensors_flax

    flat: dict[str, jax.Array] = {}
    for target_key, pair in lora_params.items():
        flat[f"{target_key}::lora_A"] = jnp.asarray(pair["A"])
        flat[f"{target_key}::lora_B"] = jnp.asarray(pair["B"])

    metadata = {
        "rank": str(cfg.rank),
        "alpha": str(cfg.alpha),
        "target_scope": cfg.target_scope,
        "include_self_attention": str(cfg.include_self_attention),
        "include_cross_attention": str(cfg.include_cross_attention),
        "include_ffn": str(cfg.include_ffn),
        "dtype": cfg.dtype,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp{out_path.suffix}")
    try:
        safetensors_flax.save_file(flat, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def load_lora_safetensors(path: Path) -> tuple[dict[str, LoRAPair], LoRAConfig]:
    """Load LoRA adapter weights and `LoRAConfig` metadata from a `.safetensors` file."""
    import safetensors
    import safetensors.flax as safetensors_flax

    path = Path(path)
    with safetensors.safe_open(str(path), framework="flax") as fh:
        meta = fh.metadata() or {}
    raw = safetensors_flax.load_file(str(path))

    lora_params: dict[str, LoRAPair] = {}
    for key, arr in raw.items():
        if key.endswith("::lora_A"):
            base_k = key[: -len("::lora_A")]
            lora_params.setdefault(base_k, {})["A"] = arr
        elif key.endswith("::lora_B"):
            base_k = key[: -len("::lora_B")]
            lora_params.setdefault(base_k, {})["B"] = arr
        else:
            raise ValueError(f"Unexpected key '{key}' in LoRA safetensors {path}.")

    for base_k, pair in lora_params.items():
        assert "A" in pair and "B" in pair, f"Incomplete LoRA pair for '{base_k}'."

    cfg = LoRAConfig(
        rank=int(meta["rank"]),
        alpha=float(meta["alpha"]),
        target_scope=str(meta.get("target_scope", "temporal_decoder")),
        include_self_attention=meta.get("include_self_attention", "True") == "True",
        include_cross_attention=meta.get("include_cross_attention", "True") == "True",
        include_ffn=meta.get("include_ffn", "True") == "True",
        dtype=str(meta.get("dtype", "bfloat16")),
    )
    return lora_params, cfg


def merge_lora_to_safetensors(
    base_ckpt_path: Path,
    lora_params: Mapping[str, LoRAPair],
    cfg: LoRAConfig,
    out_ckpt_path: Path,
) -> dict[str, Any]:
    """Merge LoRA weights into a copy of `mrt3_base.safetensors` preserving keys/shapes/dtypes.

    Computes `W_merged = W_base + (A @ B).reshape(W_base.shape) * (alpha / rank)` in float32,
    casts back to each base tensor's exact original dtype, verifies identical key set, shapes,
    and dtypes against the base checkpoint, and writes atomically so `mrt mlx export` can
    consume the merged checkpoint directly.
    """
    import safetensors.flax as safetensors_flax

    base_ckpt_path = Path(base_ckpt_path)
    out_ckpt_path = Path(out_ckpt_path)
    if base_ckpt_path.resolve() == out_ckpt_path.resolve():
        raise ValueError(
            "Refusing to overwrite base checkpoint in-place; pass a new out_ckpt_path."
        )

    base_flat: dict[str, jax.Array] = safetensors_flax.load_file(str(base_ckpt_path))
    merged_flat: dict[str, jax.Array] = dict(base_flat)

    # Index base keys by both exact string and canonical normalized tuple
    norm_to_base_str: dict[tuple[str, ...], str] = {
        _normalize_path_for_matching(tuple(k.split("/"))): k for k in base_flat
    }

    scale = cfg.scale
    merged_keys: list[str] = []
    for lora_key_str, pair in lora_params.items():
        if lora_key_str in base_flat:
            target_str = lora_key_str
        else:
            norm = _normalize_path_for_matching(tuple(lora_key_str.split("/")))
            if norm not in norm_to_base_str:
                raise KeyError(
                    f"LoRA key '{lora_key_str}' does not match any tensor in {base_ckpt_path}."
                )
            target_str = norm_to_base_str[norm]

        w_base = base_flat[target_str]
        orig_shape = tuple(int(d) for d in w_base.shape)
        orig_dtype = w_base.dtype

        a_f32 = jnp.asarray(pair["A"], dtype=jnp.float32)
        b_f32 = jnp.asarray(pair["B"], dtype=jnp.float32)
        m, n = _flatten_kernel_dims(orig_shape)
        assert a_f32.shape == (m, cfg.rank) and b_f32.shape == (cfg.rank, n), (
            f"Shape mismatch merging '{target_str}': base={orig_shape}, "
            f"A={a_f32.shape}, B={b_f32.shape}, rank={cfg.rank}"
        )
        delta = (jnp.matmul(a_f32, b_f32) * jnp.asarray(scale, dtype=jnp.float32)).reshape(
            orig_shape
        )
        w_merged = (w_base.astype(jnp.float32) + delta).astype(orig_dtype)
        assert tuple(int(d) for d in w_merged.shape) == orig_shape
        assert w_merged.dtype == orig_dtype
        assert bool(jnp.all(jnp.isfinite(w_merged))), (
            f"Non-finite values after merging {target_str}"
        )

        merged_flat[target_str] = w_merged
        merged_keys.append(target_str)

    # Strict schema parity assertions required for `mrt mlx export`
    assert set(merged_flat.keys()) == set(base_flat.keys()), "Merged key set diverged from base."
    for k, base_arr in base_flat.items():
        m_arr = merged_flat[k]
        assert m_arr.shape == base_arr.shape, (
            f"Shape changed for {k}: {m_arr.shape} != {base_arr.shape}"
        )
        assert m_arr.dtype == base_arr.dtype, (
            f"Dtype changed for {k}: {m_arr.dtype} != {base_arr.dtype}"
        )

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_ckpt_path.with_name(f".{out_ckpt_path.stem}.tmp{out_ckpt_path.suffix}")
    try:
        safetensors_flax.save_file(merged_flat, str(tmp_path))
        os.replace(tmp_path, out_ckpt_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "base_ckpt": str(base_ckpt_path),
        "out_ckpt": str(out_ckpt_path),
        "total_tensors": len(merged_flat),
        "merged_tensors": len(merged_keys),
        "lora_rank": cfg.rank,
        "lora_alpha": cfg.alpha,
        "max_abs_delta": float(
            max(
                (
                    float(
                        np.max(
                            np.abs(
                                np.asarray(merged_flat[k], dtype=np.float32)
                                - np.asarray(base_flat[k], dtype=np.float32)
                            )
                        )
                    )
                    for k in merged_keys
                ),
                default=0.0,
            )
        ),
    }


def classify_lora_kernel_group(key_path: tuple[str, ...] | str) -> str:
    """Classify an adapted MRT3 kernel key into `'attention'` (self/cross) or `'ffn'`."""
    parts = tuple(key_path.split("/")) if isinstance(key_path, str) else tuple(key_path)
    rel = _normalize_path_for_matching(parts)
    for sfx in _SELF_ATTN_KERNEL_SUFFIXES + _CROSS_ATTN_KERNEL_SUFFIXES:
        if len(rel) >= len(sfx) and rel[-len(sfx) :] == sfx:
            return "attention"
    for sfx in _FFN_KERNEL_SUFFIXES:
        if len(rel) >= len(sfx) and rel[-len(sfx) :] == sfx:
            return "ffn"
    raise ValueError(f"Cannot classify LoRA kernel group for key: {key_path!r}")


def merge_hybrid_lora_to_safetensors(
    base_ckpt_path: Path,
    early_params: Mapping[str, LoRAPair],
    early_cfg: LoRAConfig,
    late_params: Mapping[str, LoRAPair],
    late_cfg: LoRAConfig,
    out_ckpt_path: Path,
    *,
    lambda_attn: float = 0.5,
    lambda_ffn: float = 0.5,
) -> dict[str, Any]:
    """Blend two LoRA checkpoints in float32 delta space (`D_early + lambda * (D_late - D_early)`).

    Computes each checkpoint's effective dense update `D = (alpha / rank) * (A @ B)` in float32
    before interpolating (avoiding `(A1 + A2) @ (B1 + B2)` cross-terms) and applies group-specific
    interpolation weights `lambda_attn` (self- and cross-attention projections) and `lambda_ffn`
    (FFN projections). Endpoints `lambda == 0.0` and `lambda == 1.0` evaluate directly to
    `D_early` and `D_late` for exact bit-for-bit parity with `merge_lora_to_safetensors`.
    """
    import safetensors.flax as safetensors_flax

    lam_a = float(lambda_attn)
    lam_f = float(lambda_ffn)
    if not (math.isfinite(lam_a) and math.isfinite(lam_f)):
        raise ValueError(
            "lambda_attn and lambda_ffn must be finite floats, "
            f"got ({lambda_attn!r}, {lambda_ffn!r})."
        )
    if early_cfg.target_scope != late_cfg.target_scope:
        raise ValueError(
            f"Hybrid LoRA target_scope mismatch: early='{early_cfg.target_scope}' vs "
            f"late='{late_cfg.target_scope}'."
        )
    if set(early_params.keys()) != set(late_params.keys()):
        raise ValueError(
            "Hybrid LoRA key set mismatch between early and late checkpoints "
            f"({len(early_params)} vs {len(late_params)} tensors)."
        )

    base_ckpt_path = Path(base_ckpt_path)
    out_ckpt_path = Path(out_ckpt_path)
    if base_ckpt_path.resolve() == out_ckpt_path.resolve():
        raise ValueError(
            "Refusing to overwrite base checkpoint in-place; pass a new out_ckpt_path."
        )

    base_flat: dict[str, jax.Array] = safetensors_flax.load_file(str(base_ckpt_path))
    merged_flat: dict[str, jax.Array] = dict(base_flat)
    norm_to_base_str: dict[tuple[str, ...], str] = {
        _normalize_path_for_matching(tuple(k.split("/"))): k for k in base_flat
    }

    scale_e = float(early_cfg.scale)
    scale_l = float(late_cfg.scale)
    merged_keys: list[str] = []
    attn_count = 0
    ffn_count = 0

    for lora_key_str, pair_e in early_params.items():
        pair_l = late_params[lora_key_str]
        if lora_key_str in base_flat:
            target_str = lora_key_str
        else:
            norm = _normalize_path_for_matching(tuple(lora_key_str.split("/")))
            if norm not in norm_to_base_str:
                raise KeyError(
                    f"LoRA key '{lora_key_str}' does not match any tensor in {base_ckpt_path}."
                )
            target_str = norm_to_base_str[norm]

        group = classify_lora_kernel_group(target_str)
        if group == "attention":
            lam = lam_a
            attn_count += 1
        else:
            lam = lam_f
            ffn_count += 1

        w_base = base_flat[target_str]
        orig_shape = tuple(int(d) for d in w_base.shape)
        orig_dtype = w_base.dtype
        m, n = _flatten_kernel_dims(orig_shape)

        ae = jnp.asarray(pair_e["A"], dtype=jnp.float32)
        be = jnp.asarray(pair_e["B"], dtype=jnp.float32)
        al = jnp.asarray(pair_l["A"], dtype=jnp.float32)
        bl = jnp.asarray(pair_l["B"], dtype=jnp.float32)
        assert ae.shape == (m, early_cfg.rank) and be.shape == (early_cfg.rank, n), (
            f"Early shape mismatch on '{target_str}': base={orig_shape}, A={ae.shape}, B={be.shape}"
        )
        assert al.shape == (m, late_cfg.rank) and bl.shape == (late_cfg.rank, n), (
            f"Late shape mismatch on '{target_str}': base={orig_shape}, A={al.shape}, B={bl.shape}"
        )

        d_early = jnp.matmul(ae, be) * jnp.asarray(scale_e, dtype=jnp.float32)
        d_late = jnp.matmul(al, bl) * jnp.asarray(scale_l, dtype=jnp.float32)
        if lam == 0.0:
            d_blend = d_early
        elif lam == 1.0:
            d_blend = d_late
        else:
            d_blend = d_early + jnp.asarray(lam, dtype=jnp.float32) * (d_late - d_early)

        w_merged = (w_base.astype(jnp.float32) + d_blend.reshape(orig_shape)).astype(orig_dtype)
        assert tuple(int(d) for d in w_merged.shape) == orig_shape
        assert w_merged.dtype == orig_dtype
        assert bool(jnp.all(jnp.isfinite(w_merged))), (
            f"Non-finite values after hybrid merging {target_str}"
        )
        merged_flat[target_str] = w_merged
        merged_keys.append(target_str)

    assert set(merged_flat.keys()) == set(base_flat.keys()), "Merged key set diverged from base."
    for k, base_arr in base_flat.items():
        m_arr = merged_flat[k]
        assert m_arr.shape == base_arr.shape and m_arr.dtype == base_arr.dtype

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_ckpt_path.with_name(f".{out_ckpt_path.stem}.tmp{out_ckpt_path.suffix}")
    try:
        safetensors_flax.save_file(merged_flat, str(tmp_path))
        os.replace(tmp_path, out_ckpt_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "base_ckpt": str(base_ckpt_path),
        "out_ckpt": str(out_ckpt_path),
        "total_tensors": len(merged_flat),
        "merged_tensors": len(merged_keys),
        "attention_tensors": attn_count,
        "ffn_tensors": ffn_count,
        "lambda_attn": lam_a,
        "lambda_ffn": lam_f,
        "early_rank": early_cfg.rank,
        "late_rank": late_cfg.rank,
        "max_abs_delta": float(
            max(
                (
                    float(
                        np.max(
                            np.abs(
                                np.asarray(merged_flat[k], dtype=np.float32)
                                - np.asarray(base_flat[k], dtype=np.float32)
                            )
                        )
                    )
                    for k in merged_keys
                ),
                default=0.0,
            )
        ),
    }
