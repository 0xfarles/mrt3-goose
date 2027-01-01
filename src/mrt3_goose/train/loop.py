"""Memory-efficient JAX/Flax LoRA SFT training loop for Magenta RealTime 3 (A2A).

Key capabilities:
- Freezes 2.3B `base_params` in `bfloat16` (~4.6 GB VRAM) while training compact fp32
  LoRA adapters (`~11.47M` params = ~45 MB) with `optax.adamw` + warmup-cosine decay.
- Per-transformer-block `nn.remat` gradient checkpointing (`remat=True`) + `jax.lax.scan`
  micro-batch gradient accumulation so `T=500..1000` fits cleanly on L40S 48 GB / A100 80 GB.
- Resumable checkpointing (`lora_step_XXXXXX.safetensors`, `train_state.json`,
  `opt_state_latest.npz`), JSONL metrics, `--dry-run`, and explicit GPU time / audio duration
  logging (AGENTS.md Section 7).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from mrt3_goose.config import TrainConfig, TrainLoRASpec, TrainOptimConfig
from mrt3_goose.tokenize.alignment import FRAME_RATE_HZ
from mrt3_goose.train.dataset import (
    ShardBatchSampler,
    TrainingBatch,
    build_deterministic_eval_batches,
    load_shards,
    split_shards_by_track,
    summarize_eval_batches,
)
from mrt3_goose.train.forward import (
    build_a2a_encoder_decoder,
    init_a2a_params,
    load_depthformer_params_from_checkpoint,
    teacher_forced_forward,
)
from mrt3_goose.train.lora import (
    LoRAConfig,
    LoRAPair,
    count_lora_parameters,
    init_lora_params,
    load_lora_safetensors,
    save_lora_safetensors,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    """Summary returned at the end of a LoRA training (or `--dry-run`) invocation."""

    dry_run: bool
    micro: bool
    start_step: int
    final_step: int
    initial_loss: float | None
    final_loss: float | None
    best_val_loss: float | None
    lora_param_count: int
    num_train_shards: int
    num_val_shards: int
    latest_adapter_path: Path | None
    best_adapter_path: Path | None
    metrics_path: Path | None
    elapsed_sec: float
    total_audio_sec_seen: float
    loss_history: tuple[tuple[int, float], ...]


def _parse_jnp_dtype(dtype_name: str) -> jnp.dtype:
    mapping = {
        "float32": jnp.float32,
        "bfloat16": jnp.bfloat16,
        "float16": jnp.float16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Expected {sorted(mapping)}.")
    return mapping[dtype_name]


def to_lora_config(spec: TrainLoRASpec) -> LoRAConfig:
    """Convert pure-Python `TrainLoRASpec` from `config.py` into `LoRAConfig`."""
    return LoRAConfig(
        rank=spec.rank,
        alpha=spec.alpha,
        target_scope=spec.target_scope,
        include_self_attention=spec.include_self_attention,
        include_cross_attention=spec.include_cross_attention,
        include_ffn=spec.include_ffn,
        dtype=spec.dtype,
    )


def build_lr_schedule(optim_cfg: TrainOptimConfig, max_steps: int) -> optax.Schedule:
    """Create a linear-warmup + cosine-decay schedule resilient to short max_steps."""
    if max_steps <= 1:
        return optax.constant_schedule(optim_cfg.learning_rate)
    if optim_cfg.warmup_steps <= 0:
        return optax.cosine_decay_schedule(
            init_value=optim_cfg.learning_rate,
            decay_steps=max_steps,
            alpha=optim_cfg.min_learning_rate / max(optim_cfg.learning_rate, 1e-12),
        )
    if optim_cfg.warmup_steps >= max_steps:
        return optax.linear_schedule(
            init_value=0.0,
            end_value=optim_cfg.learning_rate,
            transition_steps=max_steps,
        )
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=optim_cfg.learning_rate,
        warmup_steps=optim_cfg.warmup_steps,
        decay_steps=max_steps,
        end_value=optim_cfg.min_learning_rate,
    )


def build_optimizer(
    optim_cfg: TrainOptimConfig,
    max_steps: int,
) -> tuple[optax.GradientTransformation, optax.Schedule]:
    """Build clipped AdamW optimizer updating only LoRA parameters."""
    schedule = build_lr_schedule(optim_cfg, max_steps)
    tx = optax.chain(
        optax.clip_by_global_norm(optim_cfg.grad_clip_norm),
        optax.adamw(
            learning_rate=schedule,
            b1=optim_cfg.adam_b1,
            b2=optim_cfg.adam_b2,
            eps=optim_cfg.adam_eps,
            weight_decay=optim_cfg.weight_decay,
        ),
    )
    return tx, schedule


def _save_opt_state_atomic(opt_state: optax.OptState, out_path: Path) -> None:
    """Atomically save flattened Optax state arrays to `.npz` (pickle-free)."""
    leaves = jax.tree_util.tree_leaves(opt_state)
    arrays = {f"leaf_{i}": np.asarray(jax.device_get(leaf)) for i, leaf in enumerate(leaves)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.npz")
    try:
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_opt_state_if_compatible(
    opt_state_path: Path,
    template_opt_state: optax.OptState,
) -> optax.OptState | None:
    """Restore Optax state from `.npz` if leaf count & shapes match `template_opt_state`."""
    if not opt_state_path.exists():
        return None
    template_leaves, treedef = jax.tree_util.tree_flatten(template_opt_state)
    try:
        with np.load(opt_state_path, allow_pickle=False) as data:
            if len(data.files) != len(template_leaves):
                logger.warning(
                    "Ignoring %s: leaf count %d != expected %d.",
                    opt_state_path,
                    len(data.files),
                    len(template_leaves),
                )
                return None
            restored = []
            for i, tmpl in enumerate(template_leaves):
                arr = data[f"leaf_{i}"]
                tmpl_arr = np.asarray(tmpl)
                if arr.shape != tmpl_arr.shape:
                    logger.warning(
                        "Ignoring %s: leaf_%d shape %s != expected %s.",
                        opt_state_path,
                        i,
                        arr.shape,
                        tmpl_arr.shape,
                    )
                    return None
                restored.append(jnp.asarray(arr, dtype=jnp.asarray(tmpl).dtype))
        return jax.tree_util.tree_unflatten(treedef, restored)
    except Exception as exc:
        logger.warning(
            "Failed to restore optimizer state from %s (%s); resetting AdamW.",
            opt_state_path,
            exc,
        )
        return None


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


_STEP_ADAPTER_RE = re.compile(r"^lora_step_(\d+)\.safetensors$")


def _resolve_resume_source(
    resume_from: Path,
) -> tuple[Path, Path, Path]:
    """Resolve verified `(adapter_path, train_state_json, opt_state_npz)` for exact resume.

    Strict invariants:
      - Exact resume requires matching `train_state.json` and `opt_state_latest.npz`.
      - Passing a specific `lora_step_NNNNNN.safetensors` (or `lora_best.safetensors`) whose
        step does not match `train_state.json["step"]` fails loudly instead of silently
        pairing early weights with late AdamW moments / step counter. Use `--init-from-lora`
        to warm-start a new step-0 run from an earlier checkpoint's weights.
    """
    path = Path(resume_from)
    if not path.exists():
        raise FileNotFoundError(f"--resume-from path does not exist: {path}")

    if path.is_dir():
        ckpt_dir = path / "checkpoints" if (path / "checkpoints").is_dir() else path
        state_json = ckpt_dir / "train_state.json"
        opt_npz = ckpt_dir / "opt_state_latest.npz"
        if not state_json.exists() or not opt_npz.exists():
            raise ValueError(
                f"Cannot --resume-from directory {ckpt_dir}: missing train_state.json or "
                f"opt_state_latest.npz. Use --init-from-lora <file.safetensors> for warm start."
            )
        meta = json.loads(state_json.read_text(encoding="utf-8"))
        saved_step = int(meta.get("step", -1))
        adapter_name = meta.get("latest_adapter")
        latest_adapter = ckpt_dir / "lora_latest.safetensors"
        if adapter_name and (ckpt_dir / adapter_name).exists():
            latest_adapter = ckpt_dir / adapter_name
        elif saved_step > 0 and (ckpt_dir / f"lora_step_{saved_step:06d}.safetensors").exists():
            latest_adapter = ckpt_dir / f"lora_step_{saved_step:06d}.safetensors"
        if not latest_adapter.exists():
            raise FileNotFoundError(
                f"No matching LoRA checkpoint found in {ckpt_dir} for step {saved_step}"
            )
        m = _STEP_ADAPTER_RE.match(latest_adapter.name)
        if m and int(m.group(1)) != saved_step:
            raise ValueError(
                f"Resume directory {ckpt_dir} inconsistent: adapter {latest_adapter.name} "
                f"!= train_state.json step {saved_step}."
            )
        return latest_adapter, state_json, opt_npz

    # Direct .safetensors path: verify exact step identity against train_state.json
    ckpt_dir = path.parent
    state_json = ckpt_dir / "train_state.json"
    opt_npz = ckpt_dir / "opt_state_latest.npz"
    if not state_json.exists() or not opt_npz.exists():
        raise ValueError(
            f"--resume-from {path} requires matching train_state.json and opt_state_latest.npz "
            f"in {ckpt_dir}. Pass --init-from-lora {path} to start a fresh run from these weights."
        )
    meta = json.loads(state_json.read_text(encoding="utf-8"))
    saved_step = int(meta.get("step", -1))
    latest_name = meta.get("latest_adapter")
    best_step = meta.get("best_step")

    m = _STEP_ADAPTER_RE.match(path.name)
    if m:
        req_step = int(m.group(1))
        if req_step != saved_step:
            raise ValueError(
                f"--resume-from {path.name} (step {req_step}) mismatches train_state.json "
                f"(step {saved_step}) and opt_state_latest.npz. Use --init-from-lora {path} "
                f"for weight-only initialization from step {req_step}, or --resume-from "
                f"{ckpt_dir} to resume at step {saved_step}."
            )
    elif path.name == "lora_best.safetensors":
        if best_step is None or int(best_step) != saved_step:
            raise ValueError(
                f"--resume-from {path.name} (best_step={best_step}) does not match latest "
                f"optimizer state at step {saved_step}. Use --init-from-lora {path} instead."
            )
    elif path.name != "lora_latest.safetensors" and latest_name and path.name != latest_name:
        raise ValueError(
            f"--resume-from {path.name} does not match latest_adapter={latest_name} "
            f"(step {saved_step}). Use --init-from-lora {path} instead."
        )

    return path, state_json, opt_npz


def run_lora_training(
    cfg: TrainConfig,
    *,
    shard_inputs: Sequence[Path],
    checkpoint_path: Path | None = None,
    out_dir: Path | None = None,
    micro: bool = False,
    resume_from: Path | None = None,
    init_from_lora: Path | None = None,
    dry_run: bool = False,
    preloaded_base_params: Mapping[str, Any] | None = None,
) -> TrainResult:
    """Execute JAX/Flax LoRA fine-tuning on pre-tokenized MRT3 A2A shards.

    Args:
      cfg: Validated `TrainConfig`.
      shard_inputs: Directories or `.npz` shard paths.
      checkpoint_path: Path to `mrt3_base.safetensors` (required when `micro=False` and
        `preloaded_base_params=None`).
      out_dir: Output directory for checkpoints & metrics (defaults to `cfg.loop.out_dir`).
      micro: Use `MagentaRTA2AMicro` (2 layers, 64d) for fast CPU smoke/overfit testing.
      resume_from: Optional run dir, checkpoints dir, or `lora_step_*.safetensors` to resume.
      dry_run: Validate shards, split, and print planned training schedule without GPU work.
      preloaded_base_params: Optional pre-initialized/loaded base params (used in unit tests).
    """
    resolved_out_dir = Path(out_dir) if out_dir is not None else Path(cfg.loop.out_dir)
    ckpt_dir = resolved_out_dir / "checkpoints"
    metrics_path = resolved_out_dir / "metrics.jsonl"

    if resume_from is not None and init_from_lora is not None:
        raise ValueError("Pass at most one of resume_from and init_from_lora, not both.")

    if not micro and preloaded_base_params is None:
        if checkpoint_path is None:
            if not dry_run:
                raise ValueError(
                    "checkpoint_path (--checkpoint) is required when micro=False."
                )
        elif not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Base checkpoint not found: {checkpoint_path}")

    # 1. Load shards & perform deterministic track-level train/val split
    all_shards = load_shards(
        shard_inputs,
        trim_edge_frames=cfg.data.trim_edge_frames,
        allowed_roles=cfg.data.roles,
    )
    train_shards, val_shards = split_shards_by_track(
        all_shards,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.data.split_seed,
        explicit_val_tracks=cfg.data.explicit_val_tracks,
        allow_missing_explicit_val=cfg.data.allow_missing_explicit_val,
    )
    train_sampler = ShardBatchSampler(train_shards, cfg.data)
    eval_batches: list[TrainingBatch] = build_deterministic_eval_batches(
        val_shards,
        cfg.data,
        batch_size=cfg.loop.micro_batch_size,
        num_batches=cfg.data.eval_num_batches,
    )
    eval_coverage = summarize_eval_batches(
        eval_batches, val_shards, expected_roles=cfg.data.roles
    )

    eff_batch = cfg.loop.micro_batch_size * cfg.loop.grad_accum_steps
    frames_per_step = eff_batch * cfg.data.window_frames
    planned_audio_min = (frames_per_step * cfg.loop.max_steps) / (FRAME_RATE_HZ * 60.0)
    train_unique_min = sum(s.aligned_duration_sec for s in train_shards) / 60.0
    val_unique_min = sum(s.aligned_duration_sec for s in val_shards) / 60.0

    devices = jax.devices()
    logger.info(
        "JAX devices: %s | model=%s | compute=%s | base_param=%s | remat=%s",
        [f"{d.platform}:{d.id}" for d in devices],
        "MagentaRTA2AMicro" if micro else "MagentaRTA2A (2.3B)",
        cfg.loop.compute_dtype,
        cfg.loop.base_param_dtype,
        cfg.loop.remat,
    )
    logger.info(
        "Dataset: train=%d shards (%.2f min, %d tracks) | val=%d shards (%.2f min, %d tracks)",
        len(train_shards),
        train_unique_min,
        len({s.track_id for s in train_shards}),
        len(val_shards),
        val_unique_min,
        len({s.track_id for s in val_shards}),
    )
    if eval_batches:
        logger.info(
            "Validation panel: %d examples | tracks=%d/%d | shards=%d/%d | roles=%s | missing=%s",
            eval_coverage["num_examples"],
            eval_coverage["tracks_covered"],
            eval_coverage["total_val_tracks"],
            eval_coverage["shards_covered"],
            eval_coverage["total_val_shards"],
            eval_coverage["role_counts"],
            eval_coverage["missing_roles"],
        )
    logger.info(
        "Energy sampling distribution: %s",
        {
            k: {kk: round(vv, 3) for kk, vv in v.items()}
            for k, v in sorted(train_sampler.summarize_energy_distribution().items())
        },
    )
    logger.info(
        "Schedule: max_steps=%d | eff_batch=%d (%d micro x %d accum) | window=%d frames (%.1fs) | "
        "planned_audio=%.1f min",
        cfg.loop.max_steps,
        eff_batch,
        cfg.loop.micro_batch_size,
        cfg.loop.grad_accum_steps,
        cfg.data.window_frames,
        cfg.data.window_frames / float(FRAME_RATE_HZ),
        planned_audio_min,
    )

    if dry_run:
        return TrainResult(
            dry_run=True,
            micro=micro,
            start_step=0,
            final_step=0,
            initial_loss=None,
            final_loss=None,
            best_val_loss=None,
            lora_param_count=0,
            num_train_shards=len(train_shards),
            num_val_shards=len(val_shards),
            latest_adapter_path=None,
            best_adapter_path=None,
            metrics_path=None,
            elapsed_sec=0.0,
            total_audio_sec_seen=0.0,
            loss_history=(),
        )

    # 2. Build model & load/init frozen base weights
    compute_dtype = _parse_jnp_dtype(cfg.loop.compute_dtype)
    base_param_dtype = _parse_jnp_dtype(cfg.loop.base_param_dtype)
    model = build_a2a_encoder_decoder(
        micro=micro,
        compute_dtype=compute_dtype,
        param_dtype=base_param_dtype,
    )

    root_jax_rng = jax.random.PRNGKey(cfg.loop.seed)
    k_model_init, k_lora_init, k_train_base = jax.random.split(root_jax_rng, 3)

    if preloaded_base_params is not None:
        base_params = jax.tree.map(
            lambda x: x.astype(base_param_dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
            preloaded_base_params,
        )
    elif micro:
        base_params = init_a2a_params(model, k_model_init)
    else:
        assert checkpoint_path is not None
        logger.info(
            "Loading frozen base checkpoint %s in %s...",
            checkpoint_path,
            cfg.loop.base_param_dtype,
        )
        base_params = load_depthformer_params_from_checkpoint(
            Path(checkpoint_path),
            param_dtype=base_param_dtype,
        )

    # 3. Initialize or resume LoRA adapters & optimizer state
    lora_cfg = to_lora_config(cfg.lora)
    tx, lr_schedule = build_optimizer(cfg.optim, cfg.loop.max_steps)

    start_step = 0
    best_val_loss: float | None = None
    best_step: int | None = None
    prior_elapsed_sec = 0.0
    prior_frames_seen = 0
    restored_np_rng_state: Mapping[str, Any] | None = None
    base_ckpt_name = Path(checkpoint_path).name if checkpoint_path is not None else None

    if resume_from is not None:
        adapter_path, state_json, opt_npz = _resolve_resume_source(Path(resume_from))
        lora_params, loaded_lora_cfg = load_lora_safetensors(adapter_path)
        if (
            loaded_lora_cfg.rank != lora_cfg.rank
            or loaded_lora_cfg.alpha != lora_cfg.alpha
            or loaded_lora_cfg.target_scope != lora_cfg.target_scope
        ):
            raise ValueError(
                f"Resume adapter LoRA mismatch: loaded (rank={loaded_lora_cfg.rank}, "
                f"alpha={loaded_lora_cfg.alpha}, scope={loaded_lora_cfg.target_scope}) vs "
                f"config (rank={lora_cfg.rank}, alpha={lora_cfg.alpha}, "
                f"scope={lora_cfg.target_scope})."
            )
        saved_state = json.loads(state_json.read_text(encoding="utf-8"))
        saved_base_ckpt = saved_state.get("base_checkpoint_name")
        if (
            saved_base_ckpt is not None
            and base_ckpt_name is not None
            and saved_base_ckpt != base_ckpt_name
        ):
            raise ValueError(
                f"Resume base checkpoint mismatch: saved '{saved_base_ckpt}' vs "
                f"current '{base_ckpt_name}'."
            )
        # Cast resumed adapter to configured training dtype (e.g. fp32 master weights)
        lora_params = jax.tree.map(lambda x: x.astype(lora_cfg.jnp_dtype), lora_params)
        opt_state = tx.init(lora_params)
        start_step = int(saved_state.get("step", 0))
        if saved_state.get("best_val_loss") is not None:
            best_val_loss = float(saved_state["best_val_loss"])
        if saved_state.get("best_step") is not None:
            best_step = int(saved_state["best_step"])
        prior_elapsed_sec = float(saved_state.get("elapsed_sec", 0.0))
        prior_frames_seen = int(saved_state.get("total_frames_seen", 0))
        if isinstance(saved_state.get("np_rng_state"), dict):
            restored_np_rng_state = saved_state["np_rng_state"]
        restored_opt = _load_opt_state_if_compatible(opt_npz, opt_state)
        if restored_opt is None:
            raise ValueError(
                f"Failed to restore compatible optimizer state from {opt_npz} during exact "
                f"--resume-from. Use --init-from-lora {adapter_path} for weight-only init."
            )
        opt_state = restored_opt
        logger.info(
            "Resumed LoRA training from %s at step %d (best_val_loss=%s).",
            adapter_path,
            start_step,
            best_val_loss,
        )
    elif init_from_lora is not None:
        init_path = Path(init_from_lora)
        if not init_path.is_file():
            raise FileNotFoundError(f"--init-from-lora file does not exist: {init_path}")
        lora_params, loaded_lora_cfg = load_lora_safetensors(init_path)
        if (
            loaded_lora_cfg.rank != lora_cfg.rank
            or loaded_lora_cfg.alpha != lora_cfg.alpha
            or loaded_lora_cfg.target_scope != lora_cfg.target_scope
        ):
            raise ValueError(
                f"Init adapter LoRA mismatch: loaded (rank={loaded_lora_cfg.rank}, "
                f"alpha={loaded_lora_cfg.alpha}, scope={loaded_lora_cfg.target_scope}) vs "
                f"config (rank={lora_cfg.rank}, alpha={lora_cfg.alpha}, "
                f"scope={lora_cfg.target_scope})."
            )
        lora_params = jax.tree.map(lambda x: x.astype(lora_cfg.jnp_dtype), lora_params)
        opt_state = tx.init(lora_params)
        logger.info(
            "Initialized step-0 LoRA weights from %s with fresh AdamW state.",
            init_path,
        )
    else:
        lora_params = init_lora_params(base_params, lora_cfg, k_lora_init)
        opt_state = tx.init(lora_params)

    lora_param_count = count_lora_parameters(lora_params)
    logger.info(
        "Initialized %d LoRA adapters (rank=%d, alpha=%.1f, scope=%s) = "
        "%s trainable params (%.2f MB in %s).",
        len(lora_params),
        lora_cfg.rank,
        lora_cfg.alpha,
        lora_cfg.target_scope,
        f"{lora_param_count:,}",
        lora_param_count * jnp.dtype(lora_cfg.jnp_dtype).itemsize / (1024 * 1024),
        lora_cfg.dtype,
    )

    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        resolved_out_dir / "config_resolved.json",
        {
            "micro": micro,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "lora_param_count": lora_param_count,
            "num_train_shards": len(train_shards),
            "num_val_shards": len(val_shards),
            "config": asdict(cfg),
        },
    )

    # 4. Build JIT-compiled train_step (with jax.lax.scan micro-batch grad accum) & eval_step
    grad_accum = cfg.loop.grad_accum_steps
    use_dropout = cfg.loop.dropout_enabled
    corrupt_prob = cfg.loop.decoder_token_dropout_prob
    corrupt_mode = cfg.loop.decoder_corruption_mode
    mask_invalid_logits = cfg.loop.mask_invalid_codebook_logits
    use_remat = cfg.loop.remat
    dad_alpha = cfg.loop.dad_alpha
    eval_dad_alpha = (
        cfg.loop.eval_dad_alpha if cfg.loop.eval_dad_alpha is not None else dad_alpha
    )

    def _micro_loss_fn(
        lp: dict[str, LoRAPair],
        bp: Mapping[str, Any],
        src_b: jax.Array,
        tgt_b: jax.Array,
        mask_b: jax.Array,
        micro_rng: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        k_drop, k_corrupt = jax.random.split(micro_rng)
        rngs: dict[str, jax.Array] = {}
        if use_dropout:
            rngs["dropout"] = k_drop
        if corrupt_prob > 0.0:
            rngs["corrupt"] = k_corrupt
        out = teacher_forced_forward(
            model,
            bp,
            src_b,
            tgt_b,
            training=use_dropout,
            rngs=rngs or None,
            lora_params=lp,
            lora_cfg=lora_cfg,
            valid_mask=mask_b,
            decoder_token_dropout_prob=corrupt_prob,
            decoder_corruption_mode=corrupt_mode,
            mask_invalid_codebook_logits=mask_invalid_logits,
            remat=use_remat,
            dad_alpha=dad_alpha,
        )
        return out.loss, out.per_rvq_loss

    value_and_grad_micro = jax.value_and_grad(_micro_loss_fn, argnums=0, has_aux=True)

    @jax.jit
    def jit_train_step(
        lp: dict[str, LoRAPair],
        o_state: optax.OptState,
        bp: Mapping[str, Any],
        src_micro: jax.Array,
        tgt_micro: jax.Array,
        mask_micro: jax.Array,
        step_rng: jax.Array,
    ) -> tuple[dict[str, LoRAPair], optax.OptState, dict[str, jax.Array]]:
        micro_rngs = jax.random.split(step_rng, grad_accum)
        zero_grads = jax.tree.map(jnp.zeros_like, lp)
        init_carry = (
            zero_grads,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.zeros((12,), dtype=jnp.float32),
        )

        def scan_body(carry, xs):
            grads_acc, loss_acc, rvq_acc = carry
            src_b, tgt_b, mask_b, m_rng = xs
            (loss_i, rvq_i), grads_i = value_and_grad_micro(lp, bp, src_b, tgt_b, mask_b, m_rng)
            grads_acc = jax.tree.map(lambda a, b: a + b, grads_acc, grads_i)
            return (grads_acc, loss_acc + loss_i, rvq_acc + rvq_i), None

        (grads_sum, loss_sum, rvq_sum), _ = jax.lax.scan(
            scan_body,
            init_carry,
            (src_micro, tgt_micro, mask_micro, micro_rngs),
        )
        inv_k = jnp.asarray(1.0 / float(grad_accum), dtype=jnp.float32)
        grads = jax.tree.map(lambda g: g * inv_k.astype(g.dtype), grads_sum)
        mean_loss = loss_sum * inv_k
        mean_rvq = rvq_sum * inv_k
        grad_norm = optax.tree.norm(grads)

        updates, new_o_state = tx.update(grads, o_state, lp)
        new_lp = optax.apply_updates(lp, updates)
        metrics = {
            "loss": mean_loss,
            "coarse_loss": jnp.mean(mean_rvq[:4]),
            "fine_loss": jnp.mean(mean_rvq[4:]),
            "per_rvq_loss": mean_rvq,
            "grad_norm": grad_norm,
        }
        return new_lp, new_o_state, metrics

    @jax.jit
    def jit_eval_step(
        lp: dict[str, LoRAPair],
        bp: Mapping[str, Any],
        src_b: jax.Array,
        tgt_b: jax.Array,
        mask_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        out = teacher_forced_forward(
            model,
            bp,
            src_b,
            tgt_b,
            training=False,
            lora_params=lp,
            lora_cfg=lora_cfg,
            valid_mask=mask_b,
            mask_invalid_codebook_logits=mask_invalid_logits,
            remat=False,
            dad_alpha=eval_dad_alpha,
        )
        return out.loss, out.per_rvq_loss

    def _run_validation(
        lp: dict[str, LoRAPair],
    ) -> tuple[float, float, float, list[float]] | None:
        if not eval_batches:
            return None
        losses = []
        rvqs = []
        for eb in eval_batches:
            l_val, r_val = jit_eval_step(
                lp,
                base_params,
                jnp.asarray(eb.source_tokens, dtype=jnp.int32),
                jnp.asarray(eb.target_unique_tokens, dtype=jnp.int32),
                jnp.asarray(eb.valid_mask, dtype=jnp.bool_),
            )
            losses.append(float(jax.device_get(l_val)))
            rvqs.append(np.asarray(jax.device_get(r_val), dtype=np.float32))
        mean_rvq = np.mean(np.stack(rvqs, axis=0), axis=0)
        return (
            float(np.mean(losses)),
            float(np.mean(mean_rvq[:4])),
            float(np.mean(mean_rvq[4:])),
            [round(float(x), 5) for x in mean_rvq],
        )

    # 5. Main training loop
    np_rng = np.random.default_rng(cfg.loop.seed + 13)
    if restored_np_rng_state is not None:
        np_rng.bit_generator.state = dict(restored_np_rng_state)
    elif start_step > 0:
        np_rng = np.random.default_rng(cfg.loop.seed + start_step * 97 + 13)
    t_run_start = time.perf_counter()
    total_frames_seen = prior_frames_seen
    initial_loss: float | None = None
    final_loss: float | None = None
    loss_history: list[tuple[int, float]] = []
    latest_adapter_path: Path | None = None
    best_adapter_path: Path | None = (
        ckpt_dir / "lora_best.safetensors"
        if (ckpt_dir / "lora_best.safetensors").exists()
        else None
    )

    def _save_checkpoint(step_num: int, *, is_best: bool = False) -> Path:
        nonlocal latest_adapter_path, best_adapter_path, best_step
        step_path = ckpt_dir / f"lora_step_{step_num:06d}.safetensors"
        save_lora_safetensors(lora_params, lora_cfg, step_path)
        latest_path = ckpt_dir / "lora_latest.safetensors"
        save_lora_safetensors(lora_params, lora_cfg, latest_path)
        _save_opt_state_atomic(opt_state, ckpt_dir / "opt_state_latest.npz")
        if is_best:
            best_path = ckpt_dir / "lora_best.safetensors"
            save_lora_safetensors(lora_params, lora_cfg, best_path)
            best_adapter_path = best_path
            best_step = step_num
        elapsed_now = prior_elapsed_sec + (time.perf_counter() - t_run_start)
        _write_json_atomic(
            ckpt_dir / "train_state.json",
            {
                "step": step_num,
                "max_steps": cfg.loop.max_steps,
                "best_val_loss": best_val_loss,
                "best_step": best_step,
                "elapsed_sec": round(elapsed_now, 3),
                "total_frames_seen": total_frames_seen,
                "total_audio_sec_seen": round(total_frames_seen / float(FRAME_RATE_HZ), 3),
                "latest_adapter": step_path.name,
                "base_checkpoint_name": base_ckpt_name,
                "np_rng_state": np_rng.bit_generator.state,
            },
        )
        latest_adapter_path = step_path
        return step_path

    if start_step >= cfg.loop.max_steps:
        logger.info(
            "Checkpoint already at step %d >= max_steps %d; nothing to do.",
            start_step,
            cfg.loop.max_steps,
        )
        return TrainResult(
            dry_run=False,
            micro=micro,
            start_step=start_step,
            final_step=start_step,
            initial_loss=None,
            final_loss=None,
            best_val_loss=best_val_loss,
            lora_param_count=lora_param_count,
            num_train_shards=len(train_shards),
            num_val_shards=len(val_shards),
            latest_adapter_path=ckpt_dir / "lora_latest.safetensors",
            best_adapter_path=best_adapter_path,
            metrics_path=metrics_path,
            elapsed_sec=0.0,
            total_audio_sec_seen=total_frames_seen / float(FRAME_RATE_HZ),
            loss_history=(),
        )

    # Step-0 validation anchor (exact frozen mrt3_base baseline on fixed val batches)
    if start_step == 0 and eval_batches:
        val0 = _run_validation(lora_params)
        if val0 is not None:
            v0_loss, v0_coarse, v0_fine, v0_per_rvq = val0
            _append_jsonl(
                metrics_path,
                {
                    "step": 0,
                    "val_loss": round(v0_loss, 5),
                    "val_coarse_loss": round(v0_coarse, 5),
                    "val_fine_loss": round(v0_fine, 5),
                    "val_per_rvq_loss": v0_per_rvq,
                    "dad_alpha": dad_alpha,
                    "eval_dad_alpha": eval_dad_alpha,
                },
            )
            logger.info(
                "step    0/%d (base anchor) | val=%.4f (coarse=%.4f fine=%.4f)",
                cfg.loop.max_steps,
                v0_loss,
                v0_coarse,
                v0_fine,
            )

    for step in range(start_step + 1, cfg.loop.max_steps + 1):
        t_step = time.perf_counter()
        src_np, tgt_np, mask_np = train_sampler.sample_micro_batches(
            np_rng,
            micro_batch_size=cfg.loop.micro_batch_size,
            grad_accum_steps=grad_accum,
        )
        step_rng = jax.random.fold_in(k_train_base, step)
        lora_params, opt_state, step_metrics = jit_train_step(
            lora_params,
            opt_state,
            base_params,
            jnp.asarray(src_np, dtype=jnp.int32),
            jnp.asarray(tgt_np, dtype=jnp.int32),
            jnp.asarray(mask_np, dtype=jnp.bool_),
            step_rng,
        )
        loss_val = float(jax.device_get(step_metrics["loss"]))
        coarse_val = float(jax.device_get(step_metrics["coarse_loss"]))
        fine_val = float(jax.device_get(step_metrics["fine_loss"]))
        per_rvq_val = [
            round(float(x), 5)
            for x in np.asarray(jax.device_get(step_metrics["per_rvq_loss"]), dtype=np.float32)
        ]
        gnorm_val = float(jax.device_get(step_metrics["grad_norm"]))
        step_sec = time.perf_counter() - t_step

        assert np.isfinite(loss_val) and np.isfinite(gnorm_val), (
            f"Non-finite training metric at step {step}: loss={loss_val}, grad_norm={gnorm_val}"
        )

        if initial_loss is None:
            initial_loss = loss_val
        final_loss = loss_val
        loss_history.append((step, loss_val))
        step_valid_frames = int(np.sum(mask_np))
        total_frames_seen += step_valid_frames

        lr_val = float(lr_schedule(step - 1))
        val_loss_val: float | None = None
        val_coarse_val: float | None = None
        val_fine_val: float | None = None
        val_per_rvq_val: list[float] | None = None
        is_new_best = False

        should_eval = bool(eval_batches) and (
            step % cfg.loop.eval_every == 0 or step == cfg.loop.max_steps
        )
        if should_eval:
            val_res = _run_validation(lora_params)
            if val_res is not None:
                val_loss_val, val_coarse_val, val_fine_val, val_per_rvq_val = val_res
                if best_val_loss is None or val_loss_val < best_val_loss:
                    best_val_loss = val_loss_val
                    is_new_best = True

        should_log = (
            step == start_step + 1
            or step % cfg.loop.log_every == 0
            or should_eval
            or step == cfg.loop.max_steps
        )
        if should_log:
            elapsed_now = prior_elapsed_sec + (time.perf_counter() - t_run_start)
            fps = step_valid_frames / max(step_sec, 1e-6)
            record: dict[str, Any] = {
                "step": step,
                "lr": lr_val,
                "loss": round(loss_val, 5),
                "coarse_loss": round(coarse_val, 5),
                "fine_loss": round(fine_val, 5),
                "per_rvq_loss": per_rvq_val,
                "grad_norm": round(gnorm_val, 5),
                "step_sec": round(step_sec, 4),
                "frames_per_sec": round(fps, 1),
                "elapsed_sec": round(elapsed_now, 2),
                "audio_min_seen": round(total_frames_seen / (FRAME_RATE_HZ * 60.0), 3),
            }
            if val_loss_val is not None:
                record["val_loss"] = round(val_loss_val, 5)
                record["val_coarse_loss"] = round(val_coarse_val or 0.0, 5)
                record["val_fine_loss"] = round(val_fine_val or 0.0, 5)
                if val_per_rvq_val is not None:
                    record["val_per_rvq_loss"] = val_per_rvq_val
            _append_jsonl(metrics_path, record)

            val_str = f" | val={val_loss_val:.4f}" if val_loss_val is not None else ""
            logger.info(
                "step %4d/%d | loss=%.4f (coarse=%.4f fine=%.4f) | gnorm=%.3f | lr=%.2e | "
                "%.2fs/step (%.0f fr/s)%s",
                step,
                cfg.loop.max_steps,
                loss_val,
                coarse_val,
                fine_val,
                gnorm_val,
                lr_val,
                step_sec,
                fps,
                val_str,
            )

        should_save = (
            step % cfg.loop.save_every == 0 or step == cfg.loop.max_steps or is_new_best
        )
        if should_save:
            saved_path = _save_checkpoint(step, is_best=is_new_best)
            logger.info("Saved LoRA checkpoint: %s (best=%s)", saved_path, is_new_best)

    total_elapsed = time.perf_counter() - t_run_start
    total_audio_sec = total_frames_seen / float(FRAME_RATE_HZ)
    logger.info(
        "Training complete: steps=%d->%d | init_loss=%s -> final_loss=%s | best_val=%s | "
        "audio_seen=%.2f min | run_elapsed=%.2fs",
        start_step,
        cfg.loop.max_steps,
        f"{initial_loss:.4f}" if initial_loss is not None else "n/a",
        f"{final_loss:.4f}" if final_loss is not None else "n/a",
        f"{best_val_loss:.4f}" if best_val_loss is not None else "n/a",
        total_audio_sec / 60.0,
        total_elapsed,
    )
    return TrainResult(
        dry_run=False,
        micro=micro,
        start_step=start_step,
        final_step=cfg.loop.max_steps,
        initial_loss=initial_loss,
        final_loss=final_loss,
        best_val_loss=best_val_loss,
        lora_param_count=lora_param_count,
        num_train_shards=len(train_shards),
        num_val_shards=len(val_shards),
        latest_adapter_path=latest_adapter_path,
        best_adapter_path=best_adapter_path,
        metrics_path=metrics_path,
        elapsed_sec=total_elapsed,
        total_audio_sec_seen=total_audio_sec,
        loss_history=tuple(loss_history),
    )
