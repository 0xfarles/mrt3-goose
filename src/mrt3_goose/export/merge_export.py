"""LoRA merge + Hello A2A `.mlxfn` export helper (defaults to 8-bit for M5 Pro).

Wraps Milestone 2's `merge_lora_to_safetensors()` and upstream `magenta_rt.mlx.export.main()`
while mirroring Hello A2A's exact `*_state.safetensors` signature metadata (`num_cfgs`,
`dad_alpha`, `logit_guidance`, `output_tokens`) from an installed reference model directory
(e.g. `~/Documents/Magenta/magenta-rt-v3/models/mrt3_base`).
"""

from __future__ import annotations

import logging
import math
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mrt3_goose.train.lora import (
    load_lora_safetensors,
    merge_hybrid_lora_to_safetensors,
    merge_lora_to_safetensors,
    scaled_lora_config,
)

logger = logging.getLogger(__name__)

DEFAULT_EXPORT_BITS = 8  # MacBook Pro M5 Pro target; 4-bit g64 supported for base M5


@dataclass(frozen=True)
class ExportSignature:
    """Exported `.mlxfn` function signature flags matching Hello A2A's state metadata."""

    num_cfgs: int = 0
    dad_alpha: bool = True
    logit_guidance: bool = False
    output_tokens: bool = False
    num_float_scales: int = 3
    cond_size: int = 21
    source_state_path: str | None = None

    def __post_init__(self) -> None:
        if self.num_cfgs not in (0, 1, 2):
            raise ValueError(f"num_cfgs must be 0, 1, or 2; got {self.num_cfgs}.")
        if self.logit_guidance and self.num_cfgs != 0:
            raise ValueError(
                "logit_guidance=True requires num_cfgs=0 (CFG-conditioned distilled model)."
            )


@dataclass(frozen=True)
class ExportSummary:
    """Result returned by `merge_and_export_mlxfn`."""

    dry_run: bool
    output_name: str
    output_dir: Path
    mlxfn_path: Path
    state_path: Path
    bits: int
    group_size: int
    lora_strength: float
    signature: ExportSignature
    merge_summary: dict[str, Any] | None
    merged_ckpt_path: Path | None
    elapsed_sec: float


def _find_state_safetensors(reference_path: Path) -> Path | None:
    ref = Path(reference_path)
    if not ref.exists():
        return None
    if ref.is_file():
        return ref if ref.name.endswith("_state.safetensors") else None
    preferred = ref / f"{ref.name}_state.safetensors"
    if preferred.is_file():
        return preferred
    matches = sorted(ref.glob("*_state.safetensors"))
    return matches[0] if matches else None


def inspect_reference_export_signature(reference_model_dir: Path) -> ExportSignature:
    """Read Hello A2A signature metadata from a reference `*_state.safetensors` file."""
    from safetensors import safe_open

    state_path = _find_state_safetensors(reference_model_dir)
    if state_path is None:
        raise FileNotFoundError(
            f"No *_state.safetensors found in reference model path: {reference_model_dir}"
        )

    with safe_open(str(state_path), framework="numpy") as fh:
        meta = fh.metadata() or {}

    def _parse_bool(key: str, default: bool = False) -> bool:
        val = meta.get(key)
        if val is None:
            return default
        return str(val).strip().lower() == "true"

    num_cfgs = int(meta.get("signature_num_negative_inputs", "0"))
    dad_alpha = _parse_bool("signature_has_dad_alpha", False)
    logit_guidance = _parse_bool("signature_logit_guidance", False)
    output_tokens = _parse_bool("output_tokens", False)
    num_float_scales = int(meta.get("signature_num_float_scales", "3"))
    cond_size = int(meta.get("signature_cond_size", "21"))

    return ExportSignature(
        num_cfgs=num_cfgs,
        dad_alpha=dad_alpha,
        logit_guidance=logit_guidance,
        output_tokens=output_tokens,
        num_float_scales=num_float_scales,
        cond_size=cond_size,
        source_state_path=str(state_path),
    )


def resolve_export_signature(
    *,
    reference_model_dir: Path | None = None,
    num_cfgs: int | None = None,
    dad_alpha: bool | None = None,
    logit_guidance: bool | None = None,
    output_tokens: bool | None = None,
) -> ExportSignature:
    """Resolve export flags by mirroring a reference model directory plus explicit overrides."""
    if reference_model_dir is not None and _find_state_safetensors(reference_model_dir) is not None:
        base_sig = inspect_reference_export_signature(reference_model_dir)
        logger.info(
            "Mirrored Hello A2A signature from %s: num_cfgs=%d, dad_alpha=%s, "
            "logit_guidance=%s, output_tokens=%s",
            base_sig.source_state_path,
            base_sig.num_cfgs,
            base_sig.dad_alpha,
            base_sig.logit_guidance,
            base_sig.output_tokens,
        )
    else:
        if reference_model_dir is not None:
            logger.info(
                "Reference model dir %s not found; using default MRT3 A2A signature "
                "(num_cfgs=0, dad_alpha=True, logit_guidance=False).",
                reference_model_dir,
            )
        base_sig = ExportSignature(
            num_cfgs=0,
            dad_alpha=True,
            logit_guidance=False,
            output_tokens=False,
        )

    eff_num_cfgs = base_sig.num_cfgs if num_cfgs is None else int(num_cfgs)
    eff_dad_alpha = base_sig.dad_alpha if dad_alpha is None else bool(dad_alpha)
    eff_logit_guidance = (
        base_sig.logit_guidance if logit_guidance is None else bool(logit_guidance)
    )
    eff_output_tokens = (
        base_sig.output_tokens if output_tokens is None else bool(output_tokens)
    )
    return ExportSignature(
        num_cfgs=eff_num_cfgs,
        dad_alpha=eff_dad_alpha,
        logit_guidance=eff_logit_guidance,
        output_tokens=eff_output_tokens,
        num_float_scales=base_sig.num_float_scales,
        cond_size=base_sig.cond_size,
        source_state_path=base_sig.source_state_path,
    )


def _default_models_dir(magenta_home: Path | None = None) -> Path:
    if magenta_home is not None:
        return Path(magenta_home) / "models"
    from magenta_rt import paths as mrt_paths

    return Path(mrt_paths.models_dir())


def merge_and_export_mlxfn(
    *,
    base_ckpt_path: Path,
    lora_adapter_path: Path | None,
    output_name: str,
    lora_strength: float = 1.0,
    lora_late_adapter_path: Path | None = None,
    lambda_attn: float | None = None,
    lambda_ffn: float | None = None,
    output_dir: Path | None = None,
    magenta_home: Path | None = None,
    model_name: str = "mrt3_base",
    bits: int = DEFAULT_EXPORT_BITS,
    group_size: int | None = None,
    reference_model_dir: Path | None = None,
    num_cfgs: int | None = None,
    dad_alpha: bool | None = None,
    logit_guidance: bool | None = None,
    output_tokens: bool | None = None,
    merged_ckpt_path: Path | None = None,
    keep_merged_ckpt: bool = False,
    dry_run: bool = False,
    exporter_fn: Callable[..., Any] | None = None,
) -> ExportSummary:
    """Merge a trained LoRA adapter into `mrt3_base.safetensors` and export Hello A2A `.mlxfn`.

    Defaults to **8-bit (`group_size=64`)** for MacBook Pro M5 Pro (`bits=4, group_size=64`
    is also supported for base M5 per AGENTS.md Gate 4).
    """
    if not output_name or not output_name.strip():
        raise ValueError("output_name cannot be empty.")
    if not output_name.startswith("mrt3_"):
        logger.warning(
            "output_name='%s' does not start with 'mrt3_'; Hello A2A hides folders without "
            "the 'mrt3_' prefix in its model picker.",
            output_name,
        )
    if bits not in (2, 3, 4, 5, 6, 8, 16, 32):
        raise ValueError(f"Unsupported quantization bits={bits}.")
    strength_val = float(lora_strength)
    if not math.isfinite(strength_val) or not (0.0 < strength_val <= 2.0):
        raise ValueError(
            f"lora_strength must be a finite float in (0, 2], got {lora_strength!r}."
        )
    if lora_adapter_path is None and strength_val != 1.0:
        raise ValueError(
            f"lora_strength={strength_val} requires a LoRA adapter (--lora), but none was given."
        )
    resolved_group_size = (
        int(group_size) if group_size is not None else (32 if bits == 4 else 64)
    )

    base_ckpt_path = Path(base_ckpt_path)
    if not base_ckpt_path.is_file():
        raise FileNotFoundError(
            f"Base checkpoint not found: {base_ckpt_path}\n"
            "Download it once locally via: uv run mrt checkpoints download mrt3_base --a2a"
        )
    if lora_adapter_path is not None:
        lora_adapter_path = Path(lora_adapter_path)
        if not lora_adapter_path.is_file():
            raise FileNotFoundError(f"LoRA adapter not found: {lora_adapter_path}")
    if lora_late_adapter_path is not None:
        if lora_adapter_path is None:
            raise ValueError("--lora-late requires --lora (early adapter) to be specified.")
        lora_late_adapter_path = Path(lora_late_adapter_path)
        if not lora_late_adapter_path.is_file():
            raise FileNotFoundError(f"Late LoRA adapter not found: {lora_late_adapter_path}")
    elif lambda_attn is not None or lambda_ffn is not None:
        raise ValueError("lambda_attn / lambda_ffn require lora_late_adapter_path (--lora-late).")
    eff_lam_attn = 0.5 if lambda_attn is None else float(lambda_attn)
    eff_lam_ffn = 0.5 if lambda_ffn is None else float(lambda_ffn)

    resolved_out_dir = (
        Path(output_dir) if output_dir is not None else _default_models_dir(magenta_home)
    )
    resolved_ref_dir = (
        Path(reference_model_dir)
        if reference_model_dir is not None
        else _default_models_dir(magenta_home) / model_name
    )
    sig = resolve_export_signature(
        reference_model_dir=resolved_ref_dir,
        num_cfgs=num_cfgs,
        dad_alpha=dad_alpha,
        logit_guidance=logit_guidance,
        output_tokens=output_tokens,
    )

    export_bundle_dir = resolved_out_dir / output_name
    mlxfn_path = export_bundle_dir / f"{output_name}.mlxfn"
    state_path = export_bundle_dir / f"{output_name}_state.safetensors"

    logger.info(
        "Export plan: name=%s | bits=%d (group_size=%d) | lora_strength=%.2f | num_cfgs=%d | "
        "dad_alpha=%s | logit_guidance=%s | out=%s",
        output_name,
        bits,
        resolved_group_size,
        strength_val,
        sig.num_cfgs,
        sig.dad_alpha,
        sig.logit_guidance,
        export_bundle_dir,
    )

    if dry_run:
        if lora_adapter_path is not None:
            lora_params, lora_cfg = load_lora_safetensors(lora_adapter_path)
            eff_cfg = scaled_lora_config(lora_cfg, strength_val)
            if lora_late_adapter_path is not None:
                late_params, late_cfg = load_lora_safetensors(lora_late_adapter_path)
                if set(lora_params.keys()) != set(late_params.keys()):
                    raise ValueError("Early/late LoRA key sets do not match.")
                logger.info(
                    "Dry-run validated hybrid LoRA %s -> %s (%d tensors, lambda_attn=%.2f, "
                    "lambda_ffn=%.2f, late_rank=%d).",
                    lora_adapter_path,
                    lora_late_adapter_path,
                    len(lora_params),
                    eff_lam_attn,
                    eff_lam_ffn,
                    late_cfg.rank,
                )
            else:
                logger.info(
                    "Dry-run validated LoRA adapter %s (%d target tensors, rank=%d, alpha=%.2f "
                    "at strength=%.2f).",
                    lora_adapter_path,
                    len(lora_params),
                    eff_cfg.rank,
                    eff_cfg.alpha,
                    strength_val,
                )
        return ExportSummary(
            dry_run=True,
            output_name=output_name,
            output_dir=resolved_out_dir,
            mlxfn_path=mlxfn_path,
            state_path=state_path,
            bits=bits,
            group_size=resolved_group_size,
            lora_strength=strength_val,
            signature=sig,
            merge_summary=None,
            merged_ckpt_path=merged_ckpt_path,
            elapsed_sec=0.0,
        )

    t0 = time.perf_counter()
    if magenta_home is not None:
        from magenta_rt import paths as mrt_paths

        mrt_paths.set_magenta_home(magenta_home)

    if exporter_fn is None:
        from magenta_rt.mlx import export as mlx_export

        exporter_fn = mlx_export.main

    merge_summary: dict[str, Any] | None = None
    kept_ckpt: Path | None = None

    with tempfile.TemporaryDirectory(prefix="mrt3_merge_") as tmp_dir:
        if lora_adapter_path is not None:
            lora_params, lora_cfg = load_lora_safetensors(lora_adapter_path)
            eff_cfg = scaled_lora_config(lora_cfg, strength_val)
            if merged_ckpt_path is not None:
                staging_ckpt = Path(merged_ckpt_path)
                kept_ckpt = staging_ckpt
            elif keep_merged_ckpt:
                staging_ckpt = resolved_out_dir / f"{output_name}_merged.safetensors"
                kept_ckpt = staging_ckpt
            else:
                staging_ckpt = Path(tmp_dir) / f"{output_name}_merged.safetensors"

            if lora_late_adapter_path is not None:
                late_params, late_cfg = load_lora_safetensors(lora_late_adapter_path)
                eff_late_cfg = scaled_lora_config(late_cfg, strength_val)
                logger.info(
                    "Merging hybrid LoRA (%s -> %s, lambda_attn=%.2f, lambda_ffn=%.2f, "
                    "strength=%.2f) into %s -> %s",
                    lora_adapter_path,
                    lora_late_adapter_path,
                    eff_lam_attn,
                    eff_lam_ffn,
                    strength_val,
                    base_ckpt_path,
                    staging_ckpt,
                )
                merge_summary = merge_hybrid_lora_to_safetensors(
                    base_ckpt_path=base_ckpt_path,
                    early_params=lora_params,
                    early_cfg=eff_cfg,
                    late_params=late_params,
                    late_cfg=eff_late_cfg,
                    out_ckpt_path=staging_ckpt,
                    lambda_attn=eff_lam_attn,
                    lambda_ffn=eff_lam_ffn,
                )
            else:
                logger.info(
                    "Merging LoRA adapter %s (rank=%d, alpha=%.2f, strength=%.2f) into %s -> %s",
                    lora_adapter_path,
                    eff_cfg.rank,
                    eff_cfg.alpha,
                    strength_val,
                    base_ckpt_path,
                    staging_ckpt,
                )
                merge_summary = merge_lora_to_safetensors(
                    base_ckpt_path=base_ckpt_path,
                    lora_params=lora_params,
                    cfg=eff_cfg,
                    out_ckpt_path=staging_ckpt,
                )
            logger.info(
                "Merged %d/%d tensors (max_abs_delta=%.4e).",
                merge_summary["merged_tensors"],
                merge_summary["total_tensors"],
                merge_summary["max_abs_delta"],
            )
            ckpt_for_export = staging_ckpt
        else:
            ckpt_for_export = base_ckpt_path

        resolved_out_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Running MLX export -> %s", export_bundle_dir)
        exporter_fn(
            restore=True,
            model_name=model_name,
            bits=bits if bits < 32 else None,
            quantize_group_size=resolved_group_size if bits < 32 else None,
            num_cfgs=sig.num_cfgs,
            output_name=output_name,
            output_dir=str(resolved_out_dir),
            checkpoint=str(ckpt_for_export),
            output_tokens=sig.output_tokens,
            dad_alpha=sig.dad_alpha,
            logit_guidance=sig.logit_guidance,
        )

    assert mlxfn_path.is_file(), f"Export did not produce expected .mlxfn file: {mlxfn_path}"
    assert state_path.is_file(), f"Export did not produce expected state file: {state_path}"

    # Verify exported signature metadata matches requested signature
    exported_sig = inspect_reference_export_signature(export_bundle_dir)
    assert exported_sig.num_cfgs == sig.num_cfgs, (
        f"Exported num_cfgs={exported_sig.num_cfgs} != expected {sig.num_cfgs}"
    )
    assert exported_sig.dad_alpha == sig.dad_alpha, (
        f"Exported dad_alpha={exported_sig.dad_alpha} != expected {sig.dad_alpha}"
    )
    assert exported_sig.logit_guidance == sig.logit_guidance, (
        f"Exported logit_guidance={exported_sig.logit_guidance} != expected {sig.logit_guidance}"
    )

    elapsed = time.perf_counter() - t0
    logger.info(
        "Exported Hello A2A model '%s' in %.2fs -> %s",
        output_name,
        elapsed,
        export_bundle_dir,
    )
    return ExportSummary(
        dry_run=False,
        output_name=output_name,
        output_dir=resolved_out_dir,
        mlxfn_path=mlxfn_path,
        state_path=state_path,
        bits=bits,
        group_size=resolved_group_size,
        lora_strength=strength_val,
        signature=exported_sig,
        merge_summary=merge_summary,
        merged_ckpt_path=kept_ckpt,
        elapsed_sec=elapsed,
    )
