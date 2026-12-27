"""Milestone 3 unit tests for Gate 4 `.mlxfn` export helper and HTML A/B ear-eval player."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.flax as safetensors_flax
import safetensors.numpy as safetensors_np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, verify_stems_on_disk, write_pcm_48k
from mrt3_goose.export.batch_eval import (
    EvalModelSpec,
    EvalRenderSettings,
    mix_guitar_and_accomp,
    run_batch_eval,
)
from mrt3_goose.export.merge_export import (
    inspect_reference_export_signature,
    merge_and_export_mlxfn,
    resolve_export_signature,
)
from mrt3_goose.tokenize.alignment import FRAME_SAMPLES
from mrt3_goose.train.forward import build_a2a_encoder_decoder, init_a2a_params
from mrt3_goose.train.lora import LoRAConfig, init_lora_params, save_lora_safetensors


def _write_mock_state_safetensors(path: Path, metadata: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_np.save_file(
        {"state_0": np.zeros((1, 4), dtype=np.float32)},
        str(path),
        metadata=metadata,
    )
    return path


def test_inspect_and_resolve_export_signature_from_reference_metadata(tmp_path: Path) -> None:
    ref_dir = tmp_path / "models" / "mrt3_base"
    _write_mock_state_safetensors(
        ref_dir / "mrt3_base_state.safetensors",
        metadata={
            "signature_num_float_scales": "3",
            "signature_cond_size": "21",
            "signature_num_negative_inputs": "0",
            "signature_has_dad_alpha": "true",
            "signature_logit_guidance": "true",
            "output_tokens": "false",
        },
    )

    sig = inspect_reference_export_signature(ref_dir)
    assert sig.num_cfgs == 0
    assert sig.dad_alpha is True
    assert sig.logit_guidance is True
    assert sig.output_tokens is False
    assert sig.num_float_scales == 3
    assert sig.cond_size == 21

    # Explicit overrides take precedence
    overridden = resolve_export_signature(
        reference_model_dir=ref_dir,
        dad_alpha=False,
        logit_guidance=False,
        num_cfgs=2,
    )
    assert overridden.num_cfgs == 2
    assert overridden.dad_alpha is False
    assert overridden.logit_guidance is False

    # Invalid combination (logit_guidance=True with num_cfgs > 0) fails loudly
    with pytest.raises(ValueError, match="requires num_cfgs=0"):
        resolve_export_signature(reference_model_dir=ref_dir, num_cfgs=1)

    # Missing reference dir falls back cleanly to distilled A2A defaults
    fallback = resolve_export_signature(reference_model_dir=tmp_path / "does_not_exist")
    assert fallback.num_cfgs == 0
    assert fallback.dad_alpha is True
    assert fallback.logit_guidance is False


def test_merge_and_export_mlxfn_mirrors_signature_and_defaults_to_8bit(tmp_path: Path) -> None:
    # Build micro mrt3_base.safetensors + non-zero LoRA adapter
    model = build_a2a_encoder_decoder(micro=True, compute_dtype=jnp.float32)
    df_params = init_a2a_params(model, jax.random.PRNGKey(900))
    flat_base = {
        "params/depthformer/" + "/".join(k[1:]): v
        for k, v in flaxtu.flatten_dict(df_params).items()
    }
    base_ckpt = tmp_path / "mrt3_base.safetensors"
    safetensors_flax.save_file(flat_base, str(base_ckpt))

    lora_cfg = LoRAConfig(rank=4, alpha=8.0, target_scope="temporal_decoder", dtype="float32")
    lora_zero = init_lora_params(df_params, lora_cfg, jax.random.PRNGKey(901))
    keys = jax.random.split(jax.random.PRNGKey(902), len(lora_zero))
    lora_trained = {
        k: {
            "A": pair["A"],
            "B": jax.random.normal(sk, pair["B"].shape, dtype=jnp.float32) * 0.05,
        }
        for (k, pair), sk in zip(lora_zero.items(), keys, strict=True)
    }
    adapter_path = tmp_path / "lora_step_000400.safetensors"
    save_lora_safetensors(lora_trained, lora_cfg, adapter_path)

    # Reference installed Hello A2A model directory
    ref_dir = tmp_path / "models" / "mrt3_base"
    _write_mock_state_safetensors(
        ref_dir / "mrt3_base_state.safetensors",
        metadata={
            "signature_num_float_scales": "3",
            "signature_cond_size": "21",
            "signature_num_negative_inputs": "0",
            "signature_has_dad_alpha": "true",
            "signature_logit_guidance": "true",
            "output_tokens": "false",
        },
    )

    out_models_dir = tmp_path / "exported_models"

    # 1. Dry-run validates adapter & mirrored signature without invoking exporter
    dry = merge_and_export_mlxfn(
        base_ckpt_path=base_ckpt,
        lora_adapter_path=adapter_path,
        output_name="mrt3_goose_test",
        output_dir=out_models_dir,
        reference_model_dir=ref_dir,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.bits == 8  # M5 Pro default
    assert dry.group_size == 64
    assert dry.signature.num_cfgs == 0
    assert dry.signature.dad_alpha is True
    assert dry.signature.logit_guidance is True
    assert not out_models_dir.exists()

    # 2. Full run with mock exporter verifying merged safetensors + mirrored flags
    captured_kwargs: dict[str, Any] = {}

    def _mock_exporter(**kwargs: Any) -> None:
        captured_kwargs.update(kwargs)
        ckpt_passed = Path(kwargs["checkpoint"])
        assert ckpt_passed.is_file()
        # Verify merged weights actually differ from base & preserve all keys
        merged = safetensors_flax.load_file(str(ckpt_passed))
        assert set(merged.keys()) == set(flat_base.keys())
        max_diff = max(
            float(np.max(np.abs(np.asarray(merged[k]) - np.asarray(flat_base[k]))))
            for k in flat_base
        )
        assert max_diff > 1e-4

        bundle = Path(kwargs["output_dir"]) / kwargs["output_name"]
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / f"{kwargs['output_name']}.mlxfn").write_bytes(b"MOCK_MLXFN")
        _write_mock_state_safetensors(
            bundle / f"{kwargs['output_name']}_state.safetensors",
            metadata={
                "signature_num_float_scales": "3",
                "signature_cond_size": "21",
                "signature_num_negative_inputs": str(kwargs["num_cfgs"]),
                "signature_has_dad_alpha": "true" if kwargs["dad_alpha"] else "false",
                "signature_logit_guidance": "true" if kwargs["logit_guidance"] else "false",
                "output_tokens": "true" if kwargs["output_tokens"] else "false",
            },
        )

    summary = merge_and_export_mlxfn(
        base_ckpt_path=base_ckpt,
        lora_adapter_path=adapter_path,
        output_name="mrt3_goose_test",
        output_dir=out_models_dir,
        reference_model_dir=ref_dir,
        exporter_fn=_mock_exporter,
    )
    assert summary.dry_run is False
    assert summary.bits == 8 and summary.group_size == 64
    assert summary.lora_strength == pytest.approx(1.0)
    assert summary.mlxfn_path.is_file()
    assert summary.state_path.is_file()
    assert summary.merge_summary is not None and summary.merge_summary["merged_tensors"] == 20
    assert captured_kwargs["model_name"] == "mrt3_base"
    assert captured_kwargs["bits"] == 8
    assert captured_kwargs["quantize_group_size"] == 64
    assert captured_kwargs["num_cfgs"] == 0
    assert captured_kwargs["dad_alpha"] is True
    assert captured_kwargs["logit_guidance"] is True
    # Temp merged checkpoint cleaned up when keep_merged_ckpt=False
    assert not Path(captured_kwargs["checkpoint"]).exists()

    # 3. Half-strength export scales merged delta by 0.5 and records lora_strength in summary
    half_summary = merge_and_export_mlxfn(
        base_ckpt_path=base_ckpt,
        lora_adapter_path=adapter_path,
        output_name="mrt3_goose_test_s050",
        lora_strength=0.5,
        output_dir=out_models_dir,
        reference_model_dir=ref_dir,
        exporter_fn=_mock_exporter,
    )
    assert half_summary.lora_strength == pytest.approx(0.5)
    assert half_summary.merge_summary is not None
    assert half_summary.merge_summary["max_abs_delta"] == pytest.approx(
        0.5 * summary.merge_summary["max_abs_delta"], rel=1e-5
    )

    # Non-unit strength without a LoRA adapter fails loudly
    with pytest.raises(ValueError, match="requires a LoRA adapter"):
        merge_and_export_mlxfn(
            base_ckpt_path=base_ckpt,
            lora_adapter_path=None,
            output_name="base_bad_strength",
            lora_strength=0.5,
            output_dir=out_models_dir,
            dry_run=True,
        )


class _MockA2ARenderer:
    """Fast mock renderer simulating MagentaRTA2AMlxfn's 1-frame (1920 sample) lag."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    def render(
        self,
        model: EvalModelSpec,
        guitar_48k_stereo: np.ndarray,
        *,
        role: str,
        settings: EvalRenderSettings,
    ) -> np.ndarray:
        del settings
        self.calls.append((model.mlxfn_name, role, int(guitar_48k_stereo.shape[0])))
        n_frames = max(1, guitar_48k_stereo.shape[0] // FRAME_SAMPLES - 1)
        n_out = n_frames * FRAME_SAMPLES
        t = np.arange(n_out, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        freq = 110.0 if model.mlxfn_name == "mrt3_base" else 146.83
        tone = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return np.stack([tone, tone], axis=1)


def test_batch_eval_renders_48k_mixes_resumes_and_generates_ab_html(tmp_path: Path) -> None:
    clips_in = tmp_path / "heldout_guitar"
    clips_in.mkdir()

    # Clip 1: canonical 48 kHz stereo WAV (1.0 s = 25 frames)
    rng = np.random.default_rng(50)
    g1 = (0.4 * rng.standard_normal((TARGET_SAMPLE_RATE, 2))).astype(np.float32)
    write_pcm_48k(clips_in / "goose_solo_01.wav", g1, subtype="PCM_24")

    # Clip 2: 44.1 kHz stereo WAV (tests VHQ soxr resampling to 48 kHz stereo without librosa)
    g2_44k = (0.3 * rng.standard_normal((44_100, 2))).astype(np.float32)
    sf.write(str(clips_in / "dry_strat_riff.wav"), g2_44k, 44_100, subtype="PCM_16")

    # Verify mix_guitar_and_accomp prevents digital clipping and supports exact frame delay
    loud = np.full((FRAME_SAMPLES * 10, 2), 0.9, dtype=np.float32)
    g_al, a_al, mix_al = mix_guitar_and_accomp(loud, loud[: FRAME_SAMPLES * 4])
    assert g_al.shape == a_al.shape == mix_al.shape == (FRAME_SAMPLES * 4, 2)
    assert float(np.max(np.abs(mix_al))) <= 0.9801

    # With 7-frame (280 ms) lead compensation, first 7*1920 accomp samples are zero-padded
    g_d, a_d, m_d = mix_guitar_and_accomp(
        loud, loud[: FRAME_SAMPLES * 9], accomp_delay_frames=7
    )
    assert g_d.shape == a_d.shape == m_d.shape == (FRAME_SAMPLES * 10, 2)
    assert float(np.max(np.abs(a_d[: 7 * FRAME_SAMPLES]))) == 0.0
    assert float(np.min(np.abs(a_d[7 * FRAME_SAMPLES :]))) > 0.8

    models = [
        EvalModelSpec(label="Base", mlxfn_name="mrt3_base"),
        EvalModelSpec(label="Goose LoRA s400", mlxfn_name="mrt3_goose_s400"),
    ]
    roles = ["bass+drums+other", "drums"]
    out_dir = tmp_path / "eval_out"

    # 1. Dry-run writes nothing
    dry_res, dry_html = run_batch_eval(
        guitar_inputs=[clips_in],
        models=models,
        roles=roles,
        out_dir=out_dir,
        dry_run=True,
    )
    assert dry_html is None
    assert len(dry_res) == 2 * 2 * 2  # 2 clips * 2 models * 2 roles
    assert all(r.status == "dry_run" for r in dry_res)

    # 2. Full render run
    renderer = _MockA2ARenderer()
    results, html_path = run_batch_eval(
        guitar_inputs=[clips_in],
        models=models,
        roles=roles,
        out_dir=out_dir,
        renderer=renderer,
    )
    assert html_path is not None and html_path.is_file()
    assert len(results) == 8
    assert all(r.status == "rendered" for r in results)
    assert len(renderer.calls) == 8

    # Verify all generated WAVs pass 48 kHz stereo sample-count parity
    for rec in results:
        ok, n_frames, reason = verify_stems_on_disk(
            {
                "guitar": out_dir / rec.guitar_wav_rel,
                "accomp": out_dir / rec.accomp_wav_rel,
                "mix": out_dir / rec.mix_wav_rel,
            },
            expected_sr=TARGET_SAMPLE_RATE,
        )
        assert ok, f"Eval WAV parity failed: {reason}"
        # With default 7-frame lead compensation, delayed accomp covers the full 25-frame guitar
        assert n_frames == rec.num_samples == 25 * FRAME_SAMPLES

    # Verify zero-dependency self-contained HTML A/B player
    html = html_path.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "Blind Mode" in html
    assert "goose_solo_01" in html and "dry_strat_riff" in html
    assert "Goose LoRA s400" in html and "bass+drums+other" in html

    # 3. Resumable re-run skips all rendered WAVs with ZERO renderer calls
    renderer2 = _MockA2ARenderer()
    resumed, _ = run_batch_eval(
        guitar_inputs=[clips_in],
        models=models,
        roles=roles,
        out_dir=out_dir,
        renderer=renderer2,
    )
    assert all(r.status == "skipped" for r in resumed)
    assert len(renderer2.calls) == 0


def test_export_cli_auto_prefixes_mrt3_unless_exact_name(tmp_path: Path, monkeypatch) -> None:
    """CLI auto-prepends `mrt3_` so Hello A2A never hides exported models."""
    from mrt3_goose.cli import export as export_cli

    seen_names: list[str] = []

    def _fake_merge(**kwargs: Any):
        seen_names.append(kwargs["output_name"])

        class _DummySig:
            num_cfgs = 0
            dad_alpha = True
            logit_guidance = True

        class _DummySummary:
            dry_run = True
            output_name = kwargs["output_name"]
            bits = 8
            group_size = 64
            lora_strength = 1.0
            signature = _DummySig()

        return _DummySummary()

    monkeypatch.setattr(export_cli, "merge_and_export_mlxfn", _fake_merge)
    fake_ckpt = tmp_path / "mrt3_base.safetensors"
    fake_ckpt.write_bytes(b"0")

    assert (
        export_cli.main(["--base-ckpt", str(fake_ckpt), "--output-name", "goose_demo", "--dry-run"])
        == 0
    )
    assert (
        export_cli.main(
            [
                "--base-ckpt",
                str(fake_ckpt),
                "--output-name",
                "goose_raw",
                "--exact-name",
                "--dry-run",
            ]
        )
        == 0
    )
    assert seen_names == ["mrt3_goose_demo", "goose_raw"]
