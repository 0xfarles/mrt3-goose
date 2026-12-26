"""Gate 1 tests for demix config, Rule 3.6-compliant ensembling, dry-run, and resumability."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_strict_48k_stereo, rms_dbfs
from mrt3_goose.config import Stage2Config, load_demix_config
from mrt3_goose.demix.ensemble import combine_avg_fft, combine_min_fft, sum_keys_stems
from mrt3_goose.demix.pipeline import demix_batch, demix_single_track
from mrt3_goose.demix.registry import validate_checkpoints
from mrt3_goose.demix.separator import parse_stem_label_from_path
from tests.conftest import make_harmonic_stereo, make_synthetic_guitar_and_keys


class _MockSeparatorBackend:
    """Fast deterministic file-based backend simulating 44.1 kHz separation & sample drift."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.resolved_device = "cpu"

    def separate_file(
        self,
        audio_path: Path,
        model_filename: str,
        output_dir: Path,
    ) -> dict[str, Path]:
        self.calls.append((audio_path.name, model_filename))
        output_dir.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        # Simulate slight RoFormer/VR trailing sample trim & pad to verify parity handling
        trimmed = audio[:-23] if len(audio) > 50 else audio
        padded = np.vstack([audio, np.zeros((11, 2), dtype=np.float32)])

        def _dump(stem_tag: str, arr: np.ndarray) -> Path:
            p = output_dir / f"{audio_path.stem}_({stem_tag})_mock.wav"
            sf.write(str(p), arr, sr, subtype="PCM_24")
            return p

        if "317" in model_filename:  # Stage 1a vocals/instrumental
            return {
                "vocals": _dump("Vocals", trimmed * 0.01),
                "instrumental": _dump("Instrumental", padded),
            }
        if "htdemucs_ft" in model_filename:  # Stage 1b drums/bass/other
            return {
                "drums": _dump("Drums", trimmed * 0.2),
                "bass": _dump("Bass", audio * 0.2),
                "other": _dump("Other", padded * 0.6),
                "vocals": _dump("Vocals", audio * 0.0),
            }
        if "dereverb" in model_filename:
            return {
                "noreverb": _dump("No Reverb", trimmed),
                "reverb": _dump("Reverb", audio * 0.05),
            }
        # Stage 2 6-stem models (BS-Roformer-SW / htdemucs_6s)
        return {
            "guitar": _dump("Guitar", trimmed * 0.5),
            "piano": _dump("Piano", audio * 0.25),
            "other": _dump("Other", padded * 0.25),
            "drums": _dump("Drums", audio * 0.0),
            "bass": _dump("Bass", audio * 0.0),
            "vocals": _dump("Vocals", audio * 0.0),
        }


def test_default_demix_config_and_rule36_guard() -> None:
    cfg = load_demix_config()
    assert cfg.target_sample_rate == TARGET_SAMPLE_RATE
    std = cfg.get_profile("standard")
    strict = cfg.get_profile("strict")
    clean_g = cfg.get_profile("strict_clean_guitar")
    assert "BS-Roformer-SW.ckpt" in std.all_checkpoints()
    assert "htdemucs_6s.yaml" in strict.all_checkpoints()
    assert strict.dereverb_other.enabled is False
    assert clean_g.stage2_guitar_keys.guitar_strategy == "min_fft"
    assert clean_g.stage2_guitar_keys.other_strategy == "min_fft"
    assert clean_g.dereverb_other.enabled is False

    # Rule 3.6: custom spectral subtractors must be rejected at config validation time
    with pytest.raises(ValueError, match="Rule 3.6"):
        Stage2Config(models=("BS-Roformer-SW.ckpt",), other_strategy="spectral_subtract")


def test_parse_stem_label_and_registry_validation() -> None:
    assert parse_stem_label_from_path(Path("mix_(Guitar)_BS-Roformer-SW.wav")) == "guitar"
    assert parse_stem_label_from_path(Path("other_(No Reverb)_anvuew.wav")) == "noreverb"
    assert parse_stem_label_from_path(Path("song (live)_(Vocals)_viperx.wav")) == "vocals"

    fake_registry = {"BS-Roformer-SW.ckpt": object(), "htdemucs_ft.yaml": object()}
    validate_checkpoints(["BS-Roformer-SW.ckpt"], registry=fake_registry)
    with pytest.raises(ValueError, match="not found in installed registry"):
        validate_checkpoints(["becruily_guitar.ckpt"], registry=fake_registry)


def test_min_fft_suppresses_single_model_bleed_and_avg_fft_preserves_tone() -> None:
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=2.0)
    bleedy_keys = (clean_keys + 0.35 * guitar).astype(np.float32)

    combined_min = combine_min_fft([clean_keys, bleedy_keys])
    combined_avg = combine_avg_fft([clean_keys, bleedy_keys], weights=[0.5, 0.5])
    assert combined_min.shape == clean_keys.shape
    assert combined_avg.shape == clean_keys.shape

    # During keys-resting window [0.4s..0.7s], min_fft must keep bleed far below bleedy & avg_fft
    a, b = int(0.45 * TARGET_SAMPLE_RATE), int(0.65 * TARGET_SAMPLE_RATE)
    min_rms = rms_dbfs(combined_min[a:b])
    avg_rms = rms_dbfs(combined_avg[a:b])
    bleed_rms = rms_dbfs(bleedy_keys[a:b])
    assert min_rms < avg_rms - 10.0
    assert min_rms < bleed_rms - 15.0

    # sum_keys_stems performs exact linear addition
    summed = sum_keys_stems(clean_keys * 0.4, clean_keys * 0.6)
    assert np.allclose(summed, clean_keys, atol=1e-5)


def test_demix_pipeline_dry_run_parity_and_resumable_skip(tmp_path: Path) -> None:
    cfg = load_demix_config()
    cfg = replace(cfg, runtime=replace(cfg.runtime, device="cpu"))

    src_flac = tmp_path / "show" / "01_test_jam.flac"
    src_flac.parent.mkdir(parents=True)
    # Use 44.1 kHz source to also test automatic 48 kHz canonicalization inside demix
    raw_44k = make_harmonic_stereo(1.0, [440.0, 660.0], sr=44_100)
    sf.write(str(src_flac), raw_44k, 44_100, subtype="PCM_16")

    out_dir = tmp_path / "stems"
    backend = _MockSeparatorBackend()

    # 1) Dry run writes nothing and invokes backend zero times
    dry_res = demix_single_track(
        src_flac,
        out_dir=out_dir,
        cfg=cfg,
        profile_name="standard",
        data_root=tmp_path,
        backend=backend,
        dry_run=True,
        skip_registry_check=True,
    )
    assert dry_res.status == "dry_run"
    assert len(backend.calls) == 0
    assert not out_dir.exists()

    # 2) Full standard run writes 6 parity-verified 48 kHz stereo stems + manifest
    res = demix_single_track(
        src_flac,
        out_dir=out_dir,
        cfg=cfg,
        profile_name="standard",
        data_root=tmp_path,
        backend=backend,
        skip_registry_check=True,
    )
    assert res.status == "processed"
    assert res.sample_count == TARGET_SAMPLE_RATE
    assert len(backend.calls) == 3  # Stage 1a + Stage 1b + Stage 2 (1 model)

    track_dir = Path(res.output_dir)
    for stem_name in ("mix", "vocals", "drums", "bass", "guitar", "other"):
        arr = read_strict_48k_stereo(track_dir / f"{stem_name}.wav")
        assert arr.shape == (TARGET_SAMPLE_RATE, 2)

    manifest = json.loads((track_dir / "demix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sample_rate"] == TARGET_SAMPLE_RATE
    assert manifest["sample_count"] == TARGET_SAMPLE_RATE
    assert manifest["profile"] == "standard"

    # 3) Re-running same profile skips cleanly without invoking backend
    calls_before = len(backend.calls)
    res_skip = demix_batch(
        [tmp_path / "show"],
        out_dir=out_dir,
        cfg=cfg,
        profile_name="standard",
        data_root=tmp_path,
        backend=backend,
        skip_registry_check=True,
    )
    assert len(res_skip) == 1 and res_skip[0].status == "skipped"
    assert len(backend.calls) == calls_before

    # 4) Switching to `strict` profile invalidates skip and runs 2-model Stage 2 (no vocal dereverb)
    res_strict = demix_single_track(
        src_flac,
        out_dir=out_dir,
        cfg=cfg,
        profile_name="strict",
        data_root=tmp_path,
        backend=backend,
        skip_registry_check=True,
    )
    assert res_strict.status == "processed"
    assert len(backend.calls) - calls_before == 4  # 1a + 1b + 2x Stage2 (dereverb disabled)
