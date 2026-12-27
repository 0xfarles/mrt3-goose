"""Unit tests for the static GitHub Pages showcase demo builder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k, write_pcm_48k
from mrt3_goose.export.demo_page import (
    DemoBadge,
    DemoClipSpec,
    DemoModelSpec,
    DemoShowcaseConfig,
    build_demo_showcase,
    load_demo_showcase_config,
    recover_gate4_guitar_stem,
)
from mrt3_goose.tokenize.alignment import FRAME_SAMPLES


def _make_sine(freq_hz: float, duration_sec: float = 1.0, amp: float = 0.4) -> np.ndarray:
    n = int(round(duration_sec * TARGET_SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    left = amp * np.sin(2.0 * np.pi * freq_hz * t)
    right = amp * np.cos(2.0 * np.pi * (freq_hz * 1.01) * t)
    return np.stack([left, right], axis=-1).astype(np.float32)


def _mix_like_gate4(
    guitar: np.ndarray,
    accomp: np.ndarray,
    *,
    delay_frames: int = 7,
) -> np.ndarray:
    delay = delay_frames * FRAME_SAMPLES
    a_s = np.concatenate(
        [np.zeros((delay, 2), dtype=np.float32), accomp],
        axis=0,
    )[: guitar.shape[0]]
    mix = 0.7 * guitar + 0.9 * a_s
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = mix * (0.98 / peak)
    return mix.astype(np.float32)


def test_recover_gate4_guitar_stem_accuracy_under_peak_scaling() -> None:
    guitar = _make_sine(330.0, duration_sec=1.2, amp=0.65)
    # Two distinct loud accompaniments that force different peak-limiter scales (> 0.98)
    accomp_a = _make_sine(110.0, duration_sec=1.2, amp=0.75)
    accomp_b = _make_sine(165.0, duration_sec=1.2, amp=0.90)
    accomp_c = _make_sine(220.0, duration_sec=1.2, amp=0.55)

    pairs = [
        (_mix_like_gate4(guitar, a, delay_frames=7), a)
        for a in (accomp_a, accomp_b, accomp_c)
    ]
    recovered = recover_gate4_guitar_stem(pairs, accomp_delay_frames=7)
    assert recovered.shape == guitar.shape
    assert recovered.dtype == np.float32
    max_err = float(np.max(np.abs(recovered - guitar)))
    assert max_err < 1e-4, f"Expected exact recovery (<1e-4), got {max_err}"


def test_build_demo_showcase_from_gate4_wav_and_hidden_flags(tmp_path: Path) -> None:
    wav_dir = tmp_path / "gate4" / "wavs"
    wav_dir.mkdir(parents=True)
    guitar = _make_sine(330.0, duration_sec=1.0, amp=0.45)
    a_base = _make_sine(110.0, duration_sec=1.0, amp=0.50)
    a_lora = _make_sine(165.0, duration_sec=1.0, amp=0.60)
    drums_base = _make_sine(80.0, duration_sec=1.0, amp=0.35)
    drums_lora = _make_sine(95.0, duration_sec=1.0, amp=0.35)

    for key, acc, drm in [("BASE", a_base, drums_base), ("LORA", a_lora, drums_lora)]:
        write_pcm_48k(wav_dir / f"{key}__G2__clip1__s42.wav", acc, subtype="PCM_16")
        write_pcm_48k(
            wav_dir / f"{key}__G2_mix__clip1__s42.wav",
            _mix_like_gate4(guitar, acc, delay_frames=7),
            subtype="PCM_16",
        )
        write_pcm_48k(wav_dir / f"{key}__ROLE_drums__clip1.wav", drm, subtype="PCM_16")

    out_dir = tmp_path / "docs" / "demo"
    cfg = DemoShowcaseConfig(
        title="Test Showcase",
        subtitle="Synthetic check",
        source_type="gate4",
        source_dir=tmp_path / "gate4",
        out_dir=out_dir,
        models=(
            DemoModelSpec(key="BASE", label="Base", badges=(DemoBadge("Baseline"),)),
            DemoModelSpec(key="LORA", label="LoRA", badges=(DemoBadge("Fine-tuned", "pass"),)),
        ),
        clips=(
            DemoClipSpec(clip_id="clip1", label="Clip One", tag="Unseen"),
            DemoClipSpec(
                clip_id="ROLE_drums__clip1",
                label="Solo Drums",
                clip_type="role",
                role="drums",
                guitar_source_clip_id="clip1",
            ),
        ),
        seeds=(42,),
        audio_format="wav",
        hidden=True,
    )

    summary = build_demo_showcase(cfg)
    assert summary["num_models"] == 2
    assert summary["num_clips"] == 2
    assert summary["hidden"] is True
    assert (tmp_path / "docs" / ".nojekyll").is_file()

    html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert 'name="robots" content="noindex, nofollow, noarchive"' in html
    assert "Test Showcase" in html

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["hidden"] is True
    assert len(manifest["clips"]) == 2
    full_clip, role_clip = manifest["clips"]
    assert full_clip["modes"] == ["mix", "band", "guitar"]
    assert role_clip["modes"] == ["band", "guitar"]
    assert role_clip["guitar_src"] == full_clip["guitar_src"]

    # Every referenced audio path must exist and be valid 48 kHz stereo PCM
    referenced = set()
    for c in manifest["clips"]:
        if c["guitar_src"]:
            referenced.add(c["guitar_src"])
        for seed_map in c["tracks"].values():
            for mode_map in seed_map.values():
                referenced.update(mode_map.values())
    assert len(referenced) == 7
    for rel in referenced:
        p = out_dir / rel
        assert p.is_file(), f"Missing generated audio file: {p}"
        arr, sr = read_audio_stereo_48k(p)
        assert sr == TARGET_SAMPLE_RATE and arr.shape[1] == 2

    # Public mode removes noindex meta tag
    pub_cfg = DemoShowcaseConfig(**{**cfg.__dict__, "hidden": False})
    build_demo_showcase(pub_cfg)
    pub_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert 'name="robots"' not in pub_html


def test_build_demo_showcase_from_batch_eval_and_yaml(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_run"
    clips_dir = eval_dir / "clips"
    clips_dir.mkdir(parents=True)
    g = _make_sine(440.0, duration_sec=0.5, amp=0.3)
    a = _make_sine(220.0, duration_sec=0.5, amp=0.3)
    m = 0.5 * (g + a)
    write_pcm_48k(clips_dir / "my_guitar__guitar.wav", g, subtype="PCM_16")
    write_pcm_48k(clips_dir / "my_guitar__base__accomp.wav", a, subtype="PCM_16")
    write_pcm_48k(clips_dir / "my_guitar__base__mix.wav", m, subtype="PCM_16")

    (eval_dir / "eval_manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "clip_id": "my_guitar",
                        "role": "bass+drums+other",
                        "model_label": "Base",
                        "model_slug": "base",
                        "guitar_wav_rel": "clips/my_guitar__guitar.wav",
                        "accomp_wav_rel": "clips/my_guitar__base__accomp.wav",
                        "mix_wav_rel": "clips/my_guitar__base__mix.wav",
                        "duration_sec": 0.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_demo"
    yaml_path = tmp_path / "demo.yaml"
    fmt = "mp3" if shutil.which("ffmpeg") else "wav"
    yaml_path.write_text(
        f"""
title: "My Guitar Demo"
subtitle: "DI guitar test"
source_type: batch_eval
source_dir: "{eval_dir}"
out_dir: "{out_dir}"
audio_format: "{fmt}"
mp3_bitrate: "128k"
hidden: true
models:
  - key: "base"
    label: "Stock MRT3"
clips:
  - clip_id: "my_guitar"
    label: "My DI Jam"
    role: "bass+drums+other"
""",
        encoding="utf-8",
    )

    cfg = load_demo_showcase_config(yaml_path)
    summary = build_demo_showcase(cfg)
    assert summary["num_audio_files"] == 3
    assert (out_dir / "index.html").is_file()
    assert (out_dir / "manifest.json").is_file()
    if fmt == "mp3":
        mp3s = list((out_dir / "audio").glob("*.mp3"))
        assert len(mp3s) == 3
        assert all(p.stat().st_size > 1000 for p in mp3s)
    else:
        pytest.skip("ffmpeg not installed in test environment")
