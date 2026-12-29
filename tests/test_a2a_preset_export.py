"""Unit tests for Hello A2A Goose preset-ladder & glide ramp exporter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_a2a_presets as exp  # noqa: E402


class FakeMusicCoCaEncoder:
    """Deterministic lightweight MusicCoCa stand-in driven by audio RMS and spectral slope."""

    def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(wav_48k.astype(np.float64) ** 2)) + 1e-6)
        angle = float(np.clip(rms * 3.0, 0.05, 1.45))
        return np.array(
            [np.cos(angle), np.sin(angle), 0.25 * np.cos(2 * angle), 0.25 * np.sin(2 * angle)],
            dtype=np.float32,
        )

    def tokenize(self, embedding: np.ndarray) -> list[int]:
        u = exp.l2_normalize(embedding)
        angle = float(np.arctan2(u[1], u[0]))
        base = int(np.clip(round((angle / (np.pi / 2.0)) * 500.0), 0, 900))
        return [(base + i * 7) % 1024 for i in range(12)]


def _make_synthetic_slice(slice_dir: Path, amp: float, dur_sec: float = 4.0) -> None:
    slice_dir.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_sec * TARGET_SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / TARGET_SAMPLE_RATE
    for stem, freq in (("bass", 80.0), ("drums", 160.0), ("other", 320.0), ("guitar", 440.0)):
        sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        stereo = np.stack([sig, sig * 0.95], axis=1)
        write_pcm_48k(slice_dir / f"{stem}.flac", stereo, TARGET_SAMPLE_RATE)


def test_validate_preset_id_and_tokens() -> None:
    assert exp.validate_preset_id("goose_fin_peak") == "goose_fin_peak"
    with pytest.raises(AssertionError):
        exp.validate_preset_id("../escape")
    with pytest.raises(AssertionError):
        exp.validate_preset_id(".hidden")

    assert len(exp.validate_tokens(list(range(12)))) == 12
    with pytest.raises(AssertionError):
        exp.validate_tokens([0] * 11)
    with pytest.raises(AssertionError):
        exp.validate_tokens([1024] + [0] * 11)


def test_export_writes_hello_a2a_presets_and_ladder_manifest(tmp_path: Path) -> None:
    slice_q = tmp_path / "slice_q"
    slice_p = tmp_path / "slice_p"
    _make_synthetic_slice(slice_q, amp=0.04)
    _make_synthetic_slice(slice_p, amp=0.35)

    cfg = {
        "default_roles": ["bass", "drums", "other"],
        "default_window_sec": 2.0,
        "ladders": [
            {
                "id": "test_ladder",
                "title": "Test Jam",
                "description": "Synthetic quiet -> peak",
                "glide_steps": 6,
                "rungs": [
                    {
                        "id": "quiet",
                        "label": "Quiet",
                        "subtitle": "-12 dB",
                        "preset_id": "test_quiet",
                        "title": "Test — Quiet",
                        "energy": 0.15,
                        "slice_dir": str(slice_q),
                        "start_sec": 0.5,
                    },
                    {
                        "id": "peak",
                        "label": "Peak",
                        "subtitle": "0 dB",
                        "preset_id": "test_peak",
                        "title": "Test — Peak",
                        "energy": 0.95,
                        "slice_dir": str(slice_p),
                        "start_sec": 0.5,
                    },
                ],
            }
        ],
    }

    out_dir = tmp_path / "a2a_presets"
    summary = exp.export_preset_packs(
        cfg,
        out_dir=out_dir,
        encoder=FakeMusicCoCaEncoder(),
        repo_root=tmp_path,
        now_ts=1700000000.0,
    )

    assert summary["ladder_count"] == 1
    assert summary["preset_count"] == 2 + 6

    quiet_json = json.loads((out_dir / "test_quiet.json").read_text(encoding="utf-8"))
    peak_json = json.loads((out_dir / "test_peak.json").read_text(encoding="utf-8"))
    assert quiet_json["title"] == "Test — Quiet"
    assert quiet_json["roles"] == ["bass", "drums", "other"]
    assert len(quiet_json["tokens"]) == 12
    assert all(0 <= t < 1024 for t in quiet_json["tokens"])
    assert quiet_json["tokens"] != peak_json["tokens"]

    manifest = json.loads((out_dir / "ladders" / "test_ladder.json").read_text(encoding="utf-8"))
    assert manifest["schemaVersion"] == 1
    assert [r["presetId"] for r in manifest["rungs"]] == ["test_quiet", "test_peak"]
    assert len(manifest["glideSteps"]) == 6
    assert manifest["rungs"][0]["stepIndex"] == 0
    assert manifest["rungs"][-1]["stepIndex"] == len(manifest["glideSteps"]) - 1
    for stone_id in manifest["glideSteps"]:
        assert stone_id.startswith("glide_test_ladder_s")
        assert (out_dir / f"{stone_id}.json").is_file()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    slice_q = tmp_path / "slice_q"
    _make_synthetic_slice(slice_q, amp=0.1)
    cfg = {
        "default_window_sec": 2.0,
        "ladders": [
            {
                "id": "dry_ladder",
                "title": "Dry",
                "rungs": [
                    {
                        "id": "r0",
                        "label": "Quiet",
                        "preset_id": "dry_q",
                        "title": "Dry Q",
                        "energy": 0.2,
                        "slice_dir": str(slice_q),
                        "start_sec": 0.0,
                        "gain_db": -6.0,
                    },
                    {
                        "id": "r1",
                        "label": "Peak",
                        "preset_id": "dry_p",
                        "title": "Dry P",
                        "energy": 0.9,
                        "slice_dir": str(slice_q),
                        "start_sec": 0.0,
                        "gain_db": 0.0,
                    },
                ],
            }
        ],
    }
    out_dir = tmp_path / "dry_out"
    summary = exp.export_preset_packs(
        cfg, out_dir=out_dir, encoder=FakeMusicCoCaEncoder(), repo_root=tmp_path, dry_run=True
    )
    assert summary["dry_run"] is True
    assert not out_dir.exists()


def test_prepare_musiccoca_10s_mono_16k_crops_and_tiles() -> None:
    sr = TARGET_SAMPLE_RATE
    t15 = np.arange(15 * sr, dtype=np.float64) / sr
    wav15 = np.stack([0.2 * np.sin(2 * np.pi * 220 * t15)] * 2, axis=1).astype(np.float32)
    wav10 = wav15[: 10 * sr]
    wav4 = wav15[: 4 * sr]

    m15 = exp.prepare_musiccoca_10s_mono_16k(wav15)
    m10 = exp.prepare_musiccoca_10s_mono_16k(wav10)
    m4 = exp.prepare_musiccoca_10s_mono_16k(wav4)

    assert m15.shape == (160_000,)
    assert m10.shape == (160_000,)
    assert m4.shape == (160_000,)
    # 15 s input crops to exact first 10 s -> bit-identical to 10 s input (B1)
    assert np.array_equal(m15, m10)
    assert np.isfinite(m4).all()


def test_export_gain_ladder_from_slice_writes_rungs_and_stones(tmp_path: Path) -> None:
    sdir = tmp_path / "raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s001"
    _make_synthetic_slice(sdir, amp=0.30, dur_sec=12.0)
    out_dir = tmp_path / "a2a_presets"
    res = exp.export_gain_ladder_from_slice(
        sdir,
        start_sec=1.0,
        title="Goose: Big Modern!",
        out_dir=out_dir,
        encoder=FakeMusicCoCaEncoder(),
        glide_steps=6,
    )
    assert res["ladder_count"] == 1
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert [r["id"] for r in manifest["rungs"]] == ["quiet", "groove", "peak"]
    assert len(manifest["glideSteps"]) >= 2
    for pid in res["rung_preset_ids"]:
        data = json.loads((out_dir / f"{pid}.json").read_text(encoding="utf-8"))
        assert len(data["tokens"]) == 12
        assert data["provenance"]["resampler"] == "soxr_vhq_16k"
