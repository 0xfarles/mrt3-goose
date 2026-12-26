"""Gate 1 tests for 48 kHz stereo PCM enforcement, parity, resampling, and zero librosa.load."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.audio import (
    TARGET_SAMPLE_RATE,
    build_track_id,
    discover_audio_files,
    enforce_sample_parity,
    inspect_audio,
    read_audio_stereo_48k,
    slugify_name,
    verify_stems_on_disk,
    write_pcm_48k,
)
from tests.conftest import make_harmonic_stereo


def test_no_librosa_load_anywhere_in_src() -> None:
    """AGENTS.md Rule 3.2: BANNED librosa.load() anywhere in src/mrt3_goose."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "mrt3_goose"
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("librosa"), (
                        f"Forbidden librosa import in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("librosa"), (
                    f"Forbidden librosa import in {py_file}"
                )
            elif isinstance(node, ast.Attribute) and node.attr == "load":
                if isinstance(node.value, ast.Name) and node.value.id == "librosa":
                    raise AssertionError(f"Forbidden librosa.load call in {py_file}")


def test_inspect_and_resample_44k1_flac_to_48k_stereo(tmp_path: Path) -> None:
    src_sr = 44_100
    audio_44k = make_harmonic_stereo(1.0, [440.0, 880.0], amp=0.3, sr=src_sr)
    flac_path = tmp_path / "show_44k1.flac"
    sf.write(str(flac_path), audio_44k, src_sr, subtype="PCM_16")

    meta = inspect_audio(flac_path, compute_stats=True)
    assert meta.sample_rate == 44_100
    assert meta.channels == 2
    assert meta.bit_depth == 16
    assert meta.needs_resample_to_48k is True
    assert meta.needs_stereo_fix is False
    assert meta.peak_dbfs is not None and meta.peak_dbfs < 0.0
    assert meta.rms_dbfs is not None and meta.rms_dbfs < meta.peak_dbfs

    resampled, sr = read_audio_stereo_48k(flac_path)
    assert sr == TARGET_SAMPLE_RATE
    assert resampled.shape == (TARGET_SAMPLE_RATE, 2)
    assert np.isfinite(resampled).all()


def test_mono_duplication_and_multichannel_rejection(tmp_path: Path) -> None:
    mono = np.sin(np.linspace(0, 20.0, 4_800, dtype=np.float32))[:, None]
    mono_path = tmp_path / "mono.wav"
    sf.write(str(mono_path), mono, TARGET_SAMPLE_RATE, subtype="PCM_16")

    stereo, sr = read_audio_stereo_48k(mono_path)
    assert sr == TARGET_SAMPLE_RATE
    assert stereo.shape == (4_800, 2)
    assert np.allclose(stereo[:, 0], stereo[:, 1])

    tri = np.zeros((4_800, 3), dtype=np.float32)
    tri_path = tmp_path / "tri.wav"
    sf.write(str(tri_path), tri, TARGET_SAMPLE_RATE, subtype="PCM_16")
    with pytest.raises(ValueError, match="Unsupported channel count"):
        read_audio_stereo_48k(tri_path)


def test_write_pcm_48k_strict_assertions(tmp_path: Path) -> None:
    valid = make_harmonic_stereo(0.2, [440.0])
    out = tmp_path / "ok.wav"
    write_pcm_48k(out, valid, subtype="PCM_24")
    info = sf.info(str(out))
    assert info.samplerate == TARGET_SAMPLE_RATE
    assert info.channels == 2
    assert info.subtype == "PCM_24"

    with pytest.raises(AssertionError):
        write_pcm_48k(tmp_path / "bad_sr.wav", valid, sample_rate=44_100)
    with pytest.raises(AssertionError):
        write_pcm_48k(tmp_path / "bad_ch.wav", valid[:, :1])
    bad_nan = valid.copy()
    bad_nan[10, 0] = np.nan
    with pytest.raises(AssertionError):
        write_pcm_48k(tmp_path / "bad_nan.wav", bad_nan)


def test_enforce_sample_parity_trims_pads_and_rejects_large_drift() -> None:
    base = make_harmonic_stereo(1.0, [440.0])
    stems = {
        "mix": base,
        "guitar": base[:-42],  # 42 samples shorter (RoFormer trim)
        "other": np.vstack([base, np.zeros((19, 2), dtype=np.float32)]),  # 19 longer
    }
    aligned = enforce_sample_parity(stems, target_samples=len(base))
    assert all(arr.shape == (len(base), 2) for arr in aligned.values())
    assert np.all(aligned["guitar"][-42:] == 0.0)
    assert np.allclose(aligned["other"], base)

    # Exceeding max_delta_samples must fail loudly
    broken = {"mix": base, "guitar": base[:-10_000]}
    with pytest.raises(ValueError, match="exceeds max_delta_samples"):
        enforce_sample_parity(broken, target_samples=len(base), max_delta_samples=4_800)


def test_discover_audio_files_and_slugify(tmp_path: Path) -> None:
    show = tmp_path / "Goose - 2022-01-29  San Francisco, CA FLAC"
    show.mkdir()
    (show / "folder.jpg").write_bytes(b"jpg")
    (show / ".DS_Store").write_bytes(b"mac")
    f1 = show / "06 The Old Man's Boat.flac"
    sf.write(str(f1), make_harmonic_stereo(0.1, [440.0]), TARGET_SAMPLE_RATE)

    found = discover_audio_files([tmp_path])
    assert found == [f1]
    assert slugify_name("06 The Old Man's Boat") == "06_the_old_mans_boat"
    tid = build_track_id(f1, data_root=tmp_path)
    assert tid == "goose_2022_01_29_san_francisco_ca_flac__06_the_old_mans_boat"


def test_verify_stems_on_disk_catches_mismatch(tmp_path: Path) -> None:
    a = make_harmonic_stereo(0.2, [440.0])
    p1 = tmp_path / "guitar.wav"
    p2 = tmp_path / "other.wav"
    write_pcm_48k(p1, a)
    write_pcm_48k(p2, a)
    ok, frames, _ = verify_stems_on_disk({"guitar": p1, "other": p2})
    assert ok and frames == len(a)

    write_pcm_48k(p2, a[:-5])
    ok2, _, reason = verify_stems_on_disk({"guitar": p1, "other": p2})
    assert not ok2 and "frame mismatch" in reason
