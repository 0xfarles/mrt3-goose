"""Unit tests for the Phase 1 local Spafford feasibility probe (zero GPU / zero downloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from probe_spafford_track import (  # noqa: E402
    audit_source_audio,
    diagnose_vocal_peak_leakage,
    run_probe,
)

from mrt3_goose.audio import TARGET_SAMPLE_RATE  # noqa: E402
from mrt3_goose.config import SlicerConfig  # noqa: E402


def _write_stereo_flac(
    path: Path,
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    subtype: str = "PCM_16",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), sr, format="FLAC", subtype=subtype)


class _CleanOrthogonalMockBackend:
    """Deterministic file-based separator producing spectrally distinct guitar & keys stems."""

    def __init__(self, keys_scale: float = 1.0) -> None:
        self.keys_scale = keys_scale
        self.resolved_device = "cpu"

    def separate_file(
        self,
        audio_path: Path,
        model_filename: str,
        output_dir: Path,
    ) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        n = audio.shape[0]
        t = np.arange(n, dtype=np.float32) / float(sr)

        def _dump(tag: str, arr: np.ndarray) -> Path:
            p = output_dir / f"{audio_path.stem}_({tag})_mock.wav"
            sf.write(str(p), arr.astype(np.float32), sr, subtype="PCM_24")
            return p

        if "317" in model_filename:
            # Very quiet vocals so whole clip stays vocal-free
            return {
                "vocals": _dump("Vocals", np.zeros((n, 2), dtype=np.float32)),
                "instrumental": _dump("Instrumental", audio),
            }
        if "htdemucs_ft" in model_filename:
            drums = np.stack(
                [0.08 * np.sin(2 * np.pi * 110 * t), 0.08 * np.sin(2 * np.pi * 115 * t)], axis=1
            )
            bass = np.stack(
                [0.10 * np.sin(2 * np.pi * 73.4 * t), 0.10 * np.sin(2 * np.pi * 73.4 * t)], axis=1
            )
            return {
                "drums": _dump("Drums", drums),
                "bass": _dump("Bass", bass),
                "other": _dump("Other", audio),
                "vocals": _dump("Vocals", np.zeros((n, 2), dtype=np.float32)),
            }

        # Stage 2: spectrally orthogonal guitar (440/880 Hz) vs keys (587.3/1174.6 Hz)
        # Simulate slight keys attenuation on htdemucs_6s to test min_fft ducking delta
        scale = self.keys_scale * (0.75 if "htdemucs_6s" in model_filename else 1.0)
        guitar = np.stack(
            [0.16 * np.sin(2 * np.pi * 440.0 * t), 0.14 * np.sin(2 * np.pi * 880.0 * t)], axis=1
        )
        piano = np.stack(
            [
                scale * 0.12 * np.sin(2 * np.pi * 587.3 * t),
                scale * 0.12 * np.sin(2 * np.pi * 1174.6 * t),
            ],
            axis=1,
        )
        other = np.zeros((n, 2), dtype=np.float32)
        return {
            "guitar": _dump("Guitar", guitar),
            "piano": _dump("Piano", piano),
            "other": _dump("Other", other),
            "drums": _dump("Drums", np.zeros((n, 2), dtype=np.float32)),
            "bass": _dump("Bass", np.zeros((n, 2), dtype=np.float32)),
            "vocals": _dump("Vocals", np.zeros((n, 2), dtype=np.float32)),
        }


def test_audit_source_audio_clean_vs_clipped_mono(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    n = sr * 4
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Clean wide stereo track with realistic live crest (~13 dB) & HF content
    rng = np.random.default_rng(7)
    clean_l = 0.08 * np.sin(2 * np.pi * 440 * t) + 0.02 * rng.standard_normal(n)
    clean_r = 0.08 * np.sin(2 * np.pi * 554 * t) + 0.02 * rng.standard_normal(n)
    # Periodic snare-like transients so crest factor mirrors real live audio
    clean_l[:: sr // 2] = 0.65
    clean_r[:: sr // 2] = -0.60
    clean_path = tmp_path / "clean.flac"
    _write_stereo_flac(clean_path, np.stack([clean_l, clean_r], axis=1), sr=sr)

    audit = audit_source_audio(clean_path)
    assert audit.sample_rate == TARGET_SAMPLE_RATE
    assert audit.channels == 2
    assert audit.clipped_samples == 0
    assert audit.side_mid_db > -15.0
    assert not audit.warnings

    # Heavily clipped near-mono brickwalled signal
    bad_wave = np.clip(2.0 * np.sin(2 * np.pi * 220 * t), -1.0, 1.0)
    bad_path = tmp_path / "clipped_mono.flac"
    _write_stereo_flac(bad_path, np.stack([bad_wave, bad_wave], axis=1), sr=sr)
    bad_audit = audit_source_audio(bad_path)
    assert bad_audit.clipped_samples > 100
    assert bad_audit.crest_db < 8.0
    assert any("clipping" in w for w in bad_audit.warnings)
    assert any("crest" in w for w in bad_audit.warnings)
    assert any("stereo" in w for w in bad_audit.warnings)


def test_vocal_peak_leakage_diagnostic_detects_short_peak_bleed() -> None:
    sr = TARGET_SAMPLE_RATE
    dur_sec = 20
    n = sr * dur_sec
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Loud band instrumental (~-10 dBFS)
    inst = np.stack(
        [0.45 * np.sin(2 * np.pi * 220 * t), 0.45 * np.sin(2 * np.pi * 330 * t)], axis=1
    )
    vocals = np.zeros((n, 2), dtype=np.float32)
    # Inject 5 short 0.5s cymbal/sax bleed spikes (~-26 dBFS, i.e., -16 dB below band)
    for k in range(5):
        s0 = int((2 + k * 3.0) * sr)
        s1 = s0 + int(0.5 * sr)
        vocals[s0:s1] = 0.07 * np.sin(2 * np.pi * 1200 * t[s0:s1])[:, None]

    diag = diagnose_vocal_peak_leakage(vocals, inst, SlicerConfig())
    assert diag.short_peak_bleed_events == 5
    assert diag.peak_leakage_risk == "moderate"
    assert diag.median_vocal_to_music_in_short_events_db is not None
    assert diag.median_vocal_to_music_in_short_events_db < -12.0


def test_run_probe_dry_run_and_ab_end_to_end(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    # 65s clip so default 60s slicer floor produces 1 full slice
    n = sr * 65
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(42)
    sig_l = 0.08 * np.sin(2 * np.pi * 440 * t) + 0.02 * rng.standard_normal(n)
    sig_r = 0.08 * np.sin(2 * np.pi * 587 * t) + 0.02 * rng.standard_normal(n)
    sig_l[:: sr // 2] = 0.65
    sig_r[:: sr // 2] = -0.60
    flac_path = tmp_path / "Spafford - Test Jam.flac"
    _write_stereo_flac(flac_path, np.stack([sig_l, sig_r], axis=1), sr=sr)

    # 1. Dry-run plans both profiles cleanly without invoking separation
    dry = run_probe(
        inputs=[flac_path],
        out_dir=tmp_path / "probe_dry",
        profiles=("standard", "strict_clean_guitar"),
        device="cpu",
        dry_run=True,
        skip_registry_check=True,
    )
    assert dry["dry_run"] is True
    assert dry["verdict"]["status"] == "DRY_RUN"
    assert set(dry["dry_run_plans"].keys()) == {"standard", "strict_clean_guitar"}

    # 2. Full A/B probe using orthogonal mock backend
    res = run_probe(
        inputs=[flac_path],
        out_dir=tmp_path / "probe_full",
        profiles=("standard", "strict_clean_guitar"),
        device="cpu",
        dry_run=False,
        backend_factory=lambda _prof, _cfg: _CleanOrthogonalMockBackend(),
        skip_registry_check=True,
    )
    assert Path(res["summary_json"]).is_file()
    saved = json.loads(Path(res["summary_json"]).read_text(encoding="utf-8"))
    assert len(saved["profiles"]) == 2
    assert saved["verdict"]["status"] == "GO"
    # min_fft across 1.0 and 0.75 keys scales should produce a negative ducking delta (~-2.5 dB)
    assert saved["verdict"]["keys_ducking_delta_db"] is not None
    assert saved["verdict"]["keys_ducking_delta_db"] < 0.0
    for prof_summary in saved["profiles"]:
        assert prof_summary["buckets"]["green"] == 1
        assert Path(prof_summary["audit_html"]).is_file()
