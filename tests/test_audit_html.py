"""Gate 1 end-to-end test for QA pipeline, worst-5s clip extraction, and zero-dependency HTML UI."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.cli.qa import run_qa_pipeline
from mrt3_goose.config import load_qa_config
from tests.conftest import make_harmonic_stereo, make_synthetic_guitar_and_keys


def test_qa_end_to_end_extracts_exact_5s_clips_and_self_contained_html(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    dur = 65.0
    guitar, clean_keys = make_synthetic_guitar_and_keys(duration_sec=dur)
    # Inject a bleed burst at 30..35s
    other = clean_keys.copy()
    other[30 * sr : 35 * sr] += 0.4 * guitar[30 * sr : 35 * sr]
    drums = make_harmonic_stereo(dur, [110.0, 220.0], amp=0.18)
    bass = make_harmonic_stereo(dur, [82.4, 164.8], amp=0.18)
    vocals = np.zeros_like(guitar)

    stem_dir = tmp_path / "stems" / "test_goose_jam"
    for name, arr in {
        "vocals": vocals,
        "drums": drums,
        "bass": bass,
        "guitar": guitar,
        "other": other,
    }.items():
        write_pcm_48k(stem_dir / f"{name}.wav", arr, subtype="PCM_16")

    cfg = load_qa_config()
    cfg = replace(cfg, slicer=replace(cfg.slicer, min_duration_sec=45.0))
    out_dir = tmp_path / "qa_out"

    reports, csv_path, json_path, html_path = run_qa_pipeline(
        stem_dirs=[stem_dir],
        out_dir=out_dir,
        cfg=cfg,
        write_slices=True,
    )
    assert len(reports) == 1
    assert csv_path.exists() and json_path.exists() and html_path.exists()

    rep = reports[0]
    clips_dir = out_dir / "audit" / "clips"
    other_clip = clips_dir / f"{rep.slice_id}_other.wav"
    guitar_clip = clips_dir / f"{rep.slice_id}_guitar.wav"
    assert other_clip.exists() and guitar_clip.exists()

    # Clips must be strictly 5.0 seconds (240,000 samples) at 48 kHz stereo
    expected_5s = 5 * sr
    for clip in (other_clip, guitar_clip):
        info = sf.info(str(clip))
        assert info.samplerate == sr
        assert info.channels == 2
        assert info.frames == expected_5s

    # Curated slice stems written with exact sample parity
    slice_dir = out_dir / "slices" / rep.slice_id
    slice_frames = {
        sf.info(str(slice_dir / f"{s}.wav")).frames
        for s in ("drums", "bass", "guitar", "other")
    }
    assert len(slice_frames) == 1

    # HTML must be zero-dependency (no external http:// or https:// links) and include all hotkeys
    html = html_path.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    for token in ("Keep", "Re-run stricter", "Drop", "exportDecisions", "audit_decisions.json"):
        assert token in html

    # Embedded JSON matches manifest slice_id
    match = re.search(r"const AUDIT_DATA = (\{.*?\});\nconst STORAGE_KEY", html, flags=re.S)
    assert match is not None
    embedded = json.loads(match.group(1))
    assert embedded["slices"][0]["slice_id"] == rep.slice_id
    assert embedded["slices"][0]["other_clip"] == f"clips/{rep.slice_id}_other.wav"
    assert "reverse_stft_coherence" in embedded["slices"][0]
    assert embedded["slices"][0]["bleed_direction"] in ("guitar->other", "other->guitar")
