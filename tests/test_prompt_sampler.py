"""Synthetic 48 kHz / 44.1 kHz unit tests for the 10-second Audio Prompt Roulette."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.server import PromptRouletteApp
from mrt3_goose.prompts.window_scorer import (
    SOURCE_DEMIXED_ACCOMP,
    SOURCE_RAW_FLAC,
    parse_goose_track_meta,
    render_snippet_48k,
    score_demixed_slice_windows,
    score_raw_audio_windows,
)


def _make_funk_groove(
    duration_sec: float, sr: int = TARGET_SAMPLE_RATE, bpm: float = 120.0
) -> np.ndarray:
    """Synthesize a clean stereo bass + kick/snare pulse + Rhodes chord groove."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_sec = 60.0 / bpm
    beat_phase = (t % beat_sec) / beat_sec
    # Punchy 120 BPM kick + bass pulse (65 Hz) + warm mid-band chord (330/440/554 Hz)
    kick_env = np.exp(-beat_phase * 14.0)
    kick = 0.25 * kick_env * np.sin(2.0 * np.pi * (55.0 + 40.0 * kick_env) * t)
    bass = 0.18 * (0.4 + 0.6 * kick_env) * np.sin(2.0 * np.pi * 82.4 * t)
    keys = 0.08 * (
        np.sin(2.0 * np.pi * 329.6 * t)
        + 0.7 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.5 * np.sin(2.0 * np.pi * 554.4 * t)
    )
    left = kick + bass + keys
    right = kick + bass + 0.9 * keys
    return np.stack([left, right], axis=1).astype(np.float32)


def test_parse_goose_track_meta_variants() -> None:
    p1 = Path(
        "audio/2022/Goose - 2022-02-07 The Elm- Bozeman- MT Flac16/"
        "Goose - 2022-02-07 The Elm, Bozeman, MT - 09 Crosseyed and Painless.flac"
    )
    m1 = parse_goose_track_meta(
        p1, source_mode=SOURCE_RAW_FLAC, duration_sec=600.0, sample_rate=44100
    )
    assert m1.year == 2022
    assert m1.show_date == "2022-02-07"
    assert m1.song == "Crosseyed and Painless"
    assert "The Elm" in m1.venue

    p2 = Path(
        "audio/2023/Goose - 2023-09-24 Cascade Equinox Festival, Redmond, OR (FLAC) [16-48]/"
        "04 Into The Myst.flac"
    )
    m2 = parse_goose_track_meta(
        p2, source_mode=SOURCE_RAW_FLAC, duration_sec=480.0, sample_rate=48000
    )
    assert m2.year == 2023
    assert m2.show_date == "2023-09-24"
    assert m2.song == "Into The Myst"
    assert "Cascade Equinox" in m2.venue

    p3 = Path(
        "data/qa/slices/"
        "goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__"
        "goose_2022_01_29_regency_ballroom_san_francisco_ca_02_rockdale__s001"
    )
    m3 = parse_goose_track_meta(
        p3, source_mode=SOURCE_DEMIXED_ACCOMP, duration_sec=120.0, sample_rate=48000
    )
    assert m3.year == 2022
    assert m3.show_date == "2022-01-29"
    assert m3.song == "Rockdale"


def test_window_scorer_keeps_groove_and_rejects_silence_and_applause(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    rng = np.random.default_rng(42)
    # 15s silence | 15s broadband applause white noise | 15s locked 120 BPM groove
    silence = np.zeros((15 * sr, 2), dtype=np.float32)
    applause = (0.15 * rng.standard_normal((15 * sr, 2))).astype(np.float32)
    groove = _make_funk_groove(15.0, sr=sr, bpm=120.0)
    full = np.concatenate([silence, applause, groove], axis=0)

    track_path = tmp_path / "Goose - 2022-06-10 Legend Valley, OH - 05 Creatures.wav"
    write_pcm_48k(track_path, full, sample_rate=sr, subtype="PCM_16")

    info, windows = score_raw_audio_windows(track_path, edge_guard_sec=0.0, hop_sec=2.0)
    assert info.year == 2022
    assert info.song == "Creatures"
    assert len(windows) >= 1
    # Surviving windows must live inside the groove region (t >= 28s), not silence/applause
    for w in windows:
        assert w.start_sec >= 28.0, f"Unexpected non-groove window kept at {w.start_sec}s: {w}"
        assert w.pulse_score > 0.35
        assert 105.0 <= w.bpm <= 135.0


def test_render_snippet_resamples_441k_to_strict_48k_stereo(tmp_path: Path) -> None:
    sr_in = 44_100
    groove_44 = _make_funk_groove(14.0, sr=sr_in, bpm=110.0)
    wav_44 = tmp_path / "goose_44k.wav"
    sf.write(str(wav_44), groove_44, sr_in, subtype="PCM_16")

    out = render_snippet_48k(wav_44, source_mode=SOURCE_RAW_FLAC, start_sec=1.5, duration_sec=10.0)
    assert out.shape == (10 * TARGET_SAMPLE_RATE, 2)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # Cosine fade-in starts near zero
    assert float(np.max(np.abs(out[0]))) < 1e-4
    assert float(np.max(np.abs(out[-1]))) < 1e-4


def test_demixed_slice_keys_boost_and_server_e2e(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    sdir = (
        tmp_path
        / "slices"
        / "goose_2022_01_29_regency_ballroom_san_francisco_ca__02_rockdale__s001"
    )
    n = 16 * sr
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat = (t % 0.5) / 0.5
    env = np.exp(-beat * 12.0)
    d_mono = (0.20 * env * np.sin(2.0 * np.pi * 65.0 * t))[:, None]
    b_mono = (0.18 * np.sin(2.0 * np.pi * 82.4 * t))[:, None]
    o_mono = (0.06 * np.sin(2.0 * np.pi * 440.0 * t))[:, None]
    drums = np.repeat(d_mono, 2, axis=1).astype(np.float32)
    bass = np.repeat(b_mono, 2, axis=1).astype(np.float32)
    other = np.repeat(o_mono, 2, axis=1).astype(np.float32)
    write_pcm_48k(sdir / "drums.wav", drums, subtype="PCM_16")
    write_pcm_48k(sdir / "bass.wav", bass, subtype="PCM_16")
    write_pcm_48k(sdir / "other.wav", other, subtype="PCM_16")

    info, windows = score_demixed_slice_windows(sdir, edge_guard_sec=0.0, hop_sec=2.0)
    assert info.source_mode == SOURCE_DEMIXED_ACCOMP
    assert len(windows) >= 1
    assert windows[0].keys_active is True

    # +3 dB keys boost should strictly increase rendered RMS
    s0 = render_snippet_48k(
        sdir,
        source_mode=SOURCE_DEMIXED_ACCOMP,
        start_sec=1.0,
        duration_sec=10.0,
        other_gain_db=0.0,
    )
    s3 = render_snippet_48k(
        sdir,
        source_mode=SOURCE_DEMIXED_ACCOMP,
        start_sec=1.0,
        duration_sec=10.0,
        other_gain_db=3.0,
    )
    assert float(np.sqrt(np.mean(s3**2))) > float(np.sqrt(np.mean(s0**2)))

    # Index -> incremental skip -> HTTP server E2E
    db_path = tmp_path / "prompt_index.sqlite"
    store = PromptIndexStore(db_path)
    st1 = store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    assert st1["indexed_tracks"] == 1
    assert st1["indexed_windows"] >= 1
    st2 = store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    assert st2["skipped_unchanged"] == 1
    assert st2["indexed_tracks"] == 0

    save_dir = tmp_path / "saved_prompts"
    app = PromptRouletteApp(store=store, save_dir=save_dir)
    meta = app.get_meta()
    assert meta["summary"]["total_tracks"] == 1

    rolled = app.roll(source=SOURCE_DEMIXED_ACCOMP)
    assert rolled is not None
    win = rolled["window"]
    assert win["song"] == "Rockdale"

    wav_bytes = app.render_wav_bytes(
        track_id=win["track_id"],
        start_sec=win["start_sec"],
        duration_sec=10.0,
        other_gain_db=1.0,
    )
    assert wav_bytes[:4] == b"RIFF"

    saved = app.save_snippet(
        track_id=win["track_id"],
        start_sec=win["start_sec"],
        duration_sec=10.0,
        other_gain_db=1.0,
        vibe=win["vibe"],
        custom_label="rockdale_test_prompt",
    )
    saved_path = Path(saved["path"])
    assert saved_path.is_file()
    wav_info = sf.info(str(saved_path))
    assert wav_info.samplerate == TARGET_SAMPLE_RATE
    assert wav_info.channels == 2
    assert wav_info.frames == 10 * TARGET_SAMPLE_RATE

    dres = app.dismiss(win["window_id"])
    assert dres["ok"] is True
    assert app.get_meta()["summary"]["dismissed_windows"] == 1

    # 1-click Send to A2A (live bridge connected + pinned roles preserved)
    import json

    presets_dir = tmp_path / "a2a_presets"
    bridge_calls: list[str] = []

    def fake_http_get(url: str, timeout: float) -> tuple[int, str]:
        bridge_calls.append(url)
        if url.endswith("/api/status"):
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_custom_a2a_b8",
                            "roles": ["bass", "drums"],
                            "prompt": "old",
                        },
                    }
                ),
            )
        return 200, json.dumps({"ok": True, "connected": True, "delivered": True})

    a2a_app = PromptRouletteApp(
        store=store,
        save_dir=save_dir,
        presets_dir=presets_dir,
        bridge_url="http://127.0.0.1:62422",
        token_encoder=lambda wav: [100 + i for i in range(12)],
        http_get=fake_http_get,
    )
    pushed = a2a_app.send_to_a2a(
        track_id=win["track_id"],
        start_sec=win["start_sec"],
        duration_sec=10.0,
        other_gain_db=1.0,
        vibe=win["vibe"],
        custom_label="rockdale_live_test",
        pin_roles=True,
    )
    assert pushed["ok"] is True
    assert pushed["sent_live"] is True
    assert pushed["preset_id"] == "roulette_rockdale_live_test"
    preset_file = Path(pushed["preset_path"])
    assert preset_file.is_file()
    preset_json = json.loads(preset_file.read_text(encoding="utf-8"))
    assert len(preset_json["tokens"]) == 12
    assert any(
        "/api/preset?id=roulette_rockdale_live_test&roles=bass%2Cdrums" in c for c in bridge_calls
    ), bridge_calls

    # Saved WAV -> Send to A2A also works cleanly when bridge is offline (still saves preset JSON)
    offline_app = PromptRouletteApp(
        store=store,
        save_dir=save_dir,
        presets_dir=presets_dir,
        token_encoder=lambda wav: [200 + i for i in range(12)],
        http_get=lambda url, timeout: (_ for _ in ()).throw(ConnectionError("refused")),
    )
    pushed_saved = offline_app.send_to_a2a(saved_filename=saved["filename"])
    assert pushed_saved["ok"] is True
    assert pushed_saved["sent_live"] is False
    assert Path(pushed_saved["preset_path"]).is_file()

    assert app.delete_saved(saved["filename"]) == saved["filename"]
    assert not saved_path.exists()
