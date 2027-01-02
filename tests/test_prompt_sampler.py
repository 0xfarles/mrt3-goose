"""Synthetic 48 kHz / 44.1 kHz unit & HTTP E2E tests for the 10-second Audio Prompt Roulette."""

from __future__ import annotations

import io
import json
from email.message import Message
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.export.a2a_presets import (
    MUSICCOCA_CLIP_SAMPLES_48K,
    l2_normalize,
    prepare_musiccoca_10s_mono_16k,
)
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.server import (
    LIVE_AUDITION_PRESET_ID,
    MORPH_SLOT_A_ID,
    MORPH_SLOT_B_ID,
    PromptRouletteApp,
    _PromptRouletteHandler,
    prune_roulette_presets,
)
from mrt3_goose.prompts.window_scorer import (
    SOURCE_DEMIXED_ACCOMP,
    SOURCE_RAW_FLAC,
    parse_goose_track_meta,
    render_snippet_48k,
    render_snippet_raw_48k,
    score_demixed_slice_windows,
    score_raw_audio_windows,
)


class _FakeStyleEncoder:
    def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
        mono = prepare_musiccoca_10s_mono_16k(wav_48k)
        rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-6)
        angle = float(np.clip(rms * 3.0, 0.05, 1.45))
        return np.array([np.cos(angle), np.sin(angle), 0.1, 0.1], dtype=np.float32)

    def tokenize(self, embedding: np.ndarray) -> list[int]:
        u = l2_normalize(embedding)
        angle = float(np.arctan2(u[1], u[0]))
        base = int(np.clip(round((angle / (np.pi / 2.0)) * 500.0), 0, 900))
        return [(base + i * 7) % 1024 for i in range(12)]


def _make_funk_groove(
    duration_sec: float, sr: int = TARGET_SAMPLE_RATE, bpm: float = 120.0
) -> np.ndarray:
    """Synthesize a clean stereo bass + kick/snare pulse + Rhodes chord groove."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_sec = 60.0 / bpm
    beat_phase = (t % beat_sec) / beat_sec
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


def _make_demixed_slice(sdir: Path, dur_sec: float = 18.0) -> None:
    sr = TARGET_SAMPLE_RATE
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat = (t % 0.5) / 0.5
    env = np.exp(-beat * 12.0)
    d_mono = (0.20 * env * np.sin(2.0 * np.pi * 65.0 * t))[:, None]
    b_mono = (0.18 * np.sin(2.0 * np.pi * 82.4 * t))[:, None]
    o_mono = (0.06 * np.sin(2.0 * np.pi * 440.0 * t))[:, None]
    write_pcm_48k(
        sdir / "drums.wav", np.repeat(d_mono, 2, axis=1).astype(np.float32), subtype="PCM_16"
    )
    write_pcm_48k(
        sdir / "bass.wav", np.repeat(b_mono, 2, axis=1).astype(np.float32), subtype="PCM_16"
    )
    write_pcm_48k(
        sdir / "other.wav", np.repeat(o_mono, 2, axis=1).astype(np.float32), subtype="PCM_16"
    )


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

    # Cotter 2026 & Stage A naming schemes (D10: never leak dataset folder names as venue)
    p4 = Path("audio/raw_flac_cotter26_48k/2026-04-10__Asheville__09_Big_Modern.flac")
    m4 = parse_goose_track_meta(
        p4, source_mode=SOURCE_RAW_FLAC, duration_sec=900.0, sample_rate=48000
    )
    assert m4.show_date == "2026-04-10"
    assert m4.venue == "Asheville"
    assert m4.song == "Big Modern"

    p5 = Path(
        "data/cotter2026_prep/flac_slices/"
        "raw_flac_cotter26__2026_04_18_st_augustine_08_good2b__s001"
    )
    m5 = parse_goose_track_meta(
        p5, source_mode=SOURCE_DEMIXED_ACCOMP, duration_sec=120.0, sample_rate=48000
    )
    assert m5.show_date == "2026-04-18"
    assert "Raw Flac" not in m5.venue
    assert "Augustine" in m5.venue
    assert m5.song == "Good2B"

    p6 = Path("data/stageA_prep/flac_slices/raw_flac_stagea__2023_04_22_13_feel_it_now__s003")
    m6 = parse_goose_track_meta(
        p6, source_mode=SOURCE_DEMIXED_ACCOMP, duration_sec=120.0, sample_rate=48000
    )
    assert m6.show_date == "2023-04-22"
    assert "Raw Flac" not in m6.venue
    assert m6.song == "Feel It Now"

    p7 = Path(
        "audio/batch_2024/"
        "2024-06-10__Goose - 2024-06-10 Steelhouse, Omaha, NE - 13 Arcadia.flac"
    )
    m7 = parse_goose_track_meta(
        p7, source_mode=SOURCE_RAW_FLAC, duration_sec=700.0, sample_rate=48000
    )
    assert m7.venue == "Steelhouse, Omaha, NE"
    assert m7.song == "Arcadia"


def test_window_scorer_keeps_groove_and_rejects_silence_and_applause(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    rng = np.random.default_rng(42)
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
    for w in windows:
        assert w.start_sec >= 28.0, f"Unexpected non-groove window kept at {w.start_sec}s: {w}"
        assert w.pulse_score > 0.35
        assert 105.0 <= w.bpm <= 135.0
        assert w.quality_score < 1.0


def test_window_scorer_time_stratifies_long_track_instead_of_intro_clustering(
    tmp_path: Path,
) -> None:
    """B3: A uniform 160 s groove must spread selected windows across the full track arc."""
    sr = TARGET_SAMPLE_RATE
    groove = _make_funk_groove(160.0, sr=sr, bpm=118.0)
    track_path = tmp_path / "2026-04-10__Asheville__09_Big_Modern.wav"
    write_pcm_48k(track_path, groove, sample_rate=sr, subtype="PCM_16")

    _, windows = score_raw_audio_windows(
        track_path, edge_guard_sec=5.0, hop_sec=2.5, max_windows=8, min_spacing_sec=12.5
    )
    assert len(windows) == 8
    # Windows should span both the first third and the final third (not piled at start)
    assert min(w.start_sec for w in windows) < 35.0
    assert max(w.start_sec for w in windows) > 120.0
    assert all(w.quality_score < 1.0 for w in windows)


def test_render_snippet_resamples_441k_to_strict_48k_stereo(tmp_path: Path) -> None:
    sr_in = 44_100
    groove_44 = _make_funk_groove(14.0, sr=sr_in, bpm=110.0)
    wav_44 = tmp_path / "goose_44k.wav"
    sf.write(str(wav_44), groove_44, sr_in, subtype="PCM_16")

    out = render_snippet_48k(wav_44, source_mode=SOURCE_RAW_FLAC, start_sec=1.5, duration_sec=10.0)
    assert out.shape == (10 * TARGET_SAMPLE_RATE, 2)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out[0]))) < 1e-4
    assert float(np.max(np.abs(out[-1]))) < 1e-4

    # Raw render omits fades so MusicCoCa sees un-faded float audio (D3)
    raw = render_snippet_raw_48k(
        wav_44, source_mode=SOURCE_RAW_FLAC, start_sec=1.5, duration_sec=10.0
    )
    assert raw.shape == (10 * TARGET_SAMPLE_RATE, 2)
    assert float(np.max(np.abs(raw[:100]))) > float(np.max(np.abs(out[:100])))


def test_reindexing_preserves_dismissals_and_undo_restores(tmp_path: Path) -> None:
    """B4: `--overwrite` re-indexing must preserve dismissals; undo must restore them."""
    sdir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_04_rockdale__s001"
    _make_demixed_slice(sdir, dur_sec=16.0)

    db_path = tmp_path / "prompt_index.sqlite"
    store = PromptIndexStore(db_path)
    st1 = store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    assert st1["indexed_tracks"] == 1
    assert store.get_summary()["active_windows"] >= 1

    rolled = store.sample_window(source_mode=SOURCE_DEMIXED_ACCOMP)
    assert rolled is not None
    assert store.dismiss_window(rolled.window_id) is True
    assert store.get_summary()["dismissed_windows"] == 1

    # Re-index with overwrite=True -> dismissal MUST survive
    st2 = store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1, overwrite=True)
    assert st2["indexed_tracks"] == 1
    assert store.get_summary()["dismissed_windows"] == 1

    # Undo restores the dismissed window cleanly
    with store._connect() as conn:
        wid = int(conn.execute("SELECT window_id FROM windows WHERE dismissed = 1").fetchone()[0])
    assert store.undo_dismiss_window(wid) is True
    assert store.get_summary()["dismissed_windows"] == 0


def test_demixed_e2e_send_verification_gain_ladder_and_http_guards(tmp_path: Path) -> None:
    sdir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_04_rockdale__s001"
    _make_demixed_slice(sdir, dur_sec=18.0)

    info, windows = score_demixed_slice_windows(sdir, edge_guard_sec=0.0, hop_sec=2.0)
    assert info.source_mode == SOURCE_DEMIXED_ACCOMP
    assert len(windows) >= 1
    assert windows[0].keys_active is True

    # +3 dB keys boost strictly increases rendered RMS
    s0 = render_snippet_48k(
        sdir, source_mode=SOURCE_DEMIXED_ACCOMP, start_sec=1.0, duration_sec=10.0, other_gain_db=0.0
    )
    s3 = render_snippet_48k(
        sdir, source_mode=SOURCE_DEMIXED_ACCOMP, start_sec=1.0, duration_sec=10.0, other_gain_db=3.0
    )
    assert float(np.sqrt(np.mean(s3**2))) > float(np.sqrt(np.mean(s0**2)))

    db_path = tmp_path / "prompt_index.sqlite"
    store = PromptIndexStore(db_path)
    st1 = store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    assert st1["indexed_tracks"] == 1
    st2 = store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    assert st2["skipped_unchanged"] == 1

    save_dir = tmp_path / "saved_prompts"
    presets_dir = tmp_path / "a2a_presets"
    app = PromptRouletteApp(store=store, save_dir=save_dir)
    rolled = app.roll(source=SOURCE_DEMIXED_ACCOMP)
    assert rolled is not None
    win = rolled["window"]
    assert win["song"] == "Rockdale"

    # Duplicate custom-label WAV saves auto-suffix instead of overwriting (B10)
    saved1 = app.save_snippet(
        track_id=win["track_id"],
        start_sec=win["start_sec"],
        duration_sec=10.0,
        other_gain_db=0.0,
        vibe=win["vibe"],
        custom_label="rockdale_test_prompt",
    )
    saved2 = app.save_snippet(
        track_id=win["track_id"],
        start_sec=win["start_sec"],
        duration_sec=10.0,
        other_gain_db=0.0,
        vibe=win["vibe"],
        custom_label="rockdale_test_prompt",
    )
    assert saved1["filename"] == "rockdale_test_prompt.wav"
    assert saved2["filename"] == "rockdale_test_prompt_2.wav"
    assert Path(saved1["path"]).is_file() and Path(saved2["path"]).is_file()

    # 1. Audition Send: single roulette_live.json, strict 10 s, verified promptId (B1/B2/U3)
    seen_shapes: list[tuple[int, int]] = []
    bridge_calls: list[str] = []

    def verified_http_get(url: str, timeout: float) -> tuple[int, str]:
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
                            "promptId": LIVE_AUDITION_PRESET_ID,
                            "mulanTokens": [100 + i for i in range(12)],
                        },
                    }
                ),
            )
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": LIVE_AUDITION_PRESET_ID,
                        "mulanTokens": [100 + i for i in range(12)],
                    },
                }
            ),
        )

    def spy_encoder(wav: np.ndarray) -> list[int]:
        seen_shapes.append(wav.shape)
        return [100 + i for i in range(12)]

    a2a_app = PromptRouletteApp(
        store=store,
        save_dir=save_dir,
        presets_dir=presets_dir,
        bridge_url="http://127.0.0.1:62422",
        token_encoder=spy_encoder,
        style_encoder=_FakeStyleEncoder(),
        http_get=verified_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
    )
    # Even if UI asks for duration_sec=15.0, Send encodes exact 10 s (480,000 samples) (B1)
    pushed = a2a_app.send_to_a2a(
        track_id=win["track_id"],
        start_sec=win["start_sec"],
        duration_sec=15.0,
        other_gain_db=0.0,
        vibe=win["vibe"],
        keep_preset=False,
        pin_roles=True,
    )
    assert seen_shapes[-1] == (MUSICCOCA_CLIP_SAMPLES_48K, 2)
    assert pushed["preset_id"] == LIVE_AUDITION_PRESET_ID
    assert pushed["sent_live"] is True
    assert pushed["verified_applied"] is True
    assert pushed["tokens_matched"] is True
    assert any(
        f"/api/preset?id={LIVE_AUDITION_PRESET_ID}&roles=bass%2Cdrums" in c for c in bridge_calls
    )
    preset_data = json.loads(Path(pushed["preset_path"]).read_text(encoding="utf-8"))
    assert preset_data["provenance"]["resampler"] == "soxr_vhq_16k"

    # 2. Negative B2 test: bridge delivers ok:true, but Hello A2A stayed on old promptId
    def stale_http_get(url: str, timeout: float) -> tuple[int, str]:
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {"promptId": "some_other_preset", "roles": ["bass", "drums", "other"]},
                }
            ),
        )

    stale_app = PromptRouletteApp(
        store=store,
        save_dir=save_dir,
        presets_dir=presets_dir,
        token_encoder=lambda wav: [100 + i for i in range(12)],
        http_get=stale_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=1,
    )
    unverified = stale_app.send_to_a2a(
        track_id=win["track_id"], start_sec=win["start_sec"], keep_preset=True
    )
    assert unverified["delivered"] is True
    assert unverified["verified_applied"] is False
    assert unverified["sent_live"] is False
    assert unverified["preset_id"] != LIVE_AUDITION_PRESET_ID

    # 3. 1-click Build Gain Ladder from demixed pocket (U2 #2)
    ladder_res = a2a_app.build_gain_ladder(
        track_id=win["track_id"], start_sec=win["start_sec"], glide_steps=6
    )
    assert ladder_res["ok"] is True
    assert ladder_res["ladder_count"] == 1
    manifest_path = Path(ladder_res["manifest_path"])
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["rungs"]) == 3
    assert len(manifest["glideSteps"]) >= 2

    # 4. Prune keeps roulette_live.json + newest N named roulette_*.json presets (U3)
    for idx in range(3):
        p = presets_dir / f"roulette_old_{idx}.json"
        p.write_text(json.dumps({"title": f"old {idx}", "created": 100.0 + idx}), encoding="utf-8")
    removed = prune_roulette_presets(presets_dir, keep_newest=2)
    assert len(removed) >= 2
    assert (presets_dir / f"{LIVE_AUDITION_PRESET_ID}.json").is_file()

    # 5. In-process HTTP handler security & error-handling checks (B8/B12, no TCP sockets needed)
    class _FakeServer:
        def __init__(self, app_inst: PromptRouletteApp) -> None:
            self.app = app_inst
            self.allow_non_loopback = False

    def _dispatch(
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> tuple[int, bytes]:
        h = _PromptRouletteHandler.__new__(_PromptRouletteHandler)
        h.server = _FakeServer(a2a_app)  # type: ignore[assignment]
        h.path = path
        h.request_version = "HTTP/1.1"
        h.client_address = ("127.0.0.1", 12345)
        msg = Message()
        msg["Host"] = "127.0.0.1:8765"
        if body:
            msg["Content-Length"] = str(len(body))
        for k, v in (headers or {}).items():
            if k in msg:
                del msg[k]
            msg[k] = v
        h.headers = msg
        h.rfile = io.BytesIO(body)
        h.wfile = io.BytesIO()
        codes: list[int] = []

        def _send_resp(code: int, _message: str | None = None) -> None:
            codes.append(int(code))

        h.send_response = _send_resp  # type: ignore[method-assign]
        h.send_header = lambda _k, _v: None  # type: ignore[method-assign]
        h.end_headers = lambda: None  # type: ignore[method-assign]
        getattr(h, f"do_{method}")()
        return codes[0], h.wfile.getvalue()

    st_meta, raw_meta = _dispatch("GET", "/api/meta")
    assert st_meta == 200 and json.loads(raw_meta)["summary"]["total_tracks"] == 1

    # Guide Lab changes the length for future sends in this process only.
    route = "/api/prompt_glide"
    headers = {"Content-Type": "application/json"}
    assert json.loads(_dispatch("GET", route)[1])["span_sec"] is None
    status, raw = _dispatch("POST", route, headers=headers, body=b'{"span_sec":8}')
    assert status == 200 and json.loads(raw)["span_sec"] == 8
    for invalid in (b"{}", b'{"span_sec":true}', b'{"span_sec":0}', b'{"span_sec":31}'):
        assert _dispatch("POST", route, headers=headers, body=invalid)[0] == 400
    assert json.loads(_dispatch("GET", route)[1])["span_sec"] == 8
    status, raw = _dispatch("POST", route, headers=headers, body=b'{"span_sec":null}')
    assert status == 200 and json.loads(raw)["span_sec"] is None

    # Bad query float returns 400 JSON instead of crashing handler (B12)
    st_bad, _ = _dispatch("GET", "/api/snippet?track_id=x&start=not_a_float")
    assert st_bad == 400

    # Cross-origin POST is rejected with 403 (B8)
    st_evil, _ = _dispatch(
        "POST",
        "/api/dismiss",
        headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
        body=b'{"window_id":1}',
    )
    assert st_evil == 403

    # Non-loopback Host header is rejected with 403 (B8)
    st_host, _ = _dispatch("GET", "/api/meta", headers={"Host": "evil.example:8765"})
    assert st_host == 403

    # POST without application/json is rejected with 415 (B8)
    st_form, _ = _dispatch(
        "POST",
        "/api/dismiss",
        headers={"Content-Type": "text/plain"},
        body=b'{"window_id":1}',
    )
    assert st_form == 415

    # Path traversal returns 404
    st_trav, _ = _dispatch("GET", "/api/saved/..%2F..%2Fetc%2Fpasswd")
    assert st_trav == 404

    assert app.delete_saved(saved1["filename"]) == saved1["filename"]
    assert app.delete_saved(saved2["filename"]) == saved2["filename"]


def test_send_to_a2a_live_slerp_morph_and_cancellation(tmp_path: Path) -> None:
    """T1 (replaces silent failure 8): SLERP morph glides smoothly, and cancel stops mid-flight."""
    quiet_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_01_quiet_jam__s001"
    loud_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_02_peak_jam__s001"
    sr = TARGET_SAMPLE_RATE
    t = np.arange(14 * sr, dtype=np.float64) / float(sr)
    for sdir, amp in ((quiet_dir, 0.04), (loud_dir, 0.45)):
        sig = (amp * np.sin(2.0 * np.pi * 110.0 * t))[:, None]
        stereo = np.repeat(sig, 2, axis=1).astype(np.float32)
        write_pcm_48k(sdir / "drums.wav", stereo, subtype="PCM_16")
        write_pcm_48k(sdir / "bass.wav", stereo * 0.5, subtype="PCM_16")
        write_pcm_48k(sdir / "other.wav", stereo * 0.25, subtype="PCM_16")

    db_path = tmp_path / "morph_index.sqlite"
    store = PromptIndexStore(db_path)
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    with store._connect() as conn:
        tracks = {
            str(r[1]): str(r[0])
            for r in conn.execute("SELECT track_id, song FROM tracks").fetchall()
        }
    quiet_id = next(tid for name, tid in tracks.items() if "Quiet" in name)
    loud_id = next(tid for name, tid in tracks.items() if "Peak" in name)

    presets_dir = tmp_path / "a2a_presets"
    pushed_events: list[tuple[str, list[int], str]] = []
    import threading
    import time

    stone2_entered = threading.Event()
    release_stone2 = threading.Event()
    block_on_push_index: list[int] = []

    def morph_http_get(url: str, timeout: float) -> tuple[int, str]:
        if url.endswith("/api/status"):
            if pushed_events:
                last_id, last_toks, last_title = pushed_events[-1]
            else:
                last_id, last_toks, last_title = "", [], ""
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_spafford26_depth_r64_drop0_s0400_b8",
                            "roles": ["bass", "drums", "other"],
                            "promptId": last_id,
                            "prompt": last_title,
                            "mulanTokens": last_toks,
                            "knobs": {"style_resolution": 4.0},
                        },
                    }
                ),
            )
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        toks = data["tokens"]
        title = data["title"]
        idx = len(pushed_events)
        if block_on_push_index and idx == block_on_push_index[0]:
            stone2_entered.set()
            release_stone2.wait(timeout=2.0)
        pushed_events.append((pid, toks, title))
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {"promptId": pid, "prompt": title, "mulanTokens": toks},
                }
            ),
        )

    app = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved",
        presets_dir=presets_dir,
        style_encoder=_FakeStyleEncoder(),
        http_get=morph_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.08,
        default_morph_steps=5,
    )

    # 1st send: no prior embedding -> pushes directly to roulette_live
    r1 = app.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert r1["sent_live"] is True
    assert r1["morphing"] is False
    assert pushed_events[-1][0] == LIVE_AUDITION_PRESET_ID
    tok_quiet = r1["tokens"]

    # 2nd send: full SLERP morph to loud_id completes monotonically
    r2 = app.send_to_a2a(track_id=loud_id, start_sec=0.0)
    assert r2["sent_live"] is True
    assert r2["morphing"] is True
    assert r2["morph_steps"] >= 3
    assert app.wait_for_morph(timeout=3.0) is True
    assert app.morph_status()["span_sec"] is None
    morph_seq = pushed_events[1:]
    assert len(morph_seq) == r2["morph_steps"]
    assert morph_seq[0][0] == MORPH_SLOT_A_ID
    assert morph_seq[-1][0] == LIVE_AUDITION_PRESET_ID
    assert morph_seq[-1][1] == r2["tokens"]
    t0_path = [tok_quiet[0], *[toks[0] for _, toks, _ in morph_seq]]
    assert all(a < b for a, b in zip(t0_path[:-1], t0_path[1:], strict=True))

    # Rehearse the same route in reverse with a first-to-last span. Resetting the
    # session while a morph is running must not shorten the already captured plan.
    app.set_prompt_span(1)
    slow = app.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert slow["morphing"] and slow["span_sec"] == 1
    app.set_prompt_span(None)
    assert app.wait_for_morph(timeout=3.0)
    timing = app.morph_status()
    assert timing["span_sec"] == 1 and timing["state"] == "done"
    assert len(timing["dispatch_sec"]) == slow["morph_steps"]
    assert timing["dispatch_sec"][0] == 0.0
    assert timing["dispatch_sec"][-1] >= 0.99
    app.set_prompt_span(8)
    explicit = app.send_to_a2a(track_id=loud_id, start_sec=0.0, morph_sec=0.08)
    assert explicit["span_sec"] is None and app.wait_for_morph(timeout=3.0)
    app.set_prompt_span(None)

    # T1: Real mid-flight cancellation with a 0.2 s step (5 steps / 1.0 s)
    # Block briefly inside stone 2 push while cancelling to verify cancel waits out in-flight push
    # and NO push occurs after cancel_active_morph() returns.
    cancel_start_idx = len(pushed_events)
    block_on_push_index.append(cancel_start_idx + 1)  # stone 2
    r3 = app.send_to_a2a(
        track_id=quiet_id, start_sec=0.0, smooth_morph=True, morph_sec=1.0, morph_steps=5
    )
    assert r3["morphing"] is True
    assert r3["morph_steps"] == 5
    assert stone2_entered.wait(timeout=2.0), "Worker should have entered stone 2"

    cancel_done = threading.Event()

    def _do_cancel() -> None:
        app.cancel_active_morph()
        cancel_done.set()

    cancel_thread = threading.Thread(target=_do_cancel, daemon=True)
    cancel_thread.start()
    time.sleep(0.05)
    # Release stone 2 so cancel can finish waiting out the in-flight push
    release_stone2.set()
    assert cancel_done.wait(timeout=2.0)
    count_after_cancel = len(pushed_events)

    assert app.wait_for_morph(timeout=3.0) is True
    time.sleep(0.25)
    assert len(pushed_events) == count_after_cancel, (
        "No push may occur after cancel_active_morph() returns (T1)"
    )
    assert (count_after_cancel - cancel_start_idx) < r3["morph_steps"], (
        "Cancellation must stop the morph before all stones are pushed"
    )
    assert app.morph_status()["state"] == "cancelled"


def test_stopgap_guard_stops_morph_when_live_prompt_changes_externally(tmp_path: Path) -> None:
    """T2 / F5: if bridge status reports another promptId after stone 2, worker stops."""
    quiet_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_01_quiet_jam__s001"
    loud_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_02_peak_jam__s001"
    sr = TARGET_SAMPLE_RATE
    t = np.arange(14 * sr, dtype=np.float64) / float(sr)
    for sdir, amp in ((quiet_dir, 0.04), (loud_dir, 0.45)):
        sig = (amp * np.sin(2.0 * np.pi * 110.0 * t))[:, None]
        stereo = np.repeat(sig, 2, axis=1).astype(np.float32)
        write_pcm_48k(sdir / "drums.wav", stereo, subtype="PCM_16")
        write_pcm_48k(sdir / "bass.wav", stereo * 0.5, subtype="PCM_16")
        write_pcm_48k(sdir / "other.wav", stereo * 0.25, subtype="PCM_16")

    store = PromptIndexStore(tmp_path / "t2.sqlite")
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    with store._connect() as conn:
        tracks = {
            str(r[1]): str(r[0])
            for r in conn.execute("SELECT track_id, song FROM tracks").fetchall()
        }
    quiet_id = next(tid for name, tid in tracks.items() if "Quiet" in name)
    loud_id = next(tid for name, tid in tracks.items() if "Peak" in name)

    presets_dir = tmp_path / "a2a_presets"
    morph_pushes: list[str] = []
    live_state: dict[str, object] = {"promptId": "", "prompt": "", "mulanTokens": []}
    in_morph = False

    def hijacked_http_get(url: str, timeout: float) -> tuple[int, str]:
        if url.endswith("/api/status"):
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_custom",
                            "roles": ["bass", "drums", "other"],
                            **live_state,
                        },
                    }
                ),
            )
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        live_state["promptId"] = pid
        live_state["prompt"] = data["title"]
        live_state["mulanTokens"] = data["tokens"]
        if in_morph:
            morph_pushes.append(pid)
            if len(morph_pushes) == 2:
                # External writer (e.g. ladder rung click) takes over right after stone 2!
                live_state["promptId"] = "external_ladder_rung_peak"
                live_state["prompt"] = "External Ladder Peak"
                live_state["mulanTokens"] = [900, 901, 902, 903, -1, -1, -1, -1, -1, -1, -1, -1]
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": pid,
                        "prompt": data["title"],
                        "mulanTokens": data["tokens"],
                    },
                }
            ),
        )

    app = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved",
        presets_dir=presets_dir,
        style_encoder=_FakeStyleEncoder(),
        http_get=hijacked_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.08,
        default_morph_steps=5,
    )

    assert app.send_to_a2a(track_id=quiet_id, start_sec=0.0)["sent_live"] is True
    in_morph = True
    r2 = app.send_to_a2a(track_id=loud_id, start_sec=0.0)
    assert r2["morphing"] is True
    assert app.wait_for_morph(timeout=3.0) is True
    assert morph_pushes == [MORPH_SLOT_A_ID, MORPH_SLOT_B_ID], (
        f"Worker must stop after stone 2 when live prompt changes; got {morph_pushes}"
    )
    assert app.morph_status()["state"] == "superseded"


def test_resolve_morph_start_tiers_and_style_resolution_parsing(tmp_path: Path) -> None:
    """T3 / Q2.2: stale cache never morphs from A; tier 2 decodes live tokens via codebook."""
    quiet_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_01_quiet_jam__s001"
    loud_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_02_peak_jam__s001"
    sr = TARGET_SAMPLE_RATE
    t = np.arange(14 * sr, dtype=np.float64) / float(sr)
    for sdir, amp in ((quiet_dir, 0.04), (loud_dir, 0.45)):
        sig = (amp * np.sin(2.0 * np.pi * 110.0 * t))[:, None]
        stereo = np.repeat(sig, 2, axis=1).astype(np.float32)
        write_pcm_48k(sdir / "drums.wav", stereo, subtype="PCM_16")
        write_pcm_48k(sdir / "bass.wav", stereo * 0.5, subtype="PCM_16")
        write_pcm_48k(sdir / "other.wav", stereo * 0.25, subtype="PCM_16")

    store = PromptIndexStore(tmp_path / "t3.sqlite")
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    with store._connect() as conn:
        tracks = {
            str(r[1]): str(r[0])
            for r in conn.execute("SELECT track_id, song FROM tracks").fetchall()
        }
    quiet_id = next(tid for name, tid in tracks.items() if "Quiet" in name)
    loud_id = next(tid for name, tid in tracks.items() if "Peak" in name)

    presets_dir = tmp_path / "a2a_presets"
    pushes: list[tuple[str, list[int]]] = []
    live_state: dict[str, object] = {
        "promptId": "",
        "prompt": "",
        "mulanTokens": [],
        "knobs": {"style_resolution": 2.0},
    }

    def status_http_get(url: str, timeout: float) -> tuple[int, str]:
        if url.endswith("/api/status"):
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_custom",
                            "roles": ["bass", "drums", "other"],
                            **live_state,
                        },
                    }
                ),
            )
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        pushes.append((pid, data["tokens"]))
        live_state["promptId"] = pid
        live_state["prompt"] = data["title"]
        live_state["mulanTokens"] = data["tokens"]
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": pid,
                        "prompt": data["title"],
                        "mulanTokens": data["tokens"],
                    },
                }
            ),
        )

    # Part A: Tier 3 (no codebook) -> external prompt change disables morph and sends B directly
    app_no_cb = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved_a",
        presets_dir=presets_dir,
        style_encoder=_FakeStyleEncoder(),
        http_get=status_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.05,
        default_morph_steps=5,
    )
    bs = app_no_cb.bridge_status()
    assert bs["style_resolution"] == 2

    r_a = app_no_cb.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert r_a["sent_live"] is True

    # Simulate external ladder rung change on bridge (neither promptId nor tokens match A)
    live_state["promptId"] = "ladder_rung_mid"
    live_state["prompt"] = "Ladder Mid"
    live_state["mulanTokens"] = [250, 257, 264, 271, -1, -1, -1, -1, -1, -1, -1, -1]
    pushes.clear()

    r_b = app_no_cb.send_to_a2a(track_id=loud_id, start_sec=0.0)
    assert r_b["sent_live"] is True
    assert r_b["morphing"] is False, "Tier 3 without codebook must send B directly with no morph"
    assert len(pushes) == 1
    assert pushes[0][0] == LIVE_AUDITION_PRESET_ID
    assert pushes[0][1] == r_b["tokens"]

    # Also test same promptId ('roulette_live') with DIFFERENT live tokens -> cache rejected!
    live_state["promptId"] = LIVE_AUDITION_PRESET_ID
    live_state["mulanTokens"] = [10, 17, 24, 31, -1, -1, -1, -1, -1, -1, -1, -1]
    pushes.clear()
    r_b2 = app_no_cb.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert r_b2["morphing"] is False
    assert len(pushes) == 1 and pushes[0][0] == LIVE_AUDITION_PRESET_ID

    # Part B: Tier 2 (with synthetic 4-d codebook matching _FakeStyleEncoder's angle map)
    cb = np.zeros((12, 1024, 4), dtype=np.float32)
    for tok in range(1024):
        ang = (tok / 500.0) * (np.pi / 2.0)
        cb[0, tok] = np.array([np.cos(ang), np.sin(ang), 0.1, 0.1], dtype=np.float32)

    app_cb = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved_b",
        presets_dir=presets_dir,
        style_encoder=_FakeStyleEncoder(),
        http_get=status_http_get,
        codebook=cb,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.05,
        default_morph_steps=5,
    )
    # Push A (quiet, token[0] ~ low angle)
    live_state["promptId"] = ""
    live_state["mulanTokens"] = []
    r_cb_a = app_cb.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    tok_a0 = r_cb_a["tokens"][0]

    # External prompt C sits at tok0=300 (far above quiet tok_a0, below peak loud tok_b0)
    live_state["promptId"] = "external_mid_preset"
    live_state["prompt"] = "External Mid"
    live_state["mulanTokens"] = [300, 307, 314, 321, -1, -1, -1, -1, -1, -1, -1, -1]
    pushes.clear()

    r_cb_b = app_cb.send_to_a2a(track_id=loud_id, start_sec=0.0)
    assert r_cb_b["morphing"] is True
    assert app_cb.wait_for_morph(timeout=3.0) is True
    first_stone_tok0 = pushes[0][1][0]
    assert first_stone_tok0 > 300, (
        f"Tier 2 morph must start from decoded live C (300), not stale A ({tok_a0}); "
        f"first stone had tok0={first_stone_tok0}"
    )


def test_overlapping_send_direct_path_cancels_in_flight_morph_worker(tmp_path: Path) -> None:
    """T4 / R7: second thread taking direct push cancels first thread's morph cleanly."""
    import threading
    import time

    quiet_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_01_quiet_jam__s001"
    loud_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_02_peak_jam__s001"
    sr = TARGET_SAMPLE_RATE
    t = np.arange(14 * sr, dtype=np.float64) / float(sr)
    for sdir, amp in ((quiet_dir, 0.04), (loud_dir, 0.45)):
        sig = (amp * np.sin(2.0 * np.pi * 110.0 * t))[:, None]
        stereo = np.repeat(sig, 2, axis=1).astype(np.float32)
        write_pcm_48k(sdir / "drums.wav", stereo, subtype="PCM_16")
        write_pcm_48k(sdir / "bass.wav", stereo * 0.5, subtype="PCM_16")
        write_pcm_48k(sdir / "other.wav", stereo * 0.25, subtype="PCM_16")

    store = PromptIndexStore(tmp_path / "t4.sqlite")
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    with store._connect() as conn:
        tracks = {
            str(r[1]): str(r[0])
            for r in conn.execute("SELECT track_id, song FROM tracks").fetchall()
        }
    quiet_id = next(tid for name, tid in tracks.items() if "Quiet" in name)
    loud_id = next(tid for name, tid in tracks.items() if "Peak" in name)

    presets_dir = tmp_path / "a2a_presets"
    pushes: list[tuple[str, list[int], str]] = []
    pushes_lock = threading.Lock()
    t1_encoding = threading.Event()
    release_t1_encode = threading.Event()
    pause_next_encode = False

    class _PausingEncoder(_FakeStyleEncoder):
        def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
            nonlocal pause_next_encode
            if pause_next_encode:
                pause_next_encode = False
                t1_encoding.set()
                release_t1_encode.wait(timeout=3.0)
            return super().embed_audio(wav_48k)

    def thread_http_get(url: str, timeout: float) -> tuple[int, str]:
        if url.endswith("/api/status"):
            with pushes_lock:
                pid, toks, title = pushes[-1] if pushes else ("", [], "")
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_custom",
                            "roles": ["bass", "drums", "other"],
                            "promptId": pid,
                            "prompt": title,
                            "mulanTokens": toks,
                        },
                    }
                ),
            )
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        with pushes_lock:
            pushes.append((pid, data["tokens"], data["title"]))
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": pid,
                        "prompt": data["title"],
                        "mulanTokens": data["tokens"],
                    },
                }
            ),
        )

    app = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved",
        presets_dir=presets_dir,
        style_encoder=_PausingEncoder(),
        http_get=thread_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.4,
        default_morph_steps=5,
    )

    # Prime with quiet_id so thread 1 will morph quiet -> loud
    r0 = app.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert r0["sent_live"] is True
    tok_quiet = r0["tokens"]

    # Thread 1 enters send_to_a2a (smooth morph -> loud_id) and pauses inside embed_audio
    pause_next_encode = True
    t1_res: dict[str, object] = {}
    t2_res: dict[str, object] = {}

    def _run_t1() -> None:
        t1_res.update(
            app.send_to_a2a(
                track_id=loud_id, start_sec=0.0, smooth_morph=True, morph_sec=0.4, morph_steps=5
            )
        )

    def _run_t2() -> None:
        # Direct push back to quiet_id arrives while Thread 1 holds _send_lock!
        t2_res.update(app.send_to_a2a(track_id=quiet_id, start_sec=0.0, smooth_morph=False))

    th1 = threading.Thread(target=_run_t1, daemon=True)
    th1.start()
    assert t1_encoding.wait(timeout=2.0)

    # Thread 2 calls send_to_a2a while Thread 1 is encoding (so Thread 2's pre-lock cancel sees nothing)
    th2 = threading.Thread(target=_run_t2, daemon=True)
    th2.start()
    time.sleep(0.05)  # let Thread 2 run pre-lock cancel and block on _send_lock

    release_t1_encode.set()
    th1.join(timeout=3.0)
    th2.join(timeout=3.0)
    assert t1_res.get("morphing") is True
    assert t2_res.get("sent_live") is True

    with pushes_lock:
        count_after_t2 = len(pushes)
        last_after_t2 = pushes[-1]

    assert app.wait_for_morph(timeout=3.0) is True
    time.sleep(0.25)
    with pushes_lock:
        assert len(pushes) == count_after_t2, (
            "Thread 1's morph worker must push nothing after Thread 2's direct push returns (R7)"
        )
    assert last_after_t2[0] == LIVE_AUDITION_PRESET_ID
    assert last_after_t2[1] == tok_quiet


def test_codebook_extraction_config_resolution_and_rvq_verification(tmp_path: Path) -> None:
    """WP3 item 2: extract codebook from safetensors on CPU, verify >=100 embeddings, save .npy."""
    from safetensors.numpy import save_file

    from mrt3_goose.prompts.codebook import (
        CODEBOOK_LEVELS,
        CODEBOOK_RAW_VOCAB,
        CODEBOOK_RESERVED_OFFSET,
        CODEBOOK_TENSOR_KEY,
        CODEBOOK_VOCAB,
        build_codebook_artifact,
        decode_tokens_to_embedding,
        load_codebook,
        resolve_checkpoint_path,
        resolve_codebook_path,
        rvq_tokenize,
    )

    dim = 16
    rng = np.random.default_rng(123)
    table = np.zeros((CODEBOOK_LEVELS, CODEBOOK_RAW_VOCAB, dim), dtype=np.float32)
    table[:, CODEBOOK_RESERVED_OFFSET:, :] = (
        rng.standard_normal((CODEBOOK_LEVELS, CODEBOOK_VOCAB, dim)).astype(np.float32) * 0.15
    )
    ckpt = tmp_path / "synthetic_mrt3_base.safetensors"
    save_file({CODEBOOK_TENSOR_KEY: table.reshape(-1, dim)}, str(ckpt))

    cfg_yaml = tmp_path / "codebook_cfg.yaml"
    out_npy = tmp_path / "musiccoca_rvq_codebook.npy"
    cfg_yaml.write_text(
        f"checkpoint: {ckpt}\ncodebook_path: {out_npy}\n", encoding="utf-8"
    )
    assert resolve_checkpoint_path(config_path=cfg_yaml) == ckpt
    assert resolve_codebook_path(config_path=cfg_yaml) == out_npy

    expected_cb = table[:, CODEBOOK_RESERVED_OFFSET:, :]

    class _RefRvqEncoder:
        def embed_audio(self, wav_48k: np.ndarray) -> np.ndarray:
            raise NotImplementedError

        def tokenize(self, embedding: np.ndarray) -> list[int]:
            return rvq_tokenize(expected_cb, embedding)

    embs = [l2_normalize(rng.standard_normal(dim)) for _ in range(105)]
    report = build_codebook_artifact(
        checkpoint_path=ckpt,
        output_path=out_npy,
        verify_count=100,
        encoder=_RefRvqEncoder(),
        embeddings=embs,
    )
    assert report["checked"] == 105
    assert report["exact_matches"] == 105
    assert report["mismatches"] == 0
    assert out_npy.is_file()

    loaded = load_codebook(out_npy)
    assert loaded.shape == (CODEBOOK_LEVELS, CODEBOOK_VOCAB, dim)
    assert np.allclose(loaded, expected_cb)
    toks = rvq_tokenize(loaded, embs[0])
    decoded = decode_tokens_to_embedding(loaded, toks[:4])
    assert decoded.shape == (dim,)
    assert abs(float(np.linalg.norm(decoded)) - 1.0) < 1e-5


def test_python_morph_uses_epoch_keep_roles_412_and_cancel_morph_endpoint(tmp_path: Path) -> None:
    """WP4.5 / F2 & F3: owner=roulette, if_epoch, roles=keep, 412 -> superseded, /api/cancel_morph, status morph block."""
    import threading
    import time
    from urllib.parse import parse_qs, urlparse

    quiet_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_01_quiet_jam__s001"
    loud_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_02_peak_jam__s001"
    sr = TARGET_SAMPLE_RATE
    t = np.arange(14 * sr, dtype=np.float64) / float(sr)
    for sdir, amp in ((quiet_dir, 0.04), (loud_dir, 0.45)):
        sig = (amp * np.sin(2.0 * np.pi * 110.0 * t))[:, None]
        stereo = np.repeat(sig, 2, axis=1).astype(np.float32)
        write_pcm_48k(sdir / "drums.wav", stereo, subtype="PCM_16")
        write_pcm_48k(sdir / "bass.wav", stereo * 0.5, subtype="PCM_16")
        write_pcm_48k(sdir / "other.wav", stereo * 0.25, subtype="PCM_16")

    store = PromptIndexStore(tmp_path / "wp4.sqlite")
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    with store._connect() as conn:
        tracks = {
            str(r[1]): str(r[0])
            for r in conn.execute("SELECT track_id, song FROM tracks").fetchall()
        }
    quiet_id = next(tid for name, tid in tracks.items() if "Quiet" in name)
    loud_id = next(tid for name, tid in tracks.items() if "Peak" in name)

    presets_dir = tmp_path / "a2a_presets"
    bridge_epoch = 10
    bridge_owner = "anon"
    live_pid = ""
    live_title = ""
    live_toks: list[int] = []
    seen_preset_urls: list[str] = []
    supersede_after_push: list[int] = []
    lock = threading.Lock()

    def epoch_bridge_http(url: str, timeout: float) -> tuple[int, str]:
        nonlocal bridge_epoch, bridge_owner, live_pid, live_title, live_toks
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        with lock:
            if parsed.path == "/api/status":
                return (
                    200,
                    json.dumps(
                        {
                            "ok": True,
                            "connected": True,
                            "prompt_epoch": bridge_epoch,
                            "prompt_owner": bridge_owner,
                            "state": {
                                "model": "mrt3_custom",
                                "roles": ["bass", "drums"],
                                "promptId": live_pid,
                                "prompt": live_title,
                                "mulanTokens": live_toks,
                                "knobs": {"style_resolution": 4.0},
                            },
                        }
                    ),
                )
            seen_preset_urls.append(url)
            if_epoch_raw = qs.get("if_epoch", [None])[0]
            if if_epoch_raw is not None:
                if int(if_epoch_raw) != bridge_epoch:
                    return (
                        412,
                        json.dumps(
                            {
                                "ok": False,
                                "superseded": True,
                                "connected": True,
                                "prompt_epoch": bridge_epoch,
                                "prompt_owner": bridge_owner,
                            }
                        ),
                    )
            else:
                bridge_epoch += 1
                bridge_owner = qs.get("owner", ["anon"])[0]
            pid = qs["id"][0]
            data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
            live_pid = pid
            live_title = data["title"]
            live_toks = data["tokens"]
            if supersede_after_push and len(seen_preset_urls) == supersede_after_push[0]:
                # Simulate external takeover bumping bridge epoch while status still lags!
                bridge_epoch += 1
                bridge_owner = "console-preset"
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "delivered": True,
                        "prompt_epoch": bridge_epoch,
                        "prompt_owner": bridge_owner,
                        "state": {
                            "promptId": live_pid,
                            "prompt": live_title,
                            "mulanTokens": live_toks,
                        },
                    }
                ),
            )

    app = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved",
        presets_dir=presets_dir,
        style_encoder=_FakeStyleEncoder(),
        http_get=epoch_bridge_http,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.1,
        default_morph_steps=5,
    )

    # 1. Direct push uses owner=roulette and roles=keep (since bridge reports prompt_epoch)
    r1 = app.send_to_a2a(track_id=quiet_id, start_sec=0.0, pin_roles=True)
    assert r1["sent_live"] is True
    assert "owner=roulette" in seen_preset_urls[-1]
    assert "roles=keep" in seen_preset_urls[-1]
    assert "if_epoch=" not in seen_preset_urls[-1]

    # 2. Morph where stone 2 succeeds and bridge epoch bumps before stone 3 -> stone 3 gets 412,
    # worker exits cleanly with NO fallback push and state == "superseded"
    start_url_idx = len(seen_preset_urls)
    supersede_after_push.append(start_url_idx + 2)  # bump epoch right after stone 2
    r2 = app.send_to_a2a(track_id=loud_id, start_sec=0.0, pin_roles=True)
    assert r2["morphing"] is True
    assert app.wait_for_morph(timeout=3.0) is True
    morph_urls = seen_preset_urls[start_url_idx:]
    assert len(morph_urls) == 3, f"Expected stone1, stone2, 412-stone3 only (no fallback); got {morph_urls}"
    assert "owner=roulette" in morph_urls[0] and "if_epoch=" not in morph_urls[0]
    assert "roles=keep" in morph_urls[0]
    assert "if_epoch=" in morph_urls[1] and "roles=keep" in morph_urls[1]
    assert "if_epoch=" in morph_urls[2]
    assert app.morph_status()["state"] == "superseded"

    # 3. HTTP routes: GET /api/a2a/status includes morph block; POST /api/cancel_morph stop & finish
    class _FakeServer:
        def __init__(self, app_inst: PromptRouletteApp) -> None:
            self.app = app_inst
            self.allow_non_loopback = False

    def _dispatch(method: str, path: str, body: bytes = b"") -> tuple[int, dict[str, object]]:
        h = _PromptRouletteHandler.__new__(_PromptRouletteHandler)
        h.server = _FakeServer(app)  # type: ignore[assignment]
        h.path = path
        h.request_version = "HTTP/1.1"
        h.client_address = ("127.0.0.1", 12345)
        msg = Message()
        msg["Host"] = "127.0.0.1:8765"
        if method == "POST":
            msg["Content-Type"] = "application/json"
            msg["Content-Length"] = str(len(body))
        h.headers = msg
        h.rfile = io.BytesIO(body)
        h.wfile = io.BytesIO()
        codes: list[int] = []
        h.send_response = lambda code, _m=None: codes.append(int(code))  # type: ignore[method-assign]
        h.send_header = lambda _k, _v: None  # type: ignore[method-assign]
        h.end_headers = lambda: None  # type: ignore[method-assign]
        getattr(h, f"do_{method}")()
        return codes[0], json.loads(h.wfile.getvalue().decode("utf-8"))

    code_st, st_body = _dispatch("GET", "/api/a2a/status")
    assert code_st == 200
    assert "morph" in st_body and st_body["morph"]["state"] == "superseded"  # type: ignore[index]

    # Cancel when idle is idempotent and returns was_active=False
    code_idle, idle_body = _dispatch("POST", "/api/cancel_morph", b'{"mode":"stop"}')
    assert code_idle == 200
    assert idle_body["ok"] is True
    assert idle_body["was_active"] is False

    # Start a slow morph, cancel with mode="stop"
    supersede_after_push.clear()
    app.send_to_a2a(track_id=quiet_id, start_sec=0.0, smooth_morph=False)
    r_slow = app.send_to_a2a(
        track_id=loud_id, start_sec=0.0, smooth_morph=True, morph_sec=1.0, morph_steps=5
    )
    assert r_slow["morphing"] is True
    code_stop, stop_body = _dispatch(
        "POST", "/api/cancel_morph", b'{"mode":"stop","reason":"rung click"}'
    )
    assert code_stop == 200
    assert stop_body["ok"] is True
    assert stop_body["was_active"] is True
    assert stop_body["mode"] == "stop"
    assert stop_body["target_preset_id"] == LIVE_AUDITION_PRESET_ID
    assert stop_body["live_preset_id"] == MORPH_SLOT_A_ID
    count_after_stop = len(seen_preset_urls)
    assert app.wait_for_morph(timeout=3.0) is True
    time.sleep(0.25)
    assert len(seen_preset_urls) == count_after_stop

    # Start another slow morph, cancel with mode="finish" -> pushes final target as takeover
    app.send_to_a2a(track_id=quiet_id, start_sec=0.0, smooth_morph=False)
    r_fin = app.send_to_a2a(
        track_id=loud_id, start_sec=0.0, smooth_morph=True, morph_sec=1.0, morph_steps=5
    )
    assert r_fin["morphing"] is True
    code_fin, fin_body = _dispatch("POST", "/api/cancel_morph", b'{"mode":"finish"}')
    assert code_fin == 200
    assert fin_body["ok"] is True
    assert fin_body["was_active"] is True
    assert fin_body["mode"] == "finish"
    assert fin_body["live_preset_id"] == LIVE_AUDITION_PRESET_ID
    assert live_pid == LIVE_AUDITION_PRESET_ID
    assert live_toks == r_fin["tokens"]
    assert app.wait_for_morph(timeout=3.0) is True


def test_morph_push_failure_falls_back_to_final_target_and_records_failed_state(
    tmp_path: Path,
) -> None:
    """T5 / R8: timeout is 6.5 s; if stone 3 raises, push final target once and record failed."""
    quiet_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_01_quiet_jam__s001"
    loud_dir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_02_peak_jam__s001"
    sr = TARGET_SAMPLE_RATE
    t = np.arange(14 * sr, dtype=np.float64) / float(sr)
    for sdir, amp in ((quiet_dir, 0.04), (loud_dir, 0.45)):
        sig = (amp * np.sin(2.0 * np.pi * 110.0 * t))[:, None]
        stereo = np.repeat(sig, 2, axis=1).astype(np.float32)
        write_pcm_48k(sdir / "drums.wav", stereo, subtype="PCM_16")
        write_pcm_48k(sdir / "bass.wav", stereo * 0.5, subtype="PCM_16")
        write_pcm_48k(sdir / "other.wav", stereo * 0.25, subtype="PCM_16")

    store = PromptIndexStore(tmp_path / "t5.sqlite")
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    with store._connect() as conn:
        tracks = {
            str(r[1]): str(r[0])
            for r in conn.execute("SELECT track_id, song FROM tracks").fetchall()
        }
    quiet_id = next(tid for name, tid in tracks.items() if "Quiet" in name)
    loud_id = next(tid for name, tid in tracks.items() if "Peak" in name)

    presets_dir = tmp_path / "a2a_presets"
    push_timeouts: list[float] = []
    morph_pushes: list[tuple[str, list[int], str]] = []
    live_state_t5: list[tuple[str, list[int], str]] = []
    in_morph = False
    morph_push_attempt = 0

    def flaky_http_get(url: str, timeout: float) -> tuple[int, str]:
        nonlocal morph_push_attempt
        if url.endswith("/api/status"):
            if live_state_t5:
                pid, toks, title = live_state_t5[-1]
            else:
                pid, toks, title = "", [], ""
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_custom",
                            "roles": ["bass", "drums", "other"],
                            "promptId": pid,
                            "prompt": title,
                            "mulanTokens": toks,
                        },
                    }
                ),
            )
        push_timeouts.append(timeout)
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        toks = data["tokens"]
        title = data["title"]
        if in_morph:
            morph_push_attempt += 1
            if morph_push_attempt == 3:
                raise TimeoutError("simulated bridge timeout on stone 3")
        morph_pushes.append((pid, toks, title))
        live_state_t5.append((pid, toks, title))
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {"promptId": pid, "prompt": title, "mulanTokens": toks},
                }
            ),
        )

    app = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved",
        presets_dir=presets_dir,
        style_encoder=_FakeStyleEncoder(),
        http_get=flaky_http_get,
        verify_poll_delay_sec=0.0,
        verify_max_polls=2,
        default_smooth_morph=True,
        default_morph_sec=0.05,
        default_morph_steps=5,
    )

    r1 = app.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert r1["sent_live"] is True
    assert push_timeouts[-1] == 6.5

    in_morph = True
    morph_pushes.clear()
    r2 = app.send_to_a2a(track_id=loud_id, start_sec=0.0)
    assert r2["morphing"] is True
    assert app.wait_for_morph(timeout=3.0) is True

    # Attempts: stone 1 (ok), stone 2 (ok), stone 3 (raises), then EXACTLY ONE fallback push of final target
    assert all(t == 6.5 for t in push_timeouts)
    assert len(morph_pushes) == 3, f"Expected stone1, stone2, fallback final; got {morph_pushes}"
    assert morph_pushes[-1][0] == LIVE_AUDITION_PRESET_ID
    assert morph_pushes[-1][1] == r2["tokens"]
    st = app.morph_status()
    assert st["state"] == "failed"
    assert "timeout" in st["error"].lower()

    # Stone 1 failure also falls back once to final target and records failed
    morph_pushes.clear()
    morph_push_attempt = 0

    def fail_stone1_http_get(url: str, timeout: float) -> tuple[int, str]:
        nonlocal morph_push_attempt
        if url.endswith("/api/status"):
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "model": "mrt3_custom",
                            "roles": ["bass", "drums", "other"],
                            "promptId": LIVE_AUDITION_PRESET_ID,
                            "prompt": "",
                            "mulanTokens": r2["tokens"],
                        },
                    }
                ),
            )
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        morph_push_attempt += 1
        if morph_push_attempt == 1:
            raise TimeoutError("stone 1 timed out")
        morph_pushes.append((pid, data["tokens"], data["title"]))
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": pid,
                        "prompt": data["title"],
                        "mulanTokens": data["tokens"],
                    },
                }
            ),
        )

    app._http_get = fail_stone1_http_get
    r3 = app.send_to_a2a(track_id=quiet_id, start_sec=0.0)
    assert r3["morphing"] is False
    assert r3["sent_live"] is True
    assert len(morph_pushes) == 1
    assert morph_pushes[0][0] == LIVE_AUDITION_PRESET_ID
    assert morph_pushes[0][1] == r3["tokens"]
    st3 = app.morph_status()
    assert st3["state"] == "failed"
    assert "stone 1" in st3["error"].lower()


def test_push_verification_uses_unique_title_and_first_three_tokens(tmp_path: Path) -> None:
    """Silent failure 2 & F3: unique title per push, verify first 3 tokens, use tokens_matched."""
    sdir = tmp_path / "slices" / "raw_flac_cotter26__2026_04_10_asheville_04_rockdale__s001"
    _make_demixed_slice(sdir, dur_sec=16.0)
    store = PromptIndexStore(tmp_path / "verify.sqlite")
    store.index_sources(demixed_roots=[tmp_path / "slices"], workers=1)
    rolled = store.sample_window(source_mode=SOURCE_DEMIXED_ACCOMP)
    assert rolled is not None

    presets_dir = tmp_path / "a2a_presets"
    target_tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]

    # Case 1: bridge reports matching promptId='roulette_live', but STALE tokens -> MUST NOT be sent_live
    def stale_tokens_http(url: str, timeout: float) -> tuple[int, str]:
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": LIVE_AUDITION_PRESET_ID,
                        "prompt": "Old Stale Title",
                        "roles": ["bass", "drums", "other"],
                        "mulanTokens": [999, 998, 997, 996, -1, -1, -1, -1, -1, -1, -1, -1],
                    },
                }
            ),
        )

    app_stale = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved1",
        presets_dir=presets_dir,
        token_encoder=lambda _wav: list(target_tokens),
        http_get=stale_tokens_http,
        verify_poll_delay_sec=0.0,
        verify_max_polls=1,
    )
    res_stale = app_stale.send_to_a2a(
        track_id=rolled.track_id, start_sec=rolled.start_sec, smooth_morph=False
    )
    assert res_stale["delivered"] is True
    assert res_stale["tokens_matched"] is False
    assert res_stale["verified_applied"] is False
    assert res_stale["sent_live"] is False

    # Case 2: first 3 tokens match, 4th token drifted (Hello A2A auto-increment), unique titles per push
    seen_titles: list[str] = []

    def drifted_4th_token_http(url: str, timeout: float) -> tuple[int, str]:
        if url.endswith("/api/status"):
            return (
                200,
                json.dumps(
                    {
                        "ok": True,
                        "connected": True,
                        "state": {
                            "promptId": "",
                            "prompt": "",
                            "roles": ["bass", "drums", "other"],
                            "mulanTokens": [],
                        },
                    }
                ),
            )
        pid = url.split("id=")[1].split("&")[0]
        data = json.loads((presets_dir / f"{pid}.json").read_text(encoding="utf-8"))
        seen_titles.append(data["title"])
        drifted = [10, 20, 30, 999, -1, -1, -1, -1, -1, -1, -1, -1]
        return (
            200,
            json.dumps(
                {
                    "ok": True,
                    "connected": True,
                    "delivered": True,
                    "state": {
                        "promptId": pid,
                        "prompt": data["title"],
                        "mulanTokens": drifted,
                    },
                }
            ),
        )

    app_ok = PromptRouletteApp(
        store=store,
        save_dir=tmp_path / "saved2",
        presets_dir=presets_dir,
        token_encoder=lambda _wav: list(target_tokens),
        http_get=drifted_4th_token_http,
        verify_poll_delay_sec=0.0,
        verify_max_polls=1,
    )
    r_a = app_ok.send_to_a2a(
        track_id=rolled.track_id, start_sec=rolled.start_sec, smooth_morph=False
    )
    r_b = app_ok.send_to_a2a(
        track_id=rolled.track_id, start_sec=rolled.start_sec, smooth_morph=False
    )
    assert r_a["tokens_matched"] is True
    assert r_a["verified_applied"] is True
    assert r_a["sent_live"] is True
    assert len(seen_titles) == 2
    assert seen_titles[0] != seen_titles[1], f"Every push must have a unique title: {seen_titles}"

