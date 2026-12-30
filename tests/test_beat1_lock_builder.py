"""WP5 tests for scripts/build_real_loops_batch.py: Beat-1 Stage A lock, diagnostics,
--only finalize filtering, required --media-root, and two-stem default mix logic.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = REPO_ROOT / "scripts" / "build_real_loops_batch.py"
SR = 48_000


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_real_loops_batch", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _add_drum_hit(buf: np.ndarray, t_sec: float, freq_hz: float, amp: float, dur_ms: float = 8.0) -> None:
    """Inject a crisp percussive tone burst starting at t_sec (48 kHz stereo)."""
    i0 = int(round(t_sec * SR))
    n = int(round(dur_ms * SR / 1000.0))
    if i0 < 0 or i0 + n > len(buf):
        return
    t = np.arange(n, dtype=np.float32) / SR
    # Sharp attack + short decay yields ~0.5 ms FWHM in oenv (matching real demixed drums)
    env = np.exp(-t / (dur_ms * 0.00018))
    wave = (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf[i0 : i0 + n, 0] += wave
    buf[i0 : i0 + n, 1] += wave


def _make_synthetic_48k_track(
    bpm: float = 100.0,
    total_bars: int = 8,
    approx_t0: float = 2.0,
    true_phase_offset_ms: float = 0.5,
    offbeat_amp_mult: float = 0.0,
    offbeat_every_n_beats: int = 2,
    offbeat_subdiv: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict], float]:
    """Build a synthetic 48 kHz stereo (drums, bass, guitar, other) fixture.

    Because oenv's centered 192-sample (4 ms) RMS boxcar peaks 2.0 ms (96 samples)
    before a step-onset burst, placing burst starts at `true_t0 + 2.0 ms` puts the
    exact onset-envelope peak at `true_t0`.
    """
    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s
    dur_s = approx_t0 + total_bars * bar_s + 3.0
    n_samples = int(round(dur_s * SR))

    drums = np.zeros((n_samples, 2), dtype=np.float32)
    bass = np.zeros((n_samples, 2), dtype=np.float32)
    guitar = np.zeros((n_samples, 2), dtype=np.float32)
    other = np.zeros((n_samples, 2), dtype=np.float32)

    true_t0 = approx_t0 + true_phase_offset_ms / 1000.0
    oenv_lead_s = 96.0 / SR  # 2.0 ms lead of centered 192-sample RMS window

    # Steady periodic drums on EVERY beat (kick on 1 & 3, snare on 2 & 4)
    total_beats = total_bars * 4
    for b in range(total_beats):
        t_beat = true_t0 + b * beat_s
        if b % 2 == 0:
            _add_drum_hit(drums, t_beat + oenv_lead_s, freq_hz=70.0, amp=0.55, dur_ms=4.0)
        else:
            _add_drum_hit(drums, t_beat + oenv_lead_s, freq_hz=950.0, amp=0.55, dur_ms=2.5)

        # Optional louder off-beat transient sitting squarely on an exact 1 ms grid point
        if offbeat_amp_mult > 0.0 and (b % offbeat_every_n_beats == 0):
            t_off = approx_t0 + (b + offbeat_subdiv) * beat_s  # exact 1 ms grid point!
            _add_drum_hit(drums, t_off + oenv_lead_s, freq_hz=950.0, amp=0.55 * offbeat_amp_mult, dur_ms=2.0)

    # Clear harmonic progression matching sections so Stage B locks to Bar 0 Beat 1
    chord_freqs = {
        "C": [130.81, 164.81, 196.00, 261.63],
        "G": [98.00, 146.83, 196.00, 246.94],
        "Am": [110.00, 164.81, 220.00, 261.63],
        "F": [87.31, 130.81, 174.61, 220.00],
    }
    sections = [
        {
            "id": "A",
            "name": "A Section",
            "bars": 4,
            "bar_offset_from_tlo": 0,
            "recommendedRung": "groove",
            "recommendedEnergy": 0.45,
            "chords": [
                {"bar": 0, "beat": 0, "beats": 4, "symbol": "C"},
                {"bar": 1, "beat": 0, "beats": 4, "symbol": "G"},
                {"bar": 2, "beat": 0, "beats": 4, "symbol": "Am"},
                {"bar": 3, "beat": 0, "beats": 4, "symbol": "F"},
            ],
        },
        {
            "id": "B",
            "name": "B Section",
            "bars": 4,
            "bar_offset_from_tlo": 4,
            "recommendedRung": "peak",
            "recommendedEnergy": 0.85,
            "chords": [
                {"bar": 0, "beat": 0, "beats": 4, "symbol": "F"},
                {"bar": 1, "beat": 0, "beats": 4, "symbol": "G"},
                {"bar": 2, "beat": 0, "beats": 4, "symbol": "C"},
                {"bar": 3, "beat": 0, "beats": 4, "symbol": "C"},
            ],
        },
    ]

    t_all = np.arange(n_samples, dtype=np.float32) / SR
    for sec in sections:
        b_cur = sec["bar_offset_from_tlo"] * 4
        for ch in sec["chords"]:
            i0 = max(0, int(round((true_t0 + b_cur * beat_s) * SR)))
            i1 = min(n_samples, int(round((true_t0 + (b_cur + ch["beats"]) * beat_s) * SR)))
            freqs = chord_freqs[ch["symbol"]]
            seg_t = t_all[i0:i1]
            sig = np.zeros(len(seg_t), dtype=np.float32)
            for f in freqs[1:]:
                sig += 0.08 * np.sin(2.0 * np.pi * f * seg_t)
            bass_sig = (0.18 * np.sin(2.0 * np.pi * freqs[0] * seg_t)).astype(np.float32)
            guitar[i0:i1, 0] = sig
            guitar[i0:i1, 1] = sig
            other[i0:i1, 0] = sig * 0.7
            other[i0:i1, 1] = sig * 0.7
            bass[i0:i1, 0] = bass_sig
            bass[i0:i1, 1] = bass_sig
            b_cur += ch["beats"]

    return drums, bass, guitar, other, sections, true_t0


def test_stage_a_recovers_off_grid_beat_phase_and_ignores_louder_offbeat_transient() -> None:
    """WP5 item 7: true beat phase falls halfway between 1 ms grid points (2.0005 s) while a
    louder off-beat transient sits squarely on a 1 ms grid point; Stage A must recover the true
    beat phase within 0.5 ms and not snap to the off-beat transient.
    """
    mod = _load_builder()
    drums, bass, guitar, other, sections, true_t0 = _make_synthetic_48k_track(
        bpm=100.0,
        total_bars=8,
        approx_t0=2.0,
        true_phase_offset_ms=0.5,  # halfway between 2.000 s and 2.001 s 1-ms grid points
        offbeat_amp_mult=1.8,      # louder off-beat transient on 1 ms grid every 3rd beat
        offbeat_every_n_beats=3,
        offbeat_subdiv=0.25,       # one 16th note off-beat
    )
    assert drums.shape[1] == 2 and drums.shape == bass.shape == guitar.shape == other.shape

    chosen_t0, diag = mod.snap_beat1_joint(
        drums, bass, guitar, other, sections, bpm=100.0, approx_t0_in_slice=2.0, total_bars=8
    )
    err_ms = abs(chosen_t0 - true_t0) * 1000.0
    assert err_ms <= 0.5, (
        f"Stage A failed to recover off-grid beat phase within 0.5 ms: "
        f"chosen={chosen_t0:.6f}s, true={true_t0:.6f}s, err={err_ms:.2f} ms, diag={diag}"
    )
    assert "stage_a_margin" in diag, "Expected stage_a_margin diagnostic in snap_beat1_joint output"
    assert diag["beat1_far"] is False


def test_beat1_diagnostics_flag_far_and_low_margin() -> None:
    """WP5 item 2: BEAT1_FAR (> 150 ms from scrape estimate) and BEAT1_MARGIN (< 1.15)."""
    mod = _load_builder()

    # 1. BEAT1_FAR: true beat 1 is 220 ms away from approx_t0_in_slice
    drums, bass, guitar, other, sections, true_t0 = _make_synthetic_48k_track(
        bpm=100.0, total_bars=8, approx_t0=2.0, true_phase_offset_ms=220.5
    )
    chosen_t0, diag = mod.snap_beat1_joint(
        drums, bass, guitar, other, sections, bpm=100.0, approx_t0_in_slice=2.0, total_bars=8
    )
    assert abs(chosen_t0 - true_t0) * 1000.0 <= 1.0
    assert diag["beat1_far"] is True, f"Expected BEAT1_FAR for 220 ms shift: {diag}"

    # 2. BEAT1_MARGIN: competing pattern shifted by one eighth note (0.5 beat) with nearly equal energy -> margin < 1.15
    drums2, bass2, guitar2, other2, sections2, _ = _make_synthetic_48k_track(
        bpm=100.0,
        total_bars=8,
        approx_t0=2.0,
        true_phase_offset_ms=0.0,
    )
    half_beat_samples = int(round(0.5 * (60.0 / 100.0) * SR))
    drums2_comp = drums2.copy()
    drums2_comp[half_beat_samples:] += 0.95 * drums2[:-half_beat_samples]
    _, diag2 = mod.snap_beat1_joint(
        drums2_comp, bass2, guitar2, other2, sections2, bpm=100.0, approx_t0_in_slice=2.0, total_bars=8
    )
    assert diag2["stage_a_margin"] < 1.15, f"Expected low Stage A margin (<1.15): {diag2}"
    assert diag2["beat1_low_margin"] is True


def test_default_stem_mix_considers_both_stems() -> None:
    """WP5 item 5: default stem mix must inspect both guitar and other levels."""
    mod = _load_builder()
    assert mod.choose_default_stem_mix(-20.0, -22.0) == "guitar_plus_keys"
    assert mod.choose_default_stem_mix(-20.0, -55.0) == "guitar_only"
    assert mod.choose_default_stem_mix(-60.0, -22.0) == "keys_only"
    # Critical regression case: silent guitar + quiet keys (< -38 dBFS) must NOT pick guitar_only!
    assert mod.choose_default_stem_mix(-75.0, -42.0) == "keys_only"
    assert mod.choose_default_stem_mix(-42.0, -75.0) == "guitar_only"
    assert mod.choose_default_stem_mix(-42.0, -43.0) == "guitar_plus_keys"


def test_media_root_has_no_machine_default_and_is_required() -> None:
    """WP5 item 4: no hardcoded user path and --media-root required for prepare/all."""
    src = BUILDER_PATH.read_text()
    assert "/Users/" not in src, "Hardcoded machine-specific /Users/ path must be removed"

    proc = subprocess.run(
        [sys.executable, str(BUILDER_PATH), "--stage", "prepare", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, "Omitting --media-root for --stage prepare must fail loudly"
    assert "--media-root" in (proc.stderr + proc.stdout)


def test_finalize_only_filter_builds_selected_track_and_writes_rms_fields(tmp_path: Path) -> None:
    """WP5 items 3 & 5: --stage finalize --only rebuilds only the requested IDs and writes both RMS fields."""
    work_dir = tmp_path / "work"
    stems_root = work_dir / "stems"
    out_dir = tmp_path / "staging"

    drums, bass, guitar, other, sections, _ = _make_synthetic_48k_track(
        bpm=100.0, total_bars=8, approx_t0=2.0, true_phase_offset_ms=0.5
    )

    plan = []
    for vid, silence_guitar in [("track_one", False), ("track_two", True)]:
        sdir = stems_root / f"00__{vid}_cycle"
        sdir.mkdir(parents=True)
        g_stem = np.zeros_like(guitar) if silence_guitar else guitar
        sf.write(sdir / "drums.wav", drums, SR, subtype="PCM_24")
        sf.write(sdir / "bass.wav", bass, SR, subtype="PCM_24")
        sf.write(sdir / "guitar.wav", g_stem, SR, subtype="PCM_24")
        sf.write(sdir / "other.wav", other, SR, subtype="PCM_24")
        plan.append({
            "videoId": vid,
            "title": f"Synthetic {vid}",
            "bpm": 100.0,
            "key": "C",
            "mode": "Ionian",
            "tags": ["ionian"],
            "chroma_corr": 0.90,
            "approx_t0_in_slice": 2.0,
            "sections": sections,
        })
    (work_dir / "batch_plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    proc = subprocess.run(
        [
            sys.executable,
            str(BUILDER_PATH),
            "--stage",
            "finalize",
            "--work-dir",
            str(work_dir),
            "--out-dir",
            str(out_dir),
            "--only",
            "track_two",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"finalize --only failed:\n{proc.stdout}\n{proc.stderr}"
    assert not (out_dir / "track_one").exists(), "--only must NOT build unselected tracks"
    manifest_path = out_dir / "track_two" / "track.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["defaultStemMix"] == "keys_only", "Silent guitar + active keys must select keys_only"
    assert "guitarRmsDbfs" in manifest and "otherRmsDbfs" in manifest
    assert manifest["guitarRmsDbfs"] < -60.0 and manifest["otherRmsDbfs"] > -38.0
    for sec in manifest["sections"]:
        assert "guitarRmsDbfs" in sec and "otherRmsDbfs" in sec
        g_info = sf.info(out_dir / "track_two" / sec["stems"]["guitar"])
        o_info = sf.info(out_dir / "track_two" / sec["stems"]["other"])
        assert g_info.samplerate == SR and o_info.samplerate == SR
        assert g_info.channels == 2 and o_info.channels == 2
        assert g_info.frames == o_info.frames


def test_click_overlay_reel_renders_loud_beat1_and_48k_stereo() -> None:
    """WP5 item 6: verify click-overlay renderer outputs exact 2-bar 48 kHz stereo with accented Beat 1."""
    reel_path = REPO_ROOT / "scripts" / "build_beat1_click_reel.py"
    spec = importlib.util.spec_from_file_location("build_beat1_click_reel", reel_path)
    assert spec is not None and spec.loader is not None
    reel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reel_mod)

    bpm = 120.0
    beat_frames = int(round((60.0 / bpm) * SR))
    mix = np.zeros((beat_frames * 12, 2), dtype=np.float32)
    clip = reel_mod.render_two_bars_with_clicks(mix, t0=0.5, bpm=bpm)
    assert clip.shape == (beat_frames * 8, 2)

    # Beat 1 (beats 0 and 4) must be clearly louder than Beat 2 (beat 1); note beat 0 has 15 ms edge fade
    b5_peak = float(np.max(np.abs(clip[beat_frames * 4 : beat_frames * 4 + 900])))
    b2_peak = float(np.max(np.abs(clip[beat_frames * 1 : beat_frames * 1 + 900])))
    assert b5_peak > b2_peak * 1.5, f"Beat 1 click ({b5_peak:.3f}) should be louder than Beat 2 ({b2_peak:.3f})"

