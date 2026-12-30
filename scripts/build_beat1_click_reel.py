#!/usr/bin/env python3
"""Render a 48 kHz stereo Beat-1 click-overlay A/B ear-audit reel comparing the old
(unsmoothed 1 ms grid) Beat-1 lock against the WP5 fixed (3 ms Hann-smoothed 0.25 ms grid)
Beat-1 lock across candidate tracks.

Per track, renders two bars of `drums + guitar + other` with a metronome click on every beat
and a louder/higher-pitched click on Beat 1 — first at the OLD Beat-1, then at the NEW Beat-1.
Does NOT modify anything under `data/real_loops/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = REPO_ROOT / "scripts" / "build_real_loops_batch.py"
SR = 48_000

DEFAULT_TRACK_SPECS: list[tuple[str, str]] = [
    ("W0qArI8BVA0", "moved_by_fix"),
    ("0ScKDTjylT8", "moved_by_fix"),
    ("-BiKRGyiENY", "moved_by_fix"),
    ("Z3h89xZANAM", "unconfirmed"),
    ("54oFo8UYcsw", "unconfirmed"),
    ("7L16k6EGZUs", "unconfirmed"),
    ("GzGuA7v11bw", "far_from_scrape"),
    ("KP7jgpVczTI", "far_from_scrape"),
    ("z6_AjDIAsoo", "far_from_scrape"),
    ("OsZxLCmA5wM", "far_from_scrape"),
]


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_real_loops_batch", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snap_beat1_legacy_unsmoothed(
    builder_mod: Any,
    drums: np.ndarray,
    bass: np.ndarray,
    guitar: np.ndarray,
    other: np.ndarray,
    sections: list[dict[str, Any]],
    bpm: float,
    approx_t0_in_slice: float,
    total_bars: int,
) -> tuple[float, dict[str, Any]]:
    """Exact pre-WP5 Stage A (unsmoothed 1 ms grid) + Stage B for old-vs-new A/B comparison."""
    bk, ak = butter(4, 110.0 / (SR / 2.0), btype="low")
    bs, as_ = butter(4, [200.0 / (SR / 2.0), 1800.0 / (SR / 2.0)], btype="band")
    kick = filtfilt(bk, ak, drums.mean(axis=1))
    snare = filtfilt(bs, as_, drums.mean(axis=1))

    def oenv(x: np.ndarray) -> np.ndarray:
        e = np.sqrt(np.convolve(x**2, np.ones(192) / 192.0, mode="same"))
        return np.maximum(0.0, np.diff(e, prepend=e[0]))

    ok = oenv(kick)
    osn = oenv(snare)
    ob = oenv(bass.mean(axis=1))

    ok_n = ok / (float(ok.mean()) + 1e-9)
    osn_n = osn / (float(osn.mean()) + 1e-9)
    ob_n = ob / (float(ob.mean()) + 1e-9)

    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s
    dur = len(drums) / SR

    n_grid = max(400, int(round(beat_s * 1000)) + 1)
    phs = np.linspace(approx_t0_in_slice - 0.5 * beat_s, approx_t0_in_slice + 0.5 * beat_s, n_grid)
    beats_idx = np.arange(0, total_bars * 4)
    best_grid = (-1.0, approx_t0_in_slice)
    for ph in phs:
        ts = ph + beats_idx * beat_s
        ts = ts[(ts > 0.2) & (ts < dur - 0.2)]
        if len(ts) < 16:
            continue
        idx = np.round(ts * SR).astype(int)
        sc = float((ok_n[idx] + osn_n[idx] + 0.10 * ob_n[idx]).mean())
        if sc > best_grid[0]:
            best_grid = (sc, float(ph))
    b_grid = best_grid[1]

    harm = (guitar + other + bass).mean(axis=1)
    hop = SR // 50
    C = librosa.feature.chroma_cqt(y=harm, sr=SR, hop_length=hop, fmin=librosa.note_to_hz("C2"))
    C = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-8)

    tpl_len = int(round(total_bars * 4 * beat_s * 50))
    tpl = np.zeros((12, tpl_len), dtype=np.float32)
    mask = np.zeros(tpl_len, dtype=bool)
    for s in sections:
        b_cur = int(s["bar_offset_from_tlo"]) * 4
        for ch in s["chords"]:
            f0 = int(round(b_cur * beat_s * 50))
            f1 = min(tpl_len, int(round((b_cur + int(ch["beats"])) * beat_s * 50)))
            if f1 > f0:
                tpl[:, f0:f1] = builder_mod.chord_to_chroma_vec(ch["symbol"])[:, None]
                mask[f0:f1] = True
            b_cur += int(ch["beats"])

    bars_idx = np.arange(0, total_bars)
    best_cand = None
    for k in range(-2, 3):
        t_cand = b_grid + k * beat_s
        if t_cand < 0.25 or t_cand + total_bars * bar_s + 0.05 > dur:
            continue
        f_start = int(round(t_cand * 50))
        if f_start < 0 or f_start + tpl_len > C.shape[1]:
            continue
        seg = C[:, f_start : f_start + tpl_len]
        cc = float((seg[:, mask] * tpl[:, mask]).sum(axis=0).mean()) if mask.any() else 0.0

        b1 = t_cand + bars_idx * bar_s
        b1 = b1[(b1 > 0.15) & (b1 + 3.5 * beat_s < dur - 0.15)]
        i1 = np.round(b1 * SR).astype(int)
        i2 = np.round((b1 + beat_s) * SR).astype(int)
        i3 = np.round((b1 + 2.0 * beat_s) * SR).astype(int)
        i4 = np.round((b1 + 3.0 * beat_s) * SR).astype(int)

        k1 = float(ok_n[i1].mean())
        k_sum = float(ok_n[i1].mean() + ok_n[i2].mean() + ok_n[i3].mean() + ok_n[i4].mean()) + 1e-6
        s1 = float(osn_n[i1].mean())
        s2 = float(osn_n[i2].mean())
        s3 = float(osn_n[i3].mean())
        s4 = float(osn_n[i4].mean())

        backbeat = max(0.5 * (s2 + s4), s3)
        bb_ratio = backbeat / (s1 + backbeat + 1e-6)
        kick_ratio = k1 / k_sum
        prox_pen = 0.001 * abs(t_cand - approx_t0_in_slice)
        total_sc = cc + 0.012 * bb_ratio + 0.004 * kick_ratio - prox_pen
        cand = (total_sc, t_cand, cc)
        if best_cand is None or cand[0] > best_cand[0]:
            best_cand = cand

    assert best_cand is not None
    total_sc, chosen_t0, cc = best_cand
    return chosen_t0, {
        "chroma50": round(cc, 4),
        "shift_ms": round((chosen_t0 - approx_t0_in_slice) * 1000.0, 1),
    }


def synth_click(freq_hz: float, dur_ms: float, amp: float) -> np.ndarray:
    """Synthesize a crisp decaying metronome click at 48 kHz mono float32."""
    n = max(16, int(round(dur_ms * SR / 1000.0)))
    t = np.arange(n, dtype=np.float32) / SR
    attack = min(24, n // 4)
    env = np.exp(-t / (dur_ms * 0.00028)).astype(np.float32)
    env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)
    return (amp * env * tone).astype(np.float32)


def render_two_bars_with_clicks(mix: np.ndarray, t0: float, bpm: float) -> np.ndarray:
    """Slice 2 bars of 48 kHz stereo `mix` starting at `t0` and overlay beat clicks (loud Beat 1)."""
    assert mix.ndim == 2 and mix.shape[1] == 2
    beat_s = 60.0 / bpm
    n_frames = int(round(2.0 * 4.0 * beat_s * SR))
    i0 = int(round(t0 * SR))
    i1 = i0 + n_frames
    assert 0 <= i0 and i1 <= len(mix), f"2-bar clip [{i0}:{i1}] out of bounds for len={len(mix)}"

    clip = mix[i0:i1].copy().astype(np.float32)
    peak = float(np.max(np.abs(clip)))
    if peak > 0.55:
        clip *= 0.55 / peak

    click_b1 = synth_click(freq_hz=1760.0, dur_ms=18.0, amp=0.52)
    click_other = synth_click(freq_hz=880.0, dur_ms=12.0, amp=0.25)

    for beat in range(8):
        pos = int(round(beat * beat_s * SR))
        ck = click_b1 if (beat % 4 == 0) else click_other
        end = min(n_frames, pos + len(ck))
        if end > pos:
            clip[pos:end, 0] += ck[: end - pos]
            clip[pos:end, 1] += ck[: end - pos]

    # Gentle 15 ms fade on clip edges
    fade_n = min(int(round(0.015 * SR)), n_frames // 8)
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
    clip[:fade_n] *= ramp
    clip[-fade_n:] *= ramp[::-1]
    return np.clip(clip, -0.98, 0.98)


def find_stem_dir(stems_dir: Path, vid: str) -> Path:
    vid_slug = re.sub(r"[^a-z0-9]+", "_", vid.lower()).strip("_")
    matches = [d for d in stems_dir.iterdir() if d.is_dir() and f"__{vid_slug}_cycle" in d.name.lower()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 stem dir for {vid} under {stems_dir}, found {matches}")
    return matches[0]


def fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 48 kHz stereo Beat-1 click-overlay A/B reel.")
    ap.add_argument(
        "--work-dirs",
        type=str,
        default="data/eval/elevated_poc/batch25,data/eval/elevated_poc/batch50",
        help="Comma-separated work directories containing batch_plan.json and stems/.",
    )
    ap.add_argument(
        "--tracks",
        type=str,
        default="",
        help="Optional comma-separated videoIds (defaults to the 10 WP5 review tracks).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval/beat1_click_reel"),
        help="Output directory under data/eval/ for the combined reel, per-track WAVs, and index.",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    work_dirs = [Path(s.strip()) for s in args.work_dirs.split(",") if s.strip()]
    plan_lookup: dict[str, tuple[Path, dict[str, Any]]] = {}
    for wd in work_dirs:
        pfile = wd / "batch_plan.json"
        if not pfile.is_file():
            continue
        for entry in json.loads(pfile.read_text()):
            plan_lookup[entry["videoId"]] = (wd, entry)

    if args.tracks.strip():
        track_specs = [(vid.strip(), "custom") for vid in args.tracks.split(",") if vid.strip()]
    else:
        track_specs = list(DEFAULT_TRACK_SPECS)

    missing = [vid for vid, _ in track_specs if vid not in plan_lookup]
    if missing:
        raise SystemExit(f"Missing track(s) in batch plans: {', '.join(missing)}")

    if args.dry_run:
        for idx, (vid, grp) in enumerate(track_specs, 1):
            wd, e = plan_lookup[vid]
            print(f"  {idx:2d}. {vid} [{grp:15s}] {e['bpm']:5.1f} BPM | {wd.name} | {e['title']}")
        return 0

    builder_mod = _load_builder()
    out_dir = args.out_dir
    per_track_dir = out_dir / "tracks"
    per_track_dir.mkdir(parents=True, exist_ok=True)

    gap_ab = np.zeros((int(round(0.5 * SR)), 2), dtype=np.float32)
    gap_track = np.zeros((int(round(1.2 * SR)), 2), dtype=np.float32)

    reel_parts: list[np.ndarray] = []
    index_rows: list[dict[str, Any]] = []
    guide_lines: list[str] = [
        "Beat-1 Click-Overlay A/B Ear-Audit Reel (48 kHz stereo)",
        "Per track: 2 bars of (drums + guitar + other) with click on every beat and louder high click on Beat 1.",
        "Order per track: [OLD Beat-1 (2 bars)] -> 0.5 s gap -> [NEW Beat-1 (2 bars)].",
        "=" * 96,
    ]
    cursor_frames = 0

    for idx, (vid, grp) in enumerate(track_specs, 1):
        wd, e = plan_lookup[vid]
        sdir = find_stem_dir(wd / "stems", vid)

        drm, sr_d = sf.read(sdir / "drums.wav")
        bas, sr_b = sf.read(sdir / "bass.wav")
        gtr, sr_g = sf.read(sdir / "guitar.wav")
        oth, sr_o = sf.read(sdir / "other.wav")
        assert sr_d == sr_b == sr_g == sr_o == SR, f"Sample-rate mismatch in {sdir}"
        drm = drm.astype(np.float32)
        bas = bas.astype(np.float32)
        gtr = gtr.astype(np.float32)
        oth = oth.astype(np.float32)
        assert drm.shape == bas.shape == gtr.shape == oth.shape and drm.shape[1] == 2

        bpm = float(e["bpm"])
        approx_t0 = float(e["approx_t0_in_slice"])
        total_bars = max(s["bar_offset_from_tlo"] + s["bars"] for s in e["sections"])

        old_t0, old_diag = snap_beat1_legacy_unsmoothed(
            builder_mod, drm, bas, gtr, oth, e["sections"], bpm, approx_t0, total_bars
        )
        new_t0, new_diag = builder_mod.snap_beat1_joint(
            drm, bas, gtr, oth, e["sections"], bpm, approx_t0, total_bars
        )
        delta_ms = round((new_t0 - old_t0) * 1000.0, 1)

        mix = drm + gtr + oth
        old_clip = render_two_bars_with_clicks(mix, old_t0, bpm)
        new_clip = render_two_bars_with_clicks(mix, new_t0, bpm)
        pair_clip = np.concatenate([old_clip, gap_ab, new_clip], axis=0)

        pair_wav = per_track_dir / f"{idx:02d}_{vid}_old_vs_new.wav"
        sf.write(pair_wav, pair_clip, SR, subtype="PCM_16")

        old_start_s = cursor_frames / SR
        new_start_s = (cursor_frames + len(old_clip) + len(gap_ab)) / SR
        end_s = (cursor_frames + len(pair_clip)) / SR

        reel_parts.append(pair_clip)
        cursor_frames += len(pair_clip)
        if idx < len(track_specs):
            reel_parts.append(gap_track)
            cursor_frames += len(gap_track)

        row = {
            "index": idx,
            "videoId": vid,
            "group": grp,
            "title": e["title"],
            "bpm": bpm,
            "workDir": str(wd),
            "old_start_sec": round(old_start_s, 2),
            "new_start_sec": round(new_start_s, 2),
            "end_sec": round(end_s, 2),
            "old_shift_ms": old_diag["shift_ms"],
            "new_shift_ms": new_diag["shift_ms"],
            "delta_ms": delta_ms,
            "old_cc50": old_diag["chroma50"],
            "new_cc50": new_diag["chroma50"],
            "stage_a_margin": new_diag["stage_a_margin"],
            "beat1_far": new_diag["beat1_far"],
            "beat1_low_margin": new_diag["beat1_low_margin"],
            "pair_wav": str(pair_wav),
        }
        index_rows.append(row)

        flags = []
        if new_diag["beat1_far"]:
            flags.append("BEAT1_FAR")
        if new_diag["beat1_low_margin"]:
            flags.append("BEAT1_MARGIN")
        flag_s = f" [{','.join(flags)}]" if flags else ""
        line = (
            f"{idx:2d}. {vid:11s} ({grp:15s}) | {bpm:5.1f} BPM | "
            f"OLD {fmt_mmss(old_start_s)} ({old_diag['shift_ms']:+6.1f}ms, cc={old_diag['chroma50']:.3f}) -> "
            f"NEW {fmt_mmss(new_start_s)} ({new_diag['shift_ms']:+6.1f}ms, cc={new_diag['chroma50']:.3f}) | "
            f"d={delta_ms:+6.1f}ms m={new_diag['stage_a_margin']:.2f}{flag_s} | {e['title'][:36]}"
        )
        guide_lines.append(line)
        print(" ", line)

    reel_audio = np.concatenate(reel_parts, axis=0)
    assert reel_audio.ndim == 2 and reel_audio.shape[1] == 2
    reel_wav = out_dir / "beat1_click_overlay_reel.wav"
    sf.write(reel_wav, reel_audio, SR, subtype="PCM_16")
    (out_dir / "beat1_click_overlay_index.json").write_text(json.dumps(index_rows, indent=2) + "\n")
    (out_dir / "CLICK_REEL_GUIDE.txt").write_text("\n".join(guide_lines) + "\n")

    print(f"\nWrote {len(reel_audio) / SR:.1f}s combined click-overlay reel -> {reel_wav}")
    print(f"Wrote guide -> {out_dir / 'CLICK_REEL_GUIDE.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
