#!/usr/bin/env python3
"""Resumable batch pipeline turning JamHunter-scraped Elevated Jam Tracks into
verified, Beat-1-locked, seamless 48 kHz / 24-bit Real Loops bundles under
`data/real_loops/<videoId>/`.

Pipeline per track:
  1. Parse `audio/scrapes/<videoId>.json` using exact `structure.sections`
     anchored to the beat-quantized 4/4 chord timeline (strict meter + snap QA).
  2. Decode `.mkv` audio to 48 kHz stereo PCM and recover exact `delta_t` between
     scrape timestamps and raw `.mkv` audio via continuous 10 Hz chord-template
     chroma correlation (with correlation quality gate).
  3. Slice ONE compact interior target cycle (`A + B [+ C]` + margin) and batch-
     demix via `mrt3-demix --profile standard --device mps|cuda|cpu`.
  4. Lock Beat 1 to `< 2 ms` on demixed `drums.wav` + `bass.wav` + `guitar.wav`
     using joint Kick + Snare (B2/B4 AND half-time B3) + Bass + Guitar onset
     scoring across the exact integer BPM bar grid.
  5. Slice every section to exact `round(bars * 4 * 60 / bpm * 48000)` frames
     with 20 ms equal-power tail-wrap crossfades, assert 48 kHz / 2ch / exact
     `guitar` vs `other` frame parity, write canonical `track.json`, and build
     a combined seam ear-audit WAV.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

SR = 48_000
CHORD_OK_RE = re.compile(
    r"^[A-G][#b]?(m|maj|min|dim|aug|sus|add|M)?[0-9]*(?:[#b][0-9]+)*"
    r"(?:sus[24]|add[0-9]+|maj[0-9]+)?(?:/[A-G][#b]?)?$"
)
NOTE_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}
KEY_IN_TITLE_RE = re.compile(
    r"\bin\s+([A-G][#b]?)(?:(?-i:m)(?=\s|$|[^A-Za-z])|\s+(Minor|Major|Dorian|Mixolydian|Lydian|Phrygian|Aeolian|Ionian|Blues))?",
    re.IGNORECASE,
)


def norm_symbol(sym: str) -> str:
    s = sym.strip()
    s = re.sub(r"\((add[0-9]+)\)", r"\1", s)
    s = re.sub(r"([0-9])sus$", r"\1sus4", s)
    return s


def chord_to_chroma_vec(symbol: str) -> np.ndarray:
    """Convert chord symbol to a normalized 12-bin pitch-class template."""
    s = norm_symbol(symbol)
    bass_pc = None
    if "/" in s:
        main, bass = s.split("/", 1)
        bass_pc = NOTE_TO_PC.get(bass[:2] if len(bass) > 1 and bass[1] in "#b" else bass[:1])
    else:
        main = s
    root_str = main[:2] if len(main) > 1 and main[1] in "#b" else main[:1]
    root = NOTE_TO_PC.get(root_str)
    vec = np.zeros(12, dtype=np.float32)
    if root is None:
        return vec
    qual = main[len(root_str):]
    vec[root] = 1.4
    if qual.startswith("5"):
        vec[(root + 7) % 12] = 1.0
    elif qual.startswith("dim"):
        vec[(root + 3) % 12] = 1.0
        vec[(root + 6) % 12] = 1.0
        if "7" in qual:
            vec[(root + 9) % 12] = 0.7
    elif qual.startswith("aug"):
        vec[(root + 4) % 12] = 1.0
        vec[(root + 8) % 12] = 1.0
    elif qual.startswith("sus2"):
        vec[(root + 2) % 12] = 0.9
        vec[(root + 7) % 12] = 1.0
    elif qual.startswith("sus"):
        vec[(root + 5) % 12] = 0.9
        vec[(root + 7) % 12] = 1.0
    elif qual.startswith("m") and not qual.startswith("maj"):
        vec[(root + 3) % 12] = 1.0
        vec[(root + 7) % 12] = 1.0
        if "7" in qual or "9" in qual or "11" in qual:
            vec[(root + 10) % 12] = 0.65
    else:
        vec[(root + 4) % 12] = 1.0
        vec[(root + 7) % 12] = 1.0
        if "maj7" in qual or "M7" in qual:
            vec[(root + 11) % 12] = 0.65
        elif "7" in qual or "9" in qual or "13" in qual:
            vec[(root + 10) % 12] = 0.65
    if bass_pc is not None:
        vec[bass_pc] = max(vec[bass_pc], 1.1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def infer_key_mode_tags(title: str, sections: list[dict[str, Any]]) -> tuple[str, str, list[str]]:
    clean_title = re.sub(r"\s*Guitar Backing Track(?:\s+Jam)?", "", title, flags=re.IGNORECASE).strip()
    m = KEY_IN_TITLE_RE.search(title)
    key = m.group(1) if m else "C"
    raw_mode = (m.group(2) or "").strip().lower() if m else ""
    if not raw_mode and m and re.search(rf"\bin\s+{re.escape(key)}m(?:\s|$|[^A-Za-z])", title):
        raw_mode = "minor"
    if raw_mode == "minor":
        mode = "Aeolian"
    elif raw_mode in ("", "major"):
        mode = "Ionian"
    else:
        mode = raw_mode.capitalize()

    tags: list[str] = []
    low = title.lower()
    for kw in (
        "blues", "rock", "funk", "soulful", "groove", "ballad", "mellow",
        "dreamy", "atmospheric", "dark", "jazzy", "jazz", "ambient",
        "ethereal", "driving", "psychedelic", "uplifting", "heavy", "dirty",
    ):
        if kw in low and kw not in tags:
            tags.append(kw)
    if mode.lower() not in tags:
        tags.append(mode.lower())
    if len(sections) >= 3:
        tags.append("3-section")
    return key, mode, tags[:5]


def clean_display_title(title: str) -> str:
    t = re.sub(r"\s*Guitar Backing Track(?:\s+Jam)?", "", title, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", t).strip()


def canonical_section_sort_key(name: str) -> tuple[int, str]:
    low = name.strip().lower()
    if "verse" in low or low.startswith("a ") or low == "a":
        return (0, low)
    if "pre" in low:
        return (1, low)
    if "chorus" in low or low.startswith("b ") or low == "b":
        return (2, low)
    if "bridge" in low or low.startswith("c ") or low == "c":
        return (3, low)
    return (4, low)


def collapse_rle(seq: list[str]) -> list[str]:
    out: list[str] = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def clean_struct_token(tok: str) -> str:
    return norm_symbol(re.sub(r"\s*\([^)]*\)", "", tok).strip())


def lcs_ratio(a: list[str], b: list[str]) -> float:
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            if x == y:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[n] / max(m, n, 1)


def parse_scrape_plan(d: dict[str, Any]) -> dict[str, Any] | None:
    """Extract an exact structure-anchored 4/4 multi-section loop plan from a scrape JSON.

    Tier 1: Exact RLE-collapsed match against merged `structure.sections` with beat-relative snapping.
    Tier 2: Start-chord-locked fuzzy LCS (>= 0.78) fallback when LLM-summarized `structure.sections`
            differs by 1 turnaround/passing chord from the ground-truth OCR `chords[]` timeline.
    """
    bpm = float(d.get("bpm") or 0.0)
    if not (58.0 <= bpm <= 165.0):
        return None
    raw_chords = d.get("chords") or []
    secs_raw = (d.get("structure") or {}).get("sections") or []
    if len(raw_chords) < 12 or len(secs_raw) < 2:
        return None

    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s

    # Build RLE-merged chord events from ground-truth OCR timeline
    evs: list[dict[str, Any]] = []
    for i in range(len(raw_chords) - 1):
        t0 = float(raw_chords[i]["startSec"])
        t1 = float(raw_chords[i + 1]["startSec"])
        if t1 - t0 <= 0.12:
            continue
        sym = norm_symbol(str(raw_chords[i]["symbol"]))
        if not CHORD_OK_RE.match(sym):
            continue
        if evs and evs[-1]["sym"] == sym and abs(evs[-1]["endSec"] - t0) < 0.05:
            evs[-1]["endSec"] = t1
        else:
            evs.append({"startSec": t0, "endSec": t1, "sym": sym})
    if len(evs) < 10:
        return None

    # Strictly filter out 6/8 and 3/4 meters
    b_vals = [max(1, int(round((e["endSec"] - e["startSec"]) / beat_s))) for e in evs]
    four_frac = sum(1 for b in b_vals if b in (2, 4, 8, 16)) / len(b_vals)
    six_frac = sum(1 for b in b_vals if b in (3, 6, 12)) / len(b_vals)
    if six_frac > 0.40 and four_frac < 0.40:
        return None

    # Merge consecutive structure.sections with the same normalized name (e.g., two "A Section" halves)
    merged_secs: list[list[Any]] = []
    for s in secs_raw:
        nm = str(s.get("name", "Section")).strip() or "Section"
        toks = [clean_struct_token(c) for c in str(s.get("chords", "")).split("|") if c.strip()]
        toks = [t for t in toks if CHORD_OK_RE.match(t)]
        if not toks:
            continue
        if merged_secs and merged_secs[-1][0].lower() == nm.lower():
            merged_secs[-1][1].extend(toks)
        else:
            merged_secs.append([nm, toks])

    sec_defs: list[tuple[str, list[str]]] = []
    seen_seqs: set[tuple[str, ...]] = set()
    used_names: set[str] = set()
    for nm, toks in merged_secs:
        seq = collapse_rle(toks)
        if len(seq) < 2 or tuple(seq) in seen_seqs:
            continue
        seen_seqs.add(tuple(seq))
        base_name = nm
        if base_name.lower() in used_names:
            base_name = ["A Section", "B Section", "C Section", "D Section"][min(len(sec_defs), 3)]
        used_names.add(base_name.lower())
        sec_defs.append((base_name, seq))

    if len(sec_defs) < 2:
        return None

    # Enumerate exact-bar spans from the RLE-merged OCR chord timeline with beat-relative snapping
    cand_spans: list[dict[str, Any]] = []
    for i in range(len(evs)):
        t0 = evs[i]["startSec"]
        for j in range(i + 2, min(len(evs) + 1, i + 28)):
            t1 = evs[j - 1]["endSec"]
            tot_b = int(round((t1 - t0) / beat_s))
            if tot_b % 4 != 0:
                continue
            bars = tot_b // 4
            if bars not in (4, 8, 12, 16):
                continue
            dur_err = abs((t1 - t0) - tot_b * beat_s)
            if dur_err > 0.40:
                continue
            sub = evs[i:j]
            b_starts = [0] + [int(round((e["startSec"] - t0) / beat_s)) for e in sub[1:]] + [tot_b]
            if any(b_starts[k + 1] <= b_starts[k] for k in range(len(sub))):
                continue
            max_snap_err = max(
                abs((e["startSec"] - t0) / beat_s - b_starts[k]) for k, e in enumerate(sub)
            )
            if max_snap_err > 0.52:
                continue
            chords_json = []
            for k, e in enumerate(sub):
                cur_b = b_starts[k]
                chords_json.append({
                    "bar": cur_b // 4,
                    "beat": cur_b % 4,
                    "beats": b_starts[k + 1] - cur_b,
                    "symbol": e["sym"],
                })
            cand_spans.append({
                "bars": bars,
                "startSec": t0,
                "endSec": t1,
                "max_err": max_snap_err,
                "dur_err": dur_err,
                "syms": [e["sym"] for e in sub],
                "chords": chords_json,
            })

    sec_matches: list[tuple[str, list[dict[str, Any]]]] = []
    used_tier2 = False
    for name, seq in sec_defs:
        exact = [dict(sp, name=name) for sp in cand_spans if sp["syms"] == seq]
        if exact:
            sec_matches.append((name, exact))
            continue
        fuzzy = []
        for sp in cand_spans:
            if sp["syms"][0] != seq[0]:
                continue
            sim = lcs_ratio(sp["syms"], seq)
            if sim >= 0.78:
                fuzzy.append((sim, sp))
        if fuzzy:
            best_sim = max(x[0] for x in fuzzy)
            top = [dict(sp, name=name) for sim, sp in fuzzy if sim >= best_sim - 0.03]
            sec_matches.append((name, top))
            used_tier2 = True

    if len(sec_matches) < 2:
        return None

    dur_total = float(d.get("durationSec") or evs[-1]["endSec"])
    best = None
    for combo in itertools.product(*[hits for _, hits in sec_matches[:3]]):
        ordered = sorted(combo, key=lambda h: h["startSec"])
        if any(ordered[k]["endSec"] > ordered[k + 1]["startSec"] + 0.05 for k in range(len(ordered) - 1)):
            continue
        if len({tuple(h["syms"]) for h in ordered}) < 2:
            continue
        t_lo = ordered[0]["startSec"]
        t_hi = ordered[-1]["endSec"]
        span_sec = t_hi - t_lo
        if t_lo < 15.0 or (dur_total - t_hi) < 8.0 or span_sec > 110.0:
            continue
        max_grid_err = 0.0
        gap_ok = True
        for h in ordered:
            off_bars = (h["startSec"] - t_lo) / bar_s
            g_err = abs(off_bars - round(off_bars)) * bar_s
            max_grid_err = max(max_grid_err, g_err)
            if g_err > 0.30:
                gap_ok = False
                break
        if not gap_ok:
            continue
        gap_sec = span_sec - sum(h["bars"] * bar_s for h in ordered)
        score = (
            len(ordered) * 20.0
            + (8.0 if not used_tier2 else 0.0)
            - gap_sec * 1.5
            - max_grid_err * 30.0
            - max(h["dur_err"] for h in ordered) * 20.0
            - abs(t_lo - 100.0) * 0.01
        )
        if best is None or score > best[0]:
            best = (score, ordered, t_lo, t_hi, max_grid_err)

    if best is None:
        return None

    score, ordered, t_lo, t_hi, max_grid_err = best
    # Attach exact integer bar_offset from t_lo to each section, then sort canonically for display
    secs_out = []
    for h in ordered:
        bar_off = int(round((h["startSec"] - t_lo) / bar_s))
        secs_out.append({
            "name": h["name"],
            "bars": h["bars"],
            "bar_offset_from_tlo": bar_off,
            "scrape_start_sec": h["startSec"],
            "scrape_end_sec": h["endSec"],
            "chords": h["chords"],
        })
    secs_out.sort(key=lambda s: canonical_section_sort_key(s["name"]))

    # Assign clean unique IDs & recommended rung/energy
    rungs_2 = [("groove", 0.45), ("peak", 0.85)]
    rungs_3 = [("groove", 0.40), ("build", 0.65), ("peak", 0.90)]
    palette = rungs_3 if len(secs_out) >= 3 else rungs_2
    used_ids: set[str] = set()
    for idx, s in enumerate(secs_out):
        raw_id = re.sub(r"[^A-Za-z0-9]+", "", re.sub(r"(?i)\bsection\b", "", s["name"]).strip())
        if not raw_id:
            raw_id = ["A", "B", "C", "D"][min(idx, 3)]
        if raw_id.lower() in used_ids:
            raw_id = f"{raw_id}{idx + 1}"
        used_ids.add(raw_id.lower())
        s["id"] = raw_id
        rung, energy = palette[min(idx, len(palette) - 1)]
        s["recommendedRung"] = rung
        s["recommendedEnergy"] = energy

    key, mode, tags = infer_key_mode_tags(str(d.get("title", "")), secs_out)
    return {
        "videoId": str(d["videoId"]),
        "title": clean_display_title(str(d.get("title", d["videoId"]))),
        "rawTitle": str(d.get("title", "")),
        "bpm": bpm,
        "key": key,
        "mode": mode,
        "tags": tags,
        "score": float(score),
        "grid_err_ms": float(max_grid_err * 1000.0),
        "scrape_t_lo": float(t_lo),
        "scrape_t_hi": float(t_hi),
        "span_sec": float(t_hi - t_lo),
        "sections": secs_out,
        "all_chords": evs,
    }


def decode_media_to_mono_24k(media_path: Path) -> tuple[np.ndarray, float]:
    """Decode full MKV/WAV audio to 24 kHz mono float32 in memory for fast chroma alignment."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", "24000", "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    y = np.frombuffer(proc.stdout, dtype=np.float32)
    return y, len(y) / 24_000.0


def find_scrape_to_media_offset(
    y_24k: np.ndarray,
    all_chords: list[dict[str, Any]],
    t_lo: float,
    t_hi: float,
) -> tuple[float, float]:
    """Recover exact `delta_t` (media_sec = scrape_sec + delta_t) via 10 Hz chroma template matching."""
    hop = 2400  # 10 Hz @ 24 kHz
    chroma = librosa.feature.chroma_cqt(y=y_24k, sr=24_000, hop_length=hop)
    # Normalize each frame to unit L2 norm
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    C = (chroma / norms).astype(np.float32)  # (12, T)
    n_frames = C.shape[1]

    # Build 10 Hz template spanning [max(0, t_lo - 20), min(last, t_hi + 20)] for super sharp lock!
    win_start = max(0.0, t_lo - 25.0)
    win_end = min(all_chords[-1]["endSec"], t_hi + 25.0)
    tpl_len = int(round((win_end - win_start) * 10.0))
    T_mat = np.zeros((12, tpl_len), dtype=np.float32)
    for e in all_chords:
        if e["endSec"] <= win_start or e["startSec"] >= win_end:
            continue
        i0 = max(0, int(round((e["startSec"] - win_start) * 10.0)))
        i1 = min(tpl_len, int(round((e["endSec"] - win_start) * 10.0)))
        if i1 > i0:
            T_mat[:, i0:i1] = chord_to_chroma_vec(e["sym"])[:, None]

    # Mean-subtract templates along time so static harmony doesn't bias lag
    T_zm = T_mat - T_mat.mean(axis=1, keepdims=True)
    T_norm = float(np.linalg.norm(T_zm)) + 1e-8

    # Sweep delta_t in [-30.0, +120.0] sec at 0.1 s resolution via vectorized correlation
    best_corr = -1e9
    best_delta = 0.0
    for lag_frames in range(-300, 1201):
        m0 = int(round(win_start * 10.0)) + lag_frames
        m1 = m0 + tpl_len
        if m0 < 0 or m1 > n_frames:
            continue
        seg = C[:, m0:m1]
        seg_zm = seg - seg.mean(axis=1, keepdims=True)
        denom = T_norm * (float(np.linalg.norm(seg_zm)) + 1e-8)
        corr = float(np.sum(T_zm * seg_zm) / denom)
        if corr > best_corr:
            best_corr = corr
            best_delta = lag_frames / 10.0
    return best_delta, best_corr


def slice_media_cycle_48k(media_path: Path, start_sec: float, dur_sec: float, out_wav: Path) -> None:
    """Slice exact 48 kHz / 24-bit stereo WAV cycle via ffmpeg."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_sec:.4f}",
        "-i", str(media_path),
        "-t", f"{dur_sec:.4f}",
        "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s24le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    info = sf.info(out_wav)
    assert info.samplerate == SR and info.channels == 2, f"Bad slice {out_wav}: {info}"


def snap_beat1_joint(
    drums: np.ndarray,
    bass: np.ndarray,
    guitar: np.ndarray,
    other: np.ndarray,
    sections: list[dict[str, Any]],
    bpm: float,
    approx_t0_in_slice: float,
    total_bars: int,
) -> tuple[float, dict[str, float]]:
    """Precision Beat-1 lock (< 1 ms):
    Stage A: Lock exact sub-ms beat grid phase (mod beat_s) across all beats (kick+snare+bass+guitar).
    Stage B: Select exact discrete Beat-1 offset k via 50 Hz chord-template chroma match on
             (guitar+other+bass) plus bounded backbeat/kick downbeat prior (handles standard B2/B4,
             half-time B3 ballads at ANY tempo, and gospel B4 grooves without off-by-one beat jumps).
    """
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
    og = oenv(guitar.mean(axis=1))

    ok_n = ok / (float(ok.mean()) + 1e-9)
    osn_n = osn / (float(osn.mean()) + 1e-9)
    ob_n = ob / (float(ob.mean()) + 1e-9)
    og_n = og / (float(og.mean()) + 1e-9)

    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s
    dur = len(drums) / SR

    # Stage A: 3 ms Hann-smoothed 0.25 ms beat-grid comb across all beats (mod beat_s)
    sig = ok_n + osn_n + 0.10 * ob_n
    w = np.hanning(145)  # 3 ms at 48 kHz
    sig = np.convolve(sig, w / w.sum(), mode="same")

    phs = np.arange(
        approx_t0_in_slice - 0.5 * beat_s,
        approx_t0_in_slice + 0.5 * beat_s,
        0.00025,  # 0.25 ms grid
    )
    beats_idx = np.arange(0, total_bars * 4)
    scores = np.full(len(phs), -1.0, dtype=np.float64)
    for p_i, ph in enumerate(phs):
        ts = ph + beats_idx * beat_s
        ts = ts[(ts > 0.2) & (ts < dur - 0.2)]
        if len(ts) < 16:
            continue
        idx = np.round(ts * SR).astype(int)
        scores[p_i] = float(sig[idx].mean())

    best_i = int(np.argmax(scores))
    best_score = float(scores[best_i])
    b_grid = float(phs[best_i]) if best_score >= 0.0 else approx_t0_in_slice

    # BEAT1_MARGIN: best phase score vs best phase at least one 16th away (circular mod beat_s)
    circ_dist = np.abs((phs - b_grid + 0.5 * beat_s) % beat_s - 0.5 * beat_s)
    far_mask = (circ_dist >= 0.25 * beat_s) & (scores > 0.0)
    second_best = float(scores[far_mask].max()) if np.any(far_mask) else 0.0
    stage_a_margin = (best_score / second_best) if (best_score > 0.0 and second_best > 1e-12) else float("inf")

    # Stage B: 50 Hz chord-template chroma match across discrete beat offsets k in [-2, +2]
    harm = (guitar + other + bass).mean(axis=1)
    hop = SR // 50  # 960 samples = 20 ms (50 Hz)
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
                tpl[:, f0:f1] = chord_to_chroma_vec(ch["symbol"])[:, None]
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

        # Bounded backbeat + kick-on-B1 tiebreaker (supports standard B2/B4, half-time B3, gospel B4)
        backbeat = max(0.5 * (s2 + s4), s3)
        bb_ratio = backbeat / (s1 + backbeat + 1e-6)
        kick_ratio = k1 / k_sum
        # Tiny proximity penalty so identical 1-chord vamps stay near approx_t0
        prox_pen = 0.001 * abs(t_cand - approx_t0_in_slice)
        total_sc = cc + 0.012 * bb_ratio + 0.004 * kick_ratio - prox_pen

        mode_label = "halftime_b3" if s3 > max(s2, s4) * 1.15 else "standard_b2b4"
        cand = (total_sc, t_cand, cc, mode_label, k1, s1, s2, s3, s4)
        if best_cand is None or cand[0] > best_cand[0]:
            best_cand = cand

    assert best_cand is not None, f"No valid Beat-1 candidate found near {approx_t0_in_slice:.3f}s"
    total_sc, chosen_t0, cc, mode_used, k1, s1, s2, s3, s4 = best_cand
    shift_ms = (chosen_t0 - approx_t0_in_slice) * 1000.0
    diag = {
        "mode": mode_used,
        "chroma50": round(cc, 4),
        "score": round(total_sc, 4),
        "shift_ms": round(shift_ms, 1),
        "stage_a_margin": round(stage_a_margin, 3) if np.isfinite(stage_a_margin) else 999.0,
        "beat1_far": bool(abs(shift_ms) > 150.0),
        "beat1_low_margin": bool(stage_a_margin < 1.15),
        "kick_b1": round(k1, 1),
        "snare_b1": round(s1, 1),
        "snare_b2": round(s2, 1),
        "snare_b3": round(s3, 1),
        "snare_b4": round(s4, 1),
    }
    return chosen_t0, diag


def choose_default_stem_mix(
    guitar_rms_dbfs: float,
    other_rms_dbfs: float,
    active_thresh_dbfs: float = -38.0,
) -> str:
    """Choose canonical Real Loops defaultStemMix from both guitar and keys/other RMS levels."""
    gtr_active = guitar_rms_dbfs >= active_thresh_dbfs
    oth_active = other_rms_dbfs >= active_thresh_dbfs
    if gtr_active and oth_active:
        return "guitar_plus_keys"
    if gtr_active:
        return "guitar_only"
    if oth_active:
        return "keys_only"
    # Both stems below threshold: avoid selecting a silent stem when one clearly carries the bed
    if guitar_rms_dbfs >= other_rms_dbfs + 6.0:
        return "guitar_only"
    if other_rms_dbfs >= guitar_rms_dbfs + 6.0:
        return "keys_only"
    return "guitar_plus_keys"


def slice_seamless_loop(
    audio: np.ndarray, t_start: float, n_bars: int, bar_sec: float, xfade_ms: float = 20.0
) -> np.ndarray:
    dur_samps = int(round(n_bars * bar_sec * SR))
    i0 = int(round(t_start * SR))
    i1 = i0 + dur_samps
    xf = int(round(xfade_ms * SR / 1000.0))
    assert i0 >= 0 and i1 + xf <= len(audio), (
        f"Loop slice out of bounds: i0={i0}, i1+xf={i1 + xf}, len={len(audio)}"
    )
    loop = audio[i0:i1].copy()
    tail = audio[i1 : i1 + xf].copy()
    t_lin = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
    loop[:xf] = loop[:xf] * np.sin(0.5 * np.pi * t_lin) + tail * np.cos(0.5 * np.pi * t_lin)
    return loop


def fade_edge(x: np.ndarray, ms: float = 15.0) -> np.ndarray:
    x = x.copy()
    n = min(int(ms * SR / 1000.0), len(x) // 4)
    r = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    x[:n] *= r
    x[-n:] *= r[::-1]
    return x


def find_media_file(media_root: Path, vid: str) -> Path | None:
    d = media_root / vid
    if not d.is_dir():
        return None
    for ext in (".mkv", ".wav", ".flac", ".m4a", ".mp4"):
        p = d / f"{vid}{ext}"
        if p.is_file():
            return p
    return None


def select_diverse_plans(plans: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select up to `limit` high-scoring plans balancing keys, modes, tempos, and section counts."""
    ranked = sorted(plans, key=lambda p: -p["score"])
    if len(ranked) <= limit:
        return ranked
    selected: list[dict[str, Any]] = []
    used_vids: set[str] = set()
    key_counts: dict[str, int] = {}
    bpm_bucket_counts: dict[int, int] = {}

    while len(selected) < limit and len(selected) < len(ranked):
        best_cand = None
        best_adj = -1e9
        for p in ranked:
            if p["videoId"] in used_vids:
                continue
            km = f"{p['key']}_{p['mode']}"
            bb = int(p["bpm"] // 15)
            adj = (
                p["score"]
                - key_counts.get(km, 0) * 14.0
                - bpm_bucket_counts.get(bb, 0) * 5.0
            )
            if adj > best_adj:
                best_adj = adj
                best_cand = p
        if best_cand is None:
            break
        selected.append(best_cand)
        used_vids.add(best_cand["videoId"])
        km = f"{best_cand['key']}_{best_cand['mode']}"
        bb = int(best_cand["bpm"] // 15)
        key_counts[km] = key_counts.get(km, 0) + 1
        bpm_bucket_counts[bb] = bpm_bucket_counts.get(bb, 0) + 1
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch build Real Loops from JamHunter scrapes + MKVs.")
    ap.add_argument("--scrapes-dir", type=Path, default=Path("audio/scrapes"))
    ap.add_argument(
        "--media-root",
        type=Path,
        default=None,
        help="Root directory containing downloaded track media (required for prepare/all/validate-known).",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data/real_loops"))
    ap.add_argument("--work-dir", type=Path, default=Path("data/eval/elevated_poc/batch25"))
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--min-chroma-corr", type=float, default=0.30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--stage",
        choices=("all", "prepare", "demix", "finalize"),
        default="all",
        help="Run a specific stage (useful for keeping sandboxed vs MPS steps split).",
    )
    ap.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated videoIds to rebuild in --stage finalize (e.g. W0qArI8BVA0,0ScKDTjylT8,-BiKRGyiENY).",
    )
    ap.add_argument(
        "--validate-known",
        type=str,
        default="",
        help="Validate scrape parser + chroma aligner on a single videoId without demixing.",
    )
    args = ap.parse_args()

    if (args.validate_known or args.stage in ("all", "prepare")) and args.media_root is None:
        ap.error("--media-root is required for --validate-known and --stage all|prepare")

    if args.validate_known:
        vid = args.validate_known
        d = json.loads((args.scrapes_dir / f"{vid}.json").read_text())
        plan = parse_scrape_plan(d)
        assert plan is not None, f"Parser returned None for {vid}"
        media = find_media_file(args.media_root, vid)
        assert media is not None, f"Media not found for {vid} under {args.media_root}"
        y24, dur_m = decode_media_to_mono_24k(media)
        delta_t, corr = find_scrape_to_media_offset(
            y24, plan["all_chords"], plan["scrape_t_lo"], plan["scrape_t_hi"]
        )
        print(f"=== VALIDATE {vid}: {plan['title']} ({plan['key']} {plan['mode']} @ {plan['bpm']} BPM) ===")
        print(f"  media={media.name} ({dur_m:.1f}s) | delta_t={delta_t:+.2f}s | chroma_corr={corr:.3f}")
        for s in plan["sections"]:
            m_start = s["scrape_start_sec"] + delta_t
            m_end = s["scrape_end_sec"] + delta_t
            print(f"  {s['id']:10s} ({s['bars']:2d}b) media={m_start:.2f}..{m_end:.2f}s | chords={[(c['symbol'], c['beats']) for c in s['chords']]}")
        return 0

    work_dir = args.work_dir
    cycles_dir = work_dir / "target_cycles"
    stems_dir = work_dir / "stems"
    plan_file = work_dir / "batch_plan.json"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "prepare"):
        existing = {p.name for p in args.out_dir.iterdir() if p.is_dir()} if args.out_dir.is_dir() else set()
        candidates: list[dict[str, Any]] = []
        for p in sorted(args.scrapes_dir.glob("*.json")):
            if p.name.endswith(".raw.json"):
                continue
            d = json.loads(p.read_text())
            vid = str(d.get("videoId", ""))
            if not vid or vid in existing:
                continue
            plan = parse_scrape_plan(d)
            if plan is None:
                continue
            media = find_media_file(args.media_root, vid)
            if media is None:
                continue
            plan["media_path"] = str(media)
            candidates.append(plan)

        selected = select_diverse_plans(candidates, args.limit)
        print(f"Found {len(candidates)} eligible new scraped tracks; selected {len(selected)} diverse tracks.")

        if args.dry_run:
            tot_audio = 0.0
            for idx, p in enumerate(selected, 1):
                cycle_s = p["span_sec"] + 12.0
                tot_audio += cycle_s
                sec_s = "+".join(f"{s['id']}:{s['bars']}b" for s in p["sections"])
                print(
                    f"  {idx:2d}. {p['videoId']} | {p['bpm']:5.1f} BPM | {p['key']:2s} {p['mode']:10s} "
                    f"| {sec_s:22s} | cycle={cycle_s:4.1f}s | {p['title'][:46]}"
                )
            print(f"Total demix audio: {tot_audio / 60.0:.1f} min (est ~{tot_audio / 60.0:.1f} min on M5 MPS).")
            return 0

        # Align each selected track via 10 Hz chroma and slice target cycle WAV
        prepared: list[dict[str, Any]] = []
        cycles_dir.mkdir(parents=True, exist_ok=True)
        for idx, p in enumerate(selected, 1):
            vid = p["videoId"]
            media = Path(p["media_path"])
            y24, dur_m = decode_media_to_mono_24k(media)
            delta_t, corr = find_scrape_to_media_offset(
                y24, p["all_chords"], p["scrape_t_lo"], p["scrape_t_hi"]
            )
            media_t_lo = p["scrape_t_lo"] + delta_t
            media_t_hi = p["scrape_t_hi"] + delta_t
            if corr < args.min_chroma_corr or media_t_lo < 5.0 or media_t_hi + 6.0 > dur_m:
                print(
                    f"  [SKIP] {idx:2d}. {vid}: low alignment corr={corr:.3f} "
                    f"or bounds [{media_t_lo:.1f}..{media_t_hi:.1f} / {dur_m:.1f}s]"
                )
                continue

            slice_start = max(0.0, media_t_lo - 6.0)
            slice_dur = (media_t_hi + 6.0) - slice_start
            out_wav = cycles_dir / f"{vid}_cycle.wav"
            slice_media_cycle_48k(media, slice_start, slice_dur, out_wav)

            entry = {k: v for k, v in p.items() if k != "all_chords"}
            entry["delta_t"] = round(delta_t, 3)
            entry["chroma_corr"] = round(corr, 3)
            entry["slice_start_sec"] = round(slice_start, 4)
            entry["slice_dur_sec"] = round(slice_dur, 4)
            entry["approx_t0_in_slice"] = round(media_t_lo - slice_start, 4)
            entry["cycle_wav"] = str(out_wav)
            prepared.append(entry)
            sec_s = "+".join(f"{s['id']}:{s['bars']}b" for s in entry["sections"])
            print(
                f"  [OK]   {idx:2d}. {vid} | corr={corr:.3f} | dt={delta_t:+.1f}s | {p['bpm']:5.1f} BPM "
                f"| {sec_s:22s} | slice={slice_dur:4.1f}s | {p['title'][:42]}"
            )

        plan_file.write_text(json.dumps(prepared, indent=2) + "\n")
        tot_min = sum(e["slice_dur_sec"] for e in prepared) / 60.0
        print(f"\nPrepared {len(prepared)}/{len(selected)} cycles ({tot_min:.1f} min audio) -> {plan_file}")

    if args.stage in ("all", "demix"):
        cmd = [
            sys.executable, "-m", "mrt3_goose.demix.cli",
            str(cycles_dir),
            "--out-dir", str(stems_dir),
            "--profile", args.profile,
            "--device", args.device,
        ]
        print(f"\nRunning demix: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    if args.stage in ("all", "finalize"):
        prepared = json.loads(plan_file.read_text())
        only_ids = [s.strip() for s in args.only.split(",") if s.strip()]
        if only_ids:
            by_id = {e["videoId"]: e for e in prepared}
            missing = [vid for vid in only_ids if vid not in by_id]
            if missing:
                ap.error(f"--only videoId(s) not found in {plan_file}: {', '.join(missing)}")
            prepared = [by_id[vid] for vid in only_ids]

        audit_chunks: list[np.ndarray] = []
        audit_index: list[dict[str, Any]] = []
        finalized = 0

        for e in prepared:
            vid = e["videoId"]
            vid_slug = re.sub(r"[^a-z0-9]+", "_", vid.lower()).strip("_")
            matches = [
                d
                for d in stems_dir.iterdir()
                if d.is_dir() and f"__{vid_slug}_cycle" in d.name.lower()
            ]
            if len(matches) != 1:
                print(f"  [WARN] {vid}: expected 1 stem dir, found {matches}")
                continue
            sdir = matches[0]
            gtr, sr_g = sf.read(sdir / "guitar.wav")
            oth, sr_o = sf.read(sdir / "other.wav")
            drm, sr_d = sf.read(sdir / "drums.wav")
            bas, sr_b = sf.read(sdir / "bass.wav")
            assert sr_g == sr_o == sr_d == sr_b == SR
            gtr = gtr.astype(np.float32)
            oth = oth.astype(np.float32)
            drm = drm.astype(np.float32)
            bas = bas.astype(np.float32)
            assert gtr.shape == oth.shape == drm.shape == bas.shape and gtr.shape[1] == 2

            bpm = float(e["bpm"])
            bar_sec = 4.0 * 60.0 / bpm
            total_bars = max(s["bar_offset_from_tlo"] + s["bars"] for s in e["sections"])
            t0, diag = snap_beat1_joint(
                drm, bas, gtr, oth, e["sections"], bpm, float(e["approx_t0_in_slice"]), total_bars
            )

            gtr_rms = float(20.0 * np.log10(np.sqrt(np.mean(gtr**2)) + 1e-12))
            oth_rms = float(20.0 * np.log10(np.sqrt(np.mean(oth**2)) + 1e-12))

            out_dir = args.out_dir / vid
            out_dir.mkdir(parents=True, exist_ok=True)

            json_sections = []
            first_loop_go = None
            for s in e["sections"]:
                sid = s["id"]
                bars = int(s["bars"])
                t_sec = t0 + int(s["bar_offset_from_tlo"]) * bar_sec
                lg = slice_seamless_loop(gtr, t_sec, bars, bar_sec, xfade_ms=20.0)
                lo = slice_seamless_loop(oth, t_sec, bars, bar_sec, xfade_ms=20.0)
                assert lg.shape == lo.shape and lg.shape[1] == 2
                exp_frames = int(round(bars * 4 * 60.0 / bpm * SR))
                assert abs(len(lg) - exp_frames) <= 1
                assert sum(c["beats"] for c in s["chords"]) == bars * 4

                g_name = f"{sid.lower()}_{bars}bar__guitar_only.wav"
                o_name = f"{sid.lower()}_{bars}bar__other_only.wav"
                sf.write(out_dir / g_name, lg, SR, subtype="PCM_24")
                sf.write(out_dir / o_name, lo, SR, subtype="PCM_24")
                if first_loop_go is None:
                    first_loop_go = lg + lo

                sec_gtr_rms = float(20.0 * np.log10(np.sqrt(np.mean(lg**2)) + 1e-12))
                sec_oth_rms = float(20.0 * np.log10(np.sqrt(np.mean(lo**2)) + 1e-12))
                json_sections.append({
                    "id": sid,
                    "name": s["name"],
                    "bars": bars,
                    "recommendedRung": s["recommendedRung"],
                    "recommendedEnergy": s["recommendedEnergy"],
                    "guitarRmsDbfs": round(sec_gtr_rms, 2),
                    "otherRmsDbfs": round(sec_oth_rms, 2),
                    "stems": {"guitar": g_name, "other": o_name},
                    "chords": s["chords"],
                })

            default_mix = choose_default_stem_mix(gtr_rms, oth_rms)
            manifest = {
                "schemaVersion": 1,
                "id": vid,
                "title": e["title"],
                "source": "Elevated Jam Tracks",
                "videoId": vid,
                "key": e["key"],
                "mode": e["mode"],
                "bpm": bpm,
                "beatsPerBar": 4,
                "tags": e["tags"],
                "defaultStemMix": default_mix,
                "guitarRmsDbfs": round(gtr_rms, 2),
                "otherRmsDbfs": round(oth_rms, 2),
                "notes": (
                    f"Auto-built from JamHunter scrape (chroma corr={e['chroma_corr']:.2f}) "
                    f"via mrt3-demix {args.profile}; Beat-1 {diag['mode']} locked "
                    f"(shift={diag['shift_ms']:+.1f}ms, margin={diag['stage_a_margin']:.2f}, "
                    f"gtr={gtr_rms:.1f} dBFS, oth={oth_rms:.1f} dBFS)."
                ),
                "sections": json_sections,
            }
            (out_dir / "track.json").write_text(json.dumps(manifest, indent=2) + "\n")
            finalized += 1

            # Append 6s seam-crossing clip (3s before -> 3s after seam) to combined ear-audit reel
            if first_loop_go is not None and len(first_loop_go) >= 4 * SR:
                aa = np.concatenate([first_loop_go, first_loop_go], axis=0)
                seam = len(first_loop_go)
                clip = fade_edge(aa[seam - 3 * SR : seam + 3 * SR])
                audit_index.append({
                    "idx": len(audit_chunks),
                    "start_sec": len(audit_chunks) * 6,
                    "videoId": vid,
                    "title": e["title"],
                    "bpm": bpm,
                    "diag": diag,
                })
                audit_chunks.append(clip)

            flags = []
            if diag["chroma50"] < 0.50:
                flags.append("[LOW_CC50]")
            if diag.get("beat1_far"):
                flags.append("[BEAT1_FAR]")
            if diag.get("beat1_low_margin"):
                flags.append("[BEAT1_MARGIN]")
            flag = (" " + " ".join(flags)) if flags else ""
            print(
                f"  [DONE] {vid} | {bpm:5.1f} BPM | {e['key']:2s} {e['mode']:10s} "
                f"| {diag['mode']:13s} shift={diag['shift_ms']:+6.1f}ms margin={diag['stage_a_margin']:4.2f} "
                f"cc50={diag['chroma50']:.3f} "
                f"k1={diag['kick_b1']:4.1f} s1={diag['snare_b1']:4.1f} s2={diag['snare_b2']:5.1f} s3={diag['snare_b3']:5.1f} s4={diag['snare_b4']:5.1f} "
                f"| {e['title'][:36]}{flag}"
            )

        if audit_chunks:
            suffix = "_only" if only_ids else ""
            audit_wav = work_dir / f"batch_seams_ear_audit{suffix}.wav"
            sf.write(audit_wav, np.clip(np.concatenate(audit_chunks, axis=0), -0.99, 0.99), SR, subtype="PCM_16")
            (work_dir / f"batch_seams_audit_index{suffix}.json").write_text(json.dumps(audit_index, indent=2) + "\n")
            print(f"\nWrote {len(audit_chunks) * 6}s combined seam ear-audit WAV -> {audit_wav}")

        total_rl = len([p for p in args.out_dir.iterdir() if p.is_dir() and (p / "track.json").is_file()])
        print(f"FINALIZED {finalized}/{len(prepared)} tracks! Total tracks in {args.out_dir}: {total_rl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
