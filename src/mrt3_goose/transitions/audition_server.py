# ruff: noqa: E501
"""Private local blind audition HTTP server, on-demand 48 kHz WAV renderer, and link verifier.

Implements Section 4 of the pilot brief + 0.1.1 follow-up (Points 1, 2, 3):
- Strict server-side & UI blind lock:
  - Uses opaque IDs (`clip_<8hex>`, `exc_<8hex>`) with zero prediction/filename/song clues.
  - Server-side `GET /api/queue` and `GET /api/audio` strip predicted class, source song/date/
    filename, confidence/SNR, beat click, `T*` marker, and bar grid lines UNTIL a blind rating
    is saved for that item!
- Longer default listen (`persistence` = 8 bars pre + 6 bars post `T*`, i.e., arrival bar + 5 full
  bars after the arrival bar) and explicit `⚠ INSUFFICIENT CONTEXT` banners whenever `< 4` full
  bars exist after the arrival bar or pre/post audio hits a slice boundary.
- Collects 6 separate structured blind fields (`setup_fill`, `arrival_rating`, `pocket_change`,
  `persistence_rating`, `first_audible_change_sec`, `listener_confidence`, including ordinary
  syncopation and loudness-alone alternatives) and preserves verbatim `raw_rating_json`.
- Continuous miss-audit excerpts (`exc_<8hex>`) let the listener pin any sustained changes at the
  playhead BEFORE finishing & revealing machine detections.
- Defaults to `127.0.0.1:8788` (`DEFAULT_AUDITION_PORT = 8788`) to avoid colliding with Practice
  Studio's ChordPulse API on `:8765`.
"""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from mrt3_goose.transitions.features import load_stem_bundle_48k, read_stereo_resampled_48k
from mrt3_goose.transitions.store import TransitionPilotStore
from mrt3_goose.transitions.timebase import TARGET_SR_48K, orig_to_48k, orig_to_seconds

DEFAULT_AUDITION_PORT = 8788
VALID_BUSES = ("band_gtr_m6", "accomp", "mix", "drums", "bass", "other", "guitar")
VALID_SPANS = ("quick", "persistence", "extended_build", "random_excerpt")


def _apply_edge_fade_48k(audio: np.ndarray, fade_ms: float = 10.0) -> np.ndarray:
    n = min(int(round((fade_ms / 1000.0) * TARGET_SR_48K)), len(audio) // 4)
    if n <= 1:
        return audio
    out = audio.copy()
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))[:, None]
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _synthesize_click_track_48k(
    n_samples: int,
    clip_abs_start_48k: int,
    bars: list[dict[str, Any]],
    marker_abs_48k: int,
) -> np.ndarray:
    """Synthesize subtle Beat-1 (1250 Hz), Beat-2..4 (780 Hz), and T* marker (1760 Hz) clicks."""
    click = np.zeros((n_samples, 2), dtype=np.float32)
    dur_samps = int(0.022 * TARGET_SR_48K)
    t = np.arange(dur_samps, dtype=np.float32) / float(TARGET_SR_48K)
    env = np.exp(-t / 0.0045)
    b1_wave = (0.28 * np.sin(2.0 * np.pi * 1250.0 * t) * env).astype(np.float32)
    bn_wave = (0.15 * np.sin(2.0 * np.pi * 780.0 * t) * env).astype(np.float32)
    mk_wave = (0.35 * np.sin(2.0 * np.pi * 1760.0 * t) * env).astype(np.float32)

    def _add(pos_abs_48k: int, w: np.ndarray) -> None:
        rel = pos_abs_48k - clip_abs_start_48k
        if 0 <= rel < n_samples:
            end = min(n_samples, rel + len(w))
            seg = w[: end - rel, None]
            click[rel:end] += seg

    for bar in bars:
        beats = bar.get("refined_beats_48k", [])
        for idx, bs in enumerate(beats):
            _add(int(bs), b1_wave if idx == 0 else bn_wave)
    _add(marker_abs_48k, mk_wave)
    return click


def is_item_blind_completed(item: dict[str, Any]) -> bool:
    """Return True iff the listener has saved a blind rating (or completed blind excerpt pins)."""
    anns = item.get("matched_annotations") or []
    for a in anns:
        if int(a.get("blind_completed") or 0) == 1:
            return True
        if a.get("verdict") in ("accept", "reject", "uncertain", "excerpt_completed"):
            return True
    return False


def redact_queue_item_for_client(item: dict[str, Any]) -> dict[str, Any]:
    """Strip all prediction, source, song, timestamp, and grid clues while `is_rated == False`."""
    rated = is_item_blind_completed(item)
    orig_sr = int(item.get("orig_sr") or TARGET_SR_48K)
    ex_span = item.get("excerpt_span_orig")
    clip_s0_sec = (
        orig_to_seconds(int(ex_span[0]), orig_sr)
        if (ex_span and len(ex_span) == 2)
        else float(item.get("anchor_seconds") or 0.0)
    )
    pins = []
    for a in item.get("matched_annotations") or []:
        if a.get("verdict") == "missed_event":
            a_sec = orig_to_seconds(int(a["anchor_orig_sample"]), int(a["orig_sr"]))
            pins.append(
                {
                    "rel_sec_from_excerpt_start": round(max(0.0, a_sec - clip_s0_sec), 2),
                    "pocket_change": a.get("pocket_change"),
                    "setup_fill": a.get("setup_fill"),
                    "notes": a.get("notes") or "",
                }
            )

    if rated:
        return {
            **item,
            "is_rated": True,
            "is_mix_only_bus": item.get("source_tier") == "M2_full_mix_provisional",
            "pinned_changes": pins,
        }

    # Strictly blind payload: zero class, song, band, date, filename, BPM, or confidence clues!
    cand = item.get("candidate") or {}
    elig = cand.get("qa_and_window_eligibility") or {}
    return {
        "queue_id": item["queue_id"],
        "slot_order": int(item.get("slot_order", 0)),
        "queue_kind": item["queue_kind"],
        "is_rated": False,
        "is_mix_only_bus": item.get("source_tier") == "M2_full_mix_provisional",
        "has_4_post_bars_flag": bool(elig.get("has_post_hold_and_tail", True)),
        "pinned_changes": pins,
        "matched_annotations": [],
    }


class PilotAuditionService:
    """In-memory cached audio slicer & annotation service backing the local HTTP player."""

    def __init__(self, repo_root: Path, store: TransitionPilotStore) -> None:
        self.repo_root = Path(repo_root)
        self.store = store
        self._stem_cache: dict[str, dict[str, np.ndarray]] = {}

    def _resolve_source_info(
        self, perf_dict: dict[str, Any], source_id: str
    ) -> tuple[str, dict[str, Any] | None]:
        for s in perf_dict.get("slice_stems", []):
            if s["source_id"] == source_id:
                return "slice_stems", s
        for s in perf_dict.get("full_track_stems", []):
            if s["source_id"] == source_id:
                return "full_track_stems", s
        return "full_mix", None

    def _get_stems(self, stem_rel: str) -> dict[str, np.ndarray]:
        if stem_rel not in self._stem_cache:
            if len(self._stem_cache) >= 4:
                self._stem_cache.pop(next(iter(self._stem_cache)))
            self._stem_cache[stem_rel] = load_stem_bundle_48k(self.repo_root / stem_rel)
        return self._stem_cache[stem_rel]

    def get_queue_item_raw(self, queue_id: str) -> dict[str, Any]:
        queue = self.store.load_listening_queue()
        item = next((q for q in queue if q["queue_id"] == queue_id), None)
        if item is None:
            raise KeyError(f"Unknown queue_id: {queue_id}")
        return item

    def render_queue_item_wav(
        self,
        queue_id: str,
        *,
        span: str = "persistence",
        bus: str = "band_gtr_m6",
        click: bool = False,
        offset_ms: float = 0.0,
        enforce_blind_lock: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        """Render a 48 kHz stereo PCM_16 WAV and timing/context metadata for `queue_id`."""
        assert span in VALID_SPANS, f"Invalid span: {span}"
        assert bus in VALID_BUSES, f"Invalid bus: {bus}"

        item = self.get_queue_item_raw(queue_id)
        rated = is_item_blind_completed(item)
        if enforce_blind_lock and not rated:
            click = False
            offset_ms = 0.0

        perf = self.store.load_performance(item["performance_id"])
        assert perf is not None, f"Missing performance: {item['performance_id']}"
        grid = self.store.load_source_grid(item["source_id"])
        assert grid is not None, f"Missing beat grid for source: {item['source_id']}"
        bars = grid.get("bars", [])
        orig_sr = int(perf["orig_sr"])

        shift_48k = int(round((float(offset_ms) / 1000.0) * TARGET_SR_48K))
        anchor_48k = orig_to_48k(int(item["anchor_orig_sample"]), orig_sr) + shift_48k
        b_idx = int(item["bar_index"])
        bpm = max(50.0, float(item.get("bpm_local") or 115.0))
        bar_48k = int(round(4.0 * (60.0 / bpm) * TARGET_SR_48K))

        if item["queue_kind"] == "random_continuous_excerpt" or span == "random_excerpt":
            ex_span = item.get("excerpt_span_orig") or [
                int(item["anchor_orig_sample"]),
                int(item["anchor_orig_sample"]) + 24 * orig_sr,
            ]
            req_start_48k = orig_to_48k(int(ex_span[0]), orig_sr)
            req_end_48k = orig_to_48k(int(ex_span[1]), orig_sr)
            pre_bars_req = 0
            post_bars_req = 10
        else:
            if span == "quick":
                pre_bars_req, post_bars_req = 2, 2  # 2b pre + arrival bar + 1b after
            elif span == "persistence":
                pre_bars_req, post_bars_req = (
                    8,
                    6,
                )  # 8b pre + arrival bar + 5 full bars after (>=4!)
            else:
                build_info = (
                    (item.get("candidate") or {}).get("inferred_outcomes", {}).get("gradual_build")
                )
                pre_bars_req = int(build_info["build_bars"]) + 2 if build_info else 16
                post_bars_req = 8  # arrival bar + 7 full bars after

            req_start_48k = (
                int(bars[b_idx - pre_bars_req]["start_tp"]["sample_48k"])
                if (b_idx - pre_bars_req) >= 0 and b_idx < len(bars)
                else (anchor_48k - pre_bars_req * bar_48k)
            )
            req_end_48k = (
                int(bars[b_idx + post_bars_req - 1]["end_tp"]["sample_48k"])
                if (b_idx + post_bars_req - 1) < len(bars)
                else (anchor_48k + post_bars_req * bar_48k)
            )

        kind, src_meta = self._resolve_source_info(perf, item["source_id"])
        if kind in ("slice_stems", "full_track_stems") and src_meta is not None:
            src_s0 = int(src_meta["start_sample_48k"])
            stems = self._get_stems(str(src_meta["stem_dir"]))
            src_len = len(stems["drums"])
            src_s1 = src_s0 + src_len

            missing_pre = req_start_48k < src_s0
            missing_post = req_end_48k > src_s1
            act_s0 = max(src_s0, min(src_s1 - 4800, req_start_48k))
            act_s1 = max(act_s0 + 4800, min(src_s1, req_end_48k))
            rel0 = act_s0 - src_s0
            rel1 = act_s1 - src_s0

            d = stems["drums"][rel0:rel1]
            b = stems["bass"][rel0:rel1]
            o = stems["other"][rel0:rel1]
            g = stems["guitar"][rel0:rel1]
            if bus == "accomp":
                pcm = d + b + o
            elif bus == "band_gtr_m6":
                pcm = (d + b + o) + 0.501187 * g
            elif bus == "mix":
                pcm = d + b + o + g
            elif bus == "drums":
                pcm = d
            elif bus == "bass":
                pcm = b
            elif bus == "other":
                pcm = o
            else:
                pcm = g
            effective_bus = bus
            total_avail_after_anchor_48k = max(0, src_s1 - anchor_48k)
            total_avail_before_anchor_48k = max(0, anchor_48k - src_s0)
        else:
            mix_rel = perf.get("authoritative_mix_path")
            assert mix_rel is not None, f"No mix path for {perf['performance_id']}"
            total_48k = orig_to_48k(int(perf["orig_total_samples"]), orig_sr)
            missing_pre = req_start_48k < 0
            missing_post = req_end_48k > total_48k
            act_s0 = max(0, min(total_48k - 4800, req_start_48k))
            act_s1 = max(act_s0 + 4800, min(total_48k, req_end_48k))
            orig_0 = int(round(act_s0 * orig_sr / float(TARGET_SR_48K)))
            orig_len = max(1024, int(round((act_s1 - act_s0) * orig_sr / float(TARGET_SR_48K))))
            pcm, _ = read_stereo_resampled_48k(
                self.repo_root / mix_rel, start_orig=orig_0, frames_orig=orig_len
            )
            act_s1 = act_s0 + len(pcm)
            effective_bus = "mix_only_provisional"
            total_avail_after_anchor_48k = max(0, total_48k - anchor_48k)
            total_avail_before_anchor_48k = max(0, anchor_48k)

        if click:
            pcm = pcm + _synthesize_click_track_48k(len(pcm), act_s0, bars, anchor_48k)

        peak = float(np.max(np.abs(pcm))) if len(pcm) > 0 else 0.0
        if peak > 0.98:
            pcm = pcm * (0.98 / peak)
        pcm = _apply_edge_fade_48k(pcm.astype(np.float32, copy=False))

        buf = io.BytesIO()
        sf.write(buf, pcm, TARGET_SR_48K, subtype="PCM_16", format="WAV")
        wav_bytes = buf.getvalue()

        # Arrival bar takes 1 bar (`bar_48k`); bars AFTER arrival bar = `(avail_after / bar_48k) - 1`
        avail_bars_after_arrival = round(
            max(0.0, (total_avail_after_anchor_48k / float(max(1, bar_48k))) - 1.0), 2
        )
        avail_pre_bars = round(total_avail_before_anchor_48k / float(max(1, bar_48k)), 2)
        insufficient_post_4bar = (
            item["queue_kind"] != "random_continuous_excerpt" and avail_bars_after_arrival < 4.0
        )
        insufficient_pre_8bar = (
            item["queue_kind"] != "random_continuous_excerpt" and avail_pre_bars < 8.0
        )

        marker_sec_in_clip = round((anchor_48k - act_s0) / float(TARGET_SR_48K), 4)
        bar_lines_sec = [
            round((int(br["start_tp"]["sample_48k"]) - act_s0) / float(TARGET_SR_48K), 4)
            for br in bars
            if act_s0 <= int(br["start_tp"]["sample_48k"]) <= act_s1
        ]
        meta: dict[str, Any] = {
            "queue_id": queue_id,
            "span": span,
            "requested_bus": bus,
            "effective_bus": effective_bus,
            "click": click,
            "is_rated": rated,
            "sample_rate": TARGET_SR_48K,
            "channels": 2,
            "frames": len(pcm),
            "duration_sec": round(len(pcm) / float(TARGET_SR_48K), 3),
            "missing_pre_context": missing_pre,
            "missing_post_context": missing_post,
            "available_pre_bars_in_source": avail_pre_bars,
            "available_bars_after_arrival_in_source": avail_bars_after_arrival,
            "insufficient_pre_8bar_context": insufficient_pre_8bar,
            "insufficient_post_4bar_context": insufficient_post_4bar,
            "requested_pre_bars": pre_bars_req,
            "requested_post_bars": post_bars_req,
        }
        if not enforce_blind_lock or rated:
            meta["clip_start_sec_in_recording"] = round(act_s0 / float(TARGET_SR_48K), 3)
            meta["clip_end_sec_in_recording"] = round(act_s1 / float(TARGET_SR_48K), 3)
            meta["marker_sec_in_clip"] = marker_sec_in_clip
            meta["bar_lines_sec_in_clip"] = bar_lines_sec
        else:
            meta["marker_sec_in_clip"] = None
            meta["bar_lines_sec_in_clip"] = []
        return wav_bytes, meta


_AUDITION_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MRT3 Transition &amp; Groove Pilot — Blind Audition (0.1.1)</title>
<style>
  :root {
    --bg: #0d1017; --panel: #161b26; --panel2: #1e2534; --border: #2d364b;
    --text: #e6edf7; --muted: #93a1bc; --accent: #58a6ff; --green: #2ecc71;
    --amber: #f39c12; --red: #e74c3c; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 16px 22px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; font-size: 13.5px;
  }
  header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 10px; padding-bottom: 11px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  h1 { margin: 0; font-size: 18px; }
  .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .layout { display: grid; grid-template-columns: 270px 1fr; gap: 16px; }
  @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }
  .q-list { max-height: 78vh; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .q-item {
    padding: 8px 10px; border-radius: 7px; background: var(--panel2); border: 1px solid transparent;
    cursor: pointer; display: flex; justify-content: space-between; align-items: center;
  }
  .q-item.active { border-color: var(--accent); background: #1a2740; }
  .badge {
    font-size: 11px; padding: 2px 7px; border-radius: 99px; background: #263044; color: var(--muted);
  }
  .badge.ok { background: rgba(46,204,113,0.18); color: var(--green); }
  .badge.rej { background: rgba(231,76,60,0.18); color: var(--red); }
  .badge.warn { background: rgba(243,156,18,0.2); color: var(--amber); }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 9px; }
  button, select, input[type="text"], input[type="number"] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12.5px; cursor: pointer;
  }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: 0.38; cursor: not-allowed; }
  button.active { background: var(--accent); color: #08121e; border-color: var(--accent); font-weight: 600; }
  button.verdict-accept.active { background: var(--green); color: #07170d; border-color: var(--green); }
  button.verdict-reject.active { background: var(--red); color: #fff; border-color: var(--red); }
  button.verdict-uncertain.active { background: var(--amber); color: #1a1102; border-color: var(--amber); }
  canvas {
    width: 100%; height: 92px; background: #0b0e15; border: 1px solid var(--border);
    border-radius: 8px; cursor: crosshair; display: block; margin: 9px 0;
  }
  .blind-box {
    padding: 10px 12px; border-radius: 8px; background: #121722; border: 1px dashed var(--border);
    margin: 10px 0;
  }
  .alert-box {
    padding: 8px 12px; border-radius: 7px; background: rgba(243,156,18,0.14);
    border: 1px solid rgba(243,156,18,0.45); color: var(--amber); font-weight: 600;
    margin-bottom: 10px; display: none;
  }
  .field-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 9px;
    margin: 10px 0;
  }
  .field-card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px;
  }
  .field-card label { display: block; font-size: 11px; color: var(--muted); text-transform: uppercase; margin-bottom: 4px; font-weight: 600; }
  .field-card select, .field-card input { width: 100%; }
  .kv-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 8px; margin-top: 8px;
  }
  .kv { background: var(--panel2); padding: 7px 9px; border-radius: 6px; font-size: 12px; }
  .kv span { color: var(--muted); display: block; font-size: 10.5px; text-transform: uppercase; }
  kbd {
    background: #232b3d; border: 1px solid var(--border); border-radius: 4px;
    padding: 1px 5px; font-size: 11px; font-family: ui-monospace, monospace;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>MRT3 Transition &amp; Groove Pilot — Blind Audition (0.1.1)</h1>
    <div class="sub">Blind Mode Locked Until Rated · Opaque IDs · Default View &ge; 5 Full Bars After Arrival · Raw Annotations Preserved</div>
  </div>
  <div class="row" style="margin:0">
    <span id="progressBadge" class="badge">0 / 0 rated</span>
    <a href="/api/export_annotations" target="_blank"><button>Export Raw Annotations JSON</button></a>
  </div>
</header>

<div class="layout">
  <div class="card">
    <div style="font-weight:600; margin-bottom:8px;">Opaque Listening Queue</div>
    <div id="queueList" class="q-list"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;">
      <div>
        <div id="itemTitle" style="font-size:16px; font-weight:700;">Loading...</div>
        <div id="itemMeta" class="sub"></div>
      </div>
      <div class="row" style="margin:0;">
        <button id="prevBtn">&larr; Prev [K]</button>
        <button id="nextBtn">Next [J] &rarr;</button>
      </div>
    </div>

    <div id="contextAlert" class="alert-box"></div>

    <div class="row">
      <button id="playBtn" style="min-width:96px; font-weight:600;">&#9654; Play [Space]</button>
      <button id="loopBtn" class="active">Loop [L]</button>
      <button id="clickBtn" disabled title="Locked until blind rating is saved">Click: LOCKED [C]</button>
      <span id="playTimeBadge" class="badge">0.00 s / 0.00 s</span>
    </div>

    <div class="row" id="spanRow">
      <span class="sub" style="min-width:52px;">Window:</span>
      <button class="spanBtn active" data-span="persistence">Long / Persistence (8b pre + 5b post-arrival) [P]</button>
      <button class="spanBtn" data-span="extended_build">Extended (16..24b pre + 7b post-arrival) [E]</button>
      <button class="spanBtn" data-span="quick">Short Preview (2b pre + 1b post-arrival) [Q]</button>
    </div>

    <div class="row">
      <span class="sub" style="min-width:52px;">Stem/Bus:</span>
      <button class="busBtn active" data-bus="band_gtr_m6">Band + Gtr(-6dB) [1]</button>
      <button class="busBtn" data-bus="accomp">Accomp (D+B+O) [2]</button>
      <button class="busBtn" data-bus="mix">Full Mix [3]</button>
      <button class="busBtn" data-bus="drums">Drums [4]</button>
      <button class="busBtn" data-bus="bass">Bass [5]</button>
      <button class="busBtn" data-bus="other">Other (prov) [6]</button>
      <button class="busBtn" data-bus="guitar">Guitar [7]</button>
    </div>

    <canvas id="waveCanvas" width="900" height="120"></canvas>
    <audio id="audioEl" loop preload="auto"></audio>

    <!-- Continuous Excerpt Blind Miss-Pinning Box -->
    <div id="excerptPinBox" class="blind-box" style="display:none; border-color:var(--purple);">
      <div style="font-weight:700; color:var(--purple); margin-bottom:6px;">
        Continuous Excerpt Miss-Check — Mark Any Sustained Groove Changes Before Revealing Detections
      </div>
      <div class="row" style="margin-bottom:6px;">
        <button id="pinMissPlayheadBtn" style="border-color:var(--purple); color:var(--purple); font-weight:600;">
          &#128205; Pin Change / Setup at Current Playhead [M]
        </button>
        <button id="finishExcerptBtn" style="background:var(--purple); color:#120824; font-weight:600;">
          Complete Blind Excerpt &amp; Reveal Machine Detections &rarr;
        </button>
      </div>
      <div id="excerptPinsList" class="sub">No changes pinned yet in this excerpt.</div>
    </div>

    <!-- Single-Clip Structured 6-Field Blind Rating Form -->
    <div id="clipRatingSection" style="border-top:1px solid var(--border); padding-top:10px; margin-top:8px;">
      <div style="font-weight:700; margin-bottom:4px;">
        Step 1 (Blind): Rate What You Hear Across All 6 Fields (Unlocks Prediction, Source &amp; Click)
      </div>
      <div class="field-grid">
        <div class="field-card">
          <label>1. Setup / Fill Before Arrival</label>
          <select id="fSetupFill">
            <option value="clear_drum_fill">Clear drum / band setup fill</option>
            <option value="subtle_lead_in">Subtle lead-in / pickup</option>
            <option value="none" selected>No setup / no fill</option>
            <option value="ordinary_syncopation">Ordinary syncopation (in-pocket)</option>
            <option value="stop_or_dropout">Stop-time / dropout</option>
            <option value="loudness_swell_only">Loudness swell / crescendo only</option>
            <option value="uncertain">Uncertain</option>
          </select>
        </div>
        <div class="field-card">
          <label>2. Arrival Character</label>
          <select id="fArrival">
            <option value="exact_downbeat">Exact downbeat arrival / hit</option>
            <option value="gradual_shift">Gradual shift (no single arrival bar)</option>
            <option value="soft_unaccented_boundary">Unaccented bar boundary</option>
            <option value="missed_or_ragged">Missed / ragged landing</option>
            <option value="no_arrival" selected>No arrival / steady continuation</option>
            <option value="uncertain">Uncertain</option>
          </select>
        </div>
        <div class="field-card">
          <label>3. Did the Pocket / Groove Change?</label>
          <select id="fPocketChange">
            <option value="same_pocket" selected>Same pocket retained</option>
            <option value="sustained_new_pocket">Sustained new pocket / feel</option>
            <option value="temporary_departure_returns">Temporary (1–2b) departure, returns</option>
            <option value="ordinary_syncopation">Ordinary syncopation inside same feel</option>
            <option value="loudness_only">Change in loudness / density alone</option>
            <option value="breakdown_or_space">Breakdown / stop / space</option>
            <option value="uncertain">Uncertain</option>
          </select>
        </div>
        <div class="field-card">
          <label>4. How Long Did New Outcome Stay?</label>
          <select id="fPersistence">
            <option value="n_a_no_change" selected>N/A — pocket did not change</option>
            <option value="lt_2_bars">&lt; 2 bars after arrival</option>
            <option value="2_to_3_bars">2–3 bars after arrival</option>
            <option value="4_plus_bars">&ge; 4 full bars after arrival</option>
            <option value="8_plus_bars">&ge; 8 full bars after arrival</option>
            <option value="insufficient_context">Insufficient post-arrival context</option>
          </select>
        </div>
        <div class="field-card">
          <label>5. First Audible Change (Clip Sec)</label>
          <div style="display:flex; gap:5px;">
            <input type="number" id="fFirstChangeSec" step="0.05" min="0" placeholder="none" style="flex:1;" />
            <button type="button" id="stampTimeBtn" title="Stamp current audio playhead [T]">Stamp [T]</button>
            <button type="button" id="clearTimeBtn" title="Clear timestamp">&times;</button>
          </div>
        </div>
        <div class="field-card">
          <label>6. Listener Confidence</label>
          <select id="fConfidence">
            <option value="high" selected>High confidence</option>
            <option value="medium">Medium confidence</option>
            <option value="low">Low / ambiguous</option>
          </select>
        </div>
      </div>

      <div class="row">
        <input type="text" id="notesInput" placeholder="Blind ear notes (e.g. 'snare fill back to identical pocket', 'loudness swell only, same groove')..." style="flex:1;" />
      </div>

      <div class="row">
        <span class="sub" style="font-weight:600;">Save Blind Rating &amp; Unlock Reveal:</span>
        <button class="vBtn verdict-accept" data-v="accept">Rate &amp; Accept Event [A]</button>
        <button class="vBtn verdict-reject" data-v="reject">Rate &amp; Reject / Non-Event [X]</button>
        <button class="vBtn verdict-uncertain" data-v="uncertain">Rate Uncertain [U]</button>
        <span id="saveStatus" class="sub" style="font-weight:600; color:var(--green);"></span>
      </div>
    </div>

    <!-- Locked Machine Reveal & Post-Rating Timing/Meter Adjustment Box -->
    <div class="blind-box" id="blindBox">
      <div id="blindHiddenMsg" style="color:var(--muted);">
        &#128274; <strong>Strict Blind Lock Active:</strong> Predicted class, source song/filename, confidence/SNR, beat click, and <code>T*</code> marker are redacted by the server until you submit your blind rating above.
      </div>
      <div id="blindRevealedContent" style="display:none;"></div>

      <div id="postRevealControls" style="display:none; border-top:1px solid var(--border); margin-top:10px; padding-top:10px;">
        <div class="row">
          <span class="sub" style="font-weight:600;">Post-Reveal Grid &amp; Label Check:</span>
          <button class="nudgeBtn" data-mode="bar" data-dir="-1">-1 Bar</button>
          <button class="nudgeBtn" data-mode="beat" data-dir="-1">-1 Beat</button>
          <button class="nudgeBtn" data-mode="ms" data-dir="-25">-25 ms</button>
          <button class="nudgeBtn" data-mode="ms" data-dir="25">+25 ms</button>
          <button class="nudgeBtn" data-mode="beat" data-dir="1">+1 Beat</button>
          <button class="nudgeBtn" data-mode="bar" data-dir="1">+1 Bar</button>
          <button id="resetOffsetBtn">Reset (0 ms)</button>
          <span id="offsetLabel" class="badge">offset: 0 ms</span>
        </div>
        <div class="row">
          <label class="sub">Post-Reveal Relabel Group:
            <select id="relabelGroup">
              <option value="">(keep blind rating)</option>
              <option value="fill_return">Fill, return</option>
              <option value="fill_change">Fill, change</option>
              <option value="change_without_fill">Change without fill</option>
              <option value="dynamics_and_space">Dynamics and space</option>
              <option value="controls">Control / non-event</option>
            </select>
          </label>
          <label class="sub">Fable Cue:
            <select id="relabelCue">
              <option value="">(keep / unset)</option>
              <option value="MARK">MARK (&plusmn;1.5 dB fill)</option>
              <option value="LIFT">LIFT (+1.5..+4.5 dB)</option>
              <option value="PEAK">PEAK (&ge; +4.5 dB)</option>
              <option value="RELEASE">RELEASE (-1.5..-4.5 dB)</option>
              <option value="DROP">DROP (&le; -4.5 dB)</option>
              <option value="STOP">STOP</option>
              <option value="HALF_TIME">HALF_TIME</option>
            </select>
          </label>
          <label class="sub">Clock / Meter Check:
            <select id="meterNote">
              <option value="4_4_ok">4/4 phase OK</option>
              <option value="wrong_beat">Wrong beat placement</option>
              <option value="wrong_downbeat_phase">4/4 wrong bar phase</option>
              <option value="tempo_octave_error">Tracker 2x/0.5x octave error</option>
              <option value="halftime_feel">Half-time feel</option>
              <option value="triplet_12_8">Triplet / 12/8 feel</option>
              <option value="not_4_4">Not 4/4 / odd meter</option>
            </select>
          </label>
          <button id="updatePostRevealBtn">Save Post-Reveal Refinement</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let queue = [];
let idx = 0;
let state = {
  span: "persistence",
  bus: "band_gtr_m6",
  click: false,
  loop: true,
  offsetMs: 0,
  clipMeta: null,
  peaks: null,
  verdict: ""
};

const audioEl = document.getElementById("audioEl");
const canvas = document.getElementById("waveCanvas");
const ctx = canvas.getContext("2d");

async function loadQueue(preserveIdx) {
  const res = await fetch("/api/queue");
  const data = await res.json();
  queue = data.items || [];
  renderSidebar();
  if (queue.length > 0) {
    await selectItem(preserveIdx !== undefined ? preserveIdx : 0);
  }
}

function renderSidebar() {
  const list = document.getElementById("queueList");
  list.innerHTML = "";
  let ratedCount = 0;
  queue.forEach((it, i) => {
    if (it.is_rated) ratedCount++;
    const div = document.createElement("div");
    div.className = "q-item" + (i === idx ? " active" : "");
    const modeTag = it.queue_kind === "random_continuous_excerpt" ? "Excerpt" : "Clip";
    const anns = it.matched_annotations || [];
    const latest = anns.find(a => a.verdict !== "missed_event") || anns[anns.length - 1] || null;
    let bClass = "badge";
    let bText = it.is_rated ? (latest ? latest.verdict : "rated") : "blind";
    if (it.is_rated && latest) {
      bClass += (latest.verdict === "accept" ? " ok" : (latest.verdict === "reject" ? " rej" : " warn"));
    }
    const subLine = it.is_rated && it.song
      ? `${it.band} · ${it.song} (${it.target_group})`
      : `${modeTag} #${i + 1} · locked`;
    div.innerHTML = `
      <div>
        <div style="font-weight:600; font-family:ui-monospace,monospace;">${it.queue_id}</div>
        <div class="sub">${subLine}</div>
      </div>
      <span class="${bClass}">${bText}</span>`;
    div.onclick = () => selectItem(i);
    list.appendChild(div);
  });
  document.getElementById("progressBadge").textContent = `${ratedCount} / ${queue.length} rated`;
}

async function selectItem(newIdx) {
  idx = Math.max(0, Math.min(queue.length - 1, newIdx));
  const it = queue[idx];
  const isExcerpt = it.queue_kind === "random_continuous_excerpt";
  const anns = it.matched_annotations || [];
  const latest = anns.find(a => a.verdict !== "missed_event") || null;

  if (!it.is_rated) {
    state.click = false;
    state.offsetMs = 0;
  } else {
    state.offsetMs = latest ? (latest.onset_correction_ms || 0) : 0;
  }
  state.verdict = latest ? latest.verdict : "";
  if (isExcerpt) {
    state.span = "random_excerpt";
  } else if (state.span === "random_excerpt") {
    state.span = "persistence";
  }

  document.getElementById("spanRow").style.display = isExcerpt ? "none" : "flex";
  document.getElementById("excerptPinBox").style.display = isExcerpt ? "block" : "none";
  document.getElementById("clipRatingSection").style.display = isExcerpt ? "none" : "block";

  // Populate structured fields
  document.getElementById("fSetupFill").value = latest && latest.setup_fill ? latest.setup_fill : "none";
  document.getElementById("fArrival").value = latest && latest.arrival_rating ? latest.arrival_rating : "no_arrival";
  document.getElementById("fPocketChange").value = latest && latest.pocket_change ? latest.pocket_change : "same_pocket";
  document.getElementById("fPersistence").value = latest && latest.persistence_rating ? latest.persistence_rating : "n_a_no_change";
  document.getElementById("fFirstChangeSec").value = (latest && latest.first_audible_change_sec !== null && latest.first_audible_change_sec !== undefined) ? latest.first_audible_change_sec : "";
  document.getElementById("fConfidence").value = latest && latest.listener_confidence ? latest.listener_confidence : "high";
  document.getElementById("notesInput").value = latest ? (latest.notes || "") : "";
  document.getElementById("relabelGroup").value = latest ? (latest.relabel_group || "") : "";
  document.getElementById("relabelCue").value = latest ? (latest.relabel_cue || "") : "";
  document.getElementById("meterNote").value = latest && latest.meter_note ? latest.meter_note : "4_4_ok";
  document.getElementById("saveStatus").textContent = "";

  const isMixOnly = Boolean(it.is_mix_only_bus);
  if (isMixOnly && state.bus !== "mix") state.bus = "mix";
  document.querySelectorAll(".busBtn").forEach(b => {
    b.disabled = isMixOnly && b.dataset.bus !== "mix";
  });

  renderExcerptPins(it);
  updateControlHighlights();
  renderRevealPanel();
  renderSidebar();
  await reloadAudio(false);
}

function renderExcerptPins(it) {
  const el = document.getElementById("excerptPinsList");
  const pins = it.pinned_changes || [];
  if (!pins.length) {
    el.textContent = "No sustained changes pinned yet in this continuous excerpt.";
    return;
  }
  el.innerHTML = "Pinned timestamps: " + pins.map(p => `<code>@${p.rel_sec_from_excerpt_start.toFixed(2)}s</code>`).join(", ");
}

function updateControlHighlights() {
  const it = queue[idx];
  if (!it) return;
  const clickBtn = document.getElementById("clickBtn");
  clickBtn.disabled = !it.is_rated;
  clickBtn.textContent = !it.is_rated ? "Click: LOCKED [C]" : (state.click ? "Click: ON [C]" : "Click: OFF [C]");
  clickBtn.classList.toggle("active", Boolean(it.is_rated && state.click));
  document.getElementById("loopBtn").classList.toggle("active", state.loop);
  document.getElementById("offsetLabel").textContent = `offset: ${Math.round(state.offsetMs)} ms`;
  document.querySelectorAll(".spanBtn").forEach(b => b.classList.toggle("active", b.dataset.span === state.span));
  document.querySelectorAll(".busBtn").forEach(b => b.classList.toggle("active", b.dataset.bus === state.bus));
  document.querySelectorAll(".vBtn").forEach(b => b.classList.toggle("active", b.dataset.v === state.verdict));

  if (!it.is_rated) {
    const label = it.queue_kind === "random_continuous_excerpt" ? "Blind Continuous Excerpt" : "Blind Clip";
    document.getElementById("itemTitle").textContent = `${label} · ${it.queue_id} (Item ${idx + 1} of ${queue.length})`;
    document.getElementById("itemMeta").textContent = "Source, song, confidence, click, and T* marker hidden until blind rating is saved.";
  } else {
    document.getElementById("itemTitle").textContent = `[REVEALED · ${it.queue_id}] ${(it.band || "").toUpperCase()} — ${it.song} (${it.show_date})`;
    document.getElementById("itemMeta").textContent = `Source: ${it.source_id} (${it.source_tier}) · Stratum: ${it.audit_stratum || "curated"} · Anchor: ${(it.anchor_seconds || 0).toFixed(2)}s · ~${(it.bpm_local || 0).toFixed(1)} BPM`;
  }
}

function renderRevealPanel() {
  const it = queue[idx];
  const hiddenMsg = document.getElementById("blindHiddenMsg");
  const revDiv = document.getElementById("blindRevealedContent");
  const postCtrl = document.getElementById("postRevealControls");
  if (!it || !it.is_rated) {
    hiddenMsg.style.display = "block";
    revDiv.style.display = "none";
    postCtrl.style.display = "none";
    return;
  }
  hiddenMsg.style.display = "none";
  revDiv.style.display = "block";
  postCtrl.style.display = it.queue_kind === "random_continuous_excerpt" ? "none" : "block";

  if (it.queue_kind === "random_continuous_excerpt") {
    const dets = it.excerpt_machine_detections || [];
    const detHtml = dets.length
      ? dets.map(d => `<li><code>@${d.seconds_in_excerpt}s</code> — <strong>${d.pilot_group}</strong> (${d.provisional_fable_cue}, SNR=${d.feel_change_snr}, subbucket=${d.provisional_feel_subbucket}, clock_ok=${d.clock_reliable_4_4})</li>`).join("")
      : "<li><em>Zero non-control machine detections in this span.</em></li>";
    revDiv.innerHTML = `
      <div style="font-weight:700; color:var(--accent); margin-bottom:4px;">
        Continuous Excerpt Revealed · Region Clock Status: <code>${it.excerpt_region_kind || "n/a"}</code>
      </div>
      <ul style="margin:4px 0 0 18px; padding:0;">${detHtml}</ul>`;
    return;
  }

  const c = it.candidate || {};
  const obs = c.recorded_observations || {};
  const inf = c.inferred_outcomes || {};
  const elig = c.qa_and_window_eligibility || {};
  const conf = inf.confounders || {};
  revDiv.innerHTML = `
    <div style="font-weight:700; color:var(--accent);">
      Machine Group: <code>${c.pilot_group}</code> · Provisional Fable Cue: <code>${inf.provisional_fable_cue}</code>
      · Feel Sub-Rule: <code>${inf.provisional_feel_subbucket || "n/a"}</code>
      · Arrival Shape: <code>${inf.arrival_shape || "n/a"}</code>
      ${it.diagnostic_reason ? " · Audit Reason: <code>" + it.diagnostic_reason + "</code>" : ""}
    </div>
    <div class="kv-grid">
      <div class="kv"><span>Level &Delta; (post2 - pre4)</span>${(obs.delta_level_db || 0) >= 0 ? "+" : ""}${obs.delta_level_db} dB</div>
      <div class="kv"><span>Fill / Confidence</span>${inf.fill_present} (${inf.fill_confidence}) · z=${obs.drum_excess_z}</div>
      <div class="kv"><span>Feel SNR &amp; 4b Post-Landing</span>SNR=${inf.feel_change_snr} · lasts_4b=${inf.outcome_lasts_4_bars_after_landing} (tpl4b=${inf.template_persists_4_bars_after_landing})</div>
      <div class="kv"><span>Landing Attacks</span>Crash=${inf.crash_detected} · Kick40ms=${inf.kick_within_40ms} · Bass60ms=${inf.bass_within_60ms}</div>
      <div class="kv"><span>Clock &amp; 40s Eligibility</span>${conf.meter_status} (margin=${conf.phase_margin}) · 40s_fit=${elig.fits_40s_training_window} · train_ok=${elig.training_eligible}</div>
      <div class="kv"><span>Confounders</span>GtrStable=${conf.guitar_rhythm_stable} · HarmChg=${conf.harmonic_change_driven} · GtrAlone=${conf.guitar_alone_driven}</div>
    </div>`;
}

async function reloadAudio(keepPlaying) {
  const it = queue[idx];
  if (!it) return;
  const wasPlaying = keepPlaying || !audioEl.paused;
  const prevFrac = audioEl.duration ? (audioEl.currentTime / audioEl.duration) : 0;
  const clickFlag = (it.is_rated && state.click) ? 1 : 0;
  const offVal = it.is_rated ? state.offsetMs : 0;
  const url = `/api/audio?queue_id=${encodeURIComponent(it.queue_id)}&span=${state.span}&bus=${state.bus}&click=${clickFlag}&offset_ms=${offVal}`;
  const metaRes = await fetch(url + "&meta_only=1");
  state.clipMeta = await metaRes.json();

  const alertEl = document.getElementById("contextAlert");
  const warns = [];
  if (state.clipMeta.insufficient_post_4bar_context) {
    warns.push(`INSUFFICIENT POST-ARRIVAL CONTEXT: only ${state.clipMeta.available_bars_after_arrival_in_source} bars available after arrival bar (< 4 full bars required)`);
  } else if (state.clipMeta.missing_post_context) {
    warns.push(`Window post-tail clipped at slice edge (${state.clipMeta.available_bars_after_arrival_in_source} bars available after arrival)`);
  }
  if (state.clipMeta.insufficient_pre_8bar_context) {
    warns.push(`SHORT PRE-CONTEXT: only ${state.clipMeta.available_pre_bars_in_source} bars before arrival (< 8 bars)`);
  } else if (state.clipMeta.missing_pre_context) {
    warns.push("Extended pre-window clipped at slice start");
  }
  if (state.clipMeta.effective_bus === "mix_only_provisional") {
    warns.push("Provisional Full-Mix Audio Only (isolated stems unavailable for this clip)");
  }
  alertEl.style.display = warns.length ? "block" : "none";
  alertEl.textContent = warns.length ? "⚠ " + warns.join(" · ") : "";

  audioEl.src = url;
  audioEl.loop = state.loop;
  await decodeWaveformPeaks(url);
  if (prevFrac > 0 && prevFrac < 1 && keepPlaying) {
    audioEl.currentTime = prevFrac * (state.clipMeta.duration_sec || 1);
  }
  if (wasPlaying) audioEl.play().catch(() => {});
  drawCanvas();
}

async function decodeWaveformPeaks(url) {
  try {
    const resp = await fetch(url);
    const buf = await resp.arrayBuffer();
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    const audioBuf = await ac.decodeAudioData(buf);
    const ch = audioBuf.getChannelData(0);
    const bins = 300;
    const step = Math.max(1, Math.floor(ch.length / bins));
    const pks = [];
    for (let i = 0; i < bins; i++) {
      let mx = 0;
      for (let j = i * step; j < Math.min(ch.length, (i + 1) * step); j += 4) {
        const v = Math.abs(ch[j]);
        if (v > mx) mx = v;
      }
      pks.push(mx);
    }
    state.peaks = pks;
    ac.close();
  } catch (e) {
    state.peaks = null;
  }
}

function drawCanvas() {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (state.peaks) {
    ctx.fillStyle = "#2b4266";
    const bw = w / state.peaks.length;
    state.peaks.forEach((p, i) => {
      const bh = Math.max(2, p * (h - 14));
      ctx.fillRect(i * bw, (h - bh) / 2, Math.max(1, bw - 1), bh);
    });
  }
  const it = queue[idx];
  const dur = (state.clipMeta && state.clipMeta.duration_sec) || audioEl.duration || 1;
  if (audioEl.duration) {
    document.getElementById("playTimeBadge").textContent = `${audioEl.currentTime.toFixed(2)} s / ${dur.toFixed(2)} s`;
  }
  // Draw user's stamped first-audible-change line (green dashed) even while blind
  const fcVal = parseFloat(document.getElementById("fFirstChangeSec").value);
  if (!isNaN(fcVal) && fcVal >= 0 && fcVal <= dur) {
    const fx = (fcVal / dur) * w;
    ctx.strokeStyle = "#2ecc71";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(fx, 0); ctx.lineTo(fx, h); ctx.stroke();
  }
  // Machine bar lines & T* marker drawn ONLY after blind rating is saved (`it.is_rated === true`)
  if (it && it.is_rated && state.clipMeta) {
    if (state.clipMeta.bar_lines_sec_in_clip) {
      ctx.strokeStyle = "rgba(147,161,188,0.32)";
      ctx.lineWidth = 1;
      state.clipMeta.bar_lines_sec_in_clip.forEach(bs => {
        const x = (bs / dur) * w;
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      });
    }
    if (state.clipMeta.marker_sec_in_clip !== null && state.clipMeta.marker_sec_in_clip !== undefined) {
      const mx = (state.clipMeta.marker_sec_in_clip / dur) * w;
      ctx.strokeStyle = "#f39c12";
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(mx, 0); ctx.lineTo(mx, h); ctx.stroke();
    }
  }
  if (audioEl.duration) {
    const px = (audioEl.currentTime / audioEl.duration) * w;
    ctx.strokeStyle = "#58a6ff";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
  }
}
setInterval(drawCanvas, 60);

canvas.addEventListener("click", (ev) => {
  if (!state.clipMeta) return;
  const it = queue[idx];
  const rect = canvas.getBoundingClientRect();
  const frac = (ev.clientX - rect.left) / rect.width;
  const clickedSec = frac * state.clipMeta.duration_sec;
  if (ev.shiftKey && it && it.is_rated && state.clipMeta.marker_sec_in_clip !== null) {
    const deltaSec = clickedSec - state.clipMeta.marker_sec_in_clip;
    state.offsetMs += deltaSec * 1000.0;
    updateControlHighlights();
    reloadAudio(true);
  } else {
    audioEl.currentTime = clickedSec;
    drawCanvas();
  }
});

async function submitAnnotation(verdictOverride, playheadPinSec) {
  const it = queue[idx];
  if (!it) return;
  const v = verdictOverride || state.verdict || "uncertain";
  const fcRaw = document.getElementById("fFirstChangeSec").value;
  const fcSec = fcRaw !== "" ? parseFloat(fcRaw) : null;
  const payload = {
    queue_id: it.queue_id,
    span: state.span,
    bus: state.bus,
    verdict: v,
    setup_fill: document.getElementById("fSetupFill").value || null,
    arrival_rating: document.getElementById("fArrival").value || null,
    pocket_change: document.getElementById("fPocketChange").value || null,
    persistence_rating: document.getElementById("fPersistence").value || null,
    first_audible_change_sec: !isNaN(fcSec) ? fcSec : null,
    listener_confidence: document.getElementById("fConfidence").value || null,
    playhead_sec_in_clip: playheadPinSec !== undefined ? playheadPinSec : null,
    relabel_group: it.is_rated ? (document.getElementById("relabelGroup").value || null) : null,
    relabel_cue: it.is_rated ? (document.getElementById("relabelCue").value || null) : null,
    meter_note: it.is_rated ? (document.getElementById("meterNote").value || null) : null,
    onset_correction_ms: it.is_rated ? state.offsetMs : 0.0,
    blind_revealed: Boolean(it.is_rated),
    notes: document.getElementById("notesInput").value || ""
  };
  await fetch("/api/annotate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  document.getElementById("saveStatus").textContent = `Saved (${v}) ✓`;
  await loadQueue(idx);
}

document.getElementById("playBtn").onclick = () => {
  if (audioEl.paused) { audioEl.play(); }
  else { audioEl.pause(); }
};
audioEl.onplay = () => { document.getElementById("playBtn").innerHTML = "&#10074;&#10074; Pause [Space]"; };
audioEl.onpause = () => { document.getElementById("playBtn").innerHTML = "&#9654; Play [Space]"; };

document.getElementById("loopBtn").onclick = () => { state.loop = !state.loop; audioEl.loop = state.loop; updateControlHighlights(); };
document.getElementById("clickBtn").onclick = () => {
  const it = queue[idx];
  if (!it || !it.is_rated) return;
  state.click = !state.click;
  updateControlHighlights();
  reloadAudio(true);
};
document.getElementById("prevBtn").onclick = () => selectItem(idx - 1);
document.getElementById("nextBtn").onclick = () => selectItem(idx + 1);

document.getElementById("stampTimeBtn").onclick = () => {
  document.getElementById("fFirstChangeSec").value = (audioEl.currentTime || 0).toFixed(2);
  drawCanvas();
};
document.getElementById("clearTimeBtn").onclick = () => {
  document.getElementById("fFirstChangeSec").value = "";
  drawCanvas();
};

document.querySelectorAll(".spanBtn").forEach(b => {
  b.onclick = () => { state.span = b.dataset.span; updateControlHighlights(); reloadAudio(true); };
});
document.querySelectorAll(".busBtn").forEach(b => {
  b.onclick = () => { if (!b.disabled) { state.bus = b.dataset.bus; updateControlHighlights(); reloadAudio(true); } };
});
document.querySelectorAll(".nudgeBtn").forEach(b => {
  b.onclick = () => {
    const it = queue[idx];
    if (!it || !it.is_rated) return;
    const beatMs = 60000.0 / Math.max(50.0, it.bpm_local || 115.0);
    const dir = parseFloat(b.dataset.dir);
    if (b.dataset.mode === "ms") state.offsetMs += dir;
    else if (b.dataset.mode === "beat") state.offsetMs += dir * beatMs;
    else if (b.dataset.mode === "bar") state.offsetMs += dir * 4.0 * beatMs;
    updateControlHighlights();
    reloadAudio(true);
  };
});
document.getElementById("resetOffsetBtn").onclick = () => { state.offsetMs = 0; updateControlHighlights(); reloadAudio(true); };
document.getElementById("pinMissPlayheadBtn").onclick = () => {
  submitAnnotation("missed_event", audioEl.currentTime || 0.0);
};
document.getElementById("finishExcerptBtn").onclick = () => {
  submitAnnotation("excerpt_completed");
};
document.querySelectorAll(".vBtn").forEach(b => { b.onclick = () => submitAnnotation(b.dataset.v); });
document.getElementById("updatePostRevealBtn").onclick = () => submitAnnotation(state.verdict || "accept");

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  const it = queue[idx];
  const isExcerpt = it && it.queue_kind === "random_continuous_excerpt";
  if (e.code === "Space") { e.preventDefault(); document.getElementById("playBtn").click(); }
  else if (k === "c") document.getElementById("clickBtn").click();
  else if (k === "l") document.getElementById("loopBtn").click();
  else if (k === "t" && !isExcerpt) document.getElementById("stampTimeBtn").click();
  else if (k === "q" && !isExcerpt) document.querySelector('.spanBtn[data-span="quick"]').click();
  else if (k === "p" && !isExcerpt) document.querySelector('.spanBtn[data-span="persistence"]').click();
  else if (k === "e" && !isExcerpt) document.querySelector('.spanBtn[data-span="extended_build"]').click();
  else if (k === "j") selectItem(idx + 1);
  else if (k === "k") selectItem(idx - 1);
  else if (k === "a" && !isExcerpt) submitAnnotation("accept");
  else if (k === "x" && !isExcerpt) submitAnnotation("reject");
  else if (k === "u" && !isExcerpt) submitAnnotation("uncertain");
  else if (k === "m" && isExcerpt) document.getElementById("pinMissPlayheadBtn").click();
  else if (k >= "1" && k <= "7") {
    const btns = document.querySelectorAll(".busBtn");
    const bi = parseInt(k) - 1;
    if (btns[bi] && !btns[bi].disabled) btns[bi].click();
  }
});

loadQueue();
</script>
</body>
</html>
"""


def make_audition_handler(service: PilotAuditionService) -> type[BaseHTTPRequestHandler]:
    """Build HTTP request handler bound to `service` with strict blind redaction."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = _AUDITION_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/queue":
                raw_items = service.store.load_listening_queue()
                redacted = [redact_queue_item_for_client(it) for it in raw_items]
                self._send_json({"items": redacted})
                return
            if parsed.path == "/api/export_annotations":
                self._send_json({"annotations": service.store.list_annotations()})
                return
            if parsed.path == "/api/audio":
                qs = parse_qs(parsed.query)
                qid = (qs.get("queue_id") or [""])[0]
                span = (qs.get("span") or ["persistence"])[0]
                bus = (qs.get("bus") or ["band_gtr_m6"])[0]
                click = (qs.get("click") or ["0"])[0] == "1"
                offset_ms = float((qs.get("offset_ms") or ["0"])[0])
                meta_only = (qs.get("meta_only") or ["0"])[0] == "1"
                try:
                    wav_bytes, meta = service.render_queue_item_wav(
                        qid,
                        span=span,
                        bus=bus,
                        click=click,
                        offset_ms=offset_ms,
                        enforce_blind_lock=True,
                    )
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                if meta_only:
                    self._send_json(meta)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                if meta.get("is_rated") and meta.get("marker_sec_in_clip") is not None:
                    self.send_header("X-Marker-Sec-In-Clip", str(meta["marker_sec_in_clip"]))
                self.send_header("X-Missing-Pre-Context", str(meta["missing_pre_context"]))
                self.send_header("X-Missing-Post-Context", str(meta["missing_post_context"]))
                self.send_header(
                    "X-Insufficient-Post-4Bar-Context",
                    str(meta["insufficient_post_4bar_context"]),
                )
                self.end_headers()
                self.wfile.write(wav_bytes)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/annotate":
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                verdict = str(body["verdict"])
                qid = body.get("queue_id") or body.get("queue_id_hint")
                fc_clip_sec = body.get("first_audible_change_sec")
                fc_clip_val = float(fc_clip_sec) if fc_clip_sec is not None else None
                fc_rec_val: float | None = None

                if qid and "performance_id" not in body:
                    try:
                        item = service.get_queue_item_raw(str(qid))
                    except KeyError as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                        return
                    perf_id = str(item["performance_id"])
                    orig_sr = int(item["orig_sr"])
                    cand_id = item.get("candidate_id")
                    span_used = str(body.get("span") or "persistence")
                    _, clip_meta = service.render_queue_item_wav(
                        str(qid), span=span_used, bus="band_gtr_m6", enforce_blind_lock=False
                    )
                    clip_s0_rec = float(clip_meta.get("clip_start_sec_in_recording") or 0.0)
                    if fc_clip_val is not None:
                        fc_rec_val = round(clip_s0_rec + fc_clip_val, 3)
                    if verdict == "missed_event" and body.get("playhead_sec_in_clip") is not None:
                        pin_rec_sec = clip_s0_rec + float(body["playhead_sec_in_clip"])
                        anchor_orig = max(0, int(round(pin_rec_sec * orig_sr)))
                    else:
                        anchor_orig = int(item["anchor_orig_sample"])
                else:
                    perf_id = str(body["performance_id"])
                    anchor_orig = int(body["anchor_orig_sample"])
                    orig_sr = int(body["orig_sr"])
                    cand_id = body.get("candidate_id_hint")

                saved = service.store.save_annotation(
                    performance_id=perf_id,
                    anchor_orig_sample=anchor_orig,
                    orig_sr=orig_sr,
                    verdict=verdict,
                    relabel_group=body.get("relabel_group"),
                    relabel_cue=body.get("relabel_cue"),
                    meter_note=body.get("meter_note"),
                    onset_correction_ms=float(body.get("onset_correction_ms") or 0.0),
                    blind_revealed=bool(body.get("blind_revealed")),
                    notes=str(body.get("notes") or ""),
                    candidate_id_hint=cand_id,
                    queue_id_hint=str(qid) if qid else None,
                    setup_fill=body.get("setup_fill"),
                    arrival_rating=body.get("arrival_rating"),
                    pocket_change=body.get("pocket_change"),
                    persistence_rating=body.get("persistence_rating"),
                    first_audible_change_sec=fc_clip_val,
                    first_audible_change_rec_sec=fc_rec_val,
                    listener_confidence=body.get("listener_confidence"),
                    raw_rating=body,
                )
                self._send_json({"ok": True, "annotation": saved})
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return _Handler


def verify_all_playback_links(service: PilotAuditionService) -> dict[str, Any]:
    """Verify every queue item renders valid 48 kHz 2-ch WAV audio across quick & persistence."""
    queue = service.store.load_listening_queue()
    checked = 0
    errors: list[str] = []
    for it in queue:
        qid = it["queue_id"]
        spans = (
            ("random_excerpt",)
            if it["queue_kind"] == "random_continuous_excerpt"
            else ("quick", "persistence")
        )
        buses = (
            ("mix",)
            if it["source_tier"] == "M2_full_mix_provisional"
            else ("band_gtr_m6", "accomp", "drums")
        )
        for sp in spans:
            for bs in buses:
                try:
                    wav_bytes, _ = service.render_queue_item_wav(
                        qid, span=sp, bus=bs, click=(sp == "quick")
                    )
                    info = sf.info(io.BytesIO(wav_bytes))
                    if info.samplerate != TARGET_SR_48K or info.channels != 2 or info.frames <= 0:
                        errors.append(
                            f"{qid} ({sp}/{bs}): bad WAV sr={info.samplerate} ch={info.channels} fr={info.frames}"
                        )
                    checked += 1
                except Exception as exc:
                    errors.append(f"{qid} ({sp}/{bs}): {exc}")
    return {
        "queue_items": len(queue),
        "links_checked": checked,
        "all_ok": len(errors) == 0,
        "errors": errors,
    }


def serve_pilot_audition(
    service: PilotAuditionService,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_AUDITION_PORT,
) -> ThreadingHTTPServer:
    """Create a bound `ThreadingHTTPServer` on private localhost (default port 8788)."""
    handler_cls = make_audition_handler(service)
    return ThreadingHTTPServer((host, port), handler_cls)
