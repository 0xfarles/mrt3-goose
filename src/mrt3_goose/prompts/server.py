"""Local HTTP server & dark-mode single-page UI for Goose 10-Second Audio Prompt Roulette."""

from __future__ import annotations

import io
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlparse
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k, slugify_name, write_pcm_48k
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.window_scorer import (
    DEFAULT_WINDOW_SEC,
    SOURCE_DEMIXED_ACCOMP,
    render_snippet_48k,
)

logger = logging.getLogger(__name__)

DEFAULT_A2A_PRESETS_DIR = Path.home() / "Documents" / "Magenta" / "magenta-rt-v3" / "a2a_presets"
DEFAULT_A2A_BRIDGE_URL = "http://127.0.0.1:62422"
_VALID_ROLES = ("bass", "drums", "other")
_SAFE_PRESET_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def _encode_wav_bytes_48k(audio_48k_stereo: Any, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio_48k_stereo, TARGET_SAMPLE_RATE, format="WAV", subtype=subtype)
    return buf.getvalue()


def _format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}m{s % 60:02d}s"


def _list_saved_prompts(save_dir: Path) -> list[dict[str, Any]]:
    if not save_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(save_dir.glob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            info = sf.info(str(p))
            items.append(
                {
                    "filename": p.name,
                    "path": str(p.resolve()),
                    "duration_sec": round(float(info.duration), 2),
                    "sample_rate": int(info.samplerate),
                    "channels": int(info.channels),
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }
            )
        except Exception:
            continue
    return items


def _build_safe_save_filename(
    *,
    show_date: str,
    song: str,
    vibe: str,
    start_sec: float,
    source_mode: str,
    custom_label: str = "",
) -> str:
    if custom_label.strip():
        stem = slugify_name(custom_label.strip())
    else:
        date_part = re.sub(r"[^0-9-]", "", show_date) or "goose"
        song_part = slugify_name(song)[:32]
        vibe_part = slugify_name(vibe)
        tag = "accomp" if source_mode == SOURCE_DEMIXED_ACCOMP else "mix"
        stem = f"{date_part}_{song_part}_{vibe_part}_{tag}_{_format_mmss(start_sec)}"
    return f"{stem}.wav"


def _build_safe_preset_id(
    *,
    show_date: str,
    song: str,
    vibe: str,
    start_sec: float,
    custom_label: str = "",
) -> str:
    if custom_label.strip():
        base = slugify_name(custom_label.strip())
    else:
        date_part = re.sub(r"[^0-9]", "", show_date)[-6:] or "jam"
        song_part = slugify_name(song)[:20]
        vibe_part = slugify_name(vibe)[:8]
        base = f"{date_part}_{song_part}_{vibe_part}_{_format_mmss(start_sec)}"
    preset_id = re.sub(r"[^a-zA-Z0-9_-]", "_", f"roulette_{base}")[:64].rstrip("_-")
    assert _SAFE_PRESET_ID_RE.match(preset_id), f"Invalid preset ID generated: {preset_id!r}"
    return preset_id


def _default_http_get(url: str, timeout: float = 3.5) -> tuple[int, str]:
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body
    except URLError as exc:
        raise ConnectionError(str(exc.reason)) from exc


class _LazyMusicCoCaTokenizer:
    """Lazy-loads standalone MusicCoCa on first Send-to-A2A click and caches it in-process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._mrt_audio: Any = None

    def encode_tokens(self, wav_48k_stereo: np.ndarray) -> list[int]:
        assert wav_48k_stereo.ndim == 2 and wav_48k_stereo.shape[1] == 2, (
            f"Expected stereo (N, 2) audio at 48 kHz, got {wav_48k_stereo.shape}"
        )
        with self._lock:
            if self._model is None:
                from magenta_rt import audio as mrt_audio
                from magenta_rt.mlx import musiccoca

                self._mrt_audio = mrt_audio
                self._model = musiccoca.MusicCoCa()
            emb = self._model.embed(
                self._mrt_audio.Waveform(
                    np.ascontiguousarray(wav_48k_stereo, dtype=np.float32), TARGET_SAMPLE_RATE
                ),
                pool_across_time=True,
                use_mapper=False,
                seed=0,
            )
            assert not isinstance(emb, list)
            raw = self._model.tokenize(np.asarray(emb, dtype=np.float32)).tolist()
        return _validate_musiccoca_tokens(raw)


def _validate_musiccoca_tokens(tokens: list[Any]) -> list[int]:
    ints = [int(t) for t in tokens]
    assert len(ints) == 12, f"Expected 12 MusicCoCa tokens, got {len(ints)}"
    for i, t in enumerate(ints):
        assert 0 <= t < 1024, f"MusicCoCa token[{i}]={t} out of [0, 1023]"
    return ints


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>mrt3-goose — 10s Audio Prompt Roulette</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0d1017; --panel: #151923; --panel-alt: #1d2331;
    --border: #2a3245; --text: #e7ecf6; --muted: #93a1ba;
    --accent: #58a6ff; --green: #2ecc71; --amber: #f5b041;
    --red: #e74c3c; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px 24px 48px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    font-size: 14px; line-height: 1.5; max-width: 1020px; margin-inline: auto;
  }
  header {
    display: flex; justify-content: space-between; align-items: flex-end; gap: 16px;
    border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px;
    flex-wrap: wrap;
  }
  h1 { margin: 0; font-size: 21px; letter-spacing: -0.01em; }
  .subtitle { color: var(--muted); font-size: 12.5px; margin-top: 4px; }
  .summary-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    color: var(--muted); background: var(--panel); border: 1px solid var(--border);
    border-radius: 999px; padding: 5px 12px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 11px; padding: 16px 18px; margin-bottom: 16px;
  }
  .section-title {
    font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin-bottom: 10px; display: flex; justify-content: space-between;
  }
  .filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  label.f { display: flex; flex-direction: column; gap: 4px; font-size: 11.5px; color: var(--muted); }
  select, input[type="text"], input[type="number"] {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 10px; font-size: 13px; outline: none;
  }
  select:focus, input:focus { border-color: var(--accent); }
  .check-wrap {
    display: inline-flex; align-items: center; gap: 6px; padding: 7px 11px;
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 7px;
    cursor: pointer; font-size: 13px; margin-top: 15px; user-select: none;
  }
  .btn-row { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; }
  button {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 14px; cursor: pointer; font-size: 13.5px; font-weight: 500;
    transition: border-color 0.12s, background 0.12s;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #08121f; border-color: var(--accent); font-weight: 700; }
  button.primary:hover { filter: brightness(1.08); }
  button.save-btn { background: rgba(46, 204, 113, 0.16); color: #7ef2ad; border-color: rgba(46, 204, 113, 0.45); font-weight: 600; }
  button.save-btn:hover { background: rgba(46, 204, 113, 0.28); }
  button.a2a-btn { background: rgba(45, 212, 191, 0.20); color: #5eead4; border-color: rgba(45, 212, 191, 0.58); font-weight: 700; }
  button.a2a-btn:hover { background: rgba(45, 212, 191, 0.34); border-color: #2dd4bf; }
  button.a2a-btn:disabled { opacity: 0.55; cursor: wait; }
  .pill-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .bridge-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    border-radius: 999px; padding: 5px 12px; cursor: pointer; border: 1px solid var(--border);
    background: var(--panel); color: var(--muted); user-select: none;
  }
  .bridge-pill.live { border-color: rgba(46, 204, 113, 0.55); color: #7ef2ad; background: rgba(46, 204, 113, 0.10); }
  .bridge-pill.wait { border-color: rgba(245, 176, 65, 0.5); color: #fcd34d; background: rgba(245, 176, 65, 0.08); }
  .inline-check {
    display: inline-flex; align-items: center; gap: 5px; font-size: 12.5px; color: var(--muted);
    cursor: pointer; user-select: none; padding: 0 4px;
  }
  button.danger { color: #ff8e83; border-color: rgba(231, 76, 60, 0.4); }
  button.danger:hover { background: rgba(231, 76, 60, 0.16); }
  button.small { padding: 5px 10px; font-size: 12px; }
  .track-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
  .song-title { font-size: 20px; font-weight: 700; margin: 0; }
  .show-meta { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .badge {
    font-size: 11.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel-alt); color: var(--text);
  }
  .badge.vibe-groove { border-color: rgba(88,166,255,0.5); color: #93c5fd; }
  .badge.vibe-peak { border-color: rgba(231,76,60,0.55); color: #fca5a5; }
  .badge.vibe-build { border-color: rgba(245,176,65,0.55); color: #fcd34d; }
  .badge.vibe-quiet { border-color: rgba(167,139,250,0.55); color: #c4b5fd; }
  .badge.keys { border-color: rgba(46,204,113,0.5); color: #86efac; }
  .badge.accomp { border-color: rgba(46,204,113,0.6); background: rgba(46,204,113,0.12); color: #7ef2ad; }
  .timeline-wrap { margin: 14px 0 12px; }
  .timeline-label { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace; margin-bottom: 5px; }
  .timeline {
    position: relative; height: 24px; background: #0f131c; border: 1px solid var(--border);
    border-radius: 6px; cursor: pointer; overflow: hidden;
  }
  .timeline-win {
    position: absolute; top: 0; bottom: 0; background: rgba(88, 166, 255, 0.35);
    border-left: 2px solid var(--accent); border-right: 2px solid var(--accent);
    pointer-events: none;
  }
  .timeline-dot {
    position: absolute; top: 50%; width: 7px; height: 7px; border-radius: 50%;
    transform: translate(-50%, -50%); opacity: 0.85; cursor: pointer;
  }
  .timeline-dot.groove { background: var(--accent); }
  .timeline-dot.peak { background: var(--red); }
  .timeline-dot.build { background: var(--amber); }
  .timeline-dot.quiet { background: var(--purple); }
  audio { width: 100%; height: 42px; margin: 10px 0 12px; }
  .save-bar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding-top: 10px; border-top: 1px solid var(--border); margin-top: 10px;
  }
  .save-bar input[type="text"] { flex: 1 1 220px; }
  .status-msg { font-size: 12.5px; color: #7ef2ad; min-height: 18px; margin-top: 6px; }
  .status-msg.err { color: #ff8e83; }
  .hint { color: var(--muted); font-size: 12px; display: flex; gap: 14px; flex-wrap: wrap; margin-top: 10px; }
  kbd {
    background: #0d1017; border: 1px solid var(--border); border-radius: 4px;
    padding: 1px 6px; font-family: ui-monospace, monospace; font-size: 11px; color: var(--text);
  }
  .saved-list { display: flex; flex-direction: column; gap: 8px; max-height: 320px; overflow-y: auto; }
  .saved-item {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px;
  }
  .saved-name { font-family: ui-monospace, monospace; font-size: 12.5px; font-weight: 600; word-break: break-all; }
  .saved-sub { font-size: 11.5px; color: var(--muted); }
  .saved-actions { display: flex; gap: 6px; align-items: center; }
</style>
</head>
<body>
<header>
  <div>
    <h1>10-Second Audio Prompt Roulette</h1>
    <div class="subtitle">Roll scored jam pockets, nudge ±5s, and push straight to Hello A2A live in one click (or save 48 kHz stereo WAVs).</div>
  </div>
  <div class="pill-row">
    <div class="bridge-pill" id="a2aPill" title="Click to refresh Hello A2A bridge status (127.0.0.1:62422)">○ Checking A2A…</div>
    <div class="summary-pill" id="indexSummary">Loading index…</div>
  </div>
</header>

<div class="card">
  <div class="section-title"><span>1. Roulette Filters</span><span id="saveDirHint"></span></div>
  <div class="filters">
    <label class="f">Source
      <select id="fSource">
        <option value="all">All Indexed Sources</option>
        <option value="demixed_accomp">Accomp Only (Guitar-Free)</option>
        <option value="raw_flac">Full Mix (Raw Soundboards)</option>
      </select>
    </label>
    <label class="f">Year
      <select id="fYear"><option value="">All Years</option></select>
    </label>
    <label class="f">Vibe
      <select id="fVibe">
        <option value="all">All Vibes</option>
        <option value="groove">Steady Groove</option>
        <option value="build">Driving Build</option>
        <option value="peak">High-Energy Peak</option>
        <option value="quiet">Quiet / Spacey</option>
      </select>
    </label>
    <label class="f">Length (s)
      <select id="fDur">
        <option value="10" selected>10s (Hello A2A)</option>
        <option value="15">15s</option>
      </select>
    </label>
    <label class="f">Keys Boost (Accomp)
      <select id="fKeysDb">
        <option value="0">0 dB</option>
        <option value="1" selected>+1 dB</option>
        <option value="2">+2 dB</option>
        <option value="3">+3 dB</option>
      </select>
    </label>
    <label class="f" style="flex: 1 1 150px;">Song / Venue Filter
      <input id="fQuery" type="text" placeholder="e.g. Tumble, Creatures, Red Rocks…" />
    </label>
    <label class="check-wrap">
      <input id="fKeysOnly" type="checkbox" />
      <span>Keys Active</span>
    </label>
  </div>
</div>

<div class="card">
  <div class="section-title"><span>2. Audition &amp; Nudge</span><span id="timeBadge">—</span></div>
  <div class="track-head">
    <div>
      <h2 class="song-title" id="songTitle">Press Roll (R) to spin a Goose prompt</h2>
      <div class="show-meta" id="showMeta">Click Roll or hit R on your keyboard to start.</div>
    </div>
    <div class="btn-row">
      <button class="primary" id="btnRoll">🎲 Roll (R)</button>
      <button id="btnBack5">&larr; -5s</button>
      <button id="btnFwd5">+5s &rarr;</button>
      <button class="danger" id="btnDismiss" title="Never roll this window again">✕ Dismiss (D)</button>
    </div>
  </div>
  <div class="badges" id="badges"></div>

  <div class="timeline-wrap">
    <div class="timeline-label">
      <span>0:00</span>
      <span id="timelineCenter">Click timeline or dots to jump inside the jam</span>
      <span id="timelineEnd">0:00</span>
    </div>
    <div class="timeline" id="timeline">
      <div class="timeline-win" id="timelineWin" style="left:0%;width:0%;"></div>
    </div>
  </div>

  <audio id="audio" controls preload="auto"></audio>

  <div class="save-bar">
    <input id="customLabel" type="text" placeholder="Optional custom prompt name (e.g. clav_pocket_groove)" />
    <label class="inline-check" title="Preserve active Bass/Drums/Keys toggles in Hello A2A when pushing a prompt">
      <input id="a2aKeepRoles" type="checkbox" checked />
      <span>Keep Roles</span>
    </label>
    <button class="a2a-btn" id="btnSendA2A" title="Encode with MusicCoCa, save to a2a_presets/, and switch Hello A2A live over :62422">⚡ Send to A2A (A)</button>
    <button class="save-btn" id="btnSave">💾 Save 48 kHz WAV (S)</button>
    <a id="btnDownload" style="display:none; text-decoration:none;"><button type="button">⬇ Download WAV</button></a>
  </div>
  <div class="status-msg" id="statusMsg"></div>

  <div class="hint">
    <span><kbd>R</kbd> Roll new 10s prompt</span>
    <span><kbd>Space</kbd> Play / Pause</span>
    <span><kbd>&larr;</kbd>/<kbd>&rarr;</kbd> Nudge ±5s (<kbd>Shift</kbd> ±1s)</span>
    <span><kbd>A</kbd> Send live to Hello A2A</span>
    <span><kbd>S</kbd> Save 48 kHz WAV</span>
    <span><kbd>D</kbd> Dismiss window</span>
  </div>
</div>

<div class="card">
  <div class="section-title">
    <span>3. Saved Hello A2A Prompt Bank (<span id="savedCount">0</span>)</span>
    <button class="small" id="btnRefreshSaved">Refresh</button>
  </div>
  <div class="saved-list" id="savedList">
    <div class="saved-sub">No saved prompts yet — hit <b>S</b> when you find a pocket you love!</div>
  </div>
</div>

<script>
let current = null;
let trackWindows = [];

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function setStatus(msg, isErr = false) {
  const el = document.getElementById("statusMsg");
  el.textContent = msg;
  el.className = isErr ? "status-msg err" : "status-msg";
}

function snippetUrl(trackId, startSec) {
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const kdb = parseFloat(document.getElementById("fKeysDb").value || "0");
  const p = new URLSearchParams({
    track_id: trackId,
    start: startSec.toFixed(3),
    duration: dur.toFixed(2),
    other_gain_db: kdb.toFixed(2),
    _: String(Date.now()),
  });
  return `/api/snippet?${p.toString()}`;
}

function renderCurrent(autoPlay = true) {
  if (!current) return;
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  document.getElementById("songTitle").textContent = current.song;
  document.getElementById("showMeta").textContent = `${current.show_date} — ${current.venue}`;
  document.getElementById("timeBadge").textContent =
    `${fmtTime(current.start_sec)} – ${fmtTime(current.start_sec + dur)} / ${fmtTime(current.duration_total_sec)}`;

  const badges = document.getElementById("badges");
  badges.innerHTML = "";
  const addBadge = (text, cls = "") => {
    const span = document.createElement("span");
    span.className = `badge ${cls}`.trim();
    span.textContent = text;
    badges.appendChild(span);
  };
  addBadge(current.source_mode === "demixed_accomp" ? "Accomp Only (No Guitar)" : "Full Mix (Raw)",
           current.source_mode === "demixed_accomp" ? "accomp" : "");
  addBadge(`vibe: ${current.vibe}`, `vibe-${current.vibe}`);
  addBadge(`quality ${(current.quality_score * 100).toFixed(0)}%`);
  addBadge(`pulse ${(current.pulse_score * 100).toFixed(0)}% · ~${Math.round(current.bpm)} BPM`);
  addBadge(`RMS ${current.rms_dbfs.toFixed(1)} dBFS`);
  addBadge(`bass ${current.bass_pct}% / mid ${current.mid_pct}% / high ${current.high_pct}%`);
  if (current.keys_active) {
    const ktxt = current.keys_rel_db != null ? `Keys Active (${current.keys_rel_db.toFixed(1)} dB)` : "Keys Active";
    addBadge(ktxt, "keys");
  }

  // Render timeline
  const total = Math.max(current.duration_total_sec, dur);
  document.getElementById("timelineEnd").textContent = fmtTime(total);
  const tl = document.getElementById("timeline");
  tl.querySelectorAll(".timeline-dot").forEach((n) => n.remove());
  for (const w of trackWindows) {
    const dot = document.createElement("div");
    dot.className = `timeline-dot ${w.vibe}`;
    dot.style.left = `${Math.min(99, Math.max(1, (w.start_sec / total) * 100))}%`;
    dot.title = `${fmtTime(w.start_sec)} · ${w.vibe} (${Math.round(w.quality_score * 100)}%)`;
    dot.onclick = (ev) => {
      ev.stopPropagation();
      current.start_sec = w.start_sec;
      current.window_id = w.window_id;
      current.vibe = w.vibe;
      current.quality_score = w.quality_score;
      current.pulse_score = w.pulse_score;
      current.bpm = w.bpm;
      current.rms_dbfs = w.rms_dbfs;
      renderCurrent(true);
    };
    tl.appendChild(dot);
  }
  const winEl = document.getElementById("timelineWin");
  winEl.style.left = `${(current.start_sec / total) * 100}%`;
  winEl.style.width = `${Math.min(100, (dur / total) * 100)}%`;

  // Load audio
  const a = document.getElementById("audio");
  a.src = snippetUrl(current.track_id, current.start_sec);
  a.load();
  if (autoPlay) a.play().catch(() => {});
  document.getElementById("btnDownload").style.display = "none";
}

async function loadMeta() {
  const res = await fetch("/api/meta");
  const data = await res.json();
  const s = data.summary;
  document.getElementById("indexSummary").textContent =
    `${s.total_tracks.toLocaleString()} tracks · ${s.unique_songs.toLocaleString()} songs · ${s.active_windows.toLocaleString()} windows`;
  document.getElementById("saveDirHint").textContent = `Save folder: ${data.save_dir}`;

  const ySel = document.getElementById("fYear");
  const prevY = ySel.value;
  ySel.innerHTML = `<option value="">All Years</option>`;
  for (const y of s.years) {
    const opt = document.createElement("option");
    opt.value = String(y);
    opt.textContent = String(y);
    ySel.appendChild(opt);
  }
  ySel.value = prevY;
  renderSaved(data.saved);
}

function renderSaved(items) {
  document.getElementById("savedCount").textContent = String(items.length);
  const box = document.getElementById("savedList");
  if (!items.length) {
    box.innerHTML = `<div class="saved-sub">No saved prompts yet — hit <b>S</b> when you find a pocket you love!</div>`;
    return;
  }
  box.innerHTML = "";
  for (const it of items) {
    const row = document.createElement("div");
    row.className = "saved-item";
    row.innerHTML = `
      <div>
        <div class="saved-name">${it.filename}</div>
        <div class="saved-sub">${it.duration_sec}s · ${it.sample_rate / 1000} kHz ${it.channels}ch · ${it.size_kb} KB</div>
      </div>
      <div class="saved-actions">
        <button class="small a2a-btn" data-send-a2a="${encodeURIComponent(it.filename)}" title="Encode & send straight to live Hello A2A">⚡ A2A</button>
        <button class="small" data-play="${encodeURIComponent(it.filename)}">▶ Play</button>
        <a href="/api/saved/${encodeURIComponent(it.filename)}" download="${it.filename}" style="text-decoration:none;"><button class="small" type="button">⬇</button></a>
        <button class="small" data-copy="${it.path}">Copy Path</button>
        <button class="small danger" data-del="${encodeURIComponent(it.filename)}">✕</button>
      </div>
    `;
    row.querySelector("[data-send-a2a]").onclick = () => sendSavedToA2A(it.filename);
    row.querySelector("[data-play]").onclick = () => {
      const a = document.getElementById("audio");
      a.src = `/api/saved/${encodeURIComponent(it.filename)}?_=${Date.now()}`;
      a.load();
      a.play().catch(() => {});
      setStatus(`Playing saved prompt: ${it.filename}`);
    };
    row.querySelector("[data-copy]").onclick = async () => {
      try { await navigator.clipboard.writeText(it.path); setStatus(`Copied path: ${it.path}`); }
      catch { setStatus(it.path); }
    };
    row.querySelector("[data-del]").onclick = async () => {
      await fetch(`/api/saved/${encodeURIComponent(it.filename)}`, { method: "DELETE" });
      setStatus(`Deleted ${it.filename}`);
      loadMeta();
    };
    box.appendChild(row);
  }
}

async function roll() {
  setStatus("");
  const p = new URLSearchParams({
    source: document.getElementById("fSource").value,
    year: document.getElementById("fYear").value,
    vibe: document.getElementById("fVibe").value,
    keys_only: document.getElementById("fKeysOnly").checked ? "1" : "0",
    q: document.getElementById("fQuery").value.trim(),
  });
  const res = await fetch(`/api/roll?${p.toString()}`);
  const data = await res.json();
  if (!res.ok || !data.window) {
    setStatus(data.error || "No matching windows found — relax a filter and try again.", true);
    return;
  }
  current = data.window;
  trackWindows = data.track_windows || [];
  document.getElementById("customLabel").value = "";
  renderCurrent(true);
}

function nudge(deltaSec) {
  if (!current) return;
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const maxStart = Math.max(0, current.duration_total_sec - dur);
  current.start_sec = Math.min(maxStart, Math.max(0, current.start_sec + deltaSec));
  setStatus(`Nudged to ${fmtTime(current.start_sec)}`);
  renderCurrent(true);
}

async function saveCurrent() {
  if (!current) return;
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const kdb = parseFloat(document.getElementById("fKeysDb").value || "0");
  const label = document.getElementById("customLabel").value.trim();
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      track_id: current.track_id,
      start_sec: current.start_sec,
      duration_sec: dur,
      other_gain_db: kdb,
      vibe: current.vibe,
      custom_label: label,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    setStatus(data.error || "Failed to save WAV.", true);
    return;
  }
  setStatus(`Saved 48 kHz WAV -> ${data.path}`);
  const dl = document.getElementById("btnDownload");
  dl.href = `/api/saved/${encodeURIComponent(data.filename)}`;
  dl.download = data.filename;
  dl.style.display = "inline-block";
  loadMeta();
}

async function dismissCurrent() {
  if (!current || !current.window_id) return;
  await fetch("/api/dismiss", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ window_id: current.window_id }),
  });
  setStatus("Dismissed window — rolling next…");
  await loadMeta();
  await roll();
}

async function refreshA2AStatus() {
  const pill = document.getElementById("a2aPill");
  try {
    const res = await fetch("/api/a2a/status");
    const st = await res.json();
    if (st.reachable && st.connected) {
      pill.className = "bridge-pill live";
      pill.textContent = st.model ? `● A2A Live (${st.model.slice(0, 18)})` : "● A2A Live";
    } else if (st.reachable) {
      pill.className = "bridge-pill wait";
      pill.textContent = "◐ Bridge Ready (Open A2A)";
    } else {
      pill.className = "bridge-pill";
      pill.textContent = "○ A2A Bridge Offline (:62422)";
    }
  } catch {
    pill.className = "bridge-pill";
    pill.textContent = "○ A2A Bridge Offline (:62422)";
  }
}

async function sendCurrentToA2A() {
  if (!current) return;
  const btn = document.getElementById("btnSendA2A");
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const kdb = parseFloat(document.getElementById("fKeysDb").value || "0");
  const label = document.getElementById("customLabel").value.trim();
  const keepRoles = document.getElementById("a2aKeepRoles").checked;
  btn.disabled = true;
  setStatus("Encoding 10s pocket via MusicCoCa & sending to Hello A2A…");
  try {
    const res = await fetch("/api/send_a2a", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_id: current.track_id,
        start_sec: current.start_sec,
        duration_sec: dur,
        other_gain_db: kdb,
        vibe: current.vibe,
        custom_label: label,
        pin_roles: keepRoles,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      setStatus(data.error || "Failed sending to Hello A2A.", true);
    } else {
      setStatus(data.message, !data.sent_live);
    }
    refreshA2AStatus();
  } catch (err) {
    setStatus(`Send to A2A failed: ${err}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function sendSavedToA2A(filename) {
  const keepRoles = document.getElementById("a2aKeepRoles").checked;
  setStatus(`Encoding ${filename} & sending to Hello A2A…`);
  try {
    const res = await fetch("/api/send_a2a", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ saved_filename: filename, pin_roles: keepRoles }),
    });
    const data = await res.json();
    if (!res.ok) {
      setStatus(data.error || "Failed sending saved WAV to Hello A2A.", true);
    } else {
      setStatus(data.message, !data.sent_live);
    }
    refreshA2AStatus();
  } catch (err) {
    setStatus(`Send to A2A failed: ${err}`, true);
  }
}

document.getElementById("btnRoll").onclick = roll;
document.getElementById("btnBack5").onclick = () => nudge(-5);
document.getElementById("btnFwd5").onclick = () => nudge(5);
document.getElementById("btnSendA2A").onclick = sendCurrentToA2A;
document.getElementById("btnSave").onclick = saveCurrent;
document.getElementById("btnDismiss").onclick = dismissCurrent;
document.getElementById("btnRefreshSaved").onclick = loadMeta;
document.getElementById("a2aPill").onclick = refreshA2AStatus;
document.getElementById("fDur").onchange = () => current && renderCurrent(true);
document.getElementById("fKeysDb").onchange = () => current && renderCurrent(true);

document.getElementById("timeline").onclick = (ev) => {
  if (!current) return;
  const rect = ev.currentTarget.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  current.start_sec = Math.min(Math.max(0, current.duration_total_sec - dur), frac * current.duration_total_sec);
  renderCurrent(true);
};

document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (e.code === "KeyR") { e.preventDefault(); roll(); }
  else if (e.code === "Space") {
    e.preventDefault();
    const a = document.getElementById("audio");
    a.paused ? a.play().catch(() => {}) : a.pause();
  }
  else if (e.code === "ArrowLeft") { e.preventDefault(); nudge(e.shiftKey ? -1 : -5); }
  else if (e.code === "ArrowRight") { e.preventDefault(); nudge(e.shiftKey ? 1 : 5); }
  else if (e.code === "KeyA") { e.preventDefault(); sendCurrentToA2A(); }
  else if (e.code === "KeyS") { e.preventDefault(); saveCurrent(); }
  else if (e.code === "KeyD") { e.preventDefault(); dismissCurrent(); }
});

loadMeta().then(() => { refreshA2AStatus(); roll(); });
</script>
</body>
</html>
"""


class PromptRouletteApp:
    """Transport-agnostic API logic for Prompt Roulette (also directly unit-testable)."""

    def __init__(
        self,
        store: PromptIndexStore,
        save_dir: Path,
        subtype: str = "PCM_16",
        *,
        presets_dir: Path = DEFAULT_A2A_PRESETS_DIR,
        bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
        token_encoder: Callable[[np.ndarray], list[int]] | None = None,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
    ) -> None:
        self.store = store
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.subtype = subtype
        self.presets_dir = Path(presets_dir)
        self.bridge_url = bridge_url.rstrip("/")
        self._tokenizer = _LazyMusicCoCaTokenizer()
        self._token_encoder = token_encoder
        self._http_get = http_get or _default_http_get

    def resolve_saved_path(self, raw_name: str) -> Path | None:
        name = Path(unquote(raw_name)).name
        if not name or not name.endswith(".wav") or "/" in name or "\\" in name:
            return None
        candidate = (self.save_dir / name).resolve()
        if candidate.parent != self.save_dir.resolve():
            return None
        return candidate

    def get_meta(self) -> dict[str, Any]:
        resolved = self.save_dir.resolve()
        try:
            display_dir = str(resolved.relative_to(Path.cwd().resolve()))
        except ValueError:
            display_dir = str(resolved)
        return {
            "summary": self.store.get_summary(),
            "save_dir": display_dir,
            "saved": _list_saved_prompts(self.save_dir),
        }

    def roll(
        self,
        *,
        source: str = "all",
        year: int | None = None,
        vibe: str = "all",
        keys_only: bool = False,
        query: str = "",
    ) -> dict[str, Any] | None:
        win = self.store.sample_window(
            source_mode=source,
            year=year,
            vibe=vibe,
            keys_only=keys_only,
            query=query,
        )
        if win is None:
            return None
        track_wins = self.store.get_track_windows(win.track_id)
        return {"window": win.to_dict(), "track_windows": track_wins}

    def render_wav_bytes(
        self,
        *,
        track_id: str,
        start_sec: float,
        duration_sec: float = DEFAULT_WINDOW_SEC,
        other_gain_db: float = 0.0,
    ) -> bytes:
        track = self.store.get_track(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        dur = min(30.0, max(2.0, float(duration_sec)))
        kdb = min(12.0, max(-12.0, float(other_gain_db)))
        audio = render_snippet_48k(
            Path(track.source_path),
            source_mode=track.source_mode,
            start_sec=float(start_sec),
            duration_sec=dur,
            other_gain_db=kdb,
        )
        return _encode_wav_bytes_48k(audio, subtype=self.subtype)

    def save_snippet(
        self,
        *,
        track_id: str,
        start_sec: float,
        duration_sec: float = DEFAULT_WINDOW_SEC,
        other_gain_db: float = 0.0,
        vibe: str = "groove",
        custom_label: str = "",
    ) -> dict[str, Any]:
        track = self.store.get_track(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        dur = min(30.0, max(2.0, float(duration_sec)))
        kdb = min(12.0, max(-12.0, float(other_gain_db)))
        audio = render_snippet_48k(
            Path(track.source_path),
            source_mode=track.source_mode,
            start_sec=float(start_sec),
            duration_sec=dur,
            other_gain_db=kdb,
        )
        filename = _build_safe_save_filename(
            show_date=track.show_date,
            song=track.song,
            vibe=vibe,
            start_sec=float(start_sec),
            source_mode=track.source_mode,
            custom_label=custom_label,
        )
        out_path = self.save_dir / filename
        if out_path.exists() and not custom_label.strip():
            stem = out_path.stem
            i = 2
            while (self.save_dir / f"{stem}_{i}.wav").exists():
                i += 1
            filename = f"{stem}_{i}.wav"
            out_path = self.save_dir / filename

        write_pcm_48k(out_path, audio, sample_rate=TARGET_SAMPLE_RATE, subtype=self.subtype)
        return {
            "ok": True,
            "filename": filename,
            "path": str(out_path.resolve()),
            "sample_rate": TARGET_SAMPLE_RATE,
            "duration_sec": round(audio.shape[0] / float(TARGET_SAMPLE_RATE), 3),
        }

    def bridge_status(self) -> dict[str, Any]:
        """Probe the local Hello A2A bridge (`127.0.0.1:62422/api/status`)."""
        try:
            code, body = self._http_get(f"{self.bridge_url}/api/status", 0.8)
            data = json.loads(body) if body else {}
            state = data.get("state") or {}
            return {
                "reachable": 200 <= code < 500,
                "connected": bool(data.get("connected", False)),
                "model": str(state.get("model", "")),
                "roles": [r for r in (state.get("roles") or []) if r in _VALID_ROLES],
                "prompt": str(state.get("prompt", "")),
            }
        except Exception:
            return {
                "reachable": False,
                "connected": False,
                "model": "",
                "roles": [],
                "prompt": "",
            }

    def send_to_a2a(
        self,
        *,
        track_id: str = "",
        start_sec: float = 0.0,
        duration_sec: float = DEFAULT_WINDOW_SEC,
        other_gain_db: float = 0.0,
        vibe: str = "groove",
        custom_label: str = "",
        saved_filename: str = "",
        pin_roles: bool = True,
    ) -> dict[str, Any]:
        """Encode snippet to 12 MusicCoCa tokens, write `a2a_presets/<id>.json`, and push live."""
        if saved_filename.strip():
            wav_path = self.resolve_saved_path(saved_filename)
            if wav_path is None or not wav_path.is_file():
                raise KeyError(f"Saved WAV not found: {saved_filename}")
            audio, sr = read_audio_stereo_48k(wav_path)
            assert sr == TARGET_SAMPLE_RATE, f"Expected {TARGET_SAMPLE_RATE} Hz, got {sr}"
            stem = wav_path.stem
            preset_id = _build_safe_preset_id(
                show_date="", song=stem, vibe="", start_sec=0.0, custom_label=stem
            )
            title = f"Roulette: {stem}"
        else:
            track = self.store.get_track(track_id)
            if track is None:
                raise KeyError(f"Unknown track_id: {track_id}")
            dur = min(30.0, max(2.0, float(duration_sec)))
            kdb = min(12.0, max(-12.0, float(other_gain_db)))
            audio = render_snippet_48k(
                Path(track.source_path),
                source_mode=track.source_mode,
                start_sec=float(start_sec),
                duration_sec=dur,
                other_gain_db=kdb,
            )
            preset_id = _build_safe_preset_id(
                show_date=track.show_date,
                song=track.song,
                vibe=vibe,
                start_sec=float(start_sec),
                custom_label=custom_label,
            )
            title = (
                custom_label.strip()
                if custom_label.strip()
                else f"Roulette: {track.song} ({vibe} @ {_format_mmss(start_sec)})"
            )

        encoder = self._token_encoder or self._tokenizer.encode_tokens
        tokens = _validate_musiccoca_tokens(encoder(audio))

        self.presets_dir.mkdir(parents=True, exist_ok=True)
        preset_path = self.presets_dir / f"{preset_id}.json"
        payload = {
            "title": title,
            "tokens": tokens,
            "roles": list(_VALID_ROLES),
            "created": round(time.time(), 3),
        }
        tmp_path = preset_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(preset_path)

        # Probe bridge and push live via atomic /api/preset?id=...&roles=...
        status = self.bridge_status()
        sent_live = False
        bridge_error = ""
        if status["reachable"] and status["connected"]:
            params: dict[str, str] = {"id": preset_id}
            if pin_roles:
                active_roles = status["roles"]
                params["roles"] = ",".join(active_roles) if active_roles else "auto"
            url = f"{self.bridge_url}/api/preset?{urlencode(params)}"
            try:
                code, body = self._http_get(url, 4.0)
                reply = json.loads(body) if body else {}
                sent_live = (code == 200) and bool(reply.get("ok", False))
                if not sent_live:
                    bridge_error = str(reply.get("error") or f"HTTP {code}")
            except Exception as exc:
                bridge_error = str(exc)

        if sent_live:
            msg = f"⚡ Live in Hello A2A! ({title})"
        elif status["reachable"]:
            detail = f" ({bridge_error})" if bridge_error else " — open Hello A2A to connect"
            msg = f"Saved preset {preset_id}.json{detail}"
        else:
            msg = (
                f"Saved preset {preset_id}.json to a2a_presets/ "
                "(start ./clients/java/run-console.sh before Hello A2A for 1-click live switching)"
            )

        return {
            "ok": True,
            "preset_id": preset_id,
            "title": title,
            "preset_path": str(preset_path.resolve()),
            "tokens": tokens,
            "sent_live": sent_live,
            "bridge_connected": bool(status["connected"]),
            "message": msg,
        }

    def dismiss(self, window_id: int) -> dict[str, Any]:
        ok = self.store.dismiss_window(int(window_id))
        return {"ok": ok, "window_id": int(window_id)}

    def delete_saved(self, raw_name: str) -> str | None:
        target = self.resolve_saved_path(raw_name)
        if target is None or not target.is_file():
            return None
        target.unlink()
        return target.name


class PromptRouletteServer(ThreadingHTTPServer):
    """Threading HTTP server holding store and save-dir state cleanly."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: PromptIndexStore,
        save_dir: Path,
        subtype: str = "PCM_16",
        *,
        presets_dir: Path = DEFAULT_A2A_PRESETS_DIR,
        bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
    ) -> None:
        self.app = PromptRouletteApp(
            store=store,
            save_dir=save_dir,
            subtype=subtype,
            presets_dir=presets_dir,
            bridge_url=bridge_url,
        )
        self.store = store
        self.save_dir = self.app.save_dir
        self.subtype = subtype
        super().__init__(server_address, _PromptRouletteHandler)


class _PromptRouletteHandler(BaseHTTPRequestHandler):
    server: PromptRouletteServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - " + format, self.address_string(), *args)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        raw: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_bytes(_INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/meta":
            self._send_json(self.server.app.get_meta())
            return

        if path == "/api/a2a/status":
            self._send_json(self.server.app.bridge_status())
            return

        if path == "/api/roll":
            source = qs.get("source", ["all"])[0]
            year_raw = qs.get("year", [""])[0].strip()
            year = int(year_raw) if year_raw.isdigit() else None
            vibe = qs.get("vibe", ["all"])[0]
            keys_only = qs.get("keys_only", ["0"])[0] in ("1", "true", "yes")
            q = qs.get("q", [""])[0]

            rolled = self.server.app.roll(
                source=source, year=year, vibe=vibe, keys_only=keys_only, query=q
            )
            if rolled is None:
                self._send_json(
                    {"error": "No matching windows found for active filters.", "window": None},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json(rolled)
            return

        if path == "/api/snippet":
            track_id = qs.get("track_id", [""])[0]
            start_sec = float(qs.get("start", ["0.0"])[0])
            duration_sec = float(qs.get("duration", [str(DEFAULT_WINDOW_SEC)])[0])
            other_gain_db = float(qs.get("other_gain_db", ["0.0"])[0])
            try:
                wav_bytes = self.server.app.render_wav_bytes(
                    track_id=track_id,
                    start_sec=start_sec,
                    duration_sec=duration_sec,
                    other_gain_db=other_gain_db,
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except Exception as exc:
                logger.exception("Failed rendering snippet for %s", track_id)
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_bytes(wav_bytes, "audio/wav")
            return

        if path.startswith("/api/saved/"):
            fname = path[len("/api/saved/") :]
            target = self.server.app.resolve_saved_path(fname)
            if target is None or not target.is_file():
                self._send_json({"error": "Saved WAV not found."}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(
                target.read_bytes(),
                "audio/wav",
                extra_headers={"Content-Disposition": f'inline; filename="{target.name}"'},
            )
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/save":
            body = self._read_json_body()
            try:
                res = self.server.app.save_snippet(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    duration_sec=float(body.get("duration_sec", DEFAULT_WINDOW_SEC)),
                    other_gain_db=float(body.get("other_gain_db", 0.0)),
                    vibe=str(body.get("vibe", "groove")),
                    custom_label=str(body.get("custom_label", "")),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except Exception as exc:
                logger.exception("Failed saving prompt WAV")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/send_a2a":
            body = self._read_json_body()
            try:
                res = self.server.app.send_to_a2a(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    duration_sec=float(body.get("duration_sec", DEFAULT_WINDOW_SEC)),
                    other_gain_db=float(body.get("other_gain_db", 0.0)),
                    vibe=str(body.get("vibe", "groove")),
                    custom_label=str(body.get("custom_label", "")),
                    saved_filename=str(body.get("saved_filename", "")),
                    pin_roles=bool(body.get("pin_roles", True)),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except Exception as exc:
                logger.exception("Failed sending prompt to Hello A2A")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/dismiss":
            body = self._read_json_body()
            self._send_json(self.server.app.dismiss(int(body.get("window_id", 0))))
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/saved/"):
            fname = path[len("/api/saved/") :]
            deleted = self.server.app.delete_saved(fname)
            if deleted is None:
                self._send_json({"error": "Saved WAV not found."}, HTTPStatus.NOT_FOUND)
                return
            self._send_json({"ok": True, "deleted": deleted})
            return
        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)


def create_server(
    store: PromptIndexStore,
    save_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    subtype: str = "PCM_16",
    presets_dir: Path = DEFAULT_A2A_PRESETS_DIR,
    bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
) -> PromptRouletteServer:
    """Create a configured PromptRouletteServer bound to host:port."""
    return PromptRouletteServer(
        (host, port),
        store=store,
        save_dir=save_dir,
        subtype=subtype,
        presets_dir=presets_dir,
        bridge_url=bridge_url,
    )
