"""Local HTTP server & dark-mode single-page UI for Goose 10-Second Audio Prompt Roulette."""

from __future__ import annotations

import io
import json
import logging
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, slugify_name, write_pcm_48k
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.window_scorer import (
    DEFAULT_WINDOW_SEC,
    SOURCE_DEMIXED_ACCOMP,
    render_snippet_48k,
)

logger = logging.getLogger(__name__)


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


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>mrt3-goose — 10s Audio Prompt Roulette</title>
<style>
  :root {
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
    <h1>mrt3-goose — 10-Second Audio Prompt Roulette</h1>
    <div class="subtitle">Roll statistically scored Goose jam pockets, nudge ±5s, and save clean 48 kHz stereo WAV prompts for Hello A2A.</div>
  </div>
  <div class="summary-pill" id="indexSummary">Loading index…</div>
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
    <input id="customLabel" type="text" placeholder="Optional custom prompt name (e.g. goose_22_clav_pocket)" />
    <button class="save-btn" id="btnSave">💾 Save 48 kHz WAV (S)</button>
    <a id="btnDownload" style="display:none; text-decoration:none;"><button type="button">⬇ Download WAV</button></a>
  </div>
  <div class="status-msg" id="statusMsg"></div>

  <div class="hint">
    <span><kbd>R</kbd> Roll new 10s prompt</span>
    <span><kbd>Space</kbd> Play / Pause</span>
    <span><kbd>&larr;</kbd>/<kbd>&rarr;</kbd> Nudge ±5s (<kbd>Shift</kbd> ±1s)</span>
    <span><kbd>S</kbd> Save to Hello A2A bank</span>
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
        <button class="small" data-play="${encodeURIComponent(it.filename)}">▶ Play</button>
        <a href="/api/saved/${encodeURIComponent(it.filename)}" download="${it.filename}" style="text-decoration:none;"><button class="small" type="button">⬇</button></a>
        <button class="small" data-copy="${it.path}">Copy Path</button>
        <button class="small danger" data-del="${encodeURIComponent(it.filename)}">✕</button>
      </div>
    `;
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

document.getElementById("btnRoll").onclick = roll;
document.getElementById("btnBack5").onclick = () => nudge(-5);
document.getElementById("btnFwd5").onclick = () => nudge(5);
document.getElementById("btnSave").onclick = saveCurrent;
document.getElementById("btnDismiss").onclick = dismissCurrent;
document.getElementById("btnRefreshSaved").onclick = loadMeta;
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
  else if (e.code === "KeyS") { e.preventDefault(); saveCurrent(); }
  else if (e.code === "KeyD") { e.preventDefault(); dismissCurrent(); }
});

loadMeta().then(() => roll());
</script>
</body>
</html>
"""


class PromptRouletteApp:
    """Transport-agnostic API logic for Prompt Roulette (also directly unit-testable)."""

    def __init__(self, store: PromptIndexStore, save_dir: Path, subtype: str = "PCM_16") -> None:
        self.store = store
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.subtype = subtype

    def resolve_saved_path(self, raw_name: str) -> Path | None:
        name = Path(unquote(raw_name)).name
        if not name or not name.endswith(".wav") or "/" in name or "\\" in name:
            return None
        candidate = (self.save_dir / name).resolve()
        if candidate.parent != self.save_dir.resolve():
            return None
        return candidate

    def get_meta(self) -> dict[str, Any]:
        return {
            "summary": self.store.get_summary(),
            "save_dir": str(self.save_dir.resolve()),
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
    ) -> None:
        self.app = PromptRouletteApp(store=store, save_dir=save_dir, subtype=subtype)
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
) -> PromptRouletteServer:
    """Create a configured PromptRouletteServer bound to host:port."""
    return PromptRouletteServer((host, port), store=store, save_dir=save_dir, subtype=subtype)
