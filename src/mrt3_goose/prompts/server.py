"""Local HTTP server & dark-mode single-page UI for Goose 10-Second Audio Prompt Roulette."""

from __future__ import annotations

import hashlib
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
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k, slugify_name, write_pcm_48k
from mrt3_goose.export.a2a_presets import (
    DEFAULT_PRESETS_DIR as DEFAULT_A2A_PRESETS_DIR,
)
from mrt3_goose.export.a2a_presets import (
    MUSICCOCA_CLIP_SEC,
    VALID_ROLES,
    LiveMusicCoCaEncoder,
    StyleEncoder,
    atomic_write_json,
    build_preset_payload,
    export_gain_ladder_from_slice,
    l2_normalize,
    prepare_musiccoca_10s_mono_16k,
    slerp_unit,
    validate_preset_id,
    validate_tokens,
)
from mrt3_goose.prompts.codebook import (
    decode_tokens_to_embedding,
    load_codebook,
)
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.window_scorer import (
    DEFAULT_WINDOW_SEC,
    SOURCE_DEMIXED_ACCOMP,
    render_snippet_48k,
    render_snippet_raw_48k,
)

logger = logging.getLogger(__name__)

DEFAULT_A2A_BRIDGE_URL = "http://127.0.0.1:62422"
LIVE_AUDITION_PRESET_ID = "roulette_live"
MORPH_SLOT_A_ID = "glide_roulette_morph_a"
MORPH_SLOT_B_ID = "glide_roulette_morph_b"
DEFAULT_MORPH_SEC = 6.0
DEFAULT_MORPH_STEPS = 6
PUSH_TIMEOUT_SEC = 6.5
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def _encode_wav_bytes_48k(audio_48k_stereo: Any, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio_48k_stereo, TARGET_SAMPLE_RATE, format="WAV", subtype=subtype)
    return buf.getvalue()


def _format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}m{s % 60:02d}s"


def _is_loopback_host(host_header: str) -> bool:
    h = host_header.strip().lower()
    if not h:
        return True
    if h.startswith("["):
        end = h.find("]")
        hostname = h[: end + 1] if end != -1 else h
    else:
        hostname = h.split(":", 1)[0]
    return hostname in _LOOPBACK_HOSTS


def _is_allowed_origin(origin_header: str) -> bool:
    if not origin_header or not origin_header.strip():
        return True
    parsed = urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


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
    unique_key: str = "",
) -> str:
    if custom_label.strip():
        base = slugify_name(custom_label.strip())
        preset_id = re.sub(r"[^a-zA-Z0-9_-]", "_", f"roulette_{base}")[:64].rstrip("_-")
        return validate_preset_id(preset_id)

    date_part = re.sub(r"[^0-9]", "", show_date)[-6:] or "jam"
    song_part = slugify_name(song)[:20]
    vibe_part = slugify_name(vibe)[:8]
    short_hash = hashlib.sha1(
        (unique_key or f"{show_date}|{song}|{vibe}|{start_sec:.3f}").encode("utf-8")
    ).hexdigest()[:6]
    base = f"{date_part}_{song_part}_{vibe_part}_{_format_mmss(start_sec)}"
    # Keep prefix <= 47 chars so `roulette_<prefix>_<hash6>` fits strictly within 64 chars (B11)
    prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", base)[:47].rstrip("_-")
    preset_id = f"roulette_{prefix}_{short_hash}"
    return validate_preset_id(preset_id)


def prune_roulette_presets(presets_dir: Path, *, keep_newest: int) -> list[str]:
    """Delete oldest `roulette_*.json` presets beyond `keep_newest` (keeps `roulette_live.json`)."""
    pdir = Path(presets_dir)
    if not pdir.is_dir() or keep_newest < 0:
        return []
    entries: list[tuple[float, Path]] = []
    for p in pdir.glob("roulette_*.json"):
        if p.stem == LIVE_AUDITION_PRESET_ID:
            continue
        created = p.stat().st_mtime
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("created") is not None:
                created = float(data["created"])
        except Exception:
            pass
        entries.append((created, p))
    entries.sort(key=lambda pair: pair[0], reverse=True)
    removed: list[str] = []
    for _, p in entries[keep_newest:]:
        p.unlink(missing_ok=True)
        removed.append(p.name)
    return removed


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
    --red: #e74c3c; --purple: #a78bfa; --teal: #2dd4bf;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px 24px 48px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    font-size: 14px; line-height: 1.5; max-width: 1040px; margin-inline: auto;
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
    align-items: center; gap: 10px;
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
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 13px; cursor: pointer; font-size: 13px; font-weight: 500;
    transition: border-color 0.12s, background 0.12s;
  }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--accent); color: #08121f; border-color: var(--accent); font-weight: 700; }
  button.primary:hover:not(:disabled) { filter: brightness(1.08); }
  button.save-btn { background: rgba(46, 204, 113, 0.16); color: #7ef2ad; border-color: rgba(46, 204, 113, 0.45); font-weight: 600; }
  button.save-btn:hover:not(:disabled) { background: rgba(46, 204, 113, 0.28); }
  button.a2a-btn { background: rgba(45, 212, 191, 0.20); color: #5eead4; border-color: rgba(45, 212, 191, 0.58); font-weight: 700; }
  button.a2a-btn:hover:not(:disabled) { background: rgba(45, 212, 191, 0.34); border-color: #2dd4bf; }
  button.keep-btn { background: rgba(167, 139, 250, 0.16); color: #c4b5fd; border-color: rgba(167, 139, 250, 0.48); font-weight: 600; }
  button.keep-btn:hover:not(:disabled) { background: rgba(167, 139, 250, 0.28); }
  button.ladder-btn { background: rgba(245, 176, 65, 0.16); color: #fcd34d; border-color: rgba(245, 176, 65, 0.48); font-weight: 600; }
  button.ladder-btn:hover:not(:disabled) { background: rgba(245, 176, 65, 0.28); }
  button.danger { color: #ff8e83; border-color: rgba(231, 76, 60, 0.4); }
  button.danger:hover:not(:disabled) { background: rgba(231, 76, 60, 0.16); }
  button.small { padding: 5px 10px; font-size: 12px; }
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
  .badge.warn { border-color: rgba(245,176,65,0.6); background: rgba(245,176,65,0.12); color: #fcd34d; }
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
  .save-bar input[type="text"] { flex: 1 1 200px; }
  .status-msg { font-size: 12.5px; color: #7ef2ad; min-height: 18px; margin-top: 6px; }
  .status-msg.err { color: #ff8e83; }
  .status-msg.warn { color: #fcd34d; }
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
    <div class="subtitle">Roll on-distribution guitar-free pockets, audition live in Hello A2A (reusable slot), keep favorites, or build 3-rung gain ladders in one click.</div>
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
        <option value="demixed_accomp" selected>Accomp Only (Guitar-Free — Recommended)</option>
        <option value="all">All Indexed Sources</option>
        <option value="raw_flac">Full Mix (Raw — includes guitar &amp; vocals)</option>
      </select>
    </label>
    <label class="f">Year
      <select id="fYear"><option value="">All Years</option></select>
    </label>
    <label class="f">Vibe
      <select id="fVibe">
        <option value="all">All Vibes (40/30/15/15 mix)</option>
        <option value="groove">Steady Groove</option>
        <option value="build">Driving Build</option>
        <option value="peak">High-Energy Peak</option>
        <option value="quiet">Quiet / Spacey</option>
      </select>
    </label>
    <label class="f">Audition Length
      <select id="fDur">
        <option value="10" selected>10s (Exact Hello A2A)</option>
        <option value="15">15s (audition — A2A uses first 10s)</option>
      </select>
    </label>
    <label class="f">Keys Boost (Accomp)
      <select id="fKeysDb">
        <option value="0" selected>0 dB (Training Match)</option>
        <option value="1">+1 dB</option>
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
      <h2 class="song-title" id="songTitle">Press Roll (R) to spin a guitar-free Goose pocket</h2>
      <div class="show-meta" id="showMeta">Click Roll or hit R on your keyboard to start.</div>
    </div>
    <div class="btn-row">
      <button class="primary" id="btnRoll">🎲 Roll (R)</button>
      <button id="btnBack5" disabled>&larr; -5s</button>
      <button id="btnFwd5" disabled>+5s &rarr;</button>
      <button class="danger" id="btnDismiss" disabled title="Never roll this window again">✕ Dismiss (D)</button>
      <button id="btnUndoDismiss" style="display:none;" title="Restore last dismissed window">↩ Undo</button>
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
    <input id="customLabel" type="text" placeholder="Optional custom name (for Keep Preset / Save WAV / Ladder)" />
    <label class="inline-check" title="Preserve active Bass/Drums/Keys toggles in Hello A2A when pushing a prompt">
      <input id="a2aKeepRoles" type="checkbox" checked />
      <span>Keep Roles</span>
    </label>
    <button class="a2a-btn" id="btnSendA2A" disabled title="Encode first 10s via soxr VHQ MusicCoCa -> roulette_live.json &amp; verify live switch">⚡ Audition in A2A (A)</button>
    <button class="keep-btn" id="btnKeepPreset" disabled title="Save as a named permanent preset in a2a_presets/ and push live">★ Keep Preset</button>
    <button class="ladder-btn" id="btnBuildLadder" disabled title="Export a calibrated -12 / -6 / 0 dB gain ladder + 15 glide stones into a2a_presets/ladders/">🪜 Build Gain Ladder</button>
    <button class="save-btn" id="btnSave" disabled>💾 Save WAV (S)</button>
    <a id="btnDownload" style="display:none; text-decoration:none;"><button type="button">⬇ Download</button></a>
  </div>
  <div class="status-msg" id="statusMsg"></div>

  <div class="hint">
    <span><kbd>R</kbd> Roll pocket</span>
    <span><kbd>Space</kbd> Play / Pause</span>
    <span><kbd>&larr;</kbd>/<kbd>&rarr;</kbd> Nudge ±5s (<kbd>Shift</kbd> ±1s)</span>
    <span><kbd>A</kbd> Audition live in A2A</span>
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
let lastDismissedId = null;
let sendInFlight = false;
let currentBlobUrl = null;
let loadSeq = 0;

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function setStatus(msg, level = "ok") {
  const el = document.getElementById("statusMsg");
  el.textContent = msg;
  el.className = level === "err" ? "status-msg err" : level === "warn" ? "status-msg warn" : "status-msg";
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

function updateActionButtons() {
  const hasCur = Boolean(current);
  const isAccomp = hasCur && current.source_mode === "demixed_accomp";
  document.getElementById("btnBack5").disabled = !hasCur;
  document.getElementById("btnFwd5").disabled = !hasCur;
  document.getElementById("btnDismiss").disabled = !(hasCur && current.window_id !== null);
  document.getElementById("btnSendA2A").disabled = !hasCur || sendInFlight;
  document.getElementById("btnKeepPreset").disabled = !hasCur || sendInFlight;
  document.getElementById("btnBuildLadder").disabled = !isAccomp || sendInFlight;
  document.getElementById("btnSave").disabled = !hasCur;
  document.getElementById("btnUndoDismiss").style.display = lastDismissedId !== null ? "" : "none";
}

async function loadMeta() {
  try {
    const resp = await fetch("/api/meta");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    const s = data.summary || {};
    const modes = s.source_modes || {};
    const accompN = modes.demixed_accomp || 0;
    const rawN = modes.raw_flac || 0;
    document.getElementById("indexSummary").textContent =
      `${s.total_tracks || 0} tracks · ${s.unique_songs || 0} songs · ${accompN} accomp / ${rawN} raw`;
    document.getElementById("saveDirHint").textContent = `Save dir: ${data.save_dir || ""}`;

    const ySel = document.getElementById("fYear");
    const prev = ySel.value;
    ySel.innerHTML = '<option value="">All Years</option>';
    for (const y of (s.years || [])) {
      const opt = document.createElement("option");
      opt.value = String(y);
      opt.textContent = String(y);
      ySel.appendChild(opt);
    }
    if (prev) ySel.value = prev;

    // If index has 0 demixed windows but has raw windows, switch source dropdown automatically
    const fSource = document.getElementById("fSource");
    if (fSource.value === "demixed_accomp" && accompN === 0 && rawN > 0) {
      fSource.value = "all";
    }

    renderSavedList(data.saved || []);
  } catch (err) {
    setStatus(`Failed loading index metadata: ${err}`, "err");
  }
}

async function refreshA2AStatus() {
  const pill = document.getElementById("a2aPill");
  try {
    const resp = await fetch("/api/a2a/status");
    const st = await resp.json();
    if (st.reachable && st.connected) {
      pill.className = "bridge-pill live";
      const model = st.model ? ` · ${st.model}` : "";
      pill.textContent = `● A2A Live${model}`;
    } else if (st.reachable) {
      pill.className = "bridge-pill wait";
      pill.textContent = "◐ Bridge Ready (open Hello A2A)";
    } else {
      pill.className = "bridge-pill";
      pill.textContent = "○ A2A Bridge Offline";
    }
  } catch (_e) {
    pill.className = "bridge-pill";
    pill.textContent = "○ A2A Bridge Offline";
  }
}

function renderBadges() {
  const wrap = document.getElementById("badges");
  wrap.innerHTML = "";
  if (!current) return;
  const add = (text, cls = "") => {
    const sp = document.createElement("span");
    sp.className = cls ? `badge ${cls}` : "badge";
    sp.textContent = text;
    wrap.appendChild(sp);
  };
  if (current.source_mode === "demixed_accomp") {
    add("Accomp Only (Guitar-Free)", "accomp");
  } else {
    add("Full Mix (Raw — Guitar+Vocals)", "warn");
  }
  if (current.nudged) {
    add("Nudged (score/vibe from original roll)", "warn");
  }
  add(`vibe: ${current.vibe}`, `vibe-${current.vibe}`);
  add(`~${Math.round(current.bpm)} BPM`);
  add(`pulse ${Number(current.pulse_score || 0).toFixed(2)}`);
  add(`RMS ${Number(current.rms_dbfs || 0).toFixed(1)} dBFS`);
  if (current.keys_active) {
    const ktxt = current.keys_rel_db != null ? `Keys Active (${current.keys_rel_db.toFixed(1)} dB)` : "Keys Active";
    add(ktxt, "keys");
  }
  add(`B:${Math.round(current.bass_pct || 0)}% M:${Math.round(current.mid_pct || 0)}% H:${Math.round(current.high_pct || 0)}%`);
}

function renderTimeline() {
  const tl = document.getElementById("timeline");
  const winBox = document.getElementById("timelineWin");
  tl.querySelectorAll(".timeline-dot").forEach((n) => n.remove());
  if (!current) return;
  const total = Math.max(current.duration_total_sec || 10, 1);
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const leftPct = Math.max(0, Math.min(100, (current.start_sec / total) * 100));
  const widthPct = Math.max(1.5, Math.min(100 - leftPct, (dur / total) * 100));
  winBox.style.left = `${leftPct}%`;
  winBox.style.width = `${widthPct}%`;
  document.getElementById("timelineEnd").textContent = fmtTime(total);
  document.getElementById("timeBadge").textContent =
    `${fmtTime(current.start_sec)} – ${fmtTime(Math.min(total, current.start_sec + dur))} / ${fmtTime(total)}`;

  for (const w of trackWindows) {
    const dot = document.createElement("div");
    dot.className = `timeline-dot ${w.vibe}`;
    dot.style.left = `${Math.max(0.5, Math.min(99.5, (w.start_sec / total) * 100))}%`;
    dot.title = `${fmtTime(w.start_sec)} · ${w.vibe} · ~${Math.round(w.bpm)} BPM · q=${Number(w.quality_score).toFixed(2)}`;
    dot.addEventListener("click", (ev) => {
      ev.stopPropagation();
      current.window_id = w.window_id;
      current.start_sec = w.start_sec;
      current.indexedStartSec = w.start_sec;
      current.nudged = false;
      current.vibe = w.vibe;
      current.bpm = w.bpm;
      current.pulse_score = w.pulse_score;
      current.rms_dbfs = w.rms_dbfs;
      current.bass_pct = w.bass_pct;
      current.mid_pct = w.mid_pct;
      current.high_pct = w.high_pct;
      current.keys_active = w.keys_active;
      current.keys_rel_db = w.keys_rel_db;
      renderBadges();
      renderTimeline();
      updateActionButtons();
      loadCurrentAudio(true);
    });
    tl.appendChild(dot);
  }
}

async function loadCurrentAudio(autoplay = true) {
  if (!current) return;
  const seq = ++loadSeq;
  const url = snippetUrl(current.track_id, current.start_sec);
  const audio = document.getElementById("audio");
  const dl = document.getElementById("btnDownload");
  dl.href = url;
  dl.download = `${current.song.replace(/[^a-z0-9]+/gi, "_")}_${fmtTime(current.start_sec)}.wav`;
  dl.style.display = "";

  try {
    const resp = await fetch(url);
    if (seq !== loadSeq) return;
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j && j.error) detail = j.error;
      } catch (_e) {}
      setStatus(`Audio render error: ${detail}`, "err");
      return;
    }
    const blob = await resp.blob();
    if (seq !== loadSeq) return;
    if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
    currentBlobUrl = URL.createObjectURL(blob);
    audio.src = currentBlobUrl;
    if (autoplay) {
      audio.play().catch(() => {});
    }
  } catch (err) {
    if (seq === loadSeq) {
      setStatus(`Audio load error: ${err}`, "err");
    }
  }
}

async function roll() {
  const params = new URLSearchParams({
    source: document.getElementById("fSource").value,
    year: document.getElementById("fYear").value,
    vibe: document.getElementById("fVibe").value,
    keys_only: document.getElementById("fKeysOnly").checked ? "1" : "0",
    q: document.getElementById("fQuery").value.trim(),
  });
  try {
    const resp = await fetch(`/api/roll?${params.toString()}`);
    const data = await resp.json();
    if (!resp.ok || !data.window) {
      setStatus(data.error || "No matching windows found for active filters.", "err");
      return;
    }
    current = { ...data.window, indexedStartSec: data.window.start_sec, nudged: false };
    trackWindows = data.track_windows || [];
    document.getElementById("songTitle").textContent = current.song;
    document.getElementById("showMeta").textContent = `${current.show_date} — ${current.venue}`;
    document.getElementById("customLabel").value = "";
    setStatus("");
    renderBadges();
    renderTimeline();
    updateActionButtons();
    await loadCurrentAudio(true);
  } catch (err) {
    setStatus(`Roll failed: ${err}`, "err");
  }
}

function setStartSec(nextSec) {
  if (!current) return;
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const maxStart = Math.max(0, (current.duration_total_sec || dur) - dur);
  current.start_sec = Math.max(0, Math.min(maxStart, nextSec));
  const drifted = Math.abs(current.start_sec - (current.indexedStartSec ?? current.start_sec)) > 5.0;
  current.nudged = drifted;
  if (drifted) {
    current.window_id = null;
  }
  renderBadges();
  renderTimeline();
  updateActionButtons();
  loadCurrentAudio(true);
}

function nudge(deltaSec) {
  if (!current) return;
  setStartSec(current.start_sec + deltaSec);
}

async function saveCurrent() {
  if (!current) return;
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const kdb = parseFloat(document.getElementById("fKeysDb").value || "0");
  const label = document.getElementById("customLabel").value.trim();
  try {
    const resp = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_id: current.track_id,
        start_sec: current.start_sec,
        duration_sec: dur,
        other_gain_db: kdb,
        vibe: current.nudged ? "custom" : current.vibe,
        custom_label: label,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setStatus(data.error || "Save failed.", "err");
      return;
    }
    setStatus(`Saved 48 kHz stereo WAV -> ${data.filename}`);
    await loadMeta();
  } catch (err) {
    setStatus(`Save failed: ${err}`, "err");
  }
}

async function dismissCurrent() {
  if (!current || current.window_id === null) return;
  const dismissedId = current.window_id;
  try {
    const resp = await fetch("/api/dismiss", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ window_id: dismissedId }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      setStatus(data.error || "Dismiss failed.", "err");
      return;
    }
    lastDismissedId = dismissedId;
    updateActionButtons();
    setStatus("Window dismissed (persists across re-index). Rolling next…");
    await roll();
  } catch (err) {
    setStatus(`Dismiss failed: ${err}`, "err");
  }
}

async function undoDismiss() {
  if (lastDismissedId === null) return;
  const wid = lastDismissedId;
  try {
    const resp = await fetch("/api/undo_dismiss", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ window_id: wid }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      setStatus(data.error || "Undo dismiss failed.", "err");
      return;
    }
    lastDismissedId = null;
    updateActionButtons();
    setStatus("Restored dismissed window.");
    await loadMeta();
  } catch (err) {
    setStatus(`Undo failed: ${err}`, "err");
  }
}

async function sendCurrentToA2A(keepPreset = false) {
  if (!current || sendInFlight) return;
  if (current.source_mode !== "demixed_accomp") {
    const ok = window.confirm(
      "This window is a Full Mix (Raw FLAC) containing lead guitar and vocals, which shifts MusicCoCa off-distribution relative to the fine-tune. Send to Hello A2A anyway?"
    );
    if (!ok) return;
  }
  sendInFlight = true;
  updateActionButtons();
  const dur = parseFloat(document.getElementById("fDur").value || "10");
  const kdb = parseFloat(document.getElementById("fKeysDb").value || "0");
  const label = document.getElementById("customLabel").value.trim();
  const pinRoles = document.getElementById("a2aKeepRoles").checked;
  setStatus(keepPreset ? "Encoding 10s MusicCoCa & saving permanent preset…" : "Encoding 10s MusicCoCa & auditioning in Hello A2A…");
  try {
    const resp = await fetch("/api/send_a2a", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_id: current.track_id,
        start_sec: current.start_sec,
        duration_sec: dur,
        other_gain_db: kdb,
        vibe: current.nudged ? "custom" : current.vibe,
        custom_label: label,
        keep_preset: keepPreset || Boolean(label),
        pin_roles: pinRoles,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setStatus(data.error || "Send to A2A failed.", "err");
    } else if (data.sent_live) {
      setStatus(data.message || "⚡ Live in Hello A2A (verified)!");
    } else {
      setStatus(data.message || "Preset saved (not live-verified).", "warn");
    }
    await refreshA2AStatus();
  } catch (err) {
    setStatus(`Send to A2A failed: ${err}`, "err");
  } finally {
    sendInFlight = false;
    updateActionButtons();
  }
}

async function buildGainLadder() {
  if (!current || current.source_mode !== "demixed_accomp" || sendInFlight) return;
  sendInFlight = true;
  updateActionButtons();
  const label = document.getElementById("customLabel").value.trim();
  setStatus("Building calibrated -12 / -6 / 0 dB gain ladder + 15 SLERP glide stones…");
  try {
    const resp = await fetch("/api/build_ladder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_id: current.track_id,
        start_sec: current.start_sec,
        custom_label: label,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setStatus(data.error || "Gain ladder build failed.", "err");
    } else {
      setStatus(data.message || `Built ladder ${data.ladder_id}!`);
    }
  } catch (err) {
    setStatus(`Gain ladder build failed: ${err}`, "err");
  } finally {
    sendInFlight = false;
    updateActionButtons();
  }
}

async function sendSavedToA2A(filename) {
  if (sendInFlight) return;
  sendInFlight = true;
  updateActionButtons();
  const pinRoles = document.getElementById("a2aKeepRoles").checked;
  setStatus(`Encoding first 10s of ${filename} & sending to Hello A2A…`);
  try {
    const resp = await fetch("/api/send_a2a", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ saved_filename: filename, keep_preset: true, pin_roles: pinRoles }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setStatus(data.error || "Send to A2A failed.", "err");
    } else {
      setStatus(data.message || "Sent to Hello A2A!", data.sent_live ? "ok" : "warn");
    }
    await refreshA2AStatus();
  } catch (err) {
    setStatus(`Send to A2A failed: ${err}`, "err");
  } finally {
    sendInFlight = false;
    updateActionButtons();
  }
}

function renderSavedList(items) {
  const list = document.getElementById("savedList");
  document.getElementById("savedCount").textContent = String(items.length);
  list.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "saved-sub";
    empty.textContent = "No saved prompts yet — hit S when you find a pocket you love!";
    list.appendChild(empty);
    return;
  }
  for (const it of items) {
    const row = document.createElement("div");
    row.className = "saved-item";

    const info = document.createElement("div");
    const nameEl = document.createElement("div");
    nameEl.className = "saved-name";
    nameEl.textContent = it.filename;
    const subEl = document.createElement("div");
    subEl.className = "saved-sub";
    subEl.textContent = `${it.duration_sec}s · ${it.sample_rate} Hz · ${it.channels}ch · ${it.size_kb} KB`;
    info.appendChild(nameEl);
    info.appendChild(subEl);

    const actions = document.createElement("div");
    actions.className = "saved-actions";

    const btnPlay = document.createElement("button");
    btnPlay.className = "small";
    btnPlay.textContent = "▶ Play";
    btnPlay.addEventListener("click", () => {
      btnPlay.blur();
      const a = document.getElementById("audio");
      a.src = `/api/saved/${encodeURIComponent(it.filename)}?_=${Date.now()}`;
      a.play().catch(() => {});
    });

    const btnA2a = document.createElement("button");
    btnA2a.className = "small a2a-btn";
    btnA2a.textContent = "⚡ A2A";
    btnA2a.addEventListener("click", () => {
      btnA2a.blur();
      sendSavedToA2A(it.filename);
    });

    const btnDel = document.createElement("button");
    btnDel.className = "small danger";
    btnDel.textContent = "✕";
    btnDel.title = "Delete saved WAV";
    btnDel.addEventListener("click", async () => {
      btnDel.blur();
      await fetch(`/api/saved/${encodeURIComponent(it.filename)}`, { method: "DELETE" });
      await loadMeta();
    });

    actions.appendChild(btnPlay);
    actions.appendChild(btnA2a);
    actions.appendChild(btnDel);

    row.appendChild(info);
    row.appendChild(actions);
    list.appendChild(row);
  }
}

// Blur buttons after click so Space plays/pauses audio instead of re-clicking (U4)
function bindBtn(id, fn) {
  const el = document.getElementById(id);
  el.addEventListener("click", () => { el.blur(); fn(); });
}

bindBtn("btnRoll", roll);
bindBtn("btnBack5", () => nudge(-5));
bindBtn("btnFwd5", () => nudge(5));
bindBtn("btnDismiss", dismissCurrent);
bindBtn("btnUndoDismiss", undoDismiss);
bindBtn("btnSave", saveCurrent);
bindBtn("btnSendA2A", () => sendCurrentToA2A(false));
bindBtn("btnKeepPreset", () => sendCurrentToA2A(true));
bindBtn("btnBuildLadder", buildGainLadder);
bindBtn("btnRefreshSaved", loadMeta);
document.getElementById("a2aPill").addEventListener("click", refreshA2AStatus);

document.getElementById("fDur").addEventListener("change", () => { renderTimeline(); loadCurrentAudio(false); });
document.getElementById("fKeysDb").addEventListener("change", () => loadCurrentAudio(false));

document.getElementById("timeline").addEventListener("click", (e) => {
  if (!current) return;
  const rect = e.currentTarget.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
  setStartSec(frac * (current.duration_total_sec || 10));
});

document.getElementById("audio").addEventListener("error", () => {
  setStatus("Browser audio playback error on rendered snippet.", "err");
});

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  if (tag === "input" || tag === "textarea" || tag === "select" || tag === "audio") return;
  if (e.code === "KeyR") { e.preventDefault(); roll(); }
  else if (e.code === "Space") {
    e.preventDefault();
    const a = document.getElementById("audio");
    a.paused ? a.play().catch(() => {}) : a.pause();
  }
  else if (e.code === "ArrowLeft") { e.preventDefault(); nudge(e.shiftKey ? -1 : -5); }
  else if (e.code === "ArrowRight") { e.preventDefault(); nudge(e.shiftKey ? 1 : 5); }
  else if (e.code === "KeyA") { e.preventDefault(); sendCurrentToA2A(false); }
  else if (e.code === "KeyS") { e.preventDefault(); saveCurrent(); }
  else if (e.code === "KeyD") { e.preventDefault(); dismissCurrent(); }
});

updateActionButtons();
loadMeta().then(() => {
  refreshA2AStatus();
  setInterval(refreshA2AStatus, 5000);
});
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
        style_encoder: StyleEncoder | None = None,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
        verify_poll_delay_sec: float = 0.15,
        verify_max_polls: int = 8,
        default_smooth_morph: bool = True,
        default_morph_sec: float = DEFAULT_MORPH_SEC,
        default_morph_steps: int = DEFAULT_MORPH_STEPS,
        codebook: np.ndarray | None = None,
        codebook_path: Path | None = None,
    ) -> None:
        self.store = store
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.subtype = subtype
        self.presets_dir = Path(presets_dir)
        self.bridge_url = bridge_url.rstrip("/")
        self._style_encoder: StyleEncoder = style_encoder or LiveMusicCoCaEncoder(lazy=True)
        self._token_encoder = token_encoder
        self._http_get = http_get or _default_http_get
        self._send_lock = threading.Lock()
        self._push_lock = threading.Lock()
        self._verify_poll_delay_sec = max(0.0, float(verify_poll_delay_sec))
        self._verify_max_polls = max(0, int(verify_max_polls))
        self._default_smooth_morph = bool(default_smooth_morph)
        self._default_morph_sec = max(0.0, min(30.0, float(default_morph_sec)))
        self._default_morph_steps = max(2, min(12, int(default_morph_steps)))
        if codebook is not None:
            self._codebook: np.ndarray | None = np.ascontiguousarray(codebook, dtype=np.float32)
        elif codebook_path is not None and Path(codebook_path).is_file():
            self._codebook = load_codebook(Path(codebook_path))
        else:
            self._codebook = None
        self._morph_lock = threading.Lock()
        self._last_live_embedding: np.ndarray | None = None
        self._last_live_tokens: list[int] | None = None
        self._last_live_preset_id: str = ""
        self._morph_gen: int = 0
        self._morph_cancel: threading.Event | None = None
        self._morph_thread: threading.Thread | None = None
        self._push_seq: int = 0
        self._morph_state: dict[str, Any] = {
            "state": "idle",
            "step": 0,
            "total": 0,
            "target_preset_id": "",
            "error": "",
        }

    def _encode_embedding_and_tokens(
        self, wav_48k: np.ndarray
    ) -> tuple[np.ndarray | None, list[int]]:
        # Always validate/frame input identically to Hello A2A (exact 10 s single clip, B1)
        if self._token_encoder is not None:
            prepare_musiccoca_10s_mono_16k(wav_48k)
            return None, validate_tokens(self._token_encoder(wav_48k))
        emb = l2_normalize(self._style_encoder.embed_audio(wav_48k))
        tokens = validate_tokens(self._style_encoder.tokenize(emb))
        return emb, tokens

    def _encode_tokens(self, wav_48k: np.ndarray) -> list[int]:
        _, tokens = self._encode_embedding_and_tokens(wav_48k)
        return tokens

    def morph_status(self) -> dict[str, Any]:
        """Return a snapshot of the current/last background SLERP morph state."""
        with self._morph_lock:
            return dict(self._morph_state)

    def _unique_push_title(self, base_title: str) -> str:
        with self._morph_lock:
            self._push_seq += 1
            seq = self._push_seq
        return f"{base_title} [#{seq}]"

    def cancel_active_morph(self) -> None:
        """Cancel any in-flight background SLERP prompt morph immediately.

        Blocks until any push already past its generation check completes so no
        bridge request is made for the cancelled morph after this returns.
        """
        with self._morph_lock:
            self._morph_gen += 1
            if self._morph_cancel is not None:
                self._morph_cancel.set()
            if self._morph_state.get("state") == "running":
                self._morph_state = {**self._morph_state, "state": "cancelled"}
        with self._push_lock:
            pass

    def _read_preset_tokens(self, preset_id: str) -> list[int] | None:
        """Read 12 MusicCoCa tokens from `<presets_dir>/<preset_id>.json` if present."""
        pid = (preset_id or "").strip()
        if not pid or "/" in pid or "\\" in pid or pid.startswith("."):
            return None
        try:
            candidate = (self.presets_dir / f"{pid}.json").resolve()
            if candidate.parent != self.presets_dir.resolve() or not candidate.is_file():
                return None
            data = json.loads(candidate.read_text(encoding="utf-8"))
            raw_tokens = data.get("tokens") if isinstance(data, dict) else None
            if isinstance(raw_tokens, list):
                return validate_tokens(raw_tokens)
        except Exception:
            return None
        return None

    def _resolve_morph_start(
        self, status: dict[str, Any], *, target_dim: int | None = None
    ) -> tuple[np.ndarray, list[int]] | None:
        """Determine the true SLERP start `(embedding, tokens)` from live bridge status (Q2.2).

        - Tier 1: reuse cached embedding only if live `prompt_id` and first 3 live tokens match.
        - Tier 2: decode live tokens (or full 12-token preset on disk matching prefix) via codebook.
        - Tier 3: return None so caller sends the target directly with no morph.
        """
        live = status.get("mulan_tokens")
        if not isinstance(live, list):
            return None
        live_ints: list[int] = []
        for tok in live:
            try:
                val = int(tok)
            except (TypeError, ValueError):
                break
            if val < 0:
                break
            live_ints.append(val)
        k_live = len(live_ints)
        if k_live == 0:
            return None
        n = min(3, k_live)
        with self._morph_lock:
            emb = self._last_live_embedding
            toks = self._last_live_tokens
            pid = self._last_live_preset_id
        if (
            emb is not None
            and toks is not None
            and pid
            and pid == status.get("prompt_id")
            and len(toks) >= n
            and toks[:n] == live_ints[:n]
        ):
            if target_dim is None or int(emb.shape[-1]) == target_dim:
                return emb, list(toks)
        if self._codebook is not None and (
            target_dim is None or int(self._codebook.shape[-1]) == target_dim
        ):
            disk = self._read_preset_tokens(str(status.get("prompt_id") or ""))
            use = (
                disk
                if (disk is not None and len(disk) >= n and disk[:n] == live_ints[:n])
                else live_ints[:k_live]
            )
            try:
                decoded = decode_tokens_to_embedding(self._codebook, use)
            except Exception:
                return None
            return decoded, list(use)
        return None

    def wait_for_morph(self, timeout: float = 5.0) -> bool:
        """Wait for any active background SLERP morph thread to finish (for tests/shutdown)."""
        with self._morph_lock:
            t = self._morph_thread
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    def _build_slerp_morph_plan(
        self,
        emb_from: np.ndarray,
        tok_from: list[int],
        emb_to: np.ndarray,
        tok_to: list[int],
        *,
        max_steps: int,
        compare_k: int = 4,
    ) -> list[tuple[np.ndarray, list[int]]]:
        """Compute intermediate SLERP stepping stones in 768-d MusicCoCa space ending at `emb_to`."""
        start_k = min(compare_k, len(tok_from), len(tok_to))
        if start_k > 0 and tok_from[:start_k] == tok_to[:start_k]:
            return [(emb_to, tok_to)]
        intermediates: list[tuple[np.ndarray, list[int]]] = []
        last_prefix = tok_from[:compare_k]
        start_prefix = tok_from[:start_k]
        probe_count = max(21, max_steps * 5)
        for i in range(1, probe_count - 1):
            alpha = i / float(probe_count - 1)
            emb = slerp_unit(emb_from, emb_to, alpha)
            toks = validate_tokens(self._style_encoder.tokenize(emb))
            prefix = toks[:compare_k]
            if (
                prefix != last_prefix
                and (start_k == 0 or toks[:start_k] != start_prefix)
                and prefix != tok_to[:compare_k]
            ):
                intermediates.append((emb, toks))
                last_prefix = prefix
        max_inter = max(0, max_steps - 1)
        if len(intermediates) > max_inter and max_inter > 0:
            idxs = np.round(np.linspace(0, len(intermediates) - 1, max_inter)).astype(int)
            picked: list[tuple[np.ndarray, list[int]]] = []
            seen: set[int] = set()
            for idx in idxs.tolist():
                if idx not in seen:
                    picked.append(intermediates[idx])
                    seen.add(idx)
            intermediates = picked
        elif max_inter == 0:
            intermediates = []
        return [*intermediates, (emb_to, tok_to)]

    def _push_preset_live_locked(
        self,
        *,
        preset_id: str,
        title: str,
        tokens: list[int],
        provenance: dict[str, Any],
        roles_param: str | None,
        verify: bool = True,
    ) -> tuple[bool, bool, str, bool | None, str]:
        """Atomically write `<preset_id>.json` and push it to Hello A2A (caller holds `_push_lock`)."""
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        preset_path = self.presets_dir / f"{preset_id}.json"
        unique_title = self._unique_push_title(title)
        payload = build_preset_payload(
            title=unique_title,
            tokens=tokens,
            roles=VALID_ROLES,
            created=time.time(),
            provenance=provenance,
        )
        atomic_write_json(preset_path, payload)

        params: dict[str, str] = {"id": preset_id}
        if roles_param is not None:
            params["roles"] = roles_param
        url = f"{self.bridge_url}/api/preset?{urlencode(params)}"
        try:
            code, body = self._http_get(url, PUSH_TIMEOUT_SEC)
            reply = json.loads(body) if body else {}
            delivered = (code == 200) and bool(reply.get("ok", False))
            if not delivered:
                return False, False, "", None, str(reply.get("error") or f"HTTP {code}")
            if not verify:
                return True, True, preset_id, None, ""
            verified, applied_id, matched = self._verify_preset_applied(
                preset_id, tokens, reply, expected_title=unique_title
            )
            return True, verified, applied_id, matched, ""
        except Exception as exc:
            return False, False, "", None, str(exc)

    def _push_preset_live(
        self,
        *,
        preset_id: str,
        title: str,
        tokens: list[int],
        provenance: dict[str, Any],
        roles_param: str | None,
        verify: bool = True,
    ) -> tuple[bool, bool, str, bool | None, str]:
        """Atomically write `<preset_id>.json` and push it to Hello A2A via the bridge."""
        with self._push_lock:
            return self._push_preset_live_locked(
                preset_id=preset_id,
                title=title,
                tokens=tokens,
                provenance=provenance,
                roles_param=roles_param,
                verify=verify,
            )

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
        source: str = SOURCE_DEMIXED_ACCOMP,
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
        # Always suffix on collision so custom labels never silently overwrite an earlier take (B10)
        if out_path.exists():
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
            knobs = state.get("knobs") if isinstance(state.get("knobs"), dict) else {}
            raw_sr = knobs.get("style_resolution")
            style_resolution: int | None = None
            if raw_sr is not None:
                try:
                    sr_val = int(round(float(raw_sr)))
                    if 1 <= sr_val <= 12:
                        style_resolution = sr_val
                except (TypeError, ValueError):
                    style_resolution = None
            return {
                "reachable": 200 <= code < 500,
                "connected": bool(data.get("connected", False)),
                "model": str(state.get("model", "")),
                "roles": [r for r in (state.get("roles") or []) if r in VALID_ROLES],
                "prompt": str(state.get("prompt", "")),
                "prompt_id": str(state.get("promptId", "")),
                "mulan_tokens": state.get("mulanTokens"),
                "style_resolution": style_resolution,
            }
        except Exception:
            return {
                "reachable": False,
                "connected": False,
                "model": "",
                "roles": [],
                "prompt": "",
                "prompt_id": "",
                "mulan_tokens": None,
                "style_resolution": None,
            }

    @staticmethod
    def _tokens_match_prefix(mtoks: Any, written_tokens: list[int]) -> bool | None:
        if not isinstance(mtoks, list):
            return None
        k_live = 0
        for x in mtoks:
            try:
                val = int(x)
            except (TypeError, ValueError):
                break
            if val < 0:
                break
            k_live += 1
        if k_live == 0:
            return False
        n = min(3, k_live, len(written_tokens))
        if n == 0:
            return False
        try:
            return [int(x) for x in mtoks[:n]] == [int(x) for x in written_tokens[:n]]
        except (TypeError, ValueError):
            return None

    def _verify_preset_applied(
        self,
        preset_id: str,
        written_tokens: list[int],
        initial_reply: dict[str, Any],
        *,
        expected_title: str = "",
    ) -> tuple[bool, str, bool | None]:
        """Confirm Hello A2A loaded `preset_id` via id, unique title, and first 3 tokens."""

        def _check_state(state: dict[str, Any]) -> tuple[bool, str, bool | None]:
            pid = str(state.get("promptId") or "")
            reported_prompt = str(state.get("prompt") or "")
            tok_match = self._tokens_match_prefix(state.get("mulanTokens"), written_tokens)
            title_ok = (
                (not expected_title)
                or (not reported_prompt)
                or (reported_prompt == expected_title)
            )
            verified = (pid == preset_id) and title_ok and (tok_match is not False)
            return verified, pid, tok_match

        init_state = initial_reply.get("state")
        last_pid = ""
        last_tok_match: bool | None = None
        if isinstance(init_state, dict):
            matched, last_pid, tok_match = _check_state(init_state)
            if tok_match is not None:
                last_tok_match = tok_match
            if matched:
                return True, last_pid, last_tok_match

        for _ in range(self._verify_max_polls):
            if self._verify_poll_delay_sec > 0.0:
                time.sleep(self._verify_poll_delay_sec)
            st = self.bridge_status()
            if not st["reachable"] or not st["connected"]:
                break
            matched, last_pid, tok_match = _check_state(
                {
                    "promptId": st["prompt_id"],
                    "prompt": st["prompt"],
                    "mulanTokens": st.get("mulan_tokens"),
                }
            )
            if tok_match is not None:
                last_tok_match = tok_match
            if matched:
                return True, last_pid, last_tok_match

        return False, last_pid, last_tok_match

    def send_to_a2a(
        self,
        *,
        track_id: str = "",
        start_sec: float = 0.0,
        duration_sec: float = MUSICCOCA_CLIP_SEC,
        other_gain_db: float = 0.0,
        vibe: str = "groove",
        custom_label: str = "",
        saved_filename: str = "",
        keep_preset: bool = False,
        pin_roles: bool = True,
        smooth_morph: bool | None = None,
        morph_sec: float | None = None,
        morph_steps: int | None = None,
    ) -> dict[str, Any]:
        """Encode exact 10 s float mix -> write `a2a_presets/<id>.json` -> push & verify live.

        When `smooth_morph` is enabled (default True) and a previous live embedding is cached,
        smoothly steps across unique `k=4` SLERP stepping stones in 768-dim MusicCoCa space
        over `morph_sec` seconds (cancelling cleanly if another selection arrives mid-glide).
        """
        self.cancel_active_morph()
        with self._send_lock:
            # Cancel again after acquiring _send_lock to defeat R7 overlapping sends
            self.cancel_active_morph()
            provenance: dict[str, Any]
            if saved_filename.strip():
                wav_path = self.resolve_saved_path(saved_filename)
                if wav_path is None or not wav_path.is_file():
                    raise KeyError(f"Saved WAV not found: {saved_filename}")
                audio, sr = read_audio_stereo_48k(wav_path)
                assert sr == TARGET_SAMPLE_RATE, f"Expected {TARGET_SAMPLE_RATE} Hz, got {sr}"
                stem = wav_path.stem
                preset_id = _build_safe_preset_id(
                    show_date="",
                    song=stem,
                    vibe="",
                    start_sec=0.0,
                    custom_label=custom_label,
                    unique_key=f"saved|{wav_path.name}",
                )
                title = custom_label.strip() or f"Roulette: {stem}"
                provenance = {
                    "source": "prompt_roulette_saved",
                    "saved_filename": wav_path.name,
                    "resampler": "soxr_vhq_16k",
                }
            else:
                track = self.store.get_track(track_id)
                if track is None:
                    raise KeyError(f"Unknown track_id: {track_id}")
                kdb = min(12.0, max(-12.0, float(other_gain_db)))
                # Always render exact 10.0 s un-normalized, un-faded float mix for MusicCoCa (B1/D3)
                audio = render_snippet_raw_48k(
                    Path(track.source_path),
                    source_mode=track.source_mode,
                    start_sec=float(start_sec),
                    duration_sec=MUSICCOCA_CLIP_SEC,
                    other_gain_db=kdb,
                )
                use_named = bool(keep_preset or custom_label.strip())
                if use_named:
                    preset_id = _build_safe_preset_id(
                        show_date=track.show_date,
                        song=track.song,
                        vibe=vibe,
                        start_sec=float(start_sec),
                        custom_label=custom_label,
                        unique_key=f"{track.track_id}|{start_sec:.3f}|{kdb:.2f}",
                    )
                else:
                    preset_id = LIVE_AUDITION_PRESET_ID
                title = (
                    custom_label.strip()
                    if custom_label.strip()
                    else f"Roulette: {track.song} ({vibe} @ {_format_mmss(start_sec)})"
                )
                provenance = {
                    "source": "prompt_roulette",
                    "track_id": track.track_id,
                    "source_mode": track.source_mode,
                    "source_path": track.source_path,
                    "show_date": track.show_date,
                    "venue": track.venue,
                    "song": track.song,
                    "start_sec": round(float(start_sec), 3),
                    "window_sec": MUSICCOCA_CLIP_SEC,
                    "other_gain_db": round(kdb, 2),
                    "resampler": "soxr_vhq_16k",
                }

            target_emb, tokens = self._encode_embedding_and_tokens(audio)

            self.presets_dir.mkdir(parents=True, exist_ok=True)
            preset_path = self.presets_dir / f"{preset_id}.json"
            payload = build_preset_payload(
                title=title,
                tokens=tokens,
                roles=VALID_ROLES,
                created=time.time(),
                provenance=provenance,
            )
            atomic_write_json(preset_path, payload)

            status = self.bridge_status()
            delivered = False
            verified_applied = False
            applied_prompt_id = ""
            tokens_matched: bool | None = None
            bridge_error = ""
            morphing = False
            morph_step_count = 1

            use_morph = self._default_smooth_morph if smooth_morph is None else bool(smooth_morph)
            use_morph_sec = (
                self._default_morph_sec
                if morph_sec is None
                else max(0.0, min(30.0, float(morph_sec)))
            )
            use_morph_steps = (
                self._default_morph_steps
                if morph_steps is None
                else max(2, min(12, int(morph_steps)))
            )

            if status["reachable"] and status["connected"]:
                roles_param: str | None = None
                if pin_roles:
                    active_roles = status["roles"]
                    roles_param = ",".join(active_roles) if active_roles else "auto"

                plan: list[tuple[np.ndarray, list[int]]] = []
                if use_morph and use_morph_sec > 0.0 and target_emb is not None:
                    start = self._resolve_morph_start(
                        status, target_dim=int(target_emb.shape[-1])
                    )
                    if start is not None:
                        prev_emb, prev_toks = start
                        plan = self._build_slerp_morph_plan(
                            prev_emb,
                            prev_toks,
                            target_emb,
                            tokens,
                            max_steps=use_morph_steps,
                        )

                if len(plan) >= 2:
                    # Push first intermediate SLERP stone immediately, then glide remaining stones in background
                    first_emb, first_toks = plan[0]
                    total_steps = len(plan)
                    first_title = f"Gliding -> {title} (1/{total_steps})"
                    with self._push_lock:
                        delivered, verified_applied, applied_prompt_id, tokens_matched, bridge_error = (
                            self._push_preset_live_locked(
                                preset_id=MORPH_SLOT_A_ID,
                                title=first_title,
                                tokens=first_toks,
                                provenance={**provenance, "morph_step": 1, "morph_total": total_steps},
                                roles_param=roles_param,
                                verify=True,
                            )
                        )
                    if delivered and verified_applied and tokens_matched is not False:
                        morphing = True
                        morph_step_count = total_steps
                        cancel_ev = threading.Event()
                        with self._morph_lock:
                            self._last_live_embedding = first_emb
                            self._last_live_tokens = first_toks
                            self._last_live_preset_id = MORPH_SLOT_A_ID
                            self._morph_gen += 1
                            my_gen = self._morph_gen
                            self._morph_cancel = cancel_ev
                            self._morph_state = {
                                "state": "running",
                                "step": 1,
                                "total": total_steps,
                                "target_preset_id": preset_id,
                                "error": "",
                            }

                        remaining = plan[1:]
                        step_delay = use_morph_sec / float(total_steps)

                        def _run_morph() -> None:
                            last_pushed_slot = MORPH_SLOT_A_ID
                            last_pushed_tokens = first_toks
                            for idx_off, (s_emb, s_toks) in enumerate(remaining, start=2):
                                if cancel_ev.wait(step_delay):
                                    return
                                with self._morph_lock:
                                    if self._morph_gen != my_gen:
                                        return
                                # F5 stopgap guard: continue only if bridge still holds last pushed slot & first 3 tokens
                                st_guard = self.bridge_status()
                                if (
                                    not st_guard["reachable"]
                                    or not st_guard["connected"]
                                    or st_guard["prompt_id"] != last_pushed_slot
                                    or self._tokens_match_prefix(
                                        st_guard.get("mulan_tokens"), last_pushed_tokens
                                    )
                                    is not True
                                ):
                                    with self._morph_lock:
                                        if self._morph_gen == my_gen:
                                            self._morph_state = {
                                                "state": "superseded",
                                                "step": idx_off - 1,
                                                "total": total_steps,
                                                "target_preset_id": preset_id,
                                                "error": "",
                                            }
                                    return
                                is_final = idx_off == total_steps
                                if is_final:
                                    slot_id = preset_id
                                    step_title = title
                                    step_prov = provenance
                                else:
                                    slot_id = (
                                        MORPH_SLOT_B_ID if (idx_off % 2 == 0) else MORPH_SLOT_A_ID
                                    )
                                    step_title = f"Gliding -> {title} ({idx_off}/{total_steps})"
                                    step_prov = {
                                        **provenance,
                                        "morph_step": idx_off,
                                        "morph_total": total_steps,
                                    }
                                with self._push_lock:
                                    with self._morph_lock:
                                        if self._morph_gen != my_gen:
                                            return
                                    ok_d, _, _, _, err = self._push_preset_live_locked(
                                        preset_id=slot_id,
                                        title=step_title,
                                        tokens=s_toks,
                                        provenance=step_prov,
                                        roles_param=roles_param,
                                        verify=False,
                                    )
                                if not ok_d:
                                    logger.warning(
                                        "SLERP prompt morph step %d/%d failed: %s; falling back to final target",
                                        idx_off,
                                        total_steps,
                                        err,
                                    )
                                    with self._push_lock:
                                        with self._morph_lock:
                                            if self._morph_gen != my_gen:
                                                return
                                            self._morph_state = {
                                                "state": "failed",
                                                "step": idx_off,
                                                "total": total_steps,
                                                "target_preset_id": preset_id,
                                                "error": err or f"step {idx_off} failed",
                                            }
                                        fb_ok, _, _, _, _ = self._push_preset_live_locked(
                                            preset_id=preset_id,
                                            title=title,
                                            tokens=tokens,
                                            provenance=provenance,
                                            roles_param=roles_param,
                                            verify=False,
                                        )
                                        if fb_ok and target_emb is not None:
                                            with self._morph_lock:
                                                if self._morph_gen == my_gen:
                                                    self._last_live_embedding = target_emb
                                                    self._last_live_tokens = tokens
                                                    self._last_live_preset_id = preset_id
                                    return
                                last_pushed_slot = slot_id
                                last_pushed_tokens = s_toks
                                with self._morph_lock:
                                    if self._morph_gen != my_gen:
                                        return
                                    self._last_live_embedding = s_emb
                                    self._last_live_tokens = s_toks
                                    self._last_live_preset_id = slot_id
                                    self._morph_state = {
                                        "state": "done" if is_final else "running",
                                        "step": idx_off,
                                        "total": total_steps,
                                        "target_preset_id": preset_id,
                                        "error": "",
                                    }

                        worker = threading.Thread(
                            target=_run_morph,
                            name="mrt-prompt-slerp-morph",
                            daemon=True,
                        )
                        with self._morph_lock:
                            self._morph_thread = worker
                        worker.start()
                    else:
                        first_err = bridge_error or "stone 1 unverified"
                        with self._morph_lock:
                            self._morph_state = {
                                "state": "failed",
                                "step": 1,
                                "total": total_steps,
                                "target_preset_id": preset_id,
                                "error": first_err,
                            }
                        with self._push_lock:
                            delivered, verified_applied, applied_prompt_id, tokens_matched, bridge_error = (
                                self._push_preset_live_locked(
                                    preset_id=preset_id,
                                    title=title,
                                    tokens=tokens,
                                    provenance=provenance,
                                    roles_param=roles_param,
                                    verify=True,
                                )
                            )
                        if (
                            delivered
                            and verified_applied
                            and tokens_matched is not False
                            and target_emb is not None
                        ):
                            with self._morph_lock:
                                self._last_live_embedding = target_emb
                                self._last_live_tokens = tokens
                                self._last_live_preset_id = preset_id
                else:
                    with self._push_lock:
                        with self._morph_lock:
                            self._morph_gen += 1
                            if self._morph_cancel is not None:
                                self._morph_cancel.set()
                        delivered, verified_applied, applied_prompt_id, tokens_matched, bridge_error = (
                            self._push_preset_live_locked(
                                preset_id=preset_id,
                                title=title,
                                tokens=tokens,
                                provenance=provenance,
                                roles_param=roles_param,
                                verify=True,
                            )
                        )
                    if (
                        delivered
                        and verified_applied
                        and tokens_matched is not False
                        and target_emb is not None
                    ):
                        with self._morph_lock:
                            self._last_live_embedding = target_emb
                            self._last_live_tokens = tokens
                            self._last_live_preset_id = preset_id

            sent_live = bool(delivered and verified_applied and tokens_matched is not False)
            if sent_live and morphing:
                msg = (
                    f"⚡ Gliding in Hello A2A ({morph_step_count} SLERP stones / "
                    f"{use_morph_sec:.0f}s) — {title}"
                )
            elif sent_live:
                slot_note = "live slot" if preset_id == LIVE_AUDITION_PRESET_ID else preset_id
                msg = f"⚡ Live in Hello A2A (verified: {slot_note}) — {title}"
            elif delivered and not verified_applied:
                msg = (
                    f"Delivered {preset_id}.json to bridge, but Hello A2A stayed on "
                    f"promptId={applied_prompt_id or '<empty>'} (check --presets-dir matches Hello A2A)"
                )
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
                "delivered": delivered,
                "verified_applied": verified_applied,
                "applied_prompt_id": applied_prompt_id,
                "tokens_matched": tokens_matched,
                "sent_live": sent_live,
                "morphing": morphing,
                "morph_steps": morph_step_count,
                "bridge_connected": bool(status["connected"]),
                "message": msg,
            }

    def build_gain_ladder(
        self,
        *,
        track_id: str,
        start_sec: float,
        custom_label: str = "",
        glide_steps: int = 15,
    ) -> dict[str, Any]:
        """Export a calibrated 3-rung (`-12 / -6 / 0 dB`) gain ladder from a demixed pocket."""
        track = self.store.get_track(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        if track.source_mode != SOURCE_DEMIXED_ACCOMP:
            raise ValueError(
                "Gain ladders require an Accomp Only (guitar-free) demixed pocket, not raw full-mix audio."
            )
        title = custom_label.strip() or f"Goose: {track.song} ({track.show_date} @ {_format_mmss(start_sec)})"
        slug = custom_label.strip() or f"{track.song}_{_format_mmss(start_sec)}"
        with self._send_lock:
            res = export_gain_ladder_from_slice(
                Path(track.source_path),
                start_sec=float(start_sec),
                title=title,
                out_dir=self.presets_dir,
                encoder=self._style_encoder,
                label_slug=slug,
                glide_steps=max(2, min(25, int(glide_steps))),
            )
        n_stones = res["ladders"].get(res["ladder_id"], 0)
        return {
            "ok": True,
            **res,
            "message": (
                f"🪜 Built Gain Ladder '{res['ladder_title']}' (3 rungs + {n_stones} glide stones) "
                "-> click Reload in MRT3 Live Console!"
            ),
        }

    def dismiss(self, window_id: int) -> dict[str, Any]:
        ok = self.store.dismiss_window(int(window_id))
        return {"ok": ok, "window_id": int(window_id)}

    def undo_dismiss(self, window_id: int) -> dict[str, Any]:
        ok = self.store.undo_dismiss_window(int(window_id))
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
        allow_non_loopback: bool = False,
        style_encoder: StyleEncoder | None = None,
        token_encoder: Callable[[np.ndarray], list[int]] | None = None,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
        codebook: np.ndarray | None = None,
        codebook_path: Path | None = None,
    ) -> None:
        self.app = PromptRouletteApp(
            store=store,
            save_dir=save_dir,
            subtype=subtype,
            presets_dir=presets_dir,
            bridge_url=bridge_url,
            style_encoder=style_encoder,
            token_encoder=token_encoder,
            http_get=http_get,
            codebook=codebook,
            codebook_path=codebook_path,
        )
        self.store = store
        self.save_dir = self.app.save_dir
        self.subtype = subtype
        self.allow_non_loopback = allow_non_loopback
        super().__init__(server_address, _PromptRouletteHandler)


class _PromptRouletteHandler(BaseHTTPRequestHandler):
    server: PromptRouletteServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - " + format, self.address_string(), *args)

    def _check_loopback_request(self, *, require_json: bool = False) -> bool:
        if not self.server.allow_non_loopback:
            host = self.headers.get("Host", "")
            if not _is_loopback_host(host):
                self._send_json({"error": f"Forbidden Host header: {host}"}, HTTPStatus.FORBIDDEN)
                return False
            origin = self.headers.get("Origin", "")
            if origin and not _is_allowed_origin(origin):
                self._send_json(
                    {"error": f"Forbidden cross-origin request: {origin}"}, HTTPStatus.FORBIDDEN
                )
                return False
        if require_json:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    {"error": "POST requests require Content-Type: application/json"},
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return False
        return True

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
        raw = self.rfile.read(length).decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        if not self._check_loopback_request(require_json=False):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_bytes(_INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/meta":
            try:
                self._send_json(self.server.app.get_meta())
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/a2a/status":
            self._send_json(self.server.app.bridge_status())
            return

        if path == "/api/roll":
            try:
                source = qs.get("source", [SOURCE_DEMIXED_ACCOMP])[0]
                year_raw = qs.get("year", [""])[0].strip()
                year = int(year_raw) if year_raw.isdigit() else None
                vibe = qs.get("vibe", ["all"])[0]
                keys_only = qs.get("keys_only", ["0"])[0] in ("1", "true", "yes")
                q = qs.get("q", [""])[0]
                rolled = self.server.app.roll(
                    source=source, year=year, vibe=vibe, keys_only=keys_only, query=q
                )
            except Exception as exc:
                logger.exception("Failed rolling prompt window")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if rolled is None:
                self._send_json(
                    {"error": "No matching windows found for active filters.", "window": None},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json(rolled)
            return

        if path == "/api/snippet":
            try:
                track_id = qs.get("track_id", [""])[0]
                start_sec = float(qs.get("start", ["0.0"])[0])
                duration_sec = float(qs.get("duration", [str(DEFAULT_WINDOW_SEC)])[0])
                other_gain_db = float(qs.get("other_gain_db", ["0.0"])[0])
            except (TypeError, ValueError) as exc:
                self._send_json({"error": f"Invalid query parameters: {exc}"}, HTTPStatus.BAD_REQUEST)
                return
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
            ascii_fallback = re.sub(r"[^A-Za-z0-9._-]", "_", target.name)
            rfc5987 = quote(target.name, safe="")
            self._send_bytes(
                target.read_bytes(),
                "audio/wav",
                extra_headers={
                    "Content-Disposition": (
                        f'inline; filename="{ascii_fallback}"; filename*=UTF-8\'\'{rfc5987}'
                    )
                },
            )
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._check_loopback_request(require_json=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/save":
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
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed saving prompt WAV")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/send_a2a":
            try:
                res = self.server.app.send_to_a2a(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    duration_sec=float(body.get("duration_sec", MUSICCOCA_CLIP_SEC)),
                    other_gain_db=float(body.get("other_gain_db", 0.0)),
                    vibe=str(body.get("vibe", "groove")),
                    custom_label=str(body.get("custom_label", "")),
                    saved_filename=str(body.get("saved_filename", "")),
                    keep_preset=bool(body.get("keep_preset", False)),
                    pin_roles=bool(body.get("pin_roles", True)),
                    smooth_morph=(
                        None if "smooth_morph" not in body else bool(body.get("smooth_morph"))
                    ),
                    morph_sec=(
                        None if "morph_sec" not in body else float(body["morph_sec"])
                    ),
                    morph_steps=(
                        None if "morph_steps" not in body else int(body["morph_steps"])
                    ),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError, AssertionError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed sending prompt to Hello A2A")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/build_ladder":
            try:
                res = self.server.app.build_gain_ladder(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    custom_label=str(body.get("custom_label", "")),
                    glide_steps=int(body.get("glide_steps", 15)),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError, AssertionError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed building gain ladder")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/dismiss":
            try:
                self._send_json(self.server.app.dismiss(int(body.get("window_id", 0))))
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/undo_dismiss":
            try:
                self._send_json(self.server.app.undo_dismiss(int(body.get("window_id", 0))))
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        if not self._check_loopback_request(require_json=False):
            return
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
    allow_non_loopback: bool = False,
    style_encoder: StyleEncoder | None = None,
    token_encoder: Callable[[np.ndarray], list[int]] | None = None,
    http_get: Callable[[str, float], tuple[int, str]] | None = None,
    codebook: np.ndarray | None = None,
    codebook_path: Path | None = None,
) -> PromptRouletteServer:
    """Create a configured PromptRouletteServer bound to host:port."""
    return PromptRouletteServer(
        (host, port),
        store=store,
        save_dir=save_dir,
        subtype=subtype,
        presets_dir=presets_dir,
        bridge_url=bridge_url,
        allow_non_loopback=allow_non_loopback,
        style_encoder=style_encoder,
        token_encoder=token_encoder,
        http_get=http_get,
        codebook=codebook,
        codebook_path=codebook_path,
    )
