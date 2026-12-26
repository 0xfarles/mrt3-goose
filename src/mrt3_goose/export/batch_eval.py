"""Gate 4 ear-first batch `a2a_file_to_file` evaluator & zero-dependency HTML A/B player.

Renders held-out isolated Goose guitar solos AND dry user guitar recordings across
candidate exported `.mlxfn` checkpoints (including unadapted `mrt3_base` baseline) and
MRT3 roles, enforces 48 kHz stereo PCM & sample-count parity between guitar and generated
accompaniment, and generates a local `file://` HTML A/B listening UI with instant
synchronized model switching (`Full Mix`, `Accomp Only`, `Guitar Only`) and blind mode.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    discover_audio_files,
    enforce_sample_parity,
    read_audio_stereo_48k,
    slugify_name,
    verify_stems_on_disk,
    write_pcm_48k,
)
from mrt3_goose.tokenize.alignment import FRAME_SAMPLES, ROLE_NAMES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalModelSpec:
    """One candidate `.mlxfn` model to compare in Gate 4 ear evaluation."""

    label: str
    mlxfn_name: str

    @property
    def slug(self) -> str:
        return slugify_name(self.label)


@dataclass(frozen=True)
class EvalRenderSettings:
    """Inference hyperparameters matching Hello A2A defaults (HelloA2aProcessor.h)."""

    temperature: float = 1.0
    top_k: int = 30
    cfg_musiccoca: float = 1.4
    cfg_audio: float = 0.6
    cfg_role: float = 3.6
    dad_alpha: float = 1.0
    style_rvq_levels: int | None = 4
    use_style_mapper: bool = False
    style_prompt: str | None = "jam band funk rock live electric guitar groove"
    style_audio_path: Path | None = None
    max_duration_sec: float | None = None
    # Offline MagentaRTA2AMlxfn.generate leads input waveform by 7 frames (280 ms):
    # 8 token lead frames - 1 decoder lookahead (step-encoder 1-frame delay is already
    # dropped by _encode_stream). Delaying accomp by 7 frames aligns guitar + band in time.
    accomp_delay_frames: int = 7
    guitar_mix_gain: float = 0.85
    accomp_mix_gain: float = 0.85


@dataclass(frozen=True)
class EvalClipResult:
    """Metadata for one rendered `(clip, model, role)` evaluation item."""

    clip_id: str
    input_path: str
    model_label: str
    model_slug: str
    mlxfn_name: str
    role: str
    status: str  # "rendered" | "skipped" | "dry_run"
    guitar_wav_rel: str
    accomp_wav_rel: str
    mix_wav_rel: str
    duration_sec: float
    num_samples: int
    elapsed_sec: float


class EvalRendererProtocol(Protocol):
    """Pluggable A2A inference renderer (real `MagentaRTA2AMlxfn` or fast test mock)."""

    def render(
        self,
        model: EvalModelSpec,
        guitar_48k_stereo: np.ndarray,
        *,
        role: str,
        settings: EvalRenderSettings,
    ) -> np.ndarray:
        """Return generated 48 kHz stereo `(N_out, 2)` float32 accompaniment audio."""


class MlxfnA2ARenderer:
    """Real Apple Silicon MLX renderer wrapping upstream `MagentaRTA2AMlxfn`."""

    def __init__(self, *, magenta_home: Path | None = None) -> None:
        self.magenta_home = Path(magenta_home) if magenta_home is not None else None
        self._cache: dict[tuple[str, float], Any] = {}
        self._style_cache: dict[tuple[str, str | None, str | None, bool], Any] = {}

    def _get_system(self, model: EvalModelSpec, settings: EvalRenderSettings) -> Any:
        cache_key = (model.mlxfn_name, float(settings.dad_alpha))
        if cache_key not in self._cache:
            from magenta_rt import MagentaRTA2AMlxfn
            from magenta_rt import paths as mrt_paths

            if self.magenta_home is not None:
                mrt_paths.set_magenta_home(self.magenta_home)

            logger.info(
                "Loading MLX A2A model '%s' (%s, dad_alpha=%.2f)...",
                model.label,
                model.mlxfn_name,
                settings.dad_alpha,
            )
            self._cache[cache_key] = MagentaRTA2AMlxfn(
                size="mrt3_base",
                mlxfn_name=model.mlxfn_name,
                temperature=settings.temperature,
                top_k=settings.top_k,
                dad_alpha=settings.dad_alpha,
                cfg_scales={
                    "musiccoca": settings.cfg_musiccoca,
                    "audio": settings.cfg_audio,
                    "role": settings.cfg_role,
                },
            )
        return self._cache[cache_key]

    def _get_style(self, mrt: Any, model: EvalModelSpec, settings: EvalRenderSettings) -> Any:
        key = (
            model.mlxfn_name,
            settings.style_prompt,
            str(settings.style_audio_path) if settings.style_audio_path else None,
            bool(settings.use_style_mapper),
        )
        if key not in self._style_cache:
            from magenta_rt import audio as mrt_audio

            if settings.style_audio_path is not None:
                ref_audio, sr = read_audio_stereo_48k(settings.style_audio_path)
                style = mrt.embed_style(mrt_audio.Waveform(ref_audio, sr))
            elif settings.style_prompt:
                style = mrt.embed_style(
                    settings.style_prompt,
                    use_mapper=settings.use_style_mapper,
                )
            else:
                style = None
            self._style_cache[key] = style
        return self._style_cache[key]

    def render(
        self,
        model: EvalModelSpec,
        guitar_48k_stereo: np.ndarray,
        *,
        role: str,
        settings: EvalRenderSettings,
    ) -> np.ndarray:
        from magenta_rt import audio as mrt_audio

        assert guitar_48k_stereo.ndim == 2 and guitar_48k_stereo.shape[1] == TARGET_CHANNELS
        mrt = self._get_system(model, settings)
        style = self._get_style(mrt, model, settings)
        track = mrt_audio.Waveform(
            np.ascontiguousarray(guitar_48k_stereo, dtype=np.float32),
            TARGET_SAMPLE_RATE,
        )
        output, _ = mrt.generate(
            track,
            style=style,
            role=role,
            cfg_scales={
                "musiccoca": settings.cfg_musiccoca,
                "audio": settings.cfg_audio,
                "role": settings.cfg_role,
            },
            temperature=settings.temperature,
            top_k=settings.top_k,
            style_rvq_levels=settings.style_rvq_levels,
        )
        samples = np.ascontiguousarray(output.samples, dtype=np.float32)
        assert samples.ndim == 2 and samples.shape[1] == TARGET_CHANNELS, samples.shape
        return samples


def mix_guitar_and_accomp(
    guitar_48k_stereo: np.ndarray,
    accomp_48k_stereo: np.ndarray,
    *,
    accomp_delay_frames: int = 0,
    guitar_gain: float = 0.85,
    accomp_gain: float = 0.85,
    peak_ceiling: float = 0.98,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align guitar and generated accompaniment to exact sample parity and render peak-safe mix.

    When `accomp_delay_frames > 0` (e.g. `7` frames = `280 ms` for offline
    `MagentaRTA2AMlxfn.generate`, compensating MRT3's lookahead anticipation), pads the
    front of `accomp` with silence before trimming to `min(len(guitar), len(accomp))` so
    guitar and accompaniment onsets lock together in time.
    """
    assert guitar_48k_stereo.ndim == 2 and guitar_48k_stereo.shape[1] == TARGET_CHANNELS
    assert accomp_48k_stereo.ndim == 2 and accomp_48k_stereo.shape[1] == TARGET_CHANNELS
    assert accomp_delay_frames >= 0, (
        f"accomp_delay_frames must be >= 0, got {accomp_delay_frames}"
    )

    if accomp_delay_frames > 0:
        delay_samples = accomp_delay_frames * FRAME_SAMPLES
        pad = np.zeros((delay_samples, TARGET_CHANNELS), dtype=np.float32)
        accomp_shifted = np.concatenate(
            [pad, np.ascontiguousarray(accomp_48k_stereo, dtype=np.float32)],
            axis=0,
        )
    else:
        accomp_shifted = np.ascontiguousarray(accomp_48k_stereo, dtype=np.float32)

    target_samples = min(int(guitar_48k_stereo.shape[0]), int(accomp_shifted.shape[0]))
    assert target_samples > 0, "Empty guitar or accompaniment audio."

    g_trim = np.ascontiguousarray(guitar_48k_stereo[:target_samples], dtype=np.float32)
    a_trim = np.ascontiguousarray(accomp_shifted[:target_samples], dtype=np.float32)
    aligned = enforce_sample_parity(
        {"guitar": g_trim, "accomp": a_trim},
        target_samples=target_samples,
        max_delta_samples=0,
    )

    mix = (
        aligned["guitar"].astype(np.float64) * float(guitar_gain)
        + aligned["accomp"].astype(np.float64) * float(accomp_gain)
    )
    peak = float(np.max(np.abs(mix)))
    if peak > peak_ceiling:
        mix = mix * (peak_ceiling / peak)
    mix_f32 = np.ascontiguousarray(mix, dtype=np.float32)
    assert mix_f32.shape == (target_samples, TARGET_CHANNELS)
    assert np.isfinite(mix_f32).all()
    return aligned["guitar"], aligned["accomp"], mix_f32


_AB_EVAL_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>mrt3-goose — Gate 4 Ear-First A/B Evaluation Player</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --panel-alt: #1f2430;
    --border: #2c3344;
    --text: #e6ebf5;
    --muted: #93a0b8;
    --green: #2ecc71;
    --yellow: #f1c40f;
    --red: #e74c3c;
    --accent: #58a6ff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px 22px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    font-size: 14px; line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 12px;
  }
  h1 { margin: 0; font-size: 19px; }
  .subtitle { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; }
  button, select {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; font-weight: 500;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1d4ed8; border-color: #2563eb; }
  button.active { background: var(--accent); color: #09131f; border-color: var(--accent); }
  button.winner.active { background: var(--green); color: #09160d; border-color: var(--green); }
  button.good.active { background: #3b82f6; color: #fff; border-color: #3b82f6; }
  button.drop.active { background: var(--red); color: #fff; border-color: var(--red); }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; margin-bottom: 14px;
  }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px; }
  .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.4px; }
  .mono { font-family: ui-monospace, SFMono-Regular, monospace; }
  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    background: var(--panel-alt); border: 1px solid var(--border); font-size: 12px;
  }
  .timeline { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .time-readout { font-family: ui-monospace, monospace; font-size: 13px; color: var(--muted); }
  textarea {
    width: 100%; min-height: 58px; background: var(--panel-alt); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-family: inherit;
    font-size: 13px; resize: vertical;
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  tr.selected { background: rgba(88, 166, 255, 0.12); }
  tr:hover { background: rgba(255, 255, 255, 0.04); cursor: pointer; }
  .hotkeys { color: var(--muted); font-size: 12px; margin-top: 8px; }
  kbd {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 4px;
    padding: 1px 5px; font-size: 11px; font-family: ui-monospace, monospace;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>mrt3-goose — Gate 4 Ear-First A/B Checkpoint Evaluation</h1>
    <div class="subtitle" id="metaSubtitle"></div>
  </div>
  <div class="actions">
    <button id="blindBtn" title="Hide model labels for blind listening">Blind Mode: OFF</button>
    <button id="exportBtn" class="primary">Export eval_decisions.json</button>
  </div>
</header>

<div class="card">
  <div class="row">
    <span class="label">Clip:</span>
    <select id="clipSelect"></select>
    <span class="label">Role:</span>
    <select id="roleSelect"></select>
    <span class="pill mono" id="durationBadge">0.0s</span>
  </div>

  <div class="row">
    <span class="label">Model (instant A/B):</span>
    <div id="modelButtons" class="actions"></div>
  </div>

  <div class="row">
    <span class="label">Monitor:</span>
    <button id="modeMix" class="active">1: Full Mix</button>
    <button id="modeAccomp">2: Accomp Only</button>
    <button id="modeGuitar">3: Guitar Only</button>
    <button id="playBtn" class="primary">Play</button>
    <button id="loopBtn" class="active">Loop: ON</button>
    <span class="time-readout" id="timeReadout">0.00s / 0.00s</span>
  </div>

  <input type="range" id="seekBar" class="timeline" min="0" max="100" step="0.05" value="0" />

  <div class="row" style="margin-top:12px;">
    <span class="label">Ear Rating (this model/clip/role):</span>
    <button class="winner" data-rating="winner">Winner</button>
    <button class="good" data-rating="good">Good</button>
    <button data-rating="mixed">Mixed</button>
    <button class="drop" data-rating="drop">Drop</button>
  </div>
  <textarea id="notesBox" placeholder="Ear notes (pocket tightness, guitar response, tone, bleed/artifacts)..."></textarea>

  <div class="hotkeys">
    Hotkeys: <kbd>Space</kbd> Play/Pause · <kbd>L</kbd> Loop ·
    <kbd>1</kbd>/<kbd>M</kbd> Mix · <kbd>2</kbd>/<kbd>A</kbd> Accomp · <kbd>3</kbd>/<kbd>G</kbd> Guitar ·
    <kbd>←</kbd>/<kbd>→</kbd> Switch Model · <kbd>J</kbd>/<kbd>K</kbd> Next/Prev Clip · <kbd>B</kbd> Blind A/B
  </div>
</div>

<div class="card">
  <div class="label" style="margin-bottom:8px;">Rendered Matrix (click any row to audition)</div>
  <table>
    <thead>
      <tr>
        <th>Clip</th>
        <th>Role</th>
        <th>Model</th>
        <th>Duration</th>
        <th>Rating</th>
        <th>Notes</th>
      </tr>
    </thead>
    <tbody id="matrixBody"></tbody>
  </table>
</div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;
const STORAGE_KEY = "mrt3_goose_gate4_eval_v1_" + (PAYLOAD.run_id || "default");

let state = {
  clipIdx: 0,
  roleIdx: 0,
  modelIdx: 0,
  mode: "mix",
  loop: true,
  blind: false,
  playing: false,
  ratings: {},
  notes: {}
};

try {
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  if (saved.ratings) state.ratings = saved.ratings;
  if (saved.notes) state.notes = saved.notes;
} catch (_) {}

// Deterministic blind aliases per session
const blindLabels = PAYLOAD.models.map((_, i) => "Candidate " + String.fromCharCode(65 + i));
const audioEl = new Audio();
audioEl.preload = "auto";
audioEl.loop = state.loop;

const clipSelect = document.getElementById("clipSelect");
const roleSelect = document.getElementById("roleSelect");
const modelButtons = document.getElementById("modelButtons");
const playBtn = document.getElementById("playBtn");
const loopBtn = document.getElementById("loopBtn");
const blindBtn = document.getElementById("blindBtn");
const seekBar = document.getElementById("seekBar");
const timeReadout = document.getElementById("timeReadout");
const durationBadge = document.getElementById("durationBadge");
const notesBox = document.getElementById("notesBox");
const matrixBody = document.getElementById("matrixBody");

document.getElementById("metaSubtitle").textContent =
  `${PAYLOAD.clips.length} clips · ${PAYLOAD.roles.length} roles · ${PAYLOAD.models.length} models · ` +
  `temp=${PAYLOAD.settings.temperature}, top_k=${PAYLOAD.settings.top_k}, ` +
  `CFG(style=${PAYLOAD.settings.cfg_musiccoca}, audio=${PAYLOAD.settings.cfg_audio}, role=${PAYLOAD.settings.cfg_role}), ` +
  `style_rvq=${PAYLOAD.settings.style_rvq_levels ?? 12}`;

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      ratings: state.ratings,
      notes: state.notes
    }));
  } catch (_) {}
}

function itemKey(clipId, role, modelSlug) {
  return `${clipId}||${role}||${modelSlug}`;
}

function currentEntry() {
  const clipId = PAYLOAD.clips[state.clipIdx];
  const role = PAYLOAD.roles[state.roleIdx];
  const model = PAYLOAD.models[state.modelIdx];
  return PAYLOAD.entries.find(
    e => e.clip_id === clipId && e.role === role && e.model_slug === model.slug
  );
}

function displayModelName(idx) {
  return state.blind ? blindLabels[idx] : PAYLOAD.models[idx].label;
}

function populateSelectors() {
  clipSelect.innerHTML = "";
  PAYLOAD.clips.forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = c;
    clipSelect.appendChild(opt);
  });
  roleSelect.innerHTML = "";
  PAYLOAD.roles.forEach((r, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = r;
    roleSelect.appendChild(opt);
  });
  clipSelect.value = state.clipIdx;
  roleSelect.value = state.roleIdx;
}

function renderModelButtons() {
  modelButtons.innerHTML = "";
  PAYLOAD.models.forEach((m, idx) => {
    const btn = document.createElement("button");
    btn.textContent = displayModelName(idx);
    if (idx === state.modelIdx) btn.classList.add("active");
    btn.onclick = () => switchModel(idx);
    modelButtons.appendChild(btn);
  });
}

function loadTrack(preserveTime) {
  const entry = currentEntry();
  if (!entry) return;
  const wasPlaying = !audioEl.paused;
  const prevTime = preserveTime ? audioEl.currentTime : 0;

  let src = entry.mix_wav_rel;
  if (state.mode === "accomp") src = entry.accomp_wav_rel;
  else if (state.mode === "guitar") src = entry.guitar_wav_rel;

  if (audioEl.getAttribute("data-src") !== src) {
    audioEl.setAttribute("data-src", src);
    audioEl.src = src;
    audioEl.onloadedmetadata = () => {
      seekBar.max = audioEl.duration || entry.duration_sec;
      if (preserveTime && prevTime < (audioEl.duration || Infinity)) {
        audioEl.currentTime = prevTime;
      }
      if (wasPlaying || state.playing) {
        audioEl.play().catch(() => {});
      }
      updateTimeReadout();
    };
  }
  durationBadge.textContent = entry.duration_sec.toFixed(1) + "s";
  syncRatingAndNotes();
  renderMatrix();
}

function switchModel(idx) {
  state.modelIdx = (idx + PAYLOAD.models.length) % PAYLOAD.models.length;
  renderModelButtons();
  loadTrack(true);
}

function setMode(mode) {
  state.mode = mode;
  document.getElementById("modeMix").classList.toggle("active", mode === "mix");
  document.getElementById("modeAccomp").classList.toggle("active", mode === "accomp");
  document.getElementById("modeGuitar").classList.toggle("active", mode === "guitar");
  loadTrack(true);
}

function togglePlay() {
  if (audioEl.paused) {
    state.playing = true;
    audioEl.play().catch(() => {});
  } else {
    state.playing = false;
    audioEl.pause();
  }
  updatePlayBtn();
}

function updatePlayBtn() {
  playBtn.textContent = audioEl.paused ? "Play" : "Pause";
}

function updateTimeReadout() {
  const cur = audioEl.currentTime || 0;
  const dur = audioEl.duration || (currentEntry() ? currentEntry().duration_sec : 0);
  seekBar.value = cur;
  timeReadout.textContent = `${cur.toFixed(2)}s / ${dur.toFixed(2)}s`;
}

function syncRatingAndNotes() {
  const entry = currentEntry();
  if (!entry) return;
  const key = itemKey(entry.clip_id, entry.role, entry.model_slug);
  const rating = state.ratings[key] || "";
  document.querySelectorAll("[data-rating]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.rating === rating);
  });
  notesBox.value = state.notes[key] || "";
}

function renderMatrix() {
  matrixBody.innerHTML = "";
  const cur = currentEntry();
  PAYLOAD.entries.forEach(e => {
    const tr = document.createElement("tr");
    const mIdx = PAYLOAD.models.findIndex(m => m.slug === e.model_slug);
    const key = itemKey(e.clip_id, e.role, e.model_slug);
    const isSel = cur && cur.clip_id === e.clip_id && cur.role === e.role && cur.model_slug === e.model_slug;
    if (isSel) tr.classList.add("selected");
    tr.innerHTML = `
      <td class="mono">${e.clip_id}</td>
      <td>${e.role}</td>
      <td>${displayModelName(mIdx)}</td>
      <td class="mono">${e.duration_sec.toFixed(1)}s</td>
      <td>${state.ratings[key] || "—"}</td>
      <td>${(state.notes[key] || "").slice(0, 60)}</td>
    `;
    tr.onclick = () => {
      state.clipIdx = PAYLOAD.clips.indexOf(e.clip_id);
      state.roleIdx = PAYLOAD.roles.indexOf(e.role);
      state.modelIdx = mIdx;
      clipSelect.value = state.clipIdx;
      roleSelect.value = state.roleIdx;
      renderModelButtons();
      loadTrack(false);
    };
    matrixBody.appendChild(tr);
  });
}

clipSelect.onchange = () => { state.clipIdx = Number(clipSelect.value); loadTrack(false); };
roleSelect.onchange = () => { state.roleIdx = Number(roleSelect.value); loadTrack(false); };
document.getElementById("modeMix").onclick = () => setMode("mix");
document.getElementById("modeAccomp").onclick = () => setMode("accomp");
document.getElementById("modeGuitar").onclick = () => setMode("guitar");
playBtn.onclick = togglePlay;
loopBtn.onclick = () => {
  state.loop = !state.loop;
  audioEl.loop = state.loop;
  loopBtn.textContent = "Loop: " + (state.loop ? "ON" : "OFF");
  loopBtn.classList.toggle("active", state.loop);
};
blindBtn.onclick = () => {
  state.blind = !state.blind;
  blindBtn.textContent = "Blind Mode: " + (state.blind ? "ON" : "OFF");
  blindBtn.classList.toggle("active", state.blind);
  renderModelButtons();
  renderMatrix();
};
seekBar.oninput = () => { audioEl.currentTime = Number(seekBar.value); updateTimeReadout(); };
audioEl.ontimeupdate = updateTimeReadout;
audioEl.onplay = updatePlayBtn;
audioEl.onpause = updatePlayBtn;

document.querySelectorAll("[data-rating]").forEach(btn => {
  btn.onclick = () => {
    const entry = currentEntry();
    if (!entry) return;
    const key = itemKey(entry.clip_id, entry.role, entry.model_slug);
    state.ratings[key] = state.ratings[key] === btn.dataset.rating ? "" : btn.dataset.rating;
    saveState();
    syncRatingAndNotes();
    renderMatrix();
  };
});

notesBox.oninput = () => {
  const entry = currentEntry();
  if (!entry) return;
  const key = itemKey(entry.clip_id, entry.role, entry.model_slug);
  state.notes[key] = notesBox.value;
  saveState();
  renderMatrix();
};

document.getElementById("exportBtn").onclick = () => {
  const out = {
    generated_at: new Date().toISOString(),
    models: PAYLOAD.models,
    decisions: PAYLOAD.entries.map(e => {
      const key = itemKey(e.clip_id, e.role, e.model_slug);
      return {
        clip_id: e.clip_id,
        role: e.role,
        model_label: e.model_label,
        mlxfn_name: e.mlxfn_name,
        rating: state.ratings[key] || null,
        notes: state.notes[key] || ""
      };
    })
  };
  const blob = new Blob([JSON.stringify(out, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "eval_decisions.json";
  a.click();
};

window.addEventListener("keydown", ev => {
  if (ev.target.tagName === "TEXTAREA" || ev.target.tagName === "SELECT") return;
  const k = ev.key.toLowerCase();
  if (ev.code === "Space") { ev.preventDefault(); togglePlay(); }
  else if (k === "l") loopBtn.click();
  else if (k === "1" || k === "m") setMode("mix");
  else if (k === "2" || k === "a") setMode("accomp");
  else if (k === "3" || k === "g") setMode("guitar");
  else if (ev.key === "ArrowRight") switchModel(state.modelIdx + 1);
  else if (ev.key === "ArrowLeft") switchModel(state.modelIdx - 1);
  else if (k === "j") {
    state.clipIdx = (state.clipIdx + 1) % PAYLOAD.clips.length;
    clipSelect.value = state.clipIdx;
    loadTrack(false);
  } else if (k === "k") {
    state.clipIdx = (state.clipIdx - 1 + PAYLOAD.clips.length) % PAYLOAD.clips.length;
    clipSelect.value = state.clipIdx;
    loadTrack(false);
  } else if (k === "b") blindBtn.click();
});

populateSelectors();
renderModelButtons();
loadTrack(false);
</script>
</body>
</html>
"""


def build_ab_eval_html(
    *,
    entries: Sequence[EvalClipResult],
    models: Sequence[EvalModelSpec],
    roles: Sequence[str],
    settings: EvalRenderSettings,
    out_html_path: Path,
    run_id: str | None = None,
) -> Path:
    """Write a self-contained zero-dependency local HTML A/B ear-eval player."""
    clips = list(dict.fromkeys(e.clip_id for e in entries))
    payload = {
        "run_id": run_id or slugify_name(out_html_path.parent.name),
        "clips": clips,
        "roles": list(roles),
        "models": [
            {"label": m.label, "slug": m.slug, "mlxfn_name": m.mlxfn_name} for m in models
        ],
        "settings": {
            "temperature": settings.temperature,
            "top_k": settings.top_k,
            "cfg_musiccoca": settings.cfg_musiccoca,
            "cfg_audio": settings.cfg_audio,
            "cfg_role": settings.cfg_role,
            "dad_alpha": settings.dad_alpha,
            "style_rvq_levels": settings.style_rvq_levels,
            "use_style_mapper": settings.use_style_mapper,
            "accomp_delay_frames": settings.accomp_delay_frames,
            "style_prompt": settings.style_prompt,
            "style_audio_path": (
                str(settings.style_audio_path) if settings.style_audio_path else None
            ),
        },
        "entries": [asdict(e) for e in entries],
    }
    html = _AB_EVAL_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload))
    out_html_path = Path(out_html_path)
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_html_path.with_suffix(".tmp.html")
    tmp_path.write_text(html, encoding="utf-8")
    os.replace(tmp_path, out_html_path)
    return out_html_path


def run_batch_eval(
    *,
    guitar_inputs: Sequence[Path],
    models: Sequence[EvalModelSpec],
    roles: Sequence[str],
    out_dir: Path,
    settings: EvalRenderSettings | None = None,
    renderer: EvalRendererProtocol | None = None,
    magenta_home: Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> tuple[list[EvalClipResult], Path | None]:
    """Batch-render held-out guitar clips across models & roles and emit HTML A/B player."""
    if not models:
        raise ValueError("run_batch_eval requires at least one EvalModelSpec.")
    if not roles:
        raise ValueError("run_batch_eval requires at least one role.")
    for r in roles:
        if r not in ROLE_NAMES:
            raise ValueError(f"Unknown role '{r}'. Expected one of {ROLE_NAMES}.")

    audio_files = discover_audio_files(guitar_inputs)
    if not audio_files:
        raise FileNotFoundError(
            f"No .wav/.flac guitar clips found under {list(guitar_inputs)}"
        )

    eff_settings = settings or EvalRenderSettings()
    out_dir = Path(out_dir)
    clips_dir = out_dir / "clips"

    if not dry_run and renderer is None:
        renderer = MlxfnA2ARenderer(magenta_home=magenta_home)

    # Deduplicate human-readable clip IDs safely across directories
    clip_items: list[tuple[str, Path]] = []
    seen_ids: set[str] = set()
    for p in audio_files:
        cid = slugify_name(p.stem)
        if cid in seen_ids:
            cid = slugify_name(f"{p.parent.name}__{p.stem}")
        seen_ids.add(cid)
        clip_items.append((cid, p))

    results: list[EvalClipResult] = []
    t_total = time.perf_counter()

    for clip_id, input_path in clip_items:
        guitar_wav_path = clips_dir / f"{clip_id}__guitar.wav"
        guitar_rel = f"clips/{guitar_wav_path.name}"

        guitar_audio: np.ndarray | None = None
        if not dry_run:
            guitar_audio, _ = read_audio_stereo_48k(input_path)
            if eff_settings.max_duration_sec is not None:
                max_samples = int(round(eff_settings.max_duration_sec * TARGET_SAMPLE_RATE))
                guitar_audio = np.ascontiguousarray(guitar_audio[:max_samples], dtype=np.float32)

        for model in models:
            for role in roles:
                role_slug = role.replace("+", "_")
                accomp_path = clips_dir / f"{clip_id}__{model.slug}__{role_slug}__accomp.wav"
                mix_path = clips_dir / f"{clip_id}__{model.slug}__{role_slug}__mix.wav"
                accomp_rel = f"clips/{accomp_path.name}"
                mix_rel = f"clips/{mix_path.name}"

                if dry_run:
                    logger.info(
                        "DRY-RUN eval clip=%s model=%s (%s) role=%s -> %s",
                        clip_id,
                        model.label,
                        model.mlxfn_name,
                        role,
                        mix_path,
                    )
                    results.append(
                        EvalClipResult(
                            clip_id=clip_id,
                            input_path=str(input_path),
                            model_label=model.label,
                            model_slug=model.slug,
                            mlxfn_name=model.mlxfn_name,
                            role=role,
                            status="dry_run",
                            guitar_wav_rel=guitar_rel,
                            accomp_wav_rel=accomp_rel,
                            mix_wav_rel=mix_rel,
                            duration_sec=0.0,
                            num_samples=0,
                            elapsed_sec=0.0,
                        )
                    )
                    continue

                if not overwrite:
                    ok, n_frames, _ = verify_stems_on_disk(
                        {
                            "guitar": guitar_wav_path,
                            "accomp": accomp_path,
                            "mix": mix_path,
                        },
                        expected_sr=TARGET_SAMPLE_RATE,
                    )
                    if ok:
                        dur = n_frames / float(TARGET_SAMPLE_RATE)
                        logger.info(
                            "SKIP existing eval render clip=%s model=%s role=%s (%.1fs)",
                            clip_id,
                            model.label,
                            role,
                            dur,
                        )
                        results.append(
                            EvalClipResult(
                                clip_id=clip_id,
                                input_path=str(input_path),
                                model_label=model.label,
                                model_slug=model.slug,
                                mlxfn_name=model.mlxfn_name,
                                role=role,
                                status="skipped",
                                guitar_wav_rel=guitar_rel,
                                accomp_wav_rel=accomp_rel,
                                mix_wav_rel=mix_rel,
                                duration_sec=round(dur, 3),
                                num_samples=n_frames,
                                elapsed_sec=0.0,
                            )
                        )
                        continue

                assert renderer is not None and guitar_audio is not None
                t0 = time.perf_counter()
                raw_accomp = renderer.render(
                    model,
                    guitar_audio,
                    role=role,
                    settings=eff_settings,
                )
                g_aligned, a_aligned, mix_audio = mix_guitar_and_accomp(
                    guitar_audio,
                    raw_accomp,
                    accomp_delay_frames=eff_settings.accomp_delay_frames,
                    guitar_gain=eff_settings.guitar_mix_gain,
                    accomp_gain=eff_settings.accomp_mix_gain,
                )

                # Write guitar reference once (matching aligned duration) and model outputs
                if overwrite or not guitar_wav_path.exists():
                    write_pcm_48k(guitar_wav_path, g_aligned, subtype="PCM_16")
                write_pcm_48k(accomp_path, a_aligned, subtype="PCM_16")
                write_pcm_48k(mix_path, mix_audio, subtype="PCM_16")

                elapsed = time.perf_counter() - t0
                num_samples = int(mix_audio.shape[0])
                dur_sec = num_samples / float(TARGET_SAMPLE_RATE)
                logger.info(
                    "RENDERED clip=%s | model=%s | role=%s | %.1fs in %.2fs (%.2fx RT)",
                    clip_id,
                    model.label,
                    role,
                    dur_sec,
                    elapsed,
                    dur_sec / max(elapsed, 1e-6),
                )
                results.append(
                    EvalClipResult(
                        clip_id=clip_id,
                        input_path=str(input_path),
                        model_label=model.label,
                        model_slug=model.slug,
                        mlxfn_name=model.mlxfn_name,
                        role=role,
                        status="rendered",
                        guitar_wav_rel=guitar_rel,
                        accomp_wav_rel=accomp_rel,
                        mix_wav_rel=mix_rel,
                        duration_sec=round(dur_sec, 3),
                        num_samples=num_samples,
                        elapsed_sec=round(elapsed, 3),
                    )
                )

    total_elapsed = time.perf_counter() - t_total
    logger.info(
        "Batch eval summary: total=%d (rendered=%d, skipped=%d, dry_run=%d) in %.2fs",
        len(results),
        sum(1 for r in results if r.status == "rendered"),
        sum(1 for r in results if r.status == "skipped"),
        sum(1 for r in results if r.status == "dry_run"),
        total_elapsed,
    )

    html_path: Path | None = None
    if not dry_run:
        html_path = build_ab_eval_html(
            entries=results,
            models=models,
            roles=roles,
            settings=eff_settings,
            out_html_path=out_dir / "index.html",
        )
        manifest_path = out_dir / "eval_manifest.json"
        tmp_manifest = manifest_path.with_suffix(".tmp.json")
        tmp_manifest.write_text(
            json.dumps(
                {
                    "elapsed_sec": round(total_elapsed, 3),
                    "models": [asdict(m) for m in models],
                    "roles": list(roles),
                    "entries": [asdict(r) for r in results],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_manifest, manifest_path)

    return results, html_path
