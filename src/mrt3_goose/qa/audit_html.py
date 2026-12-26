"""Zero-dependency local HTML worst-5s bleed audit player & clip extractor.

Extracts ONLY the single worst 5-second bleed window per slice (`other` + `guitar` as
48 kHz stereo PCM WAV) and renders a self-contained HTML/CSS/JS review UI that works
directly over `file://` (zero CDNs, zero CORS issues) with keyboard hotkeys:
  Space: Play/Pause | L: Loop | 1/O: Solo Other | 2/G: Solo Guitar | 3/B: Both
  K: Keep | R: Re-run stricter | D: Drop | J/Down: Next | U/Up: Prev
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from mrt3_goose.audio import TARGET_SAMPLE_RATE, enforce_sample_parity, write_pcm_48k
from mrt3_goose.qa.bleed import BleedReport, rank_bleed_reports


def extract_worst_5s_clips(
    report: BleedReport,
    guitar_slice: np.ndarray,
    other_slice: np.ndarray,
    clips_dir: Path,
    window_sec: float = 5.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[Path, Path]:
    """Extract and write the exact worst 5-second window for `other` and `guitar`."""
    assert sample_rate == TARGET_SAMPLE_RATE
    assert guitar_slice.shape == other_slice.shape

    n_samples = int(guitar_slice.shape[0])
    win_samples = min(n_samples, int(round(window_sec * sample_rate)))
    start = int(round(report.worst_5s_start_sec * sample_rate))
    start = max(0, min(start, n_samples - win_samples))
    end = start + win_samples

    aligned = enforce_sample_parity(
        {"guitar": guitar_slice[start:end], "other": other_slice[start:end]},
        target_samples=win_samples,
    )
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    other_path = clips_dir / f"{report.slice_id}_other.wav"
    guitar_path = clips_dir / f"{report.slice_id}_guitar.wav"
    write_pcm_48k(other_path, aligned["other"], subtype="PCM_16")
    write_pcm_48k(guitar_path, aligned["guitar"], subtype="PCM_16")
    return other_path, guitar_path


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>mrt3-goose — Bleed QA Worst-5s Audit Player</title>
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
  h1 { margin: 0; font-size: 19px; letter-spacing: 0.2px; }
  .subtitle { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; }
  button {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; font-weight: 500;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1d4ed8; border-color: #2563eb; }
  button.keep { border-color: var(--green); color: var(--green); }
  button.keep.active { background: var(--green); color: #0b1410; }
  button.rerun { border-color: var(--yellow); color: var(--yellow); }
  button.rerun.active { background: var(--yellow); color: #191506; }
  button.drop { border-color: var(--red); color: var(--red); }
  button.drop.active { background: var(--red); color: #fff; }
  button.solo.active { background: var(--accent); color: #09131f; border-color: var(--accent); }

  .summary-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .stat-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px;
  }
  .stat-label { color: var(--muted); font-size: 11px; text-transform: uppercase; }
  .stat-value { font-size: 18px; font-weight: 700; margin-top: 2px; }

  .player-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; margin-bottom: 16px;
  }
  .player-top {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  }
  .slice-title { font-size: 16px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, monospace; }
  .metrics-row {
    display: flex; flex-wrap: wrap; gap: 16px; margin: 10px 0 14px; color: var(--muted); font-size: 13px;
  }
  .metrics-row strong { color: var(--text); }
  .controls-row {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 12px;
  }
  .scrubber-wrap {
    display: flex; align-items: center; gap: 10px; margin-bottom: 12px;
  }
  input[type="range"] { accent-color: var(--accent); }
  #scrubber { flex: 1; }
  .vol-group { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
  .hotkeys {
    margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border);
    color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 12px;
  }
  kbd {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 4px;
    padding: 1px 5px; color: var(--text); font-family: ui-monospace, monospace; font-size: 11px;
  }

  .filters { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; align-items: center; }
  .filters label { color: var(--muted); font-size: 12px; margin-left: auto; display: flex; align-items: center; gap: 6px; }
  .pill {
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px;
    font-weight: 700; text-transform: uppercase;
  }
  .pill.green { background: rgba(46, 204, 113, 0.16); color: var(--green); }
  .pill.yellow { background: rgba(241, 196, 15, 0.16); color: var(--yellow); }
  .pill.red { background: rgba(231, 76, 60, 0.18); color: var(--red); }
  .pill.keep { background: rgba(46, 204, 113, 0.2); color: var(--green); }
  .pill.rerun_stricter { background: rgba(241, 196, 15, 0.2); color: var(--yellow); }
  .pill.drop { background: rgba(231, 76, 60, 0.22); color: var(--red); }
  .pill.pending { background: rgba(147, 160, 184, 0.14); color: var(--muted); }

  table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); font-size: 12.5px; }
  th { background: var(--panel-alt); color: var(--muted); font-weight: 600; }
  tr.selected { background: rgba(88, 166, 255, 0.14); }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: rgba(88, 166, 255, 0.08); }
  .mono { font-family: ui-monospace, SFMono-Regular, monospace; }
  .calibration-box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 14px; margin-bottom: 14px; font-size: 12.5px; color: var(--muted);
  }
  .calibration-box strong { color: var(--text); }
</style>
</head>
<body>
<header>
  <div>
    <h1>mrt3-goose — Worst-5s Bleed Ear-Audit Player</h1>
    <div class="subtitle">Zero-dependency local player &bull; Sorted worst bleed first &bull; Auto-saved to browser localStorage</div>
  </div>
  <div class="actions">
    <button id="btnExport" class="primary">Export Decisions JSON</button>
    <button id="btnImport">Import Decisions JSON</button>
    <button id="btnReset">Reset Decisions</button>
    <input id="fileImport" type="file" accept="application/json" style="display:none" />
  </div>
</header>

<div class="summary-grid" id="summaryGrid"></div>
<div class="calibration-box" id="calibrationBox">Mark slices with <strong>K</strong> (Keep), <strong>R</strong> (Re-run stricter), or <strong>D</strong> (Drop) to compute suggested calibrated thresholds.</div>

<section class="player-card">
  <div class="player-top">
    <div>
      <span class="slice-title" id="curTitle">No slices loaded</span>
      <span id="curBucket" style="margin-left:8px;"></span>
      <span id="curEnergy" style="margin-left:6px; color:var(--muted); font-size:12px;"></span>
    </div>
    <div class="actions">
      <button id="btnPrev">&larr; Prev (<kbd>U</kbd>)</button>
      <button id="btnNext">Next (<kbd>J</kbd>) &rarr;</button>
    </div>
  </div>

  <div class="metrics-row" id="curMetrics"></div>

  <div class="controls-row">
    <button id="btnPlay" class="primary">Play (<kbd>Space</kbd>)</button>
    <button id="btnLoop">Loop: ON (<kbd>L</kbd>)</button>
    <button id="btnSoloOther" class="solo active">Solo Other / Keys (<kbd>1</kbd>)</button>
    <button id="btnSoloGuitar" class="solo">Solo Guitar (<kbd>2</kbd>)</button>
    <button id="btnSoloBoth" class="solo">Both (<kbd>3</kbd>)</button>
    <span class="vol-group">Other Vol <input id="volOther" type="range" min="0" max="1" step="0.05" value="1" style="width:80px" /></span>
    <span class="vol-group">Guitar Vol <input id="volGuitar" type="range" min="0" max="1" step="0.05" value="0.8" style="width:80px" /></span>
  </div>

  <div class="scrubber-wrap">
    <span class="mono" id="timeCur">0.00s</span>
    <input id="scrubber" type="range" min="0" max="5" step="0.02" value="0" />
    <span class="mono" id="timeDur">5.00s</span>
  </div>

  <div class="controls-row">
    <button id="btnKeep" class="keep">Keep (<kbd>K</kbd>)</button>
    <button id="btnRerun" class="rerun">Re-run stricter (<kbd>R</kbd>)</button>
    <button id="btnDrop" class="drop">Drop (<kbd>D</kbd>)</button>
  </div>

  <div class="hotkeys">
    <span><kbd>Space</kbd> Play/Pause</span>
    <span><kbd>1</kbd>/<kbd>O</kbd> Solo Other</span>
    <span><kbd>2</kbd>/<kbd>G</kbd> Solo Guitar</span>
    <span><kbd>3</kbd>/<kbd>B</kbd> Both</span>
    <span><kbd>L</kbd> Loop</span>
    <span><kbd>K</kbd> Keep</span>
    <span><kbd>R</kbd> Re-run stricter</span>
    <span><kbd>D</kbd> Drop</span>
    <span><kbd>J</kbd>/<kbd>&darr;</kbd> Next</span>
    <span><kbd>U</kbd>/<kbd>&uarr;</kbd> Prev</span>
  </div>

  <audio id="audioOther" preload="auto"></audio>
  <audio id="audioGuitar" preload="auto"></audio>
</section>

<div class="filters">
  <button class="filter-btn active" data-filter="all">All</button>
  <button class="filter-btn" data-filter="red">Red</button>
  <button class="filter-btn" data-filter="yellow">Yellow</button>
  <button class="filter-btn" data-filter="green">Green</button>
  <button class="filter-btn" data-filter="pending">Undecided</button>
  <label><input type="checkbox" id="chkAutoAdvance" checked /> Auto-advance after decision</label>
</div>

<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Slice ID</th>
      <th>Bucket</th>
      <th>Energy</th>
      <th>Dir</th>
      <th>g&rarr;o Coh</th>
      <th>o&rarr;g Coh</th>
      <th>Leakage dBFS</th>
      <th>Worst 5s</th>
      <th>Slice Dur</th>
      <th>Decision</th>
    </tr>
  </thead>
  <tbody id="sliceTableBody"></tbody>
</table>

<script>
const AUDIT_DATA = __AUDIT_DATA_JSON__;
const STORAGE_KEY = "mrt3_goose_audit_decisions_" + AUDIT_DATA.dataset_id;

let decisions = {};
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) decisions = JSON.parse(saved);
} catch (e) { decisions = {}; }

let currentFilter = "all";
let visibleSlices = [];
let selectedSliceId = AUDIT_DATA.slices.length ? AUDIT_DATA.slices[0].slice_id : null;
let soloMode = "other"; // "other" | "guitar" | "both"
let isLooping = true;
let isPlaying = false;

const audioOther = document.getElementById("audioOther");
const audioGuitar = document.getElementById("audioGuitar");
const scrubber = document.getElementById("scrubber");
const volOther = document.getElementById("volOther");
const volGuitar = document.getElementById("volGuitar");

function saveLocal() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions)); } catch (e) {}
}

function getSliceById(id) {
  return AUDIT_DATA.slices.find(s => s.slice_id === id) || null;
}

function applySoloState() {
  audioOther.volume = parseFloat(volOther.value);
  audioGuitar.volume = parseFloat(volGuitar.value);
  audioOther.muted = (soloMode === "guitar");
  audioGuitar.muted = (soloMode === "other");
  document.getElementById("btnSoloOther").classList.toggle("active", soloMode === "other");
  document.getElementById("btnSoloGuitar").classList.toggle("active", soloMode === "guitar");
  document.getElementById("btnSoloBoth").classList.toggle("active", soloMode === "both");
}

function stopPlayback() {
  audioOther.pause();
  audioGuitar.pause();
  isPlaying = false;
  document.getElementById("btnPlay").innerHTML = 'Play (<kbd>Space</kbd>)';
}

function startPlayback() {
  const t = parseFloat(scrubber.value) || 0;
  audioOther.currentTime = t;
  audioGuitar.currentTime = t;
  applySoloState();
  Promise.all([audioOther.play(), audioGuitar.play()]).then(() => {
    isPlaying = true;
    document.getElementById("btnPlay").innerHTML = 'Pause (<kbd>Space</kbd>)';
  }).catch(() => {});
}

function togglePlayback() {
  if (isPlaying) stopPlayback(); else startPlayback();
}

function selectSlice(sliceId, autoplay = false) {
  stopPlayback();
  selectedSliceId = sliceId;
  const s = getSliceById(sliceId);
  if (!s) return;

  audioOther.src = s.other_clip;
  audioGuitar.src = s.guitar_clip;
  audioOther.loop = isLooping;
  audioGuitar.loop = isLooping;
  scrubber.value = 0;
  document.getElementById("timeCur").textContent = "0.00s";

  const revCoh = typeof s.reverse_stft_coherence === "number" ? s.reverse_stft_coherence : 0;
  const bleedDir = s.bleed_direction || "guitar->other";
  soloMode = (bleedDir === "other->guitar") ? "guitar" : "other";
  applySoloState();

  document.getElementById("curTitle").textContent = s.slice_id;
  document.getElementById("curBucket").innerHTML = `<span class="pill ${s.bucket}">${s.bucket}</span>`;
  document.getElementById("curEnergy").textContent = `[${s.energy_state} | ${bleedDir}]`;
  document.getElementById("curMetrics").innerHTML = `
    <span>g&rarr;o Coherence: <strong>${s.stft_coherence.toFixed(4)}</strong></span>
    <span>o&rarr;g Coherence (keys in guitar): <strong>${revCoh.toFixed(4)}</strong> (worst 5s: ${s.worst_5s_coherence.toFixed(4)})</span>
    <span>Silent Leakage RMS: <strong>${s.silent_leakage_dbfs.toFixed(1)} dBFS</strong> (rel guitar: ${s.leakage_to_guitar_db.toFixed(1)} dB)</span>
    <span>Window: <strong>${s.worst_5s_start_sec.toFixed(1)}s - ${s.worst_5s_end_sec.toFixed(1)}s</strong> (track ${s.start_sec.toFixed(1)}s - ${s.end_sec.toFixed(1)}s)</span>
  `;

  updateDecisionButtons();
  renderTable();
  if (autoplay) startPlayback();
}

function updateDecisionButtons() {
  const dec = selectedSliceId ? (decisions[selectedSliceId]?.decision || "") : "";
  document.getElementById("btnKeep").classList.toggle("active", dec === "keep");
  document.getElementById("btnRerun").classList.toggle("active", dec === "rerun_stricter");
  document.getElementById("btnDrop").classList.toggle("active", dec === "drop");
}

function setDecision(decision) {
  if (!selectedSliceId) return;
  const s = getSliceById(selectedSliceId);
  decisions[selectedSliceId] = {
    slice_id: selectedSliceId,
    track_id: s.track_id,
    bucket: s.bucket,
    energy_state: s.energy_state,
    stft_coherence: s.stft_coherence,
    silent_leakage_dbfs: s.silent_leakage_dbfs,
    decision: decision,
    decided_utc: new Date().toISOString(),
  };
  saveLocal();
  updateDecisionButtons();
  renderSummary();
  renderCalibration();
  renderTable();

  if (document.getElementById("chkAutoAdvance").checked) {
    stepSlice(1, isPlaying);
  }
}

function stepSlice(delta, keepPlaying = false) {
  if (!visibleSlices.length) return;
  let idx = visibleSlices.findIndex(s => s.slice_id === selectedSliceId);
  if (idx === -1) idx = 0;
  else idx = Math.max(0, Math.min(visibleSlices.length - 1, idx + delta));
  selectSlice(visibleSlices[idx].slice_id, keepPlaying);
}

function renderSummary() {
  const slices = AUDIT_DATA.slices;
  const total = slices.length;
  let kept = 0, rerun = 0, dropped = 0;
  for (const s of slices) {
    const d = decisions[s.slice_id]?.decision;
    if (d === "keep") kept++;
    else if (d === "rerun_stricter") rerun++;
    else if (d === "drop") dropped++;
  }
  const reviewed = kept + rerun + dropped;
  const bCounts = { green: 0, yellow: 0, red: 0 };
  for (const s of slices) bCounts[s.bucket] = (bCounts[s.bucket] || 0) + 1;

  document.getElementById("summaryGrid").innerHTML = `
    <div class="stat-card"><div class="stat-label">Progress</div><div class="stat-value">${reviewed} / ${total}</div></div>
    <div class="stat-card"><div class="stat-label">Buckets (G / Y / R)</div><div class="stat-value">${bCounts.green} / ${bCounts.yellow} / ${bCounts.red}</div></div>
    <div class="stat-card"><div class="stat-label">Keep</div><div class="stat-value" style="color:var(--green)">${kept}</div></div>
    <div class="stat-card"><div class="stat-label">Re-run Stricter</div><div class="stat-value" style="color:var(--yellow)">${rerun}</div></div>
    <div class="stat-card"><div class="stat-label">Drop</div><div class="stat-value" style="color:var(--red)">${dropped}</div></div>
  `;
}

function renderCalibration() {
  const keeps = [];
  const drops = [];
  for (const s of AUDIT_DATA.slices) {
    const d = decisions[s.slice_id]?.decision;
    if (d === "keep") keeps.push(s);
    else if (d === "drop") drops.push(s);
  }
  const box = document.getElementById("calibrationBox");
  if (!keeps.length && !drops.length) {
    box.innerHTML = 'Mark slices with <strong>K</strong> (Keep), <strong>R</strong> (Re-run stricter), or <strong>D</strong> (Drop) to compute suggested calibrated thresholds.';
    return;
  }
  const maxKeepCoh = keeps.length ? Math.max(...keeps.map(s => s.stft_coherence)) : null;
  const minDropCoh = drops.length ? Math.min(...drops.map(s => s.stft_coherence)) : null;
  const maxKeepLeak = keeps.length ? Math.max(...keeps.map(s => s.silent_leakage_dbfs)) : null;
  const minDropLeak = drops.length ? Math.min(...drops.map(s => s.silent_leakage_dbfs)) : null;

  const parts = [];
  if (maxKeepCoh !== null) parts.push(`Max Kept Coherence: <strong>${maxKeepCoh.toFixed(3)}</strong>`);
  if (minDropCoh !== null) parts.push(`Min Dropped Coherence: <strong>${minDropCoh.toFixed(3)}</strong>`);
  if (maxKeepLeak !== null) parts.push(`Max Kept Leakage: <strong>${maxKeepLeak.toFixed(1)} dBFS</strong>`);
  if (minDropLeak !== null) parts.push(`Min Dropped Leakage: <strong>${minDropLeak.toFixed(1)} dBFS</strong>`);
  box.innerHTML = "Calibration Guide &mdash; " + parts.join(" &bull; ");
}

function renderTable() {
  visibleSlices = AUDIT_DATA.slices.filter(s => {
    if (currentFilter === "all") return true;
    if (currentFilter === "pending") return !decisions[s.slice_id];
    return s.bucket === currentFilter;
  });

  const tbody = document.getElementById("sliceTableBody");
  tbody.innerHTML = visibleSlices.map((s, i) => {
    const dec = decisions[s.slice_id]?.decision || "pending";
    const decLabel = dec === "rerun_stricter" ? "re-run" : dec;
    const sel = s.slice_id === selectedSliceId ? "selected" : "";
    const revCoh = typeof s.reverse_stft_coherence === "number" ? s.reverse_stft_coherence : 0;
    const dirTag = (s.bleed_direction === "other->guitar") ? "o→g" : "g→o";
    return `<tr class="${sel}" data-id="${s.slice_id}">
      <td>${i + 1}</td>
      <td class="mono">${s.slice_id}</td>
      <td><span class="pill ${s.bucket}">${s.bucket}</span></td>
      <td>${s.energy_state}</td>
      <td class="mono">${dirTag}</td>
      <td class="mono">${s.stft_coherence.toFixed(4)}</td>
      <td class="mono">${revCoh.toFixed(4)}</td>
      <td class="mono">${s.silent_leakage_dbfs.toFixed(1)}</td>
      <td class="mono">${s.worst_5s_start_sec.toFixed(1)}s-${s.worst_5s_end_sec.toFixed(1)}s</td>
      <td class="mono">${s.duration_sec.toFixed(1)}s</td>
      <td><span class="pill ${dec}">${decLabel}</span></td>
    </tr>`;
  }).join("");

  tbody.querySelectorAll("tr").forEach(tr => {
    tr.addEventListener("click", () => selectSlice(tr.dataset.id, false));
  });
}

function exportDecisions() {
  const payload = {
    schema_version: 1,
    dataset_id: AUDIT_DATA.dataset_id,
    exported_utc: new Date().toISOString(),
    thresholds_used: AUDIT_DATA.thresholds,
    decisions: Object.values(decisions),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2) + "\\n"], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "audit_decisions.json";
  a.click();
  URL.revokeObjectURL(url);
}

audioOther.addEventListener("loadedmetadata", () => {
  const dur = audioOther.duration || 5.0;
  scrubber.max = dur.toFixed(2);
  document.getElementById("timeDur").textContent = dur.toFixed(2) + "s";
});
audioOther.addEventListener("timeupdate", () => {
  if (!isPlaying) return;
  scrubber.value = audioOther.currentTime;
  document.getElementById("timeCur").textContent = audioOther.currentTime.toFixed(2) + "s";
  if (Math.abs(audioOther.currentTime - audioGuitar.currentTime) > 0.06) {
    audioGuitar.currentTime = audioOther.currentTime;
  }
});
audioOther.addEventListener("ended", () => {
  if (!isLooping) stopPlayback();
});

scrubber.addEventListener("input", () => {
  const t = parseFloat(scrubber.value) || 0;
  audioOther.currentTime = t;
  audioGuitar.currentTime = t;
  document.getElementById("timeCur").textContent = t.toFixed(2) + "s";
});
volOther.addEventListener("input", applySoloState);
volGuitar.addEventListener("input", applySoloState);

document.getElementById("btnPlay").addEventListener("click", togglePlayback);
document.getElementById("btnLoop").addEventListener("click", () => {
  isLooping = !isLooping;
  audioOther.loop = isLooping;
  audioGuitar.loop = isLooping;
  document.getElementById("btnLoop").innerHTML = `Loop: ${isLooping ? "ON" : "OFF"} (<kbd>L</kbd>)`;
});
document.getElementById("btnSoloOther").addEventListener("click", () => { soloMode = "other"; applySoloState(); });
document.getElementById("btnSoloGuitar").addEventListener("click", () => { soloMode = "guitar"; applySoloState(); });
document.getElementById("btnSoloBoth").addEventListener("click", () => { soloMode = "both"; applySoloState(); });
document.getElementById("btnKeep").addEventListener("click", () => setDecision("keep"));
document.getElementById("btnRerun").addEventListener("click", () => setDecision("rerun_stricter"));
document.getElementById("btnDrop").addEventListener("click", () => setDecision("drop"));
document.getElementById("btnPrev").addEventListener("click", () => stepSlice(-1, false));
document.getElementById("btnNext").addEventListener("click", () => stepSlice(1, false));
document.getElementById("btnExport").addEventListener("click", exportDecisions);
document.getElementById("btnImport").addEventListener("click", () => document.getElementById("fileImport").click());
document.getElementById("fileImport").addEventListener("change", (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const parsed = JSON.parse(reader.result);
      const list = Array.isArray(parsed) ? parsed : (parsed.decisions || []);
      for (const item of list) {
        if (item && item.slice_id && item.decision) decisions[item.slice_id] = item;
      }
      saveLocal();
      renderSummary();
      renderCalibration();
      renderTable();
      updateDecisionButtons();
    } catch (e) { alert("Invalid decisions JSON: " + e.message); }
  };
  reader.readAsText(file);
});
document.getElementById("btnReset").addEventListener("click", () => {
  if (!confirm("Clear all saved audit decisions for this session?")) return;
  decisions = {};
  saveLocal();
  renderSummary();
  renderCalibration();
  renderTable();
  updateDecisionButtons();
});

document.querySelectorAll(".filter-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    currentFilter = btn.dataset.filter;
    document.querySelectorAll(".filter-btn").forEach(b => b.classList.toggle("active", b === btn));
    renderTable();
  });
});

document.addEventListener("keydown", (ev) => {
  if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
  const key = ev.key.toLowerCase();
  if (ev.code === "Space") { ev.preventDefault(); togglePlayback(); }
  else if (key === "1" || key === "o") { soloMode = "other"; applySoloState(); }
  else if (key === "2" || key === "g") { soloMode = "guitar"; applySoloState(); }
  else if (key === "3" || key === "b") { soloMode = "both"; applySoloState(); }
  else if (key === "l") { document.getElementById("btnLoop").click(); }
  else if (key === "k") { setDecision("keep"); }
  else if (key === "r") { setDecision("rerun_stricter"); }
  else if (key === "d") { setDecision("drop"); }
  else if (key === "j" || ev.key === "ArrowDown" || ev.key === "ArrowRight") { ev.preventDefault(); stepSlice(1, false); }
  else if (key === "u" || ev.key === "ArrowUp" || ev.key === "ArrowLeft") { ev.preventDefault(); stepSlice(-1, false); }
});

renderSummary();
renderCalibration();
renderTable();
if (selectedSliceId) selectSlice(selectedSliceId, false);
</script>
</body>
</html>
"""


def build_audit_html(
    reports: Sequence[BleedReport],
    audit_dir: Path,
    *,
    dataset_id: str,
    thresholds: Mapping[str, object],
    clips_subdir: str = "clips",
) -> Path:
    """Render the self-contained worst-5s HTML audit player into `<audit_dir>/index.html`."""
    ranked = rank_bleed_reports(reports)
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    slice_rows = []
    for rep in ranked:
        row = rep.to_dict()
        row["other_clip"] = f"{clips_subdir}/{rep.slice_id}_other.wav"
        row["guitar_clip"] = f"{clips_subdir}/{rep.slice_id}_guitar.wav"
        slice_rows.append(row)

    embedded = {
        "dataset_id": dataset_id,
        "thresholds": dict(thresholds),
        "slices": slice_rows,
    }
    safe_json = json.dumps(embedded, indent=2).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__AUDIT_DATA_JSON__", safe_json)

    index_path = audit_dir / "index.html"
    index_path.write_text(html, encoding="utf-8")
    return index_path
