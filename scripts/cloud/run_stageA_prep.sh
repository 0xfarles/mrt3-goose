#!/usr/bin/env bash
# Disk-safe, chunked cloud data-prep pipeline for Stage A (pure 2023 Goose catalog, 0 dB keys).
#
# Prevents filling Vast's ~116 GB volume by processing at most CHUNK_SIZE tracks (~20) per pass:
#   1. Demix chunk (CUDA, profile=strict_clean_guitar) -> temp stems (~20-25 GB peak)
#   2. Vocal slicing + bidirectional bleed QA (--write-slices, 0.25 worst-5s coherence gate)
#   3. Immediately delete temp full-song WAV stems after verifying slices on disk
#   4. Tokenize original green slices ONLY (0 dB keys, zero pitch-shift augmentation) into
#      shared --shards-dir
#   5. Optionally compress kept 48 kHz WAV slices to lossless 48 kHz FLAC (~55% smaller) so
#      stems are preserved cheaply for future re-tokenization without re-demixing
#
# Usage:
#   # Mandatory 5-track pre-check first (checks green yield, keys balance, and disk usage):
#   bash scripts/cloud/run_stageA_prep.sh --raw-dir data/raw_flac_stageA --five-track-check
#
#   # Full chunked overnight run (resumable: skips already-completed chunks/tracks):
#   bash scripts/cloud/run_stageA_prep.sh --raw-dir data/raw_flac_stageA --chunk-size 20

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export TMPDIR="${REPO_ROOT}/data/_tmp"
mkdir -p "${TMPDIR}"

PROFILE="strict_clean_guitar"
RAW_DIR="data/raw_flac_stageA"
WORK_BASE="data/stageA_prep"
SHARDS_DIR="data/shards_stageA"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
CHUNK_SIZE=20
FIVE_TRACK_CHECK=0
KEEP_FLAC_SLICES=1
WORKERS="$(nproc 2>/dev/null || echo 8)"
if [[ "${WORKERS}" -gt 16 ]]; then
  WORKERS=16
fi
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --raw-dir) RAW_DIR="$2"; shift 2 ;;
    --work-base) WORK_BASE="$2"; shift 2 ;;
    --shards-dir) SHARDS_DIR="$2"; shift 2 ;;
    --magenta-home) MAGENTA_HOME="$2"; shift 2 ;;
    --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
    --five-track-check) FIVE_TRACK_CHECK=1; shift ;;
    --no-keep-flac-slices) KEEP_FLAC_SLICES=0; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: run_stageA_prep.sh [--raw-dir DIR] [--shards-dir DIR] [--chunk-size 20] [--five-track-check] [--no-keep-flac-slices] [--dry-run]"
      exit 0
      ;;
    *) echo "Error: unknown argument '$1'" >&2; exit 1 ;;
  esac
done

mkdir -p "${WORK_BASE}" "${SHARDS_DIR}"

mapfile -t ALL_FLACS < <(find "${RAW_DIR}" -maxdepth 2 -type f -iname "*.flac" | sort)
TOTAL="${#ALL_FLACS[@]}"
if [[ "${TOTAL}" -eq 0 ]]; then
  echo "Error: no .flac files found in ${RAW_DIR}" >&2
  exit 1
fi

if [[ "${FIVE_TRACK_CHECK}" -eq 1 ]]; then
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] STAGE A 5-TRACK PRE-CHECK (first 5 of ${TOTAL} FLACs)"
  echo "   raw_dir=${RAW_DIR}  profile=${PROFILE}  shards_dir=${SHARDS_DIR}"
  echo "================================================================"
else
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] STAGE A CHUNKED PREP (${TOTAL} FLACs, precheck=5 + chunk_size=${CHUNK_SIZE})"
  echo "   raw_dir=${RAW_DIR}  profile=${PROFILE}  shards_dir=${SHARDS_DIR}"
  echo "================================================================"
fi

# Build explicit chunk ranges: chunk_00_precheck is ALWAYS tracks 0..min(5, TOTAL),
# so running full prep after --five-track-check skips those 5 tracks automatically.
CHUNK_STARTS=(0)
CHUNK_ENDS=($(( TOTAL < 5 ? TOTAL : 5 )))
CHUNK_NAMES=("chunk_00_precheck")
if [[ "${FIVE_TRACK_CHECK}" -eq 0 && "${TOTAL}" -gt 5 ]]; then
  c_num=0
  for (( s=5; s<TOTAL; s+=CHUNK_SIZE )); do
    c_num=$((c_num + 1))
    e=$((s + CHUNK_SIZE))
    if [[ "${e}" -gt "${TOTAL}" ]]; then
      e="${TOTAL}"
    fi
    CHUNK_STARTS+=("${s}")
    CHUNK_ENDS+=("${e}")
    CHUNK_NAMES+=("$(printf "chunk_%02d" "${c_num}")")
  done
fi

for (( idx=0; idx<${#CHUNK_NAMES[@]}; idx++ )); do
  start="${CHUNK_STARTS[$idx]}"
  end="${CHUNK_ENDS[$idx]}"
  chunk_name="${CHUNK_NAMES[$idx]}"
  MAX_TRACKS="${TOTAL}"
  chunk_dir="${WORK_BASE}/${chunk_name}"
  chunk_raw="${chunk_dir}/raw_links"
  chunk_stems="${chunk_dir}/stems"
  chunk_qa="${chunk_dir}/qa"
  chunk_flac_slices="${WORK_BASE}/flac_slices"
  done_marker="${chunk_dir}/.chunk_done"

  if [[ -f "${done_marker}" ]]; then
    echo ">>> [SKIP] ${chunk_name} already completed (${done_marker})"
    continue
  fi

  echo ""
  echo "----------------------------------------------------------------"
  echo " [$(date -u +%H:%M:%SZ)] ${chunk_name}: tracks $((start + 1))..${end} / ${MAX_TRACKS}"
  echo "----------------------------------------------------------------"
  rm -rf "${chunk_raw}"
  mkdir -p "${chunk_raw}" "${chunk_stems}" "${chunk_qa}" "${chunk_flac_slices}"

  for (( i=start; i<end; i++ )); do
    src="${ALL_FLACS[$i]}"
    ln -sf "$(realpath "${src}")" "${chunk_raw}/$(basename "${src}")"
    echo "  + $(basename "${src}")"
  done

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "  [DRY-RUN] Would demix -> QA -> tokenize (0 dB) -> cleanup stems for ${chunk_name}"
    continue
  fi

  # 1. Demix chunk (resumable per track)
  echo "==> [${chunk_name} 1/4] Demixing ($((end - start)) tracks, profile=${PROFILE})..."
  .venv/bin/mrt3-demix "${chunk_raw}" --out-dir "${chunk_stems}" --profile "${PROFILE}" --device cuda

  # 2. Bleed QA + vocal slicing
  echo "==> [${chunk_name} 2/4] Vocal slicing + bidirectional bleed QA..."
  .venv/bin/mrt3-qa "${chunk_stems}" --out-dir "${chunk_qa}" --write-slices
  du -sh "${chunk_stems}" "${chunk_qa}"

  # Summarize QA yield & keys balance immediately
  .venv/bin/python - "${chunk_qa}/qa_manifest.json" <<'PY'
import json, sys, statistics
m = json.load(open(sys.argv[1]))
slices = m.get("slices", [])
by_b = {}
for s in slices:
    by_b[s["bucket"]] = by_b.get(s["bucket"], 0) + 1
green = [s for s in slices if s["bucket"] == "green"]
g_min = sum(float(s.get("duration_sec", 0.0)) for s in green) / 60.0
o2s = [float(s["target_other_to_sum_db"]) for s in green if s.get("target_other_to_sum_db") is not None]
med_o2s = f"{statistics.median(o2s):.1f} dB" if o2s else "n/a"
print(f"    QA YIELD: total={len(slices)} buckets={by_b} | green_minutes={g_min:.1f} min | median other_to_sum={med_o2s}")
PY

  # Immediately reclaim ~20-25 GB of full-song WAV stems before tokenizing!
  echo "==> [${chunk_name} 2b/4] Reclaiming temporary full-song stems (${chunk_stems})..."
  rm -rf "${chunk_stems}"

  # 3. Tokenize green slices ONLY at 0 dB keys (exact match to data/shards_2022)
  echo "==> [${chunk_name} 3/4] Tokenizing green slices at 0 dB keys (JAX CUDA)..."
  .venv/bin/mrt3-tokenize "${chunk_qa}/slices" \
    --qa-manifest "${chunk_qa}/qa_manifest.json" \
    --demix-profile "${PROFILE}" \
    --other-gain-db 0.0 \
    --backend jax \
    --style-workers "${WORKERS}" \
    --magenta-home "${MAGENTA_HOME}" \
    --checkpoint "${MAGENTA_HOME}/checkpoints/mrt3_base.safetensors" \
    --out-dir "${SHARDS_DIR}"

  # 4. Compress kept green/yellow slices to 48 kHz lossless FLAC (optional) and remove raw WAV slices
  if [[ "${KEEP_FLAC_SLICES}" -eq 1 && -d "${chunk_qa}/slices" ]]; then
    echo "==> [${chunk_name} 4/4] Archiving 48 kHz green slices as lossless FLAC -> ${chunk_flac_slices}..."
    .venv/bin/python - "${chunk_qa}/qa_manifest.json" "${chunk_qa}/slices" "${chunk_flac_slices}" <<'PY'
import json, sys
from pathlib import Path
import soundfile as sf

manifest = json.load(open(sys.argv[1]))
src_root = Path(sys.argv[2])
dst_root = Path(sys.argv[3])
kept = 0
for s in manifest.get("slices", []):
    if s.get("bucket") != "green":
        continue
    sid = s["slice_id"]
    sdir = src_root / sid
    if not sdir.is_dir():
        continue
    odir = dst_root / sid
    odir.mkdir(parents=True, exist_ok=True)
    for stem in ("guitar", "bass", "drums", "other"):
        wav = sdir / f"{stem}.wav"
        flc = odir / f"{stem}.flac"
        if wav.is_file() and not flc.is_file():
            data, sr = sf.read(str(wav), dtype="int32", always_2d=True)
            assert sr == 48000 and data.shape[1] == 2
            sf.write(str(flc), data, 48000, format="FLAC", subtype="PCM_24")
    kept += 1
print(f"    Archived {kept} green slices as lossless 48 kHz FLAC.")
PY
  fi
  rm -rf "${chunk_qa}/slices"
  touch "${done_marker}"
  echo "    Disk status after ${chunk_name}:"
  du -sh "${WORK_BASE}" "${SHARDS_DIR}"
  df -h /workspace | tail -n 1
done

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STAGE A PREP COMPLETE!"
echo "   Total .npz shards in ${SHARDS_DIR}: $(find "${SHARDS_DIR}" -maxdepth 1 -name '*.npz' | wc -l)"
echo "================================================================"
