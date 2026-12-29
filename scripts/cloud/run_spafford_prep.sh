#!/usr/bin/env bash
# Disk-safe, resumable, chunked cloud prep pipeline for Pure 4-Piece Spafford 2025-2026.
#
# Processes 31 curated lossless Bandcamp FLACs (data/raw_flac_spafford/, 13.25 raw hrs, 5.67 GB)
# using the ear-audited Phase 1 winning recipe (`strict_clean_guitar` + `qa_default.yaml`):
#   1. Demix chunk (CUDA, profile=strict_clean_guitar, soxr VHQ -> 48 kHz stereo parity asserted)
#   2. Vocal slicing + bidirectional bleed QA (--write-slices, configs/qa_default.yaml)
#   3. Immediately reclaim temporary full-song WAV stems after parity verification
#   4. Tokenize green slices at 0 dB keys (zero pitch-shift) into data/shards_spafford26/
#   5. Archive BOTH green AND yellow slices as lossless 48 kHz PCM_24 FLACs so future
#      window-level QA or prompt-roulette extraction never needs re-demixing.
#
# Usage:
#   # Mandatory 5-track pre-check first (verifies green yield, keys balance, disk):
#   bash scripts/cloud/run_spafford_prep.sh --raw-dir data/raw_flac_spafford --five-track-check
#
#   # Full chunked run (resumable: skips chunk_00_precheck and any completed chunks):
#   bash scripts/cloud/run_spafford_prep.sh --raw-dir data/raw_flac_spafford --chunk-size 10

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export TMPDIR="${REPO_ROOT}/data/_tmp"
# Prevent 128-thread OpenMP futex thrashing inside cgroup-capped Docker containers on Vast.ai
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
mkdir -p "${TMPDIR}"

PROFILE="strict_clean_guitar"
RAW_DIR="data/raw_flac_spafford"
WORK_BASE="data/spafford26_prep"
SHARDS_DIR="data/shards_spafford26"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
CHUNK_SIZE=10
DEMIX_JOBS=1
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
    --demix-jobs) DEMIX_JOBS="$2"; shift 2 ;;
    --five-track-check) FIVE_TRACK_CHECK=1; shift ;;
    --no-keep-flac-slices) KEEP_FLAC_SLICES=0; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: run_spafford_prep.sh [--raw-dir DIR] [--shards-dir DIR] [--chunk-size 10] [--demix-jobs 1] [--five-track-check] [--no-keep-flac-slices] [--dry-run]"
      exit 0
      ;;
    *) echo "Error: unknown argument '$1'" >&2; exit 1 ;;
  esac
done

mkdir -p "${WORK_BASE}" "${SHARDS_DIR}"

ALL_FLACS=()
while IFS= read -r line; do
  ALL_FLACS+=("${line}")
done < <(find "${RAW_DIR}" -maxdepth 1 -type f -iname "*.flac" | sort)
TOTAL="${#ALL_FLACS[@]}"
if [[ "${TOTAL}" -eq 0 ]]; then
  echo "Error: no .flac files found in ${RAW_DIR}" >&2
  exit 1
fi

if [[ "${FIVE_TRACK_CHECK}" -eq 1 ]]; then
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] SPAFFORD 2025-26 5-TRACK PRE-CHECK (first 5 of ${TOTAL} FLACs)"
  echo "   raw_dir=${RAW_DIR}  profile=${PROFILE}  shards_dir=${SHARDS_DIR}"
  echo "================================================================"
else
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] SPAFFORD 2025-26 CHUNKED PREP (${TOTAL} FLACs, precheck=5 + chunk_size=${CHUNK_SIZE})"
  echo "   raw_dir=${RAW_DIR}  profile=${PROFILE}  shards_dir=${SHARDS_DIR}"
  echo "================================================================"
fi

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
  chunk_dir="${WORK_BASE}/${chunk_name}"
  chunk_raw="${chunk_dir}/raw_links"
  chunk_stems="${chunk_dir}/stems"
  chunk_qa="${chunk_dir}/qa"
  chunk_flac_green="${WORK_BASE}/flac_slices"
  chunk_flac_yellow="${WORK_BASE}/flac_slices_yellow"
  done_marker="${chunk_dir}/.chunk_done"

  if [[ -f "${done_marker}" ]]; then
    echo ">>> [SKIP] ${chunk_name} already completed (${done_marker})"
    continue
  fi

  echo ""
  echo "----------------------------------------------------------------"
  echo " [$(date -u +%H:%M:%SZ)] ${chunk_name}: tracks $((start + 1))..${end} / ${TOTAL}"
  echo "----------------------------------------------------------------"
  rm -rf "${chunk_raw}"
  mkdir -p "${chunk_raw}" "${chunk_stems}" "${chunk_qa}" "${chunk_flac_green}" "${chunk_flac_yellow}"

  for (( i=start; i<end; i++ )); do
    src="${ALL_FLACS[$i]}"
    ln -sf "$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${src}")" "${chunk_raw}/$(basename "${src}")"
    echo "  + $(basename "${src}")"
  done

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "  [DRY-RUN] Would demix (${PROFILE}, jobs=${DEMIX_JOBS}) -> QA -> tokenize green (0 dB) -> archive green+yellow FLACs -> cleanup stems for ${chunk_name}"
    continue
  fi

  t_chunk_start="$(date +%s)"

  # 1. Demix chunk (resumable per track; soxr VHQ -> 48 kHz enforced in audio.py)
  echo "==> [${chunk_name} 1/4] Demixing ($((end - start)) tracks, profile=${PROFILE}, jobs=${DEMIX_JOBS})..."
  if [[ "${DEMIX_JOBS}" -gt 1 ]]; then
    # Each track resolves to its own unique <stems>/<track_id>/ and temp dir;
    # checkpoints are already cached on disk (read-only), keeping 4x A100 workers race-free.
    find "${chunk_raw}" -maxdepth 1 -type l -iname "*.flac" -print0 | sort -z | \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      xargs -0 -n 1 -P "${DEMIX_JOBS}" -I{} \
        .venv/bin/mrt3-demix "{}" --out-dir "${chunk_stems}" --profile "${PROFILE}" --device cuda
  else
    .venv/bin/mrt3-demix "${chunk_raw}" --out-dir "${chunk_stems}" --profile "${PROFILE}" --device cuda
  fi

  # 2. Vocal slicing + bidirectional bleed QA (verified Phase 1 qa_default.yaml rules)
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
yellow = [s for s in slices if s["bucket"] == "yellow"]
g_min = sum(float(s.get("duration_sec", 0.0)) for s in green) / 60.0
y_min = sum(float(s.get("duration_sec", 0.0)) for s in yellow) / 60.0
o2s = [float(s["target_other_to_sum_db"]) for s in green if s.get("target_other_to_sum_db") is not None]
med_o2s = f"{statistics.median(o2s):.1f} dB" if o2s else "n/a"
print(f"    QA YIELD: total={len(slices)} buckets={by_b} | green={g_min:.1f} min | yellow={y_min:.1f} min | median other_to_sum={med_o2s}")
PY

  # Reclaim temp full-song stems before tokenizing
  echo "==> [${chunk_name} 2b/4] Reclaiming temporary full-song stems (${chunk_stems})..."
  rm -rf "${chunk_stems}"

  # 3. Tokenize green slices ONLY at 0 dB keys (zero pitch shift)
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

  # 4. Archive BOTH green & yellow slices as 48 kHz lossless PCM_24 FLACs
  if [[ "${KEEP_FLAC_SLICES}" -eq 1 && -d "${chunk_qa}/slices" ]]; then
    echo "==> [${chunk_name} 4/4] Archiving green + yellow 48 kHz slices as lossless FLAC..."
    .venv/bin/python - "${chunk_qa}/qa_manifest.json" "${chunk_qa}/slices" "${chunk_flac_green}" "${chunk_flac_yellow}" <<'PY'
import json, sys
from pathlib import Path
import soundfile as sf

manifest = json.load(open(sys.argv[1]))
src_root = Path(sys.argv[2])
dst_green = Path(sys.argv[3])
dst_yellow = Path(sys.argv[4])
counts = {"green": 0, "yellow": 0}
for s in manifest.get("slices", []):
    bucket = s.get("bucket")
    if bucket not in counts:
        continue
    sid = s["slice_id"]
    sdir = src_root / sid
    if not sdir.is_dir():
        continue
    odir = (dst_green if bucket == "green" else dst_yellow) / sid
    odir.mkdir(parents=True, exist_ok=True)
    for stem in ("guitar", "bass", "drums", "other"):
        wav = sdir / f"{stem}.wav"
        flc = odir / f"{stem}.flac"
        if wav.is_file() and not flc.is_file():
            data, sr = sf.read(str(wav), dtype="int32", always_2d=True)
            assert sr == 48000 and data.shape[1] == 2
            sf.write(str(flc), data, 48000, format="FLAC", subtype="PCM_24")
    counts[bucket] += 1
print(f"    Archived 48 kHz lossless FLAC slices: green={counts['green']} yellow={counts['yellow']}")
PY
  fi
  rm -rf "${chunk_qa}/slices"
  touch "${done_marker}"
  t_chunk_end="$(date +%s)"
  echo "    Completed ${chunk_name} in $((t_chunk_end - t_chunk_start))s | Disk status:"
  du -sh "${WORK_BASE}" "${SHARDS_DIR}"
  df -h /workspace 2>/dev/null | tail -n 1 || df -h . | tail -n 1
done

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] SPAFFORD 2025-26 PREP COMPLETE!"
echo "   Total .npz shards in ${SHARDS_DIR}: $(find "${SHARDS_DIR}" -maxdepth 1 -name '*.npz' | wc -l)"
echo "================================================================"
