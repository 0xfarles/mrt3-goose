#!/usr/bin/env bash
# End-to-end cloud GPU data-prep pipeline for multi-show Goose FLACs on Vast.ai / RunPod.
#
# Runs resumable stages:
#   1. Demix (CUDA): `mrt3-demix data/raw_flac --profile <profile> --device cuda`
#   2. Bidirectional Bleed QA: `mrt3-qa data/stems --out-dir data/qa`
#      (use --stop-after-qa to pull the tiny HTML worst-5s audit to your Mac before tokenizing!)
#   3. Locked ±1, ±2 semitone Rubber Band pitch augmentation (`mrt3-augment`)
#   4. Offline 25 Hz SpectroStream + MusicCoCa sharding on CUDA (`mrt3-tokenize --backend jax`)
#
# Usage:
#   bash scripts/cloud/run_cloud_prep.sh [--profile strict_clean_guitar] [--stop-after-qa] [--skip-demix] [--skip-qa] [--skip-augment] [--skip-tokenize] [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export TMPDIR="${REPO_ROOT}/data/_tmp"
mkdir -p "${TMPDIR}"

PROFILE="standard"
RAW_DIR="data/raw_flac"
STEMS_DIR="data/stems"
QA_DIR="data/qa"
AUG_DIR="data/slices_augmented"
SHARDS_DIR="data/shards"
DECISIONS_JSON=""
MAGENTA_HOME_ARG=""
STOP_AFTER_QA=0
SKIP_DEMIX=0
SKIP_QA=0
SKIP_AUGMENT=0
SKIP_TOKENIZE=0
CLEANUP_STEMS=0
CLEANUP_AUG=0
AUG_WORKERS="$(nproc 2>/dev/null || echo 8)"
if [[ "$AUG_WORKERS" -gt 16 ]]; then
  AUG_WORKERS=16
fi
DRY_RUN_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --raw-dir) RAW_DIR="$2"; shift 2 ;;
    --stems-dir) STEMS_DIR="$2"; shift 2 ;;
    --qa-dir) QA_DIR="$2"; shift 2 ;;
    --aug-dir) AUG_DIR="$2"; shift 2 ;;
    --shards-dir) SHARDS_DIR="$2"; shift 2 ;;
    --audit-decisions) DECISIONS_JSON="$2"; shift 2 ;;
    --magenta-home) MAGENTA_HOME_ARG="$2"; shift 2 ;;
    --stop-after-qa) STOP_AFTER_QA=1; shift ;;
    --skip-demix) SKIP_DEMIX=1; shift ;;
    --skip-qa) SKIP_QA=1; shift ;;
    --skip-augment) SKIP_AUGMENT=1; shift ;;
    --skip-tokenize) SKIP_TOKENIZE=1; shift ;;
    --cleanup-stems-after-qa) CLEANUP_STEMS=1; shift ;;
    --cleanup-aug-after-tokenize) CLEANUP_AUG=1; shift ;;
    --workers) AUG_WORKERS="$2"; shift 2 ;;
    --dry-run) DRY_RUN_FLAG="--dry-run"; shift ;;
    -h|--help)
      echo "Usage: run_cloud_prep.sh [--profile standard|strict|strict_clean_guitar] [--stop-after-qa] [--skip-demix] [--skip-qa] [--skip-augment] [--skip-tokenize] [--audit-decisions FILE] [--dry-run]"
      exit 0
      ;;
    *) echo "Error: unknown argument '$1'" >&2; exit 1 ;;
  esac
done

if [[ -z "$MAGENTA_HOME_ARG" ]]; then
  if [[ -d "/workspace/magenta-rt-v3" ]]; then
    MAGENTA_HOME_ARG="/workspace/magenta-rt-v3"
  else
    MAGENTA_HOME_ARG="${HOME}/Documents/Magenta/magenta-rt-v3"
  fi
fi

if [[ -z "$DECISIONS_JSON" && -f "${QA_DIR}/audit_decisions.json" ]]; then
  DECISIONS_JSON="${QA_DIR}/audit_decisions.json"
fi

DEC_ARGS=()
if [[ -n "$DECISIONS_JSON" && -f "$DECISIONS_JSON" ]]; then
  DEC_ARGS=(--audit-decisions "${DECISIONS_JSON}")
fi

if [[ "$SKIP_DEMIX" -eq 0 ]]; then
  echo "==> [1/4] Demixing ${RAW_DIR} (profile=${PROFILE}, device=cuda)..."
  uv run mrt3-demix "${RAW_DIR}" --out-dir "${STEMS_DIR}" --profile "${PROFILE}" --device cuda ${DRY_RUN_FLAG}
fi

if [[ "$SKIP_QA" -eq 0 ]]; then
  echo "==> [2/4] Running vocal slicing + bidirectional bleed QA (--write-slices)..."
  if [[ -n "$DRY_RUN_FLAG" ]]; then
    echo "    [DRY-RUN] Skipping mrt3-qa execution."
  else
    uv run mrt3-qa "${STEMS_DIR}" --out-dir "${QA_DIR}" --write-slices
    SLICE_COUNT="$(find "${QA_DIR}/slices" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')"
    MANIFEST_SLICES="$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(int(d.get('total_slices',0)))" "${QA_DIR}/qa_manifest.json" 2>/dev/null || echo 0)"
    if [[ ! -f "${QA_DIR}/qa_manifest.json" || "$SLICE_COUNT" -eq 0 || "$SLICE_COUNT" -lt "$MANIFEST_SLICES" ]]; then
      echo "Error: mrt3-qa slice count (${SLICE_COUNT}) does not match qa_manifest (${MANIFEST_SLICES})!" >&2
      exit 1
    fi
    echo "    Verified ${SLICE_COUNT} curated 48 kHz slices in ${QA_DIR}/slices (manifest=${MANIFEST_SLICES})."
    if [[ "$CLEANUP_STEMS" -eq 1 && "$STOP_AFTER_QA" -eq 0 ]]; then
      echo "    Cleaning up ${STEMS_DIR} to reclaim disk space (--cleanup-stems-after-qa)..."
      rm -rf "${STEMS_DIR}"
    fi
  fi
fi

if [[ "$STOP_AFTER_QA" -eq 1 ]]; then
  echo ""
  echo "Stopped after QA (--stop-after-qa). Pull the compact worst-5s HTML audit to your Mac:"
  echo "  scripts/cloud/vast_sync.sh pull-audit <user@host> <port>"
  echo "After reviewing and pushing audit_decisions.json, resume with:"
  echo "  bash scripts/cloud/run_cloud_prep.sh --skip-demix --skip-qa"
  exit 0
fi

if [[ "$SKIP_AUGMENT" -eq 0 ]]; then
  echo "==> [3/4] Running locked ±1, ±2 semitone Rubber Band pitch augmentation (workers=${AUG_WORKERS})..."
  uv run mrt3-augment "${QA_DIR}/slices" \
    --qa-manifest "${QA_DIR}/qa_manifest.json" \
    "${DEC_ARGS[@]}" \
    --workers "${AUG_WORKERS}" \
    --out-dir "${AUG_DIR}" \
    ${DRY_RUN_FLAG}
fi

if [[ "$SKIP_TOKENIZE" -eq 0 ]]; then
  echo "==> [4/4] Pre-tokenizing original green/kept slices (JAX CUDA, profile=${PROFILE}, style_workers=${AUG_WORKERS})..."
  uv run mrt3-tokenize "${QA_DIR}/slices" \
    --qa-manifest "${QA_DIR}/qa_manifest.json" \
    "${DEC_ARGS[@]}" \
    --demix-profile "${PROFILE}" \
    --backend jax \
    --style-workers "${AUG_WORKERS}" \
    --magenta-home "${MAGENTA_HOME_ARG}" \
    --checkpoint "${MAGENTA_HOME_ARG}/checkpoints/mrt3_base.safetensors" \
    --out-dir "${SHARDS_DIR}" \
    ${DRY_RUN_FLAG}

  if [[ -f "${AUG_DIR}/augment_manifest.json" ]]; then
    echo "==> [4b/4] Pre-tokenizing pitch-shifted slices (JAX CUDA, profile=${PROFILE}, style_workers=${AUG_WORKERS})..."
    uv run mrt3-tokenize "${AUG_DIR}" \
      --qa-manifest "${AUG_DIR}/augment_manifest.json" \
      "${DEC_ARGS[@]}" \
      --demix-profile "${PROFILE}" \
      --backend jax \
      --style-workers "${AUG_WORKERS}" \
      --magenta-home "${MAGENTA_HOME_ARG}" \
      --checkpoint "${MAGENTA_HOME_ARG}/checkpoints/mrt3_base.safetensors" \
      --out-dir "${SHARDS_DIR}" \
      ${DRY_RUN_FLAG}
  fi

  if [[ -z "$DRY_RUN_FLAG" && "$CLEANUP_AUG" -eq 1 && -f "${AUG_DIR}/augment_manifest.json" ]]; then
    MISSING_AUG="$(python3 -c "import json,pathlib,sys; m=json.load(open(sys.argv[1])); sd=pathlib.Path(sys.argv[2]); ids=[s['slice_id'] for s in m.get('slices',[]) if s.get('bucket')=='green']; print(sum(1 for i in ids if not (sd/f'{i}.npz').exists()))" "${AUG_DIR}/augment_manifest.json" "${SHARDS_DIR}" 2>/dev/null || echo 1)"
    if [[ "$MISSING_AUG" -eq 0 ]]; then
      echo "    Verified all augmented slices tokenized in ${SHARDS_DIR}; cleaning up ${AUG_DIR} (--cleanup-aug-after-tokenize)..."
      rm -rf "${AUG_DIR}"
    else
      echo "    WARNING: ${MISSING_AUG} augmented shards missing from ${SHARDS_DIR}; keeping ${AUG_DIR}." >&2
    fi
  fi
fi

echo "==> Cloud data prep complete! Shards in ${SHARDS_DIR}:"
find "${SHARDS_DIR}" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l | xargs -I{} echo "    {} .npz shards ready."
