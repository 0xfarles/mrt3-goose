#!/usr/bin/env bash
# Production multi-show Goose LoRA training launcher for Vast.ai / RunPod CUDA GPUs.
#
# Uses configs/train_lora_default.yaml (40/30/15/15 energy balancing, track-level val split,
# live-knob CFG range sampling, k=6/k=12 MusicCoCa suffix masking, auto-resume on restart).
#
# Usage:
#   bash scripts/cloud/run_train_multi.sh [--out-dir DIR] [--shards-dir DIR] [--checkpoint PATH] [--fresh] [-- <extra mrt3-train flags>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

CKPT="${MRT3_CHECKPOINT:-}"
SHARDS_DIR="data/shards"
OUT_DIR="data/checkpoints/goose_lora_r16"
CONFIG="configs/train_lora_default.yaml"
FRESH=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CKPT="$2"; shift 2 ;;
    --shards-dir) SHARDS_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --fresh) FRESH=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)
      echo "Usage: run_train_multi.sh [--config YAML] [--checkpoint PATH] [--shards-dir DIR] [--out-dir DIR] [--fresh] [-- <extra mrt3-train args>]"
      exit 0
      ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$CKPT" ]]; then
  for cand in \
    "/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors" \
    "${HOME}/Documents/Magenta/magenta-rt-v3/checkpoints/mrt3_base.safetensors" \
    "${REPO_ROOT}/models/mrt3_base.safetensors"; do
    if [[ -f "$cand" ]]; then
      CKPT="$cand"
      break
    fi
  done
fi

if [[ -z "$CKPT" || ! -f "$CKPT" ]]; then
  echo "Error: mrt3_base.safetensors not found. Pass --checkpoint PATH or run bootstrap_cuda.sh first." >&2
  exit 1
fi

echo "================================================================"
echo " mrt3-goose Multi-Show LoRA Training"
echo "   Config     : ${CONFIG}"
echo "   Checkpoint : ${CKPT}"
echo "   Shards     : ${SHARDS_DIR}"
echo "   Output dir : ${OUT_DIR}"
RESUME_ARGS=()
if [[ "$FRESH" -eq 0 && -f "${OUT_DIR}/checkpoints/lora_latest.safetensors" ]]; then
  echo "   Resume     : auto-resuming from ${OUT_DIR}"
  RESUME_ARGS=(--resume-from "${OUT_DIR}")
fi
echo "================================================================"

uv run mrt3-train \
  --config "${CONFIG}" \
  --checkpoint "${CKPT}" \
  --shards-dir "${SHARDS_DIR}" \
  --out-dir "${OUT_DIR}" \
  "${RESUME_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "================================================================"
echo " Training complete! Pull compact LoRA adapters back to your Mac:"
echo "   scripts/cloud/vast_sync.sh pull <user@host> <port> $(basename "${OUT_DIR}")"
echo "================================================================"
