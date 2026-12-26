#!/usr/bin/env bash
# End-to-end Gate 3 (1-track overfitting sanity check) runner for Vast.ai / RunPod CUDA GPUs.
#
# 1. Runs full-2.3B Gate 2 streaming-vs-parallel logit-parity check on `so_ready__s001.npz`.
# 2. Runs rank-16 temporal-decoder LoRA training with `configs/train_gate3_overfit.yaml`
#    (400 steps, ~3-5 min on L40S 48 GB / A100 80 GB, <$0.15 on Vast.ai).
# 3. Prints exact `vast_sync.sh pull` command to copy the ~45 MB LoRA adapters back to Mac.
#
# Usage:
#   bash scripts/cloud/run_gate3_overfit.sh [--checkpoint PATH] [--shard PATH] [--out-dir DIR] [--skip-parity] [-- <extra mrt3-train flags>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

CKPT="${MRT3_CHECKPOINT:-}"
SHARD=""
OUT_DIR="data/checkpoints/gate3_so_ready"
SKIP_PARITY=0
PARITY_FRAMES=60
EXTRA_TRAIN_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      CKPT="$2"
      shift 2
      ;;
    --shard)
      SHARD="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --parity-frames)
      PARITY_FRAMES="$2"
      shift 2
      ;;
    --skip-parity)
      SKIP_PARITY=1
      shift
      ;;
    --)
      shift
      EXTRA_TRAIN_ARGS+=("$@")
      break
      ;;
    -h|--help)
      echo "Usage: run_gate3_overfit.sh [--checkpoint PATH] [--shard PATH] [--out-dir DIR] [--parity-frames N] [--skip-parity] [-- <extra mrt3-train args>]"
      exit 0
      ;;
    *)
      EXTRA_TRAIN_ARGS+=("$1")
      shift
      ;;
  esac
done

# Auto-discover checkpoint if omitted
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

# Auto-discover so_ready__s001.npz shard if omitted
if [[ -z "$SHARD" ]]; then
  SHARD="$(find "${REPO_ROOT}/data/shards" -maxdepth 2 -name '*so_ready__s001.npz' | head -n 1 || true)"
fi

if [[ -z "$SHARD" || ! -f "$SHARD" ]]; then
  echo "Error: so_ready__s001.npz shard not found in data/shards/. Pass --shard PATH or run vast_sync.sh push first." >&2
  exit 1
fi

echo "================================================================"
echo " mrt3-goose Gate 3 — 1-Track Overfit Sanity Check"
echo "   Checkpoint : ${CKPT}"
echo "   Shard      : ${SHARD}"
echo "   Output dir : ${OUT_DIR}"
echo "================================================================"

if [[ "$SKIP_PARITY" -eq 0 ]]; then
  echo ""
  echo "==> [Gate 2 / Full 2.3B] Verifying streaming-vs-parallel logit parity (${PARITY_FRAMES} frames, IEEE float32)..."
  JAX_DEFAULT_MATMUL_PRECISION=highest uv run mrt3-verify-parity \
    --checkpoint "${CKPT}" \
    --shard "${SHARD}" \
    --frames "${PARITY_FRAMES}" \
    --dtype float32
else
  echo "==> Skipping full-2.3B Gate 2 parity check (--skip-parity)"
fi

echo ""
echo "==> [Gate 3] Running LoRA overfit training..."
uv run mrt3-train \
  --config configs/train_gate3_overfit.yaml \
  --checkpoint "${CKPT}" \
  --shards-dir "${SHARD}" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_TRAIN_ARGS[@]}"

echo ""
echo "================================================================"
echo " Gate 3 training complete! Saved LoRA adapters:"
ls -lh "${OUT_DIR}/checkpoints"/lora_*.safetensors 2>/dev/null || true
echo ""
echo " Pull back to your MacBook Pro M5 Pro with:"
echo "   scripts/cloud/vast_sync.sh pull <user@host> <port> $(basename "${OUT_DIR}")"
echo "================================================================"
