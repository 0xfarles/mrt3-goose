#!/usr/bin/env bash
# SSH + rsync workflow for Vast.ai / RunPod Linux CUDA boxes.
#
# Keeps raw WAV/FLAC stems off the wire:
#   - `push` syncs repo code, configs, and compact data/shards/ (~2.4 MB..115 MB).
#   - `pull` fetches ONLY compact LoRA adapters (lora_*.safetensors, ~23-45 MB each)
#     and training logs (metrics.jsonl, train_state.json) into local data/checkpoints/.
#
# Usage:
#   scripts/cloud/vast_sync.sh push root@ssh4.vast.ai 12345 [--remote-dir /workspace/mrt3-goose] [--dry-run]
#   scripts/cloud/vast_sync.sh pull root@ssh4.vast.ai 12345 [run_name] [--remote-dir /workspace/mrt3-goose] [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  vast_sync.sh push <user@host> <port> [--remote-dir DIR] [--dry-run]
  vast_sync.sh pull <user@host> <port> [run_name] [--remote-dir DIR] [--dry-run]

Examples:
  scripts/cloud/vast_sync.sh push root@ssh5.vast.ai 24182
  scripts/cloud/vast_sync.sh pull root@ssh5.vast.ai 24182 gate3_so_ready
  scripts/cloud/vast_sync.sh push root@ssh5.vast.ai 24182 --dry-run
EOF
  exit 1
}

if [[ $# -lt 3 ]]; then
  usage
fi

ACTION="$1"
HOST="$2"
PORT="$3"
shift 3

REMOTE_DIR="/workspace/mrt3-goose"
RUN_NAME=""
DRY_RUN_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remote-dir)
      REMOTE_DIR="$2"
      shift 2
      ;;
    --dry-run|-n)
      DRY_RUN_FLAG="--dry-run"
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      if [[ "$ACTION" == "pull" && -z "$RUN_NAME" ]]; then
        RUN_NAME="$1"
        shift
      else
        echo "Error: unexpected argument '$1'" >&2
        usage
      fi
      ;;
  esac
done

SSH_CMD="ssh -p ${PORT} -o StrictHostKeyChecking=accept-new"

case "$ACTION" in
  push)
    echo "==> Pushing mrt3-goose code + compact data/shards/ to ${HOST}:${REMOTE_DIR} (port ${PORT})"
    if [[ -z "$DRY_RUN_FLAG" ]]; then
      # shellcheck disable=SC2086
      $SSH_CMD "$HOST" "mkdir -p '${REMOTE_DIR}/data/shards'"
    fi

    rsync -avz --progress ${DRY_RUN_FLAG} \
      -e "${SSH_CMD}" \
      --exclude='.git/' \
      --exclude='.venv/' \
      --exclude='third_party/' \
      --exclude='models/' \
      --exclude='audio/' \
      --exclude='audit/' \
      --exclude='data/raw_flac/' \
      --exclude='data/stems/' \
      --exclude='data/qa/' \
      --exclude='data/slices_augmented/' \
      --exclude='data/checkpoints/' \
      --exclude='data/eval/' \
      --exclude='*.wav' \
      --exclude='*.flac' \
      --exclude='*.mp3' \
      --exclude='*.mlxfn' \
      --exclude='*.safetensors' \
      --exclude='*.ckpt' \
      --exclude='*.onnx' \
      --exclude='*.pth' \
      --exclude='__pycache__/' \
      --exclude='.pytest_cache/' \
      --exclude='.ruff_cache/' \
      --exclude='.DS_Store' \
      "${REPO_ROOT}/" "${HOST}:${REMOTE_DIR}/"

    echo "==> Push complete. Next on cloud GPU:"
    echo "    ssh -p ${PORT} ${HOST} 'cd ${REMOTE_DIR} && bash scripts/cloud/bootstrap_cuda.sh'"
    ;;

  pull)
    if [[ -n "$RUN_NAME" ]]; then
      REMOTE_SRC="${HOST}:${REMOTE_DIR}/data/checkpoints/${RUN_NAME}/"
      LOCAL_DST="${REPO_ROOT}/data/checkpoints/${RUN_NAME}/"
    else
      REMOTE_SRC="${HOST}:${REMOTE_DIR}/data/checkpoints/"
      LOCAL_DST="${REPO_ROOT}/data/checkpoints/"
    fi

    echo "==> Pulling compact LoRA adapters & logs from ${REMOTE_SRC} -> ${LOCAL_DST}"
    mkdir -p "${LOCAL_DST}"

    # Pull only compact LoRA adapters (lora_*.safetensors) + JSON/JSONL/YAML logs.
    # Strictly excludes AdamW optimizer states (opt_state_*.npz) and full 9 GB checkpoints.
    rsync -avz --progress ${DRY_RUN_FLAG} \
      -e "${SSH_CMD}" \
      --include='*/' \
      --include='lora_*.safetensors' \
      --include='*.json' \
      --include='*.jsonl' \
      --include='*.yaml' \
      --exclude='opt_state_*.npz' \
      --exclude='*.tmp*' \
      --exclude='*' \
      "${REMOTE_SRC}" "${LOCAL_DST}"

    echo "==> Pull complete. Local artifacts in ${LOCAL_DST}:"
    find "${LOCAL_DST}" -maxdepth 3 -type f 2>/dev/null | sort || true
    ;;

  *)
    echo "Error: unknown action '${ACTION}'. Expected 'push' or 'pull'." >&2
    usage
    ;;
esac
