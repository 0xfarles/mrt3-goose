#!/usr/bin/env bash
# SSH + rsync workflow for Vast.ai / RunPod Linux CUDA boxes.
#
# Subcommands:
#   push           Sync repo code, configs, and compact data/shards/ to cloud GPU.
#   pull           Fetch ONLY compact LoRA adapters (lora_*.safetensors) + logs into data/checkpoints/.
#   push-audio     Upload lossless show FLACs/WAVs to remote data/raw_flac/ for cloud demixing.
#   pull-audit     Fetch ONLY the tiny worst-5s HTML bleed audit + qa_manifest.{json,csv} to Mac.
#   push-decisions Upload local audit_decisions.json back to remote data/qa/audit_decisions.json.
#   pull-shards    Fetch compact pre-tokenized .npz shards + shards_manifest.json back to Mac.
#
# Usage:
#   scripts/cloud/vast_sync.sh push <user@host> <port> [--remote-dir DIR] [--dry-run]
#   scripts/cloud/vast_sync.sh pull <user@host> <port> [run_name] [--remote-dir DIR] [--dry-run]
#   scripts/cloud/vast_sync.sh push-audio <user@host> <port> <local_audio_dir> [--remote-dir DIR] [--dry-run]
#   scripts/cloud/vast_sync.sh pull-audit <user@host> <port> [--remote-dir DIR] [--dry-run]
#   scripts/cloud/vast_sync.sh push-decisions <user@host> <port> [decisions_json] [--remote-dir DIR] [--dry-run]
#   scripts/cloud/vast_sync.sh pull-shards <user@host> <port> [--remote-dir DIR] [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  vast_sync.sh push <user@host> <port> [--remote-dir DIR] [--dry-run]
  vast_sync.sh pull <user@host> <port> [run_name] [--remote-dir DIR] [--dry-run]
  vast_sync.sh push-audio <user@host> <port> <local_audio_path> [--remote-dir DIR] [--dry-run]
  vast_sync.sh pull-audit <user@host> <port> [--remote-dir DIR] [--dry-run]
  vast_sync.sh push-decisions <user@host> <port> [decisions_json] [--remote-dir DIR] [--dry-run]
  vast_sync.sh pull-shards <user@host> <port> [--remote-dir DIR] [--dry-run]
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
EXTRA_ARG=""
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
      if [[ -z "$EXTRA_ARG" ]]; then
        EXTRA_ARG="$1"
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
      --exclude='data/archive_vast/' \
      --exclude='data/stageA_prep/' \
      --exclude='data/stageA_plus_prep/' \
      --exclude='data/raw_flac_stageA_staging/' \
      --exclude='data/a2a_prompts/' \
      --exclude='data/qa_batch1_audit/' \
      --exclude='data/prompt_index.sqlite' \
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
    if [[ -n "$EXTRA_ARG" ]]; then
      REMOTE_SRC="${HOST}:${REMOTE_DIR}/data/checkpoints/${EXTRA_ARG}/"
      LOCAL_DST="${REPO_ROOT}/data/checkpoints/${EXTRA_ARG}/"
    else
      REMOTE_SRC="${HOST}:${REMOTE_DIR}/data/checkpoints/"
      LOCAL_DST="${REPO_ROOT}/data/checkpoints/"
    fi

    echo "==> Pulling compact LoRA adapters & logs from ${REMOTE_SRC} -> ${LOCAL_DST}"
    mkdir -p "${LOCAL_DST}"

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

  push-audio)
    LOCAL_AUDIO="${EXTRA_ARG:-${REPO_ROOT}/audio}"
    if [[ ! -e "$LOCAL_AUDIO" ]]; then
      echo "Error: local audio path does not exist: ${LOCAL_AUDIO}" >&2
      exit 1
    fi
    echo "==> Uploading lossless FLAC/WAV audio from ${LOCAL_AUDIO} -> ${HOST}:${REMOTE_DIR}/data/raw_flac/"
    if [[ -z "$DRY_RUN_FLAG" ]]; then
      # shellcheck disable=SC2086
      $SSH_CMD "$HOST" "mkdir -p '${REMOTE_DIR}/data/raw_flac'"
    fi
    rsync -av --progress ${DRY_RUN_FLAG} \
      -e "${SSH_CMD}" \
      --exclude='heldout_eval/' \
      --include='*/' \
      --include='*.flac' \
      --include='*.FLAC' \
      --include='*.wav' \
      --include='*.WAV' \
      --exclude='.*' \
      --exclude='*' \
      --prune-empty-dirs \
      "${LOCAL_AUDIO}" "${HOST}:${REMOTE_DIR}/data/raw_flac/"
    echo "==> Audio upload complete."
    ;;

  pull-audit)
    LOCAL_QA="${REPO_ROOT}/data/qa_cloud"
    mkdir -p "${LOCAL_QA}"
    echo "==> Pulling compact worst-5s HTML bleed audit & QA manifests -> ${LOCAL_QA}"
    rsync -avz --progress ${DRY_RUN_FLAG} \
      -e "${SSH_CMD}" \
      --include='audit/***' \
      --include='qa_manifest.json' \
      --include='qa_manifest.csv' \
      --exclude='*' \
      "${HOST}:${REMOTE_DIR}/data/qa/" "${LOCAL_QA}/"
    echo "==> Audit pull complete. Open locally with: open ${LOCAL_QA}/audit/index.html"
    ;;

  push-decisions)
    LOCAL_DEC="${EXTRA_ARG:-${REPO_ROOT}/data/qa_cloud/audit_decisions.json}"
    if [[ ! -f "$LOCAL_DEC" ]]; then
      echo "Error: audit decisions JSON not found: ${LOCAL_DEC}" >&2
      exit 1
    fi
    echo "==> Pushing ${LOCAL_DEC} -> ${HOST}:${REMOTE_DIR}/data/qa/audit_decisions.json"
    if [[ -z "$DRY_RUN_FLAG" ]]; then
      # shellcheck disable=SC2086
      $SSH_CMD "$HOST" "mkdir -p '${REMOTE_DIR}/data/qa'"
    fi
    rsync -avz --progress ${DRY_RUN_FLAG} \
      -e "${SSH_CMD}" \
      "${LOCAL_DEC}" "${HOST}:${REMOTE_DIR}/data/qa/audit_decisions.json"
    ;;

  pull-shards)
    LOCAL_SHARDS="${REPO_ROOT}/data/shards"
    mkdir -p "${LOCAL_SHARDS}"
    echo "==> Pulling compact .npz token shards -> ${LOCAL_SHARDS}"
    rsync -avz --progress ${DRY_RUN_FLAG} \
      -e "${SSH_CMD}" \
      --include='*.npz' \
      --include='shards_manifest.json' \
      --exclude='*' \
      "${HOST}:${REMOTE_DIR}/data/shards/" "${LOCAL_SHARDS}/"
    echo "==> Shards pull complete ($(find "${LOCAL_SHARDS}" -maxdepth 1 -name '*.npz' | wc -l | tr -d ' ') shards)."
    ;;

  *)
    echo "Error: unknown action '${ACTION}'." >&2
    usage
    ;;
esac
