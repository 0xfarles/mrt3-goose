#!/usr/bin/env bash
# Idempotent Linux CUDA bootstrap for Vast.ai / RunPod GPU instances.
#
# Installs OS audio/build dependencies, uv, clones third_party/magenta-realtime,
# syncs `mrt-cuda` (plus optional `demix-cuda`), verifies JAX sees the CUDA GPU,
# and downloads `mrt3_base.safetensors` directly at datacenter bandwidth.
#
# Usage:
#   bash scripts/cloud/bootstrap_cuda.sh [--with-demix] [--skip-download] [--source hf|gcs] [--magenta-home DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

WITH_DEMIX=0
SKIP_DOWNLOAD=0
DOWNLOAD_SOURCE="${MAGENTA_RT_DOWNLOAD_SOURCE:-hf}"
if [[ -d "/workspace" && -w "/workspace" ]]; then
  MAGENTA_ASSET_ROOT="/workspace/magenta-rt-v3"
else
  MAGENTA_ASSET_ROOT="${HOME}/Documents/Magenta/magenta-rt-v3"
fi
MRT_REPO_URL="https://github.com/magenta/magenta-realtime.git"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-demix)
      WITH_DEMIX=1
      shift
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    --source)
      DOWNLOAD_SOURCE="$2"
      shift 2
      ;;
    --magenta-home)
      MAGENTA_ASSET_ROOT="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bootstrap_cuda.sh [--with-demix] [--skip-download] [--source hf|gcs] [--magenta-home DIR]"
      exit 0
      ;;
    *)
      echo "Error: unknown flag '$1'" >&2
      exit 1
      ;;
  esac
done

echo "==> [1/6] Checking system packages (git, tmux, ffmpeg, libsndfile1, rubberband-cli, rsync, curl)"
NEED_APT=0
for bin in git tmux ffmpeg rubberband rsync curl; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    NEED_APT=1
  fi
done
if [[ "$NEED_APT" -eq 1 ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    SUDO=""
    if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
      SUDO="sudo"
    fi
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq git tmux ffmpeg libsndfile1 rubberband-cli rsync curl
  else
    echo "Warning: apt-get unavailable; ensure git, tmux, ffmpeg, libsndfile1, rubberband-cli, rsync are installed." >&2
  fi
fi

echo "==> [2/6] Checking uv installation"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
uv --version

echo "==> [3/6] Ensuring third_party/magenta-realtime is cloned"
cd "${REPO_ROOT}"
mkdir -p third_party
if [[ ! -d "third_party/magenta-realtime/.git" ]]; then
  git clone --depth 1 "${MRT_REPO_URL}" third_party/magenta-realtime
else
  echo "    third_party/magenta-realtime already present."
fi

echo "==> [4/6] Installing Python dependencies via uv sync"
SYNC_EXTRAS=(--extra mrt-cuda)
if [[ "$WITH_DEMIX" -eq 1 ]]; then
  SYNC_EXTRAS+=(--extra demix-cuda)
fi
uv sync "${SYNC_EXTRAS[@]}"

echo "==> [5/6] Verifying JAX CUDA GPU visibility"
uv run python -c "
import jax
devices = jax.devices()
print('JAX version:', jax.__version__)
print('JAX devices:', devices)
assert any(d.platform == 'gpu' for d in devices), (
    f'Expected CUDA GPU device, got {devices}. Check NVIDIA driver / CUDA 12 runtime.'
)
"

CKPT_PATH="${MAGENTA_ASSET_ROOT}/checkpoints/mrt3_base.safetensors"
SS_ENC_PATH="${MAGENTA_ASSET_ROOT}/resources/spectrostream/encoder.safetensors"
if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
  echo "==> [6/6] Ensuring mrt3_base.safetensors + shared A2A codec resources exist in ${MAGENTA_ASSET_ROOT}"
  mkdir -p "${MAGENTA_ASSET_ROOT}"
  if [[ -f "${CKPT_PATH}" ]]; then
    echo "    Already downloaded: $(ls -lh "${CKPT_PATH}")"
  else
    uv run mrt checkpoints download mrt3_base --a2a \
      --source "${DOWNLOAD_SOURCE}" \
      --download-path "${MAGENTA_ASSET_ROOT}"
    echo "    Downloaded: $(ls -lh "${CKPT_PATH}")"
  fi
  if [[ -f "${SS_ENC_PATH}" ]]; then
    echo "    Codec resources already present: ${SS_ENC_PATH}"
  else
    uv run mrt models init --a2a \
      --source "${DOWNLOAD_SOURCE}" \
      --download-path "${MAGENTA_ASSET_ROOT}"
  fi
else
  echo "==> [6/6] Skipping asset downloads (--skip-download)"
fi

echo ""
echo "Bootstrap complete!"
echo "  Checkpoint : ${CKPT_PATH}"
echo "  Next step  : tmux new -s gate3 'bash scripts/cloud/run_gate3_overfit.sh --checkpoint ${CKPT_PATH}'"
