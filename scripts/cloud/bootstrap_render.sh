#!/usr/bin/env bash
# Prepare only this isolated render checkout on an already provisioned Linux GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
if [[ "${1:-}" == "--dry-run" ]]; then
  echo 'Check GPU, sync Python 3.12 with mrt-mlx and install MLX CUDA 13 in .venv'
  exit 0
fi
[[ "${1:-}" == "--install" && "$#" == 1 ]] || { echo 'Use --dry-run or --install'; exit 2; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  python3 -m pip install --disable-pip-version-check --target .uv-tool 'uv==0.14.0'
  export PATH="$PWD/.uv-tool/bin:$PATH"
fi
uv --version
uv sync --locked --python 3.12 --no-dev --extra mrt-mlx
uv pip install --python .venv/bin/python 'mlx[cuda13]==0.32.1'
uv pip freeze --python .venv/bin/python > environment.txt
.venv/bin/python -B - <<'PY'
import mlx.core as mx
from magenta_rt import MagentaRTA2AMlxfn
from mrt3_goose.experiments.mlx_driver import OfflineMlxDriver
if mx.default_device() != mx.gpu or (mx.ones((4,)) * 2).sum().item() != 8:
    raise RuntimeError("MLX GPU preflight failed")
print("MLX GPU ready", mx.default_device())
PY
