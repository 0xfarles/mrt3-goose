#!/usr/bin/env bash
# Standalone Pure 4-Piece Spafford 2025-2026 LoRA Training & Diagnostics (Single A100 80 GB).
#
# Runs Gate 2 logit-parity verification first, then trains a standalone `depth_decoder`
# LoRA directly on `mrt3_base.safetensors` using the validated Stage A+ / Cotter 2026
# recipe (r=64, alpha=128, lr=5e-5, dad_alpha=1.0, (0,0,0) plain knobs, window=1000,
# mb=2, grad_accum=4, 2400 steps) on `data/shards_spafford26/` with locked holdouts
# `configs/spafford_holdouts.yaml`.
#
# Dropout arm is selectable via `--dropout-mode drop1|drop0|both` (so once Cotter 2026
# settles --dropout vs --no-dropout, you only pay for the winning setting — or run both!).
#
# Usage:
#   bash scripts/cloud/run_spafford_train.sh --dry-run
#   bash scripts/cloud/run_spafford_train.sh --dropout-mode drop0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

BASE_CKPT="${MRT3_CHECKPOINT:-/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors}"
SPAFFORD_SHARDS="data/shards_spafford26"
SPAFFORD_HOLDOUT="configs/spafford_holdouts.yaml"
CKPT_ROOT="data/checkpoints/spafford26"
EVAL_OUT="${CKPT_ROOT}/eval"
MAX_STEPS=2400
DROPOUT_MODE="drop1"  # drop1 | drop0 | both
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) BASE_CKPT="$2"; shift 2 ;;
    --shards-dir) SPAFFORD_SHARDS="$2"; shift 2 ;;
    --holdout-manifest) SPAFFORD_HOLDOUT="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --dropout-mode) DROPOUT_MODE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: run_spafford_train.sh [--checkpoint PATH] [--shards-dir DIR] [--max-steps 2400] [--dropout-mode drop1|drop0|both] [--dry-run]"
      exit 0
      ;;
    *) echo "Error: unknown argument '$1'" >&2; exit 1 ;;
  esac
done

case "${DROPOUT_MODE}" in
  drop1|drop0|both) ;;
  *) echo "Error: --dropout-mode must be drop1, drop0, or both (got '${DROPOUT_MODE}')" >&2; exit 1 ;;
esac

mkdir -p "${CKPT_ROOT}" "${EVAL_OUT}"

echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] SPAFFORD 2025-26 STANDALONE TRAINING PIPELINE"
echo "   base_ckpt=${BASE_CKPT}"
echo "   shards=${SPAFFORD_SHARDS} (holdout=${SPAFFORD_HOLDOUT})"
echo "   dropout_mode=${DROPOUT_MODE}  max_steps=${MAX_STEPS}  dry_run=${DRY_RUN}"
echo "================================================================"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] 0. Gate 2 logit parity: .venv/bin/python scripts/verify_parity.py"
  if [[ "${DROPOUT_MODE}" == "drop1" || "${DROPOUT_MODE}" == "both" ]]; then
    echo "[DRY-RUN] 1. Arm drop1: depth_decoder r=64 a=128 --dropout steps=${MAX_STEPS} mb=2 ga=4"
  fi
  if [[ "${DROPOUT_MODE}" == "drop0" || "${DROPOUT_MODE}" == "both" ]]; then
    echo "[DRY-RUN] 2. Arm drop0: depth_decoder r=64 a=128 --no-dropout steps=${MAX_STEPS} mb=2 ga=4"
  fi
  echo "[DRY-RUN] 3. fp32 diag_post_train.py + diag_position_bands.py -> auto-merge best checkpoint(s) into ${CKPT_ROOT}"
  exit 0
fi

# 0. Mandatory Gate 2 Logit-Parity Check (AGENTS.md Section 6)
echo "==> [GATE 2] Verifying streaming vs. parallel teacher-forced logit parity (upstream $(git -C third_party/magenta-realtime rev-parse --short HEAD 2>/dev/null || echo unknown))..."
.venv/bin/python scripts/verify_parity.py
if [[ -f "${BASE_CKPT}" ]]; then
  echo "==> [GATE 2 FULL] Verifying 2.3B checkpoint logit parity against ${BASE_CKPT}..."
  .venv/bin/python scripts/verify_parity.py --checkpoint "${BASE_CKPT}"
fi

COMMON_ARGS=(
  --config configs/train_lora_default.yaml
  --target-scope depth_decoder
  --rank 64
  --alpha 128
  --lr 5e-5
  --seed 42
  --dad-alpha 1.0
  --eval-dad-alpha 1.0
  --cfg-plain
  --style-mask-prob 0.10
  --guitar-mask-prob 0.10
  --role-mask-prob 0.10
  --style-suffix-prob-k4 0.50
  --style-suffix-prob-k6 0.15
  --style-suffix-prob-k12 0.20
  --decoder-token-dropout 0.0
  --frozen-style-prob 0.0
  --max-shifted-prob 0.0
  --window-frames 1000
  --micro-batch-size 2
  --grad-accum-steps 4
  --save-every 400
  --eval-every 400
)

run_arm() {
  local arm_name="$1"
  shift 1
  local out_dir="${CKPT_ROOT}/${arm_name}"
  local final_file
  final_file="$(printf "lora_step_%06d.safetensors" "${MAX_STEPS}")"
  if [[ -f "${out_dir}/checkpoints/${final_file}" ]]; then
    echo ">>> [SKIP] ${arm_name} already complete (${final_file})"
    return 0
  fi
  local resume_args=()
  if [[ -f "${out_dir}/checkpoints/lora_latest.safetensors" ]]; then
    echo ">>> [RESUME] ${arm_name} from ${out_dir}"
    resume_args=(--resume-from "${out_dir}")
  fi
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] TRAIN ARM: ${arm_name} (max_steps=${MAX_STEPS})"
  echo "================================================================"
  local t0
  t0="$(date +%s)"
  .venv/bin/mrt3-train \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SPAFFORD_SHARDS}" \
    --holdout-manifest "${SPAFFORD_HOLDOUT}" \
    --out-dir "${out_dir}" \
    --max-steps "${MAX_STEPS}" \
    "${COMMON_ARGS[@]}" \
    "${resume_args[@]}" \
    "$@"
  local t1
  t1="$(date +%s)"
  echo "    Finished ${arm_name} in $((t1 - t0))s."
}

ARMS_RUN=()
if [[ "${DROPOUT_MODE}" == "drop1" || "${DROPOUT_MODE}" == "both" ]]; then
  run_arm "spafford26_depth_r64_drop1" --dropout
  ARMS_RUN+=("spafford26_depth_r64_drop1")
fi
if [[ "${DROPOUT_MODE}" == "drop0" || "${DROPOUT_MODE}" == "both" ]]; then
  run_arm "spafford26_depth_r64_drop0" --no-dropout
  ARMS_RUN+=("spafford26_depth_r64_drop0")
fi

# fp32 Diagnostics across saved checkpoints
ADAPTER_ARGS=()
for arm in "${ARMS_RUN[@]}"; do
  tag="${arm##*_}"
  for (( st=400; st<=MAX_STEPS; st+=400 )); do
    p="${CKPT_ROOT}/${arm}/checkpoints/$(printf 'lora_step_%06d.safetensors' "${st}")"
    if [[ -f "${p}" ]]; then
      ADAPTER_ARGS+=("${tag}_s${st}=${p}")
    fi
  done
done

DIAG_JSON="${EVAL_OUT}/diag_spafford26_${DROPOUT_MODE}.json"
if [[ ! -f "${DIAG_JSON}" && "${#ADAPTER_ARGS[@]}" -gt 0 ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] fp32 DIAG on Spafford 2025-26 Holdout"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SPAFFORD_SHARDS}" \
    --holdout-manifest "${SPAFFORD_HOLDOUT}" \
    --dtype float32 \
    --out-json "${DIAG_JSON}" \
    --adapters "${ADAPTER_ARGS[@]}"
fi

# Select and merge best checkpoint per active arm
CHOICE_JSON="${EVAL_OUT}/best_choice_${DROPOUT_MODE}.json"
.venv/bin/python - "${BASE_CKPT}" "${DIAG_JSON}" "${CKPT_ROOT}" "${CHOICE_JSON}" "${ARMS_RUN[@]}" <<'PY'
import json, sys
from pathlib import Path
from mrt3_goose.train.lora import load_lora_safetensors, merge_lora_to_safetensors

base_ckpt = Path(sys.argv[1])
diag = json.loads(Path(sys.argv[2]).read_text())
ckpt_root = Path(sys.argv[3])
choice_out = Path(sys.argv[4])
arms = sys.argv[5:]

f4 = diag.get("finding4_input_listening", {})
f1 = diag.get("finding1_knob_kl", {})
best_by_arm = {}

for arm_dir in arms:
    arm_tag = arm_dir.rsplit("_", 1)[-1]
    cands = []
    for name, metrics in f4.items():
        if not name.startswith(f"{arm_tag}_s"):
            continue
        p0 = metrics.get("plain0_real_ce")
        if p0 is None:
            p0 = metrics.get("holdout_a_unseen_titles_p0_ce")
        if p0 is None:
            continue
        step = int(name.split("_s")[1])
        cands.append((float(p0), step, name, metrics))
    if not cands:
        raise RuntimeError(
            f"No diagnostic metrics found for arm '{arm_tag}' in {sys.argv[2]} "
            f"(available keys: {sorted(f4.keys())})"
        )
    cands.sort(key=lambda x: x[0])
    p0, step, name, best_m = cands[0]
    adapter_path = ckpt_root / arm_dir / "checkpoints" / f"lora_step_{step:06d}.safetensors"
    merged_out = ckpt_root / f"merged_spafford26_{arm_tag}_s{step}.safetensors"
    if not merged_out.exists() and adapter_path.exists():
        lora_params, lora_cfg = load_lora_safetensors(adapter_path)
        merge_lora_to_safetensors(base_ckpt, lora_params, lora_cfg, merged_out)
    best_by_arm[arm_tag] = {
        "name": name,
        "step": step,
        "plain0_real_ce": p0,
        "holdout_a_p0_ce": best_m.get("holdout_a_unseen_titles_p0_ce"),
        "holdout_b_p0_ce": best_m.get("holdout_b_seen_titles_unseen_dates_p0_ce"),
        "guided_real_ce": best_m.get("guided_real_ce"),
        "guided_shuf_delta": best_m.get("guided_shuf_delta"),
        "aud_kl": (f1.get(name) or {}).get("in_audio_0.3_1.4"),
        "adapter": str(adapter_path),
        "merged": str(merged_out),
    }
    print(f"Best {arm_tag}: {name} plain0_real_ce={p0:.4f} -> {merged_out}")

winner = min(best_by_arm.keys(), key=lambda k: best_by_arm[k]["plain0_real_ce"])
choice_out.write_text(json.dumps({"best_by_arm": best_by_arm, "winner": winner}, indent=2) + "\n")
PY

# Position-banded 1000-frame guitar-dependence check on best adapter(s)
POS_JSON="${EVAL_OUT}/diag_position_bands_spafford26_${DROPOUT_MODE}.json"
if [[ ! -f "${POS_JSON}" ]]; then
  POS_ADAPTERS=()
  while IFS= read -r line; do
    POS_ADAPTERS+=("${line}")
  done < <(.venv/bin/python -c "import json; d=json.load(open('${CHOICE_JSON}'))['best_by_arm']; [print(f'spafford_{k}={v[\"adapter\"]}') for k,v in d.items()]")
  .venv/bin/python scripts/diag_position_bands.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SPAFFORD_SHARDS}" \
    --holdout-manifest "${SPAFFORD_HOLDOUT}" \
    --window-frames 1000 \
    --bands 0:50 50:250 250:500 500:1000 \
    --dad-alphas 1.0 \
    --dtype float32 \
    --out-json "${POS_JSON}" \
    --adapters "${POS_ADAPTERS[@]}"
fi

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] SPAFFORD 2025-26 TRAINING & MERGE COMPLETE!"
ls -lh "${CKPT_ROOT}"/merged_*.safetensors 2>/dev/null || true
echo "================================================================"
