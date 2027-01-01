#!/usr/bin/env bash
# Pure 4-Piece Cotter 2026 3-Arm Training & Diagnostics Pipeline (Single A100 80 GB).
#
# Runs Gate 2 logit-parity verification first, then executes:
#   Arm 1 (cotter26_depth_r64_drop1): Exact unchanged Stage A+ Depth-only LoRA
#          (r=64, alpha=128, lr=5e-5, dad_alpha=1.0, (0,0,0) knobs, --dropout,
#           mb=2, grad_accum=4, window=1000, 2400 steps) on data/shards_cotter2026/.
#   Arm 2 (cotter26_depth_r64_drop0): Identical shards, seed=42, batching & LR,
#          ONLY --no-dropout (single-variable test of frozen-trunk dropout).
#   Diag  (fp32): diag_post_train.py + diag_position_bands.py on both arms across steps
#          400..2400, auto-merging BOTH best drop1 and best drop0 into copies of mrt3_base.
#   Arm 3 (combined_ben_cotter26_r64, auto-enabled when Stage A+ shards exist):
#          Trains unified 2022+2023+2026 adapter (3200 steps) using the winning dropout
#          setting from Arm 1 vs Arm 2 and locked combined holdouts
#          (configs/combined_ben_cotter26_holdouts.yaml).
#
# Usage:
#   bash scripts/cloud/run_cotter2026_train.sh --dry-run
#   bash scripts/cloud/run_cotter2026_train.sh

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
COTTER_SHARDS="data/shards_cotter2026"
COTTER_HOLDOUT="configs/cotter_2026_holdouts.yaml"
COMBINED_HOLDOUT="configs/combined_ben_cotter26_holdouts.yaml"
CKPT_ROOT="data/checkpoints/cotter2026"
EVAL_OUT="${CKPT_ROOT}/eval"
MAX_STEPS_PURE=2400
MAX_STEPS_COMBINED=3200
SKIP_COMBINED=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) BASE_CKPT="$2"; shift 2 ;;
    --shards-dir) COTTER_SHARDS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS_PURE="$2"; shift 2 ;;
    --max-steps-combined) MAX_STEPS_COMBINED="$2"; shift 2 ;;
    --skip-combined) SKIP_COMBINED=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: run_cotter2026_train.sh [--checkpoint PATH] [--shards-dir DIR] [--max-steps 2400] [--skip-combined] [--dry-run]"
      exit 0
      ;;
    *) echo "Error: unknown argument '$1'" >&2; exit 1 ;;
  esac
done

mkdir -p "${CKPT_ROOT}" "${EVAL_OUT}"

echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] COTTER 2026 3-ARM TRAINING PIPELINE"
echo "   base_ckpt=${BASE_CKPT}"
echo "   cotter_shards=${COTTER_SHARDS} (holdout=${COTTER_HOLDOUT})"
echo "   dry_run=${DRY_RUN}  skip_combined=${SKIP_COMBINED}"
echo "================================================================"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] 0. Gate 2 logit parity: .venv/bin/python scripts/verify_parity.py"
  echo "[DRY-RUN] 1. Arm 1 (drop1): depth_decoder r=64 a=128 --dropout steps=${MAX_STEPS_PURE} mb=2 ga=4"
  echo "[DRY-RUN] 2. Arm 2 (drop0): depth_decoder r=64 a=128 --no-dropout steps=${MAX_STEPS_PURE} mb=2 ga=4"
  echo "[DRY-RUN] 3. fp32 diag_post_train.py + diag_position_bands.py -> merge best drop1 & drop0"
  echo "[DRY-RUN] 4. Arm 3 (combined Ben+Cotter26): depth_decoder r=64 a=128 steps=${MAX_STEPS_COMBINED} (winning dropout)"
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
  local max_steps="$2"
  local holdout="$3"
  local shards_csv="$4"
  shift 4
  local out_dir="${CKPT_ROOT}/${arm_name}"
  local final_file
  final_file="$(printf "lora_step_%06d.safetensors" "${max_steps}")"
  if [[ -f "${out_dir}/checkpoints/${final_file}" ]]; then
    echo ">>> [SKIP] ${arm_name} already complete (${final_file})"
    return 0
  fi
  local resume_args=()
  if [[ -f "${out_dir}/checkpoints/lora_latest.safetensors" ]]; then
    echo ">>> [RESUME] ${arm_name} from ${out_dir}"
    resume_args=(--resume-from "${out_dir}")
  fi
  IFS=',' read -r -a shard_arr <<< "${shards_csv}"
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] TRAIN ARM: ${arm_name} (max_steps=${max_steps})"
  echo "================================================================"
  local t0
  t0="$(date +%s)"
  .venv/bin/mrt3-train \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${shard_arr[@]}" \
    --holdout-manifest "${holdout}" \
    --out-dir "${out_dir}" \
    --max-steps "${max_steps}" \
    "${COMMON_ARGS[@]}" \
    "${resume_args[@]}" \
    "$@"
  local t1
  t1="$(date +%s)"
  echo "    Finished ${arm_name} in $((t1 - t0))s."
}

# 1. Pure Cotter 2026 — Arm 1 (unchanged Stage A+ recipe: --dropout)
run_arm "cotter26_depth_r64_drop1" "${MAX_STEPS_PURE}" "${COTTER_HOLDOUT}" "${COTTER_SHARDS}" --dropout

# 2. Pure Cotter 2026 — Arm 2 (single-variable ablation: --no-dropout)
run_arm "cotter26_depth_r64_drop0" "${MAX_STEPS_PURE}" "${COTTER_HOLDOUT}" "${COTTER_SHARDS}" --no-dropout

# 3. fp32 Diagnostics across all checkpoints of both arms
ADAPTER_ARGS=()
for arm in cotter26_depth_r64_drop1 cotter26_depth_r64_drop0; do
  tag="${arm##*_}"
  for st in 400 800 1200 1600 2000 2400; do
    p="${CKPT_ROOT}/${arm}/checkpoints/$(printf 'lora_step_%06d.safetensors' "${st}")"
    if [[ -f "${p}" ]]; then
      ADAPTER_ARGS+=("${tag}_s${st}=${p}")
    fi
  done
done

if [[ ! -f "${EVAL_OUT}/diag_cotter26_pure.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] fp32 DIAG: drop1 vs drop0 on Cotter 2026 Holdout"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${COTTER_SHARDS}" \
    --holdout-manifest "${COTTER_HOLDOUT}" \
    --dtype float32 \
    --out-json "${EVAL_OUT}/diag_cotter26_pure.json" \
    --adapters "${ADAPTER_ARGS[@]}"
fi

# Select and merge best drop1 + best drop0, and determine winning dropout flag for Arm 3
WINNING_DROPOUT_FLAG="$(.venv/bin/python - "${BASE_CKPT}" "${EVAL_OUT}/diag_cotter26_pure.json" "${CKPT_ROOT}" "${EVAL_OUT}/best_pure_choice.json" <<'PY'
import json, sys
from pathlib import Path
from mrt3_goose.train.lora import load_lora_safetensors, merge_lora_to_safetensors

base_ckpt = Path(sys.argv[1])
diag = json.loads(Path(sys.argv[2]).read_text())
ckpt_root = Path(sys.argv[3])
choice_out = Path(sys.argv[4])

f4 = diag.get("finding4_input_listening", {})
f1 = diag.get("finding1_knob_kl", {})
best_by_arm = {}
for arm_tag, arm_dir in (("drop1", "cotter26_depth_r64_drop1"), ("drop0", "cotter26_depth_r64_drop0")):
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
    }

    merged_out = ckpt_root / f"merged_cotter26_{arm_tag}_s{step}.safetensors"
    if not merged_out.exists() and adapter_path.exists():
        lora_params, lora_cfg = load_lora_safetensors(adapter_path)
        merge_lora_to_safetensors(base_ckpt, lora_params, lora_cfg, merged_out)
    best_by_arm[arm_tag]["merged"] = str(merged_out)

d1 = best_by_arm["drop1"]["plain0_real_ce"]
d0 = best_by_arm["drop0"]["plain0_real_ce"]
winner = "drop0" if d0 < d1 else "drop1"
choice_out.write_text(json.dumps({"best_by_arm": best_by_arm, "winner": winner}, indent=2) + "\n")
print("--no-dropout" if winner == "drop0" else "--dropout")
PY
)"
echo "==> Pure Cotter 2026 winning dropout flag for Arm 3: ${WINNING_DROPOUT_FLAG}"

# Position-banded 1000-frame guitar-dependence check on best drop1 vs best drop0
if [[ ! -f "${EVAL_OUT}/diag_position_bands_cotter26.json" ]]; then
  BEST_D1="$(.venv/bin/python -c "import json; print(json.load(open('${EVAL_OUT}/best_pure_choice.json'))['best_by_arm']['drop1']['adapter'])")"
  BEST_D0="$(.venv/bin/python -c "import json; print(json.load(open('${EVAL_OUT}/best_pure_choice.json'))['best_by_arm']['drop0']['adapter'])")"
  .venv/bin/python scripts/diag_position_bands.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${COTTER_SHARDS}" \
    --holdout-manifest "${COTTER_HOLDOUT}" \
    --window-frames 1000 \
    --bands 0:50 50:250 250:500 500:1000 \
    --dad-alphas 1.0 \
    --dtype float32 \
    --out-json "${EVAL_OUT}/diag_position_bands_cotter26.json" \
    --adapters "cotter_drop1=${BEST_D1}" "cotter_drop0=${BEST_D0}"
fi

# 4. Arm 3: Combined Ben (Stage A+) + Pure 4-Piece Cotter 2026 (if Stage A+ shards uploaded)
if [[ "${SKIP_COMBINED}" -eq 0 && -d "data/shards_2022" && -d "data/shards_stageA" && -d "data/shards_stageA_plus" ]]; then
  COMBINED_SHARDS="data/shards_2022,data/shards_stageA,data/shards_stageA_plus,${COTTER_SHARDS}"
  run_arm "combined_ben_cotter26_r64" "${MAX_STEPS_COMBINED}" "${COMBINED_HOLDOUT}" "${COMBINED_SHARDS}" "${WINNING_DROPOUT_FLAG}"

  COMB_ADAPTER_ARGS=()
  for st in 1600 2000 2400 2800 3200; do
    p="${CKPT_ROOT}/combined_ben_cotter26_r64/checkpoints/$(printf 'lora_step_%06d.safetensors' "${st}")"
    if [[ -f "${p}" ]]; then
      COMB_ADAPTER_ARGS+=("comb_s${st}=${p}")
    fi
  done

  if [[ ! -f "${EVAL_OUT}/diag_combined_ben_cotter26.json" && "${#COMB_ADAPTER_ARGS[@]}" -gt 0 ]]; then
    echo ""
    echo "================================================================"
    echo " [$(date -u +%H:%M:%SZ)] fp32 DIAG: Arm 3 Combined Ben+Cotter26"
    echo "================================================================"
    .venv/bin/python scripts/diag_post_train.py \
      --checkpoint "${BASE_CKPT}" \
      --shards-dir data/shards_2022 data/shards_stageA data/shards_stageA_plus "${COTTER_SHARDS}" \
      --holdout-manifest "${COMBINED_HOLDOUT}" \
      --dtype float32 \
      --out-json "${EVAL_OUT}/diag_combined_ben_cotter26.json" \
      --adapters "${COMB_ADAPTER_ARGS[@]}"
  fi

  .venv/bin/python - "${BASE_CKPT}" "${EVAL_OUT}/diag_combined_ben_cotter26.json" "${CKPT_ROOT}" "${EVAL_OUT}/best_combined_choice.json" <<'PY'
import json, sys
from pathlib import Path
from mrt3_goose.train.lora import load_lora_safetensors, merge_lora_to_safetensors

base_ckpt = Path(sys.argv[1])
diag = json.loads(Path(sys.argv[2]).read_text())
ckpt_root = Path(sys.argv[3])
choice_out = Path(sys.argv[4])

f4 = diag.get("finding4_input_listening", {})
f1 = diag.get("finding1_knob_kl", {})
cands = []
for name, metrics in f4.items():
    if not name.startswith("comb_s"):
        continue
    p0 = metrics.get("plain0_real_ce")
    if p0 is None:
        continue
    step = int(name.split("_s")[1])
    cands.append((float(p0), step, name, metrics))
if not cands:
    raise RuntimeError(f"No Arm 3 combined metrics in {sys.argv[2]} (keys={sorted(f4.keys())})")
cands.sort(key=lambda x: x[0])
p0, step, name, best_m = cands[0]
adapter_path = ckpt_root / "combined_ben_cotter26_r64" / "checkpoints" / f"lora_step_{step:06d}.safetensors"
merged_out = ckpt_root / f"merged_combined_ben_cotter26_s{step}.safetensors"
if not merged_out.exists() and adapter_path.exists():
    lora_params, lora_cfg = load_lora_safetensors(adapter_path)
    merge_lora_to_safetensors(base_ckpt, lora_params, lora_cfg, merged_out)
rec = {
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
choice_out.write_text(json.dumps(rec, indent=2) + "\n")
print(f"Best Arm 3 combined: {name} plain0_real_ce={p0:.4f} -> {merged_out}")
PY
else
  echo ">>> [INFO] Skipping Arm 3 combined run (either --skip-combined or Stage A+ shards not present)."
fi

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] COTTER 2026 TRAINING & MERGE COMPLETE!"
ls -lh "${CKPT_ROOT}"/merged_*.safetensors 2>/dev/null || true
echo "================================================================"
