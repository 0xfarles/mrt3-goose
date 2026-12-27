#!/usr/bin/env bash
# Stage A (2022 + pure-2023 Ben Atkind era, 59 tracks / 4.84 hrs clean audio) LoRA training & eval.
#
# Uses locked explicit two-way holdouts (`configs/stageA_holdouts.yaml`):
#   - Legacy 2022 Val (2 tracks): 2022 Creatures, 2022 Empress
#   - Holdout A (5 unseen 2023 titles & unseen shows): Elizabeth, Jive Lee, So Ready, Creatures, Butter Rum
#   - Holdout B (7 unseen 2023 dates of 2022 train titles): Drive, Rockdale, All I Need, Arrow, Madhuvan, Arcadia, Factory Fiction
#
# Pipeline (~35-45 min total on A100 80GB, fully resumable):
#   Phase 1: Stage 1 depth_decoder (r32/a64, lr=5e-5, dad_alpha=1.0, cfg-plain, k4=0.50)
#     - stageA_depth_s42        (seed 42, 1600 steps, save every 200)
#     - stageA_depth_frozen_s42 (seed 42, 1000 steps, --frozen-style-prob 0.85 ablation)
#     - stageA_depth_s1337      (seed 1337, 1000 steps, 2nd seed check)
#     -> fp32 diag_post_train.py (Holdout A vs Holdout B, in_audio 0.3-1.6 KL, g_shuf, s_swap)
#     -> Merge best Stage 1 checkpoint (lowest Holdout A p0_ce) to merged_stage1_best.safetensors
#   Phase 2: Stage 2 sequential temporal_ffn on merged_stage1_best.safetensors
#     - stageA_seq_tempffn_c00  (corrupt=0.00, r16/a32, lr=3e-5, steps 100..500)
#     - stageA_seq_tempffn_c15  (corrupt=0.15, r16/a32, lr=3e-5, steps 100..500)
#     -> fp32 diag_post_train.py --strengths 0.25 0.50 0.75
#   Phase 3: Multi-seed (42, 1337) Gate 4 MusicCoCa G2/G3 + calibrated [REF] + solo roles WAVs
#     - Stage 1 comparison (mrt3_base vs stageA_depth_best vs stageA_depth_frozen vs 2022 arm4_s600)
#     - Stage 2 strength sweep (0.25 / 0.50 / 0.75) directly testing bar: drone-free strength >= 0.50!

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

BASE_CKPT="${MRT3_CHECKPOINT:-/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors}"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
HOLDOUT_MANIFEST="configs/stageA_holdouts.yaml"
SHARDS_DIRS=(data/shards_2022 data/shards_stageA)
CKPT_ROOT="data/checkpoints/stageA"
EVAL_OUT="data/checkpoints/stageA/eval"
mkdir -p "${CKPT_ROOT}" "${EVAL_OUT}"

COMMON_TRAIN_ARGS=(
  --config configs/train_lora_default.yaml
  --shards-dir "${SHARDS_DIRS[@]}"
  --holdout-manifest "${HOLDOUT_MANIFEST}"
  --dad-alpha 1.0
  --eval-dad-alpha 1.0
  --dropout
  --cfg-plain
  --style-mask-prob 0.10
  --guitar-mask-prob 0.10
  --role-mask-prob 0.10
  --style-suffix-prob-k4 0.50
  --style-suffix-prob-k6 0.30
  --style-suffix-prob-k12 0.20
  --max-shifted-prob 0.0
  --window-frames 1000
)

run_train_if_missing() {
  local name="$1"
  local ckpt="$2"
  local final_file="$3"
  shift 3
  local out_dir="${CKPT_ROOT}/${name}"
  if [[ -f "${out_dir}/checkpoints/${final_file}" ]]; then
    echo ">>> [SKIP] ${name} already complete (${out_dir}/checkpoints/${final_file})"
    return 0
  fi
  local resume_args=()
  if [[ -f "${out_dir}/checkpoints/lora_latest.safetensors" ]]; then
    echo ">>> [RESUME] ${name} from ${out_dir}"
    resume_args=(--resume-from "${out_dir}")
  fi
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] TRAIN: ${name}"
  echo "   base=${ckpt}"
  echo "================================================================"
  .venv/bin/mrt3-train \
    --checkpoint "${ckpt}" \
    --out-dir "${out_dir}" \
    "${COMMON_TRAIN_ARGS[@]}" \
    "${resume_args[@]}" \
    "$@"
}

# ==============================================================================
# PHASE 1: Stage 1 depth_decoder (seed 42 1600 steps, frozen-style ablation, seed 1337)
# ==============================================================================
run_train_if_missing "stageA_depth_s42" "${BASE_CKPT}" "lora_step_001600.safetensors" \
  --target-scope depth_decoder --rank 32 --alpha 64 --lr 5e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 1600 --save-every 200 --eval-every 200

run_train_if_missing "stageA_depth_frozen_s42" "${BASE_CKPT}" "lora_step_001000.safetensors" \
  --target-scope depth_decoder --rank 32 --alpha 64 --lr 5e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.85 \
  --max-steps 1000 --save-every 200 --eval-every 200

run_train_if_missing "stageA_depth_s1337" "${BASE_CKPT}" "lora_step_001000.safetensors" \
  --target-scope depth_decoder --rank 32 --alpha 64 --lr 5e-5 --seed 1337 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 1000 --save-every 200 --eval-every 200

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] PHASE 1 DIAG: fp32 Holdout A vs B + style_swap"
echo "================================================================"
.venv/bin/python scripts/diag_post_train.py \
  --checkpoint "${BASE_CKPT}" \
  --shards-dir "${SHARDS_DIRS[@]}" \
  --holdout-manifest "${HOLDOUT_MANIFEST}" \
  --frozen-val-slices configs/val_v1_frozen.yaml \
  --dtype float32 \
  --out-json "${EVAL_OUT}/diag_phase1_depth.json" \
  --adapters \
    old22_s600=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000600.safetensors \
    sA_d_s600="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_000600.safetensors" \
    sA_d_s1000="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001000.safetensors" \
    sA_d_s1400="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors" \
    sA_d_s1600="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001600.safetensors" \
    sA_froz_s600="${CKPT_ROOT}/stageA_depth_frozen_s42/checkpoints/lora_step_000600.safetensors" \
    sA_froz_s1000="${CKPT_ROOT}/stageA_depth_frozen_s42/checkpoints/lora_step_001000.safetensors" \
    sA_s1337_s600="${CKPT_ROOT}/stageA_depth_s1337/checkpoints/lora_step_000600.safetensors" \
    sA_s1337_s1000="${CKPT_ROOT}/stageA_depth_s1337/checkpoints/lora_step_001000.safetensors"

# Select best Stage 1 checkpoint (lowest Holdout A p0_ce among sA_d_s* candidates) and merge
MERGED_S1="${CKPT_ROOT}/merged_stage1_best.safetensors"
BEST_S1_META="${EVAL_OUT}/best_stage1_choice.json"
if [[ ! -f "${MERGED_S1}" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] MERGING BEST STAGE 1 DEPTH CHECKPOINT -> ${MERGED_S1}"
  echo "================================================================"
  .venv/bin/python - <<PY
import json
from pathlib import Path
from mrt3_goose.train.lora import load_lora_safetensors, merge_lora_to_safetensors

diag = json.loads(Path("${EVAL_OUT}/diag_phase1_depth.json").read_text())
f4 = diag["finding4_input_listening"]
cands = {
    "sA_d_s600": "${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_000600.safetensors",
    "sA_d_s1000": "${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001000.safetensors",
    "sA_d_s1400": "${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors",
    "sA_d_s1600": "${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001600.safetensors",
}
best_key = "v1_holdout_a_p0_ce"
for k in cands:
    if best_key not in f4[k]:
        raise KeyError(f"Missing required selection key '{best_key}' for {k}: {sorted(f4[k])}")
best_label = min(cands.keys(), key=lambda k: f4[k][best_key])
best_path = Path(cands[best_label])
print(f"Selected best Stage 1 checkpoint: {best_label} ({best_path}) -> {f4[best_label]}")
lora_params, cfg = load_lora_safetensors(best_path)
summary = merge_lora_to_safetensors(Path("${BASE_CKPT}"), lora_params, cfg, Path("${MERGED_S1}"))
Path("${BEST_S1_META}").write_text(json.dumps({
    "best_label": best_label,
    "best_path": str(best_path),
    "metrics": f4[best_label],
    "merge_summary": summary,
}, indent=2) + "\n")
print("Merged Stage 1 summary:", summary)
PY
else
  echo ">>> [SKIP] ${MERGED_S1} already exists"
fi

# ==============================================================================
# PHASE 2: Stage 2 sequential temporal_ffn on merged Stage 1 (corrupt 0.0 vs 0.15)
# ==============================================================================
run_train_if_missing "stageA_seq_tempffn_c00" "${MERGED_S1}" "lora_step_000500.safetensors" \
  --target-scope temporal_decoder --no-self-attn --no-cross-attn \
  --rank 16 --alpha 32 --lr 3e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 500 --save-every 100 --eval-every 100

run_train_if_missing "stageA_seq_tempffn_c15" "${MERGED_S1}" "lora_step_000500.safetensors" \
  --target-scope temporal_decoder --no-self-attn --no-cross-attn \
  --rank 16 --alpha 32 --lr 3e-5 --seed 42 \
  --decoder-token-dropout 0.15 --frozen-style-prob 0.0 \
  --max-steps 500 --save-every 100 --eval-every 100

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] PHASE 2 DIAG: fp32 seq_tempffn c00 vs c15 (@0.25/0.50/0.75)"
echo "================================================================"
.venv/bin/python scripts/diag_post_train.py \
  --checkpoint "${MERGED_S1}" \
  --shards-dir "${SHARDS_DIRS[@]}" \
  --holdout-manifest "${HOLDOUT_MANIFEST}" \
  --frozen-val-slices configs/val_v1_frozen.yaml \
  --dtype float32 \
  --strengths 0.25 0.50 0.75 \
  --out-json "${EVAL_OUT}/diag_phase2_seq.json" \
  --adapters \
    c00_s100="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000100.safetensors" \
    c00_s200="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000200.safetensors" \
    c00_s400="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000400.safetensors" \
    c15_s100="${CKPT_ROOT}/stageA_seq_tempffn_c15/checkpoints/lora_step_000100.safetensors" \
    c15_s200="${CKPT_ROOT}/stageA_seq_tempffn_c15/checkpoints/lora_step_000200.safetensors" \
    c15_s400="${CKPT_ROOT}/stageA_seq_tempffn_c15/checkpoints/lora_step_000400.safetensors"

# ==============================================================================
# PHASE 3: Multi-seed Gate 4 MusicCoCa G2/G3 + calibrated [REF] + solo roles WAVs
# ==============================================================================
HELDOUT_G4=(
  data/shards/goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__goose_2022_01_29_regency_ballroom_san_francisco_ca_02_rockdale__s001.npz
  data/shards_2022/raw_flac_2022__2022_06_10_goose_2022_06_10_legend_valley_thornville_oh_05_creatures__s001.npz
  data/shards_stageA/raw_flac_stagea__2023_06_21_04_elizabeth__s001.npz
  data/shards_stageA/raw_flac_stagea__2023_06_27_06_jive_lee__s001.npz
)
# Active-keys validation slices (-20.0 to -25.5 dBFS in first 15s, 2 Holdout A + 2 Holdout B)
ROLE_SHARDS_G4=(
  data/shards_stageA/raw_flac_stagea__2023_07_01_07_so_ready__s002.npz
  data/shards_stageA/raw_flac_stagea__2023_04_01_07_madhuvan__s001.npz
  data/shards_stageA/raw_flac_stagea__2023_06_21_04_elizabeth__s003.npz
  data/shards_stageA/raw_flac_stagea__2023_03_26_01_all_i_need__s004.npz
)

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] PHASE 3a GATE 4: Stage 1 depth (vs mrt3_base & 2022 arm4)"
echo "================================================================"
BEST_S1_PATH="$(.venv/bin/python -c "import json; print(json.load(open('${BEST_S1_META}'))['best_path'])")"
.venv/bin/python scripts/eval_gate4_musiccoca.py \
  --checkpoint "${BASE_CKPT}" \
  --magenta-home "${MAGENTA_HOME}" \
  --heldout-shards "${HELDOUT_G4[@]}" \
  --role-shards "${ROLE_SHARDS_G4[@]}" \
  --out-dir "${EVAL_OUT}/gate4_phase1_depth" \
  --seconds 15 \
  --seeds 42 1337 \
  --adapters \
    old22_s600=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000600.safetensors \
    sA_depth_best="${BEST_S1_PATH}" \
    sA_frozen_s1000="${CKPT_ROOT}/stageA_depth_frozen_s42/checkpoints/lora_step_001000.safetensors" \
    sA_s1337_s1000="${CKPT_ROOT}/stageA_depth_s1337/checkpoints/lora_step_001000.safetensors"

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] PHASE 3b GATE 4: Stage 2 seq_tempffn c00 vs c15 (@0.25/0.50/0.75)"
echo "================================================================"
.venv/bin/python scripts/eval_gate4_musiccoca.py \
  --checkpoint "${MERGED_S1}" \
  --magenta-home "${MAGENTA_HOME}" \
  --heldout-shards "${HELDOUT_G4[@]}" \
  --role-shards "${ROLE_SHARDS_G4[@]}" \
  --out-dir "${EVAL_OUT}/gate4_phase2_seq" \
  --seconds 15 \
  --seeds 42 1337 \
  --strengths 0.25 0.50 0.75 \
  --adapters \
    c00_s100="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000100.safetensors" \
    c00_s200="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000200.safetensors" \
    c15_s100="${CKPT_ROOT}/stageA_seq_tempffn_c15/checkpoints/lora_step_000100.safetensors" \
    c15_s200="${CKPT_ROOT}/stageA_seq_tempffn_c15/checkpoints/lora_step_000200.safetensors"

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] ALL STAGE A TRAINING & GATE 4 EVALS COMPLETE!"
echo "================================================================"
