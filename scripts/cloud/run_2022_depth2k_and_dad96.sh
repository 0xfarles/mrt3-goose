#!/usr/bin/env bash
# Pre-scaling diagnostic checks on clean 2022 shards (data/shards_2022):
#   1. arm4_depth_2k      : depth_decoder only (r32/a64, lr=5e-5) to 2,000 steps to find where
#                           validation loss actually turns on 20 songs.
#   2. arm5_ffn_dep_dad96 : temporal FFN + depth FFN (r16/a32, lr=3e-5, corrupt=0.15) with gentle
#                           distance-aware dropout (dad_alpha=0.96, keep_prob(49)~=0.136) and
#                           eval_dad_alpha=1.0 to test if gentle history dropout cures full-strength
#                           free-running droning.
#   3. arm2_cfgplain_dad96: temporal decoder (attn+FFN, r16/a32, lr=3e-5, corrupt=0.15) with
#                           dad_alpha=0.96 and eval_dad_alpha=1.0.
#
# Followed automatically by fp32 diag_post_train.py + multi-seed Gate 4 MusicCoCa G2/G3 + DSP.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CKPT="${MRT3_CHECKPOINT:-/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors}"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
SHARDS_DIR="data/shards_2022"
EVAL_OUT="data/checkpoints/ablation_2022_eval/checks_depth2k_dad96"
mkdir -p "${EVAL_OUT}"

CFG_PLAIN_MASK_ARGS=(
  --cfg-plain
  --style-mask-prob 0.10
  --guitar-mask-prob 0.10
  --role-mask-prob 0.10
)

run_if_missing() {
  local name="$1"
  local final_ckpt="$2"
  shift 2
  local out_dir="data/checkpoints/goose_2022_${name}"
  if [[ -f "${out_dir}/checkpoints/${final_ckpt}" ]]; then
    echo ">>> [SKIP] ${name} already finished (${out_dir}/checkpoints/${final_ckpt})"
    return 0
  fi
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] STARTING: ${name}"
  echo "   out_dir: ${out_dir}"
  echo "================================================================"
  bash scripts/cloud/run_train_multi.sh \
    --checkpoint "${CKPT}" \
    --shards-dir "${SHARDS_DIR}" \
    --out-dir "${out_dir}" \
    -- --dropout --max-shifted-prob 0.0 --window-frames 1000 --eval-dad-alpha 1.0 \
    --style-suffix-prob-k4 0.0 --style-suffix-prob-k6 0.50 --style-suffix-prob-k12 0.35 "$@"
}

# 1. Depth-only to 2,000 steps (find val-loss U-turn point on 20 songs)
run_if_missing "arm4_depth_2k" "lora_step_002000.safetensors" \
  --target-scope depth_decoder --dad-alpha 1.0 \
  "${CFG_PLAIN_MASK_ARGS[@]}" --rank 32 --alpha 64 --lr 5e-5 \
  --max-steps 2000 --save-every 200 --eval-every 200

# 2. Temporal FFN + depth FFN with gentle DAD (dad_alpha=0.96)
run_if_missing "arm5_ffn_dep_dad96" "lora_step_000600.safetensors" \
  --target-scope temporal_decoder_and_depth --dad-alpha 0.96 \
  --decoder-token-dropout 0.15 "${CFG_PLAIN_MASK_ARGS[@]}" \
  --no-self-attn --no-cross-attn --rank 16 --alpha 32 --lr 3e-5 \
  --max-steps 600 --save-every 200 --eval-every 100

# 3. Full temporal decoder (attn+FFN) with gentle DAD (dad_alpha=0.96)
run_if_missing "arm2_cfgplain_dad96" "lora_step_000600.safetensors" \
  --target-scope temporal_decoder --dad-alpha 0.96 \
  --decoder-token-dropout 0.15 "${CFG_PLAIN_MASK_ARGS[@]}" \
  --rank 16 --alpha 32 --lr 3e-5 \
  --max-steps 600 --save-every 200 --eval-every 100

# 4. fp32 diagnostics (knob KL + dad_alpha + guitar listening delta)
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] fp32 diag_post_train.py (depth_2k + dad96)"
echo "================================================================"
.venv/bin/python scripts/diag_post_train.py \
  --checkpoint "${CKPT}" \
  --shards-dir "${SHARDS_DIR}" \
  --dtype float32 \
  --out-json "${EVAL_OUT}/diag_depth2k_dad96.json" \
  --adapters \
    depth2k_s600=data/checkpoints/goose_2022_arm4_depth_2k/checkpoints/lora_step_000600.safetensors \
    depth2k_s1000=data/checkpoints/goose_2022_arm4_depth_2k/checkpoints/lora_step_001000.safetensors \
    depth2k_s1400=data/checkpoints/goose_2022_arm4_depth_2k/checkpoints/lora_step_001400.safetensors \
    depth2k_s2000=data/checkpoints/goose_2022_arm4_depth_2k/checkpoints/lora_step_002000.safetensors \
    arm5_dad96_s200=data/checkpoints/goose_2022_arm5_ffn_dep_dad96/checkpoints/lora_step_000200.safetensors \
    arm5_dad96_s400=data/checkpoints/goose_2022_arm5_ffn_dep_dad96/checkpoints/lora_step_000400.safetensors \
    arm5_dad96_s600=data/checkpoints/goose_2022_arm5_ffn_dep_dad96/checkpoints/lora_step_000600.safetensors \
    arm2_dad96_s200=data/checkpoints/goose_2022_arm2_cfgplain_dad96/checkpoints/lora_step_000200.safetensors \
    arm2_dad96_s400=data/checkpoints/goose_2022_arm2_cfgplain_dad96/checkpoints/lora_step_000400.safetensors \
    arm2_dad96_s600=data/checkpoints/goose_2022_arm2_cfgplain_dad96/checkpoints/lora_step_000600.safetensors

# 5. True multi-seed (42, 1337) free-running Gate 4 MusicCoCa G2/G3 + solo roles + DSP
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] Gate 4 MusicCoCa G2/G3 + DSP (depth_2k + dad96)"
echo "================================================================"
.venv/bin/python scripts/eval_gate4_musiccoca.py \
  --checkpoint "${CKPT}" \
  --magenta-home "${MAGENTA_HOME}" \
  --heldout-shards \
    data/shards/goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__goose_2022_01_29_regency_ballroom_san_francisco_ca_02_rockdale__s001.npz \
    data/shards_2022/raw_flac_2022__2022_06_10_goose_2022_06_10_legend_valley_thornville_oh_05_creatures__s001.npz \
    data/shards_2022/raw_flac_2022__2022_12_31_13_the_empress_of_organos__s004.npz \
  --out-dir "${EVAL_OUT}/gate4" \
  --seconds 15 \
  --seeds 42 1337 \
  --adapters \
    depth2k_s1200=data/checkpoints/goose_2022_arm4_depth_2k/checkpoints/lora_step_001200.safetensors \
    depth2k_s2000=data/checkpoints/goose_2022_arm4_depth_2k/checkpoints/lora_step_002000.safetensors \
    arm5_dad96_s200=data/checkpoints/goose_2022_arm5_ffn_dep_dad96/checkpoints/lora_step_000200.safetensors \
    arm5_dad96_s400=data/checkpoints/goose_2022_arm5_ffn_dep_dad96/checkpoints/lora_step_000400.safetensors \
    arm5_dad96_s600=data/checkpoints/goose_2022_arm5_ffn_dep_dad96/checkpoints/lora_step_000600.safetensors \
    arm2_dad96_s200=data/checkpoints/goose_2022_arm2_cfgplain_dad96/checkpoints/lora_step_000200.safetensors \
    arm2_dad96_s400=data/checkpoints/goose_2022_arm2_cfgplain_dad96/checkpoints/lora_step_000400.safetensors

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] ALL DEPTH-2K & GENTLE-DAD CHECKS COMPLETE!"
echo "================================================================"
