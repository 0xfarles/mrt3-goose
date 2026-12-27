#!/usr/bin/env bash
# 5-Arm Controlled Ablation Suite on Clean 2022 Shards (data/shards_2022)
#
# Runs 5 targeted 600-step arms (~4-5 min each on A100 80 GB) to isolate and fix the
# baseline goose_2022_r32 failure modes discovered by diag_post_train.py + Tier-2 listening:
#   - Arm 1 (arm1_poscfg)  : dad_alpha=1.0, plain 0.1 dropout, 15% past-token corruption,
#                            unshifted shards only, r16/a32, lr=3e-5, positive CFG ranges.
#   - Arm 2 (arm2_cfgplain): identical to Arm 1 + --cfg-plain (0,0,0) + 10% modality masking
#                            [isolates Finding #1 CFG flattening + keeps negatives calibrated].
#   - Arm 3 (arm3_noself)  : identical to Arm 2 + --no-self-attn
#                            [freezes temporal self-attn; adapts cross-attn + FFN].
#   - Arm 4 (arm4_depth)   : depth_decoder only, dad_alpha=1.0, r32/a64, lr=5e-5, --cfg-plain
#                            [zero-risk Goose timbre reskinner; encoder & temporal frozen].
#   - Arm 5 (arm5_ffn_dep) : temporal_decoder_and_depth with --no-self-attn --no-cross-attn
#                            (temporal FFN + depth FFN only; ALL attention frozen!).
#
# Followed automatically by:
#   1. fp32 diag_post_train.py across BASE + s100/s200/s400/s600 of every arm
#      (in-range knob KL, dad_alpha 1.0 vs 0.9, AND guitar-listening shuffle/mask delta).
#   2. Multi-seed Gate 4 MusicCoCa G2/G3 + solo roles (`other`, `drums`) + aligned mix WAVs at
#      dad_alpha=1.0, k=4, use_mapper=False (exact Hello A2A settings) on rockdale + held-out
#      original 2022 validation shards.
#
# Usage:
#   bash scripts/cloud/run_2022_ablations.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CKPT="${MRT3_CHECKPOINT:-/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors}"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
SHARDS_DIR="data/shards_2022"
EVAL_OUT="data/checkpoints/ablation_2022_eval"

COMMON_ARGS=(
  --dad-alpha 1.0
  --eval-dad-alpha 1.0
  --dropout
  --max-shifted-prob 0.0
  --window-frames 1000
  --max-steps 600
  --save-every 100
  --eval-every 100
  --style-suffix-prob-k4 0.0
  --style-suffix-prob-k6 0.50
  --style-suffix-prob-k12 0.35
)

CFG_PLAIN_MASK_ARGS=(
  --cfg-plain
  --style-mask-prob 0.10
  --guitar-mask-prob 0.10
  --role-mask-prob 0.10
)

ARMS=(arm1_poscfg arm2_cfgplain arm3_noself arm4_depth arm5_ffn_dep)

run_arm() {
  local name="$1"
  shift
  local out_dir="data/checkpoints/goose_2022_${name}"
  if [[ -f "${out_dir}/checkpoints/lora_step_000600.safetensors" ]]; then
    echo ">>> [SKIP] ${name} already finished (${out_dir}/checkpoints/lora_step_000600.safetensors)"
    return 0
  fi
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] STARTING ARM: ${name}"
  echo "   out_dir: ${out_dir}"
  echo "   flags  : $*"
  echo "================================================================"
  bash scripts/cloud/run_train_multi.sh \
    --checkpoint "${CKPT}" \
    --shards-dir "${SHARDS_DIR}" \
    --out-dir "${out_dir}" \
    -- "${COMMON_ARGS[@]}" "$@"
}

# --- Stage 1: Train all 5 ablation arms (pinned explicitly independent of default YAML) ---
run_arm "arm1_poscfg" \
  --target-scope temporal_decoder --decoder-token-dropout 0.15 \
  --style-range 0.6 2.6 --audio-range 0.3 1.4 --role-range 2.0 4.0 \
  --style-mask-prob 0.0 --guitar-mask-prob 0.0 --role-mask-prob 0.0 \
  --rank 16 --alpha 32 --lr 3e-5

run_arm "arm2_cfgplain" \
  --target-scope temporal_decoder --decoder-token-dropout 0.15 \
  "${CFG_PLAIN_MASK_ARGS[@]}" --rank 16 --alpha 32 --lr 3e-5

run_arm "arm3_noself" \
  --target-scope temporal_decoder --decoder-token-dropout 0.15 \
  "${CFG_PLAIN_MASK_ARGS[@]}" --no-self-attn --rank 16 --alpha 32 --lr 3e-5

run_arm "arm4_depth" \
  --target-scope depth_decoder --decoder-token-dropout 0.0 \
  "${CFG_PLAIN_MASK_ARGS[@]}" --rank 32 --alpha 64 --lr 5e-5

run_arm "arm5_ffn_dep" \
  --target-scope temporal_decoder_and_depth --decoder-token-dropout 0.15 \
  "${CFG_PLAIN_MASK_ARGS[@]}" --no-self-attn --no-cross-attn --rank 16 --alpha 32 --lr 3e-5

mkdir -p "${EVAL_OUT}"

# --- Stage 2: fp32 Knob KL + dad_alpha + Guitar Listening Delta across all 5 arms ---
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STAGE 2: fp32 diag_post_train.py (all 5 arms)"
echo "================================================================"
DIAG_ADAPTERS=()
for arm in "${ARMS[@]}"; do
  for step in 000100 000200 000400 000600; do
    p="data/checkpoints/goose_2022_${arm}/checkpoints/lora_step_${step}.safetensors"
    if [[ -f "$p" ]]; then
      DIAG_ADAPTERS+=("${arm}_s${step#000}=${p}")
    fi
  done
done

if [[ -f "${EVAL_OUT}/diag_post_train_all_arms.json" ]]; then
  echo ">>> [SKIP] Stage 2 diagnostics already computed (${EVAL_OUT}/diag_post_train_all_arms.json)"
else
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${CKPT}" \
    --shards-dir "${SHARDS_DIR}" \
    --adapters "${DIAG_ADAPTERS[@]}" \
    --dtype float32 \
    --out-json "${EVAL_OUT}/diag_post_train_all_arms.json"
fi

# --- Stage 3: Multi-seed Hello-A2A-matched Gate 4 MusicCoCa G2/G3 + solo roles + mix WAVs ---
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STAGE 3: Gate 4 MusicCoCa G2/G3 + DSP + WAVs"
echo "================================================================"
mapfile -t HELDOUT_SHARDS < <(.venv/bin/python - <<'PY'
from pathlib import Path
from mrt3_goose.train.dataset import is_pitch_shifted_shard, load_shards, split_shards_by_track

out = []
rockdale = Path("data/eval_inputs/rockdale__s001.npz")
if rockdale.exists():
    out.append(str(rockdale))
all_sh = load_shards([Path("data/shards_2022")])
_, val_sh = split_shards_by_track(all_sh, val_fraction=0.15, seed=42)
val_orig = sorted(
    [s for s in val_sh if not is_pitch_shifted_shard(s.slice_id)],
    key=lambda s: s.slice_id,
)
for s in val_orig[:3]:
    out.append(str(s.shard_path))
for p in out:
    print(p)
PY
)

echo "Held-out eval shards (${#HELDOUT_SHARDS[@]}):"
printf '  %s\n' "${HELDOUT_SHARDS[@]}"

EVAL_ADAPTERS=(
  "arm2_cfgplain_s200=data/checkpoints/goose_2022_arm2_cfgplain/checkpoints/lora_step_000200.safetensors"
  "arm3_noself_s200=data/checkpoints/goose_2022_arm3_noself/checkpoints/lora_step_000200.safetensors"
  "arm4_depth_s200=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000200.safetensors"
  "arm4_depth_s400=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000400.safetensors"
  "arm4_depth_s600=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000600.safetensors"
  "arm5_ffn_dep_s200=data/checkpoints/goose_2022_arm5_ffn_dep/checkpoints/lora_step_000200.safetensors"
  "arm5_ffn_dep_s400=data/checkpoints/goose_2022_arm5_ffn_dep/checkpoints/lora_step_000400.safetensors"
  "arm5_ffn_dep_s600=data/checkpoints/goose_2022_arm5_ffn_dep/checkpoints/lora_step_000600.safetensors"
)

.venv/bin/python scripts/eval_gate4_musiccoca.py \
  --checkpoint "${CKPT}" \
  --magenta-home "${MAGENTA_HOME}" \
  --heldout-shards "${HELDOUT_SHARDS[@]}" \
  --adapters "${EVAL_ADAPTERS[@]}" \
  --seeds 42 1337 \
  --dad-alpha 1.0 \
  --style-rvq-levels 4 \
  --extra-roles other drums \
  --out-dir "${EVAL_OUT}/gate4_finalists"

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] ALL 5 ARMS + DIAGNOSTICS + GATE 4 COMPLETE!"
echo "   Diagnostics : ${EVAL_OUT}/diag_post_train_all_arms.json"
echo "   Gate 4 JSON : ${EVAL_OUT}/gate4_s200_s400/gate4_musiccoca_report.json"
echo "   Gate 4 WAVs : ${EVAL_OUT}/gate4_s200_s400/wavs/"
echo "================================================================"
