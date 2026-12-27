#!/usr/bin/env bash
# Pre-scaling sequential combo & diagnostic checks on clean 2022 shards (data/shards_2022):
#   1. Merge winning arm4_depth_s600 into merged_s600.safetensors
#   2. Train sequential temporal_ffn-only adapter (r16/a32, lr=3e-5, dad_alpha=1.0, k4=0.50)
#      on top of merged_s600.safetensors so temporal strength=0.0 is exact arm4_depth_s600
#   3. Calibrate real-Goose reference drone statistics across all shards in data/shards_2022
#   4. fp32 diag_post_train.py + multi-seed Gate 4 MusicCoCa G2/G3 + calibrated [REF] on
#      seq_depth600_tempffn across strengths 0.25 / 0.50 / 0.75 / 1.00
#   5. Zero-train arm5_ffn_dep_s200 re-triage (0.50 / 0.75 / 1.00) + temporal layer split
#      (layers 0-4 vs 5-9) with calibrated [REF] & repeat/run metrics

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

BASE_CKPT="${MRT3_CHECKPOINT:-/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors}"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
SHARDS_DIR="data/shards_2022"
ARM4_S600="data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000600.safetensors"
MERGED_S600="data/checkpoints/goose_2022_arm4_depth/merged_s600.safetensors"
SEQ_OUT="data/checkpoints/goose_2022_seq_depth600_tempffn"
EVAL_OUT="data/checkpoints/ablation_2022_eval/seq_depth600_tempffn"
mkdir -p "${EVAL_OUT}"

# 1. Merge arm4_depth_s600 into full safetensors checkpoint (idempotent)
if [[ ! -f "${MERGED_S600}" ]]; then
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] STEP 1: Merging arm4_depth_s600 -> ${MERGED_S600}"
  echo "================================================================"
  .venv/bin/python - <<PY
from pathlib import Path
from mrt3_goose.train.lora import load_lora_safetensors, merge_lora_to_safetensors

lora_params, cfg = load_lora_safetensors(Path("${ARM4_S600}"))
summary = merge_lora_to_safetensors(
    Path("${BASE_CKPT}"), lora_params, cfg, Path("${MERGED_S600}")
)
print("Merged arm4_depth_s600:", summary)
PY
else
  echo ">>> [SKIP] Merged checkpoint already exists: ${MERGED_S600}"
fi

# 2. Train sequential temporal_ffn adapter on top of merged_s600.safetensors
if [[ ! -f "${SEQ_OUT}/checkpoints/lora_step_000400.safetensors" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] STEP 2: Training seq_depth600_tempffn (steps 100..400)"
  echo "================================================================"
  bash scripts/cloud/run_train_multi.sh \
    --checkpoint "${MERGED_S600}" \
    --shards-dir "${SHARDS_DIR}" \
    --out-dir "${SEQ_OUT}" \
    -- --target-scope temporal_decoder --no-self-attn --no-cross-attn \
    --rank 16 --alpha 32 --lr 3e-5 \
    --dad-alpha 1.0 --eval-dad-alpha 1.0 --dropout --decoder-token-dropout 0.15 \
    --cfg-plain --style-mask-prob 0.10 --guitar-mask-prob 0.10 --role-mask-prob 0.10 \
    --style-suffix-prob-k4 0.50 --style-suffix-prob-k6 0.30 --style-suffix-prob-k12 0.20 \
    --max-shifted-prob 0.0 --window-frames 1000 \
    --max-steps 400 --save-every 100 --eval-every 100
else
  echo ">>> [SKIP] seq_depth600_tempffn already finished (${SEQ_OUT}/checkpoints/lora_step_000400.safetensors)"
fi

# 3. Calibrate real-Goose reference drone stats across ALL original shards in data/shards_2022
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STEP 3: Real-Goose drone reference calibration on ${SHARDS_DIR}"
echo "================================================================"
.venv/bin/python - <<PY
import json
from pathlib import Path
import numpy as np
from mrt3_goose.tokenize.sharder import load_token_shard

shards = sorted(p for p in Path("${SHARDS_DIR}").glob("*.npz") if "__p" not in p.stem)
win_frames = 375  # 15s at 25 Hz
roles = ("bass+drums+other", "other", "drums")
stats = {r: {"top1_pct": [], "uq0": [], "repeat_q0_pct": [], "max_repeat_run": []} for r in roles}

for p in shards:
    sh = load_token_shard(p)
    for role in roles:
        toks = sh.role_tokens.get(role)
        if toks is None or toks.shape[0] < win_frames:
            continue
        for start in range(0, toks.shape[0] - win_frames + 1, win_frames):
            q0 = toks[start : start + win_frames, 0]
            uniq, counts = np.unique(q0, return_counts=True)
            top1 = 100.0 * float(counts.max()) / float(len(q0))
            rep = 100.0 * float(np.mean(q0[1:] == q0[:-1]))
            max_run, cur = 1, 1
            for i in range(1, len(q0)):
                if q0[i] == q0[i - 1]:
                    cur += 1
                    if cur > max_run:
                        max_run = cur
                else:
                    cur = 1
            stats[role]["top1_pct"].append(top1)
            stats[role]["uq0"].append(int(len(uniq)))
            stats[role]["repeat_q0_pct"].append(rep)
            stats[role]["max_repeat_run"].append(int(max_run))

summary = {}
for role, d in stats.items():
    n = len(d["top1_pct"])
    if n == 0:
        continue
    row = {"n_windows": n}
    for k, vals in d.items():
        arr = np.asarray(vals, dtype=np.float64)
        row[k] = {
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(arr.max()), 2),
        }
    summary[role] = row
    print(f"ROLE={role} (n={n}): top1 p50/p95/max={row['top1_pct']['p50']}/{row['top1_pct']['p95']}/{row['top1_pct']['max']}% | "
          f"uq0 p10/p50={row['uq0']['p10']}/{row['uq0']['p50']} | "
          f"rep p50/p95/max={row['repeat_q0_pct']['p50']}/{row['repeat_q0_pct']['p95']}/{row['repeat_q0_pct']['max']}% | "
          f"run p95/max={row['max_repeat_run']['p95']}/{row['max_repeat_run']['max']}")

Path("${EVAL_OUT}/shards_2022_drone_calibration.json").write_text(json.dumps(summary, indent=2))
PY

# 4. fp32 diagnostics on seq_depth600_tempffn (BASE = merged arm4_depth_s600)
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STEP 4: fp32 diag_post_train.py (seq_depth600_tempffn vs arm4_s600)"
echo "================================================================"
.venv/bin/python scripts/diag_post_train.py \
  --checkpoint "${MERGED_S600}" \
  --shards-dir "${SHARDS_DIR}" \
  --dtype float32 \
  --out-json "${EVAL_OUT}/diag_seq_tempffn.json" \
  --adapters \
    seq_s100="${SEQ_OUT}/checkpoints/lora_step_000100.safetensors" \
    seq_s200="${SEQ_OUT}/checkpoints/lora_step_000200.safetensors" \
    seq_s300="${SEQ_OUT}/checkpoints/lora_step_000300.safetensors" \
    seq_s400="${SEQ_OUT}/checkpoints/lora_step_000400.safetensors"

# 5. Multi-seed Gate 4 MusicCoCa G2/G3 + calibrated [REF] on seq_depth600_tempffn (strength dial!)
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STEP 5: Gate 4 MusicCoCa G2/G3 + WAVs (seq_depth600_tempffn)"
echo "================================================================"
.venv/bin/python scripts/eval_gate4_musiccoca.py \
  --checkpoint "${MERGED_S600}" \
  --magenta-home "${MAGENTA_HOME}" \
  --heldout-shards \
    data/shards/goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__goose_2022_01_29_regency_ballroom_san_francisco_ca_02_rockdale__s001.npz \
    data/shards_2022/raw_flac_2022__2022_06_10_goose_2022_06_10_legend_valley_thornville_oh_05_creatures__s001.npz \
    data/shards_2022/raw_flac_2022__2022_12_31_13_the_empress_of_organos__s004.npz \
    data/shards_2022/raw_flac_2022__2022_12_31_13_the_empress_of_organos__s005.npz \
  --out-dir "${EVAL_OUT}/gate4_seq" \
  --seconds 15 \
  --seeds 42 1337 \
  --strengths 0.25 0.50 0.75 1.00 \
  --adapters \
    seq_s100="${SEQ_OUT}/checkpoints/lora_step_000100.safetensors" \
    seq_s200="${SEQ_OUT}/checkpoints/lora_step_000200.safetensors"

# 6. Zero-train arm5_ffn_dep_s200 re-triage + layer split (layers 0-4 vs 5-9)
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] STEP 6: arm5_s200 re-triage (0.50/0.75/1.00) + layer split (0-4 vs 5-9)"
echo "================================================================"
ARM5_S200="data/checkpoints/goose_2022_arm5_ffn_dep/checkpoints/lora_step_000200.safetensors"
ARM5_L04="${EVAL_OUT}/arm5_s200_layers0_4.safetensors"
ARM5_L59="${EVAL_OUT}/arm5_s200_layers5_9.safetensors"
.venv/bin/python - <<PY
from pathlib import Path
import jax.numpy as jnp
from mrt3_goose.train.lora import load_lora_safetensors, save_lora_safetensors

lora_params, cfg = load_lora_safetensors(Path("${ARM5_S200}"))
def slice_temporal_layers(keep_layers):
    out = {}
    for k, pair in lora_params.items():
        if "temporal_body" in k and "x_layers_" in k:
            layer_idx = int(k.split("x_layers_")[1].split("/")[0])
            if layer_idx not in keep_layers:
                out[k] = {"A": pair["A"], "B": jnp.zeros_like(pair["B"])}
                continue
        out[k] = pair
    return out

save_lora_safetensors(slice_temporal_layers(set(range(0, 5))), cfg, Path("${ARM5_L04}"))
save_lora_safetensors(slice_temporal_layers(set(range(5, 10))), cfg, Path("${ARM5_L59}"))
print("Wrote arm5_s200 temporal layer splits:", "${ARM5_L04}", "${ARM5_L59}")
PY

.venv/bin/python scripts/eval_gate4_musiccoca.py \
  --checkpoint "${BASE_CKPT}" \
  --magenta-home "${MAGENTA_HOME}" \
  --heldout-shards \
    data/shards/goose_2022_01_29_regency_ballroom_san_francisco_ca_flac16__goose_2022_01_29_regency_ballroom_san_francisco_ca_02_rockdale__s001.npz \
    data/shards_2022/raw_flac_2022__2022_06_10_goose_2022_06_10_legend_valley_thornville_oh_05_creatures__s001.npz \
    data/shards_2022/raw_flac_2022__2022_12_31_13_the_empress_of_organos__s004.npz \
  --out-dir "${EVAL_OUT}/gate4_arm5_layers" \
  --seconds 15 \
  --seeds 42 1337 \
  --strengths 0.50 0.75 1.00 \
  --adapters \
    arm5_s200="${ARM5_S200}" \
    arm5_l04="${ARM5_L04}" \
    arm5_l59="${ARM5_L59}"

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] ALL SEQ-TEMPFFN & ARM5-LAYER CHECKS COMPLETE!"
echo "================================================================"
