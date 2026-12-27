#!/usr/bin/env bash
# Stage A+ Controlled Ablations + 42-Track Loud-Keys Recovery + Stage A+ Training/Eval
#
# Zero-regret cloud pipeline (resumable at every step, ~5.5 GPU-hrs total on A100):
#   PART 1 (~55 min, existing shards):
#     1a. Fixed full-length fp32 diag (val_v1_frozen + active 1024-entry logit deltas) on Stage A S1 & S2
#     1b. 2022-only c00 (corrupt=0.0) control (isolates corruption vs 3.2x data)
#     1c. Stage 1 capacity/LR-floor test: r=32 vs r=64 to 3,200 steps on current shards
#     1d. Active-keys 4-clip x 2-seed Gate 4 + squeal check on Stage A finalists
#   PART 2 (~3.8 hrs, 42 already-uploaded raw FLACs):
#     Recover ONLY the 42 Stage A tracks with trapped loud-keys slices (+113 slices / +4.03 hrs,
#     29 peaks, +3 missing Holdout A tracks) into data/shards_stageA_plus & lossless FLACs.
#   PART 3 (~45 min, combined 8.89 hrs):
#     Train Stage A+ depth (winning rank from 1c, 3200 steps) + sequential c00, evaluate on
#     BOTH val_v1_frozen (apples-to-apples) AND val_v2_extra + active-keys Gate 4.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
export TMPDIR="${REPO_ROOT}/data/_tmp"
mkdir -p "${TMPDIR}"

BASE_CKPT="${BASE_CKPT:-/workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors}"
MAGENTA_HOME="${MAGENTA_RT_HOME:-/workspace/magenta-rt-v3}"
HOLDOUT_MANIFEST="configs/stageA_holdouts.yaml"
FROZEN_VAL="configs/val_v1_frozen.yaml"
CKPT_ROOT="data/checkpoints/stageA"
EVAL_V2="${CKPT_ROOT}/eval_v2"
PLUS_ROOT="data/checkpoints/stageA_plus"
PLUS_EVAL="${PLUS_ROOT}/eval"
mkdir -p "${EVAL_V2}" "${PLUS_ROOT}" "${PLUS_EVAL}"

SHARDS_V1=(data/shards_2022 data/shards_stageA)
SHARDS_PLUS_DIR="data/shards_stageA_plus"
PREP_PLUS="data/stageA_plus_prep"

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

WORKERS="$(nproc 2>/dev/null || echo 8)"
if [[ "${WORKERS}" -gt 16 ]]; then
  WORKERS=16
fi

run_train_if_missing() {
  local out_dir="$1"
  local ckpt_in="$2"
  local target_file="$3"
  shift 3
  if [[ -f "${out_dir}/checkpoints/${target_file}" ]]; then
    echo ">>> [SKIP] ${out_dir} already has ${target_file}"
    return 0
  fi
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] TRAIN: ${out_dir}"
  echo "================================================================"
  .venv/bin/mrt3-train \
    --config configs/train_lora_default.yaml \
    --checkpoint "${ckpt_in}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --out-dir "${out_dir}" \
    --max-shifted-prob 0.0 \
    --dad-alpha 1.0 \
    --eval-dad-alpha 1.0 \
    --style-range 0.0 0.0 --audio-range 0.0 0.0 --role-range 0.0 0.0 \
    --style-suffix-prob-k4 0.50 --style-suffix-prob-k6 0.15 --style-suffix-prob-k12 0.20 \
    "$@"
}

# ==============================================================================
# PART 1: Controlled Ablations & Fixed Full-Length Eval on Existing Shards
# ==============================================================================
if [[ ! -f "${EVAL_V2}/diag_stage1_fixed.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1a: Fixed fp32 full-val + logit-delta (Stage 1)"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SHARDS_V1[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --dtype float32 \
    --out-json "${EVAL_V2}/diag_stage1_fixed.json" \
    --adapters \
      old22_s600=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000600.safetensors \
      sA_d_s600="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_000600.safetensors" \
      sA_d_s1000="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001000.safetensors" \
      sA_d_s1400="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors" \
      sA_d_s1600="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001600.safetensors" \
      sA_froz_s1000="${CKPT_ROOT}/stageA_depth_frozen_s42/checkpoints/lora_step_001000.safetensors" \
      sA_s1337_s1000="${CKPT_ROOT}/stageA_depth_s1337/checkpoints/lora_step_001000.safetensors"
else
  echo ">>> [SKIP] ${EVAL_V2}/diag_stage1_fixed.json already exists"
fi

MERGED_S1="${CKPT_ROOT}/merged_stage1_best.safetensors"
if [[ ! -f "${EVAL_V2}/diag_stage2_fixed.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1b: Fixed fp32 full-val + logit-delta (Stage 2)"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${MERGED_S1}" \
    --shards-dir "${SHARDS_V1[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --dtype float32 \
    --strengths 0.25 0.50 0.75 \
    --out-json "${EVAL_V2}/diag_stage2_fixed.json" \
    --adapters \
      c00_s100="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000100.safetensors" \
      c00_s200="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000200.safetensors" \
      c15_s200="${CKPT_ROOT}/stageA_seq_tempffn_c15/checkpoints/lora_step_000200.safetensors"
else
  echo ">>> [SKIP] ${EVAL_V2}/diag_stage2_fixed.json already exists"
fi

# 1b-bands. Position-banded 1,000-frame (40s) guitar-dependence & Coherence check (1.0 vs 0.96)
if [[ ! -f "${EVAL_V2}/diag_position_bands.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1b-bands: 1000-frame position-banded check (alpha 1.0 vs 0.96)"
  echo "================================================================"
  .venv/bin/python scripts/diag_position_bands.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SHARDS_V1[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --window-frames 1000 \
    --bands 0:50 50:250 250:500 500:1000 \
    --dad-alphas 1.0 0.96 \
    --dtype float32 \
    --out-json "${EVAL_V2}/diag_position_bands.json" \
    --adapters \
      old22_s600=data/checkpoints/goose_2022_arm4_depth/checkpoints/lora_step_000600.safetensors \
      sA_d_s1400="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors" \
      c00_s100@0.50="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors@1.0+${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000100.safetensors@0.50"
else
  echo ">>> [SKIP] ${EVAL_V2}/diag_position_bands.json already exists"
fi

# 1c. 2022-only c00 (corrupt=0.0) control to isolate corruption vs 3.2x data
MERGED_2022="data/checkpoints/goose_2022_arm4_depth/merged_s600.safetensors"
run_train_if_missing "${CKPT_ROOT}/exp_2022_seq_c00" "${MERGED_2022}" "lora_step_000300.safetensors" \
  --shards-dir data/shards_2022 \
  --target-scope temporal_decoder --no-self-attn --no-cross-attn \
  --rank 16 --alpha 32 --lr 3e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 300 --save-every 100 --eval-every 100

if [[ ! -f "${EVAL_V2}/diag_2022_c00_control.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1c-diag: Fixed fp32 diag (2022-only c00 control)"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${MERGED_2022}" \
    --shards-dir "${SHARDS_V1[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --dtype float32 \
    --strengths 0.25 0.50 0.75 \
    --out-json "${EVAL_V2}/diag_2022_c00_control.json" \
    --adapters \
      c00_22_s100="${CKPT_ROOT}/exp_2022_seq_c00/checkpoints/lora_step_000100.safetensors" \
      c00_22_s200="${CKPT_ROOT}/exp_2022_seq_c00/checkpoints/lora_step_000200.safetensors"
fi

# 1d. Stage 1 capacity & LR-floor test: r=32 vs r=64 to 3,200 steps on current shards
run_train_if_missing "${CKPT_ROOT}/stageA_depth_r32_3200" "${BASE_CKPT}" "lora_step_003200.safetensors" \
  --shards-dir "${SHARDS_V1[@]}" \
  --target-scope depth_decoder --rank 32 --alpha 64 --lr 5e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 3200 --save-every 400 --eval-every 400

run_train_if_missing "${CKPT_ROOT}/stageA_depth_r64_3200" "${BASE_CKPT}" "lora_step_003200.safetensors" \
  --shards-dir "${SHARDS_V1[@]}" \
  --target-scope depth_decoder --rank 64 --alpha 128 --lr 5e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 3200 --save-every 400 --eval-every 400

if [[ ! -f "${EVAL_V2}/diag_capacity_r32_vs_r64.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1d-diag: Fixed fp32 diag (r=32 vs r=64 @ 1600/2400/3200)"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SHARDS_V1[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --dtype float32 \
    --out-json "${EVAL_V2}/diag_capacity_r32_vs_r64.json" \
    --adapters \
      sA_d_s1400="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors" \
      r32_s1600="${CKPT_ROOT}/stageA_depth_r32_3200/checkpoints/lora_step_001600.safetensors" \
      r32_s2400="${CKPT_ROOT}/stageA_depth_r32_3200/checkpoints/lora_step_002400.safetensors" \
      r32_s3200="${CKPT_ROOT}/stageA_depth_r32_3200/checkpoints/lora_step_003200.safetensors" \
      r64_s1600="${CKPT_ROOT}/stageA_depth_r64_3200/checkpoints/lora_step_001600.safetensors" \
      r64_s2400="${CKPT_ROOT}/stageA_depth_r64_3200/checkpoints/lora_step_002400.safetensors" \
      r64_s3200="${CKPT_ROOT}/stageA_depth_r64_3200/checkpoints/lora_step_003200.safetensors"
fi

# 1e. Gate 4 active-keys 4-clip x 2-seed role probes (Stage 2 finalists + 2022 c00 control)
if [[ ! -f "${EVAL_V2}/gate4_stage2_active/gate4_musiccoca_report.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1e: Active-keys Gate 4 (Stage 2 finalists)"
  echo "================================================================"
  .venv/bin/python scripts/eval_gate4_musiccoca.py \
    --checkpoint "${MERGED_S1}" \
    --magenta-home "${MAGENTA_HOME}" \
    --heldout-shards "${HELDOUT_G4[@]}" \
    --role-shards "${ROLE_SHARDS_G4[@]}" \
    --out-dir "${EVAL_V2}/gate4_stage2_active" \
    --seconds 15 \
    --seeds 42 1337 \
    --strengths 0.50 0.75 \
    --adapters \
      c00_s100="${CKPT_ROOT}/stageA_seq_tempffn_c00/checkpoints/lora_step_000100.safetensors"
fi

if [[ ! -f "${EVAL_V2}/gate4_2022_c00_active/gate4_musiccoca_report.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 1f: Active-keys Gate 4 (2022-only c00 control)"
  echo "================================================================"
  .venv/bin/python scripts/eval_gate4_musiccoca.py \
    --checkpoint "${MERGED_2022}" \
    --magenta-home "${MAGENTA_HOME}" \
    --heldout-shards "${HELDOUT_G4[@]}" \
    --role-shards "${ROLE_SHARDS_G4[@]}" \
    --out-dir "${EVAL_V2}/gate4_2022_c00_active" \
    --seconds 15 \
    --seeds 42 1337 \
    --strengths 0.25 0.50 0.75 \
    --adapters \
      c00_22_s100="${CKPT_ROOT}/exp_2022_seq_c00/checkpoints/lora_step_000100.safetensors"
fi

# ==============================================================================
# PART 2: Recover ONLY the 42 Stage A Tracks With Trapped Loud-Keys Slices
# ==============================================================================
echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] PART 2: 42-Track Loud-Keys Recovery -> ${SHARDS_PLUS_DIR}"
echo "================================================================"
mkdir -p "${PREP_PLUS}" "${SHARDS_PLUS_DIR}" "${PREP_PLUS}/flac_slices"

RECOVER_LIST="${PREP_PLUS}/recover_42_flacs.txt"
.venv/bin/python - "${RECOVER_LIST}" <<'PY'
import glob, json, sys
from pathlib import Path
from mrt3_goose.audio import build_track_id
from mrt3_goose.config import load_qa_config
from mrt3_goose.qa.bleed import classify_bucket

cfg = load_qa_config().bleed.buckets
trapped_tids = set()
for qf in sorted(glob.glob("data/stageA_prep/chunk_*/qa/qa_manifest.json")):
    for s in json.loads(Path(qf).read_text())["slices"]:
        ob = s["bucket"]
        nb = classify_bucket(
            s["stft_coherence"],
            s["silent_leakage_dbfs"],
            cfg,
            reverse_stft_coherence=s.get("reverse_stft_coherence", 0.0),
            other_rms_dbfs=s.get("other_rms_dbfs"),
            worst_5s_coherence=s.get("max_5s_coherence"),
        )
        if ob != "green" and nb == "green":
            trapped_tids.add(s["track_id"])

flacs = sorted(Path("data/raw_flac_stageA").glob("*.flac"))
matched = []
for f in flacs:
    tid = build_track_id(f.resolve())
    if tid in trapped_tids:
        matched.append(str(f.resolve()))

print(f"Identified {len(trapped_tids)} trapped track IDs -> matched {len(matched)} / {len(flacs)} raw FLACs")
assert len(matched) == len(trapped_tids) and len(matched) >= 40, (
    f"Track ID match mismatch: {len(matched)} != {len(trapped_tids)}"
)
Path(sys.argv[1]).write_text("\n".join(matched) + "\n", encoding="utf-8")
PY

mapfile -t RECOVER_FLACS < "${RECOVER_LIST}"
TOTAL_REC="${#RECOVER_FLACS[@]}"
CHUNK_SIZE=14

c_num=0
for (( s=0; s<TOTAL_REC; s+=CHUNK_SIZE )); do
  c_num=$((c_num + 1))
  e=$((s + CHUNK_SIZE))
  if [[ "${e}" -gt "${TOTAL_REC}" ]]; then
    e="${TOTAL_REC}"
  fi
  chunk_name="$(printf "chunk_r%02d" "${c_num}")"
  chunk_dir="${PREP_PLUS}/${chunk_name}"
  chunk_raw="${chunk_dir}/raw_links"
  chunk_stems="${chunk_dir}/stems"
  chunk_qa="${chunk_dir}/qa"
  done_marker="${chunk_dir}/.chunk_done"

  if [[ -f "${done_marker}" ]]; then
    echo ">>> [SKIP] ${chunk_name} already completed (${done_marker})"
    continue
  fi

  echo ""
  echo "----------------------------------------------------------------"
  echo " [$(date -u +%H:%M:%SZ)] ${chunk_name}: tracks $((s + 1))..${e} / ${TOTAL_REC}"
  echo "----------------------------------------------------------------"
  rm -rf "${chunk_raw}"
  mkdir -p "${chunk_raw}" "${chunk_stems}" "${chunk_qa}"

  for (( i=s; i<e; i++ )); do
    src="${RECOVER_FLACS[$i]}"
    ln -sf "${src}" "${chunk_raw}/$(basename "${src}")"
    echo "  + $(basename "${src}")"
  done

  echo "==> [${chunk_name} 1/4] Demixing ($((e - s)) tracks, profile=strict_clean_guitar)..."
  .venv/bin/mrt3-demix "${chunk_raw}" --out-dir "${chunk_stems}" --profile strict_clean_guitar --device cuda

  echo "==> [${chunk_name} 2/4] Vocal slicing + updated loud-keys QA..."
  .venv/bin/mrt3-qa "${chunk_stems}" --out-dir "${chunk_qa}" --write-slices
  du -sh "${chunk_stems}" "${chunk_qa}"

  echo "==> [${chunk_name} 2b/4] Reclaiming temporary stems..."
  rm -rf "${chunk_stems}"

  # Keep ONLY newly recovered green slices (not already present in immutable data/shards_stageA/)
  NEW_SLICE_COUNT="$(.venv/bin/python - "${chunk_qa}/qa_manifest.json" "${chunk_qa}/slices" "data/shards_stageA" <<'PY'
import json, shutil, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
slices_dir = Path(sys.argv[2])
existing_shards = Path(sys.argv[3])
kept_new = 0
skipped_old = 0
for s in manifest.get("slices", []):
    sid = s["slice_id"]
    sdir = slices_dir / sid
    if not sdir.is_dir():
        continue
    if s.get("bucket") != "green":
        shutil.rmtree(sdir)
        continue
    if (existing_shards / f"{sid}.npz").exists():
        shutil.rmtree(sdir)
        skipped_old += 1
        continue
    kept_new += 1
print(kept_new)
print(f"    Filtered {chunk_name if False else 'chunk'}: kept_new_green={kept_new}, skipped_existing_v1={skipped_old}", file=sys.stderr)
PY
)"
  if [[ "${NEW_SLICE_COUNT}" -gt 0 ]]; then
    echo "==> [${chunk_name} 3/4] Tokenizing ${NEW_SLICE_COUNT} newly recovered green slices -> ${SHARDS_PLUS_DIR}..."
    .venv/bin/mrt3-tokenize "${chunk_qa}/slices" \
      --qa-manifest "${chunk_qa}/qa_manifest.json" \
      --demix-profile strict_clean_guitar \
      --other-gain-db 0.0 \
      --backend jax \
      --style-workers "${WORKERS}" \
      --magenta-home "${MAGENTA_HOME}" \
      --checkpoint "${BASE_CKPT}" \
      --out-dir "${SHARDS_PLUS_DIR}"

    echo "==> [${chunk_name} 4/4] Archiving ${NEW_SLICE_COUNT} newly recovered green slices as lossless 48 kHz FLAC..."
    .venv/bin/python - "${chunk_qa}/slices" "${PREP_PLUS}/flac_slices" <<'PY'
import sys
from pathlib import Path
import soundfile as sf

src_root = Path(sys.argv[1])
dst_root = Path(sys.argv[2])
kept = 0
for sdir in sorted(p for p in src_root.iterdir() if p.is_dir()):
    odir = dst_root / sdir.name
    odir.mkdir(parents=True, exist_ok=True)
    for stem in ("guitar", "bass", "drums", "other"):
        wav = sdir / f"{stem}.wav"
        flc = odir / f"{stem}.flac"
        if wav.is_file() and not flc.is_file():
            data, sr = sf.read(str(wav), dtype="int32", always_2d=True)
            assert sr == 48000 and data.shape[1] == 2
            sf.write(str(flc), data, 48000, format="FLAC", subtype="PCM_24")
    kept += 1
print(f"    Archived {kept} newly recovered slices as lossless 48 kHz FLAC.")
PY
  else
    echo ">>> [${chunk_name}] 0 newly recovered green slices."
  fi

  rm -rf "${chunk_qa}/slices"
  touch "${done_marker}"
  df -h /workspace | tail -n 1
done

# ==============================================================================
# PART 3: Train & Evaluate Stage A+ (2022 + Stage A + Stage A+ = ~8.9 hrs!)
# ==============================================================================
SHARDS_ALL=(data/shards_2022 data/shards_stageA "${SHARDS_PLUS_DIR}")

# Auto-pick best rank (32 vs 64) from Part 1d on frozen v1_holdout_a_p0_ce
WINNING_RANK="$(.venv/bin/python - "${EVAL_V2}/diag_capacity_r32_vs_r64.json" <<'PY'
import json, sys
from pathlib import Path
f4 = json.loads(Path(sys.argv[1]).read_text())["finding4_input_listening"]
best_r32 = min(f4[k]["v1_holdout_a_p0_ce"] for k in ("r32_s1600", "r32_s2400", "r32_s3200"))
best_r64 = min(f4[k]["v1_holdout_a_p0_ce"] for k in ("r64_s1600", "r64_s2400", "r64_s3200"))
# Only adopt r=64 if it beats r=32 by >= 0.005 nats on frozen Holdout A
rank = 64 if (best_r32 - best_r64) >= 0.005 else 32
print(rank)
print(f"Rank choice from Part 1d: r32={best_r32:.4f} vs r64={best_r64:.4f} -> r={rank}", file=sys.stderr)
PY
)"
WINNING_ALPHA=$((WINNING_RANK * 2))

run_train_if_missing "${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42" "${BASE_CKPT}" "lora_step_003200.safetensors" \
  --shards-dir "${SHARDS_ALL[@]}" \
  --target-scope depth_decoder --rank "${WINNING_RANK}" --alpha "${WINNING_ALPHA}" --lr 5e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 3200 --save-every 400 --eval-every 400

if [[ ! -f "${PLUS_EVAL}/diag_stageA_plus_depth.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 3a: Stage A+ fp32 diag (val_v1_frozen + val_v2_extra!)"
  echo "================================================================"
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${BASE_CKPT}" \
    --shards-dir "${SHARDS_ALL[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --dtype float32 \
    --out-json "${PLUS_EVAL}/diag_stageA_plus_depth.json" \
    --adapters \
      sA_v1_s1400="${CKPT_ROOT}/stageA_depth_s42/checkpoints/lora_step_001400.safetensors" \
      sA_v1_r32_3200="${CKPT_ROOT}/stageA_depth_r32_3200/checkpoints/lora_step_003200.safetensors" \
      sAp_s1200="${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_001200.safetensors" \
      sAp_s1600="${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_001600.safetensors" \
      sAp_s2400="${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_002400.safetensors" \
      sAp_s3200="${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_003200.safetensors"
fi

MERGED_PLUS_S1="${PLUS_ROOT}/merged_stageA_plus_s1_best.safetensors"
BEST_PLUS_META="${PLUS_EVAL}/best_stage1_choice.json"
if [[ ! -f "${MERGED_PLUS_S1}" ]]; then
  .venv/bin/python - <<PY
import json
from pathlib import Path
from mrt3_goose.train.lora import load_lora_safetensors, merge_lora_to_safetensors

diag = json.loads(Path("${PLUS_EVAL}/diag_stageA_plus_depth.json").read_text())
f4 = diag["finding4_input_listening"]
cands = {
    "sAp_s1200": "${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_001200.safetensors",
    "sAp_s1600": "${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_001600.safetensors",
    "sAp_s2400": "${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_002400.safetensors",
    "sAp_s3200": "${PLUS_ROOT}/stageA_plus_depth_r${WINNING_RANK}_s42/checkpoints/lora_step_003200.safetensors",
}
best_key = "v1_holdout_a_p0_ce"
for k in cands:
    if best_key not in f4[k]:
        raise KeyError(f"Missing required selection key '{best_key}' for {k}")
best_label = min(cands.keys(), key=lambda k: f4[k][best_key])
best_path = Path(cands[best_label])
print(f"Selected best Stage A+ S1: {best_label} ({best_path}) -> {f4[best_label]}")
lora_params, cfg = load_lora_safetensors(best_path)
summary = merge_lora_to_safetensors(Path("${BASE_CKPT}"), lora_params, cfg, Path("${MERGED_PLUS_S1}"))
Path("${BEST_PLUS_META}").write_text(json.dumps({
    "best_label": best_label,
    "best_path": str(best_path),
    "rank": int("${WINNING_RANK}"),
    "metrics": f4[best_label],
    "merge_summary": summary,
}, indent=2) + "\n")
PY
fi

run_train_if_missing "${PLUS_ROOT}/stageA_plus_seq_c00" "${MERGED_PLUS_S1}" "lora_step_000400.safetensors" \
  --shards-dir "${SHARDS_ALL[@]}" \
  --target-scope temporal_decoder --no-self-attn --no-cross-attn \
  --rank 16 --alpha 32 --lr 3e-5 --seed 42 \
  --decoder-token-dropout 0.0 --frozen-style-prob 0.0 \
  --max-steps 400 --save-every 100 --eval-every 100

if [[ ! -f "${PLUS_EVAL}/diag_stageA_plus_seq.json" ]]; then
  .venv/bin/python scripts/diag_post_train.py \
    --checkpoint "${MERGED_PLUS_S1}" \
    --shards-dir "${SHARDS_ALL[@]}" \
    --holdout-manifest "${HOLDOUT_MANIFEST}" \
    --frozen-val-slices "${FROZEN_VAL}" \
    --dtype float32 \
    --strengths 0.25 0.50 0.75 \
    --out-json "${PLUS_EVAL}/diag_stageA_plus_seq.json" \
    --adapters \
      sAp_c00_s100="${PLUS_ROOT}/stageA_plus_seq_c00/checkpoints/lora_step_000100.safetensors" \
      sAp_c00_s200="${PLUS_ROOT}/stageA_plus_seq_c00/checkpoints/lora_step_000200.safetensors" \
      sAp_c00_s300="${PLUS_ROOT}/stageA_plus_seq_c00/checkpoints/lora_step_000300.safetensors"
fi

if [[ ! -f "${PLUS_EVAL}/gate4_stageA_plus/gate4_musiccoca_report.json" ]]; then
  echo ""
  echo "================================================================"
  echo " [$(date -u +%H:%M:%SZ)] PART 3b: Active-keys Gate 4 (Stage A+ finalists)"
  echo "================================================================"
  .venv/bin/python scripts/eval_gate4_musiccoca.py \
    --checkpoint "${MERGED_PLUS_S1}" \
    --magenta-home "${MAGENTA_HOME}" \
    --heldout-shards "${HELDOUT_G4[@]}" \
    --role-shards "${ROLE_SHARDS_G4[@]}" \
    --out-dir "${PLUS_EVAL}/gate4_stageA_plus" \
    --seconds 15 \
    --seeds 42 1337 \
    --strengths 0.50 0.75 \
    --adapters \
      sAp_c00_s100="${PLUS_ROOT}/stageA_plus_seq_c00/checkpoints/lora_step_000100.safetensors" \
      sAp_c00_s200="${PLUS_ROOT}/stageA_plus_seq_c00/checkpoints/lora_step_000200.safetensors"
fi

echo ""
echo "================================================================"
echo " [$(date -u +%H:%M:%SZ)] ALL STAGE A+ ABLATIONS, RECOVERY & EVALS COMPLETE!"
echo "================================================================"
