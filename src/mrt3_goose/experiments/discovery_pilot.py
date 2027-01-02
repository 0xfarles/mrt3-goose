"""Milestone D1–D4: 11-render guitar-free discovery pilot (`discovery_guide_sub_v1`).

Implements `MRT3_JAM_DISCOVERY_RESEARCH.md` §1 and Codex D0/Rev 2 sign-off invariants:
  - Pinned strictly to `run0_fingerprint_v1_rev2/prompt_candidates.json` (SHA-256 verified):
      * `ctx_I` (seed 42): Anchor A (`raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s004`,
        start 28.400 s, k=4 `[634, 805, 809, 565]`)
      * `ctx_II` (seed 1337): Contrast B3 (`raw_flac_stagea__2023_06_30_01_jive_i__s001`,
        start 41.003 s, k=4 `[140, 245, 277, 124]`)
      * Sealed Reserve C1 (`2026-08-28::good2b`) strictly excluded.
  - Hard budget ceiling of 11 local MLX renders (`max_retries=0`, single local worker lock,
    600 s cumulative active clock, 1 GiB storage cap, zero cache hits, 11 fresh encodes).
  - Warm-reset determinism gate (`A0 -> B -> A1` in ONE resident worker session):
      * Compares musical inputs, call-captured `(724, 21)` packed rows, PRNG key, output codes,
        raw PCM16, and WAV SHA-256 ONLY between `A0` and `A1`; verifies `B` independently;
        requires identical `worker_session_id` and pristine templates across all three.
      * Hard stop at 3/11 with exact first-mismatch coordinates on any failure.
      * Process loss after `A0` or `B` halts cleanly on `--resume` as a verifiable stopped
        study (0 extra slots); registration loss after `A1` completed in the same worker
        recovers cleanly with 0 extra slots!
  - Distinct-guide collapse check (allowing expected cross-context and `A1` matches),
    `T` vs `PK` `[0, d)` codebooks & `[0, d * 1920)` PCM16 prefix verification, `T` vs `P`
    codec tail logging, descriptive `v1.0.1` diagnostics + objective onset, verifiable stopped
    state on any early halt, and standalone read-only verifier.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, read_audio_stereo_48k
from mrt3_goose.experiments.catalog import (
    ANALYSIS_RECORD_SCHEMA,
    ExperimentCatalog,
    make_analysis_key,
    make_comparison_key,
)
from mrt3_goose.experiments.discovery_audition import (
    _DISCOVERY_ID_ANY_RE,
    prepare_discovery_audition_queues,
    render_discovery_excerpt_wav_bytes,
    validate_discovery_audition_files,
)
from mrt3_goose.experiments.discovery_bundle import (
    DISCOVERY_ARMS,
    practice_studio_launcher_revision,
    verify_cross_arm_sends,
    verify_discovery_drive_evidence,
    verify_staged_discovery_bundle,
)
from mrt3_goose.experiments.fingerprint import extract_fingerprint_v1
from mrt3_goose.experiments.mlx_driver import (
    CODEBOOK_VOCAB_SIZE,
    DEFAULT_DAD_ALPHA,
    DEFAULT_MODEL_NAME,
    DEFAULT_ROLE,
    DEFAULT_STYLE_RVQ_LEVELS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    FRAME_HOP_SAMPLES,
    PACKED_TOKEN_OFFSET,
    OfflineMlxDriver,
    collect_runtime_digests,
    compile_performance_schedule,
    expected_cfg_bins,
    hash_mlx_state_template,
    verify_call_trace_against_schedule,
    verify_mlxfn_step_args,
)
from mrt3_goose.experiments.run1 import (
    DEFAULT_PRACTICE_STUDIO_ROOT,
    _verify_controls_jsonl_file,
)
from mrt3_goose.experiments.run2 import (
    ESTIMATED_TAKE_RESERVE_BYTES,
    StudyExecutionLock,
    _dir_size_bytes,
    _find_completed_attempt,
    _ledger_reservation_status,
    _load_cumulative_active_sec,
    _load_strict_int_npy,
    _next_attempt_id,
    _read_budget_ledger_entries,
    _save_cumulative_active_sec,
)
from mrt3_goose.experiments.schema import (
    EXTRACTOR_VERSION,
    atomic_write_json,
    atomic_write_text,
    canonical_json_bytes,
    relpath_str,
    sha256_array,
    sha256_file,
    sha256_pcm_48k,
)

DISCOVERY_STUDY_ID = "discovery_guide_sub_v1"
DISCOVERY_MILESTONE = "Phase5_Discovery_Pilot_1"
DISCOVERY_NUM_STEPS = 724
DISCOVERY_BASELINE_CFG: dict[str, float] = {"musiccoca": 1.4, "audio": 1.2, "role": 3.6}
DISCOVERY_MAX_NEW_RENDERS = 11
DISCOVERY_MAX_RETRIES = 0
DISCOVERY_MAX_ELAPSED_SEC = 600.0
DISCOVERY_MAX_STORAGE_BYTES = 1 * 1024**3  # 1 GiB
DISCOVERY_CHECK_STEPS: tuple[int, ...] = (0, 96, 97, 99, 100, 723)
OBJECTIVE_ONSET_THRESHOLD_DBFS = -55.0

# Pinned strictly from `data/eval/experiments/run0_fingerprint_v1_rev2/prompt_candidates.json`
REQUIRED_PROMPT_SOURCE_STUDY = "run0_fingerprint_v1_rev2"
PINNED_PROMPT_CANDIDATES_SHA256 = (
    "48b10aaad703fe4af5da31c149339ae20e37381c236d3b766d57a25e456ebfd1"
)
PINNED_ANCHOR_A = {
    "slice_id": "raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s004",
    "recording_group_id": "2026-04-10::big modern",
    "start_sec": 28.4,
    "duration_sec": 10.0,
    "window_pcm_sha256": "fa416b3e2862f955bdea7a7ed1228d25ec5c84df00844767357d0974139d2ec2",
    "codes_12": [634, 805, 809, 565, 464, 143, 406, 247, 914, 444, 694, 164],
    "effective_k4": [634, 805, 809, 565],
    "seed": 42,
    "label": "Anchor A (Big Modern, 28.400 s)",
}
PINNED_CONTRAST_B3 = {
    "candidate_id": "B3",
    "slice_id": "raw_flac_stagea__2023_06_30_01_jive_i__s001",
    "recording_group_id": "2023-06-30::jive i",
    "start_sec": 41.003,
    "duration_sec": 10.0,
    "window_pcm_sha256": "cb35c74ab5e6d49f5214c58f4f18e7bbbd605c4131042dc2d5496a53fc2fd153",
    "codes_12": [140, 245, 277, 124, 107, 594, 577, 634, 240, 985, 523, 700],
    "effective_k4": [140, 245, 277, 124],
    "seed": 1337,
    "label": "Contrast B3 (Jive I, 41.003 s)",
}
PINNED_RESERVE_C1 = {
    "candidate_id": "C1",
    "slice_id": "raw_flac_cotter26__2026_08_28_red_rocks_11_good2b__s001",
    "recording_group_id": "2026-08-28::good2b",
    "effective_k4": [55, 849, 560, 812],
}


def load_pinned_discovery_prompts(
    experiments_root: Path,
    *,
    verify_pinned_digest: bool = True,
) -> dict[str, Any]:
    """Strictly load & verify Anchor A, Contrast B3, & sealed C1 from `run0_fingerprint_v1_rev2`.

    Rejects any older study, fallback path, or altered slice/window/code BEFORE dispatch!
    """
    exp_root = Path(experiments_root).resolve()
    cand_path = exp_root / REQUIRED_PROMPT_SOURCE_STUDY / "prompt_candidates.json"
    assert cand_path.is_file(), (
        f"Missing required {REQUIRED_PROMPT_SOURCE_STUDY}/prompt_candidates.json at {cand_path}"
    )
    cand_sha = sha256_file(cand_path)
    if verify_pinned_digest:
        assert cand_sha == PINNED_PROMPT_CANDIDATES_SHA256, (
            f"prompt_candidates.json SHA-256 mismatch: {cand_sha} != "
            f"{PINNED_PROMPT_CANDIDATES_SHA256}"
        )
    doc = json.loads(cand_path.read_text(encoding="utf-8"))

    a = doc["anchor_A"]
    b = next(
        (c for c in doc.get("contrast_B_candidates", []) if c.get("candidate_id") == "B3"),
        None,
    )
    c1 = next(
        (c for c in doc.get("reserve_C_candidates_sealed", []) if c.get("candidate_id") == "C1"),
        None,
    )
    assert b is not None and c1 is not None, "Missing B3 or sealed C1 in run0_fingerprint_v1_rev2"

    # Strict equality checks against pinned R0 rev2 values
    assert str(a["slice_id"]) == PINNED_ANCHOR_A["slice_id"]
    assert str(a["recording_group_id"]) == PINNED_ANCHOR_A["recording_group_id"]
    assert abs(float(a["start_sec"]) - float(PINNED_ANCHOR_A["start_sec"])) <= 1e-6
    assert abs(float(a["duration_sec"]) - float(PINNED_ANCHOR_A["duration_sec"])) <= 1e-6
    assert str(a["window_pcm_sha256"]) == PINNED_ANCHOR_A["window_pcm_sha256"]
    assert [int(x) for x in a["codes_12"]] == PINNED_ANCHOR_A["codes_12"]
    assert [int(x) for x in a["effective_k4"]] == PINNED_ANCHOR_A["effective_k4"]

    assert str(b["slice_id"]) == PINNED_CONTRAST_B3["slice_id"]
    assert str(b["recording_group_id"]) == PINNED_CONTRAST_B3["recording_group_id"]
    assert abs(float(b["start_sec"]) - float(PINNED_CONTRAST_B3["start_sec"])) <= 1e-6
    assert abs(float(b["duration_sec"]) - float(PINNED_CONTRAST_B3["duration_sec"])) <= 1e-6
    assert str(b["window_pcm_sha256"]) == PINNED_CONTRAST_B3["window_pcm_sha256"]
    assert [int(x) for x in b["codes_12"]] == PINNED_CONTRAST_B3["codes_12"]
    assert [int(x) for x in b["effective_k4"]] == PINNED_CONTRAST_B3["effective_k4"]

    assert str(c1["slice_id"]) == PINNED_RESERVE_C1["slice_id"]
    assert str(c1["recording_group_id"]) == PINNED_RESERVE_C1["recording_group_id"]
    assert [int(x) for x in c1["effective_k4"]] == PINNED_RESERVE_C1["effective_k4"]
    assert str(a["recording_group_id"]) != str(c1["recording_group_id"])
    assert str(b["recording_group_id"]) != str(c1["recording_group_id"])

    return {
        "source_study": REQUIRED_PROMPT_SOURCE_STUDY,
        "prompt_candidates_sha256": cand_sha,
        "ctx_I": {
            "context_id": "ctx_I",
            "prompt_key": "anchor_A",
            "prompt_label": PINNED_ANCHOR_A["label"],
            "seed": int(PINNED_ANCHOR_A["seed"]),
            "slice_id": str(a["slice_id"]),
            "slice_relpath": str(a["slice_relpath"]),
            "recording_group_id": str(a["recording_group_id"]),
            "start_sec": float(a["start_sec"]),
            "duration_sec": float(a["duration_sec"]),
            "window_pcm_sha256": str(a["window_pcm_sha256"]),
            "codes_12": [int(x) for x in a["codes_12"]],
            "effective_k4": [int(x) for x in a["effective_k4"]],
        },
        "ctx_II": {
            "context_id": "ctx_II",
            "prompt_key": "contrast_B",
            "candidate_id": "B3",
            "prompt_label": PINNED_CONTRAST_B3["label"],
            "seed": int(PINNED_CONTRAST_B3["seed"]),
            "slice_id": str(b["slice_id"]),
            "slice_relpath": str(b["slice_relpath"]),
            "recording_group_id": str(b["recording_group_id"]),
            "start_sec": float(b["start_sec"]),
            "duration_sec": float(b["duration_sec"]),
            "window_pcm_sha256": str(b["window_pcm_sha256"]),
            "codes_12": [int(x) for x in b["codes_12"]],
            "effective_k4": [int(x) for x in b["effective_k4"]],
        },
        "reserve_C_sealed": {
            "candidate_id": "C1",
            "slice_id": str(c1["slice_id"]),
            "recording_group_id": str(c1["recording_group_id"]),
            "effective_k4": [int(x) for x in c1["effective_k4"]],
            "strictly_excluded": True,
        },
    }


def build_discovery_trial_plan(
    *,
    study_id: str,
    prompts: dict[str, Any],
    bundle: dict[str, Any],
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Build exact 11-trial plan: 3-take warm-reset gate (`A0, B, A1`) + 8 balanced expansion."""
    c_group = str(prompts["reserve_C_sealed"]["recording_group_id"])
    c_k4 = [int(x) for x in prompts["reserve_C_sealed"]["effective_k4"]]

    def _make_row(
        *,
        order_index: int,
        stage: int,
        ctx_id: str,
        arm: str,
        is_gate_repeat: bool,
        gate_role: str | None,
    ) -> dict[str, Any]:
        pcfg = prompts[ctx_id]
        assert str(pcfg["recording_group_id"]) != c_group
        assert [int(x) for x in pcfg["effective_k4"]] != c_k4
        tid = (
            f"{study_id}__gate_warm_repeat__{ctx_id}__{arm}"
            if is_gate_repeat
            else f"{study_id}__{ctx_id}__{arm}"
        )
        return {
            "study_id": study_id,
            "trial_id": tid,
            "pilot": "discovery_guide_sub",
            "order_index": order_index,
            "stage": stage,
            "block_id": ctx_id,
            "context_id": ctx_id,
            "arm": arm,
            "is_gate_repeat": bool(is_gate_repeat),
            "gate_role": gate_role,
            "prompt_key": str(pcfg["prompt_key"]),
            "prompt_label": str(pcfg["prompt_label"]),
            "prompt_id": str(pcfg["slice_relpath"]),
            "prompt_slice_id": str(pcfg["slice_id"]),
            "prompt_start_sec": float(pcfg["start_sec"]),
            "prompt_window_pcm_sha256": str(pcfg["window_pcm_sha256"]),
            "recording_group_id": str(pcfg["recording_group_id"]),
            "prompt_k4": [int(x) for x in pcfg["effective_k4"]],
            "style_codes_raw": [int(x) for x in pcfg["codes_12"]],
            "style_rvq_levels": DEFAULT_STYLE_RVQ_LEVELS,
            "seed": int(pcfg["seed"]),
            "model_name": model_name,
            "role": DEFAULT_ROLE,
            "cfg_scales": dict(DISCOVERY_BASELINE_CFG),
            "window_start_step": 0,
            "window_end_step": 0,
            "window_audio_cfg": float(DISCOVERY_BASELINE_CFG["audio"]),
            "dad_alpha": DEFAULT_DAD_ALPHA,
            "temperature": DEFAULT_TEMPERATURE,
            "top_k": DEFAULT_TOP_K,
            "guide_track_source": str(bundle["fixtures"][arm]["relpath"]),
            "drive_arm": arm,
            "status": "planned",
        }

    # Gate slots 1..3: A0 (ctx_I/PK), B (ctx_II/K), A1 (ctx_I/PK warm repeat)
    rows: list[dict[str, Any]] = [
        _make_row(
            order_index=1, stage=1, ctx_id="ctx_I", arm="PK",
            is_gate_repeat=False, gate_role="A0_cold",
        ),
        _make_row(
            order_index=2, stage=1, ctx_id="ctx_II", arm="K",
            is_gate_repeat=False, gate_role="B_stress",
        ),
        _make_row(
            order_index=3, stage=1, ctx_id="ctx_I", arm="PK",
            is_gate_repeat=True, gate_role="A1_warm_repeat",
        ),
    ]

    # Balanced independently seeded expansion across remaining 4 ctx_I & 4 ctx_II cells
    exp_seed = int(hashlib.sha256(f"{study_id}::exec_order".encode()).hexdigest()[:12], 16)
    rng = random.Random(exp_seed)
    rem_i = ["Z", "P", "K", "T"]
    rem_ii = ["Z", "P", "PK", "T"]
    rng.shuffle(rem_i)
    rng.shuffle(rem_ii)
    start_with_i = bool(rng.randint(0, 1))
    interleaved: list[tuple[str, str]] = []
    for a_i, a_ii in zip(rem_i, rem_ii, strict=True):
        if start_with_i:
            interleaved.append(("ctx_I", a_i))
            interleaved.append(("ctx_II", a_ii))
        else:
            interleaved.append(("ctx_II", a_ii))
            interleaved.append(("ctx_I", a_i))

    for offset, (ctx_id, arm) in enumerate(interleaved, 4):
        rows.append(
            _make_row(
                order_index=offset,
                stage=2,
                ctx_id=ctx_id,
                arm=arm,
                is_gate_repeat=False,
                gate_role=None,
            )
        )
    assert len(rows) == 11
    return rows


def compute_objective_onset_sec(
    pcm_48k: np.ndarray, *, threshold_dbfs: float = OBJECTIVE_ONSET_THRESHOLD_DBFS
) -> float | None:
    """First of two adjacent 40 ms (1,920-sample) stereo blocks > -55 dBFS RMS, or None."""
    arr = np.asarray(pcm_48k, dtype=np.float64)
    n_blocks = arr.shape[0] // FRAME_HOP_SAMPLES
    if n_blocks < 2:
        return None
    thresh_lin_sq = float(10.0 ** (float(threshold_dbfs) / 10.0))
    blocks = arr[: n_blocks * FRAME_HOP_SAMPLES].reshape(
        n_blocks, FRAME_HOP_SAMPLES, TARGET_CHANNELS
    )
    mean_sq = np.mean(blocks * blocks, axis=(1, 2))
    above = mean_sq > thresh_lin_sq
    both = above[:-1] & above[1:]
    hits = np.flatnonzero(both)
    if hits.size == 0:
        return None
    return round(float(int(hits[0]) * FRAME_HOP_SAMPLES) / float(TARGET_SAMPLE_RATE), 4)


def compare_warm_reset_pair(
    *,
    a0_input_tokens: np.ndarray,
    a1_input_tokens: np.ndarray,
    a0_packed_rows: np.ndarray,
    a1_packed_rows: np.ndarray,
    a0_prng_key_u32: list[int],
    a1_prng_key_u32: list[int],
    a0_controls_sha256: str,
    a1_controls_sha256: str,
    a0_observed_scalars: dict[str, dict[str, Any]],
    a1_observed_scalars: dict[str, dict[str, Any]],
    a0_all_codes: np.ndarray,
    a1_all_codes: np.ndarray,
    a0_pcm: np.ndarray,
    a1_pcm: np.ndarray,
    a0_wav_sha256: str,
    a1_wav_sha256: str,
    worker_sessions: dict[str, str],
    template_hashes: dict[str, str | None],
) -> dict[str, Any]:
    """Zero-tolerance comparison ONLY between A0 and A1 (plus shared worker/template checks).

    Returns exact first-mismatch coordinates `(stage, step, depth, channel, sample_index)` on
    any failure.
    """
    first_mismatch: dict[str, Any] | None = None

    def _record_first(stage: str, **coords: Any) -> None:
        nonlocal first_mismatch
        if first_mismatch is None:
            first_mismatch = {"stage": stage, **coords}

    ws_unique = sorted(set(worker_sessions.values()))
    ws_match = len(ws_unique) == 1 and bool(ws_unique[0])
    if not ws_match:
        _record_first("worker_session", worker_sessions=worker_sessions)

    model_before_vals = [
        v for k, v in template_hashes.items() if k.startswith("model_before_") and v is not None
    ]
    model_after_items = [
        (k, v)
        for k, v in template_hashes.items()
        if k.startswith("model_") and not k.startswith("model_before_")
    ]
    model_after_vals = [v for _, v in model_after_items if v is not None]
    missing_after_when_before_present = bool(model_before_vals) and any(
        v is None for _, v in model_after_items
    )
    all_model_vals = model_before_vals + model_after_vals
    model_tpl_const = (not missing_after_when_before_present) and (len(set(all_model_vals)) <= 1)

    enc_vals = [v for k, v in template_hashes.items() if k.startswith("encoder_") and v is not None]
    enc_tpl_const = len(set(enc_vals)) <= 1
    if not model_tpl_const:
        _record_first("model_initial_state_template", hashes=template_hashes)
    if not enc_tpl_const:
        _record_first("encoder_initial_state_template", hashes=template_hashes)

    prng_eq = list(a0_prng_key_u32) == list(a1_prng_key_u32)
    if not prng_eq:
        _record_first("prng_key", a0=a0_prng_key_u32, a1=a1_prng_key_u32)

    ctrl_eq = str(a0_controls_sha256) == str(a1_controls_sha256)
    if not ctrl_eq:
        _record_first("controls_jsonl", a0_sha=a0_controls_sha256, a1_sha=a1_controls_sha256)

    obs_scalars_eq = (
        len(a0_observed_scalars) == DISCOVERY_NUM_STEPS
        and len(a1_observed_scalars) == DISCOVERY_NUM_STEPS
        and a0_observed_scalars == a1_observed_scalars
    )
    if not obs_scalars_eq:
        mismatch_info: dict[str, Any] = {
            "a0_steps": len(a0_observed_scalars),
            "a1_steps": len(a1_observed_scalars),
        }
        for step_i in range(DISCOVERY_NUM_STEPS):
            sk = str(step_i)
            r0 = a0_observed_scalars.get(sk)
            r1 = a1_observed_scalars.get(sk)
            if r0 != r1:
                mismatch_info = {"step": step_i, "a0": r0, "a1": r1}
                break
        _record_first("observed_scalars", **mismatch_info)

    inp_eq = bool(np.array_equal(a0_input_tokens, a1_input_tokens))
    if not inp_eq:
        diffs = np.argwhere(a0_input_tokens != a1_input_tokens)
        step, depth = int(diffs[0, 0]), int(diffs[0, 1])
        _record_first(
            "input_tokens",
            step=step,
            depth=depth,
            a0_val=int(a0_input_tokens[step, depth]),
            a1_val=int(a1_input_tokens[step, depth]),
        )

    packed_eq = bool(np.array_equal(a0_packed_rows, a1_packed_rows))
    if not packed_eq:
        diffs = np.argwhere(a0_packed_rows != a1_packed_rows)
        step, slot = int(diffs[0, 0]), int(diffs[0, 1])
        _record_first(
            "packed_conditioning",
            step=step,
            slot=slot,
            a0_val=int(a0_packed_rows[step, slot]),
            a1_val=int(a1_packed_rows[step, slot]),
        )

    codes_eq = bool(np.array_equal(a0_all_codes, a1_all_codes))
    if not codes_eq:
        diffs = np.argwhere(a0_all_codes != a1_all_codes)
        step, depth = int(diffs[0, 0]), int(diffs[0, 1])
        _record_first(
            "output_codes",
            step=step,
            depth=depth,
            a0_val=int(a0_all_codes[step, depth]),
            a1_val=int(a1_all_codes[step, depth]),
        )

    pcm_eq = bool(np.array_equal(a0_pcm, a1_pcm))
    if not pcm_eq:
        diffs = np.argwhere(a0_pcm != a1_pcm)
        sample_idx, ch = int(diffs[0, 0]), int(diffs[0, 1])
        _record_first(
            "decoded_pcm16",
            sample_index=sample_idx,
            step=sample_idx // FRAME_HOP_SAMPLES,
            channel=ch,
            a0_val=float(a0_pcm[sample_idx, ch]),
            a1_val=float(a1_pcm[sample_idx, ch]),
        )

    wav_eq = str(a0_wav_sha256) == str(a1_wav_sha256)
    if not wav_eq:
        _record_first("wav_bytes", a0_sha=a0_wav_sha256, a1_sha=a1_wav_sha256)

    passed = bool(
        ws_match
        and model_tpl_const
        and enc_tpl_const
        and prng_eq
        and ctrl_eq
        and obs_scalars_eq
        and inp_eq
        and packed_eq
        and codes_eq
        and pcm_eq
        and wav_eq
    )
    return {
        "passed": passed,
        "worker_session_constant": ws_match,
        "worker_session_id": ws_unique[0] if ws_match else None,
        "model_template_constant": model_tpl_const,
        "encoder_template_constant": enc_tpl_const,
        "prng_key_exact": prng_eq,
        "controls_exact": ctrl_eq,
        "observed_scalars_exact": obs_scalars_eq,
        "input_tokens_exact": inp_eq,
        "packed_conditioning_exact": packed_eq,
        "output_codes_exact": codes_eq,
        "decoded_pcm16_exact": pcm_eq,
        "wav_file_sha256_exact": wav_eq,
        "first_mismatch": first_mismatch,
    }


def _build_discovery_schedule() -> dict[str, Any]:
    return compile_performance_schedule(
        {
            "num_frames": DISCOVERY_NUM_STEPS,
            "baseline_cfg": dict(DISCOVERY_BASELINE_CFG),
            "window_start_step": 0,
            "window_end_step": 0,
            "window_audio_cfg": float(DISCOVERY_BASELINE_CFG["audio"]),
            "role": DEFAULT_ROLE,
            "dad_alpha": DEFAULT_DAD_ALPHA,
            "temperature": DEFAULT_TEMPERATURE,
            "top_k": DEFAULT_TOP_K,
            "style_rvq_levels": DEFAULT_STYLE_RVQ_LEVELS,
        }
    )


def _resolve_d2_practice_studio_revision(study_dir: Path, ps_root: Path) -> str:
    """Return the recorded D2 capture Practice Studio revision, falling back to live checkout."""
    d2_sum_path = Path(study_dir) / "d2_studio_summary.json"
    if d2_sum_path.is_file():
        doc = json.loads(d2_sum_path.read_text(encoding="utf-8"))
        rev = str(doc.get("practice_studio_revision") or "").strip()
        assert rev, f"Empty practice_studio_revision in {d2_sum_path}"
        receipts_dir = Path(study_dir) / "mcp_receipts"
        for arm in DISCOVERY_ARMS:
            rc_path = receipts_dir / f"arm_{arm.lower()}.json"
            if rc_path.is_file():
                rc_doc = json.loads(rc_path.read_text(encoding="utf-8"))
                assert str(rc_doc.get("practice_studio_revision") or "") == rev, (
                    f"Practice Studio revision mismatch between {d2_sum_path} ({rev!r}) "
                    f"and {rc_path} ({rc_doc.get('practice_studio_revision')!r})"
                )
        return rev
    return practice_studio_launcher_revision(ps_root)


def build_discovery_dry_run_manifest(
    *,
    study_id: str = DISCOVERY_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    practice_studio_root: Path = DEFAULT_PRACTICE_STUDIO_ROOT,
    model_name: str = DEFAULT_MODEL_NAME,
    magenta_home: Path | None = None,
    verify_pinned_prompt_digest: bool = True,
) -> dict[str, Any]:
    """Verify D2 Studio evidence, pinned prompts, schedule, & plan and write dry_run_manifest.json.

    Strictly ZERO MLX model loads, ZERO MLX renders, and ZERO writes to `catalog.sqlite` or any
    existing study!
    """
    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    sdir = exp_root / study_id
    ps_root = Path(practice_studio_root).resolve()

    prompts = load_pinned_discovery_prompts(
        exp_root, verify_pinned_digest=verify_pinned_prompt_digest
    )
    bundle = verify_staged_discovery_bundle(sdir)
    expected_rev = _resolve_d2_practice_studio_revision(sdir, ps_root)

    # Verify all 5 MCP evidence dirs (surface: "window") & cross-arm sends
    mcp_ev_root = sdir / "drive_evidence" / "mcp"
    mcp_summary: dict[str, dict[str, Any]] = {}
    mcp_sends: dict[str, np.ndarray] = {}
    for arm in DISCOVERY_ARMS:
        ev = verify_discovery_drive_evidence(
            mcp_ev_root / arm,
            arm=arm,
            bundle=bundle,
            study_dir=sdir,
            expected_surface="window",
            expected_git_commit=expected_rev,
        )
        mcp_summary[arm] = {
            "surface": ev["surface"],
            "run_id": ev["run_id"],
            "manifest_sha256": ev["manifest_sha256"],
            "model_pcm_sha256": ev["model_pcm_sha256"],
            "monitor_pcm_sha256": ev["monitor_pcm_sha256"],
            "model_oracle_max_abs_err": ev["model_oracle_max_abs_err"],
            "monitor_oracle_max_abs_err": ev["monitor_oracle_max_abs_err"],
        }
        mcp_sends[arm] = ev["model_pcm"]

    stems_dir = sdir / "fixtures" / "stems"
    pad_pcm, _ = sf.read(str(stems_dir / "pad.wav"), dtype="float32", always_2d=True)
    drums_pcm, _ = sf.read(str(stems_dir / "drums.wav"), dtype="float32", always_2d=True)
    taper_pcm, _ = sf.read(str(stems_dir / "drums_taper_29s.wav"), dtype="float32", always_2d=True)
    cross_arm = verify_cross_arm_sends(
        mcp_sends, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=taper_pcm
    )

    # Verify offscreen CLI cross-check parity on PK & T if staged
    cli_ev_root = sdir / "drive_evidence" / "cli_crosscheck"
    cli_parity: dict[str, dict[str, Any]] = {}
    for arm in ("PK", "T"):
        cdir = cli_ev_root / arm
        if cdir.is_dir():
            cv = verify_discovery_drive_evidence(
                cdir,
                arm=arm,
                bundle=bundle,
                study_dir=sdir,
                expected_surface="offscreen",
                expected_git_commit=expected_rev,
            )
            assert cv["model_pcm_sha256"] == mcp_summary[arm]["model_pcm_sha256"]
            assert cv["monitor_pcm_sha256"] == mcp_summary[arm]["monitor_pcm_sha256"]
            cli_parity[arm] = {
                "surface": "offscreen",
                "matches_mcp_window_bit_exact": True,
                "model_pcm_sha256": cv["model_pcm_sha256"],
                "monitor_pcm_sha256": cv["monitor_pcm_sha256"],
            }

    schedule = _build_discovery_schedule()
    plan = build_discovery_trial_plan(
        study_id=study_id, prompts=prompts, bundle=bundle, model_name=model_name
    )
    # Static binary digests only (zero MLX model loading!)
    runtime_digests = collect_runtime_digests(
        model_name, magenta_home=magenta_home, repo_root=root
    )

    manifest_doc: dict[str, Any] = {
        "schema": "mrt3.experiment.discovery_dry_run_manifest.v1",
        "dry_run": True,
        "mlx_renders_executed": 0,
        "catalog_writes_executed": 0,
        "study_id": study_id,
        "milestone": DISCOVERY_MILESTONE,
        "extractor_version": EXTRACTOR_VERSION,
        "practice_studio_revision": expected_rev,
        "mrt3_goose_git_commit": str(runtime_digests.get("mrt3_goose_git_commit") or "unknown"),
        "model_name": model_name,
        "runtime_digests": runtime_digests,
        "prompts": prompts,
        "fixed_controls": {
            "num_frames": DISCOVERY_NUM_STEPS,
            "role": DEFAULT_ROLE,
            "cfg_scales": dict(DISCOVERY_BASELINE_CFG),
            "analytical_expected_cfg_bins": expected_cfg_bins(DISCOVERY_BASELINE_CFG),
            "window_start_step": 0,
            "window_end_step": 0,
            "window_audio_cfg": float(DISCOVERY_BASELINE_CFG["audio"]),
            "dad_alpha": DEFAULT_DAD_ALPHA,
            "temperature": DEFAULT_TEMPERATURE,
            "top_k": DEFAULT_TOP_K,
            "style_rvq_levels": DEFAULT_STYLE_RVQ_LEVELS,
            "controls_sha256": schedule["controls_sha256"],
        },
        "budgets": {
            "max_new_renders_ceiling": DISCOVERY_MAX_NEW_RENDERS,
            "max_retries": DISCOVERY_MAX_RETRIES,
            "max_elapsed_sec": DISCOVERY_MAX_ELAPSED_SEC,
            "max_storage_bytes": DISCOVERY_MAX_STORAGE_BYTES,
            "fresh_encodes_planned": 11,
            "output_cache_hits_allowed": 0,
        },
        "surfaces_verified": {
            "mcp_window_arms": list(DISCOVERY_ARMS),
            "oracle_float32_arms": list(DISCOVERY_ARMS),
            "cli_offscreen_crosscheck_arms": sorted(cli_parity.keys()),
        },
        "mcp_drive_evidence": mcp_summary,
        "cli_crosscheck_parity": cli_parity,
        "cross_arm_preflight": cross_arm,
        "execution_order": [
            {
                "order_index": tr["order_index"],
                "stage": tr["stage"],
                "trial_id": tr["trial_id"],
                "context_id": tr["context_id"],
                "arm": tr["arm"],
                "seed": tr["seed"],
                "prompt_key": tr["prompt_key"],
                "is_gate_repeat": tr["is_gate_repeat"],
                "gate_role": tr["gate_role"],
            }
            for tr in plan
        ],
        "blind_ballot_policy": {
            "primary_window_sec": [0.0, 24.0],
            "primary_total_clips": 12,
            "primary_hidden_repeats": 2,
            "min_repeat_separation": 4,
            "gate_repeat_A1_excluded": True,
            "min_keep_span_sec": 20.0,
            "default_span_sec": [0.0, 24.0],
            "rescue_window_sec": [4.0, 28.0],
            "rescue_total_clips": 10,
            "rescue_requires_primary_locked": True,
            "archive_isolated": True,
        },
    }
    atomic_write_json(sdir / "dry_run_manifest.json", manifest_doc)
    return manifest_doc


def _reconcile_discovery_ledger_with_attempts(
    *,
    study_dir: Path,
    ledger_path: Path,
    plan: list[dict[str, Any]],
    max_new_renders: int,
    require_non_empty: bool = True,
) -> dict[str, Any]:
    """Strict 1-to-1 ledger <-> attempt verification plus Gate (1..3) -> Expansion (4..11) order."""
    valid_stems_by_tid: dict[str, str] = {}
    stage_by_stem: dict[str, int] = {}
    tid_by_stem: dict[str, str] = {}
    gate_tids: set[str] = set()
    expansion_tids: set[str] = set()
    for tr in plan:
        tid = str(tr["trial_id"])
        stem = _discovery_take_stem(tr)
        valid_stems_by_tid[tid] = stem
        stage_by_stem[stem] = int(tr["stage"])
        tid_by_stem[stem] = tid
        if int(tr["stage"]) == 1:
            gate_tids.add(tid)
        else:
            expansion_tids.add(tid)

    attempts_root = study_dir / "attempts"
    durable_attempts: list[dict[str, Any]] = []
    if attempts_root.is_dir():
        for tdir in sorted(p for p in attempts_root.iterdir() if p.is_dir()):
            tid = tdir.name
            assert tid in valid_stems_by_tid, f"Unexpected trial dir: {tid}"
            a_dirs = sorted(p for p in tdir.iterdir() if p.is_dir())
            # Zero automatic retries -> at most 1 attempt dir per trial unless explicitly tested
            for idx_num, adir in enumerate(a_dirs, 1):
                aid = f"{tid}__attempt_{idx_num}"
                assert adir.name == aid, f"Malformed attempt dir {adir.name} != {aid}"
                mf = adir / "manifest.json"
                assert mf.is_file(), f"Missing manifest: {mf}"
                doc = json.loads(mf.read_text(encoding="utf-8"))
                durable_attempts.append(
                    {
                        "trial_id": tid,
                        "attempt_id": aid,
                        "status": str(doc.get("status") or ""),
                        "expected_stem": valid_stems_by_tid[tid],
                        "doc": doc,
                    }
                )

    entries = _read_budget_ledger_entries(ledger_path)
    if not entries:
        if require_non_empty:
            raise AssertionError(f"Empty or missing discovery budget ledger: {ledger_path}")
        for item in durable_attempts:
            if item["status"] == "completed" or item["doc"].get("budget_charged") is not False:
                raise RuntimeError(
                    f"Damaged/missing ledger: attempt {item['attempt_id']} has no reservation"
                )
        return {"dispatched": 0, "completed": 0, "failed": 0, "gate_worker_sessions": {}}

    dispatched_order: list[str] = []
    dispatched_by_id: dict[str, dict[str, Any]] = {}
    terminal_by_id: dict[str, dict[str, Any]] = {}
    expected_slot = 1
    for idx, ev in enumerate(entries, 1):
        rid = str(ev.get("reservation_id") or "")
        st = str(ev.get("status") or "")
        stem = str(ev.get("take_stem") or "")
        ckey = str(ev.get("cache_key_sha256") or "")
        assert rid and stem and ckey, f"Ledger line {idx} missing required keys"
        assert stem in stage_by_stem, f"Ledger line {idx} unknown take_stem {stem!r}"
        if st == "dispatched":
            assert rid not in dispatched_by_id, f"Duplicate dispatch {rid}"
            assert ev.get("slot_number") == expected_slot and not isinstance(
                ev.get("slot_number"), bool
            ), f"Out-of-order slot_number at line {idx}"
            expected_slot += 1
            dispatched_order.append(rid)
            dispatched_by_id[rid] = ev
        elif st in {"completed", "failed"}:
            assert rid in dispatched_by_id and rid not in terminal_by_id
            assert stem == str(dispatched_by_id[rid]["take_stem"])
            assert ckey == str(dispatched_by_id[rid]["cache_key_sha256"])
            terminal_by_id[rid] = ev
        else:
            raise AssertionError(f"Unknown ledger status {st!r}")

    assert len(dispatched_order) <= int(max_new_renders)
    orphaned = sorted(set(dispatched_by_id) - set(terminal_by_id))
    assert not orphaned, f"Unresolved ledger reservations: {orphaned}"

    # 1-to-1 binding
    unmatched = set(dispatched_order)
    for item in durable_attempts:
        doc = item["doc"]
        aid = item["attempt_id"]
        st = item["status"]
        if st != "completed" and doc.get("budget_charged") is False:
            assert doc.get("reservation_id") is None
            continue
        rid = str(doc.get("reservation_id") or "")
        assert rid in unmatched, f"Attempt {aid} references missing/duplicate reservation {rid!r}"
        expected_term = "completed" if st == "completed" else "failed"
        assert str(terminal_by_id[rid]["status"]) == expected_term, (
            f"Reservation {rid} terminal status {terminal_by_id[rid]['status']} != {expected_term}"
        )
        assert str(dispatched_by_id[rid]["take_stem"]) == item["expected_stem"]
        unmatched.remove(rid)
    assert not unmatched, f"Unbound ledger reservations without attempts: {sorted(unmatched)}"

    # Chronological Gate (strict A0 -> B -> A1 in exact order & same worker) -> Expansion!
    expected_gate_order = [
        str(r["trial_id"])
        for r in sorted(
            (r for r in plan if int(r["stage"]) == 1), key=lambda x: int(x["order_index"])
        )
    ]
    gate_completed_order: list[str] = []
    gate_worker_sessions: dict[str, str] = {}
    expansion_started = False
    for idx, ev in enumerate(entries, 1):
        st = str(ev.get("status") or "")
        stem = str(ev.get("take_stem") or "")
        tid = tid_by_stem[stem]
        stage_num = stage_by_stem[stem]
        if st == "dispatched":
            if stage_num == 2:
                assert gate_completed_order == expected_gate_order, (
                    f"Expansion take {stem!r} (slot {ev.get('slot_number')}, line {idx}) "
                    f"dispatched without exact A0 -> B -> A1 gate completion order: "
                    f"got {gate_completed_order}, expected {expected_gate_order}"
                )
                assert (
                    len(gate_worker_sessions) == len(expected_gate_order)
                    and len(set(gate_worker_sessions.values())) == 1
                ), (
                    f"Expansion dispatched without single worker_session_id across gate: "
                    f"{gate_worker_sessions}"
                )
                expansion_started = True
            else:
                assert not expansion_started, (
                    f"Gate take {stem!r} dispatched after expansion already began!"
                )
                assert len(gate_completed_order) < len(expected_gate_order), (
                    f"Extra Stage 1 dispatch {stem!r} after all gate takes completed"
                )
                expected_next = expected_gate_order[len(gate_completed_order)]
                assert tid == expected_next, (
                    f"Stage 1 gate dispatch out of A0 -> B -> A1 order at line {idx}: "
                    f"got {tid!r}, expected {expected_next!r}"
                )
        elif st == "completed" and stage_num == 1:
            assert len(gate_completed_order) < len(expected_gate_order), (
                f"Extra Stage 1 completion {stem!r} at line {idx}"
            )
            expected_next = expected_gate_order[len(gate_completed_order)]
            assert tid == expected_next, (
                f"Stage 1 gate completion out of A0 -> B -> A1 order at line {idx}: "
                f"got {tid!r}, expected {expected_next!r}"
            )
            gate_completed_order.append(tid)
            ws = str(ev.get("worker_session_id") or "")
            assert ws, f"Stage 1 gate completion {tid!r} missing worker_session_id at line {idx}"
            gate_worker_sessions[tid] = ws

    return {
        "dispatched": len(dispatched_order),
        "completed": sum(1 for ev in terminal_by_id.values() if ev["status"] == "completed"),
        "failed": sum(1 for ev in terminal_by_id.values() if ev["status"] == "failed"),
        "gate_worker_sessions": gate_worker_sessions,
        "gate_completed_order": gate_completed_order,
    }


def _discovery_take_stem(tr: dict[str, Any]) -> str:
    if bool(tr.get("is_gate_repeat", False)):
        return f"{int(tr['seed'])}_{tr['context_id']}_{tr['arm']}_warm_repeat"
    return f"{int(tr['seed'])}_{tr['context_id']}_{tr['arm']}"


def _discovery_take_dir(renders_root: Path, tr: dict[str, Any]) -> Path:
    if bool(tr.get("is_gate_repeat", False)):
        return renders_root / "gate_warm_repeat" / str(tr["context_id"]) / str(tr["arm"])
    return renders_root / str(tr["context_id"]) / str(tr["arm"])


def _load_strict_packed_npy(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Load integer packed conditioning `(T, 21)` `.npy`, checking dtype/shape/packed range."""
    assert path.is_file(), f"Missing packed conditioning array: {path}"
    raw = np.load(path)
    assert np.issubdtype(raw.dtype, np.integer), (
        f"Non-integer dtype {raw.dtype} in {path}; expected integer packed conditioning"
    )
    assert raw.shape == expected_shape, (
        f"Packed conditioning shape mismatch in {path}: got {raw.shape}, expected {expected_shape}"
    )
    max_packed = CODEBOOK_VOCAB_SIZE + PACKED_TOKEN_OFFSET
    if raw.size > 0:
        min_v = int(raw.min())
        max_v = int(raw.max())
        assert 0 <= min_v and max_v < max_packed, (
            f"Packed token values out of [0, {max_packed}) in {path}: [{min_v}, {max_v}]"
        )
    return np.ascontiguousarray(raw, dtype=np.int32)


def _reconcile_discovery_pending(
    *,
    study_dir: Path,
    study_id: str,
    catalog: ExperimentCatalog,
    repo_root: Path,
    budget_ledger: Path,
    driver: OfflineMlxDriver,
    plan: list[dict[str, Any]],
    schedule: dict[str, Any],
    bundle: dict[str, Any],
    mcp_runs: dict[str, dict[str, Any]],
    runtime_digests: dict[str, Any],
    ps_rev: str,
) -> tuple[list[str], dict[str, Any] | None]:
    """Recover `_pending/*.json` markers cleanly (requiring positive post-render template proof)."""
    pending_dir = study_dir / "_pending"
    pending_files = sorted(pending_dir.glob("*.json")) if pending_dir.is_dir() else []
    plan_by_tid = {str(r["trial_id"]): r for r in plan}
    entries = _read_budget_ledger_entries(budget_ledger)
    disp_by_id: dict[str, dict[str, Any]] = {}
    term_by_id: dict[str, dict[str, Any]] = {}
    for ev in entries:
        rid = str(ev.get("reservation_id") or "")
        st = str(ev.get("status") or "")
        if st == "dispatched":
            disp_by_id[rid] = ev
        elif st in {"completed", "failed"}:
            term_by_id[rid] = ev

    pending_rids: set[str] = set()
    reconciled: list[str] = []
    recovery_stop: dict[str, Any] | None = None
    renders_root = study_dir / "mlx_renders"

    for pfile in pending_files:
        rec = json.loads(pfile.read_text(encoding="utf-8"))
        tid = str(rec.get("trial_id") or "")
        aid = str(rec.get("attempt_id") or "")
        rid = str(rec.get("reservation_id") or "") or None
        ws_id = str(rec.get("worker_session_id") or "") or None
        if rid is not None:
            pending_rids.add(rid)
        if not tid or not aid or tid not in plan_by_tid:
            raise RuntimeError(f"Ambiguous discovery pending marker: {pfile}")

        tr = plan_by_tid[tid]
        arm = str(tr["arm"])
        take_dir = _discovery_take_dir(renders_root, tr)
        take_stem = _discovery_take_stem(tr)
        att_mf = study_dir / "attempts" / tid / aid / "manifest.json"
        if att_mf.is_file():
            if rid and rid in disp_by_id and rid not in term_by_id:
                raise RuntimeError(
                    f"Ambiguous recovery: {aid} manifest exists while reservation {rid} unresolved"
                )
            existing_doc = json.loads(att_mf.read_text(encoding="utf-8"))
            catalog.record_attempt(
                study_id=study_id, trial_id=tid, attempt_id=aid, manifest=existing_doc
            )
            pfile.unlink(missing_ok=True)
            reconciled.append(aid)
            continue

        expected_ckey = str(rec.get("cache_key_sha256") or "")
        # Case 1: Pre-dispatch death
        if rid is None or rid not in disp_by_id:
            catalog.record_attempt(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                manifest={
                    "status": "failed",
                    "origin": "discovery_guide_sub",
                    "pilot": "discovery_guide_sub",
                    "block_id": tr["block_id"],
                    "context_id": tr["context_id"],
                    "arm": arm,
                    "seed": int(tr["seed"]),
                    "prompt_id": tr["prompt_id"],
                    "model_name": tr["model_name"],
                    "take_stem": take_stem,
                    "cache_key_sha256": expected_ckey,
                    "reservation_id": None,
                    "worker_session_id": ws_id,
                    "budget_charged": False,
                    "failure": {
                        "code": "PreDispatchInterrupted",
                        "stage": "mlx_render",
                        "message": "Worker stopped before budget slot reservation.",
                    },
                },
            )
            pfile.unlink(missing_ok=True)
            reconciled.append(aid)
            continue

        term_ev = term_by_id.get(rid)
        inp_tok_p = take_dir / f"{take_stem}_input_tokens.npy"
        # Case 2: Ledger completed -> recover registration ONLY with positive post-render proof!
        if term_ev is not None and term_ev.get("status") == "completed":
            assert inp_tok_p.is_file(), f"Missing input tokens for completed {aid}: {inp_tok_p}"
            toks_8 = _load_strict_int_npy(inp_tok_p, (DISCOVERY_NUM_STEPS, 8))
            cached_hit, miss_reason = driver.verify_cached_take(
                guitar_tokens=toks_8,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=schedule,
                seed=int(tr["seed"]),
                out_dir=take_dir,
                take_stem=take_stem,
            )
            if cached_hit is None:
                raise RuntimeError(
                    f"Completed reservation {rid} for {aid} failed artifact check ({miss_reason})"
                )
            ct_path = take_dir / f"{take_stem}.call_trace.json"
            ct_doc, packed_p, _packed_arr = verify_call_trace_against_schedule(
                call_trace_path=ct_path,
                guitar_tokens=toks_8,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=schedule,
                expected_seed=int(tr["seed"]),
            )
            tpl_before = rec.get("model_template_sha_before")
            tpl_after = rec.get("model_template_sha_after")
            tpl_ok_flag = rec.get("post_render_template_check_passed")
            has_positive_proof = tpl_ok_flag is True and (
                tpl_before is None or (tpl_after is not None and tpl_after == tpl_before)
            )
            eff_ws = str(term_ev.get("worker_session_id") or ws_id or "")
            catalog.record_attempt(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                manifest=_build_completed_discovery_manifest(
                    tr=tr,
                    rend={
                        **cached_hit,
                        "reservation_id": rid,
                        "worker_session_id": eff_ws,
                        "cached": False,
                        "elapsed_sec": float(term_ev.get("elapsed_sec") or 0.0),
                        "call_trace_path": ct_path,
                        "call_trace_file_sha256": sha256_file(ct_path),
                        "packed_cond_path": packed_p,
                        "packed_cond_file_sha256": sha256_file(packed_p),
                        "packed_cond_sha256": str(ct_doc["packed_cond_sha256"]),
                        "observed_scalars_sha256": str(ct_doc["observed_scalars_sha256"]),
                        "prng_key_u32": list(ct_doc["prng_key_u32"]),
                        "call_trace": ct_doc,
                    },
                    encode_meta=dict(rec.get("encode_meta") or {}),
                    model_template_sha_before=tpl_before,
                    model_template_sha_after=tpl_after,
                    post_render_template_check_passed=has_positive_proof,
                    bundle=bundle,
                    mcp_run=mcp_runs[arm],
                    runtime_digests=runtime_digests,
                    ps_rev=ps_rev,
                    repo_root=repo_root,
                    recovered_registration=True,
                ),
            )
            pfile.unlink(missing_ok=True)
            reconciled.append(aid)
            if not has_positive_proof and recovery_stop is None:
                recovery_stop = {
                    "reason": "missing_or_failed_post_render_template_proof",
                    "detail": {
                        "trial_id": tid,
                        "attempt_id": aid,
                        "model_template_sha_before": tpl_before,
                        "model_template_sha_after": tpl_after,
                        "post_render_template_check_passed": tpl_ok_flag,
                    },
                }
            continue

        # Case 3: Unresolved dispatched -> resolve once as failed, keeping slot charged
        if term_ev is None:
            driver.record_recovered_interruption(
                reservation_id=rid,
                take_stem=take_stem,
                cache_key_sha256=expected_ckey,
                error_type="InterruptedWorker",
                error_message=f"Recovered interrupted discovery dispatch for {aid}",
            )
        catalog.record_attempt(
            study_id=study_id,
            trial_id=tid,
            attempt_id=aid,
            manifest={
                "status": "failed",
                "origin": "discovery_guide_sub",
                "pilot": "discovery_guide_sub",
                "block_id": tr["block_id"],
                "context_id": tr["context_id"],
                "arm": arm,
                "seed": int(tr["seed"]),
                "prompt_id": tr["prompt_id"],
                "model_name": tr["model_name"],
                "take_stem": take_stem,
                "cache_key_sha256": expected_ckey,
                "reservation_id": rid,
                "worker_session_id": ws_id,
                "budget_charged": True,
                "failure": {
                    "code": "InterruptedWorker",
                    "stage": "mlx_render",
                    "message": "Reconciled interrupted discovery attempt.",
                },
            },
        )
        pfile.unlink(missing_ok=True)
        reconciled.append(aid)

    orphans = sorted(rid for rid in disp_by_id if rid not in term_by_id and rid not in pending_rids)
    if orphans:
        raise RuntimeError(f"Ambiguous discovery ledger state: orphaned reservations {orphans}")
    return reconciled, recovery_stop


def _build_completed_discovery_manifest(
    *,
    tr: dict[str, Any],
    rend: dict[str, Any],
    encode_meta: dict[str, Any],
    model_template_sha_before: str | None,
    model_template_sha_after: str | None,
    post_render_template_check_passed: bool = True,
    bundle: dict[str, Any],
    mcp_run: dict[str, Any],
    runtime_digests: dict[str, Any],
    ps_rev: str,
    repo_root: Path,
    recovered_registration: bool = False,
) -> dict[str, Any]:
    arm = str(tr["arm"])
    take_stem = _discovery_take_stem(tr)
    return {
        "status": "completed",
        "origin": "discovery_guide_sub",
        "pilot": "discovery_guide_sub",
        "block_id": tr["block_id"],
        "context_id": tr["context_id"],
        "arm": arm,
        "is_gate_repeat": bool(tr["is_gate_repeat"]),
        "gate_role": tr.get("gate_role"),
        "seed": int(tr["seed"]),
        "prompt_key": tr["prompt_key"],
        "prompt_id": tr["prompt_id"],
        "prompt_slice_id": tr["prompt_slice_id"],
        "prompt_start_sec": float(tr["prompt_start_sec"]),
        "prompt_k4": tr["prompt_k4"],
        "style_codes_raw": tr["style_codes_raw"],
        "style_rvq_levels": int(tr["style_rvq_levels"]),
        "guide_track_source": str(bundle["fixtures"][arm]["relpath"]),
        "model_name": tr["model_name"],
        "role": tr["role"],
        "cfg_scales": tr["cfg_scales"],
        "expected_cfg_bins": expected_cfg_bins(tr["cfg_scales"]),
        "controls_sha256": rend["controls_sha256"],
        "dad_alpha_schedule": {"constant": 1.0},
        "temperature": float(tr["temperature"]),
        "top_k": int(tr["top_k"]),
        "wav_relpath": relpath_str(rend["wav_path"], repo_root),
        "wav_file_sha256": rend["wav_file_sha256"],
        "pcm_sha256": rend["pcm_sha256"],
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "frames": int(rend["frames"]),
        "duration_sec": round(int(rend["frames"]) / float(TARGET_SAMPLE_RATE), 4),
        "num_steps_25hz": int(rend["num_steps_25hz"]),
        "tokens_relpath": relpath_str(rend["all_tokens_path"], repo_root),
        "tokens_sha256": rend["tokens_sha256"],
        "input_tokens_relpath": relpath_str(rend["input_tokens_path"], repo_root),
        "guitar_tokens_sha256": rend["guitar_tokens_sha256"],
        "call_trace_relpath": relpath_str(rend["call_trace_path"], repo_root),
        "call_trace_file_sha256": rend["call_trace_file_sha256"],
        "packed_cond_relpath": relpath_str(rend["packed_cond_path"], repo_root),
        "packed_cond_file_sha256": rend["packed_cond_file_sha256"],
        "packed_cond_sha256": rend["packed_cond_sha256"],
        "observed_scalars_sha256": rend["observed_scalars_sha256"],
        "prng_key_u32": list(rend["prng_key_u32"]),
        "elapsed_sec": float(rend["elapsed_sec"]),
        "cached": False,
        "reservation_id": rend.get("reservation_id"),
        "worker_session_id": rend.get("worker_session_id"),
        "take_stem": take_stem,
        "budget_charged": True,
        "recovered_attempt_registration": bool(recovered_registration),
        "encode_meta": encode_meta,
        "model_template_sha256_before": model_template_sha_before,
        "model_template_sha256_after": model_template_sha_after,
        "post_render_template_check_passed": bool(post_render_template_check_passed),
        "runtime_digests": runtime_digests,
        "cache_key": rend["cache_key"],
        "drive_evidence": {
            "arm": arm,
            "surface": mcp_run["surface"],
            "run_id": mcp_run["run_id"],
            "manifest_sha256": mcp_run["manifest_sha256"],
            "model_pcm_sha256": mcp_run["model_pcm_sha256"],
            "monitor_pcm_sha256": mcp_run["monitor_pcm_sha256"],
        },
        "failure": None,
        "replay_recipe": {
            "model_name": tr["model_name"],
            "seed": int(tr["seed"]),
            "practice_studio_revision": ps_rev,
            "fixture_relpath": str(bundle["fixtures"][arm]["relpath"]),
            "fixture_sha256": str(bundle["fixtures"][arm]["sha256"]),
            "controls_relpath": relpath_str(rend["controls_path"], repo_root),
            "controls_sha256": rend["controls_sha256"],
            "style_codes_raw": tr["style_codes_raw"],
            "style_rvq_levels": int(tr["style_rvq_levels"]),
            "role": tr["role"],
            "model_send_pcm_sha256": mcp_run["model_pcm_sha256"],
        },
    }


def render_discovery_report_md(
    *,
    study_id: str,
    design: dict[str, Any],
    summary: dict[str, Any],
    timings: dict[str, Any] | None = None,
) -> str:
    """Render blind-safe Markdown report for discovery pilot (strictly zero `disc_*` IDs!)."""
    wrg = summary["warm_reset_gate"]
    bud = summary["budget_summary"]
    t_info = timings or {}
    lines: list[str] = [
        f"# Discovery Pilot Report — 11-Render Guitar-Free Guide Subtraction (`{study_id}`)",
        "",
        "> **Blind Listening Notice:** This report omits all opaque blind audition IDs (`disc_*`) "
        "and repeat mappings. Complete your blind `[0, 24) s` ballot on `127.0.0.1:8790` before "
        "consulting unblinded technical diagnostics below.",
        "",
        f"- **Study ID:** `{study_id}` · **Status:** `{summary['study_status']}`",
        f"- **Model:** `{design['model_name']}` · **Practice Studio Revision:** "
        f"`{design['practice_studio_revision']}`",
        f"- **Prompts (`{design['prompts']['source_study']}`):** "
        f"`ctx_I` = `{design['prompts']['ctx_I']['slice_id']}` "
        f"(seed `{design['prompts']['ctx_I']['seed']}`, "
        f"k4 `{design['prompts']['ctx_I']['effective_k4']}`); "
        f"`ctx_II` = `{design['prompts']['ctx_II']['slice_id']}` "
        f"(seed `{design['prompts']['ctx_II']['seed']}`, "
        f"k4 `{design['prompts']['ctx_II']['effective_k4']}`)",
        f"- **Sealed Reserve C:** `{design['prompts']['reserve_C_sealed']['candidate_id']}` "
        f"(`{design['prompts']['reserve_C_sealed']['recording_group_id']}`) "
        "— **strictly excluded**",
        f"- **Warm-Reset Determinism Gate (`A0 -> B -> A1`):** passed = `{wrg['passed']}` "
        f"(worker constant = `{wrg['worker_session_constant']}`, "
        f"packed rows exact = `{wrg['packed_conditioning_exact']}`, "
        f"output codes exact = `{wrg['output_codes_exact']}`, "
        f"PCM16 exact = `{wrg['decoded_pcm16_exact']}`, "
        f"WAV exact = `{wrg['wav_file_sha256_exact']}`)",
        f"- **Render Budget Used:** `{bud['dispatched']}/{bud['max_new_renders']}` "
        f"(completed `{bud['completed']}`, failed `{bud['failed']}`)",
        f"- **Total Wall Time:** `{t_info.get('total_sec')} s`",
        "",
        "## 1. Per-Take Technical & Health Diagnostics (No Automatic Metric Optimization)",
        "",
        (
            "| Order | Context | Arm | Seed | Gate Repeat | Objective Onset (s) | "
            "LUFS | Peak (dBFS) | 4x TP (dBTP) | Drone / Overload |"
        ),
        "|---:|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in summary["takes"]:
        onset = (
            f"`{row['objective_onset_sec']:.2f}`"
            if row["objective_onset_sec"] is not None
            else "`never`"
        )
        lines.append(
            f"| {row['order_index']} | `{row['context_id']}` | `{row['arm']}` | {row['seed']} | "
            f"`{row['is_gate_repeat']}` | {onset} | `{row['integrated_lufs']}` | "
            f"`{row['peak_dbfs']}` | `{row['true_peak_dbtp']}` | "
            f"`drone={row['drone_or_squeal_flag']}, ov={row['overload_peak_ge_0dbfs']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Conditioning Prefix (`T` vs `PK`) & Codec Tail (`T` vs `P`) Verification",
            "",
            (
                "| Context | First Cond Diff `d` (T vs PK) | Exact Codes `[0, d)` | "
                "Exact PCM16 `[0, d*1920)` | Last Input Diff Step (T vs P) |"
            ),
            "|---|---:|---|---|---:|",
        ]
    )
    for ctx_id in ("ctx_I", "ctx_II"):
        tpk = summary["t_vs_pk_prefix"].get(ctx_id) or {}
        tp = summary["t_vs_p_tail"].get(ctx_id) or {}
        lines.append(
            f"| `{ctx_id}` | `{tpk.get('first_diff_step')}` | `{tpk.get('codes_prefix_exact')}` | "
            f"`{tpk.get('pcm_prefix_exact')}` | `{tp.get('last_input_token_diff_step')}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Blind Listening Launch",
            "",
            (
                "Launch the loopback `[0, 24) s` blind ballot server "
                "(12 presentations, `6 + break + 6`, `A1` excluded):"
            ),
            (
                f"`uv run python scripts/mrt3_experiments.py discovery-audition "
                f"--study-id {study_id} --port 8790`"
            ),
            "",
        ]
    )
    text = "\n".join(lines)
    assert not _DISCOVERY_ID_ANY_RE.search(text), "Blind ID leaked into discovery report.md!"
    return text


def _normalize_discovery_report(txt: str) -> str:
    out: list[str] = []
    for raw in txt.strip().splitlines():
        ln = raw.rstrip()
        if ln.startswith("- **Total Wall Time:** "):
            ln = "- **Total Wall Time:** `<TIMING>`"
        out.append(ln)
    return "\n".join(out)


def _write_stopped_state(
    *,
    study_dir: Path,
    study_id: str,
    reason: str,
    detail: dict[str, Any],
    budget_stats: dict[str, Any],
) -> dict[str, Any]:
    doc = {
        "schema": "mrt3.experiment.discovery_study_state.v1",
        "study_id": study_id,
        "status": "stopped_incomplete",
        "stop_reason": reason,
        "detail": detail,
        "budget_summary": {
            "max_new_renders": DISCOVERY_MAX_NEW_RENDERS,
            "dispatched": int(budget_stats["dispatched"]),
            "completed": int(budget_stats["completed"]),
            "failed": int(budget_stats["failed"]),
        },
        "blind_ballot_suppressed": True,
        "winner_withheld": True,
        "stopped_at": time.time(),
    }
    atomic_write_json(study_dir / "study_state.json", doc)
    return doc


def run_discovery_pilot(
    *,
    study_id: str = DISCOVERY_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    practice_studio_root: Path = DEFAULT_PRACTICE_STUDIO_ROOT,
    model_name: str = DEFAULT_MODEL_NAME,
    magenta_home: Path | None = None,
    max_new_renders: int = DISCOVERY_MAX_NEW_RENDERS,
    max_elapsed_sec: float = DISCOVERY_MAX_ELAPSED_SEC,
    max_storage_bytes: int = DISCOVERY_MAX_STORAGE_BYTES,
    resume: bool = False,
    dry_run: bool = False,
    verify_pinned_prompt_digest: bool = True,
    driver_override: OfflineMlxDriver | None = None,
) -> dict[str, Any]:
    """Execute the bounded 11-render guitar-free discovery pilot (or `--dry-run`)."""
    if dry_run:
        return build_discovery_dry_run_manifest(
            study_id=study_id,
            repo_root=repo_root,
            experiments_root=experiments_root,
            practice_studio_root=practice_studio_root,
            model_name=model_name,
            magenta_home=magenta_home,
            verify_pinned_prompt_digest=verify_pinned_prompt_digest,
        )

    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    sdir = exp_root / study_id
    ps_root = Path(practice_studio_root).resolve()
    in_progress_marker = sdir / "_in_progress.json"
    state_path = sdir / "study_state.json"

    if not resume and (sdir / "design.json").exists():
        raise FileExistsError(
            f"Discovery study {study_id!r} already exists; pass --resume to resume an "
            "interrupted run or choose a new study_id."
        )
    if resume and state_path.is_file():
        st_doc = json.loads(state_path.read_text(encoding="utf-8"))
        if st_doc.get("status") == "stopped_incomplete":
            raise RuntimeError(
                f"Discovery study {study_id!r} is in a terminal stopped_incomplete state "
                f"({st_doc.get('stop_reason')}); refusing automatic replay."
            )
        if st_doc.get("status") == "completed" and not in_progress_marker.exists():
            raise FileExistsError(
                f"Discovery study {study_id!r} is already completed and published "
                "(no _in_progress.json marker); use --verify-only for read-only verification."
            )

    t0 = time.perf_counter()
    with StudyExecutionLock(sdir, study_id=study_id):
        prompts = load_pinned_discovery_prompts(
            exp_root, verify_pinned_digest=verify_pinned_prompt_digest
        )
        bundle = verify_staged_discovery_bundle(sdir)
        ps_rev = _resolve_d2_practice_studio_revision(sdir, ps_root)

        # Preflight ALL 5 MCP Drive evidence runs BEFORE warming the MLX model!
        mcp_ev_root = sdir / "drive_evidence" / "mcp"
        mcp_runs: dict[str, dict[str, Any]] = {}
        mcp_sends: dict[str, np.ndarray] = {}
        for arm in DISCOVERY_ARMS:
            mcp_runs[arm] = verify_discovery_drive_evidence(
                mcp_ev_root / arm,
                arm=arm,
                bundle=bundle,
                study_dir=sdir,
                expected_surface="window",
                expected_git_commit=ps_rev,
            )
            mcp_sends[arm] = mcp_runs[arm]["model_pcm"]

        stems_dir = sdir / "fixtures" / "stems"
        pad_pcm, _ = sf.read(str(stems_dir / "pad.wav"), dtype="float32", always_2d=True)
        drums_pcm, _ = sf.read(str(stems_dir / "drums.wav"), dtype="float32", always_2d=True)
        taper_pcm, _ = sf.read(
            str(stems_dir / "drums_taper_29s.wav"), dtype="float32", always_2d=True
        )
        cross_arm_check = verify_cross_arm_sends(
            mcp_sends, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=taper_pcm
        )

        budget_ledger = sdir / "_budget" / "render_budget.jsonl"
        timing_ledger = sdir / "_budget" / "timing_ledger.json"
        prior_active_sec = _load_cumulative_active_sec(timing_ledger) if resume else 0.0
        worker_session_id = f"ws_{os.getpid()}_{uuid.uuid4().hex[:10]}"

        driver = (
            driver_override
            if driver_override is not None
            else OfflineMlxDriver(
                mlxfn_name=model_name,
                magenta_home=magenta_home,
                repo_root=root,
                max_new_renders=int(max_new_renders),
                budget_ledger_path=budget_ledger,
            )
        )
        runtime_digests = driver.runtime_digests()
        schedule = _build_discovery_schedule()
        plan = build_discovery_trial_plan(
            study_id=study_id, prompts=prompts, bundle=bundle, model_name=model_name
        )

        catalog = ExperimentCatalog(exp_root, repo_root=root)
        design_payload = {
            "study_id": study_id,
            "milestone": DISCOVERY_MILESTONE,
            "extractor_version": EXTRACTOR_VERSION,
            "practice_studio_revision": ps_rev,
            "mrt3_goose_git_commit": runtime_digests["mrt3_goose_git_commit"],
            "code_snapshot_sha256": runtime_digests.get("code_snapshot_sha256"),
            "model_name": model_name,
            "prompts": prompts,
            "fixed_controls": {
                "num_frames": DISCOVERY_NUM_STEPS,
                "role": DEFAULT_ROLE,
                "cfg_scales": dict(DISCOVERY_BASELINE_CFG),
                "analytical_expected_cfg_bins": expected_cfg_bins(DISCOVERY_BASELINE_CFG),
                "window_start_step": 0,
                "window_end_step": 0,
                "window_audio_cfg": float(DISCOVERY_BASELINE_CFG["audio"]),
                "dad_alpha": DEFAULT_DAD_ALPHA,
                "temperature": DEFAULT_TEMPERATURE,
                "top_k": DEFAULT_TOP_K,
                "style_rvq_levels": DEFAULT_STYLE_RVQ_LEVELS,
                "controls_sha256": schedule["controls_sha256"],
            },
            "budgets": {
                "max_new_renders": int(max_new_renders),
                "max_retries": DISCOVERY_MAX_RETRIES,
                "max_elapsed_sec": float(max_elapsed_sec),
                "max_storage_bytes": int(max_storage_bytes),
            },
            "cross_arm_preflight": cross_arm_check,
        }
        catalog.register_study(study_id, design_payload)
        catalog.write_trials(study_id, plan)

        _reconciled_ids, recovery_stop = _reconcile_discovery_pending(
            study_dir=sdir,
            study_id=study_id,
            catalog=catalog,
            repo_root=root,
            budget_ledger=budget_ledger,
            driver=driver,
            plan=plan,
            schedule=schedule,
            bundle=bundle,
            mcp_runs=mcp_runs,
            runtime_digests=runtime_digests,
            ps_rev=ps_rev,
        )
        pre_stats = _reconcile_discovery_ledger_with_attempts(
            study_dir=sdir,
            ledger_path=budget_ledger,
            plan=plan,
            max_new_renders=int(max_new_renders),
            require_non_empty=False,
        )
        driver.new_renders_used = max(driver.new_renders_used, pre_stats["dispatched"])

        if recovery_stop is not None:
            stopped = _write_stopped_state(
                study_dir=sdir,
                study_id=study_id,
                reason=str(recovery_stop["reason"]),
                detail=dict(recovery_stop.get("detail") or {}),
                budget_stats=pre_stats,
            )
            in_progress_marker.unlink(missing_ok=True)
            return {
                "study_id": study_id,
                "study_status": "stopped_incomplete",
                "stop_reason": stopped["stop_reason"],
                "budget_used": int(pre_stats["dispatched"]),
                "takes_completed": int(pre_stats["completed"]),
            }

        # Any previously completed attempt lacking positive template proof MUST stop expansion!
        for tr_chk in plan:
            found_chk = _find_completed_attempt(sdir, str(tr_chk["trial_id"]))
            if found_chk is None:
                continue
            aid_chk, doc_chk = found_chk
            tb = doc_chk.get("model_template_sha256_before")
            ta = doc_chk.get("model_template_sha256_after")
            ok_flag = doc_chk.get("post_render_template_check_passed")
            if ok_flag is not True or (tb is not None and (ta is None or ta != tb)):
                stopped = _write_stopped_state(
                    study_dir=sdir,
                    study_id=study_id,
                    reason="missing_or_failed_post_render_template_proof",
                    detail={
                        "trial_id": str(tr_chk["trial_id"]),
                        "attempt_id": aid_chk,
                        "model_template_sha_before": tb,
                        "model_template_sha_after": ta,
                        "post_render_template_check_passed": ok_flag,
                    },
                    budget_stats=pre_stats,
                )
                in_progress_marker.unlink(missing_ok=True)
                return {
                    "study_id": study_id,
                    "study_status": "stopped_incomplete",
                    "stop_reason": stopped["stop_reason"],
                    "budget_used": int(pre_stats["dispatched"]),
                    "takes_completed": int(pre_stats["completed"]),
                }

        # CRITICAL: Check whether a prior process died midway through the 3-take warm-reset gate!
        gate_rows = [r for r in plan if int(r["stage"]) == 1]
        gate_completed_before = [
            r for r in gate_rows if _find_completed_attempt(sdir, str(r["trial_id"])) is not None
        ]
        if 0 < len(gate_completed_before) < len(gate_rows):
            stopped = _write_stopped_state(
                study_dir=sdir,
                study_id=study_id,
                reason="warm_gate_interrupted_across_process",
                detail={
                    "completed_gate_trials": [str(r["trial_id"]) for r in gate_completed_before],
                    "message": (
                        "A fresh worker process on --resume cannot complete a partially run "
                        "A0 -> B -> A1 warm-reset gate; stopping cleanly with 0 extra slots."
                    ),
                },
                budget_stats=pre_stats,
            )
            in_progress_marker.unlink(missing_ok=True)
            return {
                "study_id": study_id,
                "study_status": "stopped_incomplete",
                "stop_reason": stopped["stop_reason"],
                "budget_used": int(pre_stats["dispatched"]),
                "takes_completed": int(pre_stats["completed"]),
            }

        atomic_write_json(
            in_progress_marker,
            {
                "study_id": study_id,
                "status": "in_progress",
                "worker_session_id": worker_session_id,
                "started_at": time.time(),
            },
        )

        # Load MLX model ONCE in this resident worker & record cold load + pristine template hash!
        t_load0 = time.perf_counter()
        mrt = driver.get_system(DEFAULT_DAD_ALPHA)
        cold_load_sec = round(time.perf_counter() - t_load0, 3)
        pristine_model_tpl_sha: str | None = (
            hash_mlx_state_template(mrt._initial_state)
            if hasattr(mrt, "_initial_state") and mrt._initial_state is not None
            else None
        )

        renders_root = sdir / "mlx_renders"
        renders_by_trial: dict[str, dict[str, Any]] = {}
        attempt_id_by_trial: dict[str, str] = {}
        input_tokens_by_trial: dict[str, np.ndarray] = {}
        packed_rows_by_trial: dict[str, np.ndarray] = {}
        observed_scalars_by_trial: dict[str, dict[str, dict[str, Any]]] = {}
        prng_key_by_trial: dict[str, list[int]] = {}
        worker_session_by_trial: dict[str, str] = {}
        template_hashes_gate: dict[str, str | None] = {}
        verified_t_vs_pk: dict[str, dict[str, Any]] = {}
        # arm -> tokens_sha256 for distinct-guide collapse check
        distinct_arm_token_sha: dict[str, str] = {}
        per_take_timings: list[dict[str, Any]] = []

        def _persist_timings(extra: dict[str, Any] | None = None) -> float:
            sess = time.perf_counter() - t0
            cum = prior_active_sec + sess
            _save_cumulative_active_sec(
                timing_ledger,
                cumulative_active_sec=cum,
                session_elapsed_sec=sess,
                resumes_count=1 if resume else 0,
                stage_timings=extra,
            )
            return cum

        def _check_post_take_invariants(
            tr: dict[str, Any], rend: dict[str, Any]
        ) -> dict[str, Any] | None:
            """Fail fast on full-scale overload or T-vs-PK prefix mismatch as soon as known."""
            tid = str(tr["trial_id"])
            peak_lin = float(np.max(np.abs(rend["disk_pcm"])))
            if peak_lin >= 1.0:
                peak_dbfs = round(float(20.0 * np.log10(peak_lin)), 4)
                st_cur = _reconcile_discovery_ledger_with_attempts(
                    study_dir=sdir,
                    ledger_path=budget_ledger,
                    plan=plan,
                    max_new_renders=int(max_new_renders),
                    require_non_empty=True,
                )
                return _write_stopped_state(
                    study_dir=sdir,
                    study_id=study_id,
                    reason="hazardous_overload_peak_detected",
                    detail={
                        "trial_id": tid,
                        "peak_linear": round(peak_lin, 6),
                        "peak_dbfs": peak_dbfs,
                    },
                    budget_stats=st_cur,
                )

            for ctx_id in ("ctx_I", "ctx_II"):
                if ctx_id in verified_t_vs_pk:
                    continue
                tid_pk = f"{study_id}__{ctx_id}__PK"
                tid_t = f"{study_id}__{ctx_id}__T"
                if tid_pk not in renders_by_trial or tid_t not in renders_by_trial:
                    continue
                toks_pk = input_tokens_by_trial[tid_pk]
                toks_t = input_tokens_by_trial[tid_t]
                diffs_pk_t = np.flatnonzero(np.any(toks_pk != toks_t, axis=1))
                if diffs_pk_t.size == 0:
                    st_cur = _reconcile_discovery_ledger_with_attempts(
                        study_dir=sdir,
                        ledger_path=budget_ledger,
                        plan=plan,
                        max_new_renders=int(max_new_renders),
                        require_non_empty=True,
                    )
                    return _write_stopped_state(
                        study_dir=sdir,
                        study_id=study_id,
                        reason="t_vs_pk_input_tokens_never_diverged",
                        detail={"context_id": ctx_id, "tid_pk": tid_pk, "tid_t": tid_t},
                        budget_stats=st_cur,
                    )
                d_step = int(diffs_pk_t[0])
                codes_ok = bool(
                    np.array_equal(
                        renders_by_trial[tid_pk]["all_codes"][:d_step],
                        renders_by_trial[tid_t]["all_codes"][:d_step],
                    )
                )
                pcm_end = d_step * FRAME_HOP_SAMPLES
                pcm_ok = bool(
                    np.array_equal(
                        renders_by_trial[tid_pk]["disk_pcm"][:pcm_end],
                        renders_by_trial[tid_t]["disk_pcm"][:pcm_end],
                    )
                )
                if not (codes_ok and pcm_ok):
                    st_cur = _reconcile_discovery_ledger_with_attempts(
                        study_dir=sdir,
                        ledger_path=budget_ledger,
                        plan=plan,
                        max_new_renders=int(max_new_renders),
                        require_non_empty=True,
                    )
                    return _write_stopped_state(
                        study_dir=sdir,
                        study_id=study_id,
                        reason="t_vs_pk_prefix_mismatch",
                        detail={
                            "context_id": ctx_id,
                            "first_diff_step": d_step,
                            "pcm_prefix_frames": pcm_end,
                            "codes_prefix_exact": codes_ok,
                            "pcm_prefix_exact": pcm_ok,
                        },
                        budget_stats=st_cur,
                    )
                verified_t_vs_pk[ctx_id] = {
                    "first_diff_step": d_step,
                    "pcm_prefix_frames": pcm_end,
                    "codes_prefix_exact": True,
                    "pcm_prefix_exact": True,
                }
            return None

        def _load_existing_completed(tr: dict[str, Any]) -> dict[str, Any] | None:
            tid = str(tr["trial_id"])
            existing = _find_completed_attempt(sdir, tid)
            if existing is None:
                return None
            aid, att_doc = existing
            take_dir = _discovery_take_dir(renders_root, tr)
            take_stem = _discovery_take_stem(tr)
            toks_8 = _load_strict_int_npy(
                take_dir / f"{take_stem}_input_tokens.npy", (DISCOVERY_NUM_STEPS, 8)
            )
            rend, miss = driver.verify_cached_take(
                guitar_tokens=toks_8,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=schedule,
                seed=int(tr["seed"]),
                out_dir=take_dir,
                take_stem=take_stem,
            )
            if rend is None or rend["pcm_sha256"] != str(att_doc["pcm_sha256"]):
                raise RuntimeError(
                    f"Existing completed discovery attempt {aid} failed verification ({miss})"
                )
            ct_path = take_dir / f"{take_stem}.call_trace.json"
            ct_doc, _packed_p, packed_arr = verify_call_trace_against_schedule(
                call_trace_path=ct_path,
                guitar_tokens=toks_8,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=schedule,
                expected_seed=int(tr["seed"]),
                expected_call_trace_file_sha256=str(att_doc["call_trace_file_sha256"]),
                expected_packed_cond_file_sha256=str(att_doc["packed_cond_file_sha256"]),
            )
            attempt_id_by_trial[tid] = aid
            renders_by_trial[tid] = rend
            input_tokens_by_trial[tid] = toks_8
            packed_rows_by_trial[tid] = packed_arr
            observed_scalars_by_trial[tid] = ct_doc["observed_scalars_by_step"]
            prng_key_by_trial[tid] = list(ct_doc["prng_key_u32"])
            worker_session_by_trial[tid] = str(att_doc.get("worker_session_id") or "")
            distinct_arm_token_sha.setdefault(str(tr["arm"]), sha256_array(toks_8))
            if tr.get("gate_role"):
                grole = str(tr["gate_role"])
                template_hashes_gate[f"model_before_{grole}"] = att_doc.get(
                    "model_template_sha256_before"
                )
                template_hashes_gate[f"model_{grole}"] = att_doc.get(
                    "model_template_sha256_after"
                )
                template_hashes_gate[f"encoder_{grole}"] = (
                    att_doc.get("encode_meta") or {}
                ).get("encoder_template_sha256")
            return rend

        def _execute_take(
            tr: dict[str, Any],
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            """Run one fresh uncached encode + render, or return `(None, stopped_doc)` on stop."""
            existing_r = _load_existing_completed(tr)
            if existing_r is not None:
                stopped_post = _check_post_take_invariants(tr, existing_r)
                if stopped_post is not None:
                    return None, stopped_post
                return existing_r, None

            tid = str(tr["trial_id"])
            arm = str(tr["arm"])
            seed = int(tr["seed"])
            take_dir = _discovery_take_dir(renders_root, tr)
            take_stem = _discovery_take_stem(tr)

            cum_now = prior_active_sec + (time.perf_counter() - t0)
            if cum_now > float(max_elapsed_sec):
                st_cur = _reconcile_discovery_ledger_with_attempts(
                    study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                    max_new_renders=int(max_new_renders), require_non_empty=False,
                )
                return None, _write_stopped_state(
                    study_dir=sdir, study_id=study_id, reason="elapsed_time_cap_exceeded",
                    detail={"elapsed_sec": round(cum_now, 2), "cap_sec": float(max_elapsed_sec)},
                    budget_stats=st_cur,
                )
            stor_now = _dir_size_bytes(sdir)
            if stor_now + ESTIMATED_TAKE_RESERVE_BYTES > int(max_storage_bytes):
                st_cur = _reconcile_discovery_ledger_with_attempts(
                    study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                    max_new_renders=int(max_new_renders), require_non_empty=False,
                )
                return None, _write_stopped_state(
                    study_dir=sdir, study_id=study_id, reason="storage_cap_exceeded",
                    detail={"storage_bytes": stor_now, "cap_bytes": int(max_storage_bytes)},
                    budget_stats=st_cur,
                )

            aid, prior_fails = _next_attempt_id(sdir, tid)
            if prior_fails > DISCOVERY_MAX_RETRIES:
                st_cur = _reconcile_discovery_ledger_with_attempts(
                    study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                    max_new_renders=int(max_new_renders), require_non_empty=False,
                )
                return None, _write_stopped_state(
                    study_dir=sdir, study_id=study_id, reason="zero_retry_policy_reached",
                    detail={"trial_id": tid, "prior_fails": prior_fails},
                    budget_stats=st_cur,
                )

            # 1. Fresh uncached SpectroStream encode BEFORE dispatching!
            toks_8, enc_sec, enc_meta = driver.encode_model_send_fresh(
                mcp_sends[arm], expected_num_frames=DISCOVERY_NUM_STEPS
            )
            tok_sha = sha256_array(toks_8)

            # 2. Distinct-guide collapse check BEFORE dispatch (allow same arm across contexts/A1)
            for prev_arm, prev_sha in distinct_arm_token_sha.items():
                if prev_arm != arm and prev_sha == tok_sha:
                    st_cur = _reconcile_discovery_ledger_with_attempts(
                        study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                        max_new_renders=int(max_new_renders), require_non_empty=False,
                    )
                    return None, _write_stopped_state(
                        study_dir=sdir,
                        study_id=study_id,
                        reason="distinct_guide_arms_collapsed",
                        detail={
                            "arm_a": prev_arm,
                            "arm_b": arm,
                            "identical_tokens_sha256": tok_sha,
                            "saved_slot_for_trial": tid,
                        },
                        budget_stats=st_cur,
                    )
            distinct_arm_token_sha[arm] = tok_sha

            # Verify step args (including packed 21-slot tensor!) on first take
            if not renders_by_trial and hasattr(mrt, "_build_mlxfn_args"):
                verify_mlxfn_step_args(
                    mrt,
                    guitar_tokens=toks_8,
                    style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                    schedule=schedule,
                    check_steps=DISCOVERY_CHECK_STEPS,
                    verify_packed_conditioning=True,
                )

            # Template hash check BEFORE render
            tpl_before = (
                hash_mlx_state_template(mrt._initial_state)
                if hasattr(mrt, "_initial_state") and mrt._initial_state is not None
                else None
            )
            if pristine_model_tpl_sha is not None and tpl_before != pristine_model_tpl_sha:
                raise RuntimeError(
                    f"Model initial_state template mutated before {tid}: "
                    f"{pristine_model_tpl_sha} != {tpl_before}"
                )

            expected_ckey = driver.build_cache_key(
                guitar_tokens=toks_8,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=schedule,
                seed=seed,
            )["cache_key_sha256"]
            res_id = f"slot_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            pending_file = sdir / "_pending" / f"{tid}__{aid}.json"
            pending_payload: dict[str, Any] = {
                "study_id": study_id,
                "trial_id": tid,
                "attempt_id": aid,
                "context_id": tr["context_id"],
                "arm": arm,
                "seed": seed,
                "take_stem": take_stem,
                "cache_key_sha256": expected_ckey,
                "reservation_id": res_id,
                "worker_session_id": worker_session_id,
                "encode_meta": enc_meta,
                "model_template_sha_before": tpl_before,
                "started_at": time.time(),
            }
            atomic_write_json(pending_file, pending_payload)
            try:
                rend = driver.render_take(
                    guitar_tokens=toks_8,
                    style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                    schedule=schedule,
                    seed=seed,
                    out_dir=take_dir,
                    take_stem=take_stem,
                    bypass_cache=True,
                    reservation_id=res_id,
                    worker_session_id=worker_session_id,
                    capture_call_trace=True,
                )
                tpl_after = (
                    hash_mlx_state_template(mrt._initial_state)
                    if hasattr(mrt, "_initial_state") and mrt._initial_state is not None
                    else None
                )
                tpl_check_passed = bool(
                    pristine_model_tpl_sha is None or tpl_after == pristine_model_tpl_sha
                )
                # Persist observed post-render check BEFORE recording or treating as recoverable!
                pending_payload["model_template_sha_after"] = tpl_after
                pending_payload["post_render_template_check_passed"] = tpl_check_passed
                pending_payload["post_render_template_checked_at"] = time.time()
                atomic_write_json(pending_file, pending_payload)

                catalog.record_attempt(
                    study_id=study_id,
                    trial_id=tid,
                    attempt_id=aid,
                    manifest=_build_completed_discovery_manifest(
                        tr=tr,
                        rend=rend,
                        encode_meta=enc_meta,
                        model_template_sha_before=tpl_before,
                        model_template_sha_after=tpl_after,
                        post_render_template_check_passed=tpl_check_passed,
                        bundle=bundle,
                        mcp_run=mcp_runs[arm],
                        runtime_digests=runtime_digests,
                        ps_rev=ps_rev,
                        repo_root=root,
                    ),
                )
                pending_file.unlink(missing_ok=True)
            except BaseException as exc:
                try:
                    res_status = _ledger_reservation_status(budget_ledger, res_id)
                except BaseException:
                    raise exc from None
                if res_status in {"completed", "dispatched"}:
                    # Keep _pending intact for recovery! Never overwrite completed with failed!
                    raise
                charged = res_status == "failed"
                catalog.record_attempt(
                    study_id=study_id,
                    trial_id=tid,
                    attempt_id=aid,
                    manifest={
                        "status": "failed",
                        "origin": "discovery_guide_sub",
                        "pilot": "discovery_guide_sub",
                        "block_id": tr["block_id"],
                        "context_id": tr["context_id"],
                        "arm": arm,
                        "seed": seed,
                        "prompt_id": tr["prompt_id"],
                        "model_name": model_name,
                        "take_stem": take_stem,
                        "cache_key_sha256": expected_ckey,
                        "reservation_id": (res_id if charged else None),
                        "worker_session_id": worker_session_id,
                        "budget_charged": charged,
                        "failure": {
                            "code": type(exc).__name__,
                            "stage": "mlx_render",
                            "message": str(exc),
                        },
                    },
                )
                pending_file.unlink(missing_ok=True)
                raise

            attempt_id_by_trial[tid] = aid
            renders_by_trial[tid] = rend
            input_tokens_by_trial[tid] = toks_8
            packed_rows_by_trial[tid] = rend["packed_cond_rows"]
            observed_scalars_by_trial[tid] = rend["call_trace"]["observed_scalars_by_step"]
            prng_key_by_trial[tid] = list(rend["prng_key_u32"])
            worker_session_by_trial[tid] = worker_session_id
            if tr.get("gate_role"):
                grole = str(tr["gate_role"])
                template_hashes_gate[f"model_before_{grole}"] = tpl_before
                template_hashes_gate[f"model_{grole}"] = tpl_after
                template_hashes_gate[f"encoder_{grole}"] = enc_meta.get("encoder_template_sha256")
            per_take_timings.append(
                {
                    "order_index": int(tr["order_index"]),
                    "trial_id": tid,
                    "arm": arm,
                    "context_id": tr["context_id"],
                    "encode_sec": enc_sec,
                    "render_sec": float(rend["elapsed_sec"]),
                }
            )
            _persist_timings()

            if not tpl_check_passed:
                st_cur = _reconcile_discovery_ledger_with_attempts(
                    study_dir=sdir,
                    ledger_path=budget_ledger,
                    plan=plan,
                    max_new_renders=int(max_new_renders),
                    require_non_empty=True,
                )
                return None, _write_stopped_state(
                    study_dir=sdir,
                    study_id=study_id,
                    reason="model_initial_state_template_mutated",
                    detail={
                        "trial_id": tid,
                        "attempt_id": aid,
                        "model_template_sha_before": tpl_before,
                        "model_template_sha_after": tpl_after,
                    },
                    budget_stats=st_cur,
                )

            stopped_post = _check_post_take_invariants(tr, rend)
            if stopped_post is not None:
                return None, stopped_post
            return rend, None

        # --- STAGE 1: Warm-Reset Determinism Gate (A0 -> B -> A1) ---
        try:
            for tr in gate_rows:
                rend, stopped = _execute_take(tr)
                if stopped is not None:
                    in_progress_marker.unlink(missing_ok=True)
                    return {
                        "study_id": study_id,
                        "study_status": "stopped_incomplete",
                        "stop_reason": stopped["stop_reason"],
                        "budget_used": int(stopped["budget_summary"]["dispatched"]),
                        "takes_completed": int(stopped["budget_summary"]["completed"]),
                    }
                assert rend is not None

            tid_a0 = str(gate_rows[0]["trial_id"])
            tid_b = str(gate_rows[1]["trial_id"])
            tid_a1 = str(gate_rows[2]["trial_id"])

            # Verify B independently against its own planned guide (K), style (B3), seed & scalars!
            b_take_dir = _discovery_take_dir(renders_root, gate_rows[1])
            b_take_stem = _discovery_take_stem(gate_rows[1])
            verify_call_trace_against_schedule(
                call_trace_path=b_take_dir / f"{b_take_stem}.call_trace.json",
                guitar_tokens=input_tokens_by_trial[tid_b],
                style_codes_raw=[int(x) for x in gate_rows[1]["style_codes_raw"]],
                schedule=schedule,
                expected_seed=int(gate_rows[1]["seed"]),
            )

            # Populate gate template hashes for recovered A0/B/A1 if loaded from disk
            for tr_g in gate_rows:
                g_tid = str(tr_g["trial_id"])
                grole = str(tr_g["gate_role"])
                if f"model_{grole}" not in template_hashes_gate:
                    g_aid = attempt_id_by_trial[g_tid]
                    g_mf = json.loads(
                        (sdir / "attempts" / g_tid / g_aid / "manifest.json").read_text("utf-8")
                    )
                    template_hashes_gate[f"model_before_{grole}"] = g_mf.get(
                        "model_template_sha256_before"
                    )
                    template_hashes_gate[f"model_{grole}"] = g_mf.get("model_template_sha256_after")
                    template_hashes_gate[f"encoder_{grole}"] = (
                        (g_mf.get("encode_meta") or {}).get("encoder_template_sha256")
                    )

            gate_report = compare_warm_reset_pair(
                a0_input_tokens=input_tokens_by_trial[tid_a0],
                a1_input_tokens=input_tokens_by_trial[tid_a1],
                a0_packed_rows=packed_rows_by_trial[tid_a0],
                a1_packed_rows=packed_rows_by_trial[tid_a1],
                a0_prng_key_u32=prng_key_by_trial[tid_a0],
                a1_prng_key_u32=prng_key_by_trial[tid_a1],
                a0_controls_sha256=str(renders_by_trial[tid_a0]["controls_sha256"]),
                a1_controls_sha256=str(renders_by_trial[tid_a1]["controls_sha256"]),
                a0_observed_scalars=observed_scalars_by_trial[tid_a0],
                a1_observed_scalars=observed_scalars_by_trial[tid_a1],
                a0_all_codes=renders_by_trial[tid_a0]["all_codes"],
                a1_all_codes=renders_by_trial[tid_a1]["all_codes"],
                a0_pcm=renders_by_trial[tid_a0]["disk_pcm"],
                a1_pcm=renders_by_trial[tid_a1]["disk_pcm"],
                a0_wav_sha256=str(renders_by_trial[tid_a0]["wav_file_sha256"]),
                a1_wav_sha256=str(renders_by_trial[tid_a1]["wav_file_sha256"]),
                worker_sessions={
                    "A0": worker_session_by_trial[tid_a0],
                    "B": worker_session_by_trial[tid_b],
                    "A1": worker_session_by_trial[tid_a1],
                },
                template_hashes=template_hashes_gate,
            )
            gate_report["b_verified_independently"] = True
            gate_report["b_trial_id"] = tid_b
            gate_report["a0_trial_id"] = tid_a0
            gate_report["a1_trial_id"] = tid_a1
            atomic_write_json(sdir / "warm_reset_gate.json", gate_report)
            catalog.record_comparison(
                study_id=study_id,
                comparison_id="warm_reset_determinism_gate",
                extractor_version=EXTRACTOR_VERSION,
                payload=gate_report,
            )

            if not gate_report["passed"]:
                st_cur = _reconcile_discovery_ledger_with_attempts(
                    study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                    max_new_renders=int(max_new_renders), require_non_empty=True,
                )
                stopped = _write_stopped_state(
                    study_dir=sdir,
                    study_id=study_id,
                    reason="warm_reset_determinism_gate_failed",
                    detail={"first_mismatch": gate_report["first_mismatch"]},
                    budget_stats=st_cur,
                )
                in_progress_marker.unlink(missing_ok=True)
                return {
                    "study_id": study_id,
                    "study_status": "stopped_incomplete",
                    "stop_reason": stopped["stop_reason"],
                    "warm_reset_gate": gate_report,
                    "budget_used": int(st_cur["dispatched"]),
                    "takes_completed": int(st_cur["completed"]),
                }

            # --- STAGE 2: Balanced 8-Take Expansion ---
            exp_rows = [r for r in plan if int(r["stage"]) == 2]
            for tr in exp_rows:
                rend, stopped = _execute_take(tr)
                if stopped is not None:
                    in_progress_marker.unlink(missing_ok=True)
                    return {
                        "study_id": study_id,
                        "study_status": "stopped_incomplete",
                        "stop_reason": stopped["stop_reason"],
                        "budget_used": int(stopped["budget_summary"]["dispatched"]),
                        "takes_completed": int(stopped["budget_summary"]["completed"]),
                    }
                assert rend is not None

            # --- Descriptive v1.0.1 analyses, hazardous peak check, T-vs-PK & T-vs-P checks ---
            takes_summary: list[dict[str, Any]] = []
            for tr in plan:
                tid = str(tr["trial_id"])
                aid = attempt_id_by_trial[tid]
                rend = renders_by_trial[tid]
                pcm = rend["disk_pcm"]
                fp = extract_fingerprint_v1(
                    pcm,
                    bpm=120.0,
                    beats_per_bar=4,
                    phase_sec=0.0,
                    phase_info={
                        "phase_sec": 0.0,
                        "ambiguous": False,
                        "clock_mode": "zero_origin_descriptive",
                        "common_prefix_verified": False,
                        "clock_note": "From-step-0 discovery pilot descriptive diagnostics only.",
                    },
                    chord_schedule=["Am7", "Am7", "D9", "D9"],
                    raw_q0=rend["all_codes"][:, 0],
                )
                catalog.record_analysis(
                    study_id=study_id,
                    trial_id=tid,
                    attempt_id=aid,
                    extractor_version=EXTRACTOR_VERSION,
                    fingerprint_payload=fp,
                    primary_y=None,
                )
                hl = fp["health"]
                if bool(hl.get("overload_peak_ge_0dbfs")):
                    st_cur = _reconcile_discovery_ledger_with_attempts(
                        study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                        max_new_renders=int(max_new_renders), require_non_empty=True,
                    )
                    stopped = _write_stopped_state(
                        study_dir=sdir,
                        study_id=study_id,
                        reason="hazardous_overload_peak_detected",
                        detail={"trial_id": tid, "peak_dbfs": fp["clip_summary"]["peak_dbfs"]},
                        budget_stats=st_cur,
                    )
                    in_progress_marker.unlink(missing_ok=True)
                    return {
                        "study_id": study_id,
                        "study_status": "stopped_incomplete",
                        "stop_reason": stopped["stop_reason"],
                        "budget_used": int(st_cur["dispatched"]),
                        "takes_completed": int(st_cur["completed"]),
                    }
                onset_s = compute_objective_onset_sec(pcm)
                cs = fp["clip_summary"]
                takes_summary.append(
                    {
                        "order_index": int(tr["order_index"]),
                        "trial_id": tid,
                        "attempt_id": aid,
                        "context_id": tr["context_id"],
                        "arm": tr["arm"],
                        "seed": int(tr["seed"]),
                        "is_gate_repeat": bool(tr["is_gate_repeat"]),
                        "objective_onset_sec": onset_s,
                        "rms_dbfs": cs.get("rms_dbfs"),
                        "peak_dbfs": cs.get("peak_dbfs"),
                        "integrated_lufs": cs.get("integrated_lufs"),
                        "true_peak_dbtp": cs.get("true_peak_dbtp"),
                        "drone_or_squeal_flag": bool(hl.get("drone_or_squeal_flag")),
                        "overload_peak_ge_0dbfs": bool(hl.get("overload_peak_ge_0dbfs")),
                        "silent": bool(hl.get("silent")),
                    }
                )

            # T vs PK already verified fail-fast as each pair arrived; collect T vs P codec tail
            assert set(verified_t_vs_pk.keys()) == {"ctx_I", "ctx_II"}, (
                f"Expected verified T vs PK prefix checks for both contexts, got {verified_t_vs_pk}"
            )
            t_vs_pk: dict[str, dict[str, Any]] = dict(verified_t_vs_pk)
            t_vs_p: dict[str, dict[str, Any]] = {}
            for ctx_id in ("ctx_I", "ctx_II"):
                tid_t = f"{study_id}__{ctx_id}__T"
                tid_p = f"{study_id}__{ctx_id}__P"
                toks_t = input_tokens_by_trial[tid_t]
                toks_p = input_tokens_by_trial[tid_p]
                diffs_p_t = np.flatnonzero(np.any(toks_p != toks_t, axis=1))
                last_diff_p_t = int(diffs_p_t[-1]) if diffs_p_t.size else None
                t_vs_p[ctx_id] = {
                    "changed_input_steps_count": int(diffs_p_t.size),
                    "last_input_token_diff_step": last_diff_p_t,
                }

            # Prepare blind queues & verify every delivered PCM16 view meets <= -1.0 dBTP!
            aud_meta = prepare_discovery_audition_queues(
                study_dir=sdir,
                study_id=study_id,
                plan=plan,
                attempt_id_by_trial=attempt_id_by_trial,
                repo_root=root,
            )
            aud_dir = sdir / "audition"
            p_key = json.loads((aud_dir / "blind_key.json").read_text(encoding="utf-8"))
            r_key = json.loads((aud_dir / "rescue_blind_key.json").read_text(encoding="utf-8"))
            max_deliv_tp = -120.0
            for meta in p_key["clips_by_id"].values():
                _, info = render_discovery_excerpt_wav_bytes(
                    band_wav_path=(root / str(meta["wav_relpath"])).resolve(),
                    window_kind="primary_0_24",
                )
                if info["delivered_true_peak_dbtp"] is not None:
                    max_deliv_tp = max(max_deliv_tp, float(info["delivered_true_peak_dbtp"]))
            for meta in r_key["clips_by_id"].values():
                _, info = render_discovery_excerpt_wav_bytes(
                    band_wav_path=(root / str(meta["wav_relpath"])).resolve(),
                    window_kind="rescue_4_28",
                )
                if info["delivered_true_peak_dbtp"] is not None:
                    max_deliv_tp = max(max_deliv_tp, float(info["delivered_true_peak_dbtp"]))

            final_stats = _reconcile_discovery_ledger_with_attempts(
                study_dir=sdir, ledger_path=budget_ledger, plan=plan,
                max_new_renders=int(max_new_renders), require_non_empty=True,
            )
            summary_payload = {
                "schema": "mrt3.experiment.discovery_summary.v1",
                "study_id": study_id,
                "study_status": "completed",
                "warm_reset_gate": gate_report,
                "takes": takes_summary,
                "t_vs_pk_prefix": t_vs_pk,
                "t_vs_p_tail": t_vs_p,
                "budget_summary": {
                    "max_new_renders": int(max_new_renders),
                    "dispatched": int(final_stats["dispatched"]),
                    "completed": int(final_stats["completed"]),
                    "failed": int(final_stats["failed"]),
                },
                "audition_summary": {
                    **aud_meta,
                    "max_delivered_true_peak_4x_dbtp": round(max_deliv_tp, 3),
                },
            }
            atomic_write_json(sdir / "discovery_summary.json", summary_payload)
            catalog.record_comparison(
                study_id=study_id,
                comparison_id="discovery_pilot_summary",
                extractor_version=EXTRACTOR_VERSION,
                payload=summary_payload,
            )

            cum_sec = round(_persist_timings(), 2)
            render_secs = [t["render_sec"] for t in per_take_timings]
            timings_doc = {
                "study_id": study_id,
                "cold_model_load_sec": cold_load_sec,
                "per_take": per_take_timings,
                "render_median_sec": (
                    round(float(np.median(render_secs)), 3) if render_secs else None
                ),
                "render_min_sec": round(min(render_secs), 3) if render_secs else None,
                "render_max_sec": round(max(render_secs), 3) if render_secs else None,
                "total_sec": cum_sec,
            }
            atomic_write_json(sdir / "execution_timings.json", timings_doc)
            atomic_write_json(
                state_path,
                {
                    "schema": "mrt3.experiment.discovery_study_state.v1",
                    "study_id": study_id,
                    "status": "completed",
                    "completed_takes": 11,
                    "musical_takes": 10,
                    "blind_ballot_ready": True,
                },
            )

            report_md = render_discovery_report_md(
                study_id=study_id,
                design=design_payload,
                summary=summary_payload,
                timings=timings_doc,
            )
            atomic_write_text(sdir / "report.md", report_md)

            before_ids = catalog.identity_snapshot()
            catalog.rebuild_from_disk()
            after_ids = catalog.identity_snapshot()
            assert before_ids == after_ids, "Catalog rebuild identity mismatch after discovery!"

            verify_published_discovery_study(
                study_id=study_id,
                repo_root=root,
                experiments_root=exp_root,
                practice_studio_root=ps_root,
                verify_pinned_prompt_digest=verify_pinned_prompt_digest,
                _allow_in_progress_marker=True,
            )
            in_progress_marker.unlink(missing_ok=True)
            return {
                "study_id": study_id,
                "study_status": "completed",
                "takes_completed": 11,
                "musical_takes": 10,
                "warm_reset_passed": True,
                "budget_used": int(final_stats["dispatched"]),
                "audition_primary_clips": 12,
                "audition_rescue_clips": 10,
            }
        finally:
            _persist_timings()


def verify_published_discovery_study(
    *,
    study_id: str = DISCOVERY_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    practice_studio_root: Path = DEFAULT_PRACTICE_STUDIO_ROOT,
    allow_stopped: bool = False,
    verify_pinned_prompt_digest: bool = True,
    _allow_in_progress_marker: bool = False,
) -> dict[str, Any]:
    """Strictly read-only comprehensive verifier for a published or stopped discovery study."""
    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    sdir = exp_root / study_id
    _ = practice_studio_root

    if not _allow_in_progress_marker:
        assert not (sdir / "_in_progress.json").exists(), "Study still has _in_progress.json"
    pending_dir = sdir / "_pending"
    assert not pending_dir.is_dir() or not list(pending_dir.glob("*.json")), (
        "Study has unreconciled files in _pending/"
    )

    state_path = sdir / "study_state.json"
    assert state_path.is_file(), f"Missing study_state.json in {sdir}"
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    status = str(state_doc.get("status") or "")

    prompts = load_pinned_discovery_prompts(
        exp_root, verify_pinned_digest=verify_pinned_prompt_digest
    )
    bundle = verify_staged_discovery_bundle(sdir)
    disk_design = json.loads((sdir / "design.json").read_text(encoding="utf-8"))
    assert disk_design.get("study_id") == study_id
    assert disk_design["prompts"] == prompts, "design.json prompts disagree with pinned R0 rev2"
    assert disk_design["prompts"]["source_study"] == REQUIRED_PROMPT_SOURCE_STUDY
    assert disk_design["prompts"]["reserve_C_sealed"]["strictly_excluded"] is True

    disk_trials = [
        json.loads(ln)
        for ln in (sdir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(disk_trials) == 11
    max_renders = int((disk_design.get("budgets") or {}).get("max_new_renders", 11))
    budget_stats = _reconcile_discovery_ledger_with_attempts(
        study_dir=sdir,
        ledger_path=sdir / "_budget" / "render_budget.jsonl",
        plan=disk_trials,
        max_new_renders=max_renders,
        require_non_empty=(status == "completed"),
    )

    if status == "stopped_incomplete":
        if not allow_stopped:
            raise AssertionError(
                f"Discovery study {study_id!r} stopped incomplete ({state_doc.get('stop_reason')})"
            )
        assert state_doc.get("blind_ballot_suppressed") is True
        assert state_doc.get("winner_withheld") is True
        assert not (sdir / "audition" / "public_queue.json").exists(), (
            "Stopped incomplete study must not publish a full blind ballot"
        )
        return {
            "study_id": study_id,
            "verify_only": True,
            "verified": True,
            "study_status": "stopped_incomplete",
            "stop_reason": state_doc.get("stop_reason"),
            "budget_dispatched": budget_stats["dispatched"],
            "budget_completed": budget_stats["completed"],
            "budget_failed": budget_stats["failed"],
        }

    assert status == "completed", f"Unexpected study_state status: {status!r}"
    ps_rev = str(disk_design["practice_studio_revision"])
    for arm in DISCOVERY_ARMS:
        verify_discovery_drive_evidence(
            sdir / "drive_evidence" / "mcp" / arm,
            arm=arm,
            bundle=bundle,
            study_dir=sdir,
            expected_surface="window",
            expected_git_commit=ps_rev,
        )

    catalog = ExperimentCatalog(exp_root, repo_root=root, read_only=True)
    schedule = _build_discovery_schedule()
    att_id_by_trial: dict[str, str] = {}
    input_tokens_by_trial: dict[str, np.ndarray] = {}
    packed_by_trial: dict[str, np.ndarray] = {}
    observed_scalars_by_trial: dict[str, dict[str, dict[str, Any]]] = {}
    codes_by_trial: dict[str, np.ndarray] = {}
    pcm_by_trial: dict[str, np.ndarray] = {}
    att_by_trial: dict[str, dict[str, Any]] = {}

    with catalog._connect() as conn:
        for tr in disk_trials:
            tid = str(tr["trial_id"])
            found = _find_completed_attempt(sdir, tid)
            assert found is not None, f"Missing completed attempt for {tid}"
            aid, att = found
            att_id_by_trial[tid] = aid
            att_by_trial[tid] = att

            assert att.get("post_render_template_check_passed") is True, (
                f"Attempt {aid} missing positive post_render_template_check_passed proof"
            )
            tb = att.get("model_template_sha256_before")
            ta = att.get("model_template_sha256_after")
            if tb is not None:
                assert ta is not None and ta == tb, (
                    f"Attempt {aid} model template mismatch: before={tb}, after={ta}"
                )

            ctrl_p = (root / str(att["replay_recipe"]["controls_relpath"])).resolve()
            _verify_controls_jsonl_file(
                ctrl_p,
                expected_num_steps=DISCOVERY_NUM_STEPS,
                expected_controls_sha256=str(att["controls_sha256"]),
                expected_role=DEFAULT_ROLE,
                expected_baseline_cfg=DISCOVERY_BASELINE_CFG,
                expected_window_audio_cfg=float(DISCOVERY_BASELINE_CFG["audio"]),
            )
            wav_p = (root / str(att["wav_relpath"])).resolve()
            assert sha256_file(wav_p) == str(att["wav_file_sha256"])
            pcm, sr = read_audio_stereo_48k(wav_p)
            assert sr == TARGET_SAMPLE_RATE and sha256_pcm_48k(pcm) == str(att["pcm_sha256"])
            assert float(np.max(np.abs(pcm))) < 1.0, (
                f"Completed attempt {aid} has hazardous full-scale peak >= 0 dBFS"
            )

            codes = _load_strict_int_npy(
                (root / str(att["tokens_relpath"])).resolve(), (DISCOVERY_NUM_STEPS, 12)
            )
            assert sha256_array(codes) == str(att["tokens_sha256"])
            inp_toks = _load_strict_int_npy(
                (root / str(att["input_tokens_relpath"])).resolve(), (DISCOVERY_NUM_STEPS, 8)
            )
            assert sha256_array(inp_toks) == str(att["guitar_tokens_sha256"])

            ct_p = (root / str(att["call_trace_relpath"])).resolve()
            ct_doc, packed_p, packed = verify_call_trace_against_schedule(
                call_trace_path=ct_p,
                guitar_tokens=inp_toks,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=schedule,
                expected_seed=int(tr["seed"]),
                expected_call_trace_file_sha256=str(att["call_trace_file_sha256"]),
                expected_packed_cond_file_sha256=str(att["packed_cond_file_sha256"]),
            )
            assert packed_p.resolve() == (root / str(att["packed_cond_relpath"])).resolve()
            assert sha256_array(packed) == str(att["packed_cond_sha256"])
            assert list(ct_doc["prng_key_u32"]) == list(att["prng_key_u32"])
            assert str(ct_doc["observed_scalars_sha256"]) == str(att["observed_scalars_sha256"])

            akey = make_analysis_key(study_id, tid, aid, EXTRACTOR_VERSION)
            an_row = conn.execute(
                "SELECT payload_json FROM analyses WHERE analysis_key = ?", (akey,)
            ).fetchone()
            assert an_row is not None
            an_path = sdir / "attempts" / tid / aid / "features" / f"{EXTRACTOR_VERSION}.json"
            an_disk = json.loads(an_path.read_text(encoding="utf-8"))
            assert an_disk.get("schema") == ANALYSIS_RECORD_SCHEMA
            assert canonical_json_bytes(an_disk) == canonical_json_bytes(
                json.loads(an_row["payload_json"])
            )

            input_tokens_by_trial[tid] = inp_toks
            packed_by_trial[tid] = packed
            observed_scalars_by_trial[tid] = ct_doc["observed_scalars_by_step"]
            codes_by_trial[tid] = codes
            pcm_by_trial[tid] = pcm

        # Re-verify Warm-Reset Gate (A0 vs A1 + shared worker/templates across A0 -> B -> A1)
        tid_a0 = str(disk_trials[0]["trial_id"])
        tid_b = str(disk_trials[1]["trial_id"])
        tid_a1 = str(disk_trials[2]["trial_id"])
        assert budget_stats.get("gate_completed_order") == [tid_a0, tid_b, tid_a1], (
            f"Gate completed order mismatch: {budget_stats.get('gate_completed_order')}"
        )
        wrg_re = compare_warm_reset_pair(
            a0_input_tokens=input_tokens_by_trial[tid_a0],
            a1_input_tokens=input_tokens_by_trial[tid_a1],
            a0_packed_rows=packed_by_trial[tid_a0],
            a1_packed_rows=packed_by_trial[tid_a1],
            a0_prng_key_u32=list(att_by_trial[tid_a0]["prng_key_u32"]),
            a1_prng_key_u32=list(att_by_trial[tid_a1]["prng_key_u32"]),
            a0_controls_sha256=str(att_by_trial[tid_a0]["controls_sha256"]),
            a1_controls_sha256=str(att_by_trial[tid_a1]["controls_sha256"]),
            a0_observed_scalars=observed_scalars_by_trial[tid_a0],
            a1_observed_scalars=observed_scalars_by_trial[tid_a1],
            a0_all_codes=codes_by_trial[tid_a0],
            a1_all_codes=codes_by_trial[tid_a1],
            a0_pcm=pcm_by_trial[tid_a0],
            a1_pcm=pcm_by_trial[tid_a1],
            a0_wav_sha256=str(att_by_trial[tid_a0]["wav_file_sha256"]),
            a1_wav_sha256=str(att_by_trial[tid_a1]["wav_file_sha256"]),
            worker_sessions={
                "A0": str(att_by_trial[tid_a0].get("worker_session_id") or ""),
                "B": str(att_by_trial[tid_b].get("worker_session_id") or ""),
                "A1": str(att_by_trial[tid_a1].get("worker_session_id") or ""),
            },
            template_hashes={
                "model_before_A0_cold": att_by_trial[tid_a0].get("model_template_sha256_before"),
                "model_A0_cold": att_by_trial[tid_a0].get("model_template_sha256_after"),
                "model_before_B_stress": att_by_trial[tid_b].get("model_template_sha256_before"),
                "model_B_stress": att_by_trial[tid_b].get("model_template_sha256_after"),
                "model_before_A1_warm_repeat": att_by_trial[tid_a1].get(
                    "model_template_sha256_before"
                ),
                "model_A1_warm_repeat": att_by_trial[tid_a1].get("model_template_sha256_after"),
                "encoder_A0_cold": (att_by_trial[tid_a0].get("encode_meta") or {}).get(
                    "encoder_template_sha256"
                ),
                "encoder_B_stress": (att_by_trial[tid_b].get("encode_meta") or {}).get(
                    "encoder_template_sha256"
                ),
                "encoder_A1_warm_repeat": (att_by_trial[tid_a1].get("encode_meta") or {}).get(
                    "encoder_template_sha256"
                ),
            },
        )
        wrg_re["b_verified_independently"] = True
        wrg_re["b_trial_id"] = tid_b
        wrg_re["a0_trial_id"] = tid_a0
        wrg_re["a1_trial_id"] = tid_a1
        assert wrg_re["passed"] is True, f"Warm-reset gate failed verification: {wrg_re}"

        # Re-verify warm_reset_gate.json on disk & SQLite against recomputed gate report!
        wrg_disk_path = sdir / "warm_reset_gate.json"
        assert wrg_disk_path.is_file(), f"Missing warm_reset_gate.json: {wrg_disk_path}"
        wrg_disk = json.loads(wrg_disk_path.read_text(encoding="utf-8"))
        assert canonical_json_bytes(wrg_disk) == canonical_json_bytes(wrg_re), (
            "On-disk warm_reset_gate.json disagrees with independently recomputed gate result"
        )
        wrg_cmp_key = make_comparison_key(
            study_id, "warm_reset_determinism_gate", EXTRACTOR_VERSION
        )
        wrg_row = conn.execute(
            "SELECT payload_json FROM comparisons WHERE comparison_key = ?", (wrg_cmp_key,)
        ).fetchone()
        assert wrg_row is not None, "Missing warm_reset_determinism_gate comparison in SQLite"
        assert canonical_json_bytes(wrg_re) == canonical_json_bytes(
            json.loads(wrg_row["payload_json"])["payload"]
        ), "SQLite warm_reset_determinism_gate disagrees with recomputed gate result"

        # Re-verify T vs PK exact prefix ([0, d) codes & [0, d * 1920) PCM16)
        for ctx_id in ("ctx_I", "ctx_II"):
            tid_pk = f"{study_id}__{ctx_id}__PK"
            tid_t = f"{study_id}__{ctx_id}__T"
            diffs = np.flatnonzero(
                np.any(input_tokens_by_trial[tid_pk] != input_tokens_by_trial[tid_t], axis=1)
            )
            assert diffs.size > 0
            d_step = int(diffs[0])
            assert np.array_equal(codes_by_trial[tid_pk][:d_step], codes_by_trial[tid_t][:d_step])
            assert np.array_equal(
                pcm_by_trial[tid_pk][: d_step * FRAME_HOP_SAMPLES],
                pcm_by_trial[tid_t][: d_step * FRAME_HOP_SAMPLES],
            )

        # Verify summary comparison synced with SQLite & warm_reset_gate
        sum_disk = json.loads((sdir / "discovery_summary.json").read_text(encoding="utf-8"))
        assert canonical_json_bytes(sum_disk.get("warm_reset_gate")) == canonical_json_bytes(
            wrg_re
        ), "discovery_summary.json warm_reset_gate disagrees with recomputed gate result"
        sum_key = make_comparison_key(study_id, "discovery_pilot_summary", EXTRACTOR_VERSION)
        sum_row = conn.execute(
            "SELECT payload_json FROM comparisons WHERE comparison_key = ?", (sum_key,)
        ).fetchone()
        assert sum_row is not None
        assert canonical_json_bytes(sum_disk) == canonical_json_bytes(
            json.loads(sum_row["payload_json"])["payload"]
        )

    # Pure blind audition queue validation (A1 excluded, >= 4 repeat separation, zero leaks!)
    aud_counts = validate_discovery_audition_files(
        study_dir=sdir,
        study_id=study_id,
        repo_root=root,
        plan=disk_trials,
        attempt_id_by_trial=att_id_by_trial,
    )

    # Substantive blind-safe report.md verification
    rep_txt = (sdir / "report.md").read_text(encoding="utf-8")
    assert len(rep_txt.strip()) > 100 and not _DISCOVERY_ID_ANY_RE.search(rep_txt)
    exp_rep = render_discovery_report_md(
        study_id=study_id, design=disk_design, summary=sum_disk, timings=None
    )
    assert _normalize_discovery_report(rep_txt) == _normalize_discovery_report(exp_rep), (
        "discovery report.md disagrees substantively with verified study results"
    )

    return {
        "study_id": study_id,
        "verify_only": True,
        "verified": True,
        "study_status": "completed",
        "takes_verified": 11,
        "musical_takes_verified": 10,
        "warm_reset_passed": True,
        "budget_dispatched": budget_stats["dispatched"],
        "budget_completed": budget_stats["completed"],
        "budget_failed": budget_stats["failed"],
        "audition_primary_clips": aud_counts["primary_total_clips"],
        "audition_rescue_clips": aud_counts["rescue_total_clips"],
    }
