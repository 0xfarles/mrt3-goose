"""Milestone M3 (Run 2): 16-take 2x2x2x2 factorial screen with single-worker locking,
persistent cross-restart render budget accounting, Stage 1 pre-expansion viability gate,
atomic resume, paired block statistics, and blind audition queue preparation.
"""

from __future__ import annotations

import fcntl
import io
import json
import math
import os
import re
import shutil
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k
from mrt3_goose.experiments.bundle import (
    DEFAULT_DUCK_DEPTH_DB,
    DUCK_PRESS_FRAME,
    DUCK_RELEASE_FRAME,
    PRIMARY_SEGMENTS,
    RUN_TOTAL_FRAMES,
    assert_study_not_published,
    reuse_verified_bundle,
    verify_published_bundle,
)
from mrt3_goose.experiments.catalog import (
    ANALYSIS_RECORD_SCHEMA,
    ExperimentCatalog,
    make_analysis_key,
    make_comparison_key,
)
from mrt3_goose.experiments.drive_bridge import (
    reconstruct_expected_model_send,
    run_drive_scenario,
    verify_and_stitch_drive_evidence,
)
from mrt3_goose.experiments.fingerprint import (
    CAUSAL_STFT_HALF_WIN_SEC,
    compute_primary_y_from_fingerprint,
    cosine_distance,
    extract_fingerprint_v1,
    fit_causal_prefix_phase,
    select_causal_reference_pairs_4bar,
)
from mrt3_goose.experiments.lufs import true_peak_dbfs_48k
from mrt3_goose.experiments.mlx_driver import (
    CODEBOOK_VOCAB_SIZE,
    DEFAULT_MODEL_NAME,
    OfflineMlxDriver,
    compile_performance_schedule,
    compute_earliest_actual_divergence,
    verify_mlxfn_step_args,
)
from mrt3_goose.experiments.reports import render_run2_report_md
from mrt3_goose.experiments.run1 import (
    DEFAULT_PRACTICE_STUDIO_ROOT,
    RUN1_STUDY_ID,
    _build_attempt_input_provenance,
    _drive_git_commit,
    _git_head,
    _load_anchor_and_selected_prompts,
    _max_abs_err,
    _verify_controls_jsonl_file,
)
from mrt3_goose.experiments.schema import (
    EXTRACTOR_VERSION,
    STUDY_SCHEMA,
    atomic_write_json,
    atomic_write_text,
    canonical_json_bytes,
    relpath_str,
    sha256_array,
    sha256_file,
    sha256_pcm_48k,
)

RUN2_STUDY_ID = "run2_gms_input_strength_v1"
RUN2_SEEDS: tuple[int, ...] = (42, 1337)
RUN2_ARMS: tuple[dict[str, Any], ...] = (
    {
        "arm": "drums0_in12",
        "label": "Arm A (Drums 0 dB, Input 1.2)",
        "drums_duck_db": 0.0,
        "window_audio_cfg": 1.2,
        "drive_scenario_key": "unchanged_single",
    },
    {
        "arm": "drums12_in12",
        "label": "Arm B (Drums -12 dB, Input 1.2)",
        "drums_duck_db": -12.0,
        "window_audio_cfg": 1.2,
        "drive_scenario_key": "duck_primary",
    },
    {
        "arm": "drums0_in06",
        "label": "Arm C (Drums 0 dB, Input 0.6)",
        "drums_duck_db": 0.0,
        "window_audio_cfg": 0.6,
        "drive_scenario_key": "unchanged_single",
    },
    {
        "arm": "drums12_in06",
        "label": "Arm D (Drums -12 dB, Input 0.6)",
        "drums_duck_db": -12.0,
        "window_audio_cfg": 0.6,
        "drive_scenario_key": "duck_primary",
    },
)
RUN2_DRIVE_SPECS: tuple[tuple[str, list[str]], ...] = (
    ("unchanged_single", ["full_29s"]),
    ("duck_primary", [n for n, _ in PRIMARY_SEGMENTS]),
)
DEFAULT_MAX_NEW_RENDERS = 16
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_ELAPSED_SEC = 1800.0
DEFAULT_MAX_STORAGE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB soft pre-dispatch cap
ESTIMATED_TAKE_RESERVE_BYTES = 12 * 1024 * 1024  # ~12 MiB conservative per-take reserve
_BLIND_ID_RE = re.compile(r"\bexp_[0-9a-f]{8}\b")
_PUBLIC_QUEUE_FORBIDDEN = (
    "drums0_in12",
    "drums12_in12",
    "drums0_in06",
    "drums12_in06",
    "anchor_a",
    "contrast_b",
    "is_hidden_repeat",
    "seed_42",
    "seed_1337",
    "big modern",
    "jive i",
    "good2b",
)


class StudyLockError(RuntimeError):
    """Raised when a second worker attempts to lock an already-active study."""


class StudyExecutionLock:
    """Non-blocking exclusive OS file lock enforcing strict single-worker study ownership.

    Lock files live under `<experiments_root>/.locks/<study_id>.lock` (skipped by catalog
    rebuild and outside `<study_dir>` so lock checks never create or mutate published study
    directories). Uses `fcntl.flock(LOCK_EX | LOCK_NB)`, rejecting both concurrent processes
    and concurrent file descriptors in the same process immediately.
    """

    def __init__(self, experiments_root: Path, study_id: str, *, worker_id: str | None = None):
        assert study_id and "/" not in study_id and "\\" not in study_id and ".." not in study_id
        self.experiments_root = Path(experiments_root).resolve()
        self.study_id = study_id
        self.worker_id = worker_id or f"worker_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.locks_dir = self.experiments_root / ".locks"
        self.lock_path = self.locks_dir / f"{study_id}.lock"
        self._fd: int | None = None

    def acquire(self) -> StudyExecutionLock:
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            owner_txt = ""
            try:
                owner_txt = self.lock_path.read_text(encoding="utf-8").strip()
            except Exception:
                pass
            os.close(fd)
            raise StudyLockError(
                f"Concurrent launch rejected: study {self.study_id!r} is already owned by "
                f"another active worker ({owner_txt or 'lock held'})."
            ) from exc
        except Exception:
            os.close(fd)
            raise

        self._fd = fd
        payload = json.dumps(
            {
                "study_id": self.study_id,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "worker_id": self.worker_id,
                "acquired_at": time.time(),
            },
            sort_keys=True,
        )
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (payload + "\n").encode("utf-8"))
        os.fsync(fd)
        return self

    def release(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def __enter__(self) -> StudyExecutionLock:
        return self.acquire()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build_run2_trial_plan(
    *,
    study_id: str,
    anchor: dict[str, Any],
    contrast_b: dict[str, Any],
    reserve_c: dict[str, Any] | None,
    bundle_fixture_relpath: str,
    model_name: str,
    role: str = "bass+drums+other",
    seeds: tuple[int, ...] = RUN2_SEEDS,
) -> list[dict[str, Any]]:
    """Build exact 16-take Stage 1 (5 takes) -> Stage 2 (11 takes) plan; assert C1 sealed."""
    a_group = str(anchor.get("recording_group_id") or "")
    b_group = str(contrast_b.get("recording_group_id") or "")
    a_k4 = [int(x) for x in anchor["effective_k4"]]
    b_k4 = [int(x) for x in contrast_b["effective_k4"]]
    assert a_group != b_group, f"Anchor A and Contrast B share recording group: {a_group}"
    assert a_k4 != b_k4, f"Anchor A and Contrast B share k=4 codes: {a_k4}"

    if reserve_c is not None:
        c_group = str(reserve_c.get("recording_group_id") or "")
        c_k4 = [int(x) for x in reserve_c["effective_k4"]]
        c_slice = str(reserve_c.get("slice_relpath") or "")
        for label, pdoc in (("anchor_A", anchor), ("contrast_B", contrast_b)):
            assert str(pdoc.get("recording_group_id")) != c_group, (
                f"Sealed Reserve C ({c_group}) illegally scheduled as {label}!"
            )
            assert [int(x) for x in pdoc["effective_k4"]] != c_k4, (
                f"Sealed Reserve C k=4 ({c_k4}) illegally scheduled as {label}!"
            )
            if c_slice:
                assert str(pdoc.get("slice_relpath")) != c_slice, (
                    f"Sealed Reserve C slice illegally scheduled as {label}!"
                )

    prompts_map = {
        "anchor_A": {
            "prompt_key": "anchor_A",
            "prompt_label": f"Anchor A ({anchor.get('song', 'Big Modern')})",
            "candidate_id": "A",
            "recording_group_id": a_group,
            "slice_relpath": str(anchor.get("slice_relpath") or ""),
            "codes_12": [int(x) for x in anchor["codes_12"]],
            "effective_k4": a_k4,
        },
        "contrast_B": {
            "prompt_key": "contrast_B",
            "prompt_label": (
                f"Contrast {contrast_b.get('candidate_id', 'B3')} "
                f"({contrast_b.get('song', 'Jive I')})"
            ),
            "candidate_id": str(contrast_b.get("candidate_id", "B3")),
            "recording_group_id": b_group,
            "slice_relpath": str(contrast_b.get("slice_relpath") or ""),
            "codes_12": [int(x) for x in contrast_b["codes_12"]],
            "effective_k4": b_k4,
        },
    }
    arms_by_name = {a["arm"]: a for a in RUN2_ARMS}

    # Pre-registered Stage 1 (5 takes) -> Stage 2 (11 takes) execution sequence
    ordered_specs: list[tuple[int, str, int, str, str]] = [
        # Stage 1: Block 1 (Anchor A, Seed 42, all 4 arms) + Preflight (B3, Seed 42, drums0_in12)
        (1, "anchor_A", seeds[0], "drums0_in12", "stage1_block1"),
        (1, "anchor_A", seeds[0], "drums12_in12", "stage1_block1"),
        (1, "anchor_A", seeds[0], "drums0_in06", "stage1_block1"),
        (1, "anchor_A", seeds[0], "drums12_in06", "stage1_block1"),
        (1, "contrast_B", seeds[0], "drums0_in12", "stage1_b3_preflight"),
        # Stage 2: Complete Block 3 (B3, Seed 42, remaining 3 arms)
        (2, "contrast_B", seeds[0], "drums12_in12", "stage2_block3"),
        (2, "contrast_B", seeds[0], "drums0_in06", "stage2_block3"),
        (2, "contrast_B", seeds[0], "drums12_in06", "stage2_block3"),
        # Stage 2: Block 2 (Anchor A, Seed 1337, all 4 arms)
        (2, "anchor_A", seeds[1], "drums0_in12", "stage2_block2"),
        (2, "anchor_A", seeds[1], "drums12_in12", "stage2_block2"),
        (2, "anchor_A", seeds[1], "drums0_in06", "stage2_block2"),
        (2, "anchor_A", seeds[1], "drums12_in06", "stage2_block2"),
        # Stage 2: Block 4 (B3, Seed 1337, all 4 arms)
        (2, "contrast_B", seeds[1], "drums0_in12", "stage2_block4"),
        (2, "contrast_B", seeds[1], "drums12_in12", "stage2_block4"),
        (2, "contrast_B", seeds[1], "drums0_in06", "stage2_block4"),
        (2, "contrast_B", seeds[1], "drums12_in06", "stage2_block4"),
    ]

    plan: list[dict[str, Any]] = []
    for order_idx, (stage, pkey, seed, arm_name, stage_group) in enumerate(ordered_specs, 1):
        pinfo = prompts_map[pkey]
        ainfo = arms_by_name[arm_name]
        block_id = f"{pkey}__seed_{seed}"
        trial_id = f"{study_id}__{block_id}__{arm_name}"
        plan.append(
            {
                "order_index": order_idx,
                "stage": stage,
                "stage_group": stage_group,
                "trial_id": trial_id,
                "study_id": study_id,
                "pilot": "run2_gms_input_strength",
                "block_id": block_id,
                "prompt_key": pkey,
                "prompt_label": pinfo["prompt_label"],
                "prompt_candidate_id": pinfo["candidate_id"],
                "recording_group_id": pinfo["recording_group_id"],
                "prompt_id": pinfo["slice_relpath"],
                "prompt_k4": pinfo["effective_k4"],
                "style_codes_raw": pinfo["codes_12"],
                "guide_track_source": bundle_fixture_relpath,
                "arm": arm_name,
                "arm_label": ainfo["label"],
                "drums_duck_db": float(ainfo["drums_duck_db"]),
                "window_audio_cfg": float(ainfo["window_audio_cfg"]),
                "drive_scenario_key": str(ainfo["drive_scenario_key"]),
                "model_name": model_name,
                "role": role,
                "seed": int(seed),
                "status": "planned",
                "origin": "run2_factorial_screen",
            }
        )
    assert len(plan) == 16
    return plan


def compute_during_duck_summary(
    fp: dict[str, Any],
    *,
    earliest_divergence_sec: float = 15.92,
) -> dict[str, Any]:
    """Summarize bars 9-11 relative to causal loop-position-matched reference bars (5, 6, 7).

    Uses `select_causal_reference_pairs_4bar(..., obs_bars_1based=(9, 10, 11))` with explicit
    per-bar causal time-support checks so every bar is compared against the SAME 4-bar loop
    position (`9->5`, `10->6`, `11->7`). All three summary metrics (`mean_rms_delta_db`,
    `mean_attacks_per_beat_delta`, `mean_pattern16_cos_dist_vs_ref`) are computed over the
    exact same set of matched valid pairs. Explicitly distinguishes the fitted bar window
    `[phase+16, phase+22) s` from the exact held duck interval `[16, 21) s` (recovery `[21, 22) s`).
    """
    grid = fp.get("grid") or {}
    phase_sec = float(grid.get("phase_sec", 0.0))
    bpm = float(grid.get("bpm", 120.0))
    beats_per_bar = int(grid.get("beats_per_bar", 4))
    bar_sec = float(beats_per_bar) * (60.0 / bpm)

    ref_plan = select_causal_reference_pairs_4bar(
        phase_sec=phase_sec,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        earliest_divergence_sec=float(earliest_divergence_sec),
        obs_bars_1based=(9, 10, 11),
    )
    bars_by_idx = {int(b["bar_index_1based"]): b for b in fp.get("bars", [])}

    resolved_pairs: list[list[int]] = []
    matched_pairs: list[list[int]] = []
    pair_details: list[dict[str, Any]] = []
    rms_deltas: list[float] = []
    apb_deltas: list[float] = []
    cos_dists: list[float] = []

    for obs_b, nominal_ref_b in ref_plan["pairs"]:
        ref_b = int(nominal_ref_b)
        b_ref = bars_by_idx.get(ref_b)
        ref_end = (
            float(b_ref["end_sec"])
            if b_ref is not None and b_ref.get("end_sec") is not None
            else (phase_sec + ref_b * bar_sec)
        )
        # Causal support check on each reference bar (fallback 4 bars earlier if needed)
        if (ref_end + CAUSAL_STFT_HALF_WIN_SEC) > float(earliest_divergence_sec):
            alt_ref = ref_b - 4
            b_alt = bars_by_idx.get(alt_ref) if alt_ref >= 1 else None
            alt_end = (
                float(b_alt["end_sec"])
                if b_alt is not None and b_alt.get("end_sec") is not None
                else (phase_sec + alt_ref * bar_sec)
            )
            if alt_ref >= 1 and (alt_end + CAUSAL_STFT_HALF_WIN_SEC) <= float(
                earliest_divergence_sec
            ):
                ref_b = alt_ref
                b_ref = b_alt
                ref_end = alt_end
            else:
                resolved_pairs.append([int(obs_b), ref_b])
                pair_details.append(
                    {
                        "obs_bar": int(obs_b),
                        "ref_bar": ref_b,
                        "valid": False,
                        "reason": "ref_bar_crosses_causal_cutoff",
                    }
                )
                continue

        resolved_pairs.append([int(obs_b), ref_b])
        b_obs = bars_by_idx.get(int(obs_b))
        if b_obs is None or not b_obs.get("available") or b_obs.get("pattern_16_norm") is None:
            pair_details.append(
                {
                    "obs_bar": int(obs_b),
                    "ref_bar": ref_b,
                    "valid": False,
                    "reason": "obs_bar_unavailable",
                }
            )
            continue
        if b_ref is None or not b_ref.get("available") or b_ref.get("pattern_16_norm") is None:
            pair_details.append(
                {
                    "obs_bar": int(obs_b),
                    "ref_bar": ref_b,
                    "valid": False,
                    "reason": "ref_bar_unavailable",
                }
            )
            continue

        d_rms = float(b_obs["dynamics_texture"]["rms_dbfs"]) - float(
            b_ref["dynamics_texture"]["rms_dbfs"]
        )
        d_apb = float(b_obs["density_space"]["attacks_per_beat"]) - float(
            b_ref["density_space"]["attacks_per_beat"]
        )
        c_dist = cosine_distance(b_obs["pattern_16_norm"], b_ref["pattern_16_norm"])
        matched_pairs.append([int(obs_b), ref_b])
        rms_deltas.append(d_rms)
        apb_deltas.append(d_apb)
        cos_dists.append(c_dist)
        pair_details.append(
            {
                "obs_bar": int(obs_b),
                "ref_bar": ref_b,
                "valid": True,
                "rms_delta_db": round(d_rms, 4),
                "attacks_per_beat_delta": round(d_apb, 4),
                "pattern16_cos_dist": c_dist,
            }
        )

    fit_start = round(phase_sec + 8.0 * bar_sec, 4)
    fit_end = round(phase_sec + 11.0 * bar_sec, 4)
    return {
        "reference_pairs": resolved_pairs,
        "matched_valid_pairs": matched_pairs,
        "matched_pairs_count": len(matched_pairs),
        "bars_9_11_available": len(matched_pairs),
        "pair_details": pair_details,
        "mean_rms_delta_db": round(float(np.mean(rms_deltas)), 4) if rms_deltas else None,
        "mean_attacks_per_beat_delta": (
            round(float(np.mean(apb_deltas)), 4) if apb_deltas else None
        ),
        "mean_pattern16_cos_dist_vs_ref": (
            round(float(np.mean(cos_dists)), 6) if cos_dists else None
        ),
        "fitted_bar_window_sec": [fit_start, fit_end],
        "exact_held_duck_interval_sec": [16.0, 21.0],
        "exact_ramp_recovery_interval_sec": [21.0, 22.0],
        "window_overlap_note": (
            "Fitted bars 9-11 span [phase+16, phase+22) s on the causal clock; exact held "
            "-12 dB drum duck and 0.6 input_strength dip cover [16.0, 21.0) s, with 1.0 s "
            "drum recovery ramp over [21.0, 22.0) s while input_strength is back at 1.2."
        ),
    }


def compute_run2_block_statistics(
    *,
    plan: list[dict[str, Any]],
    fps_by_trial: dict[str, dict[str, Any]],
    y_by_trial: dict[str, dict[str, Any]],
    stage_timings: dict[str, float] | None = None,
    earliest_divergence_sec: float = 15.92,
) -> dict[str, Any]:
    """Compute paired block contrasts, interactions, paired prompt sensitivity, & during-duck."""
    by_block: dict[str, dict[str, dict[str, Any]]] = {}
    block_meta: dict[str, dict[str, Any]] = {}
    for row in plan:
        bid = str(row["block_id"])
        by_block.setdefault(bid, {})[str(row["arm"])] = row
        block_meta[bid] = {
            "block_id": bid,
            "prompt_key": row["prompt_key"],
            "prompt_label": row["prompt_label"],
            "prompt_candidate_id": row["prompt_candidate_id"],
            "seed": int(row["seed"]),
        }

    blocks_out: dict[str, dict[str, Any]] = {}
    all_main_drums: list[float] = []
    all_main_in: list[float] = []
    all_inter: list[float] = []
    by_prompt_drums: dict[str, list[float]] = {"anchor_A": [], "contrast_B": []}
    by_prompt_in: dict[str, list[float]] = {"anchor_A": [], "contrast_B": []}
    by_prompt_inter: dict[str, list[float]] = {"anchor_A": [], "contrast_B": []}

    for bid in sorted(by_block.keys()):
        arm_rows = by_block[bid]
        arm_stats: dict[str, dict[str, Any]] = {}
        y_vals: dict[str, float | None] = {}
        for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
            tr = arm_rows[arm_name]
            tid = str(tr["trial_id"])
            fp = fps_by_trial[tid]
            yr = y_by_trial[tid]
            y_val = float(yr["y"]) if yr.get("available") and yr.get("y") is not None else None
            y_vals[arm_name] = y_val
            arm_stats[arm_name] = {
                "trial_id": tid,
                "y_available": bool(yr.get("available")),
                "primary_y": y_val,
                "unavailable_reason": yr.get("unavailable_reason"),
                "reference_rule": (yr.get("reference_plan") or {}).get("rule"),
                "pair_distances": yr.get("pair_distances"),
                "num_available_bars": fp["clip_summary"]["num_available_bars"],
                "num_complete_bars": fp["clip_summary"]["num_complete_bars"],
                "rms_dbfs": fp["clip_summary"]["rms_dbfs"],
                "integrated_lufs": fp["clip_summary"]["integrated_lufs"],
                "drone_or_squeal_flag": fp["health"]["drone_or_squeal_flag"],
                "overload_peak_ge_0dbfs": fp["health"]["overload_peak_ge_0dbfs"],
                "during_duck": compute_during_duck_summary(
                    fp, earliest_divergence_sec=earliest_divergence_sec
                ),
            }

        ya = y_vals["drums0_in12"]
        yb = y_vals["drums12_in12"]
        yc = y_vals["drums0_in06"]
        yd = y_vals["drums12_in06"]
        all_four = all(v is not None for v in (ya, yb, yc, yd))
        if all_four:
            assert ya is not None and yb is not None and yc is not None and yd is not None
            d_drums_in12 = round(yb - ya, 6)
            d_drums_in06 = round(yd - yc, 6)
            d_in_drums0 = round(yc - ya, 6)
            d_in_drums12 = round(yd - yb, 6)
            main_drums = round(0.5 * (d_drums_in12 + d_drums_in06), 6)
            main_in = round(0.5 * (d_in_drums0 + d_in_drums12), 6)
            interaction = round(d_drums_in06 - d_drums_in12, 6)
            all_main_drums.append(main_drums)
            all_main_in.append(main_in)
            all_inter.append(interaction)
            pkey = str(block_meta[bid]["prompt_key"])
            by_prompt_drums[pkey].append(main_drums)
            by_prompt_in[pkey].append(main_in)
            by_prompt_inter[pkey].append(interaction)
        else:
            d_drums_in12 = d_drums_in06 = d_in_drums0 = d_in_drums12 = None
            main_drums = main_in = interaction = None

        blocks_out[bid] = {
            **block_meta[bid],
            "all_four_y_available": all_four,
            "arms": arm_stats,
            "contrasts": {
                "delta_drums_at_in12": d_drums_in12,
                "delta_drums_at_in06": d_drums_in06,
                "delta_in_at_drums0": d_in_drums0,
                "delta_in_at_drums12": d_in_drums12,
                "main_effect_drums": main_drums,
                "main_effect_input_dip": main_in,
                "interaction": interaction,
            },
        }

    def _sign_summary(vals: list[float], eps: float = 0.005) -> dict[str, Any]:
        if not vals:
            return {"n": 0, "mean": None, "positive": 0, "negative": 0, "near_null": 0}
        pos = sum(1 for v in vals if v > eps)
        neg = sum(1 for v in vals if v < -eps)
        nulls = sum(1 for v in vals if abs(v) <= eps)
        return {
            "n": len(vals),
            "mean": round(float(np.mean(vals)), 6),
            "min": round(float(min(vals)), 6),
            "max": round(float(max(vals)), 6),
            "positive": pos,
            "negative": neg,
            "near_null": nulls,
            "has_reversal": bool(pos > 0 and neg > 0),
        }

    # Per-seed paired prompt sensitivity: Interaction(contrast_B, s) - Interaction(anchor_A, s)
    paired_by_seed: dict[str, dict[str, Any]] = {}
    paired_inter_diffs: list[float] = []
    paired_drums_diffs: list[float] = []
    paired_in_diffs: list[float] = []
    for seed in sorted({int(b["seed"]) for b in blocks_out.values()}):
        ba = blocks_out.get(f"anchor_A__seed_{seed}")
        bb = blocks_out.get(f"contrast_B__seed_{seed}")
        if not ba or not bb:
            continue
        ca = ba["contrasts"]
        cb = bb["contrasts"]
        d_inter = (
            round(float(cb["interaction"]) - float(ca["interaction"]), 6)
            if ca["interaction"] is not None and cb["interaction"] is not None
            else None
        )
        d_drums = (
            round(float(cb["main_effect_drums"]) - float(ca["main_effect_drums"]), 6)
            if ca["main_effect_drums"] is not None and cb["main_effect_drums"] is not None
            else None
        )
        d_in = (
            round(float(cb["main_effect_input_dip"]) - float(ca["main_effect_input_dip"]), 6)
            if ca["main_effect_input_dip"] is not None and cb["main_effect_input_dip"] is not None
            else None
        )
        if d_inter is not None:
            paired_inter_diffs.append(d_inter)
        if d_drums is not None:
            paired_drums_diffs.append(d_drums)
        if d_in is not None:
            paired_in_diffs.append(d_in)
        paired_by_seed[str(seed)] = {
            "seed": seed,
            "anchor_A_interaction": ca["interaction"],
            "contrast_B_interaction": cb["interaction"],
            "delta_interaction_B_minus_A": d_inter,
            "anchor_A_main_drums": ca["main_effect_drums"],
            "contrast_B_main_drums": cb["main_effect_drums"],
            "delta_main_drums_B_minus_A": d_drums,
            "anchor_A_main_input_dip": ca["main_effect_input_dip"],
            "contrast_B_main_input_dip": cb["main_effect_input_dip"],
            "delta_main_input_dip_B_minus_A": d_in,
        }

    prompt_sensitivity: dict[str, Any] = {
        pkey: {
            "main_effect_drums_mean": (
                round(float(np.mean(by_prompt_drums[pkey])), 6) if by_prompt_drums[pkey] else None
            ),
            "main_effect_input_dip_mean": (
                round(float(np.mean(by_prompt_in[pkey])), 6) if by_prompt_in[pkey] else None
            ),
            "interaction_mean": (
                round(float(np.mean(by_prompt_inter[pkey])), 6) if by_prompt_inter[pkey] else None
            ),
        }
        for pkey in ("anchor_A", "contrast_B")
    }
    prompt_sensitivity["paired_by_seed"] = paired_by_seed
    prompt_sensitivity["delta_interaction_B_minus_A_summary"] = _sign_summary(paired_inter_diffs)
    prompt_sensitivity["delta_main_drums_B_minus_A_summary"] = _sign_summary(paired_drums_diffs)
    prompt_sensitivity["delta_main_input_dip_B_minus_A_summary"] = _sign_summary(paired_in_diffs)

    out: dict[str, Any] = {
        "extractor_version": EXTRACTOR_VERSION,
        "blocks": blocks_out,
        "overall": {
            "main_effect_drums": _sign_summary(all_main_drums),
            "main_effect_input_dip": _sign_summary(all_main_in),
            "interaction": _sign_summary(all_inter),
        },
        "prompt_sensitivity": prompt_sensitivity,
    }
    if stage_timings is not None:
        out["stage_timings_sec"] = stage_timings
    return out


def _load_strict_int_npy(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Load integer token/codebook `.npy`, checking dtype/shape/vocab BEFORE any cast."""
    assert path.is_file(), f"Missing token array: {path}"
    raw = np.load(path)
    assert np.issubdtype(raw.dtype, np.integer), (
        f"Non-integer dtype {raw.dtype} in {path}; expected integer tokens"
    )
    assert raw.shape == expected_shape, (
        f"Token shape mismatch in {path}: got {raw.shape}, expected {expected_shape}"
    )
    if raw.size > 0:
        min_v = int(raw.min())
        max_v = int(raw.max())
        assert min_v >= 0 and max_v < CODEBOOK_VOCAB_SIZE, (
            f"Token values out of [0, {CODEBOOK_VOCAB_SIZE}) in {path}: [{min_v}, {max_v}]"
        )
    return np.ascontiguousarray(raw, dtype=np.int32)


def _read_budget_ledger_entries(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for idx, ln in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        s = ln.strip()
        if not s:
            continue
        ev = json.loads(s)
        assert isinstance(ev, dict), f"Invalid budget ledger JSON object at line {idx}"
        entries.append(ev)
    return entries


def _ledger_has_reservation(ledger_path: Path, reservation_id: str) -> bool:
    for ev in _read_budget_ledger_entries(ledger_path):
        if ev.get("reservation_id") == reservation_id and ev.get("status") == "dispatched":
            return True
    return False


def _ledger_reservation_status(ledger_path: Path, reservation_id: str) -> str | None:
    """Return None (not dispatched), 'dispatched' (unresolved), 'completed', or 'failed'."""
    state: str | None = None
    for ev in _read_budget_ledger_entries(ledger_path):
        if ev.get("reservation_id") != reservation_id:
            continue
        st = str(ev.get("status") or "")
        if st in {"completed", "failed"}:
            return st
        if st == "dispatched":
            state = "dispatched"
    return state


def _reconcile_budget_ledger_with_attempts(
    *,
    study_dir: Path,
    ledger_path: Path,
    plan: list[dict[str, Any]],
    max_new_renders: int,
    require_non_empty: bool = True,
) -> dict[str, int]:
    """Strictly validate ledger slot order, uniqueness, terminal states, retry lineage,
    Stage 1 -> Stage 2 dispatch order, and 1-to-1 binding between ledger reservations
    and durable attempts on disk.

    Works identically pre-dispatch on resume AND read-only during verification, supporting
    both new manifests carrying `reservation_id` and preserved historical Run 2 manifests
    via their recorded `(take_stem, cache_key_sha256)` without modifying historical records.
    """
    valid_stems_by_tid: dict[str, str] = {}
    valid_stems: set[str] = set()
    stage_by_stem: dict[str, int] = {}
    tid_by_stem: dict[str, str] = {}
    block_by_stem: dict[str, str] = {}
    arm_by_stem: dict[str, str] = {}
    stage1_tids: set[str] = set()
    stage2_tids: set[str] = set()
    baseline_tid_by_block: dict[str, str] = {}
    for tr in plan:
        tid = str(tr["trial_id"])
        bid = str(tr["block_id"])
        arm = str(tr["arm"])
        st_num = int(tr["stage"])
        stem = f"{int(tr['seed'])}_{bid}_{arm}"
        valid_stems_by_tid[tid] = stem
        valid_stems.add(stem)
        stage_by_stem[stem] = st_num
        tid_by_stem[stem] = tid
        block_by_stem[stem] = bid
        arm_by_stem[stem] = arm
        if st_num == 1:
            stage1_tids.add(tid)
        elif st_num == 2:
            stage2_tids.add(tid)
        if arm == "drums0_in12":
            baseline_tid_by_block[bid] = tid

    # 1. Scan all durable attempt manifests on disk & enforce retry lineage per trial
    attempts_root = study_dir / "attempts"
    durable_attempts: list[dict[str, Any]] = []
    if attempts_root.is_dir():
        for tdir in sorted(p for p in attempts_root.iterdir() if p.is_dir()):
            tid = tdir.name
            assert tid in valid_stems_by_tid, f"Unexpected trial directory in attempts/: {tid}"
            a_dirs = sorted(p for p in tdir.iterdir() if p.is_dir())
            seen_completed = False
            expected_nums = list(range(1, len(a_dirs) + 1))
            parsed_nums: list[int] = []
            for adir in a_dirs:
                prefix = f"{tid}__attempt_"
                assert adir.name.startswith(prefix), (
                    f"Malformed attempt directory name {adir.name} for trial {tid}"
                )
                num_str = adir.name[len(prefix) :]
                assert num_str.isdigit(), f"Non-numeric attempt index in {adir.name}"
                parsed_nums.append(int(num_str))
            assert sorted(parsed_nums) == expected_nums, (
                f"Non-sequential retry lineage for trial {tid}: {sorted(parsed_nums)}"
            )
            for idx_num in expected_nums:
                aid = f"{tid}__attempt_{idx_num}"
                mf = tdir / aid / "manifest.json"
                assert mf.is_file(), f"Missing attempt manifest in retry lineage: {mf}"
                doc = json.loads(mf.read_text(encoding="utf-8"))
                st = str(doc.get("status") or "")
                assert not seen_completed, (
                    f"Retry attempt {aid} found after already-completed attempt in {tid}"
                )
                if st == "completed":
                    seen_completed = True
                durable_attempts.append(
                    {
                        "trial_id": tid,
                        "attempt_id": aid,
                        "status": st,
                        "expected_stem": valid_stems_by_tid[tid],
                        "doc": doc,
                    }
                )

    entries = _read_budget_ledger_entries(ledger_path)
    if not entries:
        if require_non_empty:
            raise AssertionError(f"Render budget ledger is missing or empty: {ledger_path}")
        # Even pre-dispatch, fail closed if budget-consuming attempts exist without a ledger!
        for item in durable_attempts:
            doc = item["doc"]
            st = item["status"]
            if st == "completed" and not bool(doc.get("cached", False)):
                raise RuntimeError(
                    f"Damaged/missing budget ledger: completed attempt {item['attempt_id']} "
                    "has no recorded render reservation."
                )
            if st != "completed" and doc.get("budget_charged") is not False:
                raise RuntimeError(
                    f"Damaged/missing budget ledger: failed attempt {item['attempt_id']} "
                    "has no recorded render reservation."
                )
        return {"dispatched": 0, "completed": 0, "failed": 0}

    # 2. Validate ledger ordering, sequential slot numbers, uniqueness, & terminal bindings
    dispatched_order: list[str] = []
    dispatched_by_id: dict[str, dict[str, Any]] = {}
    terminal_by_id: dict[str, dict[str, Any]] = {}
    expected_slot = 1
    for idx, ev in enumerate(entries, 1):
        res_id = str(ev.get("reservation_id") or "")
        st = str(ev.get("status") or "")
        stem = str(ev.get("take_stem") or "")
        ckey = str(ev.get("cache_key_sha256") or "")
        assert res_id and stem and ckey, (
            f"Budget ledger line {idx} missing reservation_id/take_stem/cache_key_sha256"
        )
        assert stem in valid_stems, (
            f"Budget ledger line {idx} references unknown take_stem {stem!r}"
        )
        if st == "dispatched":
            assert res_id not in dispatched_by_id, f"Duplicate dispatch reservation_id: {res_id}"
            slot_num = ev.get("slot_number")
            assert (
                isinstance(slot_num, int)
                and not isinstance(slot_num, bool)
                and slot_num == expected_slot
            ), (
                f"Budget ledger slot_number out of order at line {idx}: "
                f"{slot_num} != {expected_slot}"
            )
            expected_slot += 1
            dispatched_order.append(res_id)
            dispatched_by_id[res_id] = ev
        elif st in {"completed", "failed"}:
            assert res_id in dispatched_by_id, f"Terminal budget event without dispatch: {res_id}"
            assert res_id not in terminal_by_id, f"Duplicate terminal budget event: {res_id}"
            disp = dispatched_by_id[res_id]
            assert stem == str(disp["take_stem"]), (
                f"Terminal event take_stem mismatch for {res_id}: {stem} != {disp['take_stem']}"
            )
            assert ckey == str(disp["cache_key_sha256"]), (
                f"Terminal event cache_key_sha256 mismatch for {res_id}"
            )
            terminal_by_id[res_id] = ev
        else:
            raise AssertionError(f"Unknown budget ledger status {st!r} at line {idx}")

    n_dispatched = len(dispatched_order)
    assert n_dispatched <= int(max_new_renders), (
        f"Budget ledger dispatched {n_dispatched} > max_new_renders {max_new_renders}"
    )
    orphaned = sorted(set(dispatched_by_id.keys()) - set(terminal_by_id.keys()))
    assert not orphaned, f"Budget ledger has unresolved dispatched reservations: {orphaned}"

    # 3. Strict 1-to-1 binding between ledger reservations and budget-consuming durable attempts
    unmatched_res_ids = set(dispatched_order)

    def _att_cache_sha(doc: dict[str, Any]) -> str | None:
        ck = doc.get("cache_key")
        if isinstance(ck, dict) and isinstance(ck.get("cache_key_sha256"), str):
            return str(ck["cache_key_sha256"])
        if isinstance(doc.get("cache_key_sha256"), str) and doc["cache_key_sha256"]:
            return str(doc["cache_key_sha256"])
        return None

    for item in durable_attempts:
        doc = item["doc"]
        aid = item["attempt_id"]
        st = item["status"]
        exp_stem = item["expected_stem"]

        # Cache-hit completed attempts & pre-dispatch failed attempts do NOT consume ledger slots
        if st == "completed" and bool(doc.get("cached", False)):
            assert doc.get("reservation_id") is None, (
                f"Cache-hit attempt {aid} unexpectedly carries reservation_id"
            )
            continue
        if st != "completed" and doc.get("budget_charged") is False:
            assert doc.get("reservation_id") is None, (
                f"Pre-dispatch failed attempt {aid} unexpectedly carries reservation_id"
            )
            continue

        expected_term = "completed" if st == "completed" else "failed"
        att_res_id = doc.get("reservation_id")
        att_ckey = _att_cache_sha(doc)
        if doc.get("take_stem") is not None:
            assert str(doc["take_stem"]) == exp_stem, (
                f"Attempt {aid} take_stem mismatch: {doc['take_stem']} != {exp_stem}"
            )

        matched_rid: str | None = None
        if isinstance(att_res_id, str) and att_res_id:
            if att_res_id not in unmatched_res_ids:
                raise RuntimeError(
                    f"Budget ledger tampering/mismatch: attempt {aid} references missing or "
                    f"already-bound reservation_id {att_res_id}"
                )
            disp = dispatched_by_id[att_res_id]
            term = terminal_by_id[att_res_id]
            assert str(term["status"]) == expected_term, (
                f"Reservation {att_res_id} status {term['status']} != {expected_term} for {aid}"
            )
            assert str(disp["take_stem"]) == exp_stem, (
                f"Reservation {att_res_id} take_stem {disp['take_stem']} != {exp_stem} for {aid}"
            )
            if att_ckey is not None:
                assert str(disp["cache_key_sha256"]) == att_ckey, (
                    f"Reservation {att_res_id} cache_key_sha256 disagrees with attempt {aid}"
                )
            matched_rid = att_res_id
        else:
            # Historical manifests (e.g. preserved Run 2) bind strictly by stem + cache_key + status
            for cand_rid in dispatched_order:
                if cand_rid not in unmatched_res_ids:
                    continue
                disp = dispatched_by_id[cand_rid]
                term = terminal_by_id[cand_rid]
                if str(term["status"]) != expected_term:
                    continue
                if str(disp["take_stem"]) != exp_stem:
                    continue
                if att_ckey is not None and str(disp["cache_key_sha256"]) != att_ckey:
                    continue
                matched_rid = cand_rid
                break

        if matched_rid is None:
            raise RuntimeError(
                f"Budget ledger mismatch: budget-consuming attempt {aid} ({expected_term}, "
                f"stem={exp_stem}) has no matching unbound reservation in render_budget.jsonl!"
            )
        unmatched_res_ids.remove(matched_rid)

    if unmatched_res_ids:
        raise RuntimeError(
            f"Budget ledger has unbound reservation(s) with no matching durable attempt: "
            f"{sorted(unmatched_res_ids)}"
        )

    # 4. Enforce Stage 1 -> Stage 2 expansion boundary and per-block baseline ordering
    #    across observed ledger order (allowing Stage 1 failures/retries and verified
    #    cache-hit completions that legitimately have no new ledger dispatch).
    cached_completed_tids = {
        item["trial_id"]
        for item in durable_attempts
        if item["status"] == "completed" and bool(item["doc"].get("cached", False))
    }
    durable_completed_tids = {
        item["trial_id"] for item in durable_attempts if item["status"] == "completed"
    }
    stage2_durable_tids = {
        item["trial_id"] for item in durable_attempts if item["trial_id"] in stage2_tids
    }
    if stage2_durable_tids:
        missing_s1_durable = sorted(stage1_tids - durable_completed_tids)
        assert not missing_s1_durable, (
            f"Stage 2 durable attempt(s) exist ({sorted(stage2_durable_tids)}) without all "
            f"{len(stage1_tids)} Stage 1 completions; missing: {missing_s1_durable}"
        )

    satisfied_tids: set[str] = set(cached_completed_tids)
    stage2_dispatched = False
    first_stage2_slot: int | None = None
    for idx, ev in enumerate(entries, 1):
        st = str(ev.get("status") or "")
        stem = str(ev.get("take_stem") or "")
        tid = tid_by_stem[stem]
        stage_num = stage_by_stem[stem]
        bid = block_by_stem[stem]
        arm = arm_by_stem[stem]
        if st == "dispatched":
            if stage_num == 2:
                missing_s1 = sorted(stage1_tids - satisfied_tids)
                assert not missing_s1, (
                    f"Stage 2 take {stem!r} (slot {ev.get('slot_number')}, ledger line {idx}) "
                    f"was dispatched before all {len(stage1_tids)} Stage 1 takes completed; "
                    f"missing Stage 1 completions: {missing_s1}"
                )
                if not stage2_dispatched:
                    stage2_dispatched = True
                    first_stage2_slot = int(ev["slot_number"])
            elif stage_num == 1:
                assert not stage2_dispatched, (
                    f"Stage 1 take {stem!r} (slot {ev.get('slot_number')}, ledger line {idx}) "
                    f"was dispatched after Stage 2 expansion already began at slot "
                    f"{first_stage2_slot}"
                )
            if arm != "drums0_in12":
                base_tid = baseline_tid_by_block.get(bid)
                if base_tid is not None:
                    assert base_tid in satisfied_tids, (
                        f"Treatment arm {stem!r} (slot {ev.get('slot_number')}, ledger line "
                        f"{idx}) was dispatched before block baseline {base_tid!r} completed"
                    )
        elif st == "completed":
            satisfied_tids.add(tid)

    completed_count = sum(1 for ev in terminal_by_id.values() if ev["status"] == "completed")
    failed_count = sum(1 for ev in terminal_by_id.values() if ev["status"] == "failed")
    return {
        "dispatched": n_dispatched,
        "completed": completed_count,
        "failed": failed_count,
    }


def _reconcile_pending_attempts(
    *,
    study_dir: Path,
    study_id: str,
    catalog: ExperimentCatalog,
    repo_root: Path,
    budget_ledger: Path,
    driver: OfflineMlxDriver,
    plan: list[dict[str, Any]],
    tok_u: np.ndarray,
    tok_d: np.ndarray,
    sched_in12: dict[str, Any],
    sched_in06: dict[str, Any],
    bundle: dict[str, Any],
    drive_runs: dict[str, dict[str, Any]],
    runtime_digests: dict[str, Any],
    ps_git: str,
) -> list[str]:
    """Recover interrupted `_pending/*.json` markers & orphaned dispatches cleanly before dispatch.

    Distinguishes:
      1. Pre-dispatch interruption (no ledger entry) -> failed attempt (`budget_charged=False`).
      2. Provably interrupted dispatch (ledger `dispatched`, no terminal event, no valid cache) ->
         resolves ledger slot ONCE as `failed` (keeping slot charged) + durable failed attempt.
      3. Finished render awaiting attempt registration (ledger `completed` + verified cache) ->
         registers durable `completed` attempt without spending another slot.
      4. Ambiguous state (orphaned ledger dispatch with no `_pending`, OR ledger `dispatched`
         with verified cache already on disk, OR ledger `completed` with broken cache) ->
         STOPS LOUDLY before any new dispatch.
    """
    pending_dir = study_dir / "_pending"
    pending_files = sorted(pending_dir.glob("*.json")) if pending_dir.is_dir() else []
    plan_by_tid = {str(r["trial_id"]): r for r in plan}

    entries = _read_budget_ledger_entries(budget_ledger)
    dispatched_by_id: dict[str, dict[str, Any]] = {}
    terminal_by_id: dict[str, dict[str, Any]] = {}
    for ev in entries:
        rid = str(ev.get("reservation_id") or "")
        st = str(ev.get("status") or "")
        if st == "dispatched":
            dispatched_by_id[rid] = ev
        elif st in {"completed", "failed"}:
            terminal_by_id[rid] = ev

    pending_res_ids: set[str] = set()
    reconciled: list[str] = []
    renders_root = study_dir / "mlx_renders"
    fixtures_dir = study_dir / "fixtures"
    ev_root = study_dir / "drive_evidence"

    for pfile in pending_files:
        rec = json.loads(pfile.read_text(encoding="utf-8"))
        tid = str(rec.get("trial_id") or "")
        aid = str(rec.get("attempt_id") or "")
        res_id = str(rec.get("reservation_id") or "") or None
        if res_id is not None:
            pending_res_ids.add(res_id)
        if not tid or not aid or tid not in plan_by_tid:
            raise RuntimeError(f"Ambiguous pending attempt marker {pfile}: unknown trial/attempt")

        tr = plan_by_tid[tid]
        bid = str(tr["block_id"])
        arm = str(tr["arm"])
        seed = int(tr["seed"])
        dkey = str(tr["drive_scenario_key"])
        toks_in = tok_d if dkey == "duck_primary" else tok_u
        sched = sched_in06 if float(tr["window_audio_cfg"]) < 1.0 else sched_in12
        take_dir = renders_root / bid / arm
        take_stem = f"{seed}_{bid}_{arm}"
        att_manifest = study_dir / "attempts" / tid / aid / "manifest.json"
        if att_manifest.is_file():
            # Attempt already persisted before crash; ensure reservation isn't orphaned!
            if res_id and res_id in dispatched_by_id and res_id not in terminal_by_id:
                raise RuntimeError(
                    f"Ambiguous recovery: attempt {aid} manifest exists but ledger reservation "
                    f"{res_id} is still unresolved."
                )
            existing_doc = json.loads(att_manifest.read_text(encoding="utf-8"))
            # Idempotently sync catalog.sqlite in case interruption happened right after
            # atomic_write_json(manifest.json) and before SQLite commit!
            catalog.record_attempt(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                manifest=existing_doc,
            )
            pfile.unlink(missing_ok=True)
            reconciled.append(aid)
            continue

        expected_ckey = str(rec.get("cache_key_sha256") or "")
        if not expected_ckey:
            expected_ckey = driver.build_cache_key(
                guitar_tokens=toks_in,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=sched,
                seed=seed,
            )["cache_key_sha256"]

        # Case 1: Pre-dispatch death (no reservation in budget ledger)
        if res_id is None or res_id not in dispatched_by_id:
            catalog.record_attempt(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                manifest={
                    "status": "failed",
                    "origin": "run2_factorial_screen",
                    "pilot": "run2_gms_input_strength",
                    "block_id": bid,
                    "arm": arm,
                    "seed": seed,
                    "prompt_id": tr["prompt_id"],
                    "model_name": str(tr["model_name"]),
                    "take_stem": take_stem,
                    "cache_key_sha256": expected_ckey,
                    "reservation_id": None,
                    "budget_charged": False,
                    "pending_relpath": relpath_str(pfile, repo_root),
                    "failure": {
                        "code": "PreDispatchInterrupted",
                        "stage": str(rec.get("stage") or "mlx_render"),
                        "message": "Worker stopped before budget slot reservation.",
                    },
                },
            )
            pfile.unlink(missing_ok=True)
            reconciled.append(aid)
            continue

        # Reservation IS in budget ledger: probe on-disk cache strictly read-only!
        cached_hit, miss_reason = driver.verify_cached_take(
            guitar_tokens=toks_in,
            style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
            schedule=sched,
            seed=seed,
            out_dir=take_dir,
            take_stem=take_stem,
        )
        term_ev = terminal_by_id.get(res_id)

        # Case 2: Ledger says 'completed' -> finished render awaiting attempt registration!
        if term_ev is not None and term_ev.get("status") == "completed":
            if (
                cached_hit is None
                or cached_hit["cache_key"]["cache_key_sha256"] != expected_ckey
            ):
                raise RuntimeError(
                    f"Ambiguous recovery for {aid}: ledger reservation {res_id} is 'completed' "
                    f"but on-disk cache failed read-only verification ({miss_reason})."
                )
            scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][dkey]["filename"])
            edir = ev_root / dkey
            input_prov = _build_attempt_input_provenance(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                arm=arm,
                drive_scenario_key=dkey,
                drive_run=drive_runs[dkey],
                scenario_path=scen_path,
                evidence_dir=edir,
                guitar_tokens_sha256=cached_hit["guitar_tokens_sha256"],
                repo_root=repo_root,
                input_tokens_path=cached_hit.get("input_tokens_path"),
            )
            catalog.record_attempt(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                manifest={
                    "status": "completed",
                    "origin": "run2_factorial_screen",
                    "pilot": "run2_gms_input_strength",
                    "block_id": bid,
                    "arm": arm,
                    "seed": seed,
                    "prompt_id": tr["prompt_id"],
                    "guide_track_source": bundle["fixture_relpath"],
                    "prompt_k4": tr["prompt_k4"],
                    "style_codes_raw": tr["style_codes_raw"],
                    "style_rvq_levels": 4,
                    "model_name": str(tr["model_name"]),
                    "role": sched["role"],
                    "cfg_scales": sched["baseline_cfg"],
                    "window_audio_cfg": float(tr["window_audio_cfg"]),
                    "controls_sha256": cached_hit["controls_sha256"],
                    "dad_alpha_schedule": {"constant": 1.0},
                    "temperature": float(sched["temperature"]),
                    "top_k": int(sched["top_k"]),
                    "wav_relpath": relpath_str(cached_hit["wav_path"], repo_root),
                    "wav_file_sha256": cached_hit["wav_file_sha256"],
                    "pcm_sha256": cached_hit["pcm_sha256"],
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "channels": 2,
                    "frames": cached_hit["frames"],
                    "duration_sec": round(cached_hit["frames"] / float(TARGET_SAMPLE_RATE), 4),
                    "num_steps_25hz": cached_hit["num_steps_25hz"],
                    "tokens_relpath": relpath_str(cached_hit["all_tokens_path"], repo_root),
                    "tokens_sha256": cached_hit["tokens_sha256"],
                    "input_tokens_relpath": (
                        relpath_str(cached_hit["input_tokens_path"], repo_root)
                        if cached_hit.get("input_tokens_path") is not None
                        else None
                    ),
                    "guitar_tokens_sha256": cached_hit["guitar_tokens_sha256"],
                    "elapsed_sec": float(term_ev.get("elapsed_sec") or 0.0),
                    "cached": False,
                    "reservation_id": res_id,
                    "take_stem": take_stem,
                    "budget_charged": True,
                    "recovered_attempt_registration": True,
                    "runtime_digests": runtime_digests,
                    "cache_key": cached_hit["cache_key"],
                    "input_provenance": input_prov,
                    "failure": None,
                    "replay_recipe": {
                        "model_name": str(tr["model_name"]),
                        "seed": seed,
                        "bundle_fixture_relpath": bundle["fixture_relpath"],
                        "bundle_fixture_sha256": bundle["fixture_sha256"],
                        "practice_studio_git_commit": ps_git,
                        "controls_relpath": relpath_str(cached_hit["controls_path"], repo_root),
                        "controls_sha256": cached_hit["controls_sha256"],
                        "style_codes_raw": tr["style_codes_raw"],
                        "style_rvq_levels": 4,
                        "role": sched["role"],
                        "input_provenance": input_prov,
                    },
                },
            )
            pfile.unlink(missing_ok=True)
            reconciled.append(aid)
            continue

        # Case 3: Ledger says 'dispatched' with NO terminal event yet (e.g. hard SIGKILL)
        if term_ev is None:
            if cached_hit is not None and (
                cached_hit["cache_key"]["cache_key_sha256"] == expected_ckey
            ):
                raise RuntimeError(
                    f"Ambiguous recovery for {aid}: reservation {res_id} has no terminal ledger "
                    "event, yet verified output cache artifacts already exist on disk; stopping "
                    "before dispatch rather than misclassifying or overwriting."
                )
            # Provably interrupted mid-render -> resolve reservation ONCE, keep slot charged!
            driver.record_recovered_interruption(
                reservation_id=res_id,
                take_stem=take_stem,
                cache_key_sha256=expected_ckey,
                error_type="InterruptedWorker",
                error_message=f"Recovered interrupted dispatch for {aid} ({miss_reason})",
            )

        # Case 3 (resolved) or Case 4 (ledger already 'failed') -> record durable failed attempt
        catalog.record_attempt(
            study_id=study_id,
            trial_id=tid,
            attempt_id=aid,
            manifest={
                "status": "failed",
                "origin": "run2_factorial_screen",
                "pilot": "run2_gms_input_strength",
                "block_id": bid,
                "arm": arm,
                "seed": seed,
                "prompt_id": tr["prompt_id"],
                "model_name": str(tr["model_name"]),
                "take_stem": take_stem,
                "cache_key_sha256": expected_ckey,
                "reservation_id": res_id,
                "budget_charged": True,
                "pending_relpath": relpath_str(pfile, repo_root),
                "failure": {
                    "code": "InterruptedWorker",
                    "stage": str(rec.get("stage") or "mlx_render"),
                    "message": (
                        "Reconciled provably interrupted pending attempt left by a prior worker."
                    ),
                },
            },
        )
        pfile.unlink(missing_ok=True)
        reconciled.append(aid)

    # Any unresolved ledger dispatch NOT matched by a `_pending/*.json` is AMBIGUOUS -> stop!
    unresolved_orphans = sorted(
        rid
        for rid in dispatched_by_id
        if rid not in terminal_by_id and rid not in pending_res_ids
    )
    if unresolved_orphans:
        raise RuntimeError(
            f"Ambiguous budget ledger state: unresolved dispatched reservation(s) with no "
            f"matching _pending marker: {unresolved_orphans}; stopping before dispatch."
        )
    return reconciled


def _next_attempt_id(study_dir: Path, trial_id: str) -> tuple[str, int]:
    """Return `(attempt_id, prior_failed_count)` allocating a fresh immutable attempt ID."""
    tdir = study_dir / "attempts" / trial_id
    if not tdir.is_dir():
        return f"{trial_id}__attempt_1", 0
    existing = sorted(p.name for p in tdir.iterdir() if p.is_dir())
    failed = 0
    for name in existing:
        mf = tdir / name / "manifest.json"
        if mf.is_file():
            st = str(json.loads(mf.read_text(encoding="utf-8")).get("status", ""))
            if st != "completed":
                failed += 1
    idx = len(existing) + 1
    while (tdir / f"{trial_id}__attempt_{idx}").exists():
        idx += 1
    return f"{trial_id}__attempt_{idx}", failed


def _find_completed_attempt(study_dir: Path, trial_id: str) -> tuple[str, dict[str, Any]] | None:
    tdir = study_dir / "attempts" / trial_id
    if not tdir.is_dir():
        return None
    for cand in sorted(tdir.iterdir()):
        mf = cand / "manifest.json"
        if mf.is_file():
            doc = json.loads(mf.read_text(encoding="utf-8"))
            if str(doc.get("status")) == "completed":
                return cand.name, doc
    return None


def _strip_mutable_timings(doc: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied summary dict stripped of wall-clock/run-count timing fields."""
    out = json.loads(json.dumps(doc))
    out.pop("stage_timings_sec", None)
    s1 = out.get("stage1_gate")
    if isinstance(s1, dict):
        s1.pop("elapsed_sec", None)
        s1.pop("budget_used", None)
    if "block1_anchor_A_s42" in out:
        out.pop("elapsed_sec", None)
        out.pop("budget_used", None)
    return out


def _load_cumulative_active_sec(timing_ledger: Path) -> float:
    if not timing_ledger.is_file():
        return 0.0
    try:
        doc = json.loads(timing_ledger.read_text(encoding="utf-8"))
        return max(0.0, float(doc.get("cumulative_active_sec") or 0.0))
    except Exception:
        return 0.0


def _save_cumulative_active_sec(
    timing_ledger: Path,
    *,
    cumulative_active_sec: float,
    session_elapsed_sec: float,
    resumes_count: int,
    stage_timings: dict[str, float] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "cumulative_active_sec": round(float(cumulative_active_sec), 3),
        "last_session_elapsed_sec": round(float(session_elapsed_sec), 3),
        "resumes_count": int(resumes_count),
        "updated_at": time.time(),
    }
    if stage_timings:
        payload["stage_timings_sec"] = stage_timings
    atomic_write_json(timing_ledger, payload)


def _normalize_report_for_substantive_compare(txt: str) -> str:
    """Normalize only volatile wall-clock durations & global catalog snapshot counts so
    substantive report verification checks every study ID, model, budget, table cell,
    contrast, during-duck metric, and CLI launch command deterministically."""
    timing_prefixes = (
        "- Setup (Drive + SpectroStream + arg checks): ",
        "- Stage 1 Pre-Expansion Gate (5 takes): ",
        "- Stage 2 Remaining Blocks (11 takes): ",
        "- Total Run 2 Wall Time: ",
    )
    out_lines: list[str] = []
    for raw in txt.strip().splitlines():
        ln = raw.rstrip()
        if ln.startswith("- **Render Budget Used:** "):
            ln = re.sub(
                r"\(Stage 1 Gate: `([^`]+)` in `[^`]+`; Total wall time: `[^`]+`\)",
                r"(Stage 1 Gate: `\1` in `<TIMING>`; Total wall time: `<TIMING>`)",
                ln,
            )
        elif ln.startswith("- **Global Catalog (`"):
            ln = "- **Global Catalog:** <SNAPSHOT>"
        else:
            for pref in timing_prefixes:
                if ln.startswith(pref):
                    ln = f"{pref}`<TIMING>`"
                    break
        out_lines.append(ln)
    return "\n".join(out_lines)


def _verify_report_md_substantively(
    *,
    report_txt: str,
    study_id: str,
    disk_design: dict[str, Any],
    disk_bs: dict[str, Any],
    audition_public_doc: dict[str, Any],
    remediation_correction_verified: bool,
) -> str:
    """Verify `report.md` has zero blind clip IDs AND matches rendered study results.

    Accepts the current `render_run2_report_md` layout directly; accepts the preserved
    pre-addendum Run 2 report layout ONLY when its verified additive remediation erratum
    (`run2_m3_remediation_correction_v1.json`) is present and independently verified.
    """
    assert len(report_txt.strip()) > 100, "report.md is empty or truncated"
    assert not _BLIND_ID_RE.search(report_txt), "Blind clip ID leaked into report.md"

    dummy_catalog = {
        "db_path": "catalog.sqlite",
        "studies_count": 0,
        "studies": [],
        "attempts_count": 0,
        "rebuild_identities_verified": True,
    }
    aud_summary = {
        "total_clips": int(audition_public_doc["total_clips"]),
        "hidden_repeats_count": int(audition_public_doc["hidden_repeats_count"]),
        "target_lufs": float(audition_public_doc["target_lufs"]),
        "true_peak_ceiling_dbtp": float(audition_public_doc["true_peak_ceiling_dbtp"]),
    }
    got_norm = _normalize_report_for_substantive_compare(report_txt)

    expected_current = render_run2_report_md(
        study_id=study_id,
        extractor_version=EXTRACTOR_VERSION,
        design=disk_design,
        block_summary=disk_bs,
        catalog_summary=dummy_catalog,
        audition_public_summary=aud_summary,
        historical_pre_addendum_format=False,
    )
    if got_norm == _normalize_report_for_substantive_compare(expected_current):
        return "current"

    if remediation_correction_verified:
        expected_hist = render_run2_report_md(
            study_id=study_id,
            extractor_version=EXTRACTOR_VERSION,
            design=disk_design,
            block_summary=disk_bs,
            catalog_summary=dummy_catalog,
            audition_public_summary=aud_summary,
            historical_pre_addendum_format=True,
        )
        if got_norm == _normalize_report_for_substantive_compare(expected_hist):
            return "historical_with_verified_addendum"

    raise AssertionError(
        f"report.md for {study_id!r} disagrees substantively with verified study results"
    )


def _verify_remediation_correction_if_present(
    *,
    study_dir: Path,
    study_id: str,
    repo_root: Path,
    conn: Any,
    disk_bs: dict[str, Any],
    recomputed_bs: dict[str, Any],
    aud_counts: dict[str, int],
) -> bool:
    """Validate versioned `run2_m3_remediation_correction_v1.json` whenever present or indexed,
    including full independent measurement of all delivered audition view PCM16 samples."""
    from mrt3_goose.experiments.audition import VALID_VIEWS, render_audition_view_wav_bytes

    cid = "run2_m3_remediation_correction_v1"
    corr_path = study_dir / "comparisons" / EXTRACTOR_VERSION / f"{cid}.json"
    corr_key = make_comparison_key(study_id, cid, EXTRACTOR_VERSION)
    corr_row = conn.execute(
        "SELECT payload_json FROM comparisons WHERE comparison_key = ?", (corr_key,)
    ).fetchone()
    if not corr_path.is_file() and corr_row is None:
        return False

    assert corr_path.is_file(), f"Correction indexed in SQLite but missing on disk: {corr_path}"
    assert corr_row is not None, f"Correction present on disk but missing in SQLite: {corr_key}"
    corr_doc = json.loads(corr_path.read_text(encoding="utf-8"))
    assert isinstance(corr_doc, dict) and corr_doc.get("comparison_id") == cid
    assert canonical_json_bytes(corr_doc) == canonical_json_bytes(
        json.loads(corr_row["payload_json"])
    ), "Versioned remediation correction disagrees between disk and catalog.sqlite"

    p = corr_doc.get("payload")
    assert isinstance(p, dict) and p.get("schema") == "mrt3.experiment.run2_remediation_addendum.v1"
    assert p.get("study_id") == study_id and p.get("extractor_version") == EXTRACTOR_VERSION
    assert p.get("preserves_original_artifacts") is True
    assert p.get("primary_recovery_y_unchanged") is True

    # Verify as-run timing erratum against actual Drive duck_primary/steps.jsonl
    duck_steps = [
        json.loads(ln)
        for ln in (study_dir / "drive_evidence/duck_primary/steps.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    press_f = int(next(e for e in duck_steps if e.get("op") == "ui.press")["startFrame"])
    rel_f = int(next(e for e in duck_steps if e.get("op") == "ui.release")["startFrame"])
    err = p.get("as_run_timing_erratum") or {}
    assert int(err.get("duck_press_frame", -1)) == press_f
    assert int(err.get("duck_release_frame", -1)) == rel_f
    assert int(err.get("drum_ramp_recovery_end_frame", -1)) == rel_f + TARGET_SAMPLE_RATE
    assert int(err.get("initial_16s_four_bar_loops", -1)) == 2

    # Verify paired prompt sensitivity by seed against recomputed_bs
    ps_re = recomputed_bs["prompt_sensitivity"]
    assert p.get("paired_prompt_sensitivity_by_seed") == ps_re["paired_by_seed"]
    ps_sums = p.get("paired_prompt_sensitivity_summaries") or {}
    assert ps_sums.get("delta_interaction_B_minus_A") == ps_re[
        "delta_interaction_B_minus_A_summary"
    ]
    assert ps_sums.get("delta_main_drums_B_minus_A") == ps_re[
        "delta_main_drums_B_minus_A_summary"
    ]
    assert ps_sums.get("delta_main_input_dip_B_minus_A") == ps_re[
        "delta_main_input_dip_B_minus_A_summary"
    ]

    # Verify all 16 corrected & preserved original during-duck entries
    dd_map = p.get("corrected_during_duck_by_block")
    assert isinstance(dd_map, dict) and set(dd_map.keys()) == set(recomputed_bs["blocks"].keys())
    for bid, rb in recomputed_bs["blocks"].items():
        assert isinstance(dd_map[bid], dict)
        for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
            entry = dd_map[bid].get(arm_name)
            assert isinstance(entry, dict)
            assert entry.get("corrected") == rb["arms"][arm_name]["during_duck"]
            assert entry.get("original_mismatched_refs") == (
                disk_bs["blocks"][bid]["arms"][arm_name]["during_duck"]
            )

    # Independently measure ALL delivered audition view PCM16 samples & compare rounded maxima!
    bkey_path = study_dir / "audition" / "blind_key.json"
    bkey = json.loads(bkey_path.read_text(encoding="utf-8"))
    gtr_path = (repo_root / str(bkey["guitar_loop_relpath"])).resolve()
    max_deliv_sp = -120.0
    max_deliv_tp = -120.0
    views_measured = 0
    for meta in bkey["clips_by_id"].values():
        band_path = (repo_root / str(meta["wav_relpath"])).resolve()
        for view in VALID_VIEWS:
            wav_bytes, info = render_audition_view_wav_bytes(
                band_wav_path=band_path,
                guitar_loop_wav_path=gtr_path,
                phase_sec=float(meta["phase_sec"]),
                view=view,
            )
            deliv_pcm, deliv_sr = sf.read(
                io.BytesIO(wav_bytes), dtype="float32", always_2d=True
            )
            assert deliv_sr == TARGET_SAMPLE_RATE and deliv_pcm.shape[1] == 2
            peak_lin = float(np.max(np.abs(deliv_pcm)))
            sp_db = round(float(20.0 * math.log10(peak_lin)), 3) if peak_lin > 0.0 else None
            tp_db = round(float(true_peak_dbfs_48k(deliv_pcm)), 3) if sp_db is not None else None
            assert sp_db == info["delivered_sample_peak_dbfs"]
            assert tp_db == info["delivered_true_peak_dbtp"]
            if sp_db is not None:
                max_deliv_sp = max(max_deliv_sp, sp_db)
            if tp_db is not None:
                assert tp_db <= -1.0, (
                    f"Delivered audition view {view!r} exceeded -1.0 dBTP ceiling: {tp_db}"
                )
                max_deliv_tp = max(max_deliv_tp, tp_db)
            views_measured += 1

    hr = p.get("delivered_audition_headroom_summary") or {}
    expected_views = aud_counts["total_clips"] * len(VALID_VIEWS)
    assert views_measured == expected_views
    assert int(hr.get("views_measured", -1)) == expected_views
    assert hr.get("within_ceiling") is True
    assert float(hr["max_delivered_true_peak_4x_dbtp"]) <= -1.0
    assert float(hr["max_delivered_sample_peak_dbfs"]) <= float(
        hr["max_delivered_true_peak_4x_dbtp"]
    ) + 1e-3
    assert abs(float(hr["max_delivered_sample_peak_dbfs"]) - round(max_deliv_sp, 3)) <= 1e-3, (
        "Remediation headroom max_delivered_sample_peak_dbfs "
        f"{hr['max_delivered_sample_peak_dbfs']} differs from independently measured "
        f"{round(max_deliv_sp, 3)}"
    )
    assert abs(float(hr["max_delivered_true_peak_4x_dbtp"]) - round(max_deliv_tp, 3)) <= 1e-3, (
        f"Remediation headroom max_delivered_true_peak_4x_dbtp "
        f"{hr['max_delivered_true_peak_4x_dbtp']} differs from independently measured "
        f"{round(max_deliv_tp, 3)}"
    )
    return True


def verify_published_run2_study(
    *,
    study_id: str = RUN2_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    _allow_in_progress_marker: bool = False,
) -> dict[str, Any]:
    """Strictly read-only comprehensive verification of a published Run 2 study (zero writes)."""
    from mrt3_goose.experiments.audition import validate_blind_audition_queue_files

    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    study_dir = exp_root / study_id
    design_path = study_dir / "design.json"
    trials_path = study_dir / "trials.jsonl"
    summary_path = study_dir / "block_summary.json"
    s1_path = study_dir / "stage1_gate.json"
    report_path = study_dir / "report.md"
    for req_p in (design_path, trials_path, summary_path, s1_path, report_path):
        assert req_p.is_file(), f"Study {study_id!r} is missing required published file: {req_p}"
    if not _allow_in_progress_marker:
        assert not (study_dir / "_in_progress.json").exists(), (
            f"Study {study_id!r} still has _in_progress.json marker"
        )
    pending_dir = study_dir / "_pending"
    assert not pending_dir.is_dir() or not list(pending_dir.glob("*.json")), (
        f"Study {study_id!r} has unreconciled files in _pending/"
    )

    bundle = verify_published_bundle(study_dir)
    disk_design = json.loads(design_path.read_text(encoding="utf-8"))
    assert disk_design.get("study_id") == study_id
    assert disk_design.get("milestone") == "M3_Run2"
    assert disk_design.get("extractor_version") == EXTRACTOR_VERSION
    assert disk_design.get("bundle_fixture_sha256") == bundle["fixture_sha256"]
    prompts_cfg = disk_design.get("prompts") or {}
    assert "anchor_A" in prompts_cfg and "contrast_B" in prompts_cfg
    res_c = prompts_cfg.get("reserve_C_sealed") or {}
    assert res_c.get("strictly_excluded") is True

    fixtures_dir = study_dir / "fixtures"
    fixture_path = fixtures_dir / f"{bundle['fixture_name']}.json"
    ps_git = str(disk_design["practice_studio_git_commit"])

    drive_runs: dict[str, dict[str, Any]] = {}
    for key, cap_names in RUN2_DRIVE_SPECS:
        scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][key]["filename"])
        drive_runs[key] = verify_and_stitch_drive_evidence(
            study_dir / "drive_evidence" / key,
            expected_fixture_name=str(bundle["fixture_name"]),
            expected_fixture_path=fixture_path,
            expected_scenario_path=scen_path,
            expected_capture_names=cap_names,
            expected_total_frames=RUN_TOTAL_FRAMES,
            expected_git_commit=ps_git,
        )

    catalog = ExperimentCatalog(exp_root, repo_root=root, read_only=True)
    disk_trials = [
        json.loads(line)
        for line in trials_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(disk_trials) == 16, f"Expected 16 Run 2 trials, found {len(disk_trials)}"
    seen_tids = [str(r.get("trial_id") or "") for r in disk_trials]
    assert len(set(seen_tids)) == 16, "Duplicate trial_id rows detected in trials.jsonl"

    # Verify exact 5+11 stage order, 2x2x2x2 factor matrix, prompt identity, and C1 exclusion
    seeds_cfg = tuple(int(s) for s in (disk_design.get("seeds") or RUN2_SEEDS))
    assert len(seeds_cfg) == 2
    expected_sequence: list[tuple[int, str, int, str]] = [
        (1, "anchor_A", seeds_cfg[0], "drums0_in12"),
        (1, "anchor_A", seeds_cfg[0], "drums12_in12"),
        (1, "anchor_A", seeds_cfg[0], "drums0_in06"),
        (1, "anchor_A", seeds_cfg[0], "drums12_in06"),
        (1, "contrast_B", seeds_cfg[0], "drums0_in12"),
        (2, "contrast_B", seeds_cfg[0], "drums12_in12"),
        (2, "contrast_B", seeds_cfg[0], "drums0_in06"),
        (2, "contrast_B", seeds_cfg[0], "drums12_in06"),
        (2, "anchor_A", seeds_cfg[1], "drums0_in12"),
        (2, "anchor_A", seeds_cfg[1], "drums12_in12"),
        (2, "anchor_A", seeds_cfg[1], "drums0_in06"),
        (2, "anchor_A", seeds_cfg[1], "drums12_in06"),
        (2, "contrast_B", seeds_cfg[1], "drums0_in12"),
        (2, "contrast_B", seeds_cfg[1], "drums12_in12"),
        (2, "contrast_B", seeds_cfg[1], "drums0_in06"),
        (2, "contrast_B", seeds_cfg[1], "drums12_in06"),
    ]
    arms_by_name = {a["arm"]: a for a in RUN2_ARMS}
    c_group = str(res_c.get("recording_group_id") or "")
    c_k4 = [int(x) for x in (res_c.get("effective_k4") or [])]

    with catalog._connect() as conn:
        st_row = conn.execute(
            "SELECT payload_json FROM studies WHERE study_id = ?", (study_id,)
        ).fetchone()
        assert st_row is not None
        assert canonical_json_bytes(disk_design) == canonical_json_bytes(
            json.loads(st_row["payload_json"])
        )
        cat_trial_rows = conn.execute(
            "SELECT trial_id, payload_json FROM trials WHERE study_id = ?", (study_id,)
        ).fetchall()
        assert len(cat_trial_rows) == 16, (
            f"Catalog trials count mismatch for {study_id}: {len(cat_trial_rows)}"
        )
        cat_trials_by_id = {
            str(r["trial_id"]): json.loads(r["payload_json"]) for r in cat_trial_rows
        }

    for idx, (tr, (exp_stage, exp_pkey, exp_seed, exp_arm)) in enumerate(
        zip(disk_trials, expected_sequence, strict=True), 1
    ):
        tid = str(tr["trial_id"])
        exp_bid = f"{exp_pkey}__seed_{exp_seed}"
        exp_tid = f"{study_id}__{exp_bid}__{exp_arm}"
        ainfo = arms_by_name[exp_arm]
        p_cfg = prompts_cfg[exp_pkey]
        assert tid == exp_tid, f"Trial {idx} ID mismatch: {tid} != {exp_tid}"
        assert int(tr["order_index"]) == idx
        assert int(tr["stage"]) == exp_stage
        assert str(tr["block_id"]) == exp_bid
        assert str(tr["prompt_key"]) == exp_pkey
        assert int(tr["seed"]) == exp_seed
        assert str(tr["arm"]) == exp_arm
        assert float(tr["drums_duck_db"]) == float(ainfo["drums_duck_db"])
        assert float(tr["window_audio_cfg"]) == float(ainfo["window_audio_cfg"])
        assert str(tr["drive_scenario_key"]) == str(ainfo["drive_scenario_key"])
        assert str(tr["prompt_id"]) == str(p_cfg["slice_relpath"])
        assert [int(x) for x in tr["prompt_k4"]] == [int(x) for x in p_cfg["effective_k4"]]
        assert str(tr["recording_group_id"]) == str(p_cfg["recording_group_id"])
        assert str(tr["guide_track_source"]) == str(bundle["fixture_relpath"])
        assert str(tr["model_name"]) == str(disk_design["model_name"])
        if c_group:
            assert str(tr["recording_group_id"]) != c_group
        if c_k4:
            assert [int(x) for x in tr["prompt_k4"]] != c_k4
        assert tid in cat_trials_by_id
        assert canonical_json_bytes(tr) == canonical_json_bytes(cat_trials_by_id[tid])

    # Strict ledger <-> attempts bijection, ordering, uniqueness, & retry lineage check
    max_renders_cfg = int((disk_design.get("budgets") or {}).get("max_new_renders", 16))
    budget_stats = _reconcile_budget_ledger_with_attempts(
        study_dir=study_dir,
        ledger_path=study_dir / "_budget" / "render_budget.jsonl",
        plan=disk_trials,
        max_new_renders=max_renders_cfg,
        require_non_empty=True,
    )

    div_cfg = disk_design.get("earliest_divergence_by_arm") or {}
    assert set(div_cfg.keys()) == {"drums12_in12", "drums0_in06", "drums12_in06"}
    effective_cutoff_sec = min(float(v["effective_divergence_sec"]) for v in div_cfg.values())

    verified_attempts_by_trial: dict[str, tuple[str, dict[str, Any]]] = {}
    codes_by_block_arm: dict[tuple[str, str], np.ndarray] = {}
    inp_tokens_by_block_arm: dict[tuple[str, str], np.ndarray] = {}
    cfg_rows_by_block_arm: dict[tuple[str, str], list[dict[str, float]]] = {}
    pcm_by_block_arm: dict[tuple[str, str], np.ndarray] = {}
    saved_an_by_trial: dict[str, tuple[dict[str, Any], float]] = {}

    # Pass 1: Verify attempts, inputs, controls, WAV/PCM, strict integer token arrays, & saved JSON
    with catalog._connect() as conn:
        for tr in disk_trials:
            tid = str(tr["trial_id"])
            bid = str(tr["block_id"])
            arm = str(tr["arm"])
            found = _find_completed_attempt(study_dir, tid)
            assert found is not None, f"Missing completed attempt for trial {tid}"
            aid, _doc = found
            replay = catalog.get_replay_bundle(aid, study_id=study_id, trial_id=tid)
            att = replay["attempt_manifest"]
            verified_attempts_by_trial[tid] = (aid, att)

            assert att["status"] == "completed"
            assert att["block_id"] == bid and att["arm"] == arm
            assert int(att["seed"]) == int(tr["seed"])
            assert att["prompt_id"] == tr["prompt_id"]
            assert [int(x) for x in att["prompt_k4"]] == [int(x) for x in tr["prompt_k4"]]
            assert [int(x) for x in att["style_codes_raw"]] == [
                int(x) for x in tr["style_codes_raw"]
            ]
            assert att["model_name"] == tr["model_name"]
            assert att["role"] == tr["role"]
            assert float(att["window_audio_cfg"]) == float(tr["window_audio_cfg"])
            assert att["guide_track_source"] == tr["guide_track_source"]
            dkey = str(tr["drive_scenario_key"])
            iprov = att.get("input_provenance") or {}
            assert iprov.get("drive_scenario_key") == dkey
            assert iprov.get("model_send_pcm_sha256") == sha256_pcm_48k(
                drive_runs[dkey]["model_pcm"]
            )

            num_steps = int(att["num_steps_25hz"])
            recipe = att["replay_recipe"]
            ctrl_path = (root / str(recipe["controls_relpath"])).resolve()
            _verify_controls_jsonl_file(
                ctrl_path,
                expected_num_steps=num_steps,
                expected_controls_sha256=str(att["controls_sha256"]),
                expected_role=str(att["role"]),
                expected_baseline_cfg=att["cfg_scales"],
                expected_window_audio_cfg=float(tr["window_audio_cfg"]),
            )
            cfg_rows_by_block_arm[(bid, arm)] = [
                json.loads(ln)["cfg_scales"]
                for ln in ctrl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]

            wav_path = (root / str(att["wav_relpath"])).resolve()
            toks_path = (root / str(att["tokens_relpath"])).resolve()
            inp_toks_path = (root / str(att["input_tokens_relpath"])).resolve()
            assert sha256_file(wav_path) == str(att["wav_file_sha256"])
            disk_pcm, sr = read_audio_stereo_48k(wav_path)
            assert sr == TARGET_SAMPLE_RATE and sha256_pcm_48k(disk_pcm) == str(att["pcm_sha256"])

            # Check integer dtype, exact shape, and [0, 1024) vocab bounds BEFORE any conversion!
            codes = _load_strict_int_npy(toks_path, (num_steps, 12))
            assert sha256_array(codes) == str(att["tokens_sha256"])
            inp_toks = _load_strict_int_npy(inp_toks_path, (num_steps, 8))
            assert sha256_array(inp_toks) == str(att["guitar_tokens_sha256"])
            q0_path = wav_path.with_suffix(".npy")
            if q0_path.is_file():
                q0 = _load_strict_int_npy(q0_path, (num_steps,))
                assert np.array_equal(q0, codes[:, 0]), f"q0 mismatch in {q0_path}"
            resolved_inp = catalog.resolve_attempt_input(aid, study_id=study_id, trial_id=tid)
            assert resolved_inp["verified"] is True

            codes_by_block_arm[(bid, arm)] = codes
            inp_tokens_by_block_arm[(bid, arm)] = inp_toks
            pcm_by_block_arm[(bid, arm)] = disk_pcm

            feat_path = (
                study_dir / "attempts" / tid / aid / "features" / f"{EXTRACTOR_VERSION}.json"
            )
            assert feat_path.is_file(), f"Missing frozen v1.0.1 analysis: {feat_path}"
            an_doc = json.loads(feat_path.read_text(encoding="utf-8"))
            assert isinstance(an_doc, dict) and an_doc.get("schema") == ANALYSIS_RECORD_SCHEMA
            assert an_doc.get("study_id") == study_id and an_doc.get("trial_id") == tid
            assert an_doc.get("attempt_id") == aid
            assert an_doc.get("extractor_version") == EXTRACTOR_VERSION

            akey = make_analysis_key(study_id, tid, aid, EXTRACTOR_VERSION)
            an_row = conn.execute(
                "SELECT payload_json, primary_y FROM analyses WHERE analysis_key = ?", (akey,)
            ).fetchone()
            assert an_row is not None, f"Missing catalog analysis row for {akey}"
            assert canonical_json_bytes(an_doc) == canonical_json_bytes(
                json.loads(an_row["payload_json"])
            )
            saved_an_by_trial[tid] = (an_doc, float(an_row["primary_y"]))

        # Pass 2: Independently fit all 4 block clocks, verify all 12 shared prefixes, AND
        # compare EVERY complete frozen fingerprint against independently reconstructed PCM+clock!
        blocks_list = sorted({str(tr["block_id"]) for tr in disk_trials})
        verified_block_clocks: dict[str, dict[str, Any]] = {}
        fps_by_trial: dict[str, dict[str, Any]] = {}
        y_by_trial: dict[str, dict[str, Any]] = {}

        for bid in blocks_list:
            base_pcm = pcm_by_block_arm[(bid, "drums0_in12")]
            base_codes = codes_by_block_arm[(bid, "drums0_in12")]
            base_inp = inp_tokens_by_block_arm[(bid, "drums0_in12")]
            base_cfg = cfg_rows_by_block_arm[(bid, "drums0_in12")]
            clk = fit_causal_prefix_phase(
                base_pcm,
                bpm=120.0,
                prefix_start_sec=2.0,
                earliest_divergence_sec=effective_cutoff_sec,
                clock_mode="common_prefix",
                reference_arm="drums0_in12",
                common_prefix_verified=True,
                clock_note=(
                    f"Block {bid} common-prefix clock fit strictly before earliest effective "
                    f"divergence {effective_cutoff_sec:.4f} s."
                ),
            )
            assert not bool(clk["ambiguous"]), f"Block {bid} causal clock is ambiguous"
            verified_block_clocks[bid] = clk

            for arm_name in ("drums12_in12", "drums0_in06", "drums12_in06"):
                div = compute_earliest_actual_divergence(
                    tokens_a=base_inp,
                    tokens_b=inp_tokens_by_block_arm[(bid, arm_name)],
                    cfg_per_frame_a=base_cfg,
                    cfg_per_frame_b=cfg_rows_by_block_arm[(bid, arm_name)],
                    nominal_intervention_sec=16.0,
                )
                req_step = int(div["earliest_actual_effective_step"])
                assert req_step == int(div_cfg[arm_name]["earliest_actual_effective_step"])
                arm_codes = codes_by_block_arm[(bid, arm_name)]
                assert np.array_equal(base_codes[:req_step], arm_codes[:req_step]), (
                    f"Shared prefix mismatch in {bid} ({arm_name}) before step {req_step}"
                )

            for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
                tid = f"{study_id}__{bid}__{arm_name}"
                an_doc, sql_py = saved_an_by_trial[tid]
                fp = an_doc.get("fingerprint")
                assert isinstance(fp, dict) and fp.get("valid") is True
                re_fp = extract_fingerprint_v1(
                    pcm_by_block_arm[(bid, arm_name)],
                    bpm=120.0,
                    beats_per_bar=4,
                    phase_sec=float(clk["phase_sec"]),
                    phase_info=clk,
                    chord_schedule=["Am7", "Am7", "D9", "D9"],
                    raw_q0=codes_by_block_arm[(bid, arm_name)][:, 0],
                )
                # Compare COMPLETE frozen fingerprint (clock, bars, health, secondary metrics)!
                assert canonical_json_bytes(fp) == canonical_json_bytes(re_fp), (
                    f"Frozen v1.0.1 fingerprint differs from independent reconstruction for {tid}"
                )
                hl = re_fp.get("health") or {}
                assert hl.get("overload_peak_ge_0dbfs") is False and hl.get("silent") is False
                yr_re = compute_primary_y_from_fingerprint(
                    re_fp, earliest_divergence_sec=effective_cutoff_sec
                )
                assert yr_re["available"] is True
                assert abs(float(an_doc["primary_y"]) - float(yr_re["y"])) <= 1e-6
                assert abs(sql_py - float(yr_re["y"])) <= 1e-6
                fps_by_trial[tid] = re_fp
                y_by_trial[tid] = yr_re

        # Pass 3: Verify Stage 1 gate & paired block summary comparisons against SQLite + recompute
        s1_disk = json.loads(s1_path.read_text(encoding="utf-8"))
        s1_cmp_path = (
            study_dir / "comparisons" / EXTRACTOR_VERSION / "stage1_pre_expansion_gate.json"
        )
        assert s1_cmp_path.is_file(), f"Missing versioned Stage 1 comparison: {s1_cmp_path}"
        s1_cmp_doc = json.loads(s1_cmp_path.read_text(encoding="utf-8"))
        assert canonical_json_bytes(s1_disk) == canonical_json_bytes(s1_cmp_doc["payload"])
        s1_key = make_comparison_key(study_id, "stage1_pre_expansion_gate", EXTRACTOR_VERSION)
        s1_row = conn.execute(
            "SELECT payload_json FROM comparisons WHERE comparison_key = ?", (s1_key,)
        ).fetchone()
        assert s1_row is not None
        assert canonical_json_bytes(s1_cmp_doc) == canonical_json_bytes(
            json.loads(s1_row["payload_json"])
        )
        assert s1_disk.get("passed") is True and int(s1_disk.get("takes_executed", 0)) == 5
        s1_b1 = s1_disk.get("block1_anchor_A_s42") or {}
        s1_b3 = s1_disk.get("preflight_contrast_B_s42_unchanged") or {}
        assert s1_b1.get("passed") is True and s1_b1.get("clock_ambiguous") is False
        assert s1_b3.get("passed") is True and s1_b3.get("clock_ambiguous") is False
        s1_pchecks = s1_b1.get("prefix_checks") or {}
        assert set(s1_pchecks.keys()) == {"drums12_in12", "drums0_in06", "drums12_in06"}
        for arm_name in ("drums12_in12", "drums0_in06", "drums12_in06"):
            assert s1_pchecks[arm_name].get("bit_exact") is True
        stage1_tids_expected = [str(tr["trial_id"]) for tr in disk_trials if int(tr["stage"]) == 1]
        assert len(stage1_tids_expected) == 5
        for s1_tid in stage1_tids_expected:
            assert s1_tid in verified_attempts_by_trial
            assert fps_by_trial[s1_tid].get("valid") is True
            assert y_by_trial[s1_tid].get("available") is True

        bs_disk = json.loads(summary_path.read_text(encoding="utf-8"))
        bs_cmp_path = (
            study_dir / "comparisons" / EXTRACTOR_VERSION / "run2_paired_block_summary.json"
        )
        assert bs_cmp_path.is_file(), f"Missing versioned paired summary: {bs_cmp_path}"
        bs_cmp_doc = json.loads(bs_cmp_path.read_text(encoding="utf-8"))
        assert canonical_json_bytes(bs_disk) == canonical_json_bytes(bs_cmp_doc["payload"])
        bs_key = make_comparison_key(study_id, "run2_paired_block_summary", EXTRACTOR_VERSION)
        bs_row = conn.execute(
            "SELECT payload_json FROM comparisons WHERE comparison_key = ?", (bs_key,)
        ).fetchone()
        assert bs_row is not None
        assert canonical_json_bytes(bs_cmp_doc) == canonical_json_bytes(
            json.loads(bs_row["payload_json"])
        )

        recomputed_bs = compute_run2_block_statistics(
            plan=disk_trials,
            fps_by_trial=fps_by_trial,
            y_by_trial=y_by_trial,
            earliest_divergence_sec=effective_cutoff_sec,
        )
        assert isinstance(bs_disk.get("blocks"), dict) and set(bs_disk["blocks"].keys()) == set(
            recomputed_bs["blocks"].keys()
        )
        for bid, rb in recomputed_bs["blocks"].items():
            db = bs_disk["blocks"][bid]
            assert db.get("all_four_y_available") is True
            assert db.get("contrasts") == rb["contrasts"], f"Block {bid} contrasts mismatch"
            for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
                da = db["arms"][arm_name]
                ra = rb["arms"][arm_name]
                assert da["y_available"] is True
                assert abs(float(da["primary_y"]) - float(ra["primary_y"])) <= 1e-6
        assert bs_disk.get("overall") == recomputed_bs["overall"], "Overall summary mismatch"
        ps_disk = bs_disk.get("prompt_sensitivity") or {}
        for pkey in ("anchor_A", "contrast_B"):
            assert ps_disk.get(pkey) == recomputed_bs["prompt_sensitivity"][pkey]
        if "paired_by_seed" in ps_disk:
            assert (
                ps_disk["paired_by_seed"] == recomputed_bs["prompt_sensitivity"]["paired_by_seed"]
            )
        bud_sum = bs_disk.get("budget_summary") or {}
        assert int(bud_sum.get("new_renders_used", -1)) == budget_stats["dispatched"]

        # Verify blind audition queue & key via pure deterministic recomputation (no mapping leaks!)
        att_id_by_trial = {tid: aid for tid, (aid, _att) in verified_attempts_by_trial.items()}
        aud_counts = validate_blind_audition_queue_files(
            study_dir=study_dir,
            study_id=study_id,
            repo_root=root,
            plan=disk_trials,
            attempt_id_by_trial=att_id_by_trial,
            block_summary=bs_disk,
            block_clocks=verified_block_clocks,
            expected_guitar_sha256=str(bundle["stems"]["guitar"]["file_sha256"]),
        )

        # Verify versioned remediation correction whenever present on disk or indexed in SQLite,
        # including full independent measurement of all delivered audition view PCM16 peaks!
        corr_verified = _verify_remediation_correction_if_present(
            study_dir=study_dir,
            study_id=study_id,
            repo_root=root,
            conn=conn,
            disk_bs=bs_disk,
            recomputed_bs=recomputed_bs,
            aud_counts=aud_counts,
        )

        # Substantively verify report.md (zero blind IDs + exact rendered metrics/tables!)
        report_txt = report_path.read_text(encoding="utf-8")
        aud_pub_doc = json.loads(
            (study_dir / "audition" / "public_queue.json").read_text(encoding="utf-8")
        )
        report_mode = _verify_report_md_substantively(
            report_txt=report_txt,
            study_id=study_id,
            disk_design=disk_design,
            disk_bs=bs_disk,
            audition_public_doc=aud_pub_doc,
            remediation_correction_verified=corr_verified,
        )

    return {
        "study_id": study_id,
        "verify_only": True,
        "verified": True,
        "takes_verified": len(verified_attempts_by_trial),
        "budget_dispatched": budget_stats["dispatched"],
        "budget_completed": budget_stats["completed"],
        "budget_failed": budget_stats["failed"],
        "shared_prefixes_verified": 12,
        "blind_queue_ready": True,
        "blind_queue_clips": aud_counts["total_clips"],
        "blind_hidden_repeats": aud_counts["hidden_repeats_count"],
        "remediation_correction_verified": corr_verified,
        "delivered_headroom_recomputed": bool(corr_verified),
        "report_verification_mode": report_mode,
    }


def run_m3_screen(
    *,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    practice_studio_root: Path = DEFAULT_PRACTICE_STUDIO_ROOT,
    study_id: str = RUN2_STUDY_ID,
    reuse_bundle_from: Path | str = RUN1_STUDY_ID,
    model_name: str = DEFAULT_MODEL_NAME,
    magenta_home: Path | None = None,
    prompt_b_id: str = "B3",
    reserve_c_id: str = "C1",
    max_new_renders: int = DEFAULT_MAX_NEW_RENDERS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_elapsed_sec: float = DEFAULT_MAX_ELAPSED_SEC,
    max_storage_bytes: int = DEFAULT_MAX_STORAGE_BYTES,
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    all_takes_audition: bool = False,
    driver_override: OfflineMlxDriver | None = None,
) -> dict[str, Any]:
    """Execute the 16-take Run 2 screen with single-worker lock & persistent render budget.

    Enforces:
      - Exclusive OS lock (`StudyExecutionLock`) rejecting concurrent workers immediately.
      - Persistent `render_budget.jsonl` accounting across restarts/failures.
      - Pre-expansion Stage 1 gate (5 takes: Block 1 Anchor A s42 + B3 s42 unchanged preflight)
        before expanding to Stage 2's remaining 11 takes (0 extra renders; C1 strictly sealed).
      - Blind audition queue preparation without revealing listening identities prematurely.
    """
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    study_dir = exp_root / study_id

    if verify_only:
        return verify_published_run2_study(
            study_id=study_id, repo_root=root, experiments_root=exp_root
        )

    prompts_ctx = _load_anchor_and_selected_prompts(
        exp_root, prompt_b_id=prompt_b_id, reserve_c_id=reserve_c_id
    )
    anchor = prompts_ctx["anchor_A"]
    contrast_b = prompts_ctx["contrast_B"]
    reserve_c = prompts_ctx["reserve_C_sealed"]
    assert contrast_b is not None, f"Selected Contrast B {prompt_b_id!r} not found in Run 0"
    assert reserve_c is not None, f"Sealed Reserve C {reserve_c_id!r} not found in Run 0"

    src_bundle_dir = Path(reuse_bundle_from)
    if not src_bundle_dir.is_dir():
        src_bundle_dir = exp_root / str(reuse_bundle_from)
    src_bundle = verify_published_bundle(src_bundle_dir)

    if dry_run:
        plan = build_run2_trial_plan(
            study_id=study_id,
            anchor=anchor,
            contrast_b=contrast_b,
            reserve_c=reserve_c,
            bundle_fixture_relpath=str(src_bundle["fixture_relpath"]),
            model_name=model_name,
        )
        return {
            "dry_run": True,
            "study_id": study_id,
            "reuse_bundle_from": str(src_bundle_dir),
            "source_fixture_sha256": src_bundle["fixture_sha256"],
            "model_name": model_name,
            "max_new_renders": int(max_new_renders),
            "max_retries": int(max_retries),
            "max_elapsed_sec": float(max_elapsed_sec),
            "max_storage_bytes": int(max_storage_bytes),
            "stage1_takes": [r["trial_id"] for r in plan if r["stage"] == 1],
            "stage2_takes": [r["trial_id"] for r in plan if r["stage"] == 2],
            "sealed_reserve_c": {
                "candidate_id": reserve_c_id,
                "recording_group_id": reserve_c["recording_group_id"],
                "excluded": True,
            },
        }

    # Acquire exclusive single-worker OS lock BEFORE touching ANY study file or budget ledger!
    with StudyExecutionLock(exp_root, study_id):
        in_progress_marker = study_dir / "_in_progress.json"
        if resume:
            if (
                (study_dir / "report.md").is_file()
                and (study_dir / "block_summary.json").is_file()
                and not in_progress_marker.is_file()
            ):
                raise FileExistsError(
                    f"Study {study_id!r} is already finalized/published. Use --verify-only."
                )
            assert in_progress_marker.is_file() or (study_dir / "design.json").is_file(), (
                f"Cannot --resume {study_id!r}: no existing in-progress study found at {study_dir}"
            )
        else:
            assert_study_not_published(
                study_dir,
                study_id=study_id,
                experiments_root=exp_root,
                check_publication_paths=True,
            )

        ps_root = Path(practice_studio_root).resolve()
        ps_git = _drive_git_commit(ps_root)
        goose_git = _git_head(root)

        study_dir.mkdir(parents=True, exist_ok=True)
        budget_ledger = study_dir / "_budget" / "render_budget.jsonl"
        timing_ledger = study_dir / "_budget" / "timing_ledger.json"
        prior_active_sec = _load_cumulative_active_sec(timing_ledger)
        prior_resumes = 0
        if timing_ledger.is_file():
            try:
                prior_resumes = int(
                    json.loads(timing_ledger.read_text(encoding="utf-8")).get("resumes_count", 0)
                )
            except Exception:
                prior_resumes = 0
        resumes_count = prior_resumes + (1 if resume else 0)
        catalog = ExperimentCatalog(exp_root, repo_root=root)

        # 1. Stage / reuse verified 4-bar bundle (idempotent on resume!)
        t_stage_setup = time.perf_counter()
        if (study_dir / "bundle.json").is_file():
            bundle = verify_published_bundle(study_dir)
            assert bundle["fixture_sha256"] == src_bundle["fixture_sha256"], (
                "Existing bundle.json in resumed study does not match source bundle hash!"
            )
        else:
            bundle = reuse_verified_bundle(
                src_bundle_dir, study_dir, repo_root=root, experiments_root=exp_root
            )
        fixtures_dir = study_dir / "fixtures"
        fixture_path = fixtures_dir / f"{bundle['fixture_name']}.json"

        # 2. Render / verify the two 29 s Drive Model Send tracks (unchanged_single + duck_primary)
        ev_root = study_dir / "drive_evidence"
        drive_home = study_dir / "_drive_home"
        drive_home.mkdir(parents=True, exist_ok=True)
        drive_runs: dict[str, dict[str, Any]] = {}
        for key, cap_names in RUN2_DRIVE_SPECS:
            scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][key]["filename"])
            edir = ev_root / key
            if not (edir / "manifest.json").is_file():
                if edir.exists():
                    shutil.rmtree(edir)
                run_drive_scenario(
                    practice_studio_root=ps_root,
                    scenario_path=scen_path,
                    fixtures_dir=fixtures_dir,
                    evidence_dir=edir,
                    drive_home=drive_home,
                    keep_audio=True,
                    skip_build=True,
                )
            drive_runs[key] = verify_and_stitch_drive_evidence(
                edir,
                expected_fixture_name=str(bundle["fixture_name"]),
                expected_fixture_path=fixture_path,
                expected_scenario_path=scen_path,
                expected_capture_names=cap_names,
                expected_total_frames=RUN_TOTAL_FRAMES,
                expected_git_commit=ps_git,
            )

        # Verify float32 MixEngine oracle & Room Monitor isolation on both Drive runs
        guitar_loop, _ = sf.read(
            str(fixtures_dir / "stems/guitar.wav"), dtype="float32", always_2d=True
        )
        pad_loop, _ = sf.read(str(fixtures_dir / "stems/pad.wav"), dtype="float32", always_2d=True)
        drums_loop, _ = sf.read(
            str(fixtures_dir / "stems/drums.wav"), dtype="float32", always_2d=True
        )
        oracle_u_mod, oracle_u_mon = reconstruct_expected_model_send(
            guitar_loop=guitar_loop,
            pad_loop=pad_loop,
            drums_loop=drums_loop,
            total_frames=RUN_TOTAL_FRAMES,
        )
        oracle_d_mod, oracle_d_mon = reconstruct_expected_model_send(
            guitar_loop=guitar_loop,
            pad_loop=pad_loop,
            drums_loop=drums_loop,
            total_frames=RUN_TOTAL_FRAMES,
            duck_press_frame=DUCK_PRESS_FRAME,
            duck_release_frame=DUCK_RELEASE_FRAME,
            duck_depth_db=DEFAULT_DUCK_DEPTH_DB,
        )
        u_drive = drive_runs["unchanged_single"]
        d_drive = drive_runs["duck_primary"]
        assert _max_abs_err(u_drive["model_pcm"], oracle_u_mod) <= 1e-6
        assert _max_abs_err(u_drive["monitor_pcm"], oracle_u_mon) <= 1e-6
        assert _max_abs_err(d_drive["model_pcm"], oracle_d_mod) <= 1e-6
        assert _max_abs_err(d_drive["monitor_pcm"], oracle_d_mon) <= 1e-6
        assert _max_abs_err(u_drive["monitor_pcm"], d_drive["monitor_pcm"]) == 0.0

        # 3. Initialize persistent-budget MLX driver, encode Model Send, compile schedules
        if driver_override is not None:
            driver = driver_override
        else:
            driver = OfflineMlxDriver(
                mlxfn_name=model_name,
                magenta_home=magenta_home,
                repo_root=root,
                max_new_renders=int(max_new_renders),
                budget_ledger_path=budget_ledger,
            )
        runtime_digests = driver.runtime_digests()

        tok_u = driver.encode_model_send("run2_u_studio", u_drive["model_pcm"])
        tok_d = driver.encode_model_send("run2_d_studio", d_drive["model_pcm"])
        num_frames = int(tok_u.shape[0])
        assert tok_u.shape == tok_d.shape and tok_u.shape[1] == 8

        sched_in12 = compile_performance_schedule(
            {
                "num_frames": num_frames,
                "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                "window_audio_cfg": 1.2,
                "window_start_step": 400,
                "window_end_step": 525,
            },
            controls_out_path=study_dir / "controls_in12.jsonl",
        )
        sched_in06 = compile_performance_schedule(
            {
                "num_frames": num_frames,
                "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                "window_audio_cfg": 0.6,
                "window_start_step": 400,
                "window_end_step": 525,
            },
            controls_out_path=study_dir / "controls_in06.jsonl",
        )
        if driver_override is None:
            mrt = driver.get_system(1.0)
            a12 = verify_mlxfn_step_args(
                mrt,
                guitar_tokens=tok_u,
                style_codes_raw=[int(x) for x in anchor["codes_12"]],
                schedule=sched_in12,
                check_steps=(399, 400, 524, 525),
            )
            a06 = verify_mlxfn_step_args(
                mrt,
                guitar_tokens=tok_u,
                style_codes_raw=[int(x) for x in anchor["codes_12"]],
                schedule=sched_in06,
                check_steps=(399, 400, 524, 525),
            )
            assert [
                a12["verified_args_by_step"][str(s)]["audio"] for s in (399, 400, 524, 525)
            ] == [1.2, 1.2, 1.2, 1.2]
            assert [
                a06["verified_args_by_step"][str(s)]["audio"] for s in (399, 400, 524, 525)
            ] == [1.2, 0.6, 0.6, 1.2]

        # Precompute earliest actual effective divergence per treatment arm vs drums0_in12
        div_by_arm: dict[str, dict[str, Any]] = {
            "drums12_in12": compute_earliest_actual_divergence(
                tokens_a=tok_u,
                tokens_b=tok_d,
                pcm_a=u_drive["model_pcm"],
                pcm_b=d_drive["model_pcm"],
                cfg_per_frame_a=sched_in12["cfg_scales_per_frame"],
                cfg_per_frame_b=sched_in12["cfg_scales_per_frame"],
                nominal_intervention_sec=16.0,
            ),
            "drums0_in06": compute_earliest_actual_divergence(
                tokens_a=tok_u,
                tokens_b=tok_u,
                pcm_a=u_drive["model_pcm"],
                pcm_b=u_drive["model_pcm"],
                cfg_per_frame_a=sched_in12["cfg_scales_per_frame"],
                cfg_per_frame_b=sched_in06["cfg_scales_per_frame"],
                nominal_intervention_sec=16.0,
            ),
            "drums12_in06": compute_earliest_actual_divergence(
                tokens_a=tok_u,
                tokens_b=tok_d,
                pcm_a=u_drive["model_pcm"],
                pcm_b=d_drive["model_pcm"],
                cfg_per_frame_a=sched_in12["cfg_scales_per_frame"],
                cfg_per_frame_b=sched_in06["cfg_scales_per_frame"],
                nominal_intervention_sec=16.0,
            ),
        }
        effective_cutoff_sec = min(
            float(d["causal_cutoff"]["effective_divergence_sec"]) for d in div_by_arm.values()
        )
        assert div_by_arm["drums12_in12"]["changed_input_token_steps"] > 0

        # 4. Build & freeze design.json + complete 16-row trials.jsonl upfront!
        plan = build_run2_trial_plan(
            study_id=study_id,
            anchor=anchor,
            contrast_b=contrast_b,
            reserve_c=reserve_c,
            bundle_fixture_relpath=str(bundle["fixture_relpath"]),
            model_name=model_name,
        )
        design_payload = {
            "schema": STUDY_SCHEMA,
            "study_id": study_id,
            "milestone": "M3_Run2",
            "extractor_version": EXTRACTOR_VERSION,
            "practice_studio_git_commit": ps_git,
            "mrt3_goose_git_commit": goose_git,
            "code_snapshot_sha256": runtime_digests.get("code_snapshot_sha256"),
            "model_name": model_name,
            "bundle_fixture_sha256": bundle["fixture_sha256"],
            "source_bundle_relpath": relpath_str(src_bundle_dir, root),
            "budgets": {
                "max_new_renders": int(max_new_renders),
                "max_retries": int(max_retries),
                "max_elapsed_sec": float(max_elapsed_sec),
                "max_storage_bytes": int(max_storage_bytes),
                "estimated_take_reserve_bytes": int(ESTIMATED_TAKE_RESERVE_BYTES),
                "enforcement": {
                    "max_new_renders": "hard_upfront_reservation_budget",
                    "max_elapsed_sec": "soft_pre_dispatch_cumulative_active_budget",
                    "max_storage_bytes": "soft_pre_dispatch_reserved_storage_budget",
                },
            },
            "prompts": {
                "anchor_A": {
                    "recording_group_id": anchor["recording_group_id"],
                    "slice_relpath": anchor["slice_relpath"],
                    "effective_k4": [int(x) for x in anchor["effective_k4"]],
                },
                "contrast_B": {
                    "candidate_id": prompt_b_id,
                    "recording_group_id": contrast_b["recording_group_id"],
                    "slice_relpath": contrast_b["slice_relpath"],
                    "effective_k4": [int(x) for x in contrast_b["effective_k4"]],
                },
                "reserve_C_sealed": {
                    "candidate_id": reserve_c_id,
                    "recording_group_id": reserve_c["recording_group_id"],
                    "effective_k4": [int(x) for x in reserve_c["effective_k4"]],
                    "strictly_excluded": True,
                },
            },
            "seeds": list(RUN2_SEEDS),
            "arms": [a["arm"] for a in RUN2_ARMS],
            "execution_order": {
                "stage1_pre_expansion_gate_count": 5,
                "stage2_remaining_count": 11,
                "total_takes": 16,
            },
            "blind_audition_selection_rule": {
                "default_queue_size": 10,
                "rule": (
                    "Select block with largest |interaction| on frozen v1.0.1 Y plus "
                    "matching-seed contrasting prompt block (tie-break: anchor_A__seed_42 + "
                    "contrast_B__seed_42), all 4 arms per block (8 clips) + 2 hidden exact "
                    "repeats (1 per block, largest |Y - Y_baseline|, tie-break drums12_in06), "
                    "shuffled with opaque exp_<8hex> IDs."
                ),
                "full_session_blind_lock": True,
                "target_lufs": -21.0,
                "true_peak_ceiling_dbtp": -1.0,
            },
            "earliest_divergence_by_arm": {
                k: {
                    "earliest_actual_effective_step": v["earliest_actual_effective_step"],
                    "source": v["earliest_actual_effective_step_source"],
                    "effective_divergence_sec": v["causal_cutoff"]["effective_divergence_sec"],
                }
                for k, v in div_by_arm.items()
            },
            "description": (
                "Run 2 16-take 2x2x2x2 decision screen (drums 0/-12 dB x input_strength 1.2/0.6 "
                "x Anchor A / Contrast B3 x Seeds 42/1337; C1 sealed)."
            ),
        }
        catalog.register_study(study_id, design_payload)
        catalog.write_trials(study_id, plan)

        # Reconcile pending markers & orphaned dispatches, THEN reconcile ledger <-> attempts!
        reconciled = _reconcile_pending_attempts(
            study_dir=study_dir,
            study_id=study_id,
            catalog=catalog,
            repo_root=root,
            budget_ledger=budget_ledger,
            driver=driver,
            plan=plan,
            tok_u=tok_u,
            tok_d=tok_d,
            sched_in12=sched_in12,
            sched_in06=sched_in06,
            bundle=bundle,
            drive_runs=drive_runs,
            runtime_digests=runtime_digests,
            ps_git=ps_git,
        )
        if reconciled:
            print(
                f"[Run 2] Reconciled {len(reconciled)} interrupted pending attempt(s): "
                f"{reconciled}",
                flush=True,
            )

        pre_budget_stats = _reconcile_budget_ledger_with_attempts(
            study_dir=study_dir,
            ledger_path=budget_ledger,
            plan=plan,
            max_new_renders=int(max_new_renders),
            require_non_empty=False,
        )
        driver.new_renders_used = max(driver.new_renders_used, pre_budget_stats["dispatched"])

        atomic_write_json(
            in_progress_marker,
            {
                "study_id": study_id,
                "status": "in_progress",
                "started_at": time.time(),
                "budget_ledger_relpath": relpath_str(budget_ledger, root),
            },
        )
        setup_elapsed = round(time.perf_counter() - t_stage_setup, 2)

        renders_root = study_dir / "mlx_renders"
        renders_by_trial: dict[str, dict[str, Any]] = {}
        attempt_id_by_trial: dict[str, str] = {}
        fps_by_trial: dict[str, dict[str, Any]] = {}
        y_by_trial: dict[str, dict[str, Any]] = {}
        block_clocks: dict[str, dict[str, Any]] = {}
        prefix_checks: dict[str, dict[str, Any]] = {}
        block_reasons: dict[str, list[str]] = {}

        def _persist_active_time(stage_timings: dict[str, float] | None = None) -> float:
            sess = time.perf_counter() - t0
            cum = prior_active_sec + sess
            _save_cumulative_active_sec(
                timing_ledger,
                cumulative_active_sec=cum,
                session_elapsed_sec=sess,
                resumes_count=resumes_count,
                stage_timings=stage_timings,
            )
            return cum

        def _execute_take(tr: dict[str, Any]) -> dict[str, Any]:
            tid = str(tr["trial_id"])
            bid = str(tr["block_id"])
            arm = str(tr["arm"])
            seed = int(tr["seed"])
            dkey = str(tr["drive_scenario_key"])
            toks_in = tok_d if dkey == "duck_primary" else tok_u
            sched = sched_in06 if float(tr["window_audio_cfg"]) < 1.0 else sched_in12
            take_dir = renders_root / bid / arm
            take_stem = f"{seed}_{bid}_{arm}"

            # Check existing completed attempt strictly READ-ONLY before any budget/write!
            existing = _find_completed_attempt(study_dir, tid)
            if existing is not None:
                aid, att_doc = existing
                rend, miss_reason = driver.verify_cached_take(
                    guitar_tokens=toks_in,
                    style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                    schedule=sched,
                    seed=seed,
                    out_dir=take_dir,
                    take_stem=take_stem,
                )
                if rend is None:
                    raise RuntimeError(
                        f"Existing completed attempt {aid} for {tid} failed read-only cache "
                        f"verification ({miss_reason}); refusing to spend budget or overwrite "
                        "published evidence. Authorize any retry in distinct storage with a new "
                        "attempt."
                    )
                if rend["pcm_sha256"] != str(att_doc["pcm_sha256"]):
                    raise RuntimeError(
                        f"Existing completed attempt {aid} PCM hash disagrees with manifest "
                        f"({rend['pcm_sha256']} != {att_doc['pcm_sha256']}); refusing to spend "
                        "budget or overwrite published evidence."
                    )
                attempt_id_by_trial[tid] = aid
                renders_by_trial[tid] = rend
                return rend

            # Enforce cumulative active time & reserved storage soft budgets BEFORE dispatch!
            cum_elapsed = prior_active_sec + (time.perf_counter() - t0)
            if cum_elapsed > float(max_elapsed_sec):
                raise RuntimeError(
                    f"Run 2 cumulative active time budget exceeded "
                    f"({cum_elapsed:.1f}s > {max_elapsed_sec}s)"
                )
            storage_now = _dir_size_bytes(study_dir)
            if storage_now + ESTIMATED_TAKE_RESERVE_BYTES > int(max_storage_bytes):
                raise RuntimeError(
                    f"Run 2 reserved storage budget exceeded "
                    f"({storage_now} + {ESTIMATED_TAKE_RESERVE_BYTES} > {max_storage_bytes} bytes)"
                )

            aid, prior_fails = _next_attempt_id(study_dir, tid)
            if prior_fails > int(max_retries):
                raise RuntimeError(
                    f"Run 2 max_retries exceeded for {tid} ({prior_fails} > {max_retries})"
                )

            expected_ckey = driver.build_cache_key(
                guitar_tokens=toks_in,
                style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                schedule=sched,
                seed=seed,
            )["cache_key_sha256"]
            res_id = f"slot_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            pending_file = study_dir / "_pending" / f"{tid}__{aid}.json"
            atomic_write_json(
                pending_file,
                {
                    "study_id": study_id,
                    "trial_id": tid,
                    "attempt_id": aid,
                    "block_id": bid,
                    "arm": arm,
                    "seed": seed,
                    "model_name": model_name,
                    "stage": "mlx_render",
                    "take_stem": take_stem,
                    "cache_key_sha256": expected_ckey,
                    "reservation_id": res_id,
                    "status": "dispatched",
                    "started_at": time.time(),
                },
            )
            try:
                rend = driver.render_take(
                    guitar_tokens=toks_in,
                    style_codes_raw=[int(x) for x in tr["style_codes_raw"]],
                    schedule=sched,
                    seed=seed,
                    out_dir=take_dir,
                    take_stem=take_stem,
                    bypass_cache=False,
                    reservation_id=res_id,
                )
                scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][dkey]["filename"])
                edir = ev_root / dkey
                input_prov = _build_attempt_input_provenance(
                    study_id=study_id,
                    trial_id=tid,
                    attempt_id=aid,
                    arm=arm,
                    drive_scenario_key=dkey,
                    drive_run=drive_runs[dkey],
                    scenario_path=scen_path,
                    evidence_dir=edir,
                    guitar_tokens_sha256=rend["guitar_tokens_sha256"],
                    repo_root=root,
                    input_tokens_path=rend.get("input_tokens_path"),
                )
                catalog.record_attempt(
                    study_id=study_id,
                    trial_id=tid,
                    attempt_id=aid,
                    manifest={
                        "status": "completed",
                        "origin": "run2_factorial_screen",
                        "pilot": "run2_gms_input_strength",
                        "block_id": bid,
                        "arm": arm,
                        "seed": seed,
                        "prompt_id": tr["prompt_id"],
                        "guide_track_source": bundle["fixture_relpath"],
                        "prompt_k4": tr["prompt_k4"],
                        "style_codes_raw": tr["style_codes_raw"],
                        "style_rvq_levels": 4,
                        "model_name": model_name,
                        "role": sched["role"],
                        "cfg_scales": sched["baseline_cfg"],
                        "window_audio_cfg": float(tr["window_audio_cfg"]),
                        "controls_sha256": rend["controls_sha256"],
                        "dad_alpha_schedule": {"constant": 1.0},
                        "temperature": float(sched["temperature"]),
                        "top_k": int(sched["top_k"]),
                        "wav_relpath": relpath_str(rend["wav_path"], root),
                        "wav_file_sha256": rend["wav_file_sha256"],
                        "pcm_sha256": rend["pcm_sha256"],
                        "sample_rate": TARGET_SAMPLE_RATE,
                        "channels": 2,
                        "frames": rend["frames"],
                        "duration_sec": round(rend["frames"] / float(TARGET_SAMPLE_RATE), 4),
                        "num_steps_25hz": rend["num_steps_25hz"],
                        "tokens_relpath": relpath_str(rend["all_tokens_path"], root),
                        "tokens_sha256": rend["tokens_sha256"],
                        "input_tokens_relpath": (
                            relpath_str(rend["input_tokens_path"], root)
                            if rend.get("input_tokens_path") is not None
                            else None
                        ),
                        "guitar_tokens_sha256": rend["guitar_tokens_sha256"],
                        "elapsed_sec": rend["elapsed_sec"],
                        "cached": rend["cached"],
                        "reservation_id": rend.get("reservation_id"),
                        "take_stem": take_stem,
                        "budget_charged": not bool(rend["cached"]),
                        "runtime_digests": runtime_digests,
                        "cache_key": rend["cache_key"],
                        "input_provenance": input_prov,
                        "failure": None,
                        "replay_recipe": {
                            "model_name": model_name,
                            "seed": seed,
                            "bundle_fixture_relpath": bundle["fixture_relpath"],
                            "bundle_fixture_sha256": bundle["fixture_sha256"],
                            "practice_studio_git_commit": ps_git,
                            "controls_relpath": relpath_str(rend["controls_path"], root),
                            "controls_sha256": rend["controls_sha256"],
                            "style_codes_raw": tr["style_codes_raw"],
                            "style_rvq_levels": 4,
                            "role": sched["role"],
                            "input_provenance": input_prov,
                        },
                    },
                )
                pending_file.unlink(missing_ok=True)
                attempt_id_by_trial[tid] = aid
                renders_by_trial[tid] = rend
                return rend
            except BaseException as exc:
                # Inspect terminal ledger status BEFORE mutating manifests or unlinking _pending!
                try:
                    res_status = _ledger_reservation_status(budget_ledger, res_id)
                except BaseException:
                    # Cannot confirm ledger state -> preserve _pending marker for resume recovery.
                    raise exc from None

                if res_status == "completed":
                    # Render ALREADY succeeded with verified cache & terminal 'completed' ledger
                    # event (e.g., error occurred during provenance/manifest registration/unlink).
                    # NEVER write a failed manifest and KEEP _pending intact so resume recovers
                    # registration via _reconcile_pending_attempts with 0 new render calls!
                    raise

                if res_status == "dispatched":
                    # Ledger finalization is incomplete (no terminal event written yet). KEEP
                    # _pending intact so _reconcile_pending_attempts can safely resolve ledger &
                    # manifest on resume without leaving an orphaned slot.
                    raise

                # res_status is "failed" (charged & finalized) or None (pre-reservation failure).
                # Persist durable failed manifest; unlink _pending ONLY after persistence succeeds!
                charged = res_status == "failed"
                catalog.record_attempt(
                    study_id=study_id,
                    trial_id=tid,
                    attempt_id=aid,
                    manifest={
                        "status": "failed",
                        "origin": "run2_factorial_screen",
                        "pilot": "run2_gms_input_strength",
                        "block_id": bid,
                        "arm": arm,
                        "seed": seed,
                        "prompt_id": tr["prompt_id"],
                        "model_name": model_name,
                        "take_stem": take_stem,
                        "cache_key_sha256": expected_ckey,
                        "reservation_id": (res_id if charged else None),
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

        def _verify_take_immediately(tr: dict[str, Any]) -> list[str]:
            """Immediately verify lineage, shared prefix, health, & v1.0.1 score after each take."""
            tid = str(tr["trial_id"])
            bid = str(tr["block_id"])
            arm = str(tr["arm"])
            aid = attempt_id_by_trial[tid]
            rend = renders_by_trial[tid]
            reasons = block_reasons.setdefault(bid, [])
            prefix_checks.setdefault(bid, {})

            if arm == "drums0_in12":
                clock = fit_causal_prefix_phase(
                    rend["disk_pcm"],
                    bpm=120.0,
                    prefix_start_sec=2.0,
                    earliest_divergence_sec=effective_cutoff_sec,
                    clock_mode="common_prefix",
                    reference_arm="drums0_in12",
                    common_prefix_verified=True,
                    clock_note=(
                        f"Block {bid} common-prefix clock fit strictly before earliest effective "
                        f"divergence {effective_cutoff_sec:.4f} s."
                    ),
                )
                block_clocks[bid] = clock
                if clock["ambiguous"]:
                    reasons.append(f"{bid}: ambiguous causal clock ({clock.get('reason')})")
            else:
                base_tid = f"{study_id}__{bid}__drums0_in12"
                base_rend = renders_by_trial[base_tid]
                req_step = int(div_by_arm[arm]["earliest_actual_effective_step"])
                diffs = np.flatnonzero(np.any(base_rend["all_codes"] != rend["all_codes"], axis=1))
                first_diff = int(diffs[0]) if diffs.size else None
                exact = bool(
                    np.array_equal(base_rend["all_codes"][:req_step], rend["all_codes"][:req_step])
                )
                if not exact:
                    raise RuntimeError(
                        f"Immediate shared-prefix lineage failure in {bid} ({arm} vs drums0_in12) "
                        f"before earliest actual step {req_step}: first_diff={first_diff}; "
                        "halting before further dispatch."
                    )
                prefix_checks[bid][arm] = {
                    "required_step": req_step,
                    "first_output_diff_step": first_diff,
                    "bit_exact": True,
                }
                clock = block_clocks[bid]

            fp = extract_fingerprint_v1(
                rend["disk_pcm"],
                bpm=120.0,
                beats_per_bar=4,
                phase_sec=float(clock["phase_sec"]),
                phase_info=clock,
                chord_schedule=["Am7", "Am7", "D9", "D9"],
                raw_q0=rend["all_codes"][:, 0],
            )
            yr = compute_primary_y_from_fingerprint(
                fp, earliest_divergence_sec=effective_cutoff_sec
            )
            fps_by_trial[tid] = fp
            y_by_trial[tid] = yr

            # Record durable v1.0.1 analysis & verify input provenance immediately
            catalog.record_analysis(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                extractor_version=EXTRACTOR_VERSION,
                fingerprint_payload=fp,
                primary_y=yr["y"],
            )
            res_inp = catalog.resolve_attempt_input(aid, study_id=study_id, trial_id=tid)
            assert res_inp["verified"] is True

            take_failures: list[str] = []
            if fp["health"]["overload_peak_ge_0dbfs"]:
                raise RuntimeError(
                    f"Unexpected clipping/overload (>= 0 dBFS) detected in {tid}; stopping."
                )
            if clock["ambiguous"]:
                take_failures.append(f"{bid}: ambiguous causal clock ({clock.get('reason')})")
            if not yr["available"]:
                take_failures.append(
                    f"{tid}: primary Y unavailable ({yr.get('unavailable_reason')})"
                )
            if fp["health"]["drone_or_squeal_flag"]:
                take_failures.append(
                    f"{tid}: drone/squeal flagged ({fp['health']['drone_or_squeal_reason']})"
                )
            if fp["health"]["silent"]:
                take_failures.append(f"{tid}: silent render")
            for msg in take_failures:
                if msg not in reasons:
                    reasons.append(msg)
            return take_failures

        def _persist_stage1_gate(stage1_gate_obj: dict[str, Any]) -> dict[str, Any]:
            """Publish Stage 1 gate idempotently across `stage1_gate.json` & comparisons/."""
            s1_path = study_dir / "stage1_gate.json"
            s1_cmp_path = (
                study_dir / "comparisons" / EXTRACTOR_VERSION / "stage1_pre_expansion_gate.json"
            )
            adopted = stage1_gate_obj
            if s1_cmp_path.is_file():
                ex_cmp = json.loads(s1_cmp_path.read_text(encoding="utf-8"))["payload"]
                assert _strip_mutable_timings(ex_cmp) == _strip_mutable_timings(stage1_gate_obj), (
                    "Resumed Stage 1 verdict disagrees with frozen stage1_pre_expansion_gate!"
                )
                adopted = ex_cmp
            elif s1_path.is_file():
                ex_s1 = json.loads(s1_path.read_text(encoding="utf-8"))
                assert _strip_mutable_timings(ex_s1) == _strip_mutable_timings(stage1_gate_obj), (
                    "Resumed Stage 1 verdict disagrees with frozen stage1_gate.json!"
                )
                adopted = ex_s1
            if not s1_path.is_file():
                atomic_write_json(s1_path, adopted)
            else:
                disk_s1 = json.loads(s1_path.read_text(encoding="utf-8"))
                assert canonical_json_bytes(disk_s1) == canonical_json_bytes(adopted), (
                    "Existing stage1_gate.json disagrees with frozen comparison!"
                )
            catalog.record_comparison(
                study_id=study_id,
                comparison_id="stage1_pre_expansion_gate",
                extractor_version=EXTRACTOR_VERSION,
                payload=adopted,
            )
            return adopted

        try:
            # --- STAGE 1: Pre-Expansion Viability Gate (5 takes, immediate per-take checks!) ---
            t_s1 = time.perf_counter()
            stage1_rows = [r for r in plan if r["stage"] == 1]
            print(
                f"[Run 2] STAGE 1 Pre-Expansion Gate ({len(stage1_rows)} takes: Block 1 Anchor A "
                f"s42 + B3 s42 unchanged preflight)...",
                flush=True,
            )
            b1_bid = f"anchor_A__seed_{RUN2_SEEDS[0]}"
            b3_bid = f"contrast_B__seed_{RUN2_SEEDS[0]}"
            s1_executed = 0
            s1_early_fail_reasons: list[str] = []
            for tr in stage1_rows:
                r_take = _execute_take(tr)
                s1_executed += 1
                _persist_active_time()
                print(
                    f"  [Stage 1 {tr['order_index']}/5] {tr['block_id']} / {tr['arm']} "
                    f"(cached={r_take['cached']}, {r_take['elapsed_sec']}s, "
                    f"budget={driver.new_renders_used}/{max_new_renders})",
                    flush=True,
                )
                take_errs = _verify_take_immediately(tr)
                if take_errs:
                    s1_early_fail_reasons.extend(take_errs)
                    break

            stage1_elapsed = round(time.perf_counter() - t_s1, 2)
            b1_reasons = list(block_reasons.get(b1_bid, []))
            b3_pre_reasons = list(block_reasons.get(b3_bid, []))
            b1_clk = block_clocks.get(b1_bid)
            b3_clk = block_clocks.get(b3_bid)
            b1_ok = (not b1_reasons) and (b1_clk is not None) and (not bool(b1_clk["ambiguous"]))
            b3_pre_ok = (
                (not b3_pre_reasons)
                and (b3_clk is not None)
                and (not bool(b3_clk["ambiguous"]))
                and s1_executed == len(stage1_rows)
            )
            stage1_passed = bool(b1_ok and b3_pre_ok and not s1_early_fail_reasons)
            stage1_gate = {
                "passed": stage1_passed,
                "takes_executed": s1_executed,
                "budget_used": int(driver.new_renders_used),
                "block1_anchor_A_s42": {
                    "passed": b1_ok,
                    "reasons": b1_reasons,
                    "clock_phase_sec": (b1_clk["phase_sec"] if b1_clk is not None else None),
                    "clock_ambiguous": (bool(b1_clk["ambiguous"]) if b1_clk is not None else None),
                    "prefix_checks": dict(prefix_checks.get(b1_bid, {})),
                },
                "preflight_contrast_B_s42_unchanged": {
                    "passed": b3_pre_ok,
                    "reasons": b3_pre_reasons,
                    "clock_phase_sec": (b3_clk["phase_sec"] if b3_clk is not None else None),
                    "clock_ambiguous": (bool(b3_clk["ambiguous"]) if b3_clk is not None else None),
                },
            }
            stage1_gate = _persist_stage1_gate(stage1_gate)

            if not stage1_passed:
                all_reasons = s1_early_fail_reasons or (b1_reasons + b3_pre_reasons)
                raise RuntimeError(
                    f"Stage 1 Pre-Expansion Viability Gate FAILED — halting before Stage 2 "
                    f"(takes_executed={s1_executed}/5, "
                    f"budget used {driver.new_renders_used}/{max_new_renders}): {all_reasons}"
                )
            print(
                f"[Run 2] STAGE 1 GATE PASSED in {stage1_elapsed}s "
                f"(budget={driver.new_renders_used}/{max_new_renders}) -> expanding to Stage 2!",
                flush=True,
            )

            # --- STAGE 2: Remaining 11 Takes (immediate per-take health & lineage checks!) ---
            t_s2 = time.perf_counter()
            stage2_rows = [r for r in plan if r["stage"] == 2]
            for tr in stage2_rows:
                r_take = _execute_take(tr)
                _persist_active_time()
                print(
                    f"  [Stage 2 {tr['order_index']}/16] {tr['block_id']} / {tr['arm']} "
                    f"(cached={r_take['cached']}, {r_take['elapsed_sec']}s, "
                    f"budget={driver.new_renders_used}/{max_new_renders})",
                    flush=True,
                )
                take_errs = _verify_take_immediately(tr)
                if take_errs:
                    raise RuntimeError(
                        f"Stage 2 immediate health/viability check FAILED on {tr['trial_id']} — "
                        f"halting before further dispatch "
                        f"(budget={driver.new_renders_used}/{max_new_renders}): {take_errs}"
                    )
            stage2_elapsed = round(time.perf_counter() - t_s2, 2)

            # 5. Restartable, idempotent publication across every boundary!
            session_elapsed = round(time.perf_counter() - t0, 2)
            cum_elapsed = round(_persist_active_time(), 2)
            stage_timings = {
                "setup_drive_and_encode_sec": setup_elapsed,
                "stage1_5takes_sec": stage1_elapsed,
                "stage2_11takes_sec": stage2_elapsed,
                "session_elapsed_sec": session_elapsed,
                "cumulative_active_sec": cum_elapsed,
                "total_sec": cum_elapsed,
            }
            _persist_active_time(stage_timings=stage_timings)

            # Keep immutable scored summary deterministic (free of volatile wall-clock seconds!)
            computed_summary = compute_run2_block_statistics(
                plan=plan,
                fps_by_trial=fps_by_trial,
                y_by_trial=y_by_trial,
                stage_timings=None,
                earliest_divergence_sec=effective_cutoff_sec,
            )
            computed_summary["stage1_gate"] = stage1_gate
            computed_summary["block_verdicts"] = {
                bid: {
                    "passed": not bool(block_reasons.get(bid)),
                    "reasons": list(block_reasons.get(bid, [])),
                }
                for bid in (
                    f"anchor_A__seed_{RUN2_SEEDS[0]}",
                    f"contrast_B__seed_{RUN2_SEEDS[0]}",
                    f"anchor_A__seed_{RUN2_SEEDS[1]}",
                    f"contrast_B__seed_{RUN2_SEEDS[1]}",
                )
            }
            computed_summary["prefix_checks"] = prefix_checks
            computed_summary["budget_summary"] = {
                "max_new_renders": int(max_new_renders),
                "new_renders_used": int(driver.new_renders_used),
                "budget_ledger_relpath": relpath_str(budget_ledger, root),
            }

            # Boundary A/B: Reuse frozen comparison/summary if already written before interruption!
            bs_path = study_dir / "block_summary.json"
            bs_cmp_path = (
                study_dir / "comparisons" / EXTRACTOR_VERSION / "run2_paired_block_summary.json"
            )
            block_summary = computed_summary
            if bs_cmp_path.is_file():
                ex_cmp = json.loads(bs_cmp_path.read_text(encoding="utf-8"))["payload"]
                assert _strip_mutable_timings(ex_cmp) == _strip_mutable_timings(
                    computed_summary
                ), "Frozen run2_paired_block_summary comparison disagrees with recomputed results!"
                block_summary = ex_cmp
            elif bs_path.is_file():
                ex_bs = json.loads(bs_path.read_text(encoding="utf-8"))
                assert _strip_mutable_timings(ex_bs) == _strip_mutable_timings(
                    computed_summary
                ), "Existing block_summary.json disagrees with recomputed results!"
                block_summary = ex_bs

            if not bs_path.is_file():
                atomic_write_json(bs_path, block_summary)
            else:
                disk_bs = json.loads(bs_path.read_text(encoding="utf-8"))
                if canonical_json_bytes(disk_bs) != canonical_json_bytes(block_summary):
                    assert _strip_mutable_timings(disk_bs) == _strip_mutable_timings(
                        block_summary
                    ), "Existing block_summary.json conflicts with frozen comparison!"
                    atomic_write_json(bs_path, block_summary)

            catalog.record_comparison(
                study_id=study_id,
                comparison_id="run2_paired_block_summary",
                extractor_version=EXTRACTOR_VERSION,
                payload=block_summary,
            )

            # Separate mutable operational timings artifact
            atomic_write_json(
                study_dir / "execution_timings.json",
                {
                    "study_id": study_id,
                    "resumes_count": resumes_count,
                    "stage_timings_sec": stage_timings,
                },
            )

            # Boundary C: Validate ANY existing audition files strictly (preserve conflicts!)
            from mrt3_goose.experiments.audition import (
                prepare_blind_audition_queue,
                validate_blind_audition_queue_files,
            )

            pub_q_path = study_dir / "audition" / "public_queue.json"
            blind_k_path = study_dir / "audition" / "blind_key.json"
            pub_exists = pub_q_path.is_file()
            key_exists = blind_k_path.is_file()
            if pub_exists != key_exists:
                raise RuntimeError(
                    "Conflicting partial blind audition state (lone public_queue.json or "
                    "blind_key.json); preserving existing file and halting before completion."
                )
            if pub_exists and key_exists:
                # Strictly validate against pure deterministic builder BEFORE adopting!
                validate_blind_audition_queue_files(
                    study_dir=study_dir,
                    study_id=study_id,
                    repo_root=root,
                    plan=plan,
                    attempt_id_by_trial=attempt_id_by_trial,
                    block_summary=block_summary,
                    block_clocks=block_clocks,
                    expected_guitar_sha256=str(bundle["stems"]["guitar"]["file_sha256"]),
                    all_takes=all_takes_audition,
                    allow_historical_tie_mode=False,
                )
                ex_pub = json.loads(pub_q_path.read_text(encoding="utf-8"))
                audition_meta = {
                    "study_id": study_id,
                    "total_clips": int(ex_pub["total_clips"]),
                    "hidden_repeats_count": int(ex_pub["hidden_repeats_count"]),
                    "target_lufs": float(ex_pub["target_lufs"]),
                    "true_peak_ceiling_dbtp": float(ex_pub["true_peak_ceiling_dbtp"]),
                    "public_queue_relpath": relpath_str(pub_q_path, root),
                    "blind_key_relpath": relpath_str(blind_k_path, root),
                }
            else:
                audition_meta = prepare_blind_audition_queue(
                    study_dir=study_dir,
                    study_id=study_id,
                    plan=plan,
                    attempt_id_by_trial=attempt_id_by_trial,
                    block_summary=block_summary,
                    block_clocks=block_clocks,
                    repo_root=root,
                    all_takes=all_takes_audition,
                )

            # Boundary D: Verify global catalog rebuild counts + exact row identities!
            before_sum = catalog.summary()
            before_ids = catalog.identity_snapshot()
            after_sum = catalog.rebuild_from_disk()
            after_ids = catalog.identity_snapshot()
            assert before_sum == after_sum and before_ids == after_ids, (
                "Global catalog rebuild parity failed after Run 2!"
            )
            catalog_summary = {
                **after_sum,
                "rebuild_verified": True,
                "rebuild_identities_verified": True,
            }

            # Boundary E: Validate any existing report.md before adoption (preserve conflicts!)
            report_path = study_dir / "report.md"
            expected_report_md = render_run2_report_md(
                study_id=study_id,
                extractor_version=EXTRACTOR_VERSION,
                design=design_payload,
                block_summary={**block_summary, "stage_timings_sec": stage_timings},
                catalog_summary=catalog_summary,
                audition_public_summary={
                    "total_clips": audition_meta["total_clips"],
                    "hidden_repeats_count": audition_meta["hidden_repeats_count"],
                    "target_lufs": audition_meta["target_lufs"],
                    "true_peak_ceiling_dbtp": audition_meta["true_peak_ceiling_dbtp"],
                    "public_queue_relpath": audition_meta["public_queue_relpath"],
                },
            )
            if report_path.is_file():
                existing_rep = report_path.read_text(encoding="utf-8")
                if len(existing_rep.strip()) <= 100 or _BLIND_ID_RE.search(existing_rep):
                    raise RuntimeError(
                        "Existing report.md failed pre-adoption validation; preserving file and "
                        "halting before completion."
                    )
                if _normalize_report_for_substantive_compare(
                    existing_rep
                ) != _normalize_report_for_substantive_compare(expected_report_md):
                    raise RuntimeError(
                        "Existing report.md disagrees with staged study results; preserving "
                        "conflicting file and halting before completion."
                    )
            else:
                report_path = atomic_write_text(report_path, expected_report_md)

            # Final pre-completion gate: MUST pass full read-only verifier BEFORE clearing marker!
            verify_published_run2_study(
                study_id=study_id,
                repo_root=root,
                experiments_root=exp_root,
                _allow_in_progress_marker=True,
            )

            in_progress_marker.unlink(missing_ok=True)
            print(
                f"[Run 2] DONE in {cum_elapsed:.2f}s — 16/16 takes complete "
                f"(budget={driver.new_renders_used}/{max_new_renders}), "
                f"blind queue ready ({audition_meta['total_clips']} opaque clips, key sealed), "
                f"catalog rebuild_identities_verified=True.",
                flush=True,
            )
            return {
                "study_id": study_id,
                "elapsed_sec": cum_elapsed,
                "report_path": str(report_path),
                "stage1_passed": True,
                "takes_completed": 16,
                "budget_used": int(driver.new_renders_used),
                "max_new_renders": int(max_new_renders),
                "audition_total_clips": int(audition_meta["total_clips"]),
                "audition_session_revealed": False,
                "catalog_summary": catalog_summary,
            }
        finally:
            _persist_active_time()


def publish_run2_remediation_addendum(
    *,
    study_id: str = RUN2_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    addendum_date: str = "2027-01-02",
) -> dict[str, Any]:
    """Publish strictly additive Finding 5 & 6 corrections for an already-published Run 2 study.

    Preserves all original evidence, attempts, analyses, block_summary.json, report.md,
    audition queue/key, and listener judgment logs byte-for-byte. Zero MLX renders.
    """
    from mrt3_goose.experiments.audition import VALID_VIEWS, render_audition_view_wav_bytes

    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    study_dir = exp_root / study_id

    # First verify the published study read-only before publishing any additive artifact
    verify_published_run2_study(study_id=study_id, repo_root=root, experiments_root=exp_root)

    design = json.loads((study_dir / "design.json").read_text(encoding="utf-8"))
    trials = [
        json.loads(line)
        for line in (study_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    orig_bs = json.loads((study_dir / "block_summary.json").read_text(encoding="utf-8"))
    div_cfg = design["earliest_divergence_by_arm"]
    effective_cutoff_sec = min(float(v["effective_divergence_sec"]) for v in div_cfg.values())

    # Read actual Drive duck_primary steps.jsonl to cite exact as-run frames/timings
    duck_steps = [
        json.loads(ln)
        for ln in (study_dir / "drive_evidence/duck_primary/steps.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    press_ev = next(e for e in duck_steps if e.get("op") == "ui.press")
    rel_ev = next(e for e in duck_steps if e.get("op") == "ui.release")
    press_frame = int(press_ev["startFrame"])
    release_frame = int(rel_ev["startFrame"])
    recovery_end_frame = release_frame + TARGET_SAMPLE_RATE  # 1.0 s linear recovery ramp

    fps_by_trial: dict[str, dict[str, Any]] = {}
    y_by_trial: dict[str, dict[str, Any]] = {}
    for tr in trials:
        tid = str(tr["trial_id"])
        found = _find_completed_attempt(study_dir, tid)
        assert found is not None
        aid, _doc = found
        feat_path = study_dir / "attempts" / tid / aid / "features" / f"{EXTRACTOR_VERSION}.json"
        an_doc = json.loads(feat_path.read_text(encoding="utf-8"))
        fp = an_doc["fingerprint"]
        yr = compute_primary_y_from_fingerprint(fp, earliest_divergence_sec=effective_cutoff_sec)
        fps_by_trial[tid] = fp
        y_by_trial[tid] = yr

    recomputed = compute_run2_block_statistics(
        plan=trials,
        fps_by_trial=fps_by_trial,
        y_by_trial=y_by_trial,
        earliest_divergence_sec=effective_cutoff_sec,
    )

    # Confirm primary recovery Y & contrasts are 100% identical to original block_summary.json
    for bid, rb in recomputed["blocks"].items():
        ob = orig_bs["blocks"][bid]
        assert ob["contrasts"] == rb["contrasts"]
        for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
            assert abs(
                float(ob["arms"][arm_name]["primary_y"]) - float(rb["arms"][arm_name]["primary_y"])
            ) <= 1e-6

    # Measure separate delivered sample peak (dBFS) and 4x true peak (dBTP) across the 30 views
    bkey = json.loads((study_dir / "audition/blind_key.json").read_text(encoding="utf-8"))
    gtr_path = (root / str(bkey["guitar_loop_relpath"])).resolve()
    max_deliv_sp = -120.0
    max_deliv_tp = -120.0
    views_measured = 0
    for meta in bkey["clips_by_id"].values():
        band_path = (root / str(meta["wav_relpath"])).resolve()
        for view in VALID_VIEWS:
            _wb, info = render_audition_view_wav_bytes(
                band_wav_path=band_path,
                guitar_loop_wav_path=gtr_path,
                phase_sec=float(meta["phase_sec"]),
                view=view,
            )
            if info["delivered_sample_peak_dbfs"] is not None:
                max_deliv_sp = max(max_deliv_sp, float(info["delivered_sample_peak_dbfs"]))
            if info["delivered_true_peak_dbtp"] is not None:
                max_deliv_tp = max(max_deliv_tp, float(info["delivered_true_peak_dbtp"]))
            views_measured += 1

    during_duck_rows: dict[str, dict[str, Any]] = {}
    for bid, rb in sorted(recomputed["blocks"].items()):
        during_duck_rows[bid] = {}
        for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
            during_duck_rows[bid][arm_name] = {
                "corrected": rb["arms"][arm_name]["during_duck"],
                "original_mismatched_refs": orig_bs["blocks"][bid]["arms"][arm_name]["during_duck"],
            }

    correction_payload: dict[str, Any] = {
        "schema": "mrt3.experiment.run2_remediation_addendum.v1",
        "study_id": study_id,
        "addendum_date": addendum_date,
        "extractor_version": EXTRACTOR_VERSION,
        "preserves_original_artifacts": True,
        "primary_recovery_y_unchanged": True,
        "as_run_timing_erratum": {
            "sample_rate_hz": TARGET_SAMPLE_RATE,
            "bpm": 120.0,
            "initial_16s_four_bar_loops": 2,
            "initial_16s_bars": 8,
            "duck_press_frame": press_frame,
            "duck_press_sec": round(press_frame / float(TARGET_SAMPLE_RATE), 4),
            "duck_release_frame": release_frame,
            "duck_release_sec": round(release_frame / float(TARGET_SAMPLE_RATE), 4),
            "duck_hold_duration_sec": round(
                (release_frame - press_frame) / float(TARGET_SAMPLE_RATE), 4
            ),
            "drum_ramp_recovery_end_frame": recovery_end_frame,
            "drum_ramp_recovery_end_sec": round(
                recovery_end_frame / float(TARGET_SAMPLE_RATE), 4
            ),
            "input_strength_dip_steps_25hz": [400, 525],
            "input_strength_dip_sec": [16.0, 21.0],
            "input_strength_restore_sec": 21.0,
            "overlap_deviation_note": (
                "Pre-plan Revision 5 (MRT3_EXPERIMENTATION_PREPLAN.md §§3 & 5) and "
                "docs/MRT3_JAM_DISCOVERY_RESEARCH.md line 61 wrote drum release at 20 s and "
                "recovery by 21 s. Executed Drive duck_primary/steps.jsonl actually pressed at "
                "frame 768,000 (16.0 s), released at frame 1,008,000 (21.0 s), and completed its "
                "1.0 s drum recovery ramp at frame 1,056,000 (22.0 s). Input Strength dipped to "
                "0.6 over [16.0, 21.0) s and restored to 1.2 at 21.0 s, leaving [21.0, 22.0) s "
                "with full Input Strength while drums ramp back from -12 dB to 0 dB. Primary "
                "evaluation bars 12-14 ([22.0+phase, 28.0+phase) s) remain strictly after full "
                "recovery."
            ),
        },
        "paired_prompt_sensitivity_by_seed": recomputed["prompt_sensitivity"]["paired_by_seed"],
        "paired_prompt_sensitivity_summaries": {
            "delta_interaction_B_minus_A": recomputed["prompt_sensitivity"][
                "delta_interaction_B_minus_A_summary"
            ],
            "delta_main_drums_B_minus_A": recomputed["prompt_sensitivity"][
                "delta_main_drums_B_minus_A_summary"
            ],
            "delta_main_input_dip_B_minus_A": recomputed["prompt_sensitivity"][
                "delta_main_input_dip_B_minus_A_summary"
            ],
        },
        "corrected_during_duck_by_block": during_duck_rows,
        "delivered_audition_headroom_summary": {
            "views_measured": views_measured,
            "max_delivered_sample_peak_dbfs": round(max_deliv_sp, 3),
            "max_delivered_true_peak_4x_dbtp": round(max_deliv_tp, 3),
            "ceiling_dbtp": -1.0,
            "within_ceiling": bool(max_deliv_tp <= -1.0),
            "with_guitar_context_note": (
                "The 'with_guitar' view adds the phase-adjusted synthetic guitar guide stem "
                "for listening context only; primary scoring and band-only audition views "
                "('release', 'full') contain band audio alone."
            ),
        },
        "human_judgments_policy": (
            "Existing listener judgments in judgments/<study_id>.judgments.jsonl are preserved "
            "untouched, treated as informal, and excluded from automated scoring, optimization, "
            "or experiment selection absent explicit user approval."
        ),
    }

    catalog = ExperimentCatalog(exp_root, repo_root=root, read_only=False)
    cmp_path = catalog.record_comparison(
        study_id=study_id,
        comparison_id="run2_m3_remediation_correction_v1",
        extractor_version=EXTRACTOR_VERSION,
        payload=correction_payload,
    )
    catalog.rebuild_from_disk()

    def _f(v: float | None, p: int = 6) -> str:
        return "n/a" if v is None else f"{v:+.{p}f}"

    lines = [
        f"# Run 2 Dated Remediation Addendum ({addendum_date}) — `{study_id}`",
        "",
        "*Strictly additive addendum addressing independent M3 review Findings #5 & #6 and "
        "follow-up audio-headroom documentation. All original evidence, `design.json`, "
        "`block_summary.json`, `report.md`, `audition/*`, versioned comparisons, and human "
        "judgment logs are preserved untouched. Zero additional MLX renders were executed.*",
        "",
        "---",
        "",
        "## 1. Protocol Timing Erratum (As-Run vs. Pre-Plan Registration)",
        "",
        "- **Written Pre-Plan (`MRT3_EXPERIMENTATION_PREPLAN.md` §§3 & 5; "
        "`docs/MRT3_JAM_DISCOVERY_RESEARCH.md` line 61):** Described drum release at `20.0 s` and "
        "recovery completion by `21.0 s`.",
        "- **Executed As-Run Schedule (`drive_evidence/duck_primary/steps.jsonl`):**",
        "  - Initial `16.0 s` at `120 BPM` (`2.0 s/bar`) contain **two** four-bar loops "
        "(`8` bars).",
        f"  - `ui.press` (`mixer.space.hold`): frame `{press_frame:,}` "
        f"(`{press_frame / 48000:.3f} s`).",
        f"  - `ui.release` (`mixer.space.hold`): frame `{release_frame:,}` "
        f"(`{release_frame / 48000:.3f} s`, held `5.000 s`).",
        f"  - `1.0 s` linear drum recovery ramp ends at frame `{recovery_end_frame:,}` "
        f"(`{recovery_end_frame / 48000:.3f} s`).",
        "- **`Input Strength` Schedule:** Dipped from `1.2` → `0.6` over MLX steps `[400, 525)` "
        "(`[16.000 s, 21.000 s)`), restoring to `1.2` at step `525` (`21.000 s`). During "
        "`[21.000 s, 22.000 s)`, `Input Strength` is already back at `1.2` while the mixer drum "
        "bus is still ramping from `-12 dB` back to `0 dB`.",
        "- **Primary Recovery Window Unaffected:** Primary `Y` (bars `12–14`, "
        "`[22.0 + phase, 28.0 + phase) s`) remains strictly after full recovery (`22.0 s`) and "
        "passed independent recomputation unchanged.",
        "- **Secondary During-Duck Fitted Bar Window:** Bars `9–11` on each block's causal clock "
        "span `[phase + 16.0, phase + 22.0) s`, overlapping both the exact held interval "
        "`[16.0, 21.0) s` and the `1.0 s` recovery ramp `[21.0, 22.0) s`.",
        "",
        "---",
        "",
        "## 2. Paired Prompt Sensitivity by Seed (Per §5)",
        "",
        "| Seed | `Interaction(anchor_A)` | `Interaction(contrast_B)` | "
        "`ΔInteraction (B−A)` | `ΔMain Drums (B−A)` | `ΔMain InDip (B−A)` |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for sk in sorted(correction_payload["paired_prompt_sensitivity_by_seed"].keys(), key=int):
        r = correction_payload["paired_prompt_sensitivity_by_seed"][sk]
        lines.append(
            f"| `{sk}` | {_f(r['anchor_A_interaction'])} | {_f(r['contrast_B_interaction'])} | "
            f"{_f(r['delta_interaction_B_minus_A'])} | "
            f"{_f(r['delta_main_drums_B_minus_A'])} | "
            f"{_f(r['delta_main_input_dip_B_minus_A'])} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Corrected Secondary During-Duck Metrics "
            "(Matched Loop Pairs `9→5`, `10→6`, `11→7`)",
            "",
            "*Original `block_summary.json` reused release reference bars `(4, 5, 6)` for bars "
            "`(9, 10, 11)`, comparing mismatched loop positions. Below are the corrected causal "
            "loop-position-matched metrics computed over identical valid pairs `(9→5, 10→6, 11→7)` "
            "from the preserved frozen `v1.0.1` fingerprints (primary `Y` is unaffected):*",
            "",
            "| Block | Arm | Fitted Window (s) | Valid Pairs | Corrected `ΔRMS` (dB) | "
            "Corrected `ΔAttacks/beat` | Corrected Cos Dist | Original Mismatched Cos Dist |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for bid in sorted(during_duck_rows.keys()):
        for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
            entry = during_duck_rows[bid][arm_name]
            c = entry["corrected"]
            o = entry["original_mismatched_refs"]
            win = c["fitted_bar_window_sec"]
            c_cos = (
                f"{c['mean_pattern16_cos_dist_vs_ref']:.4f}"
                if c["mean_pattern16_cos_dist_vs_ref"] is not None
                else "n/a"
            )
            o_cos = (
                f"{o['mean_pattern16_cos_dist_vs_ref']:.4f}"
                if o["mean_pattern16_cos_dist_vs_ref"] is not None
                else "n/a"
            )
            lines.append(
                f"| `{bid}` | `{arm_name}` | `[{win[0]:.2f}, {win[1]:.2f})` | "
                f"`{c['matched_pairs_count']}/3` | {_f(c['mean_rms_delta_db'], 2)} | "
                f"{_f(c['mean_attacks_per_beat_delta'], 3)} | `{c_cos}` | `{o_cos}` |"
            )

    hr = correction_payload["delivered_audition_headroom_summary"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Delivered Audition Audio Headroom & Governance Note",
            "",
            f"- **Measured Across All `{hr['views_measured']}` Delivered PCM16 Views "
            "(`10` clips × `release`/`full`/`with_guitar`):**",
            f"  - Max Sample Peak: **`{hr['max_delivered_sample_peak_dbfs']:.3f} dBFS`**",
            f"  - Max 4× Oversampled True Peak: **`{hr['max_delivered_true_peak_4x_dbtp']:.3f} "
            f"dBTP`** (ceiling `{hr['ceiling_dbtp']:.1f} dBTP` — within ceiling: "
            f"`{hr['within_ceiling']}`).",
            "- **`With Guitar` View Scope:** Adds the phase-adjusted synthetic guitar guide stem "
            "strictly as listening context; it is not scored.",
            "- **Human Judgments Governance:** Existing judgments in "
            f"`data/eval/experiments/judgments/{study_id}.judgments.jsonl` are preserved "
            "untouched, treated as informal, and are NOT used here to guide research, scoring, "
            "optimization, or experiment selection.",
            "",
            f"Machine-readable versioned comparison: `{relpath_str(cmp_path, root)}`",
            "",
        ]
    )

    addendum_slug = addendum_date.replace("-", "_")
    addendum_path = study_dir / f"addendum_{addendum_slug}_m3_remediation.md"
    atomic_write_text(addendum_path, "\n".join(lines))
    return {
        "study_id": study_id,
        "comparison_path": str(cmp_path),
        "addendum_path": str(addendum_path),
        "max_delivered_sample_peak_dbfs": hr["max_delivered_sample_peak_dbfs"],
        "max_delivered_true_peak_4x_dbtp": hr["max_delivered_true_peak_4x_dbtp"],
    }
