"""Run 1 (Milestone M1): Studio Drive -> MLX handoff parity & Gate B evidence orchestrator."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k, rms_dbfs
from mrt3_goose.experiments.bundle import (
    DEFAULT_DUCK_DEPTH_DB,
    DUCK_ATTACK_FRAMES,
    DUCK_PRESS_FRAME,
    DUCK_RELEASE_FRAME,
    DUCK_RELEASE_FRAMES,
    PRIMARY_SEGMENTS,
    RUN_TOTAL_FRAMES,
    SHIFTED_SEGMENTS,
    assert_study_not_published,
    build_4bar_source_bundle,
    reuse_verified_bundle,
    verify_published_bundle,
)
from mrt3_goose.experiments.catalog import INPUT_PROVENANCE_SCHEMA, ExperimentCatalog
from mrt3_goose.experiments.drive_bridge import (
    reconstruct_expected_model_send,
    run_drive_scenario,
    verify_and_stitch_drive_evidence,
)
from mrt3_goose.experiments.fingerprint import (
    compute_primary_y_from_fingerprint,
    extract_fingerprint_v1,
    fit_causal_prefix_phase,
)
from mrt3_goose.experiments.mlx_driver import (
    DEFAULT_MODEL_NAME,
    OfflineMlxDriver,
    compile_performance_schedule,
    compute_earliest_actual_divergence,
    validate_cfg_scales,
    verify_mlxfn_step_args,
)
from mrt3_goose.experiments.prompt_selector import ANCHOR_A_EXPECTED_K4, ANCHOR_A_SLICE_REL
from mrt3_goose.experiments.reports import render_run1_report_md
from mrt3_goose.experiments.schema import (
    CONTROLS_SCHEMA,
    EXTRACTOR_VERSION,
    STUDY_SCHEMA,
    atomic_write_json,
    atomic_write_text,
    canonical_json_bytes,
    relpath_str,
    sha256_array,
    sha256_file,
    sha256_json,
    sha256_pcm_48k,
)

DEFAULT_PRACTICE_STUDIO_ROOT = Path("/Users/farles/git/practice-studio")
RUN1_STUDY_ID = "run1_handoff_parity_v1"
RUN1_SEED = 42
RUN1_DRIVE_SPECS: tuple[tuple[str, list[str]], ...] = (
    ("unchanged_single", ["full_29s"]),
    ("unchanged_segmented", [n for n, _ in PRIMARY_SEGMENTS]),
    ("duck_primary", [n for n, _ in PRIMARY_SEGMENTS]),
    ("duck_shifted", [n for n, _ in SHIFTED_SEGMENTS]),
    ("monitor_mute_control", ["full_29s"]),
)


def _git_head(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _drive_git_commit(ps_root: Path) -> str:
    """Match `practice-studio/scripts/drive-java.sh`'s exact `build.gitCommit` format."""
    short = subprocess.run(
        ["git", "-C", str(ps_root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = (
        subprocess.run(
            ["git", "-C", str(ps_root), "diff", "--quiet", "HEAD"],
            capture_output=True,
        ).returncode
        != 0
    )
    return f"{short}-dirty" if dirty else short


def _max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    assert a.shape == b.shape
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _load_anchor_and_selected_prompts(
    experiments_root: Path,
    *,
    prompt_b_id: str = "B3",
    reserve_c_id: str = "C1",
) -> dict[str, Any]:
    """Load verified Anchor A, Contrast B, and sealed Reserve C metadata from Run 0 rev2."""
    for cand_study in ("run0_fingerprint_v1_rev2", "run0_fingerprint_v1"):
        p = experiments_root / cand_study / "prompt_candidates.json"
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            anchor = doc["anchor_A"]
            assert anchor["effective_k4"] == ANCHOR_A_EXPECTED_K4
            b_cand = next(
                (c for c in doc["contrast_B_candidates"] if c["candidate_id"] == prompt_b_id),
                None,
            )
            c_cand = next(
                (
                    c
                    for c in doc["reserve_C_candidates_sealed"]
                    if c["candidate_id"] == reserve_c_id
                ),
                None,
            )
            return {
                "source_study": cand_study,
                "anchor_A": anchor,
                "contrast_B": b_cand,
                "reserve_C_sealed": c_cand,
            }
    return {
        "source_study": None,
        "anchor_A": {
            "slice_relpath": ANCHOR_A_SLICE_REL,
            "recording_group_id": "2026-04-10::big modern",
            "codes_12": list(ANCHOR_A_EXPECTED_K4) + [-1] * 8,
            "effective_k4": list(ANCHOR_A_EXPECTED_K4),
        },
        "contrast_B": None,
        "reserve_C_sealed": None,
    }


def _run_depth_cli_audit(
    *,
    practice_studio_root: Path,
    work_dir: Path,
    drive_home: Path,
    expected_git_commit: str,
) -> dict[str, Any]:
    """Run & independently audit `mixer-give-me-space-depth.json` at -6 dB and -12 dB."""
    ps_root = Path(practice_studio_root).resolve()
    scen = ps_root / "drive/scenarios/mixer-give-me-space-depth.json"
    fixtures = ps_root / "drive/fixtures"
    verifier = ps_root / "scripts/verify-drive-evidence.py"
    assert scen.is_file() and fixtures.is_dir() and verifier.is_file()

    depth_dirs: list[Path] = []
    results: dict[str, Any] = {}
    for depth_db in (-6, -12):
        edir = work_dir / f"depth_{abs(depth_db)}db"
        assert not edir.exists(), f"Refusing to overwrite existing evidence dir: {edir}"
        run_drive_scenario(
            practice_studio_root=ps_root,
            scenario_path=scen,
            fixtures_dir=fixtures,
            evidence_dir=edir,
            drive_home=drive_home,
            params={"depthDb": depth_db},
            keep_audio=True,
            skip_build=True,
        )
        manifest = json.loads((edir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["result"] == "passed"
        assert manifest["screenshotPolicy"] == "omitted"
        assert manifest["build"]["gitCommit"] == expected_git_commit
        depth_dirs.append(edir)
        results[f"depth_{depth_db}db"] = {
            "run_id": manifest["runId"],
            "result": manifest["result"],
            "git_commit": manifest["build"]["gitCommit"],
            "clock_end_frame": manifest["clock"]["endFrame"],
        }

    # Run practice-studio's own independent evidence auditor across both runs
    verify_cmd = [
        sys.executable,
        "-B",
        str(verifier),
        "--expected-revision",
        expected_git_commit,
        "--surface",
        "offscreen",
        *[str(d) for d in depth_dirs],
    ]
    vproc = subprocess.run(verify_cmd, cwd=str(ps_root), capture_output=True, text=True, check=True)
    return {
        "passed": True,
        "runs": results,
        "verifier_stdout": vproc.stdout.strip(),
    }


def _build_attempt_input_provenance(
    *,
    study_id: str,
    trial_id: str,
    attempt_id: str,
    arm: str,
    drive_scenario_key: str,
    drive_run: dict[str, Any],
    scenario_path: Path,
    evidence_dir: Path,
    guitar_tokens_sha256: str,
    repo_root: Path,
    input_tokens_path: Path | None = None,
) -> dict[str, Any]:
    """Build verifiable input provenance linking an attempt to Drive Model Send & tokens."""
    ordered_caps = [
        {
            "capture": str(c["capture"]),
            "capture_id": str(c["capture_id"]),
            "operation_id": str(c["operation_id"]),
            "wav_relpath": relpath_str(
                evidence_dir / str(c["artifact_relpath_in_evidence"]), repo_root
            ),
            "file_sha256": str(c["file_sha256"]),
            "start_frame": int(c["start_frame"]),
            "frames": int(c["frames"]),
            "model_left_pcm_sha256": str(c["model_left_pcm_sha256"]),
            "model_right_pcm_sha256": str(c["model_right_pcm_sha256"]),
        }
        for c in drive_run["ordered_model_send_captures"]
    ]
    prov: dict[str, Any] = {
        "schema": INPUT_PROVENANCE_SCHEMA,
        "study_id": study_id,
        "trial_id": trial_id,
        "attempt_id": attempt_id,
        "arm": arm,
        "drive_scenario_key": drive_scenario_key,
        "drive_scenario_name": str(drive_run["scenario_name"]),
        "drive_scenario_relpath": relpath_str(scenario_path, repo_root),
        "drive_scenario_sha256": str(drive_run["scenario_sha256"]),
        "drive_evidence_dir_relpath": relpath_str(evidence_dir, repo_root),
        "drive_manifest_relpath": relpath_str(evidence_dir / "manifest.json", repo_root),
        "drive_manifest_sha256": str(drive_run["manifest_sha256"]),
        "drive_run_id": str(drive_run["run_id"]),
        "model_send_pcm_sha256": str(drive_run["model_pcm_sha256"]),
        "model_send_frames": int(drive_run["total_frames"]),
        "ordered_model_send_captures": ordered_caps,
        "guitar_tokens_sha256": guitar_tokens_sha256,
    }
    if input_tokens_path is not None and input_tokens_path.is_file():
        prov["input_tokens_relpath"] = relpath_str(input_tokens_path, repo_root)
        prov["input_tokens_file_sha256"] = sha256_file(input_tokens_path)
    return prov


def build_external_input_provenance_index_for_run1(
    *,
    study_id: str = RUN1_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    version: str = "v1",
) -> Path:
    """Create an external versioned input-provenance index for a preserved published Run 1 study.

    Reads the published study strictly read-only without mutating a single file inside
    `<experiments_root>/<study_id>/`, then verifies `resolve_attempt_input` on every attempt.
    """
    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    study_dir = exp_root / study_id
    bundle = verify_published_bundle(study_dir)
    parity = json.loads((study_dir / "parity_summary.json").read_text(encoding="utf-8"))
    fixtures_dir = study_dir / "fixtures"
    fixture_path = fixtures_dir / f"{bundle['fixture_name']}.json"

    verified_drives: dict[str, dict[str, Any]] = {}
    for key, cap_names in RUN1_DRIVE_SPECS:
        scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][key]["filename"])
        edir = study_dir / "drive_evidence" / key
        verified_drives[key] = verify_and_stitch_drive_evidence(
            edir,
            expected_fixture_name=str(bundle["fixture_name"]),
            expected_fixture_path=fixture_path,
            expected_scenario_path=scen_path,
            expected_capture_names=cap_names,
            expected_total_frames=RUN_TOTAL_FRAMES,
            expected_git_commit=str(parity["practice_studio_git_commit"]),
        )

    catalog = ExperimentCatalog(exp_root, repo_root=root)
    attempts = catalog.query_attempts(study_id=study_id, limit=50)
    assert attempts, f"No attempts found in catalog for study {study_id!r}"

    entries: dict[str, dict[str, Any]] = {}
    for row in attempts:
        aid = str(row["attempt_id"])
        tid = str(row["trial_id"])
        arm = str(row["arm"])
        replay = catalog.get_replay_bundle(aid, study_id=study_id, trial_id=tid)
        att = replay["attempt_manifest"]
        if arm.startswith("drums12_"):
            dkey = "duck_primary"
        elif arm.startswith("drums0_"):
            dkey = "unchanged_single"
        else:
            raise ValueError(f"Unrecognized Run 1 arm {arm!r} for attempt {aid!r}")
        scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][dkey]["filename"])
        edir = study_dir / "drive_evidence" / dkey
        entries[aid] = _build_attempt_input_provenance(
            study_id=study_id,
            trial_id=tid,
            attempt_id=aid,
            arm=arm,
            drive_scenario_key=dkey,
            drive_run=verified_drives[dkey],
            scenario_path=scen_path,
            evidence_dir=edir,
            guitar_tokens_sha256=str(att["guitar_tokens_sha256"]),
            repo_root=root,
        )

    idx_path = catalog.write_external_input_provenance_index(
        study_id,
        version=version,
        entries=entries,
        description=(
            f"External versioned input-provenance index for preserved published study {study_id}."
        ),
    )
    for aid in entries:
        resolved = catalog.resolve_attempt_input(aid, study_id=study_id)
        assert resolved["verified"] is True
    return idx_path


def _verify_controls_jsonl_file(
    controls_path: Path,
    *,
    expected_num_steps: int,
    expected_controls_sha256: str,
    expected_role: str,
    expected_baseline_cfg: dict[str, Any],
    expected_window_audio_cfg: float | None = None,
    window_start_step: int = 400,
    window_end_step: int = 525,
) -> list[dict[str, Any]]:
    """Parse controls JSONL strictly, verify step schedule, and check recomputed SHA-256."""
    assert controls_path.is_file(), f"Missing controls JSONL file: {controls_path}"
    raw_lines = [
        line for line in controls_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(raw_lines) == expected_num_steps, (
        f"Controls JSONL line count mismatch in {controls_path}: "
        f"{len(raw_lines)} != {expected_num_steps}"
    )
    rows: list[dict[str, Any]] = []
    base_cfg = validate_cfg_scales(expected_baseline_cfg, context="expected_baseline_cfg")
    win_audio = (
        round(float(expected_window_audio_cfg), 6)
        if expected_window_audio_cfg is not None
        else base_cfg["audio"]
    )
    for idx, line in enumerate(raw_lines):
        row = json.loads(line)
        assert isinstance(row, dict), f"Controls row {idx} in {controls_path} is not a JSON object"
        assert row.get("schema") == CONTROLS_SCHEMA, (
            f"Controls row {idx} schema mismatch: {row.get('schema')}"
        )
        assert int(row["step"]) == idx, f"Controls row {idx} step mismatch: {row.get('step')}"
        assert str(row.get("role")) == expected_role, (
            f"Controls row {idx} role mismatch: {row.get('role')} != {expected_role}"
        )
        assert round(float(row["dad_alpha"]), 6) == 1.0, (
            f"Controls row {idx} dad_alpha != 1.0: {row.get('dad_alpha')}"
        )
        got_cfg = validate_cfg_scales(row["cfg_scales"], context=f"controls[{idx}].cfg_scales")
        exp_audio = win_audio if (window_start_step <= idx < window_end_step) else base_cfg["audio"]
        exp_cfg = {
            "musiccoca": base_cfg["musiccoca"],
            "audio": exp_audio,
            "role": base_cfg["role"],
        }
        assert got_cfg == exp_cfg, f"Controls row {idx} cfg mismatch: {got_cfg} != {exp_cfg}"
        rows.append(row)

    actual_sha = sha256_json(rows)
    assert actual_sha == expected_controls_sha256, (
        f"Recomputed controls digest mismatch for {controls_path}: "
        f"{actual_sha} != {expected_controls_sha256}"
    )
    return rows


def verify_published_run1_study(
    *,
    study_id: str = RUN1_STUDY_ID,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
) -> dict[str, Any]:
    """Strictly read-only verification of a published Run 1 study (zero writes, zero renders).

    Reads durable JSON/JSONL records directly and cross-checks them against a genuinely
    read-only SQLite reader (`mode=ro`) without touching `catalog.sqlite` or any study file.
    """
    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    study_dir = exp_root / study_id
    design_path = study_dir / "design.json"
    trials_path = study_dir / "trials.jsonl"
    assert design_path.is_file(), f"Study {study_id!r} is not published (missing design.json)"
    assert trials_path.is_file(), f"Missing trials.jsonl in published study {study_id!r}"

    bundle = verify_published_bundle(study_dir)
    parity = json.loads((study_dir / "parity_summary.json").read_text(encoding="utf-8"))
    fixtures_dir = study_dir / "fixtures"
    fixture_path = fixtures_dir / f"{bundle['fixture_name']}.json"

    drive_runs: dict[str, dict[str, Any]] = {}
    for key, cap_names in RUN1_DRIVE_SPECS:
        scen_path = fixtures_dir / "scenarios" / str(bundle["scenarios"][key]["filename"])
        edir = study_dir / "drive_evidence" / key
        drive_runs[key] = verify_and_stitch_drive_evidence(
            edir,
            expected_fixture_name=str(bundle["fixture_name"]),
            expected_fixture_path=fixture_path,
            expected_scenario_path=scen_path,
            expected_capture_names=cap_names,
            expected_total_frames=RUN_TOTAL_FRAMES,
            expected_git_commit=str(parity["practice_studio_git_commit"]),
        )

    guitar_loop, _ = sf.read(
        str(fixtures_dir / "stems/guitar.wav"), dtype="float32", always_2d=True
    )
    pad_loop, _ = sf.read(str(fixtures_dir / "stems/pad.wav"), dtype="float32", always_2d=True)
    drums_loop, _ = sf.read(str(fixtures_dir / "stems/drums.wav"), dtype="float32", always_2d=True)
    oracle_u_model, oracle_u_mon = reconstruct_expected_model_send(
        guitar_loop=guitar_loop,
        pad_loop=pad_loop,
        drums_loop=drums_loop,
        total_frames=RUN_TOTAL_FRAMES,
        duck_press_frame=None,
        duck_release_frame=None,
    )
    oracle_d_model, oracle_d_mon = reconstruct_expected_model_send(
        guitar_loop=guitar_loop,
        pad_loop=pad_loop,
        drums_loop=drums_loop,
        total_frames=RUN_TOTAL_FRAMES,
        duck_press_frame=DUCK_PRESS_FRAME,
        duck_release_frame=DUCK_RELEASE_FRAME,
        duck_depth_db=DEFAULT_DUCK_DEPTH_DB,
        duck_attack_sec=0.5,
        duck_release_sec=1.0,
    )
    u_single = drive_runs["unchanged_single"]
    u_seg = drive_runs["unchanged_segmented"]
    d_prim = drive_runs["duck_primary"]
    d_shift = drive_runs["duck_shifted"]
    m_mute = drive_runs["monitor_mute_control"]
    assert _max_abs_err(u_single["model_pcm"], u_seg["model_pcm"]) == 0.0
    assert _max_abs_err(d_prim["model_pcm"], d_shift["model_pcm"]) == 0.0
    assert _max_abs_err(u_single["model_pcm"], oracle_u_model) <= 1e-6
    assert _max_abs_err(u_single["monitor_pcm"], oracle_u_mon) <= 1e-6
    assert _max_abs_err(d_prim["model_pcm"], oracle_d_model) <= 1e-6
    assert _max_abs_err(d_prim["monitor_pcm"], oracle_d_mon) <= 1e-6
    assert _max_abs_err(u_single["model_pcm"], m_mute["model_pcm"]) == 0.0

    # Genuinely read-only catalog reader (NEVER opens WAL or writes catalog_meta!)
    catalog = ExperimentCatalog(exp_root, repo_root=root, read_only=True)

    # Cross-check durable design.json & trials.jsonl against read-only SQLite index
    disk_design = json.loads(design_path.read_text(encoding="utf-8"))
    disk_trials = {
        str(row["trial_id"]): row
        for line in trials_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }
    with catalog._connect() as conn:
        st_row = conn.execute(
            "SELECT payload_json FROM studies WHERE study_id = ?", (study_id,)
        ).fetchone()
        assert st_row is not None, f"Stale catalog: study {study_id!r} missing from studies table"
        assert canonical_json_bytes(disk_design) == canonical_json_bytes(
            json.loads(st_row["payload_json"])
        ), "Stale catalog.sqlite: design.json differs from studies table"

    per_take = parity["mlx_parity_renders"]["per_take"]
    codes_by_name: dict[str, np.ndarray] = {}
    inputs_verified: dict[str, dict[str, Any]] = {}
    for name, expected_info in per_take.items():
        tid = f"{study_id}__{name}"
        aid = f"{tid}__attempt_1"
        assert tid in disk_trials, f"Missing durable trial {tid!r} in trials.jsonl"

        # get_replay_bundle strictly verifies durable manifest.json == catalog.sqlite row!
        replay = catalog.get_replay_bundle(aid, study_id=study_id, trial_id=tid)
        att = replay["attempt_manifest"]
        assert replay["trial_record"] is not None
        assert canonical_json_bytes(disk_trials[tid]) == canonical_json_bytes(
            replay["trial_record"]
        ), f"Stale catalog.sqlite: trial {tid!r} differs from trials.jsonl"
        assert att.get("arm") == disk_trials[tid].get("arm"), (
            f"Durable attempt arm {att.get('arm')!r} != durable trial arm "
            f"{disk_trials[tid].get('arm')!r}"
        )

        # Verify referenced controls JSONL file: parse rows, verify step schedule, recompute hash!
        recipe = att.get("replay_recipe") or {}
        ctrl_rel = recipe.get("controls_relpath")
        assert ctrl_rel, f"Attempt {aid} missing replay_recipe.controls_relpath"
        ctrl_path = (root / str(ctrl_rel)).resolve()
        expected_ctrl_sha = str(att["controls_sha256"])
        assert str(recipe.get("controls_sha256")) == expected_ctrl_sha, (
            f"Attempt {aid} controls_sha256 mismatch between manifest and replay_recipe"
        )
        ck_ctrl_sha = (
            ((att.get("cache_key") or {}).get("cache_key_inputs") or {}).get("controls_sha256")
        )
        if ck_ctrl_sha is not None:
            assert str(ck_ctrl_sha) == expected_ctrl_sha, (
                f"Attempt {aid} cache_key controls_sha256 mismatch"
            )
        _verify_controls_jsonl_file(
            ctrl_path,
            expected_num_steps=int(att["num_steps_25hz"]),
            expected_controls_sha256=expected_ctrl_sha,
            expected_role=str(att["role"]),
            expected_baseline_cfg=att["cfg_scales"],
            expected_window_audio_cfg=float(att["cfg_scales"]["audio"]),
        )

        wav_path = (root / str(att["wav_relpath"])).resolve()
        toks_path = (root / str(att["tokens_relpath"])).resolve()
        assert sha256_file(wav_path) == str(expected_info["wav_file_sha256"])
        disk_pcm, sr = read_audio_stereo_48k(wav_path)
        assert sr == TARGET_SAMPLE_RATE and sha256_pcm_48k(disk_pcm) == str(
            expected_info["pcm_sha256"]
        )
        codes = np.asarray(np.load(toks_path), dtype=np.int32)
        assert sha256_array(codes) == str(expected_info["tokens_sha256"])
        codes_by_name[name] = codes

        resolved_inp = catalog.resolve_attempt_input(aid, study_id=study_id, trial_id=tid)
        assert resolved_inp["verified"] is True
        inputs_verified[name] = {
            "provenance_source": resolved_inp["provenance_source"],
            "drive_scenario_key": resolved_inp["drive_scenario_key"],
            "model_send_pcm_sha256": resolved_inp["model_send_pcm_sha256"],
        }

    # Verify top-level study controls schedules if present
    num_steps = int(parity["spectrostream_checks"]["num_frames"])
    for fname, win_audio in (("controls_in12.jsonl", 1.2), ("controls_in06.jsonl", 0.6)):
        cpath = study_dir / fname
        if cpath.is_file():
            raw_rows = [
                json.loads(line)
                for line in cpath.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            _verify_controls_jsonl_file(
                cpath,
                expected_num_steps=num_steps,
                expected_controls_sha256=sha256_json(raw_rows),
                expected_role="bass+drums+other",
                expected_baseline_cfg={"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                expected_window_audio_cfg=win_audio,
            )

    earliest_step = int(parity["mlx_parity_renders"]["shared_prefix_required_step"])
    assert np.array_equal(codes_by_name["unchanged_rep1"], codes_by_name["unchanged_rep2"])
    assert np.array_equal(
        codes_by_name["unchanged_rep1"][:earliest_step],
        codes_by_name["duck_primary"][:earliest_step],
    )
    return {
        "study_id": study_id,
        "verify_only": True,
        "verified": True,
        "drive_scenarios_verified": sorted(drive_runs.keys()),
        "takes_verified": sorted(codes_by_name.keys()),
        "inputs_verified": inputs_verified,
        "shared_prefix_required_step": earliest_step,
    }


def _rewrite_bundle_relpaths(
    bundle: dict[str, Any], study_dir: Path, repo_root: Path
) -> dict[str, Any]:
    """Recompute bundle manifest relpaths after promoting staging dir into published study dir."""
    fixtures_dir = study_dir / "fixtures"
    fixture_path = fixtures_dir / f"{bundle['fixture_name']}.json"
    stems_out: dict[str, Any] = {}
    for bus_name, st in bundle["stems"].items():
        wav_path = fixtures_dir / str(st["relative_to_fixtures"])
        stems_out[bus_name] = {**st, "relpath": relpath_str(wav_path, repo_root)}
    scenarios_out: dict[str, Any] = {}
    for key, sm in bundle["scenarios"].items():
        spath = fixtures_dir / "scenarios" / str(sm["filename"])
        scenarios_out[key] = {**sm, "path": str(spath), "relpath": relpath_str(spath, repo_root)}
    return {
        **bundle,
        "fixtures_dir_relpath": relpath_str(fixtures_dir, repo_root),
        "fixture_relpath": relpath_str(fixture_path, repo_root),
        "stems": stems_out,
        "scenarios": scenarios_out,
    }


def run_m1_handoff_parity(
    *,
    repo_root: Path = Path("."),
    experiments_root: Path = Path("data/eval/experiments"),
    practice_studio_root: Path = DEFAULT_PRACTICE_STUDIO_ROOT,
    study_id: str = RUN1_STUDY_ID,
    model_name: str = DEFAULT_MODEL_NAME,
    magenta_home: Path | None = None,
    kit_dir: Path | None = None,
    prompt_b_id: str = "B3",
    reserve_c_id: str = "C1",
    reuse_bundle_from: Path | str | None = None,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute full Run 1 Studio Drive -> MLX handoff parity battery & catalog everything.

    Refuses to mutate any already-published study before writing a single byte. Use
    `verify_only=True` for read-only verification of a published study, or allocate a fresh
    `study_id` (optionally passing `reuse_bundle_from` to reuse a verified bundle by hash).
    """
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    exp_root = Path(experiments_root)
    if not exp_root.is_absolute():
        exp_root = root / exp_root
    study_dir = exp_root / study_id

    if verify_only:
        return verify_published_run1_study(
            study_id=study_id,
            repo_root=root,
            experiments_root=exp_root,
        )

    # HARD GUARD: refuse published studies OR any occupied final publication destination BEFORE
    # creating staging dirs or running expensive work (bundle/Drive/MLX)!
    assert_study_not_published(
        study_dir,
        study_id=study_id,
        experiments_root=exp_root,
        check_publication_paths=True,
    )

    ps_root = Path(practice_studio_root).resolve()
    ps_git = _drive_git_commit(ps_root)
    goose_git = _git_head(root)
    prompts_ctx = _load_anchor_and_selected_prompts(
        exp_root, prompt_b_id=prompt_b_id, reserve_c_id=reserve_c_id
    )
    anchor = prompts_ctx["anchor_A"]
    anchor_codes = [int(x) for x in anchor["codes_12"]]
    anchor_k4 = [int(x) for x in anchor["effective_k4"]]

    # Stage all work inside a fresh attempt staging directory so prior attempts stay intact!
    run_attempt_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    stage_dir = study_dir / "_runs" / run_attempt_id
    pending_path = study_dir / "_pending" / f"{run_attempt_id}.json"
    stage_dir.mkdir(parents=True, exist_ok=True)
    drive_home = stage_dir / "_drive_home"
    drive_home.mkdir(parents=True, exist_ok=True)

    current_stage = "init"

    def _update_pending(
        stage: str, status: str = "pending", error: dict[str, Any] | None = None
    ) -> None:
        nonlocal current_stage
        current_stage = stage
        atomic_write_json(
            pending_path,
            {
                "study_id": study_id,
                "run_attempt_id": run_attempt_id,
                "status": status,
                "stage": stage,
                "staging_relpath": relpath_str(stage_dir, root),
                "updated_at": time.time(),
                "error": error,
            },
        )

    _update_pending("bundle")
    catalog = ExperimentCatalog(exp_root, repo_root=root)

    try:
        if reuse_bundle_from is not None:
            src_cand = Path(reuse_bundle_from)
            if not src_cand.is_dir():
                src_cand = exp_root / str(reuse_bundle_from)
            print(
                f"[Run 1] Reusing verified 4-bar bundle from {src_cand} into {stage_dir}...",
                flush=True,
            )
            bundle_staged = reuse_verified_bundle(
                src_cand, stage_dir, repo_root=root, experiments_root=exp_root
            )
        else:
            print(
                f"[Run 1] Building/staging 4-bar 120 BPM Am7->D9 source bundle in {stage_dir}...",
                flush=True,
            )
            bundle_staged = build_4bar_source_bundle(
                stage_dir,
                repo_root=root,
                kit_dir=kit_dir,
                experiments_root=exp_root,
            )
        fixtures_dir = stage_dir / "fixtures"
        fixture_path = fixtures_dir / f"{bundle_staged['fixture_name']}.json"
        scenarios_meta = bundle_staged["scenarios"]

        guitar_loop, _ = sf.read(
            str(fixtures_dir / "stems/guitar.wav"), dtype="float32", always_2d=True
        )
        pad_loop, _ = sf.read(str(fixtures_dir / "stems/pad.wav"), dtype="float32", always_2d=True)
        drums_loop, _ = sf.read(
            str(fixtures_dir / "stems/drums.wav"), dtype="float32", always_2d=True
        )

        # 1. Baseline depth scenario check + independent verify-drive-evidence.py audit
        _update_pending("depth_audit")
        print(
            "[Run 1] 1/6 Running Practice Studio depth (-6/-12 dB) & evidence audit...",
            flush=True,
        )
        depth_audit = _run_depth_cli_audit(
            practice_studio_root=ps_root,
            work_dir=stage_dir / "drive_evidence" / "depth_check",
            drive_home=drive_home,
            expected_git_commit=ps_git,
        )

        # 2. Run all 5 Studio Drive scenarios on our 4-bar bundle
        _update_pending("drive_scenarios")
        print(
            "[Run 1] 2/6 Running 5 Studio Drive 29 s bundle scenarios (--keep-audio)...",
            flush=True,
        )
        ev_root = stage_dir / "drive_evidence"
        drive_runs: dict[str, dict[str, Any]] = {}
        for key, cap_names in RUN1_DRIVE_SPECS:
            scen_path = Path(scenarios_meta[key]["path"])
            edir = ev_root / key
            assert not edir.exists(), f"Refusing to overwrite existing evidence dir: {edir}"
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
                expected_fixture_name=bundle_staged["fixture_name"],
                expected_fixture_path=fixture_path,
                expected_scenario_path=scen_path,
                expected_capture_names=cap_names,
                expected_total_frames=RUN_TOTAL_FRAMES,
                expected_git_commit=ps_git,
            )

        # 3. Verify Studio stitch parity, Python float32 MixEngine oracle parity, & controls
        _update_pending("oracle_and_controls")
        print(
            "[Run 1] 3/6 Verifying Studio stitch, float32 oracle, monitor-mute & drum-duck...",
            flush=True,
        )
        u_single = drive_runs["unchanged_single"]
        u_seg = drive_runs["unchanged_segmented"]
        d_prim = drive_runs["duck_primary"]
        d_shift = drive_runs["duck_shifted"]
        m_mute = drive_runs["monitor_mute_control"]

        unchanged_stitch_model_err = _max_abs_err(u_single["model_pcm"], u_seg["model_pcm"])
        unchanged_stitch_mon_err = _max_abs_err(u_single["monitor_pcm"], u_seg["monitor_pcm"])
        assert unchanged_stitch_model_err == 0.0 and unchanged_stitch_mon_err == 0.0, (
            f"Unchanged stitch mismatch: "
            f"model={unchanged_stitch_model_err}, mon={unchanged_stitch_mon_err}"
        )

        duck_stitch_model_err = _max_abs_err(d_prim["model_pcm"], d_shift["model_pcm"])
        duck_stitch_mon_err = _max_abs_err(d_prim["monitor_pcm"], d_shift["monitor_pcm"])
        assert duck_stitch_model_err == 0.0 and duck_stitch_mon_err == 0.0, (
            f"Duck boundary stitch mismatch: "
            f"model={duck_stitch_model_err}, mon={duck_stitch_mon_err}"
        )

        oracle_u_model, oracle_u_mon = reconstruct_expected_model_send(
            guitar_loop=guitar_loop,
            pad_loop=pad_loop,
            drums_loop=drums_loop,
            total_frames=RUN_TOTAL_FRAMES,
            duck_press_frame=None,
            duck_release_frame=None,
        )
        oracle_d_model, oracle_d_mon = reconstruct_expected_model_send(
            guitar_loop=guitar_loop,
            pad_loop=pad_loop,
            drums_loop=drums_loop,
            total_frames=RUN_TOTAL_FRAMES,
            duck_press_frame=DUCK_PRESS_FRAME,
            duck_release_frame=DUCK_RELEASE_FRAME,
            duck_depth_db=DEFAULT_DUCK_DEPTH_DB,
            duck_attack_sec=0.5,
            duck_release_sec=1.0,
        )
        oracle_u_model_err = _max_abs_err(u_single["model_pcm"], oracle_u_model)
        oracle_u_mon_err = _max_abs_err(u_single["monitor_pcm"], oracle_u_mon)
        oracle_d_model_err = _max_abs_err(d_prim["model_pcm"], oracle_d_model)
        oracle_d_mon_err = _max_abs_err(d_prim["monitor_pcm"], oracle_d_mon)
        assert oracle_u_model_err <= 1e-6 and oracle_u_mon_err <= 1e-6, (
            f"Unchanged Studio vs Python oracle mismatch: "
            f"model={oracle_u_model_err}, mon={oracle_u_mon_err}"
        )
        assert oracle_d_model_err <= 1e-6 and oracle_d_mon_err <= 1e-6, (
            f"Ducked Studio vs Python oracle mismatch: "
            f"model={oracle_d_model_err}, mon={oracle_d_mon_err}"
        )

        mon_mute_model_err = _max_abs_err(m_mute["model_pcm"], u_single["model_pcm"])
        mon_mute_mon_err = _max_abs_err(m_mute["monitor_pcm"], u_single["monitor_pcm"])
        mon_mute_delta_rms_db = round(
            float(rms_dbfs(m_mute["monitor_pcm"]) - rms_dbfs(u_single["monitor_pcm"])), 4
        )
        assert mon_mute_model_err == 0.0, (
            f"Monitor mute leaked to Model Send: {mon_mute_model_err}"
        )
        assert mon_mute_mon_err > 1e-3 and mon_mute_delta_rms_db < -0.5, (
            f"Monitor mute did not audibly change Room Monitor! "
            f"err={mon_mute_mon_err}, dRMS={mon_mute_delta_rms_db}"
        )

        duck_mon_err = _max_abs_err(d_prim["monitor_pcm"], u_single["monitor_pcm"])
        duck_pre_err = _max_abs_err(
            d_prim["model_pcm"][:DUCK_PRESS_FRAME], u_single["model_pcm"][:DUCK_PRESS_FRAME]
        )
        recovery_frame = DUCK_RELEASE_FRAME + DUCK_RELEASE_FRAMES
        duck_post_err = _max_abs_err(
            d_prim["model_pcm"][recovery_frame:], u_single["model_pcm"][recovery_frame:]
        )
        assert duck_mon_err == 0.0, f"Give Me Space leaked into Room Monitor: {duck_mon_err}"
        assert duck_pre_err == 0.0, f"Duck altered Model Send before press: {duck_pre_err}"
        assert duck_post_err == 0.0, f"Duck failed bit-exact recovery at Bar 12: {duck_post_err}"

        held_s0 = DUCK_PRESS_FRAME + DUCK_ATTACK_FRAMES
        held_s1 = DUCK_RELEASE_FRAME
        reps = (RUN_TOTAL_FRAMES + drums_loop.shape[0] - 1) // drums_loop.shape[0]
        drums_29s = np.tile(drums_loop, (reps, 1))[:RUN_TOTAL_FRAMES]
        orig_held_drums = drums_29s[held_s0:held_s1].astype(np.float64)
        delta_held = d_prim["model_pcm"][held_s0:held_s1].astype(np.float64) - u_single[
            "model_pcm"
        ][held_s0:held_s1].astype(np.float64)
        ducked_held_drums = orig_held_drums + delta_held
        measured_drum_drop_db = round(
            float(
                10.0
                * np.log10(
                    (np.mean(ducked_held_drums**2) + 1e-24)
                    / (np.mean(orig_held_drums**2) + 1e-24)
                )
            ),
            4,
        )
        assert abs(measured_drum_drop_db - DEFAULT_DUCK_DEPTH_DB) <= 0.01, (
            f"Held drum attenuation mismatch: "
            f"measured {measured_drum_drop_db} dB vs {DEFAULT_DUCK_DEPTH_DB} dB"
        )

        # 4. SpectroStream parity + earliest actual effective divergence + _build_mlxfn_args
        _update_pending("spectrostream_and_args")
        print(
            "[Run 1] 4/6 Encoding Model Send with SpectroStream & checking _build_mlxfn_args...",
            flush=True,
        )
        driver = OfflineMlxDriver(
            mlxfn_name=model_name,
            magenta_home=magenta_home,
            repo_root=root,
            max_new_renders=3,
        )
        runtime_digests = driver.runtime_digests()

        tok_u_studio = driver.encode_model_send("run1_u_studio", u_single["model_pcm"])
        tok_u_oracle = driver.encode_model_send("run1_u_oracle", oracle_u_model)
        tok_d_studio = driver.encode_model_send("run1_d_studio", d_prim["model_pcm"])
        tok_d_oracle = driver.encode_model_send("run1_d_oracle", oracle_d_model)
        tok_m_mute = driver.encode_model_send("run1_mon_mute", m_mute["model_pcm"])

        num_frames = int(tok_u_studio.shape[0])
        assert tok_u_studio.shape == (724, 8), (
            f"Unexpected SpectroStream shape: {tok_u_studio.shape}"
        )
        assert np.array_equal(tok_u_studio, tok_m_mute), (
            "Monitor mute changed SpectroStream input tokens!"
        )
        u_oracle_tok_exact = bool(np.array_equal(tok_u_studio, tok_u_oracle))
        d_oracle_tok_exact = bool(np.array_equal(tok_d_studio, tok_d_oracle))
        u_oracle_tok_agree = round(float(np.mean(tok_u_studio == tok_u_oracle)), 6)
        d_oracle_tok_agree = round(float(np.mean(tok_d_studio == tok_d_oracle)), 6)
        assert u_oracle_tok_agree >= 0.9999 and d_oracle_tok_agree >= 0.9999, (
            f"Studio vs Python oracle SpectroStream token mismatch: "
            f"u={u_oracle_tok_agree}, d={d_oracle_tok_agree}"
        )

        sched_in12 = compile_performance_schedule(
            {
                "num_frames": num_frames,
                "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                "window_audio_cfg": 1.2,
                "window_start_step": 400,
                "window_end_step": 525,
            },
            controls_out_path=stage_dir / "controls_in12.jsonl",
        )
        sched_in06 = compile_performance_schedule(
            {
                "num_frames": num_frames,
                "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                "window_audio_cfg": 0.6,
                "window_start_step": 400,
                "window_end_step": 525,
            },
            controls_out_path=stage_dir / "controls_in06.jsonl",
        )

        mrt = driver.get_system(1.0)
        args_check_in12 = verify_mlxfn_step_args(
            mrt,
            guitar_tokens=tok_u_studio,
            style_codes_raw=anchor_codes,
            schedule=sched_in12,
            check_steps=(399, 400, 524, 525),
        )
        args_check_in06 = verify_mlxfn_step_args(
            mrt,
            guitar_tokens=tok_u_studio,
            style_codes_raw=anchor_codes,
            schedule=sched_in06,
            check_steps=(399, 400, 524, 525),
        )
        assert [
            args_check_in12["verified_args_by_step"][str(s)]["audio"] for s in (399, 400, 524, 525)
        ] == [1.2, 1.2, 1.2, 1.2]
        assert [
            args_check_in06["verified_args_by_step"][str(s)]["audio"] for s in (399, 400, 524, 525)
        ] == [1.2, 0.6, 0.6, 1.2]

        divergence = compute_earliest_actual_divergence(
            tokens_a=tok_u_studio,
            tokens_b=tok_d_studio,
            pcm_a=u_single["model_pcm"],
            pcm_b=d_prim["model_pcm"],
            cfg_per_frame_a=sched_in12["cfg_scales_per_frame"],
            cfg_per_frame_b=sched_in12["cfg_scales_per_frame"],
            nominal_intervention_sec=16.0,
        )
        assert divergence["changed_input_token_steps"] > 0, (
            "SpectroStream encoder saw ZERO token differences for -12 dB drum duck! Stopping."
        )
        earliest_step = int(divergence["earliest_actual_effective_step"])
        effective_cutoff_sec = float(divergence["causal_cutoff"]["effective_divergence_sec"])

        # 5. Execute 3 Run 1 MLX parity renders (2 uncached unchanged repeats + 1 ducked take)
        _update_pending("mlx_renders")
        print(
            f"[Run 1] 5/6 Running 3 Run 1 MLX parity renders (Anchor A, seed {RUN1_SEED}, "
            f"earliest_actual_step={earliest_step}, cutoff={effective_cutoff_sec} s)...",
            flush=True,
        )
        renders_dir = stage_dir / "mlx_renders"
        rep1 = driver.render_take(
            guitar_tokens=tok_u_studio,
            style_codes_raw=anchor_codes,
            schedule=sched_in12,
            seed=RUN1_SEED,
            out_dir=renders_dir / "unchanged_rep1",
            take_stem=f"{RUN1_SEED}_unchanged_rep1",
            bypass_cache=True,
        )
        rep2 = driver.render_take(
            guitar_tokens=tok_u_studio,
            style_codes_raw=anchor_codes,
            schedule=sched_in12,
            seed=RUN1_SEED,
            out_dir=renders_dir / "unchanged_rep2",
            take_stem=f"{RUN1_SEED}_unchanged_rep2",
            bypass_cache=True,
        )
        duck_render = driver.render_take(
            guitar_tokens=tok_d_studio,
            style_codes_raw=anchor_codes,
            schedule=sched_in12,
            seed=RUN1_SEED,
            out_dir=renders_dir / "duck_primary",
            take_stem=f"{RUN1_SEED}_duck_primary",
            bypass_cache=True,
        )

        repeat_codes_exact = bool(np.array_equal(rep1["all_codes"], rep2["all_codes"]))
        repeat_wav_bytes_exact = bool(rep1["wav_file_sha256"] == rep2["wav_file_sha256"])
        repeat_pcm_exact = bool(np.array_equal(rep1["disk_pcm"], rep2["disk_pcm"]))
        assert repeat_codes_exact and repeat_wav_bytes_exact and repeat_pcm_exact, (
            f"Uncached MLX repeat parity failed! codes={repeat_codes_exact}, "
            f"wav={repeat_wav_bytes_exact}, pcm={repeat_pcm_exact}"
        )

        out_diffs = np.flatnonzero(np.any(rep1["all_codes"] != duck_render["all_codes"], axis=1))
        first_out_diff = int(out_diffs[0]) if out_diffs.size else None
        prefix_exact = bool(
            np.array_equal(
                rep1["all_codes"][:earliest_step], duck_render["all_codes"][:earliest_step]
            )
        )
        assert prefix_exact, (
            f"Shared prefix mismatch before earliest actual effective step {earliest_step}: "
            f"first_out_diff={first_out_diff}"
        )

        # 6. Frozen extractor_v1 (v1.0.1) coverage & causal clock verification
        _update_pending("scoring")
        print(
            "[Run 1] 6/6 Scoring Run 1 renders with frozen v1.0.1 & publishing to catalog...",
            flush=True,
        )
        shared_clock = fit_causal_prefix_phase(
            rep1["disk_pcm"],
            bpm=120.0,
            prefix_start_sec=2.0,
            earliest_divergence_sec=effective_cutoff_sec,
            clock_mode="common_prefix",
            reference_arm="unchanged_rep1",
            common_prefix_verified=True,
            clock_note=(
                f"Shared common-prefix clock fit strictly before earliest effective divergence "
                f"{effective_cutoff_sec:.4f} s "
                f"(actual token diff step {divergence['first_input_token_diff_step']})."
            ),
        )
        assert not shared_clock["ambiguous"], f"Run 1 clock fit was ambiguous: {shared_clock}"

        render_items = [
            ("unchanged_rep1", rep1, "drums0_in12", "unchanged_single"),
            ("unchanged_rep2", rep2, "drums0_in12", "unchanged_single"),
            ("duck_primary", duck_render, "drums12_in12", "duck_primary"),
        ]
        fps_by_name: dict[str, dict[str, Any]] = {}
        y_by_name: dict[str, dict[str, Any]] = {}
        for name, rend, _arm, _dkey in render_items:
            fp = extract_fingerprint_v1(
                rend["disk_pcm"],
                bpm=120.0,
                beats_per_bar=4,
                phase_sec=float(shared_clock["phase_sec"]),
                phase_info=shared_clock,
                chord_schedule=["Am7", "Am7", "D9", "D9"],
                raw_q0=rend["all_codes"][:, 0],
            )
            y_res = compute_primary_y_from_fingerprint(
                fp, earliest_divergence_sec=effective_cutoff_sec
            )
            fps_by_name[name] = fp
            y_by_name[name] = y_res

        # 7. Publish validated artifacts from staging into study_dir ONLY after all checks pass!
        _update_pending("publish")
        for sub_name in (
            "fixtures",
            "drive_evidence",
            "mlx_renders",
            "controls_in12.jsonl",
            "controls_in06.jsonl",
        ):
            src_sub = stage_dir / sub_name
            dst_sub = study_dir / sub_name
            assert not dst_sub.exists(), f"Refusing to overwrite published path: {dst_sub}"
            shutil.move(str(src_sub), str(dst_sub))

        bundle = _rewrite_bundle_relpaths(bundle_staged, study_dir, root)
        atomic_write_json(study_dir / "bundle.json", bundle)
        verify_published_bundle(study_dir)

        pub_fixtures_dir = study_dir / "fixtures"
        pub_ev_root = study_dir / "drive_evidence"
        pub_renders_dir = study_dir / "mlx_renders"

        design_payload = {
            "schema": STUDY_SCHEMA,
            "study_id": study_id,
            "milestone": "M1_Run1",
            "extractor_version": EXTRACTOR_VERSION,
            "practice_studio_git_commit": ps_git,
            "mrt3_goose_git_commit": goose_git,
            "code_snapshot_sha256": runtime_digests.get("code_snapshot_sha256"),
            "model_name": model_name,
            "seed": RUN1_SEED,
            "mlx_renders_budget": 3,
            "bundle_fixture_sha256": bundle["fixture_sha256"],
            "selected_run2_prompts": {
                "anchor_A": anchor.get("recording_group_id"),
                "contrast_B": prompt_b_id,
                "reserve_C_sealed": reserve_c_id,
            },
            "reconciled_run2_execution_order": {
                "stage1_pre_expansion_gate": [
                    "Block 1: Anchor A (Big Modern), Seed 42 — all 4 arms (drums0/12 x in12/06)",
                    (
                        "Preflight: Contrast B3 (Jive I), Seed 42 — unchanged arm (drums0_in12) "
                        "groove viability & v1.0.1 coverage check (cached as 1 of the 16 scheduled "
                        "takes; 0 extra renders)"
                    ),
                ],
                "stage2_remaining_blocks": [
                    "Complete Block 3: Contrast B3 (Jive I), Seed 42 — remaining 3 arms",
                    "Block 2: Anchor A (Big Modern), Seed 1337 — all 4 arms",
                    "Block 4: Contrast B3 (Jive I), Seed 1337 — all 4 arms",
                ],
                "sealed_reserve_c": (
                    f"{reserve_c_id} (Good2B) strictly excluded from Run 2 renders"
                ),
            },
            "description": (
                "Run 1 Studio Drive -> MLX handoff parity, evidence audit, and v1.0.1 coverage."
            ),
        }
        catalog.register_study(study_id, design_payload)

        trials_rows: list[dict[str, Any]] = []
        for name, _rend, arm, _dkey in render_items:
            tid = f"{study_id}__{name}"
            trials_rows.append(
                {
                    "trial_id": tid,
                    "study_id": study_id,
                    "pilot": "run1_handoff_parity",
                    "block_id": f"anchor_A__seed_{RUN1_SEED}",
                    "arm": arm,
                    "prompt_id": anchor.get("slice_relpath"),
                    "guide_track_source": bundle["fixture_relpath"],
                    "prompt_k4": anchor_k4,
                    "model_name": model_name,
                    "role": sched_in12["role"],
                    "seed": RUN1_SEED,
                    "status": "completed",
                    "origin": "run1_mlx_parity",
                }
            )
        catalog.write_trials(study_id, trials_rows)

        for name, rend, arm, dkey in render_items:
            tid = f"{study_id}__{name}"
            aid = f"{tid}__attempt_1"
            fp = fps_by_name[name]
            y_res = y_by_name[name]
            pub_take_dir = pub_renders_dir / name
            pub_wav = pub_take_dir / rend["wav_path"].name
            pub_all = pub_take_dir / rend["all_tokens_path"].name
            pub_ctrl = pub_take_dir / rend["controls_path"].name
            pub_inp_toks = (
                pub_take_dir / rend["input_tokens_path"].name
                if rend.get("input_tokens_path") is not None
                else None
            )
            pub_scen_path = (
                pub_fixtures_dir / "scenarios" / str(bundle["scenarios"][dkey]["filename"])
            )
            pub_edir = pub_ev_root / dkey
            input_prov = _build_attempt_input_provenance(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                arm=arm,
                drive_scenario_key=dkey,
                drive_run=drive_runs[dkey],
                scenario_path=pub_scen_path,
                evidence_dir=pub_edir,
                guitar_tokens_sha256=rend["guitar_tokens_sha256"],
                repo_root=root,
                input_tokens_path=pub_inp_toks,
            )
            catalog.record_attempt(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                manifest={
                    "status": "completed",
                    "origin": "run1_mlx_parity",
                    "pilot": "run1_handoff_parity",
                    "block_id": f"anchor_A__seed_{RUN1_SEED}",
                    "arm": arm,
                    "seed": RUN1_SEED,
                    "prompt_id": anchor.get("slice_relpath"),
                    "guide_track_source": bundle["fixture_relpath"],
                    "prompt_k4": anchor_k4,
                    "style_codes_raw": anchor_codes,
                    "style_rvq_levels": 4,
                    "model_name": model_name,
                    "role": sched_in12["role"],
                    "cfg_scales": sched_in12["baseline_cfg"],
                    "controls_sha256": rend["controls_sha256"],
                    "dad_alpha_schedule": {"constant": 1.0},
                    "temperature": 1.0,
                    "top_k": 30,
                    "wav_relpath": relpath_str(pub_wav, root),
                    "wav_file_sha256": rend["wav_file_sha256"],
                    "pcm_sha256": rend["pcm_sha256"],
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "channels": 2,
                    "frames": rend["frames"],
                    "duration_sec": round(rend["frames"] / float(TARGET_SAMPLE_RATE), 4),
                    "num_steps_25hz": rend["num_steps_25hz"],
                    "tokens_relpath": relpath_str(pub_all, root),
                    "tokens_sha256": rend["tokens_sha256"],
                    "input_tokens_relpath": (
                        relpath_str(pub_inp_toks, root) if pub_inp_toks is not None else None
                    ),
                    "guitar_tokens_sha256": rend["guitar_tokens_sha256"],
                    "elapsed_sec": rend["elapsed_sec"],
                    "cached": rend["cached"],
                    "runtime_digests": runtime_digests,
                    "cache_key": rend["cache_key"],
                    "input_provenance": input_prov,
                    "failure": None,
                    "replay_recipe": {
                        "model_name": model_name,
                        "seed": RUN1_SEED,
                        "bundle_fixture_relpath": bundle["fixture_relpath"],
                        "bundle_fixture_sha256": bundle["fixture_sha256"],
                        "practice_studio_git_commit": ps_git,
                        "controls_relpath": relpath_str(pub_ctrl, root),
                        "controls_sha256": rend["controls_sha256"],
                        "style_codes_raw": anchor_codes,
                        "style_rvq_levels": 4,
                        "role": sched_in12["role"],
                        "input_provenance": input_prov,
                    },
                },
            )
            catalog.record_analysis(
                study_id=study_id,
                trial_id=tid,
                attempt_id=aid,
                extractor_version=EXTRACTOR_VERSION,
                fingerprint_payload=fp,
                primary_y=y_res["y"],
            )

        parity_summary = {
            "practice_studio_git_commit": ps_git,
            "mrt3_goose_git_commit": goose_git,
            "code_snapshot_sha256": runtime_digests.get("code_snapshot_sha256"),
            "depth_cli_audit": depth_audit,
            "drive_runs": {
                k: {
                    "run_id": v["run_id"],
                    "scenario_name": v["scenario_name"],
                    "fixture_generation": v["fixture_generation"],
                    "total_frames": v["total_frames"],
                    "captures_verified": v["captures_verified"],
                    "model_pcm_sha256": v["model_pcm_sha256"],
                    "monitor_pcm_sha256": v["monitor_pcm_sha256"],
                    "overload_latched": v["state_after"]["mixer.master.overloadLatched"],
                    "monitor_overload_latched": v["state_after"]["mixer.monitor.overloadLatched"],
                }
                for k, v in drive_runs.items()
            },
            "stitch_and_oracle_checks": {
                "unchanged_single_vs_segmented_model_max_err": unchanged_stitch_model_err,
                "unchanged_single_vs_segmented_mon_max_err": unchanged_stitch_mon_err,
                "duck_primary_vs_shifted_model_max_err": duck_stitch_model_err,
                "duck_primary_vs_shifted_mon_max_err": duck_stitch_mon_err,
                "unchanged_studio_vs_oracle_model_max_err": oracle_u_model_err,
                "unchanged_studio_vs_oracle_mon_max_err": oracle_u_mon_err,
                "duck_studio_vs_oracle_model_max_err": oracle_d_model_err,
                "duck_studio_vs_oracle_mon_max_err": oracle_d_mon_err,
            },
            "control_checks": {
                "monitor_mute_model_max_err": mon_mute_model_err,
                "monitor_mute_monitor_max_err": round(mon_mute_mon_err, 6),
                "monitor_mute_monitor_delta_rms_db": mon_mute_delta_rms_db,
                "monitor_mute_tokens_bit_exact": True,
                "duck_room_monitor_max_err": duck_mon_err,
                "duck_pre_press_model_max_err": duck_pre_err,
                "duck_post_recovery_model_max_err": duck_post_err,
                "duck_held_isolated_drum_drop_db": measured_drum_drop_db,
            },
            "spectrostream_checks": {
                "num_frames": num_frames,
                "unchanged_studio_vs_oracle_tokens_exact": u_oracle_tok_exact,
                "unchanged_studio_vs_oracle_tokens_agree": u_oracle_tok_agree,
                "duck_studio_vs_oracle_tokens_exact": d_oracle_tok_exact,
                "duck_studio_vs_oracle_tokens_agree": d_oracle_tok_agree,
                "unchanged_tokens_sha256": sha256_array(tok_u_studio),
                "duck_tokens_sha256": sha256_array(tok_d_studio),
                "divergence": divergence,
            },
            "mlxfn_args_boundary_checks": {
                "in12": args_check_in12,
                "in06": args_check_in06,
            },
            "mlx_parity_renders": {
                "budget_used": 3,
                "repeat_codes_bit_exact": repeat_codes_exact,
                "repeat_wav_bytes_bit_exact": repeat_wav_bytes_exact,
                "repeat_pcm_bit_exact": repeat_pcm_exact,
                "shared_prefix_required_step": earliest_step,
                "shared_prefix_bit_exact": prefix_exact,
                "first_output_token_diff_step": first_out_diff,
                "shared_clock": shared_clock,
                "per_take": {
                    name: {
                        "wav_file_sha256": rend["wav_file_sha256"],
                        "pcm_sha256": rend["pcm_sha256"],
                        "tokens_sha256": rend["tokens_sha256"],
                        "elapsed_sec": rend["elapsed_sec"],
                        "y_available": y_by_name[name]["available"],
                        "primary_y": y_by_name[name]["y"],
                        "unavailable_reason": y_by_name[name]["unavailable_reason"],
                        "reference_plan": y_by_name[name]["reference_plan"],
                        "num_available_bars": fps_by_name[name]["clip_summary"][
                            "num_available_bars"
                        ],
                        "num_complete_bars": fps_by_name[name]["clip_summary"][
                            "num_complete_bars"
                        ],
                        "drone_or_squeal_flag": fps_by_name[name]["health"][
                            "drone_or_squeal_flag"
                        ],
                        "overload_peak_ge_0dbfs": fps_by_name[name]["health"][
                            "overload_peak_ge_0dbfs"
                        ],
                    }
                    for name, rend, _arm, _dkey in render_items
                },
            },
            "runtime_digests": runtime_digests,
            "reconciled_run2_execution_order": design_payload["reconciled_run2_execution_order"],
        }

        catalog.record_comparison(
            study_id=study_id,
            comparison_id="run1_handoff_parity_summary",
            extractor_version=EXTRACTOR_VERSION,
            payload=parity_summary,
        )
        atomic_write_json(study_dir / "parity_summary.json", parity_summary)

        for name, _rend, _arm, _dkey in render_items:
            tid = f"{study_id}__{name}"
            aid = f"{tid}__attempt_1"
            resolved_inp = catalog.resolve_attempt_input(aid, study_id=study_id, trial_id=tid)
            assert resolved_inp["verified"] is True

        before_sum = catalog.summary()
        before_ids = catalog.identity_snapshot()
        after_sum = catalog.rebuild_from_disk()
        after_ids = catalog.identity_snapshot()
        assert before_sum == after_sum and before_ids == after_ids, (
            "Global catalog rebuild parity failed after Run 1!"
        )
        catalog_summary = {
            **after_sum,
            "rebuild_verified": True,
            "rebuild_identities_verified": True,
        }

        report_md = render_run1_report_md(
            study_id=study_id,
            extractor_version=EXTRACTOR_VERSION,
            bundle=bundle,
            parity=parity_summary,
            catalog_summary=catalog_summary,
            prompts_ctx=prompts_ctx,
        )
        report_path = atomic_write_text(study_dir / "report.md", report_md)
        pending_path.unlink(missing_ok=True)
        elapsed = round(time.perf_counter() - t0, 2)
        print(
            f"[Run 1] DONE in {elapsed:.2f}s — Gate B report: {report_path} "
            f"(catalog studies={catalog_summary['studies_count']}, "
            f"attempts={catalog_summary['attempts_count']}, "
            f"rebuild_identities_verified=True).",
            flush=True,
        )
        return {
            "study_id": study_id,
            "elapsed_sec": elapsed,
            "report_path": str(report_path),
            "bundle": bundle,
            "parity": parity_summary,
            "catalog_summary": catalog_summary,
        }
    except Exception as exc:
        err_info = {
            "code": type(exc).__name__,
            "stage": current_stage,
            "message": str(exc),
        }
        _update_pending(current_stage, status="failed", error=err_info)
        catalog.record_attempt(
            study_id=study_id,
            trial_id="__study_run__",
            attempt_id=run_attempt_id,
            manifest={
                "status": "failed",
                "origin": "run1_mlx_parity",
                "pilot": "run1_handoff_parity",
                "model_name": model_name,
                "seed": RUN1_SEED,
                "staging_relpath": relpath_str(stage_dir, root),
                "pending_relpath": relpath_str(pending_path, root),
                "failure": err_info,
            },
        )
        raise
