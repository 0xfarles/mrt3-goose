"""CPU-only unit & regression tests for Milestone M3 (Run 2 engine, locking, budget, & blind UI)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.experiments.audition import (
    MAX_MAKEUP_GAIN_DB,
    BlindAuditionApp,
    _select_blind_blocks_pre_frozen,
    build_blind_audition_queue_spec,
    loudness_match_48k,
    prepare_blind_audition_queue,
    render_audition_view_wav_bytes,
    validate_blind_audition_queue_files,
)
from mrt3_goose.experiments.bundle import (
    BUNDLE_FRAMES,
    RUN_TOTAL_FRAMES,
    build_source_bundle_from_arrays,
    synth_4bar_a_dorian_guitar,
)
from mrt3_goose.experiments.catalog import ExperimentCatalog, SessionRevealedError
from mrt3_goose.experiments.fingerprint import extract_fingerprint_v1
from mrt3_goose.experiments.lufs import integrated_lufs_48k, true_peak_dbfs_48k
from mrt3_goose.experiments.mlx_driver import FRAME_HOP_SAMPLES, OfflineMlxDriver
from mrt3_goose.experiments.reports import render_run2_report_md
from mrt3_goose.experiments.run2 import (
    StudyExecutionLock,
    StudyLockError,
    build_run2_trial_plan,
    compute_during_duck_summary,
    compute_run2_block_statistics,
    publish_run2_remediation_addendum,
    run_m3_screen,
    verify_published_run2_study,
)
from mrt3_goose.experiments.schema import atomic_write_json, sha256_file

SR = TARGET_SAMPLE_RATE


def _synth_groove_29s(
    *,
    num_frames: int = 724,
    phase_sec: float = 0.24,
    post_shift_ms: float = 0.0,
    seed: int = 42,
    amp: float = 0.18,
    silent_post: bool = False,
) -> np.ndarray:
    """Synthesize clean deterministic 120 BPM rhythmic audio with unambiguous beat phase."""
    n_samples = num_frames * FRAME_HOP_SAMPLES
    out = np.zeros((n_samples, 2), dtype=np.float32)
    beat_sec = 0.5
    rng = np.random.default_rng(seed)
    # 58 beats across 29 s
    for b in range(58):
        t_b = phase_sec + b * beat_sec
        if t_b >= 22.0 and post_shift_ms != 0.0:
            t_b += post_shift_ms / 1000.0
        if t_b >= 22.0 and silent_post:
            continue
        i0 = int(round(t_b * SR))
        dur = int(0.055 * SR)
        if 0 <= i0 < n_samples - dur:
            tt = np.arange(dur, dtype=np.float64) / float(SR)
            env = np.exp(-tt / 0.015)
            freq = 110.0 if (b % 4 == 0) else (220.0 if (b % 2 == 0) else 330.0)
            pulse = (amp * np.sin(2.0 * np.pi * freq * tt) * env).astype(np.float32)
            out[i0 : i0 + dur, 0] += pulse
            out[i0 : i0 + dur, 1] += pulse * 0.96
            # Add deterministic offbeat eighth hit so pattern_16 is rich
            i_off = i0 + int(round(0.25 * SR))
            if t_b >= 22.0 and post_shift_ms != 0.0:
                i_off += int(round(0.06 * SR))
            if 0 <= i_off < n_samples - dur:
                hat = (
                    0.35 * amp * np.sin(2.0 * np.pi * 1800.0 * tt) * np.exp(-tt / 0.008)
                ).astype(np.float32)
                out[i_off : i_off + dur, 0] += hat
                out[i_off : i_off + dur, 1] += hat
    # Gentle low-level harmonic bed so bars are never silent
    tt_all = np.arange(n_samples, dtype=np.float64) / float(SR)
    bed = (0.015 * np.sin(2.0 * np.pi * 220.0 * tt_all)).astype(np.float32)
    out[:, 0] += bed + rng.normal(0.0, 1e-4, size=n_samples).astype(np.float32)
    out[:, 1] += bed + rng.normal(0.0, 1e-4, size=n_samples).astype(np.float32)
    return np.clip(out, -0.85, 0.85).astype(np.float32)


def _setup_fake_run0_and_run1_env(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal synthetic Run 0 prompt_candidates.json & verified Run 1 bundle."""
    repo = tmp_path / "repo"
    exp_root = repo / "data/eval/experiments"
    r0_dir = exp_root / "run0_fingerprint_v1_rev2"
    r0_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        r0_dir / "prompt_candidates.json",
        {
            "anchor_A": {
                "slice_relpath": "data/cotter2026_prep/flac_slices/big_modern__s004",
                "recording_group_id": "2026-04-10::big modern",
                "song": "Big Modern",
                "codes_12": [634, 805, 809, 565, 1, 2, 3, 4, 5, 6, 7, 8],
                "effective_k4": [634, 805, 809, 565],
            },
            "contrast_B_candidates": [
                {
                    "candidate_id": "B3",
                    "slice_relpath": "data/stageA/jive_i__s001",
                    "recording_group_id": "2023-06-30::jive i",
                    "song": "Jive I",
                    "codes_12": [140, 245, 277, 124, 9, 10, 11, 12, 13, 14, 15, 16],
                    "effective_k4": [140, 245, 277, 124],
                }
            ],
            "reserve_C_candidates_sealed": [
                {
                    "candidate_id": "C1",
                    "slice_relpath": "data/cotter2026_prep/good2b__s001",
                    "recording_group_id": "2026-08-28::good2b",
                    "song": "Good2B",
                    "codes_12": [55, 849, 560, 812, 17, 18, 19, 20, 21, 22, 23, 24],
                    "effective_k4": [55, 849, 560, 812],
                }
            ],
        },
    )

    r1_dir = exp_root / "run1_handoff_parity_v1"
    guitar = synth_4bar_a_dorian_guitar(bpm=120.0, bars=4, seed=900)
    t = np.arange(BUNDLE_FRAMES, dtype=np.float64) / float(SR)
    pad = np.stack([0.05 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1).astype(np.float32)
    drums = np.stack([0.03 * np.sin(2.0 * np.pi * 110.0 * t)] * 2, axis=1).astype(np.float32)
    build_source_bundle_from_arrays(
        study_dir=r1_dir,
        guitar_48k=guitar,
        pad_48k=pad,
        drums_48k=drums,
        repo_root=repo,
        experiments_root=exp_root,
    )
    return repo, exp_root


def test_m3_single_worker_lock_rejects_concurrent_process_and_second_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent launch rejection: both same-process second FD AND separate OS subprocess
    targeting the same study_id are rejected immediately with ZERO file mutations or budget spent.
    """
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_lock_test"

    # 1. Same-process second FD rejection
    with StudyExecutionLock(exp_root, sid):
        with pytest.raises(StudyLockError, match="Concurrent launch rejected"):
            StudyExecutionLock(exp_root, sid).acquire()

        # Calling run_m3_screen while lock is held MUST fail BEFORE creating study_dir!
        monkeypatch.setattr("mrt3_goose.experiments.run2._drive_git_commit", lambda _p: "deadbee")
        monkeypatch.setattr("mrt3_goose.experiments.run2._git_head", lambda _p: "cafebabe")
        with pytest.raises(StudyLockError, match="Concurrent launch rejected"):
            run_m3_screen(
                repo_root=repo,
                experiments_root=exp_root,
                practice_studio_root=repo,
                study_id=sid,
                reuse_bundle_from="run1_handoff_parity_v1",
            )
        assert not (exp_root / sid).exists(), "Rejected concurrent worker must NOT touch study_dir!"

    # 2. True cross-process concurrent rejection via real OS subprocess holding flock
    holder_code = (
        "import sys, time; from pathlib import Path; "
        "from mrt3_goose.experiments.run2 import StudyExecutionLock; "
        "lk = StudyExecutionLock(Path(sys.argv[1]), sys.argv[2]).acquire(); "
        "print('LOCKED', flush=True); "
        "sys.stdin.readline(); "
        "lk.release()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(exp_root), sid],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line == "LOCKED", f"Child failed to acquire lock: {line!r}"
        with pytest.raises(StudyLockError, match="Concurrent launch rejected"):
            StudyExecutionLock(exp_root, sid).acquire()
    finally:
        if proc.stdin is not None:
            proc.stdin.write("release\n")
            proc.stdin.flush()
        proc.wait(timeout=10)

    # After holder exits, acquiring succeeds cleanly
    with StudyExecutionLock(exp_root, sid):
        pass


def test_m3_trial_plan_stage1_stage2_order_and_sealed_c1_guard() -> None:
    anchor = {
        "recording_group_id": "2026-04-10::big modern",
        "slice_relpath": "a",
        "song": "Big Modern",
        "codes_12": [634, 805, 809, 565] + [0] * 8,
        "effective_k4": [634, 805, 809, 565],
    }
    contrast_b = {
        "candidate_id": "B3",
        "recording_group_id": "2023-06-30::jive i",
        "slice_relpath": "b",
        "song": "Jive I",
        "codes_12": [140, 245, 277, 124] + [0] * 8,
        "effective_k4": [140, 245, 277, 124],
    }
    reserve_c = {
        "candidate_id": "C1",
        "recording_group_id": "2026-08-28::good2b",
        "slice_relpath": "c",
        "song": "Good2B",
        "codes_12": [55, 849, 560, 812] + [0] * 8,
        "effective_k4": [55, 849, 560, 812],
    }

    plan = build_run2_trial_plan(
        study_id="r2",
        anchor=anchor,
        contrast_b=contrast_b,
        reserve_c=reserve_c,
        bundle_fixture_relpath="f.json",
        model_name="m",
    )
    assert len(plan) == 16
    s1 = [r for r in plan if r["stage"] == 1]
    s2 = [r for r in plan if r["stage"] == 2]
    assert len(s1) == 5 and len(s2) == 11
    # Stage 1 = Block 1 (Anchor A s42 x 4 arms) + B3 s42 unchanged preflight
    assert [r["block_id"] for r in s1[:4]] == ["anchor_A__seed_42"] * 4
    assert s1[4]["block_id"] == "contrast_B__seed_42" and s1[4]["arm"] == "drums0_in12"
    # Reserve C MUST NEVER appear anywhere in scheduled takes
    assert all(r["recording_group_id"] != reserve_c["recording_group_id"] for r in plan)
    assert all(r["prompt_k4"] != reserve_c["effective_k4"] for r in plan)

    # Attempting to schedule sealed C1 as Contrast B MUST fail loudly
    with pytest.raises(AssertionError, match="Sealed Reserve C"):
        build_run2_trial_plan(
            study_id="r2_bad",
            anchor=anchor,
            contrast_b=reserve_c,
            reserve_c=reserve_c,
            bundle_fixture_relpath="f.json",
            model_name="m",
        )


def test_m3_stage1_gate_halt_and_full_16take_resume_budget_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise full Run 2 orchestrator end-to-end with CPU stubs:
    1. Stage 1 failure on B3 preflight halts strictly at 5 takes (zero Stage 2 takes!).
    2. Crash mid-Stage 2 reconciles pending attempt, preserves persistent render budget across
       restart, and `--resume` completes all 16 takes without re-rendering cached takes!
    3. Final blind audition queue has 10 opaque clips locked at 0/10 rated.
    """
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    monkeypatch.setattr("mrt3_goose.experiments.run2._drive_git_commit", lambda _p: "00dd70f")
    monkeypatch.setattr("mrt3_goose.experiments.run2._git_head", lambda _p: "17df7cf")

    # Stub Drive execution to write valid verifiable Drive evidence matching float32 oracle
    from tests.test_experiments_m1 import _encode_drive_f32_wav

    def _fake_run_drive_scenario(
        *,
        practice_studio_root: Path,
        scenario_path: Path,
        fixtures_dir: Path,
        evidence_dir: Path,
        drive_home: Path,
        params: dict[str, Any] | None = None,
        keep_audio: bool = True,
        skip_build: bool = True,
    ) -> None:
        from mrt3_goose.experiments.bundle import PRIMARY_SEGMENTS
        from mrt3_goose.experiments.drive_bridge import reconstruct_expected_model_send

        g_loop, _ = sf.read(
            str(fixtures_dir / "stems/guitar.wav"), dtype="float32", always_2d=True
        )
        p_loop, _ = sf.read(str(fixtures_dir / "stems/pad.wav"), dtype="float32", always_2d=True)
        d_loop, _ = sf.read(str(fixtures_dir / "stems/drums.wav"), dtype="float32", always_2d=True)
        scen = json.loads(scenario_path.read_text(encoding="utf-8"))
        is_duck = "duck" in str(scen["name"]).lower()
        mod, mon = reconstruct_expected_model_send(
            guitar_loop=g_loop,
            pad_loop=p_loop,
            drums_loop=d_loop,
            total_frames=RUN_TOTAL_FRAMES,
            duck_press_frame=(768_000 if is_duck else None),
            duck_release_frame=(1_008_000 if is_duck else None),
            duck_depth_db=-12.0,
        )
        caps_spec = (
            list(PRIMARY_SEGMENTS) if is_duck else [("full_29s", RUN_TOTAL_FRAMES)]
        )
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "audio").mkdir(exist_ok=True)
        # Write minimal valid evidence that passes verify_and_stitch_drive_evidence
        import hashlib

        from mrt3_goose.experiments.schema import sha256_bytes, sha256_file

        fix_p = fixtures_dir / "run2.bundle.json"
        fix_sha = sha256_file(fix_p)
        state_b = {
            "mixer.output.armed": False,
            "mixer.monitor.armed": False,
            "mixer.master.overloadLatched": False,
            "mixer.monitor.overloadLatched": False,
            "mixer.clock.frames": 0,
            "mixer.space.held": False,
            "mixer.space.currentOffsetDb": 0.0,
        }
        state_a = {**state_b, "mixer.clock.frames": RUN_TOTAL_FRAMES}
        (evidence_dir / "state-before.json").write_text(json.dumps(state_b), encoding="utf-8")
        (evidence_dir / "state-after.json").write_text(json.dumps(state_a), encoding="utf-8")

        def _ch(arr: np.ndarray, c: int) -> str:
            return hashlib.sha256(
                np.ascontiguousarray(arr[:, c], dtype="<f4").tobytes()
            ).hexdigest()

        steps: list[dict[str, Any]] = []
        captures: dict[str, Any] = {}
        wav_arts: list[dict[str, Any]] = []
        ns = 10
        cur_f = 0
        run_id = f"fake_{scen['name']}"
        cap_idx = 0
        press_op_id = ""
        for block, field in (("SETUP", "setup"), ("STEPS", "steps"), ("CLEANUP", "finally")):
            for idx, raw in enumerate(scen.get(field) or [], 1):
                cmd = dict(raw)
                cmd.setdefault("id", f"{block.lower()}-{idx}")
                op_id = f"op_{block}_{idx}"
                op = cmd["op"]
                ev: dict[str, Any] = {
                    "instanceId": "i1",
                    "runId": run_id,
                    "clientId": "c1",
                    "operationId": op_id,
                    "block": block,
                    "step": cmd["id"],
                    "op": op,
                    "command": cmd,
                    "ok": True,
                    "startNanos": ns,
                    "endNanos": ns + 2,
                    "startFrame": cur_f,
                    "endFrame": cur_f,
                    "fixtureGeneration": 1,
                }
                if op == "setup.fixture":
                    ev["detail"] = {"fixture": "run2.bundle", "sha256": fix_sha, "generation": 1}
                elif op == "measure.capture":
                    cname, nf = caps_spec[cap_idx]
                    cap_idx += 1
                    m_seg = mod[cur_f : cur_f + nf]
                    mon_seg = mon[cur_f : cur_f + nf]
                    mb = _encode_drive_f32_wav(m_seg)
                    monb = _encode_drive_f32_wav(mon_seg)
                    (evidence_dir / f"audio/{cname}.model.wav").write_bytes(mb)
                    (evidence_dir / f"audio/{cname}.monitor.wav").write_bytes(monb)
                    cid = f"cid_{cname}"
                    taps = {
                        "model.left": {"pcmSha256": _ch(m_seg, 0)},
                        "model.right": {"pcmSha256": _ch(m_seg, 1)},
                        "monitor.left": {"pcmSha256": _ch(mon_seg, 0)},
                        "monitor.right": {"pcmSha256": _ch(mon_seg, 1)},
                    }
                    ev["detail"] = {
                        "startFrame": cur_f,
                        "frames": nf,
                        "capture": cname,
                        "captureId": cid,
                    }
                    ev["endFrame"] = cur_f + nf
                    captures[cname] = {
                        "id": cid,
                        "operationId": op_id,
                        "sampleRate": SR,
                        "startFrame": cur_f,
                        "frames": nf,
                        "fixtureGeneration": 1,
                        "taps": taps,
                    }
                    wav_arts.extend(
                        [
                            {
                                "id": f"am_{cname}",
                                "path": f"audio/{cname}.model.wav",
                                "bytes": len(mb),
                                "sha256": sha256_bytes(mb),
                                "capture": cname,
                                "tap": "model",
                                "captureId": cid,
                                "operationId": op_id,
                                "fixtureGeneration": 1,
                                "startFrame": cur_f,
                                "frames": nf,
                            },
                            {
                                "id": f"amon_{cname}",
                                "path": f"audio/{cname}.monitor.wav",
                                "bytes": len(monb),
                                "sha256": sha256_bytes(monb),
                                "capture": cname,
                                "tap": "monitor",
                                "captureId": cid,
                                "operationId": op_id,
                                "fixtureGeneration": 1,
                                "startFrame": cur_f,
                                "frames": nf,
                            },
                        ]
                    )
                    cur_f += nf
                elif op == "ui.press":
                    press_op_id = op_id
                    ev["hold"] = {"id": "h1", "target": cmd["target"], "state": "HELD"}
                elif op == "ui.release":
                    ev["hold"] = "h1"
                    ev["pressOperationId"] = press_op_id
                    ev["cleanup"] = "released"
                elif op == "assert.state":
                    ev["stages"] = {"verified": True}
                    ev["detail"] = {
                        "ok": True,
                        "path": cmd["path"],
                        "expected": cmd["equals"],
                        "actual": cmd["equals"],
                    }
                elif op == "ui.releaseOwnedHolds":
                    ev["phase"] = "cleanup"
                    ev["detail"] = {"released": []}
                    ev["stages"] = {"accepted": True, "dispatched": {"releases": 0}}
                ns += 5
                steps.append(ev)

        sb = ("\n".join(json.dumps(s) for s in steps) + "\n").encode("utf-8")
        (evidence_dir / "steps.jsonl").write_bytes(sb)
        arts = [
            {"id": "a_s", "path": "steps.jsonl", "bytes": len(sb), "sha256": sha256_bytes(sb)},
            {
                "id": "a_sb",
                "path": "state-before.json",
                "bytes": (evidence_dir / "state-before.json").stat().st_size,
                "sha256": sha256_file(evidence_dir / "state-before.json"),
            },
            {
                "id": "a_sa",
                "path": "state-after.json",
                "bytes": (evidence_dir / "state-after.json").stat().st_size,
                "sha256": sha256_file(evidence_dir / "state-after.json"),
            },
            *wav_arts,
        ]
        manifest = {
            "result": "passed",
            "actor": "scenario",
            "params": {},
            "mode": "sim",
            "audio": "simulated",
            "hardware": "none",
            "screenshotPolicy": "omitted",
            "startingFixtureGeneration": 0,
            "clock": {"mode": "drive", "sampleRate": SR, "endFrame": RUN_TOTAL_FRAMES},
            "build": {"gitCommit": "00dd70f"},
            "instanceId": "i1",
            "runId": run_id,
            "clientId": "c1",
            "scenario": {"name": scen["name"], "sha256": sha256_file(scenario_path)},
            "fixtures": {"run2.bundle": fix_sha},
            "captures": captures,
            "artifacts": arts,
        }
        (evidence_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr("mrt3_goose.experiments.run2.run_drive_scenario", _fake_run_drive_scenario)

    # Helper to build a deterministic fake OfflineMlxDriver
    def _make_fake_driver(
        ledger: Path,
        *,
        max_renders: int = 16,
        fail_b3_preflight_silent: bool = False,
        crash_on_call: int | None = None,
    ) -> OfflineMlxDriver:
        class _FakeRunner:
            def __init__(self) -> None:
                self.calls = 0

            def render_batch1(
                self,
                *,
                guitar_tokens: np.ndarray,
                style: list[int],
                cfg_scales_per_frame: list[dict[str, float]],
                seed: int,
                out_wav_path: Path,
                out_q0_path: Path,
                out_all_tokens_path: Path,
                **_kw: Any,
            ) -> tuple[np.ndarray, np.ndarray, bool, float]:
                self.calls += 1
                if crash_on_call is not None and self.calls == crash_on_call:
                    raise RuntimeError("simulated mid-run crash")
                n_f = int(guitar_tokens.shape[0])
                is_duck = bool(int(guitar_tokens[401, 0]) != 10)
                is_dip = bool(float(cfg_scales_per_frame[400]["audio"]) < 1.0)
                is_b3 = bool(style[0] == 140)
                shift_ms = (25.0 if is_duck else 0.0) + (15.0 if is_dip else 0.0)
                pcm = _synth_groove_29s(
                    num_frames=n_f,
                    phase_sec=0.24,
                    post_shift_ms=shift_ms,
                    seed=seed + style[0],
                    silent_post=(fail_b3_preflight_silent and is_b3),
                )
                sf.write(str(out_wav_path), pcm, SR, subtype="PCM_16", format="WAV")
                # Deterministic codebooks: identical prefix on [0, 400), diverge at 400/401!
                rng = np.random.default_rng(seed + style[0])
                codes = rng.integers(0, 500, size=(n_f, 12), dtype=np.int32)
                if is_dip:
                    codes[400:, :] = (codes[400:, :] + 17) % 1024
                if is_duck:
                    codes[401:, :] = (codes[401:, :] + 31) % 1024
                q0 = codes[:, 0].copy()
                np.save(out_q0_path, q0)
                np.save(out_all_tokens_path, codes)
                return pcm, q0, False, 0.01

        drv = OfflineMlxDriver(
            mlxfn_name="fake_m3_model",
            max_new_renders=max_renders,
            budget_ledger_path=ledger,
        )
        drv._runner = _FakeRunner()
        drv._digests = {
            "mlxfn_name": "fake_m3_model",
            "priming_policy": "zero_initial_state_step_encoder_1frame_discard",
            "model_files_sha256": {
                "fake_m3_model.mlxfn": "w1",
                "fake_m3_model_state.safetensors": "s1",
            },
            "spectrostream_files_sha256": {"ss.mlxfn": "ss1"},
            "musiccoca_files_sha256": {"mc.tflite": "mc1"},
            "mrt3_goose_git_commit": "17df7cf",
            "code_snapshot_sha256": "snap1",
        }
        # Deterministic 724-frame SpectroStream stub differing strictly at [401, 549] for duck
        def _fake_encode(clip_key: str, pcm_48k: np.ndarray) -> np.ndarray:
            toks = np.full((724, 8), 10, dtype=np.int32)
            if "d_" in clip_key:
                toks[401:550, 0] = 99
            return toks

        drv.encode_model_send = _fake_encode  # type: ignore[method-assign]
        return drv

    # --- Test A: Stage 1 fails on B3 preflight -> MUST stop at 5 takes, ZERO Stage 2 renders! ---
    sid_fail = "run2_stage1_halt"
    drv_fail = _make_fake_driver(
        exp_root / sid_fail / "_budget/render_budget.jsonl",
        max_renders=16,
        fail_b3_preflight_silent=True,
    )
    with pytest.raises(RuntimeError, match="Stage 1 Pre-Expansion Viability Gate FAILED"):
        run_m3_screen(
            repo_root=repo,
            experiments_root=exp_root,
            practice_studio_root=repo,
            study_id=sid_fail,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            driver_override=drv_fail,
        )
    assert drv_fail.new_renders_used == 5, "Must halt strictly after Stage 1's 5 takes!"
    assert (exp_root / sid_fail / "stage1_gate.json").is_file()
    assert not (exp_root / sid_fail / "report.md").exists()

    # --- Test B: Crash on take #7, then --resume finishes all 16 takes with persistent budget ---
    sid_ok = "run2_resume_ok"
    ledger_ok = exp_root / sid_ok / "_budget/render_budget.jsonl"
    drv_crash = _make_fake_driver(ledger_ok, max_renders=17, crash_on_call=7)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_m3_screen(
            repo_root=repo,
            experiments_root=exp_root,
            practice_studio_root=repo,
            study_id=sid_ok,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=17,
            driver_override=drv_crash,
        )
    # 6 completed + 1 failed dispatch = 7 slots charged persistently in ledger!
    assert drv_crash.new_renders_used == 7

    # Resume with a BRAND-NEW driver reading the persistent budget ledger!
    drv_resume = _make_fake_driver(ledger_ok, max_renders=17)
    assert drv_resume.new_renders_used == 7
    res = run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid_ok,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=17,
        resume=True,
        driver_override=drv_resume,
    )
    assert res["takes_completed"] == 16
    # 7 prior slots + 10 remaining takes = 17 exact slots (0 re-renders of the 6 cached takes!)
    assert res["budget_used"] == 17
    assert res["audition_total_clips"] == 10
    assert res["audition_session_revealed"] is False

    # Verify read-only --verify-only passes and leaves entire study + catalog untouched
    ver = run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid_ok,
        verify_only=True,
    )
    assert ver["verified"] is True and ver["takes_verified"] == 16

    # Verify report.md contains ZERO opaque blind clip IDs (`exp_`)!
    report_txt = (exp_root / sid_ok / "report.md").read_text(encoding="utf-8")
    pub_q = json.loads((exp_root / sid_ok / "audition/public_queue.json").read_text("utf-8"))
    for c in pub_q["clips"]:
        assert c["clip_id"] not in report_txt, "report.md MUST NOT contain blind audition clip IDs!"


def test_m3_blind_audition_full_session_lock_reload_and_lufs_matching(tmp_path: Path) -> None:
    """Verify full-session blind lock on 127.0.0.1 HTTP server, 409 before 10/10 rated,
    partial-completion reload persistence across catalog rebuild, -21 LUFS / <= -1 dBTP matching,
    and clean unlock + repeat consistency after all 10 clips are rated.
    """
    repo = tmp_path / "repo"
    exp_root = repo / "data/eval/experiments"
    sid = "run2_audition_test"
    sdir = exp_root / sid
    (sdir / "fixtures/stems").mkdir(parents=True)
    gtr = synth_4bar_a_dorian_guitar(bpm=120.0, bars=4, seed=900)
    sf.write(str(sdir / "fixtures/stems/guitar.wav"), gtr, SR, subtype="FLOAT", format="WAV")

    # Create 16 synthetic 29 s WAVs + fake block_summary
    anchor = {
        "recording_group_id": "2026-04-10::big modern",
        "slice_relpath": "a",
        "song": "Big Modern",
        "codes_12": [634, 805, 809, 565] + [0] * 8,
        "effective_k4": [634, 805, 809, 565],
    }
    contrast_b = {
        "candidate_id": "B3",
        "recording_group_id": "2023-06-30::jive i",
        "slice_relpath": "b",
        "song": "Jive I",
        "codes_12": [140, 245, 277, 124] + [0] * 8,
        "effective_k4": [140, 245, 277, 124],
    }
    plan = build_run2_trial_plan(
        study_id=sid,
        anchor=anchor,
        contrast_b=contrast_b,
        reserve_c=None,
        bundle_fixture_relpath="f.json",
        model_name="m",
    )
    att_by_trial: dict[str, str] = {}
    fps: dict[str, dict[str, Any]] = {}
    ys: dict[str, dict[str, Any]] = {}
    pcm_ref = _synth_groove_29s(num_frames=724, phase_sec=0.24, amp=0.18)
    for i, tr in enumerate(plan):
        tid = tr["trial_id"]
        bid = tr["block_id"]
        arm = tr["arm"]
        seed = tr["seed"]
        att_by_trial[tid] = f"{tid}__attempt_1"
        wp = sdir / "mlx_renders" / bid / arm / f"{seed}_{bid}_{arm}.wav"
        wp.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wp), pcm_ref, SR, subtype="PCM_16", format="WAV")
        fps[tid] = {
            "bars": [],
            "clip_summary": {
                "num_available_bars": 14,
                "num_complete_bars": 14,
                "rms_dbfs": -20.0,
                "integrated_lufs": -19.0,
            },
            "health": {"drone_or_squeal_flag": False, "overload_peak_ge_0dbfs": False},
        }
        # Give block anchor_A__seed_42 the largest interaction
        bump = 0.04 if (arm == "drums12_in06" and bid == "anchor_A__seed_42") else 0.005 * (i % 4)
        y_val = 0.05 + bump
        ys[tid] = {
            "available": True,
            "y": y_val,
            "unavailable_reason": None,
            "reference_plan": {"rule": "causal_safe_fallback_bars_4_5_6", "pairs": [(12, 4)]},
            "pair_distances": [y_val],
        }

    bs = compute_run2_block_statistics(plan=plan, fps_by_trial=fps, y_by_trial=ys)
    atomic_write_json(sdir / "block_summary.json", bs)
    clocks = {b: {"phase_sec": 0.24} for b in bs["blocks"]}
    meta = prepare_blind_audition_queue(
        study_dir=sdir,
        study_id=sid,
        plan=plan,
        attempt_id_by_trial=att_by_trial,
        block_summary=bs,
        block_clocks=clocks,
        repo_root=repo,
    )
    assert meta["total_clips"] == 10 and meta["hidden_repeats_count"] == 2

    # Verify loudness_match_48k hits -21 LUFS and respects -1 dBTP ceiling
    matched, lm = loudness_match_48k(pcm_ref, target_lufs=-21.0, true_peak_ceiling_dbtp=-1.0)
    assert abs(integrated_lufs_48k(matched) - (-21.0)) < 0.25 or lm["ceiling_limited"]
    assert true_peak_dbfs_48k(matched) <= -0.95

    # Exercise exact HTTP router in-process (socket-free so tests run in any sandbox!)
    app = BlindAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)

    # 1. GET /api/queue leaks ZERO arm/prompt/seed/repeat/metric labels while locked!
    code, hdrs, raw_b = app.handle_http_request("GET", "/api/queue")
    assert code == 200 and hdrs["Cache-Control"] == "no-store"
    q_raw = raw_b.decode("utf-8")
    q0 = json.loads(q_raw)
    assert q0["session_revealed"] is False and q0["rated_count"] == 0
    forbidden_terms = (
        "drums0_in12",
        "drums12_in06",
        "Big Modern",
        "Jive I",
        "is_hidden_repeat",
        "revealed_identity",
    )
    for forbidden in forbidden_terms:
        assert forbidden not in q_raw, f"Blind leak found in /api/queue: {forbidden}"

    # 2. Audio endpoint returns valid 48 kHz stereo PCM16 WAV across all 3 views
    first_cid = q0["clips"][0]["clip_id"]
    for view in ("release", "full", "with_guitar"):
        a_code, a_hdrs, wav_bytes = app.handle_http_request(
            "GET", f"/api/audio/{first_cid}?view={view}"
        )
        assert a_code == 200 and a_hdrs["Content-Type"] == "audio/wav"
        assert first_cid in a_hdrs["Content-Disposition"]
        arr, sr_got = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        assert sr_got == SR and arr.shape[1] == 2 and arr.shape[0] > SR
        assert true_peak_dbfs_48k(arr) <= -0.9

    # 3. Reveal MUST return 409 Conflict at 0/10 rated
    rev_code, _rh, _rb = app.handle_http_request("POST", "/api/reveal_session", b"{}")
    assert rev_code == 409

    # 4. Rate 9 of 10 clips -> still 409 Conflict, and reload + catalog rebuild keeps lock!
    for c in q0["clips"][:9]:
        body = json.dumps(
            {
                "clip_id": c["clip_id"],
                "pocket_verdict": "clear_new_pocket",
                "persistence_verdict": "sustained",
                "musical_rating": "prefer",
                "artifacts_flag": "none",
            }
        ).encode("utf-8")
        r_code, _rh, r_raw = app.handle_http_request("POST", "/api/rate", body)
        assert r_code == 200
        q_mid = json.loads(r_raw.decode("utf-8"))
        assert q_mid["session_revealed"] is False

    rev_code2, _rh2, _rb2 = app.handle_http_request("POST", "/api/reveal_session", b"{}")
    assert rev_code2 == 409

    # Simulate restart + full catalog rebuild mid-session -> 9 ratings persist, lock stays!
    ExperimentCatalog(exp_root, repo_root=repo).rebuild_from_disk()
    app_reloaded = BlindAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)
    q_reloaded = app_reloaded.get_queue_payload()
    assert q_reloaded["rated_count"] == 9 and q_reloaded["session_revealed"] is False
    assert "revealed_identity" not in json.dumps(q_reloaded)

    # 5. Rate 10th clip, then POST /api/reveal_session -> 200 OK with identities & repeats!
    last_cid = q0["clips"][9]["clip_id"]
    last_body = json.dumps(
        {"clip_id": last_cid, "pocket_verdict": "clear_new_pocket"}
    ).encode("utf-8")
    r_code10, _rh10, r_raw10 = app_reloaded.handle_http_request("POST", "/api/rate", last_body)
    assert r_code10 == 200
    q_ready = json.loads(r_raw10.decode("utf-8"))
    assert q_ready["rated_count"] == 10 and q_ready["can_reveal"] is True
    assert q_ready["session_revealed"] is False  # Still locked until explicit reveal!

    rev_ok, _rhok, rev_raw = app_reloaded.handle_http_request("POST", "/api/reveal_session", b"{}")
    assert rev_ok == 200
    q_rev = json.loads(rev_raw.decode("utf-8"))
    assert q_rev["session_revealed"] is True
    assert len(q_rev["repeat_consistency"]) == 2
    assert all(rc["pocket_agreement"] is True for rc in q_rev["repeat_consistency"])
    assert all("revealed_identity" in c for c in q_rev["clips"])

    # After reveal + catalog rebuild, revealed state persists cleanly!
    ExperimentCatalog(exp_root, repo_root=repo).rebuild_from_disk()
    app_after = BlindAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)
    assert app_after.get_queue_payload()["session_revealed"] is True

    # Verify render_audition_view_wav_bytes directly on release view
    sample_wav = (
        sdir / "mlx_renders/anchor_A__seed_42/drums0_in12/42_anchor_A__seed_42_drums0_in12.wav"
    )
    wav_rel, meta_rel = render_audition_view_wav_bytes(
        band_wav_path=sample_wav,
        guitar_loop_wav_path=sdir / "fixtures/stems/guitar.wav",
        phase_sec=0.24,
        view="release",
    )
    assert len(wav_rel) > 44 and meta_rel["view"] == "release"
    assert meta_rel["out_true_peak_dbtp"] <= -0.95


def _install_fake_drive_and_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Install reusable CPU-only Drive & MLX driver factory for M3 remediation tests."""
    from tests.test_experiments_m1 import _encode_drive_f32_wav

    monkeypatch.setattr("mrt3_goose.experiments.run2._drive_git_commit", lambda _p: "00dd70f")
    monkeypatch.setattr("mrt3_goose.experiments.run2._git_head", lambda _p: "17df7cf")

    def _fake_run_drive_scenario(
        *,
        practice_studio_root: Path,
        scenario_path: Path,
        fixtures_dir: Path,
        evidence_dir: Path,
        drive_home: Path,
        params: dict[str, Any] | None = None,
        keep_audio: bool = True,
        skip_build: bool = True,
    ) -> None:
        import hashlib

        from mrt3_goose.experiments.bundle import PRIMARY_SEGMENTS
        from mrt3_goose.experiments.drive_bridge import reconstruct_expected_model_send
        from mrt3_goose.experiments.schema import sha256_bytes

        g_loop, _ = sf.read(
            str(fixtures_dir / "stems/guitar.wav"), dtype="float32", always_2d=True
        )
        p_loop, _ = sf.read(str(fixtures_dir / "stems/pad.wav"), dtype="float32", always_2d=True)
        d_loop, _ = sf.read(
            str(fixtures_dir / "stems/drums.wav"), dtype="float32", always_2d=True
        )
        scen = json.loads(scenario_path.read_text(encoding="utf-8"))
        is_duck = "duck" in str(scen["name"]).lower()
        mod, mon = reconstruct_expected_model_send(
            guitar_loop=g_loop,
            pad_loop=p_loop,
            drums_loop=d_loop,
            total_frames=RUN_TOTAL_FRAMES,
            duck_press_frame=(768_000 if is_duck else None),
            duck_release_frame=(1_008_000 if is_duck else None),
            duck_depth_db=-12.0,
        )
        caps_spec = list(PRIMARY_SEGMENTS) if is_duck else [("full_29s", RUN_TOTAL_FRAMES)]
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "audio").mkdir(exist_ok=True)

        fix_p = fixtures_dir / "run2.bundle.json"
        fix_sha = sha256_file(fix_p)
        state_b = {
            "mixer.output.armed": False,
            "mixer.monitor.armed": False,
            "mixer.master.overloadLatched": False,
            "mixer.monitor.overloadLatched": False,
            "mixer.clock.frames": 0,
            "mixer.space.held": False,
            "mixer.space.currentOffsetDb": 0.0,
        }
        state_a = {**state_b, "mixer.clock.frames": RUN_TOTAL_FRAMES}
        (evidence_dir / "state-before.json").write_text(json.dumps(state_b), encoding="utf-8")
        (evidence_dir / "state-after.json").write_text(json.dumps(state_a), encoding="utf-8")

        def _ch(arr: np.ndarray, c: int) -> str:
            return hashlib.sha256(
                np.ascontiguousarray(arr[:, c], dtype="<f4").tobytes()
            ).hexdigest()

        steps: list[dict[str, Any]] = []
        captures: dict[str, Any] = {}
        wav_arts: list[dict[str, Any]] = []
        ns = 10
        cur_f = 0
        run_id = f"fake_{scen['name']}"
        cap_idx = 0
        press_op_id = ""
        for block, field in (("SETUP", "setup"), ("STEPS", "steps"), ("CLEANUP", "finally")):
            for idx, raw in enumerate(scen.get(field) or [], 1):
                cmd = dict(raw)
                cmd.setdefault("id", f"{block.lower()}-{idx}")
                op_id = f"op_{block}_{idx}"
                op = cmd["op"]
                ev: dict[str, Any] = {
                    "instanceId": "i1",
                    "runId": run_id,
                    "clientId": "c1",
                    "operationId": op_id,
                    "block": block,
                    "step": cmd["id"],
                    "op": op,
                    "command": cmd,
                    "ok": True,
                    "startNanos": ns,
                    "endNanos": ns + 2,
                    "startFrame": cur_f,
                    "endFrame": cur_f,
                    "fixtureGeneration": 1,
                }
                if op == "setup.fixture":
                    ev["detail"] = {"fixture": "run2.bundle", "sha256": fix_sha, "generation": 1}
                elif op == "measure.capture":
                    cname, nf = caps_spec[cap_idx]
                    cap_idx += 1
                    m_seg = mod[cur_f : cur_f + nf]
                    mon_seg = mon[cur_f : cur_f + nf]
                    mb = _encode_drive_f32_wav(m_seg)
                    monb = _encode_drive_f32_wav(mon_seg)
                    (evidence_dir / f"audio/{cname}.model.wav").write_bytes(mb)
                    (evidence_dir / f"audio/{cname}.monitor.wav").write_bytes(monb)
                    cid = f"cid_{cname}"
                    taps = {
                        "model.left": {"pcmSha256": _ch(m_seg, 0)},
                        "model.right": {"pcmSha256": _ch(m_seg, 1)},
                        "monitor.left": {"pcmSha256": _ch(mon_seg, 0)},
                        "monitor.right": {"pcmSha256": _ch(mon_seg, 1)},
                    }
                    ev["detail"] = {
                        "startFrame": cur_f,
                        "frames": nf,
                        "capture": cname,
                        "captureId": cid,
                    }
                    ev["endFrame"] = cur_f + nf
                    captures[cname] = {
                        "id": cid,
                        "operationId": op_id,
                        "sampleRate": SR,
                        "startFrame": cur_f,
                        "frames": nf,
                        "fixtureGeneration": 1,
                        "taps": taps,
                    }
                    wav_arts.extend(
                        [
                            {
                                "id": f"am_{cname}",
                                "path": f"audio/{cname}.model.wav",
                                "bytes": len(mb),
                                "sha256": sha256_bytes(mb),
                                "capture": cname,
                                "tap": "model",
                                "captureId": cid,
                                "operationId": op_id,
                                "fixtureGeneration": 1,
                                "startFrame": cur_f,
                                "frames": nf,
                            },
                            {
                                "id": f"amon_{cname}",
                                "path": f"audio/{cname}.monitor.wav",
                                "bytes": len(monb),
                                "sha256": sha256_bytes(monb),
                                "capture": cname,
                                "tap": "monitor",
                                "captureId": cid,
                                "operationId": op_id,
                                "fixtureGeneration": 1,
                                "startFrame": cur_f,
                                "frames": nf,
                            },
                        ]
                    )
                    cur_f += nf
                elif op == "ui.press":
                    press_op_id = op_id
                    ev["hold"] = {"id": "h1", "target": cmd["target"], "state": "HELD"}
                elif op == "ui.release":
                    ev["hold"] = "h1"
                    ev["pressOperationId"] = press_op_id
                    ev["cleanup"] = "released"
                elif op == "assert.state":
                    ev["stages"] = {"verified": True}
                    ev["detail"] = {
                        "ok": True,
                        "path": cmd["path"],
                        "expected": cmd["equals"],
                        "actual": cmd["equals"],
                    }
                elif op == "ui.releaseOwnedHolds":
                    ev["phase"] = "cleanup"
                    ev["detail"] = {"released": []}
                    ev["stages"] = {"accepted": True, "dispatched": {"releases": 0}}
                ns += 5
                steps.append(ev)

        sb = ("\n".join(json.dumps(s) for s in steps) + "\n").encode("utf-8")
        (evidence_dir / "steps.jsonl").write_bytes(sb)
        arts = [
            {"id": "a_s", "path": "steps.jsonl", "bytes": len(sb), "sha256": sha256_bytes(sb)},
            {
                "id": "a_sb",
                "path": "state-before.json",
                "bytes": (evidence_dir / "state-before.json").stat().st_size,
                "sha256": sha256_file(evidence_dir / "state-before.json"),
            },
            {
                "id": "a_sa",
                "path": "state-after.json",
                "bytes": (evidence_dir / "state-after.json").stat().st_size,
                "sha256": sha256_file(evidence_dir / "state-after.json"),
            },
            *wav_arts,
        ]
        manifest = {
            "result": "passed",
            "actor": "scenario",
            "params": {},
            "mode": "sim",
            "audio": "simulated",
            "hardware": "none",
            "screenshotPolicy": "omitted",
            "startingFixtureGeneration": 0,
            "clock": {"mode": "drive", "sampleRate": SR, "endFrame": RUN_TOTAL_FRAMES},
            "build": {"gitCommit": "00dd70f"},
            "instanceId": "i1",
            "runId": run_id,
            "clientId": "c1",
            "scenario": {"name": scen["name"], "sha256": sha256_file(scenario_path)},
            "fixtures": {"run2.bundle": fix_sha},
            "captures": captures,
            "artifacts": arts,
        }
        (evidence_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr("mrt3_goose.experiments.run2.run_drive_scenario", _fake_run_drive_scenario)

    def _make_driver(
        ledger: Path,
        *,
        max_renders: int = 16,
        crash_on_call: int | None = None,
        interrupt_on_call: int | None = None,
        silent_on_call: int | None = None,
        code_snapshot: str = "snap1",
        model_digest: str = "w1",
    ) -> OfflineMlxDriver:
        class _FakeRunner:
            def __init__(self) -> None:
                self.calls = 0

            def render_batch1(
                self,
                *,
                guitar_tokens: np.ndarray,
                style: list[int],
                cfg_scales_per_frame: list[dict[str, float]],
                seed: int,
                out_wav_path: Path,
                out_q0_path: Path,
                out_all_tokens_path: Path,
                **_kw: Any,
            ) -> tuple[np.ndarray, np.ndarray, bool, float]:
                self.calls += 1
                if interrupt_on_call is not None and self.calls == interrupt_on_call:
                    raise KeyboardInterrupt("simulated KeyboardInterrupt mid-render")
                if crash_on_call is not None and self.calls == crash_on_call:
                    raise RuntimeError("simulated mid-run crash")
                n_f = int(guitar_tokens.shape[0])
                is_duck = bool(int(guitar_tokens[401, 0]) != 10)
                is_dip = bool(float(cfg_scales_per_frame[400]["audio"]) < 1.0)
                shift_ms = (25.0 if is_duck else 0.0) + (15.0 if is_dip else 0.0)
                if silent_on_call is not None and self.calls == silent_on_call:
                    pcm = np.zeros((n_f * FRAME_HOP_SAMPLES, 2), dtype=np.float32)
                else:
                    pcm = _synth_groove_29s(
                        num_frames=n_f,
                        phase_sec=0.24,
                        post_shift_ms=shift_ms,
                        seed=seed + style[0],
                    )
                sf.write(str(out_wav_path), pcm, SR, subtype="PCM_16", format="WAV")
                rng = np.random.default_rng(seed + style[0])
                codes = rng.integers(0, 500, size=(n_f, 12), dtype=np.int32)
                if is_dip:
                    codes[400:, :] = (codes[400:, :] + 17) % 1024
                if is_duck:
                    codes[401:, :] = (codes[401:, :] + 31) % 1024
                q0 = codes[:, 0].copy()
                np.save(out_q0_path, q0)
                np.save(out_all_tokens_path, codes)
                return pcm, q0, False, 0.01

        drv = OfflineMlxDriver(
            mlxfn_name="fake_m3_model",
            max_new_renders=max_renders,
            budget_ledger_path=ledger,
        )
        drv._runner = _FakeRunner()
        drv._digests = {
            "mlxfn_name": "fake_m3_model",
            "priming_policy": "zero_initial_state_step_encoder_1frame_discard",
            "model_files_sha256": {
                "fake_m3_model.mlxfn": model_digest,
                "fake_m3_model_state.safetensors": "s1",
            },
            "spectrostream_files_sha256": {"ss.mlxfn": "ss1"},
            "musiccoca_files_sha256": {"mc.tflite": "mc1"},
            "mrt3_goose_git_commit": "17df7cf",
            "code_snapshot_sha256": code_snapshot,
        }

        def _fake_encode(clip_key: str, _pcm_48k: np.ndarray) -> np.ndarray:
            toks = np.full((724, 8), 10, dtype=np.int32)
            if "d_" in clip_key:
                toks[401:550, 0] = 99
            return toks

        drv.encode_model_send = _fake_encode  # type: ignore[method-assign]
        return drv

    return _make_driver


def _build_synthetic_audition_study(tmp_path: Path, sid: str = "run2_aud_f1") -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    exp_root = repo / "data/eval/experiments"
    sdir = exp_root / sid
    (sdir / "fixtures/stems").mkdir(parents=True)
    gtr = synth_4bar_a_dorian_guitar(bpm=120.0, bars=4, seed=900)
    sf.write(str(sdir / "fixtures/stems/guitar.wav"), gtr, SR, subtype="FLOAT", format="WAV")
    anchor = {
        "recording_group_id": "2026-04-10::big modern",
        "slice_relpath": "a",
        "song": "Big Modern",
        "codes_12": [634, 805, 809, 565] + [0] * 8,
        "effective_k4": [634, 805, 809, 565],
    }
    contrast_b = {
        "candidate_id": "B3",
        "recording_group_id": "2023-06-30::jive i",
        "slice_relpath": "b",
        "song": "Jive I",
        "codes_12": [140, 245, 277, 124] + [0] * 8,
        "effective_k4": [140, 245, 277, 124],
    }
    plan = build_run2_trial_plan(
        study_id=sid,
        anchor=anchor,
        contrast_b=contrast_b,
        reserve_c=None,
        bundle_fixture_relpath="f.json",
        model_name="m",
    )
    pcm_ref = _synth_groove_29s(num_frames=724, phase_sec=0.24, amp=0.18)
    att_by_trial: dict[str, str] = {}
    fps: dict[str, dict[str, Any]] = {}
    ys: dict[str, dict[str, Any]] = {}
    for i, tr in enumerate(plan):
        tid = tr["trial_id"]
        bid = tr["block_id"]
        arm = tr["arm"]
        seed = tr["seed"]
        att_by_trial[tid] = f"{tid}__attempt_1"
        wp = sdir / "mlx_renders" / bid / arm / f"{seed}_{bid}_{arm}.wav"
        wp.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wp), pcm_ref, SR, subtype="PCM_16", format="WAV")
        fps[tid] = {
            "bars": [],
            "clip_summary": {
                "num_available_bars": 14,
                "num_complete_bars": 14,
                "rms_dbfs": -20.0,
                "integrated_lufs": -19.0,
            },
            "health": {"drone_or_squeal_flag": False, "overload_peak_ge_0dbfs": False},
        }
        bump = 0.04 if (arm == "drums12_in06" and bid == "anchor_A__seed_42") else 0.005 * (i % 4)
        y_val = 0.05 + bump
        ys[tid] = {
            "available": True,
            "y": y_val,
            "unavailable_reason": None,
            "reference_plan": {"rule": "causal_safe_fallback_bars_4_5_6", "pairs": [(12, 4)]},
            "pair_distances": [y_val],
        }
    bs = compute_run2_block_statistics(plan=plan, fps_by_trial=fps, y_by_trial=ys)
    atomic_write_json(sdir / "block_summary.json", bs)
    prepare_blind_audition_queue(
        study_dir=sdir,
        study_id=sid,
        plan=plan,
        attempt_id_by_trial=att_by_trial,
        block_summary=bs,
        block_clocks={b: {"phase_sec": 0.24} for b in bs["blocks"]},
        repo_root=repo,
    )
    return repo, exp_root


def test_m3_finding1_post_reveal_vote_freeze_recovery_and_repeat_consistency(
    tmp_path: Path,
) -> None:
    """Codex M3 Finding #1 regression:
    - Post-reveal POST /api/rate (incl. stale tab) returns 409 and leaves log/votes/repeats intact.
    - Post-reveal /api/informed_note keeps informed commentary separate from blind votes.
    - Historical JSONL with an event appended after first session_reveal derives frozen verdicts
      strictly from the last pre-reveal votes WITHOUT rewriting the listener log.
    - Missing persistence_verdict responses MUST NOT count as repeat agreement.
    - Concurrent save vs reveal is serialized cleanly; UI disables saving on reveal & has
      explicit 'uncertain' pocket choice and error handling without advancing clip index.
    """
    sid = "run2_aud_f1"
    repo, exp_root = _build_synthetic_audition_study(tmp_path, sid=sid)
    app = BlindAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)

    # Check UI contract (uncertain option, revealed freeze, failed-save guard, context label)
    st_h, _, raw_h = app.handle_http_request("GET", "/")
    html = raw_h.decode("utf-8")
    assert st_h == 200
    assert '<option value="uncertain">' in html
    assert "Context Only" in html
    assert "if (!res.ok)" in html
    assert "['pocket', 'persist', 'musical', 'artifacts', 'notes', 'saveBtn']" in html

    # Informed note BEFORE reveal -> 409
    st_pre_inf, _, _ = app.handle_http_request(
        "POST", "/api/informed_note", json.dumps({"notes": "too early"}).encode("utf-8")
    )
    assert st_pre_inf == 409

    # Rate all 10 clips — omit persistence_verdict on ALL clips so we verify missing != agreement!
    q0 = app.get_queue_payload()
    cids = [c["clip_id"] for c in q0["clips"]]
    for cid in cids:
        code, _, _ = app.handle_http_request(
            "POST",
            "/api/rate",
            json.dumps(
                {
                    "clip_id": cid,
                    "pocket_verdict": "clear_new_pocket",
                    "persistence_verdict": "",
                    "musical_rating": "prefer",
                }
            ).encode("utf-8"),
        )
        assert code == 200

    # Concurrent stale-tab save vs reveal serialization
    results: dict[str, int] = {}

    def _do_reveal() -> None:
        c, _, _ = app.handle_http_request("POST", "/api/reveal_session", b"{}")
        results["reveal"] = c

    def _do_late_rate() -> None:
        c, _, _ = app.handle_http_request(
            "POST",
            "/api/rate",
            json.dumps({"clip_id": cids[0], "pocket_verdict": "uncertain"}).encode("utf-8"),
        )
        results["late_rate"] = c

    t1 = threading.Thread(target=_do_reveal)
    t2 = threading.Thread(target=_do_late_rate)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert results["reveal"] == 200
    assert results["late_rate"] in (200, 409)

    # Snapshot exact pre-reveal frozen verdicts and log bytes
    log_path = exp_root / "judgments" / f"{sid}.judgments.jsonl"
    log_bytes_at_reveal = log_path.read_bytes()
    q_rev = app.get_queue_payload()
    assert q_rev["session_revealed"] is True and q_rev["blind_votes_frozen"] is True
    frozen_pockets = {c["clip_id"]: c["rating"]["pocket_verdict"] for c in q_rev["clips"]}
    frozen_repeats = q_rev["repeat_consistency"]
    assert len(frozen_repeats) == 2
    # Missing persistence responses MUST NOT count as agreement!
    assert all(rc["persistence_evaluable"] is False for rc in frozen_repeats)
    assert all(rc["persistence_agreement"] is False for rc in frozen_repeats)

    # Stale tab POST /api/rate AFTER reveal -> MUST return 409 and NOT modify log or votes!
    stale_app = BlindAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)
    st_post, _, body_post = stale_app.handle_http_request(
        "POST",
        "/api/rate",
        json.dumps({"clip_id": cids[0], "pocket_verdict": "degraded"}).encode("utf-8"),
    )
    assert st_post == 409
    assert json.loads(body_post.decode("utf-8"))["error"] == "session_already_revealed"
    assert log_path.read_bytes() == log_bytes_at_reveal

    # Direct catalog.record_judgment after reveal MUST also raise SessionRevealedError!
    with pytest.raises(SessionRevealedError):
        ExperimentCatalog(exp_root, repo_root=repo).record_judgment(
            study_id=sid, clip_id=cids[0], pocket_verdict="degraded"
        )
    assert log_path.read_bytes() == log_bytes_at_reveal

    # Separate post-reveal informed commentary -> 200, blind votes & repeat agreement untouched!
    st_inf, _, raw_inf = stale_app.handle_http_request(
        "POST",
        "/api/informed_note",
        json.dumps({"clip_id": cids[0], "notes": "Post-reveal observation only"}).encode("utf-8"),
    )
    assert st_inf == 200
    q_inf = json.loads(raw_inf.decode("utf-8"))
    assert {c["clip_id"]: c["rating"]["pocket_verdict"] for c in q_inf["clips"]} == frozen_pockets
    assert q_inf["repeat_consistency"] == frozen_repeats
    assert len(q_inf["informed_notes"]) == 1

    # Simulate historical pre-fix log containing a post-reveal judgment event appended AFTER reveal
    legacy_post_ev = {
        "schema": "mrt3.experiment.judgment.v1",
        "event_type": "judgment",
        "judgment_id": f"{sid}::{cids[0]}",
        "study_id": sid,
        "clip_id": cids[0],
        "pocket_verdict": "degraded",
        "persistence_verdict": "none",
        "musical_rating": "reject",
        "notes": "legacy post-reveal edit",
        "timestamp": 9999999999.0,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(legacy_post_ev) + "\n")
    tampered_log_bytes = log_path.read_bytes()

    # Rebuild catalog & reload player -> derives original pre-reveal verdicts WITHOUT rewriting log!
    ExperimentCatalog(exp_root, repo_root=repo).rebuild_from_disk()
    assert log_path.read_bytes() == tampered_log_bytes, "Listener log must never be rewritten!"
    reloaded = BlindAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)
    q_after = reloaded.get_queue_payload()
    assert {c["clip_id"]: c["rating"]["pocket_verdict"] for c in q_after["clips"]} == frozen_pockets
    assert q_after["repeat_consistency"] == frozen_repeats
    assert any(n["event_type"] == "post_reveal_judgment_ignored" for n in q_after["informed_notes"])


def test_m3_finding2_verifier_rejects_all_corruptions_and_missing_guitar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Finding #2 regression:
    Verify `verify_published_run2_study` rejects EVERY independent corruption tested by Codex
    (16 duplicate trial copies, empty budget ledger, `{}` fingerprint, `{}` block_summary,
    `{}` public_queue, `{}` blind_key, tampered shared prefix, missing guitar fixture) without
    printing blind key mappings, AND `render_audition_view_wav_bytes(view='with_guitar')` fails
    loudly when the guitar fixture is missing.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_verify_base"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        driver_override=drv,
    )
    ok = verify_published_run2_study(study_id=sid, repo_root=repo, experiments_root=exp_root)
    assert (
        ok["verified"] is True
        and ok["takes_verified"] == 16
        and ok["shared_prefixes_verified"] == 12
    )

    def _clone_env(name: str) -> tuple[Path, Path, Path]:
        dst_repo = tmp_path / f"clone_{name}"
        shutil.copytree(repo, dst_repo)
        dst_exp = dst_repo / "data/eval/experiments"
        return dst_repo, dst_exp, dst_exp / sid

    # 1. Replace all 16 trial rows with 16 copies of row 1
    r1, e1, s1 = _clone_env("dup_trials")
    first_line = (s1 / "trials.jsonl").read_text(encoding="utf-8").splitlines()[0]
    (s1 / "trials.jsonl").write_text("\n".join([first_line] * 16) + "\n", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError, KeyError)):
        verify_published_run2_study(study_id=sid, repo_root=r1, experiments_root=e1)

    # 2. Empty budget ledger
    r2, e2, s2 = _clone_env("empty_budget")
    (s2 / "_budget/render_budget.jsonl").write_text("", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)):
        verify_published_run2_study(study_id=sid, repo_root=r2, experiments_root=e2)

    # 3. Replace a saved fingerprint with {}
    r3, e3, s3 = _clone_env("empty_fp")
    fp_path = sorted((s3 / "attempts").rglob("features/v1.0.1.json"))[0]
    fp_path.write_text("{}", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError, KeyError)):
        verify_published_run2_study(study_id=sid, repo_root=r3, experiments_root=e3)

    # 4. Replace block_summary.json with {}
    r4, e4, s4 = _clone_env("empty_bs")
    (s4 / "block_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError, KeyError)):
        verify_published_run2_study(study_id=sid, repo_root=r4, experiments_root=e4)

    # 5. Replace audition/public_queue.json with {}
    r5, e5, s5 = _clone_env("empty_pq")
    (s5 / "audition/public_queue.json").write_text("{}", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)) as exc5:
        verify_published_run2_study(study_id=sid, repo_root=r5, experiments_root=e5)
    assert "exp_" not in str(exc5.value)

    # 6. Replace audition/blind_key.json with {}
    r6, e6, s6 = _clone_env("empty_bk")
    (s6 / "audition/blind_key.json").write_text("{}", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)) as exc6:
        verify_published_run2_study(study_id=sid, repo_root=r6, experiments_root=e6)
    assert "exp_" not in str(exc6.value)

    # 7. Corrupt blind_key phase_sec -> rejected WITHOUT printing mappings
    r7, e7, s7 = _clone_env("bad_phase")
    bk = json.loads((s7 / "audition/blind_key.json").read_text(encoding="utf-8"))
    first_cid = next(iter(bk["clips_by_id"].keys()))
    bk["clips_by_id"][first_cid]["phase_sec"] = 0.99
    (s7 / "audition/blind_key.json").write_text(json.dumps(bk), encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)) as exc7:
        verify_published_run2_study(study_id=sid, repo_root=r7, experiments_root=e7)
    assert first_cid not in str(exc7.value) and "drums" not in str(exc7.value)

    # 8. Missing guitar fixture -> verifier rejects AND with_guitar fails loudly (no fallback!)
    r8, e8, s8 = _clone_env("missing_gtr")
    gtr_path = s8 / "fixtures/stems/guitar.wav"
    gtr_path.unlink()
    with pytest.raises((AssertionError, ValueError, FileNotFoundError)):
        verify_published_run2_study(study_id=sid, repo_root=r8, experiments_root=e8)
    sample_wav = (
        s8 / "mlx_renders/anchor_A__seed_42/drums0_in12/42_anchor_A__seed_42_drums0_in12.wav"
    )
    with pytest.raises(FileNotFoundError, match="missing guitar fixture"):
        render_audition_view_wav_bytes(
            band_wav_path=sample_wav,
            guitar_loop_wav_path=gtr_path,
            phase_sec=0.24,
            view="with_guitar",
        )


def test_m3_finding3_resume_completed_take_corruption_zero_spend_zero_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Finding #3 regression:
    Damaged cache sidecar (`{}`), missing `_input_tokens.npy`, or changed runtime digest on an
    already-completed take during `--resume` MUST stop via read-only probe with ZERO budget spent,
    ZERO runner calls, ZERO overwritten bytes, and ZERO new attempt manifests.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_f3_base"
    ledger = exp_root / sid / "_budget/render_budget.jsonl"
    drv_crash = make_driver(ledger, max_renders=17, crash_on_call=7)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_m3_screen(
            repo_root=repo,
            experiments_root=exp_root,
            practice_studio_root=repo,
            study_id=sid,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=17,
            driver_override=drv_crash,
        )
    assert drv_crash.new_renders_used == 7

    def _run_corrupted_resume(case: str) -> None:
        c_repo = tmp_path / f"f3_{case}"
        shutil.copytree(repo, c_repo)
        c_exp = c_repo / "data/eval/experiments"
        c_sdir = c_exp / sid
        c_ledger = c_sdir / "_budget/render_budget.jsonl"
        take1_dir = c_sdir / "mlx_renders/anchor_A__seed_42/drums0_in12"
        sidecar = take1_dir / "42_anchor_A__seed_42_drums0_in12.render_cache.json"
        inp_tok = take1_dir / "42_anchor_A__seed_42_drums0_in12_input_tokens.npy"

        code_snap = "snap1"
        model_dig = "w1"
        if case == "damaged_sidecar":
            sidecar.write_text("{}", encoding="utf-8")
        elif case == "missing_input_tokens":
            inp_tok.unlink()
        elif case == "runtime_model_mismatch":
            model_dig = "w_changed"
        elif case == "runtime_code_mismatch":
            code_snap = "snap_changed"

        ledger_before = c_ledger.read_bytes()
        sidecar_before = sidecar.read_bytes() if sidecar.is_file() else None
        attempts_before = sorted(
            p.relative_to(c_sdir).as_posix() for p in (c_sdir / "attempts").rglob("manifest.json")
        )

        drv_res = make_driver(
            c_ledger, max_renders=17, code_snapshot=code_snap, model_digest=model_dig
        )
        expected_exc: type[Exception] = (
            FileExistsError if case == "runtime_code_mismatch" else RuntimeError
        )
        expected_match = (
            "Published study design already exists"
            if case == "runtime_code_mismatch"
            else "failed read-only cache verification"
        )
        with pytest.raises(expected_exc, match=expected_match):
            run_m3_screen(
                repo_root=c_repo,
                experiments_root=c_exp,
                practice_studio_root=c_repo,
                study_id=sid,
                reuse_bundle_from="run1_handoff_parity_v1",
                model_name="fake_m3_model",
                max_new_renders=17,
                resume=True,
                driver_override=drv_res,
            )
        assert drv_res._runner.calls == 0, f"{case}: stub runner must NOT be called!"
        assert drv_res.new_renders_used == 7, f"{case}: budget must stay at 7!"
        assert c_ledger.read_bytes() == ledger_before, f"{case}: ledger bytes mutated!"
        if sidecar_before is not None:
            assert sidecar.read_bytes() == sidecar_before, f"{case}: sidecar was overwritten!"
        attempts_after = sorted(
            p.relative_to(c_sdir).as_posix() for p in (c_sdir / "attempts").rglob("manifest.json")
        )
        assert attempts_after == attempts_before, f"{case}: attempt history changed!"

    for case_name in (
        "damaged_sidecar",
        "missing_input_tokens",
        "runtime_model_mismatch",
        "runtime_code_mismatch",
    ):
        _run_corrupted_resume(case_name)


def test_m3_finding4_restartable_publication_across_all_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Finding #4 regression:
    Interrupting publication after EVERY boundary (after block_summary.json, after immutable
    run2_paired_block_summary comparison even with legacy wall-clock timings, after audition
    queue prep, and after report.md before unlinking _in_progress.json) resumes cleanly with
    ZERO extra renders, matching summary/comparison, and passing verify_published_run2_study.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_f4_base"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        driver_override=drv,
    )

    def _simulate_boundary_and_resume(boundary: str) -> None:
        b_repo = tmp_path / f"f4_{boundary}"
        shutil.copytree(repo, b_repo)
        b_exp = b_repo / "data/eval/experiments"
        b_sdir = b_exp / sid
        atomic_write_json(b_sdir / "_in_progress.json", {"study_id": sid, "status": "in_progress"})
        cmp_p = b_sdir / "comparisons/v1.0.1/run2_paired_block_summary.json"

        if boundary == "after_block_summary":
            cmp_p.unlink()
            shutil.rmtree(b_sdir / "audition")
            (b_sdir / "report.md").unlink()
        elif boundary == "after_comparison_with_timings":
            # Exact Codex repro: comparison frozen with wall-clock stage_timings_sec, crashed
            # right before queue preparation!
            doc = json.loads(cmp_p.read_text(encoding="utf-8"))
            doc["payload"]["stage_timings_sec"] = {"total_sec": 123.45}
            cmp_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            (b_sdir / "block_summary.json").write_text(
                json.dumps(doc["payload"], indent=2), encoding="utf-8"
            )
            shutil.rmtree(b_sdir / "audition")
            (b_sdir / "report.md").unlink()
        elif boundary == "after_audition":
            (b_sdir / "report.md").unlink()
        elif boundary == "after_report_before_marker_unlink":
            pass

        ExperimentCatalog(b_exp, repo_root=b_repo).rebuild_from_disk()
        drv_res = make_driver(b_sdir / "_budget/render_budget.jsonl", max_renders=16)
        res = run_m3_screen(
            repo_root=b_repo,
            experiments_root=b_exp,
            practice_studio_root=b_repo,
            study_id=sid,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            resume=True,
            driver_override=drv_res,
        )
        assert res["takes_completed"] == 16 and res["budget_used"] == 16
        assert drv_res._runner.calls == 0
        bs_disk = json.loads((b_sdir / "block_summary.json").read_text(encoding="utf-8"))
        cmp_disk = json.loads(cmp_p.read_text(encoding="utf-8"))["payload"]
        assert bs_disk == cmp_disk
        ver = verify_published_run2_study(study_id=sid, repo_root=b_repo, experiments_root=b_exp)
        assert ver["verified"] is True

    for bname in (
        "after_block_summary",
        "after_comparison_with_timings",
        "after_audition",
        "after_report_before_marker_unlink",
    ):
        _simulate_boundary_and_resume(bname)


def test_m3_finding5_and_6_during_duck_loop_pairs_and_paired_prompt_sensitivity() -> None:
    """Codex M3 Findings #5 & #6 regressions:
    - Perfectly repeating 4-bar loop with 1 distinct rhythmic slot per bar yields during-duck
      matched pairs (9->5, 10->6, 11->7) with 0.0 cosine distance (not 1.0 from mismatched refs!),
      and explicitly separates fitted bar window from exact [16, 21) / [21, 22) intervals.
    - Prompt sensitivity reports per-seed paired interaction diffs Interaction(B)-Interaction(A)
      in both compute_run2_block_statistics and render_run2_report_md.
    """
    # Build 29 s perfectly repeating 4-bar loop where each bar mod 4 occupies disjoint 16th slots:
    # Bar 1 -> slots (0, 2); Bar 2 -> (4, 6); Bar 3 -> (8, 10); Bar 4 -> (12, 14)
    n_samples = 724 * FRAME_HOP_SAMPLES
    pcm = np.zeros((n_samples, 2), dtype=np.float32)
    tt_all = np.arange(n_samples, dtype=np.float64) / float(SR)
    bed = (0.04 * np.sin(2.0 * np.pi * 110.0 * tt_all)).astype(np.float32)
    pcm[:, 0] += bed
    pcm[:, 1] += bed
    bar_sec = 2.0
    slot_sec = bar_sec / 16.0
    phase_sec = 0.0
    dur = int(0.06 * SR)
    tt = np.arange(dur, dtype=np.float64) / float(SR)
    pulse = (0.55 * np.sin(2.0 * np.pi * 880.0 * tt) * np.exp(-tt / 0.015)).astype(np.float32)
    for bar_idx in range(14):
        base_slot = (bar_idx % 4) * 4
        for slot in (base_slot, base_slot + 2):
            t_hit = phase_sec + bar_idx * bar_sec + slot * slot_sec + 0.02
            i0 = int(round(t_hit * SR))
            if 0 <= i0 < n_samples - dur:
                pcm[i0 : i0 + dur, 0] += pulse
                pcm[i0 : i0 + dur, 1] += pulse
    fp = extract_fingerprint_v1(
        pcm,
        bpm=120.0,
        beats_per_bar=4,
        phase_sec=phase_sec,
        chord_schedule=["Am7", "Am7", "D9", "D9"],
    )
    # Confirm old mismatched pair (bar 9 vs bar 4) had orthogonal patterns (~1.0 distance),
    # while corrected loop-matched pairs (9->5, 10->6, 11->7) yield 0.0!
    by_b = {b["bar_index_1based"]: b for b in fp["bars"]}
    from mrt3_goose.experiments.fingerprint import cosine_distance

    assert cosine_distance(by_b[9]["pattern_16_norm"], by_b[4]["pattern_16_norm"]) > 0.95
    dd = compute_during_duck_summary(fp, earliest_divergence_sec=15.92)
    assert dd["reference_pairs"] == [[9, 5], [10, 6], [11, 7]]
    assert dd["matched_valid_pairs"] == [[9, 5], [10, 6], [11, 7]]
    assert dd["matched_pairs_count"] == 3
    assert dd["mean_pattern16_cos_dist_vs_ref"] <= 1e-4
    assert abs(dd["mean_rms_delta_db"]) < 1e-3
    assert abs(dd["mean_attacks_per_beat_delta"]) < 1e-3
    assert dd["fitted_bar_window_sec"] == [16.0, 22.0]
    assert dd["exact_held_duck_interval_sec"] == [16.0, 21.0]
    assert dd["exact_ramp_recovery_interval_sec"] == [21.0, 22.0]

    # Mark bar 10 unavailable -> all 3 metrics use strictly the remaining 2 matched valid pairs
    fp_partial = json.loads(json.dumps(fp))
    for b in fp_partial["bars"]:
        if b["bar_index_1based"] == 10:
            b["available"] = False
    dd_part = compute_during_duck_summary(fp_partial, earliest_divergence_sec=15.92)
    assert dd_part["matched_valid_pairs"] == [[9, 5], [11, 7]]
    assert dd_part["matched_pairs_count"] == 2
    assert dd_part["mean_pattern16_cos_dist_vs_ref"] == 0.0

    # Paired prompt sensitivity by seed per §5
    anchor = {
        "recording_group_id": "gA",
        "slice_relpath": "a",
        "song": "A",
        "codes_12": [1, 2, 3, 4] + [0] * 8,
        "effective_k4": [1, 2, 3, 4],
    }
    contrast_b = {
        "candidate_id": "B3",
        "recording_group_id": "gB",
        "slice_relpath": "b",
        "song": "B",
        "codes_12": [5, 6, 7, 8] + [0] * 8,
        "effective_k4": [5, 6, 7, 8],
    }
    plan = build_run2_trial_plan(
        study_id="ps_test",
        anchor=anchor,
        contrast_b=contrast_b,
        reserve_c=None,
        bundle_fixture_relpath="f.json",
        model_name="m",
    )
    # anchor_A__seed_42 inter=+0.10, contrast_B__seed_42 inter=+0.30 (diff=+0.20)
    # anchor_A__seed_1337 inter=+0.05, contrast_B__seed_1337 inter=-0.05 (diff=-0.10)
    y_by_bid_arm = {
        ("anchor_A__seed_42", "drums0_in12"): 0.10,
        ("anchor_A__seed_42", "drums12_in12"): 0.10,
        ("anchor_A__seed_42", "drums0_in06"): 0.10,
        ("anchor_A__seed_42", "drums12_in06"): 0.20,
        ("contrast_B__seed_42", "drums0_in12"): 0.10,
        ("contrast_B__seed_42", "drums12_in12"): 0.10,
        ("contrast_B__seed_42", "drums0_in06"): 0.10,
        ("contrast_B__seed_42", "drums12_in06"): 0.40,
        ("anchor_A__seed_1337", "drums0_in12"): 0.10,
        ("anchor_A__seed_1337", "drums12_in12"): 0.10,
        ("anchor_A__seed_1337", "drums0_in06"): 0.10,
        ("anchor_A__seed_1337", "drums12_in06"): 0.15,
        ("contrast_B__seed_1337", "drums0_in12"): 0.10,
        ("contrast_B__seed_1337", "drums12_in12"): 0.15,
        ("contrast_B__seed_1337", "drums0_in06"): 0.10,
        ("contrast_B__seed_1337", "drums12_in06"): 0.10,
    }
    fps_map = {r["trial_id"]: fp for r in plan}
    ys_map = {
        r["trial_id"]: {
            "available": True,
            "y": y_by_bid_arm[(r["block_id"], r["arm"])],
            "unavailable_reason": None,
            "reference_plan": {"rule": "causal_safe_fallback_bars_4_5_6", "pairs": [(12, 4)]},
            "pair_distances": [y_by_bid_arm[(r["block_id"], r["arm"])]],
        }
        for r in plan
    }
    bs = compute_run2_block_statistics(plan=plan, fps_by_trial=fps_map, y_by_trial=ys_map)
    pbs = bs["prompt_sensitivity"]["paired_by_seed"]
    assert abs(pbs["42"]["delta_interaction_B_minus_A"] - 0.20) <= 1e-6
    assert abs(pbs["1337"]["delta_interaction_B_minus_A"] - (-0.10)) <= 1e-6

    md = render_run2_report_md(
        study_id="ps_test",
        extractor_version="v1.0.1",
        design={
            "model_name": "m",
            "practice_studio_git_commit": "00dd70f",
            "mrt3_goose_git_commit": "17df7cf",
            "prompts": {"reserve_C_sealed": {"candidate_id": "C1", "recording_group_id": "c"}},
        },
        block_summary=bs,
        catalog_summary={
            "db_path": "c.sqlite",
            "studies_count": 1,
            "attempts_count": 16,
            "studies": [],
        },
        audition_public_summary={
            "total_clips": 10,
            "hidden_repeats_count": 2,
            "target_lufs": -21.0,
            "true_peak_ceiling_dbtp": -1.0,
        },
    )
    assert "ΔInteraction (B−A)" in md and "`42`" in md and "`1337`" in md


def test_m3_followups_tie_precedence_cumulative_time_and_early_health_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 follow-up checks:
    - 4-way equal |interaction| tie MUST pick anchor_A__seed_42 + contrast_B__seed_42 (not 1337).
    - Immediate per-take health halt stops Stage 1 at Take 2 (budget=2) instead of spending 5.
    - Cumulative active time persisted across restarts triggers soft budget stop before dispatch.
    """
    # 1. Explicit 4-way tie precedence
    tied_bs = {
        "blocks": {
            "anchor_A__seed_1337": {
                "prompt_key": "anchor_A",
                "seed": 1337,
                "contrasts": {"interaction": 0.05},
            },
            "contrast_B__seed_1337": {
                "prompt_key": "contrast_B",
                "seed": 1337,
                "contrasts": {"interaction": -0.05},
            },
            "anchor_A__seed_42": {
                "prompt_key": "anchor_A",
                "seed": 42,
                "contrasts": {"interaction": 0.05},
            },
            "contrast_B__seed_42": {
                "prompt_key": "contrast_B",
                "seed": 42,
                "contrasts": {"interaction": -0.05},
            },
        }
    }
    selected, _reason = _select_blind_blocks_pre_frozen(tied_bs)
    assert selected == ["anchor_A__seed_42", "contrast_B__seed_42"]

    # 2. Immediate early health halt on Stage 1 Take #2 -> halts at budget=2 (not 5!)
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid_early = "run2_early_halt"
    drv_early = make_driver(
        exp_root / sid_early / "_budget/render_budget.jsonl", max_renders=16, silent_on_call=2
    )
    with pytest.raises(RuntimeError, match="Stage 1 Pre-Expansion Viability Gate FAILED"):
        run_m3_screen(
            repo_root=repo,
            experiments_root=exp_root,
            practice_studio_root=repo,
            study_id=sid_early,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            driver_override=drv_early,
        )
    assert drv_early.new_renders_used == 2, "Early bad take must halt immediately at budget=2!"

    # 3. Cumulative active time across restarts rejects before dispatching new take
    sid_time = "run2_cum_time"
    ledger_t = exp_root / sid_time / "_budget/render_budget.jsonl"
    drv_t1 = make_driver(ledger_t, max_renders=16, crash_on_call=2)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_m3_screen(
            repo_root=repo,
            experiments_root=exp_root,
            practice_studio_root=repo,
            study_id=sid_time,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_elapsed_sec=50.0,
            driver_override=drv_t1,
        )
    # Seed persistent timing ledger with 100s already spent and resume with 50s cap
    atomic_write_json(
        exp_root / sid_time / "_budget/timing_ledger.json",
        {"cumulative_active_sec": 100.0, "resumes_count": 1},
    )
    drv_t2 = make_driver(ledger_t, max_renders=16)
    with pytest.raises(RuntimeError, match="cumulative active time budget exceeded"):
        run_m3_screen(
            repo_root=repo,
            experiments_root=exp_root,
            practice_studio_root=repo,
            study_id=sid_time,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_elapsed_sec=50.0,
            resume=True,
            driver_override=drv_t2,
        )
    assert drv_t2._runner.calls == 0


def test_m3_loudness_match_silence_near_silence_and_transient_policy() -> None:
    """Codex NEON_REVIEW.md #1 & M3 follow-up regression:
    Handle stereo zero, BS.1770 below-gate, quiet near-silence noise (std=0.0005), quiet
    measurable audible, ordinary music, and high-crest transient material cleanly without
    TypeError or noise-floor blowup, reporting 4x true peak separately from sample peak.
    """
    n_24s = 24 * SR
    rng = np.random.default_rng(2027)

    # 1. 24 s stereo exact zeros -> zero TypeError, zero gain, silent class
    zeros = np.zeros((n_24s, 2), dtype=np.float32)
    z_out, z_meta = loudness_match_48k(zeros)
    assert np.all(z_out == 0.0) and np.all(np.isfinite(z_out))
    assert z_meta["signal_class"] == "silent"
    assert z_meta["gain_db"] == 0.0
    assert z_meta["in_lufs"] is None and z_meta["out_lufs"] is None
    assert z_meta["out_sample_peak_dbfs"] is None and z_meta["out_true_peak_dbtp"] is None

    # 2. Below-gate very quiet noise (std=1e-5, gated None by BS.1770) -> zero TypeError, zero gain
    bg = rng.normal(0.0, 1e-5, size=(n_24s, 2)).astype(np.float32)
    bg_out, bg_meta = loudness_match_48k(bg)
    assert np.all(np.isfinite(bg_out))
    assert bg_meta["signal_class"] == "below_gate"
    assert bg_meta["gain_db"] == 0.0
    assert bg_meta["in_lufs"] is None and bg_meta["out_lufs"] is None

    # 3. Codex exact near-silence noise probe (std=0.0005) -> MUST NOT receive +38.876 dB!
    ns = rng.normal(0.0, 0.0005, size=(n_24s, 2)).astype(np.float32)
    ns_out, ns_meta = loudness_match_48k(ns)
    assert np.all(np.isfinite(ns_out))
    assert ns_meta["signal_class"] == "near_silence"
    assert ns_meta["gain_db"] == 0.0
    assert np.array_equal(ns_out, ns)

    # 4. Quiet but measurable audible tone (-45 LUFS) -> capped cleanly at MAX_MAKEUP_GAIN_DB
    t = np.arange(4 * SR, dtype=np.float64) / float(SR)
    quiet_tone = np.stack([0.006 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1).astype(np.float32)
    q_out, q_meta = loudness_match_48k(quiet_tone)
    assert q_meta["signal_class"] == "audible"
    assert q_meta["gain_capped"] is True
    assert q_meta["gain_db"] <= MAX_MAKEUP_GAIN_DB + 1e-3
    assert q_meta["out_true_peak_dbtp"] <= -1.0

    # 5. Ordinary musical signal -> hits -21.0 LUFS with <= -1.0 dBTP
    ord_sig = np.stack([0.12 * np.sin(2.0 * np.pi * 330.0 * t)] * 2, axis=1).astype(np.float32)
    o_out, o_meta = loudness_match_48k(ord_sig)
    assert o_meta["signal_class"] == "audible" and o_meta["gain_policy"] == "lufs_matched"
    assert abs(float(o_meta["out_lufs"]) - (-21.0)) <= 0.25
    assert o_meta["out_true_peak_dbtp"] <= -1.0
    assert o_meta["out_sample_peak_dbfs"] is not None

    # 6. High-crest transient with inter-sample overshoot -> true-peak limited <= -1.0 dBTP and
    #    4x true peak reported separately from sample peak
    trans = np.zeros((4 * SR, 2), dtype=np.float32)
    trans += (0.008 * np.sin(2.0 * np.pi * 220.0 * t))[:, None].astype(np.float32)
    # Sharp alternating Nyquist/quarter-rate impulses create inter-sample overshoot (> sample peak)
    for idx in (SR // 2, SR, 2 * SR, 3 * SR):
        trans[idx : idx + 6, :] = np.array(
            [0.85, 0.85, -0.85, -0.85, 0.85, 0.85], dtype=np.float32
        )[:, None]
    tr_out, tr_meta = loudness_match_48k(trans)
    assert tr_meta["signal_class"] == "audible"
    assert tr_meta["ceiling_limited"] is True
    assert tr_meta["gain_policy"] == "true_peak_limited"
    assert tr_meta["out_true_peak_dbtp"] <= -0.99
    assert tr_meta["out_true_peak_dbtp"] >= tr_meta["out_sample_peak_dbfs"]
    assert true_peak_dbfs_48k(tr_out) <= -0.99


def test_m3_recheck1_interrupt_hard_death_recovery_and_allowance_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Recheck Finding #1 regressions:
    - KeyboardInterrupt on take 2 (17-slot synthetic budget) recovers & passes verifier.
    - Hard SIGKILL-style death (unresolved dispatch + _pending) recovers ONCE & passes verifier.
    - Two consecutive recoveries (18-slot synthetic budget) complete & pass verifier.
    - Exhausted 16-slot allowance stops cleanly at 16/16 without overspending.
    - Finished render awaiting attempt registration completes with 0 extra slots; ambiguous states
      (orphaned ledger dispatch without _pending; unresolved dispatch with verified cache already
      on disk) stop loudly BEFORE any dispatch.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)

    # 1A. Exact Codex repro: KeyboardInterrupt on take 2 (17-slot budget) -> resume -> verified!
    r_ki, e_ki = _setup_fake_run0_and_run1_env(tmp_path / "ki")
    sid_ki = "run2_rc1_ki"
    led_ki = e_ki / sid_ki / "_budget/render_budget.jsonl"
    drv_ki1 = make_driver(led_ki, max_renders=17, interrupt_on_call=2)
    with pytest.raises(KeyboardInterrupt):
        run_m3_screen(
            repo_root=r_ki,
            experiments_root=e_ki,
            practice_studio_root=r_ki,
            study_id=sid_ki,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=17,
            driver_override=drv_ki1,
        )
    drv_ki2 = make_driver(led_ki, max_renders=17)
    res_ki = run_m3_screen(
        repo_root=r_ki,
        experiments_root=e_ki,
        practice_studio_root=r_ki,
        study_id=sid_ki,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=17,
        resume=True,
        driver_override=drv_ki2,
    )
    assert res_ki["takes_completed"] == 16 and res_ki["budget_used"] == 17
    v_ki = verify_published_run2_study(study_id=sid_ki, repo_root=r_ki, experiments_root=e_ki)
    assert v_ki["verified"] is True
    assert v_ki["budget_dispatched"] == 17 and v_ki["budget_completed"] == 16
    assert v_ki["budget_failed"] == 1

    # 1B & 1C. Two consecutive recoveries: KeyboardInterrupt on take 2 + hard SIGKILL-style
    # death (unresolved ledger dispatch + _pending, no Python except ran) on take 3 (18 slots)!
    r_2r, e_2r = _setup_fake_run0_and_run1_env(tmp_path / "two_rec")
    sid_2r = "run2_rc1_2rec"
    sdir_2r = e_2r / sid_2r
    led_2r = sdir_2r / "_budget/render_budget.jsonl"
    drv_a = make_driver(led_2r, max_renders=18, interrupt_on_call=2)
    with pytest.raises(KeyboardInterrupt):
        run_m3_screen(
            repo_root=r_2r,
            experiments_root=e_2r,
            practice_studio_root=r_2r,
            study_id=sid_2r,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=18,
            driver_override=drv_a,
        )
    # Resume with crash on take 3 -> then simulate hard SIGKILL by stripping take 3's terminal
    # failed event + failed manifest and restoring its _pending marker!
    drv_b = make_driver(led_2r, max_renders=18, crash_on_call=2)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_m3_screen(
            repo_root=r_2r,
            experiments_root=e_2r,
            practice_studio_root=r_2r,
            study_id=sid_2r,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=18,
            resume=True,
            driver_override=drv_b,
        )
    # Convert take 3's clean crash into a true hard-SIGKILL state (orphaned dispatch + _pending)
    led_lines = [json.loads(ln) for ln in led_2r.read_text("utf-8").splitlines() if ln.strip()]
    assert led_lines[-1]["status"] == "failed"
    hard_disp = led_lines[-2]
    assert hard_disp["status"] == "dispatched"
    led_2r.write_text(
        "\n".join(json.dumps(x) for x in led_lines[:-1]) + "\n", encoding="utf-8"
    )
    t3_tid = f"{sid_2r}__anchor_A__seed_42__drums0_in06"
    t3_aid = f"{t3_tid}__attempt_1"
    shutil.rmtree(sdir_2r / "attempts" / t3_tid / t3_aid)
    ExperimentCatalog(e_2r, repo_root=r_2r).rebuild_from_disk()
    atomic_write_json(
        sdir_2r / "_pending" / f"{t3_tid}__{t3_aid}.json",
        {
            "study_id": sid_2r,
            "trial_id": t3_tid,
            "attempt_id": t3_aid,
            "block_id": "anchor_A__seed_42",
            "arm": "drums0_in06",
            "seed": 42,
            "model_name": "fake_m3_model",
            "stage": "mlx_render",
            "take_stem": hard_disp["take_stem"],
            "cache_key_sha256": hard_disp["cache_key_sha256"],
            "reservation_id": hard_disp["reservation_id"],
            "status": "dispatched",
        },
    )
    # Also snapshot this hard-death state to test Ambiguous #2 (orphan without _pending)
    r_orph = tmp_path / "orphan_test"
    shutil.copytree(r_2r, r_orph)
    e_orph = r_orph / "data/eval/experiments"
    (e_orph / sid_2r / "_pending" / f"{t3_tid}__{t3_aid}.json").unlink()
    drv_orph = make_driver(e_orph / sid_2r / "_budget/render_budget.jsonl", max_renders=18)
    with pytest.raises(RuntimeError, match="Ambiguous budget ledger state"):
        run_m3_screen(
            repo_root=r_orph,
            experiments_root=e_orph,
            practice_studio_root=r_orph,
            study_id=sid_2r,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=18,
            resume=True,
            driver_override=drv_orph,
        )
    assert drv_orph._runner.calls == 0

    # Now resume the real hard-SIGKILL state -> recovers ONCE, completes 16 takes on 18 slots!
    drv_c = make_driver(led_2r, max_renders=18)
    res_2r = run_m3_screen(
        repo_root=r_2r,
        experiments_root=e_2r,
        practice_studio_root=r_2r,
        study_id=sid_2r,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=18,
        resume=True,
        driver_override=drv_c,
    )
    assert res_2r["takes_completed"] == 16 and res_2r["budget_used"] == 18
    v_2r = verify_published_run2_study(study_id=sid_2r, repo_root=r_2r, experiments_root=e_2r)
    assert v_2r["verified"] is True
    assert v_2r["budget_dispatched"] == 18 and v_2r["budget_failed"] == 2

    # 1D. Exhausted 16-slot allowance after 1 interruption -> halts cleanly at 16/16!
    r_ex, e_ex = _setup_fake_run0_and_run1_env(tmp_path / "exhausted")
    sid_ex = "run2_rc1_ex"
    led_ex = e_ex / sid_ex / "_budget/render_budget.jsonl"
    drv_ex1 = make_driver(led_ex, max_renders=16, interrupt_on_call=2)
    with pytest.raises(KeyboardInterrupt):
        run_m3_screen(
            repo_root=r_ex,
            experiments_root=e_ex,
            practice_studio_root=r_ex,
            study_id=sid_ex,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            driver_override=drv_ex1,
        )
    drv_ex2 = make_driver(led_ex, max_renders=16)
    with pytest.raises(RuntimeError, match="MLX render budget exhausted"):
        run_m3_screen(
            repo_root=r_ex,
            experiments_root=e_ex,
            practice_studio_root=r_ex,
            study_id=sid_ex,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            resume=True,
            driver_override=drv_ex2,
        )
    assert drv_ex2.new_renders_used == 16
    assert drv_ex1._runner.calls + drv_ex2._runner.calls == 16

    # 1E & 1F. Ordinary 16-slot study -> test BOTH finished-render-awaiting-registration (recovers
    # with 0 extra slots) AND ambiguous unresolved-dispatch-with-verified-cache (halts pre-dispatch)
    r_ord, e_ord = _setup_fake_run0_and_run1_env(tmp_path / "ordinary")
    sid_ord = "run2_rc1_ord"
    sdir_ord = e_ord / sid_ord
    drv_ord = make_driver(sdir_ord / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=r_ord,
        experiments_root=e_ord,
        practice_studio_root=r_ord,
        study_id=sid_ord,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        driver_override=drv_ord,
    )
    assert verify_published_run2_study(study_id=sid_ord, repo_root=r_ord, experiments_root=e_ord)[
        "verified"
    ] is True

    # Simulate crash right AFTER ledger 'completed' & verified cache, BEFORE attempt registration
    r_fin = tmp_path / "finished_unreg"
    shutil.copytree(r_ord, r_fin)
    e_fin = r_fin / "data/eval/experiments"
    s_fin = e_fin / sid_ord
    last_tid = f"{sid_ord}__contrast_B__seed_1337__drums12_in06"
    last_aid = f"{last_tid}__attempt_1"
    last_att = json.loads(
        (s_fin / "attempts" / last_tid / last_aid / "manifest.json").read_text("utf-8")
    )
    shutil.rmtree(s_fin / "attempts" / last_tid / last_aid)
    (s_fin / "report.md").unlink()
    atomic_write_json(s_fin / "_in_progress.json", {"study_id": sid_ord, "status": "in_progress"})
    atomic_write_json(
        s_fin / "_pending" / f"{last_tid}__{last_aid}.json",
        {
            "study_id": sid_ord,
            "trial_id": last_tid,
            "attempt_id": last_aid,
            "block_id": "contrast_B__seed_1337",
            "arm": "drums12_in06",
            "seed": 1337,
            "model_name": "fake_m3_model",
            "stage": "mlx_render",
            "take_stem": last_att["take_stem"],
            "cache_key_sha256": last_att["cache_key"]["cache_key_sha256"],
            "reservation_id": last_att["reservation_id"],
            "status": "dispatched",
        },
    )
    ExperimentCatalog(e_fin, repo_root=r_fin).rebuild_from_disk()
    # Branch off a copy where ledger ALSO lost the 'completed' line -> Ambiguous #1!
    r_amb = tmp_path / "ambig_cache"
    shutil.copytree(r_fin, r_amb)
    e_amb = r_amb / "data/eval/experiments"
    led_amb = e_amb / sid_ord / "_budget/render_budget.jsonl"
    amb_lines = [json.loads(ln) for ln in led_amb.read_text("utf-8").splitlines() if ln.strip()]
    led_amb.write_text(
        "\n".join(json.dumps(x) for x in amb_lines[:-1]) + "\n", encoding="utf-8"
    )
    drv_amb = make_driver(led_amb, max_renders=16)
    with pytest.raises(RuntimeError, match="Ambiguous recovery"):
        run_m3_screen(
            repo_root=r_amb,
            experiments_root=e_amb,
            practice_studio_root=r_amb,
            study_id=sid_ord,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            resume=True,
            driver_override=drv_amb,
        )
    assert drv_amb._runner.calls == 0

    # Resume finished-unregistered -> registers attempt cleanly with 0 new renders!
    drv_fin = make_driver(s_fin / "_budget/render_budget.jsonl", max_renders=16)
    res_fin = run_m3_screen(
        repo_root=r_fin,
        experiments_root=e_fin,
        practice_studio_root=r_fin,
        study_id=sid_ord,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        resume=True,
        driver_override=drv_fin,
    )
    assert drv_fin._runner.calls == 0 and res_fin["budget_used"] == 16
    assert verify_published_run2_study(study_id=sid_ord, repo_root=r_fin, experiments_root=e_fin)[
        "verified"
    ] is True


def test_m3_recheck2_damaged_ledger_truncation_and_stem_digest_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Recheck Finding #2 regressions:
    - Truncating the last dispatch/failed pair from render_budget.jsonl MUST fail closed before
      dispatching ANY new render (cannot restore spent allowance).
    - Rewriting take 1's ledger dispatch/completion to take 2's stem & cache digest MUST fail
      verification even when totals & IDs remain 16/16.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)

    # 2A. Exact Codex truncated-ledger repro
    r_tr, e_tr = _setup_fake_run0_and_run1_env(tmp_path / "trunc")
    sid_tr = "run2_rc2_trunc"
    led_tr = e_tr / sid_tr / "_budget/render_budget.jsonl"
    drv_tr1 = make_driver(led_tr, max_renders=16, crash_on_call=2)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_m3_screen(
            repo_root=r_tr,
            experiments_root=e_tr,
            practice_studio_root=r_tr,
            study_id=sid_tr,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            driver_override=drv_tr1,
        )
    # Retain failed manifest on disk, truncate last dispatch/failed pair from ledger!
    lines = [ln for ln in led_tr.read_text("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4  # take 1 disp+comp, take 2 disp+fail
    led_tr.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")

    drv_tr2 = make_driver(led_tr, max_renders=16)
    with pytest.raises(RuntimeError, match="Budget ledger"):
        run_m3_screen(
            repo_root=r_tr,
            experiments_root=e_tr,
            practice_studio_root=r_tr,
            study_id=sid_tr,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            resume=True,
            driver_override=drv_tr2,
        )
    assert drv_tr2._runner.calls == 0, "Damaged/truncated ledger must fail closed pre-dispatch!"

    # 2B. Exact Codex swapped-stem/digest repro on a published 16-take copy
    r_sw, e_sw = _setup_fake_run0_and_run1_env(tmp_path / "swap")
    sid_sw = "run2_rc2_swap"
    led_sw = e_sw / sid_sw / "_budget/render_budget.jsonl"
    drv_sw = make_driver(led_sw, max_renders=16)
    run_m3_screen(
        repo_root=r_sw,
        experiments_root=e_sw,
        practice_studio_root=r_sw,
        study_id=sid_sw,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        driver_override=drv_sw,
    )
    evs = [json.loads(ln) for ln in led_sw.read_text("utf-8").splitlines() if ln.strip()]
    # Rewrite take 1 dispatch & completion to take 2's stem & cache_key_sha256, keeping IDs intact
    take2_stem = evs[2]["take_stem"]
    take2_ckey = evs[2]["cache_key_sha256"]
    evs[0]["take_stem"] = take2_stem
    evs[0]["cache_key_sha256"] = take2_ckey
    evs[1]["take_stem"] = take2_stem
    evs[1]["cache_key_sha256"] = take2_ckey
    led_sw.write_text("\n".join(json.dumps(x) for x in evs) + "\n", encoding="utf-8")

    with pytest.raises((AssertionError, RuntimeError)):
        verify_published_run2_study(study_id=sid_sw, repo_root=r_sw, experiments_root=e_sw)


def test_m3_recheck3_blind_id_swap_missing_index_and_all_takes_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Recheck Finding #3 regressions:
    - Swapping two primary entries in blind_key.json (with aligned dict keys & clip_ids and no
      hidden repeat pointing to them) MUST be rejected by BOTH verifier AND BlindAuditionApp
      without exposing clip IDs or mappings.
    - Removing one public clip `index` MUST be rejected by BOTH verifier AND BlindAuditionApp.
    - Pure queue builder explicitly supports `all_takes=True` (18 clips) and legacy tie-break.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_rc3_base"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        driver_override=drv,
    )

    # 3A. Swap two primary entries with no hidden repeat pointing to them
    r_sw = tmp_path / "rc3_swap"
    shutil.copytree(repo, r_sw)
    e_sw = r_sw / "data/eval/experiments"
    bk_p = e_sw / sid / "audition/blind_key.json"
    bk = json.loads(bk_p.read_text("utf-8"))
    repeat_targets = {
        m["repeat_of_clip_id"] for m in bk["clips_by_id"].values() if m["is_hidden_repeat"]
    }
    unrepeated_primaries = [
        cid
        for cid, m in bk["clips_by_id"].items()
        if not m["is_hidden_repeat"] and cid not in repeat_targets
    ]
    assert len(unrepeated_primaries) >= 2
    c1, c2 = unrepeated_primaries[0], unrepeated_primaries[1]
    m1, m2 = dict(bk["clips_by_id"][c1]), dict(bk["clips_by_id"][c2])
    bk["clips_by_id"][c1] = {**m2, "clip_id": c1}
    bk["clips_by_id"][c2] = {**m1, "clip_id": c2}
    bk_p.write_text(json.dumps(bk, indent=2), encoding="utf-8")

    with pytest.raises(ValueError) as exc_v:
        verify_published_run2_study(study_id=sid, repo_root=r_sw, experiments_root=e_sw)
    assert c1 not in str(exc_v.value) and c2 not in str(exc_v.value)
    assert "drums" not in str(exc_v.value)

    with pytest.raises(ValueError) as exc_app:
        BlindAuditionApp(study_id=sid, experiments_root=e_sw, repo_root=r_sw)
    assert c1 not in str(exc_app.value) and c2 not in str(exc_app.value)

    # 3B. Remove `index` from one clip in public_queue.json -> rejected at verify & player load
    r_idx = tmp_path / "rc3_idx"
    shutil.copytree(repo, r_idx)
    e_idx = r_idx / "data/eval/experiments"
    pq_p = e_idx / sid / "audition/public_queue.json"
    pq = json.loads(pq_p.read_text("utf-8"))
    del pq["clips"][0]["index"]
    pq_p.write_text(json.dumps(pq, indent=2), encoding="utf-8")

    with pytest.raises(ValueError):
        verify_published_run2_study(study_id=sid, repo_root=r_idx, experiments_root=e_idx)
    with pytest.raises(ValueError):
        BlindAuditionApp(study_id=sid, experiments_root=e_idx, repo_root=r_idx)

    # 3C. Explicit all_takes=True (18-clip queue) builds & validates purely!
    sdir = exp_root / sid
    plan = [
        json.loads(ln)
        for ln in (sdir / "trials.jsonl").read_text("utf-8").splitlines()
        if ln.strip()
    ]
    bs = json.loads((sdir / "block_summary.json").read_text("utf-8"))
    att_map = {tr["trial_id"]: f"{tr['trial_id']}__attempt_1" for tr in plan}
    clocks = {b: {"phase_sec": 0.24} for b in bs["blocks"]}
    pub18, key18 = build_blind_audition_queue_spec(
        study_dir=sdir,
        study_id=sid,
        plan=plan,
        attempt_id_by_trial=att_map,
        block_summary=bs,
        block_clocks=clocks,
        repo_root=repo,
        all_takes=True,
    )
    assert pub18["total_clips"] == 18 and key18["hidden_repeats_count"] == 2
    r_18 = tmp_path / "rc3_18"
    shutil.copytree(repo, r_18)
    e_18 = r_18 / "data/eval/experiments"
    prepare_blind_audition_queue(
        study_dir=e_18 / sid,
        study_id=sid,
        plan=plan,
        attempt_id_by_trial=att_map,
        block_summary=bs,
        block_clocks=clocks,
        repo_root=r_18,
        all_takes=True,
    )
    vc18 = validate_blind_audition_queue_files(
        study_dir=e_18 / sid,
        study_id=sid,
        repo_root=r_18,
        plan=plan,
        attempt_id_by_trial=att_map,
        block_summary=bs,
        block_clocks=clocks,
    )
    assert vc18["total_clips"] == 18


def test_m3_recheck4_resume_validates_existing_queue_key_and_report_before_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Recheck Finding #4 regressions:
    - Corrupted existing blind_key.json (`{}`), lone public_queue/blind_key, or tampered report.md
      during `--resume` MUST fail loudly, preserve conflicting files untouched, spend 0 calls,
      and NEVER clear `_in_progress.json`.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_rc4_base"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        driver_override=drv,
    )

    for case in ("empty_blind_key", "lone_public_queue", "lone_blind_key", "tampered_report"):
        c_repo = tmp_path / f"rc4_{case}"
        shutil.copytree(repo, c_repo)
        c_exp = c_repo / "data/eval/experiments"
        c_sdir = c_exp / sid
        marker = c_sdir / "_in_progress.json"
        atomic_write_json(marker, {"study_id": sid, "status": "in_progress"})
        pq_p = c_sdir / "audition/public_queue.json"
        bk_p = c_sdir / "audition/blind_key.json"
        rep_p = c_sdir / "report.md"

        preserved_path: Path
        if case == "empty_blind_key":
            rep_p.unlink()
            bk_p.write_text("{}", encoding="utf-8")
            preserved_path = bk_p
        elif case == "lone_public_queue":
            rep_p.unlink()
            bk_p.unlink()
            preserved_path = pq_p
        elif case == "lone_blind_key":
            rep_p.unlink()
            pq_p.unlink()
            preserved_path = bk_p
        else:
            rep_p.write_text("corrupted short report", encoding="utf-8")
            preserved_path = rep_p

        before_bytes = preserved_path.read_bytes()
        drv_res = make_driver(c_sdir / "_budget/render_budget.jsonl", max_renders=16)
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            run_m3_screen(
                repo_root=c_repo,
                experiments_root=c_exp,
                practice_studio_root=c_repo,
                study_id=sid,
                reuse_bundle_from="run1_handoff_parity_v1",
                model_name="fake_m3_model",
                resume=True,
                driver_override=drv_res,
            )
        assert drv_res._runner.calls == 0, f"{case}: spent renders!"
        assert marker.is_file(), f"{case}: _in_progress.json MUST remain intact on failure!"
        assert preserved_path.read_bytes() == before_bytes, (
            f"{case}: conflicting file must be preserved untouched!"
        )


def test_m3_recheck5_verifier_catches_float_codes_bar_rms_tamper_and_empty_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Recheck Finding #5 regressions:
    - Float32+0.25 output codes (or input tokens) rejected BEFORE casting.
    - Tampering bar 9 RMS to -120 dBFS in a saved fingerprint (+ SQLite rebuild) rejected.
    - Replacing versioned remediation correction with `{}` rejected while valid correction passes.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path)
    sid = "run2_rc5_base"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        driver_override=drv,
    )

    # 5A. Replace one output (724, 12) code array with float32 + 0.25
    r_fl = tmp_path / "rc5_float"
    shutil.copytree(repo, r_fl)
    e_fl = r_fl / "data/eval/experiments"
    tok_p = (
        e_fl
        / sid
        / "mlx_renders/anchor_A__seed_42/drums0_in12/42_anchor_A__seed_42_drums0_in12_all.npy"
    )
    arr_int = np.load(tok_p)
    np.save(tok_p, arr_int.astype(np.float32) + np.float32(0.25))
    with pytest.raises(AssertionError, match="Non-integer dtype"):
        verify_published_run2_study(study_id=sid, repo_root=r_fl, experiments_root=e_fl)

    # 5B. Tamper bar 9 RMS to -120 dBFS in saved fingerprint AND rebuild SQLite!
    r_rms = tmp_path / "rc5_rms"
    shutil.copytree(repo, r_rms)
    e_rms = r_rms / "data/eval/experiments"
    fp_p = sorted((e_rms / sid / "attempts").rglob("features/v1.0.1.json"))[0]
    an_doc = json.loads(fp_p.read_text("utf-8"))
    for b in an_doc["fingerprint"]["bars"]:
        if b["bar_index_1based"] == 9:
            b["dynamics_texture"]["rms_dbfs"] = -120.0
    fp_p.write_text(json.dumps(an_doc, indent=2), encoding="utf-8")
    ExperimentCatalog(e_rms, repo_root=r_rms).rebuild_from_disk()
    with pytest.raises(AssertionError, match="Frozen v1.0.1 fingerprint differs"):
        verify_published_run2_study(study_id=sid, repo_root=r_rms, experiments_root=e_rms)

    # 5C. Publish additive remediation correction -> valid passes; `{}` fails with/without SQLite
    r_cor = tmp_path / "rc5_corr"
    shutil.copytree(repo, r_cor)
    e_cor = r_cor / "data/eval/experiments"
    pub_cor = publish_run2_remediation_addendum(
        study_id=sid, repo_root=r_cor, experiments_root=e_cor
    )
    v_cor = verify_published_run2_study(study_id=sid, repo_root=r_cor, experiments_root=e_cor)
    assert v_cor["verified"] is True and v_cor["remediation_correction_verified"] is True
    corr_p = Path(pub_cor["comparison_path"])
    corr_p.write_text("{}", encoding="utf-8")
    with pytest.raises((AssertionError, ValueError, KeyError)):
        verify_published_run2_study(study_id=sid, repo_root=r_cor, experiments_root=e_cor)
    # Even a valid catalog envelope with empty payload `{}` rebuilt into SQLite fails loudly!
    corr_p.write_text(
        json.dumps(
            {
                "schema": "mrt3.experiment.comparison.v1",
                "study_id": sid,
                "comparison_id": "run2_m3_remediation_correction_v1",
                "extractor_version": "v1.0.1",
                "payload": {},
            }
        ),
        encoding="utf-8",
    )
    ExperimentCatalog(e_cor, repo_root=r_cor).rebuild_from_disk()
    with pytest.raises((AssertionError, ValueError, KeyError)):
        verify_published_run2_study(study_id=sid, repo_root=r_cor, experiments_root=e_cor)


def test_m3_recheck6_sparse_peak_in_near_silence_enforces_ceiling(tmp_path: Path) -> None:
    """Codex M3 Recheck Finding #6 regression:
    Exact repro: 29 s stereo zero fixture with ONE left-channel sample at 0.999 at 10 s,
    saved as PCM16, phase 0.23, Full view -> MUST NOT boost quiet material, MUST attenuate
    so delivered PCM16 4x true peak is <= -1.0 dBTP!
    """
    n_29s = RUN_TOTAL_FRAMES
    spike = np.zeros((n_29s, 2), dtype=np.float32)
    spike[10 * SR, 0] = 0.999
    wav_p = tmp_path / "sparse_spike_29s.wav"
    sf.write(str(wav_p), spike, SR, subtype="PCM_16", format="WAV")

    wav_bytes, info = render_audition_view_wav_bytes(
        band_wav_path=wav_p,
        guitar_loop_wav_path=None,
        phase_sec=0.23,
        view="full",
    )
    assert info["signal_class"] in {"near_silence", "below_gate"}
    assert info["gain_db"] < 0.0, "Sparse peak exceeding ceiling must be attenuated!"
    assert info["ceiling_limited"] is True
    assert info["delivered_true_peak_dbtp"] <= -1.0
    deliv_pcm, sr_got = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    assert sr_got == SR and true_peak_dbfs_48k(deliv_pcm) <= -1.0

    # Also test a BS.1770 below-gate high-peak signal (smooth raised-cosine 0.95 swell over 4 s:
    # zero initial slope keeps K-weighting below -70 LUFS -> gated None, yet peak > -1 dBTP)
    t_sub = np.arange(4 * SR, dtype=np.float64) / float(4 * SR)
    bg_sub = np.stack([0.95 * 0.5 * (1.0 - np.cos(2.0 * np.pi * t_sub))] * 2, axis=1).astype(
        np.float32
    )
    out_bg, meta_bg = loudness_match_48k(bg_sub)
    assert meta_bg["signal_class"] == "below_gate" and meta_bg["in_lufs"] is None
    assert meta_bg["gain_db"] < 0.0 and meta_bg["ceiling_limited"] is True
    assert meta_bg["out_true_peak_dbtp"] <= -1.0
    assert true_peak_dbfs_48k(out_bg) <= -1.0


def test_m3_final1_setup_failure_resolves_slot_17_passes_16_stays_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Final Review High #1 regressions:
    - OSError from `_atomic_save_npy` after reservation MUST record a terminal 'failed' event
      so the charged slot is never left unresolved.
    - With a 17-slot allowance, resume completes 1 failure + 16 successes and passes verifier.
    - With a 16-slot allowance, resume spends remaining 15 slots and stops closed at 16/16.
    - If ledger finalization OR manifest persistence fails, `_pending` MUST remain intact so
      resume reconciles cleanly without losing state.
    """
    import mrt3_goose.experiments.mlx_driver as mlx_driver_mod

    make_driver = _install_fake_drive_and_driver(monkeypatch)
    orig_save_npy = mlx_driver_mod._atomic_save_npy

    # 1A. 17-slot allowance: setup OSError on Take 1 -> 1 failure + 16 successes -> VERIFIED!
    r17, e17 = _setup_fake_run0_and_run1_env(tmp_path / "setup_17")
    sid17 = "run2_f1_17"
    sdir17 = e17 / sid17
    led17 = sdir17 / "_budget/render_budget.jsonl"
    fired17 = False

    def _fail_once_17(path: Path, arr: np.ndarray) -> Path:
        nonlocal fired17
        if not fired17:
            fired17 = True
            raise OSError("simulated setup OSError in _atomic_save_npy")
        return orig_save_npy(path, arr)

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", _fail_once_17)
    drv17_a = make_driver(led17, max_renders=17)
    with pytest.raises(OSError, match="simulated setup OSError"):
        run_m3_screen(
            repo_root=r17,
            experiments_root=e17,
            practice_studio_root=r17,
            study_id=sid17,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=17,
            driver_override=drv17_a,
        )
    assert drv17_a._runner.calls == 0
    evs17 = [json.loads(ln) for ln in led17.read_text("utf-8").splitlines() if ln.strip()]
    assert [e["status"] for e in evs17] == ["dispatched", "failed"]
    mfs17 = [
        json.loads(p.read_text("utf-8"))
        for p in sorted((sdir17 / "attempts").rglob("manifest.json"))
    ]
    assert len(mfs17) == 1 and mfs17[0]["status"] == "failed" and mfs17[0]["budget_charged"] is True
    assert list((sdir17 / "_pending").glob("*.json")) == []

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", orig_save_npy)
    drv17_b = make_driver(led17, max_renders=17)
    res17 = run_m3_screen(
        repo_root=r17,
        experiments_root=e17,
        practice_studio_root=r17,
        study_id=sid17,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=17,
        resume=True,
        driver_override=drv17_b,
    )
    assert drv17_b._runner.calls == 16 and res17["takes_completed"] == 16
    v17 = verify_published_run2_study(study_id=sid17, repo_root=r17, experiments_root=e17)
    assert v17["verified"] is True
    assert v17["budget_dispatched"] == 17 and v17["budget_completed"] == 16
    assert v17["budget_failed"] == 1

    # 1B. 16-slot allowance: setup failure consumes 1 slot; budget stays strictly closed at 16/16!
    r16, e16 = _setup_fake_run0_and_run1_env(tmp_path / "setup_16")
    sid16 = "run2_f1_16"
    led16 = e16 / sid16 / "_budget/render_budget.jsonl"
    fired16 = False

    def _fail_once_16(path: Path, arr: np.ndarray) -> Path:
        nonlocal fired16
        if not fired16:
            fired16 = True
            raise OSError("simulated setup OSError 16")
        return orig_save_npy(path, arr)

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", _fail_once_16)
    drv16_a = make_driver(led16, max_renders=16)
    with pytest.raises(OSError, match="simulated setup OSError 16"):
        run_m3_screen(
            repo_root=r16,
            experiments_root=e16,
            practice_studio_root=r16,
            study_id=sid16,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            driver_override=drv16_a,
        )
    assert drv16_a._runner.calls == 0

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", orig_save_npy)
    drv16_b = make_driver(led16, max_renders=16)
    with pytest.raises(RuntimeError, match="MLX render budget exhausted"):
        run_m3_screen(
            repo_root=r16,
            experiments_root=e16,
            practice_studio_root=r16,
            study_id=sid16,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            resume=True,
            driver_override=drv16_b,
        )
    assert drv16_b._runner.calls == 15 and drv16_b.new_renders_used == 16

    # 1C. Incomplete ledger finalization (failed terminal event write fails) keeps _pending intact!
    r_inc_l, e_inc_l = _setup_fake_run0_and_run1_env(tmp_path / "inc_ledger")
    sid_il = "run2_f1_inc_led"
    sdir_il = e_inc_l / sid_il
    led_il = sdir_il / "_budget/render_budget.jsonl"
    drv_il1 = make_driver(led_il, max_renders=17)
    orig_append = drv_il1._append_budget_event

    def _fail_term_append(ev: dict[str, Any]) -> None:
        if ev.get("status") == "failed":
            raise OSError("simulated ledger terminal write failure")
        orig_append(ev)

    monkeypatch.setattr(drv_il1, "_append_budget_event", _fail_term_append)

    def _fail_npy_il(path: Path, arr: np.ndarray) -> Path:
        raise OSError("setup error before failed terminal event")

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", _fail_npy_il)
    with pytest.raises(OSError, match="simulated ledger terminal write failure"):
        run_m3_screen(
            repo_root=r_inc_l,
            experiments_root=e_inc_l,
            practice_studio_root=r_inc_l,
            study_id=sid_il,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=17,
            driver_override=drv_il1,
        )
    assert len(list((sdir_il / "_pending").glob("*.json"))) == 1
    assert list((sdir_il / "attempts").rglob("manifest.json")) == []

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", orig_save_npy)
    drv_il2 = make_driver(led_il, max_renders=17)
    run_m3_screen(
        repo_root=r_inc_l,
        experiments_root=e_inc_l,
        practice_studio_root=r_inc_l,
        study_id=sid_il,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=17,
        resume=True,
        driver_override=drv_il2,
    )
    assert drv_il2._runner.calls == 16
    v_il = verify_published_run2_study(study_id=sid_il, repo_root=r_inc_l, experiments_root=e_inc_l)
    assert v_il["verified"] is True

    # 1D. Incomplete manifest persistence during failure handling keeps _pending intact!
    r_inc_m, e_inc_m = _setup_fake_run0_and_run1_env(tmp_path / "inc_manifest")
    sid_im = "run2_f1_inc_mf"
    sdir_im = e_inc_m / sid_im
    led_im = sdir_im / "_budget/render_budget.jsonl"
    orig_record_attempt = ExperimentCatalog.record_attempt

    def _fail_failed_manifest(self: Any, **kwargs: Any) -> Path:
        if kwargs.get("manifest", {}).get("status") == "failed":
            raise OSError("simulated manifest write failure")
        return orig_record_attempt(self, **kwargs)

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", _fail_npy_il)
    monkeypatch.setattr(ExperimentCatalog, "record_attempt", _fail_failed_manifest)
    drv_im1 = make_driver(led_im, max_renders=17)
    with pytest.raises(OSError, match="simulated manifest write failure"):
        run_m3_screen(
            repo_root=r_inc_m,
            experiments_root=e_inc_m,
            practice_studio_root=r_inc_m,
            study_id=sid_im,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=17,
            driver_override=drv_im1,
        )
    assert len(list((sdir_im / "_pending").glob("*.json"))) == 1
    assert list((sdir_im / "attempts").rglob("manifest.json")) == []

    monkeypatch.setattr(mlx_driver_mod, "_atomic_save_npy", orig_save_npy)
    monkeypatch.setattr(ExperimentCatalog, "record_attempt", orig_record_attempt)
    drv_im2 = make_driver(led_im, max_renders=17)
    run_m3_screen(
        repo_root=r_inc_m,
        experiments_root=e_inc_m,
        practice_studio_root=r_inc_m,
        study_id=sid_im,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=17,
        resume=True,
        driver_override=drv_im2,
    )
    assert drv_im2._runner.calls == 16
    v_im = verify_published_run2_study(study_id=sid_im, repo_root=r_inc_m, experiments_root=e_inc_m)
    assert v_im["verified"] is True


def test_m3_final2_post_render_registration_failure_both_sides_of_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Final Review High #2 regressions (BOTH sides of manifest write):
    - Failure BEFORE manifest write (`_build_attempt_input_provenance` OSError after Take 1
      render completes) MUST NOT write a failed manifest and MUST keep `_pending` + cache.
      A fresh 16-slot driver on resume needs exact 15 more calls and verifies 16 completions.
    - Failure AFTER `manifest.json` write (SQLite indexing OSError inside `record_attempt`, AND
      error right after `record_attempt` returns before `_pending` unlink) MUST keep completed
      manifest & `_pending` intact; a fresh 16-slot driver needs exact 15 more calls and
      verifies 16 completions with 0 failures.
    """
    import mrt3_goose.experiments.run2 as run2_mod

    make_driver = _install_fake_drive_and_driver(monkeypatch)

    # 2A. Failure BEFORE manifest write (`_build_attempt_input_provenance` OSError on Take 1)
    r_pre, e_pre = _setup_fake_run0_and_run1_env(tmp_path / "post_before_mf")
    sid_pre = "run2_f2_before_mf"
    sdir_pre = e_pre / sid_pre
    led_pre = sdir_pre / "_budget/render_budget.jsonl"
    orig_build_prov = run2_mod._build_attempt_input_provenance
    fired_pre = False

    def _fail_prov_once(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal fired_pre
        if not fired_pre:
            fired_pre = True
            raise OSError("simulated once-only provenance OSError")
        return orig_build_prov(*args, **kwargs)

    monkeypatch.setattr(run2_mod, "_build_attempt_input_provenance", _fail_prov_once)
    drv_pre1 = make_driver(led_pre, max_renders=16)
    with pytest.raises(OSError, match="simulated once-only provenance OSError"):
        run_m3_screen(
            repo_root=r_pre,
            experiments_root=e_pre,
            practice_studio_root=r_pre,
            study_id=sid_pre,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            driver_override=drv_pre1,
        )
    assert drv_pre1._runner.calls == 1
    evs_pre = [json.loads(ln) for ln in led_pre.read_text("utf-8").splitlines() if ln.strip()]
    assert [e["status"] for e in evs_pre] == ["dispatched", "completed"]
    assert list((sdir_pre / "attempts").rglob("manifest.json")) == []
    assert len(list((sdir_pre / "_pending").glob("*.json"))) == 1

    monkeypatch.setattr(run2_mod, "_build_attempt_input_provenance", orig_build_prov)
    drv_pre2 = make_driver(led_pre, max_renders=16)
    res_pre = run_m3_screen(
        repo_root=r_pre,
        experiments_root=e_pre,
        practice_studio_root=r_pre,
        study_id=sid_pre,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        resume=True,
        driver_override=drv_pre2,
    )
    assert drv_pre2._runner.calls == 15 and res_pre["takes_completed"] == 16
    v_pre = verify_published_run2_study(study_id=sid_pre, repo_root=r_pre, experiments_root=e_pre)
    assert v_pre["verified"] is True
    assert v_pre["budget_dispatched"] == 16 and v_pre["budget_completed"] == 16
    assert v_pre["budget_failed"] == 0

    # 2B. Failure AFTER `manifest.json` write, BEFORE SQLite commit (`_index_attempt` OSError)
    r_mid, e_mid = _setup_fake_run0_and_run1_env(tmp_path / "post_after_mf_before_sql")
    sid_mid = "run2_f2_after_mf_sql"
    sdir_mid = e_mid / sid_mid
    led_mid = sdir_mid / "_budget/render_budget.jsonl"
    orig_index_att = ExperimentCatalog._index_attempt
    fired_mid = False

    def _fail_index_once(self: Any, conn: Any, payload: dict[str, Any], mf_path: Path) -> None:
        nonlocal fired_mid
        if not fired_mid and payload.get("study_id") == sid_mid:
            fired_mid = True
            raise OSError("simulated post-manifest SQLite indexing error")
        return orig_index_att(self, conn, payload, mf_path)

    monkeypatch.setattr(ExperimentCatalog, "_index_attempt", _fail_index_once)
    drv_mid1 = make_driver(led_mid, max_renders=16)
    with pytest.raises(OSError, match="simulated post-manifest SQLite indexing error"):
        run_m3_screen(
            repo_root=r_mid,
            experiments_root=e_mid,
            practice_studio_root=r_mid,
            study_id=sid_mid,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            driver_override=drv_mid1,
        )
    assert drv_mid1._runner.calls == 1
    mfs_mid = [
        json.loads(p.read_text("utf-8"))
        for p in sorted((sdir_mid / "attempts").rglob("manifest.json"))
    ]
    assert len(mfs_mid) == 1 and mfs_mid[0]["status"] == "completed"
    assert len(list((sdir_mid / "_pending").glob("*.json"))) == 1

    monkeypatch.setattr(ExperimentCatalog, "_index_attempt", orig_index_att)
    drv_mid2 = make_driver(led_mid, max_renders=16)
    res_mid = run_m3_screen(
        repo_root=r_mid,
        experiments_root=e_mid,
        practice_studio_root=r_mid,
        study_id=sid_mid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        resume=True,
        driver_override=drv_mid2,
    )
    assert drv_mid2._runner.calls == 15 and res_mid["takes_completed"] == 16
    v_mid = verify_published_run2_study(study_id=sid_mid, repo_root=r_mid, experiments_root=e_mid)
    assert v_mid["verified"] is True
    assert v_mid["budget_dispatched"] == 16 and v_mid["budget_completed"] == 16
    assert v_mid["budget_failed"] == 0

    # 2C. Failure AFTER `catalog.record_attempt` returns cleanly, BEFORE `_pending` unlink!
    r_aft, e_aft = _setup_fake_run0_and_run1_env(tmp_path / "post_after_record")
    sid_aft = "run2_f2_after_record"
    sdir_aft = e_aft / sid_aft
    led_aft = sdir_aft / "_budget/render_budget.jsonl"
    orig_rec_att = ExperimentCatalog.record_attempt
    fired_aft = False

    def _fail_after_record_once(self: Any, **kwargs: Any) -> Path:
        nonlocal fired_aft
        res_p = orig_rec_att(self, **kwargs)
        if not fired_aft and kwargs.get("study_id") == sid_aft:
            fired_aft = True
            raise OSError("simulated error right after manifest commit before _pending unlink")
        return res_p

    monkeypatch.setattr(ExperimentCatalog, "record_attempt", _fail_after_record_once)
    drv_aft1 = make_driver(led_aft, max_renders=16)
    with pytest.raises(OSError, match="simulated error right after manifest commit"):
        run_m3_screen(
            repo_root=r_aft,
            experiments_root=e_aft,
            practice_studio_root=r_aft,
            study_id=sid_aft,
            reuse_bundle_from="run1_handoff_parity_v1",
            model_name="fake_m3_model",
            max_new_renders=16,
            driver_override=drv_aft1,
        )
    assert drv_aft1._runner.calls == 1
    assert len(list((sdir_aft / "_pending").glob("*.json"))) == 1
    mfs_aft = [
        json.loads(p.read_text("utf-8"))
        for p in sorted((sdir_aft / "attempts").rglob("manifest.json"))
    ]
    assert len(mfs_aft) == 1 and mfs_aft[0]["status"] == "completed"

    monkeypatch.setattr(ExperimentCatalog, "record_attempt", orig_rec_att)
    drv_aft2 = make_driver(led_aft, max_renders=16)
    res_aft = run_m3_screen(
        repo_root=r_aft,
        experiments_root=e_aft,
        practice_studio_root=r_aft,
        study_id=sid_aft,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        resume=True,
        driver_override=drv_aft2,
    )
    assert drv_aft2._runner.calls == 15 and res_aft["takes_completed"] == 16
    v_aft = verify_published_run2_study(study_id=sid_aft, repo_root=r_aft, experiments_root=e_aft)
    assert v_aft["verified"] is True
    assert v_aft["budget_dispatched"] == 16 and v_aft["budget_completed"] == 16
    assert v_aft["budget_failed"] == 0


def test_m3_final3_verifier_enforces_stage1_before_stage2_allows_retries_and_cache_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Final Review Medium regressions:
    - Exchanging both events of slots 1 (Stage 1) and 6 (Stage 2) and renumbering slots 1..16
      MUST be rejected by `verify_published_run2_study`.
    - Failed Stage 1 attempts & retries BEFORE Stage 2 expansion MUST be accepted.
    - Verified Stage 1 cache hits that legitimately have no new dispatch MUST be accepted.
    - Missing Stage 1 gate evidence (e.g. `block1_anchor_A_s42.passed=False`) MUST be rejected.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path / "base")
    sid = "run2_f3_order"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        driver_override=drv,
    )

    # 3A. Exact Codex swapped-pair repro: swap slots 1 and 6 (Stage 1 <-> Stage 2) & renumber 1..16
    r_sw = tmp_path / "swapped_1_6"
    shutil.copytree(repo, r_sw)
    e_sw = r_sw / "data/eval/experiments"
    led_sw = e_sw / sid / "_budget/render_budget.jsonl"
    evs = [json.loads(ln) for ln in led_sw.read_text("utf-8").splitlines() if ln.strip()]
    pairs = [evs[i : i + 2] for i in range(0, len(evs), 2)]
    assert len(pairs) == 16
    pairs[0], pairs[5] = pairs[5], pairs[0]
    for slot_idx, pair in enumerate(pairs, 1):
        pair[0]["slot_number"] = slot_idx
    led_sw.write_text(
        "\n".join(json.dumps(ev) for pair in pairs for ev in pair) + "\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="Stage 2 take .* was dispatched before all 5 Stage 1"):
        verify_published_run2_study(study_id=sid, repo_root=r_sw, experiments_root=e_sw)

    # 3B. Also reject swapping slot 5 (last Stage 1) and slot 6 (first Stage 2)
    r_sw56 = tmp_path / "swapped_5_6"
    shutil.copytree(repo, r_sw56)
    e_sw56 = r_sw56 / "data/eval/experiments"
    led_sw56 = e_sw56 / sid / "_budget/render_budget.jsonl"
    evs56 = [json.loads(ln) for ln in led_sw56.read_text("utf-8").splitlines() if ln.strip()]
    pairs56 = [evs56[i : i + 2] for i in range(0, len(evs56), 2)]
    pairs56[4], pairs56[5] = pairs56[5], pairs56[4]
    for slot_idx, pair in enumerate(pairs56, 1):
        pair[0]["slot_number"] = slot_idx
    led_sw56.write_text(
        "\n".join(json.dumps(ev) for pair in pairs56 for ev in pair) + "\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="Stage 2 take .* was dispatched before all 5 Stage 1"):
        verify_published_run2_study(study_id=sid, repo_root=r_sw56, experiments_root=e_sw56)

    # 3C. Verified Stage 1 cache hit (Take 1 satisfied from cache without new dispatch) ACCEPTED!
    r_ch = tmp_path / "stage1_cache_hit"
    shutil.copytree(repo, r_ch)
    e_ch = r_ch / "data/eval/experiments"
    sdir_ch = e_ch / sid
    t1_tid = f"{sid}__anchor_A__seed_42__drums0_in12"
    t1_mf_p = sdir_ch / "attempts" / t1_tid / f"{t1_tid}__attempt_1" / "manifest.json"
    t1_mf = json.loads(t1_mf_p.read_text("utf-8"))
    t1_mf["cached"] = True
    t1_mf["reservation_id"] = None
    t1_mf["budget_charged"] = False
    t1_mf_p.write_text(json.dumps(t1_mf, indent=2), encoding="utf-8")

    led_ch = sdir_ch / "_budget/render_budget.jsonl"
    evs_ch = [json.loads(ln) for ln in led_ch.read_text("utf-8").splitlines() if ln.strip()]
    pairs_ch = [evs_ch[i : i + 2] for i in range(0, len(evs_ch), 2)][1:]  # drop Take 1 dispatch
    for slot_idx, pair in enumerate(pairs_ch, 1):
        pair[0]["slot_number"] = slot_idx
    led_ch.write_text(
        "\n".join(json.dumps(ev) for pair in pairs_ch for ev in pair) + "\n", encoding="utf-8"
    )
    bs_p = sdir_ch / "block_summary.json"
    bs_doc = json.loads(bs_p.read_text("utf-8"))
    bs_doc["budget_summary"]["new_renders_used"] = 15
    bs_p.write_text(json.dumps(bs_doc, indent=2), encoding="utf-8")
    cmp_p = sdir_ch / "comparisons/v1.0.1/run2_paired_block_summary.json"
    cmp_doc = json.loads(cmp_p.read_text("utf-8"))
    cmp_doc["payload"]["budget_summary"]["new_renders_used"] = 15
    cmp_p.write_text(json.dumps(cmp_doc, indent=2), encoding="utf-8")
    rep_p = sdir_ch / "report.md"
    rep_p.write_text(rep_p.read_text("utf-8").replace("`16/16`", "`15/16`"), encoding="utf-8")
    ExperimentCatalog(e_ch, repo_root=r_ch).rebuild_from_disk()

    v_ch = verify_published_run2_study(study_id=sid, repo_root=r_ch, experiments_root=e_ch)
    assert v_ch["verified"] is True and v_ch["budget_dispatched"] == 15
    assert v_ch["takes_verified"] == 16

    # 3D. Missing Stage 1 gate evidence (`block1_anchor_A_s42.passed=False`) REJECTED!
    r_g = tmp_path / "bad_s1_gate"
    shutil.copytree(repo, r_g)
    e_g = r_g / "data/eval/experiments"
    sdir_g = e_g / sid
    s1_p = sdir_g / "stage1_gate.json"
    s1_doc = json.loads(s1_p.read_text("utf-8"))
    s1_doc["block1_anchor_A_s42"]["passed"] = False
    s1_p.write_text(json.dumps(s1_doc, indent=2), encoding="utf-8")
    s1_cmp_p = sdir_g / "comparisons/v1.0.1/stage1_pre_expansion_gate.json"
    s1_cmp = json.loads(s1_cmp_p.read_text("utf-8"))
    s1_cmp["payload"]["block1_anchor_A_s42"]["passed"] = False
    s1_cmp_p.write_text(json.dumps(s1_cmp, indent=2), encoding="utf-8")
    ExperimentCatalog(e_g, repo_root=r_g).rebuild_from_disk()
    with pytest.raises(AssertionError):
        verify_published_run2_study(study_id=sid, repo_root=r_g, experiments_root=e_g)


def test_m3_final4_verifier_recomputes_headroom_and_validates_report_substantively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex M3 Final Review Lower-Priority verification scope regressions:
    - Tampering `delivered_audition_headroom_summary` to -52 dBFS / -50 dBTP (+ SQLite rebuild)
      MUST be rejected via full independent measurement of all delivered PCM16 audition views.
    - Replacing `report.md` with unrelated text > 100 chars without blind IDs MUST be rejected.
    - Historical pre-addendum `report.md` format is accepted ONLY when paired with its verified
      additive remediation erratum, and rejected without it or if any metric cell is altered.
    """
    make_driver = _install_fake_drive_and_driver(monkeypatch)
    repo, exp_root = _setup_fake_run0_and_run1_env(tmp_path / "base")
    sid = "run2_f4_scope"
    drv = make_driver(exp_root / sid / "_budget/render_budget.jsonl", max_renders=16)
    run_m3_screen(
        repo_root=repo,
        experiments_root=exp_root,
        practice_studio_root=repo,
        study_id=sid,
        reuse_bundle_from="run1_handoff_parity_v1",
        model_name="fake_m3_model",
        max_new_renders=16,
        driver_override=drv,
    )

    # 4A. Publish remediation addendum -> passes with `delivered_headroom_recomputed=True`;
    #     tampering peaks to -52 dBFS / -50 dBTP + SQLite rebuild MUST fail loudly!
    r_hr = tmp_path / "bad_headroom"
    shutil.copytree(repo, r_hr)
    e_hr = r_hr / "data/eval/experiments"
    pub = publish_run2_remediation_addendum(study_id=sid, repo_root=r_hr, experiments_root=e_hr)
    v_ok = verify_published_run2_study(study_id=sid, repo_root=r_hr, experiments_root=e_hr)
    assert v_ok["verified"] is True
    assert v_ok["remediation_correction_verified"] is True
    assert v_ok["delivered_headroom_recomputed"] is True
    assert v_ok["report_verification_mode"] == "current"

    corr_p = Path(pub["comparison_path"])
    corr_doc = json.loads(corr_p.read_text("utf-8"))
    hr = corr_doc["payload"]["delivered_audition_headroom_summary"]
    hr["max_delivered_sample_peak_dbfs"] = -52.0
    hr["max_delivered_true_peak_4x_dbtp"] = -50.0
    corr_p.write_text(json.dumps(corr_doc, indent=2), encoding="utf-8")
    ExperimentCatalog(e_hr, repo_root=r_hr).rebuild_from_disk()
    with pytest.raises(AssertionError, match="differs from independently measured"):
        verify_published_run2_study(study_id=sid, repo_root=r_hr, experiments_root=e_hr)

    # 4B. Unrelated report text (> 100 chars, zero blind clip IDs) MUST be rejected!
    r_rep = tmp_path / "unrelated_report"
    shutil.copytree(repo, r_rep)
    e_rep = r_rep / "data/eval/experiments"
    (e_rep / sid / "report.md").write_text(
        "A completely unrelated report. " * 8 + "\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="disagrees substantively"):
        verify_published_run2_study(study_id=sid, repo_root=r_rep, experiments_root=e_rep)

    # 4C. Historical pre-addendum report fixture: REJECTED without verified addendum, ACCEPTED
    #     with verified addendum, and REJECTED again if any numeric cell is tampered!
    r_hist = tmp_path / "historical_report"
    shutil.copytree(repo, r_hist)
    e_hist = r_hist / "data/eval/experiments"
    sdir_hist = e_hist / sid
    design_h = json.loads((sdir_hist / "design.json").read_text("utf-8"))
    bs_h = json.loads((sdir_hist / "block_summary.json").read_text("utf-8"))
    aud_h = json.loads((sdir_hist / "audition/public_queue.json").read_text("utf-8"))
    hist_md = render_run2_report_md(
        study_id=sid,
        extractor_version="v1.0.1",
        design=design_h,
        block_summary=bs_h,
        catalog_summary={
            "db_path": "data/eval/experiments/catalog.sqlite",
            "studies_count": 3,
            "studies": [],
            "attempts_count": 67,
            "rebuild_identities_verified": True,
        },
        audition_public_summary={
            "total_clips": aud_h["total_clips"],
            "hidden_repeats_count": aud_h["hidden_repeats_count"],
            "target_lufs": aud_h["target_lufs"],
            "true_peak_ceiling_dbtp": aud_h["true_peak_ceiling_dbtp"],
        },
        historical_pre_addendum_format=True,
    )
    (sdir_hist / "report.md").write_text(hist_md, encoding="utf-8")
    # Without additive erratum, historical format MUST NOT pass
    with pytest.raises(AssertionError, match="disagrees substantively"):
        verify_published_run2_study(study_id=sid, repo_root=r_hist, experiments_root=e_hist)

    # Publish verified addendum cleanly (temporarily restore current report to publish, then set
    # historical report to mirror preserved Run 2 pre-addendum state)
    (sdir_hist / "report.md").write_text(
        (exp_root / sid / "report.md").read_text("utf-8"), encoding="utf-8"
    )
    publish_run2_remediation_addendum(study_id=sid, repo_root=r_hist, experiments_root=e_hist)
    (sdir_hist / "report.md").write_text(hist_md, encoding="utf-8")
    v_hist = verify_published_run2_study(study_id=sid, repo_root=r_hist, experiments_root=e_hist)
    assert v_hist["verified"] is True
    assert v_hist["report_verification_mode"] == "historical_with_verified_addendum"

    # Altering one numeric metric cell in historical report MUST still fail loudly!
    tampered_hist = hist_md.replace("`anchor_A__seed_42`", "`anchor_A__seed_99`", 1)
    (sdir_hist / "report.md").write_text(tampered_hist, encoding="utf-8")
    with pytest.raises(AssertionError, match="disagrees substantively"):
        verify_published_run2_study(study_id=sid, repo_root=r_hist, experiments_root=e_hist)
