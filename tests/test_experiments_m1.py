"""CPU-only unit tests for M1 (bundle, Drive bridge oracle, schedules, & parity checks)."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE
from mrt3_goose.experiments.bundle import (
    BUNDLE_FRAMES,
    PRIMARY_SEGMENTS,
    RUN_TOTAL_FRAMES,
    SHIFTED_SEGMENTS,
    _write_float32_wav,
    build_4bar_source_bundle,
    build_source_bundle_from_arrays,
    reuse_verified_bundle,
    synth_4bar_a_dorian_guitar,
    verify_published_bundle,
)
from mrt3_goose.experiments.catalog import INPUT_PROVENANCE_SCHEMA, ExperimentCatalog
from mrt3_goose.experiments.drive_bridge import (
    reconstruct_expected_model_send,
    simulate_give_me_space_envelope,
    verify_and_stitch_drive_evidence,
)
from mrt3_goose.experiments.mlx_driver import (
    FRAME_HOP_SAMPLES,
    OfflineMlxDriver,
    compile_performance_schedule,
    compute_code_snapshot_digest,
    compute_earliest_actual_divergence,
    validate_cfg_scales,
    verify_mlxfn_step_args,
)
from mrt3_goose.experiments.run1 import (
    _verify_controls_jsonl_file,
    run_m1_handoff_parity,
)
from mrt3_goose.experiments.schema import (
    atomic_write_json,
    sha256_array,
    sha256_bytes,
    sha256_file,
    sha256_pcm_48k,
)

SR = TARGET_SAMPLE_RATE


def test_m1_modules_have_no_top_level_mlx_import() -> None:
    assert "mlx" not in sys.modules
    assert "mlx.core" not in sys.modules


def test_4bar_source_bundle_headroom_seam_and_staged_fixtures(tmp_path: Path) -> None:
    guitar = synth_4bar_a_dorian_guitar(bpm=120.0, bars=4, seed=900)
    assert guitar.shape == (BUNDLE_FRAMES, 2)
    assert np.isfinite(guitar).all()
    # Seamless loop check: zero click at start/end boundary
    assert float(np.max(np.abs(guitar[0] - guitar[-1]))) < 1e-4

    t = np.arange(BUNDLE_FRAMES, dtype=np.float64) / float(SR)
    pad = np.stack([0.05 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1).astype(np.float32)
    drums = np.stack([0.03 * np.sin(2.0 * np.pi * 110.0 * t)] * 2, axis=1).astype(np.float32)

    study_dir = tmp_path / "study_m1"
    manifest = build_source_bundle_from_arrays(
        study_dir=study_dir,
        guitar_48k=guitar,
        pad_48k=pad,
        drums_48k=drums,
        repo_root=tmp_path,
    )
    assert manifest["frames"] == BUNDLE_FRAMES
    assert manifest["combined_unity_peak_dbfs"] < -1.0
    assert abs(manifest["stems"]["guitar"]["rms_dbfs"] - (-18.0)) < 0.02
    assert abs(manifest["stems"]["pad"]["rms_dbfs"] - (-24.0)) < 0.02
    assert abs(manifest["stems"]["drums"]["rms_dbfs"] - (-30.0)) < 0.02

    # Check staged Drive v1 fixture uses `fixture` key + exact SHA-256 digests
    fixture = json.loads((study_dir / "fixtures/run2.bundle.json").read_text("utf-8"))
    assert fixture["drive"] == 1
    assert fixture["fixture"] == "run2.bundle"
    assert len(fixture["ops"]) == 3
    for op in fixture["ops"]:
        assert op["op"] == "setup.mixer.wav"
        assert op["loop"] is True
        stem_path = study_dir / "fixtures" / op["file"]
        assert sha256_file(stem_path) == op["sha256"]

    # All 5 Run 1 scenarios are staged
    assert set(manifest["scenarios"].keys()) == {
        "unchanged_single",
        "unchanged_segmented",
        "duck_primary",
        "duck_shifted",
        "monitor_mute_control",
    }


def test_give_me_space_envelope_and_float32_oracle_exactness() -> None:
    env = simulate_give_me_space_envelope(
        total_frames=200_000,
        press_frame=48_000,
        release_frame=100_000,
        depth_db=-12.0,
        attack_seconds=0.5,
        release_seconds=1.0,
    )
    assert env.dtype == np.float32
    assert np.all(env[:48_000] == np.float32(1.0))
    expected_held = np.float32(10.0 ** (-12.0 / 20.0))
    # Attack finishes after 24,000 frames (at index 71,999 -> index 72,000 is held)
    assert abs(float(env[71_999]) - float(expected_held)) < 1e-6
    assert np.all(env[72_000:100_000] == expected_held)
    # Release finishes after 48,000 frames (at index 147,999 -> index 148,000+ is exact 1.0)
    assert abs(float(env[147_999]) - 1.0) < 1e-6
    assert np.all(env[148_000:] == np.float32(1.0))

    # Float32 bus-order oracle verifies monitor isolation & -12 dB drums drop
    g = np.full((4800, 2), 0.1, dtype=np.float32)
    p = np.full((4800, 2), 0.05, dtype=np.float32)
    d = np.full((4800, 2), 0.08, dtype=np.float32)
    m_u, mon_u = reconstruct_expected_model_send(
        guitar_loop=g, pad_loop=p, drums_loop=d, total_frames=160_000
    )
    m_d, mon_d = reconstruct_expected_model_send(
        guitar_loop=g,
        pad_loop=p,
        drums_loop=d,
        total_frames=160_000,
        duck_press_frame=48_000,
        duck_release_frame=100_000,
        duck_depth_db=-12.0,
    )
    assert np.array_equal(mon_u, mon_d)
    assert np.array_equal(m_u[:48_000], m_d[:48_000])
    assert np.array_equal(m_u[148_000:], m_d[148_000:])
    # In held region, guitar+pad unchanged while drums scaled by 10**(-12/20)
    held_diff = m_d[80_000, 0] - m_u[80_000, 0]
    exp_diff = np.float32(0.08) * (expected_held - np.float32(1.0))
    assert abs(float(held_diff) - float(exp_diff)) < 1e-6


def _encode_drive_f32_wav(stereo: np.ndarray) -> bytes:
    frames = int(stereo.shape[0])
    data_bytes = frames * 8
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sII4sI",
        b"RIFF",
        4 + 24 + 12 + 8 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        3,
        2,
        SR,
        SR * 8,
        8,
        32,
        b"fact",
        4,
        frames,
        b"data",
        data_bytes,
    )
    return hdr + np.ascontiguousarray(stereo, dtype="<f4").tobytes()


def _make_valid_drive_evidence(
    root_dir: Path,
    *,
    with_duck_hold: bool = False,
    n_frames: int = 4800,
    run_id: str = "r1",
    model_fill: float = 0.1,
) -> tuple[Path, Path, Path, np.ndarray, np.ndarray]:
    """Build a realistic self-contained Drive evidence dir matching Studio Drive v1 schema."""
    edir = root_dir / "ev"
    (edir / "audio").mkdir(parents=True, exist_ok=True)
    fix_p = root_dir / "fix.json"
    scen_p = root_dir / "scen.json"
    fix_p.write_text('{"drive":1,"fixture":"f","ops":[]}\n', encoding="utf-8")
    fix_sha = sha256_file(fix_p)

    if with_duck_hold:
        half = n_frames // 2
        scen_doc: dict[str, Any] = {
            "drive": 1,
            "name": "phase5.test.duck",
            "setup": [{"op": "setup.fixture", "name": "f"}],
            "steps": [
                {"id": "press-space", "op": "ui.press", "target": "mixer.space.hold"},
                {"id": "cap0", "op": "measure.capture", "as": "win0", "frames": half},
                {"id": "release-space", "op": "ui.release", "target": "mixer.space.hold"},
                {"id": "cap1", "op": "measure.capture", "as": "win1", "frames": n_frames - half},
            ],
            "finally": [{"op": "ui.releaseOwnedHolds"}],
        }
        cap_defs = [("cap0", "win0", 0, half), ("cap1", "win1", half, n_frames - half)]
    else:
        scen_doc = {
            "drive": 1,
            "name": "s",
            "setup": [{"op": "setup.fixture", "name": "f"}],
            "steps": [{"id": "cap0", "op": "measure.capture", "as": "win0", "frames": n_frames}],
            "finally": [{"op": "ui.releaseOwnedHolds"}],
        }
        cap_defs = [("cap0", "win0", 0, n_frames)]
    scen_p.write_text(json.dumps(scen_doc), encoding="utf-8")

    mod = np.full((n_frames, 2), model_fill, dtype=np.float32)
    mon = np.full((n_frames, 2), 0.05, dtype=np.float32)

    state_before = {
        "mixer.output.armed": False,
        "mixer.monitor.armed": False,
        "mixer.master.overloadLatched": False,
        "mixer.monitor.overloadLatched": False,
        "mixer.clock.frames": 0,
        "mixer.space.held": False,
        "mixer.space.currentOffsetDb": 0.0,
    }
    state_after = {**state_before, "mixer.clock.frames": n_frames}
    (edir / "state-before.json").write_text(json.dumps(state_before), encoding="utf-8")
    (edir / "state-after.json").write_text(json.dumps(state_after), encoding="utf-8")

    def _ch_sha(arr: np.ndarray, ch: int) -> str:
        return hashlib.sha256(np.ascontiguousarray(arr[:, ch], dtype="<f4").tobytes()).hexdigest()

    steps: list[dict[str, Any]] = [
        {
            "instanceId": "i1",
            "runId": run_id,
            "clientId": "c1",
            "operationId": "op0",
            "block": "SETUP",
            "step": "setup-1",
            "op": "setup.fixture",
            "command": {"id": "setup-1", "op": "setup.fixture", "name": "f"},
            "detail": {"fixture": "f", "sha256": fix_sha, "generation": 1},
            "ok": True,
            "startNanos": 1,
            "endNanos": 5,
            "startFrame": 0,
            "endFrame": 0,
            "fixtureGeneration": 1,
        }
    ]
    captures: dict[str, Any] = {}
    wav_artifacts: list[dict[str, Any]] = []
    ns = 10
    if with_duck_hold:
        steps.append(
            {
                "instanceId": "i1",
                "runId": run_id,
                "clientId": "c1",
                "operationId": "op_press",
                "block": "STEPS",
                "step": "press-space",
                "op": "ui.press",
                "command": {"id": "press-space", "op": "ui.press", "target": "mixer.space.hold"},
                "hold": {"id": "h1", "target": "mixer.space.hold", "state": "HELD"},
                "ok": True,
                "startNanos": ns,
                "endNanos": ns + 2,
                "startFrame": 0,
                "endFrame": 0,
                "fixtureGeneration": 1,
            }
        )
        ns += 5

    for i, (step_id, cname, s0, nf) in enumerate(cap_defs, 1):
        op_id = f"op_cap_{i}"
        cap_id = f"cap_{i}"
        m_seg = mod[s0 : s0 + nf]
        mon_seg = mon[s0 : s0 + nf]
        m_bytes = _encode_drive_f32_wav(m_seg)
        mon_bytes = _encode_drive_f32_wav(mon_seg)
        (edir / f"audio/{cname}.model.wav").write_bytes(m_bytes)
        (edir / f"audio/{cname}.monitor.wav").write_bytes(mon_bytes)

        taps_meta = {
            "model.left": {"pcmSha256": _ch_sha(m_seg, 0)},
            "model.right": {"pcmSha256": _ch_sha(m_seg, 1)},
            "monitor.left": {"pcmSha256": _ch_sha(mon_seg, 0)},
            "monitor.right": {"pcmSha256": _ch_sha(mon_seg, 1)},
        }
        steps.append(
            {
                "instanceId": "i1",
                "runId": run_id,
                "clientId": "c1",
                "operationId": op_id,
                "block": "STEPS",
                "step": step_id,
                "op": "measure.capture",
                "command": {"id": step_id, "op": "measure.capture", "as": cname, "frames": nf},
                "detail": {"startFrame": s0, "frames": nf, "capture": cname, "captureId": cap_id},
                "ok": True,
                "startNanos": ns,
                "endNanos": ns + 5,
                "startFrame": s0,
                "endFrame": s0 + nf,
                "fixtureGeneration": 1,
            }
        )
        ns += 10
        captures[cname] = {
            "id": cap_id,
            "operationId": op_id,
            "sampleRate": SR,
            "startFrame": s0,
            "frames": nf,
            "fixtureGeneration": 1,
            "taps": taps_meta,
        }
        wav_artifacts.extend(
            [
                {
                    "id": f"a_{cname}_mod",
                    "path": f"audio/{cname}.model.wav",
                    "bytes": len(m_bytes),
                    "sha256": sha256_bytes(m_bytes),
                    "capture": cname,
                    "tap": "model",
                    "captureId": cap_id,
                    "operationId": op_id,
                    "fixtureGeneration": 1,
                    "startFrame": s0,
                    "frames": nf,
                },
                {
                    "id": f"a_{cname}_mon",
                    "path": f"audio/{cname}.monitor.wav",
                    "bytes": len(mon_bytes),
                    "sha256": sha256_bytes(mon_bytes),
                    "capture": cname,
                    "tap": "monitor",
                    "captureId": cap_id,
                    "operationId": op_id,
                    "fixtureGeneration": 1,
                    "startFrame": s0,
                    "frames": nf,
                },
            ]
        )
        if with_duck_hold and i == 1:
            steps.append(
                {
                    "instanceId": "i1",
                    "runId": run_id,
                    "clientId": "c1",
                    "operationId": "op_rel",
                    "block": "STEPS",
                    "step": "release-space",
                    "op": "ui.release",
                    "command": {
                        "id": "release-space",
                        "op": "ui.release",
                        "target": "mixer.space.hold",
                    },
                    "hold": "h1",
                    "pressOperationId": "op_press",
                    "cleanup": "released",
                    "ok": True,
                    "startNanos": ns,
                    "endNanos": ns + 2,
                    "startFrame": s0 + nf,
                    "endFrame": s0 + nf,
                    "fixtureGeneration": 1,
                }
            )
            ns += 5

    steps.append(
        {
            "phase": "cleanup",
            "instanceId": "i1",
            "runId": run_id,
            "clientId": "c1",
            "operationId": "op_clean",
            "block": "CLEANUP",
            "step": "cleanup-1",
            "op": "ui.releaseOwnedHolds",
            "command": {"id": "cleanup-1", "op": "ui.releaseOwnedHolds"},
            "detail": {"released": []},
            "stages": {"accepted": True, "dispatched": {"releases": 0}},
            "ok": True,
            "startNanos": ns,
            "endNanos": ns + 2,
            "startFrame": n_frames,
            "endFrame": n_frames,
            "fixtureGeneration": 1,
        }
    )
    steps_bytes = ("\n".join(json.dumps(s) for s in steps) + "\n").encode("utf-8")
    (edir / "steps.jsonl").write_bytes(steps_bytes)

    artifacts = [
        {
            "id": "a_steps",
            "path": "steps.jsonl",
            "bytes": len(steps_bytes),
            "sha256": sha256_bytes(steps_bytes),
        },
        {
            "id": "a_sb",
            "path": "state-before.json",
            "bytes": (edir / "state-before.json").stat().st_size,
            "sha256": sha256_file(edir / "state-before.json"),
        },
        {
            "id": "a_sa",
            "path": "state-after.json",
            "bytes": (edir / "state-after.json").stat().st_size,
            "sha256": sha256_file(edir / "state-after.json"),
        },
        *wav_artifacts,
    ]
    manifest = {
        "result": "passed",
        "actor": "scenario",
        "params": {},
        "mode": "sim",
        "audio": "simulated",
        "hardware": "none",
        "screenshotPolicy": "omitted",
        "clock": {"mode": "drive", "sampleRate": SR, "endFrame": n_frames},
        "build": {"gitCommit": "abc1234"},
        "instanceId": "i1",
        "runId": run_id,
        "clientId": "c1",
        "scenario": {"name": scen_doc["name"], "sha256": sha256_file(scen_p)},
        "fixtures": {"f": fix_sha},
        "captures": captures,
        "artifacts": artifacts,
    }
    (edir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return edir, fix_p, scen_p, mod, mon


def _refresh_evidence_manifest_artifacts(edir: Path, manifest: dict[str, Any]) -> None:
    for item in manifest["artifacts"]:
        fp = edir / str(item["path"])
        raw = fp.read_bytes()
        item["bytes"] = len(raw)
        item["sha256"] = sha256_bytes(raw)
    (edir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_drive_evidence_verifier_catches_tampering_overload_and_png(tmp_path: Path) -> None:
    n = 4800
    edir, fix_p, scen_p, mod, mon = _make_valid_drive_evidence(
        tmp_path, with_duck_hold=False, n_frames=n
    )

    ok = verify_and_stitch_drive_evidence(
        edir,
        expected_fixture_name="f",
        expected_fixture_path=fix_p,
        expected_scenario_path=scen_p,
        expected_capture_names=["win0"],
        expected_total_frames=n,
        expected_git_commit="abc1234",
    )
    assert np.array_equal(ok["model_pcm"], mod)
    assert np.array_equal(ok["monitor_pcm"], mon)

    # Injecting a PNG violates screenshotPolicy
    (edir / "leak.png").write_bytes(b"PNG")
    with pytest.raises(AssertionError, match="PNG"):
        verify_and_stitch_drive_evidence(
            edir,
            expected_fixture_name="f",
            expected_fixture_path=fix_p,
            expected_scenario_path=scen_p,
            expected_capture_names=["win0"],
            expected_total_frames=n,
        )
    (edir / "leak.png").unlink()

    # Latching overload fails verification
    manifest = json.loads((edir / "manifest.json").read_text(encoding="utf-8"))
    state_after = json.loads((edir / "state-after.json").read_text(encoding="utf-8"))
    state_after["mixer.master.overloadLatched"] = True
    (edir / "state-after.json").write_text(json.dumps(state_after), encoding="utf-8")
    _refresh_evidence_manifest_artifacts(edir, manifest)
    with pytest.raises(AssertionError, match="overload latched"):
        verify_and_stitch_drive_evidence(
            edir,
            expected_fixture_name="f",
            expected_fixture_path=fix_p,
            expected_scenario_path=scen_p,
            expected_capture_names=["win0"],
            expected_total_frames=n,
        )


def test_performance_schedule_validation_boundary_args_and_earliest_divergence(
    tmp_path: Path,
) -> None:
    # Missing CFG key or unknown schedule field MUST fail loudly
    with pytest.raises(ValueError, match="missing required CFG keys"):
        validate_cfg_scales({"musiccoca": 1.4, "role": 3.6})
    with pytest.raises(ValueError, match="Unsupported/ignored fields"):
        compile_performance_schedule(
            {
                "num_frames": 724,
                "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                "mystery_knob": 99,
            }
        )

    sched = compile_performance_schedule(
        {
            "num_frames": 724,
            "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
            "window_audio_cfg": 0.6,
            "window_start_step": 400,
            "window_end_step": 525,
        },
        controls_out_path=tmp_path / "controls.jsonl",
    )
    assert (tmp_path / "controls.jsonl").is_file()
    assert sched["cfg_scales_per_frame"][399] == {"musiccoca": 1.4, "audio": 1.2, "role": 3.6}
    assert sched["cfg_scales_per_frame"][400] == {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}
    assert sched["cfg_scales_per_frame"][524] == {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}
    assert sched["cfg_scales_per_frame"][525] == {"musiccoca": 1.4, "audio": 1.2, "role": 3.6}

    # Verify direct _build_mlxfn_args inspection on a stub matching MagentaRTSystemA2AMlxfn
    class _FakeMrt:
        metadata = {"signature_has_dad_alpha": "true", "signature_num_float_scales": "3"}
        _TOKEN_OFFSET = 7

        def _style_tokens(self, style: list[int], k: int) -> list[int]:
            return list(style[:k]) + [-1] * (12 - k)

        def _build_mlxfn_args(
            self, cond: dict[str, Any], scales: dict[str, float], temp: float, top_k: int
        ) -> list[np.ndarray]:
            from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE

            style_v = list(cond.get(MUSICCOCA.key, [-1] * 12))
            audio_v = list(cond.get(INPUT_SPECTROSTREAM.key, [-1] * 8))
            role_v = list(cond.get(ROLE.key, [-1]))
            packed = (np.asarray(style_v + audio_v + role_v, dtype=np.int32) + 7).reshape(1, 1, 21)
            return [
                packed,
                np.array([temp], dtype=np.float32),
                np.array([top_k], dtype=np.int32),
                np.array([1.0], dtype=np.float32),
                np.array([scales["musiccoca"]], dtype=np.float32),
                np.array([scales["audio"]], dtype=np.float32),
                np.array([scales["role"]], dtype=np.float32),
            ]

    toks = np.zeros((724, 8), dtype=np.int32)
    check = verify_mlxfn_step_args(
        _FakeMrt(),
        guitar_tokens=toks,
        style_codes_raw=[634, 805, 809, 565],
        schedule=sched,
        check_steps=(399, 400, 524, 525),
    )
    assert [check["verified_args_by_step"][str(s)]["audio"] for s in (399, 400, 524, 525)] == [
        1.2,
        0.6,
        0.6,
        1.2,
    ]

    # Earliest actual effective divergence picks step 399 (token priming) over step 400 (CFG)
    toks_b = toks.copy()
    toks_b[399, 0] = 7
    sched_const = compile_performance_schedule(
        {
            "num_frames": 724,
            "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
            "window_audio_cfg": 1.2,
        }
    )
    div = compute_earliest_actual_divergence(
        tokens_a=toks,
        tokens_b=toks_b,
        cfg_per_frame_a=sched_const["cfg_scales_per_frame"],
        cfg_per_frame_b=sched["cfg_scales_per_frame"],
        nominal_intervention_sec=16.0,
    )
    assert div["earliest_actual_effective_step"] == 399
    assert div["earliest_actual_effective_step_source"] == "first_input_token_diff_step"
    assert div["causal_cutoff"]["effective_divergence_sec"] == 15.92


# ------------------------------------------------------------------ Gate B Review Regressions


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_gate_b_finding1_published_study_protection_bundle_determinism_and_failure_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate B Finding 1: protect published studies before ANY write, deterministic WAVs,
    verified bundle reuse, and durable failure recording on fresh studies.
    """
    # 1. Deterministic float32 WAV writer: writing identical PCM >1.1 s apart yields exact hash!
    pcm = np.linspace(-0.2, 0.2, 9600, dtype=np.float32).reshape(4800, 2)
    w1 = tmp_path / "det1.wav"
    w2 = tmp_path / "det2.wav"
    i1 = _write_float32_wav(w1, pcm)
    time.sleep(1.1)
    i2 = _write_float32_wav(w2, pcm)
    assert i1["file_sha256"] == i2["file_sha256"]
    assert i1["pcm_sha256"] == i2["pcm_sha256"]

    # 2. Build a disposable published study snapshot (including depth_6db/manifest.json!)
    exp_root = tmp_path / "experiments"
    sid = "published_run1_copy"
    study_dir = exp_root / sid
    guitar = synth_4bar_a_dorian_guitar(bpm=120.0, bars=4, seed=900)
    t = np.arange(BUNDLE_FRAMES, dtype=np.float64) / float(SR)
    pad = np.stack([0.05 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1).astype(np.float32)
    drums = np.stack([0.03 * np.sin(2.0 * np.pi * 110.0 * t)] * 2, axis=1).astype(np.float32)
    build_source_bundle_from_arrays(
        study_dir=study_dir,
        guitar_48k=guitar,
        pad_48k=pad,
        drums_48k=drums,
        repo_root=tmp_path,
        experiments_root=exp_root,
    )
    depth_manifest = study_dir / "drive_evidence" / "depth_check" / "depth_6db" / "manifest.json"
    depth_manifest.parent.mkdir(parents=True, exist_ok=True)
    depth_manifest.write_text('{"result": "passed", "preserved": true}\n', encoding="utf-8")
    (study_dir / "parity_summary.json").write_text('{"verified": true}\n', encoding="utf-8")
    (study_dir / "report.md").write_text("# Published Report\n", encoding="utf-8")
    cat = ExperimentCatalog(exp_root, repo_root=tmp_path)
    cat.register_study(sid, {"milestone": "M1_Run1"})

    snap_before = _snapshot_tree(study_dir)

    # Track that ZERO Drive or MLX calls ever execute when published study is targeted
    drive_calls = 0
    render_calls = 0

    def _boom_drive(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal drive_calls
        drive_calls += 1
        raise RuntimeError("simulated Drive failure")

    def _boom_render(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal render_calls
        render_calls += 1
        raise AssertionError("MLX render must NEVER run on a published study!")

    monkeypatch.setattr("mrt3_goose.experiments.run1.run_drive_scenario", _boom_drive)
    monkeypatch.setattr("mrt3_goose.experiments.run1.OfflineMlxDriver.render_take", _boom_render)
    monkeypatch.setattr(
        "mrt3_goose.experiments.bundle.render_groovelab_stems",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("GuideLab must NOT run!")),
    )

    # Entry point 1: build_4bar_source_bundle MUST refuse before creating/touching ANY file
    with pytest.raises(FileExistsError, match="published"):
        build_4bar_source_bundle(study_dir, repo_root=tmp_path, experiments_root=exp_root)
    assert _snapshot_tree(study_dir) == snap_before

    # Entry point 2: run_m1_handoff_parity MUST refuse before removing depth_6db/manifest.json
    with pytest.raises(FileExistsError, match="published"):
        run_m1_handoff_parity(
            repo_root=tmp_path,
            experiments_root=exp_root,
            practice_studio_root=tmp_path,
            study_id=sid,
        )
    assert _snapshot_tree(study_dir) == snap_before
    assert drive_calls == 0 and render_calls == 0

    # CLI entry points (`scripts/mrt3_experiments.py` build-bundle & run1) ALSO refuse untouched
    import importlib.util

    cli_spec = importlib.util.spec_from_file_location(
        "mrt3_experiments_cli_test", Path("scripts/mrt3_experiments.py").resolve()
    )
    assert cli_spec is not None and cli_spec.loader is not None
    cli_mod = importlib.util.module_from_spec(cli_spec)
    cli_spec.loader.exec_module(cli_mod)
    for sub_argv in (
        [
            "--repo-root",
            str(tmp_path),
            "--experiments-root",
            str(exp_root),
            "build-bundle",
            "--study-id",
            sid,
        ],
        [
            "--repo-root",
            str(tmp_path),
            "--experiments-root",
            str(exp_root),
            "run1",
            "--study-id",
            sid,
            "--practice-studio-root",
            str(tmp_path),
        ],
    ):
        with pytest.raises(FileExistsError, match="published"):
            cli_mod.main(sub_argv)
    assert _snapshot_tree(study_dir) == snap_before
    assert drive_calls == 0 and render_calls == 0

    # Read-only verify_published_bundle leaves published study byte-exact
    v_bundle = verify_published_bundle(study_dir)
    assert v_bundle["fixture_name"] == "run2.bundle"
    assert _snapshot_tree(study_dir) == snap_before

    # Reuse verified bundle by hash into a brand-new study dir without mutating source
    reused_dir = exp_root / "fresh_reused_study"
    reused = reuse_verified_bundle(
        study_dir, reused_dir, repo_root=tmp_path, experiments_root=exp_root
    )
    assert reused["fixture_sha256"] == v_bundle["fixture_sha256"]
    assert reused["stems"]["pad"]["file_sha256"] == v_bundle["stems"]["pad"]["file_sha256"]
    assert _snapshot_tree(study_dir) == snap_before

    # 3. Simulated failure on a FRESH study records pending + durable failure and keeps prior intact
    fresh_sid = "fresh_failing_study"
    monkeypatch.setattr("mrt3_goose.experiments.run1._drive_git_commit", lambda _p: "deadbee")
    monkeypatch.setattr("mrt3_goose.experiments.run1._git_head", lambda _p: "cafebabe")
    monkeypatch.setattr(
        "mrt3_goose.experiments.run1._run_depth_cli_audit",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("simulated Drive failure")),
    )
    with pytest.raises(RuntimeError, match="simulated Drive failure"):
        run_m1_handoff_parity(
            repo_root=tmp_path,
            experiments_root=exp_root,
            practice_studio_root=tmp_path,
            study_id=fresh_sid,
            reuse_bundle_from=sid,
        )
    fresh_dir = exp_root / fresh_sid
    assert not (fresh_dir / "design.json").exists(), "Failed run must NOT publish design.json!"
    fails_1 = cat.list_failures(study_id=fresh_sid)
    assert len(fails_1) == 1
    assert fails_1[0]["failure_code"] == "RuntimeError"
    assert fails_1[0]["failure_stage"] == "depth_audit"
    first_attempt_id = fails_1[0]["attempt_id"]

    # A second failed run allocates a fresh attempt and preserves the first failed attempt intact
    with pytest.raises(RuntimeError, match="simulated Drive failure"):
        run_m1_handoff_parity(
            repo_root=tmp_path,
            experiments_root=exp_root,
            practice_studio_root=tmp_path,
            study_id=fresh_sid,
            reuse_bundle_from=sid,
        )
    fails_2 = cat.list_failures(study_id=fresh_sid)
    assert len(fails_2) == 2
    assert any(f["attempt_id"] == first_attempt_id for f in fails_2)
    # Catalog rebuild preserves both durable failure records
    cat.rebuild_from_disk()
    assert len(cat.list_failures(study_id=fresh_sid)) == 2


def test_gate_b_finding2_render_cache_strict_identity_code_snapshot_and_corruption(
    tmp_path: Path,
) -> None:
    """Gate B Finding 2: enforce full cache identity (state, MusicCoCa, code snapshot,
    recomputed controls, WAV/PCM/token hashes & format/range) and budget accounting.
    """
    # 1. Code snapshot digest detects dirty/untracked file edits even without git commit changes
    fake_repo = tmp_path / "repo"
    (fake_repo / "src/mrt3_goose/experiments").mkdir(parents=True)
    tracked_py = fake_repo / "src/mrt3_goose/experiments/dummy.py"
    tracked_py.write_text("X = 1\n", encoding="utf-8")
    snap1 = compute_code_snapshot_digest(fake_repo)
    tracked_py.write_text("X = 2\n", encoding="utf-8")
    snap2 = compute_code_snapshot_digest(fake_repo)
    assert snap1["code_snapshot_sha256"] != snap2["code_snapshot_sha256"]

    # 2. Stubbed OfflineMlxDriver with full cache identity & budget enforcement
    n_frames = 4
    toks = np.arange(n_frames * 8, dtype=np.int32).reshape(n_frames, 8) % 1024
    sched = compile_performance_schedule(
        {
            "num_frames": n_frames,
            "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
            "window_audio_cfg": 1.2,
            "window_start_step": 0,
            "window_end_step": n_frames,
        }
    )

    class _StubRunner:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def render_batch1(
            self,
            *,
            out_wav_path: Path,
            out_q0_path: Path,
            out_all_tokens_path: Path,
            overwrite: bool,
            **kwargs: Any,
        ) -> tuple[np.ndarray, np.ndarray, bool, float]:
            # Inner runner intentionally simulates a naive inner cache if overwrite=False!
            self.calls.append({"overwrite": overwrite, "kwargs": kwargs})
            assert overwrite is True, "Outer cache miss MUST force overwrite=True on inner runner!"
            pcm = np.full((n_frames * FRAME_HOP_SAMPLES, 2), 0.125, dtype=np.float32)
            sf.write(str(out_wav_path), pcm, SR, subtype="PCM_16", format="WAV")
            all_c = np.arange(n_frames * 12, dtype=np.int32).reshape(n_frames, 12) % 1024
            q0 = all_c[:, 0].copy()
            np.save(out_q0_path, q0)
            np.save(out_all_tokens_path, all_c)
            return pcm, q0, False, 0.01

    stub = _StubRunner()
    driver = OfflineMlxDriver(mlxfn_name="fake_model", max_new_renders=6)
    driver._runner = stub
    driver._digests = {
        "mlxfn_name": "fake_model",
        "priming_policy": "zero_initial_state_step_encoder_1frame_discard",
        "model_files_sha256": {
            "fake_model.mlxfn": "aaa111",
            "fake_model_state.safetensors": "state_v1",
        },
        "spectrostream_files_sha256": {
            "spectrostream_encoder_step.mlxfn": "ss_v1",
            "spectrostream_encoder_step_state.safetensors": "ss_state_v1",
        },
        "musiccoca_files_sha256": {
            "audio_preprocessor.tflite": "mc_pre_v1",
            "music_encoder.tflite": "mc_enc_v1",
            "pretrained_vector_quantizer.tflite": "mc_vq_v1",
        },
        "mrt3_goose_git_commit": "abc123",
        "code_snapshot_sha256": "code_v1",
    }

    out_dir = tmp_path / "take1"
    # Cold render -> miss (budget 1/6)
    r1 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r1["cached"] is False
    assert driver.new_renders_used == 1 and len(stub.calls) == 1

    # Identical repeat -> valid cache hit (zero runner calls, budget stays 1/6!)
    r2 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r2["cached"] is True
    assert r2["pcm_sha256"] == r1["pcm_sha256"]
    assert driver.new_renders_used == 1 and len(stub.calls) == 1

    # Mutate initial-state digest -> MUST miss & re-render (budget 2/6)
    driver._digests["model_files_sha256"]["fake_model_state.safetensors"] = "state_v2"
    r3 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r3["cached"] is False and r3["cache_miss_reason"] == "cache_key_sha256_mismatch"
    assert driver.new_renders_used == 2

    # Mutate MusicCoCa digest -> MUST change outer key & miss (budget 3/6)
    driver._digests["musiccoca_files_sha256"]["music_encoder.tflite"] = "mc_enc_v2"
    r4 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r4["cached"] is False
    assert r4["cache_key"]["cache_key_sha256"] != r3["cache_key"]["cache_key_sha256"]
    assert driver.new_renders_used == 3

    # Flip 1 sample byte inside cached WAV -> MUST detect corruption & reject cache hit (budget 4/6)
    wav_path = out_dir / "42_take.wav"
    raw_wav = bytearray(wav_path.read_bytes())
    raw_wav[-1] ^= 0xFF
    wav_path.write_bytes(bytes(raw_wav))
    r5 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r5["cached"] is False and r5["cache_miss_reason"] == "wav_file_sha256_mismatch"
    assert driver.new_renders_used == 4

    # Corrupt codebook array (out-of-range token) -> MUST reject cache hit (budget 5/6)
    all_path = out_dir / "42_take_all.npy"
    bad_codes = np.load(all_path)
    bad_codes[0, 1] = 2048  # outside [0, 1024)
    np.save(all_path, bad_codes)
    r6 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r6["cached"] is False and "artifact_validation_failed" in str(r6["cache_miss_reason"])
    assert driver.new_renders_used == 5

    # Mutating cfg_scales_per_frame with a stale schedule["controls_sha256"] MUST still miss (6/6)
    tampered_sched = {
        **sched,
        "cfg_scales_per_frame": [
            {**sched["cfg_scales_per_frame"][0], "audio": 0.6},
            *sched["cfg_scales_per_frame"][1:],
        ],
        # Intentionally leave sched["controls_sha256"] stale!
    }
    r7 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=tampered_sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_take",
        bypass_cache=False,
    )
    assert r7["cached"] is False and driver.new_renders_used == 6

    # Budget exhausted (6/6): next cache miss MUST raise RuntimeError BEFORE calling runner!
    driver._digests["code_snapshot_sha256"] = "code_v2"
    with pytest.raises(RuntimeError, match="render budget exhausted"):
        driver.render_take(
            guitar_tokens=toks,
            style_codes_raw=[1, 2, 3, 4],
            schedule=tampered_sched,
            seed=42,
            out_dir=out_dir,
            take_stem="42_take",
            bypass_cache=False,
        )
    assert len(stub.calls) == 6


def test_gate_b_finding3_drive_verifier_rejects_all_four_inconsistent_scenarios(
    tmp_path: Path,
) -> None:
    """Gate B Finding 3: turn all four reproduced Drive evidence mutations into permanent
    negative tests (updating ordinary artifact sizes/hashes after edits, leaving WAVs untouched).
    """
    n = 4800
    base_dir = tmp_path / "base"
    edir0, fix_p, scen_p, _mod, _mon = _make_valid_drive_evidence(
        base_dir, with_duck_hold=True, n_frames=n
    )
    # Valid baseline passes cleanly
    ok = verify_and_stitch_drive_evidence(
        edir0,
        expected_fixture_name="f",
        expected_fixture_path=fix_p,
        expected_scenario_path=scen_p,
        expected_capture_names=["win0", "win1"],
        expected_total_frames=n,
        expected_git_commit="abc1234",
    )
    assert ok["fixture_generation"] == 1

    # Mutation 1: Unexpected `params: {"depthDb": -6}` for a scenario taking none
    m1 = tmp_path / "mut1_params"
    shutil.copytree(edir0, m1)
    man1 = json.loads((m1 / "manifest.json").read_text(encoding="utf-8"))
    man1["params"] = {"depthDb": -6}
    _refresh_evidence_manifest_artifacts(m1, man1)
    with pytest.raises(AssertionError, match="Unexpected scenario params"):
        verify_and_stitch_drive_evidence(
            m1,
            expected_fixture_name="f",
            expected_fixture_path=fix_p,
            expected_scenario_path=scen_p,
            expected_capture_names=["win0", "win1"],
            expected_total_frames=n,
            expected_git_commit="abc1234",
        )

    # Mutation 2: Missing explicit `ui.release` journal entry
    m2 = tmp_path / "mut2_missing_release"
    shutil.copytree(edir0, m2)
    lines2 = [
        line
        for line in (m2 / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("op") != "ui.release"
    ]
    (m2 / "steps.jsonl").write_text("\n".join(lines2) + "\n", encoding="utf-8")
    man2 = json.loads((m2 / "manifest.json").read_text(encoding="utf-8"))
    _refresh_evidence_manifest_artifacts(m2, man2)
    with pytest.raises(AssertionError, match="steps.jsonl count"):
        verify_and_stitch_drive_evidence(
            m2,
            expected_fixture_name="f",
            expected_fixture_path=fix_p,
            expected_scenario_path=scen_p,
            expected_capture_names=["win0", "win1"],
            expected_total_frames=n,
            expected_git_commit="abc1234",
        )

    # Mutation 3: Final state-after has mixer.space.held=true and currentOffsetDb=-12
    m3 = tmp_path / "mut3_held_after"
    shutil.copytree(edir0, m3)
    sa3 = json.loads((m3 / "state-after.json").read_text(encoding="utf-8"))
    sa3["mixer.space.held"] = True
    sa3["mixer.space.currentOffsetDb"] = -12.0
    (m3 / "state-after.json").write_text(json.dumps(sa3), encoding="utf-8")
    man3 = json.loads((m3 / "manifest.json").read_text(encoding="utf-8"))
    _refresh_evidence_manifest_artifacts(m3, man3)
    with pytest.raises(AssertionError, match="still held"):
        verify_and_stitch_drive_evidence(
            m3,
            expected_fixture_name="f",
            expected_fixture_path=fix_p,
            expected_scenario_path=scen_p,
            expected_capture_names=["win0", "win1"],
            expected_total_frames=n,
            expected_git_commit="abc1234",
        )

    # Mutation 4: Fixture generation 68 on captures, ops, and WAVs while setup.fixture still says 1
    m4 = tmp_path / "mut4_gen68"
    shutil.copytree(edir0, m4)
    events4 = [
        json.loads(line)
        for line in (m4 / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for ev in events4:
        if ev.get("op") == "measure.capture":
            ev["fixtureGeneration"] = 68
    (m4 / "steps.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events4) + "\n", encoding="utf-8"
    )
    man4 = json.loads((m4 / "manifest.json").read_text(encoding="utf-8"))
    for cap in man4["captures"].values():
        cap["fixtureGeneration"] = 68
    for art in man4["artifacts"]:
        if str(art["path"]).endswith(".wav"):
            art["fixtureGeneration"] = 68
    _refresh_evidence_manifest_artifacts(m4, man4)
    with pytest.raises(AssertionError, match="fixtureGeneration 68 != setup.fixture generation 1"):
        verify_and_stitch_drive_evidence(
            m4,
            expected_fixture_name="f",
            expected_fixture_path=fix_p,
            expected_scenario_path=scen_p,
            expected_capture_names=["win0", "win1"],
            expected_total_frames=n,
            expected_git_commit="abc1234",
        )


def test_gate_b_finding3_real_run1_five_scenarios_pass_if_present() -> None:
    """Keep all five real saved Run 1 Drive runs passing read-only when present on disk."""
    sd = Path("data/eval/experiments/run1_handoff_parity_v1")
    if not (sd / "bundle.json").is_file() or not (sd / "parity_summary.json").is_file():
        pytest.skip("Saved run1_handoff_parity_v1 evidence not present in this checkout")
    bundle = verify_published_bundle(sd)
    parity = json.loads((sd / "parity_summary.json").read_text(encoding="utf-8"))
    fx = sd / "fixtures" / f"{bundle['fixture_name']}.json"
    specs = [
        ("unchanged_single", ["full_29s"]),
        ("unchanged_segmented", [n for n, _ in PRIMARY_SEGMENTS]),
        ("duck_primary", [n for n, _ in PRIMARY_SEGMENTS]),
        ("duck_shifted", [n for n, _ in SHIFTED_SEGMENTS]),
        ("monitor_mute_control", ["full_29s"]),
    ]
    for key, caps in specs:
        scen_path = sd / "fixtures" / "scenarios" / bundle["scenarios"][key]["filename"]
        res = verify_and_stitch_drive_evidence(
            sd / "drive_evidence" / key,
            expected_fixture_name=bundle["fixture_name"],
            expected_fixture_path=fx,
            expected_scenario_path=scen_path,
            expected_capture_names=caps,
            expected_total_frames=RUN_TOTAL_FRAMES,
            expected_git_commit=parity["practice_studio_git_commit"],
        )
        assert res["model_pcm_sha256"] == parity["drive_runs"][key]["model_pcm_sha256"]


def test_gate_b_finding4_attempt_input_provenance_resolution_and_swap_rejection(
    tmp_path: Path,
) -> None:
    """Gate B Finding 4: resolve the exact model input from each attempt ID (both inline M3
    and external versioned M1 index) and strictly reject swapped links.
    """
    n = 4800
    exp_root = tmp_path / "experiments"
    cat = ExperimentCatalog(exp_root, repo_root=tmp_path)

    # Create two distinct Drive evidence dirs: unchanged (0.1) vs duck (0.2)
    u_dir, _ufix, uscen, u_mod, _umon = _make_valid_drive_evidence(
        tmp_path / "u_src", with_duck_hold=False, n_frames=n, run_id="r_unchanged", model_fill=0.1
    )
    d_dir, _dfix, dscen, d_mod, _dmon = _make_valid_drive_evidence(
        tmp_path / "d_src", with_duck_hold=True, n_frames=n, run_id="r_duck", model_fill=0.2
    )

    u_ver = verify_and_stitch_drive_evidence(
        u_dir,
        expected_fixture_name="f",
        expected_fixture_path=tmp_path / "u_src/fix.json",
        expected_scenario_path=uscen,
        expected_capture_names=["win0"],
        expected_total_frames=n,
    )
    d_ver = verify_and_stitch_drive_evidence(
        d_dir,
        expected_fixture_name="f",
        expected_fixture_path=tmp_path / "d_src/fix.json",
        expected_scenario_path=dscen,
        expected_capture_names=["win0", "win1"],
        expected_total_frames=n,
    )
    assert u_ver["model_pcm_sha256"] != d_ver["model_pcm_sha256"]

    # Save distinct input token arrays
    toks_u = np.full((4, 8), 11, dtype=np.int32)
    toks_d = np.full((4, 8), 22, dtype=np.int32)
    toks_u_path = tmp_path / "u_input_tokens.npy"
    toks_d_path = tmp_path / "d_input_tokens.npy"
    np.save(toks_u_path, toks_u)
    np.save(toks_d_path, toks_d)

    def _prov(
        sid: str,
        tid: str,
        aid: str,
        arm: str,
        dkey: str,
        ver: dict[str, Any],
        scen: Path,
        edir: Path,
        toks_arr: np.ndarray,
        toks_p: Path | None,
    ) -> dict[str, Any]:
        caps = [
            {
                "capture": c["capture"],
                "wav_relpath": str(
                    (edir / c["artifact_relpath_in_evidence"]).relative_to(tmp_path)
                ),
                "file_sha256": c["file_sha256"],
                "start_frame": c["start_frame"],
                "frames": c["frames"],
                "model_left_pcm_sha256": c["model_left_pcm_sha256"],
                "model_right_pcm_sha256": c["model_right_pcm_sha256"],
            }
            for c in ver["ordered_model_send_captures"]
        ]
        p: dict[str, Any] = {
            "schema": INPUT_PROVENANCE_SCHEMA,
            "study_id": sid,
            "trial_id": tid,
            "attempt_id": aid,
            "arm": arm,
            "drive_scenario_key": dkey,
            "drive_scenario_name": ver["scenario_name"],
            "drive_scenario_relpath": str(scen.relative_to(tmp_path)),
            "drive_scenario_sha256": ver["scenario_sha256"],
            "drive_manifest_relpath": str((edir / "manifest.json").relative_to(tmp_path)),
            "drive_manifest_sha256": ver["manifest_sha256"],
            "drive_run_id": ver["run_id"],
            "model_send_pcm_sha256": ver["model_pcm_sha256"],
            "ordered_model_send_captures": caps,
            "guitar_tokens_sha256": sha256_array(toks_arr),
        }
        if toks_p is not None:
            p["input_tokens_relpath"] = str(toks_p.relative_to(tmp_path))
            p["input_tokens_file_sha256"] = sha256_file(toks_p)
        return p

    # --- A. Inline M3 / new M1 provenance (both Drive captures AND saved input tokens) ---
    sid_inline = "study_inline_m3"
    cat.register_study(sid_inline, {"milestone": "M3_Run2"})
    u_prov = _prov(
        sid_inline,
        "t_u",
        "a_u",
        "drums0_in12",
        "unchanged_single",
        u_ver,
        uscen,
        u_dir,
        toks_u,
        toks_u_path,
    )
    d_prov = _prov(
        sid_inline,
        "t_d",
        "a_d",
        "drums12_in12",
        "duck_primary",
        d_ver,
        dscen,
        d_dir,
        toks_d,
        toks_d_path,
    )
    cat.record_attempt(
        study_id=sid_inline,
        trial_id="t_u",
        attempt_id="a_u",
        manifest={
            "status": "completed",
            "arm": "drums0_in12",
            "guitar_tokens_sha256": sha256_array(toks_u),
            "input_provenance": u_prov,
        },
    )
    cat.record_attempt(
        study_id=sid_inline,
        trial_id="t_d",
        attempt_id="a_d",
        manifest={
            "status": "completed",
            "arm": "drums12_in12",
            "guitar_tokens_sha256": sha256_array(toks_d),
            "input_provenance": d_prov,
        },
    )

    res_u = cat.resolve_attempt_input("a_u", study_id=sid_inline, load_arrays=True)
    res_d = cat.resolve_attempt_input("a_d", study_id=sid_inline, load_arrays=True)
    assert res_u["provenance_source"] == "inline_attempt_manifest"
    assert res_u["model_send_pcm_sha256"] == sha256_pcm_48k(u_mod)
    assert np.array_equal(res_u["model_send_pcm"], u_mod)
    assert np.array_equal(res_u["input_tokens"], toks_u)
    assert res_d["model_send_pcm_sha256"] == sha256_pcm_48k(d_mod)
    assert np.array_equal(res_d["model_send_pcm"], d_mod)
    assert np.array_equal(res_d["input_tokens"], toks_d)

    # Swapped inline token link: point duck attempt at unchanged input_tokens.npy -> REJECT!
    bad_tok_prov = {
        **d_prov,
        "trial_id": "t_d_bad_tok",
        "attempt_id": "a_d_bad_tok",
        "input_tokens_relpath": u_prov["input_tokens_relpath"],
        "input_tokens_file_sha256": u_prov["input_tokens_file_sha256"],
    }
    cat.record_attempt(
        study_id=sid_inline,
        trial_id="t_d_bad_tok",
        attempt_id="a_d_bad_tok",
        manifest={
            "status": "completed",
            "arm": "drums12_in12",
            "guitar_tokens_sha256": sha256_array(toks_d),
            "input_provenance": bad_tok_prov,
        },
    )
    with pytest.raises(ValueError, match="Swapped/corrupt input tokens"):
        cat.resolve_attempt_input("a_d_bad_tok", study_id=sid_inline)

    # Swapped Drive scenario link: point duck attempt at unchanged Drive run -> REJECT!
    swapped_drive_prov = {
        **u_prov,
        "trial_id": "t_d_swap",
        "attempt_id": "a_d_swap",
        "arm": "drums12_in12",
        "guitar_tokens_sha256": sha256_array(toks_d),
        "input_tokens_relpath": d_prov["input_tokens_relpath"],
        "input_tokens_file_sha256": d_prov["input_tokens_file_sha256"],
    }
    cat.record_attempt(
        study_id=sid_inline,
        trial_id="t_d_swap",
        attempt_id="a_d_swap",
        manifest={
            "status": "completed",
            "arm": "drums12_in12",
            "guitar_tokens_sha256": sha256_array(toks_d),
            "input_provenance": swapped_drive_prov,
        },
    )
    with pytest.raises(ValueError, match="Swapped input link"):
        cat.resolve_attempt_input("a_d_swap", study_id=sid_inline)

    # --- B. External versioned index (preserved published M1 study) ---
    sid_ext = "study_preserved_m1"
    cat.register_study(sid_ext, {"milestone": "M1_Run1"})
    cat.record_attempt(
        study_id=sid_ext,
        trial_id="t_ext_u",
        attempt_id="a_ext_u",
        manifest={
            "status": "completed",
            "arm": "drums0_in12",
            "guitar_tokens_sha256": sha256_array(toks_u),
        },
    )
    cat.record_attempt(
        study_id=sid_ext,
        trial_id="t_ext_d",
        attempt_id="a_ext_d",
        manifest={
            "status": "completed",
            "arm": "drums12_in12",
            "guitar_tokens_sha256": sha256_array(toks_d),
        },
    )
    ext_entries = {
        "a_ext_u": _prov(
            sid_ext,
            "t_ext_u",
            "a_ext_u",
            "drums0_in12",
            "unchanged_single",
            u_ver,
            uscen,
            u_dir,
            toks_u,
            None,
        ),
        "a_ext_d": _prov(
            sid_ext,
            "t_ext_d",
            "a_ext_d",
            "drums12_in12",
            "duck_primary",
            d_ver,
            dscen,
            d_dir,
            toks_d,
            None,
        ),
    }
    cat.write_external_input_provenance_index(sid_ext, version="v1", entries=ext_entries)
    ext_u = cat.resolve_attempt_input("a_ext_u", study_id=sid_ext, load_arrays=True)
    ext_d = cat.resolve_attempt_input("a_ext_d", study_id=sid_ext, load_arrays=True)
    assert ext_u["provenance_source"] == "external_versioned_index"
    assert np.array_equal(ext_u["model_send_pcm"], u_mod)
    assert np.array_equal(ext_d["model_send_pcm"], d_mod)

    # Swapping external index v2 entry (putting unchanged entry under duck attempt) -> REJECT!
    atomic_write_json(
        exp_root / "input_provenance" / f"{sid_ext}.v2.json",
        {
            "schema": "mrt3.experiment.input_provenance_index.v1",
            "study_id": sid_ext,
            "version": "v2",
            "entries": {
                "a_ext_d": ext_entries["a_ext_u"],
            },
        },
    )
    with pytest.raises(ValueError, match="mismatch"):
        cat.resolve_attempt_input("a_ext_d", study_id=sid_ext)


# ------------------------------------------------------------------ Gate B Recheck Regressions


def _make_stub_driver_and_inputs(
    tmp_path: Path,
    *,
    max_new_renders: int = 2,
    budget_ledger_path: Path | None = None,
    fail_on_call: set[int] | None = None,
) -> tuple[OfflineMlxDriver, Any, np.ndarray, dict[str, Any]]:
    n_frames = 4
    toks = np.arange(n_frames * 8, dtype=np.int32).reshape(n_frames, 8) % 1024
    sched = compile_performance_schedule(
        {
            "num_frames": n_frames,
            "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
            "window_audio_cfg": 1.2,
            "window_start_step": 0,
            "window_end_step": n_frames,
        }
    )

    class _StubRunner:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def render_batch1(
            self,
            *,
            out_wav_path: Path,
            out_q0_path: Path,
            out_all_tokens_path: Path,
            overwrite: bool,
            **kwargs: Any,
        ) -> tuple[np.ndarray, np.ndarray, bool, float]:
            call_idx = len(self.calls) + 1
            self.calls.append({"call_idx": call_idx, "overwrite": overwrite, "kwargs": kwargs})
            if fail_on_call and call_idx in fail_on_call:
                raise RuntimeError(f"simulated MLX failure on call {call_idx}")
            pcm = np.full((n_frames * FRAME_HOP_SAMPLES, 2), 0.125, dtype=np.float32)
            sf.write(str(out_wav_path), pcm, SR, subtype="PCM_16", format="WAV")
            all_c = np.arange(n_frames * 12, dtype=np.int32).reshape(n_frames, 12) % 1024
            q0 = all_c[:, 0].copy()
            np.save(out_q0_path, q0)
            np.save(out_all_tokens_path, all_c)
            return pcm, q0, False, 0.01

    stub = _StubRunner()
    driver = OfflineMlxDriver(
        mlxfn_name="fake_model",
        max_new_renders=max_new_renders,
        budget_ledger_path=budget_ledger_path,
    )
    driver._runner = stub
    driver._digests = {
        "mlxfn_name": "fake_model",
        "priming_policy": "zero_initial_state_step_encoder_1frame_discard",
        "model_files_sha256": {
            "fake_model.mlxfn": "aaa111",
            "fake_model_state.safetensors": "state_v1",
        },
        "spectrostream_files_sha256": {
            "spectrostream_encoder_step.mlxfn": "ss_v1",
            "spectrostream_encoder_step_state.safetensors": "ss_state_v1",
        },
        "musiccoca_files_sha256": {
            "audio_preprocessor.tflite": "mc_pre_v1",
            "music_encoder.tflite": "mc_enc_v1",
            "pretrained_vector_quantizer.tflite": "mc_vq_v1",
        },
        "mrt3_goose_git_commit": "abc123",
        "code_snapshot_sha256": "code_v1",
    }
    return driver, stub, toks, sched


def test_gate_b_recheck1_failed_dispatch_consumes_budget_and_persists_ledger(
    tmp_path: Path,
) -> None:
    """Gate B Recheck 1: failed render dispatches consume budget immediately, persist across
    driver restarts via budget ledger, and still allow valid cache hits with exhausted budget.
    """
    ledger = tmp_path / "budget.jsonl"
    driver, stub, toks, sched = _make_stub_driver_and_inputs(
        tmp_path, max_new_renders=1, budget_ledger_path=ledger, fail_on_call={1}
    )

    # 1. Failing first call MUST raise AND permanently charge the 1/1 slot
    with pytest.raises(RuntimeError, match="simulated MLX failure"):
        driver.render_take(
            guitar_tokens=toks,
            style_codes_raw=[1, 2, 3, 4],
            schedule=sched,
            seed=42,
            out_dir=tmp_path / "t1",
            take_stem="42_fail",
            bypass_cache=False,
        )
    assert driver.new_renders_used == 1
    assert len(stub.calls) == 1

    # 2. Retrying the same request MUST be blocked by exhausted budget (zero second dispatch!)
    with pytest.raises(RuntimeError, match="render budget exhausted"):
        driver.render_take(
            guitar_tokens=toks,
            style_codes_raw=[1, 2, 3, 4],
            schedule=sched,
            seed=42,
            out_dir=tmp_path / "t1",
            take_stem="42_fail",
            bypass_cache=False,
        )
    assert len(stub.calls) == 1

    # 3. A brand-new OfflineMlxDriver pointing at the same ledger cannot reset campaign allowance
    driver2, stub2, _, _ = _make_stub_driver_and_inputs(
        tmp_path, max_new_renders=1, budget_ledger_path=ledger
    )
    assert driver2.new_renders_used == 1
    with pytest.raises(RuntimeError, match="render budget exhausted"):
        driver2.render_take(
            guitar_tokens=toks,
            style_codes_raw=[1, 2, 3, 4],
            schedule=sched,
            seed=42,
            out_dir=tmp_path / "t2",
            take_stem="42_retry",
            bypass_cache=False,
        )
    assert len(stub2.calls) == 0

    # 4. Valid cache hit MUST succeed even when budget is completely exhausted (1/1)!
    d_hit, s_hit, _, _ = _make_stub_driver_and_inputs(tmp_path, max_new_renders=1)
    r_cold = d_hit.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=tmp_path / "t_hit",
        take_stem="42_cached",
        bypass_cache=False,
    )
    assert r_cold["cached"] is False and d_hit.new_renders_used == 1
    r_hit = d_hit.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=tmp_path / "t_hit",
        take_stem="42_cached",
        bypass_cache=False,
    )
    assert r_hit["cached"] is True and d_hit.new_renders_used == 1 and len(s_hit.calls) == 1
    # Uncached request with exhausted budget still blocks cleanly
    with pytest.raises(RuntimeError, match="render budget exhausted"):
        d_hit.render_take(
            guitar_tokens=toks,
            style_codes_raw=[1, 2, 3, 4],
            schedule=sched,
            seed=1337,
            out_dir=tmp_path / "t_new",
            take_stem="1337_new",
            bypass_cache=False,
        )
    assert len(s_hit.calls) == 1


def test_gate_b_recheck2_cache_requires_nonempty_input_tokens_digest_and_file(
    tmp_path: Path,
) -> None:
    """Gate B Recheck 2: removing input_tokens_file_sha256 or corrupting _input_tokens.npy
    MUST reject cache reuse (budget-checked miss, never cached=True).
    """
    driver, stub, toks, sched = _make_stub_driver_and_inputs(tmp_path, max_new_renders=2)
    out_dir = tmp_path / "cache_test"

    r1 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_toks",
        bypass_cache=False,
    )
    assert r1["cached"] is False and driver.new_renders_used == 1

    # Remove input_tokens_file_sha256 from sidecar AND corrupt _input_tokens.npy with invalid bytes
    cache_json = out_dir / "42_toks.render_cache.json"
    sidecar = json.loads(cache_json.read_text(encoding="utf-8"))
    sidecar.pop("input_tokens_file_sha256")
    cache_json.write_text(json.dumps(sidecar), encoding="utf-8")
    inp_npy = out_dir / "42_toks_input_tokens.npy"
    inp_npy.write_bytes(b"CORRUPT_NOT_NPY_BYTES")

    # MUST reject cache and trigger a budget-checked miss (2/2), repairing cache on disk
    r2 = driver.render_take(
        guitar_tokens=toks,
        style_codes_raw=[1, 2, 3, 4],
        schedule=sched,
        seed=42,
        out_dir=out_dir,
        take_stem="42_toks",
        bypass_cache=False,
    )
    assert r2["cached"] is False
    assert r2["cache_miss_reason"] == "missing_input_tokens_file_sha256"
    assert driver.new_renders_used == 2 and len(stub.calls) == 2

    # Now budget is exhausted (2/2); corrupt _input_tokens.npy -> MUST block (never cached=True!)
    inp_npy.unlink()
    with pytest.raises(RuntimeError, match="missing_input_tokens_file"):
        driver.render_take(
            guitar_tokens=toks,
            style_codes_raw=[1, 2, 3, 4],
            schedule=sched,
            seed=42,
            out_dir=out_dir,
            take_stem="42_toks",
            bypass_cache=False,
        )
    assert len(stub.calls) == 2


def test_gate_b_recheck3_verify_only_is_strictly_readonly_and_catches_tampering(
    tmp_path: Path,
) -> None:
    """Gate B Recheck 3: --verify-only must NOT touch catalog.sqlite (or any file), and must
    reject tampered controls JSONL AND stale catalog.sqlite when durable manifest.json changes.
    """
    src_study = Path("data/eval/experiments/run1_handoff_parity_v1")
    src_idx = Path("data/eval/experiments/input_provenance/run1_handoff_parity_v1.v1.json")
    src_db = Path("data/eval/experiments/catalog.sqlite")
    if not (src_study.is_dir() and src_idx.is_file() and src_db.is_file()):
        pytest.skip("Saved run1_handoff_parity_v1 evidence not present in this checkout")

    # Stage an isolated disposable copy of the real published Run 1 study + index + SQLite
    fake_repo = tmp_path / "repo"
    exp_root = fake_repo / "data/eval/experiments"
    dst_study = exp_root / "run1_handoff_parity_v1"
    shutil.copytree(src_study, dst_study)
    (exp_root / "input_provenance").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_idx, exp_root / "input_provenance/run1_handoff_parity_v1.v1.json")
    # Build a clean catalog.sqlite scoped strictly to this disposable copy (zero external deps!)
    cat_rw = ExperimentCatalog(exp_root, repo_root=fake_repo)
    cat_rw.rebuild_from_disk()

    # Read-only catalog explicitly blocks all mutating APIs
    cat_ro = ExperimentCatalog(exp_root, repo_root=fake_repo, read_only=True)
    with pytest.raises(PermissionError, match="read_only"):
        cat_ro.register_study("should_fail", {"milestone": "M1"})

    # 1. Snapshot ENTIRE experiments tree (including catalog.sqlite!) BEFORE --verify-only
    snap_before = _snapshot_tree(exp_root)
    res = run_m1_handoff_parity(
        repo_root=fake_repo,
        experiments_root=exp_root,
        study_id="run1_handoff_parity_v1",
        verify_only=True,
    )
    assert res["verified"] is True
    assert _snapshot_tree(exp_root) == snap_before, (
        "--verify-only mutated files or catalog.sqlite!"
    )

    # 2. Mutation A: replace duck take's referenced controls JSONL with `[]` -> MUST FAIL!
    duck_ctrl = dst_study / "mlx_renders/duck_primary/42_duck_primary.controls.jsonl"
    orig_ctrl_bytes = duck_ctrl.read_bytes()
    duck_ctrl.write_text("[]\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Controls JSONL"):
        run_m1_handoff_parity(
            repo_root=fake_repo,
            experiments_root=exp_root,
            study_id="run1_handoff_parity_v1",
            verify_only=True,
        )
    duck_ctrl.write_bytes(orig_ctrl_bytes)
    assert _snapshot_tree(exp_root) == snap_before

    # 3. Mutation B: edit ONLY durable duck attempt manifest.json arm -> drums0_in12 while leaving
    #    catalog.sqlite untouched -> MUST FAIL on stale SQLite / durable mismatch!
    duck_manifest = (
        dst_study
        / "attempts"
        / "run1_handoff_parity_v1__duck_primary"
        / "run1_handoff_parity_v1__duck_primary__attempt_1"
        / "manifest.json"
    )
    orig_man_bytes = duck_manifest.read_bytes()
    tampered = json.loads(orig_man_bytes.decode("utf-8"))
    tampered["arm"] = "drums0_in12"
    duck_manifest.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale catalog.sqlite index"):
        run_m1_handoff_parity(
            repo_root=fake_repo,
            experiments_root=exp_root,
            study_id="run1_handoff_parity_v1",
            verify_only=True,
        )
    duck_manifest.write_bytes(orig_man_bytes)
    assert _snapshot_tree(exp_root) == snap_before


def test_gate_b_recheck3_readonly_catalog_and_controls_verifier_clean_checkout(
    tmp_path: Path,
) -> None:
    """Clean-checkout (zero data/ dependency) regression for Recheck 3: read-only catalog
    never mutates catalog.sqlite, rejects stale SQLite when durable manifest.json changes,
    and controls verifier rejects `[]` or schedule tampering.
    """
    exp_root = tmp_path / "experiments"
    cat_rw = ExperimentCatalog(exp_root, repo_root=tmp_path)
    cat_rw.register_study("s1", {"milestone": "M1_Run1"})
    cat_rw.record_attempt(
        study_id="s1",
        trial_id="t1",
        attempt_id="a1",
        manifest={"status": "completed", "arm": "drums12_in12", "guitar_tokens_sha256": "abc"},
    )
    cat_rw.rebuild_from_disk()

    snap0 = _snapshot_tree(exp_root)
    cat_ro = ExperimentCatalog(exp_root, repo_root=tmp_path, read_only=True)
    rep = cat_ro.get_replay_bundle("a1", study_id="s1")
    assert rep["attempt_manifest"]["arm"] == "drums12_in12"
    assert _snapshot_tree(exp_root) == snap0

    # Mutate durable manifest.json while leaving catalog.sqlite untouched -> MUST fail loudly!
    mf = exp_root / "s1/attempts/t1/a1/manifest.json"
    doc = json.loads(mf.read_text(encoding="utf-8"))
    doc["arm"] = "drums0_in12"
    mf.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale catalog.sqlite index"):
        cat_ro.get_replay_bundle("a1", study_id="s1")

    # Controls verifier accepts valid compiled controls and rejects `[]` replacement
    ctrl_p = tmp_path / "ctrl.jsonl"
    sched = compile_performance_schedule(
        {
            "num_frames": 4,
            "baseline_cfg": {"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
            "window_audio_cfg": 1.2,
            "window_start_step": 0,
            "window_end_step": 4,
        },
        controls_out_path=ctrl_p,
    )
    rows = _verify_controls_jsonl_file(
        ctrl_p,
        expected_num_steps=4,
        expected_controls_sha256=sched["controls_sha256"],
        expected_role=sched["role"],
        expected_baseline_cfg=sched["baseline_cfg"],
        expected_window_audio_cfg=1.2,
    )
    assert len(rows) == 4
    ctrl_p.write_text("[]\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Controls JSONL"):
        _verify_controls_jsonl_file(
            ctrl_p,
            expected_num_steps=4,
            expected_controls_sha256=sched["controls_sha256"],
            expected_role=sched["role"],
            expected_baseline_cfg=sched["baseline_cfg"],
            expected_window_audio_cfg=1.2,
        )


def test_gate_b_recheck4_occupied_bundle_destination_rejected_before_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate B Recheck 4: cloning a verified bundle into an unused study ID occupies publication
    paths (`bundle.json`, `fixtures/`); calling run1 on that ID MUST fail BEFORE any work starts.
    """
    exp_root = tmp_path / "experiments"
    src_dir = exp_root / "published_src"
    guitar = synth_4bar_a_dorian_guitar(bpm=120.0, bars=4, seed=900)
    t = np.arange(BUNDLE_FRAMES, dtype=np.float64) / float(SR)
    pad = np.stack([0.05 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1).astype(np.float32)
    drums = np.stack([0.03 * np.sin(2.0 * np.pi * 110.0 * t)] * 2, axis=1).astype(np.float32)
    build_source_bundle_from_arrays(
        study_dir=src_dir,
        guitar_48k=guitar,
        pad_48k=pad,
        drums_48k=drums,
        repo_root=tmp_path,
        experiments_root=exp_root,
    )

    occupied_id = "occupied_with_cloned_bundle"
    occupied_dir = exp_root / occupied_id
    reuse_verified_bundle(src_dir, occupied_dir, repo_root=tmp_path, experiments_root=exp_root)
    assert not (occupied_dir / "design.json").exists()
    snap_before = _snapshot_tree(occupied_dir)

    # Assert ZERO expensive stages (bundle builder, Drive, MLX) are ever reached!
    monkeypatch.setattr(
        "mrt3_goose.experiments.run1.build_4bar_source_bundle",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("bundle builder must NOT run!")),
    )
    monkeypatch.setattr(
        "mrt3_goose.experiments.run1.reuse_verified_bundle",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("bundle reuser must NOT run!")),
    )
    monkeypatch.setattr(
        "mrt3_goose.experiments.run1._run_depth_cli_audit",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Drive audit must NOT run!")),
    )

    with pytest.raises(FileExistsError, match="occupied publication path"):
        run_m1_handoff_parity(
            repo_root=tmp_path,
            experiments_root=exp_root,
            practice_studio_root=tmp_path,
            study_id=occupied_id,
        )
    assert _snapshot_tree(occupied_dir) == snap_before
    assert not (occupied_dir / "_runs").exists()
    assert not (occupied_dir / "_pending").exists()
