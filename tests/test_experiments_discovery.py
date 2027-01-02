"""CPU-only unit & fault-injection regression suite for Discovery Pilot D1/D2 (0 MLX renders)."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.experiments.bundle import (
    BUNDLE_FRAMES,
    RUN_TOTAL_FRAMES,
    build_source_bundle_from_arrays,
    synth_4bar_a_dorian_guitar,
)
from mrt3_goose.experiments.catalog import (
    CATALOG_SCHEMA_VERSION,
    ExperimentCatalog,
    SessionLockedError,
)
from mrt3_goose.experiments.discovery_audition import (
    DiscoveryAuditionApp,
    render_discovery_excerpt_wav_bytes,
    rescue_study_namespace,
)
from mrt3_goose.experiments.discovery_bundle import (
    ARM_BUS_TRUTH_TABLE,
    DISCOVERY_ARMS,
    DISCOVERY_CAPTURE_NAME,
    DISCOVERY_TAPER_END_FRAME,
    DISCOVERY_TAPER_START_FRAME,
    reconstruct_discovery_arm_oracle,
    stage_discovery_bundle,
    verify_cross_arm_sends,
    verify_discovery_drive_evidence,
    verify_staged_discovery_bundle,
)
from mrt3_goose.experiments.discovery_pilot import (
    DISCOVERY_BASELINE_CFG,
    DISCOVERY_CHECK_STEPS,
    DISCOVERY_NUM_STEPS,
    PINNED_ANCHOR_A,
    PINNED_CONTRAST_B3,
    PINNED_PROMPT_CANDIDATES_SHA256,
    PINNED_RESERVE_C1,
    REQUIRED_PROMPT_SOURCE_STUDY,
    build_discovery_dry_run_manifest,
    build_discovery_trial_plan,
    compare_warm_reset_pair,
    compute_objective_onset_sec,
    load_pinned_discovery_prompts,
    run_discovery_pilot,
    verify_published_discovery_study,
)
from mrt3_goose.experiments.lufs import true_peak_dbfs_48k
from mrt3_goose.experiments.mlx_driver import (
    FRAME_HOP_SAMPLES,
    OfflineMlxDriver,
    build_expected_packed_conditioning,
    compile_performance_schedule,
    expected_cfg_bins,
    expected_prng_key_u32,
    verify_call_trace_against_schedule,
    verify_mlxfn_step_args,
)
from mrt3_goose.experiments.schema import (
    atomic_write_json,
    sha256_array,
    sha256_bytes,
    sha256_json,
)

SR = TARGET_SAMPLE_RATE
LIVE_REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_EXPERIMENTS_ROOT = LIVE_REPO_ROOT / "data/eval/experiments"


def _synth_pad_and_drums_4bar() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(BUNDLE_FRAMES, dtype=np.float64) / float(SR)
    pad_l = 0.09 * np.sin(2.0 * np.pi * 220.0 * t) + 0.04 * np.sin(2.0 * np.pi * 329.63 * t)
    pad_r = 0.09 * np.sin(2.0 * np.pi * 220.0 * t + 0.25) + 0.04 * np.sin(2.0 * np.pi * 440.0 * t)
    pad = np.stack([pad_l, pad_r], axis=1).astype(np.float32)

    drums = np.zeros((BUNDLE_FRAMES, 2), dtype=np.float32)
    beat = SR // 2  # 0.5 s at 120 BPM
    for b in range(16):
        s = b * beat
        env = np.exp(-np.arange(1200, dtype=np.float64) / 220.0)
        freq = 85.0 if b % 2 == 0 else 210.0
        sig = (0.14 * env * np.sin(2.0 * np.pi * freq * np.arange(1200) / SR)).astype(np.float32)
        drums[s : s + 1200, 0] += sig
        drums[s : s + 1200, 1] += sig * 0.95
    # Add a partial hat/snare decay inside [187200, 192000) while leaving exact-zero gaps
    # so the taper differs on 0 < k < 4800 frames just like the real R1 kit stem!
    hat_start = 187_600
    hat_len = 3_200
    hat_env = np.exp(-np.arange(hat_len, dtype=np.float64) / 900.0)
    hat = (0.09 * hat_env * np.sin(2.0 * np.pi * 620.0 * np.arange(hat_len) / SR)).astype(
        np.float32
    )
    drums[hat_start : hat_start + hat_len, 0] += hat
    drums[hat_start : hat_start + hat_len, 1] += hat * 0.92
    return pad, drums


def _write_fake_drive_evidence_for_arm(
    *,
    edir: Path,
    arm: str,
    bundle: dict[str, Any],
    study_dir: Path,
    surface: str = "window",
    git_commit: str = "00dd70f-dirty",
    start_frame: int = 0,
    starting_gen: int = 0,
    drop_post_setup_path: str | None = None,
    corrupt_post_setup_actual: tuple[str, Any] | None = None,
    override_end_drums_playing: bool | None = None,
    corrupt_z_nonzero: bool = False,
) -> None:
    """Synthesize a complete, hash-consistent Studio Drive evidence directory for CPU tests."""
    edir.mkdir(parents=True, exist_ok=True)
    audio_dir = edir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    stems_dir = study_dir / "fixtures" / "stems"
    pad_pcm, _ = sf.read(str(stems_dir / "pad.wav"), dtype="float32", always_2d=True)
    drums_pcm, _ = sf.read(str(stems_dir / "drums.wav"), dtype="float32", always_2d=True)
    taper_pcm, _ = sf.read(str(stems_dir / "drums_taper_29s.wav"), dtype="float32", always_2d=True)
    model_pcm, mon_pcm = reconstruct_discovery_arm_oracle(
        arm=arm, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=taper_pcm
    )
    if corrupt_z_nonzero and arm == "Z":
        model_pcm = model_pcm.copy()
        model_pcm[100, 0] = np.float32(1e-4)

    mod_wav = audio_dir / f"{DISCOVERY_CAPTURE_NAME}.model.wav"
    mon_wav = audio_dir / f"{DISCOVERY_CAPTURE_NAME}.monitor.wav"
    sf.write(str(mod_wav), model_pcm, SR, subtype="FLOAT", format="WAV")
    sf.write(str(mon_wav), mon_pcm, SR, subtype="FLOAT", format="WAV")

    fmeta = bundle["fixtures"][arm]
    scmeta = bundle["scenarios"][arm]
    scen_path = study_dir / "fixtures" / "scenarios" / str(scmeta["filename"])
    scen_doc = json.loads(scen_path.read_text(encoding="utf-8"))
    truth = ARM_BUS_TRUTH_TABLE[arm]
    end_drums = (
        bool(truth["end_drums"])
        if override_end_drums_playing is None
        else bool(override_end_drums_playing)
    )

    inst_id = f"inst-{arm}"
    run_id = f"{scen_doc['name']}-{arm}"
    client_id = f"client-{arm}"
    cap_id = f"cap-{arm}"
    setup_gen = starting_gen + 1

    # Write clean pre-SETUP state-before.json & terminal state-after.json
    state_before = {
        "mixer.clock.frames": 0,
        "mixer.bus.guitar.playing": False,
        "mixer.bus.pad.playing": False,
        "mixer.bus.drums.playing": False,
        "mixer.space.held": False,
        "mixer.space.currentOffsetDb": 0.0,
        "mixer.master.overloadLatched": False,
        "mixer.monitor.overloadLatched": False,
        "mixer.output.armed": False,
        "mixer.monitor.armed": False,
    }
    state_after = {
        "mixer.clock.frames": RUN_TOTAL_FRAMES,
        "mixer.bus.guitar.playing": False,
        "mixer.bus.pad.playing": bool(truth["end_pad"]),
        "mixer.bus.drums.playing": end_drums,
        "mixer.space.held": False,
        "mixer.space.currentOffsetDb": 0.0,
        "mixer.master.overloadLatched": False,
        "mixer.monitor.overloadLatched": False,
        "mixer.output.armed": False,
        "mixer.monitor.armed": False,
    }
    (edir / "state-before.json").write_text(json.dumps(state_before, indent=2), encoding="utf-8")
    (edir / "state-after.json").write_text(json.dumps(state_after, indent=2), encoding="utf-8")
    (edir / "tree-before.json").write_text("[]", encoding="utf-8")
    (edir / "tree-after.json").write_text("[]", encoding="utf-8")

    # Build steps.jsonl matching scenario command stream
    events: list[dict[str, Any]] = []
    op_counter = 0
    cur_frame = 0
    cap_op_id = ""
    nanos = 1000
    for block_name, field_name in (("SETUP", "setup"), ("STEPS", "steps"), ("CLEANUP", "finally")):
        for idx, raw_cmd in enumerate(scen_doc.get(field_name) or [], 1):
            cmd = dict(raw_cmd)
            cmd.setdefault("id", f"{block_name.lower()}-{idx}")
            if (
                drop_post_setup_path is not None
                and cmd.get("op") == "assert.state"
                and cmd.get("path") == drop_post_setup_path
                and cur_frame == 0
            ):
                continue
            op_counter += 1
            op_id = f"op-{arm}-{op_counter}"
            op_name = str(cmd["op"])
            ev: dict[str, Any] = {
                "instanceId": inst_id,
                "runId": run_id,
                "clientId": client_id,
                "operationId": op_id,
                "block": block_name,
                "op": op_name,
                "step": cmd["id"],
                "command": cmd,
                "ok": True,
                "startNanos": nanos,
                "endNanos": nanos + 10,
                "fixtureGeneration": setup_gen,
                "startFrame": cur_frame,
                "endFrame": cur_frame,
                "stages": {"verified": True},
            }
            nanos += 20
            if op_name == "setup.fixture":
                ev["detail"] = {
                    "fixture": fmeta["fixture_name"],
                    "sha256": fmeta["sha256"],
                    "generation": setup_gen,
                }
            elif op_name == "measure.capture":
                cap_op_id = op_id
                ev["endFrame"] = cur_frame + RUN_TOTAL_FRAMES
                ev["detail"] = {
                    "capture": DISCOVERY_CAPTURE_NAME,
                    "captureId": cap_id,
                    "startFrame": cur_frame,
                    "frames": RUN_TOTAL_FRAMES,
                }
                cur_frame += RUN_TOTAL_FRAMES
            elif op_name == "assert.state":
                act = cmd["equals"]
                if (
                    corrupt_post_setup_actual is not None
                    and cmd.get("path") == corrupt_post_setup_actual[0]
                    and cur_frame == 0
                ):
                    act = corrupt_post_setup_actual[1]
                ev["detail"] = {
                    "ok": True,
                    "path": cmd["path"],
                    "expected": cmd["equals"],
                    "actual": act,
                }
            elif op_name == "ui.releaseOwnedHolds":
                ev["phase"] = "cleanup"
                ev["detail"] = {"released": []}
                ev["stages"] = {"dispatched": {"releases": 0}}
            events.append(ev)

    (edir / "steps.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    def _tap_sha(vec: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(vec, dtype="<f4").tobytes()).hexdigest()

    taps_meta = {
        "model.left": {"pcmSha256": _tap_sha(model_pcm[:, 0])},
        "model.right": {"pcmSha256": _tap_sha(model_pcm[:, 1])},
        "monitor.left": {"pcmSha256": _tap_sha(mon_pcm[:, 0])},
        "monitor.right": {"pcmSha256": _tap_sha(mon_pcm[:, 1])},
    }

    artifacts: list[dict[str, Any]] = []
    for idx_a, rel in enumerate(
        (
            "steps.jsonl",
            "state-before.json",
            "state-after.json",
            "tree-before.json",
            "tree-after.json",
            f"audio/{DISCOVERY_CAPTURE_NAME}.model.wav",
            f"audio/{DISCOVERY_CAPTURE_NAME}.monitor.wav",
        ),
        1,
    ):
        p = edir / rel
        raw = p.read_bytes()
        item: dict[str, Any] = {
            "id": f"art-{arm}-{idx_a}",
            "path": rel,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        }
        if rel.endswith(".wav"):
            tap = "model" if rel.endswith(".model.wav") else "monitor"
            item.update(
                {
                    "capture": DISCOVERY_CAPTURE_NAME,
                    "tap": tap,
                    "captureId": cap_id,
                    "operationId": cap_op_id,
                    "fixtureGeneration": setup_gen,
                    "startFrame": 0,
                    "frames": RUN_TOTAL_FRAMES,
                }
            )
        artifacts.append(item)

    manifest: dict[str, Any] = {
        "drive": 1,
        "runId": run_id,
        "instanceId": inst_id,
        "clientId": client_id,
        "actor": "scenario",
        "mode": "sim",
        "surface": surface,
        "audio": "simulated",
        "hardware": "none",
        "screenshotPolicy": "omitted",
        "result": "passed",
        "startFrame": start_frame,
        "startingFixtureGeneration": starting_gen,
        "build": {"gitCommit": git_commit},
        "clock": {"mode": "drive", "sampleRate": SR, "endFrame": RUN_TOTAL_FRAMES},
        "scenario": {"name": scen_doc["name"], "sha256": scmeta["sha256"]},
        "params": {},
        "fixtures": {fmeta["fixture_name"]: fmeta["sha256"]},
        "captures": {
            DISCOVERY_CAPTURE_NAME: {
                "id": cap_id,
                "operationId": cap_op_id,
                "fixtureGeneration": setup_gen,
                "sampleRate": SR,
                "startFrame": 0,
                "frames": RUN_TOTAL_FRAMES,
                "taps": taps_meta,
            }
        },
        "artifacts": artifacts,
    }
    if surface == "window":
        manifest["app"] = "Practice Studio [DRIVE SIM]"
    (edir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _setup_synthetic_discovery_env(
    tmp_path: Path, *, study_id: str = "discovery_test_v1"
) -> tuple[Path, Path, Path, dict[str, Any]]:
    """Build disposable repo + R0 rev2 prompts + R1 bundle + staged discovery bundle + fake MCP."""
    repo = tmp_path / "repo"
    exp_root = repo / "data/eval/experiments"
    exp_root.mkdir(parents=True, exist_ok=True)

    # Copy exact pinned R0 rev2 prompt_candidates.json if present (or build pinned JSON)
    r0_dir = exp_root / REQUIRED_PROMPT_SOURCE_STUDY
    r0_dir.mkdir(parents=True, exist_ok=True)
    live_cand = LIVE_EXPERIMENTS_ROOT / REQUIRED_PROMPT_SOURCE_STUDY / "prompt_candidates.json"
    shutil.copy2(live_cand, r0_dir / "prompt_candidates.json")

    # Build synthetic R1 bundle
    r1_dir = exp_root / "run1_handoff_parity_v1"
    pad, drums = _synth_pad_and_drums_4bar()
    gtr = synth_4bar_a_dorian_guitar(seed=900)
    build_source_bundle_from_arrays(
        study_dir=r1_dir,
        guitar_48k=gtr,
        pad_48k=pad,
        drums_48k=drums,
        repo_root=repo,
    )

    sdir = exp_root / study_id
    bundle = stage_discovery_bundle(
        source_run1_dir=r1_dir,
        dest_study_dir=sdir,
        repo_root=repo,
        verify_r1_pinned_hashes=False,
    )
    for arm in DISCOVERY_ARMS:
        _write_fake_drive_evidence_for_arm(
            edir=sdir / "drive_evidence" / "mcp" / arm,
            arm=arm,
            bundle=bundle,
            study_dir=sdir,
            surface="window",
            git_commit="00dd70f-dirty",
        )
    for arm in ("PK", "T"):
        _write_fake_drive_evidence_for_arm(
            edir=sdir / "drive_evidence" / "cli_crosscheck" / arm,
            arm=arm,
            bundle=bundle,
            study_dir=sdir,
            surface="offscreen",
            git_commit="00dd70f-dirty",
        )
    return repo, exp_root, sdir, bundle


class _FakeDiscoveryMrt:
    metadata = {"signature_has_dad_alpha": "true", "signature_num_float_scales": "3"}
    _TOKEN_OFFSET = 7

    def __init__(self, *, mutate_template_on_call: int | None = None) -> None:
        self._initial_state = [
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([[10, 20]], dtype=np.uint32),
        ]
        self._encoder = (None, [np.array([0.5, 1.5], dtype=np.float32)])
        self._mutate_template_on_call = mutate_template_on_call
        self.encode_calls = 0

    def _style_tokens(self, style: list[int], k: int) -> list[int]:
        return [int(x) for x in style[:k]] + [-1] * (12 - k)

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

    def _encode_stream(self, wf: Any, state: Any) -> np.ndarray:
        self.encode_calls += 1
        samples = np.asarray(wf.samples, dtype=np.float32)
        # Causal frame-wise deterministic int64 encoder preserving prefix parity!
        n_frames = (samples.shape[0] // FRAME_HOP_SAMPLES) - 1
        toks = np.zeros((n_frames, 8), dtype=np.int64)
        for i in range(n_frames):
            blk = samples[(i + 1) * FRAME_HOP_SAMPLES : (i + 2) * FRAME_HOP_SAMPLES]
            h = hashlib.sha256(np.ascontiguousarray(blk, dtype="<f4").tobytes()).digest()
            for q in range(8):
                toks[i, q] = int.from_bytes(h[q * 2 : q * 2 + 2], "little") % 1024
        return toks


class _FakeDiscoveryRunner:
    def __init__(
        self,
        mrt: _FakeDiscoveryMrt,
        *,
        corrupt_a1_step: int | None = None,
        return_inner_cached_on_call: int | None = None,
        crash_after_call: int | None = None,
        overload_on_call: int | None = None,
    ) -> None:
        self.mrt = mrt
        self.corrupt_a1_step = corrupt_a1_step
        self.return_inner_cached_on_call = return_inner_cached_on_call
        self.crash_after_call = crash_after_call
        self.overload_on_call = overload_on_call
        self.calls = 0

    def get_system(self, mlxfn_name: str, dad_alpha: float) -> Any:
        return self.mrt

    def render_batch1(
        self,
        *,
        mlxfn_name: str,
        dad_alpha: float,
        guitar_tokens: np.ndarray,
        style: list[int],
        role: str,
        cfg_scales: dict[str, float],
        cfg_scales_per_frame: list[dict[str, float]] | None,
        temperature: float,
        top_k: int,
        seed: int,
        style_rvq_levels: int,
        out_wav_path: Path,
        out_q0_path: Path,
        out_all_tokens_path: Path | None = None,
        out_call_trace_path: Path | None = None,
        overwrite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        self.calls += 1
        if self.return_inner_cached_on_call == self.calls:
            return np.zeros((10, 2), dtype=np.float32), np.zeros((10,), dtype=np.int32), True, 0.0

        num_frames = int(guitar_tokens.shape[0])
        packed = build_expected_packed_conditioning(
            guitar_tokens=guitar_tokens,
            style_codes_raw=style,
            style_rvq_levels=style_rvq_levels,
            role=role,
        )
        # Strictly causal per-frame deterministic codebooks & audio (preserves prefix parity!)
        codes = np.zeros((num_frames, 12), dtype=np.int32)
        wav = np.zeros((num_frames * FRAME_HOP_SAMPLES, 2), dtype=np.float32)
        t_blk = np.arange(FRAME_HOP_SAMPLES, dtype=np.float64) / float(SR)
        running = hashlib.sha256(f"seed={seed}:style={style[:style_rvq_levels]}".encode()).digest()
        for t in range(num_frames):
            running = hashlib.sha256(running + packed[t].tobytes()).digest()
            for q in range(12):
                codes[t, q] = int.from_bytes(running[q * 2 : q * 2 + 2], "little") % 1024
            freq = 160.0 + (codes[t, 0] % 220)
            amp = 1.0 if (self.overload_on_call == self.calls and t == 20) else 0.14
            seg = (amp * np.sin(2.0 * np.pi * freq * t_blk)).astype(np.float32)
            wav[t * FRAME_HOP_SAMPLES : (t + 1) * FRAME_HOP_SAMPLES, 0] = seg
            wav[t * FRAME_HOP_SAMPLES : (t + 1) * FRAME_HOP_SAMPLES, 1] = seg * 0.96

        if self.corrupt_a1_step is not None and "warm_repeat" in out_wav_path.name:
            codes[self.corrupt_a1_step, 3] = (int(codes[self.corrupt_a1_step, 3]) + 1) % 1024

        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_48k(out_wav_path, wav, subtype="PCM_16")
        q0 = codes[:, 0].copy()
        np.save(out_q0_path, q0)
        if out_all_tokens_path is not None:
            np.save(out_all_tokens_path, codes)
        if out_call_trace_path is not None:
            packed_p = out_call_trace_path.with_suffix(".packed.npy")
            np.save(packed_p, packed)
            prng_key = expected_prng_key_u32(int(seed))
            obs_scalars: dict[str, dict[str, Any]] = {}
            for i_step in range(num_frames):
                c_step = (
                    cfg_scales_per_frame[i_step]
                    if cfg_scales_per_frame is not None
                    else cfg_scales
                )
                obs_scalars[str(i_step)] = {
                    "temperature": round(float(temperature), 6),
                    "top_k": int(top_k),
                    "dad_alpha": round(float(dad_alpha), 6),
                    "musiccoca": round(float(c_step["musiccoca"]), 6),
                    "audio": round(float(c_step["audio"]), 6),
                    "role": round(float(c_step["role"]), 6),
                }
            atomic_write_json(
                out_call_trace_path,
                {
                    "schema": "mrt3.mlx.call_trace.v1",
                    "num_frames": num_frames,
                    "seed": int(seed),
                    "prng_state_index": 1,
                    "prng_key_u32": prng_key,
                    "packed_cond_shape": list(packed.shape),
                    "packed_cond_sha256": sha256_array(packed),
                    "packed_cond_npy_name": packed_p.name,
                    "signature_has_dad_alpha": True,
                    "observed_scalars_sha256": sha256_json(obs_scalars),
                    "observed_scalars_by_step": obs_scalars,
                },
            )
        if self.mrt._mutate_template_on_call == self.calls:
            self.mrt._initial_state[0][0] = 999.0
        return wav, q0, False, 0.01


def _make_fake_driver(
    *,
    repo_root: Path,
    budget_ledger: Path,
    max_renders: int = 11,
    corrupt_a1_step: int | None = None,
    return_inner_cached_on_call: int | None = None,
    mutate_template_on_call: int | None = None,
    overload_on_call: int | None = None,
) -> OfflineMlxDriver:
    mrt = _FakeDiscoveryMrt(mutate_template_on_call=mutate_template_on_call)
    runner = _FakeDiscoveryRunner(
        mrt,
        corrupt_a1_step=corrupt_a1_step,
        return_inner_cached_on_call=return_inner_cached_on_call,
        overload_on_call=overload_on_call,
    )
    drv = OfflineMlxDriver(
        mlxfn_name="fake_cotter_s0400",
        repo_root=repo_root,
        max_new_renders=max_renders,
        budget_ledger_path=budget_ledger,
    )
    drv._runner = runner
    drv._digests = {
        "mlxfn_name": "fake_cotter_s0400",
        "model_files_sha256": {"fake.mlxfn": "1" * 64},
        "spectrostream_files_sha256": {"enc": "2" * 64},
        "musiccoca_files_sha256": {"mc": "3" * 64},
        "priming_policy": "encode_stream_drop_first_frame",
        "mrt3_goose_git_commit": "a499b00",
        "code_snapshot_sha256": "4" * 64,
    }
    return drv


# ==============================================================================
# Test 1: Pinned R0 rev2 Prompts & Sealed C1 Exclusion (Codex D0 #1)
# ==============================================================================


def test_d1_pinned_prompts_strict_source_and_c1_exclusion(tmp_path: Path) -> None:
    """Pin exact run0_fingerprint_v1_rev2 prompt_candidates.json SHA-256, windows, & codes."""
    prompts = load_pinned_discovery_prompts(LIVE_EXPERIMENTS_ROOT, verify_pinned_digest=True)
    assert prompts["source_study"] == REQUIRED_PROMPT_SOURCE_STUDY
    assert prompts["prompt_candidates_sha256"] == PINNED_PROMPT_CANDIDATES_SHA256
    assert prompts["ctx_I"]["slice_id"] == PINNED_ANCHOR_A["slice_id"]
    assert prompts["ctx_I"]["effective_k4"] == [634, 805, 809, 565]
    assert prompts["ctx_I"]["start_sec"] == 28.4
    assert prompts["ctx_II"]["slice_id"] == PINNED_CONTRAST_B3["slice_id"]
    assert prompts["ctx_II"]["effective_k4"] == [140, 245, 277, 124]
    assert prompts["ctx_II"]["start_sec"] == 41.003
    assert prompts["reserve_C_sealed"]["strictly_excluded"] is True
    assert (
        prompts["reserve_C_sealed"]["recording_group_id"]
        == PINNED_RESERVE_C1["recording_group_id"]
    )

    # Tampering one code in a disposable copy MUST fail loudly!
    copy_root = tmp_path / "exp"
    r0_copy = copy_root / REQUIRED_PROMPT_SOURCE_STUDY
    r0_copy.mkdir(parents=True)
    doc = json.loads(
        (LIVE_EXPERIMENTS_ROOT / REQUIRED_PROMPT_SOURCE_STUDY / "prompt_candidates.json").read_text(
            "utf-8"
        )
    )
    doc["anchor_A"]["effective_k4"] = [696, 616, 470, 811]
    (r0_copy / "prompt_candidates.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(AssertionError):
        load_pinned_discovery_prompts(copy_root, verify_pinned_digest=True)
    with pytest.raises(AssertionError):
        load_pinned_discovery_prompts(copy_root, verify_pinned_digest=False)


# ==============================================================================
# Test 2: Discovery Bundle, Cross-Arm Checks, & Negative Post-Setup Evidence
# ==============================================================================


def test_d1_discovery_bundle_cross_arm_and_post_setup_negative_cases(tmp_path: Path) -> None:
    """Verify 5 guitar-free arms, T taper, & negative cases for post-setup/surface/origin."""
    repo, _exp_root, sdir, bundle = _setup_synthetic_discovery_env(tmp_path)
    verify_staged_discovery_bundle(sdir)
    assert not (sdir / "fixtures/stems/guitar.wav").exists()

    # Happy path across all 5 arms
    mcp_sends: dict[str, np.ndarray] = {}
    for arm in DISCOVERY_ARMS:
        ev = verify_discovery_drive_evidence(
            sdir / "drive_evidence/mcp" / arm,
            arm=arm,
            bundle=bundle,
            study_dir=sdir,
            expected_surface="window",
            expected_git_commit="00dd70f-dirty",
        )
        assert ev["model_oracle_max_abs_err"] == 0.0
        assert ev["monitor_oracle_max_abs_err"] == 0.0
        mcp_sends[arm] = ev["model_pcm"]

    pad_pcm, _ = sf.read(str(sdir / "fixtures/stems/pad.wav"), dtype="float32", always_2d=True)
    drums_pcm, _ = sf.read(str(sdir / "fixtures/stems/drums.wav"), dtype="float32", always_2d=True)
    taper_pcm, _ = sf.read(
        str(sdir / "fixtures/stems/drums_taper_29s.wav"), dtype="float32", always_2d=True
    )
    xarm = verify_cross_arm_sends(
        mcp_sends, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=taper_pcm
    )
    assert xarm["z_exact_zero"] is True
    assert xarm["t_equals_pk_before_187200"] is True
    assert xarm["t_equals_p_from_192000"] is True
    assert (
        DISCOVERY_TAPER_START_FRAME
        <= xarm["t_first_diff_vs_pk_frame"]
        < DISCOVERY_TAPER_END_FRAME
    )
    assert 0 < xarm["t_taper_differing_frames_count"] < (
        DISCOVERY_TAPER_END_FRAME - DISCOVERY_TAPER_START_FRAME
    )

    # Negative 1: Missing post-setup assert.state in steps.jsonl -> REJECTED!
    bad_missing = tmp_path / "neg_missing_post"
    _write_fake_drive_evidence_for_arm(
        edir=bad_missing, arm="T", bundle=bundle, study_dir=sdir,
        drop_post_setup_path="mixer.bus.drums.playing",
    )
    with pytest.raises(AssertionError):
        verify_discovery_drive_evidence(
            bad_missing, arm="T", bundle=bundle, study_dir=sdir,
            expected_surface="window", expected_git_commit="00dd70f-dirty",
        )

    # Negative 2: Incorrect post-setup assert.state actual value -> REJECTED!
    bad_actual = tmp_path / "neg_wrong_post"
    _write_fake_drive_evidence_for_arm(
        edir=bad_actual, arm="T", bundle=bundle, study_dir=sdir,
        corrupt_post_setup_actual=("mixer.bus.drums.playing", False),
    )
    with pytest.raises(AssertionError):
        verify_discovery_drive_evidence(
            bad_actual, arm="T", bundle=bundle, study_dir=sdir,
            expected_surface="window", expected_git_commit="00dd70f-dirty",
        )

    # Negative 3: Arm T drums still playing at end (looped back in!) -> REJECTED!
    bad_end_t = tmp_path / "neg_end_t"
    _write_fake_drive_evidence_for_arm(
        edir=bad_end_t, arm="T", bundle=bundle, study_dir=sdir,
        override_end_drums_playing=True,
    )
    with pytest.raises(AssertionError):
        verify_discovery_drive_evidence(
            bad_end_t, arm="T", bundle=bundle, study_dir=sdir,
            expected_surface="window", expected_git_commit="00dd70f-dirty",
        )

    # Negative 4: Reused simulator (startFrame != 0 or startingFixtureGeneration != 0) -> REJECTED!
    bad_origin = tmp_path / "neg_origin"
    _write_fake_drive_evidence_for_arm(
        edir=bad_origin, arm="PK", bundle=bundle, study_dir=sdir,
        start_frame=1_392_000, starting_gen=1,
    )
    with pytest.raises(AssertionError):
        verify_discovery_drive_evidence(
            bad_origin, arm="PK", bundle=bundle, study_dir=sdir,
            expected_surface="window", expected_git_commit="00dd70f-dirty",
        )

    # Negative 5: Non-zero sample in Z capture -> REJECTED!
    bad_z = tmp_path / "neg_z"
    _write_fake_drive_evidence_for_arm(
        edir=bad_z, arm="Z", bundle=bundle, study_dir=sdir, corrupt_z_nonzero=True,
    )
    with pytest.raises(AssertionError):
        verify_discovery_drive_evidence(
            bad_z, arm="Z", bundle=bundle, study_dir=sdir,
            expected_surface="window", expected_git_commit="00dd70f-dirty",
        )


# ==============================================================================
# Test 3: MLX Driver Fault Injections (_inner_cached, Packed Zeros, int64 Bounds)
# ==============================================================================


def test_d1_mlx_hardening_inner_cache_packed_zero_and_int64_bounds(tmp_path: Path) -> None:
    """Reproduce & reject Codex D0 #3 fault injections: _inner_cached, zero packed, bad int64."""
    sched = compile_performance_schedule(
        {
            "num_frames": DISCOVERY_NUM_STEPS,
            "baseline_cfg": dict(DISCOVERY_BASELINE_CFG),
            "window_start_step": 0,
            "window_end_step": 0,
            "window_audio_cfg": 1.2,
        }
    )
    assert expected_cfg_bins(DISCOVERY_BASELINE_CFG) == {"musiccoca": 12, "audio": 12, "role": 23}

    # 3A. Fake all-zero packed (1, 1, 21) tensor MUST fail verify_mlxfn_step_args!
    class _ZeroPackedMrt(_FakeDiscoveryMrt):
        def _build_mlxfn_args(
            self, cond: dict[str, Any], scales: dict[str, float], temp: float, top_k: int
        ) -> list[np.ndarray]:
            args = super()._build_mlxfn_args(cond, scales, temp, top_k)
            args[0] = np.zeros((1, 1, 21), dtype=np.int32)
            return args

    toks = np.full((DISCOVERY_NUM_STEPS, 8), 5, dtype=np.int32)
    with pytest.raises(AssertionError, match="packed conditioning mismatch"):
        verify_mlxfn_step_args(
            _ZeroPackedMrt(),
            guitar_tokens=toks,
            style_codes_raw=PINNED_ANCHOR_A["codes_12"],
            schedule=sched,
            check_steps=DISCOVERY_CHECK_STEPS,
        )

    # Valid packed tensor passes & separates observed float scalars from analytical CFG bins
    ok_check = verify_mlxfn_step_args(
        _FakeDiscoveryMrt(),
        guitar_tokens=toks,
        style_codes_raw=PINNED_ANCHOR_A["codes_12"],
        schedule=sched,
        check_steps=DISCOVERY_CHECK_STEPS,
    )
    assert ok_check["packed_conditioning_verified"] is True
    assert ok_check["expected_cfg_bins_by_step"]["0"] == {"musiccoca": 12, "audio": 12, "role": 23}
    assert ok_check["observed_scalars_by_step"]["0"]["audio"] == 1.2

    # 3B. Inner runner returning cached=True on bypass_cache=True MUST fail inside charged scope!
    led = tmp_path / "ledger.jsonl"
    drv_hit = _make_fake_driver(
        repo_root=tmp_path, budget_ledger=led, max_renders=2, return_inner_cached_on_call=1
    )
    with pytest.raises(RuntimeError, match="inner_cached=True"):
        drv_hit.render_take(
            guitar_tokens=toks,
            style_codes_raw=PINNED_ANCHOR_A["codes_12"],
            schedule=sched,
            seed=42,
            out_dir=tmp_path / "out",
            take_stem="test_hit",
            bypass_cache=True,
        )
    evs = [json.loads(ln) for ln in led.read_text("utf-8").splitlines() if ln.strip()]
    assert [e["status"] for e in evs] == ["dispatched", "failed"]

    # 3C. Vendored encoder returning out-of-range int64 MUST fail BEFORE int32 conversion!
    class _BadRangeMrt(_FakeDiscoveryMrt):
        def _encode_stream(self, wf: Any, state: Any) -> np.ndarray:
            arr = np.zeros((DISCOVERY_NUM_STEPS, 8), dtype=np.int64)
            arr[10, 2] = 1024
            return arr

    drv_bad = _make_fake_driver(repo_root=tmp_path, budget_ledger=tmp_path / "l2.jsonl")
    drv_bad._runner.mrt = _BadRangeMrt()
    with pytest.raises(AssertionError, match="out of"):
        drv_bad.encode_model_send_fresh(
            np.zeros((RUN_TOTAL_FRAMES, 2), dtype=np.float32),
            expected_num_frames=DISCOVERY_NUM_STEPS,
        )


# ==============================================================================
# Test 4: Dry-Run, Warm-Reset Gate (Pass/Fail/Interrupt/Recovery), Collapse & Order
# ==============================================================================


def test_d1_warm_reset_gate_pass_fail_interrupt_recovery_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise dry-run (0 catalog writes), full 11/11 run, A1 mismatch stop, interrupted gate
    process-loss vs post-A1 recovery, distinct collapse, and Gate->Expansion ledger order."""
    import mrt3_goose.experiments.discovery_pilot as dp_mod

    monkeypatch.setattr(dp_mod, "practice_studio_launcher_revision", lambda _: "00dd70f-dirty")
    monkeypatch.setattr(
        dp_mod,
        "collect_runtime_digests",
        lambda *a, **kw: {
            "mlxfn_name": "fake_cotter_s0400",
            "model_files_sha256": {"fake.mlxfn": "1" * 64},
            "spectrostream_files_sha256": {"enc": "2" * 64},
            "musiccoca_files_sha256": {"mc": "3" * 64},
            "priming_policy": "encode_stream_drop_first_frame",
            "mrt3_goose_git_commit": "a499b00",
            "code_snapshot_sha256": "4" * 64,
        },
    )

    # 4A. Dry-run writes dry_run_manifest.json with ZERO catalog writes & balanced expansion order!
    repo, exp_root, sdir, _bundle = _setup_synthetic_discovery_env(tmp_path / "happy")
    sid = "discovery_test_v1"
    dry = build_discovery_dry_run_manifest(
        study_id=sid, repo_root=repo, experiments_root=exp_root, practice_studio_root=repo,
        model_name="fake_cotter_s0400",
    )
    assert dry["dry_run"] is True and dry["mlx_renders_executed"] == 0
    assert dry["catalog_writes_executed"] == 0
    assert not (exp_root / "catalog.sqlite").exists()
    assert not (sdir / "design.json").exists()
    order = dry["execution_order"]
    assert len(order) == 11
    assert [(r["context_id"], r["arm"], r["is_gate_repeat"]) for r in order[:3]] == [
        ("ctx_I", "PK", False),
        ("ctx_II", "K", False),
        ("ctx_I", "PK", True),
    ]
    exp_ctxs = [r["context_id"] for r in order[3:]]
    assert exp_ctxs.count("ctx_I") == 4 and exp_ctxs.count("ctx_II") == 4
    assert all(exp_ctxs[i] != exp_ctxs[i + 1] for i in range(len(exp_ctxs) - 1))

    # 4B. Full 11/11 happy path + strict read-only standalone verification!
    led = sdir / "_budget/render_budget.jsonl"
    drv = _make_fake_driver(repo_root=repo, budget_ledger=led, max_renders=11)
    res = run_discovery_pilot(
        study_id=sid, repo_root=repo, experiments_root=exp_root, practice_studio_root=repo,
        model_name="fake_cotter_s0400", driver_override=drv,
    )
    assert res["study_status"] == "completed" and res["takes_completed"] == 11
    assert drv._runner.calls == 11 and drv._runner.mrt.encode_calls == 11
    v_ok = verify_published_discovery_study(
        study_id=sid, repo_root=repo, experiments_root=exp_root, practice_studio_root=repo
    )
    assert v_ok["verified"] is True and v_ok["warm_reset_passed"] is True
    assert v_ok["audition_primary_clips"] == 12 and v_ok["audition_rescue_clips"] == 10

    # Gate -> Expansion ledger swap MUST be rejected!
    r_sw = tmp_path / "swapped_gate"
    shutil.copytree(repo, r_sw)
    e_sw = r_sw / "data/eval/experiments"
    led_sw = e_sw / sid / "_budget/render_budget.jsonl"
    evs = [json.loads(ln) for ln in led_sw.read_text("utf-8").splitlines() if ln.strip()]
    pairs = [evs[i : i + 2] for i in range(0, len(evs), 2)]
    pairs[2], pairs[3] = pairs[3], pairs[2]
    for s_idx, pair in enumerate(pairs, 1):
        pair[0]["slot_number"] = s_idx
    led_sw.write_text(
        "\n".join(json.dumps(e) for p in pairs for e in p) + "\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="dispatched without exact A0 -> B -> A1 gate"):
        verify_published_discovery_study(
            study_id=sid, repo_root=r_sw, experiments_root=e_sw, practice_studio_root=r_sw
        )

    # 4C. Warm-reset mismatch on A1 at step 250 -> stops at 3/11 with exact mismatch coords!
    repo_m, exp_m, sdir_m, _ = _setup_synthetic_discovery_env(tmp_path / "mismatch")
    drv_m = _make_fake_driver(
        repo_root=repo_m, budget_ledger=sdir_m / "_budget/render_budget.jsonl",
        max_renders=11, corrupt_a1_step=250,
    )
    res_m = run_discovery_pilot(
        study_id=sid, repo_root=repo_m, experiments_root=exp_m, practice_studio_root=repo_m,
        model_name="fake_cotter_s0400", driver_override=drv_m,
    )
    assert res_m["study_status"] == "stopped_incomplete"
    assert res_m["stop_reason"] == "warm_reset_determinism_gate_failed"
    assert drv_m._runner.calls == 3 and res_m["budget_used"] == 3
    fm = res_m["warm_reset_gate"]["first_mismatch"]
    assert fm["stage"] == "output_codes" and fm["step"] == 250 and fm["depth"] == 3
    assert not (sdir_m / "audition/public_queue.json").exists()
    assert verify_published_discovery_study(
        study_id=sid, repo_root=repo_m, experiments_root=exp_m, practice_studio_root=repo_m,
        allow_stopped=True,
    )["study_status"] == "stopped_incomplete"
    with pytest.raises(AssertionError, match="stopped incomplete"):
        verify_published_discovery_study(
            study_id=sid, repo_root=repo_m, experiments_root=exp_m, practice_studio_root=repo_m,
            allow_stopped=False,
        )

    # 4D. Process loss after B (before A1) -> fresh worker on --resume stops with 0 extra slots!
    repo_b, exp_b, sdir_b, _ = _setup_synthetic_discovery_env(tmp_path / "loss_after_b")
    led_b = sdir_b / "_budget/render_budget.jsonl"
    drv_b1 = _make_fake_driver(repo_root=repo_b, budget_ledger=led_b, max_renders=11)
    orig_rec = ExperimentCatalog.record_attempt
    rec_seen = 0

    def _crash_after_b(self: Any, **kwargs: Any) -> Path:
        nonlocal rec_seen
        out = orig_rec(self, **kwargs)
        if kwargs.get("study_id") == sid:
            rec_seen += 1
            if rec_seen == 2:
                raise KeyboardInterrupt("simulated process death right after B")
        return out

    monkeypatch.setattr(ExperimentCatalog, "record_attempt", _crash_after_b)
    with pytest.raises(KeyboardInterrupt):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_b, experiments_root=exp_b, practice_studio_root=repo_b,
            model_name="fake_cotter_s0400", driver_override=drv_b1,
        )
    monkeypatch.setattr(ExperimentCatalog, "record_attempt", orig_rec)
    assert drv_b1._runner.calls == 2

    drv_b2 = _make_fake_driver(repo_root=repo_b, budget_ledger=led_b, max_renders=11)
    res_b2 = run_discovery_pilot(
        study_id=sid, repo_root=repo_b, experiments_root=exp_b, practice_studio_root=repo_b,
        model_name="fake_cotter_s0400", resume=True, driver_override=drv_b2,
    )
    assert drv_b2._runner.calls == 0
    assert res_b2["study_status"] == "stopped_incomplete"
    assert res_b2["stop_reason"] == "warm_gate_interrupted_across_process"

    # 4E. Registration loss AFTER A1 rendered in same worker -> recovers with 0 extra slots!
    repo_a1, exp_a1, sdir_a1, _ = _setup_synthetic_discovery_env(tmp_path / "loss_after_a1")
    led_a1 = sdir_a1 / "_budget/render_budget.jsonl"
    drv_a1_1 = _make_fake_driver(repo_root=repo_a1, budget_ledger=led_a1, max_renders=11)
    fired_a1 = False

    def _fail_a1_manifest_once(self: Any, **kwargs: Any) -> Path:
        nonlocal fired_a1
        if (
            not fired_a1
            and kwargs.get("study_id") == sid
            and "gate_warm_repeat" in str(kwargs.get("trial_id"))
        ):
            fired_a1 = True
            raise OSError("simulated registration failure after A1 completed render")
        return orig_rec(self, **kwargs)

    monkeypatch.setattr(ExperimentCatalog, "record_attempt", _fail_a1_manifest_once)
    with pytest.raises(OSError, match="simulated registration failure after A1"):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_a1, experiments_root=exp_a1,
            practice_studio_root=repo_a1, model_name="fake_cotter_s0400",
            driver_override=drv_a1_1,
        )
    monkeypatch.setattr(ExperimentCatalog, "record_attempt", orig_rec)
    assert drv_a1_1._runner.calls == 3
    assert len(list((sdir_a1 / "_pending").glob("*.json"))) == 1

    drv_a1_2 = _make_fake_driver(repo_root=repo_a1, budget_ledger=led_a1, max_renders=11)
    res_a1_2 = run_discovery_pilot(
        study_id=sid, repo_root=repo_a1, experiments_root=exp_a1,
        practice_studio_root=repo_a1, model_name="fake_cotter_s0400",
        resume=True, driver_override=drv_a1_2,
    )
    assert drv_a1_2._runner.calls == 8  # exact 8 expansion calls; 0 extra gate slots!
    assert res_a1_2["study_status"] == "completed" and res_a1_2["budget_used"] == 11
    assert verify_published_discovery_study(
        study_id=sid, repo_root=repo_a1, experiments_root=exp_a1, practice_studio_root=repo_a1
    )["verified"] is True

    # 4F. Distinct-guide collapse (K encodes identically to PK) halts BEFORE dispatching K!
    repo_c, exp_c, sdir_c, _ = _setup_synthetic_discovery_env(tmp_path / "collapse")
    drv_c = _make_fake_driver(
        repo_root=repo_c, budget_ledger=sdir_c / "_budget/render_budget.jsonl", max_renders=11
    )

    class _CollapseMrt(_FakeDiscoveryMrt):
        def _encode_stream(self, wf: Any, state: Any) -> np.ndarray:
            return np.full((DISCOVERY_NUM_STEPS, 8), 42, dtype=np.int64)

    drv_c._runner.mrt = _CollapseMrt()
    res_c = run_discovery_pilot(
        study_id=sid, repo_root=repo_c, experiments_root=exp_c, practice_studio_root=repo_c,
        model_name="fake_cotter_s0400", driver_override=drv_c,
    )
    assert res_c["study_status"] == "stopped_incomplete"
    assert res_c["stop_reason"] == "distinct_guide_arms_collapsed"
    assert drv_c._runner.calls == 1  # A0 ran; B (K) collapsed to PK and saved slot 2!


# ==============================================================================
# Test 5: V2->V3 Disposable Catalog Upgrade, Pre-Reveal Lock, Rescue & Loudness
# ==============================================================================


def test_d1_catalog_v2_disposable_upgrade_and_pre_reveal_lock_ballot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify disposable copy of live v2 catalog upgrades cleanly to v3, and exercise full
    pre-reveal lock, blind vs informed rescue, >=20 s Keep span, repeat reversal, & loudness."""
    import mrt3_goose.experiments.discovery_pilot as dp_mod

    monkeypatch.setattr(dp_mod, "practice_studio_launcher_revision", lambda _: "00dd70f-dirty")

    # 5A. Disposable copy of REAL existing production v2 catalog.sqlite + durable JSON/JSONL!
    if (LIVE_EXPERIMENTS_ROOT / "catalog.sqlite").is_file():
        fake_repo = tmp_path / "v2_fake_repo"
        v2_copy = fake_repo / "data/eval/experiments"
        v2_copy.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LIVE_EXPERIMENTS_ROOT / "catalog.sqlite", v2_copy / "catalog.sqlite")
        # Copy all durable metadata files (excluding large WAV/npy media) for clean rebuild check
        for p in LIVE_EXPERIMENTS_ROOT.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(LIVE_EXPERIMENTS_ROOT)
            if rel.suffix in {".json", ".jsonl"}:
                dst = v2_copy / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)

        before_bytes = (v2_copy / "catalog.sqlite").read_bytes()
        ro_cat = ExperimentCatalog(v2_copy, repo_root=fake_repo, read_only=True)
        ro_ids = ro_cat.identity_snapshot()
        assert (v2_copy / "catalog.sqlite").read_bytes() == before_bytes
        assert ro_cat.is_session_revealed("run2_gms_input_strength_v1") is True

        # Writable open upgrades v2 -> v3 seamlessly & preserves every prior identity!
        rw_cat = ExperimentCatalog(v2_copy, repo_root=fake_repo, read_only=False)
        assert rw_cat.identity_snapshot() == ro_ids
        assert rw_cat.is_session_revealed("run2_gms_input_strength_v1") is True
        assert rw_cat.is_session_locked("run2_gms_input_strength_v1") is True
        with rw_cat._connect() as conn:
            ver = conn.execute(
                "SELECT value FROM catalog_meta WHERE key = 'schema_version'"
            ).fetchone()[0]
            assert str(ver) == CATALOG_SCHEMA_VERSION
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(session_state)").fetchall()}
            assert {"locked", "locked_at", "revealed", "revealed_at"}.issubset(cols)
        # Full rebuild from durable JSON/JSONL also preserves exact prior identities!
        rw_cat.rebuild_from_disk()
        assert rw_cat.identity_snapshot() == ro_ids

    # 5B. Build synthetic completed discovery study & test full HTTP ballot + lock + rescue!
    repo, exp_root, sdir, _ = _setup_synthetic_discovery_env(tmp_path / "ballot")
    sid = "discovery_test_v1"
    drv = _make_fake_driver(
        repo_root=repo, budget_ledger=sdir / "_budget/render_budget.jsonl", max_renders=11
    )
    run_discovery_pilot(
        study_id=sid, repo_root=repo, experiments_root=exp_root, practice_studio_root=repo,
        model_name="fake_cotter_s0400", driver_override=drv,
    )

    app = DiscoveryAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)

    def _req(path: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, Any]:
        code, ctype, raw = app.dispatch_http(method, path, body)
        if ctype.startswith("audio/"):
            return code, raw
        return code, json.loads(raw.decode("utf-8"))

    code, q = _req("/api/queue")
    assert code == 200 and q["total_clips"] == 12 and q["reveal"] is None
    assert q["rescue_unlocked"] is False
    clips = q["clips"]
    c0 = clips[0]["clip_id"]

    # Premature lock, rescue, & reveal MUST all return 409!
    assert _req("/api/lock_primary", "POST", {})[0] == 409
    assert _req("/api/rescue/start", "POST", {})[0] == 409
    assert _req("/api/rescue/queue")[0] == 409
    assert _req("/api/reveal_session", "POST", {})[0] == 409

    # Keep with < 20 s contiguous span MUST be rejected on server (400)!
    st_short, _ = _req(
        "/api/rate",
        "POST",
        {"clip_id": c0, "verdict": "keep", "span_in_sec": 2.0, "span_out_sec": 18.0},
    )
    assert st_short == 400

    # Audio view returns valid 24 s PCM16 WAV <= -1.0 dBTP
    st_aud, wav_b = _req(f"/api/audio/{c0}")
    assert st_aud == 200
    pcm_v, sr_v = sf.read(io.BytesIO(wav_b), dtype="float32", always_2d=True)
    assert sr_v == SR and pcm_v.shape == (24 * SR, 2)
    assert true_peak_dbfs_48k(pcm_v) <= -1.0

    # Identify one hidden repeat pair from blind_key strictly inside test to trigger reversal
    bkey = json.loads((sdir / "audition/blind_key.json").read_text("utf-8"))
    rep_meta = next(m for m in bkey["clips_by_id"].values() if m["is_hidden_repeat"])
    rev_pair = (rep_meta["repeat_of_clip_id"], rep_meta["clip_id"])

    for idx_c, entry in enumerate(clips):
        cid = entry["clip_id"]
        if cid == rev_pair[0]:
            verdict = "keep"
        elif cid == rev_pair[1]:
            verdict = "pass"
        else:
            verdict = "keep" if idx_c % 2 == 0 else "maybe"
        st_r, _ = _req(
            "/api/rate",
            "POST",
            {
                "clip_id": cid,
                "verdict": verdict,
                "first_urge_sec": 3.5 if verdict == "keep" else None,
                "room_for_guitar": "spacious",
                "distinctive_groove": "distinctive",
                "harmonic_confidence": "confident",
                "same_idea_as_clip_id": (c0 if idx_c == 2 else None),
            },
        )
        assert st_r == 200

    # Atomically lock primary BEFORE reveal!
    st_lk, q_lk = _req("/api/lock_primary", "POST", {})
    assert st_lk == 200 and q_lk["primary_locked"] is True and q_lk["primary_revealed"] is False
    assert q_lk["rescue_unlocked"] is True and q_lk["reveal"] is None

    # Stale-tab edit AFTER lock MUST fail 409, & survive restart + rebuild!
    assert _req("/api/rate", "POST", {"clip_id": c0, "verdict": "pass"})[0] == 409
    ExperimentCatalog(exp_root, repo_root=repo).rebuild_from_disk()
    reloaded = DiscoveryAuditionApp(study_id=sid, experiments_root=exp_root, repo_root=repo)
    assert reloaded.get_queue_payload()["primary_locked"] is True
    with pytest.raises(SessionLockedError):
        reloaded.submit_primary_rating({"clip_id": c0, "verdict": "pass"})

    # Start BLIND rescue before reveal -> withholds BOTH mappings until complete or abandoned!
    st_rs, rq = _req("/api/rescue/start", "POST", {})
    assert st_rs == 200 and rq["rescue_status"]["mode"] == "blind" and rq["reveal"] is None
    assert _req("/api/reveal_session", "POST", {})[0] == 409  # blocked during blind rescue!

    rc0 = rq["clips"][0]["clip_id"]
    st_rr, rq2 = _req(
        "/api/rescue/rate",
        "POST",
        {"clip_id": rc0, "verdict": "keep", "span_in_sec": 1.0, "span_out_sec": 23.0},
    )
    assert st_rr == 200
    # Parent timeline translated by +4.0 s -> [5.0, 27.0] s!
    assert rq2["ratings"][rc0]["parent_span_in_sec"] == 5.0
    assert rq2["ratings"][rc0]["parent_span_out_sec"] == 27.0
    assert rq2["ratings"][rc0]["rescue_mode"] == "blind"
    assert (exp_root / "judgments" / f"{rescue_study_namespace(sid)}.judgments.jsonl").is_file()

    # Explicitly abandon blind rescue -> unlocks reveal!
    assert _req("/api/rescue/abandon", "POST", {})[0] == 200
    st_rev, q_rev = _req("/api/reveal_session", "POST", {})
    assert st_rev == 200 and q_rev["primary_revealed"] is True
    assert q_rev["reveal"]["any_keep_pass_reversal"] is True
    assert q_rev["reveal"]["ranking_status"] == "inconclusive_relisten_required_after_rest"
    # Post-reveal edit still rejected 409!
    assert _req("/api/rate", "POST", {"clip_id": c0, "verdict": "pass"})[0] == 409

    # 5C. Informed rescue path (primary revealed FIRST -> rescue explicitly labeled 'informed')
    repo_i, exp_i, sdir_i, _ = _setup_synthetic_discovery_env(tmp_path / "informed")
    drv_i = _make_fake_driver(
        repo_root=repo_i, budget_ledger=sdir_i / "_budget/render_budget.jsonl", max_renders=11
    )
    run_discovery_pilot(
        study_id=sid, repo_root=repo_i, experiments_root=exp_i, practice_studio_root=repo_i,
        model_name="fake_cotter_s0400", driver_override=drv_i,
    )
    app_i = DiscoveryAuditionApp(study_id=sid, experiments_root=exp_i, repo_root=repo_i)
    for entry in app_i.get_queue_payload()["clips"]:
        app_i.submit_primary_rating({"clip_id": entry["clip_id"], "verdict": "maybe"})
    app_i.reveal_session()
    rq_inf = app_i.start_rescue_session()
    assert rq_inf["rescue_status"]["mode"] == "informed"
    rc_inf0 = rq_inf["clips"][0]["clip_id"]
    rq_inf2 = app_i.submit_rescue_rating({"clip_id": rc_inf0, "verdict": "keep"})
    assert rq_inf2["ratings"][rc_inf0]["rescue_mode"] == "informed"

    # 5D. Output-driven loudness policy: silence == 0 dB; quiet sparse spike <= 0 dB & <= -1 dBTP.
    sil_p = tmp_path / "exact_silence.wav"
    sf.write(str(sil_p), np.zeros((RUN_TOTAL_FRAMES, 2), dtype=np.float32), SR, subtype="PCM_16")
    _, sil_info = render_discovery_excerpt_wav_bytes(
        band_wav_path=sil_p, window_kind="primary_0_24"
    )
    assert sil_info["signal_class"] == "silent" and sil_info["gain_db"] == 0.0

    spike = np.zeros((RUN_TOTAL_FRAMES, 2), dtype=np.float32)
    spike[5 * SR, 0] = 0.999
    sp_p = tmp_path / "quiet_spike.wav"
    sf.write(str(sp_p), spike, SR, subtype="PCM_16")
    _, sp_info = render_discovery_excerpt_wav_bytes(band_wav_path=sp_p, window_kind="primary_0_24")
    assert sp_info["gain_db"] < 0.0 and sp_info["delivered_true_peak_dbtp"] <= -1.0

    # Objective onset returns None ("never") on silence and exact seconds on active audio!
    assert compute_objective_onset_sec(np.zeros((RUN_TOTAL_FRAMES, 2), dtype=np.float32)) is None
    tone = np.zeros((RUN_TOTAL_FRAMES, 2), dtype=np.float32)
    tone[2 * SR : 3 * SR, :] = 0.1
    assert compute_objective_onset_sec(tone) == 2.0


# ==============================================================================
# Test 6: D1/D2 Review Finding 1 — Reset Mutation, Missing Proof & Resume Guard
# ==============================================================================


def test_d1_review_finding1_template_mutation_missing_proof_and_resume_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep failed resets failed across restart, reject missing post-render proof without
    fabricating after-hashes, preserve genuine post-proof recovery, & refuse --resume on
    completed publication with zero mutated files."""
    import mrt3_goose.experiments.discovery_pilot as dp_mod

    monkeypatch.setattr(dp_mod, "practice_studio_launcher_revision", lambda _: "00dd70f-dirty")
    sid = "discovery_test_v1"

    # 6A. Live mutate on A1 (slot 3): stops immediately at 3 calls; resume refuses with 0 calls.
    repo_m, exp_m, sdir_m, _ = _setup_synthetic_discovery_env(tmp_path / "mutate")
    led_m = sdir_m / "_budget/render_budget.jsonl"
    drv_m1 = _make_fake_driver(
        repo_root=repo_m, budget_ledger=led_m, max_renders=11, mutate_template_on_call=3
    )
    res_m1 = run_discovery_pilot(
        study_id=sid, repo_root=repo_m, experiments_root=exp_m, practice_studio_root=repo_m,
        model_name="fake_cotter_s0400", driver_override=drv_m1,
    )
    assert drv_m1._runner.calls == 3
    assert res_m1["study_status"] == "stopped_incomplete"
    assert res_m1["stop_reason"] == "model_initial_state_template_mutated"
    assert not (sdir_m / "_in_progress.json").exists()
    assert not (sdir_m / "audition/public_queue.json").exists()

    drv_m2 = _make_fake_driver(repo_root=repo_m, budget_ledger=led_m, max_renders=11)
    with pytest.raises(RuntimeError, match="stopped_incomplete"):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_m, experiments_root=exp_m, practice_studio_root=repo_m,
            model_name="fake_cotter_s0400", resume=True, driver_override=drv_m2,
        )
    assert drv_m2._runner.calls == 0
    ver_m = verify_published_discovery_study(
        study_id=sid, repo_root=repo_m, experiments_root=exp_m, practice_studio_root=repo_m,
        allow_stopped=True,
    )
    assert ver_m["verified"] is True and ver_m["budget_dispatched"] == 3

    # 6B. Crash AFTER A1 ledger completion BEFORE post-render proof persisted -> resume stops!
    repo_mp, exp_mp, sdir_mp, _ = _setup_synthetic_discovery_env(tmp_path / "missing_proof")
    led_mp = sdir_mp / "_budget/render_budget.jsonl"
    drv_mp1 = _make_fake_driver(repo_root=repo_mp, budget_ledger=led_mp, max_renders=11)
    orig_hash = dp_mod.hash_mlx_state_template
    hash_calls = 0

    def _crash_before_post_proof(state_list: Any) -> str:
        nonlocal hash_calls
        hash_calls += 1
        # Call 1=pristine, 2=A0 bef, 3=A0 aft, 4=B bef, 5=B aft, 6=A1 bef, 7=A1 aft -> crash!
        if hash_calls == 7:
            raise KeyboardInterrupt("simulated kill before post-render template proof written")
        return orig_hash(state_list)

    monkeypatch.setattr(dp_mod, "hash_mlx_state_template", _crash_before_post_proof)
    with pytest.raises(KeyboardInterrupt):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_mp, experiments_root=exp_mp,
            practice_studio_root=repo_mp, model_name="fake_cotter_s0400",
            driver_override=drv_mp1,
        )
    monkeypatch.setattr(dp_mod, "hash_mlx_state_template", orig_hash)
    assert drv_mp1._runner.calls == 3
    pfiles = list((sdir_mp / "_pending").glob("*.json"))
    assert len(pfiles) == 1
    pdoc = json.loads(pfiles[0].read_text("utf-8"))
    assert "post_render_template_check_passed" not in pdoc

    drv_mp2 = _make_fake_driver(repo_root=repo_mp, budget_ledger=led_mp, max_renders=11)
    res_mp2 = run_discovery_pilot(
        study_id=sid, repo_root=repo_mp, experiments_root=exp_mp,
        practice_studio_root=repo_mp, model_name="fake_cotter_s0400",
        resume=True, driver_override=drv_mp2,
    )
    assert drv_mp2._runner.calls == 0
    assert res_mp2["study_status"] == "stopped_incomplete"
    assert res_mp2["stop_reason"] == "missing_or_failed_post_render_template_proof"
    a1_mf = json.loads(
        (
            sdir_mp
            / "attempts"
            / f"{sid}__gate_warm_repeat__ctx_I__PK"
            / f"{sid}__gate_warm_repeat__ctx_I__PK__attempt_1"
            / "manifest.json"
        ).read_text("utf-8")
    )
    assert a1_mf["model_template_sha256_after"] is None
    assert a1_mf["post_render_template_check_passed"] is False
    assert (
        verify_published_discovery_study(
            study_id=sid, repo_root=repo_mp, experiments_root=exp_mp,
            practice_studio_root=repo_mp, allow_stopped=True,
        )["verified"]
        is True
    )

    # 6C. --resume on completed publication with no _in_progress.json refuses & changes 0 files!
    repo_c, exp_c, sdir_c, _ = _setup_synthetic_discovery_env(tmp_path / "completed_resume")
    led_c = sdir_c / "_budget/render_budget.jsonl"
    drv_c1 = _make_fake_driver(repo_root=repo_c, budget_ledger=led_c, max_renders=11)
    res_c1 = run_discovery_pilot(
        study_id=sid, repo_root=repo_c, experiments_root=exp_c, practice_studio_root=repo_c,
        model_name="fake_cotter_s0400", driver_override=drv_c1,
    )
    assert res_c1["study_status"] == "completed" and not (sdir_c / "_in_progress.json").exists()

    def _snap(root_dir: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root_dir)): hashlib.sha256(p.read_bytes()).digest()
            for p in root_dir.rglob("*")
            if p.is_file()
        }

    before_snap = _snap(sdir_c)
    drv_c2 = _make_fake_driver(repo_root=repo_c, budget_ledger=led_c, max_renders=11)
    with pytest.raises(FileExistsError, match="already completed and published"):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_c, experiments_root=exp_c, practice_studio_root=repo_c,
            model_name="fake_cotter_s0400", resume=True, driver_override=drv_c2,
        )
    assert drv_c2._runner.calls == 0
    assert _snap(sdir_c) == before_snap


# ==============================================================================
# Test 7: D1/D2 Review Finding 2 — Intervening Take Trace & Clean Tampers
# ==============================================================================


def test_d1_review_finding2_intervening_take_trace_and_verifier_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject contradictory B trace inside charged call, validate native packed shape/dtype &
    all 724 observed scalar steps, and reject B<->A1 ledger swap, missing B trace, & empty gate."""
    import mrt3_goose.experiments.discovery_pilot as dp_mod

    monkeypatch.setattr(dp_mod, "practice_studio_launcher_revision", lambda _: "00dd70f-dirty")
    sid = "discovery_test_v1"

    # 7A. Contradictory B trace (seed 42, key [0,0], audio=999) fails inside slot 2!
    repo_t, exp_t, sdir_t, _ = _setup_synthetic_discovery_env(tmp_path / "trace")
    led_t = sdir_t / "_budget/render_budget.jsonl"
    drv_t = _make_fake_driver(repo_root=repo_t, budget_ledger=led_t, max_renders=11)
    orig_rb1 = drv_t._runner.render_batch1

    def _corrupt_b_trace(**kw: Any) -> Any:
        n = drv_t._runner.calls + 1
        out = orig_rb1(**kw)
        if n == 2:
            p = kw["out_call_trace_path"]
            row = json.loads(p.read_text("utf-8"))
            row["prng_key_u32"] = [0, 0]
            row["seed"] = 42
            row["observed_scalars_by_step"]["0"]["audio"] = 999.0
            p.write_text(json.dumps(row), encoding="utf-8")
        return out

    drv_t._runner.render_batch1 = _corrupt_b_trace  # type: ignore[method-assign]
    with pytest.raises(AssertionError):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_t, experiments_root=exp_t, practice_studio_root=repo_t,
            model_name="fake_cotter_s0400", driver_override=drv_t,
        )
    assert drv_t._runner.calls == 2  # Blocked A1 and all 8 expansion takes!
    led_rows = [json.loads(ln) for ln in led_t.read_text("utf-8").splitlines() if ln.strip()]
    assert led_rows[-1]["status"] == "failed"

    # 7B. Clean run + 3 independent verifier tampers + native packed shape/dtype + step-350 scalar
    repo_c, exp_c, sdir_c, _ = _setup_synthetic_discovery_env(tmp_path / "clean_tamper")
    led_c = sdir_c / "_budget/render_budget.jsonl"
    drv_c = _make_fake_driver(repo_root=repo_c, budget_ledger=led_c, max_renders=11)
    res_c = run_discovery_pilot(
        study_id=sid, repo_root=repo_c, experiments_root=exp_c, practice_studio_root=repo_c,
        model_name="fake_cotter_s0400", driver_override=drv_c,
    )
    assert res_c["study_status"] == "completed"

    def _assert_tamper_rejected(target_path: Path, mutated: bytes | None) -> None:
        orig = target_path.read_bytes()
        try:
            if mutated is None:
                target_path.unlink()
            else:
                target_path.write_bytes(mutated)
            with pytest.raises(AssertionError):
                verify_published_discovery_study(
                    study_id=sid, repo_root=repo_c, experiments_root=exp_c,
                    practice_studio_root=repo_c,
                )
        finally:
            target_path.write_bytes(orig)

    # Tamper 1: Swap B (slot 2) and A1 (slot 3) pairs in budget ledger with consecutive slots
    rows = [json.loads(ln) for ln in led_c.read_text("utf-8").splitlines() if ln.strip()]
    rows[2:6] = rows[4:6] + rows[2:4]
    rows[2]["slot_number"] = 2
    rows[4]["slot_number"] = 3
    _assert_tamper_rejected(led_c, "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))

    # Tamper 2: Remove B's call_trace.json
    b_trace_p = sdir_c / "mlx_renders/ctx_II/K/1337_ctx_II_K.call_trace.json"
    _assert_tamper_rejected(b_trace_p, None)

    # Tamper 3: Empty warm_reset_gate.json
    _assert_tamper_rejected(sdir_c / "warm_reset_gate.json", b"{}")

    # Direct check: native float32 packed array, wrong shape, & step-350 scalar mismatch rejected!
    sched = compile_performance_schedule(
        {
            "num_frames": DISCOVERY_NUM_STEPS,
            "baseline_cfg": DISCOVERY_BASELINE_CFG,
            "window_audio_cfg": DISCOVERY_BASELINE_CFG["audio"],
            "window_start_step": 0,
            "window_end_step": 0,
        }
    )
    b_toks = np.load(sdir_c / "mlx_renders/ctx_II/K/1337_ctx_II_K_input_tokens.npy")
    b_packed_p = b_trace_p.with_suffix(".packed.npy")
    orig_packed = np.load(b_packed_p)
    orig_trace_bytes = b_trace_p.read_bytes()
    orig_packed_bytes = b_packed_p.read_bytes()
    try:
        # Float dtype packed array rejected before cast
        np.save(b_packed_p, orig_packed.astype(np.float32))
        with pytest.raises(AssertionError, match="non-integer dtype"):
            verify_call_trace_against_schedule(
                call_trace_path=b_trace_p,
                guitar_tokens=b_toks,
                style_codes_raw=PINNED_CONTRAST_B3["codes_12"],
                schedule=sched,
                expected_seed=1337,
            )
        # Wrong native shape rejected before reshape
        np.save(b_packed_p, orig_packed[:, :20])
        with pytest.raises(AssertionError, match="native shape"):
            verify_call_trace_against_schedule(
                call_trace_path=b_trace_p,
                guitar_tokens=b_toks,
                style_codes_raw=PINNED_CONTRAST_B3["codes_12"],
                schedule=sched,
                expected_seed=1337,
            )
        b_packed_p.write_bytes(orig_packed_bytes)

        # Non-checkpoint step 350 scalar corruption caught even if sha updated!
        doc_350 = json.loads(orig_trace_bytes.decode("utf-8"))
        doc_350["observed_scalars_by_step"]["350"]["audio"] = 2.5
        doc_350["observed_scalars_sha256"] = sha256_json(doc_350["observed_scalars_by_step"])
        b_trace_p.write_text(json.dumps(doc_350), encoding="utf-8")
        with pytest.raises(AssertionError, match="Step 350"):
            verify_call_trace_against_schedule(
                call_trace_path=b_trace_p,
                guitar_tokens=b_toks,
                style_codes_raw=PINNED_CONTRAST_B3["codes_12"],
                schedule=sched,
                expected_seed=1337,
            )
    finally:
        b_trace_p.write_bytes(orig_trace_bytes)
        b_packed_p.write_bytes(orig_packed_bytes)

    # Full-horizon observed_scalars mismatch at step 350 caught by compare_warm_reset_pair!
    a0_obs = json.loads(
        (sdir_c / "mlx_renders/ctx_I/PK/42_ctx_I_PK.call_trace.json").read_text("utf-8")
    )["observed_scalars_by_step"]
    a1_obs = json.loads(json.dumps(a0_obs))
    a1_obs["350"]["role"] = 1.0
    zero_inp = np.zeros((DISCOVERY_NUM_STEPS, 8), dtype=np.int32)
    zero_pk = np.zeros((DISCOVERY_NUM_STEPS, 21), dtype=np.int32)
    zero_c = np.zeros((DISCOVERY_NUM_STEPS, 12), dtype=np.int32)
    zero_p = np.zeros((DISCOVERY_NUM_STEPS * FRAME_HOP_SAMPLES, 2), dtype=np.float32)
    cmp = compare_warm_reset_pair(
        a0_input_tokens=zero_inp,
        a1_input_tokens=zero_inp,
        a0_packed_rows=zero_pk,
        a1_packed_rows=zero_pk,
        a0_prng_key_u32=[0, 42],
        a1_prng_key_u32=[0, 42],
        a0_controls_sha256="x",
        a1_controls_sha256="x",
        a0_observed_scalars=a0_obs,
        a1_observed_scalars=a1_obs,
        a0_all_codes=zero_c,
        a1_all_codes=zero_c,
        a0_pcm=zero_p,
        a1_pcm=zero_p,
        a0_wav_sha256="w",
        a1_wav_sha256="w",
        worker_sessions={"A0": "ws1", "B": "ws1", "A1": "ws1"},
        template_hashes={"model_A0": "h", "model_B": "h", "model_A1": "h"},
    )
    assert cmp["passed"] is False and cmp["observed_scalars_exact"] is False
    assert cmp["first_mismatch"]["stage"] == "observed_scalars"
    assert cmp["first_mismatch"]["step"] == 350


# ==============================================================================
# Test 8: D1/D2 Review Finding 3 — Fail-Fast Overload & Prefix Stop
# ==============================================================================


def test_d1_review_finding3_fail_fast_overload_and_prefix_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop immediately on full-scale overload (take 2) and on first T-vs-PK prefix mismatch
    (slot 8, including recovered takes), leaving verifiable stopped_incomplete with no queue."""
    import mrt3_goose.experiments.discovery_pilot as dp_mod

    monkeypatch.setattr(dp_mod, "practice_studio_launcher_revision", lambda _: "00dd70f-dirty")
    sid = "discovery_test_v1"

    # 8A. Full-scale overload (-1.0) on take 2 stops IMMEDIATELY at 2 calls!
    repo_o, exp_o, sdir_o, _ = _setup_synthetic_discovery_env(tmp_path / "overload")
    led_o = sdir_o / "_budget/render_budget.jsonl"
    drv_o = _make_fake_driver(repo_root=repo_o, budget_ledger=led_o, max_renders=11)
    orig_o = drv_o._runner.render_batch1

    def _overload_take2(**kw: Any) -> Any:
        n = drv_o._runner.calls + 1
        wav, q0, hit, dt = orig_o(**kw)
        if n == 2:
            wav[1, 0] = -1.0
            sf.write(kw["out_wav_path"], wav, SR, subtype="PCM_16")
        return wav, q0, hit, dt

    drv_o._runner.render_batch1 = _overload_take2  # type: ignore[method-assign]
    res_o = run_discovery_pilot(
        study_id=sid, repo_root=repo_o, experiments_root=exp_o, practice_studio_root=repo_o,
        model_name="fake_cotter_s0400", driver_override=drv_o,
    )
    assert drv_o._runner.calls == 2
    assert res_o["study_status"] == "stopped_incomplete"
    assert res_o["stop_reason"] == "hazardous_overload_peak_detected"
    assert not (sdir_o / "_in_progress.json").exists()
    assert not (sdir_o / "audition/public_queue.json").exists()
    ver_o = verify_published_discovery_study(
        study_id=sid, repo_root=repo_o, experiments_root=exp_o, practice_studio_root=repo_o,
        allow_stopped=True,
    )
    assert ver_o["verified"] is True and ver_o["budget_dispatched"] == 2

    # 8B. T vs PK prefix mismatch stops IMMEDIATELY as soon as the first (PK, T) pair completes!
    repo_p, exp_p, sdir_p, bundle_p = _setup_synthetic_discovery_env(tmp_path / "prefix")
    prompts_p = load_pinned_discovery_prompts(exp_p)
    plan_p = build_discovery_trial_plan(
        study_id=sid, prompts=prompts_p, bundle=bundle_p, model_name="fake_cotter_s0400"
    )
    seen_arms_by_ctx: dict[str, set[str]] = {"ctx_I": set(), "ctx_II": set()}
    first_pair_slot = 0
    for tr_p in plan_p:
        seen_arms_by_ctx[str(tr_p["context_id"])].add(str(tr_p["arm"]))
        if {"PK", "T"}.issubset(seen_arms_by_ctx[str(tr_p["context_id"])]):
            first_pair_slot = int(tr_p["order_index"])
            break
    assert 4 <= first_pair_slot < 11

    led_p = sdir_p / "_budget/render_budget.jsonl"
    drv_p1 = _make_fake_driver(repo_root=repo_p, budget_ledger=led_p, max_renders=11)
    orig_p = drv_p1._runner.render_batch1

    def _corrupt_t_prefix(**kw: Any) -> Any:
        wav, q0, hit, dt = orig_p(**kw)
        if kw["out_wav_path"].stem.split("_")[-1] == "T":
            wav[0, 0] = 0.55
            sf.write(kw["out_wav_path"], wav, SR, subtype="PCM_16")
        return wav, q0, hit, dt

    drv_p1._runner.render_batch1 = _corrupt_t_prefix  # type: ignore[method-assign]
    res_p1 = run_discovery_pilot(
        study_id=sid, repo_root=repo_p, experiments_root=exp_p, practice_studio_root=repo_p,
        model_name="fake_cotter_s0400", driver_override=drv_p1,
    )
    assert drv_p1._runner.calls == first_pair_slot
    assert res_p1["study_status"] == "stopped_incomplete"
    assert res_p1["stop_reason"] == "t_vs_pk_prefix_mismatch"
    assert not (sdir_p / "_in_progress.json").exists()
    assert not (sdir_p / "audition/public_queue.json").exists()

    # Resume on durable stopped prefix mismatch refuses with 0 extra calls!
    drv_p2 = _make_fake_driver(repo_root=repo_p, budget_ledger=led_p, max_renders=11)
    with pytest.raises(RuntimeError, match="stopped_incomplete"):
        run_discovery_pilot(
            study_id=sid, repo_root=repo_p, experiments_root=exp_p, practice_studio_root=repo_p,
            model_name="fake_cotter_s0400", resume=True, driver_override=drv_p2,
        )
    assert drv_p2._runner.calls == 0
    ver_p = verify_published_discovery_study(
        study_id=sid, repo_root=repo_p, experiments_root=exp_p, practice_studio_root=repo_p,
        allow_stopped=True,
    )
    assert ver_p["verified"] is True and ver_p["budget_dispatched"] == first_pair_slot

    # 8C. Recovered pair prefix mismatch (crash right after slot 8) stops on resume with 0 calls!
    (sdir_p / "study_state.json").unlink()
    atomic_write_json(sdir_p / "_in_progress.json", {"study_id": sid, "status": "in_progress"})
    drv_p3 = _make_fake_driver(repo_root=repo_p, budget_ledger=led_p, max_renders=11)
    res_p3 = run_discovery_pilot(
        study_id=sid, repo_root=repo_p, experiments_root=exp_p, practice_studio_root=repo_p,
        model_name="fake_cotter_s0400", resume=True, driver_override=drv_p3,
    )
    assert drv_p3._runner.calls == 0
    assert res_p3["study_status"] == "stopped_incomplete"
    assert res_p3["stop_reason"] == "t_vs_pk_prefix_mismatch"
    assert not (sdir_p / "_in_progress.json").exists()
    assert (
        verify_published_discovery_study(
            study_id=sid, repo_root=repo_p, experiments_root=exp_p, practice_studio_root=repo_p,
            allow_stopped=True,
        )["verified"]
        is True
    )
