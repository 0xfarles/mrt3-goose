"""Guitar-free 5-arm source bundle, Studio Drive fixtures/scenarios, oracle, & MCP D2 bridge.

Implements the offline Model Send specification from `MRT3_JAM_DISCOVERY_RESEARCH.md` §1
and Codex D0/Rev 2 sign-off invariants:
  - Reuses R1 calibrated `pad.wav` (-24 dBFS) and `drums.wav` (-30 dBFS) strictly by SHA-256.
  - Zero `guitar.wav` staged anywhere in fixtures, scenarios, or Model Sends.
  - Five arms (`Z`, `P`, `K`, `PK`, `T`):
      * `Z`: looped 4-bar literal float32 zero WAV (`silence_4bar.wav`) on `pad` bus
      * `P`: looped R1 `pad.wav` on `pad` bus
      * `K`: looped R1 `drums.wav` on `drums` bus
      * `PK`: looped R1 `pad.wav` + R1 `drums.wav`
      * `T`: looped R1 `pad.wav` + non-looping 29 s `drums_taper_29s.wav` (`loop: false`)
        linearly tapering drums from 1.0 at frame 187,200 (3.90 s) to 0.0 at frame 192,000
        (4.00 s), then exact float32 zero forever through frame 1,392,000 (29.00 s).
  - Every scenario checks post-setup bus state at frame 0 / generation 1 BEFORE capture and
    terminal bus state at frame 1,392,000 AFTER capture (catching `T` drums stopping cleanly
    at the 29 s boundary and `guitar` off throughout).
  - Exercises fresh isolated simulators via real `studio-drive-mcp.sh` JSON-RPC 2.0 (one
    exploratory simulator + five fresh per-arm evidence simulators starting at frame 0 /
    generation 0), saves credential-free MCP receipts, verifies exact 0.0-diff float32 oracle
    parity on both `model` and `monitor` taps, and cross-checks offscreen CLI parity on `PK`/`T`.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, rms_dbfs
from mrt3_goose.experiments.bundle import BUNDLE_FRAMES, RUN_TOTAL_FRAMES, verify_published_bundle
from mrt3_goose.experiments.drive_bridge import (
    reconstruct_expected_model_send,
    run_drive_scenario,
    verify_and_stitch_drive_evidence,
)
from mrt3_goose.experiments.lufs import integrated_lufs_48k, true_peak_dbfs_48k
from mrt3_goose.experiments.run1 import DEFAULT_PRACTICE_STUDIO_ROOT, RUN1_STUDY_ID
from mrt3_goose.experiments.schema import (
    atomic_write_json,
    relpath_str,
    sha256_file,
    sha256_pcm_48k,
)

DISCOVERY_BUNDLE_SCHEMA = "mrt3.experiment.discovery_bundle.v1"
DISCOVERY_ARMS: tuple[str, ...] = ("Z", "P", "K", "PK", "T")
DISCOVERY_CAPTURE_NAME = "model_send_29s"
DISCOVERY_TAPER_START_FRAME = 187_200  # 3.900 s at 48 kHz
DISCOVERY_TAPER_END_FRAME = 192_000  # 4.000 s at 48 kHz
DISCOVERY_MAX_PEAK_DBFS = -1.0

EXPECTED_R1_PAD_SHA256 = "6ac05ec3280edb74e180287fbf752b769a836fe25b5af76a5e1b0dcb30b2f1fb"
EXPECTED_R1_DRUMS_SHA256 = "08099e3c30b0d0a1fac3d08d288e86ac2d6ea74211983b3689ba43e434f28616"

# Exact bus-playing truth table after `setup.fixture` (frame 0, gen 1) and at end (frame 1,392,000)
ARM_BUS_TRUTH_TABLE: dict[str, dict[str, bool]] = {
    "Z": {
        "setup_pad": True,
        "setup_drums": False,
        "end_pad": True,
        "end_drums": False,
        "expect_non_silent": False,
        "drums_loop": False,
    },
    "P": {
        "setup_pad": True,
        "setup_drums": False,
        "end_pad": True,
        "end_drums": False,
        "expect_non_silent": True,
        "drums_loop": False,
    },
    "K": {
        "setup_pad": False,
        "setup_drums": True,
        "end_pad": False,
        "end_drums": True,
        "expect_non_silent": True,
        "drums_loop": True,
    },
    "PK": {
        "setup_pad": True,
        "setup_drums": True,
        "end_pad": True,
        "end_drums": True,
        "expect_non_silent": True,
        "drums_loop": True,
    },
    "T": {
        "setup_pad": True,
        "setup_drums": True,
        "end_pad": True,
        "end_drums": False,
        "expect_non_silent": True,
        "drums_loop": False,
    },
}


def practice_studio_launcher_revision(practice_studio_root: Path) -> str:
    """Compute exact revision matching `practice-studio/scripts/drive-java.sh:21-23`."""
    ps_root = Path(practice_studio_root).resolve()
    rev_proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(ps_root),
        capture_output=True,
        text=True,
        check=False,
    )
    rev = (
        rev_proc.stdout.strip()
        if rev_proc.returncode == 0 and rev_proc.stdout.strip()
        else "unknown"
    )
    diff_proc = subprocess.run(
        ["git", "diff", "--quiet", "HEAD"],
        cwd=str(ps_root),
        capture_output=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        rev = f"{rev}-dirty"
    return rev


def build_drums_taper_29s(drums_4bar: np.ndarray) -> np.ndarray:
    """Build exact 29 s (1,392,000-frame) non-looping tapered drums stem for arm `T`.

    Tiles `drums_4bar` from sample 0 to 1,392,000 frames, then multiplies by a linear ramp:
      - 1.0 on `[0, 187,200)` (`[0.00 s, 3.90 s)`)
      - `1.0 - (i - 187,200) / 4800.0` on `[187,200, 192,000]` (`[3.90 s, 4.00 s]`)
      - exact `0.0f` on `[192,000, 1,392,000)` (`[4.00 s, 29.00 s)`).
    """
    src = np.ascontiguousarray(drums_4bar, dtype=np.float32)
    assert src.ndim == 2 and src.shape == (BUNDLE_FRAMES, TARGET_CHANNELS)
    assert np.isfinite(src).all()

    reps = (RUN_TOTAL_FRAMES + src.shape[0] - 1) // src.shape[0]
    tiled = np.tile(src, (reps, 1))[:RUN_TOTAL_FRAMES].astype(np.float64)

    env = np.ones((RUN_TOTAL_FRAMES,), dtype=np.float64)
    n_ramp = DISCOVERY_TAPER_END_FRAME - DISCOVERY_TAPER_START_FRAME  # 4,800
    ramp_idx = np.arange(n_ramp, dtype=np.float64)
    env[DISCOVERY_TAPER_START_FRAME:DISCOVERY_TAPER_END_FRAME] = 1.0 - (ramp_idx / float(n_ramp))
    env[DISCOVERY_TAPER_END_FRAME:] = 0.0

    tapered = (tiled * env[:, None]).astype(np.float32)
    # Guarantee exact literal IEEE float32 zeros post-taper and bit-exact prefix pre-taper
    tapered[:DISCOVERY_TAPER_START_FRAME] = np.tile(src, (reps, 1))[:DISCOVERY_TAPER_START_FRAME]
    tapered[DISCOVERY_TAPER_END_FRAME:] = np.float32(0.0)
    assert np.isfinite(tapered).all()
    assert tapered.shape == (RUN_TOTAL_FRAMES, TARGET_CHANNELS)
    return np.ascontiguousarray(tapered, dtype=np.float32)


def _write_float32_wav(path: Path, pcm: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(pcm, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS and np.isfinite(arr).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), arr, TARGET_SAMPLE_RATE, subtype="FLOAT", format="WAV")
    os.replace(tmp, path)

    peak_lin = float(np.max(np.abs(arr)))
    is_exact_zero = peak_lin == 0.0
    lufs_raw = None if is_exact_zero else integrated_lufs_48k(arr)
    tp_raw = None if is_exact_zero else float(true_peak_dbfs_48k(arr))
    seam_jump = float(np.max(np.abs(arr[0] - arr[-1])))
    return {
        "frames": int(arr.shape[0]),
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "subtype": "FLOAT",
        "file_sha256": sha256_file(path),
        "pcm_sha256": sha256_pcm_48k(arr),
        "exact_zero": is_exact_zero,
        "rms_dbfs": None if is_exact_zero else round(float(rms_dbfs(arr)), 4),
        "peak_dbfs": None if is_exact_zero else round(float(20.0 * np.log10(peak_lin)), 4),
        "peak_linear": round(peak_lin, 6),
        "integrated_lufs": round(float(lufs_raw), 3) if lufs_raw is not None else None,
        "true_peak_dbtp": round(tp_raw, 3) if tp_raw is not None else None,
        "loop_seam_max_abs_jump": round(seam_jump, 6),
    }


def _build_arm_fixture_doc(
    *,
    arm: str,
    stems_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fixture_name = f"discovery.arm-{arm.lower()}"
    ops: list[dict[str, Any]] = []
    if arm == "Z":
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "pad",
                "file": "stems/silence_4bar.wav",
                "sha256": stems_meta["silence_4bar"]["file_sha256"],
                "loop": True,
            }
        )
        desc = "Discovery Arm Z: looped 4-bar literal float32 silence on pad bus (zero guitar)."
    elif arm == "P":
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "pad",
                "file": "stems/pad.wav",
                "sha256": stems_meta["pad"]["file_sha256"],
                "loop": True,
            }
        )
        desc = "Discovery Arm P: looped R1 calibrated pad only (zero guitar, zero drums)."
    elif arm == "K":
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "drums",
                "file": "stems/drums.wav",
                "sha256": stems_meta["drums"]["file_sha256"],
                "loop": True,
            }
        )
        desc = "Discovery Arm K: looped R1 calibrated drums kit only (zero guitar, zero pad)."
    elif arm == "PK":
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "pad",
                "file": "stems/pad.wav",
                "sha256": stems_meta["pad"]["file_sha256"],
                "loop": True,
            }
        )
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "drums",
                "file": "stems/drums.wav",
                "sha256": stems_meta["drums"]["file_sha256"],
                "loop": True,
            }
        )
        desc = "Discovery Arm PK: looped R1 pad + drums (zero guitar)."
    elif arm == "T":
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "pad",
                "file": "stems/pad.wav",
                "sha256": stems_meta["pad"]["file_sha256"],
                "loop": True,
            }
        )
        ops.append(
            {
                "op": "setup.mixer.wav",
                "bus": "drums",
                "file": "stems/drums_taper_29s.wav",
                "sha256": stems_meta["drums_taper_29s"]["file_sha256"],
                "loop": False,
            }
        )
        desc = (
            "Discovery Arm T: looped R1 pad + non-looping 29 s tapered drums "
            "(1.0->0.0 over [3.90, 4.00] s, exact zero thereafter; zero guitar)."
        )
    else:
        raise ValueError(f"Unknown discovery arm: {arm!r}")

    return {
        "drive": 1,
        "fixture": fixture_name,
        "description": desc,
        "ops": ops,
    }


def _build_arm_scenario_doc(arm: str) -> dict[str, Any]:
    truth = ARM_BUS_TRUTH_TABLE[arm]
    fixture_name = f"discovery.arm-{arm.lower()}"
    scen_name = f"phase5.discovery.arm-{arm.lower()}"

    # Post-setup assertions at frame 0 / fixture generation 1 (BEFORE capture!)
    steps: list[dict[str, Any]] = [
        {
            "id": "open-mixer",
            "op": "ui.select",
            "target": "studio.tabs",
            "option": "mixer",
        },
        {
            "id": "post-setup-guitar-off",
            "op": "assert.state",
            "path": "mixer.bus.guitar.playing",
            "equals": False,
        },
        {
            "id": "post-setup-pad-playing",
            "op": "assert.state",
            "path": "mixer.bus.pad.playing",
            "equals": bool(truth["setup_pad"]),
        },
        {
            "id": "post-setup-drums-playing",
            "op": "assert.state",
            "path": "mixer.bus.drums.playing",
            "equals": bool(truth["setup_drums"]),
        },
        {
            "id": "post-setup-space-off",
            "op": "assert.state",
            "path": "mixer.space.held",
            "equals": False,
        },
        {
            "id": "post-setup-space-zero",
            "op": "assert.state",
            "path": "mixer.space.currentOffsetDb",
            "equals": 0.0,
        },
        {
            "id": "post-setup-no-overload",
            "op": "assert.state",
            "path": "mixer.master.overloadLatched",
            "equals": False,
        },
        {
            "id": "post-setup-output-unarmed",
            "op": "assert.state",
            "path": "mixer.output.armed",
            "equals": False,
        },
        {
            "id": "post-setup-monitor-unarmed",
            "op": "assert.state",
            "path": "mixer.monitor.armed",
            "equals": False,
        },
        {
            "id": "capture-29s",
            "op": "measure.capture",
            "as": DISCOVERY_CAPTURE_NAME,
            "frames": RUN_TOTAL_FRAMES,
        },
    ]

    if truth["expect_non_silent"]:
        steps.append(
            {
                "id": "audible",
                "op": "assert.nonSilent",
                "capture": DISCOVERY_CAPTURE_NAME,
                "taps": ["model.left", "model.right", "monitor.left", "monitor.right"],
                "minRmsDb": -45,
            }
        )

    # Terminal assertions at frame 1,392,000
    steps.extend(
        [
            {
                "id": "end-guitar-off",
                "op": "assert.state",
                "path": "mixer.bus.guitar.playing",
                "equals": False,
            },
            {
                "id": "end-pad-playing",
                "op": "assert.state",
                "path": "mixer.bus.pad.playing",
                "equals": bool(truth["end_pad"]),
            },
            {
                "id": "end-drums-playing",
                "op": "assert.state",
                "path": "mixer.bus.drums.playing",
                "equals": bool(truth["end_drums"]),
            },
            {
                "id": "end-space-off",
                "op": "assert.state",
                "path": "mixer.space.held",
                "equals": False,
            },
            {
                "id": "end-no-overload",
                "op": "assert.state",
                "path": "mixer.master.overloadLatched",
                "equals": False,
            },
            {
                "id": "end-no-mon-overload",
                "op": "assert.state",
                "path": "mixer.monitor.overloadLatched",
                "equals": False,
            },
            {
                "id": "end-output-unarmed",
                "op": "assert.state",
                "path": "mixer.output.armed",
                "equals": False,
            },
            {
                "id": "end-monitor-unarmed",
                "op": "assert.state",
                "path": "mixer.monitor.armed",
                "equals": False,
            },
        ]
    )

    return {
        "drive": 1,
        "name": scen_name,
        "description": (
            f"Discovery pilot arm {arm}: post-setup state assertions at frame 0/gen 1, "
            f"29 s Model & Monitor capture, and terminal state assertions at frame 1,392,000."
        ),
        "requires": {
            "mode": "sim",
            "clock": "drive",
        },
        "setup": [
            {
                "op": "setup.fixture",
                "name": fixture_name,
            }
        ],
        "steps": steps,
        "finally": [
            {
                "op": "ui.releaseOwnedHolds",
            }
        ],
    }


def stage_discovery_bundle(
    *,
    source_run1_dir: Path,
    dest_study_dir: Path,
    repo_root: Path,
    verify_r1_pinned_hashes: bool = True,
) -> dict[str, Any]:
    """Stage immutable guitar-free 5-arm stems, Drive fixtures, and scenarios for discovery pilot.

    Strictly verifies R1 source stems before copying; never copies or stages `guitar.wav`.
    """
    root = Path(repo_root).resolve()
    r1_dir = Path(source_run1_dir).resolve()
    sdir = Path(dest_study_dir).resolve()

    r1_bundle = verify_published_bundle(r1_dir)
    r1_pad_path = r1_dir / "fixtures" / "stems" / "pad.wav"
    r1_drums_path = r1_dir / "fixtures" / "stems" / "drums.wav"
    pad_sha = sha256_file(r1_pad_path)
    drums_sha = sha256_file(r1_drums_path)
    assert pad_sha == str(r1_bundle["stems"]["pad"]["file_sha256"])
    assert drums_sha == str(r1_bundle["stems"]["drums"]["file_sha256"])
    if verify_r1_pinned_hashes:
        assert pad_sha == EXPECTED_R1_PAD_SHA256, (
            f"R1 pad.wav SHA-256 mismatch: {pad_sha} != {EXPECTED_R1_PAD_SHA256}"
        )
        assert drums_sha == EXPECTED_R1_DRUMS_SHA256, (
            f"R1 drums.wav SHA-256 mismatch: {drums_sha} != {EXPECTED_R1_DRUMS_SHA256}"
        )

    pad_pcm, sr_p = sf.read(str(r1_pad_path), dtype="float32", always_2d=True)
    drums_pcm, sr_d = sf.read(str(r1_drums_path), dtype="float32", always_2d=True)
    assert sr_p == TARGET_SAMPLE_RATE and pad_pcm.shape == (BUNDLE_FRAMES, TARGET_CHANNELS)
    assert sr_d == TARGET_SAMPLE_RATE and drums_pcm.shape == (BUNDLE_FRAMES, TARGET_CHANNELS)

    fixtures_dir = sdir / "fixtures"
    stems_dir = fixtures_dir / "stems"
    scenarios_dir = fixtures_dir / "scenarios"
    stems_dir.mkdir(parents=True, exist_ok=True)
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    # Ensure zero guitar.wav exists inside discovery fixtures
    assert not (stems_dir / "guitar.wav").exists(), "Unexpected guitar.wav in discovery fixtures!"

    # Copy exact R1 pad & drums bytes immutably
    dst_pad = stems_dir / "pad.wav"
    dst_drums = stems_dir / "drums.wav"
    if not dst_pad.exists():
        shutil.copy2(r1_pad_path, dst_pad)
    if not dst_drums.exists():
        shutil.copy2(r1_drums_path, dst_drums)
    assert sha256_file(dst_pad) == pad_sha
    assert sha256_file(dst_drums) == drums_sha

    # Write deterministic literal-zero silence_4bar.wav & 29 s tapered drums_taper_29s.wav
    silence_4bar = np.zeros((BUNDLE_FRAMES, TARGET_CHANNELS), dtype=np.float32)
    drums_taper_29s = build_drums_taper_29s(drums_pcm)

    silence_meta = _write_float32_wav(stems_dir / "silence_4bar.wav", silence_4bar)
    taper_meta = _write_float32_wav(stems_dir / "drums_taper_29s.wav", drums_taper_29s)
    pad_meta = {
        **r1_bundle["stems"]["pad"],
        "relpath": relpath_str(dst_pad, root),
        "relative_to_fixtures": "stems/pad.wav",
    }
    drums_meta = {
        **r1_bundle["stems"]["drums"],
        "relpath": relpath_str(dst_drums, root),
        "relative_to_fixtures": "stems/drums.wav",
    }
    silence_meta["relpath"] = relpath_str(stems_dir / "silence_4bar.wav", root)
    silence_meta["relative_to_fixtures"] = "stems/silence_4bar.wav"
    taper_meta["relpath"] = relpath_str(stems_dir / "drums_taper_29s.wav", root)
    taper_meta["relative_to_fixtures"] = "stems/drums_taper_29s.wav"

    stems_meta = {
        "silence_4bar": silence_meta,
        "pad": pad_meta,
        "drums": drums_meta,
        "drums_taper_29s": taper_meta,
    }

    fixtures_meta: dict[str, dict[str, Any]] = {}
    scenarios_meta: dict[str, dict[str, Any]] = {}
    oracle_summaries: dict[str, dict[str, Any]] = {}
    oracle_sends: dict[str, np.ndarray] = {}

    for arm in DISCOVERY_ARMS:
        fdoc = _build_arm_fixture_doc(arm=arm, stems_meta=stems_meta)
        fname = f"{fdoc['fixture']}.json"
        fpath = fixtures_dir / fname
        atomic_write_json(fpath, fdoc)
        fixtures_meta[arm] = {
            "fixture_name": fdoc["fixture"],
            "filename": fname,
            "relpath": relpath_str(fpath, root),
            "sha256": sha256_file(fpath),
            "ops": fdoc["ops"],
        }

        sdoc = _build_arm_scenario_doc(arm)
        sname = f"discovery-arm-{arm.lower()}.json"
        spath = scenarios_dir / sname
        atomic_write_json(spath, sdoc)
        scenarios_meta[arm] = {
            "scenario_name": sdoc["name"],
            "filename": sname,
            "relpath": relpath_str(spath, root),
            "sha256": sha256_file(spath),
        }

        mod_o, mon_o = reconstruct_discovery_arm_oracle(
            arm=arm,
            pad_4bar=pad_pcm,
            drums_4bar=drums_pcm,
            drums_taper_29s=drums_taper_29s,
        )
        oracle_sends[arm] = mod_o
        pk_lin = float(np.max(np.abs(mod_o)))
        oracle_summaries[arm] = {
            "model_pcm_sha256": sha256_pcm_48k(mod_o),
            "monitor_pcm_sha256": sha256_pcm_48k(mon_o),
            "exact_zero": bool(pk_lin == 0.0),
            "peak_linear": round(pk_lin, 6),
            "peak_dbfs": None if pk_lin == 0.0 else round(float(20.0 * np.log10(pk_lin)), 4),
            "rms_dbfs": None if pk_lin == 0.0 else round(float(rms_dbfs(mod_o)), 4),
        }

    cross_arm_check = verify_cross_arm_sends(
        oracle_sends, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=drums_taper_29s
    )

    bundle_doc: dict[str, Any] = {
        "schema": DISCOVERY_BUNDLE_SCHEMA,
        "source_r1_bundle_relpath": relpath_str(r1_dir / "bundle.json", root),
        "source_r1_fixture_sha256": r1_bundle["fixture_sha256"],
        "bpm": 120.0,
        "beats_per_bar": 4,
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "total_frames": RUN_TOTAL_FRAMES,
        "duration_sec": round(RUN_TOTAL_FRAMES / float(TARGET_SAMPLE_RATE), 4),
        "guitar_excluded": True,
        "taper_start_frame": DISCOVERY_TAPER_START_FRAME,
        "taper_end_frame": DISCOVERY_TAPER_END_FRAME,
        "fixtures_dir_relpath": relpath_str(fixtures_dir, root),
        "scenarios_dir_relpath": relpath_str(scenarios_dir, root),
        "stems": stems_meta,
        "fixtures": fixtures_meta,
        "scenarios": scenarios_meta,
        "oracle_summaries": oracle_summaries,
        "cross_arm_preflight": cross_arm_check,
    }
    atomic_write_json(sdir / "discovery_bundle.json", bundle_doc)
    return bundle_doc


def verify_staged_discovery_bundle(study_dir: Path) -> dict[str, Any]:
    """Read-only strict verification of all staged stems, fixtures, and scenarios."""
    sdir = Path(study_dir).resolve()
    bpath = sdir / "discovery_bundle.json"
    assert bpath.is_file(), f"Missing discovery_bundle.json in {sdir}"
    bundle = json.loads(bpath.read_text(encoding="utf-8"))
    assert bundle.get("schema") == DISCOVERY_BUNDLE_SCHEMA
    assert bundle.get("guitar_excluded") is True

    fixtures_dir = sdir / "fixtures"
    stems_dir = fixtures_dir / "stems"
    scenarios_dir = fixtures_dir / "scenarios"
    assert not (stems_dir / "guitar.wav").exists(), "Forbidden guitar.wav present in discovery dir"

    for sname in ("silence_4bar", "pad", "drums", "drums_taper_29s"):
        smeta = bundle["stems"][sname]
        sp = fixtures_dir / str(smeta["relative_to_fixtures"])
        assert sp.is_file(), f"Missing discovery stem: {sp}"
        assert sha256_file(sp) == str(smeta["file_sha256"]), f"Stem hash mismatch: {sname}"
        pcm, sr = sf.read(str(sp), dtype="float32", always_2d=True)
        assert sr == TARGET_SAMPLE_RATE and pcm.shape == (int(smeta["frames"]), TARGET_CHANNELS)
        assert sha256_pcm_48k(pcm) == str(smeta["pcm_sha256"]), f"Stem PCM hash mismatch: {sname}"

    for arm in DISCOVERY_ARMS:
        fmeta = bundle["fixtures"][arm]
        fp = fixtures_dir / str(fmeta["filename"])
        assert fp.is_file() and sha256_file(fp) == str(fmeta["sha256"])
        fdoc = json.loads(fp.read_text(encoding="utf-8"))
        for op in fdoc["ops"]:
            assert op.get("bus") != "guitar", f"Arm {arm} fixture references forbidden guitar bus"
        if arm == "T":
            drums_ops = [op for op in fdoc["ops"] if op.get("bus") == "drums"]
            assert len(drums_ops) == 1 and drums_ops[0].get("loop") is False, (
                "Arm T fixture MUST set loop=false on drums_taper_29s.wav"
            )
            assert drums_ops[0].get("sha256") == bundle["stems"]["drums_taper_29s"]["file_sha256"]

        scmeta = bundle["scenarios"][arm]
        scp = scenarios_dir / str(scmeta["filename"])
        assert scp.is_file() and sha256_file(scp) == str(scmeta["sha256"])

    return bundle


def reconstruct_discovery_arm_oracle(
    *,
    arm: str,
    pad_4bar: np.ndarray,
    drums_4bar: np.ndarray,
    drums_taper_29s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float32 `MixEngine` oracle for a guitar-free discovery arm `(model, monitor)`."""
    zeros_4bar = np.zeros((BUNDLE_FRAMES, TARGET_CHANNELS), dtype=np.float32)
    if arm == "Z":
        pad_in, drums_in = zeros_4bar, zeros_4bar
    elif arm == "P":
        pad_in, drums_in = pad_4bar, zeros_4bar
    elif arm == "K":
        pad_in, drums_in = zeros_4bar, drums_4bar
    elif arm == "PK":
        pad_in, drums_in = pad_4bar, drums_4bar
    elif arm == "T":
        pad_in, drums_in = pad_4bar, drums_taper_29s
    else:
        raise ValueError(f"Unknown discovery arm: {arm!r}")

    return reconstruct_expected_model_send(
        guitar_loop=zeros_4bar,
        pad_loop=pad_in,
        drums_loop=drums_in,
        total_frames=RUN_TOTAL_FRAMES,
        duck_press_frame=None,
        duck_release_frame=None,
        target_buses=(),
    )


def verify_cross_arm_sends(
    sends_by_arm: dict[str, np.ndarray],
    *,
    pad_4bar: np.ndarray,
    drums_4bar: np.ndarray,
    drums_taper_29s: np.ndarray,
) -> dict[str, Any]:
    """Offline cross-arm verification over the 5 saved float32 Model Send arrays.

    Checks finiteness, exact shape `(1392000, 2)`, peak < -1.0 dBFS, exact literal zero `Z`,
    `T == PK` on `[0, 187200)`, exact mathematical ramp on `[187200, 192000)` with non-empty
    difference (not demanding every single sample differ where source drums are zero),
    `T == P` on `[192000, 1392000)`, and pairwise distinctness across all 5 arms.
    """
    assert set(sends_by_arm.keys()) == set(DISCOVERY_ARMS)
    max_abs_all = 0.0
    pcm_hashes: dict[str, str] = {}
    for arm in DISCOVERY_ARMS:
        arr = np.ascontiguousarray(sends_by_arm[arm], dtype=np.float32)
        assert arr.shape == (RUN_TOTAL_FRAMES, TARGET_CHANNELS), (
            f"Arm {arm} wrong shape: {arr.shape}"
        )
        assert np.isfinite(arr).all(), f"Arm {arm} contains non-finite samples"
        pk = float(np.max(np.abs(arr)))
        max_abs_all = max(max_abs_all, pk)
        if pk > 0.0:
            pk_db = float(20.0 * np.log10(pk))
            assert pk_db < DISCOVERY_MAX_PEAK_DBFS, (
                f"Arm {arm} peak {pk_db:.3f} dBFS >= {DISCOVERY_MAX_PEAK_DBFS} dBFS"
            )
        pcm_hashes[arm] = sha256_pcm_48k(arr)

    assert len(set(pcm_hashes.values())) == len(DISCOVERY_ARMS), (
        f"Expected 5 distinct Model Sends, got duplicate hashes: {pcm_hashes}"
    )

    send_z = sends_by_arm["Z"]
    send_p = sends_by_arm["P"]
    send_pk = sends_by_arm["PK"]
    send_t = sends_by_arm["T"]

    assert bool(np.all(send_z == 0.0)), "Arm Z Model Send is not exact literal float32 zero"
    assert np.array_equal(
        send_t[:DISCOVERY_TAPER_START_FRAME], send_pk[:DISCOVERY_TAPER_START_FRAME]
    ), "Arm T disagrees with PK before taper start frame 187,200"
    assert np.array_equal(send_t[DISCOVERY_TAPER_END_FRAME:], send_p[DISCOVERY_TAPER_END_FRAME:]), (
        "Arm T disagrees with P after taper end frame 192,000"
    )

    # Verify exact float32 ramp formula on [187200, 192000) & require non-empty difference vs PK
    exp_t_mod, _ = reconstruct_discovery_arm_oracle(
        arm="T", pad_4bar=pad_4bar, drums_4bar=drums_4bar, drums_taper_29s=drums_taper_29s
    )
    assert np.array_equal(
        send_t[DISCOVERY_TAPER_START_FRAME:DISCOVERY_TAPER_END_FRAME],
        exp_t_mod[DISCOVERY_TAPER_START_FRAME:DISCOVERY_TAPER_END_FRAME],
    ), "Arm T disagrees with exact float32 linear ramp oracle over [187200, 192000)"

    taper_diffs = np.flatnonzero(
        np.any(
            send_t[DISCOVERY_TAPER_START_FRAME:DISCOVERY_TAPER_END_FRAME]
            != send_pk[DISCOVERY_TAPER_START_FRAME:DISCOVERY_TAPER_END_FRAME],
            axis=1,
        )
    )
    assert taper_diffs.size > 0, "Arm T shows zero differing frames vs PK inside taper interval"
    first_t_vs_pk = int(DISCOVERY_TAPER_START_FRAME + taper_diffs[0])

    return {
        "all_five_distinct": True,
        "max_abs_sample_across_arms": round(max_abs_all, 6),
        "max_peak_dbfs_across_arms": round(float(20.0 * np.log10(max_abs_all)), 4),
        "z_exact_zero": True,
        "t_equals_pk_before_187200": True,
        "t_first_diff_vs_pk_frame": first_t_vs_pk,
        "t_taper_differing_frames_count": int(taper_diffs.size),
        "t_taper_interval_frames": DISCOVERY_TAPER_END_FRAME - DISCOVERY_TAPER_START_FRAME,
        "t_equals_p_from_192000": True,
        "pcm_sha256_by_arm": pcm_hashes,
    }


def verify_discovery_drive_evidence(
    evidence_dir: Path,
    *,
    arm: str,
    bundle: dict[str, Any],
    study_dir: Path,
    expected_surface: str,
    expected_git_commit: str | None = None,
) -> dict[str, Any]:
    """Verify one discovery arm's Drive evidence strictly against scenario, fixture, & oracle.

    Enforces `REV2_SIGNOFF.md` invariants:
      - `startFrame == 0`, `startingFixtureGeneration == 0`, `surface == expected_surface`,
        and `("app" in manifest) == (expected_surface == "window")`.
      - Clean pre-setup `state-before.json` (`guitar/pad/drums playing == False`, clock == 0).
      - Ordered post-setup `assert.state` steps in `steps.jsonl` at `frame == 0, gen == 1`
        (verifying exact bus playing flags, guitar off, zero overloads, unarmed outputs, space off).
      - Terminal `assert.state` steps and `state-after.json` at `frame == 1,392,000`
        (including `T`'s drums bus stopping cleanly at end of non-looping 29 s buffer!).
      - Exact 0.0 max absolute error on BOTH `model` and `monitor` stereo float32 streams
        against the float32 `MixEngine` oracle, plus exact 0.0f check on arm `Z`.
    """
    assert arm in DISCOVERY_ARMS, f"Unknown arm: {arm!r}"
    assert expected_surface in {"window", "offscreen"}, f"Invalid surface: {expected_surface!r}"

    sdir = Path(study_dir).resolve()
    edir = Path(evidence_dir).resolve()
    fixtures_dir = sdir / "fixtures"
    fmeta = bundle["fixtures"][arm]
    scmeta = bundle["scenarios"][arm]
    fpath = fixtures_dir / str(fmeta["filename"])
    scpath = fixtures_dir / "scenarios" / str(scmeta["filename"])

    # 1. Reuse core Drive evidence & steps.jsonl command-stream verifier
    base = verify_and_stitch_drive_evidence(
        edir,
        expected_fixture_name=str(fmeta["fixture_name"]),
        expected_fixture_path=fpath,
        expected_scenario_path=scpath,
        expected_capture_names=[DISCOVERY_CAPTURE_NAME],
        expected_total_frames=RUN_TOTAL_FRAMES,
        expected_git_commit=expected_git_commit,
        expected_params={},
        require_space_recovered=True,
    )

    manifest = json.loads((edir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("surface") == expected_surface, (
        f"Arm {arm} evidence surface {manifest.get('surface')!r} != {expected_surface!r}"
    )
    assert ("app" in manifest) is (expected_surface == "window"), (
        f"Arm {arm} manifest 'app' key presence disagrees with surface={expected_surface!r}"
    )
    assert int(manifest.get("startFrame", -1)) == 0, (
        f"Arm {arm} evidence did not start at frame 0: startFrame={manifest.get('startFrame')}"
    )
    assert int(manifest.get("startingFixtureGeneration", -1)) == 0, (
        f"Arm {arm} evidence did not start on a fresh simulator (gen 0): "
        f"startingFixtureGeneration={manifest.get('startingFixtureGeneration')}"
    )

    # 2. Pre-setup snapshot MUST be clean (all buses stopped before SETUP executes)
    state_before = json.loads((edir / "state-before.json").read_text(encoding="utf-8"))
    assert int(state_before.get("mixer.clock.frames", -1)) == 0
    for bus in ("guitar", "pad", "drums"):
        assert state_before.get(f"mixer.bus.{bus}.playing") is False, (
            f"Arm {arm}: state-before.json unexpectedly has {bus}.playing=True (pre-SETUP)"
        )

    # 3. Verify required post-setup (frame 0, gen 1) & terminal (frame 1,392,000) assert.state ops
    truth = ARM_BUS_TRUTH_TABLE[arm]
    events = [
        json.loads(ln)
        for ln in (edir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    post_setup_asserts: dict[str, dict[str, Any]] = {}
    end_asserts: dict[str, dict[str, Any]] = {}
    capture_seen = False
    for ev in events:
        if ev.get("op") == "measure.capture":
            capture_seen = True
            continue
        if ev.get("op") != "assert.state":
            continue
        detail = ev.get("detail") or {}
        path = str(detail.get("path") or "")
        if not capture_seen:
            assert int(ev["startFrame"]) == 0 and int(ev["endFrame"]) == 0
            assert int(ev["fixtureGeneration"]) == 1
            post_setup_asserts[path] = detail
        else:
            assert int(ev["startFrame"]) == RUN_TOTAL_FRAMES
            assert int(ev["endFrame"]) == RUN_TOTAL_FRAMES
            end_asserts[path] = detail

    required_post_setup = {
        "mixer.bus.guitar.playing": False,
        "mixer.bus.pad.playing": bool(truth["setup_pad"]),
        "mixer.bus.drums.playing": bool(truth["setup_drums"]),
        "mixer.space.held": False,
        "mixer.space.currentOffsetDb": 0,
        "mixer.master.overloadLatched": False,
        "mixer.output.armed": False,
        "mixer.monitor.armed": False,
    }
    for req_path, req_val in required_post_setup.items():
        assert req_path in post_setup_asserts, (
            f"Arm {arm}: missing required post-setup assert.state for {req_path!r}"
        )
        det = post_setup_asserts[req_path]
        assert det.get("ok") is True and det.get("actual") == req_val, (
            f"Arm {arm}: post-setup assert.state mismatch for {req_path!r}: {det!r}"
        )

    required_end = {
        "mixer.bus.guitar.playing": False,
        "mixer.bus.pad.playing": bool(truth["end_pad"]),
        "mixer.bus.drums.playing": bool(truth["end_drums"]),
        "mixer.space.held": False,
        "mixer.master.overloadLatched": False,
        "mixer.monitor.overloadLatched": False,
        "mixer.output.armed": False,
        "mixer.monitor.armed": False,
    }
    state_after = base["state_after"]
    for req_path, req_val in required_end.items():
        assert req_path in end_asserts, (
            f"Arm {arm}: missing required terminal assert.state for {req_path!r}"
        )
        det = end_asserts[req_path]
        assert det.get("ok") is True and det.get("actual") == req_val, (
            f"Arm {arm}: terminal assert.state mismatch for {req_path!r}: {det!r}"
        )
        assert state_after.get(req_path) == req_val, (
            f"Arm {arm}: state-after.json mismatch on {req_path!r}: {state_after.get(req_path)!r}"
        )

    # 4. Verify hashed fixture JSON (guitar excluded; T has loop=false on drums_taper_29s)
    fdoc = json.loads(fpath.read_text(encoding="utf-8"))
    for op in fdoc["ops"]:
        assert op.get("bus") != "guitar"
    if arm == "T":
        d_ops = [op for op in fdoc["ops"] if op.get("bus") == "drums"]
        assert len(d_ops) == 1 and d_ops[0].get("loop") is False

    # 5. Exact float32 MixEngine oracle match on BOTH model and monitor stereo streams!
    stems_dir = fixtures_dir / "stems"
    pad_pcm, _ = sf.read(str(stems_dir / "pad.wav"), dtype="float32", always_2d=True)
    drums_pcm, _ = sf.read(str(stems_dir / "drums.wav"), dtype="float32", always_2d=True)
    taper_pcm, _ = sf.read(str(stems_dir / "drums_taper_29s.wav"), dtype="float32", always_2d=True)
    exp_model, exp_monitor = reconstruct_discovery_arm_oracle(
        arm=arm, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=taper_pcm
    )
    model_max_err = float(np.max(np.abs(base["model_pcm"] - exp_model)))
    monitor_max_err = float(np.max(np.abs(base["monitor_pcm"] - exp_monitor)))
    assert model_max_err == 0.0, (
        f"Arm {arm} ({expected_surface}) model PCM differs from float32 oracle: {model_max_err}"
    )
    assert monitor_max_err == 0.0, (
        f"Arm {arm} ({expected_surface}) monitor PCM differs from float32 oracle: {monitor_max_err}"
    )
    if arm == "Z":
        assert bool(np.all(base["model_pcm"] == 0.0)), "Arm Z model capture not exact zero!"
        assert bool(np.all(base["monitor_pcm"] == 0.0)), "Arm Z monitor capture not exact zero!"

    return {
        **base,
        "arm": arm,
        "surface": expected_surface,
        "start_frame": 0,
        "starting_fixture_generation": 0,
        "model_oracle_max_abs_err": model_max_err,
        "monitor_oracle_max_abs_err": monitor_max_err,
        "post_setup_asserts_verified": sorted(required_post_setup.keys()),
        "terminal_asserts_verified": sorted(required_end.keys()),
    }


def _mcp_bridge_call_sequence(
    *,
    practice_studio_root: Path,
    drive_home: Path,
    drive_name: str,
    calls: list[tuple[str, dict[str, Any]]],
    timeout_sec: float = 60.0,
) -> list[dict[str, Any]]:
    """Run ordered JSON-RPC 2.0 `tools/call` requests through `scripts/studio-drive-mcp.sh`.

    Returns credential-free receipts containing tool name, arguments, and redacted tool payload.
    """
    ps_root = Path(practice_studio_root).resolve()
    bridge_script = ps_root / "scripts/studio-drive-mcp.sh"
    assert bridge_script.is_file(), f"Missing MCP bridge script: {bridge_script}"

    env = dict(os.environ)
    env["STUDIO_DRIVE_SKIP_BUILD"] = "1"
    env.setdefault("JDK_JAVA_OPTIONS", "-Djava.io.tmpdir=/private/tmp")

    proc = subprocess.Popen(
        [
            str(bridge_script),
            "--drive-home",
            str(Path(drive_home).resolve()),
            "--drive-name",
            str(drive_name),
        ],
        cwd=str(ps_root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    receipts: list[dict[str, Any]] = []
    try:
        req_id = 1
        init_req = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "clientInfo": {"name": "mrt3-discovery-d2", "version": "1.0"},
            },
        }
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        init_line = proc.stdout.readline()
        assert init_line.strip(), "Empty initialize response from studio-drive-mcp.sh"
        init_resp = json.loads(init_line)
        assert "result" in init_resp, f"MCP initialize failed: {init_resp}"

        init_notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        proc.stdin.write(init_notif + "\n")
        proc.stdin.flush()

        for tool_name, arguments in calls:
            req_id += 1
            call_req = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
            t0 = time.perf_counter()
            proc.stdin.write(json.dumps(call_req) + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            assert resp_line.strip(), f"Empty MCP response for tool {tool_name}"
            resp = json.loads(resp_line)
            assert "result" in resp, f"MCP protocol error on {tool_name}: {resp}"
            result = resp["result"]
            is_error = bool(result.get("isError", False))
            content = result.get("content") or []
            parsed_payload: Any = None
            if content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
                parsed_payload = json.loads(content[0]["text"])
            assert not is_error, f"MCP tool {tool_name} returned isError=True: {parsed_payload}"
            receipts.append(
                {
                    "tool": tool_name,
                    "arguments": arguments,
                    "elapsed_ms": elapsed_ms,
                    "is_error": is_error,
                    "response": parsed_payload,
                }
            )
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
    return receipts


def _launch_isolated_sim_and_run_mcp(
    *,
    practice_studio_root: Path,
    drive_home: Path,
    drive_name: str,
    fixtures_dir: Path,
    scenarios_dir: Path,
    calls: list[tuple[str, dict[str, Any]]],
    startup_timeout_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Launch one fresh isolated visible simulator, run MCP calls via bridge, and shut down."""
    ps_root = Path(practice_studio_root).resolve()
    sim_script = ps_root / "scripts/run-drive-sim.sh"
    assert sim_script.is_file(), f"Missing simulator launcher: {sim_script}"
    home = Path(drive_home).resolve()
    home.mkdir(parents=True, exist_ok=True)
    instance_file = home / "instances" / f"{drive_name}.json"

    env = dict(os.environ)
    env["STUDIO_DRIVE_SKIP_BUILD"] = "1"
    env.setdefault("JDK_JAVA_OPTIONS", "-Djava.io.tmpdir=/private/tmp")

    sim_proc = subprocess.Popen(
        [
            str(sim_script),
            "--drive-home",
            str(home),
            "--drive-name",
            str(drive_name),
            "--fixtures",
            str(Path(fixtures_dir).resolve()),
            "--scenarios",
            str(Path(scenarios_dir).resolve()),
        ],
        cwd=str(ps_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        # Wait until the simulator writes its private discovery record (never read its token!)
        deadline = time.perf_counter() + startup_timeout_sec
        while not instance_file.is_file():
            if sim_proc.poll() is not None:
                out, err = sim_proc.communicate(timeout=5)
                raise RuntimeError(
                    f"Simulator {drive_name!r} exited early (code={sim_proc.returncode}): "
                    f"stdout={out[-400:]} stderr={err[-400:]}"
                )
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"Simulator {drive_name!r} did not register {instance_file} within "
                    f"{startup_timeout_sec}s"
                )
            time.sleep(0.15)
        time.sleep(0.25)
        return _mcp_bridge_call_sequence(
            practice_studio_root=ps_root,
            drive_home=home,
            drive_name=drive_name,
            calls=calls,
        )
    finally:
        if sim_proc.poll() is None:
            sim_proc.send_signal(signal.SIGTERM)
            try:
                sim_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                sim_proc.kill()
                sim_proc.wait(timeout=5)


def run_discovery_d2_studio_capture(
    *,
    study_dir: Path,
    repo_root: Path,
    practice_studio_root: Path = DEFAULT_PRACTICE_STUDIO_ROOT,
    source_run1_dir: Path | None = None,
    cli_crosscheck_arms: tuple[str, ...] = ("PK", "T"),
) -> dict[str, Any]:
    """Execute full Gate D2: stage bundle, run exploratory + 5 fresh MCP simulators + PK/T CLI.

    Writes zero MLX renders and zero catalog.sqlite entries. Leaves all pre-existing studies
    and `catalog.sqlite` completely untouched.
    """
    import tempfile

    root = Path(repo_root).resolve()
    ps_root = Path(practice_studio_root).resolve()
    sdir = Path(study_dir).resolve()
    r1_dir = (
        Path(source_run1_dir).resolve()
        if source_run1_dir is not None
        else (sdir.parent / RUN1_STUDY_ID).resolve()
    )

    bundle = stage_discovery_bundle(
        source_run1_dir=r1_dir, dest_study_dir=sdir, repo_root=root
    )
    verify_staged_discovery_bundle(sdir)
    expected_rev = practice_studio_launcher_revision(ps_root)

    fixtures_dir = sdir / "fixtures"
    scenarios_dir = fixtures_dir / "scenarios"
    mcp_ev_root = sdir / "drive_evidence" / "mcp"
    cli_ev_root = sdir / "drive_evidence" / "cli_crosscheck"
    receipts_dir = sdir / "mcp_receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="discovery_d2_sim_") as tmp_str:
        tmp_root = Path(tmp_str)

        # 1. Dedicated exploratory simulator (separate from evidence simulators!)
        explore_home = tmp_root / "explore"
        explore_receipts = _launch_isolated_sim_and_run_mcp(
            practice_studio_root=ps_root,
            drive_home=explore_home,
            drive_name="discovery-explore",
            fixtures_dir=fixtures_dir,
            scenarios_dir=scenarios_dir,
            calls=[
                ("drive_status", {}),
                ("ui_tree", {"scope": "mixer"}),
                ("fixture_load", {"name": "discovery.arm-z"}),
                ("drive_observe", {"prefix": "mixer"}),
                ("audio_measure", {"action": "capture", "frames": 48_000, "as": "z_1s"}),
                ("fixture_load", {"name": "discovery.arm-t"}),
                ("drive_observe", {"prefix": "mixer"}),
                (
                    "drive_sequence",
                    {
                        "steps": [
                            {
                                "id": "t-pre",
                                "op": "measure.capture",
                                "as": "t_pre",
                                "frames": 48_000,
                            },
                            {
                                "id": "t-non-silent",
                                "op": "assert.nonSilent",
                                "capture": "t_pre",
                                "taps": ["model.left", "model.right"],
                                "minRmsDb": -45,
                            },
                        ]
                    },
                ),
            ],
        )
        atomic_write_json(
            receipts_dir / "exploratory.json",
            {
                "schema": "mrt3.experiment.mcp_receipt.v1",
                "kind": "exploratory_probes",
                "drive_name": "discovery-explore",
                "surface": "window",
                "practice_studio_revision": expected_rev,
                "calls": explore_receipts,
            },
        )

        # 2. Five fresh isolated simulators (one per arm, starting at frame 0 / gen 0!)
        mcp_verified: dict[str, dict[str, Any]] = {}
        mcp_sends: dict[str, np.ndarray] = {}
        for arm in DISCOVERY_ARMS:
            arm_l = arm.lower()
            arm_home = tmp_root / f"arm_{arm_l}"
            drive_name = f"discovery-arm-{arm_l}"
            scen_file = str(bundle["scenarios"][arm]["filename"])
            call_receipts = _launch_isolated_sim_and_run_mcp(
                practice_studio_root=ps_root,
                drive_home=arm_home,
                drive_name=drive_name,
                fixtures_dir=fixtures_dir,
                scenarios_dir=scenarios_dir,
                calls=[
                    ("drive_status", {}),
                    ("scenario_run", {"scenario": scen_file, "keepAudio": True}),
                ],
            )
            scen_resp = call_receipts[-1]["response"]
            run_id = str(scen_resp["runId"])
            src_ev_dir = arm_home / "runs" / run_id
            assert src_ev_dir.is_dir(), f"Missing MCP run evidence dir: {src_ev_dir}"

            dest_ev_dir = mcp_ev_root / arm
            assert not dest_ev_dir.exists(), (
                f"Refusing to overwrite existing MCP evidence dir: {dest_ev_dir}"
            )
            dest_ev_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_ev_dir, dest_ev_dir)

            v_info = verify_discovery_drive_evidence(
                dest_ev_dir,
                arm=arm,
                bundle=bundle,
                study_dir=sdir,
                expected_surface="window",
                expected_git_commit=expected_rev,
            )
            mcp_verified[arm] = v_info
            mcp_sends[arm] = v_info["model_pcm"]

            # Sanitize absolute temp paths out of saved receipt (zero credentials/temp leakage)
            clean_calls: list[dict[str, Any]] = []
            for cr in call_receipts:
                resp_copy = json.loads(json.dumps(cr["response"]))
                if isinstance(resp_copy, dict) and "evidence" in resp_copy:
                    resp_copy["evidence"] = relpath_str(dest_ev_dir, root)
                clean_calls.append(
                    {
                        "tool": cr["tool"],
                        "arguments": cr["arguments"],
                        "elapsed_ms": cr["elapsed_ms"],
                        "is_error": cr["is_error"],
                        "response": resp_copy,
                    }
                )
            atomic_write_json(
                receipts_dir / f"arm_{arm_l}.json",
                {
                    "schema": "mrt3.experiment.mcp_receipt.v1",
                    "kind": "evidence_capture",
                    "arm": arm,
                    "drive_name": drive_name,
                    "surface": "window",
                    "practice_studio_revision": expected_rev,
                    "run_id": run_id,
                    "evidence_relpath": relpath_str(dest_ev_dir, root),
                    "manifest_sha256": v_info["manifest_sha256"],
                    "model_pcm_sha256": v_info["model_pcm_sha256"],
                    "monitor_pcm_sha256": v_info["monitor_pcm_sha256"],
                    "model_oracle_max_abs_err": v_info["model_oracle_max_abs_err"],
                    "monitor_oracle_max_abs_err": v_info["monitor_oracle_max_abs_err"],
                    "calls": clean_calls,
                },
            )

        # 3. Offline cross-arm verification on the actual MCP-captured float32 WAV arrays!
        stems_dir = fixtures_dir / "stems"
        pad_pcm, _ = sf.read(str(stems_dir / "pad.wav"), dtype="float32", always_2d=True)
        drums_pcm, _ = sf.read(str(stems_dir / "drums.wav"), dtype="float32", always_2d=True)
        taper_pcm, _ = sf.read(
            str(stems_dir / "drums_taper_29s.wav"), dtype="float32", always_2d=True
        )
        cross_arm_mcp = verify_cross_arm_sends(
            mcp_sends, pad_4bar=pad_pcm, drums_4bar=drums_pcm, drums_taper_29s=taper_pcm
        )

        # 4. Offscreen CLI cross-check on PK and T (surface: "offscreen")
        cli_parity: dict[str, dict[str, Any]] = {}
        for arm in cli_crosscheck_arms:
            dest_cli_dir = cli_ev_root / arm
            assert not dest_cli_dir.exists(), (
                f"Refusing to overwrite existing CLI crosscheck dir: {dest_cli_dir}"
            )
            scen_path = scenarios_dir / str(bundle["scenarios"][arm]["filename"])
            run_drive_scenario(
                practice_studio_root=ps_root,
                scenario_path=scen_path,
                fixtures_dir=fixtures_dir,
                evidence_dir=dest_cli_dir,
                drive_home=tmp_root / f"cli_{arm.lower()}",
                params={},
                keep_audio=True,
                skip_build=True,
            )
            cli_v = verify_discovery_drive_evidence(
                dest_cli_dir,
                arm=arm,
                bundle=bundle,
                study_dir=sdir,
                expected_surface="offscreen",
                expected_git_commit=expected_rev,
            )
            mcp_v = mcp_verified[arm]
            assert cli_v["model_pcm_sha256"] == mcp_v["model_pcm_sha256"], (
                f"Arm {arm} CLI vs MCP model PCM hash mismatch!"
            )
            assert cli_v["monitor_pcm_sha256"] == mcp_v["monitor_pcm_sha256"], (
                f"Arm {arm} CLI vs MCP monitor PCM hash mismatch!"
            )
            assert np.array_equal(cli_v["model_pcm"], mcp_v["model_pcm"])
            assert np.array_equal(cli_v["monitor_pcm"], mcp_v["monitor_pcm"])
            cli_parity[arm] = {
                "surface_checked": "offscreen",
                "compared_against_surface": "window",
                "evidence_relpath": relpath_str(dest_cli_dir, root),
                "model_pcm_sha256": cli_v["model_pcm_sha256"],
                "monitor_pcm_sha256": cli_v["monitor_pcm_sha256"],
                "model_bit_exact": True,
                "monitor_bit_exact": True,
            }

    summary = {
        "schema": "mrt3.experiment.discovery_d2_summary.v1",
        "practice_studio_revision": expected_rev,
        "surfaces_exercised": {
            "mcp_window_arms": list(DISCOVERY_ARMS),
            "oracle_float32_arms": list(DISCOVERY_ARMS),
            "cli_offscreen_crosscheck_arms": list(cli_crosscheck_arms),
        },
        "mcp_evidence_by_arm": {
            arm: {
                "surface": mcp_verified[arm]["surface"],
                "run_id": mcp_verified[arm]["run_id"],
                "evidence_relpath": relpath_str(mcp_ev_root / arm, root),
                "receipt_relpath": relpath_str(receipts_dir / f"arm_{arm.lower()}.json", root),
                "manifest_sha256": mcp_verified[arm]["manifest_sha256"],
                "model_pcm_sha256": mcp_verified[arm]["model_pcm_sha256"],
                "monitor_pcm_sha256": mcp_verified[arm]["monitor_pcm_sha256"],
                "model_oracle_max_abs_err": mcp_verified[arm]["model_oracle_max_abs_err"],
                "monitor_oracle_max_abs_err": mcp_verified[arm]["monitor_oracle_max_abs_err"],
            }
            for arm in DISCOVERY_ARMS
        },
        "exploratory_receipt_relpath": relpath_str(receipts_dir / "exploratory.json", root),
        "cross_arm_mcp_verified": cross_arm_mcp,
        "cli_offscreen_parity": cli_parity,
    }
    atomic_write_json(sdir / "d2_studio_summary.json", summary)
    return summary
