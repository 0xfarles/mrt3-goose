"""Studio Drive bridge, strict evidence verifier, and exact float32 MixEngine oracle (M1)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE
from mrt3_goose.experiments.schema import sha256_bytes, sha256_file, sha256_pcm_48k

TAPS: tuple[str, ...] = ("model.left", "model.right", "monitor.left", "monitor.right")
DEFAULT_MONITOR_MASTER_DB = -6.0


def _read_drive_float32_stereo_wav(path: Path) -> tuple[np.ndarray, bytes, bytes]:
    """Read Studio Drive's 48 kHz 32-bit IEEE float stereo WAV without resampling or coercion.

    Returns `(stereo_f32[N, 2], left_raw_bytes, right_raw_bytes)` so per-channel SHA-256 digests
    match Studio Drive's `PcmStats.sha256(float[])` (little-endian IEEE float32).
    """
    data = path.read_bytes()
    if len(data) < 44:
        raise ValueError(f"Truncated WAV file: {path}")
    tag, size, form = struct.unpack_from("<4sI4s", data, 0)
    if (tag, size, form) != (b"RIFF", len(data) - 8, b"WAVE"):
        raise ValueError(f"Invalid RIFF/WAVE header in {path}")

    chunks: dict[bytes, bytes] = {}
    offset = 12
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError(f"Malformed chunk header in {path}")
        kind, length = struct.unpack_from("<4sI", data, offset)
        offset += 8
        if offset + length > len(data):
            raise ValueError(f"Truncated chunk {kind!r} in {path}")
        chunks[kind] = data[offset : offset + length]
        offset += length + (length % 2)

    fmt_tag, n_ch, sr, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
    if (fmt_tag, n_ch, sr, byte_rate, block_align, bits) != (
        3,
        TARGET_CHANNELS,
        TARGET_SAMPLE_RATE,
        TARGET_SAMPLE_RATE * 8,
        8,
        32,
    ):
        raise ValueError(
            f"Unexpected WAV format in {path}: fmt={fmt_tag}, ch={n_ch}, sr={sr}, bits={bits}"
        )

    raw_data = chunks[b"data"]
    if len(raw_data) % 8 != 0:
        raise ValueError(f"Unaligned float32 stereo data chunk in {path}")
    n_frames = len(raw_data) // 8
    if b"fact" in chunks:
        (fact_frames,) = struct.unpack("<I", chunks[b"fact"][:4])
        if fact_frames != n_frames:
            raise ValueError(f"WAV fact chunk mismatch in {path}: {fact_frames} != {n_frames}")

    interleaved = np.frombuffer(raw_data, dtype="<f4").reshape(n_frames, 2)
    stereo = np.ascontiguousarray(interleaved, dtype=np.float32)
    if not np.isfinite(stereo).all():
        raise ValueError(f"Non-finite samples in Drive capture WAV: {path}")

    left_bytes = np.ascontiguousarray(stereo[:, 0], dtype="<f4").tobytes()
    right_bytes = np.ascontiguousarray(stereo[:, 1], dtype="<f4").tobytes()
    return stereo, left_bytes, right_bytes


def simulate_give_me_space_envelope(
    total_frames: int,
    *,
    press_frame: int | None,
    release_frame: int | None,
    depth_db: float = -12.0,
    attack_seconds: float = 0.5,
    release_seconds: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Bit-exact Python replay of `GiveMeSpaceEnvelope.java` (`nextSample()` per frame)."""
    offset_db = max(-60.0, min(0.0, float(depth_db)))
    att_s = max(0.001, float(attack_seconds))
    rel_s = max(0.001, float(release_seconds))
    sr = float(sample_rate)

    held = False
    cur_db = 0.0
    cur_lin = 1.0
    tgt_db = 0.0
    tgt_lin = 1.0
    delta_db = 0.0
    lin_mul = 1.0
    rem = 0

    def _recompute() -> None:
        nonlocal cur_db, cur_lin, tgt_db, tgt_lin, delta_db, lin_mul, rem
        tgt_db = offset_db if held else 0.0
        tgt_lin = (10.0 ** (offset_db / 20.0)) if held else 1.0
        dist_db = tgt_db - cur_db
        if abs(dist_db) <= 1e-9:
            cur_db = tgt_db
            cur_lin = tgt_lin
            delta_db = 0.0
            lin_mul = 1.0
            rem = 0
            return
        full_exc = max(max(abs(offset_db), abs(cur_db)), 1e-6)
        full_dur = att_s if dist_db < 0.0 else rel_s
        prop_dur = full_dur * (abs(dist_db) / full_exc)
        frames = max(1, int(math.floor(prop_dur * sr + 0.5)))  # Java Math.round for positive
        rem = frames
        delta_db = dist_db / float(frames)
        lin_mul = 10.0 ** (delta_db / 20.0)

    out = np.ones((total_frames,), dtype=np.float32)
    # Fast-path constant regions; iterate sample-by-sample whenever ramp/transitions are active.
    idx = 0
    while idx < total_frames:
        if press_frame is not None and idx == press_frame and not held:
            held = True
            _recompute()
        if release_frame is not None and idx == release_frame and held:
            held = False
            _recompute()

        if rem > 0:
            cur_db += delta_db
            cur_lin *= lin_mul
            rem -= 1
            if rem == 0:
                cur_db = tgt_db
                cur_lin = tgt_lin
                delta_db = 0.0
                lin_mul = 1.0
            out[idx] = np.float32(cur_lin)
            idx += 1
        else:
            # Constant segment until next event or end
            next_stop = total_frames
            if press_frame is not None and idx < press_frame:
                next_stop = min(next_stop, press_frame)
            if release_frame is not None and idx < release_frame:
                next_stop = min(next_stop, release_frame)
            out[idx:next_stop] = np.float32(cur_lin)
            idx = next_stop

    return out


def reconstruct_expected_model_send(
    *,
    guitar_loop: np.ndarray,
    pad_loop: np.ndarray,
    drums_loop: np.ndarray,
    total_frames: int,
    duck_press_frame: int | None = None,
    duck_release_frame: int | None = None,
    duck_depth_db: float = -12.0,
    duck_attack_sec: float = 0.5,
    duck_release_sec: float = 1.0,
    target_buses: tuple[str, ...] = ("drums",),
    bus_model_trim_db: dict[str, float] | None = None,
    master_trim_db: float = 0.0,
    monitor_muted_buses: set[str] | None = None,
    monitor_master_trim_db: float = DEFAULT_MONITOR_MASTER_DB,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float32 bus-order `MixEngine.renderOneSampleFrame()` oracle (Review Finding #5).

    Replays `guitar -> pad -> drums -> real_loops` in exact IEEE float32 summation order,
    advancing `GiveMeSpaceEnvelope.nextSample()` BEFORE each sample's bus loop, multiplying
    targeted buses by `float32(bus_gain * space_gain)`, multiplying by float32 master gain,
    and clamping to `[-1.0f, 1.0f]`.

    Returns `(expected_model_f32[T, 2], expected_monitor_f32[T, 2])`.
    """
    trims = bus_model_trim_db or {}
    mon_muted = set(monitor_muted_buses) if monitor_muted_buses is not None else {"guitar"}

    def _tile(arr: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2 and a.shape[1] == TARGET_CHANNELS
        reps = (total_frames + a.shape[0] - 1) // a.shape[0]
        return np.tile(a, (reps, 1))[:total_frames]

    g = _tile(guitar_loop)
    p = _tile(pad_loop)
    d = _tile(drums_loop)

    space_gain = simulate_give_me_space_envelope(
        total_frames,
        press_frame=duck_press_frame,
        release_frame=duck_release_frame,
        depth_db=duck_depth_db,
        attack_seconds=duck_attack_sec,
        release_seconds=duck_release_sec,
    )[:, None]  # (T, 1) float32

    model_sum = np.zeros((total_frames, 2), dtype=np.float32)
    mon_sum = np.zeros((total_frames, 2), dtype=np.float32)

    # Exact MixEngine bus order: guitar (0) -> pad (1) -> drums (2) -> real_loops (3)
    for bus_name, dry in (("guitar", g), ("pad", p), ("drums", d)):
        base_gain = np.float32(10.0 ** (float(trims.get(bus_name, 0.0)) / 20.0))
        if bus_name in target_buses:
            eff_gain = np.multiply(base_gain, space_gain, dtype=np.float32)
            m_out = np.multiply(dry, eff_gain, dtype=np.float32)
        else:
            m_out = np.multiply(dry, base_gain, dtype=np.float32)
        model_sum = np.add(model_sum, m_out, dtype=np.float32)

        mon_gain = np.float32(0.0 if bus_name in mon_muted else 1.0)
        r_out = np.multiply(dry, mon_gain, dtype=np.float32)
        mon_sum = np.add(mon_sum, r_out, dtype=np.float32)

    mst_model_gain = np.float32(10.0 ** (float(master_trim_db) / 20.0))
    mst_mon_gain = np.float32(10.0 ** (float(monitor_master_trim_db) / 20.0))

    model_out = np.clip(
        np.multiply(model_sum, mst_model_gain, dtype=np.float32),
        np.float32(-1.0),
        np.float32(1.0),
    )
    mon_out = np.clip(
        np.multiply(mon_sum, mst_mon_gain, dtype=np.float32),
        np.float32(-1.0),
        np.float32(1.0),
    )
    return np.ascontiguousarray(model_out, dtype=np.float32), np.ascontiguousarray(
        mon_out, dtype=np.float32
    )


def verify_and_stitch_drive_evidence(
    evidence_dir: Path,
    *,
    expected_fixture_name: str,
    expected_fixture_path: Path,
    expected_scenario_path: Path,
    expected_capture_names: list[str],
    expected_total_frames: int,
    expected_git_commit: str | None = None,
    expected_params: dict[str, Any] | None = None,
    require_space_recovered: bool = True,
) -> dict[str, Any]:
    """Verify full Studio Drive evidence integrity and stitch contiguous Model & Monitor PCM.

    Enforces Review Finding #5 & Gate B Finding #3: validates verdict, simulated evidence class,
    zero PNGs, scenario/fixture SHA-256 hashes, exact scenario parameters, full ordered command
    journal (SETUP/STEPS/CLEANUP) and frame boundaries, explicit `ui.release` pairing, fixture
    generation bound strictly to successful `setup.fixture`, artifact SHA-256s, all 4 per-channel
    `pcmSha256` digests, terminal cleanup (`ui.releaseOwnedHolds`), recovered Give Me Space state
    (`held=false`, `currentOffsetDb=0.0`), zero armed outputs, and zero pre-clamp overloads.
    """
    edir = Path(evidence_dir)
    manifest_path = edir / "manifest.json"
    assert manifest_path.is_file(), f"Missing manifest.json in {edir}"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = sha256_bytes(manifest_bytes)
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    source_scenario = json.loads(Path(expected_scenario_path).read_text(encoding="utf-8"))

    # 1. Verdict, environment, policy, clock, & build revision
    assert manifest.get("result") == "passed", (
        f"Drive scenario did not pass: result={manifest.get('result')}, "
        f"failedStep={manifest.get('failedStep')}, failure={manifest.get('failure')}"
    )
    assert manifest.get("actor") == "scenario", f"Unexpected actor: {manifest.get('actor')}"
    assert manifest.get("mode") == "sim", f"Expected mode='sim', got {manifest.get('mode')}"
    assert manifest.get("audio") == "simulated", f"Unexpected audio class: {manifest.get('audio')}"
    assert manifest.get("hardware") == "none", f"Unexpected hardware: {manifest.get('hardware')}"
    assert manifest.get("screenshotPolicy") == "omitted", (
        f"Unexpected screenshotPolicy: {manifest.get('screenshotPolicy')}"
    )
    clock_meta = manifest.get("clock") or {}
    assert int(clock_meta.get("sampleRate", -1)) == TARGET_SAMPLE_RATE, (
        f"Unexpected manifest clock sampleRate: {clock_meta.get('sampleRate')}"
    )
    assert int(clock_meta.get("endFrame", -1)) == expected_total_frames, (
        f"Manifest clock endFrame mismatch: {clock_meta.get('endFrame')} != {expected_total_frames}"
    )
    git_commit = str((manifest.get("build") or {}).get("gitCommit") or "")
    assert git_commit, "Missing build.gitCommit in Drive manifest"
    if expected_git_commit is not None:
        assert git_commit == expected_git_commit, (
            f"Drive gitCommit mismatch: {git_commit} != {expected_git_commit}"
        )

    # Zero PNGs anywhere under evidence directory
    all_files = {str(p.relative_to(edir)) for p in edir.rglob("*") if p.is_file()}
    pngs = [f for f in all_files if f.lower().endswith(".png")]
    assert not pngs, f"Screenshot policy violated; found PNGs: {pngs}"

    # 2. Scenario, exact parameters, & fixture hashes
    exp_scen_sha = sha256_file(expected_scenario_path)
    assert (manifest.get("scenario") or {}).get("name") == source_scenario.get("name"), (
        f"Scenario name mismatch: {(manifest.get('scenario') or {}).get('name')} "
        f"!= {source_scenario.get('name')}"
    )
    assert manifest["scenario"]["sha256"] == exp_scen_sha, (
        f"Scenario hash mismatch: {manifest['scenario']['sha256']} != {exp_scen_sha}"
    )

    exp_params = {} if expected_params is None else dict(expected_params)
    declared_param_keys = set((source_scenario.get("params") or {}).keys())
    assert set(exp_params.keys()) == declared_param_keys, (
        f"Expected params keys {sorted(exp_params.keys())} do not match scenario schema "
        f"{sorted(declared_param_keys)}"
    )
    actual_params = manifest.get("params")
    assert isinstance(actual_params, dict) and actual_params == exp_params, (
        f"Unexpected scenario params in manifest: got {actual_params!r}, expected {exp_params!r}"
    )

    exp_fix_sha = sha256_file(expected_fixture_path)
    assert manifest.get("fixtures") == {expected_fixture_name: exp_fix_sha}, (
        f"Fixture hash mismatch: got {manifest.get('fixtures')}, "
        f"expected {{{expected_fixture_name!r}: {exp_fix_sha!r}}}"
    )

    # 3. Build exact expected ordered command stream from scenario JSON (SETUP + STEPS + CLEANUP)
    expected_stream: list[tuple[str, dict[str, Any]]] = []
    for block_name, field_name in (("SETUP", "setup"), ("STEPS", "steps"), ("CLEANUP", "finally")):
        for idx, raw_cmd in enumerate(source_scenario.get(field_name) or [], 1):
            resolved = {
                k: exp_params[v["$param"]] if isinstance(v, dict) and "$param" in v else v
                for k, v in raw_cmd.items()
            }
            resolved.setdefault("id", f"{block_name.lower()}-{idx}")
            expected_stream.append((block_name, resolved))

    # 4. Parse & validate EVERY step in steps.jsonl against expected command stream, frames, & gen
    steps_path = edir / "steps.jsonl"
    assert steps_path.is_file(), f"Missing steps.jsonl in {edir}"
    events_ordered: list[dict[str, Any]] = []
    for line in steps_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events_ordered.append(json.loads(line))

    assert len(events_ordered) == len(expected_stream), (
        f"Executed steps.jsonl count {len(events_ordered)} != expected scenario commands "
        f"{len(expected_stream)}"
    )

    operations: dict[str, dict[str, Any]] = {}
    prev_end_ns: int | None = None
    expected_clock_frame = 0
    setup_fixture_gen: int | None = None
    active_holds: dict[str, tuple[str, str]] = {}  # target -> (hold_id, press_op_id)
    cleanup_events: list[dict[str, Any]] = []

    for idx, (ev, (exp_block, exp_cmd)) in enumerate(
        zip(events_ordered, expected_stream, strict=True)
    ):
        for key in ("instanceId", "runId", "clientId"):
            assert ev[key] == manifest[key], f"steps.jsonl identity mismatch on {key}"
        op_id = str(ev["operationId"])
        assert op_id not in operations, f"Duplicate operationId {op_id}"
        assert int(ev["startNanos"]) <= int(ev["endNanos"]), f"Negative op duration: {op_id}"
        if prev_end_ns is not None:
            assert prev_end_ns <= int(ev["startNanos"]), f"Out-of-order op timestamps at {op_id}"
        prev_end_ns = int(ev["endNanos"])
        assert ev["ok"] is True, f"Failed op inside passing manifest: {ev.get('step')}"

        assert ev.get("block") == exp_block, (
            f"Step {idx}: block {ev.get('block')!r} != expected {exp_block!r}"
        )
        assert ev.get("op") == exp_cmd["op"], (
            f"Step {idx}: op {ev.get('op')!r} != expected {exp_cmd['op']!r}"
        )
        assert ev.get("step") == exp_cmd["id"], (
            f"Step {idx}: step id {ev.get('step')!r} != expected {exp_cmd['id']!r}"
        )
        assert ev.get("command") == exp_cmd, (
            f"Step {idx}: command payload mismatch: got {ev.get('command')!r}, expected {exp_cmd!r}"
        )

        op_name = str(exp_cmd["op"])
        if op_name == "setup.fixture":
            assert exp_block == "SETUP", f"setup.fixture appeared in block {exp_block}"
            detail = ev.get("detail") or {}
            assert detail.get("fixture") == expected_fixture_name, (
                f"setup.fixture loaded {detail.get('fixture')!r} != {expected_fixture_name!r}"
            )
            assert detail.get("sha256") == exp_fix_sha, (
                f"setup.fixture sha256 mismatch: {detail.get('sha256')} != {exp_fix_sha}"
            )
            setup_gen = int(detail["generation"])
            assert setup_gen >= 1 and setup_gen == int(ev["fixtureGeneration"]), (
                f"Inconsistent setup.fixture generation: detail={setup_gen}, "
                f"event={ev['fixtureGeneration']}"
            )
            if "startingFixtureGeneration" in manifest:
                exp_gen = int(manifest["startingFixtureGeneration"]) + 1
                assert setup_gen == exp_gen, (
                    f"setup.fixture generation {setup_gen} != startingFixtureGeneration + 1 "
                    f"({exp_gen})"
                )
            assert setup_fixture_gen is None, "Multiple setup.fixture operations in one run"
            setup_fixture_gen = setup_gen
        else:
            assert setup_fixture_gen is not None, (
                f"Operation {op_name} ({exp_cmd['id']}) executed before setup.fixture"
            )
            assert int(ev["fixtureGeneration"]) == setup_fixture_gen, (
                f"Step {exp_cmd['id']}: fixtureGeneration {ev['fixtureGeneration']} != "
                f"setup.fixture generation {setup_fixture_gen}"
            )

        # Frame-boundary accounting across every op
        if op_name in ("measure.capture", "audio.advance"):
            n_frames = int(exp_cmd["frames"])
            assert int(ev["startFrame"]) == expected_clock_frame, (
                f"Step {exp_cmd['id']}: startFrame {ev['startFrame']} != {expected_clock_frame}"
            )
            assert int(ev["endFrame"]) == expected_clock_frame + n_frames, (
                f"Step {exp_cmd['id']}: endFrame {ev['endFrame']} != "
                f"{expected_clock_frame + n_frames}"
            )
            if op_name == "measure.capture":
                detail = ev.get("detail") or {}
                assert int(detail["startFrame"]) == expected_clock_frame
                assert int(detail["frames"]) == n_frames
            expected_clock_frame += n_frames
        else:
            assert int(ev["startFrame"]) == expected_clock_frame, (
                f"Step {exp_cmd['id']}: startFrame {ev['startFrame']} != {expected_clock_frame}"
            )
            assert int(ev["endFrame"]) == expected_clock_frame, (
                f"Step {exp_cmd['id']}: non-advancing op moved clock to {ev['endFrame']}"
            )

        # Explicit press/release lifecycle & assertion verification
        if op_name == "ui.press":
            target = str(exp_cmd["target"])
            hold = ev.get("hold") or {}
            valid_hold = (
                hold.get("target") == target and hold.get("state") == "HELD" and hold.get("id")
            )
            assert valid_hold, f"Step {exp_cmd['id']}: malformed ui.press hold metadata {hold!r}"
            assert target not in active_holds, f"Duplicate un-released ui.press on {target!r}"
            active_holds[target] = (str(hold["id"]), op_id)
        elif op_name == "ui.release":
            target = str(exp_cmd["target"])
            assert target in active_holds, f"ui.release on {target!r} without active ui.press"
            hold_id, press_op_id = active_holds.pop(target)
            assert ev.get("hold") == hold_id, (
                f"Step {exp_cmd['id']}: release hold {ev.get('hold')!r} != {hold_id!r}"
            )
            assert ev.get("pressOperationId") == press_op_id, (
                f"Step {exp_cmd['id']}: pressOperationId mismatch"
            )
            assert ev.get("cleanup") == "released", (
                f"Step {exp_cmd['id']}: unexpected release cleanup status {ev.get('cleanup')!r}"
            )
        elif op_name == "assert.state":
            detail = ev.get("detail") or {}
            assert (ev.get("stages") or {}).get("verified") is True
            assert detail.get("ok") is True and detail.get("path") == exp_cmd.get("path")
            assert detail.get("expected") == exp_cmd.get("equals")
            assert detail.get("actual") == exp_cmd.get("equals")
        elif op_name == "ui.releaseOwnedHolds":
            assert exp_block == "CLEANUP" and ev.get("phase") == "cleanup", (
                f"ui.releaseOwnedHolds outside CLEANUP phase: {ev}"
            )
            assert not active_holds, (
                f"Hold(s) not explicitly released before CLEANUP: {sorted(active_holds.keys())}"
            )
            released = (ev.get("detail") or {}).get("released") or []
            assert len(released) == 0, f"Orphaned holds leaked to cleanup: {released}"
            dispatched_releases = ((ev.get("stages") or {}).get("dispatched") or {}).get("releases")
            assert dispatched_releases == 0, (
                f"Cleanup dispatched unexpected releases: {dispatched_releases}"
            )
            cleanup_events.append(ev)

        operations[op_id] = ev

    assert setup_fixture_gen is not None, "Missing setup.fixture event in steps.jsonl"
    assert not active_holds, f"Un-released holds at end of scenario: {sorted(active_holds.keys())}"
    assert len(cleanup_events) >= 1, "Missing terminal ui.releaseOwnedHolds cleanup event"
    assert events_ordered[-1].get("block") == "CLEANUP", (
        f"Terminal step was not CLEANUP: {events_ordered[-1].get('block')}"
    )
    assert expected_clock_frame == expected_total_frames, (
        f"Journal clock frames {expected_clock_frame} != expected {expected_total_frames}"
    )

    # 5. State snapshots: zero armed outputs, zero pre-clamp overloads, & terminal recovery
    for state_name in ("state-before.json", "state-after.json"):
        sp = edir / state_name
        assert sp.is_file(), f"Missing {state_name}"
        st = json.loads(sp.read_text(encoding="utf-8"))
        assert st.get("mixer.output.armed") is False, f"{state_name}: output armed!"
        assert st.get("mixer.monitor.armed") is False, f"{state_name}: monitor armed!"
        assert st.get("mixer.master.overloadLatched") is False, (
            f"{state_name}: pre-clamp master overload latched! "
            f"peak={st.get('mixer.master.maxLatchedPeakLinear')}"
        )
        assert st.get("mixer.monitor.overloadLatched") is False, (
            f"{state_name}: monitor overload latched!"
        )
    state_after = json.loads((edir / "state-after.json").read_text(encoding="utf-8"))
    assert int(state_after["mixer.clock.frames"]) == expected_total_frames, (
        f"state-after clock mismatch: "
        f"{state_after['mixer.clock.frames']} != {expected_total_frames}"
    )
    if require_space_recovered:
        assert state_after.get("mixer.space.held") is False, (
            f"state-after Give Me Space still held: {state_after.get('mixer.space.held')}"
        )
        final_offset = float(state_after.get("mixer.space.currentOffsetDb", 999.0))
        assert abs(final_offset) <= 1e-6, (
            f"state-after Give Me Space not recovered to 0.0 dB: {final_offset}"
        )

    # 6. Artifacts & per-channel PCM SHA-256 verification
    listed_files = {"manifest.json"}
    artifact_ids: set[str] = set()
    wav_artifacts: dict[tuple[str, str], dict[str, Any]] = {}
    for item in manifest["artifacts"]:
        aid = str(item["id"])
        assert aid not in artifact_ids, f"Duplicate artifact id: {aid}"
        artifact_ids.add(aid)
        rel = str(item["path"])
        assert rel in all_files and rel not in listed_files, f"Missing or duplicate artifact: {rel}"
        listed_files.add(rel)
        fpath = edir / rel
        raw = fpath.read_bytes()
        assert len(raw) == int(item["bytes"]), f"Artifact byte size mismatch: {rel}"
        assert sha256_bytes(raw) == str(item["sha256"]), f"Artifact SHA-256 mismatch: {rel}"
        if rel.endswith(".wav"):
            key = (str(item["capture"]), str(item["tap"]))
            assert key not in wav_artifacts, f"Repeated WAV artifact for {key}"
            wav_artifacts[key] = item

    assert all_files == listed_files, f"Unlisted files in evidence dir: {all_files - listed_files}"

    # 7. Contiguous capture ordering, setup-bound fixture gen, & exact 4-tap PCM hash verification
    captures_meta = manifest["captures"]
    assert set(captures_meta.keys()) == set(expected_capture_names), (
        f"Capture set mismatch: got {sorted(captures_meta.keys())}, "
        f"expected {sorted(expected_capture_names)}"
    )

    model_chunks: list[np.ndarray] = []
    monitor_chunks: list[np.ndarray] = []
    ordered_model_captures: list[dict[str, Any]] = []
    expected_start = 0
    seen_cap_ids: set[str] = set()

    for cap_name in expected_capture_names:
        cap = captures_meta[cap_name]
        cid = str(cap["id"])
        assert cid not in seen_cap_ids, f"Repeated capture id: {cid}"
        seen_cap_ids.add(cid)

        op_id = str(cap["operationId"])
        assert op_id in operations, f"Capture {cap_name} references unknown operationId {op_id}"
        ev = operations[op_id]
        assert ev["op"] == "measure.capture" and ev["command"]["as"] == cap_name
        assert int(cap["sampleRate"]) == TARGET_SAMPLE_RATE
        assert int(cap["startFrame"]) == expected_start == int(ev["startFrame"]), (
            f"Capture {cap_name} non-contiguous: startFrame={cap['startFrame']} != {expected_start}"
        )
        n_frames = int(cap["frames"])
        assert int(ev["endFrame"]) == expected_start + n_frames
        cap_gen = int(cap["fixtureGeneration"])
        assert cap_gen == setup_fixture_gen and int(ev["fixtureGeneration"]) == setup_fixture_gen, (
            f"Capture {cap_name} fixtureGeneration {cap_gen} != setup.fixture {setup_fixture_gen}"
        )

        for tap_kind, chunk_list in (("model", model_chunks), ("monitor", monitor_chunks)):
            item = wav_artifacts[(cap_name, tap_kind)]
            assert item["captureId"] == cid
            assert item["operationId"] == op_id
            assert int(item["fixtureGeneration"]) == setup_fixture_gen, (
                f"WAV artifact {item['path']} fixtureGeneration {item['fixtureGeneration']} "
                f"!= setup.fixture {setup_fixture_gen}"
            )
            assert int(item["startFrame"]) == expected_start
            assert int(item["frames"]) == n_frames
            wav_path = edir / str(item["path"])
            stereo, left_b, right_b = _read_drive_float32_stereo_wav(wav_path)
            assert stereo.shape == (n_frames, 2)
            left_sha = hashlib.sha256(left_b).hexdigest()
            right_sha = hashlib.sha256(right_b).hexdigest()
            assert left_sha == cap["taps"][f"{tap_kind}.left"]["pcmSha256"]
            assert right_sha == cap["taps"][f"{tap_kind}.right"]["pcmSha256"]
            chunk_list.append(stereo)
            if tap_kind == "model":
                ordered_model_captures.append(
                    {
                        "capture": cap_name,
                        "capture_id": cid,
                        "operation_id": op_id,
                        "artifact_relpath_in_evidence": str(item["path"]),
                        "wav_path": str(wav_path),
                        "file_sha256": str(item["sha256"]),
                        "start_frame": expected_start,
                        "frames": n_frames,
                        "model_left_pcm_sha256": left_sha,
                        "model_right_pcm_sha256": right_sha,
                    }
                )

        expected_start += n_frames

    assert expected_start == expected_total_frames, (
        f"Total stitched frames {expected_start} != expected {expected_total_frames}"
    )
    model_pcm = np.ascontiguousarray(np.concatenate(model_chunks, axis=0), dtype=np.float32)
    monitor_pcm = np.ascontiguousarray(np.concatenate(monitor_chunks, axis=0), dtype=np.float32)
    assert model_pcm.shape == (expected_total_frames, 2)
    assert monitor_pcm.shape == (expected_total_frames, 2)

    return {
        "run_id": str(manifest["runId"]),
        "evidence_dir": str(edir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "scenario_name": str(manifest["scenario"]["name"]),
        "scenario_sha256": exp_scen_sha,
        "fixture_name": expected_fixture_name,
        "fixture_sha256": exp_fix_sha,
        "fixture_generation": setup_fixture_gen,
        "git_commit": git_commit,
        "total_frames": expected_total_frames,
        "captures_verified": list(expected_capture_names),
        "ordered_model_send_captures": ordered_model_captures,
        "model_pcm_sha256": sha256_pcm_48k(model_pcm),
        "monitor_pcm_sha256": sha256_pcm_48k(monitor_pcm),
        "state_after": state_after,
        "model_pcm": model_pcm,
        "monitor_pcm": monitor_pcm,
    }


def run_drive_scenario(
    *,
    practice_studio_root: Path,
    scenario_path: Path,
    fixtures_dir: Path,
    evidence_dir: Path,
    drive_home: Path,
    params: dict[str, Any] | None = None,
    keep_audio: bool = True,
    skip_build: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute one deterministic offscreen Studio Drive scenario via `scripts/drive-run.sh`."""
    ps_root = Path(practice_studio_root).resolve()
    script = ps_root / "scripts/drive-run.sh"
    assert script.is_file(), f"Missing Studio Drive runner: {script}"

    cmd = [
        str(script),
        str(Path(scenario_path).resolve()),
        "--fixtures",
        str(Path(fixtures_dir).resolve()),
        "--evidence",
        str(Path(evidence_dir).resolve()),
        "--drive-home",
        str(Path(drive_home).resolve()),
    ]
    if keep_audio:
        cmd.append("--keep-audio")
    for k, v in (params or {}).items():
        cmd.extend(["--param", f"{k}={v}"])

    env = dict(os.environ)
    if skip_build:
        env["STUDIO_DRIVE_SKIP_BUILD"] = "1"
    env.setdefault("JDK_JAVA_OPTIONS", "-Djava.io.tmpdir=/private/tmp")

    return subprocess.run(
        cmd, cwd=str(ps_root), env=env, capture_output=True, text=True, check=True
    )
