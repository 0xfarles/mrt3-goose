"""Immutable 4-bar 120 BPM source bundle builder and Drive fixture/scenario staging (M1)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, rms_dbfs
from mrt3_goose.experiments.lufs import integrated_lufs_48k, true_peak_dbfs_48k
from mrt3_goose.experiments.schema import (
    atomic_write_json,
    relpath_str,
    sha256_file,
    sha256_pcm_48k,
)

BUNDLE_SCHEMA = "mrt3.experiment.bundle.v1"
BUNDLE_BPM = 120.0
BUNDLE_BEATS_PER_BAR = 4
BUNDLE_BARS = 4
BUNDLE_BAR_FRAMES = int(round(TARGET_SAMPLE_RATE * BUNDLE_BEATS_PER_BAR * 60.0 / BUNDLE_BPM))
BUNDLE_FRAMES = BUNDLE_BARS * BUNDLE_BAR_FRAMES  # 384,000 frames = 8.000 s at 48 kHz

GUITAR_TARGET_DBFS = -18.0
PAD_TARGET_DBFS = -24.0
DRUMS_TARGET_DBFS = -30.0
MAX_COMBINED_PEAK_DBFS = -1.0

# Run 1 / Run 2 29-second (1,392,000-frame) schedule at 120 BPM:
#   Bars  1-8  [0.0, 16.0 s): baseline (768,000 frames, steps [0, 400))
#   Bar   9    [16.0, 16.5 s): Give Me Space attack ramp (24,000 frames)
#   Bars  9-11 [16.5, 21.0 s): Give Me Space held -12 dB on drums (216,000 frames)
#   Bar  11.5  [21.0, 22.0 s): Give Me Space release ramp (48,000 frames -> 0 dB at Bar 12!)
#   Bars 12-14 [22.0, 28.0 s) + 1.0 s tail: recovered baseline (336,000 frames)
RUN_TOTAL_FRAMES = 29 * TARGET_SAMPLE_RATE  # 1,392,000 frames = 29.000 s
DUCK_PRESS_FRAME = 16 * TARGET_SAMPLE_RATE  # 768,000 (step 400)
DUCK_ATTACK_FRAMES = int(round(0.5 * TARGET_SAMPLE_RATE))  # 24,000
DUCK_HELD_FRAMES = int(round(4.5 * TARGET_SAMPLE_RATE))  # 216,000
DUCK_RELEASE_FRAME = 21 * TARGET_SAMPLE_RATE  # 1,008,000 (step 525)
DUCK_RELEASE_FRAMES = TARGET_SAMPLE_RATE  # 48,000 (1.0 s -> recovered at frame 1,056,000 = Bar 12)
DEFAULT_DUCK_DEPTH_DB = -12.0
DEFAULT_DUCK_ATTACK_MS = 500
DEFAULT_DUCK_RELEASE_MS = 1000

PRIMARY_SEGMENTS: tuple[tuple[str, int], ...] = (
    ("bars_1_4", 384_000),
    ("bars_5_8", 384_000),
    ("duck_attack", 24_000),
    ("duck_held", 216_000),
    ("duck_release", 48_000),
    ("release_bars_12_13", 192_000),
    ("release_bar_14_tail", 144_000),
)
SHIFTED_SEGMENTS: tuple[tuple[str, int], ...] = (
    ("seg_pre_a", 200_000),
    ("seg_pre_b", 568_000),
    ("seg_duck_a", 100_000),
    ("seg_duck_b", 140_000),
    ("seg_post_a", 200_000),
    ("seg_post_b", 184_000),
)
assert sum(f for _, f in PRIMARY_SEGMENTS) == RUN_TOTAL_FRAMES
assert sum(f for _, f in SHIFTED_SEGMENTS) == RUN_TOTAL_FRAMES


def scale_to_rms_dbfs(audio_48k: np.ndarray, target_dbfs: float) -> np.ndarray:
    """Scale 48 kHz stereo PCM cleanly to `target_dbfs` RMS in float64 -> float32."""
    arr = np.asarray(audio_48k, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS
    assert np.isfinite(arr).all(), "Non-finite samples before scaling"
    cur_rms = float(np.sqrt(np.mean(arr * arr)))
    assert cur_rms > 1e-9, "Cannot scale near-silent stem to target RMS"
    gain = (10.0 ** (float(target_dbfs) / 20.0)) / cur_rms
    out = np.ascontiguousarray((arr * gain).astype(np.float32), dtype=np.float32)
    assert np.isfinite(out).all()
    return out


def synth_4bar_a_dorian_guitar(
    *,
    bpm: float = BUNDLE_BPM,
    bars: int = BUNDLE_BARS,
    seed: int = 900,
    target_rms_dbfs: float = GUITAR_TARGET_DBFS,
) -> np.ndarray:
    """Deterministic 4-bar seamless looping A Dorian electric guitar stem at 48 kHz stereo.

    Each 4-bar cycle uses exact `(1.0, 0.5, 0.5, 2.0)` beat phrasing per bar (16 beats total =
    8.000 s at 120 BPM) with 4 ms attack and 12 ms release ending 80 ms before the loop seam,
    guaranteeing zero discontinuity when looped across bars 1-4, 5-8, 9-12, and 13-15 so bars
    5-8 and 12-14 share identical guitar phrasing.
    """
    sr = TARGET_SAMPLE_RATE
    beat_sec = 60.0 / float(bpm)
    dur_sec = float(bars * BUNDLE_BEATS_PER_BAR) * beat_sec
    n = int(round(dur_sec * sr))

    # A Dorian mid-neck pitches (A4, C5, D5, E5, F#5, G5, A5) -> fits Am7 (bars 1-2) & D9 (bars 3-4)
    midi_notes = [69, 72, 74, 76, 78, 79, 81]
    freqs = [440.0 * (2.0 ** ((m - 69.0) / 12.0)) for m in midi_notes]

    rng = np.random.default_rng(int(seed))
    buf_l = np.zeros((n,), dtype=np.float64)
    buf_r = np.zeros((n,), dtype=np.float64)

    t_cur = 0.0
    step_idx = 0
    while t_cur < dur_sec - 1e-6:
        dur_beats = (1.0, 0.5, 0.5, 2.0)[step_idx % 4]
        len_s = dur_beats * beat_sec * 0.90
        f_hz = freqs[int(rng.integers(0, len(freqs)))]

        i0 = max(0, int(round(t_cur * sr)))
        i1 = min(n, int(round((t_cur + len_s) * sr)))
        if i1 > i0 + 64:
            tt = np.arange(i1 - i0, dtype=np.float64) / float(sr)
            att = np.minimum(1.0, tt / 0.004)
            rel = np.minimum(1.0, (tt[-1] - tt + 1e-6) / 0.012)
            env = att * np.exp(-2.2 * tt) * rel
            vib = 1.0 + 0.0035 * np.sin(2.0 * np.pi * 5.2 * tt) * np.minimum(1.0, tt / 0.25)
            ph = 2.0 * np.pi * f_hz * np.cumsum(vib) / float(sr)
            raw = (
                1.00 * np.sin(ph)
                + 0.55 * np.sin(2.0 * ph + 0.2)
                + 0.32 * np.sin(3.0 * ph + 0.5)
                + 0.16 * np.sin(4.0 * ph)
                + 0.08 * np.sin(5.0 * ph)
            )
            driven = np.tanh(1.65 * raw * env)
            buf_l[i0:i1] += driven * 0.96
            shift = min(16, i1 - i0 - 1)
            buf_r[i0 + shift : i1] += driven[: i1 - i0 - shift] * 1.04

        t_cur += dur_beats * beat_sec
        step_idx += 1

    stereo = np.stack([buf_l, buf_r], axis=1).astype(np.float32)
    return scale_to_rms_dbfs(stereo, target_rms_dbfs)


def render_groovelab_stems(
    *,
    repo_root: Path,
    kit_dir: Path,
    work_dir: Path,
    bpm: float = BUNDLE_BPM,
    bars: int = BUNDLE_BARS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Invoke headless `GuideLab` `stems` action to render unclipped float32 `pad` & `drums`."""
    pom_path = Path(repo_root).resolve() / "clients/java/guide-lab/pom.xml"
    assert pom_path.is_file(), f"Missing guide-lab pom.xml: {pom_path}"
    assert Path(kit_dir).is_dir(), f"Missing Groove Lab kit directory: {kit_dir}"
    work_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "mvn",
        "-o",
        "-q",
        "-f",
        str(pom_path),
        "compile",
        "exec:java",
        "-Dexec.mainClass=com.mrt3.guide.GuideLab",
        "-Dguide.action=stems",
        f"-Dguide.bank={Path(kit_dir).resolve()}",
        f"-Dguide.output={Path(work_dir).resolve()}",
        f"-Dguide.bpm={bpm}",
        f"-Dguide.bars={bars}",
    ]
    subprocess.run(cmd, check=True)

    meta = json.loads((work_dir / "stems.json").read_text(encoding="utf-8"))
    expected_frames = int(meta["frames"])
    assert expected_frames == int(
        round(bars * BUNDLE_BEATS_PER_BAR * 60.0 / bpm * TARGET_SAMPLE_RATE)
    )

    def _read_f32(path: Path) -> np.ndarray:
        raw = np.frombuffer(path.read_bytes(), dtype="<f4")
        assert raw.size == expected_frames * TARGET_CHANNELS, (
            f"{path}: expected {expected_frames * TARGET_CHANNELS} floats, got {raw.size}"
        )
        arr = np.ascontiguousarray(raw.reshape(expected_frames, TARGET_CHANNELS), dtype=np.float32)
        assert np.isfinite(arr).all(), f"{path}: contains non-finite float32 samples"
        return arr

    return _read_f32(work_dir / "pad.f32"), _read_f32(work_dir / "drums.f32"), meta


def is_study_published(
    study_dir: Path,
    *,
    study_id: str | None = None,
    experiments_root: Path | None = None,
) -> tuple[bool, list[str]]:
    """Return `(published, reasons)` without creating or modifying any files on disk."""
    sdir = Path(study_dir)
    reasons: list[str] = []
    for marker in ("design.json", "trials.jsonl", "parity_summary.json", "report.md"):
        if (sdir / marker).is_file():
            reasons.append(f"existing {marker}")
    attempts_dir = sdir / "attempts"
    if attempts_dir.is_dir():
        for mf in sorted(attempts_dir.glob("*/*/manifest.json")):
            try:
                att = json.loads(mf.read_text(encoding="utf-8"))
                if str(att.get("status", "completed")) == "completed":
                    reasons.append(f"completed attempt {mf.parent.name}")
                    break
            except Exception:
                reasons.append(f"existing attempt manifest {mf.parent.name}")
                break

    exp_root = Path(experiments_root) if experiments_root is not None else sdir.parent
    sid = study_id or sdir.name
    db_path = exp_root / "catalog.sqlite"
    if db_path.is_file():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                row = conn.execute(
                    "SELECT 1 FROM studies WHERE study_id = ? LIMIT 1", (sid,)
                ).fetchone()
                if row is not None:
                    reasons.append(f"study_id {sid!r} registered in catalog.sqlite")
            finally:
                conn.close()
        except sqlite3.DatabaseError:
            pass
    return (len(reasons) > 0), reasons


PUBLICATION_DESTINATION_PATHS: tuple[str, ...] = (
    "bundle.json",
    "fixtures",
    "drive_evidence",
    "mlx_renders",
    "controls_in12.jsonl",
    "controls_in06.jsonl",
    "design.json",
    "trials.jsonl",
    "parity_summary.json",
    "report.md",
)


def assert_study_not_published(
    study_dir: Path,
    *,
    study_id: str | None = None,
    experiments_root: Path | None = None,
    check_bundle: bool = False,
    check_publication_paths: bool = False,
) -> None:
    """Refuse to overwrite or mutate a published study or occupied destination before ANY write."""
    sdir = Path(study_dir)
    published, reasons = is_study_published(
        sdir, study_id=study_id, experiments_root=experiments_root
    )
    if check_bundle and (sdir / "bundle.json").is_file():
        reasons.append("existing bundle.json")
    if check_bundle and (sdir / "fixtures").is_dir() and any((sdir / "fixtures").iterdir()):
        reasons.append("existing fixtures/ directory")
    if check_publication_paths and sdir.exists():
        for rel_name in PUBLICATION_DESTINATION_PATHS:
            cand = sdir / rel_name
            if cand.exists():
                msg = f"occupied publication path {rel_name}"
                if msg not in reasons:
                    reasons.append(msg)
    if published or reasons:
        sid = study_id or sdir.name
        raise FileExistsError(
            f"Refusing to mutate published/occupied study {sid!r} at {sdir} "
            f"({'; '.join(reasons)}). Use --verify-only for read-only verification, "
            f"or allocate a fresh --study-id (optionally with --reuse-bundle-from <source>)."
        )


def _write_float32_wav(path: Path, pcm_48k: np.ndarray) -> dict[str, Any]:
    """Write deterministic IEEE float32 stereo 48 kHz WAV with zero timestamp/PEAK chunks."""
    arr = np.ascontiguousarray(pcm_48k, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS
    assert np.isfinite(arr).all()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Deterministic RIFF/WAVE (fmt tag 3 IEEE float + fact + data) -> no libsndfile PEAK timestamp!
    n_frames = int(arr.shape[0])
    data_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        3,  # IEEE float
        TARGET_CHANNELS,
        TARGET_SAMPLE_RATE,
        TARGET_SAMPLE_RATE * TARGET_CHANNELS * 4,
        TARGET_CHANNELS * 4,
        32,
    )
    fact_chunk = struct.pack("<4sII", b"fact", 4, n_frames)
    data_chunk = struct.pack("<4sI", b"data", len(data_bytes)) + data_bytes
    riff_size = 4 + len(fmt_chunk) + len(fact_chunk) + len(data_chunk)
    wav_bytes = (
        struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + fact_chunk + data_chunk
    )
    tmp = path.parent / f".{path.name}.tmp"
    try:
        tmp.write_bytes(wav_bytes)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    # Read back via soundfile to assert lossless float32 round-trip
    back, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert sr == TARGET_SAMPLE_RATE and np.array_equal(back, arr), (
        f"Float32 WAV roundtrip mismatch: {path}"
    )
    seam_jump = float(np.max(np.abs(arr[0].astype(np.float64) - arr[-1].astype(np.float64))))
    peak_lin = float(np.max(np.abs(arr)))
    return {
        "frames": n_frames,
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "subtype": "FLOAT",
        "file_sha256": sha256_file(path),
        "pcm_sha256": sha256_pcm_48k(arr),
        "rms_dbfs": round(float(rms_dbfs(arr)), 4),
        "peak_dbfs": round(float(20.0 * np.log10(max(peak_lin, 1e-12))), 4),
        "peak_linear": round(peak_lin, 6),
        "integrated_lufs": integrated_lufs_48k(arr),
        "true_peak_dbtp": true_peak_dbfs_48k(arr),
        "loop_seam_max_abs_jump": round(seam_jump, 6),
    }


def verify_published_bundle(study_dir: Path) -> dict[str, Any]:
    """Strictly read-only verification of an existing published 4-bar bundle on disk."""
    sdir = Path(study_dir).resolve()
    bundle_path = sdir / "bundle.json"
    assert bundle_path.is_file(), f"Missing bundle.json in {sdir}"
    manifest = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert manifest.get("schema") == BUNDLE_SCHEMA, (
        f"Unexpected bundle schema: {manifest.get('schema')}"
    )
    fixtures_dir = sdir / "fixtures"
    fixture_name = str(manifest["fixture_name"])
    fixture_path = fixtures_dir / f"{fixture_name}.json"
    assert fixture_path.is_file(), f"Missing Drive fixture JSON: {fixture_path}"
    assert sha256_file(fixture_path) == str(manifest["fixture_sha256"]), (
        f"Fixture SHA-256 mismatch for {fixture_path}"
    )

    fixture_doc = json.loads(fixture_path.read_text(encoding="utf-8"))
    expected_frames = int(manifest["frames"])
    ops_by_bus = {str(op["bus"]): op for op in fixture_doc.get("ops", [])}
    for bus_name in ("guitar", "pad", "drums"):
        st = manifest["stems"][bus_name]
        wav_path = fixtures_dir / str(st["relative_to_fixtures"])
        assert wav_path.is_file(), f"Missing bundle stem WAV: {wav_path}"
        actual_file_sha = sha256_file(wav_path)
        assert actual_file_sha == str(st["file_sha256"]), (
            f"Stem {bus_name} file SHA-256 mismatch: {actual_file_sha} != {st['file_sha256']}"
        )
        assert bus_name in ops_by_bus and str(ops_by_bus[bus_name]["sha256"]) == actual_file_sha, (
            f"Fixture op hash mismatch for bus {bus_name}"
        )
        arr, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        assert sr == TARGET_SAMPLE_RATE and arr.shape == (expected_frames, TARGET_CHANNELS)
        assert np.isfinite(arr).all()
        actual_pcm_sha = sha256_pcm_48k(arr)
        assert actual_pcm_sha == str(st["pcm_sha256"]), (
            f"Stem {bus_name} PCM SHA-256 mismatch: {actual_pcm_sha} != {st['pcm_sha256']}"
        )

    scenarios_dir = fixtures_dir / "scenarios"
    for key, smeta in manifest.get("scenarios", {}).items():
        spath = scenarios_dir / str(smeta["filename"])
        assert spath.is_file(), f"Missing staged scenario {key}: {spath}"
        assert sha256_file(spath) == str(smeta["sha256"]), (
            f"Staged scenario {key} SHA-256 mismatch: {spath}"
        )

    return manifest


def reuse_verified_bundle(
    source_study_dir: Path,
    target_study_dir: Path,
    *,
    repo_root: Path | None = None,
    experiments_root: Path | None = None,
) -> dict[str, Any]:
    """Verify an existing published bundle by hash and clone its exact stem WAV bytes safely."""
    src_dir = Path(source_study_dir).resolve()
    dst_dir = Path(target_study_dir).resolve()
    assert src_dir != dst_dir, "Cannot reuse bundle into the exact same study directory"
    assert_study_not_published(dst_dir, experiments_root=experiments_root, check_bundle=True)
    src_manifest = verify_published_bundle(src_dir)

    src_fixtures = src_dir / "fixtures"
    dst_fixtures = dst_dir / "fixtures"
    dst_stems = dst_fixtures / "stems"
    dst_stems.mkdir(parents=True, exist_ok=True)

    new_stems: dict[str, Any] = {}
    for bus_name in ("guitar", "pad", "drums"):
        st = dict(src_manifest["stems"][bus_name])
        src_wav = src_fixtures / str(st["relative_to_fixtures"])
        dst_wav = dst_fixtures / str(st["relative_to_fixtures"])
        shutil.copy2(src_wav, dst_wav)
        assert sha256_file(dst_wav) == str(st["file_sha256"]), (
            f"Copied stem {bus_name} file SHA-256 mismatch!"
        )
        st["relpath"] = relpath_str(dst_wav, repo_root)
        new_stems[bus_name] = st

    fixture_name = str(src_manifest["fixture_name"])
    src_fixture = src_fixtures / f"{fixture_name}.json"
    dst_fixture = dst_fixtures / f"{fixture_name}.json"
    shutil.copy2(src_fixture, dst_fixture)
    assert sha256_file(dst_fixture) == str(src_manifest["fixture_sha256"])

    dst_scenarios_dir = dst_fixtures / "scenarios"
    scenarios_meta = _stage_run1_scenarios(dst_scenarios_dir, fixture_name)
    for _k, v in scenarios_meta.items():
        v["relpath"] = relpath_str(Path(v["path"]), repo_root)

    manifest = {
        **src_manifest,
        "fixtures_dir_relpath": relpath_str(dst_fixtures, repo_root),
        "fixture_relpath": relpath_str(dst_fixture, repo_root),
        "stems": new_stems,
        "scenarios": scenarios_meta,
        "provenance": {
            **(src_manifest.get("provenance") or {}),
            "reused_from_study_dir": relpath_str(src_dir, repo_root),
            "reused_from_fixture_sha256": str(src_manifest["fixture_sha256"]),
        },
    }
    atomic_write_json(dst_dir / "bundle.json", manifest)
    verify_published_bundle(dst_dir)
    return manifest


def _stage_run1_scenarios(
    scenarios_dir: Path,
    fixture_name: str,
) -> dict[str, dict[str, str]]:
    """Write deterministic Drive v1 scenario files for Run 1 & Run 2."""
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    def _base_scenario(name: str, desc: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "drive": 1,
            "name": name,
            "description": desc,
            "requires": {"mode": "sim", "clock": "drive"},
            "setup": [{"op": "setup.fixture", "name": fixture_name}],
            "steps": steps,
            "finally": [{"op": "ui.releaseOwnedHolds"}],
        }

    # 1. Unchanged single continuous 29 s capture (1,392,000 frames <= 1,440,000 limit)
    s_unchanged_single = _base_scenario(
        "phase5.run1.unchanged-single",
        "Continuous 29 s Model Send & Room Monitor capture with no drum ducking.",
        [
            {"id": "open-mixer", "op": "ui.select", "target": "studio.tabs", "option": "mixer"},
            {
                "id": "full-29s",
                "op": "measure.capture",
                "as": "full_29s",
                "frames": RUN_TOTAL_FRAMES,
            },
            {
                "id": "audible",
                "op": "assert.nonSilent",
                "capture": "full_29s",
                "taps": ["model.left", "model.right", "monitor.left", "monitor.right"],
                "minRmsDb": -40,
            },
            {
                "id": "no-overload",
                "op": "assert.state",
                "path": "mixer.master.overloadLatched",
                "equals": False,
            },
            {
                "id": "no-mon-overload",
                "op": "assert.state",
                "path": "mixer.monitor.overloadLatched",
                "equals": False,
            },
        ],
    )

    # 2. Unchanged 7-capture segmented stitch matching Run 2's exact 7-window boundaries
    seg_steps: list[dict[str, Any]] = [
        {"id": "open-mixer", "op": "ui.select", "target": "studio.tabs", "option": "mixer"},
    ]
    for cap_name, n_frames in PRIMARY_SEGMENTS:
        seg_steps.append(
            {"id": f"cap-{cap_name}", "op": "measure.capture", "as": cap_name, "frames": n_frames}
        )
    seg_steps.extend(
        [
            {
                "id": "audible",
                "op": "assert.nonSilent",
                "capture": "bars_5_8",
                "taps": ["model.left", "model.right", "monitor.left", "monitor.right"],
                "minRmsDb": -40,
            },
            {
                "id": "no-overload",
                "op": "assert.state",
                "path": "mixer.master.overloadLatched",
                "equals": False,
            },
        ]
    )
    s_unchanged_seg = _base_scenario(
        "phase5.run1.unchanged-segmented",
        "7-capture segmented 29 s unchanged render proving stitch bit-exactness.",
        seg_steps,
    )

    # 3. Primary Give Me Space duck (-12 dB drums, press 16.0 s, release 21.0 s -> 0 dB at 22.0 s)
    s_duck_primary = _base_scenario(
        "phase5.run1.duck-primary",
        "Run 1/2 29 s Give Me Space -12 dB drums-only duck [16.0 s, 21.0 s) with Bar-12 recovery.",
        [
            {"id": "open-mixer", "op": "ui.select", "target": "studio.tabs", "option": "mixer"},
            {
                "id": "check-target",
                "op": "assert.state",
                "path": "mixer.space.target",
                "equals": "DRUMS_ONLY",
            },
            {
                "id": "check-depth",
                "op": "assert.state",
                "path": "mixer.space.depthDb",
                "equals": DEFAULT_DUCK_DEPTH_DB,
            },
            {"id": "cap-bars-1-4", "op": "measure.capture", "as": "bars_1_4", "frames": 384_000},
            {"id": "cap-bars-5-8", "op": "measure.capture", "as": "bars_5_8", "frames": 384_000},
            {"id": "press-space", "op": "ui.press", "target": "mixer.space.hold"},
            {
                "id": "cap-duck-attack",
                "op": "measure.capture",
                "as": "duck_attack",
                "frames": DUCK_ATTACK_FRAMES,
            },
            {
                "id": "assert-held",
                "op": "assert.state",
                "path": "mixer.space.held",
                "equals": True,
            },
            {
                "id": "assert-offset-held",
                "op": "assert.state",
                "path": "mixer.space.currentOffsetDb",
                "equals": DEFAULT_DUCK_DEPTH_DB,
            },
            {
                "id": "cap-duck-held",
                "op": "measure.capture",
                "as": "duck_held",
                "frames": DUCK_HELD_FRAMES,
            },
            {"id": "release-space", "op": "ui.release", "target": "mixer.space.hold"},
            {
                "id": "cap-duck-release",
                "op": "measure.capture",
                "as": "duck_release",
                "frames": DUCK_RELEASE_FRAMES,
            },
            {
                "id": "assert-recovered-offset",
                "op": "assert.state",
                "path": "mixer.space.currentOffsetDb",
                "equals": 0.0,
            },
            {
                "id": "cap-release-12-13",
                "op": "measure.capture",
                "as": "release_bars_12_13",
                "frames": 192_000,
            },
            {
                "id": "cap-release-14-tail",
                "op": "measure.capture",
                "as": "release_bar_14_tail",
                "frames": 144_000,
            },
            {
                "id": "no-overload",
                "op": "assert.state",
                "path": "mixer.master.overloadLatched",
                "equals": False,
            },
            {
                "id": "no-mon-overload",
                "op": "assert.state",
                "path": "mixer.monitor.overloadLatched",
                "equals": False,
            },
        ],
    )

    # 4. Identical duck automation with shifted capture boundaries (6 segments totaling 1,392,000)
    s_duck_shifted = _base_scenario(
        "phase5.run1.duck-shifted",
        "Identical Give Me Space press/release timestamps with shifted capture boundaries.",
        [
            {"id": "open-mixer", "op": "ui.select", "target": "studio.tabs", "option": "mixer"},
            {"id": "cap-pre-a", "op": "measure.capture", "as": "seg_pre_a", "frames": 200_000},
            {"id": "cap-pre-b", "op": "measure.capture", "as": "seg_pre_b", "frames": 568_000},
            {"id": "press-space", "op": "ui.press", "target": "mixer.space.hold"},
            {"id": "cap-duck-a", "op": "measure.capture", "as": "seg_duck_a", "frames": 100_000},
            {"id": "cap-duck-b", "op": "measure.capture", "as": "seg_duck_b", "frames": 140_000},
            {"id": "release-space", "op": "ui.release", "target": "mixer.space.hold"},
            {"id": "cap-post-a", "op": "measure.capture", "as": "seg_post_a", "frames": 200_000},
            {"id": "cap-post-b", "op": "measure.capture", "as": "seg_post_b", "frames": 184_000},
            {
                "id": "assert-recovered",
                "op": "assert.state",
                "path": "mixer.space.currentOffsetDb",
                "equals": 0.0,
            },
            {
                "id": "no-overload",
                "op": "assert.state",
                "path": "mixer.master.overloadLatched",
                "equals": False,
            },
        ],
    )

    # 5. Monitor-mute negative control: mutes drums in Room Monitor only, Model Send stays untouched
    s_monitor_mute = _base_scenario(
        "phase5.run1.monitor-mute-control",
        "Negative control: mutes drums on Room Monitor while Model Send remains bit-exact.",
        [
            {"id": "open-mixer", "op": "ui.select", "target": "studio.tabs", "option": "mixer"},
            {"id": "mute-mon-drums", "op": "ui.click", "target": "mixer.bus.drums.monitor.mute"},
            {
                "id": "assert-mon-muted",
                "op": "assert.state",
                "path": "mixer.bus.drums.monitorMuted",
                "equals": True,
            },
            {
                "id": "assert-model-unmuted",
                "op": "assert.state",
                "path": "mixer.bus.drums.muted",
                "equals": False,
            },
            {
                "id": "full-29s",
                "op": "measure.capture",
                "as": "full_29s",
                "frames": RUN_TOTAL_FRAMES,
            },
            {
                "id": "audible",
                "op": "assert.nonSilent",
                "capture": "full_29s",
                "taps": ["model.left", "model.right", "monitor.left", "monitor.right"],
                "minRmsDb": -40,
            },
            {
                "id": "no-overload",
                "op": "assert.state",
                "path": "mixer.master.overloadLatched",
                "equals": False,
            },
        ],
    )

    files = {
        "unchanged_single": ("run1-unchanged-single.json", s_unchanged_single),
        "unchanged_segmented": ("run1-unchanged-segmented.json", s_unchanged_seg),
        "duck_primary": ("run1-duck-primary.json", s_duck_primary),
        "duck_shifted": ("run1-duck-shifted.json", s_duck_shifted),
        "monitor_mute_control": ("run1-monitor-mute-control.json", s_monitor_mute),
    }
    staged: dict[str, dict[str, str]] = {}
    for key, (fname, payload) in files.items():
        p = scenarios_dir / fname
        atomic_write_json(p, payload)
        staged[key] = {"filename": fname, "path": str(p), "sha256": sha256_file(p)}
    return staged


def build_source_bundle_from_arrays(
    *,
    study_dir: Path,
    guitar_48k: np.ndarray,
    pad_48k: np.ndarray,
    drums_48k: np.ndarray,
    repo_root: Path | None = None,
    fixture_name: str = "run2.bundle",
    bpm: float = BUNDLE_BPM,
    bars: int = BUNDLE_BARS,
    guitar_target_dbfs: float = GUITAR_TARGET_DBFS,
    pad_target_dbfs: float = PAD_TARGET_DBFS,
    drums_target_dbfs: float = DRUMS_TARGET_DBFS,
    provenance: dict[str, Any] | None = None,
    experiments_root: Path | None = None,
) -> dict[str, Any]:
    """Scale, verify, write float32 WAVs, stage Drive fixture & scenarios, and save manifest."""
    assert_study_not_published(
        Path(study_dir), experiments_root=experiments_root, check_bundle=True
    )
    expected_frames = int(round(bars * BUNDLE_BEATS_PER_BAR * 60.0 / bpm * TARGET_SAMPLE_RATE))
    guitar = scale_to_rms_dbfs(guitar_48k, guitar_target_dbfs)
    pad = scale_to_rms_dbfs(pad_48k, pad_target_dbfs)
    drums = scale_to_rms_dbfs(drums_48k, drums_target_dbfs)

    for name, arr in (("guitar", guitar), ("pad", pad), ("drums", drums)):
        assert arr.shape == (expected_frames, TARGET_CHANNELS), (
            f"{name}: expected ({expected_frames}, 2), got {arr.shape}"
        )

    # Check combined unity sum headroom strictly < -1.0 dBFS
    combined = (
        guitar.astype(np.float64) + pad.astype(np.float64) + drums.astype(np.float64)
    ).astype(np.float32)
    comb_peak = float(np.max(np.abs(combined)))
    comb_peak_dbfs = round(float(20.0 * np.log10(max(comb_peak, 1e-12))), 4)
    assert comb_peak_dbfs < MAX_COMBINED_PEAK_DBFS, (
        f"Combined 3-stem peak {comb_peak_dbfs} dBFS exceeds {MAX_COMBINED_PEAK_DBFS} dBFS ceiling"
    )

    fixtures_dir = Path(study_dir) / "fixtures"
    stems_dir = fixtures_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    stem_meta: dict[str, Any] = {}
    for bus_name, arr, tgt in (
        ("guitar", guitar, guitar_target_dbfs),
        ("pad", pad, pad_target_dbfs),
        ("drums", drums, drums_target_dbfs),
    ):
        wav_path = stems_dir / f"{bus_name}.wav"
        info = _write_float32_wav(wav_path, arr)
        assert abs(info["rms_dbfs"] - tgt) < 0.02, (
            f"{bus_name}: scaled RMS {info['rms_dbfs']} != target {tgt}"
        )
        info["relative_to_fixtures"] = f"stems/{bus_name}.wav"
        info["relpath"] = relpath_str(wav_path, repo_root)
        info["target_rms_dbfs"] = tgt
        stem_meta[bus_name] = info

    fixture_payload = {
        "drive": 1,
        "fixture": fixture_name,
        "description": "4-bar 120 BPM Am7->D9 seamless looping guitar/pad/drums bundle.",
        "ops": [
            {
                "op": "setup.mixer.wav",
                "bus": bus_name,
                "file": stem_meta[bus_name]["relative_to_fixtures"],
                "sha256": stem_meta[bus_name]["file_sha256"],
                "loop": True,
            }
            for bus_name in ("guitar", "pad", "drums")
        ],
    }
    fixture_path = fixtures_dir / f"{fixture_name}.json"
    atomic_write_json(fixture_path, fixture_payload)

    scenarios_dir = fixtures_dir / "scenarios"
    scenarios_meta = _stage_run1_scenarios(scenarios_dir, fixture_name)
    for _k, v in scenarios_meta.items():
        v["relpath"] = relpath_str(Path(v["path"]), repo_root)

    manifest = {
        "schema": BUNDLE_SCHEMA,
        "bpm": bpm,
        "beats_per_bar": BUNDLE_BEATS_PER_BAR,
        "bars": bars,
        "frames": expected_frames,
        "duration_sec": round(expected_frames / float(TARGET_SAMPLE_RATE), 4),
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "fixture_name": fixture_name,
        "fixtures_dir_relpath": relpath_str(fixtures_dir, repo_root),
        "fixture_relpath": relpath_str(fixture_path, repo_root),
        "fixture_sha256": sha256_file(fixture_path),
        "combined_unity_rms_dbfs": round(float(rms_dbfs(combined)), 4),
        "combined_unity_peak_dbfs": comb_peak_dbfs,
        "combined_unity_lufs": integrated_lufs_48k(combined),
        "combined_unity_true_peak_dbtp": true_peak_dbfs_48k(combined),
        "stems": stem_meta,
        "scenarios": scenarios_meta,
        "provenance": provenance or {},
    }
    atomic_write_json(Path(study_dir) / "bundle.json", manifest)
    return manifest


def build_4bar_source_bundle(
    study_dir: Path,
    *,
    repo_root: Path = Path("."),
    kit_dir: Path | None = None,
    guitar_seed: int = 900,
    experiments_root: Path | None = None,
) -> dict[str, Any]:
    """Author the authoritative 4-bar 120 BPM Am7->D9 bundle via `GuideLab` + A Dorian guitar."""
    sdir = Path(study_dir).resolve()
    assert_study_not_published(sdir, experiments_root=experiments_root, check_bundle=True)
    root = Path(repo_root).resolve()
    kit = Path(kit_dir).resolve() if kit_dir is not None else (root / "data/eval/jfugue/groove_v1")
    work = sdir / "_groovelab_stems_work"
    pad_raw, drums_raw, groove_meta = render_groovelab_stems(
        repo_root=root,
        kit_dir=kit,
        work_dir=work,
        bpm=BUNDLE_BPM,
        bars=BUNDLE_BARS,
    )
    guitar = synth_4bar_a_dorian_guitar(
        bpm=BUNDLE_BPM,
        bars=BUNDLE_BARS,
        seed=guitar_seed,
        target_rms_dbfs=GUITAR_TARGET_DBFS,
    )
    return build_source_bundle_from_arrays(
        study_dir=sdir,
        guitar_48k=guitar,
        pad_48k=pad_raw,
        drums_48k=drums_raw,
        repo_root=root,
        experiments_root=experiments_root,
        provenance={
            "groovelab_kit_relpath": relpath_str(kit, root),
            "groovelab_stems_meta": groove_meta,
            "guitar_generator": f"synth_4bar_a_dorian_guitar(bpm=120,bars=4,seed={guitar_seed})",
        },
    )
