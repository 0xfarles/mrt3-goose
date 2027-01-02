"""CPU-only request, integrity and one-shot dispatch checks for the SSH pilot."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.experiments import mlx_driver as driver
from mrt3_goose.experiments.schema import atomic_write_json, sha256_array, sha256_file, sha256_json

PATH = Path(__file__).resolve().parents[1] / "scripts/cloud/render_job.py"
SPEC = importlib.util.spec_from_file_location("render_job", PATH)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def _reference(folder):
    frames = 8
    spec = dict(
        num_frames=frames,
        baseline_cfg={"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
        window_start_step=2,
        window_end_step=5,
        window_audio_cfg=0.6,
    )
    controls = folder / "test.controls.jsonl"
    schedule = driver.compile_performance_schedule(spec, controls_out_path=controls)
    tokens = np.zeros((frames, 8), np.int32)
    np.save(folder / "test_input_tokens.npy", tokens)
    np.save(folder / "test_all.npy", np.zeros((frames, 12), np.int32))
    np.save(folder / "test.npy", np.zeros(frames, np.int32))
    sf.write(folder / "test.wav", np.zeros((frames * 1920, 2)), 48000, subtype="PCM_16")
    *_, wav, pcm, code, all_file, q0 = driver.OfflineMlxDriver._verify_output_artifacts(
        wav_path=folder / "test.wav",
        all_path=folder / "test_all.npy",
        q0_path=folder / "test.npy",
        num_frames=frames,
    )
    key = dict(
        mlxfn_name="fixture",
        style_codes_k=[1, 2, 3, 4],
        style_rvq_levels=4,
        seed=42,
        num_frames=frames,
        priming_policy="test",
        guitar_tokens_sha256=sha256_array(tokens),
        controls_sha256=schedule["controls_sha256"],
        **{k: {} for k in worker.ASSETS},
    )
    cache = dict(
        cache_key_inputs=key,
        cache_key_sha256=sha256_json(key),
        controls_file_sha256=sha256_file(controls),
        wav_file_sha256=wav,
        pcm_sha256=pcm,
        input_tokens_file_sha256=sha256_file(folder / "test_input_tokens.npy"),
        tokens_sha256=code,
        all_tokens_file_sha256=all_file,
        q0_file_sha256=q0,
    )
    path = folder / "test.render_cache.json"
    atomic_write_json(path, cache)
    return path


def test_round_trip(tmp_path):
    ref = _reference(tmp_path)
    folder = tmp_path / "job"
    worker.pack(ref, folder)
    digest = sha256_json(worker.read(folder / "job.json"))
    job, schedule, tokens = worker.load_job(folder, digest)
    assert tokens.shape == (8, 8) and schedule["first_cfg_change_step"] == 2
    assert job["seed"] == 42
    with pytest.raises(FileExistsError):
        worker.pack(ref, folder)
    with pytest.raises(ValueError, match="identity"):
        worker.load_job(folder, "different")
    reroll = tmp_path / "other"
    worker.pack(ref, reroll, seed=43)
    assert sha256_json(worker.read(reroll / "job.json")) != digest
    assert (reroll / "controls.jsonl").read_bytes() == (folder / "controls.jsonl").read_bytes()
    out = folder / "result"
    out.mkdir()
    for name in worker.OUTPUTS:
        (out / name).write_bytes((tmp_path / name.replace("take", "test")).read_bytes())
    receipt = dict(
        job_sha256=digest,
        gpu="fixture",
        elapsed_sec=0,
        cache_hit=False,
        output_sha256={p: sha256_file(out / p) for p in worker.OUTPUTS},
    )
    atomic_write_json(out / "receipt.json", receipt)
    assert worker.compare(folder, digest, ref)["identical_pcm"]
    for path in (
        folder / "controls.jsonl",
        folder / "input.npy",
        out / "take.wav",
        out / "take_all.npy",
    ):
        orig = path.read_bytes()
        path.write_bytes(orig[:-1] + bytes([orig[-1] ^ 1]))
        with pytest.raises(ValueError):
            worker.compare(folder, digest, ref)
        path.write_bytes(orig)


def test_unknown_control(tmp_path):
    folder = tmp_path / "job"
    worker.pack(_reference(tmp_path), folder)
    job = json.loads((folder / "job.json").read_text())
    job["schedule"]["unimplemented"] = 1
    atomic_write_json(folder / "job.json", job)
    with pytest.raises(ValueError, match="Unsupported"):
        worker.load_job(folder, sha256_json(job))


def _controller(monkeypatch):
    monkeypatch.setitem(sys.modules, "render_job", worker)
    spec = importlib.util.spec_from_file_location("render_ssh", PATH.with_name("render_ssh.py"))
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    return ctl


def test_lost_reply_duplicate_submit_and_changed_source(tmp_path, monkeypatch):
    """A real POSIX shell claims a fake job. Ignore the first response and redeliver."""
    import hashlib
    import os
    import shutil
    import subprocess
    import time

    if not shutil.which("sha256sum") or not shutil.which("nohup"):
        pytest.skip("Linux worker shell commands required")
    ctl = _controller(monkeypatch)
    code = tmp_path / "code"
    code.mkdir()
    (code / "fixture.py").write_text("pass")
    (code / "source.sha256").write_text(sha256_file(code / "fixture.py") + "  fixture.py\n")
    source = sha256_file(code / "source.sha256")
    digest = hashlib.sha256(b"test-job").hexdigest()
    (tmp_path / "jobs" / digest).mkdir(parents=True)
    fake = code / "timeout"
    fake.write_text("#!/bin/sh\necho invoked >> invocations\n")
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", str(code) + os.pathsep + os.environ["PATH"])
    command = ["sh", "-ec", ctl.launch_command(str(tmp_path), digest, source)]
    subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
    assert "already claimed" in subprocess.check_output(command, text=True)
    for _ in range(100):
        if (code / "invocations").exists():
            break
        time.sleep(0.02)
    assert (code / "invocations").read_text().splitlines() == ["invoked"]
    (code / "fixture.py").write_text("changed")
    assert subprocess.run(command, check=False).returncode != 0


def test_preview_offline_and_reject_unsafe_target(tmp_path, monkeypatch):

    ctl = _controller(monkeypatch)
    folder = tmp_path / "job"
    worker.pack(_reference(tmp_path), folder)
    digest = sha256_json(worker.read(folder / "job.json"))
    args = [
        "render_ssh.py",
        "submit",
        str(folder),
        "--digest",
        digest,
        "--host",
        "gpu",
        "--workspace",
        "/workspace/mrt3-pilot",
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(ctl, "source_manifest", lambda: ([], "rev", "manifest"))
    monkeypatch.setattr(ctl.subprocess, "run", lambda *a, **kw: pytest.fail("dry-run dispatched"))
    ctl.main()
    for host in ["-x", "bad host", "user@bad/host", "gpu;whoami"]:
        with pytest.raises(ValueError):
            ctl.validate_target(host, 22, "/workspace/mrt3-pilot")
    with pytest.raises(ValueError):
        ctl.validate_target("gpu", 22, "/workspace/mrt3-../other")


def test_explicit_repeat_is_separate_and_stable(monkeypatch):
    ctl = _controller(monkeypatch)
    digest = "a" * 64
    path = ctl.attempt_path("/workspace/mrt3-test", digest, "repeat01")
    assert path != ctl.attempt_path("/workspace/mrt3-test", digest, None)
    assert path == ctl.attempt_path("/workspace/mrt3-test", digest, "repeat01")
    assert path in ctl.launch_command("/workspace/mrt3-test", digest, "b" * 64, "repeat01")
    with pytest.raises(ValueError):
        ctl.attempt_path("/workspace/mrt3-test", digest, "../escape")
