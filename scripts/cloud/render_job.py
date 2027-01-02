"""Pack a saved take, dispatch one MLX CUDA render, or check it against local evidence."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from mrt3_goose.experiments.mlx_driver import (
    OfflineMlxDriver,
    build_controls_rows,
    compile_performance_schedule,
)
from mrt3_goose.experiments.schema import atomic_write_json, sha256_array, sha256_file, sha256_json

SCHEMA = "mrt3.ssh.render.v1"
OUTPUTS = [
    "take.wav",
    "take_all.npy",
    "take.npy",
    "take.render_cache.json",
    "take.controls.jsonl",
    "take_input_tokens.npy",
]
ASSETS = ("model_files_sha256", "spectrostream_files_sha256", "musiccoca_files_sha256")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def reference(sidecar):
    require(sidecar.name.endswith(".render_cache.json"), "Expected a render cache sidecar")
    stem = sidecar.name.removesuffix(".render_cache.json")
    return lambda suffix: sidecar.with_name(stem + suffix)


def verify_output(path, cache):
    audio, codes, _, *hashes = OfflineMlxDriver._verify_output_artifacts(
        wav_path=path(".wav"),
        q0_path=path(".npy"),
        all_path=path("_all.npy"),
        num_frames=cache["cache_key_inputs"]["num_frames"],
    )
    keys = (
        "wav_file_sha256",
        "pcm_sha256",
        "tokens_sha256",
        "all_tokens_file_sha256",
        "q0_file_sha256",
    )
    require(hashes == [cache[k] for k in keys], "Output integrity failure")
    return audio, codes


def pack(sidecar, folder, seed=None):
    """Use an existing verified reference as a preset. No inference or network."""
    cache = read(sidecar)
    key = cache["cache_key_inputs"]
    require(sha256_json(key) == cache["cache_key_sha256"], "Invalid cache key")
    file = reference(sidecar)
    verify_output(file, cache)
    inp = file("_input_tokens.npy")
    require(sha256_file(inp) == cache["input_tokens_file_sha256"], "Input file mismatch")
    rows = file(".controls.jsonl")
    require(sha256_file(rows) == cache["controls_file_sha256"], "Controls file mismatch")
    controls = [json.loads(line) for line in rows.read_text().splitlines()]
    require(sha256_json(controls) == key["controls_sha256"], "Invalid controls")
    base = controls[0]
    window = [i for i, row in enumerate(controls) if row["cfg_scales"] != base["cfg_scales"]]
    start, stop = (window[0], window[-1] + 1) if window else (0, 0)
    spec = {k: base[k] for k in ("role", "temperature", "top_k", "dad_alpha", "style_rvq_levels")}
    spec.update(
        num_frames=key["num_frames"],
        baseline_cfg=base["cfg_scales"],
        window_start_step=start,
        window_end_step=stop,
        window_audio_cfg=controls[start]["cfg_scales"]["audio"],
    )
    require(
        compile_performance_schedule(spec)["controls_sha256"] == key["controls_sha256"],
        "Saved schedule is outside this pilot's supported controls",
    )
    job = dict(
        schema=SCHEMA,
        reference_sha256=sha256_file(sidecar),
        runtime={k: key[k] for k in (*ASSETS, "mlxfn_name", "priming_policy")},
        input_sha256=key["guitar_tokens_sha256"],
        controls_sha256=key["controls_sha256"],
        style_codes=key["style_codes_k"],
        seed=key["seed"] if seed is None else seed,
        schedule=spec,
    )
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "input.npy").write_bytes(inp.read_bytes())
    (folder / "controls.jsonl").write_bytes(rows.read_bytes())
    atomic_write_json(folder / "job.json", job)
    load_job(folder, sha256_json(job))
    print(sha256_json(job))


def load_job(folder, expected):
    job = read(folder / "job.json")
    require(job["schema"] == SCHEMA and sha256_json(job) == expected, "Wrong job identity")
    schedule = compile_performance_schedule(job["schedule"])
    _, text, digest = build_controls_rows(schedule)
    require(
        digest == job["controls_sha256"]
        and (folder / "controls.jsonl").read_bytes() == text.encode(),
        "Controls do not match job",
    )
    tokens = np.load(folder / "input.npy", allow_pickle=False)
    require(
        tokens.shape == (schedule["num_frames"], 8)
        and tokens.dtype == np.int32
        and tokens.min() >= 0
        and tokens.max() < 1024
        and sha256_array(tokens) == job["input_sha256"],
        "Invalid input tokens",
    )
    require(
        len(job["style_codes"]) == schedule["style_rvq_levels"]
        and all(type(x) is int and 0 <= x < 1024 for x in job["style_codes"]),
        "Invalid style",
    )
    require(type(job["seed"]) is int and 0 <= job["seed"] < 2**32, "Invalid seed")
    name = job["runtime"]["mlxfn_name"]
    require(name and name not in (".", "..") and Path(name).name == name, "Invalid model name")
    return job, schedule, tokens


def run(folder, expected, home):
    job, schedule, tokens = load_job(folder, expected)
    import mlx.core as mx

    require(
        mx.default_device() == mx.gpu and platform.system() == "Linux", "Expected Linux MLX GPU"
    )
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    driver = OfflineMlxDriver(
        mlxfn_name=job["runtime"]["mlxfn_name"],
        magenta_home=home.resolve(),
        max_new_renders=1,
        budget_ledger_path=folder / "budget.jsonl",
    )
    digests = driver.runtime_digests()
    require(all(digests[k] == v for k, v in job["runtime"].items()), "Model or resource mismatch")
    out = folder / "result"
    # Atomic claim. A duplicate submission cannot start another render.
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    try:
        result = driver.render_take(
            guitar_tokens=tokens,
            style_codes_raw=job["style_codes"],
            schedule=schedule,
            seed=job["seed"],
            out_dir=out,
            take_stem="take",
            bypass_cache=True,
            reservation_id=expected,
        )
        receipt = dict(
            job_sha256=expected,
            gpu=gpu,
            mlx=version("mlx"),
            python=platform.python_version(),
            elapsed_sec=result["elapsed_sec"],
            wall_sec=round(time.monotonic() - start, 3),
            cache_hit=result["cached"],
            output_sha256={p: sha256_file(out / p) for p in OUTPUTS},
            runtime=digests,
        )
        atomic_write_json(out / "receipt.json", receipt)
        print(json.dumps(receipt))
    except BaseException as exc:
        atomic_write_json(out / "failure.json", dict(job_sha256=expected, error=str(exc)))
        raise


def compare(folder, expected, sidecar):
    job, schedule, tokens = load_job(folder, expected)
    require(sha256_file(sidecar) == job["reference_sha256"], "Wrong local reference")
    out = folder / "result"
    receipt = read(out / "receipt.json")
    require(receipt["job_sha256"] == expected and receipt["cache_hit"] is False, "Wrong receipt")
    require(
        receipt["output_sha256"] == {p: sha256_file(out / p) for p in OUTPUTS}, "Transfer failed"
    )
    other = read(out / "take.render_cache.json")
    key = other["cache_key_inputs"]
    expected_keys = dict(
        job["runtime"],
        seed=job["seed"],
        style_codes_k=job["style_codes"],
        style_rvq_levels=schedule["style_rvq_levels"],
        num_frames=schedule["num_frames"],
        controls_sha256=job["controls_sha256"],
        guitar_tokens_sha256=job["input_sha256"],
    )
    require(
        sha256_json(key) == other["cache_key_sha256"]
        and all(key[k] == v for k, v in expected_keys.items()),
        "Mismatched output key",
    )
    require(
        (out / "take.controls.jsonl").read_bytes() == (folder / "controls.jsonl").read_bytes()
        and np.array_equal(np.load(out / "take_input_tokens.npy", allow_pickle=False), tokens),
        "Worker used different inputs",
    )
    audio, codes = verify_output(reference(sidecar), read(sidecar))
    got, generated = verify_output(reference(out / "take.render_cache.json"), other)
    steps = np.flatnonzero((codes != generated).any(axis=1))
    samples = np.flatnonzero((audio != got).any(axis=1))
    return dict(
        job_sha256=expected,
        gpu=receipt["gpu"],
        render_seconds=receipt["elapsed_sec"],
        audio_seconds=len(audio) / 48000,
        reference_seed=read(sidecar)["cache_key_inputs"]["seed"],
        seed=job["seed"],
        identical_codes=not len(steps),
        identical_pcm=not len(samples),
        first_changed_step=int(steps[0]) if len(steps) else None,
        first_changed_sample=int(samples[0]) if len(samples) else None,
        equal_code_fraction=float((codes == generated).mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(required=True, dest="action")
    for action in ("pack", "check", "render", "compare"):
        sub = cmds.add_parser(action)
        sub.add_argument("folder", type=Path)
        if action in ("pack", "compare"):
            sub.add_argument("--reference", type=Path, required=True)
        if action == "pack":
            sub.add_argument("--seed", type=int)
        else:
            sub.add_argument("--digest", required=True)
        if action == "render":
            sub.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.reference, args.folder, args.seed)
    elif args.action == "render":
        run(args.folder, args.digest, args.assets)
    elif args.action == "compare":
        print(json.dumps(compare(args.folder, args.digest, args.reference), indent=2))
    else:
        load_job(args.folder, args.digest)
        print("verified", args.digest)


if __name__ == "__main__":
    main()
