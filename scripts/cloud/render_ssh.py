"""One supervised MLX/CUDA proof over SSH. Default to a local, read-only preview."""

from __future__ import annotations

import argparse
import hashlib
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from render_job import OUTPUTS, compare, load_job, read, require

from mrt3_goose.experiments.schema import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = "third_party/magenta-realtime"
INPUTS = ["controls.jsonl", "input.npy", "job.json"]
# Imports through export/__init__.py pull in parts of train/ even during offline inference.
MODULES = """
__init__ audio config experiments/__init__ experiments/catalog experiments/fingerprint
experiments/lufs experiments/mlx_driver experiments/schema export/__init__ export/batch_eval
export/demo_page export/following_metrics export/merge_export export/mlx_bench_core
export/musiccoca_gates tokenize/__init__ tokenize/alignment tokenize/codecs tokenize/sharder
train/__init__ train/dataset train/forward train/loop train/lora
""".split()


def sources():
    paths = [
        "pyproject.toml",
        "uv.lock",
        "scripts/cloud/bootstrap_render.sh",
        "scripts/cloud/render_job.py",
    ]
    paths.extend(f"src/mrt3_goose/{module}.py" for module in MODULES)
    upstream = ROOT / UPSTREAM
    rev = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    tracked = subprocess.check_output(
        [
            "git",
            "-C",
            str(upstream),
            "ls-tree",
            "-r",
            "--name-only",
            rev,
            "magenta_rt",
            "pyproject.toml",
            "README.md",
            "LICENSE",
        ],
        text=True,
    ).splitlines()
    subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", rev, "--", *tracked], check=True)
    paths.extend(
        f"{UPSTREAM}/{p}"
        for p in tracked
        if p.endswith(".py")
        or p in ("pyproject.toml", "README.md", "LICENSE", "magenta_rt/data/example_prompt_set.csv")
    )
    return paths, rev


def assets(job):
    spec = job["runtime"]
    name = spec["mlxfn_name"]
    paths = {}
    for group, subdir, allowed in [
        ("model_files_sha256", f"models/{name}", {f"{name}.mlxfn", f"{name}_state.safetensors"}),
        (
            "spectrostream_files_sha256",
            "resources/spectrostream",
            {"spectrostream_encoder_step.mlxfn", "spectrostream_encoder_step_state.safetensors"},
        ),
        (
            "musiccoca_files_sha256",
            "resources/musiccoca",
            {
                "audio_preprocessor.tflite",
                "music_encoder.tflite",
                "pretrained_vector_quantizer.tflite",
            },
        ),
    ]:
        require(set(spec[group]) == allowed, "Unexpected assets for pilot")
        paths.update({f"{subdir}/{file}": digest for file, digest in spec[group].items()})
    return paths


def manifest(root, files):
    hashes = {}
    for name in sorted(files):
        path = root / name
        require(path.resolve() == root.resolve() / name and path.is_file(), "Invalid file " + name)
        hashes[name] = sha256_file(path)
    return hashes


def validate_target(host, port, workspace):
    require(
        re.fullmatch(r"(?:[A-Za-z0-9_]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*", host) and 0 < port < 65536,
        "Use an SSH alias or user@host and a valid port",
    )
    require(re.fullmatch(r"/workspace/mrt3-[A-Za-z0-9_-]+", workspace), "Use /workspace/mrt3-NAME")


def source_manifest():
    paths, rev = sources()
    hashes = manifest(ROOT, paths)
    proof = "".join(f"{h}  {n}\n" for n, h in hashes.items())
    return paths, rev, proof


def attempt_path(root, digest, attempt):
    require(re.fullmatch(r"[a-f0-9]{64}", digest), "Invalid digest")
    if attempt is None:
        return f"{root}/jobs/{digest}"
    require(re.fullmatch("[a-z0-9_-]{1,32}", attempt), "Invalid attempt")
    return f"{root}/jobs/{digest}-{attempt}"


def launch_command(root, digest, source_hash, attempt=None):
    # mkdir is the exclusive claim. A lost SSH reply never permits a second launch.
    remote = attempt_path(root, digest, attempt)
    worker = (
        f".venv/bin/python -Bu scripts/cloud/render_job.py render {remote} "
        f"--assets {root}/assets --digest {digest}"
    )
    return (
        f"cd {root}/code; echo '{source_hash}  source.sha256' | sha256sum --check --quiet -; "
        f"sha256sum --check --quiet source.sha256; "
        f"if mkdir {remote}/claimed; then "
        f"nohup timeout -k 10 180 {worker} >{remote}/worker.log 2>&1 </dev/null & "
        'echo "started $!"; '
        f'elif test -d {remote}/claimed; then echo "already claimed, check status"; '
        "else exit 1; fi"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["bootstrap", "assets", "submit", "status", "fetch"])
    parser.add_argument("job", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument(
        "--attempt", help="Separate, explicitly budgeted repeat. Keep stable on retries."
    )
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.workspace
    validate_target(args.host, args.port, root)
    job, _, _ = load_job(args.job, args.digest)
    remote = attempt_path(root, args.digest, args.attempt)
    ssh = [
        "ssh",
        "-p",
        str(args.port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=12",
    ]
    if args.known_hosts:
        ssh += ["-o", f"UserKnownHostsFile={args.known_hosts.resolve()}"]

    def call(*cmd):
        if not args.execute:
            print("Preview", shlex.join(cmd))
            return
        subprocess.run(cmd, check=True)

    def shell(command):
        call(*ssh, args.host, "umask 077; set -eu; " + command)

    def copy(src, dst, names):
        with tempfile.NamedTemporaryFile(mode="w") as listing:
            listing.write("".join(n + "\n" for n in names))
            listing.flush()
            print("Transfer", len(names), "files", *names, sep="\n")
            call(
                "rsync",
                "-rt",
                "--partial",
                "--stats",
                "-e",
                shlex.join(ssh),
                "--files-from=" + listing.name,
                str(src) + "/",
                str(dst) + "/",
            )

    if args.action == "bootstrap":
        paths, rev, proof_text = source_manifest()
        print("Upstream", rev)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            for name in paths:
                (stage / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, stage / name)
            proof = stage / "source.sha256"
            proof.write_text(proof_text)
            print("Source manifest", sha256_file(proof))
            shell(f"mkdir {root} && mkdir {root}/code {root}/assets {root}/jobs")
            copy(stage, f"{args.host}:{root}/code", [*paths, "source.sha256"])
            shell(
                f"cd {root}/code && sha256sum -c --quiet source.sha256 && "
                "timeout 420 bash scripts/cloud/bootstrap_render.sh --install"
            )
    elif args.action == "assets":
        require(args.assets is not None, "Provide --assets MAGENTA_HOME")
        files = assets(job)
        require(manifest(args.assets, files) == files, "Local asset mismatch")
        print("Total asset bytes", sum((args.assets / n).stat().st_size for n in files))
        copy(args.assets, f"{args.host}:{root}/assets", list(files))
    elif args.action == "submit":
        copy(args.job, f"{args.host}:{remote}", INPUTS)
        _, _, proof_text = source_manifest()
        snapshot = hashlib.sha256(proof_text.encode()).hexdigest()
        shell(launch_command(root, args.digest, snapshot, args.attempt))
    elif args.action == "status":
        shell(
            f"cd {remote}; if test -f result/receipt.json; then cat result/receipt.json; "
            "else tail -c 3000 worker.log; fi"
        )
    elif args.action == "fetch":
        require(args.reference is not None, "Provide --reference LOCAL_SIDECAR")
        require(
            not (args.job / "result").exists(), "Result already exists, use render_job.py compare"
        )
        with tempfile.TemporaryDirectory(dir=args.job) as tmp:
            stage = Path(tmp)
            for filename in INPUTS:
                shutil.copyfile(args.job / filename, stage / filename)
            (stage / "result").mkdir()
            copy(f"{args.host}:{remote}/result", stage / "result", [*OUTPUTS, "receipt.json"])
            if args.execute:
                result = compare(stage, args.digest, args.reference)
                receipt = read(stage / "result/receipt.json")
                result["identical_wav_file"] = (
                    sha256_file(stage / "result/take.wav")
                    == read(args.reference)["wav_file_sha256"]
                )
                result["worker_wall_sec"] = receipt["wall_sec"]
                result["mlx"] = receipt["mlx"]
                result["attempt"] = args.attempt or "original"
                (stage / "result").rename(args.job / "result")
                atomic_write_json(args.job / "comparison.json", result)
                print(result)


if __name__ == "__main__":
    main()
