"""Build or audition local, synchronized JFugue → MIDI → FluidSynth guide loops.

Uses Maven for the Java API and mixer. FluidSynth renders MIDI offline. No device is
opened by 'build'. Only the standalone panel's Play button opens an output line.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, rms_dbfs, write_pcm_48k

ROOT = Path(__file__).resolve().parents[1]
POM = ROOT / "clients/java/guide-lab/pom.xml"
LANES = ("pad", "hats", "keys", "reply")
SECTIONS = {"pad": "Pad only", "hats": "Hats", "pass": "Pass", "reply": "Shifted reply"}


def java(action: str, bank: Path, *options: str) -> None:
    subprocess.run(
        [
            "mvn",
            "-q",
            "-ntp",
            "-f",
            str(POM),
            "compile",
            "exec:java",
            "-Dexec.mainClass=com.mrt3.guide.GuideLab",
            f"-Dguide.bank={bank.resolve()}",
            f"-Dguide.action={action}",
            *options,
        ],
        check=True,
    )


def settled_loop(source: Path, frames: int, target: float) -> np.ndarray:
    """Common second-pass cut, with a 20 ms crossfade into the first pass's tail."""
    with sf.SoundFile(source) as f:
        if f.channels != 2 or f.samplerate != TARGET_SAMPLE_RATE or len(f) < 2 * frames:
            raise ValueError(f"Expected two complete 48 kHz stereo passes in {source}")
        seam = round(0.020 * TARGET_SAMPLE_RATE)
        f.seek(frames - seam)
        pre = f.read(seam, dtype="float64")
        x = f.read(frames, dtype="float64")
    assert x.shape == (frames, 2) and np.isfinite(x).all()
    w = np.sin(np.linspace(0, np.pi / 2, seam))[:, None] ** 2
    x[-seam:] += w * (pre - x[-seam:])
    rms = rms_dbfs(x)
    if rms < -90:
        raise ValueError(f"Silent SoundFont lane {source}")
    x *= 10 ** ((target - rms) / 20)
    if not np.isfinite(x).all() or np.max(np.abs(x)) >= 0.98:
        raise ValueError(f"Insufficient headroom in {source}. Lower the requested RMS.")
    return x


def render_midi(args: argparse.Namespace, midi: Path, raw: Path) -> None:
    subprocess.run(
        [
            args.fluidsynth,
            "-niq",
            "-f",
            os.devnull,
            "-R",
            "0",
            "-C",
            "0",
            "-r",
            str(TARGET_SAMPLE_RATE),
            "-T",
            "wav",
            "-O",
            "float",
            "-F",
            str(raw),
            str(args.bank.resolve()),
            str(midi),
        ],
        check=True,
    )


def prepare_bank(args: argparse.Namespace, bank: Path) -> int:
    java(
        "score",
        bank,
        f"-Dguide.bpm={args.bpm}",
        f"-Dguide.swing={args.swing}",
        f"-Dguide.motif={args.motif}",
    )
    score = json.loads((bank / "score.json").read_text())
    # Match the integer microseconds per quarter used in the Java MIDI tempo event.
    us = int(60_000_000 / args.bpm + 0.5)
    frames = round(score["bars"] * 4 * us * TARGET_SAMPLE_RATE / 1_000_000)
    score["frames"] = frames
    score["soundfont"] = args.bank.name
    score["levels_dbfs"] = {}
    peak_bound = np.zeros((frames, 2))
    piano_peak = np.zeros_like(peak_bound)
    for lane in LANES:
        raw = bank / (lane + ".render.wav")
        render_midi(args, bank / (lane + ".mid"), raw)
        x = settled_loop(raw, frames, args.pad_db if lane == "pad" else args.rhythm_db)
        if lane in ("keys", "reply"):
            np.maximum(piano_peak, np.abs(x), out=piano_peak)
        else:
            peak_bound += np.abs(x)
        write_pcm_48k(bank / (lane + ".wav"), x, subtype="PCM_16")
        score["levels_dbfs"][lane] = round(rms_dbfs(x), 3)
        raw.unlink()
    # During a mode change the gains slew independently. Bound both pad and hats at
    # full level and allow 2x trim shared between the two piano articulations.
    peak = np.max(peak_bound + 2 * piano_peak)
    if peak > 0.98:
        raise ValueError(f"Mix peak bound {peak:.3f}. Lower --rhythm-db or --pad-db.")
    (bank / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    return frames


def export_sections(bank: Path, track: Path, frames: int, name: str, bpm: int) -> None:
    java("bounce", bank)
    sections = []
    for i, (key, label) in enumerate(SECTIONS.items()):
        raw = bank / (key + ".pcm")
        x = np.fromfile(raw, dtype="<i2").reshape(-1, 2)
        assert x.shape == (frames, 2)
        filename = key + ".wav"
        write_pcm_48k(track / filename, x.astype(np.float32) / 32768, subtype="PCM_16")
        actual, sr = sf.read(track / filename, dtype="int16", always_2d=True)
        assert sr == TARGET_SAMPLE_RATE and np.array_equal(actual, x)
        raw.unlink()
        sections.append(
            {
                "id": chr(65 + i),
                "name": label,
                "bars": 8,
                "stems": {"bed": filename},
                "chords": [
                    dict(bar=2 * k, beat=0, beats=8, symbol=s)
                    for k, s in enumerate(("Am7", "D9") * 2)
                ],
            }
        )
    manifest = {
        "schemaVersion": 1,
        "id": name,
        "title": "JFugue • Pass the accent · " + name,
        "source": "Guide Lab",
        "key": "A",
        "mode": "Dorian",
        "bpm": bpm,
        "beatsPerBar": 4,
        "tags": ["jfugue", "guide", "experiment"],
        "defaultStemMix": "keys_only",
        "sections": sections,
        "notes": "Pad → hats → piano. Pass keeps the rhythm. Shifted reply delays it by an "
        "eighth within the bar. All end on two bars of pad alone.",
    }
    (track / "track.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("build", "play"))
    p.add_argument("--name", default="jfugue_pass_v1", help="Unique local bank and Studio track ID")
    p.add_argument("--bank-root", type=Path, default=ROOT / "data/eval/jfugue")
    p.add_argument("--studio-root", type=Path, default=ROOT / "data/eval/elevated_poc")
    p.add_argument("--bank", type=Path, help="Existing local General MIDI SoundFont (.sf2)")
    p.add_argument("--fluidsynth", default="fluidsynth")
    p.add_argument("--bpm", type=int, default=120)
    p.add_argument("--swing", type=float, default=0.58, help="Eighth placement (0.5 to 2/3)")
    p.add_argument(
        "--motif", default="X..x..X...x..x..", help="16 cells, X strong, x light, . rest"
    )
    p.add_argument("--pad-db", type=float, default=-24)
    p.add_argument("--rhythm-db", type=float, default=-36)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        p.error("--name must be a simple track ID")
    bank = (args.bank_root / args.name).resolve()
    track = (args.studio_root / args.name).resolve()
    if args.command == "play":
        if not all((bank / (lane + ".wav")).is_file() for lane in LANES):
            p.error(f"Build this bank first: {bank}")
        if not args.dry_run:
            java("play", bank)
        return
    if not (60 <= args.bpm <= 180 and 0.5 <= args.swing <= 2 / 3):
        p.error("Expected 60–180 BPM and swing 0.5–0.6666666666666666")
    if not re.fullmatch(r"[Xx.]{16}", args.motif) or args.motif == "." * 16:
        p.error("Expected 16 motif cells with at least one x or X")
    if not all(-70 <= level <= 0 for level in (args.pad_db, args.rhythm_db)):
        p.error("Invalid dBFS level")
    print(f"{args.bpm} BPM · {args.swing:.1%} swing · {args.motif}\n{bank}\n{track}", flush=True)
    if args.dry_run:
        return
    if not args.bank or not args.bank.is_file():
        p.error("--bank must point at a local SoundFont")
    if bank == track or bank.exists() or track.exists():
        p.error("Choose a fresh --name. Existing banks and Studio bundles are preserved.")
    bank.parent.mkdir(parents=True, exist_ok=True)
    track.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=bank.parent) as b,
        tempfile.TemporaryDirectory(dir=track.parent) as t,
    ):
        work = Path(b) / "bank"
        bundle = Path(t) / "bundle"
        bundle.mkdir()
        frames = prepare_bank(args, work)
        export_sections(work, bundle, frames, args.name, args.bpm)
        work.rename(bank)
        bundle.rename(track)
    print(f"Verified {len(SECTIONS)} sections × {frames} frames at 48 kHz stereo.")


if __name__ == "__main__":
    main()
