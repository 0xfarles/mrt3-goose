"""Prepare a local SoundFont kit and play the live, tempo-variable groove editor."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE as SR
from mrt3_goose.audio import rms_dbfs, write_pcm_48k
from scripts.jfugue_lab import ROOT, java, render_midi

VOICES = ("common", "am7", "d9", "hat", "snare", "kick")


def voice(x: np.ndarray, i: int) -> np.ndarray:
    """Four-second stereo buffers. Loop held notes and retain each drum's attack."""
    if x.shape != (10 * SR, 2) or not np.isfinite(x).all():
        raise ValueError("Expected ten seconds of stereo samples per voice")
    if i < 3:
        # Wrap the tail into the material just before the loop starts, preserving pitch.
        sample = x[3 * SR : 7 * SR].copy()
        w = np.sin(np.linspace(0, np.pi / 2, SR))[:, None] ** 2
        sample[-SR:] += w * (x[2 * SR : 3 * SR] - sample[-SR:])
        if rms_dbfs(sample) < -85:
            raise ValueError("The chosen pad does not sustain")
        sample *= 10 ** ((-27 - rms_dbfs(sample)) / 20)
        cap = 0.21 / np.max(np.abs(sample))
    else:
        sample = np.zeros((4 * SR, 2))
        length = int(0.4 * SR)
        sample[:length] = x[:length]
        sample[length - 960 : length] *= np.linspace(1, 0, 960)[:, None]
        if rms_dbfs(sample[:length]) < -85:
            raise ValueError("Missing drum hit")
        # At <=180 BPM and <=2/3 swing, successive hits are >=55 ms apart.
        # At most one hit per voice can contribute to each 50 ms portion of its tail.
        envelope = np.max(np.abs(sample[:length]).reshape(8, -1), axis=1)
        cap = 0.18 / envelope.sum()
        sample *= cap
        return sample
    return sample * min(1.0, cap)


def build(args: argparse.Namespace, directory: Path) -> None:
    java("kit", directory)
    raw = directory / "kit.render.wav"
    render_midi(args, directory / "kit.mid", raw)
    levels = {}
    with sf.SoundFile(raw) as audio:
        if audio.samplerate != SR or audio.channels != 2 or len(audio) < 60 * SR:
            raise ValueError("Expected 60 seconds of 48 kHz stereo")
        for i, key in enumerate(VOICES):
            sample = voice(audio.read(10 * SR), i)
            assert sample.shape == (4 * SR, 2)
            levels[key] = round(float(rms_dbfs(sample)), 3)
            write_pcm_48k(directory / (key + ".wav"), sample, subtype="PCM_16")
    raw.unlink()
    (directory / "kit.json").write_text(
        json.dumps({"soundfont": args.bank.name, "buffer_dbfs": levels}, indent=2) + "\n"
    )


def demo(kit: Path, dest: Path) -> None:
    sections = []
    items = {
        "stay": "Stay tight",
        "step": "Step to half-time",
        "morph": "Morph to half-time",
        "half": "Stay half-time",
        "pad": "Pad only",
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "track"
        java("demo", kit, f"-Dguide.output={out}")
        for i, (key, label) in enumerate(items.items()):
            raw = out / (key + ".pcm")
            pcm = np.fromfile(raw, dtype="<i2").reshape(-1, 2)
            assert pcm.shape == (32 * SR, 2)
            file = out / (key + ".wav")
            write_pcm_48k(file, pcm.astype(np.float32) / 32768, subtype="PCM_16")
            check, rate = sf.read(file, dtype="int16", always_2d=True)
            assert rate == SR and np.array_equal(pcm, check)
            raw.unlink()
            sections.append(
                {
                    "id": chr(65 + i),
                    "name": label,
                    "bars": 16,
                    "stems": {"bed": file.name},
                    "chords": [
                        dict(bar=k * 2, beat=0, beats=8, symbol=s)
                        for k, s in enumerate(("Am7", "D9") * 4)
                    ],
                }
            )
        manifest = {
            "schemaVersion": 1,
            "id": dest.name,
            "title": "JFugue • Walk to half-time",
            "source": "Guide Lab",
            "bpm": 120,
            "beatsPerBar": 4,
            "key": "A",
            "mode": "Dorian",
            "tags": ["jfugue", "groove", "experiment"],
            "defaultStemMix": "keys_only",
            "notes": "Tight to half-time over bars 5–8. Drums fade in bars 11–12.",
            "sections": sections,
        }
        (out / "track.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        out.rename(dest)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "play", "demo"])
    p.add_argument("--kit", type=Path, default=ROOT / "data/eval/jfugue/groove_v1")
    p.add_argument(
        "--studio-track", type=Path, default=ROOT / "data/eval/elevated_poc/jfugue_walk_v1"
    )
    p.add_argument("--bank", type=Path)
    p.add_argument("--bpm", type=float, default=120, help="Starting BPM for play (60–180)")
    p.add_argument("--fluidsynth", default="fluidsynth")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 60 <= args.bpm <= 180 or (args.action != "play" and args.bpm != 120):
        p.error("Use --bpm 60–180 for play only. The paired demo is fixed at 120 BPM.")
    directory = args.kit.resolve()
    print(args.action, directory, flush=True)
    if args.dry_run:
        return
    if args.action == "build":
        if not args.bank or not args.bank.is_file():
            p.error("Provide a local .sf2 via --bank")
        if directory.exists():
            p.error("Choose a new --kit path. Existing kits are preserved.")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            build(args, Path(tmp) / "kit")
            (Path(tmp) / "kit").rename(directory)
        return
    if not all((directory / (v + ".wav")).is_file() for v in VOICES):
        p.error("Build the kit first")
    if args.action == "demo":
        if args.studio_track.exists():
            p.error("Choose an unused --studio-track directory")
        demo(directory, args.studio_track.resolve())
    else:
        java("groove", directory, f"-Dguide.bpm={args.bpm}")


if __name__ == "__main__":
    main()
