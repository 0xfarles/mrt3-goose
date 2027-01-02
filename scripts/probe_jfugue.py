"""Local paired A2A check for the 120 BPM Guide Lab experiment. Run as a module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE as SR
from mrt3_goose.audio import rms_dbfs
from mrt3_goose.export.mlx_bench_core import FrontierMlxRunner, atomic_write_json
from scripts.jfugue_lab import SECTIONS
from scripts.probe_bed_vs_solo import MODELS_4, _scale_to_rms_db, _synth_electric_guitar_lead_pair


def inputs(track: Path) -> dict[str, np.ndarray]:
    """Four pad bars, one guide cycle, four extra pad bars. Same lead through release."""
    manifest = json.loads((track / "track.json").read_text())
    if manifest["bpm"] != 120 or manifest["beatsPerBar"] != 4:
        raise ValueError("Use the 120 BPM 4/4 guide for this fixed-time check")
    guide = {}
    for name in SECTIONS:
        x, sr = sf.read(track / f"{name}.wav", always_2d=True, dtype="float32")
        assert sr == SR and x.shape == (16 * SR, 2)
        guide[name] = x
    # Start and finish with a half-cycle of the same pad. This preserves chord phase.
    pad = guide["pad"]
    lead = _synth_electric_guitar_lead_pair("A", "Dorian", 120, 20, seed=900)[0]
    lead = _scale_to_rms_db(lead, -18)
    lead[-960:] *= np.linspace(1, 0, 960)[:, None]
    mixes = {}
    for name, section in guide.items():
        x = np.concatenate([pad[8 * SR :], section, pad[: 8 * SR]])
        x[: len(lead)] += lead
        assert np.isfinite(x).all() and np.max(np.abs(x)) < 0.98
        mixes[name] = x
        assert np.array_equal(x[: 8 * SR], mixes["pad"][: 8 * SR])
        assert np.array_equal(x[20 * SR :], mixes["pad"][20 * SR :])
    for name in ("pass", "reply"):
        assert np.array_equal(mixes[name][: 12 * SR], mixes["hats"][: 12 * SR])
    return mixes


def groove_inputs(track: Path) -> dict[str, np.ndarray]:
    """Hold guitar constant through the handoff, landing, fade and four-bar release."""
    manifest = json.loads((track / "track.json").read_text())
    if manifest["bpm"] != 120 or manifest["beatsPerBar"] != 4:
        raise ValueError("Expected the 120 BPM groove comparison")
    lead = _synth_electric_guitar_lead_pair("A", "Dorian", 120, 32, seed=900)[0]
    lead = _scale_to_rms_db(lead, -18)
    mixes = {}
    for name in ("pad", "stay", "step", "morph", "half"):
        x, sr = sf.read(track / f"{name}.wav", always_2d=True, dtype="float32")
        assert sr == SR and x.shape == (32 * SR, 2)
        x += lead
        assert np.isfinite(x).all() and np.max(np.abs(x)) < 0.98
        mixes[name] = x
        assert np.array_equal(x[24 * SR :], mixes["pad"][24 * SR :])
    assert np.array_equal(mixes["morph"][: 8 * SR], mixes["stay"][: 8 * SR])
    assert np.array_equal(mixes["step"][: 16 * SR], mixes["stay"][: 16 * SR])
    # Allow the last old hits to decay before testing destination equality.
    for name in ("morph", "step"):
        assert np.array_equal(mixes[name][17 * SR :], mixes["half"][17 * SR :])
    return mixes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groove", action="store_true", help="Use the half-time comparison")
    parser.add_argument("--track", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default=MODELS_4[1].mlxfn_name)
    parser.add_argument("--magenta-home", type=Path)
    parser.add_argument("--style", type=int, nargs=4, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(t < 0 or t >= 1024 for t in args.style):
        parser.error("Expected four raw MusicCoCa IDs in [0, 1023]")
    name = "jfugue_walk_v1" if args.groove else "jfugue_pass_v1"
    args.track = args.track or Path("data/eval/elevated_poc") / name
    args.out = args.out or Path("data/eval") / ("groove_pilot" if args.groove else "jfugue_pilot")
    mixes = groove_inputs(args.track) if args.groove else inputs(args.track)
    setup = {
        "track": str(args.track),
        "model": args.model,
        "style": args.style,
        "seeds": args.seeds,
        "guitar": "synthetic A Dorian, seed 900, -18 dBFS RMS "
        + ("0–32 s" if args.groove else "before fade, 0–20 s"),
        "input_dbfs": {k: round(float(rms_dbfs(v)), 4) for k, v in mixes.items()},
    }
    print(json.dumps(setup, indent=2), flush=True)
    if args.dry_run:
        return
    runner = FrontierMlxRunner(args.magenta_home)
    mrt = runner.get_system(args.model, 1.0)
    tokens = {k: runner.encode_guitar_tokens(k, v, mrt) for k, v in mixes.items()}
    assert np.array_equal(tokens["pad"], runner.encode_guitar_tokens("replay", mixes["pad"], mrt))
    spans = {}
    pairs = (
        [("stay", "pad", 0), ("step", "stay", 399), ("morph", "stay", 199), ("half", "stay", 0)]
        if args.groove
        else [("hats", "pad", 199), ("pass", "hats", 299), ("reply", "hats", 299)]
    )
    assert all(tok.shape == (799, 8) for tok in tokens.values())
    for name, ref, earliest in pairs:
        tok = tokens[name]
        delta = np.flatnonzero((tok != tokens[ref]).any(axis=1))
        assert delta.size > 0 and delta[0] >= earliest
        spans[f"{name} vs {ref}"] = delta[[0, -1]].tolist()
    if not args.groove:
        assert np.any(tokens["pass"] != tokens["reply"])
    print("Changed encoder frame spans", spans, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out / "setup.json", {**setup, "encoder_change_spans": spans})
    for seed in args.seeds:
        outputs = {}
        for name, tok in tokens.items():
            stem = args.out / f"{seed}_{name}"
            all_codes = args.out / f"{stem.name}_all.npy"
            wav, _, cached, seconds = runner.render_batch1(
                mlxfn_name=args.model,
                dad_alpha=1.0,
                guitar_tokens=tok,
                style=args.style,
                cfg_scales={"musiccoca": 1.4, "audio": 1.2, "role": 3.6},
                seed=seed,
                out_wav_path=stem.with_suffix(".wav"),
                out_q0_path=stem.with_suffix(".npy"),
                out_all_tokens_path=all_codes,
            )
            assert wav.shape == (799 * 1920, 2) and np.isfinite(wav).all()
            codes = np.load(all_codes)
            assert codes.shape == (799, 12)
            outputs[name] = codes
            for ref, other in outputs.items():
                changed = np.flatnonzero((tok != tokens[ref]).any(axis=1))
                prefix = changed[0] if changed.size else len(tok)
                assert np.array_equal(codes[:prefix], other[:prefix])
            print(stem, round(seconds, 2), "s", "cached" if cached else "rendered", flush=True)


if __name__ == "__main__":
    main()
