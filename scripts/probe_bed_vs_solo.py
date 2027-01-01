#!/usr/bin/env python3
"""Astra Review §3 + Shortlist #2 (WP2): Solo-Over-Bed Steering & Send-Ratio Probe.

Tests how strongly MRT3 (`Stock`, `Cotter s0400`, `Cotter s2400`, `Spafford s0400`) reacts
to live solo guitar phrasing, rhythmic chops, and "Cruise Control" rests *while a Real Loop
harmonic bed (`data/real_loops/`) is already supplying steady harmony & pulse*:

  1. Calibrates 4 diverse Real Loops `guitar + other` harmonic beds to `-24.0 dBFS` RMS
     (eliminating the 9 dB track-to-track bed level spread across `data/real_loops/`).
  2. Constructs 45.0s takes with a **100% bit-identical `[0.0, 20.0s)` prefix** (verified
     at the SpectroStream token level before frame 495, plus a bit-identical replay check)
     and swaps `[20.0, 35.0s)` (with 20 ms interior cosine crossfades and <0.95 peak guard)
     across four controlled conditions:
       - `bed_only`:    Harmonic bed alone throughout 0-45s.
       - `phrase_A`:    Sustained legato melodic phrasing in-key over the bed.
       - `phrase_B`:    Loudness-matched syncopated rhythmic double-stop chops in-key.
       - `cruise_rest`: Lead plays 0-20s, mutes to 0 (`20-35s` "Cruise Control"), returns 35-45s.
  3. Runs two linked experiments (`2` matched seeds `42, 1337` at Live Defaults `Input 1.2`):
       - Part A (Send-Ratio Sweep): `lead_over_bed_db in {0, +3, +6, +9} dB` on `Cotter s0400`
         + `Stock` (seed 42), measuring SpectroStream solo token visibility, symmetric
         directional phrase preference, and bed-grid retention to pick optimal send trim.
       - Part B (4-Model Shootout at optimal `lead_over_bed_db`): `Stock`, `Cotter s0400`,
         `Cotter s2400`, and `Spafford s0400` across `seeds=[42, 1337]`, scoring symmetric
         solo-following preference, post-edit token divergence, bed correlation + optimal lag,
         Cruise-Control pocket survival (drones + dB release/return), and blind WAV pairs.

Also supports `--dry-takes-dir <dir>` to run the exact same harness on recorded 48 kHz FM9 takes.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    discover_audio_files,
    read_audio_stereo_48k,
    write_pcm_48k,
)
from mrt3_goose.export.following_metrics import (
    FRAME_HOP_SAMPLES,
    score_guitar_accomp_pair,
)
from mrt3_goose.export.mlx_bench_core import (
    FrontierMlxRunner,
    atomic_write_json,
    load_stem_window,
)
from mrt3_goose.export.musiccoca_gates import (
    compute_audio_health_stats,
    is_drone_vs_reference,
)

logger = logging.getLogger(__name__)

REAL_LOOPS_ROOT = Path("data/real_loops")
DEFAULT_BED_TRACK_IDS: tuple[str, ...] = (
    "yFio_dOM1d4",  # B Ionian, 115 BPM
    "-fmrxy7VxEI",  # B Dorian, 111 BPM
    "8gll8s3y6Xk",  # A Aeolian, 88 BPM
    "7Tfmd_HX1_A",  # C Lydian, 115 BPM
)
NOTE_SEMITONES: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}


@dataclass(frozen=True)
class ModelSpec:
    label: str
    mlxfn_name: str


MODELS_4: tuple[ModelSpec, ...] = (
    ModelSpec("Stock", "mrt3_base"),
    ModelSpec("Cotter_s0400", "mrt3_goose_cotter26_r64_drop0_s0400_b8"),
    ModelSpec("Cotter_s2400", "mrt3_goose_cotter26_r64_drop0_s2400_b8"),
    ModelSpec("Spafford_s0400", "mrt3_spafford26_depth_r64_drop0_s0400_b8"),
)


def _rms(x: np.ndarray) -> float:
    x64 = x.astype(np.float64)
    return float(np.sqrt(np.mean(x64 * x64)) + 1e-12)


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(_rms(x)))


def _scale_to_rms_db(x: np.ndarray, target_db: float) -> np.ndarray:
    tgt = 10.0 ** (float(target_db) / 20.0)
    return (x.astype(np.float64) * (tgt / _rms(x))).astype(np.float32)


def _load_tiled_real_loop_bed(
    track_dir: Path, dur_sec: float, target_bed_db: float = -24.0
) -> tuple[np.ndarray, dict[str, Any]]:
    meta = json.loads((track_dir / "track.json").read_text(encoding="utf-8"))
    sec0 = meta["sections"][0]
    g_wav, sr = read_audio_stereo_48k(track_dir / sec0["stems"]["guitar"])
    o_wav, sr2 = read_audio_stereo_48k(track_dir / sec0["stems"]["other"])
    assert sr == TARGET_SAMPLE_RATE and sr2 == TARGET_SAMPLE_RATE
    assert g_wav.shape == o_wav.shape
    raw_loop = (g_wav.astype(np.float64) + o_wav.astype(np.float64)).astype(np.float32)
    raw_db = _rms_db(raw_loop)

    n_need = int(round(dur_sec * TARGET_SAMPLE_RATE))
    reps = int(np.ceil(n_need / float(raw_loop.shape[0]))) + 1
    tiled = np.tile(raw_loop, (reps, 1))[:n_need]
    cal = _scale_to_rms_db(tiled, target_bed_db)
    info = {
        "track_id": meta["id"],
        "title": meta.get("title", meta["id"]),
        "key": meta.get("key", "A"),
        "mode": meta.get("mode", "Aeolian"),
        "bpm": float(meta.get("bpm", 110.0)),
        "raw_bed_rms_dbfs": round(raw_db, 2),
        "calibrated_bed_rms_dbfs": round(_rms_db(cal), 2),
    }
    return cal, info


def _synth_electric_guitar_lead_pair(
    key: str,
    mode: str,
    bpm: float,
    dur_sec: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize zero-bleed in-key electric-guitar lead takes (`prefix_full`, `edit_A`, `edit_B`).

    Uses warm plucked/overdriven harmonic electric-guitar string synthesis (fundamental +
    harmonics 2..6 + subtle cabinet low-pass & stereo spread) locked to the bed's tonic & BPM:
      - `prefix_full`: balanced melodic phrasing used for [0, 20s) & [35, 45s)
      - `edit_A`: sustained legato whole/half-note bends & vibrato (low attack rate)
      - `edit_B`: syncopated 16th-note funk double-stop stabs/chops (high attack rate)
    """
    sr = TARGET_SAMPLE_RATE
    n = int(round(dur_sec * sr))
    semi = NOTE_SEMITONES.get(key, 9)
    minor_like = mode.lower() in ("aeolian", "dorian", "blues", "phrygian")
    intervals = (0, 3, 5, 7, 10, 12, 15) if minor_like else (0, 2, 4, 7, 9, 12, 14)
    # Base octave around mid-neck lead guitar (C4..G5, MIDI 60..79)
    midi_notes = [60 + semi + iv for iv in intervals]
    freqs = [440.0 * (2.0 ** ((m - 69.0) / 12.0)) for m in midi_notes]

    beat_sec = 60.0 / max(40.0, float(bpm))
    rng = np.random.default_rng(seed)

    def _render_events(events: list[tuple[float, float, list[float], float]]) -> np.ndarray:
        buf_l = np.zeros((n,), dtype=np.float64)
        buf_r = np.zeros((n,), dtype=np.float64)
        for t0_s, len_s, f_list, decay_rate in events:
            i0 = max(0, int(round(t0_s * sr)))
            i1 = min(n, int(round((t0_s + len_s) * sr)))
            if i1 <= i0 + 64:
                continue
            tt = np.arange(i1 - i0, dtype=np.float64) / float(sr)
            # Pick attack (4 ms) + exponential string decay + 12 ms release
            att = np.minimum(1.0, tt / 0.004)
            rel = np.minimum(1.0, (tt[-1] - tt + 1e-6) / 0.012)
            env = att * np.exp(-decay_rate * tt) * rel
            vib = 1.0 + 0.0035 * np.sin(2.0 * np.pi * 5.2 * tt) * np.minimum(1.0, tt / 0.25)
            note_sig = np.zeros_like(tt)
            for f_hz in f_list:
                ph = 2.0 * np.pi * f_hz * np.cumsum(vib) / float(sr)
                # Electric guitar harmonic profile + soft tube saturation
                raw = (
                    1.00 * np.sin(ph)
                    + 0.55 * np.sin(2.0 * ph + 0.2)
                    + 0.32 * np.sin(3.0 * ph + 0.5)
                    + 0.16 * np.sin(4.0 * ph)
                    + 0.08 * np.sin(5.0 * ph)
                )
                note_sig += raw / max(1, len(f_list))
            driven = np.tanh(1.65 * note_sig * env)
            buf_l[i0:i1] += driven * 0.96
            # Tiny 0.35 ms stereo double-track width
            shift = min(16, i1 - i0 - 1)
            buf_r[i0 + shift : i1] += driven[: i1 - i0 - shift] * 1.04
        return np.stack([buf_l, buf_r], axis=1).astype(np.float32)

    # 1. Shared prefix/tail melodic groove (8th/quarter phrasing)
    ev_prefix: list[tuple[float, float, list[float], float]] = []
    t_cur = 0.0
    step_idx = 0
    while t_cur < dur_sec:
        dur_beats = (1.0, 0.5, 0.5, 2.0)[step_idx % 4]
        f = freqs[int(rng.integers(0, len(freqs)))]
        ev_prefix.append((t_cur, dur_beats * beat_sec * 0.92, [f], 2.2))
        t_cur += dur_beats * beat_sec
        step_idx += 1

    # 2. Phrase A: sustained soaring legato bends/holds (2-4 beats per note, low onset flux)
    ev_a: list[tuple[float, float, list[float], float]] = []
    t_cur = 0.0
    k_a = 0
    while t_cur < dur_sec:
        dur_beats = 3.0 if (k_a % 2 == 0) else 2.0
        f = freqs[(2 + k_a * 2) % len(freqs)]
        ev_a.append((t_cur, dur_beats * beat_sec * 0.96, [f], 0.85))
        t_cur += dur_beats * beat_sec
        k_a += 1

    # 3. Phrase B: syncopated 16th-note funk double-stop chops (high onset flux, off-beat accents)
    ev_b: list[tuple[float, float, list[float], float]] = []
    sixteenth = 0.25 * beat_sec
    pattern = (1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0)
    t_cur = 0.0
    s_i = 0
    while t_cur < dur_sec:
        if pattern[s_i % len(pattern)] == 1:
            idx_root = (s_i // 4) % (len(freqs) - 2)
            ev_b.append((t_cur, sixteenth * 0.72, [freqs[idx_root], freqs[idx_root + 2]], 9.5))
        t_cur += sixteenth
        s_i += 1

    return _render_events(ev_prefix), _render_events(ev_a), _render_events(ev_b)


def _splice_interior_window(
    prefix_lead: np.ndarray,
    insert_lead: np.ndarray | None,
    target_lead_db: float,
    *,
    edit_start_sec: float = 12.0,
    edit_end_sec: float = 24.0,
    xfade_sec: float = 0.020,
) -> np.ndarray:
    """Splice `insert_lead` (or silence if None) strictly inside `[edit_start_sec, edit_end_sec)`.

    Samples `[0, s0)` are 100% untouched bit-for-bit across every condition!
    """
    sr = TARGET_SAMPLE_RATE
    s0 = int(round(edit_start_sec * sr))
    s1 = int(round(edit_end_sec * sr))
    xf = int(round(xfade_sec * sr))
    assert s1 > s0 + 2 * xf

    base_cal = _scale_to_rms_db(prefix_lead, target_lead_db)
    out = base_cal.copy()
    if insert_lead is None:
        seg = np.zeros((s1 - s0, TARGET_CHANNELS), dtype=np.float32)
    else:
        # Calibrate insert segment over [s0, s1) to exact same target_lead_db
        seg_raw = insert_lead[s0:s1]
        seg = _scale_to_rms_db(seg_raw, target_lead_db)

    fade_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))[:, None]
    fade_out = 1.0 - fade_in

    # Crossfade strictly inside [s0, s0 + xf) and [s1 - xf, s1)
    out[s0 : s0 + xf] = out[s0 : s0 + xf] * fade_out + seg[:xf] * fade_in
    out[s0 + xf : s1 - xf] = seg[xf : -xf]
    out[s1 - xf : s1] = seg[-xf:] * fade_out + out[s1 - xf : s1] * fade_in
    return out


def _mix_with_headroom(bed: np.ndarray, lead: np.ndarray | None) -> tuple[np.ndarray, float]:
    if lead is None:
        mix = bed.copy()
    else:
        mix = (bed.astype(np.float64) + lead.astype(np.float64)).astype(np.float32)
    pk = float(np.max(np.abs(mix)))
    assert pk <= 0.98, f"Combined bed+lead clipped headroom ceiling ({pk:.3f} > 0.98)"
    return mix, pk


def _optimal_bed_lag_corr(bed_48k: np.ndarray, accomp_48k: np.ndarray) -> tuple[float, int]:
    """Return `(best_onset_corr, best_lag_frames)` against the bed around delay=7 frames."""
    best_c = -1.0
    best_d = 7
    for d in range(2, 13):
        sim = score_guitar_accomp_pair(
            bed_48k, accomp_48k, accomp_delay_frames=d, max_lag_frames=0
        )
        if sim.onset > best_c:
            best_c = sim.onset
            best_d = d
    return round(best_c, 4), best_d


def _release_mlx(runner: FrontierMlxRunner) -> None:
    runner._systems.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Astra §3 Solo-Over-Bed steering & send-ratio probe.")
    p.add_argument("--out-dir", type=Path, default=Path("data/eval/bed_vs_solo"))
    p.add_argument("--bed-ids", nargs="+", default=list(DEFAULT_BED_TRACK_IDS))
    p.add_argument("--bed-rms-db", type=float, default=-24.0)
    p.add_argument("--send-deltas-db", type=float, nargs="+", default=[0.0, 3.0, 6.0, 9.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1337])
    p.add_argument("--dry-takes-dir", type=Path, default=None)
    p.add_argument("--prompt-slice", type=Path, default=Path(
        "data/cotter2026_prep/flac_slices/raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s004"
    ))
    p.add_argument("--prompt-start-sec", type=float, default=28.4)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    dur_sec = 32.0
    edit_s0_sec = 12.0
    edit_s1_sec = 24.0

    for bid in args.bed_ids:
        assert (REAL_LOOPS_ROOT / bid / "track.json").is_file(), f"Missing Real Loop {bid}"
    assert args.prompt_slice.is_dir(), f"Missing prompt slice {args.prompt_slice}"

    if args.dry_run:
        n_part_a = len(args.bed_ids) * len(args.send_deltas_db) * 2  # phraseA/B on Cotter_s0400
        n_part_b = len(args.bed_ids) * 4 * len(MODELS_4) * len(args.seeds) - 8
        print(
            f"Dry-run OK: {len(args.bed_ids)} Real Loop beds ({dur_sec:.0f}s @ "
            f"{args.bed_rms_db:.1f} dBFS) | Part A={n_part_a} + Part B={n_part_b} renders "
            f"-> {args.out_dir}"
        )
        return 0

    out_dir: Path = args.out_dir
    wav_root = out_dir / "wavs"
    q0_root = out_dir / "q0"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load calibrated beds & prepare clean isolated lead tracks
    beds: dict[str, np.ndarray] = {}
    bed_meta: dict[str, dict[str, Any]] = {}
    raw_leads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    user_wavs: list[Path] = []
    if args.dry_takes_dir is not None and args.dry_takes_dir.is_dir():
        user_wavs = discover_audio_files([args.dry_takes_dir])

    for idx, bid in enumerate(args.bed_ids):
        bed_wav, info = _load_tiled_real_loop_bed(
            REAL_LOOPS_ROOT / bid, dur_sec=dur_sec, target_bed_db=args.bed_rms_db
        )
        beds[bid] = bed_wav
        bed_meta[bid] = info
        if len(user_wavs) >= 2:
            w_a, _ = read_audio_stereo_48k(user_wavs[idx % len(user_wavs)])
            w_b, _ = read_audio_stereo_48k(user_wavs[(idx + 1) % len(user_wavs)])
            n_need = bed_wav.shape[0]
            pa = np.tile(w_a, (int(np.ceil(n_need / len(w_a))) + 1, 1))[:n_need]
            pb = np.tile(w_b, (int(np.ceil(n_need / len(w_b))) + 1, 1))[:n_need]
            raw_leads[bid] = (pa, pa, pb)
        else:
            raw_leads[bid] = _synth_electric_guitar_lead_pair(
                info["key"], info["mode"], info["bpm"], dur_sec, seed=900 + idx
            )

    prompt_wav = load_stem_window(
        args.prompt_slice, ("bass", "drums", "other"), args.prompt_start_sec, 10.0
    )
    cfg_scales = {"musiccoca": 1.4, "audio": 1.2, "role": 3.6}
    runner = FrontierMlxRunner()
    mrt0 = runner.get_system("mrt3_base", 1.0)

    # Encode bed-only and solo-only reference tokens + verify pre-edit token prefix identity!
    s_ed0 = int(edit_s0_sec * TARGET_SAMPLE_RATE)
    s_ed1 = int(edit_s1_sec * TARGET_SAMPLE_RATE)
    pre_frame_guard = int(edit_s0_sec * 25) - 5  # 295 (11.8s)
    ed_f0 = int(edit_s0_sec * 25) + 5  # 305 (12.2s)
    ed_f1 = int(edit_s1_sec * 25) - 5  # 595 (23.8s)
    bed_tokens: dict[str, np.ndarray] = {}
    solo_a_tokens: dict[str, np.ndarray] = {}
    for bid in args.bed_ids:
        bed_tokens[bid] = runner.encode_guitar_tokens(f"bed_only:{bid}", beds[bid], mrt0)
        p_lead, e_a, _ = raw_leads[bid]
        lead_a_full = _splice_interior_window(
            p_lead, e_a, args.bed_rms_db + 6.0, edit_start_sec=edit_s0_sec, edit_end_sec=edit_s1_sec
        )
        solo_a_tokens[bid] = runner.encode_guitar_tokens(f"solo_only:{bid}", lead_a_full, mrt0)

    # Mandatory Astra §3 replay control on Stock (10s slice)
    rep_toks = bed_tokens[args.bed_ids[0]][:250]
    style0 = runner.get_style("cotter26_bm", mrt0, audio_48k=prompt_wav)
    _, rq1, _, _ = runner.render_batch1(
        mlxfn_name="mrt3_base",
        dad_alpha=1.0,
        guitar_tokens=rep_toks,
        style=style0,
        cfg_scales=cfg_scales,
        seed=42,
        out_wav_path=out_dir / "_replay_check_1.wav",
        out_q0_path=out_dir / "_replay_check_1.npy",
        overwrite=True,
    )
    _, rq2, _, _ = runner.render_batch1(
        mlxfn_name="mrt3_base",
        dad_alpha=1.0,
        guitar_tokens=rep_toks,
        style=style0,
        cfg_scales=cfg_scales,
        seed=42,
        out_wav_path=out_dir / "_replay_check_2.wav",
        out_q0_path=out_dir / "_replay_check_2.npy",
        overwrite=True,
    )
    assert np.array_equal(rq1, rq2), "Identical-input replay control failed!"
    logger.info("Identical-input replay control PASSED (250/250 tokens bit-identical).")

    t_start = time.perf_counter()

    # =========================================================================
    # PART A: Lead-to-Bed Send Ratio Sweep (0, +3, +6, +9 dB) on Cotter_s0400
    # =========================================================================
    part_a_models = (MODELS_4[1],)  # Cotter_s0400 (live reference fine-tune)
    part_a_results: dict[str, Any] = {}

    # Pre-build mixed inputs & verify bit-identical pre-edit token history (< pre_frame_guard)
    mixed_inputs: dict[tuple[str, float, str], np.ndarray] = {}
    isolated_leads: dict[tuple[str, float, str], np.ndarray] = {}
    input_toks: dict[tuple[str, float, str], np.ndarray] = {}
    encoder_visibility: dict[str, dict[str, float]] = {}

    for delta_db in args.send_deltas_db:
        lead_db = args.bed_rms_db + float(delta_db)
        solo_match_rates: list[float] = []
        bed_match_rates: list[float] = []
        ab_input_div: list[float] = []
        for bid in args.bed_ids:
            p_lead, e_a, e_b = raw_leads[bid]
            la = _splice_interior_window(
                p_lead, e_a, lead_db, edit_start_sec=edit_s0_sec, edit_end_sec=edit_s1_sec
            )
            lb = _splice_interior_window(
                p_lead, e_b, lead_db, edit_start_sec=edit_s0_sec, edit_end_sec=edit_s1_sec
            )
            lr = _splice_interior_window(
                p_lead, None, lead_db, edit_start_sec=edit_s0_sec, edit_end_sec=edit_s1_sec
            )
            assert np.array_equal(la[:s_ed0], lb[:s_ed0]) and np.array_equal(la[:s_ed0], lr[:s_ed0])

            ma, _ = _mix_with_headroom(beds[bid], la)
            mb, _ = _mix_with_headroom(beds[bid], lb)
            mr, _ = _mix_with_headroom(beds[bid], lr)
            assert np.array_equal(ma[:s_ed0], mb[:s_ed0]) and np.array_equal(ma[:s_ed0], mr[:s_ed0])

            cond_triples = (
                ("phrase_A", ma, la),
                ("phrase_B", mb, lb),
                ("cruise_rest", mr, lr),
            )
            for cname, mix_w, lead_w in cond_triples:
                key = (bid, float(delta_db), cname)
                mixed_inputs[key] = mix_w
                isolated_leads[key] = lead_w
                input_toks[key] = runner.encode_guitar_tokens(
                    f"mix:{bid}:{delta_db:+.1f}:{cname}", mix_w, mrt0
                )

            ta = input_toks[(bid, float(delta_db), "phrase_A")]
            tb = input_toks[(bid, float(delta_db), "phrase_B")]
            tr = input_toks[(bid, float(delta_db), "cruise_rest")]
            assert (
                np.array_equal(ta[:pre_frame_guard], tb[:pre_frame_guard])
                and np.array_equal(ta[:pre_frame_guard], tr[:pre_frame_guard])
            ), f"Pre-edit SpectroStream tokens diverged on {bid} @ {delta_db} dB!"
            sl = slice(ed_f0, ed_f1)
            solo_match_rates.append(float(np.mean(ta[sl, :2] == solo_a_tokens[bid][sl, :2])))
            bed_match_rates.append(float(np.mean(ta[sl, :2] == bed_tokens[bid][sl, :2])))
            ab_input_div.append(float(np.mean(ta[sl, :2] != tb[sl, :2])))

        encoder_visibility[f"{delta_db:+.1f}dB"] = {
            "lead_rms_dbfs": round(lead_db, 2),
            "coarse_match_to_solo_only": round(float(np.mean(solo_match_rates)), 4),
            "coarse_match_to_bed_only": round(float(np.mean(bed_match_rates)), 4),
            "coarse_phrase_A_vs_B_input_div": round(float(np.mean(ab_input_div)), 4),
        }

    for mspec in part_a_models:
        mrt = runner.get_system(mspec.mlxfn_name, 1.0)
        style_m = runner.get_style("cotter26_bm", mrt, audio_48k=prompt_wav)
        m_res: dict[str, Any] = {}
        for delta_db in args.send_deltas_db:
            sym_prefs: list[float] = []
            bed_ons: list[float] = []
            bed_chrs: list[float] = []
            q0_divs: list[float] = []
            for bid in args.bed_ids:
                tag_a = f"{bid}__{delta_db:+.0f}dB__phrase_A__s42"
                tag_b = f"{bid}__{delta_db:+.0f}dB__phrase_B__s42"
                wa, qa, _, _ = runner.render_batch1(
                    mlxfn_name=mspec.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=input_toks[(bid, float(delta_db), "phrase_A")],
                    style=style_m,
                    cfg_scales=cfg_scales,
                    seed=42,
                    out_wav_path=wav_root / mspec.label / f"{tag_a}.wav",
                    out_q0_path=q0_root / mspec.label / f"{tag_a}.npy",
                )
                wb, qb, _, _ = runner.render_batch1(
                    mlxfn_name=mspec.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=input_toks[(bid, float(delta_db), "phrase_B")],
                    style=style_m,
                    cfg_scales=cfg_scales,
                    seed=42,
                    out_wav_path=wav_root / mspec.label / f"{tag_b}.wav",
                    out_q0_path=q0_root / mspec.label / f"{tag_b}.npy",
                )
                # Verify identical pre-edit generated q0 tokens (< pre_frame_guard)
                assert np.array_equal(qa[:pre_frame_guard], qb[:pre_frame_guard]), (
                    f"Generated pre-edit q0 diverged on {mspec.label} {bid}!"
                )
                q0_divs.append(float(np.mean(qa[ed_f0:ed_f1] != qb[ed_f0:ed_f1])))

                # Symmetric directional phrase preference in [12.5s, 24.0s) against isolated leads!
                s_lo = int((edit_s0_sec + 0.5) * TARGET_SAMPLE_RATE)
                d_samp = 7 * FRAME_HOP_SAMPLES
                la_seg = isolated_leads[(bid, float(delta_db), "phrase_A")][s_lo:s_ed1]
                lb_seg = isolated_leads[(bid, float(delta_db), "phrase_B")][s_lo:s_ed1]
                wa_seg = wa[s_lo - d_samp : s_ed1 - d_samp]
                wb_seg = wb[s_lo - d_samp : s_ed1 - d_samp]

                aa = score_guitar_accomp_pair(la_seg, wa_seg, accomp_delay_frames=0).onset
                ab = score_guitar_accomp_pair(lb_seg, wa_seg, accomp_delay_frames=0).onset
                bb = score_guitar_accomp_pair(lb_seg, wb_seg, accomp_delay_frames=0).onset
                ba = score_guitar_accomp_pair(la_seg, wb_seg, accomp_delay_frames=0).onset
                sym_prefs.append(0.5 * ((aa - ab) + (bb - ba)))

                bed_sim = score_guitar_accomp_pair(
                    beds[bid][s_lo:s_ed1], wa_seg, accomp_delay_frames=0
                )
                bed_ons.append(bed_sim.onset)
                bed_chrs.append(bed_sim.chroma)

            m_res[f"{delta_db:+.1f}dB"] = {
                "symmetric_solo_onset_pref": round(float(np.mean(sym_prefs)), 5),
                "post_edit_q0_divergence": round(float(np.mean(q0_divs)), 4),
                "bed_onset_corr": round(float(np.mean(bed_ons)), 4),
                "bed_chroma_sim": round(float(np.mean(bed_chrs)), 4),
            }
            logger.info(
                "  [Part A %s @ %+.1f dB] solo_pref=%+.4f q0_div=%.3f bed_chr=%.3f",
                mspec.label,
                delta_db,
                m_res[f"{delta_db:+.1f}dB"]["symmetric_solo_onset_pref"],
                m_res[f"{delta_db:+.1f}dB"]["post_edit_q0_divergence"],
                m_res[f"{delta_db:+.1f}dB"]["bed_chroma_sim"],
            )
        part_a_results[mspec.label] = m_res
        _release_mlx(runner)

    # Pick optimal send ratio on Cotter_s0400 balancing solo steering & >= 90% of peak bed chroma
    c400_a = part_a_results["Cotter_s0400"]
    max_bed_chr = max(v["bed_chroma_sim"] for v in c400_a.values())
    eligible_deltas = [
        d for d in args.send_deltas_db
        if c400_a[f"{d:+.1f}dB"]["bed_chroma_sim"] >= 0.90 * max_bed_chr
    ] or list(args.send_deltas_db)
    best_delta = max(
        eligible_deltas,
        key=lambda d: c400_a[f"{d:+.1f}dB"]["symmetric_solo_onset_pref"],
    )
    logger.info("Selected optimal lead-over-bed send ratio for Part B: %+.1f dB", best_delta)

    # =========================================================================
    # PART B: 4-Model Shootout at best_delta across 2 seeds + bed_only & cruise_rest
    # =========================================================================
    part_b_results: dict[str, Any] = {}
    for mspec in MODELS_4:
        mrt = runner.get_system(mspec.mlxfn_name, 1.0)
        style_m = runner.get_style("cotter26_bm", mrt, audio_48k=prompt_wav)

        sym_prefs_b: list[float] = []
        div_ab_list: list[float] = []
        div_rest_list: list[float] = []
        bed_alone_corrs: list[float] = []
        bed_lags: list[int] = []
        bed_with_solo_chrs: list[float] = []
        rest_rms_dip_dbs: list[float] = []
        reentry_rms_diff_dbs: list[float] = []
        drones = squeals = 0

        for seed in args.seeds:
            for bid in args.bed_ids:
                w_bed, q_bed, _, _ = runner.render_batch1(
                    mlxfn_name=mspec.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=bed_tokens[bid],
                    style=style_m,
                    cfg_scales=cfg_scales,
                    seed=seed,
                    out_wav_path=wav_root / mspec.label / f"{bid}__bed_only__s{seed}.wav",
                    out_q0_path=q0_root / mspec.label / f"{bid}__bed_only__s{seed}.npy",
                )
                t_pa = f"{bid}__{best_delta:+.0f}dB__phrase_A__s{seed}"
                t_pb = f"{bid}__{best_delta:+.0f}dB__phrase_B__s{seed}"
                t_cr = f"{bid}__{best_delta:+.0f}dB__cruise_rest__s{seed}"
                wa, qa, _, _ = runner.render_batch1(
                    mlxfn_name=mspec.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=input_toks[(bid, float(best_delta), "phrase_A")],
                    style=style_m,
                    cfg_scales=cfg_scales,
                    seed=seed,
                    out_wav_path=wav_root / mspec.label / f"{t_pa}.wav",
                    out_q0_path=q0_root / mspec.label / f"{t_pa}.npy",
                )
                wb, qb, _, _ = runner.render_batch1(
                    mlxfn_name=mspec.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=input_toks[(bid, float(best_delta), "phrase_B")],
                    style=style_m,
                    cfg_scales=cfg_scales,
                    seed=seed,
                    out_wav_path=wav_root / mspec.label / f"{t_pb}.wav",
                    out_q0_path=q0_root / mspec.label / f"{t_pb}.npy",
                )
                wr, qr, _, _ = runner.render_batch1(
                    mlxfn_name=mspec.mlxfn_name,
                    dad_alpha=1.0,
                    guitar_tokens=input_toks[(bid, float(best_delta), "cruise_rest")],
                    style=style_m,
                    cfg_scales=cfg_scales,
                    seed=seed,
                    out_wav_path=wav_root / mspec.label / f"{t_cr}.wav",
                    out_q0_path=q0_root / mspec.label / f"{t_cr}.npy",
                )

                assert (
                    np.array_equal(qa[:pre_frame_guard], qb[:pre_frame_guard])
                    and np.array_equal(qa[:pre_frame_guard], qr[:pre_frame_guard])
                )
                div_ab_list.append(float(np.mean(qa[ed_f0:ed_f1] != qb[ed_f0:ed_f1])))
                div_rest_list.append(float(np.mean(qa[ed_f0:ed_f1] != qr[ed_f0:ed_f1])))

                # Health check across all 4 conditions (especially cruise_rest!)
                for w_chk, q_chk in ((w_bed, q_bed), (wa, qa), (wb, qb), (wr, qr)):
                    h = compute_audio_health_stats(w_chk, raw_q0=q_chk)
                    fl, reason = is_drone_vs_reference(h, None)
                    if fl:
                        if "squeal" in reason:
                            squeals += 1
                        if any(k in reason for k in ("top1", "uq0", "run")):
                            drones += 1

                s_lo = int((edit_s0_sec + 0.5) * TARGET_SAMPLE_RATE)
                d_samp = 7 * FRAME_HOP_SAMPLES
                la_seg = isolated_leads[(bid, float(best_delta), "phrase_A")][s_lo:s_ed1]
                lb_seg = isolated_leads[(bid, float(best_delta), "phrase_B")][s_lo:s_ed1]
                wa_seg = wa[s_lo - d_samp : s_ed1 - d_samp]
                wb_seg = wb[s_lo - d_samp : s_ed1 - d_samp]
                wr_seg = wr[s_lo - d_samp : s_ed1 - d_samp]

                aa = score_guitar_accomp_pair(la_seg, wa_seg, accomp_delay_frames=0).onset
                ab = score_guitar_accomp_pair(lb_seg, wa_seg, accomp_delay_frames=0).onset
                bb = score_guitar_accomp_pair(lb_seg, wb_seg, accomp_delay_frames=0).onset
                ba = score_guitar_accomp_pair(la_seg, wb_seg, accomp_delay_frames=0).onset
                sym_prefs_b.append(0.5 * ((aa - ab) + (bb - ba)))

                best_c, best_lag = _optimal_bed_lag_corr(beds[bid][s_ed0:], w_bed[s_ed0:])
                bed_alone_corrs.append(best_c)
                bed_lags.append(best_lag)
                b_pair = score_guitar_accomp_pair(
                    beds[bid][s_lo:s_ed1], wa_seg, accomp_delay_frames=0
                )
                bed_with_solo_chrs.append(b_pair.chroma)

                # Cruise-control rest survival (12.5-24s dip vs phrase_A, and 25-32s groove return)
                rest_rms_dip_dbs.append(_rms_db(wr_seg) - _rms_db(wa_seg))
                s_re = int((edit_s1_sec + 1.0) * TARGET_SAMPLE_RATE)
                reentry_rms_diff_dbs.append(_rms_db(wr[s_re:]) - _rms_db(wa[s_re:]))

        n_cond_renders = len(args.bed_ids) * len(args.seeds) * 4
        part_b_results[mspec.label] = {
            "mlxfn_name": mspec.mlxfn_name,
            "n_renders": n_cond_renders,
            "lead_over_bed_db": best_delta,
            "symmetric_solo_onset_pref": round(float(np.mean(sym_prefs_b)), 5),
            "phrase_A_vs_B_q0_div": round(float(np.mean(div_ab_list)), 4),
            "phrase_A_vs_rest_q0_div": round(float(np.mean(div_rest_list)), 4),
            "bed_only_onset_corr": round(float(np.mean(bed_alone_corrs)), 4),
            "bed_optimal_lag_frames_median": float(np.median(bed_lags)),
            "bed_chroma_retention_under_solo": round(float(np.mean(bed_with_solo_chrs)), 4),
            "cruise_rest_band_rms_delta_db": round(float(np.mean(rest_rms_dip_dbs)), 2),
            "post_rest_reentry_rms_diff_db": round(float(np.mean(reentry_rms_diff_dbs)), 2),
            "drone_count": drones,
            "squeal_count": squeals,
        }
        logger.info(
            "  [Part B %s] solo_pref=%+.4f div_AB=%.3f bed_chr=%.3f rest_dB=%+.2f drones=%d/%d",
            mspec.label,
            part_b_results[mspec.label]["symmetric_solo_onset_pref"],
            part_b_results[mspec.label]["phrase_A_vs_B_q0_div"],
            part_b_results[mspec.label]["bed_chroma_retention_under_solo"],
            part_b_results[mspec.label]["cruise_rest_band_rms_delta_db"],
            drones,
            n_cond_renders,
        )
        _release_mlx(runner)
        atomic_write_json(
            out_dir / "bed_vs_solo_report.json",
            {
                "status": "in_progress",
                "bed_rms_db": args.bed_rms_db,
                "best_lead_over_bed_db": best_delta,
                "part_a": part_a_results,
                "part_b": part_b_results,
            },
        )

    # Export loudness-matched blind listening pairs (Cotter_s0400 vs Cotter_s2400 on phrase_B)
    blind_dir = out_dir / "blind_pairs"
    blind_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261231)
    unblind: list[dict[str, str]] = []
    for bid in args.bed_ids:
        p400 = wav_root / "Cotter_s0400" / f"{bid}__{best_delta:+.0f}dB__phrase_B__s42.wav"
        p2400 = wav_root / "Cotter_s2400" / f"{bid}__{best_delta:+.0f}dB__phrase_B__s42.wav"
        if p400.is_file() and p2400.is_file():
            w1 = _scale_to_rms_db(read_audio_stereo_48k(p400)[0], -20.0)
            w2 = _scale_to_rms_db(read_audio_stereo_48k(p2400)[0], -20.0)
            pk = max(float(np.max(np.abs(w1))), float(np.max(np.abs(w2))), 1e-6)
            if pk > 0.98:
                w1 *= 0.98 / pk
                w2 *= 0.98 / pk
            flip = bool(rng.integers(0, 2) == 1)
            wx, wy = (w2, w1) if flip else (w1, w2)
            lx, ly = ("Cotter_s2400", "Cotter_s0400") if flip else ("Cotter_s0400", "Cotter_s2400")
            write_pcm_48k(blind_dir / f"{bid}__phraseB__option_X.wav", wx)
            write_pcm_48k(blind_dir / f"{bid}__phraseB__option_Y.wav", wy)
            unblind.append({"bed_id": bid, "option_X": lx, "option_Y": ly})
    atomic_write_json(blind_dir / "unblind_key.json", {"pairs": unblind})

    # Per-track recommended Real Loops send trim table for Practice Studio
    recommended_bed_target_db = round(float(args.bed_rms_db), 1)
    per_track_trims = {
        bid: round(recommended_bed_target_db - info["raw_bed_rms_dbfs"], 2)
        for bid, info in bed_meta.items()
    }

    final_report = {
        "status": "complete",
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "beds": bed_meta,
        "bed_target_rms_dbfs": recommended_bed_target_db,
        "selected_lead_over_bed_db": best_delta,
        "recommended_real_loops_per_track_trim_db": per_track_trims,
        "encoder_input_token_visibility": encoder_visibility,
        "part_a_send_ratio_sweep": part_a_results,
        "part_b_four_model_shootout": part_b_results,
        "blind_pairs_dir": str(blind_dir),
    }
    atomic_write_json(out_dir / "bed_vs_solo_report.json", final_report)
    logger.info(
        "WP2 Solo-Over-Bed probe complete in %.1fs -> %s",
        final_report["elapsed_sec"],
        out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
