# ruff: noqa: E501
"""Full-session blind audition queue builder & loopback HTTP server on 127.0.0.1:8789 (M3).

Protocol guarantees (Review Finding #7):
  1. Pre-frozen block selection rule: default 10-clip queue selects the `(prompt, seed)` block
     with largest `|interaction|` on frozen `v1.0.1` `Y` plus its matching-seed contrasting
     prompt block (tie-break: `anchor_A__seed_42` + `contrast_B__seed_42`) -> 4 arms x 2 blocks
     = 8 clips + 2 hidden exact repeats (1 per selected block) = 10 opaque `exp_<8hex>` clips.
     `--all-takes` queues all 16 takes + 2 hidden exact repeats = 18 clips.
  2. Strict full-session blind lock: `GET /api/queue`, `GET /api/audio/<clip_id>`, and UI withhold
     ALL arm, prompt, seed, repeat, filename, and metric labels until `rated_count == total_clips`
     AND the listener explicitly triggers `POST /api/reveal_session` (`409 Conflict` if earlier).
  3. Partial ratings persist durably in `data/eval/experiments/judgments/<study_id>.judgments.jsonl`
     via `ExperimentCatalog.record_judgment(...)` (independent of rebuildable study indices) so
     reloading mid-session restores ratings while keeping the ENTIRE key locked.
  4. Pure-Python `-21.0 LUFS` constant-gain loudness matching with `-1.0 dBTP` true-peak ceiling
     across three switchable views: `release` (bars 12-14 default), `full` (bars 5-14), and
     `with_guitar` (bars 5-14 mixed with phase-locked looping guitar stem).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, read_audio_stereo_48k
from mrt3_goose.experiments.catalog import ExperimentCatalog, SessionRevealedError
from mrt3_goose.experiments.lufs import integrated_lufs_48k, true_peak_dbfs_48k
from mrt3_goose.experiments.schema import (
    atomic_write_json,
    canonical_json_bytes,
    relpath_str,
    sha256_file,
)

DEFAULT_AUDITION_HOST = "127.0.0.1"
DEFAULT_AUDITION_PORT = 8789
TARGET_AUDITION_LUFS = -21.0
TRUE_PEAK_CEILING_DBTP = -1.0
BS1770_GATE_LUFS = -70.0
NEAR_SILENCE_LUFS_FLOOR = -55.0
NEAR_SILENCE_RMS_DBFS_FLOOR = -60.0
MAX_MAKEUP_GAIN_DB = 18.0
VALID_VIEWS: tuple[str, ...] = ("release", "full", "with_guitar")
PUBLIC_QUEUE_SCHEMA = "mrt3.experiment.audition_queue.v1"
BLIND_KEY_SCHEMA = "mrt3.experiment.audition_blind_key.v1"
_OPAQUE_CLIP_ID_RE = re.compile(r"^exp_[0-9a-f]{8}$")
_QUEUE_ARMS_ORDER: tuple[str, ...] = (
    "drums0_in12",
    "drums12_in12",
    "drums0_in06",
    "drums12_in06",
)
_PUBLIC_QUEUE_FORBIDDEN_TERMS: tuple[str, ...] = (
    "drums0_in12",
    "drums12_in12",
    "drums0_in06",
    "drums12_in06",
    "anchor_a",
    "contrast_b",
    "is_hidden_repeat",
    "seed_42",
    "seed_1337",
    "big modern",
    "jive i",
    "good2b",
)


def _apply_edge_fade_48k(audio: np.ndarray, fade_ms: float = 10.0) -> np.ndarray:
    n = min(int(round((fade_ms / 1000.0) * TARGET_SAMPLE_RATE)), len(audio) // 4)
    if n <= 1:
        return audio
    out = np.array(audio, dtype=np.float32, copy=True)
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))[:, None]
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _sample_peak_and_rms_dbfs(audio: np.ndarray) -> tuple[float | None, float | None]:
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak_db = round(float(20.0 * math.log10(peak)), 3) if peak > 0.0 else None
    rms_db = round(float(20.0 * math.log10(rms)), 3) if rms > 0.0 else None
    return peak_db, rms_db


def loudness_match_48k(
    audio_48k: np.ndarray,
    *,
    target_lufs: float = TARGET_AUDITION_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
    max_makeup_gain_db: float = MAX_MAKEUP_GAIN_DB,
    near_silence_lufs_floor: float = NEAR_SILENCE_LUFS_FLOOR,
    near_silence_rms_dbfs_floor: float = NEAR_SILENCE_RMS_DBFS_FLOOR,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply pure-Python constant-gain loudness matching with explicit silence/near-silence policy.

    Policy (defined in advance so silent/near-silent outputs never crash or amplify noise floor):
      1. Exact digital silence (`peak == 0`): `signal_class='silent'`, `gain_db=0.0`.
      2. BS.1770-4 below-gate (`integrated_lufs_48k is None` or `<= -70.0 LUFS`):
         `signal_class='below_gate'`, `gain_db=0.0`.
      3. Near-silence noise floor (`in_lufs < near_silence_lufs_floor` or
         `in_rms_dbfs < near_silence_rms_dbfs_floor`): `signal_class='near_silence'`,
         `gain_db=0.0` (prevents +30..40 dB amplification of quiet noise floors).
      4. Measurable audible audio: apply constant gain toward `target_lufs`, bounded above by
         `max_makeup_gain_db` and by exact 4x oversampled `true_peak_ceiling_dbtp`.
    Reports sample peak (`*_sample_peak_dbfs`) separately from 4x oversampled true peak
    (`*_true_peak_dbtp`).
    """
    arr = np.ascontiguousarray(audio_48k, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS and np.isfinite(arr).all()
    in_sp_db, in_rms_db = _sample_peak_and_rms_dbfs(arr)
    in_lufs_raw = integrated_lufs_48k(arr)
    in_tp_db: float | None = (
        round(float(true_peak_dbfs_48k(arr)), 3) if in_sp_db is not None else None
    )

    def _passthrough_meta(signal_class: str, gain_policy: str, lufs_val: float | None) -> dict[str, Any]:
        return {
            "signal_class": signal_class,
            "gain_policy": gain_policy,
            "in_lufs": lufs_val,
            "out_lufs": lufs_val,
            "in_rms_dbfs": in_rms_db,
            "out_rms_dbfs": in_rms_db,
            "in_sample_peak_dbfs": in_sp_db,
            "out_sample_peak_dbfs": in_sp_db,
            "in_true_peak_dbtp": in_tp_db,
            "out_true_peak_dbtp": in_tp_db,
            "gain_db": 0.0,
            "gain_capped": False,
            "ceiling_limited": False,
            "max_makeup_gain_db": float(max_makeup_gain_db),
            "near_silence_lufs_floor": float(near_silence_lufs_floor),
            "near_silence_rms_dbfs_floor": float(near_silence_rms_dbfs_floor),
        }

    def _apply_constant_gain(
        signal_class: str,
        in_lufs_val: float | None,
        desired_gain_db: float,
        *,
        allow_boost: bool,
        base_policy: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        assert in_tp_db is not None
        if allow_boost:
            gain_capped = bool(desired_gain_db > float(max_makeup_gain_db) + 1e-6)
            capped_gain_db = min(desired_gain_db, float(max_makeup_gain_db))
        else:
            gain_capped = False
            capped_gain_db = min(0.0, desired_gain_db)
        headroom_cap_db = float(true_peak_ceiling_dbtp) - in_tp_db
        ceiling_limited = bool(capped_gain_db > headroom_cap_db + 1e-6)
        applied_gain_db = min(capped_gain_db, headroom_cap_db)

        if abs(applied_gain_db) <= 1e-9:
            return arr, {
                "signal_class": signal_class,
                "gain_policy": base_policy,
                "in_lufs": in_lufs_val,
                "out_lufs": in_lufs_val,
                "in_rms_dbfs": in_rms_db,
                "out_rms_dbfs": in_rms_db,
                "in_sample_peak_dbfs": in_sp_db,
                "out_sample_peak_dbfs": in_sp_db,
                "in_true_peak_dbtp": in_tp_db,
                "out_true_peak_dbtp": in_tp_db,
                "gain_db": 0.0,
                "gain_capped": False,
                "ceiling_limited": False,
                "max_makeup_gain_db": float(max_makeup_gain_db),
                "near_silence_lufs_floor": float(near_silence_lufs_floor),
                "near_silence_rms_dbfs_floor": float(near_silence_rms_dbfs_floor),
            }

        lin = float(10.0 ** (applied_gain_db / 20.0))
        scaled = np.clip(arr.astype(np.float64) * lin, -1.0, 1.0).astype(np.float32)

        # Exact post-scale 4x oversampled true-peak enforcement
        out_tp_db = round(float(true_peak_dbfs_48k(scaled)), 3)
        if out_tp_db > float(true_peak_ceiling_dbtp) + 1e-3:
            trim_db = float(true_peak_ceiling_dbtp) - out_tp_db
            applied_gain_db += trim_db
            ceiling_limited = True
            scaled = np.clip(
                arr.astype(np.float64) * float(10.0 ** (applied_gain_db / 20.0)), -1.0, 1.0
            ).astype(np.float32)
            out_tp_db = round(float(true_peak_dbfs_48k(scaled)), 3)

        out_sp_db, out_rms_db = _sample_peak_and_rms_dbfs(scaled)
        out_lufs_raw = integrated_lufs_48k(scaled)
        out_lufs = round(float(out_lufs_raw), 3) if out_lufs_raw is not None else None
        if ceiling_limited:
            policy = (
                "true_peak_limited"
                if allow_boost
                else f"attenuate_only_{signal_class}_ceiling"
            )
        elif gain_capped:
            policy = "makeup_gain_capped"
        else:
            policy = base_policy

        return np.ascontiguousarray(scaled, dtype=np.float32), {
            "signal_class": signal_class,
            "gain_policy": policy,
            "in_lufs": in_lufs_val,
            "out_lufs": out_lufs,
            "in_rms_dbfs": in_rms_db,
            "out_rms_dbfs": out_rms_db,
            "in_sample_peak_dbfs": in_sp_db,
            "out_sample_peak_dbfs": out_sp_db,
            "in_true_peak_dbtp": in_tp_db,
            "out_true_peak_dbtp": out_tp_db,
            "gain_db": round(applied_gain_db, 3),
            "gain_capped": gain_capped,
            "ceiling_limited": ceiling_limited,
            "max_makeup_gain_db": float(max_makeup_gain_db),
            "near_silence_lufs_floor": float(near_silence_lufs_floor),
            "near_silence_rms_dbfs_floor": float(near_silence_rms_dbfs_floor),
        }

    # 1. Digital silence (handle BEFORE any float cast!)
    if in_sp_db is None:
        return arr, _passthrough_meta("silent", "zero_gain_silent", None)

    # 2. BS.1770-4 gated below-gate signal: NEVER boost, but STILL attenuate if peak > ceiling!
    if (
        in_lufs_raw is None
        or not math.isfinite(in_lufs_raw)
        or float(in_lufs_raw) <= BS1770_GATE_LUFS
    ):
        return _apply_constant_gain(
            "below_gate",
            None,
            0.0,
            allow_boost=False,
            base_policy="zero_gain_below_gate",
        )

    in_lufs = round(float(in_lufs_raw), 3)

    # 3. Near-silence noise floor: NEVER boost, but STILL attenuate sparse peaks > ceiling!
    if in_lufs < float(near_silence_lufs_floor) or (
        in_rms_db is not None and in_rms_db < float(near_silence_rms_dbfs_floor)
    ):
        return _apply_constant_gain(
            "near_silence",
            in_lufs,
            0.0,
            allow_boost=False,
            base_policy="zero_gain_near_silence",
        )

    # 4. Measurable audible signal
    return _apply_constant_gain(
        "audible",
        in_lufs,
        float(target_lufs) - in_lufs,
        allow_boost=True,
        base_policy="lufs_matched",
    )


def render_audition_view_wav_bytes(
    *,
    band_wav_path: Path,
    guitar_loop_wav_path: Path | None,
    phase_sec: float,
    view: str = "release",
    target_lufs: float = TARGET_AUDITION_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> tuple[bytes, dict[str, Any]]:
    """Slice `release` (bars 12-14), `full` (bars 5-14), or `with_guitar`, loudness-match, & WAV.

    `with_guitar` is strictly a listening-context view adding the phase-adjusted synthetic guitar
    guide stem; if the guitar fixture is missing it fails loudly rather than silently falling back.
    """
    if view not in VALID_VIEWS:
        raise ValueError(f"Unsupported audition view {view!r}; expected one of {VALID_VIEWS}")
    band, sr = read_audio_stereo_48k(band_wav_path)
    assert sr == TARGET_SAMPLE_RATE
    n_total = int(band.shape[0])

    # Bar 1 starts at phase_sec; each bar at 120 BPM is 2.0 s.
    # Bar 5 = phase + 8.0 s; Bar 12 = phase + 22.0 s; Bar 14 end = phase + 28.0 s.
    if view == "release":
        t0 = max(0.0, float(phase_sec) + 22.0)
        t1 = min(n_total / float(TARGET_SAMPLE_RATE), float(phase_sec) + 28.0)
    else:
        t0 = max(0.0, float(phase_sec) + 8.0)
        t1 = min(n_total / float(TARGET_SAMPLE_RATE), float(phase_sec) + 28.0)

    s0 = max(0, min(n_total - 4800, int(round(t0 * TARGET_SAMPLE_RATE))))
    s1 = max(s0 + 4800, min(n_total, int(round(t1 * TARGET_SAMPLE_RATE))))
    seg = band[s0:s1].copy()

    if view == "with_guitar":
        if guitar_loop_wav_path is None or not Path(guitar_loop_wav_path).is_file():
            raise FileNotFoundError(
                f"Cannot render 'with_guitar' context view: missing guitar fixture at "
                f"{guitar_loop_wav_path!r}"
            )
        gtr_loop, g_sr = sf.read(str(guitar_loop_wav_path), dtype="float32", always_2d=True)
        assert g_sr == TARGET_SAMPLE_RATE and gtr_loop.shape[1] == TARGET_CHANNELS
        phase_shift = int(round(float(phase_sec) * TARGET_SAMPLE_RATE)) % gtr_loop.shape[0]
        gtr_aligned = np.roll(gtr_loop, phase_shift, axis=0)
        reps = (s1 + gtr_aligned.shape[0] - 1) // gtr_aligned.shape[0] + 1
        gtr_full = np.tile(gtr_aligned, (reps, 1))[:n_total]
        gtr_seg = gtr_full[s0:s1]
        band_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        gtr_rms = float(np.sqrt(np.mean(gtr_seg.astype(np.float64) ** 2)))
        if band_rms > 1e-9 and gtr_rms > 1e-12:
            # Place synthetic guide cleanly -6 dB below band RMS for listening context only
            gtr_gain = (band_rms * (10.0 ** (-6.0 / 20.0))) / gtr_rms
            seg = np.clip(
                seg.astype(np.float64) + gtr_seg.astype(np.float64) * gtr_gain, -1.0, 1.0
            ).astype(np.float32)

    seg = _apply_edge_fade_48k(seg, fade_ms=10.0)
    matched, lufs_meta = loudness_match_48k(
        seg,
        target_lufs=target_lufs,
        true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
    )
    buf = io.BytesIO()
    sf.write(buf, matched, TARGET_SAMPLE_RATE, subtype="PCM_16", format="WAV")
    wav_bytes = buf.getvalue()
    deliv_pcm, _ = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    deliv_sp_db, deliv_rms_db = _sample_peak_and_rms_dbfs(deliv_pcm)
    deliv_tp_db = (
        round(float(true_peak_dbfs_48k(deliv_pcm)), 3) if deliv_sp_db is not None else None
    )
    # Enforce exact delivered PCM16 4x true-peak headroom ceiling (guards PCM16 rounding!)
    if deliv_tp_db is not None and deliv_tp_db > float(true_peak_ceiling_dbtp):
        trim_db = (float(true_peak_ceiling_dbtp) - deliv_tp_db) - 0.02
        matched_trimmed = np.clip(
            matched.astype(np.float64) * float(10.0 ** (trim_db / 20.0)), -1.0, 1.0
        ).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, matched_trimmed, TARGET_SAMPLE_RATE, subtype="PCM_16", format="WAV")
        wav_bytes = buf.getvalue()
        deliv_pcm, _ = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        deliv_sp_db, deliv_rms_db = _sample_peak_and_rms_dbfs(deliv_pcm)
        deliv_tp_db = (
            round(float(true_peak_dbfs_48k(deliv_pcm)), 3) if deliv_sp_db is not None else None
        )
        lufs_meta = {
            **lufs_meta,
            "gain_db": round(float(lufs_meta["gain_db"]) + trim_db, 3),
            "ceiling_limited": True,
            "out_sample_peak_dbfs": deliv_sp_db,
            "out_true_peak_dbtp": deliv_tp_db,
            "out_rms_dbfs": deliv_rms_db,
        }
    assert deliv_tp_db is None or deliv_tp_db <= float(true_peak_ceiling_dbtp), (
        f"Delivered PCM16 true peak {deliv_tp_db} dBTP exceeds ceiling {true_peak_ceiling_dbtp}"
    )
    return wav_bytes, {
        "view": view,
        "listening_context_only": bool(view == "with_guitar"),
        "context_note": (
            "Added phase-adjusted synthetic guitar guide (listening context only)."
            if view == "with_guitar"
            else None
        ),
        "start_sec": round(s0 / float(TARGET_SAMPLE_RATE), 4),
        "end_sec": round(s1 / float(TARGET_SAMPLE_RATE), 4),
        "duration_sec": round((s1 - s0) / float(TARGET_SAMPLE_RATE), 4),
        "delivered_sample_peak_dbfs": deliv_sp_db,
        "delivered_true_peak_dbtp": deliv_tp_db,
        "delivered_rms_dbfs": deliv_rms_db,
        **lufs_meta,
    }


def _opaque_clip_id(study_id: str, salt: str) -> str:
    digest = hashlib.sha256(f"{study_id}::blind::{salt}".encode()).hexdigest()
    return f"exp_{digest[:8]}"


def _select_blind_blocks_pre_frozen(
    block_summary: dict[str, Any], *, tie_break_mode: str = "numeric_seed_42"
) -> tuple[list[str], str]:
    """Pre-frozen block selection rule: largest `|interaction|` block + matching-seed contrast.

    Explicit tie-break precedence (`numeric_seed_42`): `anchor_A__seed_42` first, then
    `anchor_A` over `contrast_B`, then ascending numeric `seed`. Also supports
    `legacy_lexicographic` strictly for read-only verification of historical queues.
    """
    blocks = block_summary.get("blocks") or {}

    if tie_break_mode == "legacy_lexicographic":
        ordered_bids = sorted(blocks.keys())
    else:

        def _tie_key(bid: str) -> tuple[int, int, int, str]:
            entry = blocks[bid]
            pkey = str(entry.get("prompt_key") or "")
            seed = int(entry.get("seed") or 0)
            return (
                0 if bid == "anchor_A__seed_42" else 1,
                0 if pkey == "anchor_A" else 1,
                seed,
                bid,
            )

        ordered_bids = sorted(blocks.keys(), key=_tie_key)

    best_bid: str | None = None
    best_abs_inter = -1.0
    for bid in ordered_bids:
        inter = (blocks[bid].get("contrasts") or {}).get("interaction")
        if inter is not None and abs(float(inter)) > best_abs_inter + 1e-12:
            best_abs_inter = abs(float(inter))
            best_bid = bid

    if best_bid is None:
        return ["anchor_A__seed_42", "contrast_B__seed_42"], "fallback_tiebreak_seed_42"

    seed = int(blocks[best_bid]["seed"])
    pkey = str(blocks[best_bid]["prompt_key"])
    other_pkey = "contrast_B" if pkey == "anchor_A" else "anchor_A"
    partner_bid = f"{other_pkey}__seed_{seed}"
    selected = [best_bid]
    if partner_bid in blocks:
        selected.append(partner_bid)
    return selected, f"largest_abs_interaction_block_{best_bid}_plus_matching_seed_contrast"


def _choose_hidden_repeat_arm(block_entry: dict[str, Any]) -> str:
    """Pick the arm with largest `|Y - Y_baseline|` in a block (tie-break: `drums12_in06`)."""
    arms = block_entry.get("arms") or {}
    y0 = (arms.get("drums0_in12") or {}).get("primary_y")
    best_arm = "drums12_in06"
    best_delta = -1.0
    if y0 is not None:
        for cand in ("drums12_in06", "drums12_in12", "drums0_in06"):
            yc = (arms.get(cand) or {}).get("primary_y")
            if yc is not None and abs(float(yc) - float(y0)) > best_delta + 1e-12:
                best_delta = abs(float(yc) - float(y0))
                best_arm = cand
    return best_arm


def build_blind_audition_queue_spec(
    *,
    study_dir: Path,
    study_id: str,
    plan: list[dict[str, Any]],
    attempt_id_by_trial: dict[str, str],
    block_summary: dict[str, Any],
    block_clocks: dict[str, dict[str, Any]],
    repo_root: Path,
    all_takes: bool = False,
    tie_break_mode: str = "numeric_seed_42",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pure, zero-I/O deterministic builder returning `(public_queue, blind_key)` in memory."""
    sdir = Path(study_dir).resolve()
    blocks = block_summary["blocks"]
    if all_takes:
        selected_blocks = sorted(blocks.keys())
        sel_reason = "all_takes_16_plus_2_repeats"
        repeat_blocks = selected_blocks[:2]
    else:
        selected_blocks, sel_reason = _select_blind_blocks_pre_frozen(
            block_summary, tie_break_mode=tie_break_mode
        )
        repeat_blocks = list(selected_blocks)

    plan_by_bid_arm: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["block_id"]), str(r["arm"])): r for r in plan
    }

    raw_items: list[dict[str, Any]] = []
    primary_clip_id_by_key: dict[tuple[str, str], str] = {}
    for bid in selected_blocks:
        clock_phase = float((block_clocks.get(bid) or {}).get("phase_sec", 0.0))
        for arm in _QUEUE_ARMS_ORDER:
            tr = plan_by_bid_arm[(bid, arm)]
            tid = str(tr["trial_id"])
            aid = attempt_id_by_trial[tid]
            seed = int(tr["seed"])
            wav_path = sdir / "mlx_renders" / bid / arm / f"{seed}_{bid}_{arm}.wav"
            cid = _opaque_clip_id(study_id, f"primary::{tid}::{aid}")
            primary_clip_id_by_key[(bid, arm)] = cid
            arm_info = blocks[bid]["arms"][arm]
            raw_items.append(
                {
                    "clip_id": cid,
                    "trial_id": tid,
                    "attempt_id": aid,
                    "block_id": bid,
                    "prompt_key": tr["prompt_key"],
                    "prompt_label": tr["prompt_label"],
                    "seed": seed,
                    "arm": arm,
                    "arm_label": tr["arm_label"],
                    "wav_relpath": relpath_str(wav_path, repo_root),
                    "phase_sec": clock_phase,
                    "is_hidden_repeat": False,
                    "repeat_of_clip_id": None,
                    "primary_y": arm_info["primary_y"],
                }
            )

    # Add 2 hidden exact repeats (1 per selected block)
    repeat_count = 0
    for bid in repeat_blocks[:2]:
        rep_arm = _choose_hidden_repeat_arm(blocks[bid])
        orig_cid = primary_clip_id_by_key[(bid, rep_arm)]
        orig_entry = next(x for x in raw_items if x["clip_id"] == orig_cid)
        rep_cid = _opaque_clip_id(
            study_id, f"repeat::{orig_entry['trial_id']}::{orig_entry['attempt_id']}"
        )
        raw_items.append(
            {
                **orig_entry,
                "clip_id": rep_cid,
                "is_hidden_repeat": True,
                "repeat_of_clip_id": orig_cid,
            }
        )
        repeat_count += 1

    # Deterministic Fisher-Yates shuffle keyed only by study_id hash
    shuffle_seed = int(hashlib.sha256(f"{study_id}::shuffle".encode()).hexdigest()[:12], 16)
    rng = random.Random(shuffle_seed)
    rng.shuffle(raw_items)

    public_clips = [{"clip_id": item["clip_id"], "index": i} for i, item in enumerate(raw_items, 1)]
    public_queue = {
        "schema": PUBLIC_QUEUE_SCHEMA,
        "study_id": study_id,
        "total_clips": len(public_clips),
        "hidden_repeats_count": repeat_count,
        "target_lufs": TARGET_AUDITION_LUFS,
        "true_peak_ceiling_dbtp": TRUE_PEAK_CEILING_DBTP,
        "views": list(VALID_VIEWS),
        "default_view": "release",
        "clips": public_clips,
    }
    guitar_rel = relpath_str(sdir / "fixtures/stems/guitar.wav", repo_root)
    blind_key = {
        "schema": BLIND_KEY_SCHEMA,
        "study_id": study_id,
        "selection_reason": sel_reason,
        "selected_blocks": selected_blocks,
        "guitar_loop_relpath": guitar_rel,
        "total_clips": len(raw_items),
        "hidden_repeats_count": repeat_count,
        "clips_by_id": {item["clip_id"]: item for item in raw_items},
    }
    return public_queue, blind_key


def validate_blind_audition_queue_files(
    *,
    study_dir: Path,
    study_id: str,
    repo_root: Path,
    plan: list[dict[str, Any]] | None = None,
    attempt_id_by_trial: dict[str, str] | None = None,
    block_summary: dict[str, Any] | None = None,
    block_clocks: dict[str, dict[str, Any]] | None = None,
    expected_guitar_sha256: str | None = None,
    all_takes: bool | None = None,
    allow_historical_tie_mode: bool = True,
) -> dict[str, int]:
    """Strictly read-only validator for `public_queue.json` & `blind_key.json`.

    Verifies exact opaque-ID cryptographic binding, ordered 1..N clip indices, deterministic
    shuffle order, repeat pointers, guitar fixture presence/hash, WAV existence, and (when study
    inputs are available) exact canonical match against the pure queue builder. NEVER modifies
    disk and NEVER exposes any clip ID, block, arm, or mapping in diagnostics or exceptions.
    """
    sdir = Path(study_dir).resolve()
    root = Path(repo_root).resolve()
    aud_dir = sdir / "audition"
    pub_path = aud_dir / "public_queue.json"
    key_path = aud_dir / "blind_key.json"
    if not pub_path.is_file() or not key_path.is_file():
        raise ValueError("Missing required blind audition queue or key file")

    pub_text = pub_path.read_text(encoding="utf-8")
    try:
        pub = json.loads(pub_text)
        key = json.loads(key_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError("Corrupted JSON in blind audition queue or key") from exc

    if not isinstance(pub, dict) or pub.get("schema") != PUBLIC_QUEUE_SCHEMA:
        raise ValueError("Invalid blind audition public_queue schema")
    if pub.get("study_id") != study_id:
        raise ValueError("Blind audition public_queue study_id mismatch")
    pub_lower = pub_text.lower()
    for term in _PUBLIC_QUEUE_FORBIDDEN_TERMS:
        if term in pub_lower:
            raise ValueError("Blind audition public_queue contains forbidden unblinded metadata")
    if pub.get("views") != list(VALID_VIEWS) or pub.get("default_view") != "release":
        raise ValueError("Blind audition public_queue views metadata mismatch")

    pub_clips = pub.get("clips")
    if not isinstance(pub_clips, list) or len(pub_clips) < 10:
        raise ValueError("Blind audition public_queue missing required clips")
    if pub.get("total_clips") != len(pub_clips):
        raise ValueError("Blind audition public_queue total_clips mismatch")

    pub_ids: list[str] = []
    for expected_idx, entry in enumerate(pub_clips, 1):
        if not isinstance(entry, dict) or set(entry.keys()) != {"clip_id", "index"}:
            raise ValueError("Blind audition public_queue clip entry missing required keys")
        cid = entry.get("clip_id")
        idx_val = entry.get("index")
        if (
            not isinstance(cid, str)
            or not _OPAQUE_CLIP_ID_RE.fullmatch(cid)
            or not isinstance(idx_val, int)
            or isinstance(idx_val, bool)
            or idx_val != expected_idx
        ):
            raise ValueError("Blind audition public_queue clip_id or index sequence invalid")
        pub_ids.append(cid)
    if len(set(pub_ids)) != len(pub_ids):
        raise ValueError("Duplicate opaque clip_id in blind audition public_queue")

    if not isinstance(key, dict) or key.get("schema") != BLIND_KEY_SCHEMA:
        raise ValueError("Invalid blind audition blind_key schema")
    if key.get("study_id") != study_id or key.get("total_clips") != len(pub_ids):
        raise ValueError("Blind audition blind_key header mismatch")
    clips_by_id = key.get("clips_by_id")
    if not isinstance(clips_by_id, dict) or set(clips_by_id.keys()) != set(pub_ids):
        raise ValueError("Blind audition blind_key clip set disagrees with public_queue")

    selected_blocks = key.get("selected_blocks")
    if (
        not isinstance(selected_blocks, list)
        or len(selected_blocks) < 2
        or len(set(selected_blocks)) != len(selected_blocks)
    ):
        raise ValueError("Blind audition blind_key selected_blocks invalid")

    gtr_rel = key.get("guitar_loop_relpath")
    if not isinstance(gtr_rel, str) or not gtr_rel.strip():
        raise ValueError("Blind audition blind_key missing guitar fixture path")
    gtr_path = (root / gtr_rel).resolve()
    if not gtr_path.is_file():
        raise ValueError("Guitar fixture referenced by blind audition key is missing")
    if expected_guitar_sha256 is not None and sha256_file(gtr_path) != expected_guitar_sha256:
        raise ValueError("Guitar fixture SHA-256 disagrees with verified bundle")

    # Cryptographic opaque-ID binding & metadata integrity per entry (catches primary swaps!)
    primary_arms_by_block: dict[str, set[str]] = {str(b): set() for b in selected_blocks}
    primaries_by_bid_arm: dict[tuple[str, str], dict[str, Any]] = {}
    repeats_by_bid: dict[str, list[dict[str, Any]]] = {}
    repeats_seen = 0
    for cid, meta in clips_by_id.items():
        if not isinstance(meta, dict) or meta.get("clip_id") != cid:
            raise ValueError("Corrupted clip entry in blind audition key")
        tid = str(meta.get("trial_id") or "")
        aid = str(meta.get("attempt_id") or "")
        bid = str(meta.get("block_id") or "")
        arm = str(meta.get("arm") or "")
        if not tid or not aid or bid not in primary_arms_by_block or arm not in _QUEUE_ARMS_ORDER:
            raise ValueError("Blind audition key entry references invalid trial/block/arm")
        wav_rel = str(meta.get("wav_relpath") or "")
        if not wav_rel or not (root / wav_rel).resolve().is_file():
            raise ValueError("Blind audition key references missing WAV file")
        if not isinstance(meta.get("phase_sec"), (int, float)) or isinstance(
            meta.get("phase_sec"), bool
        ):
            raise ValueError("Blind audition key entry missing valid phase_sec")

        is_rep = bool(meta.get("is_hidden_repeat"))
        if is_rep:
            repeats_seen += 1
            exp_rep_cid = _opaque_clip_id(study_id, f"repeat::{tid}::{aid}")
            exp_orig_cid = _opaque_clip_id(study_id, f"primary::{tid}::{aid}")
            if cid != exp_rep_cid or meta.get("repeat_of_clip_id") != exp_orig_cid:
                raise ValueError("Blind audition hidden-repeat opaque ID binding mismatch")
            if exp_orig_cid not in clips_by_id:
                raise ValueError("Blind audition hidden repeat points to missing primary")
            orig = clips_by_id[exp_orig_cid]
            if bool(orig.get("is_hidden_repeat")):
                raise ValueError("Blind audition hidden repeat chains to another repeat")
            for field in (
                "trial_id",
                "attempt_id",
                "block_id",
                "prompt_key",
                "prompt_label",
                "seed",
                "arm",
                "arm_label",
                "wav_relpath",
                "phase_sec",
                "primary_y",
            ):
                if meta.get(field) != orig.get(field):
                    raise ValueError("Blind audition hidden repeat metadata disagrees with primary")
            repeats_by_bid.setdefault(bid, []).append(meta)
        else:
            exp_prim_cid = _opaque_clip_id(study_id, f"primary::{tid}::{aid}")
            if cid != exp_prim_cid:
                raise ValueError("Blind audition primary opaque ID binding mismatch")
            if meta.get("repeat_of_clip_id") is not None:
                raise ValueError("Non-repeat blind audition entry has repeat_of_clip_id")
            if arm in primary_arms_by_block[bid]:
                raise ValueError("Duplicate primary arm entry in blind audition key")
            primary_arms_by_block[bid].add(arm)
            primaries_by_bid_arm[(bid, arm)] = meta

    for bid in selected_blocks:
        if primary_arms_by_block[str(bid)] != set(_QUEUE_ARMS_ORDER):
            raise ValueError("Blind audition key missing required arms for selected block")
    exp_repeats = pub.get("hidden_repeats_count")
    if (
        not isinstance(exp_repeats, int)
        or isinstance(exp_repeats, bool)
        or exp_repeats < 2
        or exp_repeats != key.get("hidden_repeats_count")
        or repeats_seen != exp_repeats
    ):
        raise ValueError("Blind audition hidden repeat count mismatch")

    # Verify deterministic Fisher-Yates shuffle order matches public_queue["clips"]
    reconstructed_order: list[str] = []
    for bid in selected_blocks:
        for arm in _QUEUE_ARMS_ORDER:
            reconstructed_order.append(str(primaries_by_bid_arm[(str(bid), arm)]["clip_id"]))
    for bid in selected_blocks[:2]:
        for rep_meta in repeats_by_bid.get(str(bid), []):
            reconstructed_order.append(str(rep_meta["clip_id"]))
    shuffle_seed = int(hashlib.sha256(f"{study_id}::shuffle".encode()).hexdigest()[:12], 16)
    rng = random.Random(shuffle_seed)
    rng.shuffle(reconstructed_order)
    if reconstructed_order != pub_ids:
        raise ValueError("Blind audition public_queue order disagrees with deterministic shuffle")

    # Full pure-builder recomputation check whenever study plan/attempts/summary are supplied
    if (
        plan is not None
        and attempt_id_by_trial is not None
        and block_summary is not None
        and block_clocks is not None
    ):
        candidates: list[tuple[bool, str]] = []
        if all_takes is not None:
            candidates.append((bool(all_takes), "numeric_seed_42"))
            if allow_historical_tie_mode and not all_takes:
                candidates.append((False, "legacy_lexicographic"))
        else:
            candidates.append((False, "numeric_seed_42"))
            if allow_historical_tie_mode:
                candidates.append((False, "legacy_lexicographic"))
            candidates.append((True, "numeric_seed_42"))

        pub_bytes = canonical_json_bytes(pub)
        key_bytes = canonical_json_bytes(key)
        matched = False
        for cand_all, cand_tie in candidates:
            exp_pub, exp_key = build_blind_audition_queue_spec(
                study_dir=sdir,
                study_id=study_id,
                plan=plan,
                attempt_id_by_trial=attempt_id_by_trial,
                block_summary=block_summary,
                block_clocks=block_clocks,
                repo_root=root,
                all_takes=cand_all,
                tie_break_mode=cand_tie,
            )
            if (
                canonical_json_bytes(exp_pub) == pub_bytes
                and canonical_json_bytes(exp_key) == key_bytes
            ):
                matched = True
                break
        if not matched:
            raise ValueError(
                "Blind audition queue/key failed pure deterministic recomputation check"
            )

    return {"total_clips": len(pub_ids), "hidden_repeats_count": repeats_seen}


def prepare_blind_audition_queue(
    *,
    study_dir: Path,
    study_id: str,
    plan: list[dict[str, Any]],
    attempt_id_by_trial: dict[str, str],
    block_summary: dict[str, Any],
    block_clocks: dict[str, dict[str, Any]],
    repo_root: Path,
    all_takes: bool = False,
) -> dict[str, Any]:
    """Build opaque blind audition queue (`public_queue.json`) & sealed `blind_key.json`."""
    sdir = Path(study_dir).resolve()
    aud_dir = sdir / "audition"
    aud_dir.mkdir(parents=True, exist_ok=True)

    public_queue, blind_key = build_blind_audition_queue_spec(
        study_dir=sdir,
        study_id=study_id,
        plan=plan,
        attempt_id_by_trial=attempt_id_by_trial,
        block_summary=block_summary,
        block_clocks=block_clocks,
        repo_root=repo_root,
        all_takes=all_takes,
    )

    pub_path = aud_dir / "public_queue.json"
    key_path = aud_dir / "blind_key.json"
    atomic_write_json(pub_path, public_queue)
    atomic_write_json(key_path, blind_key)

    return {
        "study_id": study_id,
        "total_clips": int(public_queue["total_clips"]),
        "hidden_repeats_count": int(public_queue["hidden_repeats_count"]),
        "target_lufs": TARGET_AUDITION_LUFS,
        "true_peak_ceiling_dbtp": TRUE_PEAK_CEILING_DBTP,
        "public_queue_relpath": relpath_str(pub_path, repo_root),
        "blind_key_relpath": relpath_str(key_path, repo_root),
    }


def _nonempty_verdict(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _compute_repeat_consistency(
    blind_key: dict[str, Any], ratings_by_clip: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cid, meta in (blind_key.get("clips_by_id") or {}).items():
        if not meta.get("is_hidden_repeat"):
            continue
        orig_cid = str(meta["repeat_of_clip_id"])
        r_rep = ratings_by_clip.get(cid) or {}
        r_orig = ratings_by_clip.get(orig_cid) or {}
        orig_pk = _nonempty_verdict(r_orig.get("pocket_verdict"))
        rep_pk = _nonempty_verdict(r_rep.get("pocket_verdict"))
        orig_ps = _nonempty_verdict(r_orig.get("persistence_verdict"))
        rep_ps = _nonempty_verdict(r_rep.get("persistence_verdict"))

        pocket_eval = bool(orig_pk is not None and rep_pk is not None)
        persist_eval = bool(orig_ps is not None and rep_ps is not None)
        # Missing/blank responses NEVER count as agreement!
        exact_pocket = bool(pocket_eval and orig_pk == rep_pk)
        exact_persist = bool(persist_eval and orig_ps == rep_ps)
        out.append(
            {
                "repeat_clip_id": cid,
                "original_clip_id": orig_cid,
                "block_id": meta["block_id"],
                "arm": meta["arm"],
                "original_pocket": orig_pk,
                "repeat_pocket": rep_pk,
                "original_persistence": orig_ps,
                "repeat_persistence": rep_ps,
                "pocket_evaluable": pocket_eval,
                "persistence_evaluable": persist_eval,
                "pocket_agreement": exact_pocket,
                "persistence_agreement": exact_persist,
            }
        )
    return out


class BlindAuditionApp:
    """Testable WSGI-free stateful controller enforcing strict full-session blind lock & vote freeze."""

    def __init__(
        self,
        *,
        study_id: str,
        experiments_root: Path = Path("data/eval/experiments"),
        repo_root: Path = Path("."),
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        exp_root = Path(experiments_root)
        if not exp_root.is_absolute():
            exp_root = self.repo_root / exp_root
        self.experiments_root = exp_root.resolve()
        self.study_id = study_id
        self.study_dir = self.experiments_root / study_id
        self.aud_dir = self.study_dir / "audition"

        # Validate queue/key integrity & opaque-ID bindings strictly read-only at player load!
        val_plan: list[dict[str, Any]] | None = None
        val_att_by_trial: dict[str, str] | None = None
        val_bs: dict[str, Any] | None = None
        val_clocks: dict[str, dict[str, Any]] | None = None
        val_gtr_sha: str | None = None
        trials_p = self.study_dir / "trials.jsonl"
        bs_p = self.study_dir / "block_summary.json"
        att_root = self.study_dir / "attempts"
        bundle_p = self.study_dir / "bundle.json"
        if bundle_p.is_file():
            bdoc = json.loads(bundle_p.read_text(encoding="utf-8"))
            val_gtr_sha = str((bdoc.get("stems") or {}).get("guitar", {}).get("file_sha256") or "") or None
        if trials_p.is_file() and bs_p.is_file() and att_root.is_dir():
            val_plan = [
                json.loads(ln)
                for ln in trials_p.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            val_bs = json.loads(bs_p.read_text(encoding="utf-8"))
            val_att_by_trial = {}
            val_clocks = {}
            for tr in val_plan:
                tid = str(tr["trial_id"])
                bid = str(tr["block_id"])
                tdir = att_root / tid
                if tdir.is_dir():
                    for cand in sorted(tdir.iterdir()):
                        mf = cand / "manifest.json"
                        if mf.is_file():
                            mdoc = json.loads(mf.read_text(encoding="utf-8"))
                            if mdoc.get("status") == "completed":
                                val_att_by_trial[tid] = cand.name
                                fp_p = cand / "features" / f"{val_bs.get('extractor_version', 'v1.0.1')}.json"
                                if fp_p.is_file() and bid not in val_clocks:
                                    fdoc = json.loads(fp_p.read_text(encoding="utf-8"))
                                    grid = (fdoc.get("fingerprint") or {}).get("grid") or {}
                                    if "phase_sec" in grid:
                                        val_clocks[bid] = {"phase_sec": float(grid["phase_sec"])}
                                break
            if len(val_att_by_trial) != len(val_plan) or set(val_clocks.keys()) != set(
                (val_bs.get("blocks") or {}).keys()
            ):
                val_plan = val_att_by_trial = val_bs = val_clocks = None

        validate_blind_audition_queue_files(
            study_dir=self.study_dir,
            study_id=self.study_id,
            repo_root=self.repo_root,
            plan=val_plan,
            attempt_id_by_trial=val_att_by_trial,
            block_summary=val_bs,
            block_clocks=val_clocks,
            expected_guitar_sha256=val_gtr_sha,
        )

        self.public_queue = json.loads(
            (self.aud_dir / "public_queue.json").read_text(encoding="utf-8")
        )
        self._blind_key = json.loads(
            (self.aud_dir / "blind_key.json").read_text(encoding="utf-8")
        )
        self._lock = threading.RLock()
        self._writable_catalog: ExperimentCatalog | None = None
        self._audio_cache: dict[tuple[str, str], bytes] = {}

    def _read_catalog(self) -> ExperimentCatalog:
        """Open catalog read-only when catalog.sqlite exists so GETs never mutate SQLite/WAL."""
        if (self.experiments_root / "catalog.sqlite").is_file():
            return ExperimentCatalog(
                self.experiments_root, repo_root=self.repo_root, read_only=True
            )
        return self._write_catalog()

    def _write_catalog(self) -> ExperimentCatalog:
        if self._writable_catalog is None:
            self._writable_catalog = ExperimentCatalog(
                self.experiments_root, repo_root=self.repo_root, read_only=False
            )
        return self._writable_catalog

    @property
    def catalog(self) -> ExperimentCatalog:
        return self._read_catalog()

    def _ratings_by_clip(self) -> dict[str, dict[str, Any]]:
        rows = self._read_catalog().list_judgments(study_id=self.study_id)
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            cid = str(r["clip_id"])
            out[cid] = {
                "clip_id": cid,
                "pocket_verdict": r["pocket_verdict"],
                "persistence_verdict": r["persistence_verdict"],
                "musical_rating": r["musical_rating"],
                "artifacts_flag": r["artifacts_flag"],
                "response_ms": r["response_ms"],
                "notes": r["notes"],
                "updated_at": r["updated_at"],
            }
        return out

    def get_queue_payload(self) -> dict[str, Any]:
        """Return strictly blind queue payload unless full session has been explicitly revealed."""
        with self._lock:
            cat = self._read_catalog()
            ratings = self._ratings_by_clip()
            valid_ids = {str(c["clip_id"]) for c in self.public_queue["clips"]}
            rated_count = sum(1 for cid in valid_ids if cid in ratings)
            total = int(self.public_queue["total_clips"])
            revealed = bool(cat.is_session_revealed(self.study_id)) and rated_count >= total

            clips_out = []
            for c in self.public_queue["clips"]:
                cid = str(c["clip_id"])
                entry: dict[str, Any] = {
                    "clip_id": cid,
                    "index": int(c["index"]),
                    "rated": cid in ratings,
                    "rating": ratings.get(cid),
                }
                if revealed:
                    meta = self._blind_key["clips_by_id"][cid]
                    entry["revealed_identity"] = {
                        "block_id": meta["block_id"],
                        "prompt_label": meta["prompt_label"],
                        "seed": meta["seed"],
                        "arm": meta["arm"],
                        "arm_label": meta["arm_label"],
                        "is_hidden_repeat": meta["is_hidden_repeat"],
                        "repeat_of_clip_id": meta["repeat_of_clip_id"],
                        "primary_y": meta["primary_y"],
                    }
                clips_out.append(entry)

            payload: dict[str, Any] = {
                "study_id": self.study_id,
                "total_clips": total,
                "rated_count": rated_count,
                "can_reveal": rated_count >= total,
                "session_revealed": revealed,
                "blind_votes_frozen": revealed,
                "target_lufs": self.public_queue["target_lufs"],
                "true_peak_ceiling_dbtp": self.public_queue["true_peak_ceiling_dbtp"],
                "views": self.public_queue["views"],
                "default_view": self.public_queue["default_view"],
                "clips": clips_out,
            }
            if revealed:
                payload["repeat_consistency"] = _compute_repeat_consistency(
                    self._blind_key, ratings
                )
                payload["informed_notes"] = [
                    {
                        "note_id": n["note_id"],
                        "clip_id": n.get("clip_id"),
                        "event_type": n.get("event_type"),
                        "notes": n.get("notes", ""),
                        "created_at": n.get("created_at"),
                    }
                    for n in cat.list_informed_notes(study_id=self.study_id)
                ]
                bs_path = self.study_dir / "block_summary.json"
                if bs_path.is_file():
                    bs = json.loads(bs_path.read_text(encoding="utf-8"))
                    payload["paired_summary"] = {
                        "overall": bs.get("overall"),
                        "prompt_sensitivity": bs.get("prompt_sensitivity"),
                    }
            return payload

    def get_audio_wav(self, clip_id: str, view: str = "release") -> bytes:
        if clip_id not in self._blind_key["clips_by_id"]:
            raise KeyError(f"Unknown opaque clip_id: {clip_id!r}")
        if view not in VALID_VIEWS:
            raise ValueError(f"Invalid view: {view!r}")
        ck = (clip_id, view)
        if ck not in self._audio_cache:
            meta = self._blind_key["clips_by_id"][clip_id]
            band_path = (self.repo_root / str(meta["wav_relpath"])).resolve()
            gtr_rel = self._blind_key.get("guitar_loop_relpath")
            gtr_path = (self.repo_root / str(gtr_rel)).resolve() if gtr_rel else None
            wav_bytes, _info = render_audition_view_wav_bytes(
                band_wav_path=band_path,
                guitar_loop_wav_path=gtr_path,
                phase_sec=float(meta["phase_sec"]),
                view=view,
            )
            self._audio_cache[ck] = wav_bytes
        return self._audio_cache[ck]

    def submit_rating(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cat = self._write_catalog()
            if cat.is_session_revealed(self.study_id):
                raise SessionRevealedError(
                    "Blind votes are frozen after session reveal. Submit post-reveal "
                    "commentary via /api/informed_note instead."
                )
            cid = str(body.get("clip_id") or "")
            if cid not in self._blind_key["clips_by_id"]:
                raise KeyError(f"Unknown opaque clip_id: {cid!r}")
            pocket = str(body.get("pocket_verdict") or "").strip()
            if not pocket:
                raise ValueError("pocket_verdict is required")
            meta = self._blind_key["clips_by_id"][cid]
            persist_raw = str(body.get("persistence_verdict") or "").strip()
            musical_raw = str(body.get("musical_rating") or "").strip()
            cat.record_judgment(
                study_id=self.study_id,
                clip_id=cid,
                attempt_id=str(meta["attempt_id"]),
                trial_id=str(meta["trial_id"]),
                pocket_verdict=pocket,
                persistence_verdict=(persist_raw or None),
                musical_rating=(musical_raw or None),
                artifacts_flag=str(body.get("artifacts_flag") or "none"),
                response_ms=(
                    float(body["response_ms"]) if body.get("response_ms") is not None else None
                ),
                notes=str(body.get("notes") or ""),
            )
            return self.get_queue_payload()

    def submit_informed_note(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            cat = self._write_catalog()
            if not cat.is_session_revealed(self.study_id):
                return (
                    int(HTTPStatus.CONFLICT),
                    {
                        "error": "blind_lock_active",
                        "message": "Informed post-reveal notes are available only after reveal.",
                    },
                )
            cid_raw = body.get("clip_id")
            cid = str(cid_raw).strip() if cid_raw is not None and str(cid_raw).strip() else None
            if cid is not None and cid not in self._blind_key["clips_by_id"]:
                raise KeyError(f"Unknown opaque clip_id: {cid!r}")
            notes = str(body.get("notes") or "").strip()
            if not notes:
                raise ValueError("notes is required for informed commentary")
            cat.record_informed_note(
                study_id=self.study_id,
                clip_id=cid,
                notes=notes,
            )
            return int(HTTPStatus.OK), self.get_queue_payload()

    def reveal_session(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            cat = self._write_catalog()
            ratings = self._ratings_by_clip()
            valid_ids = {str(c["clip_id"]) for c in self.public_queue["clips"]}
            rated_count = sum(1 for cid in valid_ids if cid in ratings)
            total = int(self.public_queue["total_clips"])
            if rated_count < total:
                return (
                    int(HTTPStatus.CONFLICT),
                    {
                        "error": "blind_lock_active",
                        "message": (
                            f"Cannot reveal session until all clips are rated "
                            f"({rated_count}/{total} completed)."
                        ),
                        "rated_count": rated_count,
                        "total_clips": total,
                    },
                )
            cat.record_session_reveal(
                self.study_id,
                metadata={"rated_count": rated_count, "total_clips": total},
            )
            return int(HTTPStatus.OK), self.get_queue_payload()

    def handle_http_request(
        self, method: str, target: str, body_bytes: bytes = b""
    ) -> tuple[int, dict[str, str], bytes]:
        """Pure in-process HTTP router (delegated to by `ThreadingHTTPServer` & socket-free tests)."""
        parsed = urlparse(target)
        verb = method.upper()
        if verb == "GET":
            if parsed.path == "/":
                raw = _AUDITION_HTML.encode("utf-8")
                return (
                    int(HTTPStatus.OK),
                    {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"},
                    raw,
                )
            if parsed.path == "/api/queue":
                raw = json.dumps(self.get_queue_payload(), indent=2).encode("utf-8")
                return (
                    int(HTTPStatus.OK),
                    {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                    raw,
                )
            if parsed.path.startswith("/api/audio/"):
                cid = parsed.path[len("/api/audio/") :]
                qs = parse_qs(parsed.query)
                view = (qs.get("view") or ["release"])[0]
                try:
                    wav_bytes = self.get_audio_wav(cid, view=view)
                except (KeyError, FileNotFoundError) as exc:
                    return (
                        int(HTTPStatus.NOT_FOUND),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                except ValueError as exc:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                return (
                    int(HTTPStatus.OK),
                    {
                        "Content-Type": "audio/wav",
                        "Content-Disposition": f'inline; filename="{cid}.wav"',
                        "Cache-Control": "no-store",
                    },
                    wav_bytes,
                )
            return (
                int(HTTPStatus.NOT_FOUND),
                {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                json.dumps({"error": "not_found"}).encode("utf-8"),
            )
        if verb == "POST":
            if parsed.path == "/api/rate":
                try:
                    body = json.loads((body_bytes or b"{}").decode("utf-8"))
                    out = self.submit_rating(body)
                except SessionRevealedError as exc:
                    return (
                        int(HTTPStatus.CONFLICT),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps(
                            {"error": "session_already_revealed", "message": str(exc)}
                        ).encode("utf-8"),
                    )
                except KeyError as exc:
                    return (
                        int(HTTPStatus.NOT_FOUND),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                except Exception as exc:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                return (
                    int(HTTPStatus.OK),
                    {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                    json.dumps(out, indent=2).encode("utf-8"),
                )
            if parsed.path == "/api/informed_note":
                try:
                    body = json.loads((body_bytes or b"{}").decode("utf-8"))
                    code, out = self.submit_informed_note(body)
                except KeyError as exc:
                    return (
                        int(HTTPStatus.NOT_FOUND),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                except Exception as exc:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                    )
                return (
                    code,
                    {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                    json.dumps(out, indent=2).encode("utf-8"),
                )
            if parsed.path == "/api/reveal_session":
                code, out = self.reveal_session()
                return (
                    code,
                    {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
                    json.dumps(out, indent=2).encode("utf-8"),
                )
        return (
            int(HTTPStatus.NOT_FOUND),
            {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"},
            json.dumps({"error": "not_found"}).encode("utf-8"),
        )


_AUDITION_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MRT3 Phase 5 · Blind Audition</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #111318;
         color: #e6e9ef; max-width: 820px; margin: 28px auto; padding: 0 18px; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  .sub { color: #9aa4b2; font-size: 13px; margin-bottom: 18px; }
  .card { background: #191d26; border: 1px solid #2b3140; border-radius: 10px;
          padding: 18px; margin-bottom: 16px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 10px 0; }
  button { background: #262d3d; color: #e6e9ef; border: 1px solid #3c465c;
           border-radius: 6px; padding: 7px 13px; cursor: pointer; font-size: 13px; }
  button.active, button.primary { background: #3b6ef6; border-color: #5b87ff; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  select, textarea { background: #111318; color: #e6e9ef; border: 1px solid #3c465c;
                     border-radius: 6px; padding: 7px; font-size: 13px; }
  textarea { width: 100%; box-sizing: border-box; min-height: 56px; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 999px;
          font-size: 12px; background: #232a3a; color: #b9c4d6; }
  .pill.done { background: #1b3b2c; color: #7ee2b8; }
  .pill.frozen { background: #3b2a1b; color: #f6c47e; }
  .err { display: none; background: #3c1e24; border: 1px solid #8c3543; color: #ffd0d8;
         border-radius: 6px; padding: 8px 12px; font-size: 13px; margin: 10px 0; }
  select:disabled, textarea:disabled { opacity: 0.55; cursor: not-allowed; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }
  th, td { border-bottom: 1px solid #2b3140; padding: 7px 6px; text-align: left; }
</style>
</head>
<body>
  <h1>MRT3 Phase 5 · Full-Session Blind Audition</h1>
  <div class="sub" id="statusLine">Loading opaque queue…</div>
  <div class="err" id="errorBanner"></div>

  <div class="card" id="playerCard">
    <div class="row" style="justify-content:space-between;">
      <div><strong id="clipLabel">—</strong> <span class="pill" id="clipBadge">Unrated</span> <span class="pill frozen" id="frozenBadge" style="display:none;">Blind Votes Frozen</span></div>
      <div class="row">
        <button onclick="prevClip()">← Prev</button>
        <button onclick="nextClip()">Next →</button>
      </div>
    </div>
    <div class="row">
      <span>View:</span>
      <button id="v_release" onclick="setView('release')">1 · Release (Bars 12–14)</button>
      <button id="v_full" onclick="setView('full')">2 · Full (Bars 5–14)</button>
      <button id="v_with_guitar" onclick="setView('with_guitar')" title="Added phase-adjusted synthetic guide (listening context only)">3 · With Guitar (Context Only)</button>
    </div>
    <audio id="player" controls style="width:100%; margin: 10px 0;"></audio>

    <div class="row">
      <label>Pocket / Groove Change:
        <select id="pocket">
          <option value="">-- select --</option>
          <option value="uncertain">Uncertain / hard to tell</option>
          <option value="none">None / unchanged groove</option>
          <option value="subtle_shift">Subtle shift / punctuation</option>
          <option value="clear_new_pocket">Clear new pocket / feel</option>
          <option value="musical_space">Opened musical space</option>
          <option value="degraded">Degraded / stiff / lost groove</option>
        </select>
      </label>
      <label>Persistence (Bars 12–14):
        <select id="persist">
          <option value="">-- select --</option>
          <option value="unknown">Uncertain</option>
          <option value="none">Reverted immediately</option>
          <option value="brief">Brief (1 bar)</option>
          <option value="sustained">Sustained (2–3+ bars)</option>
        </select>
      </label>
    </div>
    <div class="row">
      <label>Musical Quality:
        <select id="musical">
          <option value="neutral">Neutral</option>
          <option value="prefer">Would play with this</option>
          <option value="strong_prefer">Strong favorite</option>
          <option value="reject">Would not play with this</option>
        </select>
      </label>
      <label>Artifacts:
        <select id="artifacts">
          <option value="none">None</option>
          <option value="mild">Mild</option>
          <option value="drone_or_clip">Drone / squeal / clip</option>
        </select>
      </label>
    </div>
    <textarea id="notes" placeholder="Optional listening notes (blind)…"></textarea>
    <div class="row" style="justify-content:space-between; margin-top:12px;">
      <button id="saveBtn" class="primary" onclick="saveRating()">Save Blind Rating</button>
      <button id="revealBtn" disabled onclick="revealSession()">Reveal Session (Locked)</button>
    </div>
  </div>

  <div class="card" id="revealCard" style="display:none;">
    <h2 style="font-size:16px; margin-top:0;">Unblinded Session Results (Pre-Reveal Votes Frozen)</h2>
    <div id="revealBody"></div>
    <div style="margin-top:14px; border-top:1px solid #2b3140; padding-top:12px;">
      <h3 style="font-size:14px; margin:0 0 8px 0;">Post-Reveal Informed Commentary (Separate from Blind Votes)</h3>
      <textarea id="informedNote" placeholder="Optional post-reveal informed note for current clip…"></textarea>
      <div class="row"><button id="informedSaveBtn" onclick="saveInformedNote()">Append Informed Note</button></div>
    </div>
  </div>

<script>
let state = null;
let idx = 0;
let view = 'release';
let loadedAt = performance.now();

function showError(msg) {
  const el = document.getElementById('errorBanner');
  if (!msg) { el.style.display = 'none'; el.textContent = ''; return; }
  el.textContent = msg;
  el.style.display = 'block';
}

async function fetchQueue() {
  const res = await fetch('/api/queue');
  state = await res.json();
  render();
}

function setView(v) {
  view = v;
  ['release','full','with_guitar'].forEach(k => {
    document.getElementById('v_' + k).classList.toggle('active', k === view);
  });
  loadAudio();
}

function loadAudio() {
  if (!state || !state.clips.length) return;
  const clip = state.clips[idx];
  const player = document.getElementById('player');
  player.src = `/api/audio/${clip.clip_id}?view=${encodeURIComponent(view)}`;
  loadedAt = performance.now();
}

function render() {
  if (!state) return;
  const frozen = Boolean(state.session_revealed);
  document.getElementById('statusLine').textContent =
    `Study: ${state.study_id} · Rated ${state.rated_count}/${state.total_clips} · ` +
    `Loudness-matched ${state.target_lufs} LUFS (<= ${state.true_peak_ceiling_dbtp} dBTP) · ` +
    (frozen ? 'SESSION REVEALED (BLIND VOTES FROZEN)' : 'STRICT BLIND LOCK ACTIVE');

  const clip = state.clips[idx];
  document.getElementById('clipLabel').textContent =
    `Clip ${clip.index}/${state.total_clips} · ${clip.clip_id}`;
  const badge = document.getElementById('clipBadge');
  badge.textContent = clip.rated ? 'Rated' : 'Unrated';
  badge.classList.toggle('done', clip.rated);
  document.getElementById('frozenBadge').style.display = frozen ? 'inline-block' : 'none';

  const r = clip.rating || {};
  document.getElementById('pocket').value = r.pocket_verdict || '';
  document.getElementById('persist').value = r.persistence_verdict || '';
  document.getElementById('musical').value = r.musical_rating || 'neutral';
  document.getElementById('artifacts').value = r.artifacts_flag || 'none';
  document.getElementById('notes').value = r.notes || '';

  // Freeze all blind inputs & Save button once revealed
  ['pocket', 'persist', 'musical', 'artifacts', 'notes', 'saveBtn'].forEach(id => {
    document.getElementById(id).disabled = frozen;
  });

  const revBtn = document.getElementById('revealBtn');
  revBtn.disabled = !state.can_reveal || frozen;
  revBtn.textContent = frozen
    ? 'Session Revealed (Votes Frozen)'
    : (state.can_reveal ? 'Reveal Full Session' : `Reveal Locked (${state.rated_count}/${state.total_clips})`);

  setView(view);

  const revCard = document.getElementById('revealCard');
  if (frozen) {
    revCard.style.display = 'block';
    let html = '<table><tr><th>Clip</th><th>Block</th><th>Arm</th><th>Repeat</th><th>Y</th><th>Pocket</th><th>Persistence</th><th>Musical</th></tr>';
    for (const c of state.clips) {
      const id = c.revealed_identity || {};
      const rt = c.rating || {};
      html += `<tr><td>${c.clip_id}</td><td>${id.block_id}</td><td>${id.arm}</td>` +
        `<td>${id.is_hidden_repeat ? 'repeat of ' + id.repeat_of_clip_id : ''}</td>` +
        `<td>${id.primary_y ?? 'n/a'}</td><td>${rt.pocket_verdict || ''}</td>` +
        `<td>${rt.persistence_verdict || '—'}</td><td>${rt.musical_rating || ''}</td></tr>`;
    }
    html += '</table>';
    if (state.repeat_consistency && state.repeat_consistency.length) {
      html += '<p><strong>Hidden Repeat Consistency (Pre-Reveal):</strong> ' +
        state.repeat_consistency.map(x =>
          `${x.block_id}/${x.arm}: pocket=${x.pocket_agreement}, ` +
          `persist=${x.persistence_evaluable ? x.persistence_agreement : 'n/a (missing)'}`
        ).join(' · ') + '</p>';
    }
    document.getElementById('revealBody').innerHTML = html;
  } else {
    revCard.style.display = 'none';
  }
}

async function saveRating() {
  if (!state || state.session_revealed) {
    showError('Blind votes are frozen after session reveal.');
    return;
  }
  showError('');
  const clip = state.clips[idx];
  const pocket = document.getElementById('pocket').value;
  if (!pocket) { showError('Select a Pocket / Groove Change verdict first (or Uncertain).'); return; }
  try {
    const res = await fetch('/api/rate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        clip_id: clip.clip_id,
        pocket_verdict: pocket,
        persistence_verdict: document.getElementById('persist').value,
        musical_rating: document.getElementById('musical').value,
        artifacts_flag: document.getElementById('artifacts').value,
        response_ms: Math.round(performance.now() - loadedAt),
        notes: document.getElementById('notes').value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.message || data.error || `Save failed (HTTP ${res.status})`);
      if (res.status === 409) { await fetchQueue(); }
      return;
    }
    state = data;
    if (idx + 1 < state.clips.length) idx += 1;
    render();
  } catch (err) {
    showError(`Network error while saving rating: ${err}`);
  }
}

async function saveInformedNote() {
  if (!state || !state.session_revealed) return;
  const note = document.getElementById('informedNote').value.trim();
  if (!note) { showError('Enter post-reveal commentary before appending.'); return; }
  showError('');
  const clip = state.clips[idx];
  const res = await fetch('/api/informed_note', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ clip_id: clip.clip_id, notes: note }),
  });
  const data = await res.json();
  if (!res.ok) { showError(data.message || data.error || `Save failed (HTTP ${res.status})`); return; }
  document.getElementById('informedNote').value = '';
  state = data;
  render();
}

async function revealSession() {
  showError('');
  const res = await fetch('/api/reveal_session', { method: 'POST' });
  const data = await res.json();
  if (!res.ok) { showError(data.message || 'Cannot reveal yet'); return; }
  state = data;
  render();
}

function prevClip() { if (idx > 0) { idx -= 1; render(); } }
function nextClip() { if (state && idx + 1 < state.clips.length) { idx += 1; render(); } }

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
  if (e.key === '1') setView('release');
  if (e.key === '2') setView('full');
  if (e.key === '3') setView('with_guitar');
  if (e.code === 'Space') {
    e.preventDefault();
    const p = document.getElementById('player');
    if (p.paused) p.play(); else p.pause();
  }
});

fetchQueue();
</script>
</body>
</html>
"""


def make_audition_http_server(
    app: BlindAuditionApp,
    *,
    host: str = DEFAULT_AUDITION_HOST,
    port: int = DEFAULT_AUDITION_PORT,
) -> ThreadingHTTPServer:
    """Create a loopback-only `ThreadingHTTPServer` bound to `127.0.0.1`."""
    assert host == "127.0.0.1", f"Blind audition server must bind loopback 127.0.0.1, got {host!r}"

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body_raw = self.rfile.read(length) if length > 0 else b""
            code, headers, raw = app.handle_http_request(method, self.path, body_raw)
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return ThreadingHTTPServer((host, int(port)), _Handler)
