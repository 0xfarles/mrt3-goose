# ruff: noqa: E501
"""Full-session blind listening & optional locked rescue server for Discovery Pilot (§1).

Implements `MRT3_JAM_DISCOVERY_RESEARCH.md` §1 Blind Ballot & Codex D0/Rev 2 invariants:
  1. Primary `[0, 24) s` queue (`12` opaque `disc_<8hex>` presentations): all `10` primary
     musical takes (`A1` warm-reset repeat strictly excluded!) + `2` hidden exact repeats
     (1 per context), deterministically shuffled with `>= 4`-position repeat separation
     and `Part 1 (1-6) -> Break -> Part 2 (7-12)` pacing.
  2. Durable pre-reveal `session_lock` (`POST /api/lock_primary`) freezing all `12/12`
     primary answers atomically under the catalog judgment lock before opening optional
     exploratory `[4, 28) s` rescue (`0` new renders).
  3. Blind vs. informed rescue isolation:
       - Premature rescue access returns `409 Conflict` until primary is durably locked.
       - Starting rescue BEFORE reveal enters **blind rescue**, withholding BOTH primary
         and rescue mappings until rescue is completed (`10/10`) or explicitly abandoned.
       - Starting rescue AFTER reveal explicitly labels every rescue record `informed`.
       - Rescue writes strictly to `judgments/<study_id>__rescue_4_28.judgments.jsonl`.
  4. Server-enforced `>= 20.0 s` contiguous Keep span (UI defaults to full `[0.0, 24.0] s`),
     storing both excerpt-local bounds and parent-timeline bounds (`+4.0 s` offset on rescue),
     `same_idea_as_clip_id` ear deduplication, `"neither"` comparison support, hidden-repeat
     Keep/Pass reversal detection (using first occurrence for yield & flagging concealed
     re-listen / inconclusive ranking), and strictly output-driven `-21.0 LUFS / -1.0 dBTP`
     loudness matching (`gain == 0` on exact silence, `gain <= 0` on quiet audio allowing
     `-1.0 dBTP` transient attenuation).
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, read_audio_stereo_48k
from mrt3_goose.experiments.audition import (
    TARGET_AUDITION_LUFS,
    TRUE_PEAK_CEILING_DBTP,
    _apply_edge_fade_48k,
    _sample_peak_and_rms_dbfs,
    loudness_match_48k,
)
from mrt3_goose.experiments.catalog import (
    ExperimentCatalog,
    SessionLockedError,
    SessionRevealedError,
)
from mrt3_goose.experiments.lufs import true_peak_dbfs_48k
from mrt3_goose.experiments.schema import (
    atomic_write_json,
    canonical_json_bytes,
    relpath_str,
)

DEFAULT_DISCOVERY_AUDITION_HOST = "127.0.0.1"
DEFAULT_DISCOVERY_AUDITION_PORT = 8790

PRIMARY_QUEUE_SCHEMA = "mrt3.experiment.discovery_audition_queue.v1"
PRIMARY_KEY_SCHEMA = "mrt3.experiment.discovery_blind_key.v1"
RESCUE_QUEUE_SCHEMA = "mrt3.experiment.discovery_rescue_queue.v1"
RESCUE_KEY_SCHEMA = "mrt3.experiment.discovery_rescue_key.v1"
DISCOVERY_BALLOT_SCHEMA = "mrt3.experiment.discovery_ballot.v1"

PRIMARY_START_SEC = 0.0
PRIMARY_END_SEC = 24.0
PRIMARY_START_FRAME = 0
PRIMARY_END_FRAME = int(round(PRIMARY_END_SEC * TARGET_SAMPLE_RATE))  # 1,152,000

RESCUE_START_SEC = 4.0
RESCUE_END_SEC = 28.0
RESCUE_START_FRAME = int(round(RESCUE_START_SEC * TARGET_SAMPLE_RATE))  # 192,000
RESCUE_END_FRAME = int(round(RESCUE_END_SEC * TARGET_SAMPLE_RATE))  # 1,344,000

EXCERPT_DURATION_SEC = 24.0
MIN_KEEP_SPAN_SEC = 20.0
MIN_REPEAT_SEPARATION = 4

VALID_VERDICTS: tuple[str, ...] = ("keep", "maybe", "pass", "cannot_judge")
VALID_ROOM_FOR_GUITAR: tuple[str, ...] = ("spacious", "usable", "crowded", "uncertain")
VALID_DISTINCTIVE_GROOVE: tuple[str, ...] = ("distinctive", "ok", "generic", "none")
VALID_HARMONIC_CONFIDENCE: tuple[str, ...] = ("confident", "usable", "ambiguous", "clashing")
VALID_VETO_FLAGS: tuple[str, ...] = (
    "silence",
    "slow_start",
    "drone_or_squeal",
    "uninvited_lead_or_vocals",
    "poor_harmony",
    "boring_valid",
    "other_veto",
)

_PRIMARY_CLIP_ID_RE = re.compile(r"^disc_[0-9a-f]{8}$")
_RESCUE_CLIP_ID_RE = re.compile(r"^disc_r_[0-9a-f]{8}$")
_DISCOVERY_ID_ANY_RE = re.compile(r"\bdisc_(?:r_|c_)?[0-9a-f]{8}\b")

_FORBIDDEN_PUBLIC_TERMS: tuple[str, ...] = (
    "ctx_i",
    "ctx_ii",
    "anchor_a",
    "contrast_b",
    "seed_42",
    "seed_1337",
    "big modern",
    "jive i",
    "good2b",
    "is_hidden_repeat",
    "gate_warm_repeat",
    "arm_z",
    "arm_p",
    "arm_k",
    "arm_pk",
    "arm_t",
    "drums_taper",
    "silence_4bar",
)


def rescue_study_namespace(study_id: str) -> str:
    return f"{study_id}__rescue_4_28"


def _opaque_primary_id(study_id: str, salt: str) -> str:
    digest = hashlib.sha256(f"{study_id}::disc_primary::{salt}".encode()).hexdigest()
    return f"disc_{digest[:8]}"


def _opaque_rescue_id(study_id: str, salt: str) -> str:
    digest = hashlib.sha256(f"{study_id}::disc_rescue::{salt}".encode()).hexdigest()
    return f"disc_r_{digest[:8]}"


def _shuffle_with_repeat_separation(
    ordered_ids: list[str],
    repeat_pairs: list[tuple[str, str]],
    *,
    study_id: str,
    min_sep: int = MIN_REPEAT_SEPARATION,
) -> list[str]:
    """Deterministically shuffle 12 presentations ensuring `abs(pos_rep - pos_prim) >= min_sep`."""
    base_seed = int(hashlib.sha256(f"{study_id}::disc_shuffle".encode()).hexdigest()[:12], 16)
    for attempt in range(10_000):
        rng = random.Random(base_seed + attempt)
        cand = list(ordered_ids)
        rng.shuffle(cand)
        pos = {cid: idx for idx, cid in enumerate(cand)}
        if all(abs(pos[rep] - pos[prim]) >= min_sep for prim, rep in repeat_pairs):
            return cand
    raise RuntimeError("Failed to find deterministic shuffle satisfying repeat separation >= 4")


def render_discovery_excerpt_wav_bytes(
    *,
    band_wav_path: Path,
    window_kind: str = "primary_0_24",
    target_lufs: float = TARGET_AUDITION_LUFS,
    true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> tuple[bytes, dict[str, Any]]:
    """Slice exact `[0, 24) s` or `[4, 28) s` band-only audio & apply output-driven loudness match.

    Strictly operates on output audio alone (never by guide arm identity):
      - Exact digital silence (`peak == 0`) -> `gain_db == 0.0`
      - Very quiet / below-gate / near-silence -> `gain_db <= 0.0` (never boosts noise;
        permits negative attenuation to enforce delivered `-1.0 dBTP` ceiling on rare spikes!)
      - Audible -> `-21.0 LUFS` constant gain bounded by `+18 dB` makeup & `-1.0 dBTP` ceiling.
    """
    if window_kind == "primary_0_24":
        s0, s1 = PRIMARY_START_FRAME, PRIMARY_END_FRAME
        t0_sec, t1_sec = PRIMARY_START_SEC, PRIMARY_END_SEC
    elif window_kind == "rescue_4_28":
        s0, s1 = RESCUE_START_FRAME, RESCUE_END_FRAME
        t0_sec, t1_sec = RESCUE_START_SEC, RESCUE_END_SEC
    else:
        raise ValueError(f"Unsupported discovery excerpt window_kind: {window_kind!r}")

    band, sr = read_audio_stereo_48k(band_wav_path)
    if sr != TARGET_SAMPLE_RATE or band.ndim != 2 or band.shape[1] != TARGET_CHANNELS:
        raise ValueError(f"Invalid band WAV format in {band_wav_path}: sr={sr}, shape={band.shape}")
    if not np.isfinite(band).all():
        raise ValueError(f"Hazardous non-finite samples detected in {band_wav_path}")
    if band.shape[0] < s1:
        raise ValueError(
            f"Band WAV too short ({band.shape[0]} frames) for [{s0}, {s1}) excerpt"
        )

    seg = np.ascontiguousarray(band[s0:s1], dtype=np.float32)
    # Apply subtle 10 ms edge fade only on nonzero excerpts (exact digital silence stays exact zero!)
    if float(np.max(np.abs(seg))) > 0.0:
        seg = _apply_edge_fade_48k(seg, fade_ms=10.0)

    matched, lufs_meta = loudness_match_48k(
        seg,
        target_lufs=target_lufs,
        true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
    )
    if lufs_meta["signal_class"] == "silent":
        assert float(lufs_meta["gain_db"]) == 0.0
    elif lufs_meta["signal_class"] in {"below_gate", "near_silence"}:
        assert float(lufs_meta["gain_db"]) <= 0.0

    buf = io.BytesIO()
    sf.write(buf, matched, TARGET_SAMPLE_RATE, subtype="PCM_16", format="WAV")
    wav_bytes = buf.getvalue()
    deliv_pcm, deliv_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    assert deliv_sr == TARGET_SAMPLE_RATE and deliv_pcm.shape == (s1 - s0, TARGET_CHANNELS)
    deliv_sp_db, deliv_rms_db = _sample_peak_and_rms_dbfs(deliv_pcm)
    deliv_tp_db = (
        round(float(true_peak_dbfs_48k(deliv_pcm)), 3) if deliv_sp_db is not None else None
    )
    # Post-PCM16 decode trim guard (protects against PCM16 quantization overshoot above -1.0 dBTP)
    if deliv_tp_db is not None and deliv_tp_db > float(true_peak_ceiling_dbtp):
        trim_db = (float(true_peak_ceiling_dbtp) - deliv_tp_db) - 0.02
        trimmed = np.clip(
            matched.astype(np.float64) * float(10.0 ** (trim_db / 20.0)), -1.0, 1.0
        ).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, trimmed, TARGET_SAMPLE_RATE, subtype="PCM_16", format="WAV")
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
        "window_kind": window_kind,
        "start_sec": t0_sec,
        "end_sec": t1_sec,
        "start_frame": s0,
        "end_frame": s1,
        "duration_sec": EXCERPT_DURATION_SEC,
        "delivered_sample_peak_dbfs": deliv_sp_db,
        "delivered_true_peak_dbtp": deliv_tp_db,
        "delivered_rms_dbfs": deliv_rms_db,
        **lufs_meta,
    }


def build_discovery_audition_specs(
    *,
    study_dir: Path,
    study_id: str,
    plan: list[dict[str, Any]],
    attempt_id_by_trial: dict[str, str],
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Pure zero-I/O deterministic builder for primary `[0, 24) s` & rescue `[4, 28) s` queues.

    Strictly includes ONLY the 10 musical takes (`is_gate_repeat == False`) — `A1` is NEVER
    included! Selects 1 hidden repeat per context deterministically and enforces `>= 4`
    positions between every primary and its hidden repeat.
    """
    sdir = Path(study_dir).resolve()
    root = Path(repo_root).resolve()

    musical_rows = [r for r in plan if not bool(r.get("is_gate_repeat", False))]
    assert len(musical_rows) == 10, f"Expected 10 musical takes, got {len(musical_rows)}"

    by_context: dict[str, list[dict[str, Any]]] = {"ctx_I": [], "ctx_II": []}
    for tr in musical_rows:
        ctx = str(tr["block_id"])
        assert ctx in by_context, f"Unexpected discovery context: {ctx!r}"
        by_context[ctx].append(tr)
    for ctx in ("ctx_I", "ctx_II"):
        by_context[ctx].sort(key=lambda r: ("Z", "P", "K", "PK", "T").index(str(r["arm"])))
        assert len(by_context[ctx]) == 5

    # Select 1 hidden exact repeat per context via independent concealed RNG
    rep_seed = int(hashlib.sha256(f"{study_id}::disc_repeat_select".encode()).hexdigest()[:12], 16)
    rep_rng = random.Random(rep_seed)
    chosen_repeat_tids: dict[str, str] = {}
    for ctx in ("ctx_I", "ctx_II"):
        chosen = rep_rng.choice(by_context[ctx])
        chosen_repeat_tids[ctx] = str(chosen["trial_id"])

    primary_entries: list[dict[str, Any]] = []
    primary_id_by_tid: dict[str, str] = {}
    repeat_pairs: list[tuple[str, str]] = []
    rescue_entries: list[dict[str, Any]] = []

    for ctx in ("ctx_I", "ctx_II"):
        for tr in by_context[ctx]:
            tid = str(tr["trial_id"])
            aid = str(attempt_id_by_trial[tid])
            arm = str(tr["arm"])
            seed = int(tr["seed"])
            take_stem = f"{seed}_{ctx}_{arm}"
            wav_path = sdir / "mlx_renders" / ctx / arm / f"{take_stem}.wav"
            wav_rel = relpath_str(wav_path, root)

            cid = _opaque_primary_id(study_id, f"primary::{tid}::{aid}")
            primary_id_by_tid[tid] = cid
            entry = {
                "clip_id": cid,
                "trial_id": tid,
                "attempt_id": aid,
                "context_id": ctx,
                "prompt_key": str(tr["prompt_key"]),
                "prompt_label": str(tr.get("prompt_label") or tr["prompt_key"]),
                "seed": seed,
                "arm": arm,
                "wav_relpath": wav_rel,
                "is_hidden_repeat": False,
                "repeat_of_clip_id": None,
                "window_kind": "primary_0_24",
                "excerpt_start_sec": PRIMARY_START_SEC,
                "excerpt_end_sec": PRIMARY_END_SEC,
            }
            primary_entries.append(entry)

            rcid = _opaque_rescue_id(study_id, f"rescue::{tid}::{aid}")
            rescue_entries.append(
                {
                    "clip_id": rcid,
                    "primary_clip_id": cid,
                    "trial_id": tid,
                    "attempt_id": aid,
                    "context_id": ctx,
                    "prompt_key": str(tr["prompt_key"]),
                    "prompt_label": str(tr.get("prompt_label") or tr["prompt_key"]),
                    "seed": seed,
                    "arm": arm,
                    "wav_relpath": wav_rel,
                    "window_kind": "rescue_4_28",
                    "excerpt_start_sec": RESCUE_START_SEC,
                    "excerpt_end_sec": RESCUE_END_SEC,
                }
            )

    for ctx in ("ctx_I", "ctx_II"):
        rep_tid = chosen_repeat_tids[ctx]
        orig_cid = primary_id_by_tid[rep_tid]
        orig = next(e for e in primary_entries if e["clip_id"] == orig_cid)
        rep_cid = _opaque_primary_id(study_id, f"repeat::{rep_tid}::{orig['attempt_id']}")
        primary_entries.append(
            {
                **orig,
                "clip_id": rep_cid,
                "is_hidden_repeat": True,
                "repeat_of_clip_id": orig_cid,
            }
        )
        repeat_pairs.append((orig_cid, rep_cid))

    ordered_primary_ids = [e["clip_id"] for e in primary_entries]
    shuffled_primary_ids = _shuffle_with_repeat_separation(
        ordered_primary_ids, repeat_pairs, study_id=study_id, min_sep=MIN_REPEAT_SEPARATION
    )
    primary_by_id = {e["clip_id"]: e for e in primary_entries}

    # Independent shuffle for optional `[4, 28) s` rescue queue
    rescue_seed = int(hashlib.sha256(f"{study_id}::disc_rescue_shuffle".encode()).hexdigest()[:12], 16)
    rescue_ids = [e["clip_id"] for e in rescue_entries]
    random.Random(rescue_seed).shuffle(rescue_ids)
    rescue_by_id = {e["clip_id"]: e for e in rescue_entries}

    primary_public = {
        "schema": PRIMARY_QUEUE_SCHEMA,
        "study_id": study_id,
        "window_kind": "primary_0_24",
        "window_sec": [PRIMARY_START_SEC, PRIMARY_END_SEC],
        "min_keep_span_sec": MIN_KEEP_SPAN_SEC,
        "default_span_sec": [0.0, EXCERPT_DURATION_SEC],
        "target_lufs": TARGET_AUDITION_LUFS,
        "true_peak_ceiling_dbtp": TRUE_PEAK_CEILING_DBTP,
        "full_session_blind_lock": True,
        "pre_reveal_lock_supported": True,
        "break_after_index": 6,
        "total_clips": len(shuffled_primary_ids),
        "hidden_repeats_count": len(repeat_pairs),
        "clips": [
            {
                "clip_id": cid,
                "index": idx,
                "part": 1 if idx <= 6 else 2,
            }
            for idx, cid in enumerate(shuffled_primary_ids, 1)
        ],
    }
    primary_key = {
        "schema": PRIMARY_KEY_SCHEMA,
        "study_id": study_id,
        "total_clips": len(shuffled_primary_ids),
        "hidden_repeats_count": len(repeat_pairs),
        "min_repeat_separation": MIN_REPEAT_SEPARATION,
        "gate_repeat_excluded": True,
        "clips_by_id": {cid: primary_by_id[cid] for cid in shuffled_primary_ids},
    }

    rescue_public = {
        "schema": RESCUE_QUEUE_SCHEMA,
        "study_id": study_id,
        "rescue_study_id": rescue_study_namespace(study_id),
        "window_kind": "rescue_4_28",
        "window_sec": [RESCUE_START_SEC, RESCUE_END_SEC],
        "min_keep_span_sec": MIN_KEEP_SPAN_SEC,
        "default_span_sec": [0.0, EXCERPT_DURATION_SEC],
        "target_lufs": TARGET_AUDITION_LUFS,
        "true_peak_ceiling_dbtp": TRUE_PEAK_CEILING_DBTP,
        "requires_primary_locked": True,
        "total_clips": len(rescue_ids),
        "clips": [
            {"clip_id": cid, "index": idx} for idx, cid in enumerate(rescue_ids, 1)
        ],
    }
    rescue_key = {
        "schema": RESCUE_KEY_SCHEMA,
        "study_id": study_id,
        "rescue_study_id": rescue_study_namespace(study_id),
        "total_clips": len(rescue_ids),
        "clips_by_id": {cid: rescue_by_id[cid] for cid in rescue_ids},
    }
    return primary_public, primary_key, rescue_public, rescue_key


def prepare_discovery_audition_queues(
    *,
    study_dir: Path,
    study_id: str,
    plan: list[dict[str, Any]],
    attempt_id_by_trial: dict[str, str],
    repo_root: Path,
) -> dict[str, Any]:
    """Persist immutable primary & rescue audition queues/keys under `<study_dir>/audition/`."""
    sdir = Path(study_dir).resolve()
    root = Path(repo_root).resolve()
    aud_dir = sdir / "audition"
    aud_dir.mkdir(parents=True, exist_ok=True)

    p_pub, p_key, r_pub, r_key = build_discovery_audition_specs(
        study_dir=sdir,
        study_id=study_id,
        plan=plan,
        attempt_id_by_trial=attempt_id_by_trial,
        repo_root=root,
    )
    atomic_write_json(aud_dir / "public_queue.json", p_pub)
    atomic_write_json(aud_dir / "blind_key.json", p_key)
    atomic_write_json(aud_dir / "rescue_queue.json", r_pub)
    atomic_write_json(aud_dir / "rescue_blind_key.json", r_key)
    return {
        "study_id": study_id,
        "primary_total_clips": int(p_pub["total_clips"]),
        "primary_hidden_repeats": int(p_pub["hidden_repeats_count"]),
        "rescue_total_clips": int(r_pub["total_clips"]),
        "target_lufs": float(p_pub["target_lufs"]),
        "true_peak_ceiling_dbtp": float(p_pub["true_peak_ceiling_dbtp"]),
        "public_queue_relpath": relpath_str(aud_dir / "public_queue.json", root),
        "blind_key_relpath": relpath_str(aud_dir / "blind_key.json", root),
        "rescue_queue_relpath": relpath_str(aud_dir / "rescue_queue.json", root),
        "rescue_key_relpath": relpath_str(aud_dir / "rescue_blind_key.json", root),
    }


def validate_discovery_audition_files(
    *,
    study_dir: Path,
    study_id: str,
    repo_root: Path,
    plan: list[dict[str, Any]] | None = None,
    attempt_id_by_trial: dict[str, str] | None = None,
) -> dict[str, int]:
    """Strictly read-only validator for primary & rescue queues/keys (zero mapping leakage)."""
    sdir = Path(study_dir).resolve()
    root = Path(repo_root).resolve()
    aud = sdir / "audition"
    p_pub_p = aud / "public_queue.json"
    p_key_p = aud / "blind_key.json"
    r_pub_p = aud / "rescue_queue.json"
    r_key_p = aud / "rescue_blind_key.json"
    for p in (p_pub_p, p_key_p, r_pub_p, r_key_p):
        if not p.is_file():
            raise ValueError("Missing required discovery blind audition file")

    p_pub_txt = p_pub_p.read_text(encoding="utf-8")
    r_pub_txt = r_pub_p.read_text(encoding="utf-8")
    for raw_txt in (p_pub_txt, r_pub_txt):
        low = raw_txt.lower()
        for term in _FORBIDDEN_PUBLIC_TERMS:
            if term in low:
                raise ValueError("Discovery public audition queue contains forbidden unblinded term")

    p_pub = json.loads(p_pub_txt)
    p_key = json.loads(p_key_p.read_text(encoding="utf-8"))
    r_pub = json.loads(r_pub_txt)
    r_key = json.loads(r_key_p.read_text(encoding="utf-8"))

    if p_pub.get("schema") != PRIMARY_QUEUE_SCHEMA or p_pub.get("study_id") != study_id:
        raise ValueError("Invalid discovery primary public_queue header")
    if p_key.get("schema") != PRIMARY_KEY_SCHEMA or p_key.get("study_id") != study_id:
        raise ValueError("Invalid discovery primary blind_key header")
    if r_pub.get("schema") != RESCUE_QUEUE_SCHEMA or r_pub.get("study_id") != study_id:
        raise ValueError("Invalid discovery rescue queue header")
    if r_key.get("schema") != RESCUE_KEY_SCHEMA or r_key.get("study_id") != study_id:
        raise ValueError("Invalid discovery rescue key header")

    p_clips = p_pub.get("clips")
    if not isinstance(p_clips, list) or len(p_clips) != 12 or p_pub.get("total_clips") != 12:
        raise ValueError("Discovery primary queue must contain exactly 12 presentations")
    p_ids: list[str] = []
    for idx, entry in enumerate(p_clips, 1):
        exp_part = 1 if idx <= 6 else 2
        if (
            not isinstance(entry, dict)
            or set(entry.keys()) != {"clip_id", "index", "part"}
            or entry.get("index") != idx
            or entry.get("part") != exp_part
            or not isinstance(entry.get("clip_id"), str)
            or not _PRIMARY_CLIP_ID_RE.fullmatch(entry["clip_id"])
        ):
            raise ValueError("Invalid primary clip entry sequence or opaque ID")
        p_ids.append(entry["clip_id"])
    if len(set(p_ids)) != 12:
        raise ValueError("Duplicate opaque clip IDs in discovery primary queue")

    p_by_id = p_key.get("clips_by_id")
    if not isinstance(p_by_id, dict) or set(p_by_id.keys()) != set(p_ids):
        raise ValueError("Primary blind_key clip set disagrees with public_queue")

    pos_by_id = {cid: i for i, cid in enumerate(p_ids)}
    repeats_seen = 0
    for cid, meta in p_by_id.items():
        if not isinstance(meta, dict) or meta.get("clip_id") != cid:
            raise ValueError("Malformed primary blind_key entry")
        tid = str(meta.get("trial_id") or "")
        aid = str(meta.get("attempt_id") or "")
        if "gate_warm_repeat" in tid:
            raise ValueError("Warm-reset gate repeat must never appear in discovery blind queue")
        wav_rel = str(meta.get("wav_relpath") or "")
        if not wav_rel or not (root / wav_rel).resolve().is_file():
            raise ValueError("Discovery blind_key references missing WAV file")
        if bool(meta.get("is_hidden_repeat")):
            repeats_seen += 1
            exp_rep = _opaque_primary_id(study_id, f"repeat::{tid}::{aid}")
            exp_prim = _opaque_primary_id(study_id, f"primary::{tid}::{aid}")
            if cid != exp_rep or meta.get("repeat_of_clip_id") != exp_prim:
                raise ValueError("Primary repeat opaque ID binding mismatch")
            if exp_prim not in pos_by_id or abs(pos_by_id[cid] - pos_by_id[exp_prim]) < MIN_REPEAT_SEPARATION:
                raise ValueError("Primary hidden repeat violates minimum 4-position separation")
        else:
            exp_prim = _opaque_primary_id(study_id, f"primary::{tid}::{aid}")
            if cid != exp_prim or meta.get("repeat_of_clip_id") is not None:
                raise ValueError("Primary clip opaque ID binding mismatch")
    if repeats_seen != 2:
        raise ValueError("Discovery primary queue must have exactly 2 hidden repeats")

    r_clips = r_pub.get("clips")
    if not isinstance(r_clips, list) or len(r_clips) != 10 or r_pub.get("total_clips") != 10:
        raise ValueError("Discovery rescue queue must contain exactly 10 clips")
    r_ids: list[str] = []
    for idx, entry in enumerate(r_clips, 1):
        if (
            not isinstance(entry, dict)
            or set(entry.keys()) != {"clip_id", "index"}
            or entry.get("index") != idx
            or not isinstance(entry.get("clip_id"), str)
            or not _RESCUE_CLIP_ID_RE.fullmatch(entry["clip_id"])
        ):
            raise ValueError("Invalid rescue clip entry sequence or opaque ID")
        r_ids.append(entry["clip_id"])
    r_by_id = r_key.get("clips_by_id")
    if not isinstance(r_by_id, dict) or set(r_by_id.keys()) != set(r_ids):
        raise ValueError("Rescue blind_key disagrees with rescue_queue")
    for cid, meta in r_by_id.items():
        tid = str(meta.get("trial_id") or "")
        aid = str(meta.get("attempt_id") or "")
        if cid != _opaque_rescue_id(study_id, f"rescue::{tid}::{aid}"):
            raise ValueError("Rescue clip opaque ID binding mismatch")
        if "gate_warm_repeat" in tid:
            raise ValueError("Warm-reset gate repeat must never appear in rescue queue")

    if plan is not None and attempt_id_by_trial is not None:
        exp_pp, exp_pk, exp_rp, exp_rk = build_discovery_audition_specs(
            study_dir=sdir,
            study_id=study_id,
            plan=plan,
            attempt_id_by_trial=attempt_id_by_trial,
            repo_root=root,
        )
        if (
            canonical_json_bytes(exp_pp) != canonical_json_bytes(p_pub)
            or canonical_json_bytes(exp_pk) != canonical_json_bytes(p_key)
            or canonical_json_bytes(exp_rp) != canonical_json_bytes(r_pub)
            or canonical_json_bytes(exp_rk) != canonical_json_bytes(r_key)
        ):
            raise ValueError("Discovery audition files failed pure deterministic recomputation check")

    return {"primary_total_clips": 12, "primary_hidden_repeats": 2, "rescue_total_clips": 10}


def _validate_ballot_payload(
    payload: dict[str, Any],
    *,
    excerpt_start_sec: float,
    allowed_same_idea_ids: set[str],
) -> dict[str, Any]:
    verdict = str(payload.get("verdict") or "").strip().lower()
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict {verdict!r}; expected one of {VALID_VERDICTS}")

    room = str(payload.get("room_for_guitar") or "uncertain").strip().lower()
    if room not in VALID_ROOM_FOR_GUITAR:
        raise ValueError(f"Invalid room_for_guitar: {room!r}")

    groove = str(payload.get("distinctive_groove") or "none").strip().lower()
    if groove not in VALID_DISTINCTIVE_GROOVE:
        raise ValueError(f"Invalid distinctive_groove: {groove!r}")

    harmony = str(payload.get("harmonic_confidence") or "ambiguous").strip().lower()
    if harmony not in VALID_HARMONIC_CONFIDENCE:
        raise ValueError(f"Invalid harmonic_confidence: {harmony!r}")

    raw_vetos = payload.get("veto_flags") or []
    if not isinstance(raw_vetos, list):
        raise ValueError("veto_flags must be a list")
    veto_flags = sorted({str(v).strip().lower() for v in raw_vetos if str(v).strip()})
    for vf in veto_flags:
        if vf not in VALID_VETO_FLAGS:
            raise ValueError(f"Invalid veto_flag: {vf!r}")

    # Default span is full [0.0, 24.0] s so Keep is effortless; server enforces >= 20 s on Keep!
    raw_in = payload.get("span_in_sec")
    raw_out = payload.get("span_out_sec")
    span_in = 0.0 if raw_in is None else float(raw_in)
    span_out = EXCERPT_DURATION_SEC if raw_out is None else float(raw_out)
    if not (0.0 <= span_in < span_out <= EXCERPT_DURATION_SEC + 1e-6):
        raise ValueError(
            f"Invalid span bounds [{span_in}, {span_out}] within [0, {EXCERPT_DURATION_SEC}] s"
        )
    span_len = round(span_out - span_in, 4)
    if verdict == "keep" and span_len < MIN_KEEP_SPAN_SEC - 1e-6:
        raise ValueError(
            f"Keep verdict requires a contiguous usable span >= {MIN_KEEP_SPAN_SEC:.1f} s "
            f"(got {span_len:.2f} s)"
        )

    first_urge = payload.get("first_urge_sec")
    first_urge_val: float | None = None
    if first_urge is not None and str(first_urge).strip() != "":
        first_urge_val = float(first_urge)
        if not (0.0 <= first_urge_val <= EXCERPT_DURATION_SEC + 1e-6):
            raise ValueError(f"first_urge_sec out of [0, 24] s: {first_urge_val}")
        first_urge_val = round(first_urge_val, 3)

    same_idea = payload.get("same_idea_as_clip_id")
    same_idea_val: str | None = None
    if same_idea is not None and str(same_idea).strip():
        same_idea_val = str(same_idea).strip()
        if same_idea_val not in allowed_same_idea_ids:
            raise ValueError("same_idea_as_clip_id must reference another clip in the same queue")

    parent_in = round(float(excerpt_start_sec) + span_in, 4)
    parent_out = round(float(excerpt_start_sec) + span_out, 4)
    return {
        "verdict": verdict,
        "room_for_guitar": room,
        "distinctive_groove": groove,
        "harmonic_confidence": harmony,
        "veto_flags": veto_flags,
        "first_urge_sec": first_urge_val,
        "span_in_sec": round(span_in, 4),
        "span_out_sec": round(span_out, 4),
        "span_duration_sec": span_len,
        "parent_span_in_sec": parent_in,
        "parent_span_out_sec": parent_out,
        "parent_start_frame": int(round(parent_in * TARGET_SAMPLE_RATE)),
        "parent_end_frame": int(round(parent_out * TARGET_SAMPLE_RATE)),
        "same_idea_as_clip_id": same_idea_val,
        "active_listen_sec": (
            round(float(payload["active_listen_sec"]), 3)
            if payload.get("active_listen_sec") is not None
            else None
        ),
        "decision_latency_sec": (
            round(float(payload["decision_latency_sec"]), 3)
            if payload.get("decision_latency_sec") is not None
            else None
        ),
        "notes": str(payload.get("notes") or "").strip(),
    }


def _summarize_primary_revealed(
    *,
    primary_pub: dict[str, Any],
    primary_key: dict[str, Any],
    primary_judgments: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute post-reveal within-context summary using first occurrence for yield & reversal check."""
    pos_order = [c["clip_id"] for c in primary_pub["clips"]]
    pos_idx = {cid: idx for idx, cid in enumerate(pos_order)}
    by_id = primary_key["clips_by_id"]

    # Identify first vs second presentation for repeated takes (yield uses FIRST presentation!)
    seen_tids: set[str] = set()
    first_occurrence_by_tid: dict[str, str] = {}
    second_occurrence_by_tid: dict[str, str] = {}
    for cid in pos_order:
        tid = str(by_id[cid]["trial_id"])
        if tid not in seen_tids:
            seen_tids.add(tid)
            first_occurrence_by_tid[tid] = cid
        else:
            second_occurrence_by_tid[tid] = cid

    per_context: dict[str, list[dict[str, Any]]] = {"ctx_I": [], "ctx_II": []}
    distinct_keep_ideas: set[str] = set()
    for _tid, first_cid in first_occurrence_by_tid.items():
        meta = by_id[first_cid]
        jrow = primary_judgments.get(first_cid)
        ev = json.loads(jrow["payload_json"]) if jrow else {}
        extra = ev.get("extra") or {}
        verdict = str(ev.get("pocket_verdict") or "")
        same_as = extra.get("same_idea_as_clip_id")
        idea_root = str(same_as) if same_as else first_cid
        if verdict == "keep":
            distinct_keep_ideas.add(idea_root)
        per_context[str(meta["context_id"])].append(
            {
                "clip_id": first_cid,
                "position_1based": pos_idx[first_cid] + 1,
                "arm": meta["arm"],
                "seed": meta["seed"],
                "prompt_label": meta["prompt_label"],
                "verdict": verdict,
                "first_urge_sec": extra.get("first_urge_sec"),
                "parent_span_sec": [
                    extra.get("parent_span_in_sec"),
                    extra.get("parent_span_out_sec"),
                ],
                "room_for_guitar": extra.get("room_for_guitar"),
                "distinctive_groove": extra.get("distinctive_groove"),
                "harmonic_confidence": extra.get("harmonic_confidence"),
                "veto_flags": extra.get("veto_flags") or [],
                "same_idea_as_clip_id": same_as,
                "notes": ev.get("notes", ""),
            }
        )

    arm_order = ("Z", "P", "K", "PK", "T")
    for ctx in per_context:
        per_context[ctx].sort(key=lambda r: arm_order.index(str(r["arm"])))

    # Repeat reliability check: Keep <-> Pass reversal flags concealed re-listen / inconclusive!
    repeat_checks: list[dict[str, Any]] = []
    any_keep_pass_reversal = False
    for tid, second_cid in second_occurrence_by_tid.items():
        first_cid = first_occurrence_by_tid[tid]
        meta = by_id[first_cid]
        v1 = str((primary_judgments.get(first_cid) or {}).get("pocket_verdict") or "")
        v2 = str((primary_judgments.get(second_cid) or {}).get("pocket_verdict") or "")
        reversed_kp = {v1, v2} == {"keep", "pass"}
        if reversed_kp:
            any_keep_pass_reversal = True
        repeat_checks.append(
            {
                "context_id": meta["context_id"],
                "arm": meta["arm"],
                "first_clip_id": first_cid,
                "second_clip_id": second_cid,
                "first_position": pos_idx[first_cid] + 1,
                "second_position": pos_idx[second_cid] + 1,
                "separation": abs(pos_idx[second_cid] - pos_idx[first_cid]),
                "first_verdict": v1,
                "second_verdict": v2,
                "exact_agreement": bool(v1 and v1 == v2),
                "keep_pass_reversal": reversed_kp,
            }
        )

    keep_counts_by_arm: dict[str, int] = {a: 0 for a in arm_order}
    for ctx_rows in per_context.values():
        for row in ctx_rows:
            if row["verdict"] == "keep":
                keep_counts_by_arm[str(row["arm"])] += 1

    return {
        "per_context": per_context,
        "keep_counts_by_arm_first_occurrence": keep_counts_by_arm,
        "distinct_keep_ideas_count": len(distinct_keep_ideas),
        "repeat_consistency": repeat_checks,
        "any_keep_pass_reversal": any_keep_pass_reversal,
        "ranking_status": (
            "inconclusive_relisten_required_after_rest"
            if any_keep_pass_reversal
            else "consistent_ready_for_decision"
        ),
        "note": (
            "Yield counts use first presentation of repeated takes; distinct keeps collapse "
            "listener-marked `same_idea_as_clip_id` pairs. Ratings are never auto-used for training."
        ),
    }


class DiscoveryAuditionApp:
    """Stateful HTTP backend for the discovery pilot `[0, 24) s` ballot & locked `[4, 28) s` rescue."""

    def __init__(
        self,
        *,
        study_id: str,
        experiments_root: Path = Path("data/eval/experiments"),
        repo_root: Path = Path("."),
    ) -> None:
        self.study_id = study_id
        self.rescue_study_id = rescue_study_namespace(study_id)
        self.repo_root = Path(repo_root).resolve()
        self.exp_root = Path(experiments_root)
        if not self.exp_root.is_absolute():
            self.exp_root = self.repo_root / self.exp_root
        self.study_dir = self.exp_root / study_id

        # Validate strictly read-only BEFORE loading any state!
        validate_discovery_audition_files(
            study_dir=self.study_dir, study_id=study_id, repo_root=self.repo_root
        )
        aud = self.study_dir / "audition"
        self.primary_pub = json.loads((aud / "public_queue.json").read_text(encoding="utf-8"))
        self.primary_key = json.loads((aud / "blind_key.json").read_text(encoding="utf-8"))
        self.rescue_pub = json.loads((aud / "rescue_queue.json").read_text(encoding="utf-8"))
        self.rescue_key = json.loads((aud / "rescue_blind_key.json").read_text(encoding="utf-8"))

        self._lock = threading.RLock()
        self._audio_cache: dict[tuple[str, str], tuple[bytes, dict[str, Any]]] = {}

    def _ro_catalog(self) -> ExperimentCatalog:
        return ExperimentCatalog(self.exp_root, repo_root=self.repo_root, read_only=True)

    def _rw_catalog(self) -> ExperimentCatalog:
        return ExperimentCatalog(self.exp_root, repo_root=self.repo_root, read_only=False)

    def _primary_ids(self) -> list[str]:
        return [str(c["clip_id"]) for c in self.primary_pub["clips"]]

    def _rescue_ids(self) -> list[str]:
        return [str(c["clip_id"]) for c in self.rescue_pub["clips"]]

    def _read_states(self) -> tuple[dict[str, Any], dict[str, Any]]:
        cat = self._ro_catalog()
        return (
            cat.read_durable_judgment_state(self.study_id),
            cat.read_durable_judgment_state(self.rescue_study_id),
        )

    def _rescue_meta_from_state(self, r_state: dict[str, Any]) -> dict[str, Any]:
        # Derive rescue_mode / started / abandoned strictly from durable rescue log events
        started = False
        mode: str | None = None
        abandoned = False
        lock_meta = r_state.get("lock_metadata") or {}
        if lock_meta.get("abandoned") is True:
            abandoned = True
        if lock_meta.get("rescue_mode"):
            mode = str(lock_meta["rescue_mode"])
            started = True
        for note in r_state.get("informed_notes") or []:
            extra = (note.get("payload") or {}).get("extra") or {}
            if extra.get("rescue_event") == "start":
                started = True
                if mode is None and extra.get("rescue_mode"):
                    mode = str(extra["rescue_mode"])
            elif extra.get("rescue_event") == "abandon":
                started = True
                abandoned = True
        for j in (r_state.get("pre_reveal_judgments") or {}).values():
            started = True
            ev = json.loads(j["payload_json"])
            ex = ev.get("extra") or {}
            if mode is None and ex.get("rescue_mode"):
                mode = str(ex["rescue_mode"])
        rated_n = len(r_state.get("pre_reveal_judgments") or {})
        completed = rated_n >= len(self._rescue_ids())
        return {
            "started": started,
            "mode": mode,
            "abandoned": abandoned,
            "rated_count": rated_n,
            "total_clips": len(self._rescue_ids()),
            "completed": completed,
            "locked": bool(r_state["locked"]),
            "revealed": bool(r_state["revealed"]),
        }

    def get_queue_payload(self) -> dict[str, Any]:
        with self._lock:
            p_state, r_state = self._read_states()
            p_judg = p_state["pre_reveal_judgments"]
            r_meta = self._rescue_meta_from_state(r_state)
            blind_rescue_active = (
                r_meta["started"]
                and r_meta["mode"] == "blind"
                and not r_meta["completed"]
                and not r_meta["abandoned"]
            )
            can_lock_primary = (
                len(p_judg) >= len(self._primary_ids()) and not p_state["locked"]
            )
            can_reveal = (
                len(p_judg) >= len(self._primary_ids())
                and not p_state["revealed"]
                and not blind_rescue_active
            )

            ratings_view: dict[str, dict[str, Any]] = {}
            for cid, row in p_judg.items():
                ev = json.loads(row["payload_json"])
                ratings_view[cid] = {
                    "verdict": ev.get("pocket_verdict"),
                    **(ev.get("extra") or {}),
                    "notes": ev.get("notes", ""),
                    "updated_at": row["updated_at"],
                }

            out: dict[str, Any] = {
                "study_id": self.study_id,
                "window_sec": self.primary_pub["window_sec"],
                "min_keep_span_sec": MIN_KEEP_SPAN_SEC,
                "default_span_sec": self.primary_pub["default_span_sec"],
                "break_after_index": self.primary_pub["break_after_index"],
                "total_clips": self.primary_pub["total_clips"],
                "rated_count": len(p_judg),
                "clips": self.primary_pub["clips"],
                "ratings": ratings_view,
                "primary_locked": bool(p_state["locked"]),
                "primary_revealed": bool(p_state["revealed"]),
                "blind_votes_frozen": bool(p_state["locked"] or p_state["revealed"]),
                "can_lock_primary": can_lock_primary,
                "can_reveal": can_reveal,
                "rescue_unlocked": bool(p_state["locked"]),
                "rescue_status": r_meta,
                "blind_rescue_blocking_reveal": blind_rescue_active,
                "informed_notes": [
                    {
                        "note_id": n["note_id"],
                        "clip_id": n.get("clip_id"),
                        "notes": n.get("notes", ""),
                        "created_at": n.get("created_at"),
                    }
                    for n in p_state["informed_notes"]
                    if n.get("event_type") == "informed_note"
                ],
                "reveal": None,
            }
            if p_state["revealed"]:
                out["reveal"] = _summarize_primary_revealed(
                    primary_pub=self.primary_pub,
                    primary_key=self.primary_key,
                    primary_judgments=p_judg,
                )
            return out

    def get_primary_audio(self, clip_id: str) -> tuple[bytes, dict[str, Any]]:
        if clip_id not in self.primary_key["clips_by_id"]:
            raise KeyError("Unknown primary clip ID")
        key = ("primary_0_24", clip_id)
        with self._lock:
            if key not in self._audio_cache:
                meta = self.primary_key["clips_by_id"][clip_id]
                wav_path = (self.repo_root / str(meta["wav_relpath"])).resolve()
                self._audio_cache[key] = render_discovery_excerpt_wav_bytes(
                    band_wav_path=wav_path, window_kind="primary_0_24"
                )
            return self._audio_cache[key]

    def submit_primary_rating(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("clip_id") or "").strip()
        if cid not in self.primary_key["clips_by_id"]:
            raise KeyError("Unknown primary clip ID")
        allowed_same = set(self._primary_ids()) - {cid}
        validated = _validate_ballot_payload(
            payload, excerpt_start_sec=PRIMARY_START_SEC, allowed_same_idea_ids=allowed_same
        )
        meta = self.primary_key["clips_by_id"][cid]
        with self._lock:
            cat = self._rw_catalog()
            cat.record_judgment(
                study_id=self.study_id,
                clip_id=cid,
                attempt_id=str(meta["attempt_id"]),
                trial_id=str(meta["trial_id"]),
                pocket_verdict=validated["verdict"],
                persistence_verdict=validated["room_for_guitar"],
                musical_rating=validated["distinctive_groove"],
                artifacts_flag=(
                    ",".join(validated["veto_flags"]) if validated["veto_flags"] else "none"
                ),
                response_ms=(
                    round(validated["decision_latency_sec"] * 1000.0, 2)
                    if validated["decision_latency_sec"] is not None
                    else None
                ),
                notes=validated["notes"],
                extra={
                    "ballot_schema": DISCOVERY_BALLOT_SCHEMA,
                    "session_kind": "primary_0_24",
                    "window_sec": [PRIMARY_START_SEC, PRIMARY_END_SEC],
                    **validated,
                },
            )
            return self.get_queue_payload()

    def lock_primary_session(self) -> dict[str, Any]:
        with self._lock:
            cat = self._rw_catalog()
            try:
                cat.record_session_lock(
                    self.study_id,
                    required_clip_ids=self._primary_ids(),
                    metadata={
                        "locked_clips": len(self._primary_ids()),
                        "window_kind": "primary_0_24",
                    },
                )
            except ValueError as exc:
                raise PermissionError(str(exc)) from exc
            return self.get_queue_payload()

    def start_rescue_session(self) -> dict[str, Any]:
        with self._lock:
            p_state, r_state = self._read_states()
            if not p_state["locked"]:
                raise PermissionError(
                    "Primary [0, 24) s ballot must be completed and durably locked before rescue."
                )
            r_meta = self._rescue_meta_from_state(r_state)
            if not r_meta["started"]:
                mode = "informed" if p_state["revealed"] else "blind"
                cat = self._rw_catalog()
                cat.record_informed_note(
                    study_id=self.rescue_study_id,
                    notes=f"Started optional [4, 28) s rescue session in {mode} mode.",
                    extra={"rescue_event": "start", "rescue_mode": mode},
                )
            return self.get_rescue_queue_payload()

    def get_rescue_queue_payload(self) -> dict[str, Any]:
        with self._lock:
            p_state, r_state = self._read_states()
            if not p_state["locked"]:
                raise PermissionError(
                    "Primary [0, 24) s ballot must be durably locked before opening rescue."
                )
            r_meta = self._rescue_meta_from_state(r_state)
            r_judg = r_state["pre_reveal_judgments"]
            ratings_view: dict[str, dict[str, Any]] = {}
            for cid, row in r_judg.items():
                ev = json.loads(row["payload_json"])
                ratings_view[cid] = {
                    "verdict": ev.get("pocket_verdict"),
                    **(ev.get("extra") or {}),
                    "notes": ev.get("notes", ""),
                    "updated_at": row["updated_at"],
                }
            # Rescue mapping is revealed ONLY after primary reveal AND rescue finished/abandoned!
            can_show_rescue_reveal = bool(p_state["revealed"]) and (
                r_meta["mode"] == "informed" or r_meta["completed"] or r_meta["abandoned"]
            )
            rescue_reveal: dict[str, Any] | None = None
            if can_show_rescue_reveal and r_judg:
                rows_rev: list[dict[str, Any]] = []
                for entry in self.rescue_pub["clips"]:
                    cid = str(entry["clip_id"])
                    meta = self.rescue_key["clips_by_id"][cid]
                    jrow = r_judg.get(cid)
                    ev = json.loads(jrow["payload_json"]) if jrow else {}
                    extra = ev.get("extra") or {}
                    rows_rev.append(
                        {
                            "clip_id": cid,
                            "context_id": meta["context_id"],
                            "arm": meta["arm"],
                            "seed": meta["seed"],
                            "rescue_mode": extra.get("rescue_mode") or r_meta["mode"],
                            "verdict": ev.get("pocket_verdict"),
                            "parent_span_sec": [
                                extra.get("parent_span_in_sec"),
                                extra.get("parent_span_out_sec"),
                            ],
                        }
                    )
                rescue_reveal = {"rescue_mode": r_meta["mode"], "clips": rows_rev}

            return {
                "study_id": self.study_id,
                "rescue_study_id": self.rescue_study_id,
                "window_sec": self.rescue_pub["window_sec"],
                "min_keep_span_sec": MIN_KEEP_SPAN_SEC,
                "default_span_sec": self.rescue_pub["default_span_sec"],
                "total_clips": self.rescue_pub["total_clips"],
                "clips": self.rescue_pub["clips"],
                "ratings": ratings_view,
                "rescue_status": r_meta,
                "reveal": rescue_reveal,
            }

    def get_rescue_audio(self, clip_id: str) -> tuple[bytes, dict[str, Any]]:
        with self._lock:
            p_state, _r_state = self._read_states()
            if not p_state["locked"]:
                raise PermissionError(
                    "Primary [0, 24) s ballot must be durably locked before accessing rescue audio."
                )
            if clip_id not in self.rescue_key["clips_by_id"]:
                raise KeyError("Unknown rescue clip ID")
            key = ("rescue_4_28", clip_id)
            if key not in self._audio_cache:
                meta = self.rescue_key["clips_by_id"][clip_id]
                wav_path = (self.repo_root / str(meta["wav_relpath"])).resolve()
                self._audio_cache[key] = render_discovery_excerpt_wav_bytes(
                    band_wav_path=wav_path, window_kind="rescue_4_28"
                )
            return self._audio_cache[key]

    def submit_rescue_rating(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p_state, r_state = self._read_states()
            if not p_state["locked"]:
                raise PermissionError(
                    "Primary [0, 24) s ballot must be durably locked before rating rescue clips."
                )
            r_meta = self._rescue_meta_from_state(r_state)
            mode = r_meta["mode"] or ("informed" if p_state["revealed"] else "blind")
            if r_meta["abandoned"] or r_meta["locked"] or r_meta["revealed"]:
                raise SessionLockedError("Rescue session is already locked/abandoned.")
            cid = str(payload.get("clip_id") or "").strip()
            if cid not in self.rescue_key["clips_by_id"]:
                raise KeyError("Unknown rescue clip ID")
            allowed_same = set(self._rescue_ids()) - {cid}
            validated = _validate_ballot_payload(
                payload, excerpt_start_sec=RESCUE_START_SEC, allowed_same_idea_ids=allowed_same
            )
            meta = self.rescue_key["clips_by_id"][cid]
            cat = self._rw_catalog()
            cat.record_judgment(
                study_id=self.rescue_study_id,
                clip_id=cid,
                attempt_id=str(meta["attempt_id"]),
                trial_id=str(meta["trial_id"]),
                pocket_verdict=validated["verdict"],
                persistence_verdict=validated["room_for_guitar"],
                musical_rating=validated["distinctive_groove"],
                artifacts_flag=(
                    ",".join(validated["veto_flags"]) if validated["veto_flags"] else "none"
                ),
                response_ms=(
                    round(validated["decision_latency_sec"] * 1000.0, 2)
                    if validated["decision_latency_sec"] is not None
                    else None
                ),
                notes=validated["notes"],
                extra={
                    "ballot_schema": DISCOVERY_BALLOT_SCHEMA,
                    "session_kind": "rescue_4_28",
                    "rescue_mode": mode,
                    "window_sec": [RESCUE_START_SEC, RESCUE_END_SEC],
                    **validated,
                },
            )
            return self.get_rescue_queue_payload()

    def abandon_rescue_session(self) -> dict[str, Any]:
        with self._lock:
            p_state, r_state = self._read_states()
            if not p_state["locked"]:
                raise PermissionError("Primary session must be locked before abandoning rescue.")
            r_meta = self._rescue_meta_from_state(r_state)
            mode = r_meta["mode"] or ("informed" if p_state["revealed"] else "blind")
            cat = self._rw_catalog()
            cat.record_session_lock(
                self.rescue_study_id,
                required_clip_ids=None,
                metadata={"abandoned": True, "rescue_mode": mode},
            )
            return self.get_queue_payload()

    def reveal_session(self) -> dict[str, Any]:
        with self._lock:
            p_state, r_state = self._read_states()
            p_judg = p_state["pre_reveal_judgments"]
            if len(p_judg) < len(self._primary_ids()):
                raise PermissionError(
                    f"Full-session blind lock active: rated {len(p_judg)}/"
                    f"{len(self._primary_ids())} primary clips."
                )
            r_meta = self._rescue_meta_from_state(r_state)
            if (
                r_meta["started"]
                and r_meta["mode"] == "blind"
                and not r_meta["completed"]
                and not r_meta["abandoned"]
            ):
                raise PermissionError(
                    f"Blind rescue in progress ({r_meta['rated_count']}/{r_meta['total_clips']}): "
                    "complete or explicitly abandon blind rescue before revealing either mapping."
                )
            cat = self._rw_catalog()
            if not p_state["locked"]:
                cat.record_session_lock(
                    self.study_id,
                    required_clip_ids=self._primary_ids(),
                    metadata={"locked_on_reveal": True},
                )
            if r_meta["started"] and r_meta["completed"] and not r_state["locked"]:
                cat.record_session_lock(
                    self.rescue_study_id,
                    required_clip_ids=self._rescue_ids(),
                    metadata={"rescue_mode": r_meta["mode"], "locked_on_reveal": True},
                )
                cat.record_session_reveal(
                    self.rescue_study_id, metadata={"rescue_mode": r_meta["mode"]}
                )
            cat.record_session_reveal(
                self.study_id,
                metadata={
                    "primary_rated_clips": len(p_judg),
                    "rescue_mode": r_meta["mode"],
                    "rescue_completed": r_meta["completed"],
                    "rescue_abandoned": r_meta["abandoned"],
                },
            )
            return self.get_queue_payload()

    def submit_informed_note(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p_state, _ = self._read_states()
            if not p_state["revealed"]:
                raise PermissionError("Informed commentary is available only after session reveal.")
            notes = str(payload.get("notes") or "").strip()
            if not notes:
                raise ValueError("Informed note text cannot be empty")
            cid = payload.get("clip_id")
            cid_s = str(cid).strip() if cid else None
            if cid_s is not None and cid_s not in self.primary_key["clips_by_id"]:
                raise KeyError("Unknown primary clip ID")
            cat = self._rw_catalog()
            cat.record_informed_note(
                study_id=self.study_id,
                clip_id=cid_s,
                notes=notes,
                extra={"post_reveal": True},
            )
            return self.get_queue_payload()

    def dispatch_http(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, str, bytes]:
        """Pure in-process HTTP router shared identically by the live server and CPU tests."""
        path = urlparse(raw_path).path
        verb = str(method).upper()

        def _json_resp(code: HTTPStatus, obj: Any) -> tuple[int, str, bytes]:
            return (
                int(code),
                "application/json; charset=utf-8",
                json.dumps(obj).encode("utf-8"),
            )

        if verb == "GET":
            try:
                if path in {"/", "/index.html"}:
                    return (
                        int(HTTPStatus.OK),
                        "text/html; charset=utf-8",
                        _DISCOVERY_HTML.encode("utf-8"),
                    )
                if path == "/api/queue":
                    return _json_resp(HTTPStatus.OK, self.get_queue_payload())
                if path.startswith("/api/audio/"):
                    cid = path[len("/api/audio/") :]
                    wav_bytes, _meta = self.get_primary_audio(cid)
                    return int(HTTPStatus.OK), "audio/wav", wav_bytes
                if path == "/api/rescue/queue":
                    return _json_resp(HTTPStatus.OK, self.get_rescue_queue_payload())
                if path.startswith("/api/rescue/audio/"):
                    cid = path[len("/api/rescue/audio/") :]
                    wav_bytes, _meta = self.get_rescue_audio(cid)
                    return int(HTTPStatus.OK), "audio/wav", wav_bytes
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except PermissionError as exc:
                return _json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
            except KeyError as exc:
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                return _json_resp(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})

        if verb == "POST":
            try:
                doc = {} if body is None else body
                if not isinstance(doc, dict):
                    raise ValueError("JSON body must be an object")
                if path == "/api/rate":
                    return _json_resp(HTTPStatus.OK, self.submit_primary_rating(doc))
                if path == "/api/lock_primary":
                    return _json_resp(HTTPStatus.OK, self.lock_primary_session())
                if path == "/api/rescue/start":
                    return _json_resp(HTTPStatus.OK, self.start_rescue_session())
                if path == "/api/rescue/rate":
                    return _json_resp(HTTPStatus.OK, self.submit_rescue_rating(doc))
                if path == "/api/rescue/abandon":
                    return _json_resp(HTTPStatus.OK, self.abandon_rescue_session())
                if path == "/api/reveal_session":
                    return _json_resp(HTTPStatus.OK, self.reveal_session())
                if path == "/api/informed_note":
                    return _json_resp(HTTPStatus.OK, self.submit_informed_note(doc))
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (SessionLockedError, SessionRevealedError, PermissionError) as exc:
                return _json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
            except KeyError as exc:
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                return _json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        return _json_resp(HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Unsupported method {verb}"})


_DISCOVERY_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MRT3 Discovery Pilot — Blind Ballot</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 880px; margin: 24px auto; padding: 0 16px; background: #111418; color: #e8edf2; }
  .card { background: #1a2028; border: 1px solid #2b3440; border-radius: 10px; padding: 18px; margin-bottom: 16px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin: 10px 0; }
  button { background: #263242; color: #e8edf2; border: 1px solid #3c4d63; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-size: 14px; }
  button.primary { background: #1f6feb; border-color: #388bfd; }
  button.active { background: #2ea043; border-color: #3fb950; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  select, input, textarea { background: #0d1117; color: #e8edf2; border: 1px solid #30363d; border-radius: 6px; padding: 6px 8px; }
  .banner { padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; background: #21262d; border-left: 4px solid #58a6ff; }
  .err { border-left-color: #f85149; color: #ffb4ae; }
  .ok { border-left-color: #3fb950; }
  audio { width: 100%; margin: 10px 0; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
  th, td { border-bottom: 1px solid #2b3440; padding: 6px 8px; text-align: left; }
</style>
</head>
<body>
<h2>Discovery Pilot — Blind Ballot ([0, 24) s Band Only)</h2>
<div id="status" class="banner">Loading blinded queue...</div>
<div id="error" class="banner err" style="display:none"></div>
<div class="card" id="playerCard">
  <div class="row">
    <strong id="clipTitle">Clip —</strong>
    <span id="partBadge"></span>
    <button onclick="prevClip()">Prev</button>
    <button onclick="nextClip()">Next</button>
    <button onclick="stampUrge()">[U] Mark Urge to Play</button>
    <span id="urgeReadout"></span>
  </div>
  <audio id="audio" controls preload="auto"></audio>
  <div class="row">
    <label>Verdict (Keep = usable &ge;20 s span, want to play now &amp; recall):
      <select id="verdict">
        <option value="keep">Keep</option>
        <option value="maybe">Maybe</option>
        <option value="pass">Pass</option>
        <option value="cannot_judge">Cannot judge</option>
      </select>
    </label>
    <label>Span In (s): <input id="spanIn" type="number" step="0.5" min="0" max="24" value="0.0" style="width:68px"/></label>
    <label>Span Out (s): <input id="spanOut" type="number" step="0.5" min="0" max="24" value="24.0" style="width:68px"/></label>
  </div>
  <div class="row">
    <label>Room for Guitar:
      <select id="room"><option value="spacious">Spacious</option><option value="usable">Usable</option><option value="crowded">Crowded</option><option value="uncertain">Uncertain</option></select>
    </label>
    <label>Groove:
      <select id="groove"><option value="distinctive">Distinctive</option><option value="ok">OK</option><option value="generic">Generic</option><option value="none">None</option></select>
    </label>
    <label>Harmony:
      <select id="harmony"><option value="confident">Confident</option><option value="usable">Usable</option><option value="ambiguous">Ambiguous</option><option value="clashing">Clashing</option></select>
    </label>
    <label>Same idea as: <select id="sameIdea"><option value="">(distinct)</option></select></label>
  </div>
  <div class="row" id="vetoRow">
    <span>Veto flags:</span>
    <label><input type="checkbox" value="silence"/> Silence</label>
    <label><input type="checkbox" value="slow_start"/> Slow start</label>
    <label><input type="checkbox" value="drone_or_squeal"/> Drone/squeal</label>
    <label><input type="checkbox" value="uninvited_lead_or_vocals"/> Uninvited lead/vocals</label>
    <label><input type="checkbox" value="poor_harmony"/> Poor harmony</label>
    <label><input type="checkbox" value="boring_valid"/> Boring valid</label>
  </div>
  <div class="row"><textarea id="notes" rows="2" style="width:100%" placeholder="Optional notes..."></textarea></div>
  <div class="row">
    <button id="saveBtn" class="primary" onclick="saveCurrent()">Save Verdict</button>
    <button id="lockBtn" onclick="lockPrimary()" style="display:none">Lock Primary 12/12 (Pre-Reveal)</button>
    <button id="rescueBtn" onclick="openRescue()" style="display:none">Optional Blind Rescue [4, 28) s</button>
    <button id="revealBtn" onclick="revealSession()" style="display:none">Reveal Session Key</button>
  </div>
</div>
<div class="card" id="revealCard" style="display:none"></div>
<script>
let state = null, mode = "primary", idx = 0, urgeSec = null;
async function api(path, method="GET", body=null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}
function showErr(msg) { const el = document.getElementById("error"); el.textContent = msg || ""; el.style.display = msg ? "block" : "none"; }
function stampUrge() { const a = document.getElementById("audio"); urgeSec = Number((a.currentTime || 0).toFixed(2)); document.getElementById("urgeReadout").textContent = "Urge @ " + urgeSec + " s"; }
document.addEventListener("keydown", e => { if (e.key === "u" || e.key === "U") { if (document.activeElement.tagName !== "TEXTAREA") stampUrge(); } });
function render() {
  const clips = state.clips || [];
  const cur = clips[idx];
  const frozen = mode === "primary" ? state.blind_votes_frozen : (state.rescue_status && (state.rescue_status.locked || state.rescue_status.abandoned));
  document.getElementById("status").textContent = mode === "primary"
    ? `Primary [0, 24) s: ${state.rated_count}/${state.total_clips} rated | Locked: ${state.primary_locked} | Revealed: ${state.primary_revealed}`
    : `Exploratory Rescue [4, 28) s (${state.rescue_status.mode}): ${state.rescue_status.rated_count}/${state.rescue_status.total_clips} rated`;
  document.getElementById("clipTitle").textContent = cur ? `${cur.index}/${clips.length} · ${cur.clip_id}` : "Done";
  document.getElementById("partBadge").textContent = (cur && cur.part) ? `(Part ${cur.part}${cur.index === 7 ? " — Take a short break before Part 2" : ""})` : "";
  const audio = document.getElementById("audio");
  if (cur) {
    const src = (mode === "primary" ? "/api/audio/" : "/api/rescue/audio/") + cur.clip_id;
    if (!audio.src.endsWith(src)) audio.src = src;
  }
  const sameSel = document.getElementById("sameIdea");
  sameSel.innerHTML = '<option value="">(distinct)</option>' + clips.filter(c => cur && c.clip_id !== cur.clip_id).map(c => `<option value="${c.clip_id}">${c.index}: ${c.clip_id}</option>`).join("");
  const prev = cur ? (state.ratings || {})[cur.clip_id] : null;
  document.getElementById("verdict").value = prev ? prev.verdict : "keep";
  document.getElementById("spanIn").value = prev ? prev.span_in_sec : 0.0;
  document.getElementById("spanOut").value = prev ? prev.span_out_sec : 24.0;
  document.getElementById("room").value = prev ? prev.room_for_guitar : "usable";
  document.getElementById("groove").value = prev ? prev.distinctive_groove : "ok";
  document.getElementById("harmony").value = prev ? prev.harmonic_confidence : "usable";
  document.getElementById("sameIdea").value = (prev && prev.same_idea_as_clip_id) ? prev.same_idea_as_clip_id : "";
  document.getElementById("notes").value = prev ? (prev.notes || "") : "";
  urgeSec = prev ? prev.first_urge_sec : null;
  document.getElementById("urgeReadout").textContent = urgeSec !== null && urgeSec !== undefined ? ("Urge @ " + urgeSec + " s") : "";
  document.querySelectorAll("#vetoRow input[type=checkbox]").forEach(cb => { cb.checked = !!(prev && (prev.veto_flags || []).includes(cb.value)); cb.disabled = !!frozen; });
  document.getElementById("saveBtn").disabled = !!frozen;
  document.getElementById("lockBtn").style.display = (mode === "primary" && state.can_lock_primary) ? "inline-block" : "none";
  document.getElementById("rescueBtn").style.display = (mode === "primary" && state.rescue_unlocked) ? "inline-block" : "none";
  document.getElementById("revealBtn").style.display = (mode === "primary" && state.can_reveal) ? "inline-block" : "none";
  const rc = document.getElementById("revealCard");
  if (state.reveal) { rc.style.display = "block"; rc.innerHTML = "<h3>Revealed Summary</h3><pre>" + JSON.stringify(state.reveal, null, 2) + "</pre>"; }
  else { rc.style.display = "none"; }
}
function prevClip() { if (idx > 0) { idx--; render(); } }
function nextClip() { if (state && idx + 1 < state.clips.length) { idx++; render(); } }
async function saveCurrent() {
  showErr("");
  const cur = state.clips[idx];
  const vetos = Array.from(document.querySelectorAll("#vetoRow input:checked")).map(x => x.value);
  const body = {
    clip_id: cur.clip_id,
    verdict: document.getElementById("verdict").value,
    span_in_sec: Number(document.getElementById("spanIn").value),
    span_out_sec: Number(document.getElementById("spanOut").value),
    room_for_guitar: document.getElementById("room").value,
    distinctive_groove: document.getElementById("groove").value,
    harmonic_confidence: document.getElementById("harmony").value,
    same_idea_as_clip_id: document.getElementById("sameIdea").value || null,
    first_urge_sec: urgeSec,
    veto_flags: vetos,
    notes: document.getElementById("notes").value
  };
  try {
    state = await api(mode === "primary" ? "/api/rate" : "/api/rescue/rate", "POST", body);
    if (idx + 1 < state.clips.length) idx++;
    render();
  } catch (e) { showErr(e.message); }
}
async function lockPrimary() { showErr(""); try { state = await api("/api/lock_primary", "POST", {}); render(); } catch (e) { showErr(e.message); } }
async function openRescue() { showErr(""); try { state = await api("/api/rescue/start", "POST", {}); mode = "rescue"; idx = 0; render(); } catch (e) { showErr(e.message); } }
async function revealSession() { showErr(""); try { state = await api("/api/reveal_session", "POST", {}); render(); } catch (e) { showErr(e.message); } }
api("/api/queue").then(d => { state = d; render(); }).catch(e => showErr(e.message));
</script>
</body>
</html>
"""


def make_discovery_audition_http_server(
    app: DiscoveryAuditionApp,
    *,
    host: str = DEFAULT_DISCOVERY_AUDITION_HOST,
    port: int = DEFAULT_DISCOVERY_AUDITION_PORT,
) -> ThreadingHTTPServer:
    """Create loopback-only (`127.0.0.1`) HTTP server for the discovery pilot blind ballot."""
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError(f"Discovery audition server must bind strictly to loopback, got {host!r}")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, code: int, content_type: str, raw: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            doc = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(doc, dict):
                raise ValueError("JSON body must be an object")
            return doc

        def do_GET(self) -> None:  # noqa: N802
            code, ctype, raw = app.dispatch_http("GET", self.path)
            self._send_bytes(code, ctype, raw)

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            code, ctype, raw = app.dispatch_http("POST", self.path, body)
            self._send_bytes(code, ctype, raw)

    return ThreadingHTTPServer((host, int(port)), _Handler)
