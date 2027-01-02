"""Read-only importer and integrity auditor for the 48 saved legacy pilot WAVs.

Normalizes the four distinct directory layouts under `data/eval/`:
  - `suggest_release` (6 WAVs, 36.96 s = 924 steps)
  - `coherence_pilot` (24 WAVs, 36.96 s = 924 steps; `*.npy` holds `(924, 12)` directly)
  - `jfugue_pilot` (8 WAVs, 31.96 s = 799 steps)
  - `groove_pilot` (10 WAVs, 31.96 s = 799 steps)

Enforces Review Finding #1:
  - Never modifies or overwrites any legacy file.
  - Verifies 48 kHz stereo PCM, finite samples, exact step counts, 42 unique PCM streams,
    and 6 exact duplicate pairs (`coherence_pilot` `100_100_*` === `suggest_release` `*`).
  - Scopes prefix-equality assertions per pilot rather than applying a universal 399 check:
      * `suggest_release`: `[0, 399)` within seed across `off/straight/swing`.
      * `coherence_pilot`: `[0, split_frames[0])` (`[0, 399)`) within seed across all 12 arms.
      * `jfugue_pilot` & `groove_pilot`: pairwise recorded `encoder_change_spans` lower bounds
        (reporting observed first diffs and leaving unrecorded bounds `null`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE
from mrt3_goose.experiments.schema import (
    LegacyTakeRecord,
    PrefixCheckResult,
    relpath_str,
    sha256_array,
    sha256_file,
    sha256_pcm_48k,
)
from mrt3_goose.export.following_metrics import FRAME_HOP_SAMPLES

LEGACY_PILOTS: tuple[str, ...] = (
    "suggest_release",
    "coherence_pilot",
    "jfugue_pilot",
    "groove_pilot",
)

EXPECTED_PILOT_STEPS: dict[str, int] = {
    "suggest_release": 924,
    "coherence_pilot": 924,
    "jfugue_pilot": 799,
    "groove_pilot": 799,
}

EXPECTED_PILOT_COUNTS: dict[str, int] = {
    "suggest_release": 6,
    "coherence_pilot": 24,
    "jfugue_pilot": 8,
    "groove_pilot": 10,
}


@dataclass(frozen=True)
class LoadedLegacyCorpus:
    """In-memory audited inventory of the 48 legacy pilot takes and verification summaries."""

    takes: list[LegacyTakeRecord]
    pcm_by_take_id: dict[str, np.ndarray]
    tokens_by_take_id: dict[str, np.ndarray]
    setup_by_pilot: dict[str, dict[str, Any]]
    duplicate_pairs: list[tuple[str, str, str]]  # (canonical_id, duplicate_id, pcm_sha256)
    prefix_checks: list[PrefixCheckResult]
    unique_pcm_count: int


def _parse_take_name(pilot: str, stem: str) -> tuple[int, str]:
    parts = stem.split("_", 1)
    assert len(parts) == 2 and parts[0].isdigit(), (
        f"Unexpected legacy WAV filename '{stem}.wav' in {pilot}"
    )
    return int(parts[0]), parts[1]


def _first_token_diff(a: np.ndarray, b: np.ndarray) -> int | None:
    assert a.shape == b.shape, f"Codebook shape mismatch: {a.shape} vs {b.shape}"
    diffs = np.flatnonzero(np.any(a != b, axis=1))
    return int(diffs[0]) if diffs.size else None


def _first_pcm_diff(a: np.ndarray, b: np.ndarray) -> int | None:
    assert a.shape == b.shape, f"PCM shape mismatch: {a.shape} vs {b.shape}"
    diffs = np.flatnonzero(np.any(a != b, axis=1))
    return int(diffs[0]) if diffs.size else None


def _load_one_pilot(
    eval_root: Path,
    pilot: str,
    repo_root: Path | None,
) -> tuple[list[LegacyTakeRecord], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    pilot_dir = eval_root / pilot
    assert pilot_dir.is_dir(), f"Missing legacy pilot directory: {pilot_dir}"
    setup_path = pilot_dir / "setup.json"
    assert setup_path.is_file(), f"Missing setup.json in {pilot_dir}"
    setup = json.loads(setup_path.read_text(encoding="utf-8"))

    wav_files = sorted(
        p for p in pilot_dir.glob("*.wav") if p.is_file() and not p.name.startswith(".")
    )
    expected_steps = EXPECTED_PILOT_STEPS[pilot]
    expected_frames = expected_steps * FRAME_HOP_SAMPLES

    records: list[LegacyTakeRecord] = []
    pcms: dict[str, np.ndarray] = {}
    toks: dict[str, np.ndarray] = {}

    for wav_path in wav_files:
        seed, arm = _parse_take_name(pilot, wav_path.stem)
        take_id = f"{pilot}/{wav_path.stem}"
        pcm, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        assert sr == TARGET_SAMPLE_RATE, f"{wav_path}: expected 48000 Hz, got {sr}"
        assert pcm.ndim == 2 and pcm.shape == (expected_frames, TARGET_CHANNELS), (
            f"{wav_path}: expected shape ({expected_frames}, 2), got {pcm.shape}"
        )
        assert np.isfinite(pcm).all(), f"{wav_path}: contains non-finite samples"

        missing: list[str] = []
        meta_path = pilot_dir / f"{wav_path.stem}.npy.meta.json"
        take_meta: dict[str, Any] | None = None
        if meta_path.is_file():
            take_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            missing.append("per_take_meta_json")

        # Resolve 12-codebook output array across the two legacy naming schemes
        all_tok_path = pilot_dir / f"{wav_path.stem}_all.npy"
        if not all_tok_path.is_file() and pilot == "coherence_pilot":
            all_tok_path = pilot_dir / f"{wav_path.stem}.npy"

        tokens_arr: np.ndarray | None = None
        tokens_rel: str | None = None
        tokens_sha: str | None = None
        tokens_shape: list[int] | None = None
        if all_tok_path.is_file():
            raw_tok = np.load(all_tok_path)
            assert raw_tok.ndim == 2 and raw_tok.shape == (expected_steps, 12), (
                f"{all_tok_path}: expected ({expected_steps}, 12) codebooks, got {raw_tok.shape}"
            )
            tokens_arr = np.asarray(raw_tok, dtype=np.int32)
            assert int(tokens_arr.min()) >= 0 and int(tokens_arr.max()) < 1024, (
                f"{all_tok_path}: token out of [0, 1023]"
            )
            tokens_rel = relpath_str(all_tok_path, repo_root)
            tokens_sha = sha256_array(tokens_arr)
            tokens_shape = [int(x) for x in tokens_arr.shape]
            toks[take_id] = tokens_arr
        else:
            missing.append("output_12_codebooks")

        # Extract known metadata without fabricating unrecoverable fields
        model_name: str | None = (
            str(take_meta["mlxfn_name"])
            if take_meta and take_meta.get("mlxfn_name")
            else (str(setup["model"]) if setup.get("model") else None)
        )
        if model_name is None:
            missing.append("model_name")

        role: str | None = (
            str(take_meta["role"])
            if take_meta and take_meta.get("role")
            else (str(setup["role"]) if setup.get("role") else None)
        )
        if role is None:
            missing.append("role")

        style_raw: list[int] | None = None
        style_k: int | None = None
        if isinstance(setup.get("style"), list):
            style_raw = [int(v) for v in setup["style"]]
            active = [v for v in style_raw if v >= 0]
            style_k = (
                int(take_meta["style_rvq_levels"])
                if take_meta and take_meta.get("style_rvq_levels") is not None
                else len(active)
            )
            if len(style_raw) < 12 or any(v < 0 for v in style_raw[4:]):
                missing.append("unmasked_style_levels_5_to_12")
        else:
            missing.append("style_codes_raw")

        cfg_scales: dict[str, float] | None = None
        if take_meta and isinstance(take_meta.get("cfg_scales"), dict):
            cfg_scales = {str(k): float(v) for k, v in take_meta["cfg_scales"].items()}
        elif isinstance(setup.get("cfg"), dict):
            cfg_scales = {str(k): float(v) for k, v in setup["cfg"].items()}
        else:
            missing.append("cfg_scales")

        dad_alpha_sched: dict[str, float] | None = None
        if pilot == "coherence_pilot":
            # arm format: "<entry>_<release>_<cue>", e.g. "100_80_swing"
            aparts = arm.split("_", 2)
            assert len(aparts) == 3, f"Unexpected coherence_pilot arm: {arm}"
            alpha_map = setup.get("alpha", {})
            entry_a = float(alpha_map[aparts[0]])
            rel_a = float(alpha_map[aparts[1]])
            dad_alpha_sched = {"prefix": 1.0, "cue": entry_a, "release": rel_a}
        elif take_meta and take_meta.get("dad_alpha") is not None:
            val = float(take_meta["dad_alpha"])
            dad_alpha_sched = {"constant": val}
        else:
            missing.append("dad_alpha")

        temperature: float | None = (
            float(take_meta["temperature"])
            if take_meta and take_meta.get("temperature") is not None
            else (float(setup["temperature"]) if setup.get("temperature") is not None else None)
        )
        if temperature is None:
            missing.append("temperature")

        top_k: int | None = (
            int(take_meta["top_k"])
            if take_meta and take_meta.get("top_k") is not None
            else (int(setup["top_k"]) if setup.get("top_k") is not None else None)
        )
        if top_k is None:
            missing.append("top_k")

        prompt_source: str | None = str(setup["prompt"]) if setup.get("prompt") else None
        if prompt_source is None:
            missing.append("prompt_source")

        guide_track_source: str | None = str(setup["track"]) if setup.get("track") else None

        guitar_tok_sha: str | None = (
            str(take_meta["guitar_tokens_sha256"])
            if take_meta and take_meta.get("guitar_tokens_sha256")
            else None
        )
        if guitar_tok_sha is None and pilot == "coherence_pilot":
            cue_name = arm.split("_", 2)[2]
            inp_npy = pilot_dir / f"input_{cue_name}.npy"
            if inp_npy.is_file():
                inp_arr = np.asarray(np.load(inp_npy), dtype=np.int32)
                guitar_tok_sha = sha256_array(inp_arr[:, :8])
        if guitar_tok_sha is None:
            missing.append("guitar_tokens_sha256")

        if take_meta is None:
            missing.append("model_file_fingerprint")

        pcm_sha = sha256_pcm_48k(pcm, sample_rate=sr)
        pcms[take_id] = pcm
        records.append(
            LegacyTakeRecord(
                take_id=take_id,
                pilot=pilot,
                arm=arm,
                seed=seed,
                wav_relpath=relpath_str(wav_path, repo_root),
                wav_file_sha256=sha256_file(wav_path),
                pcm_sha256=pcm_sha,
                sample_rate=sr,
                channels=TARGET_CHANNELS,
                frames=int(pcm.shape[0]),
                duration_sec=round(float(pcm.shape[0]) / float(sr), 4),
                num_steps_25hz=expected_steps,
                tokens_relpath=tokens_rel,
                tokens_sha256=tokens_sha,
                tokens_shape=tokens_shape,
                model_name=model_name,
                role=role,
                style_codes_raw=style_raw,
                style_rvq_levels=style_k,
                cfg_scales=cfg_scales,
                dad_alpha_schedule=dad_alpha_sched,
                temperature=temperature,
                top_k=top_k,
                prompt_source=prompt_source,
                guide_track_source=guide_track_source,
                guitar_tokens_sha256=guitar_tok_sha,
                duplicate_of=None,
                missing_fields=sorted(set(missing)),
            )
        )

    return records, pcms, toks, setup


def _check_pilot_prefixes(
    takes: list[LegacyTakeRecord],
    pcms: dict[str, np.ndarray],
    toks: dict[str, np.ndarray],
    setup_by_pilot: dict[str, dict[str, Any]],
) -> list[PrefixCheckResult]:
    """Verify per-pilot scoped prefix bounds and record observed first diffs."""
    results: list[PrefixCheckResult] = []
    by_pilot_seed: dict[tuple[str, int], dict[str, LegacyTakeRecord]] = {}
    for rec in takes:
        by_pilot_seed.setdefault((rec.pilot, rec.seed), {})[rec.arm] = rec

    for (pilot, seed), arm_map in sorted(by_pilot_seed.items()):
        setup = setup_by_pilot[pilot]

        if pilot == "suggest_release":
            # Original release experiment: required equality on [0, 399) across off/straight/swing
            req = 399
            ref_arm = "off"
            assert ref_arm in arm_map, f"Missing 'off' arm in {pilot} seed {seed}"
            ref_id = arm_map[ref_arm].take_id
            for other_arm in ("straight", "swing"):
                other_id = arm_map[other_arm].take_id
                d_tok = _first_token_diff(toks[ref_id], toks[other_id])
                d_pcm = _first_pcm_diff(pcms[ref_id], pcms[other_id])
                ok = (d_tok is None or d_tok >= req) and (
                    d_pcm is None or d_pcm >= req * FRAME_HOP_SAMPLES
                )
                results.append(
                    PrefixCheckResult(
                        pilot=pilot,
                        seed=seed,
                        scope="suggest_release_arms",
                        arm_a=ref_arm,
                        arm_b=other_arm,
                        required_prefix_steps=req,
                        observed_first_token_diff_step=d_tok,
                        observed_first_pcm_diff_sample=d_pcm,
                        passed=ok,
                        note=f"lower bound [0, {req}); input changes at step 399",
                    )
                )

        elif pilot == "coherence_pilot":
            split_frames = setup.get("split_frames")
            req = int(split_frames[0]) if isinstance(split_frames, list) and split_frames else 399
            ref_arm = "100_100_off"
            assert ref_arm in arm_map, f"Missing '{ref_arm}' in {pilot} seed {seed}"
            ref_id = arm_map[ref_arm].take_id
            worst_tok: int | None = None
            worst_pcm: int | None = None
            all_ok = True
            for other_arm, other_rec in sorted(arm_map.items()):
                if other_arm == ref_arm:
                    continue
                d_tok = _first_token_diff(toks[ref_id], toks[other_rec.take_id])
                d_pcm = _first_pcm_diff(pcms[ref_id], pcms[other_rec.take_id])
                if d_tok is not None and (worst_tok is None or d_tok < worst_tok):
                    worst_tok = d_tok
                if d_pcm is not None and (worst_pcm is None or d_pcm < worst_pcm):
                    worst_pcm = d_pcm
                ok = (d_tok is None or d_tok >= req) and (
                    d_pcm is None or d_pcm >= req * FRAME_HOP_SAMPLES
                )
                all_ok = all_ok and ok
            results.append(
                PrefixCheckResult(
                    pilot=pilot,
                    seed=seed,
                    scope="all_12_conditions_vs_100_100_off",
                    arm_a=ref_arm,
                    arm_b="*all_other_11_arms*",
                    required_prefix_steps=req,
                    observed_first_token_diff_step=worst_tok,
                    observed_first_pcm_diff_sample=worst_pcm,
                    passed=all_ok,
                    note=f"lower bound [0, {req}) from setup.split_frames[0]",
                )
            )

        elif pilot in ("jfugue_pilot", "groove_pilot"):
            spans = setup.get("encoder_change_spans") or {}
            # First check every recorded pairwise span
            for label, span in sorted(spans.items()):
                parts = [s.strip() for s in str(label).split(" vs ")]
                if len(parts) != 2 or parts[0] not in arm_map or parts[1] not in arm_map:
                    continue
                arm_b, arm_a = parts[0], parts[1]
                req = int(span[0]) if isinstance(span, list) and len(span) >= 1 else None
                id_a = arm_map[arm_a].take_id
                id_b = arm_map[arm_b].take_id
                d_tok = _first_token_diff(toks[id_a], toks[id_b])
                d_pcm = _first_pcm_diff(pcms[id_a], pcms[id_b])
                if req is not None:
                    ok = (d_tok is None or d_tok >= req) and (
                        d_pcm is None or d_pcm >= req * FRAME_HOP_SAMPLES
                    )
                else:
                    ok = True
                results.append(
                    PrefixCheckResult(
                        pilot=pilot,
                        seed=seed,
                        scope="recorded_encoder_change_span",
                        arm_a=arm_a,
                        arm_b=arm_b,
                        required_prefix_steps=req,
                        observed_first_token_diff_step=d_tok,
                        observed_first_pcm_diff_sample=d_pcm,
                        passed=ok,
                        note=f"setup.encoder_change_spans[{label!r}]={span}",
                    )
                )
            # Also report overall earliest diff across all arms in the pilot
            arms_sorted = sorted(arm_map.keys())
            if len(arms_sorted) >= 2:
                overall_tok: int | None = None
                overall_pcm: int | None = None
                for i in range(len(arms_sorted)):
                    for j in range(i + 1, len(arms_sorted)):
                        id_i = arm_map[arms_sorted[i]].take_id
                        id_j = arm_map[arms_sorted[j]].take_id
                        dt = _first_token_diff(toks[id_i], toks[id_j])
                        dp = _first_pcm_diff(pcms[id_i], pcms[id_j])
                        if dt is not None and (overall_tok is None or dt < overall_tok):
                            overall_tok = dt
                        if dp is not None and (overall_pcm is None or dp < overall_pcm):
                            overall_pcm = dp
                results.append(
                    PrefixCheckResult(
                        pilot=pilot,
                        seed=seed,
                        scope="overall_all_arms_observed",
                        arm_a=arms_sorted[0],
                        arm_b="*all_pairs*",
                        required_prefix_steps=None,
                        observed_first_token_diff_step=overall_tok,
                        observed_first_pcm_diff_sample=overall_pcm,
                        passed=True,
                        note="observational overall earliest difference (no universal lower bound)",
                    )
                )

    return results


def load_legacy_pilots(
    eval_root: Path = Path("data/eval"),
    *,
    repo_root: Path | None = None,
    strict_counts: bool = True,
) -> LoadedLegacyCorpus:
    """Load, validate, deduplicate, and prefix-audit all 4 legacy pilot directories."""
    all_takes: list[LegacyTakeRecord] = []
    all_pcms: dict[str, np.ndarray] = {}
    all_toks: dict[str, np.ndarray] = {}
    setup_by_pilot: dict[str, dict[str, Any]] = {}

    for pilot in LEGACY_PILOTS:
        recs, pcms, toks, setup = _load_one_pilot(eval_root, pilot, repo_root)
        if strict_counts:
            assert len(recs) == EXPECTED_PILOT_COUNTS[pilot], (
                f"{pilot}: expected {EXPECTED_PILOT_COUNTS[pilot]} WAVs, found {len(recs)}"
            )
        all_takes.extend(recs)
        all_pcms.update(pcms)
        all_toks.update(toks)
        setup_by_pilot[pilot] = setup

    # Canonical deduplication (suggest_release takes appear first, so coherence 100_100 links to it)
    first_seen_by_pcm: dict[str, str] = {}
    duplicate_pairs: list[tuple[str, str, str]] = []
    deduped_takes: list[LegacyTakeRecord] = []
    for rec in all_takes:
        canon = first_seen_by_pcm.get(rec.pcm_sha256)
        if canon is None:
            first_seen_by_pcm[rec.pcm_sha256] = rec.take_id
            deduped_takes.append(rec)
        else:
            # Verify sample-for-sample exact PCM equality on duplicate hash
            assert np.array_equal(all_pcms[canon], all_pcms[rec.take_id]), (
                f"SHA-256 collision or mismatch between {canon} and {rec.take_id}"
            )
            duplicate_pairs.append((canon, rec.take_id, rec.pcm_sha256))
            deduped_takes.append(
                LegacyTakeRecord(
                    **{**rec.to_dict(), "duplicate_of": canon},
                )
            )

    prefix_checks = _check_pilot_prefixes(deduped_takes, all_pcms, all_toks, setup_by_pilot)
    failed_checks = [c for c in prefix_checks if not c.passed]
    assert not failed_checks, f"Legacy prefix checks failed: {failed_checks}"

    if strict_counts:
        assert len(deduped_takes) == 48, f"Expected 48 legacy WAVs, got {len(deduped_takes)}"
        assert len(first_seen_by_pcm) == 42, (
            f"Expected 42 distinct PCM streams, got {len(first_seen_by_pcm)}"
        )
        assert len(duplicate_pairs) == 6, (
            f"Expected 6 exact duplicate pairs, got {len(duplicate_pairs)}"
        )

    return LoadedLegacyCorpus(
        takes=deduped_takes,
        pcm_by_take_id=all_pcms,
        tokens_by_take_id=all_toks,
        setup_by_pilot=setup_by_pilot,
        duplicate_pairs=duplicate_pairs,
        prefix_checks=prefix_checks,
        unique_pcm_count=len(first_seen_by_pcm),
    )
