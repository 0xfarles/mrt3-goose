#!/usr/bin/env python3
"""CLI for MRT3 Experimentation / Studio Drive Phase 5 (Slice A: Run 0 -> Run 1 -> Run 2)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mrt3_goose.experiments.audition import (
    DEFAULT_AUDITION_HOST,
    DEFAULT_AUDITION_PORT,
    BlindAuditionApp,
    make_audition_http_server,
)
from mrt3_goose.experiments.bundle import (
    assert_study_not_published,
    build_4bar_source_bundle,
    reuse_verified_bundle,
    verify_published_bundle,
)
from mrt3_goose.experiments.catalog import ExperimentCatalog
from mrt3_goose.experiments.challenges import run_synthetic_challenges
from mrt3_goose.experiments.discovery_audition import (
    DEFAULT_DISCOVERY_AUDITION_HOST,
    DEFAULT_DISCOVERY_AUDITION_PORT,
    DiscoveryAuditionApp,
    make_discovery_audition_http_server,
)
from mrt3_goose.experiments.discovery_bundle import run_discovery_d2_studio_capture
from mrt3_goose.experiments.discovery_pilot import (
    DISCOVERY_MAX_ELAPSED_SEC,
    DISCOVERY_MAX_NEW_RENDERS,
    DISCOVERY_MAX_STORAGE_BYTES,
    DISCOVERY_STUDY_ID,
    build_discovery_dry_run_manifest,
    run_discovery_pilot,
    verify_published_discovery_study,
)
from mrt3_goose.experiments.fingerprint import (
    BAR_LOCAL_CAUSAL_GUARD_SEC,
    ENCODER_PRIMING_GUARD_SEC,
    UNSLICED_FLUX_SUPPORT_MARGIN_SEC,
    compute_legacy_release_timing,
    compute_primary_y_from_fingerprint,
    extract_fingerprint_v1,
    fit_causal_prefix_phase,
    verify_legacy_timing_match,
)
from mrt3_goose.experiments.legacy_import import LEGACY_PILOTS, load_legacy_pilots
from mrt3_goose.experiments.mlx_driver import DEFAULT_MODEL_NAME
from mrt3_goose.experiments.prompt_selector import build_prompt_shortlist
from mrt3_goose.experiments.reports import render_run0_report_md
from mrt3_goose.experiments.run1 import (
    DEFAULT_PRACTICE_STUDIO_ROOT,
    RUN1_STUDY_ID,
    build_external_input_provenance_index_for_run1,
    run_m1_handoff_parity,
)
from mrt3_goose.experiments.run2 import (
    DEFAULT_MAX_ELAPSED_SEC,
    DEFAULT_MAX_NEW_RENDERS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_STORAGE_BYTES,
    RUN2_STUDY_ID,
    run_m3_screen,
)
from mrt3_goose.experiments.schema import (
    EXTRACTOR_VERSION,
    STUDY_SCHEMA,
    atomic_write_json,
    atomic_write_text,
    relpath_str,
)


def _max_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        return max((_max_numeric_diff(a[k], b[k]) for k in a if k in b), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float(abs(len(a) - len(b))) + 1.0
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b))
    return 0.0


def _legacy_ids(study_id: str, pilot: str, stem: str) -> tuple[str, str]:
    trial_id = f"{study_id}__legacy__{pilot}__{stem}"
    attempt_id = f"{trial_id}__import_v1"
    return trial_id, attempt_id


def _build_pilot_clock(
    pilot: str,
    seed: int,
    takes: list[Any],
    pcm_by_take_id: dict[str, Any],
    setup: dict[str, Any],
) -> dict[str, Any]:
    """Fit and document explicit clock provenance for one legacy `(pilot, seed)` group."""
    ref_candidates = {
        "suggest_release": "off",
        "coherence_pilot": "100_100_off",
        "jfugue_pilot": "pad",
        "groove_pilot": "stay",
    }
    ref_arm = ref_candidates[pilot]
    ref_rec = next(r for r in takes if r.pilot == pilot and r.seed == seed and r.arm == ref_arm)
    all_arms = sorted({r.arm for r in takes if r.pilot == pilot and r.seed == seed})

    if pilot == "suggest_release":
        # Arms straight/swing diverge from off at encoder frame 399 (15.96 s).
        first_step = 399
        earliest_div_sec = round(first_step * 0.04, 4)
        ph = fit_causal_prefix_phase(
            pcm_by_take_id[ref_rec.take_id],
            bpm=120.0,
            prefix_start_sec=2.0,
            earliest_divergence_sec=earliest_div_sec,
            clock_mode="common_prefix",
            reference_arm=ref_arm,
            common_prefix_verified=True,
            clock_note="All 3 arms share exact input & output through step 399 (15.96 s).",
        )
        ph.update(
            {
                "pilot": pilot,
                "seed": seed,
                "earliest_effective_divergence_step": first_step,
                "earliest_effective_divergence_sec": earliest_div_sec,
                "applied_to_arms": all_arms,
                "arms_violating_common_prefix": [],
            }
        )
        return ph

    if pilot == "coherence_pilot":
        split_frames = setup.get("split_frames") or [399]
        first_step = int(split_frames[0])
        earliest_div_sec = round(first_step * 0.04, 4)
        ph = fit_causal_prefix_phase(
            pcm_by_take_id[ref_rec.take_id],
            bpm=120.0,
            prefix_start_sec=2.0,
            earliest_divergence_sec=earliest_div_sec,
            clock_mode="common_prefix",
            reference_arm=ref_arm,
            common_prefix_verified=True,
            clock_note=(
                f"All 12 arms share exact input & output through setup.split_frames[0]="
                f"{first_step} ({earliest_div_sec:.2f} s)."
            ),
        )
        ph.update(
            {
                "pilot": pilot,
                "seed": seed,
                "earliest_effective_divergence_step": first_step,
                "earliest_effective_divergence_sec": earliest_div_sec,
                "applied_to_arms": all_arms,
                "arms_violating_common_prefix": [],
            }
        )
        return ph

    if pilot == "jfugue_pilot":
        spans = setup.get("encoder_change_spans") or {}
        first_step = min(int(span[0]) for span in spans.values() if span)
        earliest_div_sec = round(first_step * 0.04, 4)
        ph = fit_causal_prefix_phase(
            pcm_by_take_id[ref_rec.take_id],
            bpm=120.0,
            prefix_start_sec=2.0,
            earliest_divergence_sec=earliest_div_sec,
            clock_mode="common_prefix",
            reference_arm=ref_arm,
            common_prefix_verified=True,
            clock_note=(
                f"All 4 arms share exact encoder tokens through step {first_step} "
                f"({earliest_div_sec:.2f} s; min encoder_change_spans)."
            ),
        )
        ph.update(
            {
                "pilot": pilot,
                "seed": seed,
                "earliest_effective_divergence_step": first_step,
                "earliest_effective_divergence_sec": earliest_div_sec,
                "applied_to_arms": all_arms,
                "arms_violating_common_prefix": [],
            }
        )
        return ph

    # groove_pilot: stay vs pad and half vs stay diverge at step 6 (0.24 s),
    # far too short for a 4-beat common-prefix fit across all 5 arms.
    # Label explicitly as descriptive reference-arm calibration on `stay` [2.0, 8.0] s!
    spans = setup.get("encoder_change_spans") or {}
    min_step = min(int(span[0]) for span in spans.values() if span)
    min_div_sec = round(min_step * 0.04, 4)
    morph_step = int((spans.get("morph vs stay") or [218])[0])
    ph = fit_causal_prefix_phase(
        pcm_by_take_id[ref_rec.take_id],
        bpm=120.0,
        prefix_start_sec=2.0,
        earliest_divergence_sec=round(morph_step * 0.04, 4),
        clock_mode="reference_arm_descriptive",
        reference_arm=ref_arm,
        common_prefix_verified=False,
        clock_note=(
            f"Descriptive reference-arm calibration on 'stay' [2.0, {morph_step * 0.04:.2f}] s. "
            f"NOT common history across all 5 arms: 'pad' and 'half' diverge at step {min_step} "
            f"({min_div_sec:.2f} s). Only subset ['stay', 'morph', 'step'] shares prefix "
            f"through step {morph_step} ({morph_step * 0.04:.2f} s)."
        ),
    )
    ph.update(
        {
            "pilot": pilot,
            "seed": seed,
            "earliest_effective_divergence_step": min_step,
            "earliest_effective_divergence_sec": min_div_sec,
            "applied_to_arms": all_arms,
            "arms_violating_common_prefix": ["half", "pad"],
            "common_prefix_subset_arms": ["morph", "stay", "step"],
            "common_prefix_subset_end_step": morph_step,
        }
    )
    return ph


def _compute_legacy_coverage_diagnostic(
    takes: list[Any],
    fingerprints_by_take: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Report per-pilot & per-bar diagnostic availability across the 42 unique legacy streams."""
    seen_pcm: set[str] = set()
    by_pilot: dict[str, dict[str, Any]] = {}
    unique_total = 0
    unique_y_avail = 0

    pilot_bar_ok: dict[str, Counter[int]] = defaultdict(Counter)
    pilot_bar_total: dict[str, Counter[int]] = defaultdict(Counter)
    pilot_bar_reasons: dict[str, dict[int, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    pilot_y_counts: dict[str, Counter[str]] = defaultdict(Counter)
    pilot_unavail_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in takes:
        if rec.pcm_sha256 in seen_pcm:
            continue
        seen_pcm.add(rec.pcm_sha256)
        unique_total += 1
        fp = fingerprints_by_take[rec.take_id]
        pilot = rec.pilot

        # Apply the Run 2 6-bar diagnostic check uniformly (observing bars 12,13,14 vs 4/8,5,6)
        yres = compute_primary_y_from_fingerprint(fp, earliest_divergence_sec=16.0)
        if yres["available"]:
            unique_y_avail += 1
            pilot_y_counts[pilot]["available"] += 1
        else:
            pilot_y_counts[pilot]["unavailable"] += 1
            pilot_unavail_examples[pilot].append(
                {
                    "take_id": rec.take_id,
                    "reason": yres["unavailable_reason"],
                }
            )

        for b in fp["bars"]:
            bi = int(b["bar_index_1based"])
            pilot_bar_total[pilot][bi] += 1
            if b["available"]:
                pilot_bar_ok[pilot][bi] += 1
            else:
                reason = str(b.get("abstain_reason") or "unavailable")
                pilot_bar_reasons[pilot][bi][reason] += 1

    for pilot in LEGACY_PILOTS:
        tot_takes = pilot_y_counts[pilot]["available"] + pilot_y_counts[pilot]["unavailable"]
        bar_rows: dict[str, Any] = {}
        for bi in sorted(pilot_bar_total[pilot]):
            tot_b = pilot_bar_total[pilot][bi]
            ok_b = pilot_bar_ok[pilot][bi]
            bar_rows[str(bi)] = {
                "available": ok_b,
                "total": tot_b,
                "rate": round(ok_b / max(1, tot_b), 4),
                "abstain_reasons": dict(pilot_bar_reasons[pilot][bi]),
            }
        # Summarize specifically across the 6 Run 2 diagnostic bars (4,5,6,12,13,14)
        diag_bars = (4, 5, 6, 12, 13, 14)
        diag_ok = sum(pilot_bar_ok[pilot][bi] for bi in diag_bars)
        diag_tot = sum(pilot_bar_total[pilot][bi] for bi in diag_bars)
        by_pilot[pilot] = {
            "unique_takes": tot_takes,
            "diagnostic_6bar_y_available": pilot_y_counts[pilot]["available"],
            "diagnostic_6bar_y_unavailable": pilot_y_counts[pilot]["unavailable"],
            "diagnostic_6bar_cell_available": diag_ok,
            "diagnostic_6bar_cell_total": diag_tot,
            "per_bar": bar_rows,
            "unavailable_takes": pilot_unavail_examples[pilot],
        }

    return {
        "diagnostic_only_note": (
            "Diagnostic check applying Run 2's strict 6-bar availability rule to the 42 unique "
            "legacy pilot streams (which have heterogeneous designs). Not a prediction of Run 2 "
            "success; re-check coverage on Run 1 renders and Run 2 Block 1 before expanding."
        ),
        "unique_streams_total": unique_total,
        "diagnostic_6bar_y_available_total": unique_y_avail,
        "diagnostic_6bar_y_unavailable_total": unique_total - unique_y_avail,
        "by_pilot": by_pilot,
    }


def cmd_run0(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    repo_root = Path(args.repo_root).resolve()
    eval_root = Path(args.eval_root)
    if not eval_root.is_absolute():
        eval_root = repo_root / eval_root
    experiments_root = Path(args.experiments_root)
    if not experiments_root.is_absolute():
        experiments_root = repo_root / experiments_root

    study_id = str(args.study_id)
    out_dir = experiments_root / study_id
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = ExperimentCatalog(experiments_root, repo_root=repo_root)

    supersedes = args.supersedes
    if supersedes is None and study_id != "run0_fingerprint_v1":
        prior = experiments_root / "run0_fingerprint_v1" / "design.json"
        if prior.is_file():
            supersedes = "run0_fingerprint_v1"

    print(
        f"[Run 0] Study={study_id} (extractor={EXTRACTOR_VERSION}, supersedes={supersedes}) "
        f"— loading & auditing legacy 48 WAVs under {eval_root}...",
        flush=True,
    )
    corpus = load_legacy_pilots(eval_root, repo_root=repo_root, strict_counts=True)

    # 1. Reproduce suggest_release/timing.json independently (strictly read-only!)
    sr_pcms: dict[int, dict[str, Any]] = {}
    for rec in corpus.takes:
        if rec.pilot == "suggest_release":
            sr_pcms.setdefault(rec.seed, {})[rec.arm] = corpus.pcm_by_take_id[rec.take_id]
    reproduced_timing, release_b24 = compute_legacy_release_timing(sr_pcms)
    golden_timing = json.loads((eval_root / "suggest_release" / "timing.json").read_text("utf-8"))
    timing_mismatches = verify_legacy_timing_match(reproduced_timing, golden_timing)
    assert not timing_mismatches, f"Legacy timing reproduction failed: {timing_mismatches[:5]}"

    # 2. Fit explicit per-pilot/seed clocks with full provenance
    phase_by_pilot_seed: dict[tuple[str, int], dict[str, Any]] = {}
    clock_provenance_rows: list[dict[str, Any]] = []
    for pilot in LEGACY_PILOTS:
        for seed in sorted({r.seed for r in corpus.takes if r.pilot == pilot}):
            ph = _build_pilot_clock(
                pilot,
                seed,
                corpus.takes,
                corpus.pcm_by_take_id,
                corpus.setup_by_pilot[pilot],
            )
            phase_by_pilot_seed[(pilot, seed)] = ph
            clock_provenance_rows.append(ph)

    # Register study + all 48 legacy trials, immutable attempt manifests, & versioned analyses
    selected_prompts = {
        "anchor_A": "2026-04-10::big modern",
        "contrast_B": args.selected_prompt_b,
        "reserve_C_sealed": args.selected_reserve_c,
    }
    design_payload: dict[str, Any] = {
        "schema": STUDY_SCHEMA,
        "study_id": study_id,
        "milestone": "M0_Run0",
        "extractor_version": EXTRACTOR_VERSION,
        "supersedes": supersedes,
        "eval_root": relpath_str(eval_root, repo_root),
        "mlx_renders": 0,
        "selected_prompts": selected_prompts,
        "time_support_contract": {
            "bar_feature_slicing": "strictly_local_bar_pcm_[s0,s1)",
            "bar_local_leakage_sec": 0.0,
            "bar_boundary_guard_sec": BAR_LOCAL_CAUSAL_GUARD_SEC,
            "unsliced_legacy_flux_margin_sec": UNSLICED_FLUX_SUPPORT_MARGIN_SEC,
            "default_encoder_priming_guard_sec": ENCODER_PRIMING_GUARD_SEC,
        },
        "description": (
            "Run 0 legacy 48-WAV fingerprint calibration, timing reproduction, "
            "synthetic scorer challenges, MusicCoCa prompt shortlist, and catalog import."
        ),
    }
    catalog.register_study(study_id, design_payload)

    trial_rows: list[dict[str, Any]] = []
    fingerprints_by_take: dict[str, dict[str, Any]] = {}
    for rec in corpus.takes:
        stem = Path(rec.wav_relpath).stem
        trial_id, _ = _legacy_ids(study_id, rec.pilot, stem)
        k4 = (
            [int(x) for x in rec.style_codes_raw[:4]]
            if rec.style_codes_raw and len(rec.style_codes_raw) >= 4
            else None
        )
        trial_rows.append(
            {
                "trial_id": trial_id,
                "study_id": study_id,
                "pilot": rec.pilot,
                "block_id": f"{rec.pilot}__seed_{rec.seed}",
                "arm": rec.arm,
                "prompt_id": rec.prompt_source,
                "guide_track_source": rec.guide_track_source,
                "prompt_k4": k4,
                "model_name": rec.model_name,
                "role": rec.role,
                "seed": rec.seed,
                "status": "completed",
                "origin": "legacy_pilot_import",
            }
        )

    catalog.write_trials(study_id, trial_rows)

    for rec in corpus.takes:
        stem = Path(rec.wav_relpath).stem
        trial_id, attempt_id = _legacy_ids(study_id, rec.pilot, stem)
        k4 = (
            [int(x) for x in rec.style_codes_raw[:4]]
            if rec.style_codes_raw and len(rec.style_codes_raw) >= 4
            else None
        )
        ph_info = phase_by_pilot_seed[(rec.pilot, rec.seed)]
        toks = corpus.tokens_by_take_id.get(rec.take_id)
        q0 = toks[:, 0] if toks is not None else None
        fp = extract_fingerprint_v1(
            corpus.pcm_by_take_id[rec.take_id],
            bpm=120.0,
            beats_per_bar=4,
            phase_sec=float(ph_info["phase_sec"]),
            phase_info=ph_info,
            raw_q0=q0,
        )
        fingerprints_by_take[rec.take_id] = fp

        manifest_payload = {
            "status": "completed",
            "origin": "legacy_pilot_import",
            "take_id": rec.take_id,
            "pilot": rec.pilot,
            "block_id": f"{rec.pilot}__seed_{rec.seed}",
            "arm": rec.arm,
            "seed": rec.seed,
            "prompt_id": rec.prompt_source,
            "guide_track_source": rec.guide_track_source,
            "prompt_k4": k4,
            "style_codes_raw": rec.style_codes_raw,
            "style_rvq_levels": rec.style_rvq_levels,
            "model_name": rec.model_name,
            "role": rec.role,
            "cfg_scales": rec.cfg_scales,
            "dad_alpha_schedule": rec.dad_alpha_schedule,
            "temperature": rec.temperature,
            "top_k": rec.top_k,
            "wav_relpath": rec.wav_relpath,
            "wav_file_sha256": rec.wav_file_sha256,
            "pcm_sha256": rec.pcm_sha256,
            "sample_rate": rec.sample_rate,
            "channels": rec.channels,
            "frames": rec.frames,
            "duration_sec": rec.duration_sec,
            "num_steps_25hz": rec.num_steps_25hz,
            "tokens_relpath": rec.tokens_relpath,
            "tokens_sha256": rec.tokens_sha256,
            "tokens_shape": rec.tokens_shape,
            "guitar_tokens_sha256": rec.guitar_tokens_sha256,
            "legacy_duplicate_of": rec.duplicate_of,
            "missing_fields": rec.missing_fields,
            "failure": None,
            "replay_recipe": {
                "read_only_legacy_wav": rec.wav_relpath,
                "model_name": rec.model_name,
                "role": rec.role,
                "seed": rec.seed,
                "prompt_source": rec.prompt_source,
                "guide_track_source": rec.guide_track_source,
                "style_codes_raw": rec.style_codes_raw,
                "style_rvq_levels": rec.style_rvq_levels,
                "cfg_scales": rec.cfg_scales,
                "dad_alpha_schedule": rec.dad_alpha_schedule,
                "temperature": rec.temperature,
                "top_k": rec.top_k,
            },
        }
        catalog.record_attempt(
            study_id=study_id,
            trial_id=trial_id,
            attempt_id=attempt_id,
            manifest=manifest_payload,
        )
        catalog.record_analysis(
            study_id=study_id,
            trial_id=trial_id,
            attempt_id=attempt_id,
            extractor_version=EXTRACTOR_VERSION,
            fingerprint_payload=fp,
        )

    # Verify duplicate pairs yield bit-identical features under identical clocks & settings
    dup_pair_rows: list[dict[str, Any]] = []
    all_dups_identical = True
    for canon_id, dup_id, pcm_sha in corpus.duplicate_pairs:
        fp_c = fingerprints_by_take[canon_id]
        fp_d = fingerprints_by_take[dup_id]
        diff = _max_numeric_diff(fp_c["bars"], fp_d["bars"])
        if diff != 0.0:
            all_dups_identical = False
        dup_pair_rows.append(
            {
                "canonical": canon_id,
                "duplicate": dup_id,
                "pcm_sha256": pcm_sha,
                "max_numeric_diff": diff,
            }
        )
    assert all_dups_identical, f"Duplicate pair feature mismatch: {dup_pair_rows}"

    # Diagnostic coverage across all 42 unique legacy streams by pilot & bar
    coverage_diagnostic = _compute_legacy_coverage_diagnostic(corpus.takes, fingerprints_by_take)

    # 3. Run all synthetic scorer challenges (11/11 including C11 ambiguous timing vs clear zero)
    print("[Run 0] Running deterministic synthetic scorer challenges...", flush=True)
    challenges = run_synthetic_challenges(failure_pages_dir=out_dir / "challenge_failures")
    assert challenges["all_passed"], f"Synthetic challenges failed: {challenges}"

    # 4. Build verified Prompt B & sealed Reserve C shortlist (standalone MusicCoCa, 0 MLX renders)
    print(
        "[Run 0] Building MusicCoCa-verified Prompt B & Reserve C shortlist (zero MLX renders)...",
        flush=True,
    )
    prompt_shortlist = build_prompt_shortlist(
        repo_root=repo_root,
        prompt_db_path=Path(args.prompt_db),
        magenta_home=Path(args.magenta_home) if args.magenta_home else None,
        encode_musiccoca=not args.skip_musiccoca,
    )

    by_pilot: dict[str, Any] = {}
    for pilot in LEGACY_PILOTS:
        precs = [r for r in corpus.takes if r.pilot == pilot]
        by_pilot[pilot] = {
            "count": len(precs),
            "steps": precs[0].num_steps_25hz,
            "duration_sec": precs[0].duration_sec,
            "missing_fields_union": sorted({m for r in precs for m in r.missing_fields}),
            "guide_track_sources": sorted(
                {r.guide_track_source for r in precs if r.guide_track_source is not None}
            ),
            "prompt_sources": sorted(
                {r.prompt_source for r in precs if r.prompt_source is not None}
            ),
        }
    corpus_summary = {
        "total_wavs": len(corpus.takes),
        "unique_pcm_streams": corpus.unique_pcm_count,
        "duplicate_pairs_count": len(corpus.duplicate_pairs),
        "by_pilot": by_pilot,
        "prefix_checks": [c.to_dict() for c in corpus.prefix_checks],
        "clock_provenance": clock_provenance_rows,
        "coverage_diagnostic": coverage_diagnostic,
    }
    legacy_repro_payload = {
        "exact_match": len(timing_mismatches) == 0,
        "mismatches": timing_mismatches,
        "reproduced": reproduced_timing,
        "release_bars_2_4": release_b24,
    }
    duplicate_audit = {
        "all_identical": all_dups_identical,
        "pairs": dup_pair_rows,
    }

    # Record versioned immutable comparison artifacts in the global catalog
    catalog.record_comparison(
        study_id=study_id,
        comparison_id="legacy_suggest_release_repro",
        extractor_version=EXTRACTOR_VERSION,
        payload=legacy_repro_payload,
    )
    catalog.record_comparison(
        study_id=study_id,
        comparison_id="legacy_prefix_duplicate_clock_and_coverage_audit",
        extractor_version=EXTRACTOR_VERSION,
        payload={
            "corpus_summary": corpus_summary,
            "duplicate_feature_audit": duplicate_audit,
        },
    )
    catalog.record_comparison(
        study_id=study_id,
        comparison_id="synthetic_challenges",
        extractor_version=EXTRACTOR_VERSION,
        payload=challenges,
    )

    # Also write study-level convenience JSON artifacts
    atomic_write_json(
        out_dir / "legacy_inventory.json",
        {
            "summary": corpus_summary,
            "duplicate_feature_audit": duplicate_audit,
            "takes": [r.to_dict() for r in corpus.takes],
        },
    )
    atomic_write_json(out_dir / "legacy_timing_reproduction.json", legacy_repro_payload)
    atomic_write_json(out_dir / "synthetic_challenges.json", challenges)
    atomic_write_json(out_dir / "prompt_candidates.json", prompt_shortlist)

    # Verify 100% rebuildability of BOTH counts AND exact row identities before/after rebuild!
    before_rebuild = catalog.summary()
    before_identities = catalog.identity_snapshot()
    after_rebuild = catalog.rebuild_from_disk()
    after_identities = catalog.identity_snapshot()
    assert before_rebuild == after_rebuild, (
        f"Global catalog rebuild summary mismatch: before={before_rebuild} vs after={after_rebuild}"
    )
    assert before_identities == after_identities, (
        "Global catalog rebuild row-identity mismatch between pre- and post-rebuild SQLite!"
    )
    catalog_summary = {
        **after_rebuild,
        "rebuild_verified": True,
        "rebuild_identities_verified": True,
    }

    report_md = render_run0_report_md(
        study_id=study_id,
        extractor_version=EXTRACTOR_VERSION,
        supersedes=supersedes,
        corpus_summary=corpus_summary,
        legacy_repro=legacy_repro_payload,
        duplicate_feature_audit=duplicate_audit,
        challenges=challenges,
        prompt_shortlist=prompt_shortlist,
        catalog_summary=catalog_summary,
        selected_prompts=selected_prompts,
    )
    report_path = atomic_write_text(out_dir / "report.md", report_md)

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[Run 0] DONE in {elapsed:.2f}s — {study_id} ({EXTRACTOR_VERSION}) cataloged: "
        f"{catalog_summary['studies_count']} studies, {catalog_summary['trials_count']} trials, "
        f"{catalog_summary['attempts_count']} attempts, {catalog_summary['unique_pcm_count']} "
        f"unique PCM, rebuild_identities_verified=True; "
        f"6-bar diagnostic coverage={coverage_diagnostic['diagnostic_6bar_y_available_total']}/"
        f"{coverage_diagnostic['unique_streams_total']}; "
        f"timing.json exact match; {challenges['passed']}/{challenges['total']} challenges passed; "
        f"MusicCoCa verified={prompt_shortlist['musiccoca_verified']}.",
        flush=True,
    )
    print(f"[Run 0] Global catalog: {catalog.db_path}", flush=True)
    print(f"[Run 0] Gate A report: {report_path}", flush=True)
    return 0


def cmd_build_bundle(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    experiments_root = Path(args.experiments_root)
    if not experiments_root.is_absolute():
        experiments_root = repo_root / experiments_root
    study_id = str(args.study_id)
    study_dir = experiments_root / study_id

    if args.verify_only:
        manifest = verify_published_bundle(study_dir)
        print(json.dumps({"verified": True, "study_id": study_id, "bundle": manifest}, indent=2))
        return 0

    assert_study_not_published(
        study_dir, study_id=study_id, experiments_root=experiments_root, check_bundle=True
    )
    if args.reuse_bundle_from:
        src = Path(args.reuse_bundle_from)
        if not src.is_dir():
            src = experiments_root / str(args.reuse_bundle_from)
        manifest = reuse_verified_bundle(
            src, study_dir, repo_root=repo_root, experiments_root=experiments_root
        )
    else:
        manifest = build_4bar_source_bundle(
            study_dir,
            repo_root=repo_root,
            kit_dir=Path(args.kit_dir) if args.kit_dir else None,
            guitar_seed=int(args.guitar_seed),
            experiments_root=experiments_root,
        )
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_run1(args: argparse.Namespace) -> int:
    res = run_m1_handoff_parity(
        repo_root=Path(args.repo_root),
        experiments_root=Path(args.experiments_root),
        practice_studio_root=Path(args.practice_studio_root),
        study_id=str(args.study_id),
        model_name=str(args.model_name),
        magenta_home=Path(args.magenta_home) if args.magenta_home else None,
        kit_dir=Path(args.kit_dir) if args.kit_dir else None,
        prompt_b_id=str(args.prompt_b),
        reserve_c_id=str(args.reserve_c),
        reuse_bundle_from=args.reuse_bundle_from,
        verify_only=bool(args.verify_only),
    )
    if args.verify_only:
        print(json.dumps(res, indent=2))
        return 0
    print(
        json.dumps(
            {
                "study_id": res["study_id"],
                "elapsed_sec": res["elapsed_sec"],
                "report_path": res["report_path"],
                "catalog_studies": res["catalog_summary"]["studies_count"],
                "catalog_attempts": res["catalog_summary"]["attempts_count"],
            },
            indent=2,
        )
    )
    return 0


def cmd_run2(args: argparse.Namespace) -> int:
    res = run_m3_screen(
        repo_root=Path(args.repo_root),
        experiments_root=Path(args.experiments_root),
        practice_studio_root=Path(args.practice_studio_root),
        study_id=str(args.study_id),
        reuse_bundle_from=str(args.reuse_bundle_from),
        model_name=str(args.model_name),
        magenta_home=Path(args.magenta_home) if args.magenta_home else None,
        prompt_b_id=str(args.prompt_b),
        reserve_c_id=str(args.reserve_c),
        max_new_renders=int(args.max_new_renders),
        max_retries=int(args.max_retries),
        max_elapsed_sec=float(args.max_elapsed_sec),
        max_storage_bytes=int(args.max_storage_bytes),
        dry_run=bool(args.dry_run),
        resume=bool(args.resume),
        verify_only=bool(args.verify_only),
        all_takes_audition=bool(args.all_takes_audition),
    )
    if args.dry_run or args.verify_only:
        print(json.dumps(res, indent=2))
        return 0
    # Print strictly blind-safe operational summary (never echo blind keys or labels!)
    print(
        json.dumps(
            {
                "study_id": res["study_id"],
                "elapsed_sec": res["elapsed_sec"],
                "stage1_passed": res["stage1_passed"],
                "takes_completed": res["takes_completed"],
                "budget_used": res["budget_used"],
                "max_new_renders": res["max_new_renders"],
                "audition_total_clips": res["audition_total_clips"],
                "audition_session_revealed": res["audition_session_revealed"],
                "report_path": res["report_path"],
                "catalog_studies": res["catalog_summary"]["studies_count"],
                "catalog_attempts": res["catalog_summary"]["attempts_count"],
            },
            indent=2,
        )
    )
    return 0


def cmd_audition(args: argparse.Namespace) -> int:
    app = BlindAuditionApp(
        study_id=str(args.study_id),
        experiments_root=Path(args.experiments_root),
        repo_root=Path(args.repo_root),
    )
    server = make_audition_http_server(app, host=DEFAULT_AUDITION_HOST, port=int(args.port))
    url = f"http://{DEFAULT_AUDITION_HOST}:{int(args.port)}/"
    q = app.get_queue_payload()
    print(
        f"[Audition] Serving blind queue for {args.study_id} at {url} "
        f"({q['rated_count']}/{q['total_clips']} rated, "
        f"blind_lock={'OPEN' if q['session_revealed'] else 'ACTIVE'}). Ctrl-C to stop.",
        flush=True,
    )
    if args.open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    experiments_root = Path(args.experiments_root)
    if not experiments_root.is_absolute():
        experiments_root = repo_root / experiments_root
    action = args.catalog_action
    read_only_actions = {"stats", "duplicates", "failures", "query", "replay", "resolve-input"}
    catalog = ExperimentCatalog(
        experiments_root,
        repo_root=repo_root,
        read_only=(action in read_only_actions and (experiments_root / "catalog.sqlite").is_file()),
    )
    if action == "rebuild":
        res = catalog.rebuild_from_disk()
    elif action == "stats":
        res = catalog.summary()
    elif action == "duplicates":
        res = {"duplicates": catalog.list_duplicates(cross_study_only=args.cross_study_only)}
    elif action == "failures":
        res = {"failures": catalog.list_failures(study_id=args.study_id)}
    elif action == "query":
        rows = catalog.query_attempts(
            study_id=args.study_id,
            pilot=args.pilot,
            model_name=args.model_name,
            prompt_id=args.prompt_id,
            guide_track_source=args.guide_track,
            seed=args.seed,
            arm=args.arm,
            status=args.status,
            extractor_version=args.extractor_version,
            exclude_duplicates=args.exclude_duplicates,
            only_failures=args.only_failures,
            limit=args.limit,
        )
        res = {"count": len(rows), "attempts": rows}
    elif action == "replay":
        res = catalog.get_replay_bundle(args.attempt_id, study_id=args.study_id)
    elif action == "resolve-input":
        res = catalog.resolve_attempt_input(args.attempt_id, study_id=args.study_id)
    elif action == "index-run1-inputs":
        idx_path = build_external_input_provenance_index_for_run1(
            study_id=str(args.study_id),
            repo_root=repo_root,
            experiments_root=experiments_root,
            version=str(args.version),
        )
        res = {"study_id": str(args.study_id), "index_path": str(idx_path), "verified": True}
    else:
        raise ValueError(f"Unknown catalog action: {action}")
    print(json.dumps(res, indent=2))
    return 0


def cmd_discovery_stage_drive(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    exp_root = (repo_root / args.experiments_root).resolve()
    study_dir = exp_root / str(args.study_id)
    summary = run_discovery_d2_studio_capture(
        study_dir=study_dir,
        repo_root=repo_root,
        practice_studio_root=Path(args.practice_studio_root),
        source_run1_dir=(exp_root / str(args.source_run1)) if args.source_run1 else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_discovery_pilot(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    exp_root = (repo_root / args.experiments_root).resolve()
    if args.verify_only:
        res = verify_published_discovery_study(
            study_id=str(args.study_id),
            repo_root=repo_root,
            experiments_root=exp_root,
            practice_studio_root=Path(args.practice_studio_root),
            allow_stopped=bool(args.allow_stopped),
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.dry_run:
        res = build_discovery_dry_run_manifest(
            study_id=str(args.study_id),
            repo_root=repo_root,
            experiments_root=exp_root,
            practice_studio_root=Path(args.practice_studio_root),
            model_name=str(args.model_name),
            magenta_home=args.magenta_home,
        )
        print(json.dumps(res, indent=2))
        return 0
    res = run_discovery_pilot(
        study_id=str(args.study_id),
        repo_root=repo_root,
        experiments_root=exp_root,
        practice_studio_root=Path(args.practice_studio_root),
        model_name=str(args.model_name),
        magenta_home=args.magenta_home,
        max_new_renders=int(args.max_new_renders),
        max_elapsed_sec=float(args.max_elapsed_sec),
        max_storage_bytes=int(args.max_storage_bytes),
        resume=bool(args.resume),
        dry_run=False,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_discovery_audition(args: argparse.Namespace) -> int:
    import webbrowser

    repo_root = Path(args.repo_root).resolve()
    exp_root = (repo_root / args.experiments_root).resolve()
    app = DiscoveryAuditionApp(
        study_id=str(args.study_id),
        experiments_root=exp_root,
        repo_root=repo_root,
    )
    server = make_discovery_audition_http_server(
        app, host=DEFAULT_DISCOVERY_AUDITION_HOST, port=int(args.port)
    )
    url = f"http://{DEFAULT_DISCOVERY_AUDITION_HOST}:{int(args.port)}/"
    print(f"[Discovery Audition] Serving {args.study_id} at {url} (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Discovery Audition] Stopped.", flush=True)
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path("."))
    p.add_argument("--experiments-root", type=Path, default=Path("data/eval/experiments"))
    sub = p.add_subparsers(dest="command", required=True)

    p0 = sub.add_parser(
        "run0",
        help="Run 0 (M0): Audit & catalog 48 legacy WAVs, validate extractor, shortlist prompts",
    )
    p0.add_argument("--study-id", default="run0_fingerprint_v1_rev2")
    p0.add_argument("--supersedes", default=None)
    p0.add_argument("--eval-root", type=Path, default=Path("data/eval"))
    p0.add_argument("--prompt-db", type=Path, default=Path("data/prompt_index.sqlite"))
    p0.add_argument("--magenta-home", type=Path, default=None)
    p0.add_argument("--selected-prompt-b", default="B3")
    p0.add_argument("--selected-reserve-c", default="C1")
    p0.add_argument(
        "--skip-musiccoca",
        action="store_true",
        help="Skip standalone MusicCoCa k=4 verification (marks shortlist provisional)",
    )
    p0.set_defaults(func=cmd_run0)

    pb = sub.add_parser(
        "build-bundle",
        help="Build or verify the immutable 4-bar 120 BPM Am7->D9 source bundle & Drive fixtures",
    )
    pb.add_argument("--study-id", default=RUN1_STUDY_ID)
    pb.add_argument("--kit-dir", type=Path, default=None)
    pb.add_argument("--guitar-seed", type=int, default=900)
    pb.add_argument(
        "--reuse-bundle-from",
        default=None,
        help="Reuse an existing verified bundle (study ID or directory) by hash",
    )
    pb.add_argument(
        "--verify-only",
        action="store_true",
        help="Strictly read-only verification of an existing published bundle (zero writes)",
    )
    pb.set_defaults(func=cmd_build_bundle)

    p1 = sub.add_parser(
        "run1",
        help="Run 1 (M1): Studio Drive -> MLX handoff parity & Gate B evidence",
    )
    p1.add_argument("--study-id", default=RUN1_STUDY_ID)
    p1.add_argument("--practice-studio-root", type=Path, default=DEFAULT_PRACTICE_STUDIO_ROOT)
    p1.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p1.add_argument("--magenta-home", type=Path, default=None)
    p1.add_argument("--kit-dir", type=Path, default=None)
    p1.add_argument("--prompt-b", default="B3")
    p1.add_argument("--reserve-c", default="C1")
    p1.add_argument(
        "--reuse-bundle-from",
        default=None,
        help="Reuse an existing verified bundle (study ID or directory) by hash",
    )
    p1.add_argument(
        "--verify-only",
        action="store_true",
        help="Strictly read-only verification of a published Run 1 study (zero writes/renders)",
    )
    p1.set_defaults(func=cmd_run1)

    p2 = sub.add_parser(
        "run2",
        help="Run 2 (M3): 16-take 2x2x2x2 factorial screen with Stage 1 gate & blind queue",
    )
    p2.add_argument("--study-id", default=RUN2_STUDY_ID)
    p2.add_argument("--reuse-bundle-from", default=RUN1_STUDY_ID)
    p2.add_argument("--practice-studio-root", type=Path, default=DEFAULT_PRACTICE_STUDIO_ROOT)
    p2.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p2.add_argument("--magenta-home", type=Path, default=None)
    p2.add_argument("--prompt-b", default="B3")
    p2.add_argument("--reserve-c", default="C1")
    p2.add_argument("--max-new-renders", type=int, default=DEFAULT_MAX_NEW_RENDERS)
    p2.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    p2.add_argument("--max-elapsed-sec", type=float, default=DEFAULT_MAX_ELAPSED_SEC)
    p2.add_argument("--max-storage-bytes", type=int, default=DEFAULT_MAX_STORAGE_BYTES)
    p2.add_argument("--dry-run", action="store_true")
    p2.add_argument("--resume", action="store_true")
    p2.add_argument("--verify-only", action="store_true")
    p2.add_argument("--all-takes-audition", action="store_true")
    p2.set_defaults(func=cmd_run2)

    pa = sub.add_parser(
        "audition",
        help="Serve the full-session blind audition player on 127.0.0.1:8789",
    )
    pa.add_argument("--study-id", default=RUN2_STUDY_ID)
    pa.add_argument("--port", type=int, default=DEFAULT_AUDITION_PORT)
    pa.add_argument("--open", action="store_true")
    pa.set_defaults(func=cmd_audition)

    pds = sub.add_parser(
        "discovery-stage-drive",
        help=(
            "Gate D2: stage 5 guitar-free arms, run exploratory + 5 fresh MCP "
            "simulators & PK/T CLI"
        ),
    )
    pds.add_argument("--study-id", default=DISCOVERY_STUDY_ID)
    pds.add_argument("--source-run1", default=RUN1_STUDY_ID)
    pds.add_argument("--practice-studio-root", type=Path, default=DEFAULT_PRACTICE_STUDIO_ROOT)
    pds.set_defaults(func=cmd_discovery_stage_drive)

    pdp = sub.add_parser(
        "discovery-pilot",
        help="Run or verify the 11-render guitar-free discovery pilot (or --dry-run manifest)",
    )
    pdp.add_argument("--study-id", default=DISCOVERY_STUDY_ID)
    pdp.add_argument("--practice-studio-root", type=Path, default=DEFAULT_PRACTICE_STUDIO_ROOT)
    pdp.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    pdp.add_argument("--magenta-home", type=Path, default=None)
    pdp.add_argument("--max-new-renders", type=int, default=DISCOVERY_MAX_NEW_RENDERS)
    pdp.add_argument("--max-elapsed-sec", type=float, default=DISCOVERY_MAX_ELAPSED_SEC)
    pdp.add_argument("--max-storage-bytes", type=int, default=DISCOVERY_MAX_STORAGE_BYTES)
    pdp.add_argument("--dry-run", action="store_true")
    pdp.add_argument("--resume", action="store_true")
    pdp.add_argument("--verify-only", action="store_true")
    pdp.add_argument("--allow-stopped", action="store_true")
    pdp.set_defaults(func=cmd_discovery_pilot)

    pda = sub.add_parser(
        "discovery-audition",
        help=(
            "Serve the discovery pilot [0, 24) s blind ballot & locked rescue UI "
            "on 127.0.0.1:8790"
        ),
    )
    pda.add_argument("--study-id", default=DISCOVERY_STUDY_ID)
    pda.add_argument("--port", type=int, default=DEFAULT_DISCOVERY_AUDITION_PORT)
    pda.add_argument("--open", action="store_true")
    pda.set_defaults(func=cmd_discovery_audition)

    pc = sub.add_parser("catalog", help="Inspect, query, or rebuild the global experiment catalog")
    csub = pc.add_subparsers(dest="catalog_action", required=True)

    csub.add_parser("rebuild", help="Rebuild catalog.sqlite strictly from durable files on disk")
    csub.add_parser("stats", help="Show global cross-study catalog summary counts")

    p_dup = csub.add_parser("duplicates", help="List exact-PCM duplicate relationships")
    p_dup.add_argument("--cross-study-only", action="store_true")

    p_fail = csub.add_parser("failures", help="List cataloged failures across studies")
    p_fail.add_argument("--study-id", default=None)

    p_q = csub.add_parser("query", help="Search attempts across studies")
    p_q.add_argument("--study-id", default=None)
    p_q.add_argument("--pilot", default=None)
    p_q.add_argument("--model-name", default=None)
    p_q.add_argument("--prompt-id", default=None)
    p_q.add_argument("--guide-track", default=None)
    p_q.add_argument("--seed", type=int, default=None)
    p_q.add_argument("--arm", default=None)
    p_q.add_argument("--status", default=None)
    p_q.add_argument("--extractor-version", default=None)
    p_q.add_argument("--exclude-duplicates", action="store_true")
    p_q.add_argument("--only-failures", action="store_true")
    p_q.add_argument("--limit", type=int, default=100)

    p_rep = csub.add_parser("replay", help="Print full immutable replay bundle for one attempt")
    p_rep.add_argument("attempt_id")
    p_rep.add_argument("--study-id", default=None)

    p_ri = csub.add_parser(
        "resolve-input",
        help="Resolve and cryptographically verify exact model input for one attempt",
    )
    p_ri.add_argument("attempt_id")
    p_ri.add_argument("--study-id", default=None)

    p_idx = csub.add_parser(
        "index-run1-inputs",
        help="Create immutable external versioned input-provenance index for published Run 1",
    )
    p_idx.add_argument("--study-id", default=RUN1_STUDY_ID)
    p_idx.add_argument("--version", default="v1")

    pc.set_defaults(func=cmd_catalog)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
