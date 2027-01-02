"""Resumable M1 + M2 pilot execution pipeline and Section 5 multi-axis reporting."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.transitions.audition_server import PilotAuditionService, verify_all_playback_links
from mrt3_goose.transitions.beat_grid import build_beat_and_bar_grid
from mrt3_goose.transitions.detectors import detect_transitions_on_source
from mrt3_goose.transitions.features import (
    extract_bar_features,
    load_stem_bundle_48k,
    read_stereo_resampled_48k,
)
from mrt3_goose.transitions.inventory import (
    DEFAULT_PILOT_PERFORMANCE_IDS,
    ContiguousStemSource,
    PerformanceRecord,
    build_corpus_inventory,
)
from mrt3_goose.transitions.store import (
    TransitionPilotStore,
    _np_json_default,
    build_pilot_listening_queue,
    match_m2_against_m1_and_plan_m3,
)
from mrt3_goose.transitions.timebase import ANALYSIS_VERSION, ROUNDING_SPEC


def _try_load_cached_musiccoca_codebook(repo_root: Path) -> np.ndarray | None:
    """Load cached `(12, 1024, 768)` MusicCoCa codebook if present locally without network."""
    candidates = [
        repo_root / "data" / "musiccoca_rvq_codebook.npy",
        Path.home()
        / "Documents"
        / "Magenta"
        / "magenta-rt-v3"
        / "resources"
        / "musiccoca"
        / "musiccoca_rvq_codebook.npy",
    ]
    for p in candidates:
        try:
            if p.is_file():
                arr = np.load(str(p))
                if arr.ndim == 3 and arr.shape[0] == 12:
                    return arr.astype(np.float32)
        except OSError:
            continue
    return None


def _tempo_bucket(bpm: float) -> str:
    if bpm < 95.0:
        return "70_95_bpm"
    if bpm < 120.0:
        return "95_120_bpm"
    return "120_145_plus_bpm"


def _analyze_stem_source(
    *,
    repo_root: Path,
    store: TransitionPilotStore,
    perf: PerformanceRecord,
    src: ContiguousStemSource,
    source_tier: str,
    codebook_3d: np.ndarray | None,
    force: bool,
) -> tuple[bool, float]:
    """Analyze one contiguous 4-stem/6-stem directory (resumable via fingerprint + version)."""
    fp_sha = str(src.fingerprint.get("sha256_fast") or "unknown")
    if not force and store.is_source_cached(src.source_id, fp_sha, ANALYSIS_VERSION):
        return True, 0.0

    t0 = time.perf_counter()
    stems = load_stem_bundle_48k(repo_root / src.stem_dir)
    mix_mono = (stems["drums"] + stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)
    drums_mono = stems["drums"].mean(axis=1)
    bass_mono = stems["bass"].mean(axis=1)
    harm_mono = (stems["bass"] + stems["other"] + stems["guitar"]).mean(axis=1)

    grid, _ = build_beat_and_bar_grid(
        source_id=src.source_id,
        orig_sr=perf.orig_sr,
        offset_48k_in_recording=src.start_sample_48k,
        mix_mono_48k=mix_mono,
        drums_mono_48k=drums_mono,
        bass_mono_48k=bass_mono,
        harm_mono_48k=harm_mono,
    )
    feats, _ = extract_bar_features(
        grid=grid,
        offset_48k_in_recording=src.start_sample_48k,
        stems_48k=stems,
        mix_48k=None,
    )
    cands, stats = detect_transitions_on_source(
        repo_root=repo_root,
        perf=perf,
        source=src,
        source_tier=source_tier,
        grid=grid,
        feats=feats,
        stems_48k=stems,
        mix_48k=None,
        codebook_3d=codebook_3d,
    )
    elapsed = time.perf_counter() - t0
    stats["elapsed_sec"] = round(elapsed, 3)
    stats["duration_sec"] = src.duration_sec
    store.save_source_analysis(
        source_id=src.source_id,
        performance_id=perf.performance_id,
        source_tier=source_tier,
        fingerprint_sha=fp_sha,
        grid_dict=grid.to_dict(),
        stats_dict=stats,
        candidates=cands,
        analysis_version=ANALYSIS_VERSION,
    )
    return False, elapsed


def _analyze_full_mix_m2(
    *,
    repo_root: Path,
    store: TransitionPilotStore,
    perf: PerformanceRecord,
    force: bool,
) -> tuple[bool, float]:
    """Run M2 provisional full-mix search across `perf.authoritative_mix_path`."""
    if perf.authoritative_mix_path is None:
        return True, 0.0
    src_id = f"{perf.performance_id}__full_mix"
    fp_sha = str(perf.mix_fingerprint.get("sha256_fast") or "unknown")
    if not force and store.is_source_cached(src_id, fp_sha, ANALYSIS_VERSION):
        return True, 0.0

    t0 = time.perf_counter()
    mix_48k, _ = read_stereo_resampled_48k(repo_root / perf.authoritative_mix_path)
    mix_mono = mix_48k.mean(axis=1)
    grid, _ = build_beat_and_bar_grid(
        source_id=src_id,
        orig_sr=perf.orig_sr,
        offset_48k_in_recording=0,
        mix_mono_48k=mix_mono,
        drums_mono_48k=None,
        bass_mono_48k=None,
        harm_mono_48k=mix_mono,
    )
    feats, _ = extract_bar_features(
        grid=grid,
        offset_48k_in_recording=0,
        stems_48k=None,
        mix_48k=mix_48k,
    )
    cands, stats = detect_transitions_on_source(
        repo_root=repo_root,
        perf=perf,
        source=None,
        source_tier="M2_full_mix_provisional",
        grid=grid,
        feats=feats,
        stems_48k=None,
        mix_48k=mix_48k,
        codebook_3d=None,
    )
    elapsed = time.perf_counter() - t0
    stats["elapsed_sec"] = round(elapsed, 3)
    stats["duration_sec"] = perf.duration_sec
    store.save_source_analysis(
        source_id=src_id,
        performance_id=perf.performance_id,
        source_tier="M2_full_mix_provisional",
        fingerprint_sha=fp_sha,
        grid_dict=grid.to_dict(),
        stats_dict=stats,
        candidates=cands,
        analysis_version=ANALYSIS_VERSION,
    )
    return False, elapsed


def run_pilot(
    *,
    repo_root: Path,
    work_dir: Path,
    performance_ids: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute resumable M1 + M2 pilot, cross-pass matching, queue build, and verification."""
    t_wall0 = time.perf_counter()
    root = Path(repo_root)
    wdir = Path(work_dir)
    selected_ids = list(performance_ids or DEFAULT_PILOT_PERFORMANCE_IDS)
    inv = build_corpus_inventory(root, fingerprint_pilot_only=set(selected_ids))

    # Corpus-wide inventory summary (deduplicated performances + locked holdouts)
    total_perfs = len(inv)
    train_perfs = [p for p in inv.values() if p.split == "train"]
    holdout_perfs = [p for p in inv.values() if p.split == "holdout"]
    dup_grouped_cnt = sum(
        1 for p in inv.values() if len(p.grouped_track_ids) > 1 or len(p.duplicate_mix_paths) > 0
    )

    pilot_perfs: list[PerformanceRecord] = []
    for pid in selected_ids:
        assert pid in inv, f"Selected pilot performance_id not found in local inventory: {pid}"
        p = inv[pid]
        assert p.split == "train", (
            f"Locked holdout performance cannot be selected for pilot: {pid} ({p.holdout_reason})"
        )
        pilot_perfs.append(p)

    if dry_run:
        return {
            "mode": "dry_run",
            "corpus_total_deduplicated_performances": total_perfs,
            "corpus_train_performances": len(train_perfs),
            "corpus_locked_holdout_performances": len(holdout_perfs),
            "corpus_duplicate_clusters_merged": dup_grouped_cnt,
            "selected_pilot_performances": [
                {
                    "performance_id": p.performance_id,
                    "band": p.band,
                    "era": p.era,
                    "orig_sr": p.orig_sr,
                    "duration_sec": p.duration_sec,
                    "slices": len(p.slice_stems),
                    "full_track_stems": len(p.full_track_stems),
                    "stem_coverage_ratio": p.stem_coverage_ratio,
                }
                for p in pilot_perfs
            ],
        }

    wdir.mkdir(parents=True, exist_ok=True)
    db_path = wdir / "pilot_index.sqlite"
    store = TransitionPilotStore(db_path)
    codebook_3d = _try_load_cached_musiccoca_codebook(root)

    cached_sources = 0
    computed_sources = 0
    m1_sec = 0.0
    m2_sec = 0.0

    for perf in pilot_perfs:
        store.upsert_performance(perf)
        for sl in perf.slice_stems:
            was_cached, dt = _analyze_stem_source(
                repo_root=root,
                store=store,
                perf=perf,
                src=sl,
                source_tier="M1_slice_stems",
                codebook_3d=codebook_3d,
                force=force,
            )
            cached_sources += int(was_cached)
            computed_sources += int(not was_cached)
            m1_sec += dt
        for fs in perf.full_track_stems:
            was_cached, dt = _analyze_stem_source(
                repo_root=root,
                store=store,
                perf=perf,
                src=fs,
                source_tier="M1_full_stems",
                codebook_3d=codebook_3d,
                force=force,
            )
            cached_sources += int(was_cached)
            computed_sources += int(not was_cached)
            m1_sec += dt

        was_cached_m2, dt_m2 = _analyze_full_mix_m2(
            repo_root=root, store=store, perf=perf, force=force
        )
        cached_sources += int(was_cached_m2)
        computed_sources += int(not was_cached_m2)
        m2_sec += dt_m2

    # Cross-match M2 full-mix candidates against M1 slice & full-track stem ground truth
    m2_cross_reports: list[dict[str, Any]] = []
    for perf in pilot_perfs:
        m1_sl = store.load_candidates(
            performance_ids=[perf.performance_id], source_tiers=["M1_slice_stems"]
        )
        m1_fs = store.load_candidates(
            performance_ids=[perf.performance_id], source_tiers=["M1_full_stems"]
        )
        m2_mx = store.load_candidates(
            performance_ids=[perf.performance_id], source_tiers=["M2_full_mix_provisional"]
        )
        vocal_48k: np.ndarray | None = None
        if perf.full_track_stems:
            sdir = root / perf.full_track_stems[0].stem_dir
            for ext in (".wav", ".flac"):
                vp = sdir / f"vocals{ext}"
                if vp.is_file():
                    vocal_48k, _ = read_stereo_resampled_48k(vp)
                    break
        rep = match_m2_against_m1_and_plan_m3(
            perf=perf,
            m1_slice_cands=m1_sl,
            m1_full_stem_cands=m1_fs,
            m2_mix_cands=m2_mx,
            full_vocal_48k=vocal_48k,
        )
        m2_cross_reports.append(rep)
        for m2_item in m2_mx:
            store.update_candidate_payload(m2_item["candidate_id"], m2_item)

    # Load all pilot grids & candidates to build the ~20-example blind queue + random excerpts
    all_m1 = store.load_candidates(
        performance_ids=selected_ids, source_tiers=["M1_slice_stems", "M1_full_stems"]
    )
    all_m2 = store.load_candidates(
        performance_ids=selected_ids, source_tiers=["M2_full_mix_provisional"]
    )
    grids_by_src: dict[str, dict[str, Any]] = {}
    for perf in pilot_perfs:
        for sl in perf.slice_stems:
            g = store.load_source_grid(sl.source_id)
            if g is not None:
                grids_by_src[sl.source_id] = g
        for fs in perf.full_track_stems:
            g = store.load_source_grid(fs.source_id)
            if g is not None:
                grids_by_src[fs.source_id] = g

    queue_items, queue_summary = build_pilot_listening_queue(
        performances=pilot_perfs,
        m1_candidates=all_m1,
        m2_candidates=all_m2,
        grids_by_source=grids_by_src,
    )
    store.save_listening_queue(queue_items)

    # Verify all playback links on the generated queue
    service = PilotAuditionService(root, store)
    link_report = verify_all_playback_links(service)

    # Compile comprehensive Section 5 statistics
    report = compile_pilot_report(
        repo_root=root,
        work_dir=wdir,
        store=store,
        all_inventory=inv,
        pilot_perfs=pilot_perfs,
        m2_cross_reports=m2_cross_reports,
        queue_summary=queue_summary,
        link_report=link_report,
        timing={
            "wall_sec": round(time.perf_counter() - t_wall0, 2),
            "m1_analysis_sec": round(m1_sec, 2),
            "m2_analysis_sec": round(m2_sec, 2),
            "cached_sources_reused": cached_sources,
            "computed_sources": computed_sources,
        },
    )
    (wdir / "pilot_report.json").write_text(
        json.dumps(report, indent=2, default=_np_json_default), encoding="utf-8"
    )
    (wdir / "pilot_report.md").write_text(render_pilot_markdown(report), encoding="utf-8")
    return report


def compile_pilot_report(
    *,
    repo_root: Path,
    work_dir: Path,
    store: TransitionPilotStore,
    all_inventory: dict[str, PerformanceRecord],
    pilot_perfs: list[PerformanceRecord],
    m2_cross_reports: list[dict[str, Any]],
    queue_summary: dict[str, Any],
    link_report: dict[str, Any],
    timing: dict[str, Any],
) -> dict[str, Any]:
    """Compile all Section 5 2x2 tables, QA survival funnels, breakdowns, and M3 estimates."""
    pids = [p.performance_id for p in pilot_perfs]
    source_stats = store.load_source_stats(pids)
    m1_slice_cands = store.load_candidates(performance_ids=pids, source_tiers=["M1_slice_stems"])
    m1_full_cands = store.load_candidates(performance_ids=pids, source_tiers=["M1_full_stems"])
    m2_cands = store.load_candidates(performance_ids=pids, source_tiers=["M2_full_mix_provisional"])
    annotations = store.list_annotations()

    # 1. Aggregate 2x2 table across M1_slice_stems opportunities (comparable level <= 1.5 dB)
    two_by_two_m1 = Counter[str]()
    m1_opps = 0
    m1_overlap_merges = 0
    for st in source_stats:
        if st["source_tier"] == "M1_slice_stems":
            m1_opps += int(st.get("boundary_opportunities", 0))
            m1_overlap_merges += int(st.get("adjacent_overlap_merges", 0))
            for k, v in st.get("two_by_two_comparable_level", {}).items():
                two_by_two_m1[k] += int(v)

    # Non-control M1 slice candidates
    ev_m1 = [c for c in m1_slice_cands if c["pilot_group"] != "controls"]

    # 2. QA & 40-second window survival funnel on M1 slice events
    qa_funnel = {
        "total_m1_slice_events_non_control": len(ev_m1),
        "pass_offset_verified": sum(
            1 for c in ev_m1 if c["qa_and_window_eligibility"]["offset_verified"]
        ),
        "pass_reliable_4_4_clock": sum(
            1 for c in ev_m1 if c["qa_and_window_eligibility"]["clock_reliable_4_4"]
        ),
        "pass_5s_slice_edge_margin": sum(
            1 for c in ev_m1 if c["qa_and_window_eligibility"]["away_from_5s_slice_edge"]
        ),
        "pass_pre_context_and_post_hold_tail": sum(
            1
            for c in ev_m1
            if c["qa_and_window_eligibility"]["has_realistic_pre_context"]
            and c["qa_and_window_eligibility"]["has_post_hold_and_tail"]
        ),
        "pass_fits_40s_window": sum(
            1 for c in ev_m1 if c["qa_and_window_eligibility"]["fits_40s_training_window"]
        ),
        "pass_qa_green_or_clean_yellow": sum(
            1 for c in ev_m1 if c["qa_and_window_eligibility"]["qa_green_or_clean_yellow"]
        ),
        "pass_all_training_eligible": sum(
            1 for c in ev_m1 if c["qa_and_window_eligibility"]["training_eligible"]
        ),
    }

    # Count unique >= 40s non-overlapping training windows vs nearby overlapping events
    elig_sorted = sorted(
        [c for c in ev_m1 if c["qa_and_window_eligibility"]["training_eligible"]],
        key=lambda x: (x["source_id"], float(x["grid_t_star"]["seconds"])),
    )
    isolated_40s_unique = 0
    nearby_within_4bars = 0
    last_by_src: dict[str, float] = {}
    for c in elig_sorted:
        sid = c["source_id"]
        t_s = float(c["grid_t_star"]["seconds"])
        four_bar_s = 16.0 * 60.0 / max(50.0, float(c["bpm_local"]))
        if sid in last_by_src and (t_s - last_by_src[sid]) < four_bar_s:
            nearby_within_4bars += 1
        else:
            isolated_40s_unique += 1
            last_by_src[sid] = t_s
    qa_funnel["nearby_events_kept_in_index_within_4_bars"] = nearby_within_4bars
    qa_funnel["unique_4bar_isolated_training_eligible"] = isolated_40s_unique

    # 3. Breakdowns by band, show, recording, tempo tercile, and source tier
    def _tally(items: list[dict[str, Any]], key_fn: Any) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for c in items:
            if c["pilot_group"] == "controls":
                continue
            k = str(key_fn(c))
            b = out.setdefault(k, {"candidates": 0, "training_eligible": 0})
            b["candidates"] += 1
            if c["qa_and_window_eligibility"]["training_eligible"]:
                b["training_eligible"] += 1
        return out

    all_pilot_cands = m1_slice_cands + m1_full_cands + m2_cands
    by_tier = _tally(all_pilot_cands, lambda c: c["source_tier"])
    by_band = _tally(m1_slice_cands, lambda c: c["band"])
    by_show = _tally(m1_slice_cands, lambda c: f"{c['band']}__{c['show_date']}")
    by_recording = _tally(m1_slice_cands, lambda c: c["performance_id"])
    by_tempo = _tally(m1_slice_cands, lambda c: _tempo_bucket(float(c["bpm_local"])))
    by_group = _tally(m1_slice_cands, lambda c: c["pilot_group"])
    by_fable_cue = _tally(m1_slice_cands, lambda c: c["inferred_outcomes"]["provisional_fable_cue"])

    # 4. Corpus-wide runtime & M3 recovery estimates from measured source_cache elapsed_sec
    measured_m1_slice_sec = sum(
        float(st.get("elapsed_sec") or 0.0)
        for st in source_stats
        if st["source_tier"] == "M1_slice_stems"
    )
    measured_m1_full_sec = sum(
        float(st.get("elapsed_sec") or 0.0)
        for st in source_stats
        if st["source_tier"] == "M1_full_stems"
    )
    measured_m2_sec = sum(
        float(st.get("elapsed_sec") or 0.0)
        for st in source_stats
        if st["source_tier"] == "M2_full_mix_provisional"
    )
    pilot_slice_dur_min = (
        sum(sum(s.duration_sec for s in p.slice_stems) for p in pilot_perfs) / 60.0
    )
    pilot_mix_dur_min = sum(p.duration_sec for p in pilot_perfs) / 60.0
    corpus_train_perfs = [p for p in all_inventory.values() if p.split == "train"]
    corpus_slice_dur_min = (
        sum(sum(s.duration_sec for s in p.slice_stems) for p in corpus_train_perfs) / 60.0
    )
    corpus_mix_dur_min = sum(p.duration_sec for p in corpus_train_perfs) / 60.0

    sec_per_slice_min = measured_m1_slice_sec / max(1.0, pilot_slice_dur_min)
    sec_per_mix_min = measured_m2_sec / max(1.0, pilot_mix_dur_min)
    est_full_m1_min = round((corpus_slice_dur_min * sec_per_slice_min) / 60.0, 1)
    est_full_m2_min = round((corpus_mix_dur_min * sec_per_mix_min) / 60.0, 1)

    timing = {
        **timing,
        "measured_m1_slice_compute_sec": round(measured_m1_slice_sec, 2),
        "measured_m1_full_stems_compute_sec": round(measured_m1_full_sec, 2),
        "measured_m2_full_mix_compute_sec": round(measured_m2_sec, 2),
    }

    disk_bytes = sum(f.stat().st_size for f in work_dir.rglob("*") if f.is_file())

    return {
        "analysis_version": ANALYSIS_VERSION,
        "rounding_and_shift_spec": ROUNDING_SPEC,
        "caveat": (
            "Deliberately varied 6-performance pilot spanning long builds, steady vamps, "
            "feel pivots, and difficult sources — cannot estimate corpus-wide event rate."
        ),
        "corpus_inventory_summary": {
            "total_deduplicated_performances": len(all_inventory),
            "train_performances": len(corpus_train_perfs),
            "locked_holdout_performances": sum(
                1 for p in all_inventory.values() if p.split == "holdout"
            ),
            "duplicate_performance_clusters_merged": sum(
                1
                for p in all_inventory.values()
                if len(p.grouped_track_ids) > 1 or len(p.duplicate_mix_paths) > 0
            ),
            "total_train_slice_hours": round(corpus_slice_dur_min / 60.0, 2),
            "total_train_raw_mix_hours": round(corpus_mix_dur_min / 60.0, 2),
        },
        "pilot_coverage": {
            "selected_performances": [
                {
                    "performance_id": p.performance_id,
                    "band": p.band,
                    "era": p.era,
                    "show_date": p.show_date,
                    "song": p.song,
                    "split": p.split,
                    "orig_sr": p.orig_sr,
                    "duration_min": round(p.duration_sec / 60.0, 2),
                    "slice_count": len(p.slice_stems),
                    "dropped_qa_slices": len(p.dropped_qa_slices),
                    "full_track_stems_available": len(p.full_track_stems) > 0,
                    "stem_timeline_coverage_ratio": p.stem_coverage_ratio,
                    "missing_intervals_count": len(p.missing_intervals_orig),
                    "grouped_track_ids": p.grouped_track_ids,
                    "duplicate_mix_paths": p.duplicate_mix_paths,
                    "role_note": p.pilot_role_note,
                }
                for p in pilot_perfs
            ],
            "pilot_slice_stem_minutes": round(pilot_slice_dur_min, 2),
            "pilot_full_mix_minutes": round(pilot_mix_dur_min, 2),
        },
        "two_by_two_comparable_level_m1_slices": {
            "boundary_opportunities_total": m1_opps,
            "adjacent_bar_overlap_merges": m1_overlap_merges,
            "fill_present__groove_retained": two_by_two_m1["fill_present__groove_retained"],
            "fill_present__groove_changed": two_by_two_m1["fill_present__groove_changed"],
            "fill_absent__groove_changed": two_by_two_m1["fill_absent__groove_changed"],
            "fill_absent__groove_retained": two_by_two_m1["fill_absent__groove_retained"],
            "non_comparable_level_gt_1p5db": two_by_two_m1["non_comparable_level_gt_1p5db"],
            "unknown_or_unreliable_clock_or_edge": two_by_two_m1["unknown_or_unreliable"],
        },
        "qa_and_40s_window_survival_funnel": qa_funnel,
        "counts_by_source_tier": by_tier,
        "counts_by_band_m1": by_band,
        "counts_by_show_m1": by_show,
        "counts_by_recording_m1": by_recording,
        "counts_by_tempo_tercile_m1": by_tempo,
        "counts_by_pilot_group_m1": by_group,
        "counts_by_provisional_fable_cue_m1": by_fable_cue,
        "reviewed_annotations_count": len(annotations),
        "m2_vs_m1_and_full_stem_audit": m2_cross_reports,
        "listening_queue_summary": queue_summary,
        "playback_link_verification": link_report,
        "timing_and_scaling_estimates": {
            **timing,
            "disk_usage_mb": round(disk_bytes / (1024.0 * 1024.0), 2),
            "estimated_full_corpus_m1_local_minutes": est_full_m1_min,
            "estimated_full_corpus_m2_local_minutes": est_full_m2_min,
        },
    }


def render_pilot_markdown(rep: dict[str, Any]) -> str:  # noqa: E501
    """Render human-readable markdown summary of the pilot run inside `work_dir`."""
    t2 = rep["two_by_two_comparable_level_m1_slices"]
    qf = rep["qa_and_40s_window_survival_funnel"]
    tm = rep["timing_and_scaling_estimates"]
    qs = rep["listening_queue_summary"]
    plk = rep["playback_link_verification"]
    gaps_s = (
        json.dumps(qs["coverage_gaps"]) if qs["coverage_gaps"] else "None (all 5 groups filled 4/4)"
    )
    lines = [
        "# MRT3 Transition & Groove Pilot Report",
        "",
        f"- **Analysis Version:** `{rep['analysis_version']}`",
        (
            f"- **Wall Time:** `{tm['wall_sec']} s` (`M1={tm['m1_analysis_sec']} s`, "
            f"`M2={tm['m2_analysis_sec']} s`, disk `{tm['disk_usage_mb']} MB`)"
        ),
        (
            f"- **Playback Links Verified:** `{plk['links_checked']}` links, "
            f"`all_ok={plk['all_ok']}`"
        ),
        f"- **Note:** {rep['caveat']}",
        "",
        "## 1. Two-by-Two Table (Comparable Level `|ΔL| <= 1.5 dB`, M1 Slice Boundaries)",
        "",
        "| Fill \\ Groove Outcome | Groove Retained | Groove Changed (Sustained 4b) |",
        "|---|---:|---:|",
        (
            f"| **Fill Present** | `{t2['fill_present__groove_retained']}` (`Fill, return`) "
            f"| `{t2['fill_present__groove_changed']}` (`Fill, change`) |"
        ),
        (
            f"| **Fill Absent** | `{t2['fill_absent__groove_retained']}` *(steady pocket)* "
            f"| `{t2['fill_absent__groove_changed']}` (`Change without fill`) |"
        ),
        "",
        (
            f"- Non-comparable level changes (`|ΔL| > 1.5 dB`): "
            f"`{t2['non_comparable_level_gt_1p5db']}`"
        ),
        (
            f"- Unknown / unreliable clock or insufficient post-bars: "
            f"`{t2['unknown_or_unreliable_clock_or_edge']}`"
        ),
        (
            f"- Total M1 slice boundary opportunities scanned: "
            f"`{t2['boundary_opportunities_total']}` "
            f"(adjacent merges: `{t2['adjacent_bar_overlap_merges']}`)"
        ),
        "",
        "## 2. QA & 40-Second Window Survival Funnel (M1 Non-Control Events)",
        "",
        "| Gate | Surviving Events |",
        "|---|---:|",
        f"| Raw non-control M1 slice candidates | `{qf['total_m1_slice_events_non_control']}` |",
        f"| Offset verified against QA manifest | `{qf['pass_offset_verified']}` |",
        f"| Reliable local 4/4 phase & beat confirmation | `{qf['pass_reliable_4_4_clock']}` |",
        f"| >= 5.0 s from slice boundary | `{qf['pass_5s_slice_edge_margin']}` |",
        (
            f"| Realistic pre-context (8b, or 6b <80 BPM) + post-hold/tail (4b) "
            f"| `{qf['pass_pre_context_and_post_hold_tail']}` |"
        ),
        f"| Fits 40.0 s (1,000-frame) training window | `{qf['pass_fits_40s_window']}` |",
        (
            f"| QA green or clean yellow (outside worst-5s bleed) "
            f"| `{qf['pass_qa_green_or_clean_yellow']}` |"
        ),
        (
            f"| **Training-eligible total (keeping nearby events in index)** "
            f"| **`{qf['pass_all_training_eligible']}`** |"
        ),
        (
            f"| **Unique 4-bar-isolated training examples** "
            f"| **`{qf['unique_4bar_isolated_training_eligible']}`** "
            f"(`{qf['nearby_events_kept_in_index_within_4_bars']}` nearby overlaps) |"
        ),
        "",
        "## 3. Blind Listening Queue Summary",
        "",
        (
            f"- Curated blind items: `{qs['curated_blind_items']}` + Random miss-audit excerpts: "
            f"`{qs['random_continuous_excerpts']}` = **`{qs['total_queue_items']}` total**"
        ),
        f"- Group counts: `{json.dumps(qs['counts_by_group'])}`",
        f"- Scarce-category gaps: `{gaps_s}`",
        "",
        "## 4. M2 Full-Mix Cross-Match & Full-Track Stem Ground-Truth Check",
        "",
    ]
    for r in rep["m2_vs_m1_and_full_stem_audit"]:
        gt = r["full_track_stem_ground_truth_audit"]
        gt_str = (
            f" · **Full-Stem GT:** `{gt['confirmed_on_full_track_stems']}/"
            f"{gt['m2_non_control_events']}` confirmed, "
            f"`{gt['misleading_due_to_active_vocals_gt_m30db']}` active-vocal FPs, "
            f"`{gt['misleading_or_unconfirmed_on_accomp_stems']}` unconfirmed on accomp "
            f"(`{gt['misleading_share'] * 100:.1f}%` misleading)"
            if gt
            else ""
        )
        lines.append(
            f"- `{r['performance_id']}`: M2 events=`{r['m2_non_control_total']}`, "
            f"matched M1=`{r['matched_m1_slice_events']}`, "
            f"lost in dropped QA=`{r['lost_in_dropped_qa_count']}`, "
            f"outside slices=`{r['lost_outside_slices_count']}` "
            f"(vocal-exclusion overlaps=`{r['vocal_exclusion_overlap_count']}`){gt_str}"
        )
    lines.append("")
    return "\n".join(lines)
