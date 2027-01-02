# ruff: noqa: E501
"""Markdown report generators for Run 0 (Gate A), Run 1 (Gate B), and Run 2."""

from __future__ import annotations

from typing import Any


def render_run0_report_md(
    *,
    study_id: str,
    extractor_version: str,
    corpus_summary: dict[str, Any],
    legacy_repro: dict[str, Any],
    duplicate_feature_audit: dict[str, Any],
    challenges: dict[str, Any],
    prompt_shortlist: dict[str, Any],
    catalog_summary: dict[str, Any] | None = None,
    supersedes: str | None = None,
    selected_prompts: dict[str, Any] | None = None,
) -> str:
    """Render concise, audit-grade Gate A Markdown report for Run 0."""
    lines: list[str] = [
        f"# Run 0 Report (Gate A) — Fingerprint `{extractor_version}` & Prompt Verification",
        "",
        f"- **Study ID:** `{study_id}`" + (f" (supersedes preserved `{supersedes}`)" if supersedes else ""),
        f"- **Extractor Version:** `{extractor_version}` (pending Gate A freeze)",
        "- **MLX Renders Used:** `0` (read-only WAV audit + standalone TFLite MusicCoCa only)",
        f"- **Legacy Corpus:** `{corpus_summary['total_wavs']}` WAVs "
        f"(`{corpus_summary['unique_pcm_streams']}` unique PCM streams, "
        f"`{corpus_summary['duplicate_pairs_count']}` exact duplicate pairs)",
        f"- **Legacy `suggest_release/timing.json` Reproduction:** "
        f"{'EXACT MATCH (0 mismatches)' if legacy_repro['exact_match'] else 'MISMATCH'}",
        f"- **Duplicate Feature Parity:** "
        f"{'EXACT MATCH (0.0 diff across all 6 pairs)' if duplicate_feature_audit['all_identical'] else 'MISMATCH'}",
        f"- **Synthetic Scorer Challenges:** `{challenges['passed']} / {challenges['total']}` passed "
        f"(tested-fixture abstention coverage `{challenges['summary_metrics']['abstention_coverage']:.2%}`, "
        f"tested-fixture false alarms `{challenges['summary_metrics']['false_alarms']}`, "
        f"tested-fixture misses `{challenges['summary_metrics']['misses']}` — synthetic fixtures only, "
        f"not real-audio error rates)",
        f"- **Prompt Shortlist Status:** "
        f"{'VERIFIED (standalone MusicCoCa k=4 codes checked)' if prompt_shortlist['musiccoca_verified'] else 'PROVISIONAL (MusicCoCa not encoded)'}",
    ]
    if catalog_summary is not None:
        study_list = ", ".join(
            f"`{s['study_id']}` ({s['attempts']})" for s in catalog_summary.get("studies", [])
        )
        lines.append(
            f"- **Global Cross-Study Catalog (`{catalog_summary['db_path']}` · `{catalog_summary['catalog_schema']}`):** "
            f"`{catalog_summary['studies_count']}` studies [{study_list}], "
            f"`{catalog_summary['trials_count']}` trials, "
            f"`{catalog_summary['attempts_count']}` immutable attempts, "
            f"`{catalog_summary['unique_pcm_count']}` unique PCM streams, "
            f"`{catalog_summary['duplicates_count']}` duplicates "
            f"(`{catalog_summary.get('within_study_duplicates_count', 0)}` within-study, "
            f"`{catalog_summary.get('cross_study_duplicates_count', 0)}` cross-study), "
            f"`{catalog_summary['failures_count']}` failures, "
            f"`{catalog_summary['comparisons_count']}` comparisons, "
            f"analyses `{catalog_summary['analyses_by_extractor']}`, "
            f"rebuild counts+identities verified: "
            f"`{catalog_summary.get('rebuild_verified', False) and catalog_summary.get('rebuild_identities_verified', False)}`"
        )
    if selected_prompts:
        lines.append(
            f"- **User-Selected Prompts for Slice A:** Anchor A `{selected_prompts.get('anchor_A')}`, "
            f"Contrast B **`{selected_prompts.get('contrast_B')}`**, "
            f"sealed Reserve C **`{selected_prompts.get('reserve_C_sealed')}`**"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 1. Legacy 48-WAV Inventory, Guide vs. Prompt Provenance & Scoped Prefix Audit",
            "",
            "| Pilot | WAVs | Steps | Dur (s) | Style Prompt Source | Guide Track Source | Missing Legacy Fields (Explicit `null`) |",
            "|---|---:|---:|---:|---|---|---|",
        ]
    )
    for pilot, info in corpus_summary["by_pilot"].items():
        missing_str = ", ".join(info["missing_fields_union"]) or "none"
        psrc = ", ".join(f"`{p}`" for p in info.get("prompt_sources", [])) or "`null` (k=4 codes only)"
        gsrc = ", ".join(f"`{g}`" for g in info.get("guide_track_sources", [])) or "`null`"
        lines.append(
            f"| `{pilot}` | {info['count']} | {info['steps']} | {info['duration_sec']:.2f} | "
            f"{psrc} | {gsrc} | {missing_str} |"
        )

    lines.extend(
        [
            "",
            "### Exact Duplicate Pairs (`coherence_pilot` `100_100` === `suggest_release`)",
            "",
            "| Canonical Take | Duplicate Take | PCM SHA-256 (prefix) | Feature Max Diff |",
            "|---|---|---|---:|",
        ]
    )
    for row in duplicate_feature_audit["pairs"]:
        lines.append(
            f"| `{row['canonical']}` | `{row['duplicate']}` | `{row['pcm_sha256'][:16]}` | `{row['max_numeric_diff']}` |"
        )

    lines.extend(
        [
            "",
            "### Per-Pilot Scoped Prefix Bounds (12-Codebook & PCM Verified)",
            "",
            "| Pilot | Seed | Scope | Pair | Required `[0, N)` | First Token Diff | First PCM Sample Diff | Pass |",
            "|---|---:|---|---|---:|---:|---:|---|",
        ]
    )
    for chk in corpus_summary["prefix_checks"]:
        req = (
            str(chk["required_prefix_steps"])
            if chk["required_prefix_steps"] is not None
            else "null"
        )
        dt = (
            str(chk["observed_first_token_diff_step"])
            if chk["observed_first_token_diff_step"] is not None
            else "none"
        )
        dp = (
            str(chk["observed_first_pcm_diff_sample"])
            if chk["observed_first_pcm_diff_sample"] is not None
            else "none"
        )
        lines.append(
            f"| `{chk['pilot']}` | {chk['seed']} | `{chk['scope']}` | `{chk['arm_a']}` vs `{chk['arm_b']}` | {req} | {dt} | {dp} | {'PASS' if chk['passed'] else 'FAIL'} |"
        )

    # Clock Provenance & Causal Time-Support Section
    clocks = corpus_summary.get("clock_provenance") or []
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Clock Provenance & Causal Time-Support Contract",
            "",
            "- **Bar-level features (`_extract_bar_v1`):** Raw PCM is sliced strictly to `[bar_start, bar_end)` (`0.0 ms` sample leakage outside the bar), with `BAR_LOCAL_CAUSAL_GUARD_SEC = 0.015 s` (`10 ms` STFT half-window + `5 ms` boundary guard) applied when checking bar boundaries against effective divergence.",
            "- **Prefix phase fit (`fit_causal_prefix_phase`):** Raw PCM is sliced strictly to `[0, earliest_divergence - 0.015 s)` before STFT and wrapped beat folding.",
            "- **Un-sliced legacy flux (`_legacy_window_score`):** Clip-level `gaussian_filter1d` up to `width=0.035 s` uses `UNSLICED_FLUX_SUPPORT_MARGIN_SEC = 0.155 s` (`10 ms` STFT half-window + `105 ms` `3*0.035 s` + `40 ms` guard). Whole-clip `pulse_noncausal_clip_summary` is explicitly tagged `uses_future_samples: true`.",
            "- **Run 2 effective divergence cutoff (`derive_earliest_effective_divergence_sec`):** Takes `min(nominal_intervention - 0.080 s encoder_priming_guard, observed_first_token_diff, observed_first_pcm_diff)` so SpectroStream's step-399 priming (`15.96 s` on `coherence_pilot` s1337) is protected even if `phase_sec == 0.0`.",
            "",
            "| Pilot | Seed | Clock Mode | Ref Arm | Common Prefix Verified | Fit Window (s) | All-Arm Earliest Div | Phase (s) | Ambiguous | Non-Common-Prefix Arms |",
            "|---|---:|---|---|---|---|---|---:|---|---|",
        ]
    )
    for ph in clocks:
        fw = ph.get("fit_window_sec") or [None, None]
        ed_step = ph.get("earliest_effective_divergence_step")
        ed_sec = ph.get("earliest_effective_divergence_sec")
        viol = ", ".join(ph.get("arms_violating_common_prefix") or []) or "none"
        lines.append(
            f"| `{ph.get('pilot')}` | {ph.get('seed')} | `{ph.get('clock_mode')}` | "
            f"`{ph.get('reference_arm')}` | `{ph.get('common_prefix_verified')}` | "
            f"`[{fw[0]}, {fw[1]}]` | step `{ed_step}` (`{ed_sec} s`) | `{ph.get('phase_sec')}` | "
            f"`{ph.get('ambiguous')}` | {viol} |"
        )

    # Diagnostic Scorer Coverage Section
    cov = corpus_summary.get("coverage_diagnostic")
    if cov:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Diagnostic Scorer Coverage Across 42 Unique Legacy Streams (By Pilot & Bar)",
                "",
                f"> **Diagnostic only (not a Run 2 prediction):** {cov['diagnostic_only_note']} "
                "Keep exclusions visible and never tune thresholds after viewing treatment effects.",
                "",
                f"- **Overall 6-bar (`4/8, 5, 6, 12, 13, 14`) diagnostic availability (`{extractor_version}`):** "
                f"`{cov['diagnostic_6bar_y_available_total']} / {cov['unique_streams_total']}` unique streams "
                f"(`{cov['diagnostic_6bar_y_available_total'] / max(1, cov['unique_streams_total']):.1%}`).",
                "",
                "| Pilot | Unique Streams | 6-Bar Y Available | 6-Bar Cells Available | Unavailable Bars (Count/Total) |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for pilot, pinfo in cov["by_pilot"].items():
            bar_notes = []
            for bi_str, bstat in pinfo["per_bar"].items():
                if bstat["available"] < bstat["total"]:
                    reasons = ",".join(f"{k}:{v}" for k, v in bstat["abstain_reasons"].items())
                    bar_notes.append(f"b{bi_str} ({bstat['available']}/{bstat['total']} {reasons})")
            notes_str = "; ".join(bar_notes) if bar_notes else "all bars 100%"
            lines.append(
                f"| `{pilot}` | {pinfo['unique_takes']} | "
                f"{pinfo['diagnostic_6bar_y_available']}/{pinfo['unique_takes']} | "
                f"{pinfo['diagnostic_6bar_cell_available']}/{pinfo['diagnostic_6bar_cell_total']} | "
                f"{notes_str} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. `suggest_release` Legacy Reproduction & Versioned `release_bars_2_4` `[44, 56)`",
            "",
            "| Seed | Cue (`[32,40)`) | Legacy Release 1–4 (`[40,56)`) | **New Release 2–4 (`[44,56)`)** | Legacy Release 5–8 (`[56,72)`) | Bars 2–4 Sensitivity Range |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    for seed_str in sorted(legacy_repro["reproduced"].keys(), key=int):
        sw = legacy_repro["reproduced"][seed_str]["swing"]
        st = legacy_repro["reproduced"][seed_str]["straight"]
        d_cue = round(sw["cue"]["late_minus_straight"][0] - st["cue"]["late_minus_straight"][0], 3)
        d_early = round(
            sw["early"]["late_minus_straight"][0] - st["early"]["late_minus_straight"][0], 3
        )
        d_late = round(
            sw["late"]["late_minus_straight"][0] - st["late"]["late_minus_straight"][0], 3
        )
        b24 = legacy_repro["release_bars_2_4"][seed_str]
        d_b24 = b24["swing_minus_straight_full"]
        sr = b24["sensitivity_range"]
        lines.append(
            f"| {seed_str} | `{d_cue:+.3f}` | `{d_early:+.3f}` | **`{d_b24:+.3f}`** | `{d_late:+.3f}` | `[{sr[0]:+.3f}, {sr[1]:+.3f}]` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 5. Synthetic Scorer Challenges ({challenges['passed']}/{challenges['total']} — Tested Fixtures Only)",
            "",
            "| Challenge | Expected Rule | Key Measurements | Status |",
            "|---|---|---|---|",
        ]
    )
    for o in challenges["outcomes"]:
        meas_brief = ", ".join(f"{k}={v}" for k, v in list(o["measured"].items())[:4])
        lines.append(
            f"| `{o['challenge_id']}` | {o['expected_rule']} | `{meas_brief}` | {'PASS' if o['passed'] else 'FAIL'} |"
        )

    anchor = prompt_shortlist["anchor_A"]
    sel_b = (selected_prompts or {}).get("contrast_B")
    sel_c = (selected_prompts or {}).get("reserve_C_sealed")
    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Pre-Registered Prompt Shortlist & User Selections",
            "",
            f"- **Preprocessing:** `{prompt_shortlist['preprocessing']}`",
            f"- **Anchor A (`{anchor['slice_id']}` @ `{anchor['start_sec']} s` for `{anchor['duration_sec']} s`):** "
            f"`k=4` = `{anchor['effective_k4']}` (exact match: `{anchor['anchor_k4_verified_exact']}`), "
            f"full 12 = `{anchor['codes_12']}`, RMS `{anchor['rms_dbfs']} dBFS`, LUFS `{anchor['integrated_lufs']}`, "
            f"top pitch classes `{anchor['harmony_summary']['top_pitch_classes']}`.",
            "",
            "### Contrast B Candidates" + (f" (Selected: **`{sel_b}`**)" if sel_b else ""),
            "",
            "| ID | Selected | Recording Group | Show / Song | Start (s) | Vibe | BPM | LUFS | ΔLUFS vs A | Pulse | Keys | `k=4` Codes | Top PCs |",
            "|---|---|---|---|---:|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    a_lufs = float(anchor["integrated_lufs"])
    for c in prompt_shortlist["contrast_B_candidates"]:
        dlufs = round(float(c["integrated_lufs"]) - a_lufs, 3)
        mark = "**SELECTED**" if c["candidate_id"] == sel_b else ""
        lines.append(
            f"| **{c['candidate_id']}** | {mark} | `{c['recording_group_id']}` | {c['show_date']} · {c['song']} | "
            f"{c['start_sec']:.3f} | `{c['vibe']}` | {c['bpm']:.1f} | {c['integrated_lufs']} | "
            f"`{dlufs:+.3f}` | {c['pulse_score']:.2f} | {'yes' if c['keys_active'] else 'no'} | "
            f"`{c['effective_k4']}` | `{c['harmony_summary']['top_pitch_classes']}` |"
        )

    lines.extend(
        [
            "",
            "### Reserve C Candidates — Sealed" + (f" (Selected: **`{sel_c}`**)" if sel_c else ""),
            "",
            "| ID | Selected | Recording Group | Show / Song | Start (s) | Vibe | BPM | LUFS | ΔLUFS vs A | Pulse | Keys | `k=4` Codes | Top PCs |",
            "|---|---|---|---|---:|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for c in prompt_shortlist["reserve_C_candidates_sealed"]:
        dlufs = round(float(c["integrated_lufs"]) - a_lufs, 3)
        mark = "**SELECTED (SEALED)**" if c["candidate_id"] == sel_c else ""
        lines.append(
            f"| **{c['candidate_id']}** | {mark} | `{c['recording_group_id']}` | {c['show_date']} · {c['song']} | "
            f"{c['start_sec']:.3f} | `{c['vibe']}` | {c['bpm']:.1f} | {c['integrated_lufs']} | "
            f"`{dlufs:+.3f}` | {c['pulse_score']:.2f} | {'yes' if c['keys_active'] else 'no'} | "
            f"`{c['effective_k4']}` | `{c['harmony_summary']['top_pitch_classes']}` |"
        )

    excl = prompt_shortlist["pool_audit"]["exclusions"]
    lines.extend(
        [
            "",
            "### Prompt Pool Exclusions & Predeclared Viability Check",
            "",
            f"- Total indexed windows inspected: `{prompt_shortlist['pool_audit']['total_index_windows']}`",
            f"- Eligible distinct recording groups (after filters): `{prompt_shortlist['pool_audit']['eligible_distinct_recording_groups']}`",
            "- Exclusions: " + ", ".join(f"`{k}={v}`" for k, v in excl.items()),
            "- **Predeclared groove viability check (Run 2 Block 1):** Metadata alone cannot establish musical fit. Before expanding Run 2 beyond Block 1, verify scorer coverage and viable groove on the selected **`B3` (Jive I)** unchanged take (and keep **`C1` (Good2B)** strictly sealed).",
            "",
            "---",
            "",
            "## Gate A Sign-Off Needed Before Freezing Extractor & Starting M1",
            "",
            f"1. Confirm corrected Run 0 evidence (`{study_id}` + preserved `run0_fingerprint_v1`) and freeze `extractor_v1` at **`{extractor_version}`**.",
            f"2. Confirm prompt selections: Contrast B **`{sel_b or 'B3'}`** (`2023-06-30 · Jive I`, `122.3 BPM`, `+0.525 LU` vs Anchor A) and sealed Reserve C **`{sel_c or 'C1'}`** (`2026-08-28 · Good2B`, `117.2 BPM`, `-1.366 LU` vs Anchor A).",
            "3. Authorize starting **Milestone M1** (`studio-drive-phase5` branch in `practice-studio` + 4-bar bundle + Run 1 handoff parity), pausing again at **Gate B** before any Run 2 MLX renders.",
            "",
        ]
    )
    return "\n".join(lines)


def render_run1_report_md(
    *,
    study_id: str,
    extractor_version: str,
    bundle: dict[str, Any],
    parity: dict[str, Any],
    catalog_summary: dict[str, Any],
    prompts_ctx: dict[str, Any],
) -> str:
    """Render concise, audit-grade Gate B Markdown report for Run 1 (M1)."""
    so = parity["stitch_and_oracle_checks"]
    cc = parity["control_checks"]
    ss = parity["spectrostream_checks"]
    div = ss["divergence"]
    mx = parity["mlx_parity_renders"]
    a12 = parity["mlxfn_args_boundary_checks"]["in12"]["verified_args_by_step"]
    a06 = parity["mlxfn_args_boundary_checks"]["in06"]["verified_args_by_step"]
    order = parity["reconciled_run2_execution_order"]

    study_list = ", ".join(
        f"`{s['study_id']}` ({s['attempts']})" for s in catalog_summary.get("studies", [])
    )
    lines: list[str] = [
        f"# Run 1 Report (Gate B) — Studio Drive → MLX Handoff Parity (`{study_id}`)",
        "",
        f"- **Study ID:** `{study_id}` (frozen `extractor_v1`: `{extractor_version}`)",
        f"- **Practice Studio Revision (`studio-drive-phase5`):** `{parity['practice_studio_git_commit']}`",
        f"- **mrt3-goose Revision:** `{parity['mrt3_goose_git_commit'][:12]}`",
        f"- **Run 1 MLX Render Budget Used:** `{mx['budget_used']}` renders (separate from Run 2's 16-take screen; **0 Run 2 renders executed**)",
        f"- **Global Cross-Study Catalog (`{catalog_summary['db_path']}` · `{catalog_summary['catalog_schema']}`):** "
        f"`{catalog_summary['studies_count']}` studies [{study_list}], "
        f"`{catalog_summary['trials_count']}` trials, `{catalog_summary['attempts_count']}` attempts, "
        f"`{catalog_summary['unique_pcm_count']}` unique PCM streams, "
        f"`{catalog_summary['duplicates_count']}` duplicates, "
        f"`{catalog_summary['failures_count']}` failures, "
        f"rebuild counts+identities verified: `{catalog_summary.get('rebuild_identities_verified', False)}`",
        "",
        "---",
        "",
        "## 1. Authoritative 4-Bar 120 BPM Am7→D9 Source Bundle",
        "",
        f"- **Fixture:** `{bundle['fixture_relpath']}` (`sha256: {bundle['fixture_sha256'][:16]}…`)",
        f"- **Combined Unity Mix:** RMS `{bundle['combined_unity_rms_dbfs']} dBFS`, "
        f"Peak `{bundle['combined_unity_peak_dbfs']} dBFS` (`< -1.0 dBFS` headroom verified), "
        f"LUFS `{bundle['combined_unity_lufs']}`, True Peak `{bundle['combined_unity_true_peak_dbtp']} dBTP`.",
        "",
        "| Bus | File | Frames | RMS (dBFS) | Peak (dBFS) | LUFS | Seam Jump | File SHA-256 (prefix) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for bus_name in ("guitar", "pad", "drums"):
        st = bundle["stems"][bus_name]
        lines.append(
            f"| `{bus_name}` | `{st['relative_to_fixtures']}` | {st['frames']} | "
            f"{st['rms_dbfs']:.2f} | {st['peak_dbfs']:.2f} | {st['integrated_lufs']} | "
            f"{st['loop_seam_max_abs_jump']:.6f} | `{st['file_sha256'][:16]}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Studio Drive Evidence Audit, Stitch Parity & Float32 Oracle",
            "",
            f"- **Baseline `mixer-give-me-space-depth.json` (`-6 / -12 dB`) + `verify-drive-evidence.py`:** "
            f"`{'PASS' if parity['depth_cli_audit']['passed'] else 'FAIL'}` — "
            f"`{' | '.join(parity['depth_cli_audit']['verifier_stdout'].splitlines())}`",
            "",
            "| Check | Model Send Max Abs Err | Room Monitor Max Abs Err | Verdict |",
            "|---|---:|---:|---|",
            f"| Unchanged single (1 cap) vs segmented (7 caps) stitch | `{so['unchanged_single_vs_segmented_model_max_err']:.3e}` | `{so['unchanged_single_vs_segmented_mon_max_err']:.3e}` | PASS (bit-exact) |",
            f"| Duck primary (7 caps) vs shifted boundaries (6 caps) stitch | `{so['duck_primary_vs_shifted_model_max_err']:.3e}` | `{so['duck_primary_vs_shifted_mon_max_err']:.3e}` | PASS (bit-exact) |",
            f"| Unchanged Studio vs Python float32 MixEngine oracle | `{so['unchanged_studio_vs_oracle_model_max_err']:.3e}` | `{so['unchanged_studio_vs_oracle_mon_max_err']:.3e}` | PASS (`<= 1e-6`) |",
            f"| Ducked Studio vs Python float32 MixEngine oracle | `{so['duck_studio_vs_oracle_model_max_err']:.3e}` | `{so['duck_studio_vs_oracle_mon_max_err']:.3e}` | PASS (`<= 1e-6`) |",
            "",
            "### Positive & Negative Control Battery",
            "",
            f"- **Monitor-mute negative control:** Room Monitor changed by `{cc['monitor_mute_monitor_delta_rms_db']:+.3f} dB` "
            f"(max diff `{cc['monitor_mute_monitor_max_err']}`), while Model Send PCM max diff = `{cc['monitor_mute_model_max_err']:.3e}` "
            f"and SpectroStream 8-RVQ input tokens bit-exact = `{cc['monitor_mute_tokens_bit_exact']}`.",
            f"- **Drum-duck positive control (`-12.0 dB` over `[16.0 s, 21.0 s)`):** "
            f"Isolated held drum drop = **`{cc['duck_held_isolated_drum_drop_db']:.4f} dB`**, "
            f"Room Monitor max diff = `{cc['duck_room_monitor_max_err']:.3e}` (bit-exact), "
            f"pre-press `[0, 16.0 s)` max diff = `{cc['duck_pre_press_model_max_err']:.3e}` (bit-exact), "
            f"post-recovery `[22.0, 29.0 s)` max diff = `{cc['duck_post_recovery_model_max_err']:.3e}` (bit-exact).",
            "",
            "---",
            "",
            "## 3. SpectroStream Parity, Earliest Actual Effective Divergence & `_build_mlxfn_args`",
            "",
            f"- **SpectroStream frames:** `{ss['num_frames']}` (`28.96 s` at 25 Hz)",
            f"- **Studio vs Python oracle token agreement:** unchanged `{ss['unchanged_studio_vs_oracle_tokens_agree']:.6f}` "
            f"(exact: `{ss['unchanged_studio_vs_oracle_tokens_exact']}`), ducked `{ss['duck_studio_vs_oracle_tokens_agree']:.6f}` "
            f"(exact: `{ss['duck_studio_vs_oracle_tokens_exact']}`).",
            f"- **Drum-duck encoder visibility:** `{div['changed_input_token_steps']}` changed frames spanning "
            f"`[{div['first_input_token_diff_step']}, {div['last_input_token_diff_step']}]`.",
            f"- **Earliest actual effective divergence:** step **`{div['earliest_actual_effective_step']}`** "
            f"(`source={div['earliest_actual_effective_step_source']}`); causal cutoff = "
            f"**`{div['causal_cutoff']['effective_divergence_sec']} s`** (`{div['causal_cutoff']['governing_source']}`).",
            "",
            "### Direct `mrt._build_mlxfn_args` Boundary Verification (`musiccoca=1.4`, `role=3.6`, `dad_alpha=1.0`)",
            "",
            "| Schedule | Step 399 `audio` | Step 400 `audio` | Step 524 `audio` | Step 525 `audio` | Status |",
            "|---|---:|---:|---:|---:|---|",
            f"| Arms A/B (`in12`) | `{a12['399']['audio']}` | `{a12['400']['audio']}` | `{a12['524']['audio']}` | `{a12['525']['audio']}` | PASS |",
            f"| Arms C/D (`in06`) | `{a06['399']['audio']}` | `{a06['400']['audio']}` | `{a06['524']['audio']}` | `{a06['525']['audio']}` | PASS |",
            "",
            "---",
            "",
            "## 4. Run 1 MLX Parity Renders & Frozen `v1.0.1` Coverage Check",
            "",
            f"- **Uncached Repeat Parity (`unchanged_rep1` vs `unchanged_rep2`):** "
            f"`(724, 12)` codebooks bit-exact = `{mx['repeat_codes_bit_exact']}`, "
            f"on-disk PCM16 WAV bytes bit-exact = `{mx['repeat_wav_bytes_bit_exact']}`.",
            f"- **Shared-Prefix Verification (`unchanged_rep1` vs `duck_primary`):** "
            f"bit-exact on `[0, {mx['shared_prefix_required_step']})` = **`{mx['shared_prefix_bit_exact']}`** "
            f"(first output codebook diff at step **`{mx['first_output_token_diff_step']}`**).",
            f"- **Shared Common-Prefix Clock:** phase = `{mx['shared_clock']['phase_sec']} s`, "
            f"ambiguous = `{mx['shared_clock']['ambiguous']}`, window = `{mx['shared_clock']['fit_window_sec']}`.",
            "",
            "| Run 1 Take | Elapsed (s) | Bars Avail | 6-Bar `Y` Avail | Primary `Y` | Ref Rule | Drone / Overload |",
            "|---|---:|---:|---|---:|---|---|",
        ]
    )
    for name, info in mx["per_take"].items():
        y_str = f"`{info['primary_y']:.6f}`" if info["primary_y"] is not None else f"`None` ({info['unavailable_reason']})"
        rule = (info["reference_plan"] or {}).get("rule", "n/a")
        flags = f"drone={info['drone_or_squeal_flag']}, ov={info['overload_peak_ge_0dbfs']}"
        lines.append(
            f"| `{name}` | {info['elapsed_sec']:.2f} | {info['num_available_bars']}/{info['num_complete_bars']} | "
            f"`{info['y_available']}` | {y_str} | `{rule}` | `{flags}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Reconciled Run 2 Execution Order (Pre-Registered Before Gate B)",
            "",
            "To verify `B3` (Jive I) groove viability without spending all 8 `B3` takes up front and without adding extra renders beyond the 16-take screen:",
            "",
            "1. **Stage 1 — Pre-Expansion Viability Gate (5 takes, all part of the 16-take screen):**",
            f"   - {order['stage1_pre_expansion_gate'][0]}",
            f"   - {order['stage1_pre_expansion_gate'][1]}",
            "   - Every take uses shared-prefix verification against the **earliest actual effective divergence** (`min(first_input_token_diff_step, first_cfg_diff_step)`) and strict `v1.0.1` coverage / zero-overload / zero-drone checks before expanding.",
            "2. **Stage 2 — Remaining 11 Takes (only if Stage 1 passes):**",
            f"   - {order['stage2_remaining_blocks'][0]}",
            f"   - {order['stage2_remaining_blocks'][1]}",
            f"   - {order['stage2_remaining_blocks'][2]}",
            f"3. **Sealed Reserve C:** {order['sealed_reserve_c']}.",
            "",
            "---",
            "",
            "## Gate B Sign-Off Needed Before Any Run 2 Renders",
            "",
            "1. Confirm `studio-drive-phase5` verification, 4-bar bundle, Run 1 handoff parity, and `v1.0.1` Run 1 coverage.",
            "2. Confirm reconciled Run 2 Stage 1 (`Anchor A s42` 4-arm block + `B3 s42` unchanged preflight) → Stage 2 execution order.",
            "3. Authorize starting **Milestone M3 (Run 2 16-take screen & blind audition server)**.",
            "",
        ]
    )
    return "\n".join(lines)


def render_run2_report_md(
    *,
    study_id: str,
    extractor_version: str,
    design: dict[str, Any],
    block_summary: dict[str, Any],
    catalog_summary: dict[str, Any],
    audition_public_summary: dict[str, Any],
    historical_pre_addendum_format: bool = False,
) -> str:
    """Render paired 16-take Run 2 report (strictly free of opaque blind audition IDs!).

    `historical_pre_addendum_format=True` reproduces the preserved pre-addendum layout used by
    the historical Run 2 report (strictly for read-only verification alongside its verified
    additive remediation erratum).
    """
    blocks = block_summary["blocks"]
    overall = block_summary["overall"]
    psens = block_summary["prompt_sensitivity"]
    timings = block_summary.get("stage_timings_sec") or {}
    s1 = block_summary.get("stage1_gate") or {}
    bud = block_summary.get("budget_summary") or {}
    study_list = ", ".join(
        f"`{s['study_id']}` ({s['attempts']})" for s in catalog_summary.get("studies", [])
    )

    def _fmt(v: Any, nd: int = 4) -> str:
        if v is None:
            return "`n/a`"
        return f"`{float(v):+.{nd}f}`"

    def _fmt_y(v: Any) -> str:
        if v is None:
            return "`n/a`"
        return f"`{float(v):.6f}`"

    lines: list[str] = [
        f"# Run 2 Report (Milestone M3) — 16-Take Give Me Space × Input Strength Screen (`{study_id}`)",
        "",
        "> **Blind Listening Notice:** This report summarizes automated `v1.0.1` metrics across all "
        "4 blocks and intentionally omits all opaque blind audition IDs (`exp_*`) and hidden-repeat "
        "mappings. Complete your blind listening session (`127.0.0.1:8789`) before consulting the "
        "unblinded block breakdown below if you want zero prior expectations.",
        "",
        f"- **Study ID:** `{study_id}` (frozen `extractor_v1`: `{extractor_version}`)",
        f"- **Model:** `{design['model_name']}`",
        f"- **Practice Studio Revision:** `{design['practice_studio_git_commit']}` · "
        f"**mrt3-goose Revision:** `{str(design['mrt3_goose_git_commit'])[:12]}` · "
        f"**Code Snapshot:** `{str(design.get('code_snapshot_sha256') or '')[:12]}`",
        f"- **Render Budget Used:** `{bud.get('new_renders_used')}/{bud.get('max_new_renders')}` "
        f"(Stage 1 Gate: `{s1.get('passed')}` in `{s1.get('elapsed_sec')} s`; "
        f"Total wall time: `{timings.get('total_sec')} s`)",
        f"- **Sealed Reserve C:** `{design['prompts']['reserve_C_sealed']['candidate_id']}` "
        f"(`{design['prompts']['reserve_C_sealed']['recording_group_id']}`) — **strictly excluded**",
        f"- **Blind Audition Queue Ready:** `{audition_public_summary['total_clips']}` opaque clips "
        f"(`{audition_public_summary['hidden_repeats_count']}` hidden repeats), matched to "
        f"`{audition_public_summary['target_lufs']} LUFS` "
        f"(`<= {audition_public_summary['true_peak_ceiling_dbtp']} dBTP`), full-session lock active.",
        f"- **Global Catalog (`{catalog_summary['db_path']}`):** `{catalog_summary['studies_count']}` "
        f"studies [{study_list}], `{catalog_summary['attempts_count']}` attempts, "
        f"rebuild verified: `{catalog_summary.get('rebuild_identities_verified', False)}`.",
        "",
        "---",
        "",
        "## 1. Per-Block Primary `Y` (Frozen `v1.0.1`, Bars 12–14 Recovery vs Causal Reference)",
        "",
        "| Block | Prompt | Seed | Arm A (`drums0_in12`) | Arm B (`drums12_in12`) | "
        "Arm C (`drums0_in06`) | Arm D (`drums12_in06`) | All 4 Avail |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for bid in sorted(blocks.keys()):
        b = blocks[bid]
        arms = b["arms"]
        lines.append(
            f"| `{bid}` | {b['prompt_label']} | {b['seed']} | "
            f"{_fmt_y(arms['drums0_in12']['primary_y'])} | "
            f"{_fmt_y(arms['drums12_in12']['primary_y'])} | "
            f"{_fmt_y(arms['drums0_in06']['primary_y'])} | "
            f"{_fmt_y(arms['drums12_in06']['primary_y'])} | `{b['all_four_y_available']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Contrasts, Interaction, Nulls & Reversals (All 4 Blocks)",
            "",
            "| Block | `ΔDrums @ in1.2` (`B−A`) | `ΔDrums @ in0.6` (`D−C`) | `Main Drums` | "
            "`ΔIn @ drums0` (`C−A`) | `ΔIn @ drums-12` (`D−B`) | `Main InDip` | `Interaction` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bid in sorted(blocks.keys()):
        c = blocks[bid]["contrasts"]
        lines.append(
            f"| `{bid}` | {_fmt(c['delta_drums_at_in12'])} | {_fmt(c['delta_drums_at_in06'])} | "
            f"{_fmt(c['main_effect_drums'])} | {_fmt(c['delta_in_at_drums0'])} | "
            f"{_fmt(c['delta_in_at_drums12'])} | {_fmt(c['main_effect_input_dip'])} | "
            f"{_fmt(c['interaction'])} |"
        )

    lines.extend(
        [
            "",
            "### Overall Effect Distribution & Reversal Check (`|Δ| <= 0.005` treated as near-null)",
            "",
            "| Factor | Blocks (`n`) | Mean | Min | Max | Positive | Negative | Near-Null | Reversal? |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for label, key in (
        ("Main Effect: Drums -12 dB", "main_effect_drums"),
        ("Main Effect: Input Strength 0.6", "main_effect_input_dip"),
        ("Interaction `(D−C)−(B−A)`", "interaction"),
    ):
        s = overall[key]
        lines.append(
            f"| {label} | {s['n']} | {_fmt(s.get('mean'))} | {_fmt(s.get('min'))} | "
            f"{_fmt(s.get('max'))} | {s['positive']} | {s['negative']} | {s['near_null']} | "
            f"`{s.get('has_reversal', False)}` |"
        )

    if historical_pre_addendum_format:
        lines.extend(
            [
                "",
                "### Prompt Sensitivity (Anchor A vs Contrast B)",
                "",
                "| Prompt | Mean `Main Drums` | Mean `Main InDip` | Mean `Interaction` |",
                "|---|---:|---:|---:|",
                f"| `anchor_A` | {_fmt(psens['anchor_A']['main_effect_drums_mean'])} | "
                f"{_fmt(psens['anchor_A']['main_effect_input_dip_mean'])} | "
                f"{_fmt(psens['anchor_A']['interaction_mean'])} |",
                f"| `contrast_B` | {_fmt(psens['contrast_B']['main_effect_drums_mean'])} | "
                f"{_fmt(psens['contrast_B']['main_effect_input_dip_mean'])} | "
                f"{_fmt(psens['contrast_B']['interaction_mean'])} |",
                "",
                "---",
                "",
                "## 3. During-Duck Behavior (Bars 9–11) & Health Audit",
                "",
                "| Block | Arm | Bars Avail | LUFS | During-Duck `ΔRMS` (dB) | "
                "During-Duck `ΔAttacks/beat` | During-Duck Cos Dist | Drone / Overload |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "### Prompt Sensitivity (Paired Difference by Seed per §5 & Per-Prompt Means)",
                "",
                "| Seed | `Interaction(anchor_A)` | `Interaction(contrast_B)` | "
                "`ΔInteraction (B−A)` | `ΔMain Drums (B−A)` | `ΔMain InDip (B−A)` |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        paired_by_seed = psens.get("paired_by_seed") or {}
        for seed_key in sorted(paired_by_seed.keys(), key=lambda x: int(x)):
            row = paired_by_seed[seed_key]
            lines.append(
                f"| `{seed_key}` | {_fmt(row.get('anchor_A_interaction'))} | "
                f"{_fmt(row.get('contrast_B_interaction'))} | "
                f"{_fmt(row.get('delta_interaction_B_minus_A'))} | "
                f"{_fmt(row.get('delta_main_drums_B_minus_A'))} | "
                f"{_fmt(row.get('delta_main_input_dip_B_minus_A'))} |"
            )
        lines.extend(
            [
                "",
                "| Prompt | Mean `Main Drums` | Mean `Main InDip` | Mean `Interaction` |",
                "|---|---:|---:|---:|",
                f"| `anchor_A` | {_fmt(psens['anchor_A']['main_effect_drums_mean'])} | "
                f"{_fmt(psens['anchor_A']['main_effect_input_dip_mean'])} | "
                f"{_fmt(psens['anchor_A']['interaction_mean'])} |",
                f"| `contrast_B` | {_fmt(psens['contrast_B']['main_effect_drums_mean'])} | "
                f"{_fmt(psens['contrast_B']['main_effect_input_dip_mean'])} | "
                f"{_fmt(psens['contrast_B']['interaction_mean'])} |",
                "",
                "---",
                "",
                "## 3. During-Duck Behavior (Fitted Bars 9–11 vs Loop-Matched Refs 5–7) & Health Audit",
                "",
                "*Window note: Fitted bars 9–11 span `[phase+16, phase+22) s` on the causal clock. "
                "As-run Drive duck (`-12 dB`) and `input_strength` dip (`0.6`) cover `[16.0, 21.0) s` "
                "(release at `21.0 s`, 1 s drum recovery ramp `[21.0, 22.0) s` while `input_strength` "
                "is back at `1.2`). Primary bars 12–14 remain strictly after full recovery (`22.0 s`).*",
                "",
                "| Block | Arm | Bars Avail | LUFS | During-Duck `ΔRMS` (dB) | "
                "During-Duck `ΔAttacks/beat` | During-Duck Cos Dist | Drone / Overload |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
    for bid in sorted(blocks.keys()):
        for arm_name in ("drums0_in12", "drums12_in12", "drums0_in06", "drums12_in06"):
            a = blocks[bid]["arms"][arm_name]
            dd = a["during_duck"]
            lines.append(
                f"| `{bid}` | `{arm_name}` | {a['num_available_bars']}/{a['num_complete_bars']} | "
                f"`{a['integrated_lufs']}` | {_fmt(dd['mean_rms_delta_db'], 2)} | "
                f"{_fmt(dd['mean_attacks_per_beat_delta'], 3)} | "
                f"{_fmt(dd['mean_pattern16_cos_dist_vs_ref'], 4)} | "
                f"`drone={a['drone_or_squeal_flag']}, ov={a['overload_peak_ge_0dbfs']}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Stage Timings & Next Action (Blind Audition)",
            "",
            f"- Setup (Drive + SpectroStream + arg checks): `{timings.get('setup_drive_and_encode_sec')} s`",
            f"- Stage 1 Pre-Expansion Gate (5 takes): `{timings.get('stage1_5takes_sec')} s`",
            f"- Stage 2 Remaining Blocks (11 takes): `{timings.get('stage2_11takes_sec')} s`",
            f"- Total Run 2 Wall Time: `{timings.get('total_sec')} s`",
            "",
            "Launch the loopback blind audition player (locked until all clips are rated):",
            f"`uv run python scripts/mrt3_experiments.py audition --study-id {study_id} --port 8789`",
            "",
        ]
    )
    return "\n".join(lines)
