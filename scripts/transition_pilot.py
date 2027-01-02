#!/usr/bin/env python3
"""Isolated offline CLI for the MRT3 Transition & Groove Pilot (0.1.1 follow-up).

Subcommands:
  inventory        Audit deduplicated local performances, holdout split isolation, and offsets.
  run-pilot        Run resumable M1 + M2 pilot analysis, build opaque blind queue, verify links.
  run-diagnostics  Run 2x2 clock ablation (C0..C3), provisional SNR audit, & 14-change funnel.
  print-queue      Print the opaque blind listening queue (zero prediction or filename leakage).
  verify-links     Verify 48 kHz 2-ch WAV playback links for every item in the listening queue.
  serve            Launch private local blind audition web UI (`http://127.0.0.1:8788`).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import webbrowser
from pathlib import Path

from mrt3_goose.transitions.audition_server import (
    DEFAULT_AUDITION_PORT,
    PilotAuditionService,
    redact_queue_item_for_client,
    serve_pilot_audition,
    verify_all_playback_links,
)
from mrt3_goose.transitions.diagnostics import run_followup_diagnostics
from mrt3_goose.transitions.inventory import (
    DEFAULT_PILOT_PERFORMANCE_IDS,
    build_corpus_inventory,
)
from mrt3_goose.transitions.pipeline import run_pilot
from mrt3_goose.transitions.store import TransitionPilotStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK_DIR = REPO_ROOT / "data" / "transitions_pilot"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MRT3 Transition & Groove Pilot (isolated offline miner & blind audition UI)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_inv = sub.add_parser("inventory", help="Audit local deduplicated performances & splits")
    p_inv.add_argument("--repo-root", type=Path, default=REPO_ROOT)

    p_run = sub.add_parser("run-pilot", help="Run resumable M1+M2 pilot on ~6 train performances")
    p_run.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_run.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_run.add_argument(
        "--performances",
        nargs="+",
        default=list(DEFAULT_PILOT_PERFORMANCE_IDS),
        help="Canonical performance_ids to analyze (must all have split=='train')",
    )
    p_run.add_argument("--force", action="store_true", help="Recompute cached sources")
    p_run.add_argument(
        "--dry-run", action="store_true", help="Print pilot plan without running DSP"
    )

    p_diag = sub.add_parser(
        "run-diagnostics",
        help="Run 4-arm clock comparison, provisional SNR sub-buckets, and 14-change funnel",
    )
    p_diag.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_diag.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_diag.add_argument(
        "--performances",
        nargs="+",
        default=list(DEFAULT_PILOT_PERFORMANCE_IDS),
    )

    p_pq = sub.add_parser(
        "print-queue",
        help="Print opaque blind listening queue (predictions & filenames redacted until rated)",
    )
    p_pq.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)

    p_ver = sub.add_parser("verify-links", help="Verify every playback WAV link in the queue")
    p_ver.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_ver.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)

    p_srv = sub.add_parser(
        "serve",
        help=f"Start private local blind audition page on 127.0.0.1:{DEFAULT_AUDITION_PORT}",
    )
    p_srv.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_srv.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=DEFAULT_AUDITION_PORT)
    p_srv.add_argument("--open", action="store_true", help="Open browser automatically")
    p_srv.add_argument(
        "--check-server",
        action="store_true",
        help="Bind loopback port, verify HTTP / and /api/queue without conflict, print URL, exit",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "inventory":
        inv = build_corpus_inventory(args.repo_root, fingerprint_pilot_only=set())
        by_era: dict[str, dict[str, int]] = {}
        for rec in inv.values():
            b = by_era.setdefault(rec.era, {"train": 0, "holdout": 0, "slices": 0, "full_stems": 0})
            b[rec.split] = b.get(rec.split, 0) + 1
            b["slices"] += len(rec.slice_stems)
            b["full_stems"] += len(rec.full_track_stems)
        summary = {
            "total_deduplicated_performances": len(inv),
            "by_era": by_era,
            "default_pilot_found": {
                pid: (pid in inv and inv[pid].split == "train")
                for pid in DEFAULT_PILOT_PERFORMANCE_IDS
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "run-pilot":
        rep = run_pilot(
            repo_root=args.repo_root,
            work_dir=args.work_dir,
            performance_ids=list(args.performances),
            force=bool(args.force),
            dry_run=bool(args.dry_run),
        )
        if args.dry_run:
            print(json.dumps(rep, indent=2))
        else:
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "report_json": str(args.work_dir / "pilot_report.json"),
                        "report_md": str(args.work_dir / "pilot_report.md"),
                        "db_path": str(args.work_dir / "pilot_index.sqlite"),
                        "two_by_two": rep["two_by_two_comparable_level_m1_slices"],
                        "qa_funnel": rep["qa_and_40s_window_survival_funnel"],
                        "queue": rep["listening_queue_summary"],
                        "links": rep["playback_link_verification"],
                        "timing": rep["timing_and_scaling_estimates"],
                    },
                    indent=2,
                )
            )
        return 0

    if args.cmd == "run-diagnostics":
        diag = run_followup_diagnostics(
            repo_root=args.repo_root,
            work_dir=args.work_dir,
            performance_ids=list(args.performances),
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "diagnostics_json": str(args.work_dir / "followup_diagnostics.json"),
                    "clock_panel_json": str(args.work_dir / "clock_reference_panel.json"),
                    "human_blind_ratings_count": diag["human_blind_ratings_count"],
                    "clock_arms_summary": {
                        k: {
                            "stable_4_4_bars": v["stable_4_4_bars"],
                            "abstention_rate": v["corpus_slice_abstention_rate"],
                            "eligible_events": v["training_eligible_events"],
                            "eligible_feel_changes": v["training_eligible_feel_changes"],
                            "recovered_vs_C0": v["recovered_clean_events_vs_C0"],
                            "new_suspect_vs_C0": v["newly_admitted_suspect_events_vs_C0"],
                            "panel": {
                                pk: v["manual_panel"][pk]
                                for pk in (
                                    "admitted_bars",
                                    "abstention_rate",
                                    "admitted_correct_downbeat_rate",
                                    "admitted_wrong_beat_rate",
                                    "admitted_wrong_bar_phase_rate",
                                    "admitted_half_or_double_tempo_rate",
                                    "timing_error_on_correct_downbeats_median_ms",
                                )
                            },
                        }
                        for k, v in diag["clock_ablation_4arm"]["arms"].items()
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "print-queue":
        store = TransitionPilotStore(args.work_dir / "pilot_index.sqlite")
        items = [redact_queue_item_for_client(it) for it in store.load_listening_queue()]
        print(json.dumps({"blind_queue_count": len(items), "items": items}, indent=2))
        return 0

    if args.cmd == "verify-links":
        store = TransitionPilotStore(args.work_dir / "pilot_index.sqlite")
        service = PilotAuditionService(args.repo_root, store)
        res = verify_all_playback_links(service)
        print(json.dumps(res, indent=2))
        return 0 if res["all_ok"] else 1

    if args.cmd == "serve":
        db_p = args.work_dir / "pilot_index.sqlite"
        assert db_p.is_file(), f"Pilot DB not found at {db_p}; run `run-pilot` first."
        store = TransitionPilotStore(db_p)
        service = PilotAuditionService(args.repo_root, store)
        server = serve_pilot_audition(service, host=args.host, port=args.port)
        actual_port = server.server_address[1]
        url = f"http://{args.host}:{actual_port}/"
        print(f"Transition & Groove Pilot Blind Audition UI listening on {url}", flush=True)
        if args.check_server:
            import threading

            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(url, timeout=5.0) as r_html:
                    assert r_html.status == 200
                    html_bytes = r_html.read()
                    assert b"Strict Blind Lock Active" in html_bytes
                with urllib.request.urlopen(f"{url}api/queue", timeout=5.0) as r_q:
                    assert r_q.status == 200
                    q_payload = json.loads(r_q.read().decode("utf-8"))
                print(
                    json.dumps(
                        {
                            "verified_url": url,
                            "bound_host": args.host,
                            "bound_port": actual_port,
                            "avoids_practice_studio_port_8765": actual_port != 8765,
                            "opaque_queue_items": len(q_payload.get("items", [])),
                        },
                        indent=2,
                    )
                )
            finally:
                server.shutdown()
                server.server_close()
            return 0
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
