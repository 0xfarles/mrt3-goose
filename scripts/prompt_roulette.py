#!/usr/bin/env python3
"""CLI entrypoint for the Intelligent 10-Second Goose Audio Prompt Roulette.

Examples:
  # Index demixed slices + 48 kHz raw FLACs (preserving dismissals):
  uv run python scripts/prompt_roulette.py index --demixed-roots data/qa/slices --prune

  # Launch local web UI (defaults to http://127.0.0.1:8765):
  uv run python scripts/prompt_roulette.py serve --save-dir data/a2a_prompts --open
"""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from mrt3_goose.prompts.codebook import (
    build_codebook_artifact,
    resolve_checkpoint_path,
    resolve_codebook_path,
)
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.server import (
    DEFAULT_A2A_BRIDGE_URL,
    DEFAULT_A2A_PRESETS_DIR,
    _is_loopback_host,
    create_server,
    prune_roulette_presets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt_roulette.py",
        description="Index Goose audio pockets and serve the 10-second Hello A2A Prompt Roulette.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Scan demixed slices and/or raw FLACs into SQLite index.")
    p_idx.add_argument(
        "--index",
        type=Path,
        default=Path("data/prompt_index.sqlite"),
        help="Output SQLite index path (default: data/prompt_index.sqlite).",
    )
    p_idx.add_argument(
        "--demixed-roots",
        nargs="*",
        type=Path,
        default=[],
        help="Directories containing demixed QA slices ({bass,drums,other}.{wav,flac}).",
    )
    p_idx.add_argument(
        "--raw-roots",
        nargs="*",
        type=Path,
        default=[],
        help="Directories containing raw soundboard FLAC/WAV tracks (prefer 48 kHz dirs).",
    )
    p_idx.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=None,
        help="Optional year filter for raw audio scanning (e.g. --years 2022 2023).",
    )
    p_idx.add_argument(
        "--window-sec",
        type=float,
        default=10.0,
        help="Window duration in seconds (default: 10.0 for Hello A2A).",
    )
    p_idx.add_argument(
        "--hop-sec",
        type=float,
        default=2.5,
        help="Sliding scan hop in seconds (default: 2.5).",
    )
    p_idx.add_argument(
        "--max-windows",
        type=int,
        default=10,
        help="Maximum non-overlapping candidate windows kept per track (default: 10).",
    )
    p_idx.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel CPU workers for DSP scanning (default: 4).",
    )
    p_idx.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of files to scan (useful for quick smoke tests).",
    )
    p_idx.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-score files even if unchanged (preserves saved dismissals).",
    )
    p_idx.add_argument(
        "--prune",
        action="store_true",
        help="Remove indexed tracks whose files no longer exist on disk.",
    )

    p_srv = sub.add_parser("serve", help="Run the local web UI to audition and save 10s prompts.")
    p_srv.add_argument(
        "--index",
        type=Path,
        default=Path("data/prompt_index.sqlite"),
        help="SQLite index path (default: data/prompt_index.sqlite).",
    )
    p_srv.add_argument(
        "--save-dir",
        type=Path,
        default=Path("data/a2a_prompts"),
        help="Directory where saved 48 kHz stereo WAV prompts are written.",
    )
    p_srv.add_argument(
        "--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)"
    )
    p_srv.add_argument(
        "--allow-lan",
        action="store_true",
        help="Explicitly allow binding to a non-loopback address (disables Host/Origin check).",
    )
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_srv.add_argument(
        "--subtype",
        choices=("PCM_16", "PCM_24"),
        default="PCM_16",
        help="WAV PCM subtype for streamed/saved 48 kHz stereo prompts (default: PCM_16).",
    )
    p_srv.add_argument(
        "--presets-dir",
        type=Path,
        default=DEFAULT_A2A_PRESETS_DIR,
        help="Hello A2A user presets folder for 1-click Send to A2A.",
    )
    p_srv.add_argument(
        "--bridge-url",
        type=str,
        default=DEFAULT_A2A_BRIDGE_URL,
        help="Local Hello A2A bridge URL (default: http://127.0.0.1:62422).",
    )
    p_srv.add_argument(
        "--prune-presets",
        type=int,
        default=None,
        metavar="N",
        help="Keep only newest N named roulette_*.json presets in --presets-dir before serving.",
    )
    p_srv.add_argument(
        "--codebook",
        type=Path,
        default=None,
        help="Optional MusicCoCa RVQ codebook .npy for Tier-2 live token decoding "
        "(defaults to MRT3_CODEBOOK_PATH or <magenta-home>/resources/musiccoca/musiccoca_rvq_codebook.npy if present).",
    )
    p_srv.add_argument(
        "--open",
        action="store_true",
        help="Open the roulette UI automatically in your default browser.",
    )

    p_cb = sub.add_parser(
        "build-codebook",
        help="Extract MusicCoCa RVQ codebook from mrt3_base.safetensors on CPU, verify on >=100 real embeddings, and cache as .npy.",
    )
    p_cb.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to mrt3_base.safetensors (else --config, MRT3_CHECKPOINT, or <magenta-home>/checkpoints/mrt3_base.safetensors).",
    )
    p_cb.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config specifying checkpoint / codebook_path / magenta_home.",
    )
    p_cb.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npy path (default: <magenta-home>/resources/musiccoca/musiccoca_rvq_codebook.npy).",
    )
    p_cb.add_argument(
        "--index",
        type=Path,
        default=Path("data/prompt_index.sqlite"),
        help="Prompt Roulette SQLite index used to collect real audio windows for verification.",
    )
    p_cb.add_argument(
        "--verify-count",
        type=int,
        default=100,
        help="Minimum number of real embeddings to assert exact RVQ token match against LiveMusicCoCaEncoder (default: 100).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = build_parser().parse_args(argv)

    if args.cmd == "index":
        store = PromptIndexStore(args.index)
        stats = store.index_sources(
            raw_roots=args.raw_roots,
            demixed_roots=args.demixed_roots,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            max_windows_per_track=args.max_windows,
            workers=args.workers,
            limit=args.limit,
            years=args.years,
            overwrite=args.overwrite,
            prune=args.prune,
        )
        summary = store.get_summary()
        print(
            f"Index complete in {stats['elapsed_sec']}s: "
            f"discovered={stats['discovered']} indexed={stats['indexed_tracks']} "
            f"skipped={stats['skipped_unchanged']} pruned={stats['pruned_tracks']} "
            f"failed={stats['failed']} | "
            f"total_tracks={summary['total_tracks']} unique_songs={summary['unique_songs']} "
            f"active_windows={summary['active_windows']} vibes={summary['vibes']}"
        )
        return 0

    if args.cmd == "serve":
        if not _is_loopback_host(args.host) and not args.allow_lan:
            print(
                f"Refusing to bind write/delete endpoints to non-loopback host '{args.host}' "
                "without --allow-lan.",
                file=sys.stderr,
            )
            return 2

        if args.prune_presets is not None:
            removed = prune_roulette_presets(args.presets_dir, keep_newest=args.prune_presets)
            if removed:
                print(f"Pruned {len(removed)} older roulette presets from {args.presets_dir}")

        store = PromptIndexStore(args.index)
        summary = store.get_summary()
        if summary["active_windows"] == 0:
            print(
                f"Warning: {args.index} has 0 active windows. Run "
                f"`uv run python scripts/prompt_roulette.py index ...` first."
            )
        cb_path = resolve_codebook_path(args.codebook)
        active_cb = cb_path if cb_path.is_file() else None
        srv = create_server(
            store,
            args.save_dir,
            host=args.host,
            port=args.port,
            subtype=args.subtype,
            presets_dir=args.presets_dir,
            bridge_url=args.bridge_url,
            allow_non_loopback=args.allow_lan,
            codebook_path=active_cb,
        )
        url = f"http://{args.host}:{args.port}/"
        print(
            f"Serving 10s Audio Prompt Roulette at {url}\n"
            f"  Index:      {args.index} ({summary['total_tracks']} tracks, "
            f"{summary['active_windows']} windows)\n"
            f"  Save dir:   {args.save_dir.resolve()}\n"
            f"  A2A bridge: {args.bridge_url} -> presets {args.presets_dir}\n"
            f"  Codebook:   {active_cb if active_cb is not None else '<not cached; Tier-3 direct push on mismatch>'}\n"
            f"  Press Ctrl+C to stop."
        )
        if args.open:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down Prompt Roulette server.")
        finally:
            srv.server_close()
        return 0

    if args.cmd == "build-codebook":
        ckpt = resolve_checkpoint_path(args.checkpoint, config_path=args.config)
        out = resolve_codebook_path(args.out, config_path=args.config)
        report = build_codebook_artifact(
            checkpoint_path=ckpt,
            output_path=out,
            index_path=args.index,
            verify_count=max(100, int(args.verify_count)),
        )
        print(
            f"Built MusicCoCa RVQ codebook {report['output']} "
            f"(shape={report['shape']}, verified={report['exact_matches']}/{report['checked']} exact)"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
