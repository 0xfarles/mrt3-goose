#!/usr/bin/env python3
"""CLI entrypoint for the Intelligent 10-Second Goose Audio Prompt Roulette.

Examples:
  # Index local demixed slices + raw FLAC catalog:
  uv run python scripts/prompt_roulette.py index --demixed-roots data/qa/slices --raw-roots audio

  # Launch local web UI (defaults to http://127.0.0.1:8765):
  uv run python scripts/prompt_roulette.py serve --save-dir data/a2a_prompts
"""

from __future__ import annotations

import argparse
import logging
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.server import (
    DEFAULT_A2A_BRIDGE_URL,
    DEFAULT_A2A_PRESETS_DIR,
    create_server,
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
        help="Directories containing demixed QA slices ({bass,drums,other}.wav).",
    )
    p_idx.add_argument(
        "--raw-roots",
        nargs="*",
        type=Path,
        default=[],
        help="Directories containing raw soundboard FLAC/WAV tracks (e.g. audio/2022 audio/2023).",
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
        default=6,
        help="Parallel CPU workers for DSP scanning (default: 6).",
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
        help="Re-score files even if already present and unchanged in the index.",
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
        "--open",
        action="store_true",
        help="Open the roulette UI automatically in your default browser.",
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
        )
        summary = store.get_summary()
        print(
            f"Index complete in {stats['elapsed_sec']}s: "
            f"discovered={stats['discovered']} indexed={stats['indexed_tracks']} "
            f"skipped={stats['skipped_unchanged']} failed={stats['failed']} | "
            f"total_tracks={summary['total_tracks']} unique_songs={summary['unique_songs']} "
            f"active_windows={summary['active_windows']} vibes={summary['vibes']}"
        )
        return 0

    if args.cmd == "serve":
        store = PromptIndexStore(args.index)
        summary = store.get_summary()
        if summary["active_windows"] == 0:
            print(
                f"Warning: {args.index} has 0 active windows. Run "
                f"`uv run python scripts/prompt_roulette.py index ...` first."
            )
        srv = create_server(
            store,
            args.save_dir,
            host=args.host,
            port=args.port,
            subtype=args.subtype,
            presets_dir=args.presets_dir,
            bridge_url=args.bridge_url,
        )
        url = f"http://{args.host}:{args.port}/"
        print(
            f"Serving 10s Audio Prompt Roulette at {url}\n"
            f"  Index:      {args.index} ({summary['total_tracks']} tracks, "
            f"{summary['active_windows']} windows)\n"
            f"  Save dir:   {args.save_dir.resolve()}\n"
            f"  A2A bridge: {args.bridge_url} -> presets {args.presets_dir}\n"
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
