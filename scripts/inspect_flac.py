#!/usr/bin/env python3
"""Thin CLI entrypoint for inspecting FLAC/WAV audio files."""

from mrt3_goose.cli.inspect_flac import main

if __name__ == "__main__":
    raise SystemExit(main())
