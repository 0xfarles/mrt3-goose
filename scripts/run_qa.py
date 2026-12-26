#!/usr/bin/env python3
"""Thin CLI entrypoint for vocal-free slicing, bleed QA, and HTML audit generation."""

from mrt3_goose.cli.qa import main

if __name__ == "__main__":
    raise SystemExit(main())
