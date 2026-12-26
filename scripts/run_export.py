#!/usr/bin/env python3
"""Thin CLI entrypoint for merging LoRA weights and exporting Hello A2A .mlxfn models."""

from mrt3_goose.cli.export import main

if __name__ == "__main__":
    raise SystemExit(main())
