#!/usr/bin/env python3
"""Thin executable wrapper for the morphology-library CLI."""

from adenoma_agent.morphology_library.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
