#!/usr/bin/env python3
"""Suite entry point for the mechanism checklist (bridge/rng_site_coverage.json).

Runs ocean/brotato/bridge/check_rng_coverage.py, which re-derives the game's RNG
inventory from migration/game/brotato_recovered and fails when any source file is
uncovered, any MODELLED row names a core symbol that does not exist, any
NEUTRALISED row names a knob the bridge does not implement, or any of the bridge's
own curated site buckets is unrepresented.

Build and run:
    bash tests/run_brotato_tests.sh            # discovers this file with the others
    uv run --with pytest pytest tests/test_brotato_rng_coverage.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKER = REPO / "ocean" / "brotato" / "bridge" / "check_rng_coverage.py"


def _checker_module():
    spec = importlib.util.spec_from_file_location("check_rng_coverage", CHECKER)
    assert spec and spec.loader, f"cannot load {CHECKER}"
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_rng_coverage"] = module
    spec.loader.exec_module(module)
    return module


def test_rng_site_coverage_is_complete() -> None:
    module = _checker_module()
    inventory = module.inventory()
    assert inventory, "no RNG call sites found in the recovered sources"
    assert module.main() == 0, "rng_site_coverage.json does not cover the game's RNG inventory"
    print(f"covered {len(inventory)} source files, {sum(inventory.values())} call sites")
