#!/usr/bin/env python3
"""Validate bridge/rng_site_coverage.json against the game's real RNG inventory.

The adopted parity criterion is "every mechanism that can change what the policy
sees is MODELLED, NEUTRALISED, or explicitly documented as ignored".  This script
is the machine-checkable half of that:

  1. re-derives the inventory of RNG call sites from the recovered game sources
     (migration/game/brotato_recovered/**/*.gd) -- the same grep the audit used;
  2. requires every file in that inventory to be covered by a row in
     rng_site_coverage.json;
  3. requires every row to carry a valid status and non-empty evidence, a MODELLED
     row to name a core header that exists, and a NEUTRALISED row to name a knob
     the bridge actually implements (found in rl_cfg.gd / mod_main.gd);
  4. requires the bridge's own curated buckets to be represented: the three
     `recorded_not_forced` sites and every `forced_off` entry of mod_main.gd's
     _effect_rng_off table.

Exit status is non-zero when anything is uncovered or inconsistent, so it can be
wired into the test suite.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ROOT / "migration" / "game" / "brotato_recovered"
CORE = ROOT / "ocean" / "brotato"
MOD_DIR = ROOT / "ocean" / "brotato" / "bridge" / "mod" / "res" / "mods-unpacked" / "rlbridge-headlessrl"
COVERAGE = Path(__file__).resolve().parent / "rng_site_coverage.json"

RNG_PATTERN = re.compile(r"get_rand_element|rand_range\(|randf\(\)|randi\(\)|\.shuffle\(\)|pick_random\(\)")

VALID_STATUS = {"MODELLED", "NEUTRALISED", "RECORDED_NOT_FORCED", "DOCUMENTED_IGNORED"}

# The bridge's curated _effect_rng_off buckets, as literal site strings.  A row is
# acceptable evidence of coverage when it names the same site.
FORCED_OFF_SITES = [
    "sound_manager_parent.gd:45",
    "floating_text.gd:17",
    "floating_text_manager.gd:65",
    "effects_manager.gd:79",
    "screenshaker.gd:26",
    "cpu_particles_2d.cpp:863",
]
RECORDED_NOT_FORCED_SITES = [
    "entity_birth.gd:47",
    "character_panel_ui.gd:37",
    "ui_service.gd:88",
]


def inventory() -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted(SOURCES.rglob("*.gd")):
        hits = sum(1 for line in path.read_text(errors="replace").splitlines() if RNG_PATTERN.search(line))
        if hits:
            counts[str(path.relative_to(SOURCES))] = hits
    return counts


def main() -> int:
    inv = inventory()
    total = sum(inv.values())
    print(f"source RNG inventory: {len(inv)} files, {total} call sites")
    if not COVERAGE.exists():
        print("no rng_site_coverage.json yet; inventory follows")
        for f, n in sorted(inv.items(), key=lambda kv: -kv[1]):
            print(f"  {n:4d}  {f}")
        return 1

    doc = json.loads(COVERAGE.read_text())
    rows = doc["mechanisms"]
    failures: list[str] = []

    # 1. every inventoried file must be named by at least one row
    blob = json.dumps(rows)
    for f, n in inv.items():
        if f not in blob:
            failures.append(f"uncovered source file ({n} sites): {f}")

    # 2. per-row invariants
    core_headers = {p.name for p in CORE.glob("brotato_*.h")}
    mod_text = "\n".join(
        p.read_text(errors="replace") for p in (MOD_DIR / "mod_main.gd", MOD_DIR / "rl_cfg.gd")
    )
    for row in rows:
        rid = row.get("id", "<no id>")
        if row.get("status") not in VALID_STATUS:
            failures.append(f"{rid}: invalid status {row.get('status')!r}")
        if not row.get("evidence", "").strip():
            failures.append(f"{rid}: empty evidence")
        if not row.get("sites"):
            failures.append(f"{rid}: no sites")
        if row.get("status") == "MODELLED":
            core = row.get("core", "")
            names = [tok for tok in re.findall(r"brotato_[a-z0-9_]+\.h|[a-z_][a-z0-9_]*\(", core)]
            if not names:
                failures.append(f"{rid}: MODELLED without a core reference")
            for name in names:
                if name.endswith(".h"):
                    if name not in core_headers:
                        failures.append(f"{rid}: core header {name} does not exist")
                else:
                    sym = name[:-1]
                    if not any(sym in (CORE / h).read_text(errors="replace") for h in core_headers):
                        failures.append(f"{rid}: core symbol {sym} not found in any core header")
        if row.get("status") == "NEUTRALISED":
            knob = row.get("knob", "")
            if not knob:
                failures.append(f"{rid}: NEUTRALISED without a knob")
            elif knob not in mod_text:
                failures.append(f"{rid}: knob {knob!r} not implemented in the bridge mod")

    # 3. the bridge's own curated buckets must be represented
    for site in FORCED_OFF_SITES + RECORDED_NOT_FORCED_SITES:
        if site not in blob:
            failures.append(f"bridge-curated site not represented: {site}")

    # 4. report
    by_status: dict[str, int] = {}
    for row in rows:
        by_status[row.get("status", "?")] = by_status.get(row.get("status", "?"), 0) + 1
    print("rows: " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())))
    for f in failures:
        print(f"FAIL {f}")
    print("rng coverage check:", "PASS" if not failures else f"FAIL ({len(failures)})")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
