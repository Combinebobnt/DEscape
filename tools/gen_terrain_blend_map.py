#!/usr/bin/env python3
"""
Regenerates descape/terrain_blend_map.json: a terrain_id -> blend priority,
blend type and layer overlay mask table, read by descape/terrain_blend.py.

Pure factual data extracted from the game's own terrain table (via
genieutils-py, which parses empires2_x2_p1.dat), not game asset content
itself. Three fields per enabled terrain:

    blend_priority     which of two neighbours bleeds into the other (higher wins)
    blend_type         0..7: land, farm, beach, water, shallows, road, ice, snow;
                       the row/column of terrain_blend.MODE_TABLE
    overlay_mask_name  a file under resources/_common/terrain/masks/, or ''

This script FAILS rather than writing a file if two enabled terrains share a
priority or a blend_type leaves 0..7: the blend order and the mode lookup
both assume those hold, so a game update that breaks either must be
re-measured, not papered over. The 1999 and HD Edition tables (--dataset
aoc, hd) are the exceptions to unique priorities: their own data repeats some, and
terrain_blend.influences() breaks such a tie by terrain id. The 1997 .dat
(--dataset aoe1) stores no blend fields, so its table is empty. So is
AoE:DE's (--dataset aoede): its .dat's blend_type indexes the four classes of
the game's own Data/terrain_blends.txt, not this table's eight, and it ships
no DE blend masks, so its terrains meet with hard edges.

Needs genieutils-py (`pip install -r requirements-dev.txt`) and a real AoE2DE
install, only for regenerating this file if the game updates its terrain table.

Normally run through tools/regen_game_data.py, which also restamps
tools/game_data_stamp.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _game_root

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BLEND_TYPES = 8


def _blend_table(terrains: list, shared_priorities: bool = False) -> tuple[dict[str, dict], list[str]]:
    """({terrain id: entry} for every enabled terrain, violations). Lenient,
    each offending terrain is left out with a warning instead (a duplicate
    priority drops the later terrain), so violations is empty.
    shared_priorities: the 1999 and HD Edition tables, whose own data repeats priorities."""
    table: dict[str, dict] = {}
    violations: list[str] = []
    owner_of_priority: dict[int, int] = {}
    for i, t in enumerate(terrains):
        # The 1997 .dat stores no blend fields (None): its terrains meet with hard edges.
        if not t.enabled or t.blend_priority is None:
            continue
        priority, blend_type = int(t.blend_priority), int(t.blend_type)
        found = []
        if not 0 <= blend_type < BLEND_TYPES:
            found.append(f"  id={i} name={t.name!r}: blend_type {blend_type} outside 0..{BLEND_TYPES - 1}")
        if priority in owner_of_priority and not shared_priorities:
            found.append(f"  id={i} name={t.name!r}: blend_priority {priority} already used by id={owner_of_priority[priority]}")
        if found and _game_root.lenient():
            for line in found:
                _game_root.refuse(
                    f"terrain blend invariant: {line.strip()}",
                    "left out of the blend table: it does not blend onto its neighbours",
                    kind="terrain_blend",
                    subject=i,
                )
            continue
        violations += found
        owner_of_priority.setdefault(priority, i)
        table[str(i)] = {
            "priority": priority,
            "blend_type": blend_type,
            "overlay_mask": t.overlay_mask_name or "",
        }
    return table, violations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "aoe2de_root",
        type=Path,
        help="Path to the AoE2DE install root (contains resources/_common/...)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "descape",
        help="Where to write terrain_blend_map.json (default: descape/)",
    )
    _game_root.add_dataset_argument(parser)
    args = parser.parse_args()
    _game_root.set_lenient(args.lenient)

    dat_path = _game_root.dat_path(args.aoe2de_root, args.dataset, args.dat)
    if not dat_path.is_file():
        raise SystemExit(f"Not found: {dat_path}")

    data = _game_root.parse_dat(dat_path)
    terrains = data.terrain_block.terrains

    if args.dataset == _game_root.AOEDE:
        # Its blend_type is a class of its own terrain_blends.txt matrix (GRASS, WATER, BEACH, DESERT), not MODE_TABLE's.
        table, violations = {}, []
    else:
        table, violations = _blend_table(terrains, shared_priorities=args.dataset in (_game_root.AOC, _game_root.HD))

    if violations:
        print("A terrain blend invariant no longer holds:", file=sys.stderr)
        for line in violations:
            print(line, file=sys.stderr)
        raise SystemExit("Refusing to write: re-measure before touching descape/terrain_blend.py.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "terrain_blend_map.json"
    out = {
        "_comment": (
            "terrain_id -> {priority, blend_type, overlay_mask} for every enabled "
            "terrain. Pure factual data extracted from the game's own terrain table "
            "via genieutils-py, not game asset content itself. Regenerate with "
            "tools/gen_terrain_blend_map.py."
        ),
        "terrains": table,
    }
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    masks = sorted({e["overlay_mask"] for e in table.values()})
    print(f"Wrote {len(table)} entries to {out_path}")
    print(f"  overlay masks named: {masks}")


if __name__ == "__main__":
    main()
