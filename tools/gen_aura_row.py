#!/usr/bin/env python3
"""Writes one .aoe2scenario for checking GH #39 part 2's aura outlines
(View > Range Rings > Selected Auras / All Auras) against the real AoE2:DE
editor, through the real write path (UnitEditModel +
scenario_write.write_scenario()), never a hand-crafted byte patch.

From examples/blank_map.aoe2scenario (120x120), player 1. Drawn auras sit at
least 30 tiles apart, and the Caravanserai at least 35 tiles from every other
drawn aura, so a box around one holds its outline alone:

- Cao Cao 1954 (Three Kingdoms DLC): a 10-tile circle.
- Polemarch 1 2162 (Chronicles: Battle for Greece DLC): an 8-tile circle.
- Strategos 2104 (Chronicles: Battle for Greece DLC): circles of 6 and 8.
- Fortified Outpost 2415 (DLC unchecked): a 1x1 building's 10-tile circle,
  drawn at 10.5 from its centre (footprint edge rule).
- Caravanserai 1754 (Dynasties of India DLC): a 4x4 building's 8-tile square,
  20x20 tiles in all.

Drawn nothing, each the reason in brackets: Zhang Fei 2038 (Three Kingdoms
DLC; active ability only), Richard the Lionheart 160 (base game; Combat
Ability leaves the aura off), Tamar 1822 (The Mountain Royals DLC) and
Centurion 1790 (Return of Rome DLC), both hidden auras.

1x1 units sit at tile + 0.5; buildings are anchored with
render_units.span_anchor() (GH #200). Writes build/aura_check/, gitignored.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from descape.edit_history import EditHistory
from descape.render_units import span_anchor
from descape.scenario_io import is_workshop_subscribed, load_map_and_units
from descape.scenario_write import write_scenario
from descape.terrain_palette import BUILDING_TILE_SPANS
from descape.unit_model import UnitEditModel

OUT = ROOT / "build" / "aura_check"
SOURCE = ROOT / "examples" / "blank_map.aoe2scenario"
PLAYER = 1
# (const, tile_x, tile_y, what DEscape draws)
PLACEMENTS = (
    (1954, 20, 20, "10-tile circle"),
    (2162, 60, 20, "8-tile circle"),
    (2104, 100, 20, "circles of 6 and 8"),
    (2415, 20, 60, "10.5-tile circle"),
    (1754, 90, 90, "20x20 square"),
    (2038, 60, 95, "nothing (active only)"),
    (160, 60, 60, "nothing (aura off)"),
    (1822, 95, 60, "nothing (hidden)"),
    (1790, 40, 95, "nothing (hidden)"),
)


def _anchor(const: int, tx: int, ty: int) -> tuple[float, float]:
    span = BUILDING_TILE_SPANS.get(const)
    if span is None:
        return tx + 0.5, ty + 0.5
    return span_anchor(tx, ty, *span)


def main() -> None:
    out = OUT / "aura_row.aoe2scenario"
    if is_workshop_subscribed(out):
        raise SystemExit(f"refusing to write into a subscribed-mods folder: {out}")
    OUT.mkdir(parents=True, exist_ok=True)
    loaded = load_map_and_units(SOURCE)
    model = UnitEditModel(loaded)
    model.begin_unit_edit([PLAYER])
    placed = []
    for const, tx, ty, _what in PLACEMENTS:
        x, y = _anchor(const, tx, ty)
        model.add(PLAYER, const, x, y)
        placed.append((const, x, y))
    model.commit_unit_edit("Place aura check row", EditHistory())
    write_scenario(loaded, out, units=model)

    reread = load_map_and_units(out)
    back = {(u.unit_const, u.x, u.y) for u in reread.unit_manager.units[PLAYER]}
    assert all(p in back for p in placed), "a placed unit did not read back"
    print(f"{SOURCE.name}, player {PLAYER}:")
    for (const, x, y), (_c, _tx, _ty, what) in zip(placed, PLACEMENTS, strict=True):
        print(f"  {const:5d} at ({x}, {y}): {what}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
