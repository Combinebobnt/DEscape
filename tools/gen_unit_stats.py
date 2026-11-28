#!/usr/bin/env python3
"""
Regenerates descape/unit_stats.json: per-unit_const base in-game stats (hit
points, attack, melee armour, pierce armour, range) plus separate line of
sight (GH #153's map revealer rings) and aura (GH #39) maps, extracted from the
game's own unit table via genieutils-py -- not game asset content itself,
same reasoning as terrain_texture_map.json / tree_unit_ids.json /
unit_render_data.json.

**Use `data.civs[0]` (Gaia), same as every other generator here.** Gaia is a
strict superset: 2,642 non-None units vs 2,137 for British, and there are zero
consts a playable civ has that Gaia lacks. A playable civ would drop every
GAIA-only object (trees, huntables, mines) -- exactly what this repo renders
most. Gaia's values are also safe for the six stats fields: only 13 consts
differ between Gaia and British at all (e.g. herdables/sheep such as
305/594/833, at line_of_sight 3.0 vs 2.0), and all 13 differ in
`line_of_sight` only. HP, attack, armour and range are byte-identical between
the two. `line_of_sight` IS emitted (the `"line_of_sight"` map), and on those
13 herdables Gaia's value is the one kept; every map revealer (class 30) is
identical across civs, which is what the map revealer rings read.

**Field homes differ between two dataclasses -- the wrong-field bug this
script is most likely to ship:**
- `Unit.hit_points`
- `Unit.type_50.displayed_attack` / `.displayed_melee_armour` /
  `.displayed_range`
- `Unit.type_50.max_range` -- the real reach, emitted as `max_range` beside
  `range`. The two differ on 7 consts, e.g. Poenari Castle (445): displayed
  0.0, max 8.0 with Castle arrows (GH #111). Range rings read this one.
- `Unit.creatable.displayed_pierce_armour` -- NOT on `type_50`

Emission rules, keys omitted (not zero-filled) when the source value is
structurally absent, so absence is encoded structurally rather than by a
sentinel a reader could mistake for real data:
- `hp` from `Unit.hit_points`, omitted when `<= 0`. This covers two distinct
  cases with one rule: genie's own "no health" sentinel (-1, on 44 consts)
  and 573 pure decoratives (cliffs, rocks) that carry 0 with no combat block
  at all -- 23% of the table. A further 17 consts have `hp == 0` *with* a
  combat block, and those still get their attack/armour/range rows since the
  `hp <= 0` rule only ever drops the `hp` key itself. A const that ends up
  with an empty dict simply has no stats to show.
- `attack` / `melee_armour` / `range` / `max_range` only when
  `unit.type_50 is not None`.
- `pierce_armour` only when `unit.creatable is not None`.
- Everything else verbatim -- no clamping, no zero-filling, no
  sentinel-guessing beyond the `hp <= 0` rule above (a negative armour value,
  e.g. House's melee armour, is real data, not a bug). `displayed_*` is
  literally the field the game's own panel uses; second-guessing it is how a
  confident-but-wrong display gets shipped.
- `line_of_sight` from `Unit.line_of_sight` goes in its own top-level
  `"line_of_sight"` map (const -> LOS), only where `> 0`, NOT inside the
  `"stats"` entries: the Units card shows its stats grid whenever a const's
  stats dict is non-empty, and a LOS key would give every scenery object one.
- JSON keys use genieutils' own British spelling (`melee_armour`,
  `pierce_armour`) so a misread field is visible at a glance.

**Auras (GH #39 part 2)** go in a third top-level map, `"auras"`, const ->
sorted distinct `[range, "circle"|"square"]` pairs, outside `"stats"` for the
reason `line_of_sight` is. An aura is a `bird.tasks` entry with
`action_type == 155`: `work_range` is its radius in tiles, `work_value_1` the
amount, `search_wait_time` the attribute, `class_id`/`unit_id` the targets.
Its `combat_level_flag` is a bit field, a signed byte in genieutils (so masked
with `& 0xFF`): 1 multiply instead of add, 2 circular (else rectangular),
4 visible, 8 active ability (fires only on the unit's charge), 32 translucent,
128 hide the powerup icon (official Update 128442 notes, the Genie Editor wiki
and AoE2ScenarioParser's `combat_ability.py`, 2026-10-28). The unit's Combat
Ability (`type_50.break_off_combat`, attribute 63) gates the task: 32 enables
the aura and 64 turns it on the holder itself.

The rule is the game's own display: Combat Ability `& 32` and not `& 64`, and
a task with bit 4 set and bit 8 clear, range `> 0`. On build 26249352 that
admits 39 consts (26 heroes, plus Strategos, Caravanserai, Fortified Outpost,
Leviathan and others) out of 100 carrying a type-155 task. Dropped on purpose:
active-only auras (Zhang Fei 2038), enabled but never visible ones (Tamar
1822, Centurion 1790), visible ones whose Combat Ability lacks 32 (Richard the
Lionheart 160 and 14 more classic heroes, off until a trigger enables them)
and the inverted self-buffs. No technology, trigger or XS effect is applied.
Every civ matches `civs[0]` on these tasks and bits. A `.dat` with no type-155
tasks (a data mod, an older game) yields an empty map, never an error.

Needs genieutils-py (`pip install -r requirements-dev.txt`) and a real AoE2DE
install -- neither of which this repo depends on for normal use, only for
regenerating this file if the game updates its unit table.

Normally run through tools/regen_game_data.py, which also restamps
tools/game_data_stamp.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _game_root

_AURA_ACTION = 155
_ABILITY_AURA, _ABILITY_SELF = 32, 64
_FLAG_CIRCLE, _FLAG_VISIBLE, _FLAG_ACTIVE = 2, 4, 8


def _aura_shapes(unit) -> list[list]:
    """The unit's game-visible passive aura outlines, per the docstring's rule."""
    type_50 = getattr(unit, "type_50", None)
    bird = getattr(unit, "bird", None)
    if type_50 is None or bird is None:
        return []
    ability = getattr(type_50, "break_off_combat", 0) & 0xFF
    if not ability & _ABILITY_AURA or ability & _ABILITY_SELF:
        return []
    found = set()
    for task in getattr(bird, "tasks", None) or ():
        if getattr(task, "action_type", None) != _AURA_ACTION:
            continue
        flag = getattr(task, "combat_level_flag", 0) & 0xFF
        if not flag & _FLAG_VISIBLE or flag & _FLAG_ACTIVE or task.work_range <= 0:
            continue
        found.add((float(task.work_range), "circle" if flag & _FLAG_CIRCLE else "square"))
    return [list(pair) for pair in sorted(found)]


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
        help="Where to write unit_stats.json (default: descape/)",
    )
    _game_root.add_dataset_argument(parser)
    args = parser.parse_args()
    _game_root.set_lenient(args.lenient)

    dat_path = _game_root.dat_path(args.aoe2de_root, args.dataset, args.dat)
    if not dat_path.is_file():
        raise SystemExit(f"Not found: {dat_path}")

    data = _game_root.parse_dat(dat_path)
    units = data.civs[0].units

    stats: dict[str, dict[str, float]] = {}
    line_of_sight: dict[str, float] = {}
    auras: dict[str, list[list]] = {}
    for unit_const, unit in enumerate(units):
        if unit is None:
            continue
        shapes = _aura_shapes(unit)
        if shapes:
            auras[str(unit_const)] = shapes
        if unit.line_of_sight > 0:
            line_of_sight[str(unit_const)] = unit.line_of_sight
        entry: dict[str, float] = {}
        if unit.hit_points > 0:
            entry["hp"] = unit.hit_points
        if unit.type_50 is not None:
            entry["attack"] = unit.type_50.displayed_attack
            entry["melee_armour"] = unit.type_50.displayed_melee_armour
            entry["range"] = unit.type_50.displayed_range
            entry["max_range"] = unit.type_50.max_range
        if unit.creatable is not None:
            entry["pierce_armour"] = unit.creatable.displayed_pierce_armour
        if entry:
            stats[str(unit_const)] = entry

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "unit_stats.json"
    out_path.write_text(
        json.dumps(
            {
                "_comment": "unit_const -> base in-game stats -- see tools/gen_unit_stats.py",
                "stats": dict(sorted(stats.items(), key=lambda kv: int(kv[0]))),
                "line_of_sight": dict(sorted(line_of_sight.items(), key=lambda kv: int(kv[0]))),
                "auras": dict(sorted(auras.items(), key=lambda kv: int(kv[0]))),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Wrote {len(stats)} unit stat entries, {len(line_of_sight)} line of sight entries"
        f" and {len(auras)} aura entries to {out_path}"
    )


if __name__ == "__main__":
    main()
