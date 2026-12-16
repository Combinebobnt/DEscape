#!/usr/bin/env python3
"""
Regenerates descape/object_catalog.json: per-object and per-tech integer
fields from the game's own .dat tables, backing descape/object_catalog.py's
name-resolution chain (install string -> library enum name -> .dat short
code -> "UNKNOWN_<id>").

Pure factual id/field correspondence data extracted via genieutils-py, same
reasoning as terrain_texture_map.json/tree_unit_ids.json -- commits integers
and the .dat's own short internal codes only, never a display string.
An object's `no_graphic` key is present (always True) only when its .dat
standing_graphic[0] is -1 or the .dat's own `BLANK` graphic (no art file);
unit_kind.invisible_consts() is derived from it. The 2026-09-22 game patch
moved 20 helper consts (Empty TC annex, sheep/mole annexes, ...) from -1 to
`BLANK`, so the game treats the two alike; the user decided (2026-09-26) that
this also covers the consts that already pointed at `BLANK` (flares, debris).
A graphic the .dat itself names `(Invisible)`, with no art file and no
deltas, counts as `BLANK` too: NESSIE 1973's `Nessie (Invisible)` is the one
such graphic, and the game draws nothing for it. A bare "no art file" rule
would be wrong, since the butterflies (particle art) and the docks (deltas)
have none either and are drawn.
Each object also carries `hero_mode`, the raw `unit.creatable.hero_mode` (0
with no creatable block), which object_catalog.derived_category() reads to
put a dat-only object under Heroes. The `terrains` section holds every
enabled .dat terrain as `{string_id, code, hidden}` (`code` is the terrain's
internal name, `hidden` its hide_in_editor), so terrain ids the library's
TerrainId lacks can still be listed and named.
An object's `resources` key (GH #145) is present only for the consts whose
.dat resource storages hold a positive food, wood, gold or stone amount, as
`{"food": n, ...}` with only the positive keys; player_stats sums it into
the map's resource totals.
An object's `obstruction` key (GH #149) is the raw .dat
`unit.obstruction_type`, present only when non-zero: 0 is the passable value
(grass, plants, rubble), anything else blocks movement.
unit_kind.obstacle_consts() is derived from it.
An object's `combat_level` key (GH #49) is the raw .dat `unit.combat_level`,
present only when non-zero: it equals a trigger effect's `object_type` filter
value on every sampled unit (archer 4, villager 3, boar 1), and
trigger_range.object_type_of() reads it.
Three more per-object keys back Place Unit's and Move's placement rules
(GH #176), each omitted when empty: `restriction` is the raw
`unit.terrain_restriction` when above 0, `clearance` is `unit.clearance_size`
as `[x, y]` half-extents in tiles (rounded to 4 places) unless both are 0,
and `side_terrain` lists the non-negative ids of `placement_side_terrain`
(the shore a dock or shore fish needs beside it). The top-level
`terrain_restrictions` section maps each restriction id a named object uses,
plus the Beach row 2 that the shore rule reads, to the enabled terrain ids
its .dat row passes (a value above 0).
Three raw keys back the map-edge rule (GH #152, descape/map_edge.py), each
omitted when redundant: `collision` is `[collision_size_x, collision_size_y]`
(rounded to 4 places) when it differs from `clearance` (0 when that is
absent), `speed` is `unit.speed` (rounded to 4 places) when above 0, and
`interaction` is the raw `unit.interaction_mode` when not 0.
GH #169's command-button keys, each omitted when empty: an object's `train`
lists `[building, button]` for each .dat `creatable.train_locations` entry
with a building id >= 0 and a button >= 1 (1..15 the 3x5 grid, 21..35 a
second page; 0 is no button), and a tech's `research` lists its
`research_locations` the same way. An object trained at the builder task
unit 118 (a building in a villager's build menu) also carries its raw
`interface_kind`, which picks the menu page: 2 economic, 10 military.
GH #230's `civs` key, only on objects with `train` and techs with
`research`, `range` or `range_upgrades` (below): the sorted civ indices that can have it, omitted when every civ
can and `[]` when none can (heroes, retired techs). It is derived, not
measured: a fixed point per civ where a tech is available when its `civ` is
-1 or that civ, it is not disabled, and its available required techs, plus
one for an available building that initiates it, reach its required count.
Disabled means a type 102 command in the civ's tech tree effect, or in a
tech that fires at start (no requirements, no research location, no cost:
"Disable Regionals") unless the tree re-enables it (type 8, attribute 12,
value 1). The model is a standard random map game: a tech whose
`full_tech_mode` is another mode's ("Disable Spies (Regicide only)" 11,
"[FTT] ..." -1, and scenario-only "[SCEN] ..." 13, left out on purpose)
never fires. The mode meanings come from the techs' names; a negative -N is
taken to mean every mode but N. A shadow tech, one with no research location
and a cost ("Paphos Shadow Tech", team bonuses), fires only where the civ's
tree or its own team bonus zeroes its cost (type 101: "Macedonian Team
Bonus") or an available building initiates it.
A unit is available when it is enabled in the civ's own list or an available
tech enables it (type 2, any non-zero B: 27 of the game's enables, all
named ones like "Hearth Troop (make avail)", store -1) and no available tech
disables it (B 0), or an
available tech upgrades an available unit into it (type 3), or nothing
enables it anywhere and it trains only at buildings exactly one civ has
(the Krepost's Konnik). A team bonus's effects on teammates, other game
modes, and techs a building fires only in game (not through `tech_id`) are
outside it.
A tech's `gives` key lists the units with `train` it enables (type 2) or
upgrades into (type 3), omitted when none: a trigger that enables or
researches the tech makes them available (civ_availability.file_overrides()).
A tech with `research` also carries `age`, the age it becomes researchable
in: 2 Dark, 3 Feudal, 4 Castle, 5 Imperial, from the age techs (Feudal 101,
Castle 102, Imperial 103) among its required techs, else the highest age of
those it requires. Measured in game (2026-10-16, Spanish): a player starting
in a later age already has every generic tech of an earlier one (Loom at a
Feudal start, Bloodlines at Imperial, Chemistry only at Post-Imperial).
GH #49's tech range keys (descape/tech_range.py reads them), each omitted
when empty: `range` lists `[type, A, B, amount]` for each command of type 0
(set), 4 (add, an add of 0 left out) or 5 (multiply) on attribute 12 (max
range), in command order, A a unit const or -1 and B then a unit class;
the 200-series commands beside them are not read, and a team variant (10,
14, 15) is refused. `range_upgrades` lists `[old, new]` for each type 3
upgrade between two consts whose max ranges differ. A tech with either and
no research location (a combo such as "Thalassocracy + Fletching", or a
civ bonus) carries `after`, its required techs that have a research
location (empty when it has none, as for 930 Fortified Church), refused
unless every civ reaching it needs all of them; a command on a const that
every civ reaching it has upgraded away, through those techs or the ones
without a research location it reaches, is left out.
An object's `civ_icons` key (GH #372) maps a civ index (as a string) to the
`icon_id` of that civ's own copy, present only for the civs whose copy exists
and differs from GAIA's, disabled copies included (scenarios place the monk,
which every civ has disabled). object_catalog.icon_for() reads it for the
player's architecture civ. Omitted when no civ differs.
An object's `civ_string_ids` key does the same for `language_dll_name`: the
civs whose own copy is named by another string than GAIA's (the antiquity civs
call the Archer a Bowman). object_catalog.civ_name() reads it for the same
civ as the portrait. Omitted when no civ differs.
Real in-game display names are resolved at runtime from the user's own install
(asset_source.resource_string(), keyed by the string_id committed here), not
bundled as text in this repo.

Needs genieutils-py (`pip install -r requirements-dev.txt`) and a real AoE2DE
install -- neither of which this repo depends on for normal use, only for
regenerating this file if the game updates its object/tech tables.

Normally run through tools/regen_game_data.py, which also restamps
tools/game_data_stamp.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _game_root


def _is_blank_graphic(graphic) -> bool:
    if graphic.name.strip().upper() == "BLANK":
        return True
    artless = (graphic.file_name or "").strip().lower() in ("", "none")
    return artless and not graphic.deltas and "(invisible)" in graphic.name.lower()


def _blank_graphic_ids(graphics: list) -> frozenset[int]:
    return frozenset(i for i, g in enumerate(graphics) if g is not None and _is_blank_graphic(g))


def _civ_values(unit_const: int, base: int, civs, attr: str) -> dict[str, int]:
    """{civ index: value} for each civ whose copy of the const has another `attr`
    than GAIA's `base`; a civ whose unit list stops short of the const is skipped."""
    values: dict[str, int] = {}
    for civ_index, civ in enumerate(civs[1:], start=1):
        unit = civ.units[unit_const] if unit_const < len(civ.units) else None
        if unit is not None and getattr(unit, attr) != base:
            values[str(civ_index)] = getattr(unit, attr)
    return values


def _civ_icons(unit_const: int, icon: int, civs) -> dict[str, int]:
    return _civ_values(unit_const, icon, civs, "icon_id")


def _civ_string_ids(unit_const: int, string_id: int, civs) -> dict[str, int]:
    return _civ_values(unit_const, string_id, civs, "language_dll_name")


def _object_entries(units: list, blank_ids: frozenset[int], civs=()) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for unit_const, unit in enumerate(units):
        if unit is None or not unit.name:
            continue
        entries[str(unit_const)] = {
            "string_id": unit.language_dll_name,
            "class": unit.class_,
            "type": unit.type,
            "hidden": bool(unit.hide_in_editor),
            "icon": unit.icon_id,
            "code": unit.name,
            # The 1997 .dat has no hero_mode (_dat37 leaves it None): 0, as the runtime masks it with & 1.
            "hero_mode": (unit.creatable.hero_mode or 0) if unit.creatable is not None else 0,
        }
        # Omitted when false, so the committed diff is only the ~200 consts that need it.
        if unit.standing_graphic[0] == -1 or unit.standing_graphic[0] in blank_ids:
            entries[str(unit_const)]["no_graphic"] = True
        civ_icons = _civ_icons(unit_const, unit.icon_id, civs)
        if civ_icons:
            entries[str(unit_const)]["civ_icons"] = civ_icons
        civ_string_ids = _civ_string_ids(unit_const, unit.language_dll_name, civs)
        if civ_string_ids:
            entries[str(unit_const)]["civ_string_ids"] = civ_string_ids
        resources = _resources(unit.resource_storages)
        if resources:
            entries[str(unit_const)]["resources"] = resources
        # Omitted when 0 (passable), so the committed diff is only the consts that block.
        if unit.obstruction_type:
            entries[str(unit_const)]["obstruction"] = unit.obstruction_type
        # Omitted when 0: the trigger "object type" filter's value (GH #49, trigger_range.object_type_of()).
        if unit.combat_level:
            entries[str(unit_const)]["combat_level"] = unit.combat_level
        # GH #176's placement-rule keys, each omitted when empty (0 passes every terrain).
        if unit.terrain_restriction > 0:
            entries[str(unit_const)]["restriction"] = unit.terrain_restriction
        if any(unit.clearance_size):
            entries[str(unit_const)]["clearance"] = [round(size, 4) for size in unit.clearance_size]
        collision = [round(unit.collision_size_x, 4), round(unit.collision_size_y, 4)]
        if collision != entries[str(unit_const)].get("clearance", [0, 0]):
            entries[str(unit_const)]["collision"] = collision
        if unit.speed is not None and unit.speed > 0:
            entries[str(unit_const)]["speed"] = round(unit.speed, 4)
        if unit.interaction_mode:
            entries[str(unit_const)]["interaction"] = unit.interaction_mode
        side_terrain = [terrain_id for terrain_id in unit.placement_side_terrain if terrain_id >= 0]
        if side_terrain:
            entries[str(unit_const)]["side_terrain"] = side_terrain
        if unit.creatable is not None:
            train = _button_slots((loc.unit_id, loc.button_id) for loc in unit.creatable.train_locations)
            if train:
                entries[str(unit_const)]["train"] = train
                if any(building == _BUILDER_UNIT for building, _button in train):
                    entries[str(unit_const)]["interface_kind"] = unit.interface_kind
    return entries


# The villager task unit the .dat trains every building at (VMBLD).
_BUILDER_UNIT = 118


def _button_slots(locations) -> list[list[int]]:
    """[building, button] for each (building, button) pair with a building and a real button.
    Copied as gen_unit_graphic_map.py's _research_buttons(): keep in step."""
    return [[building, button] for building, button in locations if building >= 0 and button >= 1]


# The .dat's Beach restriction row. No object uses it, but it is the shore a
# `side_terrain` object needs beside it (descape/placement_rules.py).
_BEACH_RESTRICTION = 2


def _drop_unrowed_restrictions(restrictions: list, objects: dict[str, dict]) -> list[str]:
    """Removes the `restriction` key of each editor-hidden object whose id has no
    .dat row, returning those consts. The RoR .dat has two (GH #67: 1905
    PLACEHOLDER2, 1973 NESSIE); a visible one still fails the run below."""
    dropped = []
    for unit_const, entry in objects.items():
        if entry.get("hidden") and entry.get("restriction", 0) >= len(restrictions):
            del entry["restriction"]
            dropped.append(unit_const)
    return dropped


def _terrain_restriction_entries(restrictions: list, objects: dict[str, dict], terrains: dict[str, dict]) -> dict:
    """{restriction id: passable terrain ids} for every id an entry in
    `objects` carries plus the Beach row, limited to the enabled terrains
    `terrains` lists. A row value above 0 passes (it doubles as a damage
    multiplier)."""
    used = sorted({entry["restriction"] for entry in objects.values() if "restriction" in entry} | {_BEACH_RESTRICTION})
    terrain_ids = sorted(int(terrain_id) for terrain_id in terrains)
    entries: dict[str, list[int]] = {}
    for restriction_id in used:
        if restriction_id >= len(restrictions):
            _game_root.refuse(
                f"Terrain restriction {restriction_id} has no .dat row; the placement rule needs re-checking",
                "its objects are placed without a terrain check",
                # Not an object id: a restriction row, which the user never sees.
                kind="placement_unchecked",
            )
            continue
        row = restrictions[restriction_id].passable_buildable_dmg_multiplier
        entries[str(restriction_id)] = [t for t in terrain_ids if t < len(row) and row[t] > 0]
    return entries


# Genie resource type -> catalog key. 17 is the Genie enum's Fish Storage,
# gathered as food in-game. Every other type (4 population, ...) is not a
# gatherable amount and is left out.
_RESOURCE_KEYS = {0: "food", 17: "food", 1: "wood", 2: "stone", 3: "gold"}


def _resources(storages) -> dict[str, int]:
    """{food/wood/gold/stone: amount}, keys only for a positive amount; the
    whole key is omitted from the entry when this is empty."""
    totals: dict[str, float] = {}
    for storage in storages:
        key = _RESOURCE_KEYS.get(storage.type)
        if key is not None and storage.amount > 0:
            totals[key] = totals.get(key, 0) + storage.amount
    return {key: round(amount) for key, amount in totals.items()}


def _terrain_entries(terrains: list) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for terrain_id, terrain in enumerate(terrains):
        if terrain is None or not terrain.enabled:
            continue
        entries[str(terrain_id)] = {
            "string_id": terrain.string_id,
            "code": terrain.name,
            "hidden": bool(terrain.hide_in_editor),
        }
    return entries


# Effect command types and the tech attribute the civ availability model reads.
_ENABLE_UNIT = 2
_UPGRADE_UNIT = 3
_MODIFY_TECH = 8
_DISABLE_TECH = 102
_TECH_ENABLED_ATTRIBUTE = 12


_MODIFY_TECH_COST = 101
# full_tech_mode values a standard random map game leaves out: -1 full tech tree only ("[FTT] ..."),
# and each positive mode but 1, which only that mode fires (4 Empire Wars, 8 King of the Hill,
# 11 Regicide, 13 scenario, 26 Antiquity). 0 and 1 fire always; a negative mode -N fires outside N.
_FULL_TECH_TREE_ONLY = -1
_STANDARD_MODES = (0, 1)


def _civ_availability(data) -> dict[int, tuple[set[int], set[int]]]:
    """{civ index: (available tech ids, available unit ids)} for every civ
    but Gaia, by the fixed point the module docstring describes. A second
    pass adds the units only a unique building trains (_unique_building_units())."""
    civ_indices = range(1, len(data.civs))
    first = {civ_index: _one_civ(data, civ_index, {}) for civ_index in civ_indices}
    implicit = _unique_building_units(data, first)
    return {civ_index: _one_civ(data, civ_index, implicit) for civ_index in civ_indices}


def _unique_building_units(data, availability: dict) -> dict[int, set[int]]:
    """{unit id: its train locations} for each trainable unit nothing ever
    enables (no civ list, no type 2 enable, no type 3 upgrade) whose train
    locations are all buildings exactly one civ has: Krepost's Konnik
    (Bulgarians), Donjon's Serjeant and Spearman (Sicilians). The game trains
    those there though no command enables them; heroes and scenario units,
    whose locations several civs have, stay unavailable."""
    targets = {uid for civ in data.civs for uid, unit in enumerate(civ.units) if unit is not None and unit.enabled}
    for effect in data.effects:
        for c in effect.effect_commands:
            if c.type == _ENABLE_UNIT and c.b != 0:
                targets.add(c.a)
            elif c.type == _UPGRADE_UNIT:
                targets.add(c.b)
    holders: dict[int, int] = {}
    for _techs, units in availability.values():
        for unit_id in units:
            holders[unit_id] = holders.get(unit_id, 0) + 1
    implicit: dict[int, set[int]] = {}
    for unit_id, unit in enumerate(data.civs[0].units):
        if unit is None or unit.creatable is None or unit_id in targets:
            continue
        locations = {loc.unit_id for loc in unit.creatable.train_locations if loc.unit_id >= 0}
        if locations and all(holders.get(loc) == 1 for loc in locations):
            implicit[unit_id] = locations
    return implicit


def _commands(data, effect_id: int | None) -> list:
    """An effect's commands; none for -1 or for a field the 1997 .dat lacks (None: no team bonus)."""
    if effect_id is None or not 0 <= effect_id < len(data.effects):
        return []
    return data.effects[effect_id].effect_commands


def _in_standard_game(tech) -> bool:
    mode = tech.full_tech_mode
    if mode is None:  # the 1997 .dat has no game modes: every tech is a standard game's
        return True
    return mode in _STANDARD_MODES or (mode < 0 and mode != _FULL_TECH_TREE_ONLY)


def _for_civ(tech, civ_index: int) -> bool:
    """The tech is every civ's (-1, or None in the 1997 .dat, which ties no tech to a civ) or this one's."""
    return tech.civ is None or tech.civ in (-1, civ_index)


def _tech_costs(data, tree: list) -> dict[int, dict[int, float]]:
    """{tech id: {resource: amount > 0}} after the civ tree's type 101 cost
    commands (C 0 sets, 1 adds, 2 multiplies)."""
    costs = {
        tech_id: {cost.type: cost.amount for cost in tech.resource_costs if cost.type >= 0 and cost.amount > 0}
        for tech_id, tech in enumerate(data.techs)
        if tech is not None
    }
    for c in tree:
        if c.type != _MODIFY_TECH_COST or c.a not in costs:
            continue
        old = costs[c.a].get(c.b, 0)
        costs[c.a][c.b] = c.d if c.c == 0 else old + c.d if c.c == 1 else old * c.d if c.c == 2 else old
    return {tech_id: {res: amount for res, amount in cost.items() if amount > 0} for tech_id, cost in costs.items()}


def _one_civ(data, civ_index: int, implicit: dict[int, set[int]]) -> tuple[set[int], set[int]]:
    civ = data.civs[civ_index]
    tree = _commands(data, civ.tech_tree_id)
    # The civ's own team bonus can zero a shadow tech's cost too (Macedonian Team Bonus 1269).
    costs = _tech_costs(data, tree + _commands(data, civ.team_bonus_id))
    disabled = {int(c.d) for c in tree if c.type == _DISABLE_TECH}
    reenabled = {c.a for c in tree if c.type == _MODIFY_TECH and c.b == _TECH_ENABLED_ATTRIBUTE and c.d == 1}
    for tech_id, tech in enumerate(data.techs):
        if (
            tech is not None
            and tech.name
            and _for_civ(tech, civ_index)
            and _in_standard_game(tech)
            and tech.required_tech_count == 0
            and not costs[tech_id]
            and all(loc.location_id < 0 for loc in tech.research_locations)
        ):
            disabled |= {int(c.d) for c in _commands(data, tech.effect_id) if c.type == _DISABLE_TECH} - reenabled
    initiators: dict[int, list[int]] = {}
    for unit_id, unit in enumerate(civ.units):
        if unit is not None and unit.building is not None and unit.building.tech_id >= 0:
            initiators.setdefault(unit.building.tech_id, []).append(unit_id)
    enabled = {unit_id for unit_id, unit in enumerate(civ.units) if unit is not None and unit.enabled}
    techs: set[int] = set()
    turned_on: set[int] = set()
    turned_off: set[int] = set()
    upgrades: list[tuple[int, int]] = []
    units = set(enabled)
    changed = True
    while changed:
        changed = False
        for tech_id, tech in enumerate(data.techs):
            if (
                tech_id in techs
                or tech is None
                or not tech.name
                or tech_id in disabled
                or not _for_civ(tech, civ_index)
                or not _in_standard_game(tech)
            ):
                continue
            initiated = any(unit_id in units for unit_id in initiators.get(tech_id, ()))
            met = sum(req in techs for req in tech.required_techs if req >= 0) + initiated
            if met < tech.required_tech_count:
                continue
            # A shadow tech (no research location, a cost: "Paphos Shadow Tech") fires only where the
            # civ's tree zeroes its cost or a building initiates it.
            if costs[tech_id] and not initiated and all(loc.location_id < 0 for loc in tech.research_locations):
                continue
            techs.add(tech_id)
            changed = True
            for c in _commands(data, tech.effect_id):
                if c.type == _ENABLE_UNIT:
                    # B is 0 to disable; every non-zero B (1, and the -1 of "Hearth Troop (make avail)") enables.
                    (turned_on if c.b != 0 else turned_off).add(c.a)
                elif c.type == _UPGRADE_UNIT:
                    upgrades.append((c.a, c.b))
        reached = (enabled - turned_off) | turned_on
        reached |= {new for old, new in upgrades if old in units or old in reached}
        reached |= {unit_id for unit_id, locations in implicit.items() if locations & reached}
        if reached != units:
            units = reached
            changed = True
    return techs, units


def _add_civs(entries: dict[str, dict], keys: tuple[str, ...], availability: dict, pick) -> None:
    """Sets `civs` on every entry carrying one of `keys`, omitted when all civs have it."""
    for id_, entry in entries.items():
        if not any(key in entry for key in keys):
            continue
        civs = [civ_index for civ_index, sets in availability.items() if int(id_) in pick(sets)]
        if len(civs) < len(availability):
            entry["civs"] = civs


# The age techs a requirement list names, and the age each one starts (Dark Age 104 is the first).
_AGE_TECHS = {104: 2, 101: 3, 102: 4, 103: 5}
_DARK_AGE = 2


def _add_ages(techs: dict[str, dict], data) -> None:
    """Sets `age` on every tech with `research`. Copied as gen_unit_graphic_map.py's
    _catalog_age(): keep in step."""
    memo: dict[int, int] = {}

    def age(tech_id: int) -> int:
        if tech_id in memo:
            return memo[tech_id]
        memo[tech_id] = _DARK_AGE  # a requirement cycle reads as Dark Age
        required = [r for r in data.techs[tech_id].required_techs if 0 <= r < len(data.techs)]
        direct = [_AGE_TECHS[r] for r in required if r in _AGE_TECHS]
        memo[tech_id] = max(direct) if direct else max((age(r) for r in required), default=_DARK_AGE)
        return memo[tech_id]

    for id_, entry in techs.items():
        if "research" in entry:
            entry["age"] = age(int(id_))


def _add_gives(techs: dict[str, dict], objects: dict[str, dict], data) -> None:
    """Sets `gives` on every tech whose effect enables or upgrades into a unit with `train`."""
    trained = {int(id_) for id_, entry in objects.items() if "train" in entry}
    for id_, entry in techs.items():
        units = set()
        for c in _commands(data, data.techs[int(id_)].effect_id):
            if c.type == _ENABLE_UNIT and c.b != 0:
                units.add(c.a)
            elif c.type == _UPGRADE_UNIT:
                units.add(c.b)
        gives = sorted(units & trained)
        if gives:
            entry["gives"] = gives


# Attribute commands (A unit or -1, B class or -1, C attribute, D amount) and the max range attribute.
_SET_ATTRIBUTE = 0
_ADD_ATTRIBUTE = 4
_MULTIPLY_ATTRIBUTE = 5
_TEAM_ATTRIBUTE_TYPES = (10, 14, 15)
_RANGE_ATTRIBUTE = 12


def _number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else round(value, 4)


def _range_commands(commands, tech_id: int) -> list[list]:
    """[type, A, B, amount] for each set, add or multiply of max range, in command order.
    An add of 0 is left out; the 200-series is not read (meaning unknown)."""
    found = []
    for c in commands:
        if c.c != _RANGE_ATTRIBUTE:
            continue
        if c.type in _TEAM_ATTRIBUTE_TYPES:
            _game_root.refuse(
                f"Tech {tech_id} changes a team's max range; the Inspector's technology range list needs re-checking",
                "that change is not listed",
                kind="tech_range",
            )
            continue
        if c.type in (_SET_ATTRIBUTE, _ADD_ATTRIBUTE, _MULTIPLY_ATTRIBUTE) and not (c.type == _ADD_ATTRIBUTE and c.d == 0):
            found.append([c.type, c.a, c.b, _number(c.d)])
    return found


def _max_range(units: list, unit_const: int) -> float | None:
    unit = units[unit_const] if 0 <= unit_const < len(units) else None
    type_50 = getattr(unit, "type_50", None) if unit is not None else None
    return None if type_50 is None else type_50.max_range


def _range_upgrades(commands, units: list) -> list[list[int]]:
    """[old, new] for each type 3 upgrade between consts with a max range that differs."""
    pairs: list[list[int]] = []
    for c in commands:
        if c.type != _UPGRADE_UNIT or [c.a, c.b] in pairs:
            continue
        old, new = _max_range(units, c.a), _max_range(units, c.b)
        if old is not None and new is not None and old != new:
            pairs.append([c.a, c.b])
    return pairs


def _add_ranges(techs: dict[str, dict], data, availability: dict) -> None:
    """Sets `range` and `range_upgrades` (the module docstring) on each tech whose
    effect has them, and `after` on such a tech with no research location."""
    units = data.civs[0].units
    researchable = {
        tech_id
        for tech_id, tech in enumerate(data.techs)
        if tech is not None and any(loc.location_id >= 0 for loc in tech.research_locations)
    }
    for id_, entry in techs.items():
        tech_id = int(id_)
        tech = data.techs[tech_id]
        commands = _commands(data, tech.effect_id)
        ranges, upgrades = _range_commands(commands, tech_id), _range_upgrades(commands, units)
        if not ranges and not upgrades:
            continue
        after: list[int] = []
        if tech_id not in researchable:
            after, ok = _after(tech_id, tech, data, availability, researchable)
            if not ok:
                continue
            gone = _upgraded_away(tech_id, tech, after, data, availability, researchable)
            ranges = [command for command in ranges if command[1] < 0 or command[1] not in gone]
        if ranges:
            entry["range"] = ranges
        if upgrades:
            entry["range_upgrades"] = upgrades
        if tech_id not in researchable and (ranges or upgrades):
            # Empty for a tech that fires on its own (930 Fortified Church): a civ bonus had from the start.
            entry["after"] = after


def _upgraded_away(tech_id: int, tech, after: list[int], data, availability: dict, researchable: set[int]) -> set[int]:
    """The consts every civ reaching the tech has upgraded away by then, through
    its `after` techs or the unresearchable required techs that civ reaches:
    Thalassocracy's Docks become Harbors, 930/941's Monasteries Fortified Churches."""
    def upgrades(req: int) -> set[int]:
        return {c.a for c in _commands(data, data.techs[req].effect_id) if c.type == _UPGRADE_UNIT}

    shared = set().union(*(upgrades(req) for req in after))
    hidden = [req for req in tech.required_techs if 0 <= req < len(data.techs) and req not in researchable]
    per_civ = [
        set().union(*(upgrades(req) for req in hidden if req in civ_techs))
        for civ_techs, _units in availability.values()
        if tech_id in civ_techs
    ]
    return shared | (set.intersection(*per_civ) if per_civ else set())


def _after(tech_id: int, tech, data, availability: dict, researchable: set[int]) -> tuple[list[int], bool]:
    """(the researchable techs a tech with no research location fires after, whether
    that list is sound): sound only when every civ reaching the tech needs all of them."""
    required = [req for req in tech.required_techs if 0 <= req < len(data.techs)]
    after = [req for req in required if req in researchable]
    for civ_techs, _units in availability.values():
        if tech_id not in civ_techs:
            continue
        needed = tech.required_tech_count - sum(req in civ_techs for req in required if req not in researchable)
        if needed < len(after):
            _game_root.refuse(
                f"Tech {tech_id} fires after some of its researchable required techs, not all; "
                "the Inspector's technology range list needs re-checking",
                "its range change is not listed",
                kind="tech_range",
            )
            return after, False
    return after, True


def _tech_entries(techs: list) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for tech_id, tech in enumerate(techs):
        if tech is None or not tech.name:
            continue
        entries[str(tech_id)] = {
            "string_id": tech.language_dll_name,
            "civ": tech.civ,
            "icon": tech.icon_id,
            "code": tech.name,
        }
        research = _button_slots((loc.location_id, loc.button_id) for loc in tech.research_locations)
        if research:
            entries[str(tech_id)]["research"] = research
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "aoe2de_root",
        type=Path,
        help="Path to the AoE2DE install root (contains resources/_common/...)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "descape",
        help="Where to write object_catalog.json (default: descape/)",
    )
    _game_root.add_dataset_argument(parser)
    args = parser.parse_args()
    _game_root.set_lenient(args.lenient)

    dat_path = _game_root.dat_path(args.aoe2de_root, args.dataset, args.dat)
    if not dat_path.is_file():
        raise SystemExit(f"Not found: {dat_path}")

    data = _game_root.parse_dat(dat_path)
    # civs[0] (Gaia) carries the master unit list -- every other civ's own
    # list is a copy with per-civ stat overrides, same source
    # gen_tree_unit_ids.py already reads.
    blank_ids = _blank_graphic_ids(data.graphics)
    if not any(g is not None and g.name.strip().upper() == "BLANK" for g in data.graphics):
        _game_root.refuse(
            "No BLANK graphic in the .dat; the no_graphic rule needs re-checking",
            "only objects with no standing graphic are marked no_graphic",
            kind="invisible_rule",
        )
    objects = _object_entries(data.civs[0].units, blank_ids, data.civs)
    techs = _tech_entries(data.techs)
    availability = _civ_availability(data)
    _add_ranges(techs, data, availability)
    _add_civs(objects, ("train",), availability, lambda sets: sets[1])
    _add_civs(techs, ("research", "range", "range_upgrades"), availability, lambda sets: sets[0])
    _add_gives(techs, objects, data)
    _add_ages(techs, data)
    terrains = _terrain_entries(data.terrain_block.terrains)
    for unit_const in _drop_unrowed_restrictions(data.terrain_restrictions, objects):
        print(f"Hidden object {unit_const}'s terrain restriction has no .dat row; left out")
    terrain_restrictions = _terrain_restriction_entries(data.terrain_restrictions, objects, terrains)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "object_catalog.json"
    out = {
        "_comment": (
            "Per-object, per-terrain and per-tech integer fields and internal "
            "codes from empires2_x2_p1.dat -- "
            "no display text, that is resolved at runtime from the user's own "
            "install (see descape/object_catalog.py, descape/asset_source.py). "
            "Regenerate with tools/gen_object_catalog.py."
        ),
        "objects": objects,
        "techs": techs,
        "terrains": terrains,
        "terrain_restrictions": terrain_restrictions,
    }
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(
        f"Wrote {len(objects)} objects, {len(terrains)} terrains, {len(terrain_restrictions)} terrain "
        f"restrictions and {len(techs)} techs to {out_path}"
    )


if __name__ == "__main__":
    main()
