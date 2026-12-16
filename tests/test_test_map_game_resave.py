"""Compares tests/fixtures/test_map_240x240.aoe2scenario with
tests/fixtures/test_map_game_resave.aoe2scenario, the same map opened and
saved once in the AoE2:DE 1.59 editor (2026-12-10).

The resave is never regenerated. Every difference below was measured on it
and is listed explicitly, so a generator change that moves one of them fails
here: update the expected drift, or refresh the resave with a new in-game
save. Each rewrite the game makes is triaged in docs/WRITE_RULES.md's "What
the game rewrites on save", not a tolerance.

The per-file tests also run on the resave, through conftest's
`scenario_path` hook (param id `test_map_game_resave`).
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from pathlib import Path

import pytest
from test_trigger_write_path import _object_fields

from descape import disables_fields, player_fields
from descape.messages_model import MessagesEditModel
from descape.options_model import OptionsEditModel
from descape.scenario_io import load_map_and_units, parse_triggers

import conftest

pytestmark = pytest.mark.test_map

RESAVE_PATH = conftest.TEST_MAP_RESAVE_PATH
MAP_PATH = conftest.TEST_MAP_PATH

# Dat-only and editor-hidden terrains: the editor stores each as a listed
# terrain plus a layer, whatever layer the generated tile had.
TERRAIN_CONVERSIONS = {
    33: (6, 32), 34: (0, 32), 36: (6, 32), 38: (25, 32), 39: (6, 75),
    43: (14, 25), 44: (0, 76), 61: (75, 60), 62: (77, 60), 103: (6, 78),
}
# Terrain the editor paints under a farm-type building, dropping the layer.
FOUNDATION_TERRAINS = {7, 63}

# (owner, const) placements the editor deletes. Player-owned wild animals
# and birds (but not bears or Wild Camel), relics, some eye candy and blockers.
# Measured against the 2026-12-10 save: GH #32 and Ruins 345's GAIA-only rule
# place the animals and relics as GAIA, so only 158 (P1) and the P2/P3 eye candy remain.
DROPPED = {
    1: {158},
    2: {818, 1366},
    3: {818, 1358},
}
# (owner, const) the editor adds, each on a source unit: Mole 2421 gains 2422,
# Siege Tower 2443 a hidden 2444, hidden gates 487/488/792 gain 64/63/789.
ADDED = {(0, 2422), (0, 2444), (1, 63), (1, 64), (1, 789), (1, 2422), (1, 2444)}
# (const, generated rotation, resaved rotation): lone walls take the tower
# index 2 and towers 2.0.
ROTATION_REWRITES = {
    *((const, 0.0, 2.0) for const in (
        72, 79, 117, 119, 155, 190, 231, 234, 235, 236, 370, 684, 685, 785, 788, 1062, 1102, 1665, 2678,
    )),
}
# The game replaces Packed Town Center 444's rotation with a sixteenth of a turn in radians,
# not derived from the value written (the 2026-10-17 and 2026-12-10 saves gave different ones).
GAME_ASSIGNED_FACING_CONSTS = {444}


def _on_16_facing_grid(rotation: float) -> bool:
    steps = rotation / (math.pi / 8)
    return 0 <= steps < 16 and abs(steps - round(steps)) < 1e-5
# One hidden Blue Tree (objects_hidden) comes back as a Cannon Galleon.
CONST_REWRITES = {(768, 420)}
# A unit on the map's edge line is pulled 0.21 tiles inside it.
EDGE_CLAMP = {0.0: 0.21000000834465027, 239.99000549316406: 239.79000854492188}
# Fields the editor recomputes: z from stacking and elevation.
RECOMPUTED_FIELDS = ("z",)
# initial_animation_frame changes only to equal the rotation (variants and
# scenery), except on these consts. Cliff frames never change.
FRAME_REWRITE_CONSTS = {1869}
# Text the editor replaces with the string table's entry for the slot's id.
MESSAGE_REWRITES = {"hints": "Tent A", "scouts": "Tent B"}

# Generator moves since the resave, dropped by the next in-game save (TASK-831). TASK-828 made
# NESSIE 1973 a no-graphic object: it left objects_units (resave ref 1066) for objects_no_graphic
# (ref 1469) on a new water row, so refs 1066-1468 hold the resave's ref + 1 and the ships after it moved.
SINCE_RESAVE_SHIFTED = range(1066, 1469)
SINCE_RESAVE_REFS = {1469: 1066}
SINCE_RESAVE_REPACKED = range(1066, 1089)  # each ship took the slot the resave's same ref holds
SINCE_RESAVE_PLACED = {1469: (48.5, 207.5)}  # NESSIE in objects_no_graphic
SINCE_RESAVE_TILES = {(x, 207): (23, 0) for x in range(48, 62)}  # (generated, resaved) terrain


def _resave_ref(ref: int) -> int:
    return SINCE_RESAVE_REFS.get(ref, ref + 1 if ref in SINCE_RESAVE_SHIFTED else ref)


def _moved_to(ref: int, resaved) -> tuple[float, float] | None:
    if ref in SINCE_RESAVE_REPACKED:
        return resaved[ref][1].x, resaved[ref][1].y
    return SINCE_RESAVE_PLACED.get(ref)


@functools.cache
def _loaded(path: Path):
    return load_map_and_units(path)


@pytest.fixture(autouse=True, scope="module")
def _drop_loaded():
    # Two 240-tile maps, ~600k objects: kept for the session, every later full collect walks them.
    yield
    _loaded.cache_clear()


def _units(path: Path) -> dict[int, tuple[int, object]]:
    scenario = _loaded(path)._scenario
    return {u.reference_id: (owner, u) for owner, units in enumerate(scenario.unit_manager.units) for u in units}


def test_the_resave_is_the_same_scenario() -> None:
    generated, resaved = _loaded(MAP_PATH), _loaded(RESAVE_PATH)
    assert resaved.scenario_version == generated.scenario_version == "1.59"
    assert resaved._scenario.map_manager.map_size == generated._scenario.map_manager.map_size == 240


def test_terrain_differs_only_by_the_editors_conversions() -> None:
    generated = _loaded(MAP_PATH)._scenario.map_manager.terrain
    resaved = _loaded(RESAVE_PATH)._scenario.map_manager.terrain
    unexplained, seen = [], Counter()
    for index, (a, b) in enumerate(zip(generated, resaved, strict=True)):
        assert a.elevation == b.elevation, f"tile {index}"
        if (a.terrain_id, a.layer) == (b.terrain_id, b.layer):
            continue
        if TERRAIN_CONVERSIONS.get(a.terrain_id) == (b.terrain_id, b.layer):
            seen["conversion"] += 1
        elif b.terrain_id in FOUNDATION_TERRAINS and b.layer == -1:
            seen["foundation"] += 1
        elif SINCE_RESAVE_TILES.get((index % 240, index // 240)) == (a.terrain_id, b.terrain_id) and a.layer == b.layer:
            seen["since_resave"] += 1
        else:
            unexplained.append((index, a.terrain_id, a.layer, b.terrain_id, b.layer))
    assert not unexplained, unexplained[:10]
    assert seen["conversion"] and seen["foundation"], seen
    assert seen["since_resave"] == len(SINCE_RESAVE_TILES), seen


def test_units_differ_only_by_the_measured_rewrites() -> None:
    generated, resaved = _units(MAP_PATH), _units(RESAVE_PATH)
    paired = {ref: _resave_ref(ref) for ref in generated}
    dropped: dict[int, set[int]] = {}
    for ref, (owner, unit) in generated.items():
        if paired[ref] not in resaved:
            dropped.setdefault(owner, set()).add(unit.unit_const)
    assert dropped == DROPPED
    kept = set(paired.values())
    assert len(kept) == len(paired)
    assert {(owner, u.unit_const) for ref, (owner, u) in resaved.items() if ref not in kept} == ADDED
    unexplained = []
    for ref in (r for r in generated if paired[r] in resaved):
        (owner_a, a), (owner_b, b) = generated[ref], resaved[paired[ref]]
        if owner_a != owner_b:
            unexplained.append((ref, "owner", owner_a, owner_b))
        if a.unit_const != b.unit_const and (a.unit_const, b.unit_const) not in CONST_REWRITES:
            unexplained.append((ref, "unit_const", a.unit_const, b.unit_const))
        game_facing = a.unit_const in GAME_ASSIGNED_FACING_CONSTS and _on_16_facing_grid(b.rotation)
        if a.rotation != b.rotation and not game_facing and (a.unit_const, a.rotation, b.rotation) not in ROTATION_REWRITES:
            unexplained.append((ref, "rotation", a.unit_const, a.rotation, b.rotation))
        moved = _moved_to(ref, resaved)
        for i, axis in enumerate(("x", "y")):
            va, vb = getattr(a, axis), getattr(b, axis)
            if moved is not None:
                if va != moved[i]:
                    unexplained.append((ref, axis, va, moved[i]))
            # A garrisoned unit is moved onto its host.
            elif va != vb and EDGE_CLAMP.get(va) != vb and a.garrisoned_in_id == -1:
                unexplained.append((ref, axis, va, vb))
        frame_a, frame_b = a.initial_animation_frame, b.initial_animation_frame
        if frame_a != frame_b and frame_b != b.rotation and a.unit_const not in FRAME_REWRITE_CONSTS:
            unexplained.append((ref, "initial_animation_frame", a.unit_const, frame_a, frame_b))
        host = _resave_ref(a.garrisoned_in_id) if a.garrisoned_in_id != -1 else -1
        if host != b.garrisoned_in_id:
            unexplained.append((ref, "garrisoned_in_id", a.garrisoned_in_id, b.garrisoned_in_id))
        unexplained.extend(
            (ref, name, getattr(a, name), getattr(b, name))
            for name in ("status", "caption_string_id")
            if getattr(a, name) != getattr(b, name)
        )
    assert not unexplained, unexplained[:10]


@pytest.mark.parametrize("field", RECOMPUTED_FIELDS)
def test_each_recomputed_field_really_changes(field: str) -> None:
    """Keeps RECOMPUTED_FIELDS honest: drop a field once the generator writes
    what the editor would."""
    generated, resaved = _units(MAP_PATH), _units(RESAVE_PATH)
    pairs = ((generated[ref][1], resaved[_resave_ref(ref)][1]) for ref in generated if _resave_ref(ref) in resaved)
    assert any(getattr(a, field) != getattr(b, field) for a, b in pairs)


def test_triggers_and_variables_survive_unchanged() -> None:
    generated = parse_triggers(_loaded(MAP_PATH))
    resaved = parse_triggers(_loaded(RESAVE_PATH))
    assert len(generated.triggers) == len(resaved.triggers) == 600
    assert [(v.variable_id, v.name) for v in generated.variables] == [(v.variable_id, v.name) for v in resaved.variables]
    for a, b in zip(generated.triggers, resaved.triggers, strict=True):
        assert _object_fields(a) == _object_fields(b), a.name
        assert [_object_fields(c) for c in a.conditions] == [_object_fields(c) for c in b.conditions], a.name
        assert [_object_fields(e) for e in a.effects] == [_object_fields(e) for e in b.effects], a.name


def _option_field_ids(model: OptionsEditModel, loaded) -> list[str]:
    ids = [spec.field_id for spec in model.specs]
    ids += list(player_fields.write_targets(loaded))
    ids += list(disables_fields.all_field_ids())
    ids += [f"stance:{row}:{col}" for row in range(1, 9) for col in range(1, 9) if row != col]
    ids += [f"allied_victory:{player}" for player in range(1, 9)]
    return ids


def test_options_players_diplomacy_and_disables_survive_unchanged() -> None:
    generated, resaved = _loaded(MAP_PATH), _loaded(RESAVE_PATH)
    a, b = OptionsEditModel(generated), OptionsEditModel(resaved)
    ids = _option_field_ids(a, generated)
    assert len(ids) > 200
    assert [(i, a.current_value(i)) for i in ids] == [(i, b.current_value(i)) for i in ids]


def test_messages_differ_only_where_a_string_id_wins() -> None:
    a, b = MessagesEditModel(_loaded(MAP_PATH)), MessagesEditModel(_loaded(RESAVE_PATH))
    for field_id in ("instructions", "hints", "victory", "loss", "history", "scouts"):
        expected = MESSAGE_REWRITES.get(field_id, a.current_value(field_id))
        assert b.current_value(field_id) == expected, field_id
        assert b.current_value(f"{field_id}_id") == a.current_value(f"{field_id}_id"), field_id
