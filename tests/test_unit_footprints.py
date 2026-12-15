"""Verifies building footprint sizing -- descape.render_units.unit_tile_bounds.

**Why this file exists separately.** Every footprint assertion already in the
suite is a consistency oracle built on unit_tile_bounds itself
(test_unit_filter.py, test_unit_pick.py): they check that the index, the
renderer and the picker all agree, which they did just as happily while every
even-footprint building was drawn a tile too large in each axis. A green suite
did not catch that bug and would not catch its return. Everything here asserts
against ground truth from outside the code instead -- real spans read off the
game's own unit table, and an invariant swept over inputs rather than derived
from the implementation.

Three separate failure modes are pinned:

- **Size.** The real per-const tile spans. This is the assertion that would
  have caught the original bug.
- **Size must not depend on position.** Off-grid placement is legal in the
  engine and the editor, so a House is 2x2 wherever it sits. A future
  "simplification" that derives the span from the coordinate reintroduces the
  original bug on exactly the ~1% of real placements most likely to expose it.
- **The own-tile invariant.** unit_tile_bounds' docstring states it as a
  precondition for three downstream consumers, so it is swept over arbitrary
  fractional coordinates, not just the two parities buildings happen to use.
  Sweeping parities alone passes while the span-1 anchor is broken.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from descape import render_units
from descape.terrain_palette import (
    BLOCKER_TILE_SPANS,
    BUILDING_TILE_OFFSETS,
    BUILDING_TILE_SPANS,
    DOODAD_TILE_SPANS,
    FISH_TILE_SPANS,
    OBJECT_TILE_SPANS,
    STATIC_TILE_SPANS,
)

MAP_W = MAP_H = 64

# unit_const -> (span_x, span_y), read from empires2_x2_p1.dat via
# tools/gen_unit_render_data.py and cross-checked against
# AoE2ScenarioParser's own BuildingInfo/OtherInfo names. Hardcoded on purpose:
# a table derived from BUILDING_TILE_SPANS would just restate the data it is
# supposed to be checking.
REAL_SPANS = {
    70: ("House", (2, 2)),
    68: ("Mill", (2, 2)),
    50: ("Farm", (3, 3)),
    109: ("Town Center", (4, 4)),
    33: ("Fortress", (4, 4)),
    117: ("Stone Wall", (1, 1)),
    64: ("Gate (SW-NE)", (4, 1)),
    276: ("Wonder", (5, 5)),
    263: ("Colosseum", (8, 8)),
}


@dataclass
class Unit:
    x: float
    y: float
    unit_const: int


def bounds(x: float, y: float, unit_const: int) -> tuple[int, int, int, int]:
    result = render_units.unit_tile_bounds(Unit(x=x, y=y, unit_const=unit_const), MAP_W, MAP_H)
    assert result is not None
    return result


def span_of(x: float, y: float, unit_const: int) -> tuple[int, int]:
    x0, x1, y0, y1 = bounds(x, y, unit_const)
    return x1 - x0, y1 - y0


def is_off_parity(coord: float, span: int) -> bool:
    """An even span "expects" a tile boundary (fractional part 0.0), an odd one
    a tile centre (0.5). Sitting on the other one is legal, not corruption."""
    return round(coord - int(coord), 6) != (0.0 if span % 2 == 0 else 0.5)


# -- size ----------------------------------------------------------------


@pytest.mark.parametrize("unit_const", sorted(REAL_SPANS))
def test_buildings_span_their_real_number_of_tiles(unit_const):
    """The table the original bug got wrong: clearance_size is a HALF-span, so
    every one of these rendered one tile too large per axis while it was
    consumed as a radius about a centre tile."""
    name, expected = REAL_SPANS[unit_const]
    assert BUILDING_TILE_SPANS[unit_const] == expected, name
    # Placed at the parity its own size implies: even spans sit on a tile
    # boundary, odd spans on a tile centre.
    x = 32.0 if expected[0] % 2 == 0 else 32.5
    y = 32.0 if expected[1] % 2 == 0 else 32.5
    assert span_of(x, y, unit_const) == expected, name


def test_a_unit_with_no_footprint_entry_is_a_single_tile():
    unknown = next(uid for uid in range(1, 10_000) if uid not in BUILDING_TILE_SPANS)
    assert span_of(32.5, 32.5, unknown) == (1, 1)


# -- size must not depend on position ------------------------------------


@pytest.mark.parametrize("unit_const", sorted(REAL_SPANS))
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_span_is_the_same_on_either_coordinate_parity(unit_const, offset):
    """Off-grid placement is legal -- the corpus holds 46 span-2 and 32 span-4
    building axis values on the parity their size does not 'expect'. Those are valid
    scenarios, so size must be parity-independent.

    This is the test that fails if anyone later derives the span from the
    position (e.g. floor(x - c) .. ceil(x + c) - 1), which reintroduces the
    original bug on exactly that data.
    """
    name, expected = REAL_SPANS[unit_const]
    assert span_of(32.0 + offset, 32.0 + offset, unit_const) == expected, name


def test_an_off_parity_building_shifts_but_does_not_grow():
    """A tile grid cannot represent a half-tile offset, so an off-grid
    building quantizes to the nearer tile. It moves; it does not change size."""
    on_grid = bounds(32.0, 32.0, 70)  # House, span 2
    off_grid = bounds(32.5, 32.5, 70)
    assert on_grid == (31, 33, 31, 33)
    assert off_grid == (32, 34, 32, 34)


# -- the own-tile invariant ----------------------------------------------


@pytest.mark.parametrize("frac", [round(0.05 * i, 2) for i in range(20)])
@pytest.mark.parametrize("span", range(1, 9))
def test_the_anchor_always_keeps_the_units_own_tile_inside_the_span(frac, span):
    """unit_tile_bounds' stated precondition, relied on by _unit_iso_footprint
    (which indexes elevations[py, px]), unit_pick's stepped gate, and
    _unit_screen_bbox_iso (which indexes tile_x1 - 1).

    Swept over arbitrary fractional parts, not just 0.0 and 0.5. Buildings
    only ever sit on those two, but span-1 units are everything else on the
    map -- 15,370 distinct fractional parts across the example corpus -- and a
    parity-only sweep passes while the span-1 anchor is a whole tile off.

    Against the anchor function rather than through unit_tile_bounds, because
    the invariant is a property of the model over every span, and the real
    data has no square building at span 6 or 7 to drive it with.
    """
    coord = 32.0 + frac
    start = render_units._span_start(coord, span)
    assert start <= int(coord) < start + span, (span, frac, start)


@pytest.mark.parametrize("frac", [0.0, 0.5])
@pytest.mark.parametrize("span", sorted({s[0] for s in BUILDING_TILE_SPANS.values() if s[0] == s[1]}))
def test_the_invariant_holds_end_to_end_for_every_real_square_span(frac, span):
    """The same invariant through the public entry point, for the square spans
    real buildings actually use (1, 2, 3, 4, 5, 8)."""
    unit_const = next(uid for uid, s in BUILDING_TILE_SPANS.items() if s == (span, span))
    x = y = 32.0 + frac
    x0, x1, y0, y1 = bounds(x, y, unit_const)
    assert x0 <= int(x) < x1, (span, frac, (x0, x1))
    assert y0 <= int(y) < y1, (span, frac, (y0, y1))
    assert (x1 - x0, y1 - y0) == (span, span)


def test_asymmetric_spans_take_the_anchor_branch_per_axis():
    """A gate segment is (4, 1): its long axis uses the half-tile model and its
    short axis anchors on int(coord). Applying one rule to both axes is the
    mistake this pins."""
    assert BUILDING_TILE_SPANS[64] == (4, 1)
    x0, x1, y0, y1 = bounds(32.0, 32.9, 64)
    assert (x1 - x0, y1 - y0) == (4, 1)
    assert (y0, y1) == (32, 33)  # int(32.9), not the half-tile anchor's 33
    assert x0 <= 32 < x1


@pytest.mark.parametrize("frac", [0.0, 0.25, 0.5, 0.75, 0.76, 0.9, 0.99])
def test_a_single_tile_unit_sits_on_exactly_its_own_tile(frac):
    """Span-1 units carry arbitrary float coordinates, so their anchor is
    int(coord) and nothing else. Routing them through the half-tile model used
    for buildings moves every unit with a fractional part above 0.75 -- 5,671
    real corpus values -- which is a visible regression across the GAIA
    clutter that makes up most of a typical file.
    """
    unknown = next(uid for uid in range(1, 10_000) if uid not in BUILDING_TILE_SPANS)
    x = y = 32.0 + frac
    assert bounds(x, y, unknown) == (32, 33, 32, 33)


# -- sparse footprints (Part 2, diagonal gates) --------------------------

# The two shapes tools/gen_unit_render_data.py's building_tiles docs claim,
# hardcoded independently rather than derived from BUILDING_TILE_OFFSETS --
# a table built FROM that dict would just restate what it's checking.
_E_GATE_SHAPE = frozenset({(0, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 3)})
_N_GATE_SHAPE = frozenset({(0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0)})


def test_exactly_36_consts_are_sparse():
    assert len(BUILDING_TILE_OFFSETS) == 36


def test_every_sparse_const_has_a_4x4_bbox():
    for unit_const in BUILDING_TILE_OFFSETS:
        assert BUILDING_TILE_SPANS[unit_const] == (4, 4), unit_const


def test_every_sparse_const_is_one_of_exactly_two_shapes():
    for unit_const, offsets in BUILDING_TILE_OFFSETS.items():
        assert offsets in (_E_GATE_SHAPE, _N_GATE_SHAPE), (unit_const, sorted(offsets))


def test_the_two_shapes_are_each_used_18_times():
    e_count = sum(1 for offs in BUILDING_TILE_OFFSETS.values() if offs == _E_GATE_SHAPE)
    n_count = sum(1 for offs in BUILDING_TILE_OFFSETS.values() if offs == _N_GATE_SHAPE)
    assert (e_count, n_count) == (18, 18)


@pytest.mark.parametrize("unit_const", sorted(BUILDING_TILE_OFFSETS))
def test_the_own_tile_is_always_inside_the_sparse_occupied_set(unit_const):
    # Local bbox offset (2, 2) is the own-tile invariant unit_tile_bounds()
    # documents; the sparse occupied set must keep it too, at all four real
    # coordinate parities a building can legally sit at.
    for frac in (0.0, 0.5):
        x = y = 32.0 + frac
        tiles = render_units.unit_occupied_tiles(Unit(x=x, y=y, unit_const=unit_const), MAP_W, MAP_H)
        assert (int(x), int(y)) in tiles, (unit_const, frac)


@pytest.mark.parametrize("unit_const", sorted(BUILDING_TILE_OFFSETS))
def test_a_sparse_gate_occupies_exactly_6_of_its_16_bbox_tiles(unit_const):
    x = y = 32.0
    unit = Unit(x=x, y=y, unit_const=unit_const)
    tiles = render_units.unit_occupied_tiles(unit, MAP_W, MAP_H)
    x0, x1, y0, y1 = bounds(x, y, unit_const)
    assert len(tiles) == 6
    assert set(tiles).issubset({(tx, ty) for tx in range(x0, x1) for ty in range(y0, y1)})


@pytest.mark.parametrize("unit_const", sorted(REAL_SPANS))
def test_non_gate_buildings_stay_fully_occupied(unit_const):
    """The full rect, not a sparse subset -- every REAL_SPANS const (walls,
    House, Farm, Town Center, Wonder, Colosseum, an axis-aligned gate
    segment) is untouched by Part 2's sparsity, including the axis-aligned
    gate whose collision_size also narrows but whose real footprint is
    genuinely its whole strip (see the building_tiles generator docs)."""
    assert unit_const not in BUILDING_TILE_OFFSETS
    name, expected = REAL_SPANS[unit_const]
    x = 32.0 if expected[0] % 2 == 0 else 32.5
    y = 32.0 if expected[1] % 2 == 0 else 32.5
    unit = Unit(x=x, y=y, unit_const=unit_const)
    tiles = render_units.unit_occupied_tiles(unit, MAP_W, MAP_H)
    x0, x1, y0, y1 = bounds(x, y, unit_const)
    assert set(tiles) == {(tx, ty) for tx in range(x0, x1) for ty in range(y0, y1)}, name


def test_unit_occupies_tile_agrees_with_unit_occupied_tiles():
    for unit_const in sorted(BUILDING_TILE_OFFSETS)[:5]:
        unit = Unit(x=32.0, y=32.0, unit_const=unit_const)
        tiles = set(render_units.unit_occupied_tiles(unit, MAP_W, MAP_H))
        x0, x1, y0, y1 = bounds(32.0, 32.0, unit_const)
        for tx in range(x0, x1):
            for ty in range(y0, y1):
                assert render_units.unit_occupies_tile(unit, tx, ty) == ((tx, ty) in tiles)


# -- clamping ------------------------------------------------------------


def test_a_footprint_reaching_off_the_map_is_clamped_not_wrapped():
    x0, x1, y0, y1 = bounds(0.0, 0.0, 263)  # Colosseum, span 8, at the corner
    assert (x0, y0) == (0, 0)
    assert x0 <= 0 < x1 and y0 <= 0 < y1


def test_a_unit_whose_own_tile_is_off_the_map_has_no_bounds():
    assert render_units.unit_tile_bounds(Unit(x=-1.0, y=5.0, unit_const=70), MAP_W, MAP_H) is None
    assert render_units.unit_tile_bounds(Unit(x=5.0, y=MAP_H + 1.0, unit_const=70), MAP_W, MAP_H) is None


# -- snapped placement's anchor (GH #206) ---------------------------------


@pytest.mark.parametrize(
    ("tile", "point", "span", "expected"),
    [
        ((10, 20), (10.2, 20.3), (1, 1), (10.5, 20.5)),  # 1x1: the tile centre, as before
        ((10, 20), (10.8, 20.2), (3, 3), (10.5, 20.5)),  # odd: the tile centre, whatever the point
        ((10, 20), (10.2, 20.3), (2, 2), (10.0, 20.0)),  # even: the whole number nearest the cursor
        ((10, 20), (10.8, 20.6), (2, 2), (11.0, 21.0)),
        ((10, 20), (10.5, 20.5), (4, 4), (11.0, 21.0)),  # a tie rounds half up
        ((10, 20), (10.3, 20.7), (4, 1), (10.0, 20.5)),  # per axis: a gate takes both branches
        ((10, 20), None, (2, 2), (11.0, 21.0)),  # no point: tile + 1
        ((10, 20), None, (3, 3), (10.5, 20.5)),
        ((119, 119), (119.6, 119.9), (4, 4), (118.0, 118.0)),  # clamped to size - span/2
        ((119, 119), None, (2, 2), (119.0, 119.0)),
        ((0, 0), (0.2, 0.1), (4, 4), (2.0, 2.0)),  # and to span/2 at the low edge
        ((0, 0), (0.2, 0.1), (2, 2), (1.0, 1.0)),
    ],
)
def test_the_snapped_anchor_centres_an_even_span_on_the_cursor(tile, point, span, expected):
    """Snapped placement lands on the game's grid, an odd span at tile + 0.5
    and an even span on the whole number nearest the cursor, either clamped
    so the whole footprint stays on a 120x120 map."""
    assert render_units.snapped_anchor(tile, point, span, 120, 120) == expected


def test_the_snapped_anchors_edge_clamp_keeps_a_4x4_on_the_map():
    """Unclamped, a 4x4 hovered at w - 0.5 anchors at x = w, an off-map unit
    unit_tile_bounds drops; clamped, its four tiles end on the map's last."""
    assert BUILDING_TILE_SPANS[82] == (4, 4)
    x, y = render_units.snapped_anchor((119, 119), (119.6, 119.9), (4, 4), 120, 120)
    assert render_units.unit_tile_bounds(Unit(x=x, y=y, unit_const=82), 120, 120) == (116, 120, 116, 120)
    assert render_units.unit_tile_bounds(Unit(x=120.0, y=120.0, unit_const=82), 120, 120) is None
    x, y = render_units.snapped_anchor((0, 0), (0.2, 0.1), (4, 4), 120, 120)
    assert render_units.unit_tile_bounds(Unit(x=x, y=y, unit_const=82), 120, 120) == (0, 4, 0, 4)


@pytest.mark.parametrize(
    ("tile", "point", "span", "expected"),
    [
        ((0, 0), None, (3, 3), (1.5, 1.5)),  # a Barracks on the corner tile, not (0.5, 0.5)
        ((0, 0), (0.3, 0.7), (3, 3), (1.5, 1.5)),
        ((119, 119), None, (3, 3), (118.5, 118.5)),
        ((1, 1), None, (5, 5), (2.5, 2.5)),  # a Wonder one tile in still overhangs unclamped
        ((118, 0), None, (5, 5), (117.5, 2.5)),
        ((0, 0), None, (1, 1), (0.5, 0.5)),  # span 1 never moves
        ((119, 119), (119.99, 119.99), (1, 1), (119.5, 119.5)),
        ((0, 0), None, (4, 1), (2.0, 0.5)),  # only the even axis clamps on a 4x1 gate
        ((119, 119), None, (1, 4), (119.5, 118.0)),
    ],
)
def test_the_snapped_anchor_clamps_an_odd_span_onto_the_map(tile, point, span, expected):
    """GH #152: an odd span's tile + 0.5 is clamped to [span/2, size - span/2]
    like an even one's, so an edge-tile 3x3 or 5x5 lands wholly on the map."""
    assert render_units.snapped_anchor(tile, point, span, 120, 120) == expected


# -- against real placement data -----------------------------------------


# Stays corpus: the test map's anchors come from the app's own span_anchor, not the game.
@pytest.mark.corpus
def test_real_buildings_span_their_real_footprints(scenario_path):
    """The synthetic checks above all place units by hand. This one takes the
    placements the game itself wrote, so the fix is proven against real data
    including the legally off-grid buildings that motivated the anchor rule."""
    from descape.scenario_io import load_map_and_units

    scenario = load_map_and_units(str(scenario_path))
    width = scenario.map_manager.map_width
    height = scenario.map_manager.map_height

    seen = 0
    off_parity = 0
    for player_units in scenario.unit_manager.units:
        for unit in player_units:
            expected = REAL_SPANS.get(unit.unit_const)
            if expected is None:
                continue
            name, span = expected
            result = render_units.unit_tile_bounds(unit, width, height)
            if result is None:
                continue
            x0, x1, y0, y1 = result
            # Only assert the full span where the map hasn't clamped it.
            if x0 > 0 and x1 < width and y0 > 0 and y1 < height:
                assert (x1 - x0, y1 - y0) == span, f"{name} at ({unit.x}, {unit.y})"
                seen += 1
            assert x0 <= int(unit.x) < x1, f"{name} at ({unit.x}, {unit.y})"
            assert y0 <= int(unit.y) < y1, f"{name} at ({unit.x}, {unit.y})"
            off_parity += sum(is_off_parity(axis, s) for axis, s in ((unit.x, span[0]), (unit.y, span[1])))

    if seen == 0:
        pytest.skip(f"{scenario_path.name} has none of the buildings in REAL_SPANS")
    print(f"\n{scenario_path.name}: {seen} known buildings, {off_parity} off-parity axis values")


@pytest.mark.corpus
def test_the_corpus_actually_exercises_off_grid_placement(corpus_files):
    """Guards the guard. The off-grid case is the whole reason size is derived
    from clearance rather than position, and the test above asserts it only if
    the corpus contains such placements at all -- otherwise it passes without
    ever exercising the decision it exists to protect.

    Measured over the full 20-file corpus: 310 of 27,320 building axis values
    are off-parity (1.1%), concentrated in span 2 (46) and span 4 (32).
    """
    from descape.scenario_io import load_map_and_units

    off_parity = 0
    for path in corpus_files:
        scenario = load_map_and_units(str(path))
        for player_units in scenario.unit_manager.units:
            for unit in player_units:
                span = BUILDING_TILE_SPANS.get(unit.unit_const)
                if span is None:
                    continue
                off_parity += sum(is_off_parity(axis, s) for axis, s in ((unit.x, span[0]), (unit.y, span[1])))

    assert off_parity > 0, (
        "no off-parity building placement in this corpus -- "
        "test_real_buildings_span_their_real_footprints is not covering the off-grid case"
    )


@pytest.mark.corpus
def test_no_corpus_building_or_cliff_has_a_non_half_coordinate(corpus_files):
    """Counts span > 1 axis values that are not a multiple of 0.5, per table.
    Those are exactly the values whose owned tiles change if _span_start stops
    working in half-tiles (TASK-193), so free building placement rests on it.
    Buildings and cliffs must have none; blockers and doodads are only
    reported (24 of 205 corpus doodads are free-placed, TASK-134)."""
    from descape.scenario_io import load_map_and_units

    tables = {
        "buildings": BUILDING_TILE_SPANS,
        "cliffs": OBJECT_TILE_SPANS,
        "blockers": BLOCKER_TILE_SPANS,
        "doodads": DOODAD_TILE_SPANS,
        "statics": STATIC_TILE_SPANS,
    }
    counts = dict.fromkeys(tables, 0)
    totals = dict.fromkeys(tables, 0)
    for path in corpus_files:
        scenario = load_map_and_units(str(path))
        for player_units in scenario.unit_manager.units:
            for unit in player_units:
                for name, table in tables.items():
                    span = table.get(unit.unit_const)
                    if span is None:
                        continue
                    for coord, s in ((unit.x, span[0]), (unit.y, span[1])):
                        if s > 1:
                            totals[name] += 1
                            counts[name] += (coord * 2) != int(coord * 2)

    print("\nnon-half span>1 axis values: " + ", ".join(f"{n} {counts[n]}/{totals[n]}" for n in tables))
    assert totals["buildings"] > 0 and totals["cliffs"] > 0, totals
    assert counts["buildings"] == 0
    assert counts["cliffs"] == 0


# -- cliffs (2026-09-05 cliffs plan, Track A4) ---------------------------

# The four distinct shapes the Default family's nine pieces take, with the
# sub-tile coordinate parity each one's span implies. Hardcoded from the .dat's
# `collision_size` for the same reason REAL_SPANS above is: a table derived
# from OBJECT_TILE_SPANS would restate the data it is meant to check.
#
# Suffixes 04/05, 06/07 and 08/09 pair up -- same span, different face
# direction -- which is why only one of each pair is listed.
REAL_CLIFF_SPANS = {
    264: ("Cliff (Default) 01", (3, 3)),
    265: ("Cliff (Default) 02", (1, 3)),
    266: ("Cliff (Default) 03", (3, 1)),
    267: ("Cliff (Default) 04", (2, 3)),
    269: ("Cliff (Default) 06", (3, 2)),
    271: ("Cliff (Default) 08", (2, 2)),
}


@pytest.mark.parametrize("unit_const", sorted(REAL_CLIFF_SPANS))
def test_cliffs_span_their_real_number_of_tiles(unit_const):
    """Cliffs are not buildings (`unit.building is None`, type 10), so they got
    no BUILDING_TILE_SPANS entry and fell back to (1, 1) -- which made
    _span_start re-snap their already-exact coordinate to int(x) + 0.5."""
    name, expected = REAL_CLIFF_SPANS[unit_const]
    assert unit_const not in BUILDING_TILE_SPANS, f"{name} must stay out of the is-a-building test"
    assert OBJECT_TILE_SPANS[unit_const] == expected, name
    x = 32.0 if expected[0] % 2 == 0 else 32.5
    y = 32.0 if expected[1] % 2 == 0 else 32.5
    assert span_of(x, y, unit_const) == expected, name


@pytest.mark.parametrize(
    ("unit_const", "x", "y", "expected_centre"),
    [
        (264, 103.5, 61.5, (103.5, 61.5)),  # 3x3, already correct before the fix
        (267, 124.0, 98.5, (124.0, 98.5)),  # 2x3, was (124.5, 98.5)
        (269, 100.5, 26.0, (100.5, 26.0)),  # 3x2, was (100.5, 26.5)
        (271, 124.0, 98.0, (124.0, 98.0)),  # 2x2, was (124.5, 98.5)
    ],
)
def test_a_cliffs_footprint_centre_lands_on_its_own_coordinate(unit_const, x, y, expected_centre):
    """The half-tile displacement, in the exact terms the sprite path uses it:
    every cliff SLD frame's hotspot is the (200, 200) centre of its 400x400
    canvas, so the art is authored around the unit's true (x, y) and any
    footprint-centre error moves the sprite one-for-one.

    That is what made a cliff RUN visibly fail to join up: neighbouring nodes
    of different pieces were displaced in different directions.

    The three failing rows are real corpus placements, and each expects the
    coordinate back unchanged -- the fix is that the renderer stops moving it.
    """
    # A 200-tile map, because these are real corpus coordinates and MAP_W is 64.
    unit = Unit(x=x, y=y, unit_const=unit_const)
    result = render_units.unit_tile_bounds(unit, 200, 200)
    assert result is not None
    x0, x1, y0, y1 = result
    assert (x0 + (x1 - x0) / 2, y0 + (y1 - y0) / 2) == expected_centre


@pytest.mark.parametrize("frac", [0.0, 0.5])
def test_a_cliffs_own_tile_stays_inside_its_bounds(frac):
    """unit_tile_bounds' downstream precondition, re-checked for the even spans
    cliffs introduce to non-buildings -- _unit_iso_footprint reads
    elevations[int(y), int(x)] for the whole slab, so an anchor that excluded
    the own tile would index outside it."""
    for unit_const in sorted(REAL_CLIFF_SPANS):
        x0, x1, y0, y1 = bounds(32.0 + frac, 32.0 + frac, unit_const)
        assert x0 <= int(32.0 + frac) < x1
        assert y0 <= int(32.0 + frac) < y1


# -- blockers (GH #121) ---------------------------------------------------

# Hardcoded from the .dat's `collision_size` (0.5, 1.5) / (1.5, 0.5), doubled.
# Class 14 like every free-placed decoration, so neither table above has them.
REAL_BLOCKER_SPANS = {
    2423: ("Blocker 1x3", (1, 3)),
    2424: ("Blocker 3x1", (3, 1)),
    2429: ("Buildable Blocker 1x3", (1, 3)),
    2430: ("Buildable Blocker 3x1", (3, 1)),
}


@pytest.mark.parametrize("unit_const", sorted(REAL_BLOCKER_SPANS))
def test_blockers_span_their_real_number_of_tiles(unit_const):
    """A 1x3 blocker read as 1x1, so its marker, pick, outline and occupied
    tiles all covered the centre tile of a three-tile barrier."""
    name, expected = REAL_BLOCKER_SPANS[unit_const]
    assert unit_const not in BUILDING_TILE_SPANS, f"{name} must stay out of the is-a-building test"
    assert unit_const not in OBJECT_TILE_SPANS, f"{name} must stay out of the 96-const cliff table"
    assert span_of(32.5, 32.5, unit_const) == expected, name


def test_the_blocker_span_table_is_exactly_the_allowlist():
    """Its own JSON key, never more object_spans rows (the cliff table below is
    pinned to the 96 cliffs) and never a class-wide rule."""
    from descape import terrain_palette

    table = terrain_palette.BLOCKER_TILE_SPANS
    assert table == {c: span for c, (_name, span) in REAL_BLOCKER_SPANS.items()}


def test_a_1x3_blocker_occupies_three_tiles_centred_on_its_own():
    """Every corpus blocker sits at x.5/y.5, so an odd span centres on the
    placed tile: no placement or coordinate changes with the span."""
    unit = Unit(x=3.5, y=9.5, unit_const=2423)
    assert set(render_units.unit_occupied_tiles(unit, MAP_W, MAP_H)) == {(3, 8), (3, 9), (3, 10)}
    unit = Unit(x=3.5, y=9.5, unit_const=2424)
    assert set(render_units.unit_occupied_tiles(unit, MAP_W, MAP_H)) == {(2, 9), (3, 9), (4, 9)}


# -- deep-water fish (GH #178) --------------------------------------------

# Hardcoded from the .dat's `outline_size` (1.0, or 1.5 for the Whale), doubled:
# the in-game selection box. Shore Fish 69, Box Turtles 1141 and Oysters 2170
# are 0.5, which is 1x1 already, so they stay off the list.
REAL_FISH_SPANS = {
    53: ("Perch", (2, 2)),
    61: ("Dolphin", (2, 2)),
    450: ("Marlin", (2, 2)),
    451: ("DOLP2, hidden", (2, 2)),
    452: ("DOLP3, hidden", (2, 2)),
    454: ("DOLP5, hidden", (2, 2)),
    455: ("Dorado", (2, 2)),
    456: ("Salmon", (2, 2)),
    457: ("Tuna", (2, 2)),
    458: ("Snapper", (2, 2)),
    459: ("FISH5, hidden", (2, 2)),
    460: ("WHAL1, hidden", (2, 2)),
    461: ("WHAL2, hidden", (2, 2)),
    2625: ("Whale", (3, 3)),
}


@pytest.mark.parametrize("unit_const", sorted(REAL_FISH_SPANS))
def test_deep_fish_span_their_in_game_selection_box(unit_const):
    """Every fish read as 1x1, where the in-game editor outlines about 2x2."""
    name, expected = REAL_FISH_SPANS[unit_const]
    assert unit_const not in BUILDING_TILE_SPANS, f"{name} must stay out of the is-a-building test"
    assert unit_const not in OBJECT_TILE_SPANS, f"{name} must stay out of the 96-const cliff table"
    assert span_of(32.0, 32.0, unit_const) == expected, name


def test_the_fish_span_table_is_exactly_the_allowlist():
    from descape import terrain_palette

    table = terrain_palette.FISH_TILE_SPANS
    assert table == {c: span for c, (_name, span) in REAL_FISH_SPANS.items()}
    for small in (69, 1141, 2170):
        assert span_of(32.5, 32.5, small) == (1, 1), small


def test_a_dorado_on_a_whole_coordinate_centres_its_2x2_on_that_point():
    """Where 1028/1049 corpus deep fish sit: an even span centres on a tile corner."""
    x0, x1, y0, y1 = bounds(10.0, 12.0, 455)
    assert (x0, x1, y0, y1) == (9, 11, 11, 13)
    assert render_units.unit_paint_offset(Unit(x=10.0, y=12.0, unit_const=455)) == (0.0, 0.0)


@pytest.mark.parametrize("frac", [0.0, 0.13, 0.5, 0.77, 0.99])
def test_a_fishs_own_tile_stays_inside_its_bounds_at_any_coordinate(frac):
    """21 corpus fish sit off the half-tile grid, unlike every building."""
    for unit_const in sorted(REAL_FISH_SPANS):
        x0, x1, y0, y1 = bounds(32.0 + frac, 20.0 + frac, unit_const)
        assert x0 <= 32 < x1 and y0 <= 20 < y1, (unit_const, frac)


# -- class-14 doodads (TASK-134) ----------------------------------------------

# Hardcoded from the .dat's `collision_size`, doubled (outline_size agrees on
# all 46; the generator refuses when it stops). Names are the .dat's own.
REAL_DOODAD_SPANS = {
    310: ("MNTN1", (6, 6)),
    311: ("MNTN2", (6, 6)),
    744: ("MNTN3", (6, 6)),
    745: ("MNTN4", (6, 6)),
    758: ("BBURNED", (3, 3)),
    856: ("RUINS", (2, 2)),
    1041: ("MNTN5", (6, 6)),
    1042: ("MNTN6", (6, 6)),
    1043: ("MNTN7", (6, 6)),
    1044: ("MNTN8", (6, 6)),
    1045: ("MNTN9", (6, 6)),
    1046: ("MNTN10", (6, 6)),
    1047: ("MNTN11", (6, 6)),
    1050: ("ROCKF3", (3, 3)),
    1092: ("STELAEA", (2, 2)),
    1148: ("ROCKB1", (2, 2)),
    1171: ("BSTATUE1", (2, 2)),
    1172: ("BSTATUE2", (3, 3)),
    1176: ("TROWUG", (3, 3)),
    1191: ("STUPAA", (2, 2)),
    1201: ("PAGODA1", (2, 2)),
    1202: ("PAGODA2", (2, 2)),
    1563: ("PAGODA1", (3, 3)),
    1566: ("RUINS", (3, 3)),
    1646: ("MRKT", (4, 4)),
    1778: ("REKHADEUL", (2, 2)),
    1836: ("Chapel", (2, 2)),
    1837: ("CastleRuins", (4, 4)),
    1838: ("ChurchRuins", (3, 3)),
    1979: ("STONEHENGE", (5, 5)),
    2005: ("PAGODA4", (3, 3)),
    2006: ("PAGODA5", (2, 2)),
    2008: ("ROCKPILLAR", (2, 2)),
    2023: ("BBURNEDB", (3, 3)),
    2035: ("BBURNEDE", (3, 3)),
    2082: ("PandaRock", (2, 2)),
    2351: ("Tholos Shrine", (2, 2)),
    2457: ("Beached Whale", (2, 2)),
    2504: ("Burned Building Achaemenid", (3, 3)),
    2505: ("Burned Building Greek", (3, 3)),
    2508: ("Burned Building Thracian", (3, 3)),
    2509: ("Burned Building Puru", (3, 3)),
    2530: ("Theatre", (5, 5)),
    2585: ("HowlerMonkey", (2, 2)),
    2606: ("BBURNEDB", (3, 3)),
    2744: ("BBURNEDD", (3, 3)),
}
_MNTN3 = 744


def test_the_doodad_span_table_is_exactly_the_46_consts():
    """A .dat class rule, so a game update that moves the set fails here."""
    assert len(REAL_DOODAD_SPANS) == 46
    table = DOODAD_TILE_SPANS
    assert table == {c: span for c, (_name, span) in REAL_DOODAD_SPANS.items()}
    for other in (BUILDING_TILE_SPANS, OBJECT_TILE_SPANS, BLOCKER_TILE_SPANS, FISH_TILE_SPANS, STATIC_TILE_SPANS):
        assert not DOODAD_TILE_SPANS.keys() & other.keys()


@pytest.mark.parametrize("unit_const", sorted(REAL_DOODAD_SPANS))
def test_doodads_span_their_collision_box(unit_const):
    name, expected = REAL_DOODAD_SPANS[unit_const]
    x = 32.0 if expected[0] % 2 == 0 else 32.5
    y = 32.0 if expected[1] % 2 == 0 else 32.5
    assert span_of(x, y, unit_const) == expected, name


@pytest.mark.parametrize("unit_const", [1358, 1413])
def test_big_outline_decorations_without_a_collision_box_stay_one_tile(unit_const):
    """Grass Green 1358 (outline 0.75) and Barracks Age2 Rubble 1413 (outline
    1.5) have collision 0: the free-placed eye candy the old class-34 scoping
    protected."""
    assert unit_const not in DOODAD_TILE_SPANS
    assert span_of(32.3, 32.7, unit_const) == (1, 1)


def test_a_mountain_on_a_whole_coordinate_covers_6x6_centred_on_it():
    assert bounds(20.0, 20.0, _MNTN3) == (17, 23, 17, 23)
    assert render_units.unit_paint_offset(Unit(x=20.0, y=20.0, unit_const=_MNTN3)) == (0.0, 0.0)


@pytest.mark.parametrize("frac", [0.0, 0.13, 0.5, 0.77, 0.99])
def test_a_doodads_own_tile_stays_inside_its_bounds_at_any_coordinate(frac):
    """24 corpus doodads are free-placed, unlike every building."""
    for unit_const in sorted(REAL_DOODAD_SPANS):
        x0, x1, y0, y1 = bounds(32.0 + frac, 20.0 + frac, unit_const)
        assert x0 <= 32 < x1 and y0 <= 20 < y1, (unit_const, frac)


@pytest.mark.corpus
def test_every_half_grid_doodad_placement_is_on_its_spans_parity(corpus_files):
    """The evidence the collision span is the right size: 181 of 205 corpus
    placements sit on the half-tile grid, all on their span's parity (an even
    span on .0, an odd one on .5). The free-placed rest is not judged."""
    from descape.scenario_io import load_map_and_units

    on_grid, wrong = 0, []
    for path in corpus_files:
        scenario = load_map_and_units(str(path))
        for player_units in scenario.unit_manager.units:
            for unit in player_units:
                span = DOODAD_TILE_SPANS.get(unit.unit_const)
                if span is None or not ((unit.x * 2).is_integer() and (unit.y * 2).is_integer()):
                    continue
                on_grid += 1
                if is_off_parity(unit.x, span[0]) or is_off_parity(unit.y, span[1]):
                    wrong.append((path.name, unit.unit_const, unit.x, unit.y))
    assert on_grid > 0
    assert wrong == []


# -- other static objects (TASK-277) ------------------------------------------

# Hardcoded from the .dat's `outline_size`, doubled (build 26249352). Names are the .dat's own.
REAL_STATIC_SPANS = {
    112: ("FLARE", (2, 2)),
    194: ("TREBU_D", (3, 3)),
    201: ("FLR_R", (2, 2)),
    274: ("FLARE2", (2, 2)),
    332: ("FLARE3", (4, 4)),
    697: ("FLARE4", (2, 2)),
    1402: ("Barracks DARK (Rubble)", (3, 3)),
    1408: ("TownCenter DARK (Rubble)", (4, 4)),
    2352: ("Antiquity Transport Shipwreck", (2, 2)),
    2353: ("Leviathan Shipwreck", (4, 4)),
    2354: ("Galley Shipwreck", (2, 2)),
    2355: ("Catapult Shipwreck", (3, 3)),
    2476: ("Macedonian Command Post (Rubble)", (3, 3)),
}

_SPAN_TABLES = {
    "buildings": BUILDING_TILE_SPANS,
    "cliffs": OBJECT_TILE_SPANS,
    "blockers": BLOCKER_TILE_SPANS,
    "fish": FISH_TILE_SPANS,
    "doodads": DOODAD_TILE_SPANS,
    "statics": STATIC_TILE_SPANS,
}


def test_the_static_span_table_is_exactly_the_13_consts():
    """A .dat type rule, so a game update that moves the set fails here."""
    assert len(REAL_STATIC_SPANS) == 13
    table = STATIC_TILE_SPANS
    assert table == {c: span for c, (_name, span) in REAL_STATIC_SPANS.items()}


def test_no_const_is_in_two_span_tables():
    """tile_span() reads the tables in order, so an overlap would hide a row.
    Whale 2625 (class 63, type 30) is the one the static rule would also catch."""
    names = list(_SPAN_TABLES)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not _SPAN_TABLES[a].keys() & _SPAN_TABLES[b].keys(), (a, b)
    assert 2625 in FISH_TILE_SPANS and 2625 not in STATIC_TILE_SPANS


@pytest.mark.parametrize("unit_const", sorted(REAL_STATIC_SPANS))
def test_statics_span_their_outline(unit_const):
    name, expected = REAL_STATIC_SPANS[unit_const]
    x = 32.0 if expected[0] % 2 == 0 else 32.5
    y = 32.0 if expected[1] % 2 == 0 else 32.5
    assert span_of(x, y, unit_const) == expected, name


@pytest.mark.parametrize("frac", [0.0, 0.13, 0.5, 0.77, 0.99])
def test_a_statics_own_tile_stays_inside_its_bounds_at_any_coordinate(frac):
    for unit_const in sorted(REAL_STATIC_SPANS):
        x0, x1, y0, y1 = bounds(32.0 + frac, 20.0 + frac, unit_const)
        assert x0 <= 32 < x1 and y0 <= 20 < y1, (unit_const, frac)


@pytest.mark.parametrize(
    "unit_const",
    [
        548,  # Siege Ram: outline 0.8 rounds up to 2x2, but every corpus ram sits on a tile centre
        1258,  # Capped Ram
        1704,  # Hussite Wagon
        2319,  # The Aeginetan, a ship
        1973,  # NESSIE
        261,  # PILE8, hidden
        1413,  # Barracks Age2 Rubble, class 14 outline-only
        1358,  # Grass Green
    ],
)
def test_mobile_units_and_outline_only_decorations_stay_one_tile(unit_const):
    """TASK-277 decision 2: no mobile unit gets a span; class 14's outline-only consts neither."""
    assert all(unit_const not in table for table in _SPAN_TABLES.values())
    assert span_of(32.5, 32.5, unit_const) == (1, 1)


def test_a_leviathan_wreck_on_a_whole_coordinate_covers_4x4_centred_on_it():
    assert bounds(20.0, 20.0, 2353) == (18, 22, 18, 22)


def _dat_units():
    from descape import asset_source

    install = asset_source.get_install_path()
    if install is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH to one")
    pytest.importorskip("genieutils")
    from genieutils.datfile import DatFile

    dat = install / "resources" / "_common" / "dat" / "empires2_x2_p1.dat"
    if not dat.is_file():
        pytest.skip(f"no .dat at {dat}")
    return DatFile.parse(str(dat)).civs[0].units


@pytest.mark.corpus
def test_the_fish_and_static_tables_cover_what_the_install_dat_says():
    """The loud check for a .dat update, since the generator refuses nothing
    here (data mods run it). Written from the rule, not from the generator."""
    def span(x, y):
        return [max(1, round(2 * x)), max(1, round(2 * y))]

    fish, statics = set(), set()
    for const, unit in enumerate(_dat_units()):
        if unit is None or unit.building is not None:
            continue
        if span(unit.outline_size_x, unit.outline_size_y) == [1, 1]:
            continue
        if unit.class_ == 5:
            fish.add(const)
        elif unit.type in (10, 20, 30) and unit.class_ not in (14, 34) and const not in BLOCKER_TILE_SPANS:
            statics.add(const)
    statics -= FISH_TILE_SPANS.keys()  # the class-63 Whale
    assert fish <= FISH_TILE_SPANS.keys(), sorted(fish - FISH_TILE_SPANS.keys())
    assert statics == STATIC_TILE_SPANS.keys(), (
        sorted(statics - STATIC_TILE_SPANS.keys()), sorted(STATIC_TILE_SPANS.keys() - statics)
    )


def test_the_cliff_span_table_and_the_cliff_variant_set_cover_the_same_consts():
    """Both are the .dat's `class_ == 34`, reached two different ways:
    OBJECT_TILE_SPANS is generated from it, unit_sprites._CLIFF_VARIANT_CONSTS
    is hand-written ranges. A const in one and not the other is a real
    disagreement -- and it is exactly how the six-const CLF01..CLF08 partial
    family (1339-1346), which the plan's own ranges missed, gets caught.
    """
    from descape import unit_sprites

    assert set(OBJECT_TILE_SPANS) == set(unit_sprites._CLIFF_VARIANT_CONSTS)
    assert len(OBJECT_TILE_SPANS) == 96
