"""Selection handles' Qt-free rules (TASK-255): group_spread's box drag and
spread plan, selection_handles' size thresholds, knob clamp and quarter
snap, and BlockerGrid.add_at(), which the spread's pile-up check relies on.

The claims: a spread moves only x and y, keeps a building on its own
footprint lattice (an off-parity one keeps its half-tile offset) and every
member inside the released box, a buildings-only group's result box is the
released box exactly, the box never shrinks below its widest member, and a
wall, gate or cliff refuses the whole spread.
"""

from __future__ import annotations

import pytest

from descape import group_spread, placement_rules, render_units, selection_handles, unit_kind
from descape.group_spread import SpreadMember, min_extent, plan_spread, spread_rect
from descape.scatter_dialog import units_region
from testkit.fakes import FakeScenario, SyntheticTile, SyntheticUnit

VILLAGER = 83
ARCHER = 4
HOUSE = 70  # 2x2
CASTLE = 82  # 4x4
GATE = 64  # 4x1
WALL = 117


class _At:
    """What units_region() reads of a planned position."""

    def __init__(self, unit_const, x, y):
        self.unit_const, self.x, self.y = unit_const, x, y


def _box(members, plan):
    return units_region(
        [_At(m.unit_const, x, y) for m, (_k, x, y) in zip(members, plan.positions, strict=True)], 240, 240
    )


def _house(key, tx, ty, off: float = 0.0):
    x, y = render_units.span_anchor(tx, ty, 2, 2)
    return SpreadMember(key, HOUSE, x + off, y)


def test_the_unchanged_box_moves_nobody():
    members = [_house(0, 10, 10), SpreadMember(1, VILLAGER, 13.3, 11.7), _house(2, 12, 14, off=0.5)]
    rect = units_region([_At(m.unit_const, m.x, m.y) for m in members], 240, 240)
    plan = plan_spread(members, rect, rect)
    assert plan.refusal is None
    assert [(x, y) for _k, x, y in plan.positions] == [(m.x, m.y) for m in members]


def test_a_double_width_spread_keeps_lattices_scales_units_and_leaves_y():
    members = [
        _house(0, 10, 10),
        _house(1, 14, 12, off=0.5),  # off parity: stands half a tile off its lattice
        SpreadMember(2, VILLAGER, 12.25, 11.5),
        SpreadMember(3, ARCHER, 17.9, 13.0),
    ]
    old = (10, 10, 18, 14)
    new = (10, 10, 26, 14)
    plan = plan_spread(members, old, new)
    assert plan.refusal is None
    by_key = {k: (x, y) for k, x, y in plan.positions}
    for m in members:
        assert by_key[m.key][1] == m.y
    for key in (0, 1):
        x = by_key[key][0]
        offset = members[key].x - (render_units._span_start(members[key].x, 2) + 1)
        assert x - (render_units._span_start(x, 2) + 1) == offset
        assert new[0] <= render_units._span_start(x, 2) <= new[2] - 2
    assert by_key[2][0] == pytest.approx(10 + (12.25 - 10) * 2)
    assert new[0] <= by_key[3][0] < new[2]


@pytest.mark.parametrize("new", [(4, 6, 30, 22), (9, 9, 19, 17)])
def test_a_buildings_only_group_lands_exactly_on_the_released_box(new):
    members = [_house(0, 10, 10), _house(1, 15, 11), SpreadMember(2, CASTLE, *render_units.span_anchor(11, 13, 4, 4))]
    old = (10, 10, 17, 17)
    assert _box(members, plan_spread(members, old, old)) == old
    assert _box(members, plan_spread(members, old, new)) == new


def test_a_half_tile_tie_snaps_up_on_both_sides():
    # Low corners [10, 14] onto [10, 12]: corner 11 lands on 10.5 and snaps to 11, never half to even's 10.
    members = [_house(0, 10, 10), _house(1, 11, 10), _house(2, 14, 10)]
    plan = plan_spread(members, (10, 10, 16, 12), (10, 10, 14, 12))
    assert [render_units._span_start(x, 2) for _k, x, _y in plan.positions] == [10, 11, 12]
    # Contracting from the other side: corner 21 lands on 22.5 and snaps to 23 (half to even gives 22).
    members = [_house(0, 20, 10), _house(1, 21, 10), _house(2, 24, 10)]
    plan = plan_spread(members, (20, 10, 26, 12), (22, 10, 26, 12))
    assert [render_units._span_start(x, 2) for _k, x, _y in plan.positions] == [22, 23, 24]


def test_a_contraction_to_the_minimum_keeps_every_member_inside():
    members = [_house(0, 10, 10), SpreadMember(1, CASTLE, *render_units.span_anchor(20, 10, 4, 4)), SpreadMember(2, VILLAGER, 30.5, 13.5)]
    old = (10, 10, 31, 14)
    w, h = min_extent(members)
    assert (w, h) == (4, 4)
    new = (10, 10, 10 + w, 10 + h)
    box = _box(members, plan_spread(members, old, new))
    assert new[0] <= box[0] and new[1] <= box[1] and box[2] <= new[2] and box[3] <= new[3]


def test_a_member_spanning_the_whole_axis_keeps_its_offset_from_the_centre():
    castle = SpreadMember(0, CASTLE, *render_units.span_anchor(10, 10, 4, 4))
    villager = SpreadMember(1, VILLAGER, 11.5, 15.5)
    plan = plan_spread([castle, villager], (10, 10, 14, 16), (10, 10, 18, 16))
    assert plan.positions[0][1] == castle.x + 2  # o_len == span: centred in the new box, no division by zero
    plan = plan_spread([castle, villager], (10, 10, 14, 16), (8, 10, 16, 16))
    assert plan.positions[0][1] == castle.x + 0  # centred box, centred castle


def test_any_clipped_finds_a_footprint_past_any_map_edge():
    inside = SpreadMember(0, CASTLE, *render_units.span_anchor(16, 16, 4, 4))
    assert not group_spread.any_clipped([inside], 20, 20)
    for tx, ty in ((-1, 5), (5, -1), (17, 5), (5, 17)):
        assert group_spread.any_clipped([inside, SpreadMember(1, CASTLE, *render_units.span_anchor(tx, ty, 4, 4))], 20, 20), (tx, ty)


@pytest.mark.parametrize("const", [WALL, GATE, min(unit_kind.cliff_consts())])
def test_a_wall_gate_or_cliff_refuses_the_whole_spread(const):
    members = [_house(0, 10, 10), SpreadMember(1, const, 14.5, 10.5)]
    plan = plan_spread(members, (10, 10, 18, 12), (10, 10, 24, 12))
    assert plan.refusal == group_spread.REFUSED_FAMILY
    assert plan.positions == ()


def test_spread_rect_stops_at_the_minimum_never_crosses_and_clamps_to_the_map():
    rect = (10, 10, 20, 16)
    assert spread_rect(rect, "e", -50, 0, (4, 2), 100, 100) == (10, 10, 14, 16)
    assert spread_rect(rect, "w", 50, 0, (4, 2), 100, 100) == (16, 10, 20, 16)
    assert spread_rect(rect, "n", 0, 9, (4, 2), 100, 100) == (10, 14, 20, 16)
    assert spread_rect(rect, "e", 500, 0, (4, 2), 100, 100) == (10, 10, 100, 16)
    assert spread_rect(rect, "nw", -50, -50, (4, 2), 100, 100) == (0, 0, 20, 16)
    assert spread_rect(rect, "se", 3, 2, (4, 2), 100, 100) == (10, 10, 23, 18)


def test_add_at_answers_as_a_grid_built_with_the_unit_standing_there():
    tiles = [SyntheticTile(x, y, 0, 0) for y in range(24) for x in range(24)]
    house = SyntheticUnit(5.0, 5.0, HOUSE)
    scenario = FakeScenario(24, 24, tiles, [[], [SyntheticUnit(15.0, 15.0, HOUSE), house]])
    grid = placement_rules.BlockerGrid(scenario, exclude=[house])
    grid.add_at(1, house, 10.0, 10.0)
    moved = SyntheticUnit(10.0, 10.0, HOUSE)
    fresh = placement_rules.BlockerGrid(FakeScenario(24, 24, tiles, [[], [SyntheticUnit(15.0, 15.0, HOUSE), moved]]))
    for x, y in [(10.0, 10.0), (11.0, 10.0), (5.0, 5.0), (15.0, 16.0), (12.0, 12.0)]:
        got, want = grid.blocker(HOUSE, x, y), fresh.blocker(HOUSE, x, y)
        assert (got is None) == (want is None), (x, y)
        if got is not None:
            assert got[0] == want[0]


def test_handles_thin_out_then_hide_as_the_rect_shrinks_on_screen():
    big, mid, tiny = 200.0, selection_handles.CORNERS_ONLY_PX - 1, selection_handles.HIDE_PX - 1
    assert set(selection_handles.shown_zones(big, big, True)) == {"nw", "ne", "se", "sw", "n", "e", "s", "w"}
    assert selection_handles.shown_zones(big, mid, True) == selection_handles.CORNERS
    assert selection_handles.shown_zones(tiny, big, True) == ()
    assert selection_handles.shown_zones(big, big, False) == ()


def test_the_knob_sits_above_the_top_centre_and_is_clamped_into_the_viewport():
    gap, margin = selection_handles.KNOB_GAP_PX, selection_handles.KNOB_MARGIN_PX
    assert selection_handles.knob_point((100, 200, 300, 400), (800, 600)) == (200, 200 - gap)
    # Taller than the view: clamped to the top margin.
    assert selection_handles.knob_point((100, -500, 300, 900), (800, 600)) == (200, margin)
    # Off to the right with a sliver on screen: clamped to the right margin.
    assert selection_handles.knob_point((790, 200, 1500, 400), (800, 600))[0] == 800 - margin
    assert selection_handles.knob_point((900, 200, 1500, 400), (800, 600)) is None


@pytest.mark.parametrize(
    ("start", "end", "quarter"),
    [(-90, -90, 0), (-90, -50, 0), (-90, -40, 1), (-90, 0, 1), (-90, 90, 2), (-90, 180, 3), (-90, -180, 3),
     (170, -100, 1), (-90, -140, 3)],
)
def test_the_knob_snaps_to_clockwise_quarter_turns(start, end, quarter):
    assert selection_handles.quarter_turns(start, end) == quarter


def test_a_region_resize_may_cross_the_opposite_side():
    assert selection_handles.resized_rect((10, 10, 15, 13), "e", 3, 0, 100, 100) == (10, 10, 18, 13)
    assert selection_handles.resized_rect((10, 10, 15, 13), "e", -8, 0, 100, 100) == (6, 10, 11, 13)
    assert selection_handles.resized_rect((10, 10, 15, 13), "nw", -20, -20, 100, 100) == (0, 0, 15, 13)
