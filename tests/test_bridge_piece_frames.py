"""bridge_piece_frames' measured table of DE bridge piece frames (TASK-705, TASK-722).

The table is hand-measured from rendered frames; these tests pin its shape
against the committed tables (frame counts, spans, file names) and its
loud-refusal contract. The non-square pieces' frame-by-frame oracle under
every element is in tests/test_object_orientation.py; the square pieces' is
here.
"""

from __future__ import annotations

import itertools

import pytest

from descape import bridge_piece_frames, game_dataset, object_orientation, render_units, unit_sprites, unit_variant
from descape.mirror_tools import (
    TRANSFORMS,
    AngularElement,
    _linear_part,
    compose,
    frame_turns,
    image_const,
    reorient_piece_frame,
    swaps_axes,
)
from descape.terrain_palette import tile_span

TWELVE = {1840, 1841, 1844, 1845, 1993, 1994, 1996, 1997, 1999, 2000, 2039, 2041}
PAIRS = [(1840, 1841), (1844, 1845), (1993, 1994), (1996, 1997), (1999, 2000), (2039, 2041)]
SQUARE_ENDS = (1839, 1992, 2037, 1998)
RAILS = (1847, 2081)
AXIAL = (1842, 2043, 1846, 2001)
SQUARE = set(SQUARE_ENDS) | set(RAILS) | set(AXIAL) | {1995}
LEFT_OUT = (1843, 2002, 2003, 2004)
D4 = list(TRANSFORMS)
_ANGULAR = [AngularElement(sixths, reflect) for sixths in range(6) for reflect in (False, True)]
_UNITS = {(1, 0), (-1, 0), (0, 1), (0, -1)}


def _identity(dx, dy):
    return (dx, dy)


def _is_vector(entry) -> bool:
    return len(entry) == 2 and not isinstance(entry[1], str)


def test_the_table_holds_the_twelve_and_the_eleven_and_return_of_rome_matches():
    assert set(bridge_piece_frames._TABLE["aoe2"]) == TWELVE | SQUARE
    assert len(SQUARE) == 11
    assert bridge_piece_frames._TABLE["ror"] == bridge_piece_frames._TABLE["aoe2"]
    assert bridge_piece_frames._TABLE["aoc"] == {}


@pytest.mark.parametrize("dataset", [game_dataset.AOE2, game_dataset.ROR])
def test_every_row_matches_its_committed_graphic_and_frame_count(dataset):
    with game_dataset.activated(dataset):
        for const in TWELVE | SQUARE:
            assert bridge_piece_frames.covers(const), const
            assert len(bridge_piece_frames.frames(const)) == unit_variant.variant_count_for(const)
            assert unit_variant.is_cyclable(const), const  # set_variant() writes the turned frame
            assert bridge_piece_frames.is_square_piece(const) == (const in SQUARE), const
        for const in LEFT_OUT:
            assert not bridge_piece_frames.covers(const), const


def test_the_new_rows_are_square_and_the_twelve_are_not():
    for const in TWELVE:
        span_x, span_y = tile_span(const, render_units.NON_BUILDING_SPAN)
        assert span_x != span_y, const
    for const in SQUARE:
        span_x, span_y = tile_span(const, render_units.NON_BUILDING_SPAN)
        assert span_x == span_y, const
        assert frame_turns(const), const
    for const in LEFT_OUT:
        assert not frame_turns(const), const


def test_every_kind_appears_in_one_entry_form_only():
    forms: dict[str, set[str]] = {}
    for _file_name, row in bridge_piece_frames._TABLE["aoe2"].values():
        for entry in row:
            form = "one" if len(entry) == 1 else ("axis" if isinstance(entry[1], str) else "vector")
            forms.setdefault(entry[0], set()).add(form)
    assert all(len(found) == 1 for found in forms.values()), forms


def test_every_non_square_end_row_holds_two_opposite_inward_vectors_along_its_long_axis():
    for const in TWELVE:
        row = bridge_piece_frames.frames(const)
        if row[0][0] != bridge_piece_frames.END:
            assert all(entry[0] != bridge_piece_frames.END for entry in row)
            continue
        span_x, span_y = tile_span(const, render_units.NON_BUILDING_SPAN)
        long_axis = (0, 1) if span_y > span_x else (1, 0)
        (_k0, v0), (_k1, v1) = row
        assert v1 == (-v0[0], -v0[1]), const
        assert abs(v0[0]) == long_axis[0] and abs(v0[1]) == long_axis[1], const


def test_each_pair_holds_the_same_kinds():
    for b, c in PAIRS:
        kinds = [sorted(entry[0] for entry in bridge_piece_frames.frames(const)) for const in (b, c)]
        assert kinds[0] == kinds[1], (b, c)


def test_each_square_end_and_rail_row_holds_the_four_unit_vectors_once():
    for const in SQUARE_ENDS + RAILS:
        row = bridge_piece_frames.frames(const)
        assert all(_is_vector(entry) for entry in row), const
        assert len({entry[0] for entry in row}) == 1, const
        assert sorted(entry[1] for entry in row) == sorted(_UNITS), const


def test_each_axial_row_holds_each_kind_on_both_axes_once():
    for const in AXIAL:
        row = bridge_piece_frames.frames(const)
        assert len(set(row)) == len(row), const
        for kind in {entry[0] for entry in row}:
            assert sorted(entry[1] for entry in row if entry[0] == kind) == ["x", "y"], (const, kind)


def test_the_measured_end_frames():
    """Typed again from the rendered frames (tall open end = inward), as the oracle."""
    end = bridge_piece_frames.END
    assert bridge_piece_frames.frames(1840) == ((end, (0, -1)), (end, (0, 1)))
    assert bridge_piece_frames.frames(1841) == ((end, (1, 0)), (end, (-1, 0)))
    assert bridge_piece_frames.frames(2039) == ((end, (0, 1)), (end, (0, -1)))


def test_the_measured_square_frames():
    """Typed again from the renders and AoE2:DE's campaign runs (TASK-722), as the oracle."""
    end, edge = bridge_piece_frames.END, bridge_piece_frames.EDGE
    assert bridge_piece_frames.frames(1839) == ((end, (1, 0)), (end, (-1, 0)), (end, (0, -1)), (end, (0, 1)))
    assert bridge_piece_frames.frames(2037) == ((end, (0, 1)), (end, (0, -1)), (end, (-1, 0)), (end, (1, 0)))
    assert bridge_piece_frames.frames(1847) == ((edge, (0, -1)), (edge, (0, 1)), (edge, (-1, 0)), (edge, (1, 0)))
    assert bridge_piece_frames.frames(2081) == ((edge, (-1, 0)), (edge, (1, 0)), (edge, (0, -1)), (edge, (0, 1)))
    assert [entry[1] for entry in bridge_piece_frames.frames(1842)] == ["y", "x", "y", "x"]


def test_the_mirror_pair_facts():
    """A screen mirror is the map reflection (x, y) -> (-y, -x): a frame's
    mirror twin (measured by render) holds the reflected vector."""
    def reflect(v):
        return (-v[1], -v[0])

    twins = {1839: {0: 2, 1: 3}, 1992: {0: 2, 1: 3}, 2037: {0: 2, 1: 3}, 1998: {0: 2, 1: 3}, 1847: {0: 3, 1: 2}, 2081: {0: 3, 1: 2}}
    for const, pairs in twins.items():
        row = bridge_piece_frames.frames(const)
        for a, b in pairs.items():
            assert reflect(row[a][1]) == row[b][1], (const, a, b)


def test_a_square_vector_frame_turns_its_vector_with_the_element():
    for const, element in itertools.product(SQUARE_ENDS + RAILS, D4):
        assert image_const(const, element) == const
        row = bridge_piece_frames.frames(const)
        for frame in range(len(row)):
            image = int(reorient_piece_frame(const, float(frame), element))
            assert row[image][1] == _linear_part(element)(*row[frame][1]), (const, frame, element)


def test_an_axial_frame_swaps_its_axis_iff_the_element_swaps_axes():
    for const, element in itertools.product(AXIAL, D4):
        assert image_const(const, element) == const
        row = bridge_piece_frames.frames(const)
        for frame in range(len(row)):
            kind, axis = row[frame]
            image = row[int(reorient_piece_frame(const, float(frame), element))]
            assert image[0] == kind
            assert (image[1] != axis) == swaps_axes(element), (const, frame, element)


def test_the_cd_middle_keeps_its_frame():
    for element, frame in itertools.product(D4, range(2)):
        assert reorient_piece_frame(1995, float(frame), element) == float(frame)


def test_a_square_frame_image_of_a_composition_is_the_image_of_the_image():
    for const in SQUARE:
        for frame, g, h in itertools.product(range(len(bridge_piece_frames.frames(const))), D4, D4):
            once = int(reorient_piece_frame(const, float(frame), compose(g, h)))
            mid = int(reorient_piece_frame(const, float(frame), h))
            assert once == int(reorient_piece_frame(const, float(mid), g)), (const, frame, g, h)


def test_every_angular_element_resolves_every_square_frame_without_a_tie():
    for const in SQUARE:
        count = len(bridge_piece_frames.frames(const))
        for element, frame in itertools.product(_ANGULAR, range(count)):
            assert 0 <= reorient_piece_frame(const, float(frame), element) < count


def test_the_square_rows_leave_the_orientation_groups_alone():
    candidates = object_orientation._candidates()
    assert not SQUARE & set(candidates)
    assert all(not object_orientation.has_siblings(const) for const in SQUARE)


def test_image_frame_refuses_loudly():
    with pytest.raises(ValueError):
        bridge_piece_frames.image_frame(4, 0, 4, _identity)
    with pytest.raises(ValueError):
        bridge_piece_frames.image_frame(1840, 2, 1840, _identity)
    with pytest.raises(ValueError):
        bridge_piece_frames.image_frame(1840, 0, 1996, _identity)  # an end has no end frame to land on
    with pytest.raises(ValueError):
        bridge_piece_frames.image_frame(1847, 0, 1839, _identity)  # an edge has no edge frame on an end


def test_image_frame_refuses_an_axial_kind_with_no_partner(monkeypatch):
    row = ("s_bridge_piece_ab_cracked_x1", (("cracked", "y"), ("other_axial", "y")))
    monkeypatch.setitem(bridge_piece_frames._AOE2, 1846, row)
    assert bridge_piece_frames.image_frame(1846, 0, 1846, _identity) == 0
    with pytest.raises(ValueError):
        bridge_piece_frames.image_frame(1846, 0, 1846, _linear_part("r"))


def test_covers_is_false_when_the_art_differs(monkeypatch):
    assert bridge_piece_frames.covers(1840)
    monkeypatch.setitem(unit_variant._variant_counts(), 1840, 3)
    assert not bridge_piece_frames.covers(1840)
    monkeypatch.setitem(unit_variant._variant_counts(), 1840, 2)
    graphic = dict(unit_sprites.graphic_map()[1840], file_name="s_bridge_piece_other_x1")
    monkeypatch.setitem(unit_sprites.graphic_map(), 1840, graphic)
    assert not bridge_piece_frames.covers(1840)
    assert not bridge_piece_frames.covers(4)
