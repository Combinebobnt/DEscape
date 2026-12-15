"""A cliff's shape under Map mirroring (TASK-045): descape/cliff_mirror.py's
footprint-true frame map and const pick, and plan_mirror_units() using them.

The claims: under `a` the map is the measured horizontal-flip silhouette
match of every frame; the map is a group action of D4; the eight corner
frames have no image under mx, my, r and r3 and nothing else is missing; an
image's const is a same-family piece whose real span is the image footprint;
an image covers exactly the reflection of its source's tiles; and what has no
image is copied unchanged and reported.
"""

from __future__ import annotations

import pytest
from test_mirror_units import FakeUnit, N, _plan, _source_tiles

from descape import cliff_catalog, cliff_mirror, render_units
from descape.mirror_tools import (
    AXIS_SWAPPING,
    TRANSFORMS,
    AngularElement,
    compose,
    reorient_cliff,
)
from descape.terrain_palette import tile_span

# The B0b probe's measured `a`: each frame's horizontal screen flip best-matches this frame (2026-12-13,
# every family's 24 frames but Limestone's caps 16, 19, 21, 22).
MEASURED_A = (6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 14, 13, 12, 15, 19, 18, 17, 16, 23, 22, 21, 20)
CORNERS = frozenset({0, 3, 6, 9, 12, 13, 14, 15})
DEFAULT_3X3, DEFAULT_1X3, DEFAULT_S5, DEFAULT_S6 = 264, 265, 268, 269
LIMESTONE_3X3 = 2069
SHORT_MARBLE_1 = 2190  # 3x2, drawn with the 3x3 frames


def _map(element: str) -> dict[int, int | None]:
    from descape.mirror_tools import _linear_part

    linear = _linear_part(element)
    cardinals = tuple((d, linear(*d)) for d in cliff_mirror.CARDINALS)
    return cliff_mirror.frame_map(cardinals, element in AXIS_SWAPPING)


def test_a_is_the_measured_silhouette_mirror():
    """Catches a wrong twin side or an arm mapped the wrong way: the shape
    table alone would accept 1 -> 4 as readily as the measured 1 -> 5."""
    assert tuple(_map("a")[f] for f in range(24)) == MEASURED_A


def test_the_frame_map_is_a_group_action():
    """Applying g then h is applying compose(h, g), wherever both are defined,
    and each element sends distinct frames to distinct frames."""
    maps = {name: _map(name) for name in TRANSFORMS}
    for g in TRANSFORMS:
        images = [f for f in maps[g].values() if f is not None]
        assert len(images) == len(set(images)), g
        for h in TRANSFORMS:
            for frame, middle in maps[g].items():
                if middle is not None and maps[h][middle] is not None:
                    assert maps[h][middle] == maps[compose(h, g)][frame], (g, h, frame)


@pytest.mark.parametrize("element", list(TRANSFORMS))
def test_only_the_corners_lack_an_image_and_only_under_the_tile_axis_elements(element):
    missing = {f for f, image in _map(element).items() if image is None}
    assert missing == (CORNERS if element in ("mx", "my", "r", "r3") else set())
    assert set(_map(element)) == set(range(24))


@pytest.mark.parametrize("element", list(TRANSFORMS))
def test_an_image_const_is_a_family_piece_with_the_transposed_real_span(element):
    suffixes = cliff_catalog.suffixes()
    for family, pieces in cliff_catalog.families().items():
        consts = {p.unit_const for p in pieces}
        for const in consts:
            for frame in range(24):
                found = reorient_cliff(const, float(frame), element)
                if found is None:
                    continue
                new_const, new_frame = found
                span_x, span_y = tile_span(const, render_units.NON_BUILDING_SPAN)
                want = (span_y, span_x) if element in AXIS_SWAPPING else (span_x, span_y)
                assert new_const in consts, (family, const, frame)
                assert tile_span(new_const, render_units.NON_BUILDING_SPAN) == want
                assert suffixes[new_const] in dict(cliff_mirror.frame_shapes()[new_frame].suffixes)


def test_the_const_follows_the_corpus_pairing_of_frame_and_suffix():
    """Frame 14 only ever sits on suffix 6, so `d` takes suffix 5's frame 6 there,
    never to the other 3x2 piece; a const that already fits is kept."""
    assert reorient_cliff(DEFAULT_S5, 6.0, "d") == (DEFAULT_S6, 14)
    assert reorient_cliff(DEFAULT_3X3, 1.0, "mx") == (DEFAULT_3X3, 1)
    assert reorient_cliff(DEFAULT_1X3, 7.0, "a") == (DEFAULT_1X3 + 1, 11)  # the 3x1 piece


def test_what_has_no_image_comes_back_none():
    assert reorient_cliff(DEFAULT_3X3, 3.0, "mx") is None  # a corner under a tile-axis flip
    assert reorient_cliff(SHORT_MARBLE_1, 1.0, "a") is None  # 3x2, no 2x3 piece with 3x3 frames
    assert reorient_cliff(SHORT_MARBLE_1, 1.0, "mx") == (SHORT_MARBLE_1, 1)  # no axis swap: it keeps its piece
    for junk in (24.0, 2.5, -1.0, float("nan")):
        assert reorient_cliff(DEFAULT_3X3, junk, "a") is None


def test_limestones_unchecked_caps_are_copied_unchanged():
    assert reorient_cliff(DEFAULT_3X3, 16.0, "a") == (DEFAULT_3X3, 19)
    assert reorient_cliff(LIMESTONE_3X3, 16.0, "a") is None
    assert reorient_cliff(LIMESTONE_3X3, 18.0, "my") is None  # a checked cap whose image (19) is unchecked
    assert reorient_cliff(LIMESTONE_3X3, 17.0, "a") == (LIMESTONE_3X3, 18)
    assert reorient_cliff(LIMESTONE_3X3, 16.0, "my") == (LIMESTONE_3X3, 16)  # unchanged, so nothing to doubt


def test_a_frame_the_family_lacks_has_no_image(monkeypatch):
    """Marble's art has 23 frames, so no thin north cap (23); with no install the
    .dat's count stands in, so the real count is patched in here."""
    marble = {p.unit_const for p in cliff_catalog.families()["n_cliff_marble_x1"]}
    real = cliff_catalog.frame_count
    monkeypatch.setattr(cliff_catalog, "frame_count", lambda const: 23 if const in marble else real(const))
    marble_3x1 = next(c for c in marble if tile_span(c, render_units.NON_BUILDING_SPAN) == (3, 1))
    assert reorient_cliff(marble_3x1, 20.0, "a") is None
    assert reorient_cliff(marble_3x1, 21.0, "a") is not None


def test_another_angular_element_raises():
    with pytest.raises(ValueError, match="tile-cardinal"):
        reorient_cliff(DEFAULT_3X3, 1.0, AngularElement(1, False))
    assert reorient_cliff(DEFAULT_3X3, 1.0, AngularElement(0, True)) == reorient_cliff(DEFAULT_3X3, 1.0, "a")


def test_a_non_cliff_raises():
    with pytest.raises(ValueError, match="not a cliff"):
        reorient_cliff(70, 1.0, "a")


def _cliff(const: int, frame: int, mode_id: int, nth: int = 0) -> FakeUnit:
    span_x, span_y = tile_span(const, render_units.NON_BUILDING_SPAN)
    x, y = _source_tiles(mode_id, margin=3)[nth]
    unit = FakeUnit(const, *render_units.span_anchor(x, y, span_x, span_y), player=0, rotation=float(frame))
    unit.initial_animation_frame = frame
    return unit


@pytest.mark.parametrize("mode_id", [1, 2, 3, 4, 5, 6, 7, 8, 9])
@pytest.mark.parametrize(("const", "frame"), [(DEFAULT_S5, 6), (DEFAULT_1X3, 7), (DEFAULT_3X3, 16), (271, 13)])
def test_a_mirrored_cliff_covers_the_reflection_of_its_tiles(mode_id, const, frame):
    source = _cliff(const, frame, mode_id)
    plan = _plan([source], mode_id=mode_id)
    tiles = render_units.unit_occupied_tiles(source, N, N)
    assert plan.images and plan.unsquare_spans == [] and plan.overlapping == []
    for image in plan.images:
        found = reorient_cliff(const, float(frame), image.element)
        if found is None:  # copied unchanged, so a non-square one keeps its footprint's orientation
            assert (image.unit_const, image.rotation, image.initial_animation_frame) == (const, float(frame), None)
            assert source in plan.cliffs_unmapped
        else:
            reflected = {TRANSFORMS[image.element](tx, ty, N) for tx, ty in tiles}
            assert set(render_units.occupied_tiles_for(image.unit_const, image.x, image.y, N, N)) == reflected
            assert (image.unit_const, image.rotation) == (found[0], float(found[1]))
            changed = found != (const, frame)
            assert image.initial_animation_frame == (found[1] if changed else None)


def test_mode_1_reshapes_a_corner_and_reports_it_as_reoriented():
    source = _cliff(DEFAULT_S5, 6, 1)
    plan = _plan([source], mode_id=1)
    [image] = plan.images
    assert (image.unit_const, image.rotation, image.initial_animation_frame) == (DEFAULT_S6, 0.0, 0)
    assert plan.reoriented == [source] and plan.cliffs_unmapped == []


def test_mode_3_copies_a_corner_unchanged_and_lists_it():
    corner, straight = _cliff(DEFAULT_3X3, 3, 3), _cliff(DEFAULT_1X3, 7, 3, nth=40)
    plan = _plan([corner, straight], mode_id=3)
    by_source = {id(image.source): image for image in plan.images}
    assert (by_source[id(corner)].unit_const, by_source[id(corner)].rotation) == (DEFAULT_3X3, 3.0)
    assert by_source[id(straight)].initial_animation_frame is None  # mx keeps a north-south straight
    assert plan.cliffs_unmapped == [corner] and plan.reoriented == []


def test_an_angular_mode_reshapes_only_under_its_d4_elements():
    """Mode 11's 180 degree element is r2; its other turns have no cliff image and copy verbatim, as before."""
    source = _cliff(DEFAULT_S5, 6, 11)
    plan = _plan([source], mode_id=11)
    for image in plan.images:
        if image.element == AngularElement(3, False):
            assert reorient_cliff(DEFAULT_S5, 6.0, "r2") == (267, 12)
            assert (image.unit_const, image.rotation, image.initial_animation_frame) == (267, 12.0, 12)
        else:
            assert (image.unit_const, image.rotation, image.initial_animation_frame) == (DEFAULT_S5, 6.0, None)
    assert plan.cliffs_unmapped == []


def test_a_placed_overlapping_copy_carries_the_reshaped_frame():
    """The overlap path builds its copies through the same frame plumbing: a
    2x3 corner straddling mode 1's axis, placed anyway, still gets its image's
    const and frame in both fields."""
    from descape.mirror_tools import OVERLAPS_PLACE

    for low in range(20, 40):
        source = FakeUnit(DEFAULT_S5, *render_units.span_anchor(low, N - 3 - low, 2, 3), player=0, rotation=6.0)
        source.initial_animation_frame = 6
        plan = _plan([source], mode_id=1, overlaps=OVERLAPS_PLACE)
        if plan.overlapping:
            break
    else:
        pytest.fail("no 2x3 anchor straddles mode 1's axis")
    [image] = plan.overlapping
    assert image in plan.images
    assert (image.unit_const, image.rotation, image.initial_animation_frame) == (DEFAULT_S6, 0.0, 0)
