"""A building half a tile off its span's parity on both axes draws its art at its stored point (TASK-779).

AoE2:DE draws such a Mill (Joan of Arc 2's at (19.5, 110.5)) and a 4x4 Market half a tile left
of the footprint centre DEscape used to paint them on. The footprint, the outline, picking and
the range ring stay on the tile footprint; only the art moves, and its columns slice against
the footprint as the same building's on parity would (render_sprites._tie_column_offset()),
except that its left-column strips key one tile right, so a unit on the art's left face line
draws whole (TASK-802, render_sprites.TIE_FACE_LINE_IN_FRONT).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from test_clipped_sprites import backend, synthetic_textures  # noqa: F401 -- fixtures
from test_invalidate_units_splice import _delete_splice, _make_cache, _move_splice, _oracle, _place
from test_invalidate_units_splice import _scenario as _template_scenario
from test_sprite_chunks import MAP_H, MAP_W
from test_sprite_columns import BUILDING, UNIT, UNIT_COLOUR, _layer, _render, _unit_rect, _units, art  # noqa: F401
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- pytest fixture, imported for its name

from descape import render_sprites, render_units
from descape.render_cache_splice import REACH_FALLBACK
from descape.terrain_palette import BUILDING_TILE_OFFSETS, BUILDING_TILE_SPANS
from testkit.render_family import set_render_global

from test_unit_sprites import CONST as SPRITE_CONST

MILL, HOUSE, CASTLE, THREE_BY_THREE, GATE, DIAGONAL_GATE, PASTURE, BARRACKS_3X2, PALISADE = (
    68, 70, 82, 345, 63, 659, 1893, 608, 72,
)
VILLAGER = 83


def test_the_shapes_these_cases_name():
    assert [BUILDING_TILE_SPANS[c] for c in (MILL, HOUSE, CASTLE, THREE_BY_THREE, GATE, BARRACKS_3X2, PALISADE)] == [
        (2, 2), (2, 2), (4, 4), (3, 3), (4, 1), (3, 2), (1, 1),
    ]
    assert DIAGONAL_GATE in BUILDING_TILE_OFFSETS
    assert PASTURE in render_sprites.draped_sprite_consts()
    assert VILLAGER not in BUILDING_TILE_SPANS


@pytest.mark.parametrize(
    "const, x, y, keeps",
    [
        (MILL, 19.5, 110.5, True),  # Joan 2's west Mill, measured in game
        (CASTLE, 17.5, 83.5, True),
        (THREE_BY_THREE, 30.0, 40.0, True),  # odd span, off parity at .0, unmeasured
        (HOUSE, 24.5, 40.0, False),  # one axis off (GH #163's row E2)
        (HOUSE, 24.0, 40.5, False),
        (CASTLE, 28.37, 34.71, False),  # off the half grid
        (MILL, 20.0, 111.0, False),  # on parity
        (CASTLE, 18.0, 84.0, False),
        (THREE_BY_THREE, 30.5, 40.5, False),
        (PALISADE, 10.0, 10.0, False),  # 1x1
        (GATE, 10.5, 10.5, False),  # (4, 1)
        (DIAGONAL_GATE, 10.5, 10.5, False),  # sparse footprint, its art stays on its wall run
        (PASTURE, 10.5, 10.5, False),  # its art stays on its drape
        (BARRACKS_3X2, 10.0, 10.5, False),  # mixed shape, unmeasured
        (BARRACKS_3X2, 10.0, 10.0, False),
        (VILLAGER, 10.5, 10.5, False),
    ],
)
def test_keeps_stored_point(const, x, y, keeps):
    assert render_sprites.keeps_stored_point(const, x, y) is keeps
    centre = render_sprites.unit_drawn_centre(SimpleNamespace(unit_const=const, x=x, y=y))
    footprint = render_units.unit_footprint_centre(SimpleNamespace(unit_const=const, x=x, y=y))
    assert centre == ((x, y) if keeps else footprint)


@pytest.mark.parametrize(
    "const, x, y, centre",
    [(MILL, 19.5, 110.5, (19.5, 110.5)), (HOUSE, 24.5, 40.0, (25, 40)), (CASTLE, 28.37, 34.71, (29, 35))],
)
def test_unit_drawn_centre(const, x, y, centre):
    assert render_sprites.unit_drawn_centre(SimpleNamespace(unit_const=const, x=x, y=y)) == centre


def _entries(layer):
    """{key: [(draw shape, hotspot, px, py, order)]}, the draw read structurally so two layers compare."""
    out = {}
    for key, entries in layer.by_anchor.items():
        out[key] = [
            (draw.rgba.shape, draw.hotspot_x, draw.hotspot_y, render_sprites.is_moved(draw.packed), px, py, order)
            for draw, px, py, _rise, order in render_sprites.unpacked(entries)
        ]
    return out


@pytest.fixture
def two_by_two(art, monkeypatch):  # noqa: F811
    monkeypatch.setitem(BUILDING_TILE_SPANS, BUILDING, (2, 2))
    return art


def _columns(layer, shift: int = 0) -> dict[int, list]:
    """{screen column: [(anchor, the column's pixels, py, order)]}, `shift` added to every column."""
    out: dict[int, list] = {}
    for key, entries in layer.by_anchor.items():
        for draw, px, py, _rise, order in render_sprites.unpacked(entries):
            left = px - draw.hotspot_x + shift
            for c in range(draw.rgba.shape[1]):
                out.setdefault(left + c, []).append((key, draw.rgba[:, c].tobytes(), draw.hotspot_y, py, order))
    return out


def test_a_tie_paints_half_a_strip_left_with_the_on_parity_columns(two_by_two, monkeypatch):
    """The tie at (5.5, 5.5) and the on-parity building at (6, 6) share their footprint (tiles 5-6)
    and every column's pixels; the tie's art sits exactly half_w left, same height. Each column keys
    where the on-parity one's does, except a strip headed by a left-column tile (5, y), which keys
    on (6, y) (TASK-802). With TIE_FACE_LINE_IN_FRONT off every key matches too, and with
    TIE_ART_AT_STORED_POINT off the tie paints as the on-parity one does, as before TASK-779."""
    on_parity, proj = _layer(_units([(BUILDING, 6.0, 6.0)]))
    assert render_sprites.keeps_stored_point(BUILDING, 5.5, 5.5)
    want = _columns(on_parity, -proj.half_w)
    assert len({e[0] for v in want.values() for e in v}) > 1, "the building is not sliced, so this proves nothing"

    def face_line_key(col, key):
        strip = (col + proj.half_w - proj.origin_x) // proj.half_w
        return (key[0] + 1, key[1]) if key[0] == 5 and strip == key[0] + key[1] else key

    tie = _columns(_layer(_units([(BUILDING, 5.5, 5.5)]))[0])
    assert tie.keys() == want.keys()
    moved = 0
    for col, entries in want.items():
        expected = [(face_line_key(col, key), *rest) for key, *rest in entries]
        assert tie[col] == expected, col
        moved += expected != entries
    assert moved, "no column keyed one tile right, so the face-line rule went unchecked"
    with monkeypatch.context() as m:
        set_render_global(m, "TIE_FACE_LINE_IN_FRONT", False)
        assert _columns(_layer(_units([(BUILDING, 5.5, 5.5)]))[0]) == want
    with monkeypatch.context() as m:
        set_render_global(m, "TIE_ART_AT_STORED_POINT", False)
        assert _entries(_layer(_units([(BUILDING, 5.5, 5.5)]))[0]) == _entries(on_parity)


def _hidden_halves(style: str, building, tile, stitched: bool) -> tuple[int, int, int]:
    """(unit px the building covers in the unit's left half, in its right half, the unit's own px)."""
    unit = (UNIT, tile[0] + 0.5, tile[1] + 0.5)
    alone, both = _units([unit]), _units([building, unit])
    x0, y0, x1, y1 = _unit_rect(style, alone)
    mid = (x0 + x1) // 2
    a, b = _render(style, alone, stitched), _render(style, both, stitched)
    own = int(np.all(a[y0:y1, x0:x1, :3] == UNIT_COLOUR, axis=-1).sum())
    hidden = []
    for lx0, lx1 in ((x0, mid), (mid, x1)):
        before = int(np.all(a[y0:y1, lx0:lx1, :3] == UNIT_COLOUR, axis=-1).sum())
        hidden.append(before - int(np.all(b[y0:y1, lx0:lx1, :3] == UNIT_COLOUR, axis=-1).sum()))
    return hidden[0], hidden[1], own


# span: (face-line tiles (x0 - 1, y0 - 1 .. y1 - 2), the right-face tile, the back-left face tile (x0, y0 - 1)).
# Every tie at (5.5, 5.5): the 2x2 on tiles 5-6, the 4x4 on 4-7.
FACE_LINE_CASES = {
    (2, 2): ([(4, 4), (4, 5)], (7, 4), (5, 4)),
    (4, 4): ([(3, 3), (3, 4), (3, 5), (3, 6)], (8, 4), (4, 3)),
}


@pytest.mark.parametrize("span", FACE_LINE_CASES, ids=["2x2", "4x4"])
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_unit_on_the_tie_arts_left_face_line_draws_whole(art, backend, style, span, monkeypatch):  # noqa: F811
    """A unit on the art's left face line (x0 - 1, y) shares the strip of the left-column tile
    (x0, y) at the same depth, so a strip keyed there painted the art over the unit's right half
    (TASK-802). Keyed one tile right, both halves show. Controls: a unit behind the right face and
    one at the back-left face stay covered; with the switch off the right half is covered again."""
    monkeypatch.setitem(BUILDING_TILE_SPANS, BUILDING, span)
    building = (BUILDING, 5.5, 5.5)
    assert render_sprites.keeps_stored_point(BUILDING, 5.5, 5.5)
    face_line, right_face, back_left = FACE_LINE_CASES[span]
    for stitched in (False, True):
        for tile in face_line:
            left, right, own = _hidden_halves(style, building, tile, stitched)
            assert own > 0
            assert (left, right) == (0, 0), f"{tile} stitched={stitched}: {left}/{right} of {own} px covered"
        for tile in (right_face, back_left):
            left, right, own = _hidden_halves(style, building, tile, stitched)
            assert left + right > 0, f"{tile} stitched={stitched}: the control is not covered"
    with monkeypatch.context() as m:
        set_render_global(m, "TIE_FACE_LINE_IN_FRONT", False)
        for tile in face_line:
            _left, right, _own = _hidden_halves(style, building, tile, False)
            assert right > 0, f"{tile}: the switch off left the right half whole"


def _visible_unit_px(scn) -> int:
    return int(np.all(_render("stepped", scn, False)[..., :3] == UNIT_COLOUR, axis=-1).sum())


@pytest.mark.parametrize("span, at", [((2, 2), 5.5), ((3, 3), 6.0), ((4, 4), 5.5)], ids=["2x2", "3x3", "4x4"])
def test_the_face_line_rule_changes_only_the_face_line_tiles(art, span, at, monkeypatch):  # noqa: F811
    """A unit on each tile of the map in turn: its visible px differ between the switch on and off
    exactly on the face-line tiles (x0 - 1, y0 - 1 .. y1 - 2), and nowhere else."""
    monkeypatch.setitem(BUILDING_TILE_SPANS, BUILDING, span)
    assert render_sprites.keeps_stored_point(BUILDING, at, at)
    building = (BUILDING, at, at)
    tiles = render_units.unit_occupied_tiles(_units([building]).unit_manager.units[1][0], MAP_W, MAP_H)
    x0, y0 = min(x for x, _ in tiles), min(y for _, y in tiles)
    face_line = {(x0 - 1, y) for y in range(y0 - 1, y0 + span[1] - 1)}
    differ = set()
    for tx in range(MAP_W):
        for ty in range(MAP_H):
            scn = _units([building, (UNIT, tx + 0.5, ty + 0.5)])
            on = _visible_unit_px(scn)
            with monkeypatch.context() as m:
                set_render_global(m, "TIE_FACE_LINE_IN_FRONT", False)
                off = _visible_unit_px(scn)
            if on != off:
                differ.add((tx, ty))
    assert differ == face_line


@pytest.mark.parametrize("slots", [None, [[1, 1], [0, 1], [1, 0]]], ids=["plain", "composite"])
def test_a_tie_drawn_alone_is_byte_identical_to_the_single_anchor(two_by_two, backend, slots, monkeypatch):  # noqa: F811
    """The face-line rule gives a tie keys no on-parity building has; alone on flat ground its
    slices must still compose to exactly the unsliced building."""
    two_by_two.slots = slots
    scn = _units([(BUILDING, 5.5, 5.5)])
    for style in ("stepped", "sloped"):
        for stitched in (False, True):
            sliced = _render(style, scn, stitched)
            with monkeypatch.context() as m:
                set_render_global(m, "SPRITE_COLUMN_SLICING", False)
                single = _render(style, scn, stitched)
            assert np.array_equal(sliced, single), (style, stitched)


@pytest.mark.parametrize("switch", ["TIE_ART_AT_STORED_POINT", "TIE_FACE_LINE_IN_FRONT"])
def test_the_switch_is_a_memo_invariant(switch, monkeypatch):
    mm = SimpleNamespace(map_width=12, map_height=12)
    on = render_sprites._sprite_memo_invariants(None, mm, None, True, 1.0, False)
    with monkeypatch.context() as m:
        set_render_global(m, switch, False)
        assert render_sprites._sprite_memo_invariants(None, mm, None, True, 1.0, False) != on


def _union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


@pytest.mark.parametrize("op", ["move", "delete"])
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_tie_mill_move_or_delete_patches_like_a_fresh_render(style, op, sprite_install, monkeypatch):  # noqa: F811
    """The viewer's scoped repaint after a single-unit edit: the sprite extents read before and
    after invalidate_units(), patched, must equal a fresh render. A bbox sized off the footprint
    rather than the art would leave the old art's left half strip stale."""
    monkeypatch.setitem(BUILDING_TILE_SPANS, SPRITE_CONST, (2, 2))
    scenario = _template_scenario()
    unit = _place(scenario, 1, SPRITE_CONST, 60.5, 60.5)
    assert render_sprites.keeps_stored_point(SPRITE_CONST, 60.5, 60.5)
    cache = _make_cache(style, scenario, sprites=True)
    canvas_w, canvas_h = cache.canvas_dims(0)
    before = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0).copy()

    splice = (_move_splice(scenario, 1, 0, unit, 63.5, 60.5) if op == "move" else _delete_splice(scenario, 1, 0, unit))
    pre = cache.sprite_extent_before([splice], 0)
    cache.invalidate_units([splice])
    post = cache.sprite_extent_after([splice], 0)
    assert REACH_FALLBACK not in (pre, post), "the tight extent fell back, so this tests the reach pad instead"
    cache.patch(_union(pre, post))

    stitched = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    assert not np.array_equal(stitched, before), "the edit changed nothing on screen"
    full = _oracle(style, scenario, sprites=True)[:canvas_h, :canvas_w]
    if not np.array_equal(stitched, full):
        ys, xs = np.nonzero(np.any(stitched != full, axis=-1))
        pytest.fail(f"{ys.size} px differ from a fresh render, x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}")
