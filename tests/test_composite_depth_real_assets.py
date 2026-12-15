"""Composite depth slots on real art: a unit standing among a town centre's or
a pasture's pieces paints after the pieces its depth slots put behind it and
before the ones they put in front of it.

Each check renders terrain only (T), building only (B), unit only (U), both
(BU), and the building reduced to just its back (K) or front (F) pieces. On the
unit's ink, BU must equal B where a front piece covers it and U where only a
back piece does. The review pack's `no-slots` inject is the control.

Needs AOE2DE_INSTALL_PATH: conftest._isolated_settings hides the configured
install from the suite.
"""

from __future__ import annotations

import copy
import functools
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from descape import (
    asset_source,
    render_bbox,
    render_flat,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    render_units,
    unit_sprites,
)
from descape import iso_geometry as ig
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from testkit.render_family import render_global, set_render_global

import conftest

pytestmark = [
    pytest.mark.corpus,
    # gen_pasture_review_pack imports the Qt capture helpers at module level.
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

TOWN_CENTRE = 109
WAR_ELEPHANT = 239
PASTURE = 1897
CORNER_POST = 1888
BARRACKS = 12
CASTLE = 82
ARCHER = 4
VILLAGER = 83
PLAYER = 1
# DESERT_SAND: contrasts with the pasture's green drape.
GROUND_TERRAIN = 14
# BLACK: a unit pixel that looks the same over both grounds is opaque.
ALT_GROUND_TERRAIN = 47
# Twice the app's small-map tile: a corner post is ~3 px wide at 64 and the
# 1 px mask erosion would leave almost nothing of it.
TILE_PX = 2 * render_paint.SMALL_MAP_TILE_PIXELS
ELEV_STEP_PCT = 50
# Both buildings are 4x4 and centred here, so their footprint is tiles 58..61.
CENTRE = 60.0
# A unit this far inside or outside a pasture corner overlaps that corner's post.
CORNER_NUDGE = 0.1
# Where inside its tile the town-centre unit stands (measured): from here the
# elephant overlaps both the main piece and the front pieces.
TC_UNIT_OFFSET = 0.1
# Seeded pieces pick their variant from the reference id, so it must not vary
# with a unit's position in the list.
REFERENCE_IDS = {
    TOWN_CENTRE: 9101, WAR_ELEPHANT: 9102, PASTURE: 9133, BARRACKS: 9112, CASTLE: 9182, ARCHER: 9104, VILLAGER: 9183,
}
# A file_name no install has: a piece pointed at it resolves to nothing and is
# skipped, while every other piece keeps its list index (seeded variants use it).
_HIDDEN_FILE = "descape_test_hidden_piece"


def _require_install():
    if asset_source.get_install_path() is None:
        pytest.skip(
            "no AoE2:DE install visible: set AOE2DE_INSTALL_PATH to one. The configured "
            "config.yaml install is deliberately hidden by conftest._isolated_settings."
        )
    table = unit_sprites.graphic_map()
    for const in (TOWN_CENTRE, WAR_ELEPHANT, PASTURE, BARRACKS, CASTLE, ARCHER, VILLAGER):
        if const not in table:
            pytest.skip(f"unit_const {const} is not in this install's graphic map")


@pytest.fixture(autouse=True, scope="module")
def _drop_caches():
    yield
    _render.cache_clear()
    _oracle.cache_clear()
    _base.cache_clear()


@functools.cache
def _no_slots():
    return conftest.load_verify_module("gen_pasture_review_pack").INJECTS["no-slots"][0]


# ----------------------------------------------------------------- rendering


@functools.cache
def _base(terrain_id: int = GROUND_TERRAIN):
    base = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in base.map_manager.terrain:
        tile.elevation = 0
        tile.terrain_id = terrain_id
    return base


def _unit(const: int, x: float, y: float):
    return SimpleNamespace(
        unit_const=const, x=x, y=y, z=0.0, rotation=0.0,
        reference_id=REFERENCE_IDS[const], status=2, garrisoned_in_id=-1,
    )


def _scenario(placed, terrain_id: int, art: tuple | None = None):
    """`art` is PLAYER's (art_civ, age, tech_civ) building art (GH #48); None draws the Gaia table."""
    base = _base(terrain_id)
    units = [[] for _ in base.unit_manager.units]
    units[PLAYER] = [_unit(*p) for p in placed]
    player_art = None if art is None else tuple(art if i == PLAYER else (None, 2, None) for i in range(len(units)))
    return SimpleNamespace(
        map_manager=base.map_manager,
        unit_manager=SimpleNamespace(units=units),
        team_indices=base.team_indices,
        player_colors=base.player_colors,
        player_art=player_art,
        # The library's tiles look their scenario up by uuid, so it must stay alive.
        _base=base,
    )


@functools.cache
def _projection(style: str):
    mm = _base().map_manager
    return ig.canvas_size_and_origin(
        mm.map_width, mm.map_height, TILE_PX, ig.MIN_ELEVATION, ig.MAX_ELEVATION,
        elev_step_pct=ELEV_STEP_PCT, corner_headroom_steps=1 if style == "sloped" else 0,
    )


@functools.cache
def _box(style: str):
    """Screen rect over tiles 56..63 plus three tiles of headroom for sprites."""
    if style == "flat":
        return (56 * TILE_PX, 56 * TILE_PX, 64 * TILE_PX, 64 * TILE_PX)
    proj = _projection(style)
    xs, ys = [], []
    for tx in (56, 63):
        for ty in (56, 63):
            sx, sy = ig.tile_screen_origin(tx, ty, 0, proj)
            xs += [sx, sx + 2 * proj.half_w]
            ys += [sy, sy + 2 * proj.half_h]
    return min(xs), min(ys) - 6 * proj.half_h, max(xs), max(ys)


@contextmanager
def _patched(const: int, transform, art: tuple | None = None):
    """gen_pasture_review_pack._patched for any const: `transform` rewrites its
    pieces. With `art`, it rewrites the entry that owner draws instead."""
    real_map = unit_sprites.graphic_map
    real_resolve = unit_sprites.resolve_entry
    unit_sprites._scaled_cache.clear()
    unit_sprites.clear_slice_cache()
    if transform is not None and art is None:
        table = copy.deepcopy(real_map())
        table[const]["pieces"] = transform(table[const]["pieces"])
        unit_sprites.graphic_map = lambda: table
    elif transform is not None:
        drawn = copy.deepcopy(real_resolve(const, *art))
        drawn["pieces"] = transform(drawn["pieces"])
        unit_sprites.resolve_entry = lambda c, *art_: drawn if c == const else real_resolve(c, *art_)
    try:
        yield
    finally:
        unit_sprites.graphic_map = real_map
        unit_sprites.resolve_entry = real_resolve
        unit_sprites._scaled_cache.clear()
        unit_sprites.clear_slice_cache()


def _keep_only(keep: frozenset[int]):
    def transform(pieces):
        out = []
        for index, piece in enumerate(pieces):
            if index in keep:
                out.append(piece)
            else:
                hidden = {k: v for k, v in piece.items() if k != "parent"}
                out.append({**hidden, "file_name": _HIDDEN_FILE})
        return out
    return transform


def _transform(patch):
    if patch is None:
        return None, None
    kind, const, *rest = patch
    if kind == "keep":
        return const, _keep_only(rest[0])
    assert kind == "no-slots"
    return const, _no_slots()


def _sprite_layer(style: str, scn):
    """(elevations, corner_rise, SpriteLayer) for one style on flat ground."""
    mm = scn.map_manager
    proj = _projection(style)
    elevations = np.zeros((mm.map_height, mm.map_width), dtype=np.int64)
    corner_rise = ig.corner_rise_px(elevations, proj, rule=render_sloped.SLOPE_CORNER_RULE) if style == "sloped" else None
    return elevations, corner_rise, render_sprites.sprite_draws_by_anchor(scn, proj, elevations, corner_rise=corner_rise)


@contextmanager
def _slicing(sliced: bool, ordered: bool = True, tie_face: bool = True):
    """True leaves render_sprites.SPRITE_COLUMN_SLICING (and SUBTILE_SPRITE_ORDER,
    TIE_FACE_LINE_IN_FRONT) as it stands, so flipping any is a revert check."""
    with pytest.MonkeyPatch.context() as mp:
        set_render_global(mp, "SPRITE_COLUMN_SLICING", render_global("SPRITE_COLUMN_SLICING") and sliced)
        set_render_global(mp, "SUBTILE_SPRITE_ORDER", render_global("SUBTILE_SPRITE_ORDER") and ordered)
        set_render_global(mp, "TIE_FACE_LINE_IN_FRONT", render_global("TIE_FACE_LINE_IN_FRONT") and tie_face)
        yield


# Bounded: each render is ~2 MB and the module makes ~170 distinct ones.
@functools.lru_cache(maxsize=48)
def _render(
    style: str, placed: tuple, patch: tuple | None = None, terrain_id: int = GROUND_TERRAIN,
    art: tuple | None = None, sliced: bool = True, ordered: bool = True, tie_face: bool = True,
) -> np.ndarray:
    """One style's composite over _box(style). `placed` is ((const, x, y), ...)
    in list order; `patch` is ("keep", const, indices) or ("no-slots", const);
    `art` is PLAYER's building art (see _scenario); `sliced=False` is the
    single-anchor render from before TASK-221 (render_sprites.SPRITE_COLUMN_SLICING),
    `ordered=False` the list-order merge from before TASK-016 (SUBTILE_SPRITE_ORDER),
    `tie_face=False` a tie's half-covered face line from before TASK-802 (TIE_FACE_LINE_IN_FRONT)."""
    const, transform = _transform(patch)
    scn = _scenario(placed, terrain_id, art)
    mm = scn.map_manager
    box = _box(style)
    with _patched(const, transform, art), _slicing(sliced, ordered, tie_face):
        if style == "flat":
            draws = render_flat._flat_unit_draws(scn, TILE_PX)
            icons, _rows = render_flat._flat_icon_layer(scn, TILE_PX)
            return render_flat.composite_rect_flat(scn, *box, TILE_PX, unit_draws=draws, icons=icons)
        proj = _projection(style)
        elevations, corner_rise, sprites = _sprite_layer(style, scn)
        units_by_tile = render_units._units_by_tile(scn)
        bboxes = render_sprites.merge_sprite_bboxes(
            render_bbox._building_bboxes_iso(scn, mm.map_width, mm.map_height, proj, elevations), sprites
        )
        if style == "sloped":
            return render_sloped.composite_rect_sloped(
                scn, *box, corner_rise, proj, TILE_PX, units_by_tile, bboxes, with_units=True, sprites=sprites
            )
        return render_iso.composite_rect_iso(
            scn, *box, elevations, proj, TILE_PX, units_by_tile, bboxes, with_units=True, sprites=sprites
        )


# ------------------------------------------------------------------- oracle


def _changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.any(a != b, axis=2)


def _eroded(mask: np.ndarray) -> np.ndarray:
    """3x3 erosion: drops the antialiased rim, where blending makes BU match neither side."""
    h, w = mask.shape
    padded = np.pad(mask, 1)
    out = mask.copy()
    for dy in range(3):
        for dx in range(3):
            out &= padded[dy:dy + h, dx:dx + w]
    return out


def _unit_mask(style: str, unit: tuple) -> np.ndarray:
    """The unit's opaque ink: changed from bare ground, and the same over both grounds."""
    u_img = _render(style, (unit,))
    opaque = ~_changed(u_img, _render(style, (unit,), terrain_id=ALT_GROUND_TERRAIN))
    return _eroded(_changed(u_img, _render(style, ())) & opaque)


def _depth_key(tile: tuple[int, int]) -> tuple[int, int]:
    # The depth walk's (d = y - x, x) order, as unit_sprites.sprite_anchor_tile sorts.
    return tile[1] - tile[0], tile[0]


def _unit_tile(const: int, x: float, y: float) -> tuple[int, int]:
    mm = _base().map_manager
    return unit_sprites.sprite_anchor_tile(render_units.unit_occupied_tiles(_unit(const, x, y), mm.map_width, mm.map_height))


def _own_columns(style: str, tile: tuple[int, int]) -> np.ndarray:
    """The two screen columns `tile` covers, over _box(style). A sliced building
    paints each column at its own front tile, so only here does a unit's tile
    order decide its order against every piece (TASK-221's stated limit)."""
    sx, _sy = ig.tile_screen_origin(*tile, 0, _projection(style))
    x0 = int(sx) - _box(style)[0]
    cols = np.zeros(_render(style, ()).shape[:2], dtype=bool)
    cols[:, max(0, x0):max(0, x0 + 2 * _projection(style).half_w)] = True
    return cols


def _slot_tiles(const: int, art: tuple | None = None) -> list[tuple[int, int]]:
    """Each piece's depth-slot tile for a building centred on CENTRE, from the committed slots
    of the entry PLAYER draws with `art`."""
    mm = _base().map_manager
    occupied = render_units.unit_occupied_tiles(_unit(const, CENTRE, CENTRE), mm.map_width, mm.map_height)
    x0, y0 = min(t[0] for t in occupied), min(t[1] for t in occupied)
    entry = unit_sprites.graphic_map()[const] if art is None else unit_sprites.resolve_entry(const, *art)
    return [(x0 + p["slot"][0], y0 + p["slot"][1]) for p in entry["pieces"]]


def _piece_ink(style: str, const: int, keep: frozenset[int], art: tuple | None = None) -> np.ndarray:
    """Every pixel the `keep` pieces touch, rim included (not eroded)."""
    building = ((const, CENTRE, CENTRE),)
    if not keep:
        return np.zeros(_render(style, ()).shape[:2], dtype=bool)
    # A pasture's drape stays when its pieces are hidden, so the drape alone is the baseline.
    ground = (
        _render(style, building, ("keep", const, frozenset()))
        if const in render_sprites.DRAPED_SPRITE_CONSTS
        else _render(style, ())
    )
    return _changed(_render(style, building, ("keep", const, keep), art=art), ground)


@functools.lru_cache(maxsize=16)
def _oracle(
    style: str, const: int, unit: tuple, unit_first: bool, inject: str | None = None, art: tuple | None = None,
    ordered: bool = True,
):
    """(front, back, bad_front, bad_back, front_ink) for one unit beside one building.
    Pieces sharing the unit's slot tile are in neither set: they sort against it
    by sub-tile depth, which the edge-piece test below checks."""
    building = (const, CENTRE, CENTRE)
    placed = (unit, building) if unit_first else (building, unit)
    patch = None if inject is None else (inject, const)
    unit_key = _depth_key(_unit_tile(*unit))
    keys = [_depth_key(t) for t in _slot_tiles(const, art)]
    front_ids = frozenset(i for i, k in enumerate(keys) if k > unit_key)
    back_ids = frozenset(i for i, k in enumerate(keys) if k < unit_key)
    tie_ids = frozenset(i for i, k in enumerate(keys) if k == unit_key)

    b_img, u_img = _render(style, (building,), art=art), _render(style, (unit,))
    bu_img = _render(style, placed, patch, art=art, ordered=ordered)
    unit_mask = _unit_mask(style, unit)
    front_ink = _piece_ink(style, const, front_ids, art)
    tie_ink = _piece_ink(style, const, tie_ids, art)
    front = unit_mask & _eroded(front_ink) & ~tie_ink
    back = unit_mask & _eroded(_piece_ink(style, const, back_ids, art)) & ~front_ink & ~tie_ink
    return (
        front, back,
        front & _changed(bu_img, b_img),
        back & _changed(bu_img, u_img),
        front_ink,
    )


# ------------------------------------------------------ town centre + unit


def _tc_unit_tiles(art: tuple | None = None) -> list[tuple[int, int]]:
    """Footprint tiles strictly between the town centre's back and front slots."""
    slots = _slot_tiles(TOWN_CENTRE, art)
    keys = sorted({_depth_key(t) for t in slots})
    assert len(keys) >= 2, f"town centre slots collapsed onto one tile: {slots}"
    mm = _base().map_manager
    footprint = render_units.unit_occupied_tiles(_unit(TOWN_CENTRE, CENTRE, CENTRE), mm.map_width, mm.map_height)
    return sorted(t for t in footprint if keys[0] < _depth_key(t) < keys[-1] and _depth_key(t) not in keys)


def _tc_unit(tile: tuple[int, int]) -> tuple:
    return (WAR_ELEPHANT, tile[0] + TC_UNIT_OFFSET, tile[1] + TC_UNIT_OFFSET)


def _narrowed(style: str, tile: tuple[int, int], masks) -> list[np.ndarray]:
    cols = _own_columns(style, tile)
    return [m & cols for m in masks]


def test_a_unit_inside_a_town_centre_paints_between_its_back_and_front_pieces():
    """Checked inside the unit's own two columns only. Its ink beyond them can
    paint over a front piece: a column on the town centre's left face paints at
    a footprint tile the unit's own tile follows (D1, the inside-unit limit)."""
    _require_install()
    tiles = _tc_unit_tiles()
    assert tiles, "no footprint tile sorts between the town centre's back and front slots"
    for tile in tiles:
        unit = _tc_unit(tile)
        assert _unit_tile(*unit) == tile
        for unit_first in (True, False):
            front, back, bad_front, bad_back = _narrowed(
                "stepped", tile, _oracle("stepped", TOWN_CENTRE, unit, unit_first)[:4]
            )
            where = f"unit on {tile}, {'unit' if unit_first else 'town centre'} listed first"
            assert front.any() and back.any(), (
                f"{where}: overlap front {int(front.sum())} px, back {int(back.sum())} px; the check needs both"
            )
            assert not bad_front.any(), f"{where}: {int(bad_front.sum())} px of it paint over a front piece"
            assert not bad_back.any(), f"{where}: {int(bad_back.sum())} px of it hidden by a back piece"


# GH #48: (art_civ, age, tech_civ) -> a town-centre art set whose measured slots still
# leave a footprint tile between back and front: Gaia's west Feudal set (its
# age-remapped annexes), Vikings' nors (main at [2, 2]), Incas' Imperial ande
# ([2, 2]) and Cumans' Castle ceas ([0, 2]). Sets whose main slot is [0, 3] or
# [1, 3] (east, medi, ...) have no tile between, so no unit can be sandwiched.
TC_ART_SETS = [(None, 3, None), (11, 3, 11), (21, 5, 21), (33, 4, 33)]


@pytest.mark.parametrize("art", TC_ART_SETS, ids=lambda a: f"civ{a[0]}-age{a[1]}")
def test_each_town_centre_art_set_sandwiches_a_unit_between_its_own_back_and_front(art):
    """Inside the unit's own two columns, as the test above."""
    _require_install()
    entry = unit_sprites.resolve_entry(TOWN_CENTRE, *art)
    assert entry is not unit_sprites.graphic_map()[TOWN_CENTRE], f"{art} draws the Gaia Dark Age set"
    tiles = _tc_unit_tiles(art)
    assert tiles, f"{entry['file_name']}: no footprint tile sorts between its back and front slots"
    for tile in tiles:
        unit = _tc_unit(tile)
        front, back, bad_front, bad_back = _narrowed(
            "stepped", tile, _oracle("stepped", TOWN_CENTRE, unit, True, art=art)[:4]
        )
        where = f"{entry['file_name']}, unit on {tile}"
        assert front.any() or back.any(), f"{where}: the unit overlaps no piece, so this proves nothing"
        assert not bad_front.any(), f"{where}: {int(bad_front.sum())} px of it paint over a front piece"
        assert not bad_back.any(), f"{where}: {int(bad_back.sum())} px of it hidden by a back piece"


def test_the_no_slots_inject_breaks_the_town_centre_oracle():
    """The control: with every piece back on the single anchor tile, the main
    piece paints over the unit, so the back check must catch it."""
    _require_install()
    for tile in _tc_unit_tiles():
        _front, back, bad_front, bad_back, _ = _oracle(
            "stepped", TOWN_CENTRE, _tc_unit(tile), True, inject="no-slots"
        )
        assert back.any()
        assert bad_front.any() or bad_back.any(), f"unit on {tile}: the no-slots inject left the oracle green"


# ---------------------------------------------------------- pasture corners

# Corner name -> (sign of the post's mx, sign of its my).
CORNERS = {"back": (1, -1), "right": (1, 1), "left": (-1, -1), "front": (-1, 1)}


def _post(corner: str) -> tuple[int, dict]:
    pieces = unit_sprites.graphic_map()[PASTURE]["pieces"]
    sx, sy = CORNERS[corner]
    hits = [
        (i, p) for i, p in enumerate(pieces)
        if p["unit_id"] == CORNER_POST and np.sign(p["mx"]) == sx and np.sign(p["my"]) == sy
    ]
    assert len(hits) == 1, f"expected one {corner} corner post in 1897's pieces, found {len(hits)}"
    return hits[0]


def _corner_unit(corner: str, side: str) -> tuple:
    _index, post = _post(corner)
    sx, sy = CORNERS[corner]
    step = CORNER_NUDGE if side == "outside" else -CORNER_NUDGE
    return (WAR_ELEPHANT, CENTRE + post["mx"] + sx * step, CENTRE + post["my"] + sy * step)


def _post_in_front(corner: str, unit: tuple) -> bool:
    """Slot order, or on a shared slot tile, which of the two stands nearer the camera."""
    index, post = _post(corner)
    post_key = _depth_key(_slot_tiles(PASTURE)[index])
    unit_key = _depth_key(_unit_tile(*unit))
    if post_key != unit_key:
        return post_key > unit_key
    _const, ux, uy = unit
    return (uy - ux) < post["my"] - post["mx"]


def _corner_cases():
    for style in ("stepped", "sloped"):
        for corner in CORNERS:
            for side in ("inside", "outside"):
                for order in ("unit-first", "pasture-first"):
                    yield pytest.param(style, corner, side, order, id=f"{style}-{corner}-{side}-{order}")


def _post_check(style: str, corner: str, side: str, unit_first: bool, inject: str | None = None):
    """(overlap, wrong): the unit's ink over the corner post, and the part of
    it where BU matches the wrong side for _post_in_front()."""
    unit = _corner_unit(corner, side)
    index, _piece = _post(corner)
    building = (PASTURE, CENTRE, CENTRE)
    placed = (unit, building) if unit_first else (building, unit)
    patch = None if inject is None else (inject, PASTURE)
    b_img, u_img = _render(style, (building,)), _render(style, (unit,))
    bu_img = _render(style, placed, patch)
    overlap = _unit_mask(style, unit) & _eroded(_piece_ink(style, PASTURE, frozenset({index})))
    if _post_in_front(corner, unit):
        return overlap, overlap & _changed(bu_img, b_img)
    # Other pieces on the post's own slot tile sort by their own edge or depth; the edge-piece test checks those.
    slots = _slot_tiles(PASTURE)
    others = frozenset(i for i, t in enumerate(slots) if t == slots[index] and i != index)
    front_ink = _oracle(style, PASTURE, unit, unit_first)[4]
    return overlap, overlap & ~front_ink & ~_piece_ink(style, PASTURE, others) & _changed(bu_img, u_img)


@pytest.mark.parametrize(("style", "corner", "side", "order"), list(_corner_cases()))
def test_a_unit_at_a_pasture_corner_sorts_against_that_corner_post(style, corner, side, order):
    """Inside the unit's own two columns. Beyond them its ink sorts against
    each column's front tile: the elephant outside the right corner paints
    ~10 px over fence art the slots put in front of it (D1)."""
    _require_install()
    unit_first = order == "unit-first"
    unit = _corner_unit(corner, side)
    tile = _unit_tile(*unit)
    bad_front, bad_back = _narrowed(style, tile, _oracle(style, PASTURE, unit, unit_first)[2:4])
    assert not bad_front.any(), f"{int(bad_front.sum())} px of the unit paint over a front piece"
    assert not bad_back.any(), f"{int(bad_back.sum())} px of the unit hidden by a back piece"
    overlap, wrong = _narrowed(style, tile, _post_check(style, corner, side, unit_first))
    assert overlap.any(), f"the unit {side} the {corner} corner does not overlap its post"
    assert not wrong.any(), f"{int(wrong.sum())} of {int(overlap.sum())} px sort the wrong way against the post"


def _edge(piece: dict, span: int = 4) -> str | None:
    """"back" for a piece on the footprint's back edge only (my = -span/2 or
    mx = +span/2), "front" on its front edge only, None otherwise: a unit
    inside the footprint is in front of the one and behind the other."""
    half = span / 2
    back = np.isclose(piece["my"], -half) or np.isclose(piece["mx"], half)
    front = np.isclose(piece["mx"], -half) or np.isclose(piece["my"], half)
    return None if back == front else ("back" if back else "front")


def _edge_check(style: str, corner: str, unit_first: bool, ordered: bool = True):
    """(back, front, bad_back, bad_front) inside the unit's own two columns,
    for the unit just inside `corner` against the edge pieces on its own tile:
    BU must equal U over a back-edge piece, except where a piece painting after
    the unit covers it, and B over a front-edge piece."""
    unit = _corner_unit(corner, "inside")
    tile = _unit_tile(*unit)
    pieces = unit_sprites.graphic_map()[PASTURE]["pieces"]
    slots = _slot_tiles(PASTURE)
    on_tile = [i for i, t in enumerate(slots) if t == tile]
    edge_ids = {kind: frozenset(i for i in on_tile if _edge(pieces[i]) == kind) for kind in ("back", "front")}
    _const, ux, uy = unit
    nearer = {i for i in on_tile if _edge(pieces[i]) is None and pieces[i]["my"] - pieces[i]["mx"] > uy - ux}
    later = {i for i, t in enumerate(slots) if _depth_key(t) > _depth_key(tile)}
    after_ink = _piece_ink(style, PASTURE, frozenset(later | nearer | edge_ids["front"]))
    building = (PASTURE, CENTRE, CENTRE)
    placed = (unit, building) if unit_first else (building, unit)
    b_img, u_img = _render(style, (building,)), _render(style, (unit,))
    bu_img = _render(style, placed, ordered=ordered)
    mask = _unit_mask(style, unit) & _own_columns(style, tile)
    back = mask & _eroded(_piece_ink(style, PASTURE, edge_ids["back"])) & ~after_ink
    front = mask & _eroded(_piece_ink(style, PASTURE, edge_ids["front"]))
    return back, front, back & _changed(bu_img, u_img), front & _changed(bu_img, b_img)


@pytest.mark.parametrize("unit_first", [True, False], ids=["unit-first", "pasture-first"])
@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_unit_inside_a_pasture_corner_sorts_against_the_edge_pieces_on_its_tile(style, unit_first):
    """TASK-016: a unit on a corner's slot tile stands inside the footprint, so
    the back-edge fences and posts there paint under it and the front-edge ones
    over it, in either list order (render_sprites._sprite_order())."""
    _require_install()
    for corner in CORNERS:
        back, front, bad_back, bad_front = _edge_check(style, corner, unit_first)
        if corner == "back":
            assert back.any(), "the unit inside the back corner overlaps no back-edge piece"
        if corner == "front":
            assert front.any(), "the unit inside the front corner overlaps no front-edge piece"
        assert not bad_back.any(), f"{corner}: {int(bad_back.sum())} of {int(back.sum())} px under a back-edge piece"
        assert not bad_front.any(), f"{corner}: {int(bad_front.sum())} of {int(front.sum())} px over a front-edge piece"


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_list_order_breaks_the_edge_piece_oracle(style):
    """The control: with SUBTILE_SPRITE_ORDER off, the pieces on the unit's
    tile stack by list order, so the back corner's edge pieces cover a unit
    listed first and the unit covers the front corner's listed after them."""
    _require_install()
    assert _edge_check(style, "back", True, ordered=False)[2].any(), "list order left the back corner green"
    assert _edge_check(style, "front", False, ordered=False)[3].any(), "list order left the front corner green"


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_the_no_slots_inject_breaks_the_pasture_oracle(style):
    """The control. Under no-slots every piece paints on the footprint's last
    tile, so the back post and the pieces behind an inside unit move over it.
    The front corner no longer breaks (TASK-016): with no slot the edge rule is
    off, and the post's point depth (4) still sorts after the inside unit (3.8).
    Measured 2026-11-19: back inside and right outside, both list orders."""
    _require_install()
    broken = []
    for corner in CORNERS:
        for side in ("inside", "outside"):
            for unit_first in (True, False):
                *_masks, bad_front, bad_back, _ = _oracle(
                    style, PASTURE, _corner_unit(corner, side), unit_first, inject="no-slots"
                )
                _overlap, wrong = _post_check(style, corner, side, unit_first, inject="no-slots")
                if bad_front.any() or bad_back.any() or wrong.any():
                    broken.append((corner, side, unit_first))
    assert ("back", "inside", False) in broken, f"the no-slots inject broke only {broken}"
    assert ("right", "outside", True) in broken, f"the no-slots inject broke only {broken}"


def test_flat_draws_the_pasture_and_every_corner_unit():
    """Flat has no depth walk, so only presence is checked."""
    _require_install()
    building = (PASTURE, CENTRE, CENTRE)
    terrain, b_img = _render("flat", ()), _render("flat", (building,))
    x0, y0 = _box("flat")[:2]

    def tile_view(img, tx, ty):
        return img[ty * TILE_PX - y0:(ty + 1) * TILE_PX - y0, tx * TILE_PX - x0:(tx + 1) * TILE_PX - x0]

    footprint = (slice(58 * TILE_PX - y0, 62 * TILE_PX - y0), slice(58 * TILE_PX - x0, 62 * TILE_PX - x0))
    assert _changed(b_img[footprint], terrain[footprint]).any(), "the pasture paints nothing in Flat"
    for corner in CORNERS:
        for side in ("inside", "outside"):
            unit = _corner_unit(corner, side)
            tx, ty = _unit_tile(*unit)
            bu_img = _render("flat", (building, unit))
            assert _changed(tile_view(bu_img, tx, ty), tile_view(b_img, tx, ty)).any(), (
                f"the unit {side} the {corner} corner is missing in Flat"
            )


# ------------------------------------------------- units at a building's faces

# TASK-221: (building, unit const, in-front tiles, behind control tile). The
# Barracks covers 60..62 and the town centre 58..61; the first two in-front
# tiles of each are the ones the single anchor got wrong (343 and 14 px, 99 and
# 191 px, measured 2026-10-20; the Barracks' 213 and 4 px on 2026-12-15). The
# Barracks sits on its odd span's parity (x.5): at (61.0, 61.0) it is a
# both-axes tie whose art paints half a tile left of its footprint (TASK-779),
# leaving (62, 63) off its ink. "barracks-tie" is that placement: (59, 61) and
# (59, 60) stand on the art's left face line (TASK-802) and the single anchor
# covers them (446 and 431 px, 2026-12-15); (59, 62) is just in front of it.
FACE_CASES = {
    "barracks": ((BARRACKS, 61.5, 61.5), ARCHER, [(59, 61), (62, 63), (61, 63), (59, 63)], (63, 59)),
    "barracks-tie": ((BARRACKS, 61.0, 61.0), ARCHER, [(59, 61), (59, 60), (59, 62)], (63, 59)),
    "town-centre": ((TOWN_CENTRE, CENTRE, CENTRE), VILLAGER, [(57, 59), (60, 62)], (62, 57)),
}
_SINGLE_ANCHOR_WRONG = 2


def _face_unit(const: int, tile: tuple[int, int]) -> tuple:
    return (const, tile[0] + 0.5, tile[1] + 0.5)


def _face_covered(
    style: str, building: tuple, unit: tuple, unit_first: bool, sliced: bool = True, tie_face: bool = True,
) -> tuple[int, int]:
    """(covered, overlap): the unit's opaque ink the building paints over, and
    the part of that ink lying over the building at all."""
    placed = (unit, building) if unit_first else (building, unit)
    mask = _unit_mask(style, unit)
    overlap = mask & _changed(_render(style, (building,)), _render(style, ()))
    covered = mask & _changed(_render(style, placed, sliced=sliced, tie_face=tie_face), _render(style, (unit,)))
    return int(covered.sum()), int(overlap.sum())


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("case", list(FACE_CASES))
def test_a_unit_in_front_of_a_buildings_face_paints_over_it(case, style):
    """TASK-221: each column of a building paints at its own front tile, so a
    unit in front of either face is not covered, in either list order, and a
    unit behind it still is."""
    _require_install()
    building, unit_const, in_front, behind = FACE_CASES[case]
    for tile in [*in_front, behind]:
        unit = _face_unit(unit_const, tile)
        assert _unit_tile(*unit) == tile
        for unit_first in (True, False):
            covered, overlap = _face_covered(style, building, unit, unit_first)
            where = f"unit on {tile}, {'unit' if unit_first else 'building'} listed first"
            assert overlap, f"{where}: the unit overlaps no building ink, so this proves nothing"
            if tile == behind:
                assert covered, f"{where}: the unit behind the building is not covered"
            else:
                assert not covered, f"{where}: {covered} of {overlap} px covered by the building"


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("case", list(FACE_CASES))
def test_the_single_anchor_revert_breaks_the_face_oracle(case, style):
    """The control: with SPRITE_COLUMN_SLICING off, the whole building paints
    at its front corner and covers a unit at each face."""
    _require_install()
    building, unit_const, in_front, _behind = FACE_CASES[case]
    for tile in in_front[:_SINGLE_ANCHOR_WRONG]:
        for unit_first in (True, False):
            covered, _ = _face_covered(style, building, _face_unit(unit_const, tile), unit_first, sliced=False)
            assert covered, f"unit on {tile}: the single anchor left the face oracle green"


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_the_face_line_revert_breaks_the_tie_face_oracle(style):
    """The tie's own control: with TIE_FACE_LINE_IN_FRONT off, the art's left
    column strips key on the footprint's left column again and cover the
    face-line units (404 to 418 px of 432 to 446, measured 2026-12-15)."""
    _require_install()
    building, unit_const, in_front, _behind = FACE_CASES["barracks-tie"]
    for tile in in_front[:_SINGLE_ANCHOR_WRONG]:
        for unit_first in (True, False):
            covered, _ = _face_covered(style, building, _face_unit(unit_const, tile), unit_first, tie_face=False)
            assert covered, f"unit on {tile}: the half-covered face line left the tie face oracle green"


# (const, art) for buildings drawn alone: slotted composites (town centre art
# sets, pasture) and single-piece ones.
ALONE_CASES = [
    (TOWN_CENTRE, None), *((TOWN_CENTRE, art) for art in TC_ART_SETS), (PASTURE, None), (CASTLE, None),
    (BARRACKS, None),
]


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize(("const", "art"), ALONE_CASES, ids=str)
def test_a_building_drawn_alone_is_byte_identical_to_the_single_anchor(const, art, style):
    """Moved slices paint last at their tile in their pieces' own key order, the
    order the whole pieces painted in, so a building alone on flat ground
    renders exactly as before slicing."""
    _require_install()
    building = ((const, CENTRE, CENTRE),)
    _e, _c, layer = _sprite_layer(style, _scenario(building, GROUND_TERRAIN, art))
    moved = sum(render_sprites.is_moved(d) for v in layer.by_anchor.values() for d, *_ in v)
    assert moved, "no slice moved off its piece's key, so this proves nothing"
    sliced = _render(style, building, art=art)
    single = _render(style, building, art=art, sliced=False)
    assert np.array_equal(sliced, single), f"{int(_changed(sliced, single).sum())} px differ"
