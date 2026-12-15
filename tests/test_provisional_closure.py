"""The provisional layer's unit closure (TASK-031.108, plan B2): a synthetic case
per mechanism, each with a revert control that runs a copy of the walk with the
mechanism removed and must find a mismatch.

tests/test_provisional_layer.py's map gives every unit the same art, whose reach
is the seed's padding, so the seed alone admits everything and no other
mechanism is ever needed there. These maps mix reaches: a tall art at the reach
limit, a small one far inside it, footprints wider than either, and placements
the full walk orders by (player, i) alone. Each mechanism is caught by one
fixed (map, style) below; the identity test also runs a second seed."""

from __future__ import annotations

import inspect
import json
import random
import types
from pathlib import Path

import numpy as np
import provisional_harness as H
import pytest
from test_provisional_layer import POINTS, RESIDUALS, _cache, _case
from test_sprite_edit_bbox import REACH_NAMES, Unit

from descape import asset_source, iso_geometry, render_bbox, sprite_art, unit_sprites
from descape import terrain_palette as tp
from descape.render_cache_provisional import _ProvisionalMixin
from descape.render_units import _sprite_axis_centre
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units

from test_unit_sprites import CONST, FILE_NAME, build_sld

TALL_CANVAS = 2 * unit_sprites.NATIVE_TILE_W  # its reach is the pinned maximum, a tile each way
SMALL = 4243
SMALL_FILE = "t_synthetic_small"
TALL_4 = 33  # 4x4, tall art
TALL_3 = 12  # 3x3, tall art
TALL_8 = 599  # 8x8, tall art
SMALL_8 = 263  # 8x8, small art
MARK_5 = 276  # 5x5, no art
MARK_8 = 637  # 8x8, no art
FARM = 10  # 3x3, a drape only


def _install(tmp_path, monkeypatch, tall_canvas: int, reach: int):
    """The synthetic art: CONST and the TALL_* consts share one square tall
    canvas, SMALL and SMALL_8 a 16 px one; every reach constant pinned to `reach`."""
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(4, canvas=tall_canvas))
    (graphics / f"{SMALL_FILE}.sld").write_bytes(build_sld(4, canvas=16, colour_base=7))
    tall = {"graphic_id": 1, "file_name": FILE_NAME, "angle_count": 4, "mirroring_mode": 6, "frame_count": 1}
    small = dict(tall, graphic_id=2, file_name=SMALL_FILE)
    art = {
        CONST: tall, TALL_3: dict(tall, graphic_id=3), TALL_4: dict(tall, graphic_id=4),
        TALL_8: dict(tall, graphic_id=5), SMALL: small, SMALL_8: dict(small, graphic_id=6),
    }
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: art)
    for name in REACH_NAMES:
        monkeypatch.setattr(unit_sprites, name, reach)
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


@pytest.fixture
def mixed_install(tmp_path, monkeypatch):
    """A tall canvas two tiles wide: its reach, a tile each way, is the maximum."""
    yield from _install(tmp_path, monkeypatch, TALL_CANVAS, TALL_CANVAS // 2)


@pytest.fixture
def wide_install(tmp_path, monkeypatch):
    """A tall canvas six tiles wide, so a 3x3's sprite reaches past its footprint."""
    yield from _install(tmp_path, monkeypatch, 3 * TALL_CANVAS, 3 * TALL_CANVAS // 2)


@pytest.fixture
def small_reach_install(tmp_path, monkeypatch):
    """The reach pinned to the small art's: only SMALL and art-less consts may be placed."""
    yield from _install(tmp_path, monkeypatch, TALL_CANVAS, 8)


def _blank(base: int = 0):
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    mm = scenario.map_manager
    for y in range(mm.map_height):
        for x in range(mm.map_width):
            mm.get_tile(x, y).elevation = base + (x // 7 + y // 5) % 3
    return scenario


def _mixed(seed: int):
    """A random mixed-reach map: small and tall objects stacked on shared tiles
    with tied sub-tile depths, wide footprints of every art kind, small objects
    on a tall 8x8's front tiles (anchors far from its hotspot), and pairs of one
    footprint on two own tiles, the higher player's first in depth order."""
    rng = random.Random(seed)
    scenario = _blank()
    units = scenario.unit_manager.units
    edge = min(scenario.map_manager.map_width, scenario.map_manager.map_height) - 4
    for _ in range(900):
        x, y = rng.randrange(2, edge), rng.randrange(2, edge)
        f, g = rng.choice((0.25, 0.5, 0.75)), rng.choice((0.0, 0.0, 0.25))
        const = rng.choice((SMALL, SMALL, SMALL, CONST))
        for _k in range(rng.choice((1, 1, 2, 3))):
            units[rng.randrange(0, 4)].append(Unit(x + f, y + f - g, const, rotation=float(rng.randrange(4))))
    for _ in range(60):
        x, y = rng.randrange(6, edge - 4), rng.randrange(6, edge - 4)
        const = rng.choice((SMALL_8, TALL_4, MARK_5, FARM, TALL_8))
        off = rng.choice((0.0, 0.0, 0.3, 0.9))
        units[rng.randrange(1, 4)].append(Unit(x + off, y + off / 3, const))
        if const == TALL_8:
            for k in range(4):
                units[rng.randrange(0, 4)].append(Unit(x - 3.5 + k, y + 3.5, SMALL))
    for _ in range(40):
        x, y = rng.randrange(6, edge - 4), rng.randrange(6, edge - 4)
        const = rng.choice((TALL_4, TALL_8))
        units[3].append(Unit(x + 0.1, y + 0.5, const))
        units[1].append(Unit(x - 0.1, y + 0.5, const))
    return scenario


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _target(style: str, base: int = 0):
    """(scenario, mip, chunks, probe cache): the finest level's centre view range on
    a blank map whose far corners hold enough objects to keep the closure under MAX_UNIT_SHARE."""
    scenario = _blank(base)
    for n in range(200):
        x, y = 2 + n % 10, 2 + n // 10 % 10
        scenario.unit_manager.units[n % 4].append(Unit(x + 0.5 + 100 * (n % 2), y + 0.5, SMALL))
    probe = _cache(scenario, style)
    mip = max(probe.mip_levels())
    return scenario, mip, H.view_chunks(probe, mip, H.map_point_px(probe, mip, POINTS["centre"]), 1.0), probe


def _odd_footprints():
    """iso-flat (no elevation slack in the sweep), wide_install: 3x3 tall objects
    at x.75, which paint half a tile past their own tile's diamond, placed left
    of the range where their sprite reaches in and their own tile sits just
    outside the reach padding alone. Returns (scenario, mip, chunks)."""
    scenario, mip, chunks, probe = _target("iso-flat")
    proj = probe._levels[mip].proj
    rect = probe._chunk_range_rect(mip, chunks)
    left, up, right, down = render_bbox._sprite_reach_px(proj)
    reach = proj.half_w * 6  # the wide art's half width on screen
    mm = scenario.map_manager
    bare = {tuple(t) for t in iso_geometry.tiles_in_screen_rect(
        rect[0] - right, rect[1] - down, rect[2] + left, rect[3] + up, mm.map_width, mm.map_height, proj
    ).tolist()}
    placed = 0
    for y in range(4, mm.map_height - 4):
        for x in range(4, mm.map_width - 4):
            ux, uy = x + 0.75, y + 0.75
            px, py = iso_geometry.map_point_to_screen(_sprite_axis_centre(ux, 3), _sprite_axis_centre(uy, 3), 0, proj)
            # Shrunk by 2 px against the art's independent rounding of width and hotspot.
            if (x, y) not in bare and _overlaps((px - reach + 2, py - reach + 2, px + reach - 2, py + reach - 2), rect):
                scenario.unit_manager.units[1 + placed % 3].append(Unit(ux, uy, TALL_3))
                placed += 1
    assert placed, "vacuous: no odd footprint lands in the margin's window"
    return scenario, mip, chunks


def _raised_slabs():
    """Sloped, small_reach_install: 8x8 art-less slabs at the projection's top
    elevation (the sweep reaches no higher) whose bbox reaches the range only
    through extra_top, the raised top every footprint gets. With the real
    reaches the seed's downward padding takes their own tiles anyway.
    Returns (scenario, mip, chunks)."""
    scenario, mip, chunks, probe = _target("sloped", iso_geometry.MAX_ELEVATION - 2)
    lvl = probe._levels[mip]
    rect = probe._chunk_range_rect(mip, chunks)
    extra_top = probe._level_extra_top(lvl)
    mm = scenario.map_manager
    top = probe._levels[mip].proj.max_elev
    placed = 0
    for y in range(4, mm.map_height - 4):
        for x in range(4, mm.map_width - 4):
            unit = Unit(x + 0.5, y + 0.5, MARK_8)
            if probe.elevations[y, x] != top:
                continue
            raised = render_bbox._building_bbox_for(unit, mm.map_width, mm.map_height, lvl.proj, probe.elevations, extra_top)
            flat = render_bbox._building_bbox_for(unit, mm.map_width, mm.map_height, lvl.proj, probe.elevations, 0)
            if _overlaps(raised, rect) and not _overlaps(flat, rect):
                scenario.unit_manager.units[1 + placed % 3].append(unit)
                placed += 1
    assert placed, "vacuous: no slab reaches the range through extra_top alone"
    return scenario, mip, chunks


def _mutate(cache, old: str, new: str) -> None:
    """Binds to `cache` alone a copy of the closure (walk and pads) with `old` replaced by `new`."""
    path = inspect.getsourcefile(_ProvisionalMixin)
    with open(path, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, f"the mutant's anchor is not in the walk exactly once: {old!r}"
    # The real module's name: the copy's dataclass resolves its module through sys.modules.
    ns: dict = {"__name__": _ProvisionalMixin.__module__}
    exec(compile(src.replace(old, new), path, "exec"), ns)  # noqa: S102 (own source)
    mixin = ns["_ProvisionalMixin"]
    cache._provisional_walk = types.MethodType(mixin._provisional_walk, cache)
    cache._closure_pads = types.MethodType(mixin._closure_pads, cache)


def _mismatches(scenario, style: str, cases, mutant=None) -> tuple[int, list[str]]:
    """(view jobs installed, every mismatch) over `cases`, (mip, chunks) pairs."""
    P, F = _cache(scenario, style), _cache(scenario, style)
    if mutant is not None:
        _mutate(P, *mutant)
    built, bad = 0, []
    for mip, chunks in cases:
        found = _case(P, F, mip, chunks)
        if found is not None:
            built += 1
            bad += [f"mip {mip} chunks {chunks}: {m}" for m in found]
    return built, bad


def _views(scenario, style: str) -> list:
    """Every level's view ranges at the standard points plus the densest window, both residuals."""
    cache = _cache(scenario, style)
    points = [*POINTS.values(), H.densest_point(scenario)]
    return [
        (mip, H.view_chunks(cache, mip, H.map_point_px(cache, mip, point), residual))
        for mip in cache.mip_levels() for point in points for residual in RESIDUALS
    ]


def _mixed_views():
    scenario = _mixed(8)
    return scenario, _views(scenario, "stepped")


def _single(build):
    scenario, mip, chunks = build()
    return scenario, [(mip, chunks)]


# Each case: (its art fixture, style, a builder of (scenario, [(mip, chunks)])).
CASES = {
    "mixed": ("mixed_install", "stepped", _mixed_views),
    "odd": ("wide_install", "iso-flat", lambda: _single(_odd_footprints)),
    "slab": ("small_reach_install", "sloped", lambda: _single(_raised_slabs)),
}


@pytest.mark.usefixtures("mixed_install")
@pytest.mark.parametrize("seed", (7, 8))
@pytest.mark.parametrize("style", ("stepped", "sloped", "iso-flat"))
def test_a_mixed_reach_map_equals_the_full_level_on_every_range_tile(style, seed) -> None:
    scenario = _mixed(seed)
    built, bad = _mismatches(scenario, style, _views(scenario, style))
    assert built >= 12, f"vacuous: only {built} view jobs installed"
    assert not bad, "\n".join(bad[:20])


@pytest.mark.parametrize("case", ("odd", "slab"))
def test_the_constructed_edge_cases_equal_the_full_level(case, request) -> None:
    fixture, style, build = CASES[case]
    request.getfixturevalue(fixture)
    scenario, cases = build()
    built, bad = _mismatches(scenario, style, cases)
    assert built == 1
    assert not bad, "\n".join(bad[:20])


def _all_game_spans() -> set:
    """Every footprint span any game's render data declares."""
    out: set = set()
    for path in Path(tp.__file__).parent.rglob("unit_render_data.json"):
        data = json.loads(path.read_text())
        for key in ("buildings", "object_spans", "blocker_spans", "fish_spans", "doodad_spans", "static_spans"):
            out.update(tuple(span) for span in data.get(key, {}).values())
    return out


def test_the_seed_padding_holds_every_own_bbox_raised_or_not(monkeypatch) -> None:
    """Why the need sweep is the bare range: under the least reach of any game,
    per side, every footprint span's own bbox, raised by any extra_top up to the
    elevation span, lies inside its own tile's swept bounds padded by the seed, so
    the seed takes the unit of any own bbox reaching the range. A reach cut or a
    larger span breaks this, and the sweep then needs extending down by extra_top."""
    stock = (
        unit_sprites.MAX_SPRITE_REACH_LEFT, unit_sprites.MAX_SPRITE_REACH_RIGHT,
        unit_sprites.MAX_SPRITE_REACH_UP, unit_sprites.MAX_SPRITE_REACH_DOWN,
    )
    reaches = [stock if r is None else r for r in sprite_art._REACH_BY_GAME.values()]
    monkeypatch.setattr(unit_sprites, "sprite_reach", lambda: tuple(min(side) for side in zip(*reaches, strict=True)))
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    w, h = scenario.map_manager.map_width, scenario.map_manager.map_height
    spans: dict = {}
    for table in (tp.BUILDING_TILE_SPANS, tp.OBJECT_TILE_SPANS, tp.BLOCKER_TILE_SPANS, tp.FISH_TILE_SPANS,
                  tp.DOODAD_TILE_SPANS, tp.STATIC_TILE_SPANS):
        for const, span in table.items():
            spans.setdefault(tuple(span), const)
    assert _all_game_spans() <= set(spans), "a game declares a span the active tables lack: place it here"
    assert (8, 8) in spans, "vacuous: the largest footprint is missing from the span tables"
    checked, short = 0, []
    for style in ("stepped", "sloped", "iso-flat"):
        cache = _cache(scenario, style)
        for mip in cache.mip_levels():
            proj = cache._levels[mip].proj
            left, up, right, down = cache._closure_pads(proj)
            elev_span = (proj.max_elev - proj.min_elev) * proj.elev_step
            for elev in (proj.min_elev, proj.max_elev):
                elevations = np.full((h, w), elev)
                for extra_top in (0, elev_span):
                    for const in spans.values():
                        for fx, fy in ((0.0, 0.0), (0.5, 0.25), (0.99, 0.99), (0.0, 0.99), (0.99, 0.0)):
                            unit = Unit(w // 2 + fx, h // 2 + fy, const)
                            bbox = render_bbox._building_bbox_for(unit, w, h, proj, elevations, extra_top)
                            if bbox is None:
                                continue
                            tx0, ty0, tx1, ty1 = iso_geometry.tile_screen_bounds_swept(int(unit.x), int(unit.y), proj)
                            checked += 1
                            if not (tx0 - left <= bbox[0] and ty0 - up <= bbox[1]
                                    and bbox[2] <= tx1 + right and bbox[3] <= ty1 + down):
                                short.append((style, mip, const, fx, fy, elev, extra_top, bbox))
    assert checked > 1000
    assert not short, short[:10]


# Each mechanism: the source it removes, the replacement, and the case that needs it.
MECHANISMS = {
    # A need tile's footprint bucket brings in the units standing over it from other own tiles.
    "bucket": ("for unit, _colour in by_tile.get(tile, ()):", "for unit, _colour in ():", "mixed"),
    # A key whose bbox union reaches the range is needed at all.
    "need": ("if tile not in need and _overlaps(box, rect):", "if False:", "mixed"),
    # The union, not each part: an own bbox overlapping in x and a sprite bbox in y.
    "union": ("if tile not in need and _overlaps(box, rect):", "if tile not in need and _overlaps(bbox, rect):", "mixed"),
    # A sprite piece's anchor away from its own tile (a tall 8x8's front tiles).
    "anchor": ("grow(anchor, bbox)", "pass", "mixed"),
    # A footprint's own bbox.
    "own": ("grow((int(unit.x), int(unit.y)), bbox)", "pass", "mixed"),
    # The insertion merge is order dependent: one footprint on two own tiles.
    "sort": ("ordered = sorted(picked.values(), key=lambda e: (e[0], e[1]))", "ordered = list(picked.values())", "mixed"),
    # The seed's extra tile: an odd footprint's paint point half a tile off its own tile.
    "margin": ("mx, my = 2 * proj.half_w, 2 * proj.half_h", "mx, my = 0, 0", "odd"),
}


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_revert_control_each_closure_mechanism_is_needed(mechanism, request) -> None:
    old, new, case = MECHANISMS[mechanism]
    fixture, style, build = CASES[case]
    request.getfixturevalue(fixture)
    scenario, cases = build()
    _built, bad = _mismatches(scenario, style, cases, mutant=(old, new))
    assert bad, f"the closure without its {mechanism} mechanism still matched: the case is vacuous"

