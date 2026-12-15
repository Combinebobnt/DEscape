"""A memo-built SpriteLayer must equal a fresh sprite_draws_by_anchor() after
any edit, and must actually reuse the contributions the edit didn't touch
(2026-09-25 sprite-contribution memo plan, Step 5).

Every case builds a memo on the starting state, applies one change, walks
again with that memo, and compares against a memo-free walk of the changed
state. Draws are compared by pixels and hotspot rather than identity, since
a fresh resolve may hand back a different (equal) SpriteDraw object. The
reuse half counts _resolve_unit_sprite() calls: a memo that re-resolved
everything would still match, so equality alone would pass vacuously.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_sprite_edit_bbox import CONST, Unit, sprite_install  # noqa: F401 -- fixture

from descape import iso_geometry, render_iso, render_paint, render_sloped, render_sprites, unit_kind, unit_sprites
from descape.render_cache import IsoChunkCache, SlopedChunkCache
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.terrain_palette import BUILDING_TILE_SPANS, FOUNDATION_TERRAIN
from descape.unit_filter import UnitFilter
from descape.view_layers import LayerState
from testkit.render_family import set_render_global

# A const with a foundation terrain and no sprite in the fixture's graphic map: a farm.
FARM = min(c for c in FOUNDATION_TERRAIN if c not in render_sprites.DRAPED_SPRITE_CONSTS)
NO_ART = 999_999
_DEFAULT_LAYERS = LayerState()

# Every test reads the fixture's synthetic install.
pytestmark = pytest.mark.usefixtures("sprite_install")


def _scenario():
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in scenario.map_manager.terrain:
        tile.elevation = 2
    units = scenario.unit_manager.units
    units[1] += [Unit(40.5, 40.5, CONST), Unit(44.5, 41.5, CONST, rotation=1.0), Unit(50.0, 50.0, FARM)]
    units[2] += [Unit(60.25, 60.75, CONST), Unit(62.5, 62.5, NO_ART)]
    units[0] += [Unit(70.5, 70.5, CONST)]
    return scenario


def _elevations(scenario) -> np.ndarray:
    mm = scenario.map_manager
    return np.array([[int(mm.get_tile(x, y).elevation) for x in range(mm.map_width)] for y in range(mm.map_height)])


class _Style:
    """Stepped or Sloped walk arguments, re-derived from the scenario on demand."""

    def __init__(self, sloped: bool, scenario):
        self.sloped = sloped
        self.scenario = scenario
        _, self.proj = render_iso.elevations_and_proj(scenario)
        if sloped:
            _, _, self.proj = render_sloped.sloped_elevations_and_proj(scenario)

    def args(self):
        elevations = _elevations(self.scenario)
        corner_rise = (
            iso_geometry.corner_rise_px(elevations, self.proj, rule=render_sloped.SLOPE_CORNER_RULE) if self.sloped else None
        )
        return elevations, corner_rise, iso_geometry.tile_folds(elevations) if self.sloped else None


def _normalized(layer: render_sprites.SpriteLayer):
    by_anchor = {
        key: [
            (type(d), getattr(d, "key", None), d.rgba.shape, d.rgba.tobytes(), d.hotspot_x, d.hotspot_y, x, y, rise, order)
            for d, x, y, rise, order in ((render_sprites.unpack(e[0]), *e[1:]) for e in draws)
        ]
        for key, draws in layer.by_anchor.items()
    }
    return by_anchor, layer.bboxes, layer.skip_ids, layer.farm_by_tile


class _ResolveCounter:
    def __init__(self, monkeypatch):
        self.calls = 0
        real = render_sprites._resolve_unit_sprite

        def counted(*args, **kwargs):
            self.calls += 1
            return real(*args, **kwargs)

        set_render_global(monkeypatch, "_resolve_unit_sprite", counted)


def _walk(
    style: _Style, memo, unit_filter=UnitFilter(), with_farms=True, tree_scale=1.0, hero_glow=False,
    wall_alpha=1.0,
):
    elevations, corner_rise, fold = style.args()
    return render_paint._drain(render_sprites.sprite_draws_by_anchor_sliced(
        style.scenario, style.proj, elevations, unit_filter, corner_rise, with_farms, tree_scale, hero_glow,
        wall_alpha, memo=memo, fold=fold,
    ))


def _fresh(
    style: _Style, unit_filter=UnitFilter(), with_farms=True, tree_scale=1.0, hero_glow=False,
    wall_alpha=1.0,
):
    elevations, corner_rise, fold = style.args()
    return render_sprites.sprite_draws_by_anchor(
        style.scenario, style.proj, elevations, unit_filter, corner_rise, with_farms, tree_scale, hero_glow,
        wall_alpha, fold=fold,
    )


def _units(scenario):
    return scenario.unit_manager.units


def _move(s):
    _units(s)[1][0].x += 1.0


def _rotate(s):
    _units(s)[1][1].rotation = 2.0


def _const_change(s):
    _units(s)[2][1].unit_const = CONST


def _const_to_farm(s):
    _units(s)[1][0].unit_const = FARM


def _reassign(s):
    _units(s)[3].append(_units(s)[1].pop(0))


def _elevation_under_unit(s):
    s.map_manager.get_tile(40, 40).elevation = 3


def _elevation_beside_unit(s):
    # A neighbour's elevation moves Sloped's corners under (40, 40), never Stepped's own tile.
    s.map_manager.get_tile(41, 41).elevation = 3


def _player_color(s):
    colors = list(s.player_colors)
    colors[1] = (1, 2, 3)
    s.player_colors = tuple(colors)


def _team_index(s):
    indices = list(s.team_indices)
    indices[2] = (indices[2] + 1) % 8
    s.team_indices = tuple(indices)


def _player_art(s):
    # GH #48: player 2's (art_civ, age, tech_civ); the resolver draws by it, so the memo must miss.
    art = list(s.player_art)
    art[2] = (6, 4, 6)
    s.player_art = tuple(art)


def _tech_civ(s):
    # TASK-205: only the tech civ changes (Armenians' Fortified Church), so only the key's third element can miss.
    art = list(s.player_art)
    art[2] = (*art[2][:2], 44)
    s.player_art = tuple(art)


def _status_to_remove(s):
    _units(s)[1][0].status = 7  # Remove: the unit now draws faded


def _delete(s):
    del _units(s)[2][0]


def _add(s):
    _units(s)[1].append(Unit(80.5, 80.5, CONST))


# (edit, resolves expected on the second walk: Stepped, Sloped)
EDITS = {
    "none": (lambda s: None, 0, 0),
    "move": (_move, 1, 1),
    "rotate": (_rotate, 1, 1),
    "const_change": (_const_change, 1, 1),
    "const_to_farm": (_const_to_farm, 1, 1),
    "reassign": (_reassign, 1, 1),
    # TASK-050: a height-only miss re-anchors the memoized contribution, no resolve.
    "elevation_under_unit": (_elevation_under_unit, 0, 0),
    "elevation_beside_unit": (_elevation_beside_unit, 0, 0),
    "player_color": (_player_color, 3, 3),
    "team_index": (_team_index, 2, 2),
    "player_art": (_player_art, 2, 2),
    "tech_civ": (_tech_civ, 2, 2),
    "status_to_remove": (_status_to_remove, 1, 1),
    "delete": (_delete, 0, 0),
    "add": (_add, 1, 1),
}


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
@pytest.mark.parametrize("edit", list(EDITS))
@pytest.mark.quick_keep(edit="none", sloped=False)
@pytest.mark.quick_keep(edit="add", sloped=True)
def test_memo_layer_equals_a_fresh_one_and_resolves_only_the_edited_units(monkeypatch, sloped, edit):
    scenario = _scenario()
    style = _Style(sloped, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    fn, stepped_misses, sloped_misses = EDITS[edit]
    fn(scenario)
    counter = _ResolveCounter(monkeypatch)
    layer, new_memo = _walk(style, memo)
    assert counter.calls == (sloped_misses if sloped else stepped_misses)
    assert _normalized(layer) == _normalized(_fresh(style))
    assert set(new_memo.entries) == {id(u) for units in _units(scenario) for u in units}


@pytest.mark.parametrize("omit_fold", [False, True], ids=["real", "inject-omitted-fold"])
def test_a_fold_flip_with_no_corner_change_reanchors_the_unit(monkeypatch, omit_fold):
    """TASK-008: lowering (41, 39) flips (40, 40)'s Sloped fold to NW-SE and
    moves none of its corners, so only the key's fold bit can miss; TASK-050
    re-anchors that height-only miss rather than resolving it. The inject
    re-anchors with no fold, and the layer comparison must catch it."""
    scenario = _scenario()
    hill = [(41, 40), (39, 41), (41, 39)]
    for tile in hill:
        scenario.map_manager.get_tile(*tile).elevation = 3
    style = _Style(True, scenario)
    _elevations_before, corners_before, fold_before = style.args()
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    scenario.map_manager.get_tile(*hill[-1]).elevation = 2
    _elevations_after, corners_after, fold_after = style.args()
    assert np.array_equal(corners_before[40:42, 40:42], corners_after[40:42, 40:42]), "the fixture moved a corner"
    assert (bool(fold_before[40, 40]), bool(fold_after[40, 40])) == (False, True), "the fixture did not flip the fold"
    old_key = memo.entries[id(_units(scenario)[1][0])][1]
    if omit_fold:
        real = render_sprites._reanchor_contribution
        set_render_global(
            monkeypatch, "_reanchor_contribution",
            lambda c, unit, proj, elevations, corner_rise, _fold, ctx: real(
                c, unit, proj, elevations, corner_rise, None, ctx
            ),
        )
    counter = _ResolveCounter(monkeypatch)
    layer, new_memo = _walk(style, memo)
    assert counter.calls == 0
    new_key = new_memo.entries[id(_units(scenario)[1][0])][1]
    assert old_key[-1][-1] != new_key[-1][-1], "the fold bit must be in the height sample"
    assert (_normalized(layer) == _normalized(_fresh(style))) is not omit_fold


def test_the_fixture_draws_real_sprites_and_a_farm():
    """Non-vacuity: the cases above compare layers that actually hold sprites and a farm."""
    layer = _fresh(_Style(False, _scenario()))
    assert sum(len(d) for d in layer.by_anchor.values()) == 4
    assert layer.farm_by_tile


def test_a_wall_override_change_reresolves_the_unit(monkeypatch):
    scenario = _scenario()
    style = _Style(False, scenario)
    overrides: dict = {}
    set_render_global(monkeypatch, "wall_variant_rotation_overrides", lambda _s: overrides)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    overrides[(1, 0)] = 3.0
    counter = _ResolveCounter(monkeypatch)
    layer, _ = _walk(style, memo)
    assert counter.calls == 1
    assert _normalized(layer) == _normalized(_fresh(style))


def test_a_filter_change_matches_fresh_without_reresolving(monkeypatch):
    """The filter is evaluated per walk, outside the memo, so hiding and
    re-showing a player costs no resolves at all."""
    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    hide = UnitFilter(players=frozenset({0, 2}))
    counter = _ResolveCounter(monkeypatch)
    hidden, hidden_memo = _walk(style, memo, unit_filter=hide)
    shown, _ = _walk(style, hidden_memo)
    assert counter.calls == 0
    assert hidden_memo.entries.keys() == memo.entries.keys()
    assert _normalized(hidden) == _normalized(_fresh(style, unit_filter=hide))
    assert _normalized(shown) == _normalized(_fresh(style))


@pytest.mark.parametrize(
    "toggle",
    [{"with_farms": False}, {"tree_scale": 0.5}, {"hero_glow": True}, {"wall_alpha": 0.5}],
    ids=["farm_overlay", "small_trees", "hero_glow", "translucent_walls"],
)
def test_a_layer_toggle_matches_fresh(monkeypatch, toggle):
    """Each build-time layer field is a memo invariant: flipping it must
    re-resolve rather than serve the old art. CONST is patched into the tree,
    hero and wall sets so those toggles change pixels at all."""
    set_render_global(monkeypatch, "TREE_UNIT_IDS", frozenset({CONST}))
    set_render_global(monkeypatch, "HERO_GLOW_CONSTS", frozenset({CONST}))
    monkeypatch.setattr(unit_kind, "wall_consts", lambda: frozenset({CONST}))
    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    toggled, _ = _walk(style, memo, **toggle)
    fresh = _fresh(style, **toggle)
    assert _normalized(fresh) != _normalized(_fresh(style)), "the toggle must change the layer"
    assert _normalized(toggled) == _normalized(fresh)


def test_a_reused_id_with_a_different_unit_is_a_miss(monkeypatch):
    """An entry whose unit isn't this one (id reuse after a delete) must not
    be served. Injected, since the memo's own reference keeps the id alive."""
    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    target = _units(scenario)[1][0]
    _unit, key, _contribution = memo.entries[id(target)]
    bogus = render_sprites.make_contribution(id(target), {}, {}, {})
    memo.entries[id(target)] = (Unit(target.x, target.y, CONST), key, bogus)
    counter = _ResolveCounter(monkeypatch)
    layer, _ = _walk(style, memo)
    assert counter.calls == 1
    assert _normalized(layer) == _normalized(_fresh(style))


def test_a_contribution_keeps_its_anchors_bboxes_and_farms_in_order():
    """The flat contribution (TASK-031.86) reads back what it was built from, anchor order included."""
    draws = {(5, 4): [("a", 1, 2, 3, 0.5), ("b", 1, 2, 3, 0.5)], (3, 9): [("c", 4, 5, 6, -1.0)]}
    boxes = {(5, 4): (0, 0, 8, 8), (3, 9): (1, 2, 3, 4)}
    farms = {(7, 7): (None, (1, 2, 3), 0)}
    c = render_sprites.make_contribution(42, draws, boxes, farms)
    assert type(c) is tuple
    got = (c[0], render_sprites.contribution_by_anchor(c), render_sprites.contribution_bboxes(c), render_sprites.contribution_farm_tiles(c))
    assert got == (42, draws, boxes, farms)
    assert list(render_sprites.contribution_by_anchor(c)) == list(render_sprites.contribution_bboxes(c)) == [(5, 4), (3, 9)]
    farm_only = render_sprites.make_contribution(1, {}, {}, farms)
    assert render_sprites.contribution_by_anchor(farm_only) == {}
    assert render_sprites.contribution_farm_tiles(farm_only) == farms
    assert render_sprites.make_contribution(1, draws, boxes, {})[1] == ()


def test_the_memo_holds_no_per_unit_containers():
    """Each memo contribution is one flat tuple of shared entries (TASK-031.86: the
    per-unit dicts and lists were most of what a full collection walked), and a built
    layer's values are tuples (TASK-031.106), so nothing can mutate them; the no-alias
    merge is pinned in test_sprite_anchor_freeze.py."""
    scenario = _scenario()
    style = _Style(False, scenario)
    layer, memo = _walk(style, render_sprites.SpriteMemo())
    contributions = [c for _unit, _key, c in memo.entries.values() if c is not None]
    assert any(len(c) > 2 for c in contributions) and any(c[1] for c in contributions)
    for c in contributions:
        assert type(c) is tuple and type(c[1]) is tuple, c
        assert not any(isinstance(x, (dict, list)) for x in c[2:]), c
    assert all(type(entries) is tuple for entries in layer.by_anchor.values())


def test_no_memo_returns_the_layer_alone():
    style = _Style(False, _scenario())
    assert isinstance(_walk(style, None), render_sprites.SpriteLayer)


def _cache(sloped: bool, scenario, layers=_DEFAULT_LAYERS):
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if sloped:
        elevations, corner_rise, proj = render_sloped.sloped_elevations_and_proj(scenario)
        return SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=True, layers=layers)
    elevations, proj = render_iso.elevations_and_proj(scenario)
    return IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True, layers=layers)


def _cache_layer(cache, sloped: bool) -> render_sprites.SpriteLayer:
    return cache.sprites if sloped else cache._level(0).sprites


def _cache_fresh(cache, sloped: bool) -> render_sprites.SpriteLayer:
    proj = cache.proj if sloped else cache._levels[0].proj
    return render_sprites.sprite_draws_by_anchor(
        cache.scenario, proj, cache.elevations, cache.unit_filter,
        corner_rise=cache.corner_rise if sloped else None, with_farms=cache.layers.farm_overlay,
        tree_scale=cache.layers.tree_scale, hero_glow=cache.layers.hero_glow,
    )


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_the_caches_wholesale_rebuild_reuses_the_memo(monkeypatch, sloped):
    scenario = _scenario()
    cache = _cache(sloped, scenario)
    _cache_layer(cache, sloped)
    _move(scenario)
    counter = _ResolveCounter(monkeypatch)
    cache.invalidate_units()
    layer = _cache_layer(cache, sloped)
    assert counter.calls == 1
    assert _normalized(layer) == _normalized(_cache_fresh(cache, sloped))


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_the_caches_layer_toggle_rebuilds_against_the_new_layers(monkeypatch, sloped):
    set_render_global(monkeypatch, "TREE_UNIT_IDS", frozenset({CONST}))
    scenario = _scenario()
    cache = _cache(sloped, scenario)
    before = _normalized(_cache_layer(cache, sloped))
    cache.set_layers(LayerState(small_trees=True))
    after = _normalized(_cache_layer(cache, sloped))
    assert after != before
    assert after == _normalized(_cache_fresh(cache, sloped))


def test_the_warm_installs_its_memo(monkeypatch):
    scenario = _scenario()
    cache = _cache(False, scenario)
    mip = next(m for m in cache.mip_levels() if m != 0)
    job = cache.level_warm_job(mip)
    assert job.install(render_paint._drain(job.gen)) is True
    assert cache._levels[mip].memo is not None and cache._levels[mip].memo.entries
    _move(scenario)
    cache.invalidate_units()
    counter = _ResolveCounter(monkeypatch)
    cache._level(mip)
    assert counter.calls == 1


def test_sprites_off_drops_the_memo():
    scenario = _scenario()
    cache = _cache(False, scenario)
    cache._level(0)
    cache.set_sprites_enabled(False)
    assert cache._levels[0].memo is None
    sloped = _cache(True, scenario)
    sloped.set_sprites_enabled(False)
    assert sloped._sprite_memo is None


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_a_garrison_link_reresolves_its_host_alone(monkeypatch, sloped):
    """GH #203: a host draws its garrison flag while another unit names it,
    which no field of the host carries, so garrison_host_ids() is in the key.
    A link and an unload each re-resolve the host only: under the default
    filter the occupant draws the same either way."""
    entry = dict(unit_sprites.graphic_map()[CONST])
    entry["garrison_flags"] = [
        {"unit_id": CONST, "file_name": entry["file_name"], "angle_count": 1, "frame_count": 1, "dx": 0, "dy": -40},
    ]
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: {CONST: entry})
    scenario = _scenario()
    host, occupant = _units(scenario)[1][0], _units(scenario)[2][0]
    host.reference_id, occupant.reference_id, occupant.garrisoned_in_id = 500, 501, -1
    style = _Style(sloped, scenario)
    unlinked = _normalized(_fresh(style))
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    counter = _ResolveCounter(monkeypatch)
    for link in (host.reference_id, -1):
        # UnitEditModel.set_garrisoned_in() bumps unit_gen, which garrison_host_ids() is memoized on.
        occupant.garrisoned_in_id = link
        scenario.unit_gen += 1
        counter.calls = 0
        layer, memo = _walk(style, memo)
        assert counter.calls == 1, link
        assert _normalized(layer) == _normalized(_fresh(style))
        assert (_normalized(layer) == unlinked) == (link == -1), "the link must change the layer"


def test_patch_area_counts_what_patch_recomposites(monkeypatch):
    """viewer._if_spliceable() prices the eager patch with patch_area(); it
    must be exactly the pixel count patch() hands to _composite_rect()."""
    scenario = _scenario()
    cache = _cache(False, scenario)
    w, h = cache.canvas_dims(0)
    cache.render_rect(0, 0, w // 2, h // 2, mip=0)
    other = next(m for m in cache.mip_levels() if m != 0)
    ow, oh = cache.canvas_dims(other)
    cache.render_rect(0, 0, ow, oh, mip=other)
    bbox = (w // 5, h // 5, w * 3 // 5, h * 2 // 5)
    composited = []
    real = cache._composite_rect

    def counted(mip, x0, y0, x1, y1):
        composited.append((x1 - x0) * (y1 - y0))
        return real(mip, x0, y0, x1, y1)

    monkeypatch.setattr(cache, "_composite_rect", counted)
    expected = cache.patch_area(bbox)
    cache.patch(bbox, elevation_changed=set())
    assert expected == sum(composited) > 0


def test_a_mod_art_generation_change_invalidates_the_memo(monkeypatch):
    """Which file draws a stem can change under the memo (TASK-378's Mod Art
    toggle or a Settings opt-out); mod_graphics.generation() is an invariant,
    so every unit re-resolves rather than serving the old art."""
    from descape import mod_graphics

    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    counter = _ResolveCounter(monkeypatch)
    _walk(style, render_sprites.SpriteMemo())
    misses, counter.calls = counter.calls, 0
    _walk(style, memo)
    assert counter.calls == 0 < misses
    mod_graphics.set_enabled(True)
    _walk(style, memo)
    assert counter.calls == misses


def test_a_game_data_generation_change_invalidates_the_memo(monkeypatch):
    """A data mod (GH #58) or a dataset switch changes the tables a sprite
    resolves from; game_dataset.generation() is an invariant, so every unit re-resolves."""
    from descape import game_dataset

    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    counter = _ResolveCounter(monkeypatch)
    _walk(style, render_sprites.SpriteMemo())
    misses, counter.calls = counter.calls, 0
    _walk(style, memo)
    assert counter.calls == 0 < misses
    monkeypatch.setattr(game_dataset, "_generation", game_dataset.generation() + 1)
    _walk(style, memo)
    assert counter.calls == misses


def test_a_smooth_shrink_change_invalidates_the_memo(monkeypatch):
    """Graphics Quality across Potato and Default switches box-filtered
    shrinking (GH #254); set_smooth_shrink() bumps hi_res_generation(), an
    invariant, so every unit re-resolves rather than serving the other
    filter's art."""
    from descape import unit_sprites

    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    counter = _ResolveCounter(monkeypatch)
    _walk(style, render_sprites.SpriteMemo())
    misses, counter.calls = counter.calls, 0
    _walk(style, memo)
    assert counter.calls == 0 < misses
    unit_sprites.set_smooth_shrink(True)
    _walk(style, memo)
    assert counter.calls == misses


def test_a_column_slicing_flip_invalidates_the_memo(monkeypatch):
    """SPRITE_COLUMN_SLICING (TASK-221) is an invariant, so the revert switch
    never serves a contribution sliced under the other setting."""
    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    counter = _ResolveCounter(monkeypatch)
    _walk(style, render_sprites.SpriteMemo())
    misses, counter.calls = counter.calls, 0
    _walk(style, memo)
    assert counter.calls == 0 < misses
    set_render_global(monkeypatch, "SPRITE_COLUMN_SLICING", not render_sprites.SPRITE_COLUMN_SLICING)
    _walk(style, memo)
    assert counter.calls == misses


def _raise_all(s, by=1):
    for tile in s.map_manager.terrain:
        tile.elevation += by


def _draws_by_unit(memo, unit):
    contribution = memo.entries[id(unit)][2]
    return [e for _key, _bbox, start, stop in render_sprites.contribution_runs(contribution) for e in contribution[start:stop]]


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
@pytest.mark.parametrize("multi_tile", [False, True], ids=["one_tile", "sliced"])
def test_a_height_only_edit_reanchors_every_unit_without_resolving(monkeypatch, sloped, multi_tile):
    """TASK-050: a whole-map raise plus a hill under one unit misses every key
    in its height sample alone. The walk resolves nothing, matches a fresh
    layer, moves the sprites, and reuses each draw object (column slices
    included) rather than an equal copy."""
    if multi_tile:
        monkeypatch.setitem(BUILDING_TILE_SPANS, CONST, (3, 3))
    scenario = _scenario()
    style = _Style(sloped, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    if multi_tile:
        moved = [e for u in _units(scenario)[1][:1] for e in _draws_by_unit(memo, u)]
        assert any(render_sprites.is_moved(e[0]) for e in moved), "the fixture must slice"
    _raise_all(scenario)
    scenario.map_manager.get_tile(60, 60).elevation += 1  # under the fractional-point unit
    counter = _ResolveCounter(monkeypatch)
    layer, new_memo = _walk(style, memo)
    assert counter.calls == 0
    assert _normalized(layer) == _normalized(_fresh(style))
    sprite_units = [u for units in _units(scenario) for u in units if memo.entries[id(u)][2] is not None]
    lifted = 0
    for unit in sprite_units:
        old, new = _draws_by_unit(memo, unit), _draws_by_unit(new_memo, unit)
        assert [o[0] for o in old] == [n[0] for n in new] and all(o[0] is n[0] for o, n in zip(old, new, strict=True))
        lifted += any(o[2] != n[2] for o, n in zip(old, new, strict=True))
    assert lifted >= 3, "the edit must actually move the sprites it claims to re-anchor"


@pytest.mark.parametrize("look", ["ghost", "wall_override"])
@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_a_height_and_look_change_on_one_unit_still_resolves(monkeypatch, sloped, look):
    scenario = _scenario()
    style = _Style(sloped, scenario)
    overrides: dict = {}
    set_render_global(monkeypatch, "wall_variant_rotation_overrides", lambda _s: overrides)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    _elevation_under_unit(scenario)
    if look == "ghost":
        _units(scenario)[1][0].status = 7
    else:
        overrides[(1, 0)] = 3.0
    counter = _ResolveCounter(monkeypatch)
    layer, _ = _walk(style, memo)
    assert counter.calls == 1
    assert _normalized(layer) == _normalized(_fresh(style))


def test_an_unsampleable_height_resolves(monkeypatch):
    """A key whose height sample is None (an index the resolver would fail
    on) never re-anchors: the resolver decides, as before TASK-050."""
    scenario = _scenario()
    style = _Style(False, scenario)
    _layer, memo = _walk(style, render_sprites.SpriteMemo())
    target = _units(scenario)[1][0]
    unit, key, contribution = memo.entries[id(target)]
    memo.entries[id(target)] = (unit, (*key[:-1], None), contribution)
    _elevation_under_unit(scenario)
    counter = _ResolveCounter(monkeypatch)
    layer, _ = _walk(style, memo)
    assert counter.calls == 1
    assert _normalized(layer) == _normalized(_fresh(style))


def test_reanchor_takes_dy_from_the_rounded_ays_not_the_rise():
    """dy is the difference of the two rounded screen ys. A paint point whose
    y lands on a half pixel rounds half-to-even, so an odd rise change moves
    the rounded y by one more or less than the rise: an `old_rise - new_rise`
    shortcut lands a pixel off. Uniform Sloped corners give every rise."""
    scenario = _scenario()
    style = _Style(True, scenario)
    elevations, corner_rise, fold = style.args()
    half_h = style.proj.half_h
    unit = _units(scenario)[1][0]
    unit.x, unit.y = 40.0, 40.0 + 1 / (2 * half_h)
    _, ay = iso_geometry.map_point_to_screen(unit.x, unit.y, 0, style.proj)
    assert iso_geometry.map_point_to_screen(unit.x, unit.y, 1, style.proj)[1] != ay - 1, "the fixture is no tie"

    ctx = render_sprites.walk_context(scenario, frozenset())

    def resolve(rise):
        corners = np.full_like(corner_rise, rise)
        return corners, render_sprites._resolve_unit_sprite(
            scenario, style.proj, elevations, UnitFilter(), corners, {}, True, 1, 0, unit, fold=np.zeros_like(fold),
        )

    for old in range(4):
        _, base = resolve(old)
        for new in range(4):
            corners, want = resolve(new)
            got = render_sprites._reanchor_contribution(
                base, unit, style.proj, elevations, corners, np.zeros_like(fold), ctx,
            )
            assert got == want, (old, new)


def test_lifted_moves_only_y_and_rise():
    draws = {(5, 4): [("a", 1, 2, 3, 0.5), ("b", 7, 8, 3, 0.25)], (3, 9): [("c", 4, 5, 3, -1.0)]}
    boxes = {(5, 4): (0, 0, 8, 8), (3, 9): (1, 2, 3, 4)}
    farms = {(7, 7): (None, (1, 2, 3), 0)}
    c = render_sprites.make_contribution(42, draws, boxes, farms)
    lifted = render_sprites.contribution_lifted(c, -5, 9)
    assert type(lifted) is tuple
    assert lifted[0] == 42 and lifted[1] is c[1]
    assert render_sprites.contribution_by_anchor(lifted) == {
        (5, 4): [("a", 1, -3, 9, 0.5), ("b", 7, 3, 9, 0.25)], (3, 9): [("c", 4, 0, 9, -1.0)],
    }
    assert render_sprites.contribution_bboxes(lifted) == {(5, 4): (0, -5, 8, 3), (3, 9): (1, -3, 3, -1)}
    assert render_sprites.contribution_by_anchor(c) == draws, "the original must stay untouched"


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_the_caches_wholesale_refresh_reanchors_from_the_memo(monkeypatch, sloped):
    """TASK-050 through the cache: refresh_wholesale() keeps every level's
    memo, so lowering the whole map rebuilds with no resolve, equal to a
    fresh walk, at mip 0 and at a nonzero mip."""
    scenario = _scenario()
    cache = _cache(sloped, scenario)
    mip = next(m for m in cache.mip_levels() if m != 0)
    _cache_layer(cache, sloped)
    cache._level(mip)
    _raise_all(scenario, -1)
    mm = scenario.map_manager
    assert cache.refresh_wholesale(range(mm.map_width * mm.map_height)) is True
    counter = _ResolveCounter(monkeypatch)
    reanchors = [0]
    real = render_sprites._reanchor_contribution

    def counted(contribution, *args, **kwargs):
        out = real(contribution, *args, **kwargs)
        reanchors[0] += out is not contribution
        return out

    set_render_global(monkeypatch, "_reanchor_contribution", counted)
    layer = _cache_layer(cache, sloped)
    at_mip0 = reanchors[0]
    lvl = cache._level(mip)
    assert counter.calls == 0
    assert at_mip0 >= 3 and reanchors[0] >= 2 * at_mip0, "both levels must rebuild by moving their memo's sprites"
    assert _normalized(layer) == _normalized(_cache_fresh(cache, sloped))
    # A fresh cache's own level: Sloped keeps per-level corner rises a hand-built walk would have to repeat.
    assert _normalized(lvl.sprites) == _normalized(_cache(sloped, scenario)._level(mip).sprites)
