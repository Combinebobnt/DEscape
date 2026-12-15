"""The sprite walk's per-walk context (TASK-031.24, descape/sprite_walk_ctx.py): a walk that reads
its per-player and per-const constants once and resolves each distinct piece list once must build
exactly the layer that per-unit ctx-free resolves (_resolve_unit_sprite(ctx=None)) accumulate.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from test_sprite_memo import _normalized

from descape import (
    asset_source,
    iso_geometry,
    render_iso,
    render_paint,
    render_sloped,
    render_sprites,
    render_units,
    sprite_walk_ctx,
    unit_kind,
    unit_sprites,
)
from descape.render_cache import IsoChunkCache, SlopedChunkCache
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.terrain_palette import FOUNDATION_TERRAIN, HERO_GLOW_CONSTS, TREE_UNIT_IDS, tile_span
from descape.unit_filter import UnitFilter

from test_unit_sprites import build_sld

PLAIN, NO_ART, HOST, OCCUPANT = 999_101, 999_999, 999_102, 999_103
TOWN_CENTER = 109  # 4x4, sliced into screen columns
PASTURE = 1893  # draped: its foundation terrain plus its pieces
FARM = min(c for c in FOUNDATION_TERRAIN if c not in render_sprites.DRAPED_SPRITE_CONSTS)
MARKER = 1291  # an invisible const: its editor marker
WALL = 72
HERO = min(HERO_GLOW_CONSTS)
TREE = min(c for c in TREE_UNIT_IDS if c not in unit_kind.wall_consts() and c not in unit_kind.invisible_consts())
SPRITE_FILE, FLAG_FILE, BIG_FILE = "t_walk_ctx_x1", "t_walk_ctx_flag_x1", "t_walk_ctx_big_x1"
SEEDED_FILE = "t_walk_ctx_seeded_x1"
HOST_REF = 900
PASTURE_REFS = (1, 2)  # seeded_variant(ref, 1, 4) picks 2 and 1


@dataclass
class _Unit:
    x: float
    y: float
    unit_const: int
    reference_id: int
    rotation: float = 0.0
    garrisoned_in_id: int = -1
    status: int = 2


def _entry(**extra) -> dict:
    return {"graphic_id": 1, "file_name": SPRITE_FILE, "angle_count": 4, "mirroring_mode": 6, "frame_count": 1, **extra}


def _piece(**extra) -> dict:
    return {"unit_id": PASTURE, "file_name": SPRITE_FILE, "angle_count": 4, "frame_count": 1, "dx": 0, "dy": 0, **extra}


@pytest.fixture
def install(tmp_path, monkeypatch):
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{SPRITE_FILE}.sld").write_bytes(build_sld(4, canvas=48))
    # Wide enough to span several screen strips, so the town centre is column-sliced.
    (graphics / f"{BIG_FILE}.sld").write_bytes(build_sld(1, canvas=4 * unit_sprites.NATIVE_TILE_W, colour_base=30))
    # No player-colour mask, so its variants differ in pixels after tinting.
    (graphics / f"{SEEDED_FILE}.sld").write_bytes(build_sld(4, canvas=48, playercolor=False))
    (graphics / f"{FLAG_FILE}.sld").write_bytes(build_sld(1, canvas=16, colour_base=10))
    flag = {"unit_id": HOST, "file_name": FLAG_FILE, "angle_count": 1, "frame_count": 1, "dx": 4, "dy": -20}
    table = {
        const: _entry() for const in (PLAIN, OCCUPANT, WALL, HERO, TREE)
    } | {
        TOWN_CENTER: _entry(file_name=BIG_FILE, angle_count=1),
        HOST: _entry(garrison_flags=[flag]),
        PASTURE: _entry(pieces=[_piece(parent=True), _piece(seeded=True, file_name=SEEDED_FILE, dx=20, dy=6)]),
    }
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: table)
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


def _scenario():
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in scenario.map_manager.terrain:
        tile.elevation = 1
    scenario.map_manager.get_tile(31, 30).elevation = 2
    units = scenario.unit_manager.units
    units[1] += [
        _Unit(30.5, 30.5, PLAIN, 10), _Unit(32.5, 30.5, PLAIN, 11, rotation=1.5), _Unit(34.5, 30.5, PLAIN, 12),
        _Unit(40.0, 40.0, FARM, 13), _Unit(46.0, 40.0, PASTURE, PASTURE_REFS[0]), _Unit(52.0, 40.0, PASTURE, PASTURE_REFS[1]),
        _Unit(36.5, 36.5, NO_ART, 14), _Unit(37.5, 36.5, MARKER, 15), _Unit(38.5, 30.5, PLAIN, 16, status=0),
        _Unit(42.5, 30.5, HOST, HOST_REF), _Unit(60.0, 60.0, TOWN_CENTER, 17),
        _Unit(44.5, 44.5, WALL, 18), _Unit(45.5, 44.5, WALL, 19),
    ]
    units[2] += [
        _Unit(42.5, 30.5, OCCUPANT, 20, garrisoned_in_id=HOST_REF), _Unit(30.5, 34.5, PLAIN, 21),
        _Unit(50.5, 50.5, HERO, 22), _Unit(52.5, 50.5, TREE, 23),
    ]
    units[0] += [_Unit(54.5, 50.5, TREE, 24)]
    return scenario


def _args(scenario, sloped: bool):
    elevations, proj = render_iso.elevations_and_proj(scenario)
    if not sloped:
        return proj, elevations, None, None
    _, _, proj = render_sloped.sloped_elevations_and_proj(scenario)
    corner_rise = iso_geometry.corner_rise_px(elevations, proj, rule=render_sloped.SLOPE_CORNER_RULE)
    return proj, elevations, corner_rise, iso_geometry.tile_folds(elevations)


LAYERS = [{}, {"tree_scale": 0.5, "hero_glow": True, "wall_alpha": 0.5}]


def _walk(scenario, sloped, memo=None, **layers):
    proj, elevations, corner_rise, fold = _args(scenario, sloped)
    out = render_paint._drain(render_sprites.sprite_draws_by_anchor_sliced(
        scenario, proj, elevations, UnitFilter(), corner_rise, fold=fold, memo=memo, **layers,
    ))
    return out if memo is None else out[0]


def _oracle(scenario, sloped, with_farms=True, **layers):
    """The ctx-free resolves accumulated in walk order."""
    proj, elevations, corner_rise, fold = _args(scenario, sloped)
    overrides = render_units.wall_variant_rotation_overrides(scenario)
    by_anchor, bboxes, skip_ids, farm = {}, {}, set(), {}
    contributions = {}
    for player_id, units in enumerate(scenario.unit_manager.units):
        for i, unit in enumerate(units):
            c = render_sprites._resolve_unit_sprite(
                scenario, proj, elevations, UnitFilter(), corner_rise, overrides, with_farms, player_id, i, unit,
                fold=fold, **layers,
            )
            contributions[id(unit)] = c
            if c is not None:
                render_sprites._accumulate_contribution(c, by_anchor, bboxes, skip_ids, farm)
    render_sprites.freeze_anchors(by_anchor)  # as the walk's freeze phase does
    layer = render_sprites.SpriteLayer(by_anchor=by_anchor, bboxes=bboxes, skip_ids=frozenset(skip_ids), farm_by_tile=farm)
    return layer, contributions


def _unit(scenario, const, nth=0):
    return [u for units in scenario.unit_manager.units for u in units if u.unit_const == const][nth]


class _PieceCounter:
    def __init__(self, monkeypatch, art_free: bool = False):
        self.calls: list[tuple] = []
        real = unit_sprites.sprite_pieces_for

        def counted(*args, **kwargs):
            self.calls.append(args + tuple(sorted(kwargs.items())))
            if art_free:
                kwargs["art"] = None
            return real(*args, **kwargs)

        monkeypatch.setattr(unit_sprites, "sprite_pieces_for", counted)

    def of(self, const) -> int:
        return sum(1 for call in self.calls if call[0] == const)


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
@pytest.mark.parametrize("layers", LAYERS, ids=["default", "layers"])
def test_the_ctx_walk_equals_the_ctx_free_resolves(install, sloped, layers):
    scenario = _scenario()
    oracle, contributions = _oracle(scenario, sloped, **layers)
    # Every branch is really taken, so no case passes on a fallback mark.
    for const in (PLAIN, PASTURE, MARKER, HOST, TOWN_CENTER, WALL, HERO, TREE):
        assert len(contributions[id(_unit(scenario, const))]) > 2, const
    assert contributions[id(_unit(scenario, FARM))][1]
    assert contributions[id(_unit(scenario, PASTURE))][1]
    assert contributions[id(_unit(scenario, NO_ART))] is None
    assert tile_span(TOWN_CENTER, (1, 1)) == (4, 4)
    assert len(render_sprites.contribution_by_anchor(contributions[id(_unit(scenario, TOWN_CENTER))])) > 1, (
        "the building was not column-sliced"
    )
    host_draws = sum(len(v) for v in render_sprites.contribution_by_anchor(contributions[id(_unit(scenario, HOST))]).values())
    assert host_draws == 2, "the host drew no garrison flag"
    p0, p1 = (contributions[id(_unit(scenario, PASTURE, n))] for n in (0, 1))
    seeded = [[d[0][0].tobytes() for v in render_sprites.contribution_by_anchor(c).values() for d in v] for c in (p0, p1)]
    assert seeded[0] != seeded[1], "the two pastures' seeds picked the same variant"

    assert _normalized(_walk(scenario, sloped, **layers)) == _normalized(oracle)
    memo_layer = _walk(scenario, sloped, memo=render_sprites.SpriteMemo(), **layers)
    assert _normalized(memo_layer) == _normalized(oracle)


def test_the_piece_memo_resolves_each_distinct_list_once(install, monkeypatch):
    scenario = _scenario()
    counter = _PieceCounter(monkeypatch)
    _walk(scenario, False)
    # Player 1's 30.5 and 34.5 PLAIN share const, rotation and team; 32.5's rotation and the ghost's alpha differ.
    assert counter.of(PLAIN) == 4, counter.calls


def test_a_seeded_const_keys_on_its_seed(install, monkeypatch):
    scenario = _scenario()
    counter = _PieceCounter(monkeypatch)
    _walk(scenario, False)
    assert counter.of(PASTURE) == 2
    assert {call[5] for call in counter.calls if call[0] == PASTURE} == set(PASTURE_REFS)


def test_different_teams_and_different_art_miss(install, monkeypatch):
    scenario = _scenario()
    units = scenario.unit_manager.units
    assert scenario.team_indices[1] != scenario.team_indices[2]
    for player in (1, 2):
        units[player][:] = [_Unit(30.5 + player, 30.5, PLAIN, 100 + player)]
    # One art for both, so only the team can split the calls.
    monkeypatch.setattr(sprite_walk_ctx, "player_art_for", lambda _s, _p: None)
    counter = _PieceCounter(monkeypatch)
    _walk(scenario, False)
    assert counter.of(PLAIN) == 2

    # Same team, different art: player 2 takes player 1's colour slot and a different art triple.
    scenario.team_indices = (scenario.team_indices[0], scenario.team_indices[1], scenario.team_indices[1], *scenario.team_indices[3:])
    arts = {1: (1, 2, None), 2: (2, 2, None)}
    monkeypatch.setattr(sprite_walk_ctx, "player_art_for", lambda _s, p: arts.get(p))
    counter = _PieceCounter(monkeypatch, art_free=True)
    _walk(scenario, False)
    assert counter.of(PLAIN) == 2
    monkeypatch.setattr(sprite_walk_ctx, "player_art_for", lambda _s, p: arts.get(1) if p else None)
    counter = _PieceCounter(monkeypatch, art_free=True)
    _walk(scenario, False)
    assert counter.of(PLAIN) == 1, "the control: same team and art must hit"


@pytest.mark.parametrize("sloped", [False, True], ids=["stepped", "sloped"])
def test_the_context_is_per_walk(install, sloped):
    scenario = _scenario()
    proj, elevations, corner_rise, _fold = _args(scenario, sloped)
    tile_px = render_paint.tile_pixels_for_map(scenario.map_manager.map_width, scenario.map_manager.map_height)
    if sloped:
        cache = SlopedChunkCache(scenario, elevations, corner_rise, proj, tile_px, sprites=True)
    else:
        cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
    lvl = cache._levels[0]
    first, _memo = render_paint._drain(cache._sprite_walk(lvl))
    scenario.team_indices = (scenario.team_indices[0], scenario.team_indices[3], *scenario.team_indices[2:])
    scenario.player_colors = (scenario.player_colors[0], scenario.player_colors[3], *scenario.player_colors[2:])
    second, _memo = render_paint._drain(cache._sprite_walk(lvl))
    assert _normalized(second) != _normalized(first), "the recolour changed nothing: vacuous"
    layers = cache.layers
    oracle, _c = _oracle(
        scenario, sloped, with_farms=layers.farm_overlay, tree_scale=layers.tree_scale, hero_glow=layers.hero_glow,
        wall_alpha=layers.wall_alpha,
    )
    assert _normalized(second) == _normalized(oracle)


# Stays corpus: needs an install, which the default tier hides.
@pytest.mark.corpus
def test_the_ctx_walk_equals_the_ctx_free_resolves_on_real_files(scenario_path) -> None:
    if asset_source.get_install_path() is None:
        pytest.skip(
            "no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH to one. The configured "
            "config.yaml install is deliberately hidden by conftest._isolated_settings."
        )
    scenario = load_map_and_units(scenario_path)
    for sloped in (False, True):
        oracle, _c = _oracle(scenario, sloped)
        assert _normalized(_walk(scenario, sloped)) == _normalized(oracle), "sloped" if sloped else "stepped"


def test_pieces_are_seeded_reads_the_pieces(install):
    assert sprite_walk_ctx.pieces_are_seeded(PASTURE, None)
    assert not sprite_walk_ctx.pieces_are_seeded(PLAIN, None)
    assert not sprite_walk_ctx.pieces_are_seeded(NO_ART, None)
