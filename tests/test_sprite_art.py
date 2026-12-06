"""sprite_art: a mirrored .slp game's facings, zero point and palette-row player colours through unit_sprites."""

from __future__ import annotations

import dataclasses
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
from test_slp_art import pack_slp

from descape import asset_source, game_dataset, games, legacy_content, sprite_art, unit_sprites, viewer_common
from descape.sprite_art import FLIP

import conftest

STEM = "slp_900"
PLAYER_INDEX = 2
COLOURS = [(i, 255 - i, i // 2) for i in range(256)]
# No graphic map names this const, so it is an ANGLE const under every game.
CONST = 999_999
ENTRY = {"file_name": STEM, "angle_count": 8, "frame_count": 1}


def _direction(d: int):
    """One stored direction: colour d + 1 at x 0, a player pixel at x 1, the hotspot on the player pixel."""
    return [(0, 6, bytes([1 << 2, d + 1, 0x16, PLAYER_INDEX, 0x0F]))], (1, 0)


@pytest.fixture
def slp_game(tmp_path, monkeypatch):
    """The 1999 game active over a content root holding a palette and one 5-direction SLP of 8 facings."""
    root = tmp_path / "root"
    raw = legacy_content.jasc_palette(COLOURS).encode("latin-1")
    legacy_content.write_palettes(root, raw, legacy_content.palette_ramp(raw, "test"))
    graphics = root / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{STEM}.slp").write_bytes(pack_slp([_direction(d) for d in range(5)]))

    def content_root():
        return root

    # A game switch clears the real one's lru_cache.
    content_root.cache_clear = lambda: None
    monkeypatch.setattr(asset_source, "get_install_path", content_root)
    with game_dataset.activated("aoc"):
        unit_sprites.clear_caches()
        yield root
    unit_sprites.clear_caches()


def test_a_mirrored_file_stores_half_the_facings_and_flags_the_rest():
    assert [sprite_art.mirrored_frame(a, 8, 10, 50) for a in range(8)] == [
        0, 10, 20, 30, 40, 30 | FLIP, 20 | FLIP, 10 | FLIP,
    ]
    assert [sprite_art.mirrored_frame(a, 16, 1, 9) for a in (8, 9, 15)] == [8, 7 | FLIP, 1 | FLIP]
    # A file holding every facing, and one that will not read, keep the plain index.
    assert [sprite_art.mirrored_frame(a, 8, 10, 80) for a in (0, 5)] == [0, 50]
    assert sprite_art.mirrored_frame(5, 8, 10, None) == 50
    # The step between directions is the file's (5 directions of 4 frames), not the row's 6.
    assert [sprite_art.mirrored_frame(a, 8, 6, 20) for a in (1, 4, 7)] == [4, 16, 4 | FLIP]


def test_all_eight_facings_draw_from_five_stored_directions(slp_game):
    drawn = {}
    for facing in range(8):
        rotation = unit_sprites.rotation_for_angle_index(facing, 8)
        assert unit_sprites.angle_index(rotation, 8) == facing
        index = unit_sprites._frame_for(CONST, ENTRY, rotation)
        main, playercolor, hotspot_x, hotspot_y = unit_sprites._native_frame(STEM, index)
        stored = facing if facing <= 4 else 8 - facing
        assert index == (stored | FLIP if facing > 4 else stored)
        colour_x, player_x = (1, 0) if facing > 4 else (0, 1)
        assert main.shape == (1, 2, 4) and main[0, colour_x, :3].tolist() == list(COLOURS[stored + 1])
        assert sprite_art.smx_decoder.palette_marked(playercolor)[0].tolist() == [player_x == 0, player_x == 1]
        # The hotspot stays on the player pixel through the flip.
        assert (hotspot_x, hotspot_y) == (player_x, 0)
        drawn[facing] = main.copy()
    # A stored frame and its mirror are separate cache entries: drawing one never replaces the other.
    assert not np.array_equal(drawn[3], drawn[5]) and np.array_equal(drawn[3], drawn[5][:, ::-1])
    assert np.array_equal(unit_sprites._native_frame(STEM, 3)[0], drawn[3])
    assert np.array_equal(unit_sprites._native_frame(STEM, 3 | FLIP)[0], drawn[5])
    # Top-down Flat resolves the same way from its own zero point.
    flat = unit_sprites._frame_key(CONST, ENTRY, 0.0, unit_sprites.flat_angle_zero_offset())
    assert flat == (2 | FLIP,)


def test_the_zero_point_is_the_active_games():
    assert unit_sprites.angle_index(0.0, 8) == unit_sprites.angle_index(0.0, 8, unit_sprites.ANGLE_ZERO_OFFSET_DEG) == 7
    assert unit_sprites.flat_angle_zero_offset() == unit_sprites.FLAT_ANGLE_ZERO_OFFSET_DEG
    with game_dataset.activated("aoc"):
        # A quarter turn behind DE's, in the stored set's own steps: 2 of 8, 4 of 16.
        assert unit_sprites.angle_index(0.0, 8) == 5 and unit_sprites.angle_index(0.0, 16) == 10
        assert unit_sprites.rotation_for_angle_index(5, 8) == 0.0
        assert unit_sprites.flat_angle_zero_offset() - sprite_art.angle_zero_offset() == 45.0
    assert unit_sprites.angle_index(0.0, 8) == 7


def test_a_player_pixel_takes_its_owners_palette_run(slp_game):
    main, playercolor, _hx, _hy = unit_sprites._native_frame(STEM, 0)
    bases = sprite_art._ROW_BASES_BY_GAME["aoc"]
    assert len(bases) == len(unit_sprites.TEAM_COLORS)
    for slot, base in enumerate(bases):
        tinted = unit_sprites._tinted(main, playercolor, *unit_sprites._team_tint(slot))
        assert tinted[0, 1, :3].tolist() == list(COLOURS[base + PLAYER_INDEX]), slot
        assert tinted[0, 0, :3].tolist() == list(COLOURS[1]), "a colour pixel is no player's"
    # Untinted MAIN already holds GAIA's run, so a draw that skips the tint is GAIA's.
    assert main[0, 1, :3].tolist() == list(COLOURS[bases[0] + PLAYER_INDEX])


def test_age_of_empires_player_runs_sit_at_sixteen_times_the_player():
    """Its .dat holds no base: the 1997 palette's ramps are in player order, not the 1999 game's bases."""
    bases = sprite_art._ROW_BASES_BY_GAME["aoe1"]
    assert list(bases[1:]) == [16 * player for player in range(1, 9)]
    assert bases[0] in bases[1:], "GAIA draws one of the players' runs"
    assert bases != sprite_art._ROW_BASES_BY_GAME["aoc"]


def test_a_root_without_its_palette_draws_marks_not_an_exception(slp_game):
    (slp_game / legacy_content.PALETTE_SUBPATH / legacy_content.PALETTE_NAME).unlink()
    unit_sprites.clear_caches()
    assert unit_sprites._native_frame(STEM, 0) is None
    assert sprite_art.player_rows() is None


def test_the_dirty_bbox_reach_is_the_active_games(monkeypatch):
    """The 1999 cliffs out-reach every DE sprite, so an edit's widening reads the game's own reach."""
    names = ("LEFT", "RIGHT", "UP", "DOWN")
    de = tuple(getattr(unit_sprites, f"MAX_SPRITE_REACH_{name}") for name in names)
    for game in games.GAMES:
        with game_dataset.activated(game.id):
            assert unit_sprites.sprite_reach() == (sprite_art.reach() or de), game.id
            assert (sprite_art.reach() is None) == (sprite_art.fmt().suffix == ".sld"), game.id
    with game_dataset.activated("aoc"):
        assert all(own >= stock for own, stock in zip(unit_sprites.sprite_reach(), de, strict=True))
    # The DE constants stay patchable at call time.
    monkeypatch.setattr(unit_sprites, "MAX_SPRITE_REACH_UP", 7)
    assert unit_sprites.sprite_reach()[2] == 7


def test_every_games_team_colours_fill_the_same_slots():
    for game_id, colours in sprite_art._TEAM_COLORS_BY_GAME.items():
        assert len(colours) == len(unit_sprites.TEAM_COLORS), game_id
        assert colours[0] == (255, 255, 255), f"{game_id}: _tinted() skips GAIA's multiply by this value"
    assert sprite_art.team_colors() is unit_sprites.TEAM_COLORS
    with game_dataset.activated("hd"):
        grey = sprite_art.HD_TEAM_COLORS[7]
        assert sprite_art.team_colors() is sprite_art.HD_TEAM_COLORS and grey != unit_sprites.TEAM_COLORS[7]
        # The readers that took TEAM_COLORS directly follow the game: the tint, the markers' and the viewer's.
        assert unit_sprites._team_tint(7)[0] == grey
        assert viewer_common._team_colors(SimpleNamespace(team_indices=[7])) == (grey,)
        unit_sprites.marker_for.cache_clear()
        marker = unit_sprites.marker_for("revealer", 7, 32).rgba
    unit_sprites.marker_for.cache_clear()
    assert not np.array_equal(marker, unit_sprites.marker_for("revealer", 7, 32).rgba)
    unit_sprites.marker_for.cache_clear()


def test_the_catalog_thumbnail_faces_the_viewer_under_either_frame_order(monkeypatch):
    monkeypatch.setattr(unit_sprites.unit_rotation, "rotation_is_angle", lambda const: True)
    monkeypatch.setattr(unit_sprites.unit_rotation, "angle_count_for", lambda const: 8)
    assert unit_sprites.angle_index(unit_sprites.rotation_facing_viewer(CONST), 8) == 3
    with game_dataset.activated("aoc"):
        # Stored order S, SW, W, NW, N: down-left is 1.
        assert unit_sprites.angle_index(unit_sprites.rotation_facing_viewer(CONST), 8) == 1


def test_an_art_format_without_a_walker_reads_as_sld(monkeypatch):
    monkeypatch.setattr(game_dataset, "game", lambda: dataclasses.replace(games.AOC, art="smp"))
    assert sprite_art.fmt() is sprite_art.FORMATS["sld"]


# --- tools/scan_sprite_reach.py under a mirrored format ---------------------------------


def test_the_reach_scan_counts_a_slp_frame_both_ways_only_when_flipped():
    """A .slp frame's canvas is its bound, and its mirror turns about the hotspot column width - 1 - x (sprite_art.flipped())."""
    scan = conftest.load_verify_module("scan_sprite_reach")
    frame = SimpleNamespace(width=100, height=50, hotspot_x=30, hotspot_y=40)
    assert scan.frame_reach(frame) == (30, 40, 70, 10)  # (left, up, right, down)
    assert scan.frame_reach(frame, flip=True) == (69, 40, 70, 10)
    assert scan.frame_reach(frame, 10, -5, flip=True) == (59, 45, 80, 5)
    main, _playercolor, hx, _hy = sprite_art.flipped((np.zeros((50, 100, 4), np.uint8), None, 30, 40))
    assert (hx, main.shape[1] - hx) == (69, 31), "the scan's mirror and the drawn one disagree"


def test_the_reach_scan_flips_a_file_by_mirrored_frames_own_test(slp_game, monkeypatch):
    """scan() mirrors a file only where a facing row asks for more frames than it holds, as the draw does."""
    scan = conftest.load_verify_module("scan_sprite_reach")
    graphics = slp_game / unit_sprites.GRAPHICS_SUBPATH
    frame = sprite_art.fmt().load(graphics / f"{STEM}.slp").frames[0]
    assert frame.width - 1 - frame.hotspot_x > frame.hotspot_x, "the fixture's mirror must reach further left"
    for rows, flipped in (({(8, 1)}, True), ({(5, 1)}, False), ({(1, 5)}, False), (set(), False)):
        monkeypatch.setattr(scan, "facing_rows", lambda rows=rows: {STEM: rows})
        maxima, _worst, readable, unreadable = scan.scan(graphics, [(STEM, 0, 0)])
        assert (readable, unreadable) == (1, 0)
        assert maxima[0] == (frame.width - 1 - frame.hotspot_x if flipped else frame.hotspot_x), rows
        assert sprite_art.mirrored_frame(7, *max(rows, default=(1, 1)), 5) & FLIP == (FLIP if flipped else 0), rows


def test_the_reach_scan_multiplies_by_the_rows_art_scale_and_skips_placeholder_frames(slp_game, monkeypatch):
    """A row's art_scale enlarges the sprite about its anchor, and a hotspot beside INT32_MIN is no position."""
    scan = conftest.load_verify_module("scan_sprite_reach")
    placeholder = SimpleNamespace(width=3, height=3, hotspot_x=-2147483183, hotspot_y=-2147483190)
    assert scan.frame_reach(placeholder) is None
    graphics = slp_game / unit_sprites.GRAPHICS_SUBPATH
    monkeypatch.setattr(scan, "facing_rows", dict)
    plain, *_ = scan.scan(graphics, [(STEM, 0, 0)])
    monkeypatch.setattr(scan, "art_scales", lambda: {STEM: 1.5})
    scaled, *_ = scan.scan(graphics, [(STEM, 0, 0)])
    assert scaled == [math.ceil(side * 1.5) for side in plain] and scaled != plain


def test_the_reach_scans_art_scales_are_the_tables_own():
    scan = conftest.load_verify_module("scan_sprite_reach")
    assert set(scan.art_scales().values()) == {1.0}, "AoE2:DE's sprites draw at their own size (particles apart)"
    with game_dataset.activated("aoe1"):
        scales = scan.art_scales()
        bowman = unit_sprites.graphic_map()[4]
        assert scales[bowman["file_name"]] == unit_sprites._art_scale(bowman) > 1.0
        assert {name for name, _dx, _dy in scan.referenced_entries()} == set(scales)


def test_the_reach_scans_facing_rows_leave_out_variant_rows():
    scan = conftest.load_verify_module("scan_sprite_reach")
    assert scan.facing_rows() == {}, "AoE2:DE art stores every facing"
    with game_dataset.activated("aoc"):
        graphics = unit_sprites.graphic_map()
        rows = scan.facing_rows()
        archer, cliff, wall = graphics[4], graphics[264], graphics[72]
        assert (archer["angle_count"], archer["frame_count"]) in rows[archer["file_name"]]
        assert cliff["rotation_is_variant"] and cliff["file_name"] not in rows
        # A variant unit's pieces are drawn by its variant too (the palisade's flag).
        assert all(piece["file_name"] not in rows for piece in wall["pieces"])


# Read at import: conftest unsets each inside every test, so none configures another game by accident.
_OWN_REACH_INSTALLS = {
    game.id: os.environ.get(legacy_content.recipe(game.install).INSTALL_ENV)
    for game in games.GAMES
    if game.derived_root and game.art in sprite_art.FORMATS
}


@pytest.mark.corpus
@pytest.mark.parametrize("game_id", sorted(_OWN_REACH_INSTALLS))
def test_no_real_sprite_of_another_install_reaches_past_its_games_reach(game_id):
    """test_sprite_edit_bbox.py's install check for the games with a reach of their own
    (sprite_art.SLP_SPRITE_REACH): tools/scan_sprite_reach.py's scan() over the root built
    from the install the game's own environment variable names. Skips without it."""
    game = games.get(game_id)
    recipe = legacy_content.recipe(game.install)
    if not _OWN_REACH_INSTALLS[game_id]:
        pytest.skip(f"set {recipe.INSTALL_ENV} to a {game.display_name} install")
    scan = conftest.load_verify_module("scan_sprite_reach")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(recipe.INSTALL_ENV, _OWN_REACH_INSTALLS[game_id])
        asset_source.clear_install_caches(None)
        assert recipe.ensure_root() is not None, f"{_OWN_REACH_INSTALLS[game_id]} is not an install validate_install() accepts"
        asset_source.clear_install_caches(None)
        with game_dataset.activated(game_id):
            graphics_dir = asset_source.get_install_path() / unit_sprites.GRAPHICS_SUBPATH
            entries = scan.referenced_entries()
            maxima, worst, readable, unreadable = scan.scan(graphics_dir, entries)
            committed, where = scan.committed_reach()
    asset_source.clear_install_caches(None)  # configured() was cached True under the variable just restored
    assert readable > 0, f"none of {len(entries)} referenced entries read at {graphics_dir} ({unreadable} unreadable)"
    for i, (label, _const) in enumerate(scan.DIRECTIONS):
        assert maxima[i] <= committed[i], (
            f"{worst[i]} reaches {maxima[i]}px {label} of its anchor, past the committed {committed[i]}. "
            f"Re-run tools/scan_sprite_reach.py --game {game_id} and update {where}"
        )
