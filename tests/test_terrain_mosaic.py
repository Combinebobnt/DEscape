"""TASK-430 stage 4: the 1999 terrains' square textures (descape/terrain_mosaic.py, D8)
and the derived root that holds them, on hand-built diamond frames and a packed terrain.drs."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from test_drs import pack_drs
from test_legacy_content import PALETTE, make_install

from descape import asset_source, game_dataset, legacy_content, slp_decoder, terrain_mosaic, terrain_palette

WIDTH, HEIGHT = 97, 49  # the 1999 terrain frame's box
HALF = 48
TILE = 8  # a small square tile keeps the texture 80 px


def _row_reach(y: int) -> int:
    """Half the drawn width of a diamond's row y, less the centre pixel."""
    return HALF * (HEIGHT // 2 - abs(y - HEIGHT // 2)) // (HEIGHT // 2)


def diamond(top, bottom=None) -> np.ndarray:
    """An RGBA terrain frame: a diamond of colour `top` above its middle row and `bottom` from it down."""
    frame = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    for y in range(HEIGHT):
        k = _row_reach(y)
        frame[y, HALF - k : HALF + k + 1, :3] = top if bottom is None or y < HEIGHT // 2 else bottom
        frame[y, HALF - k : HALF + k + 1, 3] = 255
    return frame


def colour(k: int) -> tuple[int, int, int]:
    return (7 * k, 250 - 7 * k, 7 + k)  # distinct for k < 36


@pytest.mark.parametrize("span", [None, 12])
@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_tile_x_y_shows_frame_x_mod_n_plus_y_mod_n_times_n(n, span):
    """Column x and row y of the square are map tile (x, y); the span wraps to tile 0, so n = 3 and 6
    restart there at 10, and at 12 (a review pack's no-break stand-in) never break the pattern."""
    tex = terrain_mosaic.square_texture([diamond(colour(k)) for k in range(n * n)], tile_px=TILE, span=span)
    span = span or asset_source.TERRAIN_TEXTURE_SPAN
    assert tex.shape == (span * TILE, span * TILE, 3)
    wrong = [
        (x, y)
        for x in range(span)
        for y in range(span)
        if tuple(tex[y * TILE + TILE // 2, x * TILE + TILE // 2]) != colour(x % n + (y % n) * n)
    ]
    assert not wrong, f"tiles showing another frame: {wrong}"


def test_a_diamonds_top_corner_lands_on_its_squares_high_x_low_y_corner():
    """Screen x grows with x + y and screen y with y - x: the diamond's top half is the cell's upper-right triangle."""
    top, bottom = (200, 10, 10), (10, 10, 200)
    tex = terrain_mosaic.square_texture([diamond(top, bottom)], tile_px=TILE)
    cell = tex[3 * TILE : 4 * TILE, 5 * TILE : 6 * TILE]
    assert tuple(cell[1, TILE - 2]) == top, "row low, column high: toward the diamond's top corner"
    assert tuple(cell[TILE - 2, 1]) == bottom, "row high, column low: toward its bottom corner"


def test_frames_that_are_not_one_square_mosaic_are_refused():
    with pytest.raises(ValueError, match="not an n x n"):
        terrain_mosaic.square_texture([diamond(colour(0))] * 3)
    with pytest.raises(ValueError, match="differ in size"):
        terrain_mosaic.square_texture([diamond(colour(0))] * 3 + [np.zeros((HEIGHT, WIDTH - 2, 4), np.uint8)])


# ------------------------------------------------------------ the derived root

DIRT, DIRT_SLP = 6, 15000  # descape/aoc/terrain_texture_map.json: Dirt is slp_15000
FILL = 77


def pack_diamond_slp(index: int) -> bytes:
    """A one-frame terrain SLP: a 97 x 49 diamond filled with palette `index`."""
    edges, commands = b"", []
    for y in range(HEIGHT):
        k = _row_reach(y)
        edges += struct.pack("<HH", HALF - k, HALF - k)
        commands.append(bytes([0x07, 2 * k + 1, index, 0x0F]))
    body_at = slp_decoder.HEADER_SIZE + slp_decoder.FRAME_ENTRY_SIZE
    edges_at = body_at
    starts_at = edges_at + len(edges)
    stream_at = starts_at + 4 * HEIGHT
    starts, at = b"", stream_at
    for command in commands:
        starts += struct.pack("<I", at)
        at += len(command)
    header = b"2.0N" + struct.pack("<i", 1) + bytes(24)
    entry = struct.pack("<IIIIiiii", starts_at, edges_at, 0, 0, WIDTH, HEIGHT, 0, 0)
    return header + entry + edges + starts + b"".join(commands)


def test_the_root_holds_each_terrain_as_a_square_texture_and_skips_a_broken_one(tmp_path, monkeypatch):
    install = make_install(tmp_path / "aoc")
    pack_drs(install / "Data" / "terrain.drs", {b" pls": {DIRT_SLP: pack_diamond_slp(FILL), DIRT_SLP + 1: b"broken"}})
    root = legacy_content.ensure_root(install)
    folder = root / asset_source.TERRAIN_TEXTURE_SUBPATH
    assert sorted(p.name for p in folder.iterdir()) == [f"slp_{DIRT_SLP}.png"], "the broken SLP is skipped"
    from PIL import Image

    with Image.open(folder / f"slp_{DIRT_SLP}.png") as img:
        side = asset_source.terrain_texture_size(terrain_mosaic.SOURCE_TILE_PX)
        assert img.size == (side, side)
        assert set(map(tuple, np.asarray(img.convert("RGB")).reshape(-1, 3).tolist())) == {PALETTE[FILL]}

    # The Minimap and Top-down Flat colour is the texture's average once the game is active.
    monkeypatch.setenv(legacy_content.INSTALL_ENV, str(install))
    asset_source.clear_install_caches(None)
    game_dataset.set_active(game_dataset.AOC)
    assert asset_source.get_terrain_texture_path(DIRT) == folder / f"slp_{DIRT_SLP}.png"
    assert terrain_palette.color_for_terrain_id(DIRT) == PALETTE[FILL]


def test_the_edge_tiles_continue_across_the_wrap():
    """The texture repeats every span: tile 0's border blends with tile span - 1's frame, not tile -1 mod n's."""
    n = 3
    tex = terrain_mosaic.square_texture([diamond(colour(k)) for k in range(n * n)])
    px = terrain_mosaic.SOURCE_TILE_PX
    # Column 0 of tile (0, 1) touches tile (-1, 1), which repeats tile (9, 1): frame 9 % 3 + 3 = 3, as (0, 1) is.
    assert tuple(tex[px + px // 2, 0]) == colour(3)
    noise = np.random.default_rng(7).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame = diamond((0, 0, 0))
    frame[..., :3] = noise
    tex = terrain_mosaic.square_texture([frame])
    edge, inner = tex[3 * px : 4 * px, 0:px], tex[3 * px : 4 * px, 4 * px : 5 * px]
    assert np.abs(edge.astype(int) - inner).max() <= 1, "one frame everywhere: the edge tile matches an inner one"


def test_a_damaged_terrain_archive_leaves_the_rest_of_the_root(tmp_path):
    install = make_install(tmp_path / "aoc")
    (install / "Data" / "terrain.drs").write_bytes(b"truncated")
    root = legacy_content.ensure_root(install)
    assert (root / legacy_content.GRAPHICS_SUBPATH / "slp_2.slp").is_file()
    assert not any((root / asset_source.TERRAIN_TEXTURE_SUBPATH).iterdir())
