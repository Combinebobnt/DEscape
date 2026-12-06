"""The Text tool's font and tile layout (GH #297)."""

from __future__ import annotations

import numpy as np
import pytest

from descape import iso_geometry, pixel_font
from descape import terrain_text as tt

_MAP = 400
_ANCHOR = (200, 200)


def test_every_printable_glyph_is_well_formed():
    bad = []
    for code in range(32, 127):
        ch = chr(code)
        g = pixel_font.glyph(ch)
        if g is None or g.shape[0] != pixel_font.ROWS or not 1 <= g.shape[1] <= 5:
            bad.append((ch, None if g is None else g.shape))
        elif (ch == " ") == bool(g.any()):
            bad.append((ch, "ink"))
    assert bad == []


def test_layout_widths_bold_and_missing():
    text = "Ab1"
    widths = [pixel_font.glyph(c).shape[1] for c in text]
    mask, missing = tt.layout(text)
    assert mask.shape == (pixel_font.ROWS, sum(widths) + len(text) - 1) and missing == ""
    bold, _ = tt.layout(text, bold=True)
    assert bold.shape[1] == mask.shape[1] + len(text)
    skipped, missing = tt.layout("AéBé")
    assert missing == "é" and np.array_equal(skipped, tt.layout("AB")[0])
    assert tt.layout("")[0].shape[1] == 0


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_grid_pixels_are_scale_blocks_centred_on_anchor(scale):
    mask, _ = tt.layout("Hg")
    tiles, clipped = tt.text_tiles(tt.TextSpec("Hg", scale, tt.GRID), _ANCHOR, _MAP, _MAP)
    assert clipped == 0 and len(tiles) == len(set(tiles)) == int(mask.sum()) * scale * scale
    xs = [x for x, _ in tiles]
    # The box's centre column, and the cap height's centre row, land on the anchor.
    box_x0 = min(xs)
    assert abs(box_x0 + mask.shape[1] * scale / 2 - _ANCHOR[0]) <= 1
    cap_top = _ANCHOR[1] - (pixel_font.CAP_ROWS * scale) // 2
    assert {(x - box_x0) // scale for x, _ in tiles} <= set(range(mask.shape[1]))
    assert all(mask[(y - cap_top) // scale, (x - box_x0) // scale] for x, y in tiles)


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_view_pixels_cover_exact_disjoint_tile_sets(scale):
    mask, _ = tt.layout("DEscape 297")
    tiles, clipped = tt.text_tiles(tt.TextSpec("DEscape 297", scale, tt.VIEW), _ANCHOR, _MAP, _MAP)
    assert clipped == 0
    assert len(tiles) == len(set(tiles)) == int(mask.sum()) * 4 * scale * scale


def test_view_round_trip_through_the_projection():
    text, scale = "Tg!", 2
    proj = iso_geometry.canvas_size_and_origin(_MAP, _MAP, 32, 0, 0)
    assert proj.half_w == 2 * proj.half_h
    mask, _ = tt.layout(text)
    tiles, _ = tt.text_tiles(tt.TextSpec(text, scale, tt.VIEW), _ANCHOR, _MAP, _MAP)
    ax, ay = iso_geometry.tile_screen_origin(*_ANCHOR, 0, proj)
    cell = 2 * scale * proj.half_w
    # The box's top-left, in pixels from the anchor: half its width left, half the cap height up.
    left, top = mask.shape[1] * scale * proj.half_w, pixel_font.CAP_ROWS * scale * proj.half_w
    cols = []
    for x, y in tiles:
        sx, sy = iso_geometry.tile_screen_origin(x, y, 0, proj)
        # Screen y in half-widths is pixel y over half_w, as for x (a 2:1 diamond).
        col, row = (sx - ax + left) // cell, (sy - ay + top) // cell
        assert mask[row, col], (x, y)
        cols.append(col)
    # Left to right on screen: the first glyph's tiles sit left of the last one's.
    first_w = pixel_font.glyph("T").shape[1]
    sxs = [iso_geometry.tile_screen_origin(x, y, 0, proj)[0] for x, y in tiles]
    first = [s for s, c in zip(sxs, cols, strict=True) if c < first_w]
    last = [s for s, c in zip(sxs, cols, strict=True) if c >= mask.shape[1] - 1]
    assert first and last and max(first) < min(last)


@pytest.mark.parametrize("scale", [1, 4, 8])
def test_view_text_is_centred_on_the_anchor(scale):
    # H is symmetric both ways on its cap height, so its ink centres on the anchor tile's centre.
    tiles, _ = tt.text_tiles(tt.TextSpec("H", scale, tt.VIEW), _ANCHOR, _MAP, _MAP)
    us = [(x - _ANCHOR[0]) + (y - _ANCHOR[1]) for x, y in tiles]
    vs = [((y - _ANCHOR[1]) - (x - _ANCHOR[0])) / 2 for x, y in tiles]
    assert abs(sum(us) / len(us)) <= 0.5 and abs(sum(vs) / len(vs)) <= 0.5


@pytest.mark.parametrize("direction", tt.DIRECTIONS)
def test_clipping_at_each_edge_counts_dropped_tiles(direction):
    spec = tt.TextSpec("WIDE TEXT", 2, direction)
    full, _ = tt.text_tiles(spec, _ANCHOR, _MAP, _MAP)
    for anchor in [(0, 200), (_MAP - 1, 200), (200, 0), (200, _MAP - 1)]:
        tiles, clipped = tt.text_tiles(spec, anchor, _MAP, _MAP)
        assert clipped > 0 and len(tiles) + clipped == len(full)
        assert all(0 <= x < _MAP and 0 <= y < _MAP for x, y in tiles)


def test_empty_text_writes_nothing():
    assert tt.text_tiles(tt.TextSpec("   "), _ANCHOR, _MAP, _MAP) == ([], 0)
    assert tt.text_tiles(tt.TextSpec("é"), _ANCHOR, _MAP, _MAP) == ([], 0)


def test_ink_border_is_the_outline():
    block = [(x, y) for x in range(4) for y in range(4)]
    border = set(tt.ink_border(block))
    assert border == {t for t in block if 0 in t or 3 in t}


def test_tool_options_direction_literals_match():
    from descape import tool_options

    assert tool_options.option("text_direction").choices == tt.DIRECTIONS
