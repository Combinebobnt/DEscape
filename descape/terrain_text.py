"""The Text tool's tiles: lettering in terrain (GH #297). Qt-free.

`layout()` sets a line of text in `pixel_font` as a bool mask of font
pixels; `text_tiles()` maps that mask onto map tiles in one of two
directions, independent of the view:

- `GRID`: font pixel (c, r) is a Scale x Scale block of tiles, c along x and
  r along y, so the text reads normally in Flat with Isometric off.
- `VIEW`: the text reads left to right, horizontally, in the isometric
  views. Measured in diamond half-widths from the anchor tile's centre, tile
  (dx, dy) has its centre at u = dx + dy across and v = (dy - dx) / 2 down
  (`iso_geometry.tile_screen_origin()`). A font pixel is a square screen
  cell of side P = 2 * Scale, and a tile is ink when its centre's cell is.
  Tile centres sit where u and 2v share parity, so each cell holds exactly
  P^2 = 4 * Scale^2 of them: no pixel is skipped and no tile claimed twice.

Both centre the text's box on the anchor, vertically on the cap height, so
a descender does not move the word. Elevation is ignored: the placement
samples the flat projection. A script may call `text_tiles()` and write the
tiles itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from descape import pixel_font

GRID = "grid"
VIEW = "view"
DIRECTIONS = (VIEW, GRID)


@dataclass(frozen=True)
class TextSpec:
    text: str
    scale: int = 1
    direction: str = VIEW
    bold: bool = False


def layout(text: str, bold: bool = False) -> tuple[np.ndarray, str]:
    """The mask in font pixels (rows down, columns right), one blank column
    between glyphs, and the characters the font lacks, each once in order.
    Bold widens each glyph one column, its ink smeared one pixel right."""
    parts: list[np.ndarray] = []
    missing: list[str] = []
    for ch in text:
        g = pixel_font.glyph(ch)
        if g is None:
            if ch not in missing:
                missing.append(ch)
            continue
        if bold:
            wide = np.zeros((g.shape[0], g.shape[1] + 1), dtype=bool)
            wide[:, :-1] |= g
            wide[:, 1:] |= g
            g = wide
        if parts:
            parts.append(np.zeros((pixel_font.ROWS, 1), dtype=bool))
        parts.append(g)
    if not parts:
        return np.zeros((pixel_font.ROWS, 0), dtype=bool), "".join(missing)
    return np.concatenate(parts, axis=1), "".join(missing)


def _grid_offsets(mask: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.nonzero(mask)
    x0 = -((mask.shape[1] * s) // 2)
    y0 = -((pixel_font.CAP_ROWS * s) // 2)
    by, bx = np.divmod(np.arange(s * s), s)
    dx = (x0 + cols[:, None] * s + bx[None, :]).ravel()
    dy = (y0 + rows[:, None] * s + by[None, :]).ravel()
    return dx, dy


def _view_offsets(mask: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    p = 2 * s
    # u across in half-widths and w = 2v down: both integers on the tile lattice.
    # The box starts at (u0, w0), so its centre (on the cap height) is the anchor's.
    u0, w0 = -mask.shape[1] * s, -pixel_font.CAP_ROWS * p
    u = np.arange(u0, u0 + mask.shape[1] * p)
    w = np.arange(w0, w0 + 2 * pixel_font.ROWS * p)
    uu, ww = np.meshgrid(u, w)
    uu, ww = uu.ravel(), ww.ravel()
    keep = (uu - ww) % 2 == 0
    uu, ww = uu[keep], ww[keep]
    ink = mask[(ww - w0) // (2 * p), (uu - u0) // p]
    uu, ww = uu[ink], ww[ink]
    return (uu - ww) // 2, (uu + ww) // 2


def text_tiles(
    spec: TextSpec, anchor: tuple[int, int], map_width: int, map_height: int, mask: np.ndarray | None = None
) -> tuple[list[tuple[int, int]], int]:
    """The tiles `spec` writes centred on `anchor`, sorted, and how many fell
    off the map. `mask` is `layout(spec.text, spec.bold)[0]` when the caller
    already has it."""
    if mask is None:
        mask = layout(spec.text, spec.bold)[0]
    if not mask.any():
        return [], 0
    s = max(1, int(spec.scale))
    dx, dy = (_grid_offsets if spec.direction == GRID else _view_offsets)(mask, s)
    xs, ys = dx + anchor[0], dy + anchor[1]
    on = (xs >= 0) & (xs < map_width) & (ys >= 0) & (ys < map_height)
    order = np.lexsort((ys[on], xs[on]))
    tiles = list(zip(xs[on][order].tolist(), ys[on][order].tolist(), strict=True))
    return tiles, int(xs.size - len(tiles))


def ink_border(tiles) -> list[tuple[int, int]]:
    """The tiles with a 4-neighbour outside the set: a big ghost's outline."""
    core = set(tiles)
    return [
        (x, y) for x, y in tiles
        if (x + 1, y) not in core or (x - 1, y) not in core or (x, y + 1) not in core or (x, y - 1) not in core
    ]
