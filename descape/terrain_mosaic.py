"""A 1999 terrain's square texture, built from its diamond tiles (TASK-430, D8).

The 1999 game draws a terrain as an n x n mosaic of isometric diamond tiles,
one SLP frame each: tile (x, y) of the map shows frame (x mod n) + (y mod n) * n,
in DEscape's axes (iso_geometry: screen x grows with x + y, screen y with y - x).
That order was measured on terrain.drs, every 1999 terrain seamless across its
tile edges under it and seamed under the other seven (transposed, mirrored).

DEscape's renderer wants a square texture covering asset_source.
TERRAIN_TEXTURE_SPAN tiles (column = x, row = y), so square_texture() pastes a
span x span isometric mosaic of the frames, wrapped one tile past each edge
the way the texture repeats, and samples it back to the square bilinearly. Where
n divides the span the result is the 1999 pattern exactly; for n = 6 or 3 the
pattern breaks once per span, where `x mod n` wraps (D8 accepts that seam).

Qt-free; the derived-root builder (legacy_content) is the only caller.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from descape import asset_source

# Square pixels per tile in a built texture: the 1999 diamond's own width, so at
# the zoom where DEscape's diamond is 96 px wide each source pixel lands on one.
SOURCE_TILE_PX = 96


def mosaic_side(frame_count: int) -> int:
    """n for an n x n mosaic of `frame_count` frames. ValueError when it is not a square."""
    n = round(frame_count ** 0.5)
    if n < 1 or n * n != frame_count:
        raise ValueError(f"{frame_count} frames is not an n x n terrain mosaic")
    return n


def square_texture(frames: Sequence[np.ndarray], tile_px: int = SOURCE_TILE_PX, span: int | None = None) -> np.ndarray:
    """The (side, side, 3) uint8 square texture of one terrain, side
    span * tile_px (asset_source.terrain_texture_size(tile_px) at the default
    span). `frames` are its decoded
    RGBA diamonds in stored order, all one size: the diamond's corners are the
    box's edge midpoints, and neighbours step half the box (rounded down) along
    each axis, so the 1999 frames' 97 x 49 boxes overlap by a pixel. Another
    `span` is for review packs only: one n divides has no wrap break."""
    n = mosaic_side(len(frames))
    height, width = frames[0].shape[:2]
    if any(f.shape[:2] != (height, width) for f in frames):
        raise ValueError("a terrain's frames differ in size")
    half_w, half_h = width // 2, height // 2
    span = asset_source.TERRAIN_TEXTURE_SPAN if span is None else span
    tiles = range(-1, span + 1)
    # Frame (x, y)'s box sits at ((x + y) * half_w, (y - x) * half_h) plus this origin.
    origin_x, origin_y = 2 * half_w, (span + 1) * half_h
    canvas = np.zeros((origin_y + (span + 1) * half_h + height, origin_x + 2 * span * half_w + width, 4), np.float32)
    for x in tiles:
        for y in tiles:
            frame = frames[(x % span) % n + ((y % span) % n) * n].astype(np.float32)
            left, top = origin_x + (x + y) * half_w, origin_y + (y - x) * half_h
            region = canvas[top : top + height, left : left + width]
            alpha = frame[..., 3:4] / 255.0
            region[..., :3] = region[..., :3] * (1 - alpha) + frame[..., :3] * alpha
            region[..., 3:] = np.maximum(region[..., 3:], frame[..., 3:])
    side = span * tile_px
    centres = (np.arange(side, dtype=np.float64) + 0.5) / tile_px
    my, mx = np.meshgrid(centres, centres, indexing="ij")
    # Map point (x, y) is its tile's left corner, the box's pixel (0, half_h): neighbours share corner pixels.
    sx = origin_x + (mx + my) * half_w
    sy = origin_y + half_h + (my - mx) * half_h
    return _bilinear(canvas, sx, sy)


def _bilinear(canvas: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """canvas sampled at (sx, sy), each tap weighted by its coverage, so a
    transparent pixel past a diamond's edge adds no black. ValueError where all
    four taps are transparent: a frame with a hole, which every 1999 terrain
    frame lacks (each is a full diamond), so the caller drops the terrain."""
    x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    rgb = np.zeros((*sx.shape, 3), np.float64)
    weight = np.zeros((*sx.shape, 1), np.float64)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            tap = canvas[y0 + dy, x0 + dx]
            w = wx * wy * (tap[..., 3:] / 255.0)
            rgb += tap[..., :3] * w
            weight += w
    if (weight <= 0).any():
        raise ValueError("a texture pixel fell outside every diamond")
    return np.clip(np.rint(rgb / weight), 0, 255).astype(np.uint8)
