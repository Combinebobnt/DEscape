"""A unit's composite drawn below full alpha: Translucent Walls (GH #35) and a
non-Alive Unit State's fade (unit_state.py). unit_sprites.sprite_pieces_for()
is the one caller; split out of unit_sprites.py for its line ceiling.

Two shapes. A slot-free composite (a wall with its flag, a gate with its
pillars) flattens to one piece, so the alpha is uniform within the unit and
overlapping pieces do not stack. A composite whose pieces carry depth slots (a
town centre, a pasture) keeps its pieces, so a unit between its back and front
pieces still paints between them: each piece's alpha is cut by the pieces
drawn over it, a_i * prod_{j>i}(1 - a_j) * alpha, which paints the flatten's
own pixels in any order wherever the pieces' alphas are 0 or 255.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from descape import unit_sprites as us

# Revert switch: False flattens a slotted composite too, so it paints at its anchor.
FADE_SLOTTED_IN_PLACE = True


def faded_pieces(
    unit_const: int, entry: dict, rotation: float, team_index: int, half_w: int,
    tree_scale: float, seed: int | None, hero_glow: bool, alpha: float,
) -> list[us.SpritePiece]:
    """sprite_pieces_for()'s pieces at `alpha`, [] on any failure."""
    if FADE_SLOTTED_IN_PLACE and any("slot" in piece for piece in entry.get("pieces") or ()):
        return _cut_pieces(unit_const, entry, rotation, team_index, half_w, tree_scale, seed, hero_glow, alpha)
    draw = faded_draw(unit_const, entry, rotation, team_index, half_w, tree_scale, seed, hero_glow, alpha)
    return [] if draw is None else [us.SpritePiece(draw=draw, dx=0, dy=0)]


def _fade_key(
    tag: str, unit_const: int, entry: dict, rotation: float, team_slot: int, half_w: int,
    tree_scale: float, seed: int | None, hero_glow: bool, alpha: float,
) -> tuple:
    """_scaled_cache's key. _frame_key() resolves every piece's frame, a seeded
    one included; _art_key() tells two owners' art apart."""
    return (
        tag, unit_const, us._art_key(entry), us._body_offset(entry), us._frame_key(unit_const, entry, rotation, seed=seed),
        team_slot, half_w, tree_scale, hero_glow, alpha, us._hi_res, us._smooth_shrink,
    )


def faded_draw(
    unit_const: int, entry: dict, rotation: float, team_index: int, half_w: int,
    tree_scale: float, seed: int | None, hero_glow: bool, alpha: float,
) -> us.SpriteDraw | None:
    """A unit's whole composite as one tinted, scaled SpriteDraw with `alpha`
    applied. None on any failure sprite_for() lists, or a lost parent piece.

    The opaque path's own scaled pieces, flattened. Flattening after the
    resize keeps every pixel where the layer-off draw puts it; a native-scale
    flatten rounds one union hotspot instead of each piece's, which moved
    composites by up to 1px. A flattened piece has no depth slot, which is why
    faded_pieces() sends a slotted composite to _cut_pieces() instead. Then the
    alpha multiply, as round(a * alpha). tree_scale and hero_glow reach the
    pieces as on the opaque path.

    Cached in _scaled_cache under a key of its own, for the reasons
    _draw_for_entry() gives for its own."""
    team_slot = team_index % len(us.TEAM_COLORS)
    key = _fade_key("fade", unit_const, entry, rotation, team_slot, half_w, tree_scale, seed, hero_glow, alpha)
    hit = us._scaled_cache.get_or_none(key)
    if hit is not None:
        return None if hit is us._MISS else hit
    pieces = us._opaque_pieces(unit_const, entry, rotation, team_slot, half_w, tree_scale, seed, hero_glow)
    assembled = us._assembled_with_origin(pieces)
    draw = None
    if assembled is not None:
        rgba, ox, oy = assembled
        draw = us._with_alpha(us.SpriteDraw(rgba=rgba, hotspot_x=-ox, hotspot_y=-oy), alpha)
    us._scaled_cache.put(key, us._MISS if draw is None else draw)  # see _MISS
    return draw


def _cut_pieces(
    unit_const: int, entry: dict, rotation: float, team_index: int, half_w: int,
    tree_scale: float, seed: int | None, hero_glow: bool, alpha: float,
) -> list[us.SpritePiece]:
    """A slotted composite's pieces, each keeping its dx, dy, slot, ground,
    bbox and hotspot, with its alpha cut by the later pieces' (list order, the
    flatten's own) and multiplied by `alpha`. Every piece is kept, even one
    left with no ink, so the keys and order match the Alive contribution.
    Cached in _scaled_cache as a tuple, an empty result as _MISS."""
    team_slot = team_index % len(us.TEAM_COLORS)
    key = _fade_key("fade-pieces", unit_const, entry, rotation, team_slot, half_w, tree_scale, seed, hero_glow, alpha)
    hit = us._scaled_cache.get_or_none(key)
    if hit is not None:
        return [] if hit is us._MISS else list(hit)
    pieces = us._opaque_pieces(unit_const, entry, rotation, team_slot, half_w, tree_scale, seed, hero_glow)
    result: list[us.SpritePiece] = []
    if pieces:
        rects = us._piece_rects(pieces)
        ox, oy = min(r[0] for r in rects), min(r[1] for r in rects)
        # What the later pieces leave showing, per canvas pixel; walked front to back.
        clear = np.ones((max(r[3] for r in rects) - oy, max(r[2] for r in rects) - ox))
        for piece, (x0, y0, x1, y1) in reversed(list(zip(pieces, rects, strict=True))):
            view = clear[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
            own = piece.draw.rgba[..., 3].astype(np.float64)
            rgba = piece.draw.rgba.copy()
            # Uncovered, this is the flatten's own round(a * alpha).
            rgba[..., 3] = np.rint(own * view * alpha).astype(np.uint8)
            view *= 1.0 - own / 255.0
            draw = us.SpriteDraw(rgba=rgba, hotspot_x=piece.draw.hotspot_x, hotspot_y=piece.draw.hotspot_y)
            result.append(dataclasses.replace(piece, draw=draw))
        result.reverse()
    us._scaled_cache.put(key, tuple(result) if result else us._MISS)  # see _MISS
    return result
