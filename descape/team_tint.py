"""Player colour on a sprite: the game's own team shader (GH #82).

The MAIN layer renders the player-coloured region in near-grey, and the
PLAYERCOLOR layer is a per-pixel COVERAGE mask m (its interior sits at 255,
its boundary ramps: it is antialiasing, not a shade index). AoE2:DE's sprite
pixel shader turns the grey into the owner's colour T with a gradient map
pivoted on the pixel's luma, not a multiply, so bright cloth goes lighter
than T and dark cloth darker. In 0..1 values, per covered pixel:

    y     = dot(c, (0.299, 0.587, 0.114))          c = MAIN's rgb
    a     = dot(T, (0.299, 0.587, 0.114))
    P     = lerp(a, 0.5, m);  K = lerp(0.5, a, m)
    base  = y < P ? c * 2K : c * 2 * (K + 2 * (y - 0.5) * (0.5 - K))
    shade = y < P ? (y / P) * T : 1 - ((1 - y) / (1 - P)) * (1 - T)
    out   = lerp(base, shade, m)

At full coverage that is the classic overlay of T on y (pivot 0.5); partial
coverage blends towards MAIN. The shader's branch, its team luminance (taken
as 1) and its per-colour alpha a (taken as T's Rec.601 luma) are set at
runtime, so they were fitted against an in-game capture of every colour.
That fit is 6-10x closer than the old multiply but not exact: 4-8 levels RMS
per colour, blue the furthest, its capture a few levels higher in red and
green than this T allows. T is the game's spritecolors.json TeamColors block
(sprite_art.team_colors()), white for GAIA, which this formula brightens.

A mod's .smx is the exception: it stores a real playercolor index per pixel,
and the game's .smx shader reads that entry of the owner's playercolor_*.pal
and nothing more. smx_decoder marks those pixels and tinted() writes the
owner's palette row (sprite_art.player_rows()) there. The 256-entry
playercolor_*.pal files must NOT be used for the SLD tint: their entries
128..255 are all black, while MAIN's luma under the mask reaches 247.
"""

from __future__ import annotations

import numpy as np

from descape import composite_backend, smx_decoder

_F = np.float32
_W = (_F(0.299), _F(0.587), _F(0.114))
_NO_ROW = np.zeros((0, 3), dtype=np.uint8)


def _pivot(team: tuple[int, int, int]) -> np.float32:
    """a, the Rec.601 luma of the team colour in 0..1, float32 in the kernel's op order."""
    t = [_F(v) / _F(255) for v in team]
    return t[0] * _W[0] + t[1] * _W[1] + t[2] * _W[2]


def tinted(main: np.ndarray, playercolor: np.ndarray | None, team: tuple[int, int, int], row: np.ndarray | None = None):
    """MAIN with the team shader above applied through playercolor's
    coverage, alpha untouched. With the team's (256, 3) palette `row`, a pixel
    a mod .smx marked (smx_decoder.palette_marked()) then takes the row's
    colour at its index.

    Only covered pixels (alpha > 0 and a non-zero strength) run the float
    math; the rest keep their bytes. Past the early return the result is
    always a copy, even with nothing covered. The native kernel's tint_rgba()
    is the same float32 math, op for op (GH #254: the box path tints at
    native size); bytes round to nearest, as a UNORM target does."""
    if playercolor is None:
        return main
    kernel = composite_backend.native
    if kernel is not None:
        out = np.array(main, order="C")
        kernel.tint_rgba(
            out, np.ascontiguousarray(playercolor), *team,
            _NO_ROW if row is None else np.ascontiguousarray(row, dtype=np.uint8),
        )
        return out
    out = main.copy()
    covered = (playercolor[..., 3] > 0) & (playercolor[..., 0] > 0)
    if covered.any():
        out[covered, :3] = _shade(main[covered, :3], playercolor[covered, 0], team)
    if row is not None:
        smx_decoder.apply_palette_team(out, playercolor, row)
    return out


def multiplied(main: np.ndarray, coverage: np.ndarray, team: tuple[int, int, int]) -> np.ndarray:
    """The plain multiply, lerp(main, main * T, m), for DEscape's own editor-marker glyphs: the game never
    draws them, and the shader would wash their light badge out to near white. GAIA's white is identity."""
    if team == (255, 255, 255):
        return main
    out = main.copy()
    covered = (coverage[..., 3] > 0) & (coverage[..., 0] > 0)
    rgb = main[covered, :3].astype(_F)
    m = (coverage[covered, 0].astype(_F) / _F(255))[:, None]
    t = np.array(team, dtype=_F) / _F(255)
    out[covered, :3] = np.clip(rgb * (_F(1) - m) + rgb * t * m, 0, 255).astype(np.uint8)
    return out


def _shade(rgb: np.ndarray, strength: np.ndarray, team: tuple[int, int, int]) -> np.ndarray:
    """(N, 3) uint8 MAIN and (N,) uint8 coverage, every one above 0, to (N, 3) uint8."""
    c = rgb.astype(_F) / _F(255)
    m = strength.astype(_F) / _F(255)
    t = np.array([_F(v) / _F(255) for v in team], dtype=_F)
    a = _pivot(team)
    half, one, two = _F(0.5), _F(1), _F(2)
    y = c[:, 0] * _W[0] + c[:, 1] * _W[1] + c[:, 2] * _W[2]
    p = a + (half - a) * m
    k = half + (a - half) * m
    below = (y < p)[:, None]
    hi = ((y - half) * two * (half - k) + k) * two
    base = c * np.where(below, (k + k)[:, None], hi[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_shade = (y / p)[:, None] * t
        hi_shade = one - ((one - y) / (one - p))[:, None] * (one - t)
    shade = np.where(below, lo_shade, hi_shade)
    out = base + (shade - base) * m[:, None]
    return np.clip(out * _F(255) + half, _F(0), _F(255)).astype(np.uint8)
