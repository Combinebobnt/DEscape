"""Selection handles (TASK-255): what a selection's edge, corner and rotate
handles are, where they sit and what a knob drag turns, kept Qt-free so the
rules test without a view.

The window decides which selection gets handles and pushes one HandleSpec;
MapView draws them, hit-tests them in viewport pixels and reports a finished
drag through its hooks (map_view_handles.py). Zone names are
trigger_geometry.AREA_ZONES' (n/s the y-min/y-max side, w/e the x-min/x-max
side), so MapView's area-edit cursor applies to them unchanged.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from descape import trigger_geometry

KIND_REGION, KIND_PASTE, KIND_GROUP = "region", "paste", "group"
ZONE_ROTATE = "rotate"
CORNERS = ("nw", "ne", "se", "sw")
EDGES = ("n", "e", "s", "w")

# Screen pixels, at every zoom (ItemIgnoresTransformations).
HANDLE_PX = 7.0
KNOB_PX = 9.0
HIT_RADIUS_PX = 7.0
KNOB_GAP_PX = 24.0
KNOB_MARGIN_PX = 12.0
# Below this on either screen axis of the rect only the corners show; below HIDE_PX none do.
CORNERS_ONLY_PX = 48.0
HIDE_PX = 20.0


@dataclass(frozen=True)
class HandleSpec:
    """One selection's handles. `rect` is half-open (tx0, ty0, tx1, ty1);
    `resize` shows the edge and corner handles (a region resizes, a group
    spreads), `rotate` the knob. `min_size` is the smallest (w, h) a spread
    may reach: the largest member's span per axis."""

    kind: str
    rect: tuple[int, int, int, int]
    resize: bool
    rotate: bool
    min_size: tuple[int, int] = (1, 1)


def shown_zones(width_px: float, height_px: float, resize: bool) -> tuple[str, ...]:
    """The edge and corner zones drawn for a rect this many screen pixels across each map axis."""
    if not resize or min(width_px, height_px) < HIDE_PX:
        return ()
    if min(width_px, height_px) < CORNERS_ONLY_PX:
        return CORNERS
    return CORNERS + EDGES


def corner_tile_sides(rect: tuple[int, int, int, int]) -> dict[str, tuple[int, int, str, int]]:
    """Each corner as (tile_x, tile_y, side, end): the end point (0 first, -1
    last) of that tile edge which is the ring's corner vertex, so a handle
    rides the same Stepped riser or Sloped warp the ring does."""
    tx0, ty0, tx1, ty1 = rect
    return {
        "nw": (tx0, ty0, "up_left", 0),
        "ne": (tx1 - 1, ty0, "up_left", -1),
        "se": (tx1 - 1, ty1 - 1, "up_right", -1),
        "sw": (tx0, ty1 - 1, "right", -1),
    }


def edge_tile_side(rect: tuple[int, int, int, int], zone: str) -> tuple[int, int, str, bool]:
    """(tile_x, tile_y, side, whole) for an edge zone's handle: the middle
    tile's edge, its arc midpoint when `whole`, else (an even count of tiles)
    the edge's first end, which is the vertex shared with the tile before it."""
    tx0, ty0, tx1, ty1 = rect
    w, h = tx1 - tx0, ty1 - ty0
    if zone in ("n", "s"):
        odd = w % 2 == 1
        # Side "up_left" runs x-ascending, "right" x-descending: the even case's shared vertex is each one's first end.
        x = tx0 + (w - 1) // 2 if odd else (tx0 + w // 2 if zone == "n" else tx0 + w // 2 - 1)
        return (x, ty0, "up_left", odd) if zone == "n" else (x, ty1 - 1, "right", odd)
    odd = h % 2 == 1
    y = ty0 + (h - 1) // 2 if odd else (ty0 + h // 2 if zone == "e" else ty0 + h // 2 - 1)
    return (tx1 - 1, y, "up_right", odd) if zone == "e" else (tx0, y, "left", odd)


def arc_midpoint(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """The point halfway along a polyline by length (a Sloped tile edge is one)."""
    lengths = [math.dist(a, b) for a, b in itertools.pairwise(points)]
    half = sum(lengths) / 2
    for (a, b), length in zip(itertools.pairwise(points), lengths, strict=True):
        if half <= length and length > 0:
            t = half / length
            return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        half -= length
    return points[-1]


def knob_point(
    bounds: tuple[float, float, float, float], viewport: tuple[float, float]
) -> tuple[float, float] | None:
    """The knob's viewport point for a ring whose viewport bounds are
    (left, top, right, bottom): KNOB_GAP_PX above its top centre, clamped
    KNOB_MARGIN_PX inside the viewport, or None while none of it is on screen."""
    left, top, right, bottom = bounds
    vw, vh = viewport
    if right < 0 or bottom < 0 or left > vw or top > vh:
        return None
    x = (left + right) / 2
    y = top - KNOB_GAP_PX
    m = KNOB_MARGIN_PX
    return (min(max(x, m), max(m, vw - m)), min(max(y, m), max(m, vh - m)))


def quarter_turns(start_angle: float, end_angle: float) -> int:
    """The knob's snapped turn in quarter steps, 0..3, clockwise on screen.
    Angles are degrees from viewport-y-down atan2, so clockwise is positive."""
    delta = (end_angle - start_angle + 180.0) % 360.0 - 180.0
    return round(delta / 90.0) % 4


def screen_angle(centre: tuple[float, float], point: tuple[float, float]) -> float:
    return math.degrees(math.atan2(point[1] - centre[1], point[0] - centre[0]))


def resized_rect(
    rect: tuple[int, int, int, int], zone: str, dx: int, dy: int, map_w: int, map_h: int
) -> tuple[int, int, int, int]:
    """A region resize: trigger_geometry.dragged_area() on the inclusive
    coords, so the grabbed side may cross the opposite one, as Edit Area allows."""
    tx0, ty0, tx1, ty1 = rect
    x1, y1, x2, y2 = trigger_geometry.dragged_area((tx0, ty0, tx1 - 1, ty1 - 1), zone, (0, 0), (dx, dy), map_w, map_h)
    return (x1, y1, x2 + 1, y2 + 1)
