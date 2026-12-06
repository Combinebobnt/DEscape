"""Spreading or contracting a unit group by dragging its box (TASK-255).

Qt-free and model-free: the viewer gathers the members, asks plan_spread()
where each goes and writes the positions through the group move's own
setter (set_position), so only x and y change. Per axis, by each member's
footprint span on that axis:

- span > 1 (buildings, whose coordinates are multiples of 0.5): the
  footprint's low corner, render_units._span_start()'s half-up rounding, is
  mapped from [o0, o1 - s] onto [n0, n1 - s], snapped with floor(v + 0.5)
  and clamped, keeping the member's 0.0 or 0.5 offset, so flush members stay
  flush and a buildings-only group's result box is exactly the new box. A
  member spanning the whole old axis keeps its centre offset from the box's.
- span 1 (units, 1x1 objects): the stored coordinate itself scales into the
  new box.

Walls, gates and cliffs refuse: their shapes follow their neighbours, so
pulling a run apart would leave stale shapes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from descape import gate_orientation, unit_kind, unit_sprites
from descape.render_units import NON_BUILDING_SPAN, _span_start
from descape.terrain_palette import tile_span

REFUSED_FAMILY = "Spread: walls, gates and cliffs can't be spread; deselect them first"
# A span-1 coordinate scaled onto the box's far edge stays inside its last tile.
_EDGE_INSET = 1e-3


class SpreadMember(NamedTuple):
    key: object
    unit_const: int
    x: float
    y: float


@dataclass(frozen=True)
class SpreadPlan:
    positions: tuple[tuple[object, float, float], ...]  # (key, x, y) per member, in member order
    refusal: str | None


def _refused_const(unit_const: int) -> bool:
    return (
        gate_orientation.is_gate(unit_const)
        or unit_const in unit_sprites.wall_family_consts()
        or unit_const in unit_kind.cliff_consts()
    )


def min_extent(members: Sequence[SpreadMember]) -> tuple[int, int]:
    """The largest member span per axis: how small the box may get."""
    spans = [tile_span(m.unit_const, NON_BUILDING_SPAN) for m in members]
    return (max((s[0] for s in spans), default=1), max((s[1] for s in spans), default=1))


def any_clipped(members: Sequence[SpreadMember], map_w: int, map_h: int) -> bool:
    """Whether a member's footprint hangs off the map: the box (units_region())
    is clipped there, so a spread of it would push that member inward."""
    for m in members:
        span_x, span_y = tile_span(m.unit_const, NON_BUILDING_SPAN)
        lx, ly = _span_start(m.x, span_x), _span_start(m.y, span_y)
        if lx < 0 or ly < 0 or lx + span_x > map_w or ly + span_y > map_h:
            return True
    return False


def spread_rect(
    rect: tuple[int, int, int, int],
    zone: str,
    dx: int,
    dy: int,
    min_size: tuple[int, int],
    map_w: int,
    map_h: int,
) -> tuple[int, int, int, int]:
    """The half-open box after dragging `zone` by (dx, dy) tiles: only the
    grabbed sides move, never past the map edge and never closer to the
    opposite side than `min_size`, so every member still fits."""
    x0, y0, x1, y1 = rect
    min_w, min_h = min_size
    if "w" in zone:
        x0 = max(0, min(x0 + dx, x1 - min_w))
    elif "e" in zone:
        x1 = min(map_w, max(x1 + dx, x0 + min_w))
    if "n" in zone:
        y0 = max(0, min(y0 + dy, y1 - min_h))
    elif "s" in zone:
        y1 = min(map_h, max(y1 + dy, y0 + min_h))
    return (x0, y0, x1, y1)


def _axis(coord: float, span: int, o0: int, o1: int, n0: int, n1: int) -> float:
    o_len, n_len = o1 - o0, n1 - n0
    if span <= 1:
        value = n0 + (coord - o0) * (n_len / o_len)
        return min(max(value, float(n0)), n1 - _EDGE_INSET)
    low = _span_start(coord, span)
    offset = coord - (low + span / 2)
    if o_len <= span:
        target = (n0 + n1) / 2 + (low + span / 2 - (o0 + o1) / 2) - span / 2
    else:
        target = n0 + (low - o0) * ((n_len - span) / (o_len - span))
    new_low = min(max(math.floor(target + 0.5), n0), n1 - span)
    return new_low + span / 2 + offset


def plan_spread(
    members: Sequence[SpreadMember], old_rect: tuple[int, int, int, int], new_rect: tuple[int, int, int, int]
) -> SpreadPlan:
    """Where each member goes when its group's box `old_rect` becomes
    `new_rect` (both half-open), or a refusal with no positions."""
    if any(_refused_const(m.unit_const) for m in members):
        return SpreadPlan((), REFUSED_FAMILY)
    ox0, oy0, ox1, oy1 = old_rect
    nx0, ny0, nx1, ny1 = new_rect
    positions = []
    for m in members:
        span_x, span_y = tile_span(m.unit_const, NON_BUILDING_SPAN)
        x = m.x if (ox0, ox1) == (nx0, nx1) else _axis(m.x, span_x, ox0, ox1, nx0, nx1)
        y = m.y if (oy0, oy1) == (ny0, ny1) else _axis(m.y, span_y, oy0, oy1, ny0, ny1)
        positions.append((m.key, x, y))
    return SpreadPlan(tuple(positions), None)
