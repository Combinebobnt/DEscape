"""Turning or flipping a pasted region as a block (GH #197), and a unit
selection or Select region in place (TASK-256).

Qt-free, like region_clipboard.py, and nothing here writes. transform_block()
takes a RegionBlock and returns a new one, which the viewer re-pastes in place
of the paste it undoes, so every unit of the result is a new add(), exactly as
in Map mirroring. plan_in_place() plans the same images for units that already
exist, which the viewer writes through UnitEditModel's guarded setters, keeping
each unit's reference_id. Both take each unit's const, position and rotation
from mirror_tools.unit_image(), the functions Mirror Map uses. So an ANGLE
facing goes through facing_image(), a wall's shape index through
wall_index_image() (integer-encoded files only), a gate through
reorient_gate_const(), a bridge (1x1 wooden pieces too), chain, longhouse
or blocker through reorient_object_const() (object_orientation.py's
siblings, a bridge's ends included), a DE bridge piece's frame through
reorient_piece_frame(), and every other rotation is copied verbatim. A gate's
corner piece in the same block and player takes gate_orientation.corner_piece()
of its gate's image (placement_rules.corner_pairs(), TASK-589).

Only the eight D4 elements, which are exact on the tile lattice. The block sits
in block-local coordinates on an N x N square, N = max(width, height), the
element runs with n = N, and the image rectangle's low corner is subtracted
again. Measured exact (2026-10-12) for every gate const, building parity and
1x1 unit on a tile boundary at a block's edge: 291,200 footprint checks, no
mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

from descape import (
    gate_orientation,
    mirror_tools,
    object_orientation,
    placement_rules,
    render_units,
    unit_rotation,
    unit_sprites,
)
from descape.region_clipboard import RegionBlock
from descape.terrain_palette import tile_span

# `r` turns a facing the way rotate_step(+1) does, clockwise on screen. The
# flips mirror across the selection's own edges, named by the compass corners
# they swap as Mirror Map names them (mx: West <-> North, my: West <-> South),
# which holds in every view. A screen mirror (`a`/`d`) swaps the tile axes on
# the diamond grid, so in Stepped it looked like a quarter turn (TASK-613).
ROTATE_CW, ROTATE_CCW, FLIP_WEST_NORTH, FLIP_WEST_SOUTH = "r", "r3", "mx", "my"
# One half turn, for the selection knob (TASK-255): two quarter calls could refuse midway.
ROTATE_HALF = "r2"
ROTATIONS = (ROTATE_CW, ROTATE_HALF, ROTATE_CCW)


@dataclass(frozen=True)
class BlockTransform:
    block: RegionBlock
    # Units drawn as before though the block turned: a non-square span or a 2x2 wooden
    # bridge with no gate or object sibling under an axis-swapping element, and every cliff.
    kept_orientation: int


def _keeps_orientation(unit_const: int, element: str) -> bool:
    if unit_const in unit_sprites.cliff_consts():
        return True
    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    if element not in mirror_tools.AXIS_SWAPPING:
        return False
    if span_x == span_y:
        return object_orientation.has_unturned_axis(unit_const)
    return not gate_orientation.is_gate(unit_const) and not object_orientation.has_siblings(unit_const)


def frame(element: str, w: int, h: int) -> tuple[int, int, int, int, int]:
    """(n, low_x, low_y, new_w, new_h): the padded square's size, the image
    rectangle's low corner on it, and the image's size."""
    n = max(w, h)
    fn = mirror_tools.TRANSFORMS[element]
    corners = (fn(0, 0, n), fn(w - 1, h - 1, n))
    low_x, low_y = min(c[0] for c in corners), min(c[1] for c in corners)
    new_w, new_h = (h, w) if element in mirror_tools.AXIS_SWAPPING else (w, h)
    return n, low_x, low_y, new_w, new_h


def unit_images(units, element: str, w: int, h: int, file_radian: bool) -> list[tuple[int, float, float, float]]:
    """(const, x, y, rotation) of each unit's image under `element`, in the
    image rectangle's own coordinates, for a w x h block. `units` carry
    unit_const, rotation, a block-local dx/dy and a garrison_slot (a
    RegionUnit, or a LocalUnit for a placed one). An occupant takes its
    holder's image position, since the app keeps occupants on their host's
    point and a 1x1 occupant would otherwise snap a tile away from an
    even-span host (a castle at (4.0, 4.0) under `r` lands at (3.0, 4.0), its
    occupant's own image at (2.0, 4.0))."""
    n, low_x, low_y, _new_w, _new_h = frame(element, w, h)
    images = [mirror_tools.unit_image(u, u.dx, u.dy, element, n, file_radian) for u in units]
    result = []
    for unit, (own_const, own_x, own_y, rotation) in zip(units, images, strict=True):
        x, y, unit_const = own_x, own_y, own_const
        if 0 <= unit.garrison_slot < len(images):
            _holder_const, x, y, _holder_rotation = images[unit.garrison_slot]
        gate = getattr(unit, "gate", -1)
        if 0 <= gate < len(images):
            # TASK-532: a carried corner piece takes its gate image's own corner, not reorient_gate_const()'s verbatim one.
            unit_const = gate_orientation.corner_piece(images[gate][0]) or own_const
        result.append((unit_const, x - low_x, y - low_y, rotation))
    return result


def transform_block(block: RegionBlock, element: str, file_radian: bool) -> BlockTransform:
    """`block` under D4 `element`. "id" returns `block` itself, so a turn back
    to the start re-pastes the very block first pasted. Units keep their order
    and garrison_slot, and take unit_images()' answer."""
    if element not in mirror_tools.TRANSFORMS:
        raise ValueError(f"transform_block: {element!r} is not a D4 element")
    if element == "id":
        return BlockTransform(block, 0)
    w, h = block.width, block.height
    n, low_x, low_y, new_w, new_h = frame(element, w, h)
    fn = mirror_tools.TRANSFORMS[element]

    terrain_ids: tuple[int, ...] = ()
    elevations: tuple[int, ...] = ()
    layers: tuple[int, ...] = ()
    if block.has_tiles:
        order = [0] * (w * h)
        for y in range(h):
            for x in range(w):
                image_x, image_y = fn(x, y, n)
                order[(image_y - low_y) * new_w + (image_x - low_x)] = y * w + x
        terrain_ids = tuple(block.terrain_ids[i] for i in order)
        elevations = tuple(block.elevations[i] for i in order)
        layers = tuple(block.layers[i] for i in order)

    images = unit_images(_local_units(block.units), element, w, h, file_radian)
    units = [
        replace(unit, unit_const=unit_const, dx=x, dy=y, rotation=rotation)
        for unit, (unit_const, x, y, rotation) in zip(block.units, images, strict=True)
    ]
    kept = sum(1 for unit in block.units if _keeps_orientation(unit.unit_const, element))
    result = RegionBlock(
        width=new_w,
        height=new_h,
        terrain_ids=terrain_ids,
        elevations=elevations,
        layers=layers,
        units=tuple(units),
        dataset=block.dataset,
        legacy=block.legacy,
        mapped=block.mapped,
    )
    return BlockTransform(result, kept)


def _local_units(units) -> list[LocalUnit]:
    """`units` as LocalUnits, each corner piece paired with its gate in the
    same player's rows (placement_rules.corner_pairs(), TASK-589)."""
    by_player: dict[int, list[int]] = {}
    for index, unit in enumerate(units):
        by_player.setdefault(unit.player, []).append(index)
    gate_of: dict[int, int] = {}
    for indices in by_player.values():
        pairs = placement_rules.corner_pairs([(units[i].unit_const, units[i].dx, units[i].dy) for i in indices])
        gate_of.update((indices[piece], indices[gate]) for piece, gate in pairs.items())
    return [
        LocalUnit(u.unit_const, u.rotation, u.dx, u.dy, u.garrison_slot, gate_of.get(i, -1))
        for i, u in enumerate(units)
    ]


def pivot2_of(anchor: tuple[int, int], block: RegionBlock) -> tuple[int, int]:
    """The block's centre at `anchor`, doubled so it stays an integer."""
    return 2 * anchor[0] + block.width, 2 * anchor[1] + block.height


def anchor_for(pivot2: tuple[int, int], block: RegionBlock) -> tuple[int, int]:
    """The anchor that centres `block` on a doubled pivot. With an odd
    width - height the block sits half a tile toward the top-left, and four
    quarter turns still land back on the first anchor."""
    return _centred(pivot2, block.width, block.height)


def _centred(pivot2: tuple[int, int], width: int, height: int) -> tuple[int, int]:
    return (pivot2[0] - width) // 2, (pivot2[1] - height) // 2


def turned_rect(
    pivot2: tuple[int, int], width: int, height: int, element: str
) -> tuple[int, int, int, int]:
    """The half-open rect a width x height block takes under `element` about
    a doubled pivot, by dimensions alone (the selection knob's outline, TASK-255)."""
    _n, _low_x, _low_y, new_w, new_h = frame(element, width, height)
    x, y = _centred(pivot2, new_w, new_h)
    return x, y, x + new_w, y + new_h


class LocalUnit(NamedTuple):
    """What unit_images() reads of a placed unit, in block-local coordinates."""

    unit_const: int
    rotation: float
    dx: float
    dy: float
    garrison_slot: int
    gate: int = -1  # the member index of the gate this unit is a corner piece of (TASK-532)


@dataclass(frozen=True)
class FirstUnit:
    """A placed unit as a selection transform first found it (TASK-256).
    `key` is the caller's handle for it, opaque here; `holder` is the index in
    the same list of the unit it is garrisoned in, or -1; `gate` the index of
    the gate whose corner piece it is, or -1 (TASK-532)."""

    key: object
    unit_const: int
    x: float
    y: float
    rotation: float
    holder: int = -1
    gate: int = -1


# InPlaceImage.rotation_write's three kinds: a facing for set_rotation(), a shape index for
# set_wall_variant(), a DE bridge piece's frame for set_variant() (TASK-705).
WRITE_ANGLE, WRITE_WALL, WRITE_VARIANT = "angle", "wall", "variant"


@dataclass(frozen=True)
class InPlaceImage:
    key: object
    unit_const: int
    x: float
    y: float
    # (WRITE_ANGLE, facing), (WRITE_WALL, index), (WRITE_VARIANT, frame), or None to keep the rotation verbatim.
    rotation_write: tuple[str, float] | None


@dataclass(frozen=True)
class InPlacePlan:
    images: tuple[InPlaceImage, ...]
    rect: tuple[int, int, int, int]  # the image rectangle, half-open (tx0, ty0, tx1, ty1)
    block: RegionBlock | None  # the turned tiles, to write at rect's low corner; None without tiles or for id
    kept_orientation: int


def plan_in_place(
    first_units,
    element: str,
    rect: tuple[int, int, int, int],
    file_radian: bool,
    tiles: RegionBlock | None = None,
    offset: tuple[int, int] = (0, 0),
) -> InPlacePlan:
    """Where `element` sends each of `first_units` (FirstUnits) when the
    half-open `rect` turns about its own centre, as the existing units it
    edits rather than new ones (TASK-256). The images are unit_images()', so
    the per-const rules are the region turn's and Mirror Map's: an ANGLE
    facing through facing_image(), a wall's shape index through
    wall_index_image() in an integer-encoded file only, a gate or an
    orientation-sibling object through mirror_tools.image_const(), a DE bridge
    piece's frame through reorient_piece_frame() (WRITE_VARIANT), every other
    rotation verbatim (rotation_write None).
    The image rectangle is centred on `rect`'s doubled centre by anchor_for(),
    so a caller that always plans from the same first state and the element
    composed since cannot drift. `tiles` is `rect`'s tiles-only block, turned
    into `block`. Then the whole plan moves by the whole-tile `offset`
    (TASK-448): turning a moved region about its own centre equals this turn
    then the move, so a run of turns and moves stays one composed plan. "id"
    with a zero offset plans nothing; with an offset every unit is translated
    with its rotation verbatim and `block` is `tiles`. Reads only."""
    if element not in mirror_tools.TRANSFORMS:
        raise ValueError(f"plan_in_place: {element!r} is not a D4 element")
    dx, dy = offset
    tx0, ty0, tx1, ty1 = rect
    if element == "id":
        if (dx, dy) == (0, 0):
            return InPlacePlan((), rect, None, 0)
        images = tuple(InPlaceImage(u.key, u.unit_const, u.x + dx, u.y + dy, None) for u in first_units)
        return InPlacePlan(images, (tx0 + dx, ty0 + dy, tx1 + dx, ty1 + dy), tiles, 0)
    w, h = tx1 - tx0, ty1 - ty0
    if tiles is not None and (tiles.width, tiles.height) != (w, h):
        raise ValueError(f"plan_in_place: a {tiles.width}x{tiles.height} tiles block for a {w}x{h} rect")
    local = [LocalUnit(u.unit_const, u.rotation, u.x - tx0, u.y - ty0, u.holder, u.gate) for u in first_units]
    _n, _low_x, _low_y, new_w, new_h = frame(element, w, h)
    ax, ay = _centred((tx0 + tx1, ty0 + ty1), new_w, new_h)
    ax, ay = ax + dx, ay + dy
    images = tuple(
        InPlaceImage(first.key, unit_const, ax + x, ay + y, _rotation_write(first, rotation, file_radian))
        for first, (unit_const, x, y, rotation) in zip(
            first_units, unit_images(local, element, w, h, file_radian), strict=True
        )
    )
    block = None if tiles is None else transform_block(tiles, element, file_radian).block
    kept = sum(1 for first in first_units if _keeps_orientation(first.unit_const, element))
    return InPlacePlan(images, (ax, ay, ax + new_w, ay + new_h), block, kept)


def _rotation_write(first: FirstUnit, rotation: float, file_radian: bool) -> tuple[str, float] | None:
    """How a planned rotation reaches the model: ANGLE consts through
    set_rotation(), a DE bridge piece whose frame changed through
    set_variant(), a wall whose index changed (integer-encoded file) through
    set_wall_variant(), and nothing else at all."""
    if unit_rotation.rotation_is_angle(first.unit_const):
        return (WRITE_ANGLE, rotation)
    if mirror_tools.frame_turns(first.unit_const):
        return None if rotation == float(first.rotation) else (WRITE_VARIANT, rotation)
    if file_radian or not unit_sprites.rotation_variant_eligible(first.unit_const):
        return None
    if rotation == float(first.rotation):
        return None
    return (WRITE_WALL, int(rotation))


def image_on_map(unit_const: int, x: float, y: float, map_width: int, map_height: int) -> bool:
    """Whether a `unit_const` at (x, y) has its whole footprint on the map."""
    span_x, span_y = tile_span(unit_const, render_units.NON_BUILDING_SPAN)
    return _axis_on_map(x, span_x, map_width) and _axis_on_map(y, span_y, map_height)


def _axis_on_map(coord: float, span: int, size: int) -> bool:
    if span == 1:
        # The sign is tested on the float: int() truncates toward zero, so -0.5 would pass as tile 0.
        return coord >= 0 and int(coord) < size
    low = render_units._span_start(coord, span)
    return 0 <= low <= size - span


def lands_on_map(block: RegionBlock, anchor: tuple[int, int], map_width: int, map_height: int) -> bool:
    """Whether the block's rectangle at `anchor` covers any on-map tile. A
    turn, unlike a move, can carry a block entirely off the map: a 20x2 block
    pasted at (119, 60) on a 120 map turns to (128, 51)."""
    x, y = anchor
    return x < map_width and y < map_height and x + block.width > 0 and y + block.height > 0
