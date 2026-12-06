"""A macro run turned or flipped by one of the eight D4 elements (TASK-729).

**A turned run is each step's image done by hand.** Every stored input (a
tile, point, span, region, delta, pick or key count) is mapped through the
element, and the run then drives the same handlers a plain run drives. No step
is handed a computed rotation, wall index or cliff frame: the handlers derive
them as they do for a hand edit.

The frame is the expansion's extent, turned as a w x h block by
region_transform's own frame rule, so a point's image is in the image
rectangle's own coordinates until the run lands it (`land()`). Called macros
were already flattened into the caller's frame by `macro.expand()`, so they
turn with it, about the caller's box.

Viewer-side: `macro` and `macro_steps` stay headless and never import this
module, which reaches the scenario parser through region_transform.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace

from descape import (
    brush,
    gate_orientation,
    macro,
    macro_steps,
    macro_unit_steps,
    mirror_tools,
    move_turn,
    place_rotation,
    region_transform,
    unit_rotation,
)
from descape.macro_consts import TRANSFORM_ELEMENTS
from descape.render_units import NON_BUILDING_SPAN
from descape.terrain_palette import tile_span
from descape.unit_model import reanchored

ID = "id"
# The menu's order: As Recorded, then Flip and Rotate Group's own labels.
ELEMENTS = (ID, *TRANSFORM_ELEMENTS)
# Determinant -1: a facing or gate turn runs the other way in the image.
MIRRORS = frozenset({"mx", "my", "d", "a"})
_LINE_SWAP = {brush.BRUSH_SHAPE_LINE_X: brush.BRUSH_SHAPE_LINE_Y, brush.BRUSH_SHAPE_LINE_Y: brush.BRUSH_SHAPE_LINE_X}


def element_text(element: str) -> str:
    """ "a quarter turn clockwise", or "" for the identity."""
    return TRANSFORM_ELEMENTS.get(element, "")


@dataclass(frozen=True)
class Turn:
    """`element` on the inclusive w x h frame whose low corner is (x0, y0).
    Every primitive answers in the image rectangle's own coordinates."""

    element: str
    x0: int
    y0: int
    w: int
    h: int

    def __post_init__(self):
        if self.element not in mirror_tools.TRANSFORMS:
            raise ValueError(f"{self.element!r} is not a D4 element")
        n, low_x, low_y, new_w, new_h = region_transform.frame(self.element, self.w, self.h)
        object.__setattr__(self, "_n", n)
        object.__setattr__(self, "_low", (low_x, low_y))
        object.__setattr__(self, "size", (new_w, new_h))

    @property
    def swaps_axes(self) -> bool:
        return self.element in mirror_tools.AXIS_SWAPPING

    @property
    def mirrors(self) -> bool:
        """Determinant -1: the four flips."""
        return self.element in MIRRORS

    def tile(self, x: int, y: int) -> tuple[int, int]:
        ix, iy = mirror_tools.TRANSFORMS[self.element](x - self.x0, y - self.y0, self._n)
        return ix - self._low[0], iy - self._low[1]

    def box(self, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
        """A half-open box's image, half-open."""
        (ax, ay), (bx, by) = self.tile(x0, y0), self.tile(x1 - 1, y1 - 1)
        return min(ax, bx), min(ay, by), max(ax, bx) + 1, max(ay, by) + 1

    def cell(self, x: int, y: int, width: int, height: int) -> tuple[int, int]:
        """The image's low corner for a `width` x `height` footprint at (x, y)."""
        return self.box(x, y, x + width, y + height)[:2]

    def vector(self, dx: float, dy: float) -> tuple[float, float]:
        """The linear part, on a delta."""
        fn, n = mirror_tools.TRANSFORMS[self.element], 16
        ox, oy = fn(0, 0, n)
        (ax, ay), (bx, by) = (fn(1, 0, n)[0] - ox, fn(1, 0, n)[1] - oy), (fn(0, 1, n)[0] - ox, fn(0, 1, n)[1] - oy)
        return type(dx)(ax * dx + bx * dy), type(dy)(ay * dx + by * dy)

    def point(self, unit_const: int, x: float, y: float) -> tuple[float, float]:
        """A `unit_const` placed at (x, y), as its image under the element is placed (span-aware)."""
        unit = region_transform.LocalUnit(unit_const, 0.0, x - self.x0, y - self.y0, -1)
        _const, ix, iy, _rotation = region_transform.unit_images([unit], self.element, self.w, self.h, False)[0]
        return ix, iy

    def brush_shape(self, shape: str) -> str:
        return _LINE_SWAP.get(shape, shape) if self.swaps_axes else shape

    def brush_cursor(self, x: int, y: int, size: int, shape: str) -> tuple[int, int]:
        """The cursor whose footprint, under the image shape, is the image of the footprint at (x, y)."""
        lo_x, hi_x, lo_y, hi_y = _footprint_box(size, shape)
        ix0, iy0, _ix1, _iy1 = self.box(x + lo_x, y + lo_y, x + hi_x + 1, y + hi_y + 1)
        image_lo_x, _hx, image_lo_y, _hy = _footprint_box(size, self.brush_shape(shape))
        return ix0 - image_lo_x, iy0 - image_lo_y

    def conjugate(self, element: str) -> str:
        """`element` acting in the turned frame: g e g^-1."""
        return mirror_tools.compose(self.element, mirror_tools.compose(element, mirror_tools.invert(self.element)))

    def turn_pick(self, picks: Mapping) -> dict:
        """D7: a pick turns as the unit it would place. The ghost's pending state maps as
        mirror_tools.unit_image() maps a placed unit's rotation."""
        picks = dict(picks)
        const = picks.get("object_id")
        if const is None:
            return picks
        picks["object_id"] = mirror_tools.image_const(const, self.element)
        state = picks.get("place_rotation")
        if state is None:
            return picks
        state = dict(state)
        if unit_rotation.rotation_is_angle(const):
            state["facing"] = mirror_tools.facing_image(float(state["facing"]), self.element, unit_rotation.angle_count_for(const))
        elif mirror_tools.frame_turns(const):
            pending = place_rotation.PlaceRotation(float(state["facing"]), state["variant"], state["variant_const"])
            variant = place_rotation.variant_for(pending, const)
            state["variant"] = int(mirror_tools.reorient_piece_frame(const, float(variant), self.element))
            state["variant_const"] = picks["object_id"]
        elif state.get("variant_const") == const:
            # A sibling keeps the variant index, as unit_images() keeps a placed one's rotation.
            state["variant_const"] = picks["object_id"]
        picks["place_rotation"] = state
        return picks


def _footprint_box(size: int, shape: str) -> tuple[int, int, int, int]:
    """(lo_x, hi_x, lo_y, hi_y): a brush footprint's box as offsets from its cursor."""
    lo, hi = brush._box(brush.clamp_brush_size(size))
    if shape == brush.BRUSH_SHAPE_LINE_X:
        return lo, hi, 0, 0
    if shape == brush.BRUSH_SHAPE_LINE_Y:
        return 0, 0, lo, hi
    return lo, hi, lo, hi


def recorded_latch(latch, element: str):
    """A latch read from the turned pick, as the recorded pick would have read it: its consts
    mapped back and its cell taken from their spans (unit_shape.latch_for()'s rule)."""
    back = mirror_tools.invert(element)
    consts = tuple(dict.fromkeys(mirror_tools.image_const(const, back) for const in latch.consts))
    if (latch.W, latch.H) == (1, 1) and all(tile_span(c, NON_BUILDING_SPAN) == (1, 1) for c in consts):
        return dataclasses.replace(latch, consts=consts)
    spans = [tile_span(const, NON_BUILDING_SPAN) for const in consts]
    return dataclasses.replace(latch, consts=consts, W=max(w for w, _ in spans), H=max(h for _, h in spans))


# -- Per kind -------------------------------------------------------------------


@dataclass(frozen=True)
class ShapeImage:
    """D8: a turned shape step's recorded data and frame, which its runner computes on before turning."""

    data: Mapping
    call_offset: tuple[int, int]
    map_size: tuple[int, int]
    turn: Turn
    run_offset: tuple[int, int] = (0, 0)

    def _moved(self, x: int, y: int) -> tuple[int, int]:
        return x + self.call_offset[0], y + self.call_offset[1]

    def _landed(self, x: int, y: int) -> tuple[int, int]:
        return x + self.run_offset[0], y + self.run_offset[1]

    def tile(self, x: int, y: int) -> tuple[int, int]:
        return self._landed(*self.turn.tile(*self._moved(x, y)))

    def cursor(self, x: int, y: int, size: int, shape: str) -> tuple[int, int]:
        return self._landed(*self.turn.brush_cursor(*self._moved(x, y), size, shape))

    def cell(self, x: int, y: int, width: int, height: int) -> tuple[int, int]:
        return self._landed(*self.turn.cell(*self._moved(x, y), width, height))


@dataclass
class _Context:
    turn: Turn
    flat: macro.FlatStep
    ready: macro_steps.PreparedStep


def _turn_options(turn: Turn, options: Mapping) -> dict:
    options = dict(options)
    if "brush_shape" in options:
        options["brush_shape"] = turn.brush_shape(options["brush_shape"])
    return options


def _tool_fields(turn: Turn, data: Mapping) -> dict:
    data = dict(data)
    if "options" in data:
        data["options"] = _turn_options(turn, data["options"])
    if "picks" in data:
        data["picks"] = turn.turn_pick(data["picks"])
    return data


def _brushed(data: Mapping) -> bool:
    return "brush_size" in (macro_steps.option_names_for(data.get("tool")) or ())


def _stroke(ctx: _Context) -> dict:
    turn, ready = ctx.turn, ctx.ready
    data = _tool_fields(turn, ready.data)
    size, shape = ready.options.get("brush_size", 1), ready.options.get("brush_shape", brush.BRUSH_SHAPE_SQUARE)
    brushed = _brushed(ready.data)
    events = []
    for event, changed in zip(ready.data["events"], ready.event_options, strict=True):
        size, shape = changed.get("brush_size", size), changed.get("brush_shape", shape)
        if brushed:
            tiles = [list(turn.brush_cursor(x, y, size, shape)) for x, y in event["tiles"]]
        else:
            tiles = [list(turn.tile(x, y)) for x, y in event["tiles"]]
        turned = {**event, "tiles": tiles}
        if "options" in event:
            turned["options"] = _turn_options(turn, event["options"])
        events.append(turned)
    data["events"] = events
    if "clone" in data:
        data["clone"] = {**data["clone"], "offset": list(turn.vector(*data["clone"]["offset"]))}
    return data


def _click(ctx: _Context) -> dict:
    data = _tool_fields(ctx.turn, ctx.ready.data)
    data["tile"] = list(ctx.turn.tile(*ctx.ready.data["tile"]))
    return data


def _place(ctx: _Context) -> dict:
    data = _tool_fields(ctx.turn, ctx.ready.data)
    data["point"] = list(ctx.turn.point(ctx.ready.data["picks"]["object_id"], *ctx.ready.data["point"]))
    return data


def _shape(ctx: _Context) -> dict:
    """The image of the drawn span, Shift dropped since it is already snapped, for the
    step's label and History; the runner draws from the ShapeImage instead."""
    turn, flat = ctx.turn, ctx.flat
    data = _tool_fields(turn, ctx.ready.data)
    corners = _shape_corners(flat)
    (lx, ly), (hx, hy) = corners
    ax, ay, ex, ey = macro_steps.shape_span(ctx.ready.data)
    dx, dy = flat.offset

    def clamped(x, y):
        return min(max(x + dx, lx), hx), min(max(y + dy, ly), hy)

    data["span"] = [*turn.tile(*clamped(ax, ay)), *turn.tile(*clamped(ex, ey))]
    if "mods" in data:
        data["mods"] = [m for m in data["mods"] if m != "shift"]
    return data


def _shape_corners(flat: macro.FlatStep) -> list[tuple[int, int]]:
    """The low and high corner of what the shape names on its recorded map, moved by its call offset."""
    dx, dy = flat.offset
    xs, ys = [], []
    for x, y in macro_steps.points("shape", flat.step.data, flat.map_size):
        xs.append(x + dx)
        ys.append(y + dy)
    return [(min(xs), min(ys)), (max(xs), max(ys))]


def _region(ctx: _Context) -> dict:
    return {**ctx.ready.data, "region": list(ctx.turn.box(*ctx.ready.data["region"]))}


def _find(ctx: _Context) -> dict:
    turn, data = ctx.turn, dict(ctx.ready.data)
    if data["area"] is not None:
        data["area"] = list(turn.box(*data["area"]))
    picks = dict(data["picks"])
    if picks.get("type_ids") is not None:
        picks["type_ids"] = sorted({mirror_tools.image_const(c, turn.element) for c in picks["type_ids"]})
    if picks.get("replace_id") is not None:
        picks["replace_id"] = mirror_tools.image_const(picks["replace_id"], turn.element)
    data["picks"] = picks
    return data


def _transform(ctx: _Context) -> dict:
    return {**ctx.ready.data, "element": ctx.turn.conjugate(ctx.ready.data["element"])}


def _scatter(ctx: _Context) -> dict:
    data = dict(ctx.ready.data)
    picks = dict(data["picks"])
    picks["object_id"] = mirror_tools.image_const(picks["object_id"], ctx.turn.element)
    data["picks"] = picks
    return data


def _unchanged(ctx: _Context) -> dict:
    return dict(ctx.ready.data)


def _units(ctx: _Context) -> dict:
    turn, data = ctx.turn, dict(ctx.ready.data)
    data["units"] = [
        {
            **unit,
            "at": list(turn.point(unit["object_id"], *unit["at"])),
            "object_id": mirror_tools.image_const(unit["object_id"], turn.element),
        }
        for unit in data["units"]
    ]
    data["args"] = OP_TRANSFORMS[data["op"]](turn, dict(data.get("args", {})))
    return data


def _op_kept(_turn: Turn, args: dict) -> dict:
    """rotate and rotate_coarse keep their counts: under a mirror the runner splits them (D9)."""
    return args


def _op_nudge(turn: Turn, args: dict) -> dict:
    args["dx"], args["dy"] = turn.vector(args["dx"], args["dy"])
    return args


def _op_transform(turn: Turn, args: dict) -> dict:
    args["element"] = turn.conjugate(args["element"])
    return args


def _op_move(turn: Turn, args: dict) -> dict:
    bx, by = turn.vector(float(args["by"][0]), float(args["by"][1]))
    args["by"] = [bx + 0.0, by + 0.0]  # never -0.0
    if turn.mirrors:
        held = dict(args["turn"])
        held["facing"], held["gate"] = -held["facing"], -held["gate"]
        args["turn"] = held
    return args


def _op_spread(turn: Turn, args: dict) -> dict:
    args["box"] = list(turn.box(*args["box"]))
    args["to"] = list(turn.box(*args["to"]))
    return args


KIND_TRANSFORMS: dict[str, Callable[[_Context], dict]] = {
    "stroke": _stroke,
    "click": _click,
    "place": _place,
    "shape": _shape,
    "region": _region,
    "select_all": _unchanged,
    "deselect": _unchanged,
    "scatter": _scatter,
    "transform": _transform,
    "mirror": _unchanged,
    "find": _find,
    "field": _unchanged,
    macro_steps.UNITS: _units,
    macro_steps.CALL: _unchanged,
}
OP_TRANSFORMS: dict[str, Callable[[Turn, dict], dict]] = {
    "rotate": _op_kept,
    "rotate_coarse": _op_kept,
    "variant": _op_kept,
    "nudge": _op_nudge,
    "delete": _op_kept,
    "transform": _op_transform,
    "move": _op_move,
    "spread": _op_spread,
}
# A new kind or op states its image before this module loads.
assert set(KIND_TRANSFORMS) == set(macro_steps.STEP_KINDS), set(KIND_TRANSFORMS) ^ set(macro_steps.STEP_KINDS)
assert set(OP_TRANSFORMS) == set(macro_unit_steps.OPS), set(OP_TRANSFORMS) ^ set(macro_unit_steps.OPS)


# -- The run ----------------------------------------------------------------------


@dataclass(frozen=True)
class TurnedRun:
    """An expansion's image, before it lands. `data` per step, in the image
    rectangle's coordinates; `box` the inclusive box over every turned point (None
    without one); `fits` D10's recorded-map flags by step index; `shapes` D8's
    recorded shape steps by index."""

    expanded: macro.Expanded
    turn: Turn
    data: tuple[dict, ...]
    box: tuple[int, int, int, int] | None
    fits: dict[int, bool]
    shapes: dict[int, ShapeImage]


def turn_expansion(expanded: macro.Expanded, prepared, element: str) -> TurnedRun:
    """`expanded` (its prepared steps, `macro.prepare()`'s) under `element`, about its own extent."""
    box = expanded.extent()
    x0, y0, x1, y1 = box if box is not None else (0, 0, 0, 0)
    turn = Turn(element, x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    turned, fits, shapes, points = [], {}, {}, []
    for index, (flat, ready) in enumerate(zip(expanded.steps, prepared, strict=True)):
        kind = ready.kind.name
        data = KIND_TRANSFORMS[kind](_Context(turn, flat, ready))
        turned.append(data)
        if kind == "shape":
            shapes[index] = ShapeImage(flat.step.data, flat.offset, flat.map_size, turn)
            points.extend(_shape_points(turn, flat, ready))
        else:
            points.extend(macro_steps.points(kind, data, flat.map_size))
        fit = _recorded_fit(flat, ready)
        if fit is not None:
            fits[index] = fit
    return TurnedRun(expanded, turn, tuple(turned), _box_of(points), fits, shapes)


def _shape_points(turn: Turn, flat: macro.FlatStep, ready) -> list[tuple[int, int]]:
    corners = _shape_corners(flat)
    shape = macro_steps.SHAPE_OF[flat.step.data["tool"]]
    if shape in ("line", "rect") and _brushed(flat.step.data):
        size, brush_shape = ready.options.get("brush_size", 1), ready.options.get("brush_shape", brush.BRUSH_SHAPE_SQUARE)
        return [turn.brush_cursor(x, y, size, brush_shape) for x, y in corners]
    return [turn.tile(x, y) for x, y in corners]


def _box_of(points) -> tuple[int, int, int, int] | None:
    points = list(points)
    if not points:
        return None
    xs, ys = [x for x, _y in points], [y for _x, y in points]
    return min(xs), min(ys), max(xs), max(ys)


def _fits(x: float, y: float, unit_const: int, width: int, height: int) -> bool:
    """_macro_run_place()'s rule: the footprint's whole box on the map."""
    sx, sy = tile_span(unit_const, NON_BUILDING_SPAN)
    return x - sx / 2 >= 0 and y - sy / 2 >= 0 and x + sx / 2 <= width and y + sy / 2 <= height


def _recorded_fit(flat: macro.FlatStep, ready) -> bool | None:
    """D10: whether a place step's or a single-unit Move's footprint was whole on its recorded map."""
    dx, dy = flat.offset
    width, height = flat.map_size
    data = ready.data
    if ready.kind.name == "place":
        x, y = data["point"]
        return _fits(x - dx, y - dy, data["picks"]["object_id"], width, height)
    if ready.kind.name == macro_steps.UNITS and data["op"] == "move" and len(data["units"]) == 1:
        unit = data["units"][0]
        const = unit["object_id"]
        stand_in = SimpleNamespace(x=unit["at"][0] - dx, y=unit["at"][1] - dy, unit_const=const)
        turned, _rotation = move_turn.turned(move_turn.MoveTurn(**data["args"]["turn"]), const, 0.0)
        x, y = reanchored(stand_in, turned) if turned != const else (stand_in.x, stand_in.y)
        bx, by = data["args"]["by"]
        return region_transform.image_on_map(turned, x + bx, y + by, width, height)
    return None


def land(run: TurnedRun, anchor: str, anchor_tile) -> tuple[int, int] | None:
    """D3: the offset that lands the image: its turned box's low corner on `anchor_tile`
    (`cursor`), or the turned frame centred on the recorded box (`recorded`). None when a
    `cursor` macro has no anchor tile."""
    if anchor == macro.ANCHOR_RECORDED:
        if run.box is None:
            return 0, 0
        turn = run.turn
        pivot2 = (2 * turn.x0 + turn.w, 2 * turn.y0 + turn.h)
        new_w, new_h = turn.size
        return (pivot2[0] - new_w) // 2, (pivot2[1] - new_h) // 2
    if run.box is None:
        return 0, 0
    if anchor_tile is None:
        return None
    return anchor_tile[0] - run.box[0], anchor_tile[1] - run.box[1]


def landed_box(run: TurnedRun, offset: tuple[int, int]) -> tuple[int, int, int, int] | None:
    if run.box is None:
        return None
    dx, dy = offset
    x0, y0, x1, y1 = run.box
    return x0 + dx, y0 + dy, x1 + dx, y1 + dy


@dataclass(frozen=True)
class Landed:
    """What a turned run's runners read beside each step, by step index: D8's shape images
    (with the run offset) and D10's recorded-map fit flags."""

    element: str
    shapes: dict[int, ShapeImage]
    fits: dict[int, bool]


def build(run: TurnedRun, offset: tuple[int, int]) -> tuple[macro.Expanded, Landed]:
    """The landed expansion, every step a plain MacroStep at its image, and what its runners
    read beside it. A shape step's FlatStep keeps offset (0, 0): its runner reads its
    ShapeImage. MacroError only for a point the overhang check should have refused."""
    dx, dy = offset
    steps = []
    for flat, data in zip(run.expanded.steps, run.data, strict=True):
        kind = flat.step.kind
        moved = macro_steps.shifted(kind, data, dx, dy)
        steps.append(macro.FlatStep(macro.MacroStep(kind, moved), (0, 0), flat.owner, flat.label))
    shapes = {index: dataclasses.replace(image, run_offset=offset) for index, image in run.shapes.items()}
    return macro.Expanded(run.expanded.macro, tuple(steps)), Landed(run.turn.element, shapes, dict(run.fits))


def mirrored_rotate_counts(op: str, args: Mapping, first_angle_count: int | None) -> tuple[int, int, Callable[[int], int]]:
    """D9: (facing, gate, variant_steps) for a rotate or rotate_coarse step run under a
    mirror: facing and gate negated, variants kept, as on_unit_rotate() takes them."""
    if op == "rotate":
        steps = args["steps"]
        return -steps, -steps, lambda _count: steps
    direction = args["direction"]
    facing = direction if first_angle_count is None else direction * unit_rotation.quarter_turn_steps(first_angle_count)
    return -facing, -direction * gate_orientation.QUARTER_TURN_STEPS, lambda count: direction * unit_rotation.quarter_turn_steps(count)
