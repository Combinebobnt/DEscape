"""The `units` macro step (TASK-732): one edit to the units selected in Units
mode (Rotate, the quarter turn, a variant step, Nudge, Delete, Flip and Rotate
Group, a Move drag, a selection handle's spread), with the selection it acted on.

**A selection is stored as the points of the units it held**, never their
keys, which mean nothing on another map. Each unit is a descriptor
`{"at": [x, y], "object_id": const, "owner": player}`, its own point before the
op. A run moves every `at` by the anchor offset, then `resolve()` finds, for
each, the live unit of that owner and object nearest the point within
`MATCH_TOLERANCE` tiles, each unit claimed once. So a macro means "these units,
at these points": the units its own earlier steps placed, or the same layout on
a sibling map.

Qt-free, and it imports nothing from `macro_steps`, which builds its registry
from this module at import (`macro_consts` holds what both read).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from descape.macro_consts import COORD_LIMIT, OWNER_MAX, TRANSFORM_ELEMENTS

# A reloaded file's float32 point against the in-memory double it was saved from.
MATCH_TOLERANCE = 1e-3
TURN_FIELDS = ("facing", "gate", "variant", "variant_quarters")


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _step_count(value: Any) -> bool:
    return _whole(value) and abs(value) < COORD_LIMIT


def _rotate_problem(args: Mapping) -> str | None:
    return None if _step_count(args.get("steps")) else f"'steps' must be a whole number, not {args.get('steps')!r}"


def _coarse_problem(args: Mapping) -> str | None:
    direction = args.get("direction")
    return None if _whole(direction) and direction in (-1, 1) else f"'direction' must be -1 or 1, not {direction!r}"


def _variant_problem(args: Mapping) -> str | None:
    if args.get("random") is True and "steps" not in args:
        return None
    if "random" not in args and _step_count(args.get("steps")):
        return None
    return f"a variant step needs whole 'steps' or 'random' true, not {dict(args)!r}"


def _nudge_problem(args: Mapping) -> str | None:
    if not (_step_count(args.get("dx")) and _step_count(args.get("dy"))):
        return f"a nudge needs whole 'dx' and 'dy', not {dict(args)!r}"
    mods = args.get("mods", ())
    if not isinstance(mods, (list, tuple)) or not all(isinstance(m, str) and m for m in mods):
        return f"'mods' must be a list of modifier names, not {mods!r}"
    return None


def _no_args_problem(args: Mapping) -> str | None:
    return None if not args else f"this op takes no arguments, not {dict(args)!r}"


def _transform_problem(args: Mapping) -> str | None:
    if args.get("element") in TRANSFORM_ELEMENTS:
        return None
    return f"'element' must be one of {', '.join(TRANSFORM_ELEMENTS)}, not {args.get('element')!r}"


def _move_problem(args: Mapping) -> str | None:
    by = args.get("by")
    if not (isinstance(by, (list, tuple)) and len(by) == 2 and all(_number(v) and abs(v) < COORD_LIMIT for v in by)):
        return f"'by' must be two map distances, not {by!r}"
    if not (_whole(args.get("grab")) and args["grab"] >= 0):
        return f"'grab' must be the index of a unit, not {args.get('grab')!r}"
    turn = args.get("turn")
    if not (isinstance(turn, Mapping) and set(turn) == set(TURN_FIELDS) and all(_step_count(turn[f]) for f in TURN_FIELDS)):
        return f"'turn' needs whole {', '.join(TURN_FIELDS)}, not {turn!r}"
    return None


def _box_ok(box: Any) -> bool:
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(_whole(v) and 0 <= v < COORD_LIMIT for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def _spread_problem(args: Mapping) -> str | None:
    box, to = args.get("box"), args.get("to")
    if not (_box_ok(box) and _box_ok(to)):
        return f"a spread needs 'box' and 'to' as whole [x0, y0, x1, y1] boxes, not {box!r} and {to!r}"
    if tuple(box) == tuple(to):
        return "a spread's 'to' must differ from its 'box'"
    # A handle drag moves only the grabbed sides: at most one per axis.
    if (box[0] != to[0] and box[2] != to[2]) or (box[1] != to[1] and box[3] != to[3]):
        return f"a spread moves at most one side of each axis, not {box!r} to {to!r}"
    return None


@dataclass(frozen=True)
class Op:
    """One recordable op: its args' check, the Tool Options rows its handler
    reads (found by reading it; tests/test_macro_selection.py replays Nudge's) and the tool it runs under."""

    problem: Callable[[Mapping], str | None]
    rows: tuple[str, ...] = ()
    tool: str = "select"


OPS: dict[str, Op] = {
    "rotate": Op(_rotate_problem),
    "rotate_coarse": Op(_coarse_problem),
    "variant": Op(_variant_problem),
    # _move_units()' wall plan reads "Moving a gate updates walls".
    "nudge": Op(_nudge_problem, ("gate_walls",)),
    "delete": Op(_no_args_problem),
    # _lift_refusal() skips the placement rules under Free placement.
    "transform": Op(_transform_problem, ("free_placement",)),
    # The drop's point is already resolved in `by`, so Off-grid is not read again.
    "move": Op(_move_problem, ("free_placement", "gate_walls"), "move"),
    # A selection handle's spread (TASK-749); _restrictions_lifted() reads Free placement.
    "spread": Op(_spread_problem, ("free_placement",)),
}
# The ops this build records and runs; a macro holding another refuses before its run starts.
RUNNABLE = frozenset(OPS)


def describe_units(pairs: Iterable[tuple[int, Any]]) -> list[dict]:
    """Descriptors for `(player_id, unit)` pairs, in their order: each unit's own point, object and owner."""
    return [{"at": [float(unit.x), float(unit.y)], "object_id": int(unit.unit_const), "owner": int(player)} for player, unit in pairs]


def _descriptor_problem(index: int, raw: Any) -> str | None:
    if not isinstance(raw, Mapping):
        return f"unit {index} is not an object"
    at = raw.get("at")
    if not (isinstance(at, (list, tuple)) and len(at) == 2 and all(_number(v) and 0 <= v < COORD_LIMIT for v in at)):
        return f"unit {index}'s 'at' must be two map coordinates from 0 to {COORD_LIMIT}, not {at!r}"
    if not _whole(raw.get("object_id")):
        return f"unit {index}'s 'object_id' must be a whole id, not {raw.get('object_id')!r}"
    owner = raw.get("owner")
    if not (_whole(owner) and 0 <= owner <= OWNER_MAX):
        return f"unit {index}'s 'owner' must be a player number from 0 to {OWNER_MAX}, not {owner!r}"
    return None


def units_problem(data: Mapping) -> str | None:
    """Why `data` is not a well-formed `units` step, or None. The picks' shape is the caller's."""
    op = OPS.get(data.get("op"))
    if op is None:
        return f"'op' must be one of {', '.join(OPS)}, not {data.get('op')!r}"
    if data.get("mode") != "units" or data.get("tool") != op.tool:
        return f"a {data['op']} step runs in Units mode with {op.tool!r}, not {data.get('mode')!r} with {data.get('tool')!r}"
    for key in ("args", "options", "picks"):
        if not isinstance(data.get(key, {}), Mapping):
            return f"'{key}' must be an object, not {data[key]!r}"
    units = data.get("units")
    if not isinstance(units, (list, tuple)) or not units:
        return "a units step needs a non-empty 'units' list"
    for index, raw in enumerate(units, start=1):
        if problem := _descriptor_problem(index, raw):
            return problem
    args = data.get("args", {})
    if problem := op.problem(args):
        return problem
    if data["op"] == "move" and args["grab"] >= len(units):
        return f"'grab' must be the index of one of its {len(units)} units, not {args['grab']}"
    return None


def option_names(data: Mapping) -> tuple[str, ...]:
    """The Tool Options rows the step's op reads."""
    return OPS[data["op"]].rows


def units_points(data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    """Every unit's tile, for a move each one's landing tile too, and for a spread both boxes' corners."""
    args = data.get("args", {})
    by = args.get("by") if data["op"] == "move" else None
    for unit in data["units"]:
        x, y = unit["at"]
        yield math.floor(x), math.floor(y)
        if by is not None:
            yield math.floor(x + by[0]), math.floor(y + by[1])
    if data["op"] == "spread":
        # A building's footprint can start a tile below its own point, so `box` reaches past the units too.
        for x0, y0, x1, y1 in (args["box"], args["to"]):
            yield x0, y0
            yield x1 - 1, y1 - 1


def _shift_box(box, dx: int, dy: int) -> list:
    x0, y0, x1, y1 = box
    return [x0 + dx, y0 + dy, x1 + dx, y1 + dy]


def shift_units(data: Mapping, dx: int, dy: int) -> dict:
    units = [{**unit, "at": [unit["at"][0] + dx, unit["at"][1] + dy]} for unit in data["units"]]
    shifted = {**data, "units": units}
    if data["op"] == "spread":
        args = data["args"]
        shifted["args"] = {**args, "box": _shift_box(args["box"], dx, dy), "to": _shift_box(args["to"], dx, dy)}
    return shifted


def _op_text(op: str, args: Mapping) -> str:
    if op == "rotate":
        steps = args["steps"]
        return f"Rotate {'↻' if steps > 0 else '↺'}" + (f" {abs(steps)} steps" if abs(steps) != 1 else "")
    if op == "rotate_coarse":
        return f"Rotate a quarter turn {'↻' if args['direction'] > 0 else '↺'}"
    if op == "variant":
        if args.get("random"):
            return "Random Variant"
        steps = args["steps"]
        return ("Next Variant" if steps > 0 else "Previous Variant") + (f" {abs(steps)} steps" if abs(steps) > 1 else "")
    if op == "nudge":
        return f"Nudge by ({args['dx']}, {args['dy']})" + (" with " + "+".join(m.title() for m in args["mods"]) if args.get("mods") else "")
    if op == "delete":
        return "Delete"
    if op == "transform":
        return f"Flip or Rotate Group: {TRANSFORM_ELEMENTS[args['element']]}"
    if op == "spread":
        (a0, b0, a1, b1), (c0, d0, c1, d1) = args["box"], args["to"]
        return f"Resize group box from {a1 - a0} x {b1 - b0} to {c1 - c0} x {d1 - d0} tiles"
    bx, by = args["by"]
    return f"Move by ({bx:g}, {by:g})" + (", turning" if any(args["turn"].values()) else "")


def describe_units_step(data: Mapping, _label: str, pick_name: Callable[[str, Any], str | None]) -> str:
    """ "Rotate ↻, 3 units", or the one unit by name: "Nudge by (1, 0), Villager (Player 1)"."""
    units = data["units"]
    if len(units) == 1:
        who = unit_text(units[0], pick_name)
    else:
        who = f"{len(units)} units"
    return f"{_op_text(data['op'], data.get('args', {}))}, {who}"


def unit_text(unit: Mapping, pick_name: Callable[[str, Any], str | None]) -> str:
    """ "Palisade Gate (Player 1)", from the reader's names where it has them."""
    name = pick_name("object_id", unit["object_id"]) or f"object {unit['object_id']}"
    owner = pick_name("owner", unit["owner"]) or ("GAIA" if unit["owner"] == 0 else f"Player {unit['owner']}")
    return f"{name} ({owner})"


def resolve(descriptors: Iterable[Mapping], index) -> tuple[list[tuple[int, int]], list[int]]:
    """`(keys, missing)`: each descriptor's live unit as a `(player_id, reference_id)`
    selection key, in descriptor order, and the positions of those with none.
    `index` is a `unit_pick.UnitIndex`, so a unit the Filters view hides has no
    match. Candidates come from the point's tile and its eight neighbours (the
    tolerance can cross a tile edge); nearest first, the index's order on a tie,
    each unit claimed once."""
    claimed: set[int] = set()
    keys, missing = [], []
    for position, descriptor in enumerate(descriptors):
        x, y = descriptor["at"]
        tx, ty = math.floor(x), math.floor(y)
        best = None
        for nx in (tx - 1, tx, tx + 1):
            for ny in (ty - 1, ty, ty + 1):
                for order in index.by_tile.get((nx, ny), ()):
                    if order in claimed:
                        continue
                    entry = index.entries[order]
                    if entry.player_id != descriptor["owner"] or int(entry.unit.unit_const) != descriptor["object_id"]:
                        continue
                    distance = math.hypot(float(entry.unit.x) - x, float(entry.unit.y) - y)
                    if distance <= MATCH_TOLERANCE and (best is None or (distance, order) < best[:2]):
                        best = (distance, order, entry)
        if best is None:
            missing.append(position)
            continue
        claimed.add(best[1])
        keys.append((best[2].player_id, best[2].unit.reference_id))
    return keys, missing
