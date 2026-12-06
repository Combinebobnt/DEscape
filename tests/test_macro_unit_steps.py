"""The `units` macro step's Qt-free core (TASK-732, `descape/macro_unit_steps.py`):
its shape, extent and shift, the descriptor match a run resolves, and the Tool
Options rows a non-tool kind brings to prepare()."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from descape import macro, macro_steps, macro_store, macro_unit_steps

VILLAGER, GATE = 83, 792


def _units(*points, object_id=VILLAGER, owner=1):
    return [{"at": list(p), "object_id": object_id, "owner": owner} for p in points]


def _data(op="nudge", args=None, units=None, **extra):
    spec = macro_unit_steps.OPS[op]
    default_args = {
        "rotate": {"steps": 1},
        "rotate_coarse": {"direction": -1},
        "variant": {"random": True},
        "nudge": {"dx": 1, "dy": 0, "mods": ["shift"]},
        "delete": {},
        "transform": {"element": "mx"},
        "move": {"by": [3, -2.25], "grab": 1, "turn": {"facing": 2, "gate": 0, "variant": 0, "variant_quarters": 0}},
        "spread": {"box": [40, 41, 43, 42], "to": [40, 41, 47, 42]},
    }[op]
    return {
        "op": op,
        "mode": "units",
        "tool": spec.tool,
        "args": default_args if args is None else args,
        "units": _units((40.5, 41.5), (42.25, 41.5)) if units is None else units,
        "options": {},
        "picks": {},
        **extra,
    }


@pytest.mark.parametrize("op", sorted(macro_unit_steps.OPS))
def test_every_op_round_trips_through_the_store(tmp_path, op) -> None:
    step = macro.MacroStep("units", _data(op))
    mac = macro.Macro("m", "Units", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (step,))
    macro_store.save(mac, tmp_path)
    loaded, failures = macro_store.load_all(tmp_path)
    assert failures == [] and loaded == [mac]
    assert macro_steps.describe("units", step.data)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"op": "spin"}, "'op' must be one of"),
        ({"mode": "terrain"}, "runs in Units mode"),
        ({"tool": "move"}, "runs in Units mode with 'select'"),
        ({"units": []}, "non-empty 'units'"),
        ({"units": _units((-1, 4))}, "'at' must be two map coordinates"),
        ({"units": [{"at": [1, 1], "object_id": True, "owner": 1}]}, "'object_id' must be a whole id"),
        ({"units": _units((1, 1), owner=9)}, "'owner' must be a player number"),
        ({"args": {"dx": 1.5, "dy": 0}}, "whole 'dx' and 'dy'"),
        ({"args": {"dx": 1, "dy": 0, "mods": "shift"}}, "'mods' must be a list"),
        ({"picks": {"unit_filter": {"show_gaia": 1}}}, "pick 'unit_filter' needs"),
        ({"options": []}, "'options' must be an object"),
    ],
)
def test_a_malformed_step_does_not_load(change, problem) -> None:
    with pytest.raises(macro.MacroError, match=problem):
        macro.MacroStep("units", {**_data(), **change})


@pytest.mark.parametrize(
    ("op", "args", "problem"),
    [
        ("rotate_coarse", {"direction": 2}, "'direction' must be -1 or 1"),
        ("rotate_coarse", {"direction": True}, "'direction' must be -1 or 1"),
        ("variant", {"steps": 1, "random": True}, "whole 'steps' or 'random' true"),
        ("delete", {"x": 1}, "takes no arguments"),
        ("transform", {"element": "id"}, "'element' must be one of"),
        ("move", {"by": [1], "grab": 0, "turn": dict.fromkeys(macro_unit_steps.TURN_FIELDS, 0)}, "'by' must be"),
        ("move", {"by": [1, 1], "grab": 2, "turn": dict.fromkeys(macro_unit_steps.TURN_FIELDS, 0)}, "one of its 2 units"),
        ("move", {"by": [1, 1], "grab": 0, "turn": {"facing": 1}}, "'turn' needs whole"),
        ("spread", {"box": [40, 41, 43, 42], "to": [39, 41, 44, 42]}, "at most one side"),
        ("spread", {"box": [40, 41, 43, 42], "to": [40, 40, 43, 43]}, "at most one side"),
        ("spread", {"box": [40, 41, 43, 42], "to": [44, 41, 43, 42]}, "whole \\[x0, y0, x1, y1\\]"),
        ("spread", {"box": [40, 41, 43, 42], "to": [40, 41, 43, 42]}, "must differ"),
        ("spread", {"box": [40, 41, 43, 42], "to": [40, 41, 47.5, 42]}, "whole \\[x0, y0, x1, y1\\]"),
        ("spread", {"box": [40, 41, 43], "to": [40, 41, 47, 42]}, "whole \\[x0, y0, x1, y1\\]"),
    ],
)
def test_each_ops_arguments_are_checked(op, args, problem) -> None:
    with pytest.raises(macro.MacroError, match=problem):
        macro.MacroStep("units", _data(op, args))


@pytest.mark.parametrize("to", [[40, 41, 47, 42], [38, 39, 43, 42], [40, 41, 41, 42]])
def test_a_spread_accepts_a_one_side_or_corner_drag(to) -> None:
    macro.MacroStep("units", _data("spread", {"box": [40, 41, 43, 42], "to": to}))


def test_a_spreads_points_cover_both_boxes_and_shift_moves_both_boxes() -> None:
    data = macro.MacroStep("units", _data("spread", {"box": [40, 41, 43, 42], "to": [38, 41, 43, 45]})).data
    assert list(macro_steps.points("units", data)) == [(40, 41), (42, 41), (40, 41), (42, 41), (38, 41), (42, 44)]
    # A pulled-in west side whose box starts below every unit's tile and below `to`.
    pulled = macro.MacroStep("units", _data("spread", {"box": [39, 41, 43, 42], "to": [40, 41, 43, 42]})).data
    assert min(x for x, _y in macro_steps.points("units", pulled)) == 39
    mac = macro.Macro("m", "M", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (macro.MacroStep("units", pulled),))
    assert tuple(macro.shifted(mac, -39, -41).steps[0].data["args"]["box"]) == (0, 0, 4, 1)
    moved = macro_steps.shifted("units", data, 5, -1)
    assert moved["args"] == {"box": [45, 40, 48, 41], "to": [43, 40, 48, 44]}
    assert [u["at"] for u in moved["units"]] == [[45.5, 40.5], [47.25, 40.5]]
    assert macro_steps.describe("units", data).startswith("Resize group box from 3 x 1 to 5 x 4 tiles")


def test_points_cover_every_unit_and_a_moves_landing_and_shift_moves_only_the_units() -> None:
    data = macro.MacroStep("units", _data("move")).data
    assert list(macro_steps.points("units", data)) == [(40, 41), (43, 39), (42, 41), (45, 39)]
    moved = macro_steps.shifted("units", data, 5, -1)
    assert [u["at"] for u in moved["units"]] == [[45.5, 40.5], [47.25, 40.5]]
    assert moved["args"] == data["args"]
    mac = macro.Macro("m", "M", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (macro.MacroStep("units", data),))
    with pytest.raises(macro.MacroError, match="'at' must be"):
        macro.shifted(mac, -41, 0)


def test_a_units_step_names_object_ids_and_brings_its_rows_to_prepare() -> None:
    step = macro.MacroStep("units", {**_data("move"), "options": {"gate_walls": True, "brush_size": 3}})
    assert macro_steps.holds_data_id([step])
    ready, reason = macro.prepare_step(0, step, macro_steps.option_names_for)
    assert reason == "" and ready is not None
    # The op's rows: the stored one, the missing one filled from its default, and a row it never reads ignored.
    assert ready.options == {"free_placement": False, "gate_walls": True}
    assert ready.defaulted == ("free_placement",) and ready.ignored == ("brush_size",)
    unknown = macro.MacroStep("units", _data("nudge", {"dx": 0, "dy": 1, "mods": ["hyper"]}))
    ready, reason = macro.prepare_step(0, unknown, macro_steps.option_names_for)
    assert ready is None and "'hyper' is not a modifier" in reason


def test_describe_names_one_unit_and_counts_several() -> None:
    names = {("object_id", VILLAGER): "Villager", ("owner", 1): "Player 1"}

    def pick_name(key, value):
        return names.get((key, value))

    one = _data("rotate_coarse", units=_units((4.5, 4.5)))
    assert macro_steps.describe("units", one, pick_name=pick_name) == "Rotate a quarter turn ↺, Villager (Player 1)"
    assert macro_steps.describe("units", _data("transform")) == "Flip or Rotate Group: flipped West to North, 2 units"
    assert macro_steps.describe("units", _data("move")) == "Move by (3, -2.25), turning, 2 units"


def _entry(order, x, y, object_id=VILLAGER, owner=1, ref=None):
    unit = SimpleNamespace(x=x, y=y, unit_const=object_id, reference_id=100 + order if ref is None else ref)
    return SimpleNamespace(player_id=owner, unit=unit, order=order)


def _index(*entries):
    """A pick index's two lookups, each entry on its own tile (the match reads the 3x3 around a point)."""
    by_tile: dict = {}
    for entry in entries:
        by_tile.setdefault((int(entry.unit.x), int(entry.unit.y)), []).append(entry.order)
    return SimpleNamespace(entries=list(entries), by_tile=by_tile)


def test_resolve_matches_by_owner_object_and_point_nearest_first_each_unit_once() -> None:
    index = _index(
        _entry(0, 10.5, 10.5),
        _entry(1, 10.5004, 10.5),  # a stacked twin, a hair further from (10.5, 10.5)
        _entry(2, 20.5, 20.5, owner=2),
        _entry(3, 30.5, 30.5, object_id=GATE),
        _entry(4, 39.9996, 40.0),  # across the tile edge from a point at x 40.0003
        _entry(5, 50.5, 50.5),
        _entry(6, 50.5, 50.5),
    )
    stack = ((50.5, 50.5),) * 3
    descriptors = _units((10.5004, 10.5), (10.5, 10.5), (20.5, 20.5), (30.5, 30.5), (40.0003, 40.0), *stack)
    keys, missing = macro_unit_steps.resolve(descriptors, index)
    # Each twin to its nearest; Player 1's archer point has only Player 2's unit, the gate point only a gate.
    assert keys == [(1, 101), (1, 100), (1, 104), (1, 105), (1, 106)]
    assert missing == [2, 3, 7]
    assert macro_unit_steps.resolve(_units((10.502, 10.5)), index) == ([], [0])


def test_describe_units_stores_each_units_point_object_and_owner() -> None:
    unit = SimpleNamespace(x=4.5, y=7.25, unit_const=GATE, reference_id=3)
    assert macro_unit_steps.describe_units([(2, unit)]) == [{"at": [4.5, 7.25], "object_id": GATE, "owner": 2}]


def test_the_unit_step_module_loads_without_the_step_registry() -> None:
    """macro_steps imports it to build STEP_KINDS, so it must not import macro_steps back."""
    code = "import sys, descape.macro_unit_steps; sys.exit('descape.macro_steps' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
