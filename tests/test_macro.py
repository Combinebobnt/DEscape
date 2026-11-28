"""The macro format (`descape/macro.py`) and its step kinds (`descape/macro_steps.py`):
shape checks at load, positions, anchors, and the Tool Options reconciliation
a step gets before it runs. Qt-free."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from descape import macro_steps, tool_options
from descape.macro import (
    Macro,
    MacroError,
    MacroStep,
    anchor_text,
    describe_steps,
    extent,
    offset_for,
    overhang,
    prepare,
    shifted,
)

STROKE = {
    "mode": "terrain",
    "tool": "elevation",
    "options": {"brush_size": 5, "brush_shape": "circle", "brush_thickness": 1},
    "picks": {},
    "events": [{"tiles": [[40, 41], [41, 41]], "mods": []}, {"tiles": [[42, 41]], "mods": ["shift"], "options": {"brush_size": 3}}],
}
SHAPE = {"mode": "terrain", "tool": "draw_rect", "options": {"rect_filled": True}, "picks": {"terrain_id": 2}, "span": [46, 44, 38, 38]}
CLICK = {"mode": "terrain", "tool": "fill", "options": {}, "picks": {"terrain_id": 1}, "tile": [44, 40], "mods": []}


def _macro(*steps: tuple[str, dict], anchor: str = "cursor") -> Macro:
    return Macro("hill", "Raise a hill", anchor, "aoe2", False, (220, 220), tuple(MacroStep(k, d) for k, d in steps))


def _file(**overrides) -> dict:
    data = _macro(("stroke", STROKE), ("shape", SHAPE), ("click", CLICK)).to_json_ready()
    data.update(overrides)
    return data


def test_round_trip_through_json_is_equal_and_flat():
    macro = _macro(("stroke", STROKE), ("shape", SHAPE), ("click", CLICK), ("region", {"region": [1, 2, 5, 6]}), ("select_all", {}))
    text = json.dumps(macro.to_json_ready())
    data = json.loads(text)
    assert data["steps"][0]["kind"] == "stroke" and data["steps"][0]["tool"] == "elevation"
    assert {"format", "version", "title", "anchor", "game", "legacy", "map_size", "steps"} == set(data)
    assert Macro.from_json_ready(data, "hill") == macro


def test_a_whole_float_version_reads_and_a_bool_does_not():
    assert Macro.from_json_ready(_file(version=1.0), "hill").version == 1
    for bad in (True, 2, "1", None, 1.5):
        with pytest.raises(MacroError):
            Macro.from_json_ready(_file(version=bad), "hill")


def _with_step(kind: str, **fields) -> dict:
    return _file(steps=[{"kind": kind, **fields}])


MALFORMED = {
    "wrong format": _file(format="daubED macro"),
    "steps not a list": _file(steps={"kind": "click"}),
    "no steps": _file(steps=[]),
    "step without kind": _file(steps=[{"tile": [1, 1]}]),
    "step not an object": _file(steps=[[1, 2]]),
    "True as a coordinate": _with_step("click", **{**CLICK, "tile": [True, 4]}),
    "float coordinate": _with_step("click", **{**CLICK, "tile": [1.0, 4]}),
    "negative coordinate": _with_step("click", **{**CLICK, "tile": [-1, 4]}),
    "coordinate past the limit": _with_step("click", **{**CLICK, "tile": [macro_steps.COORD_LIMIT, 4]}),
    "three-part span": _with_step("shape", **{**SHAPE, "span": [1, 2, 3]}),
    "stroke with no events": _with_step("stroke", **{**STROKE, "events": []}),
    "event with no tiles": _with_step("stroke", **{**STROKE, "events": [{"tiles": []}]}),
    "mods not names": _with_step("click", **{**CLICK, "mods": [1]}),
    "True as a pick id": _with_step("click", **{**CLICK, "picks": {"terrain_id": True}}),
    "float pick id": _with_step("click", **{**CLICK, "picks": {"terrain_id": 1.0}}),
    "unpaired surrogate in a pick": _with_step("click", **{**CLICK, "picks": {"cliff_family": "\ud800"}}),
    "unpaired surrogate in a key": _with_step("click", **{**CLICK, "options": {"\udc00": 1}}),
    "options not an object": _with_step("click", **{**CLICK, "options": [1]}),
    "empty tool": _with_step("click", **{**CLICK, "tool": ""}),
    "empty region": _with_step("region", region=[5, 5, 5, 9]),
    "clone offset of bools": _with_step("stroke", **{**STROKE, "clone": {"offset": [True, 0], "terrain": True, "elevation": False}}),
    "clone without its pair": _with_step("stroke", **{**STROKE, "clone": {"offset": [3, -2]}}),
    "map size of bools": _file(map_size=[True, 220]),
    "zero map size": _file(map_size=[0, 220]),
    "legacy not a bool": _file(legacy=0),
    "unknown anchor": _file(anchor="centre"),
    "no game": _file(game=""),
    "blank title": _file(title=""),
    "title with a control character": _file(title="a\tb"),
    "title with edge spaces": _file(title=" hill "),
}


def test_malformed_files_are_refused():
    accepted = []
    for label, data in MALFORMED.items():
        try:
            Macro.from_json_ready(data, "hill")
        except MacroError:
            continue
        accepted.append(label)
    assert accepted == []


def test_non_finite_values_and_bad_stems_are_refused():
    with pytest.raises(MacroError):
        MacroStep("click", {**CLICK, "options": {"x": float("nan")}})
    for stem in ("", ".hidden", "a/b", "a\\b"):
        with pytest.raises(MacroError):
            Macro(stem, "T", "cursor", "aoe2", False, (10, 10), (MacroStep("select_all"),))


def test_extra_step_fields_survive_a_round_trip():
    macro = _macro(("click", {**CLICK, "later_field": [1, {"x": True}]}))
    again = Macro.from_json_ready(json.loads(json.dumps(macro.to_json_ready())), "hill")
    assert again == macro and again.steps[0].data["later_field"] == (1, {"x": True})


def test_the_format_module_loads_no_scenario_parser_or_qt():
    import subprocess
    import sys

    code = "import sys, descape.macro; print(sorted(m for m in sys.modules if m.startswith(('AoE2ScenarioParser', 'PyQt'))))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=Path(__file__).parent.parent)
    assert out.stdout.strip() == "[]"


def test_an_unknown_kind_loads_and_refuses_at_prepare():
    macro = Macro.from_json_ready(_file(steps=[{"kind": "addon_thing", "anything": [1, "x"]}]), "hill")
    assert extent(macro) is None
    prepared, index, reason = prepare(macro, lambda _tool: ())
    assert prepared is None and index == 0 and "does not have" in reason


def test_extent_counts_every_tile_and_regions_half_open():
    assert extent(_macro(("stroke", STROKE), ("shape", SHAPE))) == (38, 38, 46, 44)
    assert extent(_macro(("region", {"region": [10, 20, 15, 30]}))) == (10, 20, 14, 29)
    assert extent(_macro(("select_all", {}), ("deselect", {}))) is None


def test_a_shift_snapped_shape_bounds_what_it_drew_on_the_recorded_map():
    """The raw span is stored; the extent is the snapped shape's, clipped where the drag clipped it."""
    square = {**SHAPE, "span": [10, 10, 20, 13], "mods": ["shift"]}
    assert extent(_macro(("shape", square))) == (10, 10, 20, 20)
    line = {**SHAPE, "tool": "draw_line", "options": {}, "span": [3, 50, 0, 60], "mods": ["shift"]}
    x0, y0, x1, y1 = extent(_macro(("shape", line)))
    assert x0 == 0 and x1 == 3 and y0 == 50 and y1 < 60
    assert extent(_macro(("shape", {**line, "mods": []}))) == (0, 50, 3, 60)


def test_each_shape_tool_maps_to_its_drag_shape():
    from descape import settings

    drags = {t.tool_id: t.drag_shape for t in settings.TOOLS if t.drag_shape}
    assert drags == {tool: shape for tool, shape in macro_steps.SHAPE_OF.items() if tool in macro_steps.SHAPE_TOOLS}
    # Place Unit draws no shape of its own; MapView drags a wall run with it.
    assert macro_steps.SHAPE_OF.keys() - macro_steps.SHAPE_TOOLS == {"place_unit"}


def test_shifted_moves_positions_and_nothing_else():
    clone = {**STROKE, "clone": {"offset": [-7, 3], "terrain": True, "elevation": False}}
    macro = _macro(("stroke", clone), ("shape", SHAPE), ("click", CLICK), ("region", {"region": [1, 2, 5, 6]}), ("select_all", {}))
    moved = shifted(macro, 3, -1)
    stroke, shape, click, region, select_all = (step.data for step in moved.steps)
    assert stroke["events"][0]["tiles"] == ((43, 40), (44, 40)) and stroke["events"][1]["mods"] == ("shift",)
    assert stroke["clone"]["offset"] == (-7, 3) and stroke["options"] == macro.steps[0].data["options"]
    assert shape["span"] == (49, 43, 41, 37)
    assert click["tile"] == (47, 39)
    assert region["region"] == (4, 1, 8, 5)
    assert select_all == {}
    ex = extent(macro)
    assert extent(moved) == (ex[0] + 3, ex[1] - 1, ex[2] + 3, ex[3] - 1)
    with pytest.raises(MacroError):
        shifted(macro, -100, 0)


def test_offset_for_by_anchor():
    cursor = _macro(("shape", SHAPE))
    assert offset_for(cursor, (100, 50)) == (62, 12)
    assert offset_for(cursor, None) is None
    assert offset_for(_macro(("shape", SHAPE), anchor="recorded"), (100, 50)) == (0, 0)
    assert offset_for(_macro(("select_all", {})), None) == (0, 0)
    assert anchor_text(cursor) != anchor_text(_macro(("shape", SHAPE), anchor="recorded")) != anchor_text(_macro(("select_all", {})))


def test_overhang_names_each_edge_crossed():
    assert overhang((0, 0, 99, 99), 100, 100) is None
    assert overhang(None, 1, 1) is None
    text = overhang((-2, 0, 100, 99), 100, 100)
    assert "2 tiles past the left edge" in text and "1 tile past the right edge" in text
    assert "top" not in text and "bottom" not in text


def _prepared(data: dict, names, kind: str = "stroke"):
    return macro_steps.prepare(kind, MacroStep(kind, data).data, names, "Step 1 (Elevate)")


def test_prepare_fills_drops_and_clamps_options():
    data = {**STROKE, "options": {"brush_size": 999, "gone_row": 1, "brush_shape": "circle"}}
    ready, reason = _prepared(data, ("brush_thickness", "brush_size", "brush_shape"))
    assert reason == ""
    assert list(ready.options) == ["brush_size", "brush_shape", "brush_thickness"]  # schema order
    assert ready.options["brush_size"] == tool_options.option("brush_size").maximum
    assert ready.options["brush_thickness"] == tool_options.default("brush_thickness")
    assert ready.defaulted == ("brush_thickness",) and ready.ignored == ("gone_row",) and ready.clamped == ("brush_size",)
    assert ready.event_options == ({}, {"brush_size": 3})  # per-event changes are never filled


def test_prepare_refuses_values_with_no_honest_nearest():
    names = ("brush_size", "brush_shape", "brush_thickness")
    refusals = {
        "choice outside its choices": {**STROKE, "options": {"brush_shape": "hexagon"}},
        "bool for an int": {**STROKE, "options": {"brush_size": True}},
        "text for an int": {**STROKE, "options": {"brush_size": "5"}},
        "per-event wrong type": {**STROKE, "events": [{"tiles": [[1, 1]], "options": {"brush_size": "big"}}]},
        "unknown modifier": {**STROKE, "events": [{"tiles": [[1, 1]], "mods": ["hyper"]}]},
        "unknown button": {**STROKE, "button": "middle"},
    }
    ran = [label for label, data in refusals.items() if _prepared(data, names)[0] is not None]
    assert ran == []
    assert "'Brush shape'" in _prepared(refusals["choice outside its choices"], names)[1]


def test_prepare_by_option_kind():
    names = ("cliff_frame", "cliff_piece", "last_wall", "eraser_targets")

    def run(options):
        return macro_steps.prepare("click", MacroStep("click", {**CLICK, "options": options}).data, names, "Step 1")

    ready, reason = run({"cliff_frame": -3, "cliff_piece": None, "eraser_targets": ["gaia", "units", "gone"]})
    assert reason == ""
    assert ready.options["cliff_frame"] == 0  # a row with no maximum still clamps at its minimum
    assert ready.options["cliff_piece"] is None  # nullable id
    assert ready.options["eraser_targets"] == ["units", "gaia"]  # schema order, a dropped member left out
    assert set(ready.clamped) == {"cliff_frame", "eraser_targets"}
    assert run({"last_wall": None})[0] is None  # not nullable


def test_per_event_ignored_and_clamped_rows_are_reported():
    data = {**STROKE, "events": [{"tiles": [[1, 1]], "options": {"brush_size": 999, "old_row": 2}}]}
    ready, reason = _prepared(data, ("brush_size", "brush_shape", "brush_thickness"))
    assert reason == "" and "old_row" in ready.ignored and "brush_size" in ready.clamped


def test_prepare_refuses_a_tool_this_build_does_not_have():
    prepared, index, reason = prepare(_macro(("click", CLICK)), lambda _tool: None)
    assert prepared is None and index == 0 and "tool this program does not have" in reason


def test_prepare_rejects_names_the_schema_does_not_have():
    with pytest.raises(ValueError):
        _prepared(STROKE, ("brush_size", "not_an_option"))


def test_macro_prepare_asks_each_tool_for_its_rows():
    asked = []

    def names_for(tool):
        asked.append(tool)
        return ("brush_size",) if tool == "elevation" else ()

    macro = _macro(("stroke", STROKE), ("region", {"region": [1, 1, 3, 3]}), ("click", CLICK))
    prepared, index, reason = prepare(macro, names_for)
    assert (index, reason) == (None, "") and asked == ["elevation", "fill"]
    assert prepared[0].ignored == ("brush_shape", "brush_thickness") and prepared[1].options == {}


def test_describe_steps_names_tools_and_picks():
    macro = _macro(("stroke", STROKE), ("shape", SHAPE), ("select_all", {}), ("addon_thing", {}))
    labels = {"elevation": "Elevate", "draw_rect": "Draw Rectangle"}
    lines = describe_steps(macro, labels.get, lambda k, v: f"Terrain {v}" if k == "terrain_id" else None)
    assert lines[0].startswith("1. Elevate: 3 tiles in 2 moves, brush 5")
    assert lines[1] == "2. Draw Rectangle from (46, 44) to (38, 38), Terrain 2"
    assert lines[2] == "3. Select All (whole map)"
    assert "not a step this program has" in lines[3]


def test_describe_names_a_unit_shapes_kind():
    shape = {"mode": "units", "tool": "unit_shape", "picks": {}, "span": [1, 2, 5, 6]}
    from descape.unit_shape import SHAPE_KINDS

    for value, label in SHAPE_KINDS:
        for filled, words in ((False, f" ({label}) "), (True, f" ({label}, filled) ")):
            options = {"unit_shape_kind": value, "unit_shape_filled": filled}
            line = macro_steps.describe("shape", {**shape, "options": options}, {"unit_shape": "Unit Shape"}.get)
            assert words in line, (value, line)
    line = macro_steps.describe("shape", {**shape, "tool": "unit_line", "options": {}}, {"unit_line": "Unit Line"}.get)
    assert line.startswith("Unit Line from (1, 2)")
