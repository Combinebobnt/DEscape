"""A macro run turned or flipped (TASK-729): macro_transform's primitives, the
per-kind and per-op images, and the turned run's box and landing. Qt-free."""

from __future__ import annotations

import itertools
import math
import subprocess
import sys

import pytest

from descape import (
    brush,
    macro,
    macro_steps,
    macro_transform,
    macro_unit_steps,
    mirror_tools,
    place_rotation,
    region_transform,
    unit_rotation,
)
from descape.macro_transform import ELEMENTS, Turn, land, turn_expansion

GROUP = tuple(mirror_tools.TRANSFORMS)
ARCHER, GATE, HOUSE, BARRACKS, CASTLE, TREE, PIECE = 4, 64, 70, 12, 82, 349, 1840
FRAME = (5, 7, 13, 9)  # x0, y0, w, h: non-square, so axis swaps show
SHAPES = brush.BRUSH_SHAPES


def _back(turn: Turn) -> Turn:
    """The inverse element on the image rectangle."""
    return Turn(mirror_tools.invert(turn.element), 0, 0, *turn.size)


def test_the_menu_elements_are_the_group_with_as_recorded_first():
    assert ELEMENTS[0] == "id" and set(ELEMENTS) == set(GROUP)
    assert {e for e in GROUP if Turn(e, 0, 0, 2, 3).mirrors} == {"mx", "my", "d", "a"}
    with pytest.raises(ValueError):
        Turn("spin", 0, 0, 2, 2)


def test_the_orientation_rows_name_each_element_as_the_status_line_does():
    from descape import settings

    labels = {aid: label for aid, label, _key in settings.REBINDABLE_ACTIONS}
    for element in ELEMENTS[1:]:
        entry = labels[f"macro_orient_{element}"].split(": ", 1)[1]
        assert entry.lower() == macro_transform.element_text(element).removeprefix("a ").lower(), element


@pytest.mark.parametrize("element", GROUP)
def test_tile_maps_the_frame_onto_the_image_rectangle_and_back(element):
    turn = Turn(element, *FRAME)
    x0, y0, w, h = FRAME
    tiles = [(x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h)]
    images = [turn.tile(x, y) for x, y in tiles]
    new_w, new_h = turn.size
    assert sorted(images) == sorted(itertools.product(range(new_w), range(new_h)))
    back = _back(turn)
    assert [back.tile(*i) for i in images] == [(x - x0, y - y0) for x, y in tiles]
    assert turn.swaps_axes == (turn.size != (w, h))


@pytest.mark.parametrize("element", GROUP)
def test_boxes_cells_and_vectors_round_trip(element):
    turn, back = Turn(element, *FRAME), None
    back = _back(turn)
    x0, y0 = FRAME[:2]
    for box in ((6, 8, 9, 10), (5, 7, 18, 16), (10, 12, 11, 13)):
        image = turn.box(*box)
        assert image[0] < image[2] and image[1] < image[3]
        assert (image[2] - image[0], image[3] - image[1]) in ((box[2] - box[0], box[3] - box[1]), (box[3] - box[1], box[2] - box[0]))
        assert back.box(*image) == (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0)
    for w, h in ((1, 1), (2, 2), (4, 1), (2, 3)):
        image_w, image_h = (h, w) if turn.swaps_axes else (w, h)
        ix, iy = turn.cell(7, 9, w, h)
        assert back.cell(ix, iy, image_w, image_h) == (7 - x0, 9 - y0)
    for vector in ((1, 0), (0, 1), (3, -2), (0.5, 2.25)):
        image = turn.vector(*vector)
        assert back.vector(*image) == vector
        assert math.hypot(*image) == pytest.approx(math.hypot(*vector))


@pytest.mark.parametrize("element", GROUP)
@pytest.mark.parametrize(
    ("const", "point"),
    [
        (ARCHER, (8.5, 9.5)),
        (ARCHER, (8.25, 9.75)),
        (HOUSE, (8.0, 10.0)),
        (BARRACKS, (9.5, 10.5)),
        (CASTLE, (10.0, 11.0)),
        (GATE, (9.0, 10.5)),
        (PIECE, (8.5, 10.0)),
    ],
)
def test_a_point_round_trips_through_its_image_const(element, const, point):
    turn = Turn(element, *FRAME)
    image = turn.point(const, *point)
    back = _back(turn).point(mirror_tools.image_const(const, element), *image)
    assert back == pytest.approx((point[0] - FRAME[0], point[1] - FRAME[1]))


@pytest.mark.parametrize("element", GROUP)
def test_a_brush_cursor_lays_the_image_of_its_footprint(element):
    """For every shape and size, the image shape's footprint at the image cursor is the
    image of the footprint: what turning the painted tiles would give."""
    turn = Turn(element, 0, 0, 30, 24)
    back = _back(turn)
    bad = []
    for shape, size in itertools.product(SHAPES, range(1, 7)):
        x, y = 13, 11
        painted = {turn.tile(x + dx, y + dy) for dx, dy in brush.brush_offsets(size, shape)}
        cx, cy = turn.brush_cursor(x, y, size, shape)
        image_shape = turn.brush_shape(shape)
        laid = {(cx + dx, cy + dy) for dx, dy in brush.brush_offsets(size, image_shape)}
        if laid != painted:
            bad.append((shape, size))
        if back.brush_cursor(cx, cy, size, image_shape) != (x, y):
            bad.append((shape, size, "round trip"))
        if size % 2 and (cx, cy) != turn.tile(x, y):
            bad.append((shape, size, "odd size is tile()"))
    assert bad == []


@pytest.mark.parametrize(("g", "e"), list(itertools.product(GROUP, GROUP)))
def test_conjugate_acts_in_the_image_as_the_element_acts_in_the_frame(g, e):
    turn = Turn(g, 0, 0, 4, 4)
    inner, image_inner = Turn(e, 0, 0, 4, 4), Turn(turn.conjugate(e), 0, 0, 4, 4)
    for v in ((1, 0), (0, 1), (2, 3)):
        assert image_inner.vector(*turn.vector(*v)) == turn.vector(*inner.vector(*v))


# -- Picks (D7) ------------------------------------------------------------------


def _pick(const, facing=0.0, variant=0, variant_const=None):
    return {"object_id": const, "owner": 1, "place_rotation": {"facing": facing, "variant": variant, "variant_const": variant_const}}


@pytest.mark.parametrize("element", GROUP)
def test_an_angle_pick_turns_its_facing_and_a_gate_its_const(element):
    turn = Turn(element, 0, 0, 5, 5)
    facing = 2 * math.pi / 16 * 3
    turned = turn.turn_pick(_pick(ARCHER, facing))
    count = unit_rotation.angle_count_for(ARCHER)
    assert turned["object_id"] == ARCHER
    assert turned["place_rotation"]["facing"] == mirror_tools.facing_image(facing, element, count)
    gate = turn.turn_pick(_pick(GATE))
    assert gate["object_id"] == mirror_tools.image_const(GATE, element)
    assert gate["place_rotation"] == _pick(GATE)["place_rotation"]
    tree = turn.turn_pick(_pick(TREE, variant=3, variant_const=TREE))
    assert tree["place_rotation"] == {"facing": 0.0, "variant": 3, "variant_const": TREE}
    assert turn.turn_pick({"terrain_id": 2}) == {"terrain_id": 2}


@pytest.mark.parametrize("element", GROUP)
def test_a_sibling_objects_pick_keeps_its_variant_as_a_turned_placed_one_does(element):
    """2559's siblings have three variants each: the turned pick places what turning the placed unit gives."""
    sibling = 2559
    turned = Turn(element, 0, 0, 5, 5).turn_pick(_pick(sibling, variant=2, variant_const=sibling))
    state = turned["place_rotation"]
    pending = place_rotation.PlaceRotation(state["facing"], state["variant"], state["variant_const"])
    placed = place_rotation.rotation_for(pending, turned["object_id"], 0)
    unit = region_transform.LocalUnit(sibling, 2.0, 1.0, 1.0, -1)
    image_const, _x, _y, image_rotation = region_transform.unit_images([unit], element, 5, 5, False)[0]
    assert (turned["object_id"], placed) == (image_const, image_rotation)


@pytest.mark.parametrize("element", GROUP)
@pytest.mark.parametrize(("variant", "variant_const"), [(0, None), (1, PIECE), (1, 1841)])
def test_a_bridge_piece_pick_turns_to_its_reoriented_frame(element, variant, variant_const):
    turned = Turn(element, 0, 0, 5, 5).turn_pick(_pick(PIECE, variant=variant, variant_const=variant_const))
    image = mirror_tools.image_const(PIECE, element)
    state = turned["place_rotation"]
    pending = place_rotation.PlaceRotation(0.0, variant, variant_const)
    expected = mirror_tools.reorient_piece_frame(PIECE, float(place_rotation.variant_for(pending, PIECE)), element)
    assert turned["object_id"] == image and state["variant_const"] == image
    assert isinstance(state["variant"], int) and state["variant"] == int(expected)
    # The turned state reads as that frame on the turned pick.
    assert place_rotation.variant_for(place_rotation.PlaceRotation(0.0, state["variant"], image), image) == state["variant"]


# -- Steps (D5, D6, D9) ------------------------------------------------------------

STROKE = {
    "mode": "terrain",
    "tool": "draw",
    "options": {"brush_size": 3, "brush_shape": "line_x", "brush_thickness": 1},
    "picks": {"terrain_id": 2},
    "events": [
        {"tiles": [[20, 21], [21, 21]], "mods": []},
        {"tiles": [[22, 22]], "mods": [], "options": {"brush_size": 5, "brush_shape": "square"}},
    ],
}
PLACE = {"mode": "units", "tool": "place_unit", "options": {}, "picks": _pick(GATE), "point": [24.0, 23.5]}
FIND = {
    "text": "",
    **dict.fromkeys(macro_steps.FIND_FLAGS, False),
    "players": None,
    "categories": None,
    "kinds": None,
    "area": [19, 20, 26, 25],
    "action": "replace",
    "picks": {"type_ids": [GATE, HOUSE], "replace_id": GATE},
}
SCATTER = {
    "picks": {"object_id": GATE, "owner": 0},
    "restrict": "any",
    "count": 5,
    "density_percent": None,
    "seed": 1,
    "jitter": 0.2,
    "min_spacing": 0,
    "avoid": True,
    "random_rotation": False,
}
MIRROR = {"mode_id": 3, "slice": 1, "terrain": True, "elevation": True, "units": True, "overlaps": "skip", "ownership_steps": 0}
FIELD = {"domain": "options", "field": "legacy_exec_order", "value": 0, "label": ""}
UNITS = [{"at": [21.5, 22.5], "object_id": ARCHER, "owner": 1}, {"at": [23.0, 21.5], "object_id": GATE, "owner": 1}]
OP_ARGS = {
    "rotate": {"steps": 1},
    "rotate_coarse": {"direction": -1},
    "variant": {"random": True},
    "nudge": {"dx": 1, "dy": 0, "mods": []},
    "delete": {},
    "transform": {"element": "r"},
    "move": {"by": [3, -2.25], "grab": 1, "turn": {"facing": 2, "gate": 1, "variant": 1, "variant_quarters": 0}},
    "spread": {"box": [20, 21, 25, 23], "to": [20, 21, 27, 23]},
}


def _units(op):
    return {
        "op": op,
        "mode": "units",
        "tool": macro_unit_steps.OPS[op].tool,
        "args": OP_ARGS[op],
        "units": UNITS,
        "options": {},
        "picks": {},
    }


def _every_kind():
    steps = [
        ("stroke", STROKE),
        ("click", {"mode": "terrain", "tool": "fill", "options": {}, "picks": {"terrain_id": 1}, "tile": [22, 24], "mods": []}),
        ("place", PLACE),
        (
            "shape",
            {
                "mode": "terrain",
                "tool": "draw_rect",
                "options": {"rect_filled": True},
                "picks": {"terrain_id": 2},
                "span": [26, 25, 20, 21],
            },
        ),
        ("region", {"region": [20, 21, 24, 26]}),
        ("select_all", {}),
        ("deselect", {}),
        ("scatter", SCATTER),
        ("transform", {"element": "mx"}),
        ("mirror", MIRROR),
        ("find", FIND),
        ("field", FIELD),
        *(("units", _units(op)) for op in macro_unit_steps.OPS),
    ]
    return macro.Macro("m", "Every kind", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), tuple(macro.MacroStep(k, d) for k, d in steps))


def _turned(mac, element, anchor_tile):
    expanded = macro.expand(mac, lambda _name: None)[0] if not isinstance(mac, macro.Expanded) else mac
    prepared, _index, reason = macro.prepare(expanded, macro_steps.option_names_for)
    assert prepared is not None, reason
    run = turn_expansion(expanded, prepared, element)
    offset = land(run, expanded.macro.anchor, anchor_tile)
    return run, macro_transform.build(run, offset)


def test_every_kind_and_op_has_an_image():
    assert set(macro_transform.KIND_TRANSFORMS) == set(macro_steps.STEP_KINDS)
    assert set(macro_transform.OP_TRANSFORMS) == set(macro_unit_steps.OPS)
    covered = {s.kind for s in _every_kind().steps} | {macro_steps.CALL}
    assert covered == set(macro_steps.STEP_KINDS)


@pytest.mark.parametrize("element", GROUP)
def test_every_step_round_trips_under_an_element_and_its_inverse(element):
    """Turned then turned back, landed on the same low corner: every step's data is as recorded,
    and each turned step is well formed where it lands (MacroStep checks its shape)."""
    mac = _every_kind()
    expanded = macro.expand(mac, lambda _name: None)[0]
    low = expanded.extent()[:2]
    run, (forward, _landed) = _turned(mac, element, low)
    assert macro_transform.landed_box(run, land(run, mac.anchor, low))[:2] == low
    _run, (back, _landed) = _turned(forward, mirror_tools.invert(element), low)
    for before, after in zip(expanded.steps, back.steps, strict=True):
        assert after.step == before.step, before.label


def test_a_stroke_turns_event_by_event_with_its_running_brush():
    run, _built = _turned(macro.Macro("m", "S", "cursor", "aoe2", False, (120, 120), (macro.MacroStep("stroke", STROKE),)), "r", (0, 0))
    turn = run.turn
    first, second = run.data[0]["events"]
    assert first["tiles"] == [list(turn.brush_cursor(x, y, 3, "line_x")) for x, y in STROKE["events"][0]["tiles"]]
    assert second["tiles"] == [list(turn.brush_cursor(22, 22, 5, "square"))]
    assert run.data[0]["options"]["brush_shape"] == "line_y"
    assert second["options"] == {"brush_size": 5, "brush_shape": "square"}


@pytest.mark.parametrize("element", GROUP)
def test_scatter_clone_and_spread_carry_their_images(element):
    """The round trip passes on an identity transform: these pin what each turns to."""
    clone = {**STROKE, "tool": "clone", "picks": {}, "clone": {"offset": [3, 1], "terrain": True, "elevation": False}}
    steps = (macro.MacroStep("scatter", SCATTER), macro.MacroStep("stroke", clone), macro.MacroStep("units", _units("spread")))
    run, _built = _turned(macro.Macro("m", "C", "cursor", "aoe2", False, (120, 120), steps), element, (30, 30))
    turn = run.turn
    scatter, stroke, spread = run.data
    assert scatter["picks"]["object_id"] == mirror_tools.image_const(GATE, element)
    (ax, ay), (bx, by) = turn.tile(22, 22), turn.tile(25, 23)
    assert stroke["clone"]["offset"] == [bx - ax, by - ay]
    for key in ("box", "to"):
        x0, y0, x1, y1 = OP_ARGS["spread"][key]
        corners = [turn.tile(x, y) for x in (x0, x1 - 1) for y in (y0, y1 - 1)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        assert spread["args"][key] == [min(xs), min(ys), max(xs) + 1, max(ys) + 1]


@pytest.mark.parametrize("element", GROUP)
def test_a_units_step_swaps_a_gate_and_keeps_its_footprint_whole(element):
    run, _built = _turned(
        macro.Macro("m", "U", "cursor", "aoe2", False, (120, 120), (macro.MacroStep("units", _units("nudge")),)), element, (30, 30)
    )
    archer, gate = run.data[0]["units"]
    assert archer["object_id"] == ARCHER and gate["object_id"] == mirror_tools.image_const(GATE, element)
    assert gate["at"] == list(run.turn.point(GATE, *UNITS[1]["at"]))


@pytest.mark.parametrize("element", GROUP)
def test_find_swaps_its_gate_ids_and_turns_its_area(element):
    run, _built = _turned(macro.Macro("m", "F", "cursor", "aoe2", False, (120, 120), (macro.MacroStep("find", FIND),)), element, (0, 0))
    picks = run.data[0]["picks"]
    image = mirror_tools.image_const(GATE, element)
    assert picks["type_ids"] == sorted({image, HOUSE}) and picks["replace_id"] == image
    assert run.data[0]["area"] == list(run.turn.box(*FIND["area"]))


@pytest.mark.parametrize("element", GROUP)
def test_op_args_follow_d9(element):
    turn = Turn(element, 0, 0, 9, 9)
    mirrors = element in macro_transform.MIRRORS
    move = macro_transform.OP_TRANSFORMS["move"](turn, {**OP_ARGS["move"], "turn": dict(OP_ARGS["move"]["turn"])})
    sign = -1 if mirrors else 1
    assert move["turn"] == {"facing": 2 * sign, "gate": sign, "variant": 1, "variant_quarters": 0}
    assert move["by"] == list(turn.vector(3.0, -2.25))
    assert macro_transform.OP_TRANSFORMS["transform"](turn, {"element": "r"})["element"] == turn.conjugate("r")
    for op in ("rotate", "rotate_coarse", "variant", "delete"):
        assert macro_transform.OP_TRANSFORMS[op](turn, dict(OP_ARGS[op])) == OP_ARGS[op]


@pytest.mark.parametrize("op", ["rotate", "rotate_coarse"])
def test_a_mirrored_rotate_reverses_facing_and_gate_and_keeps_variants(op):
    args = {"steps": 2} if op == "rotate" else {"direction": 1}
    facing, gate, variant_steps = macro_transform.mirrored_rotate_counts(op, args, unit_rotation.angle_count_for(ARCHER))
    tree_count = 4
    if op == "rotate":
        assert (facing, gate, variant_steps(tree_count)) == (-2, -2, 2)
    else:
        assert facing == -unit_rotation.quarter_turn_steps(unit_rotation.angle_count_for(ARCHER))
        assert gate < 0 and variant_steps(tree_count) == unit_rotation.quarter_turn_steps(tree_count)
    # No rotatable member: the handler's own fallback, one step.
    if op == "rotate_coarse":
        assert macro_transform.mirrored_rotate_counts(op, args, None)[0] == -1


# -- The run's box and landing (D3, D10) ----------------------------------------------


@pytest.mark.parametrize("element", GROUP)
def test_a_recorded_macro_lands_centred_on_its_recorded_box(element):
    """A square macro turned under every element lands on its own box."""
    data = {"mode": "terrain", "tool": "fill", "options": {}, "picks": {"terrain_id": 1}, "mods": []}
    steps = tuple(macro.MacroStep("click", {**data, "tile": t}) for t in ([10, 20], [13, 20], [10, 23]))
    mac = macro.Macro("m", "R", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), steps)
    run, (built, _landed) = _turned(mac, element, None)
    assert macro_transform.landed_box(run, land(run, mac.anchor, None)) == (10, 20, 13, 23)
    assert sorted(tuple(f.step.data["tile"]) for f in built.steps) == sorted(
        (10 + x, 20 + y) for x, y in (Turn(element, 0, 0, 4, 4).tile(a, b) for a, b in ((0, 0), (3, 0), (0, 3)))
    )


def test_a_cursor_macro_needs_an_anchor_tile():
    data = {"mode": "terrain", "tool": "fill", "options": {}, "picks": {"terrain_id": 1}, "mods": [], "tile": [3, 4]}
    mac = macro.Macro("m", "C", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (macro.MacroStep("click", data),))
    expanded = macro.expand(mac, lambda _name: None)[0]
    prepared = macro.prepare(expanded, macro_steps.option_names_for)[0]
    assert land(turn_expansion(expanded, prepared, "r"), mac.anchor, None) is None


def test_an_even_brush_can_reach_past_the_frame_and_the_overhang_check_sees_it():
    """Under r2 a size-2 brush's cursor at the frame's high edge images one tile below its low edge."""
    stroke = {
        **STROKE,
        "options": {"brush_size": 2, "brush_shape": "square", "brush_thickness": 1},
        "events": [{"tiles": [[0, 0], [5, 0]], "mods": []}],
    }
    mac = macro.Macro("m", "E", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), (macro.MacroStep("stroke", stroke),))
    expanded = macro.expand(mac, lambda _name: None)[0]
    prepared = macro.prepare(expanded, macro_steps.option_names_for)[0]
    run = turn_expansion(expanded, prepared, "r2")
    box = macro_transform.landed_box(run, land(run, mac.anchor, None))
    assert box[0] == -1
    assert "1 tile past the left edge" in macro.overhang(box, 120, 120)


def test_fit_flags_are_read_on_the_recorded_map():
    """D10: a place step whole on its recorded map is flagged, one hanging past its edge is not."""
    inside = {**PLACE, "picks": _pick(HOUSE), "point": [3.0, 3.0]}
    edge = {**PLACE, "picks": _pick(HOUSE), "point": [0.5, 3.0]}
    mac = macro.Macro("m", "P", "cursor", "aoe2", False, (120, 120), (macro.MacroStep("place", inside), macro.MacroStep("place", edge)))
    run, _built = _turned(mac, "r", (10, 10))
    assert run.fits == {0: True, 1: False}


def test_importing_macro_still_loads_no_parser_or_qt():
    code = "import sys, descape.macro; print(any(m.startswith(('PyQt5', 'AoE2ScenarioParser')) for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_a_brush_size_stored_out_of_range_turns_at_its_clamped_value():
    stroke = {
        **STROKE,
        "options": {"brush_size": 40, "brush_shape": "square", "brush_thickness": 1},
        "events": [{"tiles": [[20, 21]], "mods": []}],
    }
    mac = macro.Macro("m", "S", "cursor", "aoe2", False, (120, 120), (macro.MacroStep("stroke", stroke),))
    run, _built = _turned(mac, "r", (30, 30))
    clamped = brush.clamp_brush_size(40)
    assert clamped < 40
    assert run.data[0]["events"][0]["tiles"] == [list(run.turn.brush_cursor(20, 21, clamped, "square"))]
