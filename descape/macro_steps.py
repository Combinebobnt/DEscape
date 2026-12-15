"""Macro step kinds: each kind's data shape, its positional fields, and the
Tool Options a step is run with. Qt-free and a leaf beside `tool_options`, so
the format (`macro.py`) and the store load headless.

**A known kind's shape is checked at load; its values are checked at
prepare.** A coordinate that is not a whole, non-negative number (True
included) makes the file unreadable. An option value is judged against the
running build's schema only when the macro is about to run, because a later
build may add, drop or re-range a Tool Option and an older macro must still
run where it honestly can:

- a row the step lacks takes its schema default and is listed "(default)";
- a row the tool no longer reads is dropped and listed "(ignored)";
- an INT outside its schema range clamps (a row with no maximum, such as the
  Cliff frame, clamps later against its live range);
- a set member the schema no longer has is left out, and the row listed as clamped;
- a CHOICE outside its choices, or a value of the wrong type, refuses the step.

**An unknown kind loads and refuses at prepare**, since a later build or an
addon may own it. Coordinates are map tiles; regions are half-open.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from descape import macro_unit_steps, shape_tools, tool_options

# Re-exported: every caller still reads these here.
from descape.macro_consts import COORD_LIMIT, MODIFIERS, OWNER_MAX, TRANSFORM_ELEMENTS

BUTTONS = ("left", "right")
# The fields every tool step carries: which mode and tool, its option values and its picks.
TOOL_FIELDS = ("mode", "tool", "options", "picks")

# The brush rows, which a stroke also reads live on every event (the wheel moves them mid-drag, GH #210).
BRUSH = ("brush_size", "brush_shape", "brush_thickness")
# The rows a stroke records per event: they can change mid-drag (the wheel's brush size, TASK-793's Facing flip).
MID_STROKE_OPTIONS = (*BRUSH, "cliff_facing")
_BEACH = ("auto_beach", "beach_terrain", "beach_width")
PLANT = ("paint_trees", "paint_eye_candy")
_UNIT_SHAPE = ("unit_shape_kind", "unit_shape_filled", "unit_shape_spacing", "unit_shape_random")
# The Tool Options rows each recordable tool reads, which are the rows its toolbar
# shows for it (tests/test_macro_viewer.py checks that against the live row).
TOOL_OPTIONS: dict[str, tuple[str, ...]] = {
    "draw": BRUSH + _BEACH + PLANT,
    "spray": (*BRUSH, "spray_flow", "spray_hardness", *PLANT),
    "replace_brush": (*BRUSH, "replace_flood", *PLANT),
    "clone": (*BRUSH, "clone_terrain", "clone_elevation", *PLANT),
    "elevation": BRUSH,
    "set_level": (*BRUSH, "elevation_level"),
    "fill": PLANT,
    "draw_line": BRUSH + _BEACH + PLANT,
    "draw_rect": (*BRUSH, "rect_filled", *_BEACH, *PLANT),
    "unit_brush": (*BRUSH, "free_placement", "off_grid", "unit_brush_density", "unit_brush_random"),
    "convert": (*BRUSH, "convert_sources"),
    "eraser": (*BRUSH, "eraser_targets"),
    "cliff": ("cliff_family", "cliff_piece", "cliff_frame", "cliff_facing"),
    "place_unit": ("free_placement", "off_grid", "place_random", "walls_skip_occupied", "last_wall"),
    "unit_line": ("free_placement", "walls_skip_occupied", "last_wall", "unit_shape_spacing", "unit_shape_random"),
    "unit_shape": ("free_placement", "walls_skip_occupied", "last_wall", *_UNIT_SHAPE),
}
# The tools whose step also carries the terrain pick and the Target.
TERRAIN_PICK_TOOLS = frozenset({"draw", "spray", "replace_brush", "fill", "draw_line", "draw_rect"})
# The unit tools' strokes; a press button matters to Unit Brush (left only) and Cliff (right erases).
UNIT_STROKE_TOOLS = frozenset({"unit_brush", "convert", "eraser", "cliff"})
BUTTON_TOOLS = frozenset({"unit_brush", "cliff"})
STROKE_TOOLS = frozenset({"draw", "spray", "replace_brush", "clone", "elevation", "set_level"}) | UNIT_STROKE_TOOLS
# Unit Line and Unit Shape, whose drags record as shape steps (as Place Unit's wall drag does, SHAPE_OF).
UNIT_SHAPE_TOOLS = frozenset({"unit_line", "unit_shape"})
# Every tool that changes units, so a run builds the unit model first and is refused on read-only units.
UNIT_TOOLS = UNIT_STROKE_TOOLS | UNIT_SHAPE_TOOLS | {"place_unit"}
# The tools whose step carries the catalog pick and Owner, and the ghost's pending rotation.
OBJECT_PICK_TOOLS = frozenset({"unit_brush", "place_unit"}) | UNIT_SHAPE_TOOLS
OWNER_PICK_TOOLS = frozenset({"unit_brush", "convert", "place_unit"}) | UNIT_SHAPE_TOOLS
# The tools that hit units through the Filters menu's view (Convert, the Eraser and Cliff's right-button erase pick only what it shows).
FILTER_PICK_TOOLS = frozenset({"convert", "eraser", "cliff"})
FILTER_FIELDS = (
    "show_gaia", "show_trees", "show_walls", "show_buildings", "show_eye_candy",
    "show_obstacles", "show_invisible", "show_garrisoned", "show_inactive",
)
# Each shape tool's settings.ToolDef.drag_shape (tests/test_macro.py checks it), and Place
# Unit's wall drag, which MapView draws as "wall" when the pick is a wall.
SHAPE_TOOLS = frozenset({"draw_line", "draw_rect"}) | UNIT_SHAPE_TOOLS
SHAPE_OF = {"draw_line": "line", "draw_rect": "rect", "unit_line": "unit_line", "unit_shape": "unit_shape", "place_unit": "wall"}
CLICK_TOOLS = frozenset({"fill"})
# The steps that only change the selection, for a run that pushed nothing.
SELECTION_KINDS = frozenset({"region", "select_all", "deselect"})
# The kinds whose runner reads the committed region (tests/test_macro_provenance.py pins the set).
REGION_KINDS = frozenset({"scatter", "transform"})
# Scatter Units in Region's settings, as scatter_dialog's widgets bound them (tests/test_macro_scatter.py checks).
SCATTER_RESTRICTS = ("any", "water", "terrain")
SCATTER_COUNT_MAX = 100000
SCATTER_SEED_MAX = 2**31 - 1
SCATTER_JITTER_MAX = 0.49
SCATTER_SPACING_MAX = 64
# Mirror Map's overlap policies and ownership range, as mirror_dialog binds them (tests/test_macro_mirror.py checks).
MIRROR_OVERLAPS = ("refuse", "skip", "place")
MIRROR_OWNERSHIP_MAX = 8
MIRROR_PARTS = ("terrain", "elevation", "units")
# Find and Replace's Objects tab, as find_objects names them (tests/test_macro_find.py checks).
FIND_CATEGORIES = ("Units", "Buildings", "Heroes", "Others")
FIND_KINDS = ("trees", "eye_candy", "obstacles", "walls", "invisible")
FIND_ACTIONS = ("delete", "replace", "owner")
FIND_FLAGS = ("regex", "case_sensitive", "match_captions", "include_garrisoned", "include_off_map")
# A field step's model: OptionsEditModel (Map Options, Players, Diplomacy, Disabled Objects) or MessagesEditModel.
FIELD_DOMAINS = ("options", "messages")
# The step that runs another saved macro's steps (macro.expand()).
CALL = "call"
# An edit to the units selected in Units mode (macro_unit_steps.py).
UNITS = "units"


def option_names_for(tool: str) -> tuple[str, ...] | None:
    """The rows `tool` reads, or None for a tool this build cannot replay."""
    return TOOL_OPTIONS.get(tool)


def holds_data_id(steps) -> bool:
    """Whether any step names a terrain, object or cliff id, which another game's file reads as something else."""
    for step in steps:
        picks, options = step.data.get("picks", {}), step.data.get("options", {})
        if any(key.endswith(("_id", "_ids")) and value not in (None, [], ()) for key, value in picks.items()):
            return True
        # A null ID option (a cliff family or piece) is the game data's first entry, so it is that game's too.
        if any(getattr(tool_options.BY_NAME.get(name), "kind", None) == tool_options.ID for name in options):
            return True
        # Civilisations, disables lists, AI scripts and string-table ids are each game's own.
        if step.kind == "field" and (step.data.get("domain") == "options" or str(step.data.get("field")).endswith("_id")):
            return True
        # A selection's units are named by object id, outside the picks.
        if step.kind == UNITS:
            return True
    return False


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _coord(value: Any, limit: int = COORD_LIMIT - 1) -> bool:
    return _whole(value) and 0 <= value <= limit


def _point_problem(raw: Any, what: str) -> str | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2 or not all(_coord(v) for v in raw):
        return f"{what} must be two whole map coordinates from 0 to {COORD_LIMIT - 1}, not {raw!r}"
    return None


def _mods_problem(data: Mapping) -> str | None:
    mods = data.get("mods", ())
    if not isinstance(mods, (list, tuple)) or not all(isinstance(m, str) and m for m in mods):
        return f"'mods' must be a list of modifier names, not {mods!r}"
    return None


def _object_problem(data: Mapping, key: str) -> str | None:
    if key in data and not isinstance(data[key], Mapping):
        return f"'{key}' must be an object, not {data[key]!r}"
    return None


def _tool_problem(data: Mapping) -> str | None:
    for key in ("mode", "tool"):
        if not isinstance(data.get(key), str) or not data[key]:
            return f"'{key}' must be a non-empty name, not {data.get(key)!r}"
    problem = _object_problem(data, "options") or _object_problem(data, "picks")
    if problem:
        return problem
    # An id is a whole number or null: True would pass a panel setter as id 1.
    picks = data.get("picks", {})
    for key, value in picks.items():
        if key.endswith("_id") and value is not None and not _whole(value):
            return f"pick '{key}' must be a whole id or null, not {value!r}"
    if data["tool"] in OBJECT_PICK_TOOLS and not _whole(picks.get("object_id")):
        # Without it the run would place whatever the user has picked.
        return f"a {data['tool']} step needs its object in pick 'object_id'"
    return _unit_picks_problem(picks)


def _unit_picks_problem(picks: Mapping) -> str | None:
    """The unit tools' picks: Owner, the ghost's pending rotation and the Filters menu's view."""
    owner = picks.get("owner", 0)
    if not (_whole(owner) and 0 <= owner <= OWNER_MAX):
        return f"pick 'owner' must be a player number from 0 to {OWNER_MAX}, not {owner!r}"
    if "place_rotation" in picks:
        rotation = picks["place_rotation"]
        facing = rotation.get("facing") if isinstance(rotation, Mapping) else None
        if (
            not isinstance(rotation, Mapping)
            or not isinstance(facing, (int, float)) or isinstance(facing, bool) or not math.isfinite(facing)
            or not _whole(rotation.get("variant"))
            or not (rotation.get("variant_const") is None or _whole(rotation.get("variant_const")))
        ):
            return f"pick 'place_rotation' needs a facing, a whole variant and a variant_const id or null, not {rotation!r}"
    if "unit_filter" in picks:
        view = picks["unit_filter"]
        players = view.get("players") if isinstance(view, Mapping) else None
        if (
            not isinstance(view, Mapping)
            or not all(isinstance(view.get(name), bool) for name in FILTER_FIELDS)
            or not (players is None or (isinstance(players, (list, tuple)) and all(_whole(p) and 0 <= p <= OWNER_MAX for p in players)))
        ):
            return f"pick 'unit_filter' needs every Filters box true or false and a player list or null, not {view!r}"
    return None


def _stroke_problem(data: Mapping) -> str | None:
    problem = _tool_problem(data)
    if problem:
        return problem
    if "button" in data and not isinstance(data["button"], str):
        return f"'button' must be a name, not {data['button']!r}"
    events = data.get("events")
    if not isinstance(events, (list, tuple)) or not events:
        return "a stroke needs a non-empty 'events' list"
    for index, event in enumerate(events, start=1):
        if not isinstance(event, Mapping):
            return f"event {index} is not an object"
        tiles = event.get("tiles")
        if not isinstance(tiles, (list, tuple)) or not tiles:
            return f"event {index} needs a non-empty 'tiles' list"
        for tile in tiles:
            if problem := _point_problem(tile, f"event {index}'s tile"):
                return problem
        if problem := _mods_problem(event) or _object_problem(event, "options"):
            return f"event {index}: {problem}"
    return _clone_problem(data)


def _clone_problem(data: Mapping) -> str | None:
    """A Clone Stamp stroke's source offset (press minus anchor, relative, never shifted) and its effective pair."""
    if "clone" not in data:
        return None
    clone = data["clone"]
    if not isinstance(clone, Mapping):
        return f"'clone' must be an object, not {clone!r}"
    offset = clone.get("offset")
    limit = COORD_LIMIT - 1
    if not isinstance(offset, (list, tuple)) or len(offset) != 2 or not all(_whole(v) and -limit <= v <= limit for v in offset):
        return f"'clone' needs an 'offset' of two whole numbers, not {offset!r}"
    for key in ("terrain", "elevation"):
        if not isinstance(clone.get(key), bool):
            return f"'clone' needs '{key}' true or false, not {clone.get(key)!r}"
    return None


def _click_problem(data: Mapping) -> str | None:
    return _tool_problem(data) or _point_problem(data.get("tile"), "'tile'") or _mods_problem(data)


def _place_problem(data: Mapping) -> str | None:
    """A Place Unit click: the map point it resolved (snapped or off-grid), never re-resolved."""
    point = data.get("point")
    ok = isinstance(point, (list, tuple)) and len(point) == 2
    if not ok or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < COORD_LIMIT for v in point):
        return f"'point' must be two map coordinates from 0 to {COORD_LIMIT}, not {point!r}"
    if data.get("tool") != "place_unit":
        return f"a place step is a Place Unit click, not {data.get('tool')!r}"
    return _tool_problem(data)


def _shape_problem(data: Mapping) -> str | None:
    problem = _tool_problem(data)
    if problem:
        return problem
    if data["tool"] not in SHAPE_OF:
        return f"a shape step is a drag of a shape tool, not {data['tool']!r}"
    span = data.get("span")
    if not isinstance(span, (list, tuple)) or len(span) != 4:
        return f"'span' must be four whole map coordinates, not {span!r}"
    return _point_problem(span[:2], "'span' start") or _point_problem(span[2:], "'span' end") or _mods_problem(data)


def _region_problem(data: Mapping) -> str | None:
    region = data.get("region")
    if (
        not isinstance(region, (list, tuple))
        or len(region) != 4
        or not all(_coord(v, COORD_LIMIT) for v in region)
        or not (region[0] < region[2] and region[1] < region[3])
    ):
        return f"'region' must be a non-empty half-open box x0, y0, x1, y1 within 0..{COORD_LIMIT}, not {region!r}"
    return None


def scatter_fields(params, pick: int | None) -> dict:
    """A place-mode scatter's step from its dialog's `ScatterParams`: the settings, never the eligible tiles
    or the rolled consts (D8). `pick` is the Units panel's pick as made, a random pick's id included."""
    picks = {"object_id": pick, "owner": params.player}
    if params.restrict == "terrain":
        picks["terrain_id"] = params.terrain_id
    count = list(params.count) if isinstance(params.count, tuple) else params.count
    density = None if params.density is None else round(params.density * 100)
    return {
        "picks": picks,
        "restrict": params.restrict,
        "count": count,
        "density_percent": density,
        "seed": params.seed,
        "jitter": params.jitter,
        "min_spacing": params.min_spacing,
        "avoid": params.avoid,
        "random_rotation": params.random_rotation,
    }


def _scatter_problem(data: Mapping) -> str | None:
    """Scatter Units in Region, place mode, on the region committed when it runs: no position of its own."""
    problem = _object_problem(data, "picks")
    if problem:
        return problem
    picks = data.get("picks", {})
    if not _whole(picks.get("object_id")):
        return f"a scatter step needs its object in pick 'object_id', not {picks.get('object_id')!r}"
    if data.get("restrict") not in SCATTER_RESTRICTS:
        return f"'restrict' must be one of {', '.join(SCATTER_RESTRICTS)}, not {data.get('restrict')!r}"
    if data["restrict"] == "terrain" and not _whole(picks.get("terrain_id")):
        return f"a scatter restricted to a terrain needs pick 'terrain_id', not {picks.get('terrain_id')!r}"
    count, density = data.get("count"), data.get("density_percent")

    def amount(value):
        return _whole(value) and 1 <= value <= SCATTER_COUNT_MAX

    ranged = isinstance(count, (list, tuple)) and len(count) == 2 and all(amount(v) for v in count) and count[0] <= count[1]
    if (count is None) == (density is None):
        return "a scatter step needs exactly one of 'count' and 'density_percent'"
    if count is not None and not (amount(count) or ranged):
        return f"'count' must be a whole number from 1 to {SCATTER_COUNT_MAX} or a low, high pair, not {count!r}"
    if density is not None and not (_whole(density) and 1 <= density <= 100):
        return f"'density_percent' must be a whole percentage from 1 to 100, not {density!r}"
    seed = data.get("seed")
    if not (seed is None or (_whole(seed) and 0 <= seed <= SCATTER_SEED_MAX)):
        return f"'seed' must be null or a whole number from 0 to {SCATTER_SEED_MAX}, not {seed!r}"
    jitter = data.get("jitter")
    if not (isinstance(jitter, (int, float)) and not isinstance(jitter, bool) and 0 <= jitter <= SCATTER_JITTER_MAX):
        return f"'jitter' must be a number from 0 to {SCATTER_JITTER_MAX}, not {jitter!r}"
    spacing = data.get("min_spacing")
    if not (_whole(spacing) and 0 <= spacing <= SCATTER_SPACING_MAX):
        return f"'min_spacing' must be a whole number from 0 to {SCATTER_SPACING_MAX}, not {spacing!r}"
    for key in ("avoid", "random_rotation"):
        if not isinstance(data.get(key), bool):
            return f"'{key}' must be true or false, not {data.get(key)!r}"
    return _unit_picks_problem(picks)


def _transform_problem(data: Mapping) -> str | None:
    """Flip or Rotate Group on the region committed when it runs: the lift's composed element only."""
    if data.get("element") not in TRANSFORM_ELEMENTS:
        return f"'element' must be one of {', '.join(TRANSFORM_ELEMENTS)}, not {data.get('element')!r}"
    return None


def _mirror_problem(data: Mapping) -> str | None:
    """Mirror Map's dialog values, re-planned on the map it runs on. Whether the mode
    and slice exist is the running build's question, asked at run."""
    for key in ("mode_id", "slice"):
        if not (_whole(data.get(key)) and data[key] >= 0):
            return f"'{key}' must be a whole number from 0, not {data.get(key)!r}"
    for key in MIRROR_PARTS:
        if not isinstance(data.get(key), bool):
            return f"'{key}' must be true or false, not {data.get(key)!r}"
    if data.get("overlaps") not in MIRROR_OVERLAPS:
        return f"'overlaps' must be one of {', '.join(MIRROR_OVERLAPS)}, not {data.get('overlaps')!r}"
    steps = data.get("ownership_steps")
    if not (_whole(steps) and 0 <= steps <= MIRROR_OWNERSHIP_MAX):
        return f"'ownership_steps' must be a whole number from 0 (off) to {MIRROR_OWNERSHIP_MAX}, not {steps!r}"
    return None


def find_fields(criteria) -> dict:
    """A Find and Replace step's query from find_objects.FindCriteria, sets as sorted lists;
    the action and its pick are the caller's."""

    def listed(values):
        return None if values is None else sorted(values)

    return {
        "text": criteria.text,
        **{flag: getattr(criteria, flag) for flag in FIND_FLAGS},
        "players": listed(criteria.players),
        "categories": listed(criteria.categories),
        "kinds": listed(criteria.kinds),
        "area": None if criteria.area is None else list(criteria.area),
        "picks": {"type_ids": listed(criteria.consts)},
    }


def _names_problem(data: Mapping, key: str, allowed) -> str | None:
    values = data.get(key)
    if values is not None and not (isinstance(values, (list, tuple)) and values and all(v in allowed for v in values)):
        return f"'{key}' must be null or a non-empty list from {', '.join(map(str, allowed))}, not {values!r}"
    return None


def _find_problem(data: Mapping) -> str | None:
    """Find and Replace's Objects query and the action on every object it finds when it runs."""
    if not isinstance(data.get("text"), str):
        return f"'text' must be text, not {data.get('text')!r}"
    for flag in FIND_FLAGS:
        if not isinstance(data.get(flag), bool):
            return f"'{flag}' must be true or false, not {data.get(flag)!r}"
    problem = (
        _names_problem(data, "players", range(OWNER_MAX + 1))
        or _names_problem(data, "categories", FIND_CATEGORIES)
        or _names_problem(data, "kinds", FIND_KINDS)
        or _object_problem(data, "picks")
    )
    if problem:
        return problem
    if data.get("area") is not None and _region_problem({"region": data["area"]}):
        return f"'area' must be null or a non-empty half-open box x0, y0, x1, y1, not {data['area']!r}"
    picks = data.get("picks", {})
    types = picks.get("type_ids")
    if types is not None and not (isinstance(types, (list, tuple)) and types and all(_whole(v) for v in types)):
        return f"pick 'type_ids' must be null or a non-empty list of object ids, not {types!r}"
    action = data.get("action")
    if action not in FIND_ACTIONS:
        return f"'action' must be one of {', '.join(FIND_ACTIONS)}, not {action!r}"
    if action == "replace" and not _whole(picks.get("replace_id")):
        return f"a replace needs its object in pick 'replace_id', not {picks.get('replace_id')!r}"
    if action == "owner" and "owner" not in picks:
        return "a change of owner needs pick 'owner'"
    return _unit_picks_problem(picks)


def field_value(value: Any) -> Any:
    """A field's value as a step stores it: a Disabled Objects list as a list, else as is."""
    return list(value) if isinstance(value, (list, tuple)) else value


def _field_problem(data: Mapping) -> str | None:
    """One panel field set to a raw value: whether this file has the field is asked at run."""
    if data.get("domain") not in FIELD_DOMAINS:
        return f"'domain' must be one of {', '.join(FIELD_DOMAINS)}, not {data.get('domain')!r}"
    if not (isinstance(data.get("field"), str) and data["field"]):
        return f"'field' must be a field id, not {data.get('field')!r}"
    value = data.get("value")
    listed = isinstance(value, (list, tuple)) and all(_whole(v) for v in value)
    if not (_whole(value) or isinstance(value, str) or listed):
        return f"'value' must be a whole number, text or a list of whole numbers, not {value!r}"
    if not isinstance(data.get("label", ""), str):
        return f"'label' must be text, not {data.get('label')!r}"
    return None


def valid_stem(name: Any) -> bool:
    """Whether `name` can be a macro's file stem: text naming a file directly in
    the macros folder, never a path out of it or a dotfile."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and not name.startswith(".")
        and not any(c in name for c in "/\\\0")
    )


def _call_problem(data: Mapping) -> str | None:
    """Another saved macro, by file stem, its extent's low corner landing on `at`."""
    if not valid_stem(data.get("macro")):
        return f"'macro' must name a macro file, not {data.get('macro')!r}"
    return _point_problem(data.get("at"), "'at'")


def _units_problem(data: Mapping) -> str | None:
    """An edit to selected units, with the selection as the points of the units it held (macro_unit_steps.py)."""
    return macro_unit_steps.units_problem(data) or _unit_picks_problem(data.get("picks", {}))


def _no_problem(_data: Mapping) -> str | None:
    return None


def _stroke_points(data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    for event in data["events"]:
        yield from (tuple(tile) for tile in event["tiles"])


def _click_points(data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    yield tuple(data["tile"])


def shape_span(data: Mapping) -> tuple[int, int, int, int]:
    """The span a shape step draws: the stored raw span, Shift-snapped as the drag was."""
    span = tuple(data["span"])
    shape = SHAPE_OF.get(data.get("tool"))
    return span if shape is None else shape_tools.snapped_span(shape, span, "shift" in data.get("mods", ()))


def _place_points(data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    x, y = data["point"]
    yield int(x), int(y)


def _shape_points(data: Mapping, map_size) -> Iterator[tuple[int, int]]:
    """The drawn span's corners, or with the recording's `map_size` the box of the
    tiles it committed there: a snapped end can leave the map, and the drag clipped it."""
    ax, ay, ex, ey = span = shape_span(data)
    shape = SHAPE_OF.get(data.get("tool"))
    tiles = shape_tools.committed_tiles(shape, span, *map_size) if shape is not None and map_size else ()
    if not tiles:
        yield ax, ay
        yield ex, ey
        return
    xs, ys = [x for x, _y in tiles], [y for _x, y in tiles]
    yield min(xs), min(ys)
    yield max(xs), max(ys)


def _region_points(data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    x0, y0, x1, y1 = data["region"]
    yield x0, y0
    yield x1 - 1, y1 - 1


def _find_points(data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    if data["area"] is not None:
        yield from _region_points({"region": data["area"]}, _map_size)


def _no_points(_data: Mapping, _map_size) -> Iterator[tuple[int, int]]:
    return iter(())


def _shift_stroke(data: Mapping, dx: int, dy: int) -> dict:
    events = [{**event, "tiles": [[x + dx, y + dy] for x, y in event["tiles"]]} for event in data["events"]]
    return {**data, "events": events}


def _shift_click(data: Mapping, dx: int, dy: int) -> dict:
    x, y = data["tile"]
    return {**data, "tile": [x + dx, y + dy]}


def _shift_place(data: Mapping, dx: int, dy: int) -> dict:
    x, y = data["point"]
    return {**data, "point": [x + dx, y + dy]}


def _shift_shape(data: Mapping, dx: int, dy: int) -> dict:
    ax, ay, ex, ey = data["span"]
    return {**data, "span": [ax + dx, ay + dy, ex + dx, ey + dy]}


def _shift_region(data: Mapping, dx: int, dy: int) -> dict:
    x0, y0, x1, y1 = data["region"]
    return {**data, "region": [x0 + dx, y0 + dy, x1 + dx, y1 + dy]}


def _shift_find(data: Mapping, dx: int, dy: int) -> dict:
    if data["area"] is None:
        return dict(data)
    return {**data, "area": _shift_region({"region": data["area"]}, dx, dy)["region"]}


def _shift_call(data: Mapping, dx: int, dy: int) -> dict:
    x, y = data["at"]
    return {**data, "at": [x + dx, y + dy]}


def _no_shift(data: Mapping, _dx: int, _dy: int) -> dict:
    return dict(data)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _detail(data: Mapping, pick_name: Callable[[str, Any], str | None]) -> str:
    """The brush size and the named picks, as ", brush 5, Grass 1"."""
    parts = []
    size = data.get("options", {}).get("brush_size")
    if _whole(size):
        parts.append(f"brush {size}")
    for key, value in data.get("picks", {}).items():
        name = pick_name(key, value)
        if name:
            parts.append(name)
    return "".join(f", {part}" for part in parts)


def _describe_stroke(data, tool, pick_name) -> str:
    events = data["events"]
    tiles = sum(len(event["tiles"]) for event in events)
    return f"{tool}: {_plural(tiles, 'tile')} in {_plural(len(events), 'move')}{_detail(data, pick_name)}"


def _describe_click(data, tool, pick_name) -> str:
    x, y = data["tile"]
    return f"{tool} at ({x}, {y}){_detail(data, pick_name)}"


def _describe_place(data, tool, pick_name) -> str:
    x, y = data["point"]
    return f"{tool} at ({x:g}, {y:g}){_detail(data, pick_name)}"


def _shape_kind(data: Mapping) -> str:
    """' (Ellipse, filled)' for a Unit Shape step, else ''."""
    options = data.get("options", {})
    if data.get("tool") != "unit_shape" or "unit_shape_kind" not in options:
        return ""
    kind = options["unit_shape_kind"]
    parts = [str(kind).replace("_", " ").title()]  # unit_shape.SHAPE_KINDS' label; that module loads the parser
    if options.get("unit_shape_filled") is True:
        parts.append("filled")
    return f" ({', '.join(parts)})"


def _describe_shape(data, tool, pick_name) -> str:
    ax, ay, ex, ey = shape_span(data)
    return f"{tool}{_shape_kind(data)} from ({ax}, {ay}) to ({ex}, {ey}){_detail(data, pick_name)}"


def _describe_scatter(data, label, pick_name) -> str:
    count, density = data["count"], data["density_percent"]
    if density is not None:
        amount = f"{density}% of the eligible tiles"
    elif isinstance(count, (list, tuple)):
        amount = f"{count[0]} to {count[1]}"
    else:
        amount = str(count)
    return f"{label}: {amount}{_detail(data, pick_name)}"


def _describe_transform(data, label, _pick_name) -> str:
    return f"{label}: {TRANSFORM_ELEMENTS[data['element']]}"


def _describe_mirror(data, label, pick_name) -> str:
    mode = pick_name("mirror_mode", data["mode_id"]) or f"mode {data['mode_id']}"
    source = pick_name("mirror_slice", (data["mode_id"], data["slice"])) or f"slice {data['slice'] + 1}"
    parts = [part.title() for part in MIRROR_PARTS if data[part]] or ["nothing"]
    line = f"{label}: {mode}, from {source}, {', '.join(parts)}"
    if data["ownership_steps"]:
        line += f", ownership rotated by {data['ownership_steps']}"
    return line


def _describe_find(data, label, pick_name) -> str:
    picks = data["picks"]
    parts = []
    if data["text"]:
        parts.append(f'named "{data["text"]}"' + (" (regex)" if data["regex"] else ""))
    if picks.get("type_ids"):
        names = [pick_name("object_id", c) or f"object {c}" for c in picks["type_ids"]]
        parts.append(", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else ""))
    if data["players"] is not None:
        parts.append("owned by " + ", ".join(pick_name("owner", p) or f"Player {p}" for p in data["players"]))
    parts.extend("/".join(str(v).replace("_", " ") for v in data[key]) for key in ("categories", "kinds") if data[key] is not None)
    if data["area"] is not None:
        x0, y0, x1, y1 = data["area"]
        parts.append(f"in ({x0}, {y0}) to ({x1 - 1}, {y1 - 1})")
    if data["action"] == "replace":
        verb = f"replace with {pick_name('object_id', picks['replace_id']) or 'object ' + str(picks['replace_id'])}"
    elif data["action"] == "owner":
        verb = f"give to {pick_name('owner', picks['owner']) or 'Player ' + str(picks['owner'])}"
    else:
        verb = "delete"
    return f"{label}: {verb} every object {'; '.join(parts) or 'on the map'}"


def _describe_field(data, label, _pick_name) -> str:
    value = data["value"]
    if isinstance(value, (list, tuple)):
        shown = _plural(len(value), "id")
    elif isinstance(value, str):
        shown = f'"{value[:40]}…"' if len(value) > 40 else f'"{value}"'
    else:
        shown = str(value)
    return f"{data.get('label') or label + ' ' + data['field']} ({shown})"


def _describe_region(data, _tool, _pick_name) -> str:
    x0, y0, x1, y1 = data["region"]
    return f"Select ({x0}, {y0}) to ({x1 - 1}, {y1 - 1})"


def _describe_call(data, _label, pick_name) -> str:
    """`pick_name("macro", stem)` gives the called macro's current title, or None when no saved macro has that stem."""
    title = pick_name("macro", data["macro"])
    if title is None:
        return f'Run macro file "{data["macro"]}" (not saved)'
    x, y = data["at"]
    return f'Run macro "{title}" at ({x}, {y})'


@dataclass(frozen=True)
class StepKind:
    """One kind of step. `runner` names the ViewerWindow method that runs it,
    resolved by the viewer; `map_wide` steps never shift and ignore the anchor."""

    name: str
    label: str
    runner: str
    tool_step: bool
    problem: Callable[[Mapping], str | None]
    points: Callable[[Mapping, tuple[int, int] | None], Iterator[tuple[int, int]]]
    shift: Callable[[Mapping, int, int], dict]
    describe: Callable[[Mapping, str, Callable], str] | None = None
    map_wide: bool = False
    # A non-tool kind whose handler reads Tool Options rows: the rows for a step's data, filled as a tool step's are.
    option_names: Callable[[Mapping], tuple[str, ...]] | None = None


STEP_KINDS: dict[str, StepKind] = {
    kind.name: kind
    for kind in (
        StepKind("stroke", "Stroke", "_macro_run_stroke", True, _stroke_problem, _stroke_points, _shift_stroke, _describe_stroke),
        StepKind("click", "Click", "_macro_run_click", True, _click_problem, _click_points, _shift_click, _describe_click),
        StepKind("place", "Place", "_macro_run_place", True, _place_problem, _place_points, _shift_place, _describe_place),
        StepKind("shape", "Shape", "_macro_run_shape", True, _shape_problem, _shape_points, _shift_shape, _describe_shape),
        StepKind("region", "Select region", "_macro_run_region", False, _region_problem, _region_points, _shift_region, _describe_region),
        StepKind("select_all", "Select All", "_macro_run_select_all", False, _no_problem, _no_points, _no_shift, map_wide=True),
        StepKind("deselect", "Deselect", "_macro_run_deselect", False, _no_problem, _no_points, _no_shift),
        StepKind(
            "scatter", "Scatter Units in Region", "_macro_run_scatter", False, _scatter_problem, _no_points, _no_shift,
            _describe_scatter,
        ),
        StepKind(
            "transform", "Turn region", "_macro_run_transform", False, _transform_problem, _no_points, _no_shift,
            _describe_transform,
        ),
        StepKind(
            "mirror", "Mirror Map", "_macro_run_mirror", False, _mirror_problem, _no_points, _no_shift,
            _describe_mirror, map_wide=True,
        ),
        StepKind("find", "Find and Replace", "_macro_run_find", False, _find_problem, _find_points, _shift_find, _describe_find),
        StepKind("field", "Set field", "_macro_run_field", False, _field_problem, _no_points, _no_shift, _describe_field),
        StepKind(
            UNITS, "Selected units", "_macro_run_units", False, _units_problem, macro_unit_steps.units_points,
            macro_unit_steps.shift_units, macro_unit_steps.describe_units_step, option_names=macro_unit_steps.option_names,
        ),
        # Expanded away before a run (macro.expand()); its own points are none, so an unexpanded extent never counts them.
        StepKind(CALL, "Run macro", "_macro_run_call", False, _call_problem, _no_points, _shift_call, _describe_call),
    )
}


def shape_problem(kind: str, data: Mapping) -> str | None:
    """Why `data` is not a well-formed `kind` step, or None. An unknown kind has none."""
    known = STEP_KINDS.get(kind)
    return known.problem(data) if known is not None else None


def points(kind: str, data: Mapping, map_size: tuple[int, int] | None = None) -> Iterator[tuple[int, int]]:
    """The map tiles that bound what the step touches, for the macro's extent, on
    the map it was recorded on (`map_size`). Nothing for an unknown kind."""
    known = STEP_KINDS.get(kind)
    return known.points(data, map_size) if known is not None else iter(())


def shifted(kind: str, data: Mapping, dx: int, dy: int) -> dict:
    """The step's data with every positional field moved by (dx, dy); other fields as they were."""
    known = STEP_KINDS.get(kind)
    return known.shift(data, dx, dy) if known is not None else dict(data)


def tool_label(kind: str, data: Mapping, label_for: Callable[[str], str] | None) -> str:
    """What a reader calls the step: its tool's label for a tool step, else the kind's label."""
    known = STEP_KINDS.get(kind)
    if known is None:
        return kind
    if known.tool_step:
        tool = data["tool"]
        return (label_for(tool) if label_for else None) or tool
    return known.label


def describe(kind: str, data: Mapping, label_for=None, pick_name=None) -> str:
    """One line for a reader. `pick_name(key, value)` names a pick ("Grass 1") or returns None."""
    known = STEP_KINDS.get(kind)
    label = tool_label(kind, data, label_for)
    if known is None:
        return f"{label}: not a step this program has"
    if known.describe is None:
        return label + (" (whole map)" if known.map_wide else "")
    return known.describe(data, label, pick_name or (lambda _key, _value: None))


@dataclass(frozen=True)
class PreparedStep:
    """A step ready to run: `options` holds every row the tool reads, in schema
    order; `event_options` a stroke's per-event changes, reconciled the same way
    but never filled. The name tuples are for the manager's "(default)" and
    "(ignored)" marks."""

    kind: StepKind
    data: Mapping
    options: dict
    event_options: tuple[dict, ...] = ()
    defaulted: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()
    clamped: tuple[str, ...] = ()


def _clamp(spec: tool_options.ToolOption, value: Any) -> Any:
    if spec.kind != tool_options.INT or not _whole(value):
        return value
    if spec.minimum is not None and value < spec.minimum:
        return spec.minimum
    if spec.maximum is not None and value > spec.maximum:
        return spec.maximum
    return value


def _reconcile(raw: Mapping, names: tuple[str, ...], where: str, *, fill: bool):
    """`(values, defaulted, ignored, clamped, "")`, or five-tuple ending in the refusal."""
    values, defaulted, clamped = {}, [], []
    for name in names:
        spec = tool_options.BY_NAME[name]
        if name not in raw:
            if fill:
                values[name] = tool_options.default(name)
                defaulted.append(name)
            continue
        value = _clamp(spec, raw[name])
        try:
            # lenient: a set member a later build dropped is left out, as a renamed row is.
            values[name] = tool_options.normalize(name, value, lenient=True)
        except ValueError:
            return None, (), (), (), f"{where}: {spec.label!r} cannot be {raw[name]!r}"
        if value != raw[name] or (spec.kind == tool_options.SET and len(values[name]) != len(raw[name])):
            clamped.append(name)
    ignored = tuple(key for key in raw if key not in names)
    return values, tuple(defaulted), ignored, tuple(clamped), ""


def _ordered(option_names: Iterable[str]) -> tuple[str, ...]:
    wanted = set(option_names)
    unknown = wanted - tool_options.BY_NAME.keys()
    if unknown:
        raise ValueError(f"not Tool Options: {sorted(unknown)}")
    return tuple(spec.name for spec in tool_options.OPTIONS if spec.name in wanted)


def prepare(kind: str, data: Mapping, option_names: Iterable[str], where: str) -> tuple[PreparedStep | None, str]:
    """`(PreparedStep, "")`, or `(None, reason)` for an unknown kind, an unknown
    modifier or button, or an option value the schema cannot take.
    `option_names` are the rows the step's tool reads; `where` leads a reason."""
    known = STEP_KINDS.get(kind)
    # A call is only ever run expanded; unexpanded it reads as an older build, which has no call step, reads it.
    if known is None or known.name == CALL:
        return None, f"{where} uses a step this program does not have"
    names = _ordered(option_names)
    reason = _input_refusal(known, data, where)
    if reason:
        return None, reason
    fill = known.tool_step or known.option_names is not None
    values, defaulted, ignored, clamped, reason = _reconcile(data.get("options", {}), names, where, fill=fill)
    if reason:
        return None, reason
    per_event = []
    if known.name == "stroke":
        for event in data["events"]:
            changed, _d, more_ignored, more_clamped, reason = _reconcile(event.get("options", {}), names, where, fill=False)
            if reason:
                return None, reason
            per_event.append(changed)
            ignored += tuple(name for name in more_ignored if name not in ignored)
            clamped += tuple(name for name in more_clamped if name not in clamped)
    return PreparedStep(known, data, values, tuple(per_event), defaulted, ignored, clamped), ""


def _input_refusal(known: StepKind, data: Mapping, where: str) -> str:
    groups = [data, *data.get("events", ())] if known.name == "stroke" else [data.get("args", {}) if known.name == UNITS else data]
    for group in groups:
        for mod in group.get("mods", ()):
            if mod not in MODIFIERS:
                return f"{where}: {mod!r} is not a modifier this program has"
    button = data.get("button", "left")
    if known.name == "stroke" and button not in BUTTONS:
        return f"{where}: {button!r} is not a mouse button this program has"
    return ""
