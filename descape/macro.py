"""Macros: a titled, ordered list of recorded steps, and its on-disk shape.
Qt-free, with no AoE2ScenarioParser import.

A step is a recorded gesture (a stroke, a click, a shape, a region) or a
map-wide command, with the Tool Options and picks it ran with
(`macro_steps.py` has the kinds). Replay drives the same handlers a hand edit
drives, so a step stores a gesture's inputs, never a computed rotation, wall
shape or cliff frame.

**The name is the file stem, never a field in the file**, so two macros
cannot claim one identity. `title` is what menus read.

**Positions are map tiles, and a macro has an anchor.** Its extent is the
bounding box of every stored tile; `cursor` lands the extent's low corner on
the hovered tile (Paste Region's rule), `recorded` runs every tile where it was
recorded. A map-wide step never shifts.

**Loading refuses a malformed file, never an unknown step kind**, which a
later build or an addon may own and which refuses when the macro runs.

**Values are canonicalised on construction**: every list becomes a tuple, all
the way down, so a macro read back from its own file compares equal to the
one saved.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from descape import macro_steps, store_names

FORMAT = "DEscape macro"
VERSION = 1
READABLE_VERSIONS = (1,)
ANCHOR_CURSOR = "cursor"
ANCHOR_RECORDED = "recorded"
ANCHORS = (ANCHOR_CURSOR, ANCHOR_RECORDED)
NOUN = "macro"


class MacroError(ValueError):
    """A macro, or a file claiming to hold one, is not a shape this build can read."""


def _canonical(value: Any, where: str) -> Any:
    """`value` as JSON-native data with every list a tuple, or MacroError naming `where`."""
    if isinstance(value, str):
        if not store_names.encodable(value):
            raise MacroError(f"{where} holds an unpaired surrogate, which a macro file cannot hold")
        return value
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MacroError(f"{where} is {value!r}, which a macro file cannot hold")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(item, where) for item in value)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not store_names.encodable(key):
                raise MacroError(f"{where} has a key {key!r} a macro file cannot hold")
            result[key] = _canonical(item, f"{where}.{key}")
        return result
    raise MacroError(f"{where} holds a {type(value).__name__}, which a macro file cannot hold")


def _json_ready(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    return value


def valid_name(name: Any) -> bool:
    """Whether `name` can be a macro's file stem: text naming a file directly in
    the macros folder, never a path out of it or a dotfile."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and not name.startswith(".")
        and not any(c in name for c in "/\\\0")
    )


@dataclass(frozen=True)
class MacroStep:
    """One step: its kind and the kind's fields (`macro_steps.py`), canonicalised.
    A known kind's shape is checked here; an unknown kind's is not."""

    kind: str
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise MacroError(f"a step's kind must be a non-empty name, not {self.kind!r}")
        if not isinstance(self.data, Mapping):
            raise MacroError(f"a {self.kind} step holds a {type(self.data).__name__}, not an object")
        if "kind" in self.data:
            raise MacroError(f"a {self.kind} step's fields may not include 'kind'")
        data = _canonical(self.data, f"{self.kind} step")
        problem = macro_steps.shape_problem(self.kind, data)
        if problem:
            raise MacroError(f"a {self.kind} step is malformed: {problem}")
        object.__setattr__(self, "data", data)

    def to_json_ready(self) -> dict:
        return {"kind": self.kind, **_json_ready(self.data)}


def _size_problem(size: Any) -> str | None:
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and 0 < v <= macro_steps.COORD_LIMIT for v in size)
    ):
        return f"'map_size' must be two whole numbers from 1 to {macro_steps.COORD_LIMIT}, not {size!r}"
    return None


@dataclass(frozen=True)
class Macro:
    """A named, titled, non-empty sequence of steps, recorded on a `map_size`
    map of game `game` (a `games.py` id), pre-DE when `legacy`."""

    name: str
    title: str
    anchor: str
    game: str
    legacy: bool
    map_size: tuple[int, int]
    steps: tuple[MacroStep, ...]

    def __post_init__(self):
        if not valid_name(self.name):
            raise MacroError(f"{self.name!r} cannot name a macro file")
        problem = store_names.name_problem(self.title, NOUN)
        if problem:
            raise MacroError(problem)
        if self.anchor not in ANCHORS:
            raise MacroError(f"'anchor' must be one of {', '.join(ANCHORS)}, not {self.anchor!r}")
        if not isinstance(self.game, str) or not self.game:
            raise MacroError(f"'game' must be a game id, not {self.game!r}")
        if not isinstance(self.legacy, bool):
            raise MacroError(f"'legacy' must be true or false, not {self.legacy!r}")
        if problem := _size_problem(self.map_size):
            raise MacroError(problem)
        object.__setattr__(self, "map_size", tuple(self.map_size))
        steps = tuple(self.steps)
        if not steps:
            raise MacroError(f"macro {self.title!r} has no steps")
        for step in steps:
            if not isinstance(step, MacroStep):
                raise MacroError(f"macro {self.title!r} holds a {type(step).__name__}, not a step")
        object.__setattr__(self, "steps", steps)

    @property
    def version(self) -> int:
        return VERSION

    def to_json_ready(self) -> dict:
        """Plain data for the store to serialise. The name is left out: it is the file's stem."""
        return {
            "format": FORMAT,
            "version": self.version,
            "title": self.title,
            "anchor": self.anchor,
            "game": self.game,
            "legacy": self.legacy,
            "map_size": list(self.map_size),
            "steps": [step.to_json_ready() for step in self.steps],
        }

    @classmethod
    def from_json_ready(cls, data: Any, name: str) -> Macro:
        """The inverse of `to_json_ready`, `name` being the file stem. MacroError on any malformed shape."""
        if not isinstance(data, dict):
            raise MacroError(f"a macro file holds an object, not a {type(data).__name__}")
        if data.get("format") != FORMAT:
            raise MacroError(f"not a macro file: 'format' is {data.get('format')!r}")
        version = data.get("version")
        # JSON has one number type, so a whole 1.0 is version 1; a bool is not.
        if isinstance(version, float) and version.is_integer():
            version = int(version)
        if not isinstance(version, int) or isinstance(version, bool) or version not in READABLE_VERSIONS:
            readable = ", ".join(map(str, READABLE_VERSIONS))
            raise MacroError(f"macro file version {version!r} is not one this build reads (it reads {readable})")
        steps = data.get("steps")
        if not isinstance(steps, list):
            raise MacroError("a macro file needs a 'steps' list")
        parsed = []
        for index, entry in enumerate(steps, start=1):
            if not isinstance(entry, dict):
                raise MacroError(f"step {index} is a {type(entry).__name__}, not an object")
            fields = dict(entry)
            kind = fields.pop("kind", None)
            try:
                parsed.append(MacroStep(kind, fields))
            except MacroError as e:
                raise MacroError(f"step {index}: {e}") from None
        return cls(
            name=name,
            title=data.get("title"),
            anchor=data.get("anchor"),
            game=data.get("game"),
            legacy=data.get("legacy"),
            map_size=data.get("map_size"),
            steps=tuple(parsed),
        )


def extent(macro: Macro) -> tuple[int, int, int, int] | None:
    """`(x0, y0, x1, y1)`, inclusive, over every tile the steps name, or None for a macro with none."""
    xs, ys = [], []
    for step in macro.steps:
        for x, y in macro_steps.points(step.kind, step.data, macro.map_size):
            xs.append(x)
            ys.append(y)
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def shifted(macro: Macro, dx: int, dy: int, keep_kinds: frozenset[str] = frozenset()) -> Macro:
    """`macro` with every positional field moved by (dx, dy), except the steps of
    `keep_kinds`, whose runner moves them itself. MacroError if a moved tile would go negative."""
    if (dx, dy) == (0, 0):
        return macro
    steps = tuple(
        step if step.kind in keep_kinds else MacroStep(step.kind, macro_steps.shifted(step.kind, step.data, dx, dy))
        for step in macro.steps
    )
    return Macro(macro.name, macro.title, macro.anchor, macro.game, macro.legacy, macro.map_size, steps)


def offset_for(macro: Macro, anchor_tile: tuple[int, int] | None) -> tuple[int, int] | None:
    """The (dx, dy) a run moves every tile by: (0, 0) for `recorded` or a macro
    with no tiles, else the hovered `anchor_tile` less the extent's low corner.
    None when a `cursor` macro has no anchor tile (the run refuses)."""
    box = extent(macro)
    if macro.anchor == ANCHOR_RECORDED or box is None:
        return 0, 0
    if anchor_tile is None:
        return None
    return anchor_tile[0] - box[0], anchor_tile[1] - box[1]


def overhang(box: tuple[int, int, int, int] | None, width: int, height: int) -> str | None:
    """Why an inclusive `box` (an extent, already shifted) does not fit a
    `width` x `height` map, naming each edge it crosses and by how much, or None."""
    if box is None:
        return None
    x0, y0, x1, y1 = box
    edges = [
        (-x0, "left"),
        (-y0, "top"),
        (x1 - (width - 1), "right"),
        (y1 - (height - 1), "bottom"),
    ]
    over = [f"{amount} {'tile' if amount == 1 else 'tiles'} past the {edge} edge" for amount, edge in edges if amount > 0]
    if not over:
        return None
    return f"the macro would reach {', '.join(over)} of the map"


def step_label(index: int, step: MacroStep, tool_label: Callable[[str], str] | None = None) -> str:
    """ "Step 2 (Draw Rectangle)", numbered from 1 for a reader."""
    return f"Step {index + 1} ({macro_steps.tool_label(step.kind, step.data, tool_label)})"


def describe_steps(
    macro: Macro,
    tool_label: Callable[[str], str] | None = None,
    pick_name: Callable[[str, Any], str | None] | None = None,
) -> list[str]:
    """One line per step for a reader. `tool_label(tool_id)` names a tool;
    `pick_name(key, value)` names a pick ("Grass 1") or returns None."""
    return [
        f"{index + 1}. {macro_steps.describe(step.kind, step.data, tool_label, pick_name)}"
        for index, step in enumerate(macro.steps)
    ]


def anchor_text(macro: Macro) -> str:
    """Where a run of `macro` lands, in words."""
    if extent(macro) is None:
        return "Runs on the whole map"
    if macro.anchor == ANCHOR_RECORDED:
        return "Runs where it was recorded"
    return "Runs at the hovered tile"


def prepare(
    macro: Macro,
    option_names_for: Callable[[str], Any],
    tool_label: Callable[[str], str] | None = None,
) -> tuple[list[macro_steps.PreparedStep] | None, int | None, str]:
    """Every step prepared (`macro_steps.prepare()`), or `(None, index, reason)`
    for the first that refuses. `option_names_for(tool_id)` gives the Tool
    Options rows a tool reads, or None for a tool this build does not have.
    Nothing touches a document here."""
    prepared = []
    for index, step in enumerate(macro.steps):
        known = macro_steps.STEP_KINDS.get(step.kind)
        where = step_label(index, step, tool_label)
        names = option_names_for(step.data["tool"]) if known is not None and known.tool_step else ()
        if names is None:
            return None, index, f"{where} uses a tool this program does not have"
        ready, reason = macro_steps.prepare(step.kind, step.data, names, where)
        if ready is None:
            return None, index, reason
        prepared.append(ready)
    return prepared, None, ""
