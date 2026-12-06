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

**A call step runs another saved macro** by file stem, so a Rename keeps it
working. Its `at` is where the called macro's extent low corner lands, in the
caller's recorded tiles, so it moves with the caller's anchor. A run expands
every call first (`expand()`) and everything after reads the flat list.

**Values are canonicalised on construction**: every list becomes a tuple, all
the way down, so a macro read back from its own file compares equal to the
one saved.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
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


valid_name = macro_steps.valid_stem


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


def offset_for(box: tuple[int, int, int, int] | None, anchor: str, anchor_tile: tuple[int, int] | None) -> tuple[int, int] | None:
    """The (dx, dy) a run moves every tile by: (0, 0) for `recorded` or a macro
    with no tiles (`box`, its expanded extent, None), else the hovered
    `anchor_tile` less the extent's low corner. None when a `cursor` macro has
    no anchor tile (the run refuses)."""
    if anchor == ANCHOR_RECORDED or box is None:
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
    return [step_text(index, step, tool_label, pick_name) for index, step in enumerate(macro.steps)]


def step_text(
    index: int,
    step: MacroStep,
    tool_label: Callable[[str], str] | None = None,
    pick_name: Callable[[str, Any], str | None] | None = None,
) -> str:
    """Step `index`'s line, as `describe_steps()` lists it."""
    return f"{index + 1}. {macro_steps.describe(step.kind, step.data, tool_label, pick_name)}"


def anchor_text(box: tuple[int, int, int, int] | None, anchor: str) -> str:
    """Where a run lands, in words, from its expanded extent `box` and its `anchor`."""
    if box is None:
        return "Runs on the whole map"
    if anchor == ANCHOR_RECORDED:
        return "Runs where it was recorded"
    return "Runs at the hovered tile"


def prepare(
    source: Macro | Expanded,
    option_names_for: Callable[[str], Any],
    tool_label: Callable[[str], str] | None = None,
) -> tuple[list[macro_steps.PreparedStep] | None, int | None, str]:
    """Every step prepared (`macro_steps.prepare()`), or `(None, index,
    reason)` for the first that refuses. A run prepares an expansion, whose
    steps carry their own labels; a macro's call step, unexpanded, refuses as
    an older build would. `option_names_for(tool_id)` gives the Tool Options
    rows a tool reads, or None for a tool this build does not have. Nothing
    touches a document here."""
    if isinstance(source, Expanded):
        steps: Iterable[tuple[MacroStep, str]] = source.labelled()
    else:
        steps = [(step, step_label(index, step, tool_label)) for index, step in enumerate(source.steps)]
    prepared = []
    for index, (step, where) in enumerate(steps):
        ready, reason = _prepare_at(step, where, option_names_for)
        if ready is None:
            return None, index, reason
        prepared.append(ready)
    return prepared, None, ""


def prepare_step(
    index: int,
    step: MacroStep,
    option_names_for: Callable[[str], Any],
    tool_label: Callable[[str], str] | None = None,
) -> tuple[macro_steps.PreparedStep | None, str]:
    """`step`, at `index`, prepared as `prepare()` prepares it, or `(None, reason)`."""
    return _prepare_at(step, step_label(index, step, tool_label), option_names_for)


def _prepare_at(step: MacroStep, where: str, option_names_for) -> tuple[macro_steps.PreparedStep | None, str]:
    known = macro_steps.STEP_KINDS.get(step.kind)
    if known is not None and known.option_names is not None:
        names = known.option_names(step.data)
    else:
        names = option_names_for(step.data["tool"]) if known is not None and known.tool_step else ()
    if names is None:
        return None, f"{where} uses a tool this program does not have"
    return macro_steps.prepare(step.kind, step.data, names, where)


# -- Calls ------------------------------------------------------------------

MAX_EXPANDED_STEPS = 10000
MAX_CALL_DEPTH = 32


@dataclass(frozen=True)
class FlatStep:
    """One step of an expanded run. `step` is as `owner` stores it, moved by
    `offset` (the call offsets summed through nesting) except a shape step,
    whose runner moves it itself on its owner's recorded map (`map_size`).
    `label` is its path for a reader: 'Step 3 (Macro "Hill"), its step 2 (Draw)'."""

    step: MacroStep
    offset: tuple[int, int]
    owner: Macro
    label: str

    @property
    def map_size(self) -> tuple[int, int]:
        return self.owner.map_size


@dataclass(frozen=True)
class Expanded:
    """A macro with every call step replaced by the called macro's steps. A
    macro with no call expands to its own steps, offsets (0, 0)."""

    macro: Macro
    steps: tuple[FlatStep, ...]

    def labelled(self) -> list[tuple[MacroStep, str]]:
        return [(flat.step, flat.label) for flat in self.steps]

    def moved(self, dx: int, dy: int) -> Expanded:
        """Every step moved by a run's offset as by a call's: a shape step's
        `offset` grows, any other's fields move. MacroError if a tile would go negative."""
        if (dx, dy) == (0, 0):
            return self
        steps = []
        for flat in self.steps:
            step = flat.step
            if step.kind != "shape":
                step = MacroStep(step.kind, macro_steps.shifted(step.kind, step.data, dx, dy))
            steps.append(FlatStep(step, (flat.offset[0] + dx, flat.offset[1] + dy), flat.owner, flat.label))
        return Expanded(self.macro, tuple(steps))

    def macros(self) -> list[Macro]:
        """Every distinct macro whose steps run, the outer one first."""
        owners = {self.macro.name: self.macro}
        for flat in self.steps:
            owners.setdefault(flat.owner.name, flat.owner)
        return list(owners.values())

    def extent(self) -> tuple[int, int, int, int] | None:
        """`(x0, y0, x1, y1)`, inclusive, over every tile the run names before its own offset, or None."""
        return _flat_box((flat.step, flat.offset if flat.step.kind == "shape" else (0, 0), flat.owner) for flat in self.steps)


def _flat_box(entries) -> tuple[int, int, int, int] | None:
    """The box over `(step, offset, owner)` entries' points, each moved by its offset."""
    box = None
    for step, (dx, dy), owner in entries:
        for px, py in macro_steps.points(step.kind, step.data, owner.map_size):
            x, y = px + dx, py + dy
            box = (x, y, x, y) if box is None else (min(box[0], x), min(box[1], y), max(box[2], x), max(box[3], y))
    return box


class _Refused(Exception):
    pass


def expand(
    mac: Macro,
    resolve: Callable[[str], Macro | str | None],
    tool_label: Callable[[str], str] | None = None,
) -> tuple[Expanded | None, str]:
    """`(Expanded, "")`, or `(None, reason)` for a call to a macro file that is
    missing or unreadable, a cycle, a call chain past `MAX_CALL_DEPTH` or more
    than `MAX_EXPANDED_STEPS` steps. `resolve(stem)` is the called macro, why its
    file could not be read, or None. A call lands its callee's own expanded
    extent's low corner on its `at`; the callee's anchor plays no part."""
    entries: list[list] = []
    try:
        _expand_into(mac, resolve, tool_label, "", ((mac.name, mac.title),), entries)
    except _Refused as e:
        return None, str(e)
    flat = []
    for stored, offset, owner, label in entries:
        step = stored
        if offset != (0, 0) and step.kind != "shape":
            try:
                step = MacroStep(step.kind, macro_steps.shifted(step.kind, step.data, *offset))
            except MacroError as e:
                return None, f"{label}: {e}"
        flat.append(FlatStep(step, offset, owner, label))
    return Expanded(mac, tuple(flat)), ""


def _expand_into(mac: Macro, resolve, tool_label, prefix: str, path: tuple[tuple[str, str], ...], out: list) -> None:
    """Appends `mac`'s steps, its calls expanded, to `out` as `[step, offset, owner, label]`, offsets in `mac`'s own frame."""

    def nested(text: str) -> str:
        return prefix + (text[0].lower() + text[1:] if prefix else text)

    for index, step in enumerate(mac.steps):
        if step.kind != macro_steps.CALL:
            # Checked as each step lands, so a call tree doubling at every level stops here, not after building it.
            if len(out) >= MAX_EXPANDED_STEPS:
                raise _Refused(f"it has more than {MAX_EXPANDED_STEPS} steps once its calls are expanded")
            out.append([step, (0, 0), mac, nested(step_label(index, step, tool_label))])
            continue
        where = nested(f"Step {index + 1}")
        stem = step.data["macro"]
        stems = [name for name, _title in path]
        if stem in stems:
            loop = path[stems.index(stem) :]
            middle = ", ".join('"' + title + '"' for _name, title in loop[1:])
            through = f" through {middle}" if middle else ""
            raise _Refused(f'macro "{loop[0][1]}" calls itself{through}')
        if len(path) > MAX_CALL_DEPTH:
            raise _Refused(f"{where} calls macros more than {MAX_CALL_DEPTH} deep")
        callee = resolve(stem)
        if callee is None:
            raise _Refused(f'{where} calls macro file "{stem}", which is not saved')
        if isinstance(callee, str):
            raise _Refused(f'{where} calls macro file "{stem}", which cannot be read: {callee}')
        start = len(out)
        label = nested(f'Step {index + 1} (Macro "{callee.title}")')
        _expand_into(callee, resolve, tool_label, f"{label}, its ", (*path, (stem, callee.title)), out)
        corner = _flat_box((entry[0], entry[1], entry[2]) for entry in out[start:])
        if corner is None:
            continue
        cdx, cdy = step.data["at"][0] - corner[0], step.data["at"][1] - corner[1]
        for entry in out[start:]:
            entry[1] = (entry[1][0] + cdx, entry[1][1] + cdy)
