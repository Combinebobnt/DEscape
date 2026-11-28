"""Qt-free reader for the technologies that change a unit's maximum range,
for the Inspector's "Range with technologies" line (GH #49 slice 3).

Read-only. It reads tools/gen_object_catalog.py's tech `range`,
`range_upgrades` and `after` keys and civ_availability's model of which techs
a player can have. Nothing is simulated: every available tech counts once,
in no research order.

- A tech's change to a const is every `range` command reaching it, by const
  or by its class (trigger_range.class_of()), summed, never deduplicated
  (Fortified Church + Fletching carries two +1s on the Fortified Church).
- The total applies the sets (last by tech id), then the adds, then the
  multiplies, clamped at 0. Only adds exist in the game's data, so the order
  is documented, not measured.
- An upgrade into another const (Thalassocracy's Docks into Harbors) is
  listed, not added to the total, and techs on the upgraded const are not
  chained.
- A tech with no research location (a combo, or a civ bonus) counts when it
  and every one of its `after` techs are available, and is researched at
  start when every `after` tech is (an empty `after`, as 930's: always).
- A tech a trigger disables and none enables counts as unavailable.
- A civ of None (random or unset) lists every civ's techs and gives no total.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from descape import civ_availability, command_buttons, game_dataset, object_catalog, trigger_range
from descape.command_buttons import TECH
from descape.unit_stats_table import unit_stats

# The catalog's command types.
_SET, _ADD, _MULTIPLY = 0, 4, 5

# The age techs an `after` list names, and the age each one starts.
_AGE_TECHS = {101: 3, 102: 4, 103: 5}

# Row kinds.
RESEARCHED = "tech"
COMBO = "combo"
CIV_BONUS = "civ bonus"

LINE_PREFIX = "Range with technologies"
NOT_IN_TOTAL = (
    "Every available technology is counted once, in no research order. Upgrades into another "
    "object are not in the total, and a few range changes the game data stores another way "
    "(Offensive Emplacement's) are not listed."
)
RANDOM_CIV = "The player's civilization is random or unset, so every civilization's technologies are listed."
TRIGGERS_UNREAD = (
    "Technologies a trigger enables or researches are counted once triggers are read: open Triggers mode once."
)
TRIGGERS_UNREADABLE = "This file's triggers can't be read, so technologies a trigger enables or researches are not counted."


@dataclass(frozen=True)
class Change:
    """One tech's change to one const's range: `becomes` is set for an upgrade row."""

    tech: int
    add: float = 0.0
    set_to: float | None = None
    multiply: float = 1.0
    becomes: int | None = None


@dataclass(frozen=True)
class TechRow:
    change: Change
    kind: str
    at_start: bool
    # The civs that can have it, None for every civ.
    civs: tuple[int, ...] | None


@dataclass(frozen=True)
class TechRanges:
    base: float
    rows: tuple[TechRow, ...]
    # None for a random or unset civ.
    total: float | None
    at_start_total: float | None


def _row(tech: int) -> dict:
    return command_buttons.catalog_row(tech, TECH)


@game_dataset.cache(maxsize=1)
def _inverted() -> tuple[dict, dict, dict]:
    """({const: [(tech, type, amount)]}, {class: [...]}, {old const: [(tech, new)]}), in tech id order."""
    by_const: dict[int, list] = {}
    by_class: dict[int, list] = {}
    upgrades: dict[int, list] = {}
    for tech, row in sorted(object_catalog.dat_techs().items()):
        for type_, a, b, amount in row.get("range", ()):
            if a >= 0:
                by_const.setdefault(a, []).append((tech, type_, amount))
            elif b >= 0:
                by_class.setdefault(b, []).append((tech, type_, amount))
        for old, new in row.get("range_upgrades", ()):
            upgrades.setdefault(old, []).append((tech, new))
    return by_const, by_class, upgrades


def modifiers(unit_const: int) -> tuple[Change, ...]:
    """Every tech's Change to `unit_const`, in tech id order, upgrades after the tech's own change."""
    by_const, by_class, upgrades = _inverted()
    commands = list(by_const.get(unit_const, ()))
    unit_class = trigger_range.class_of(unit_const)
    if unit_class is not None:
        commands += by_class.get(unit_class, ())
    per_tech: dict[int, dict] = {}
    for tech, type_, amount in commands:
        fields = per_tech.setdefault(tech, {"add": 0.0, "set_to": None, "multiply": 1.0})
        if type_ == _ADD:
            fields["add"] += amount
        elif type_ == _SET:
            fields["set_to"] = float(amount)
        elif type_ == _MULTIPLY:
            fields["multiply"] *= amount
    # Siege Engineers' class +1 and const -1 cancel on the Packed Town Center: no change, no row.
    changes = [change for tech, fields in per_tech.items() if (change := Change(tech, **fields)) != Change(tech)]
    changes += [Change(tech, becomes=new) for tech, new in upgrades.get(unit_const, ())]
    return tuple(sorted(changes, key=lambda change: (change.tech, change.becomes is not None)))


def kind_of(tech: int) -> str:
    """RESEARCHED, or for a tech with no research location COMBO (every civ's) or CIV_BONUS (one civ's)."""
    row = _row(tech)
    if "after" not in row:
        return RESEARCHED
    return COMBO if row.get("civ", -1) == -1 else CIV_BONUS


def _had(tech: int, civ: int | None, overrides: civ_availability.Overrides) -> bool:
    # A tech a trigger only disables is off, as in map_analysis' keep().
    if (tech, TECH) in overrides.disabled and (tech, TECH) not in overrides.enabled:
        return False
    return civ_availability.available(civ, overrides, tech, TECH)


def _available(tech: int, civ: int | None, overrides: civ_availability.Overrides) -> bool:
    if not _had(tech, civ, overrides):
        return False
    if civ is None and civ_availability.civs_of(tech, TECH) == () and (tech, TECH) not in overrides.enabled:
        return False
    return all(_had(req, civ, overrides) for req in _row(tech).get("after", ()))


def _at_start(tech: int, start_age: int | None) -> bool:
    after = _row(tech).get("after")
    if after is None:
        return civ_availability.researched_at_start(start_age, tech)
    return start_age is not None and all(_after_at_start(req, start_age) for req in after)


def _after_at_start(tech: int, start_age: int) -> bool:
    # An age tech is had from the start of that age on.
    if tech in _AGE_TECHS:
        return start_age >= _AGE_TECHS[tech]
    return civ_availability.researched_at_start(start_age, tech)


def total(base: float, changes) -> float:
    """The range after `changes`, upgrades skipped: sets, then adds, then multiplies, at least 0."""
    value = base
    plain = [change for change in changes if change.becomes is None]
    for change in plain:
        if change.set_to is not None:
            value = change.set_to
    value += sum(change.add for change in plain)
    for change in plain:
        value *= change.multiply
    return max(0.0, value)


def tech_ranges(
    unit_const: int,
    base: float,
    *,
    civ: int | None,
    overrides: civ_availability.Overrides = civ_availability.NO_OVERRIDES,
    start_age: int | None = None,
) -> TechRanges:
    rows = tuple(
        TechRow(change, kind_of(change.tech), _at_start(change.tech, start_age), civ_availability.civs_of(change.tech, TECH))
        for change in modifiers(unit_const)
        if _available(change.tech, civ, overrides)
    )
    if civ is None:
        return TechRanges(base, rows, None, None)
    return TechRanges(
        base,
        rows,
        total(base, (row.change for row in rows)),
        total(base, (row.change for row in rows if row.at_start)),
    )


def base_range(unit_const: int) -> float:
    return float(unit_stats(unit_const).get("max_range", 0.0))


def _format(value: float) -> str:
    return trigger_range.format_value(value)


def _change_text(change: Change) -> str:
    parts = []
    if change.set_to is not None:
        parts.append(f"set to {_format(change.set_to)}")
    if change.add or (change.set_to is None and change.multiply == 1.0):
        parts.append(f"{change.add:+g}")
    if change.multiply != 1.0:
        parts.append(f"x{_format(change.multiply)}")
    return ", ".join(parts)


def _names(techs) -> str:
    names = [object_catalog.tech_name(tech) for tech in techs]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _when(row: TechRow) -> str:
    """The clause after a row's name: its age, or what it fires after."""
    tech = row.change.tech
    data = _row(tech)
    if row.kind == RESEARCHED:
        # An age tech's own name says its age ("+8 Feudal Age", not "(Dark Age)").
        age = None if tech in _AGE_TECHS else civ_availability.AGE_NAMES.get(data.get("age"))
        return f" ({age} Age)" if age else ""
    after = data.get("after", ())
    ages = [_AGE_TECHS[req] for req in after if req in _AGE_TECHS]
    others = [req for req in after if req not in _AGE_TECHS]
    clauses = [f"{civ_availability.AGE_NAMES[max(ages)]} Age"] if ages else []
    if others:
        verb = "is" if len(others) == 1 else "are"
        clauses.append(f"once {_names(others)} {verb} researched")
    return f" ({', '.join(clauses)})" if clauses else ""


def _default_civ_name(civ: int) -> str:
    from descape import civ_art, player_fields

    name = player_fields.resolve_civilization_name(civ)
    if name == str(civ):  # the three civs CivilizationOld stops short of
        token = next((token for token, index in civ_art._EXTRA_CIV_INDEX.items() if index == civ), None)
        return token.title() if token else name
    return name


@game_dataset.cache(maxsize=1)
def _every_civ() -> frozenset[int]:
    """Every civ index a catalog `civs` list names: each civ has a unique unit, so this is all of them."""
    rows = [*object_catalog.dat_objects().values(), *object_catalog.dat_techs().values()]
    return frozenset(civ for row in rows for civ in row.get("civs", ()))


def _civs_text(civs: tuple[int, ...], civ_name: Callable[[int], str]) -> str:
    missing = sorted(_every_civ() - set(civs))
    if not missing:
        return ""
    if len(missing) < len(civs):
        return f" [not {', '.join(civ_name(civ) for civ in missing)}]"
    return f" [{', '.join(civ_name(civ) for civ in civs)}]"


def _row_text(row: TechRow, *, list_civs: bool, civ_name: Callable[[int], str]) -> str:
    change, name = row.change, object_catalog.tech_name(row.change.tech)
    if change.becomes is not None:
        new = change.becomes
        text = f"{name}: becomes {object_catalog.display_name(new)}, range {_format(base_range(new))} (not in the total)"
    else:
        label = f"civilization bonus, {name}" if row.kind == CIV_BONUS else name
        text = f"{_change_text(change)} {label}{_when(row)}"
    if list_civs and row.civs is not None:
        text += _civs_text(row.civs, civ_name)
    if row.at_start:
        text += " (researched at start)"
    return text


def describe(
    result: TechRanges, *, triggers: object = None, civ_name: Callable[[int], str] = _default_civ_name
) -> tuple[str, str]:
    """(Inspector line, tooltip); empty strings hide the line. `triggers` is
    None once the triggers are read, else trigger_range.UNREAD or UNREADABLE."""
    if not result.rows:
        return "", ""
    if result.total is None:
        line = f"{LINE_PREFIX}: depends on civilization"
    elif all(row.change.becomes is not None for row in result.rows):
        line = f"{LINE_PREFIX}: see tooltip"
    else:
        line = f"{LINE_PREFIX}: up to {_format(result.total)}"
        start = result.at_start_total
        if start is not None and start != result.base:
            line += " (all at start)" if start == result.total else f" ({_format(start)} at start)"
    rows = [_row_text(row, list_civs=result.total is None, civ_name=civ_name) for row in result.rows]
    caveats = [RANDOM_CIV] if result.total is None else []
    if triggers is trigger_range.UNREAD:
        caveats.append(TRIGGERS_UNREAD)
    elif triggers is trigger_range.UNREADABLE:
        caveats.append(TRIGGERS_UNREADABLE)
    caveats.append(NOT_IN_TOTAL)
    return line, "\n".join([f"Base range {_format(result.base)}", *rows, *caveats])
