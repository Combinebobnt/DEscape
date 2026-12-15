"""Whether a unit's graphic variant may be cycled, and the arithmetic of doing it.

A tree's `rotation` is not an angle but a graphic-variant index: oak (349) has
42 variants, pine (350) 27. This is the edit-path counterpart to
unit_rotation.py (angles) and gate_orientation.py (gate orientation consts),
with the same shape: a small Qt-free module, so the default test tier covers it.

Measured over the 20-file examples/ corpus (2026-09-11 plan,
tools/scan_variant_cycling.py re-derives it): every one of 132,118 placements on
a cyclable const stores an exact literal integer, never the `k*2pi/n` radian
form walls use. So writes are always a plain literal integer.

The frame follows the variant only on .dat type 10 (frame_follows_variant()):
the AoE2:DE editor's save sets a type 10 placement's frame to its rotation,
and leaves types 20, 30 and 80 as written.

Walls, cliffs and gates are excluded BY CONST SET, not by `unit.class_`: a
wall's or cliff's stored index is a shape that has to agree with its
neighbours, not a free pick, and a gate's orientation lives in its const.
The game re-derives a wall's index from its neighbours, but it keeps a
written cliff frame as it is (checked in-game: a deliberately wrong frame
survived the AoE2:DE editor's open and save), so a cycled cliff would stay
wrong in the game too. Class 27 is 39 consts of which only 9 are walls
(counting Aqueduct, 231, since GH #110; 8 in Return of Rome), so a class
exclusion would also drop Mole (2421).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from descape import game_dataset, games, gate_orientation, unit_kind, unit_rotation, unit_sprites

_GRAPHIC_MAP_PATH = Path(__file__).resolve().parent / "unit_graphic_map.json"

# AoE2: type 10 stores frame == rotation on all 137,186 corpus placements; type 80 stores 0, and
# types 20 and 30 unrelated frames. Not measured for Return of Rome (no editor save, its corpus not
# checked for it), so set_variant() and placement keep its frames.
_FRAME_FOLLOWS_TYPES = games.PerGame(
    "unit_variant: the .dat types whose stored frame equals a variant's rotation",
    # aoe1, aoc and hd: not measured, no game's editor saves were read for them; view-only.
    {"aoe2": frozenset({10}), "ror": frozenset(), "aoe1": frozenset(), "aoc": frozenset(), "hd": frozenset()},
)


@game_dataset.cache(maxsize=1)
def excluded_consts() -> frozenset[int]:
    """Walls, cliffs and every gate: variant-indexed, but not the user's to cycle.

    A function rather than a module constant because the gate half reads two
    JSON tables, the same reason unit_sprites.wall_connector_consts() is one.
    """
    gates = frozenset(const for group in gate_orientation.groups().values() for const in group)
    return unit_sprites.rotation_variant_const_set() | unit_sprites.cliff_const_set() | gates


@game_dataset.cache(maxsize=1)
def _variant_counts() -> dict[int, int]:
    """unit_const -> the committed `variant_count` (.sld frames // frame_count)."""
    data = json.loads(game_dataset.table_path(_GRAPHIC_MAP_PATH).read_text())["graphics"]
    return {int(const): int(entry["variant_count"]) for const, entry in data.items() if "variant_count" in entry}


def variant_count_for(unit_const: int) -> int:
    """How many graphic variants this const's file really holds.

    Falls back to angle_count where the .sld was missing at generation time,
    mirroring unit_rotation.angle_count_for(). Render keeps reading the file
    itself (unit_sprites.sld_frame_count()); this is only the install-free
    modulus the edit path needs.
    """
    return _variant_counts().get(unit_const, unit_rotation.angle_count_for(unit_const))


def is_cyclable(unit_const: int) -> bool:
    """The write-path predicate for Cycle Variant."""
    return (
        unit_rotation.semantics_for(unit_const) == unit_rotation.VARIANT
        and unit_const not in excluded_consts()
        and variant_count_for(unit_const) >= 2
    )


def frame_follows_variant(unit_const: int) -> bool:
    """Whether a variant written to this const's `rotation` also goes to its
    `initial_animation_frame`, as the game stores it: a cyclable const of a
    _FRAME_FOLLOWS_TYPES .dat type. Other cyclable consts keep their frame."""
    return is_cyclable(unit_const) and unit_kind.dat_type(unit_const) in _FRAME_FOLLOWS_TYPES.active()


def is_rotation_editable(unit_const: int) -> bool:
    """Whether this const alone admits the Rotation field (GH #123): a real
    facing via set_rotation(), or a variant via set_variant().

    False for a gate, whose orientation lives in its const. Rotate still turns
    gates in any selection, via set_unit_const(), and the field edits them only
    when every selected unit is a gate: rotation_field_mode()'s "gate" mode
    (GH #61) decides that, not this predicate.
    """
    return unit_rotation.rotation_is_angle(unit_const) or is_cyclable(unit_const)


def rotation_field_mode(unit_consts) -> str | None:
    """What a typed Rotation means for this selection: "facing" if any member
    is ANGLE, else "variant" if any is cyclable, else "gate" if every member
    is a gate (GH #61: an orientation index, written via set_unit_const()),
    else None. A gate in a mixed selection is skipped, as before.

    The panel and ViewerWindow._on_unit_field_changed both ask this of the same
    selection, so they cannot disagree about a typed value.
    """
    consts = list(unit_consts)
    if any(unit_rotation.rotation_is_angle(const) for const in consts):
        return "facing"
    if any(is_cyclable(const) for const in consts):
        return "variant"
    if consts and all(gate_orientation.is_gate(const) for const in consts):
        return "gate"
    return None


def variant_scale(unit_consts) -> int:
    """The fewest variants any cyclable member has, so a typed variant is in
    range for every one of them (an oak+pine group edits 0..26)."""
    return min(variant_count_for(const) for const in unit_consts if is_cyclable(const))


def variant_of(rotation: float, angle_count: int, variant_count: int) -> int:
    """The currently selected variant. Delegates so there stays exactly one reader."""
    return unit_sprites.variant_index(rotation, angle_count, variant_count)


def cycle_step(rotation: float, angle_count: int, variant_count: int, steps: int) -> float:
    """The variant `steps` along from the current one, as a literal integer."""
    if variant_count <= 1:
        raise ValueError(f"variant_count must be > 1 to cycle, got {variant_count}")
    return float((variant_of(rotation, angle_count, variant_count) + steps) % variant_count)


def random_variant(rotation: float, angle_count: int, variant_count: int, rng: random.Random) -> float:
    """A uniformly random variant other than the current one, so a press always changes something."""
    if variant_count <= 1:
        raise ValueError(f"variant_count must be > 1 to randomize, got {variant_count}")
    current = variant_of(rotation, angle_count, variant_count)
    pick = rng.randrange(variant_count - 1)
    return float(pick + 1 if pick >= current else pick)
