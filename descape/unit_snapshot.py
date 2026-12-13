"""Unit undo snapshot types: the per-unit state tuple and the whole-list and
field-delta snapshot records UnitEditModel captures and restores. Split out
of unit_model.py (TASK-031.23), which re-exports every name here."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import compress, islice
from operator import is_, is_not

from AoE2ScenarioParser.exceptions.asp_exceptions import UnsupportedAttributeError
from AoE2ScenarioParser.objects.data_objects.unit import Unit

from descape.edit_history import UnitDiffRecord

# The only fields any in-place operation mutates -- add/remove/reassign move
# whole Unit objects between/within lists rather than editing fields, so
# PlayerListSnapshot's `units` list (membership + order, by identity) already
# covers them. Unit carries no nested mutable graph (unlike Trigger), so a
# plain value tuple restored by field assignment is enough -- no deepcopy
# budget to worry about the way TriggerSnapshot's `states` has.
#
# `rotation` is in here because set_rotation() edits it in place, and
# `unit_const` because set_unit_const() does. Leaving either out would make
# undo restore the BYTES (the blob comes back) while the live Unit object
# stayed rotated or stayed cycled, so the inspector and the render would
# disagree with what saving would actually write.
#
# `garrisoned_in_id` is in here for the same reason since GH #115:
# set_garrisoned_in() writes it in place, and `initial_animation_frame` since
# GH #144: replace_type() writes it together with rotation.
#
# `status` and `capture_flag` since GH #186: set_status() and
# set_capture_flag() write them in place. The capture flag is None where the
# file has none (before 1.59), and a None is never assigned back: the link is
# poisoned there, so assigning even -1 raises.
#
# `caption_string` since GH #283: set_caption() writes it in place. None where
# the file has none (before 1.55) or the read raised, never assigned back, as
# the capture flag.
UnitState = tuple[float, float, float, float, int, int, int, int, int | None, str | None]
UNIT_STATE_FIELDS = (
    "x",
    "y",
    "z",
    "rotation",
    "unit_const",
    "garrisoned_in_id",
    "initial_animation_frame",
    "status",
    "capture_flag",
    "caption_string",
)


def _capture_flag_or_none(unit: Unit) -> int | None:
    """`unit.capture_flag` raw, or None where the link is unsupported (it
    raises) or the attribute is absent (a pre-1.59 unit after a depoison()).
    Not capture_flag_of(): its -1 for "none" cannot be assigned back."""
    try:
        return unit.capture_flag
    except (UnsupportedAttributeError, AttributeError):
        return None


def _caption_or_none(unit: Unit) -> str | None:
    """`unit.caption_string`, or None where the link is unsupported or the
    attribute is absent. Never find_objects' "": undo would assign it over a
    real caption after another document poisoned Unit."""
    try:
        return unit.caption_string
    except (UnsupportedAttributeError, AttributeError):
        return None


def unit_state(unit: Unit, capture_flag: bool = True, caption: bool = True) -> UnitState:
    """`capture_flag=False` (`caption=False`) skips that read, for a file known
    to have none: the poisoned link would raise and be caught once per unit."""
    return (
        unit.x,
        unit.y,
        unit.z,
        unit.rotation,
        unit.unit_const,
        unit.garrisoned_in_id,
        unit.initial_animation_frame,
        unit.status,
        _capture_flag_or_none(unit) if capture_flag else None,
        _caption_or_none(unit) if caption else None,
    )


def _set_unit_state(unit: Unit, state: UnitState) -> None:
    (
        unit.x,
        unit.y,
        unit.z,
        unit.rotation,
        unit.unit_const,
        unit.garrisoned_in_id,
        unit.initial_animation_frame,
        unit.status,
        capture_flag,
        caption,
    ) = state
    if capture_flag is not None:
        unit.capture_flag = capture_flag
    if caption is not None:
        unit.caption_string = caption


@dataclass
class PlayerListSnapshot:
    """One player's unit list, membership/order/field-state, captured whole.

    Whole-list rather than a positional delta, on purpose: it is what makes
    reassign's undo restore the unit to its *exact* original index rather
    than merely its original owner (the insertion-position rule -- see
    UnitEditModel.reassign's docstring), and unlike triggers there is no
    O(bytes) cost to worry about capturing more than strictly needed, since
    a UnitState is four floats, five small ints (const, garrison link,
    animation frame, status, capture flag) and the caption string.

    Tuples, never lists (TASK-031.18): every later full gc walks a list's
    items, but `blobs` (bytes or None) and `states` (tuples of atoms) are
    untracked after a collection or two, so 500 records cost no walk.
    `units` stays tracked. Each tuple is shared with the previous capture
    while its list did not change, and `states` entries are shared with the
    model's `_states` and other captures (UnitEditModel._capture()), so all
    three must stay immutable tuples.
    """

    units: tuple = ()
    blobs: tuple = ()
    states: tuple = ()


@dataclass
class UnitSnapshot:
    """One side of a unit undo record. `players` holds only the player
    indices the edit actually touched -- 1 for move/add/remove, 2 for
    reassign. A press that declares all 9 (Convert, Erase) is pruned to
    those at commit (edit_history.drop_unchanged_players())."""

    players: dict[int, PlayerListSnapshot] = field(default_factory=dict)
    next_unit_id: int = 0
    dirty: bool = False


@dataclass
class UnitFieldRecord:
    """One unit's state inside a fields_only delta snapshot (Batch D's D6).

    `player`/`index` are the unit's position in `_tracked`/`_blobs` at
    capture time -- stable for the snapshot's whole lifetime, since the
    membership-mutator guard on add/remove/reassign refuses to run inside a
    fields_only edit. `state`/`blob` are unit_state(unit) and the unit's blob
    slot, either just-before the first field write (the `before` half) or
    just-after commit (the `after` half)."""

    player: int
    index: int
    unit: Unit
    state: UnitState
    blob: bytes | None


@dataclass
class UnitFieldSnapshot:
    """One side of a fields_only delta undo record -- O(units actually
    touched) rather than UnitSnapshot's O(whole player list), for
    set_position/set_rotation/set_unit_const/replace_type/set_status/
    set_capture_flag/set_wall_variant edits (Move/Nudge/Rotate/Set field/
    gate orientation/Unit State/Capture Flag, and a move's or a Selection
    transform's wall shapes). `entries` is keyed by id(unit), filled lazily
    on each unit's first field write so N field writes to the same unit
    still cost one entry."""

    entries: dict[int, UnitFieldRecord] = field(default_factory=dict)
    dirty: bool = False


def restore_window(live: Sequence, target: Sequence) -> tuple[int, int, int]:
    """(lo, live_hi, target_hi): `live[:lo]` and `target[:lo]` hold the same
    objects by identity, as do `live[live_hi:]` and `target[target_hi:]`, with
    lo <= live_hi and lo <= target_hi. The window restore() rewrites."""
    lo = 0
    for same in map(is_, live, target):
        if not same:
            break
        lo += 1
    live_hi, target_hi = len(live), len(target)
    while live_hi > lo and target_hi > lo and live[live_hi - 1] is target[target_hi - 1]:
        live_hi -= 1
        target_hi -= 1
    return lo, live_hi, target_hi


def changed_outside(live: Sequence, target: Sequence, window: tuple[int, int, int]) -> list[tuple[int, int]]:
    """(live index, target index) of each state outside `window` (restore_window()'s
    answer over the unit lists) whose tuple is not the target's own object.
    Identity, never ==: an equal but distinct tuple (-0.0 vs 0.0) is written."""
    lo, live_hi, target_hi = window
    shift = target_hi - live_hi
    out = [(i, i) for i in compress(range(lo), map(is_not, live, target))]
    suffix = map(is_not, islice(live, live_hi, None), islice(target, target_hi, None))
    out.extend((i, i + shift) for i in compress(range(live_hi, len(live)), suffix))
    return out


def merged_field_record(older: UnitDiffRecord, newer: UnitDiffRecord) -> UnitDiffRecord:
    """One fields_only record covering two consecutive ones: the first state
    each unit was seen in, and the last, with `newer`'s label. A unit only one
    of them touched keeps that side's entries on both sides, and key order
    matches, so a compass drag whose spokes each turn a different subset of a
    group folds into one undo step (TASK-548)."""
    before = dict(older.before.entries)
    for key, entry in newer.before.entries.items():
        before.setdefault(key, entry)
    after = older.after.entries | newer.after.entries
    return UnitDiffRecord(
        newer.label, UnitFieldSnapshot(before, older.before.dirty), UnitFieldSnapshot(after, newer.after.dirty)
    )
