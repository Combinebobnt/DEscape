"""Undo/redo for terrain-tile, trigger, map-option, unit and Messages edits
(v2's, phase 4b's, the Map Options panel's, phase 3.5a's, and Messages
mode's write paths).

Deliberately Qt-free *and* library-free -- this is the single choke point every
terrain/elevation edit tool goes through, and keeping it importable
without a running QApplication is what makes it possible to test the undo/redo
invariants headlessly (see tests/test_write_path.py's test_history_invariants,
and tests/test_edit_history.py for the fake-tile unit-level invariants).
Trigger and unit records hold opaque snapshot objects and hand them straight
back to TriggerEditModel.restore()/UnitEditModel.restore(); no
AoE2ScenarioParser type is named here at runtime, only under TYPE_CHECKING.

One history, not two. It is the sole source of truth for is_dirty,
mark_saved(), can_undo/can_redo and viewer_file.py's _confirm_discard_changes, so a
second instance for triggers, units, or Messages would leave the document
closable without a save prompt. The contract that keeps this true: **any
mutation that sets trigger, map-option, unit, or Messages model dirtiness
must push a record here** (see tests/test_trigger_undo.py,
tests/test_options_undo.py, tests/test_units_undo.py, and
tests/test_messages_undo.py). The converse holds too: a view-only record
(RulerDiffRecord, GH #108) is undoable but never makes is_dirty true.

The core rule this module exists to enforce: nothing may mutate a TerrainTile's
terrain_id/elevation/layer except through this module's begin_stroke/
commit_stroke pair (or their apply() convenience wrapper). A tool that writes
to a tile directly produces an edit that's silently un-undoable and leaves the
on-screen render stale -- both invisible until a user hits Ctrl+Z.

Two entry points, for two callers:
- apply(label, tiles, mutate_fn) -- one-shot: snapshot, run mutate_fn(), diff,
  record. Used by tests and any non-interactive caller.
- begin_stroke()/stroke_new_dirty()/commit_stroke() -- split apart so
  viewer.py's drag-painting can apply a brush per mouse event *live*
  (asking stroke_new_dirty() which of the tiles it wrote need re-rendering)
  while still recording the whole drag as a single undo step at release. apply() is implemented on top of these three.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:  # keeps this module library-free at runtime -- see docstring
    from descape.messages_model import MessagesEditModel
    from descape.options_model import OptionsEditModel
    from descape.trigger_model import TriggerEditModel, TriggerSnapshot
    from descape.unit_model import UnitEditModel, UnitFieldSnapshot, UnitSnapshot

# Proportional to tiles actually changed, not map size, so ordinary edits stay
# small -- but MapManager.set_elevation's propagation can touch a large region
# from one click, so an explicit cap keeps a long editing session bounded.
# An *extensive* buffer is called for ("enough history that undoing all
# the way back is realistic"), hence hundreds of operations, not tens.
DEFAULT_MAX_RECORDS = 500

# (terrain_id, elevation, layer) -- the three writable TerrainTile fields.
TileState = tuple[int, int, int]


def tile_state(tile) -> TileState:
    return (tile.terrain_id, tile.elevation, tile.layer)


class HistoryMoveFailed(RuntimeError):
    """A record's own undo()/redo() raised partway through undo(), redo() or
    jump_to() (TASK-364). Nothing rolls back: the move stops at the failed
    record, the cursor names the last record that finished, and the caller
    refreshes from `kinds`/`touched`, which cover the finished records plus
    the failed one (it may be half-applied). `done` of `total` records
    finished. The original exception is `__cause__`. A refusal before
    anything moves (require_target(), a bad target) is never this type."""

    def __init__(self, message: str, kinds: frozenset[str], touched: list[int], done: int, total: int):
        super().__init__(message)
        self.kinds = kinds
        self.touched = touched
        self.done = done
        self.total = total


@dataclass
class DiffRecord:
    """One undo step, in whichever domain the subclass covers.

    Records own their own restore logic rather than EditHistory switching on
    them, which is what lets EditHistory stay a plain cursor-mover and keeps
    this module free of both Qt and AoE2ScenarioParser.

    `kind` is the discriminator viewer.py branches on via peek_undo()/
    peek_redo() -- it has to decide whether a repaint or a trigger-panel
    refresh is called for *before* the cursor moves.
    """

    label: str
    kind: ClassVar[str] = "base"
    # True for a record that changes only the view, never the file; is_dirty skips it.
    view_only: ClassVar[bool] = False
    # The macro steps that made this record (macro_provenance.py); set per instance, never read here.
    provenance: ClassVar[object] = None

    def kinds(self) -> frozenset[str]:
        """Every domain this record touches -- a single-domain record just
        wraps its own `kind`; CompositeDiffRecord unions its children's. Lets
        viewer.py branch with `"unit" in record.kinds()` instead of
        `record.kind == "unit"`, so a composite record (phase 2.8's one-undo-
        step paste) triggers the same post-move refreshes a plain record of
        that domain would."""
        return frozenset({self.kind})

    def touched_indices(self) -> list[int]:
        """Tile indices this record changed. Empty for domains that touch no
        tiles -- viewer_render.py's _apply_dirty() no-ops on an empty list."""
        return []

    def require_target(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> None:
        """Raises if this record cannot be applied against what the caller
        passed. Called before the cursor moves, so a refused undo leaves the
        history exactly where it was rather than silently desynced."""

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        raise NotImplementedError

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        raise NotImplementedError


@dataclass
class TileDiffRecord(DiffRecord):
    """Everything one brush stroke (or other atomic tile edit) changed.
    changes is a tuple of (tile_index, old_state, new_state) -- only tiles that
    actually changed, not the whole map. A tuple of int tuples is untracked
    after a few collections, so a long history costs later full gc walks
    nothing (TASK-031.18); a list would be walked every time."""

    changes: tuple[tuple[int, TileState, TileState], ...]
    kind: ClassVar[str] = "tile"

    def __post_init__(self) -> None:
        self.changes = tuple(self.changes)

    def touched_indices(self) -> list[int]:
        return [i for i, _old, _new in self.changes]

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        for i, old, _new in self.changes:
            tiles[i].terrain_id, tiles[i].elevation, tiles[i].layer = old
        return self.touched_indices()

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        for i, _old, new in self.changes:
            tiles[i].terrain_id, tiles[i].elevation, tiles[i].layer = new
        return self.touched_indices()


@dataclass
class TriggerDiffRecord(DiffRecord):
    """One trigger edit, as a pair of TriggerEditModel snapshots.

    Byte snapshots of the Triggers section were the original design and cannot
    work: bytes restore neither the live object graph the trigger panel reads
    from nor the blob dirty state a save branches on, so an undone edit would
    save through the re-serializing branch and stop being byte-identical.

    `touched` is trigger indices for the panel refresh, deliberately *not*
    returned from undo()/redo() -- those always return tile indices, so that
    viewer_render.py's existing _apply_dirty() pipe and the five other callers that
    read the return value as a plain tile-index list keep working unchanged.
    """

    before: TriggerSnapshot
    after: TriggerSnapshot
    touched: list[int] = field(default_factory=list)
    kind: ClassVar[str] = "trigger"

    def require_target(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> None:
        if triggers is None:
            raise RuntimeError(
                f"Undo record {self.label!r} is a trigger edit, but no TriggerEditModel "
                f"was passed: refusing to move the cursor past an edit that cannot be "
                f"restored"
            )

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        triggers.restore(self.before)
        return []

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        triggers.restore(self.after)
        return []


@dataclass
class OptionsDiffRecord(DiffRecord):
    """One map-option scalar (or, for tribe_name and script_name, string) edit, as the raw
    before/after values of one field.

    Values rather than a snapshot, unlike TriggerDiffRecord: an option field is
    one fixed-width value with no object graph behind it, and
    OptionsEditModel.set_value() is idempotent, so replaying the "before" value
    is a complete restore.

    The tuple form is a per-player disable list (descape/disables_fields.py),
    the one value here whose write is a region splice rather than a byte
    patch. It needs no record class of its own for exactly the reason above:
    set_value() is idempotent there too, so replaying the "before" tuple is a
    complete restore. A whole Disabled Objects dialog session is several of
    these wrapped in one CompositeDiffRecord, so it costs one Ctrl+Z.

    Covers only the byte-patched scalars and those lists. The trigger
    execution-order row looks identical in the panel but is *not* one of these -- it lives inside the
    Triggers region and rides on TriggerEditModel, so its record is a
    TriggerDiffRecord. That is also what makes it restore together with
    trigger_display_order, which item 2's execution-order invariant couples it
    to.
    """

    field_id: str
    before: int | str | tuple[int, ...]
    after: int | str | tuple[int, ...]
    kind: ClassVar[str] = "options"

    def require_target(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> None:
        if options is None:
            raise RuntimeError(
                f"Undo record {self.label!r} is a map-option edit, but no OptionsEditModel "
                f"was passed: refusing to move the cursor past an edit that cannot be "
                f"restored"
            )

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        options.set_value(self.field_id, self.before)
        return []

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        options.set_value(self.field_id, self.after)
        return []


@dataclass
class UnitDiffRecord(DiffRecord):
    """One unit edit (place/remove/move/reassign), as a pair of
    UnitEditModel snapshots -- same shape as TriggerDiffRecord, for the same
    reason: a byte-snapshot record cannot restore the live object graph the
    model reads from or the blob dirty state a save branches on."""

    before: UnitSnapshot | UnitFieldSnapshot
    after: UnitSnapshot | UnitFieldSnapshot
    kind: ClassVar[str] = "unit"

    @property
    def unit_field_entries(self) -> list[tuple[int, int, object]] | None:
        """(player, index, unit) for every unit a fields_only record touched
        (Batch D's D6), in capture order -- None for a whole-list record.
        player/index are stable across `before` and `after` alike, since a
        fields_only edit never reorders any list, so either snapshot answers
        this the same way.

        Duck-typed on `.entries` rather than an isinstance check against
        UnitFieldSnapshot, keeping this module's own "no library/model type
        named at runtime" invariant (see module docstring) intact -- the
        type only needs naming under TYPE_CHECKING, for the signature above.
        """
        entries = getattr(self.before, "entries", None)
        if entries is None:
            return None
        return [(e.player, e.index, e.unit) for e in entries.values()]

    def require_target(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> None:
        if units is None:
            raise RuntimeError(
                f"Undo record {self.label!r} is a unit edit, but no UnitEditModel "
                f"was passed: refusing to move the cursor past an edit that cannot be "
                f"restored"
            )

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        units.restore(self.before)
        return []

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        units.restore(self.after)
        return []


@dataclass
class MessagesDiffRecord(DiffRecord):
    """One Messages mode field edit (a text field or a string-table id), as
    the raw before/after values of one field -- modelled directly on
    OptionsDiffRecord: MessagesEditModel.set_value() is idempotent, so
    replaying "before" is a complete restore, and there is no object graph
    to snapshot the way trigger/unit edits need.

    `before`/`after` are `str | int` since one record type covers both the
    text fields and their string-table id counterparts (field ids
    "instructions".."scouts" vs. "instructions_id".."scouts_id" -- see
    descape/messages_model.py).
    """

    field_id: str
    before: str | int
    after: str | int
    kind: ClassVar[str] = "messages"

    def require_target(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> None:
        if messages is None:
            raise RuntimeError(
                f"Undo record {self.label!r} is a Messages mode edit, but no MessagesEditModel "
                f"was passed: refusing to move the cursor past an edit that cannot be "
                f"restored"
            )

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        messages.set_value(self.field_id, self.before)
        return []

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        messages.set_value(self.field_id, self.after)
        return []


@dataclass
class RulerDiffRecord(DiffRecord):
    """GH #108: one pinned-ruler add, remove or Clear rulers. View-only, so
    undoing or redoing it never marks the scenario modified.

    A delta against the live set, not a snapshot of it, so rulers drawn
    unrecorded meanwhile (redo pending) survive it. `added`/`removed` hold
    (index, measurement) pairs; Clear rulers carries every removed one.
    `apply(remove, insert)` is the view's setter (MapView.apply_ruler_delta),
    which keeps this module Qt-free. Its rules (ruler.PinnedRulers.apply_delta):
    match by identity, skip a removal already gone and an insert already
    there, clamp an insert index to the live set's length."""

    added: tuple
    removed: tuple
    apply: Callable[[tuple, tuple], None]
    kind: ClassVar[str] = "ruler"
    view_only: ClassVar[bool] = True

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        self.apply(tuple(m for _i, m in self.added), self.removed)
        return []

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        self.apply(tuple(m for _i, m in self.removed), self.added)
        return []


@dataclass
class CompositeDiffRecord(DiffRecord):
    """Several records committed by one user gesture, undone/redone as one --
    phase 2.8's region paste, which can touch terrain+elevation (one
    TileDiffRecord) and units (one UnitDiffRecord) in a single Ctrl+V and
    must not cost two Ctrl+Z presses for it.

    require_target() delegates to every child before undo()/redo() moves
    anything, so a composite with (say) a unit child and no UnitEditModel
    raises with the cursor untouched rather than partially undoing.
    """

    children: list[DiffRecord]
    kind: ClassVar[str] = "composite"

    def kinds(self) -> frozenset[str]:
        return frozenset().union(*(c.kinds() for c in self.children))

    def touched_indices(self) -> list[int]:
        indices: list[int] = []
        for c in self.children:
            indices.extend(c.touched_indices())
        return indices

    def require_target(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> None:
        for c in self.children:
            c.require_target(tiles, triggers, options, units, messages)

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        indices: list[int] = []
        for c in reversed(self.children):
            indices.extend(c.undo(tiles, triggers, options, units, messages))
        return indices

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        indices: list[int] = []
        for c in self.children:
            indices.extend(c.redo(tiles, triggers, options, units, messages))
        return indices


def _flat_children(record: DiffRecord) -> list[DiffRecord]:
    if isinstance(record, CompositeDiffRecord):
        return [leaf for child in record.children for leaf in _flat_children(child)]
    return [record]


def elevation_only_indices(records: Iterable[DiffRecord]) -> set[int]:
    """Tile indices whose every TileDiffRecord entry across `records` keeps
    terrain_id and layer, changing elevation alone. A tile any entry paints
    is excluded, and non-tile leaves contribute nothing."""
    elevation_only: set[int] = set()
    painted: set[int] = set()
    for record in records:
        for leaf in _flat_children(record):
            if not isinstance(leaf, TileDiffRecord):
                continue
            for i, old, new in leaf.changes:
                if old[0] == new[0] and old[2] == new[2]:
                    elevation_only.add(i)
                else:
                    painted.add(i)
    return elevation_only - painted


def same_items(a: Sequence, b: Sequence) -> bool:
    """Same length and the same object at every index, by identity: Unit's
    value equality would let a distinct but equal unit answer for another."""
    return len(a) == len(b) and all(map(operator.is_, a, b))


def drop_unchanged_players(before: UnitSnapshot, after: UnitSnapshot) -> None:
    """Removes from both sides every player the edit left as it was: the same
    units in order, the same blob slots, equal states (TASK-031.18). Convert
    and Erase capture all nine players because the touched set is unknown at
    press. Restoring an unchanged player writes what is already there, so a
    pruned record restores the same document. Duck-typed, so it lives here
    beside compose_from_base() without naming a model type at runtime."""
    for player in list(before.players):
        then, now = before.players[player], after.players[player]
        if same_items(then.units, now.units) and same_items(then.blobs, now.blobs) and then.states == now.states:
            del before.players[player]
            del after.players[player]


def paste_leaves(record: DiffRecord | None) -> tuple[TileDiffRecord | None, UnitDiffRecord | None]:
    """(tile leaf, unit leaf) of a paste-shaped record, either None: at most
    one of each, and the unit leaf a whole-list snapshot. Anything else raises
    ValueError, so a caller can refuse before writing (TASK-748)."""
    if record is None:
        return None, None
    tile = unit = None
    for leaf in _flat_children(record):
        if isinstance(leaf, TileDiffRecord) and tile is None:
            tile = leaf
        elif isinstance(leaf, UnitDiffRecord) and unit is None:
            if getattr(leaf.before, "entries", None) is not None:
                raise ValueError(f"{record.label!r} holds a fields_only unit snapshot, which cannot compose")
            unit = leaf
        else:
            raise ValueError(f"{record.label!r} is not paste-shaped: one tile and one unit leaf at most")
    return tile, unit


def _compose_tiles(a: TileDiffRecord | None, b: TileDiffRecord | None, label: str) -> TileDiffRecord | None:
    a_map = {} if a is None else {i: (old, new) for i, old, new in a.changes}
    b_map = {} if b is None else {i: (old, new) for i, old, new in b.changes}
    changes = []
    for i in sorted(a_map.keys() | b_map.keys()):
        if i in a_map and i in b_map and a_map[i][0] != b_map[i][0]:
            raise ValueError(f"tile {i} has two different base states: the records do not share a base")
        old = a_map[i][1] if i in a_map else b_map[i][0]
        new = b_map[i][1] if i in b_map else a_map[i][0]
        if old != new:
            changes.append((i, old, new))
    return TileDiffRecord(label, changes) if changes else None


def _compose_units(a: UnitDiffRecord | None, b: UnitDiffRecord | None, label: str) -> UnitDiffRecord | None:
    if a is None and b is None:
        return None
    players = (set() if a is None else set(a.after.players)) | (set() if b is None else set(b.after.players))
    before_players = {
        p: a.after.players[p] if a is not None and p in a.after.players else b.before.players[p] for p in sorted(players)
    }
    after_players = {
        p: b.after.players[p] if b is not None and p in b.after.players else a.before.players[p] for p in sorted(players)
    }
    # replace() keeps the snapshot type without naming it, and fresh dicts, since the prune below mutates them.
    before = dataclasses.replace(a.after if a is not None else b.before, players=before_players)
    after = dataclasses.replace(b.after if b is not None else a.before, players=after_players)
    drop_unchanged_players(before, after)
    if not before.players and (before.next_unit_id, before.dirty) == (after.next_unit_id, after.dirty):
        return None
    return UnitDiffRecord(label, before, after)


def compose_from_base(a: DiffRecord | None, b: DiffRecord | None, label: str) -> DiffRecord | None:
    """A record taking the document from after(`a`) to after(`b`), where `a`
    and `b` were both recorded from the same starting state (a paste and its
    re-paste, TASK-748), or None when the two land the same. Plain record
    types, never an inverse wrapper: the viewer's refreshes branch on them.
    Paste-shaped records only (paste_leaves()); tiles before units, as paste
    builds them."""
    a_tile, a_unit = paste_leaves(a)
    b_tile, b_unit = paste_leaves(b)
    leaves = [
        leaf
        for leaf in (_compose_tiles(a_tile, b_tile, label), _compose_units(a_unit, b_unit, label))
        if leaf is not None
    ]
    if not leaves:
        return None
    if len(leaves) == 1:
        return leaves[0]
    return CompositeDiffRecord(label, leaves)


class EditHistory:
    """A cursor into a list of DiffRecords, not a pop-stack -- undo/redo move
    the cursor rather than destroying data, which is what made "jump to
    history entry N" (GH #30's History window, jump_to() below) a matter of
    replaying records between the current cursor and N, instead of a redesign.
    """

    def __init__(self, max_records: int = DEFAULT_MAX_RECORDS):
        self.max_records = max_records
        self.records: list[DiffRecord] = []
        self.cursor = 0
        # Fired after every mutation of this object (push, undo, redo, jump,
        # reset, mark_saved) so the History window can repaint without the
        # ~30 viewer push sites growing a hand-added refresh call each. Stays
        # a plain attribute rather than a Qt signal -- this module is
        # deliberately Qt-free (see the module docstring).
        self.on_change: Callable[[], None] | None = None
        # Cursor position at the last successful save. None means "the saved
        # state has fallen off the front of a capped history" -- see apply()
        # -- i.e. no cursor position can currently reconstruct it, so treat
        # the file as dirty regardless of cursor until the next save.
        self.saved_at_cursor: int | None = 0
        # One never-reused serial per record, in lockstep with `records`, so
        # content_key can name a record without holding a reference to it.
        self._serials: list[int] = []
        self._last_serial = 0
        # content_key's answer when no file-changing record lies below the
        # cursor. Replaced on reset and when the cap evicts a file-changing record.
        self._origin = self._new_serial()
        # Set only between begin_stroke() and commit_stroke()/abort_stroke().
        # A list over every tile, or a dict over a scoped stroke's captured indices.
        self._stroke_before: list[TileState] | dict[int, TileState] | None = None

    def reset(self) -> None:
        """Back to a freshly-loaded, clean state -- called by load_scenario()
        and close_scenario() so history never leaks across files."""
        self.records.clear()
        self._serials.clear()
        self.cursor = 0
        self.saved_at_cursor = 0
        self._origin = self._new_serial()
        self._stroke_before = None
        self._notify()

    def _new_serial(self) -> int:
        self._last_serial += 1
        return self._last_serial

    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change()

    @property
    def can_undo(self) -> bool:
        return self.cursor > 0

    @property
    def can_redo(self) -> bool:
        return self.cursor < len(self.records)

    @property
    def is_dirty(self) -> bool:
        """True when a file-changing record lies between the save point and
        the cursor. View-only records (rulers) never count."""
        saved = self.saved_at_cursor
        if saved is None:
            return True
        low, high = sorted((saved, self.cursor))
        return any(not record.view_only for record in self.records[low:high])

    @property
    def redo_has_file_edits(self) -> bool:
        """True when a file-changing record lies ahead of the cursor, i.e. a
        push would discard the redo of a real edit. View-only redo doesn't count."""
        return any(not record.view_only for record in self.records[self.cursor :])

    @property
    def content_key(self) -> int:
        """Identifies the document content at the cursor, ignoring view-only
        records: the serial of the nearest file-changing record below it.
        Compare with `==`; autosave uses it to skip a ruler-only cursor move.
        A serial is never reused, so a key held across a truncation or an
        eviction never matches again, and holding it pins no record."""
        for i in range(self.cursor - 1, -1, -1):
            if not self.records[i].view_only:
                return self._serials[i]
        return self._origin

    def mark_saved(self) -> None:
        """Call after a successful Save As. Never call this after a failed
        save -- the on-disk file didn't change, so the dirty state shouldn't
        either."""
        self.saved_at_cursor = self.cursor
        self._notify()

    @property
    def in_stroke(self) -> bool:
        """True between begin_stroke() and its commit_stroke()/
        build_stroke_record()/abort_stroke()."""
        return self._stroke_before is not None

    def begin_stroke(self, tiles: Sequence, indices: Iterable[int] | None = None) -> None:
        """Snapshots current tile state. Must be paired with exactly one of
        commit_stroke() or abort_stroke() before begin_stroke() is called
        again.

        With `indices`, the stroke is scoped: only those tiles are
        snapshotted, and every other tile must go through stroke_capture()
        before it is written. That costs O(indices + captures) instead of
        O(map), for a caller that knows most of its write set up front but
        not all of it (Paste Region: the block rectangle, plus an elevation
        skirt whose reach is only known while it is written)."""
        if self._stroke_before is not None:
            raise RuntimeError("begin_stroke() called while a stroke was already in progress")
        if indices is None:
            self._stroke_before = [tile_state(t) for t in tiles]
        else:
            self._stroke_before = {i: tile_state(tiles[i]) for i in indices}

    def stroke_capture(self, tiles: Sequence, i: int) -> None:
        """Adds tile `i` to a scoped stroke's snapshot, keeping the first
        capture. Must be called before tile `i` is written, or the record
        takes the written value as the before state and loses the change."""
        before = self._stroke_before
        if before is None:
            raise RuntimeError("stroke_capture() called with no stroke in progress")
        if not isinstance(before, dict):
            raise RuntimeError("stroke_capture() called on an unscoped stroke, which already snapshots every tile")
        if i not in before:
            before[i] = tile_state(tiles[i])

    def stroke_dirty_indices(self, tiles: Sequence) -> list[int]:
        """Cumulative set of tile indices changed since begin_stroke(), by
        an O(map) scan (O(captured) on a scoped stroke). The live repaint
        uses stroke_new_dirty() instead; this stays as the oracle for tests
        and benches."""
        if self._stroke_before is None:
            raise RuntimeError("stroke_dirty_indices() called with no stroke in progress")
        before = self._stroke_before
        if isinstance(before, dict):
            return [i for i in sorted(before) if tile_state(tiles[i]) != before[i]]
        return [i for i, t in enumerate(tiles) if tile_state(t) != before[i]]

    def stroke_start_state(self, i: int) -> TileState:
        """Tile `i`'s state as of begin_stroke() (on a scoped stroke, as of
        its capture)."""
        if self._stroke_before is None:
            raise RuntimeError("stroke_start_state() called with no stroke in progress")
        return self._stroke_before[i]

    def stroke_new_dirty(self, touched: Iterable[int], tiles: Sequence, seen: dict[int, TileState]) -> set[int]:
        """The live stroke repaint set: of the indices a mutation reports
        writing, those whose state differs from the last state handed to the
        repaint (`seen`, updated in place), or from the stroke-start state if
        never handed over. A tile edited and then returned to its start state
        is therefore repainted. Cost is O(touched), not O(map). On a scoped
        stroke an index neither in `seen` nor captured raises."""
        if self._stroke_before is None:
            raise RuntimeError("stroke_new_dirty() called with no stroke in progress")
        before = self._stroke_before
        scoped = isinstance(before, dict)
        new_dirty = set()
        for i in touched:
            state = tile_state(tiles[i])
            if i in seen:
                last = seen[i]
            elif scoped and i not in before:
                raise RuntimeError(f"stroke_new_dirty() given tile {i}, never captured on this scoped stroke")
            else:
                last = before[i]
            if state != last:
                seen[i] = state
                new_dirty.add(i)
        return new_dirty

    def abort_stroke(self) -> None:
        """Discards the in-progress snapshot without recording anything.
        Not used by v2's UI (which always commits on release or defensively
        on leave -- see viewer.py) but kept as the correct, explicit way to
        bail out of an in-progress stroke if a future caller needs to."""
        self._stroke_before = None

    def build_stroke_record(
        self, label: str, tiles: Sequence, touched: Iterable[int] | None = None
    ) -> TileDiffRecord | None:
        """Diffs current tile state against begin_stroke()'s snapshot and
        returns the TileDiffRecord covering everything that changed, ending
        the in-progress stroke -- None if nothing actually changed (no
        phantom record for a stroke that repaints a tile with the terrain it
        already has).

        `touched`, when given, must be a superset of every index written
        since begin_stroke(): only those are diffed (O(touched), not O(map)),
        in ascending order so the record matches the full diff exactly. An
        index missing from it is silently left out of the record, so a
        caller that can't vouch for the whole set passes None, the full map
        scan (fill, mirror, and the raise-close path).

        On a scoped stroke (begin_stroke(indices=...)) exactly the captured
        indices are diffed, in ascending order. Every written tile was
        captured first, so they already cover the writes; passing `touched`
        there raises.

        Split out of commit_stroke() (which is build_stroke_record() +
        _push()) so a caller building a CompositeDiffRecord from more than one
        domain -- phase 2.8's region paste -- can get the built record
        without it landing on the history stack on its own.
        """
        if self._stroke_before is None:
            raise RuntimeError("build_stroke_record() called with no stroke in progress")
        before = self._stroke_before
        scoped = isinstance(before, dict)
        if scoped and touched is not None:
            raise ValueError("build_stroke_record() got `touched` on a scoped stroke; its captures are the write set")
        self._stroke_before = None

        changes: list[tuple[int, TileState, TileState]] = []
        if scoped:
            for i in sorted(before):
                new = tile_state(tiles[i])
                if new != before[i]:
                    changes.append((i, before[i], new))
        elif touched is None:
            for i, t in enumerate(tiles):
                new = tile_state(t)
                if new != before[i]:
                    changes.append((i, before[i], new))
        else:
            for i in sorted(touched):
                new = tile_state(tiles[i])
                if new != before[i]:
                    changes.append((i, before[i], new))

        return TileDiffRecord(label, changes) if changes else None

    def commit_stroke(self, label: str, tiles: Sequence, touched: Iterable[int] | None = None) -> list[int]:
        """Diffs current tile state against begin_stroke()'s snapshot and
        pushes one DiffRecord covering everything that changed, ending the
        in-progress stroke. `touched` is build_stroke_record()'s.

        Returns the list of changed tile indices -- empty if nothing actually
        changed, in which case *no* record is pushed. That matters: a stroke
        that repaints a tile with the terrain it already has must not create
        a phantom undo step, or Ctrl+Z appears to do nothing.

        Committing while the cursor isn't at the tip (i.e. after some
        undo(s)) discards every record after the cursor first -- standard
        redo invalidation, easy to forget, produces a corrupt timeline if
        missed.
        """
        record = self.build_stroke_record(label, tiles, touched)
        if record is None:
            return []
        self._push(record)
        return record.touched_indices()

    def _truncate_redo(self) -> None:
        """Drops every record ahead of the cursor, saved-state marker included."""
        # The truncation below destroys the saved state whenever it sat AHEAD
        # of the cursor (undo, then a different edit). Leaving the marker
        # pointing at an index that now holds a different record makes
        # is_dirty read clean at a cursor that no longer reconstructs the file
        # on disk -- the same failure _push()'s overflow branch guards against.
        # A move is undo-then-push by construction, so it reaches this in one
        # gesture: save right after a paste, then drag it.
        if self.saved_at_cursor is not None and self.saved_at_cursor > self.cursor:
            # Only view-only records between them: the cursor still reconstructs the saved file.
            ahead = self.records[self.cursor : self.saved_at_cursor]
            self.saved_at_cursor = self.cursor if all(r.view_only for r in ahead) else None
        del self.records[self.cursor :]
        del self._serials[self.cursor :]

    def drop_redo(self) -> None:
        """Forgets the redo tail. For a gesture that undid its own record and
        means it never happened: a compass drag back to where it started."""
        self._truncate_redo()
        self._notify()

    def replace_top(self, old: DiffRecord, new: DiffRecord) -> bool:
        """Swaps the newest record for `new`, which folds one more step of a
        live gesture into it, so a drag stays one undo step with nothing held
        open across mouse events. A new serial, since the content changed.

        Returns False, changing nothing, unless `old` is still the newest
        record, nothing lies ahead of it and it isn't the saved state: the
        caller then pushes instead, so a save or an undo mid-gesture is never
        rewritten."""
        if self.peek_undo() is not old or self.can_redo or self.saved_at_cursor == self.cursor:
            return False
        self.records[self.cursor - 1] = new
        self._serials[self.cursor - 1] = self._new_serial()
        self._notify()
        return True

    def discard_top(self, record: DiffRecord) -> None:
        """Removes `record`, the newest record, WITHOUT applying its undo: for a
        caller whose push turned out to change nothing against the record below
        it (a paste turn that clipping landed where it was, TASK-748). Raises
        unless `record` is the top, nothing lies ahead and it isn't the saved state."""
        if self.peek_undo() is not record or self.can_redo or self.saved_at_cursor == self.cursor:
            raise RuntimeError("discard_top() refused: not the unsaved top record with nothing ahead")
        self.cursor -= 1
        del self.records[self.cursor :]
        del self._serials[self.cursor :]
        self._notify()

    @property
    def top_serial(self) -> int:
        """The serial of the record below the cursor, else the origin: a mark for
        fold_since() and position_of(). Serials only grow, so every later push has a larger one."""
        return self.serial_at(self.cursor)

    def serial_at(self, position: int) -> int:
        """The serial of the state at `position` (0 the origin, len(records) the newest)."""
        return self._serials[position - 1] if position else self._origin

    def position_of(self, serial: int) -> int | None:
        """The cursor position that has the record holding `serial` applied (1 for
        the oldest kept), 0 for the origin, None once the record is gone. A state
        is applied while its position is at or below the cursor. Gone is the
        cap's eviction (it was applied) or a push's truncation (it was undone):
        the caller tells them apart by what it saw last."""
        if serial == self._origin:
            return 0
        try:
            return self._serials.index(serial) + 1
        except ValueError:
            return None

    def fold_since(self, mark: int, label: str) -> bool:
        """Folds every record pushed since `mark` (a top_serial) into one
        CompositeDiffRecord labelled `label`, so a macro run is one undo step.
        Composite children are flattened, since the viewer's undo refreshes read
        top-level children only. Returns False when nothing was pushed."""
        start = next((i for i in range(self.cursor) if self._serials[i] > mark), None)
        if start is None:
            return False
        if self.can_redo:
            raise RuntimeError("fold_since() with records ahead of the cursor")
        if self.saved_at_cursor is not None and start < self.saved_at_cursor <= self.cursor:
            raise RuntimeError("fold_since() across the saved state")
        span = self.records[start : self.cursor]
        if len(span) == 1 and isinstance(span[0], CompositeDiffRecord) and span[0].label == label:
            return True  # already folded, nothing new since
        record = CompositeDiffRecord(label, [child for r in span for child in _flat_children(r)])
        del self.records[start:]
        del self._serials[start:]
        self.records.append(record)
        self._serials.append(self._new_serial())
        self.cursor = start + 1
        self._notify()
        return True

    def _push(self, record: DiffRecord) -> None:
        """Redo truncation, append, cursor advance, and overflow bookkeeping --
        shared by every push path. Extracted rather than duplicated because a
        second push path that reimplements the saved_at_cursor arithmetic will
        get it subtly wrong, and the symptom (a file that silently stops
        reading as dirty) shows up nowhere near the bug."""
        self._truncate_redo()
        self.records.append(record)
        self._serials.append(self._new_serial())
        self.cursor += 1

        overflow = len(self.records) - self.max_records
        if overflow > 0:
            dropped = self.records[:overflow]
            del self.records[:overflow]
            del self._serials[:overflow]
            self.cursor -= overflow
            if not all(r.view_only for r in dropped):
                # The oldest position now holds content the old origin never did.
                self._origin = self._new_serial()
            if self.saved_at_cursor is not None:
                saved = self.saved_at_cursor
                self.saved_at_cursor -= overflow
                if self.saved_at_cursor < 0:
                    # The saved state was among the dropped records -- no
                    # cursor position can reconstruct it anymore, so the file
                    # must read as dirty until the next save regardless of
                    # where the cursor lands. Unless only view-only records
                    # followed it: then the new oldest position still matches the file.
                    past_save = dropped[saved:]
                    self.saved_at_cursor = 0 if all(r.view_only for r in past_save) else None
        self._notify()

    def push_trigger_record(self, record: TriggerDiffRecord) -> None:
        """The trigger side's way in. Deliberately a plain push rather than a
        begin/commit pair here: TriggerEditModel owns the snapshot timing (it
        has to capture the "before" side *before* the mutation runs), so by the
        time a record exists there is nothing left for this module to diff."""
        self._push(record)

    def push_options_record(self, record: OptionsDiffRecord) -> None:
        """The map-options side's way in. A plain push for a simpler reason
        than the trigger side's: the caller already knows both values, so there
        is nothing to snapshot or diff."""
        self._push(record)

    def push_unit_record(self, record: UnitDiffRecord) -> None:
        """The unit side's way in. A plain push, same reason as the trigger
        side's: UnitEditModel owns the snapshot timing (begin_unit_edit()
        captures the "before" side before the mutation runs)."""
        self._push(record)

    def push_tile_record(self, record: TileDiffRecord) -> None:
        """A TileDiffRecord already built by build_stroke_record() and NOT
        yet on the stack -- phase 2.8's region paste, when exactly one paste
        category was checked and the record is pushed directly rather than
        wrapped in a one-element CompositeDiffRecord (see paste_region()'s
        own comment). A plain push: the record was already diffed."""
        self._push(record)

    def push_messages_record(self, record: MessagesDiffRecord) -> None:
        """The Messages side's way in. A plain push, same reason as the
        map-options side's: the caller already knows both values, so there
        is nothing to snapshot or diff."""
        self._push(record)

    def push_ruler_record(self, record: RulerDiffRecord) -> None:
        """GH #108. Refuses while a file-changing record is ahead of the
        cursor, since the push would discard its redo; the caller then draws
        the ruler unrecorded. View-only redo is discarded as any push does."""
        if self.redo_has_file_edits:
            raise RuntimeError("push_ruler_record() would discard the redo of a file-changing record")
        self._push(record)

    def push_composite_record(self, record: CompositeDiffRecord) -> None:
        """One user gesture spanning more than one domain -- phase 2.8's
        region paste. A plain push: every child record was already built
        (build_stroke_record()/commit_unit_edit(..., push=False)) without
        landing on the stack, so there is nothing left to diff here.

        A composite with an empty children list must never reach here --
        the same no-phantom-record rule commit_stroke() already enforces for
        a no-op stroke."""
        if not record.children:
            raise ValueError("push_composite_record() called with no children: push nothing instead")
        self._push(record)

    def apply(self, label: str, tiles: Sequence, mutate_fn: Callable[[], None]) -> list[int]:
        """Convenience one-shot wrapper around begin_stroke()/commit_stroke():
        snapshot, run mutate_fn() (expected to mutate some of `tiles` in place
        -- e.g. via MapManager.set_elevation or a direct terrain_id
        assignment), diff, record. Used by tests and any non-interactive
        caller; viewer.py's drag-painting uses begin_stroke/
        stroke_new_dirty/commit_stroke directly instead, for live
        per-tile feedback during a drag rather than only at its end."""
        self.begin_stroke(tiles)
        mutate_fn()
        return self.commit_stroke(label, tiles)

    def peek_undo(self) -> DiffRecord | None:
        """The record undo() would apply, without moving the cursor -- so
        viewer.py can branch on record.kind (repaint vs. trigger-panel
        refresh) *before* committing to the undo."""
        return self.records[self.cursor - 1] if self.can_undo else None

    def peek_redo(self) -> DiffRecord | None:
        return self.records[self.cursor] if self.can_redo else None

    def undo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None = None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        """Always returns *tile* indices -- empty for a trigger, option, or
        unit record.

        Deliberately not a discriminated return type: five call sites outside
        viewer.py already consume this as a plain tile-index list
        (tests/test_flat_chunks.py, tools/verify_iso_incremental.py,
        tools/verify_iso_units.py), and _apply_dirty([]) is already a safe
        no-op. The trigger/unit side rides on the record instead, via
        peek_undo()'s .kind and .touched.
        """
        if not self.can_undo:
            return []
        record = self.records[self.cursor - 1]
        record.require_target(tiles, triggers, options, units, messages)  # must raise before the cursor moves
        try:
            dirty = record.undo(tiles, triggers, options, units, messages)
        except Exception as exc:
            raise self._move_failed(record, frozenset(), [], 0, 1, exc) from exc
        self.cursor -= 1
        self._notify()
        return dirty

    def redo(
        self,
        tiles: Sequence,
        triggers: TriggerEditModel | None = None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        if not self.can_redo:
            return []
        record = self.records[self.cursor]
        record.require_target(tiles, triggers, options, units, messages)  # must raise before the cursor moves
        try:
            dirty = record.redo(tiles, triggers, options, units, messages)
        except Exception as exc:
            raise self._move_failed(record, frozenset(), [], 0, 1, exc) from exc
        self.cursor += 1
        self._notify()
        return dirty

    def _move_failed(
        self, record: DiffRecord, kinds: frozenset[str], touched: list[int], done: int, total: int, exc: Exception
    ) -> HistoryMoveFailed:
        """Fires on_change for the records that finished, then builds the
        exception the caller raises: the failed record counts as touched."""
        self._notify()
        seen = set(touched)
        touched = list(touched)
        for index in record.touched_indices():
            if index not in seen:
                seen.add(index)
                touched.append(index)
        return HistoryMoveFailed(str(exc), kinds | record.kinds(), touched, done, total)

    def span_records(self, target: int) -> list[DiffRecord]:
        """The records between the cursor and `target`, in the order a
        jump_to(target) would apply them. Empty when target == cursor."""
        if not 0 <= target <= len(self.records):
            raise ValueError(f"history target {target} out of range 0..{len(self.records)}")
        if target < self.cursor:
            return list(reversed(self.records[target : self.cursor]))
        return list(self.records[self.cursor : target])

    def span_kinds(self, target: int) -> frozenset[str]:
        """Every domain a jump_to(target) would touch, readable *before* the
        move -- the multi-record counterpart of peek_undo().kinds(), so the
        viewer knows which panel refreshes to run afterwards."""
        span = self.span_records(target)
        if not span:
            return frozenset()
        return frozenset().union(*(r.kinds() for r in span))

    def jump_to(
        self,
        target: int,
        tiles: Sequence,
        triggers: TriggerEditModel | None = None,
        options: OptionsEditModel | None = None,
        units: UnitEditModel | None = None,
        messages: MessagesEditModel | None = None,
    ) -> list[int]:
        """Undo or redo every record between the cursor and `target`, as one
        gesture. Returns the union of the tile indices the span touched, with
        duplicates removed (a tile repainted by three records in the span is
        one repaint, and _apply_dirty() branches on the count).

        `target` is a cursor position, not a record index: 0 means "back to
        the freshly-opened file", len(records) means "all the way forward".

        require_target() runs over the whole span before anything moves, so a
        span containing one record it refuses leaves the cursor exactly where
        it was. That is the only all-or-nothing part: a record whose own move
        raises stops the jump there, with the records before it applied and
        the cursor after the last one that finished (HistoryMoveFailed).

        saved_at_cursor is deliberately untouched: the saved state is a cursor
        position, so jumping onto it makes the document clean and jumping off
        it across a real (not view-only) record makes it dirty, with no
        bookkeeping of its own.

        Loops over the records directly rather than calling undo()/redo() in a
        loop, so on_change fires once for the whole jump instead of once per
        step.
        """
        span = self.span_records(target)
        if not span:
            return []
        for record in span:
            record.require_target(tiles, triggers, options, units, messages)
        touched: list[int] = []
        seen: set[int] = set()
        kinds: frozenset[str] = frozenset()
        backward = target < self.cursor
        for done, record in enumerate(span):
            move = record.undo if backward else record.redo
            try:
                moved = move(tiles, triggers, options, units, messages)
            except Exception as exc:
                raise self._move_failed(record, kinds, touched, done, len(span), exc) from exc
            self.cursor += -1 if backward else 1
            kinds |= record.kinds()
            for index in moved:
                if index not in seen:
                    seen.add(index)
                    touched.append(index)
        self._notify()
        return touched
