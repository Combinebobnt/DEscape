"""Which map chunks of a unit-outline overlay (View > Footprint Outlines, Fish
Outlines) an edit made stale, so MapView rebuilds only those (TASK-031.42).
Qt-free; MapView builds the paths and ChunkedPathItem holds one per chunk.

The map is cut into CHUNK_TILES-square chunks, and a unit belongs to the chunk
holding its own tile (own_x, own_y). Each in-scope entry's record is its key
plus its signature: (player_id, reference_id, unit_const, x, y, own_x, own_y),
every per-unit input of unit_pick.unit_polygons() plus the player, which picks
the owner group. plan() compares records against the last plan's and marks a
chunk dirty when:

- a record appeared or went away: an add, a remove, or a changed signature,
  which is both at once, so a move dirties its old and its new chunk;
- a record occurs more than once (a corrupt file's exact duplicate): its
  chunk, on every pass while it does and the pass after, since a set cannot
  see a copy count go from 2 to 1;
- a height field the geometry reads changed under a unit: every in-scope
  entry in index.by_tile of a changed tile. by_tile holds the unit's whole
  unit_tile_bounds() rect, a superset of unit_occupied_tiles() that also holds
  the own tile unit_rise_px_for() reads, so no reader is missed. A corner-grid
  field (Sloped's corner_rise) maps a changed corner to its up to four tiles.

How the records are compared is plan()'s `mode` (TASK-031.78):

- "full": the first plan, or one after a context change or reset().
- "diff": every in-scope record rebuilt and diffed, O(units). Exact.
- "heights": `units_token` equals the last plan's and the index is the same
  object, so no unit changed and no record is read; only heights are diffed.
- "hinted": `units_token` is exactly the last plus one, same index, and
  `touched` lists the edit's units (anything with player_id, old_player_id and
  unit, such as render_cache_splice.UnitSplice): only their records are diffed.
- "dup": the last full pass saw a reference_id twice, so records cannot be
  keyed by it; a full set diff as before, hints and tokens ignored.

The caller's contract: it bumps the token on every unit change it knows of,
and a hint names every unit the edit changed. No hint at all only costs
speed (a "diff" plan). Both are trusted: a unit change with no bump, or one a
+1 hint omits, leaves its chunks stale until the next "diff" plan (an index
rebuild or a token jump). The render cache's splice trusts the same list.
CROSS_CHECK (on in the test suite) reruns the full diff after every
"heights" or "hinted" plan and raises on any chunk it missed.

Everything else unit_polygons() reads (style, tile size, map dims,
projection, the drape, a data mod's spans) is the caller's `context`, plus
the height fields' shapes and CHUNK_TILES. Any change there, or a reset(),
makes the plan full. A new input added to unit_polygons() must join the
record or the context, or an outline goes stale with every test of the old
inputs green.

A dirty chunk's members are gathered from index.by_tile over the chunk's own
tiles, and sorted back into index order: Qt's cosmetic stroke draws a few
pixels differently with subpath order at low zoom, so an incremental chunk
must match a full plan's exactly.
"""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

# tools/bench_footprint_refresh.py --chunk on old-allies, Sloped All: a brush-9 stroke's first step
# 5.4 ms at 4 vs 8.7 at 8 (TASK-031.78); whole-map paint was within noise at 4, 6 and 8.
CHUNK_TILES = 4
# Set by tests/conftest.py: every fast plan is checked against a full diff.
CROSS_CHECK = False

_RECORD = operator.attrgetter(
    "player_id", "unit.reference_id", "unit.unit_const", "unit.x", "unit.y", "own_x", "own_y"
)
_ORDER = operator.attrgetter("order")


def chunk_of(x: int, y: int) -> tuple[int, int]:
    """The chunk holding tile (x, y). Reads CHUNK_TILES at call time, so a test can shrink it."""
    return (x // CHUNK_TILES, y // CHUNK_TILES)


@dataclass(frozen=True)
class HeightField:
    """A height array the geometry reads: tile-indexed [y, x], or a corner grid one larger per axis."""

    array: np.ndarray
    corners: bool = False


@dataclass
class OutlinePlan:
    """`dirty`: each dirty chunk that has members, with all of them. `emptied`:
    the dirty chunks with none left. `full`: every chunk is dirty, and a chunk
    absent from `dirty` holds nothing (clear first). `mode`: which path ran
    (the module docstring)."""

    full: bool
    dirty: dict[tuple[int, int], list] = field(default_factory=dict)
    emptied: set[tuple[int, int]] = field(default_factory=set)
    mode: str = "full"


def _scoped(index, in_scope: Callable | None):
    live = index.live()
    return live if in_scope is None else (e for e in live if in_scope(e))


def _records(entries: Iterable) -> list[tuple]:
    # _RECORD's fields, spelled out: a comprehension measured ~2x faster than map(_RECORD).
    return [(e.player_id, (u := e.unit).reference_id, u.unit_const, u.x, u.y, e.own_x, e.own_y) for e in entries]


class OutlineChunks:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forgets everything: the next plan() is full."""
        self._ready = False
        # reference_id -> record, or None while a repeated reference_id forces mode "dup".
        self._by_ref: dict | None = None
        self._set: set = set()  # mode "dup" only
        self._dups: set = set()
        self._context = None
        self._heights: list[np.ndarray] = []
        self._token = None
        self._index = None

    def plan(
        self,
        index,
        in_scope: Callable | None,
        context: Hashable,
        heights: Sequence[HeightField] = (),
        *,
        units_token=None,
        touched: Iterable | None = None,
    ) -> OutlinePlan:
        """`in_scope(entry)` picks the overlay's entries of `index` (None: every live entry)."""
        tiles = CHUNK_TILES
        full_context = (context, tiles, tuple((h.array.shape, h.corners) for h in heights))
        if not self._ready or full_context != self._context:
            entries = list(_scoped(index, in_scope))
            self._store(_records(entries))
            self._ready, self._context = True, full_context
            self._heights = [np.array(h.array, copy=True) for h in heights]
            self._remember(index, units_token)
            members: dict = {}
            for entry in entries:
                chunk = (entry.own_x // tiles, entry.own_y // tiles)
                bucket = members.get(chunk)
                if bucket is None:
                    members[chunk] = [entry]
                else:
                    bucket.append(entry)
            return OutlinePlan(full=True, dirty=members)

        fast_ok = self._by_ref is not None and units_token is not None and index is self._index
        before = dict(self._by_ref) if CROSS_CHECK and fast_ok else None
        dirty: set | None = None
        mode = "diff" if self._by_ref is not None else "dup"
        if fast_ok and units_token == self._token:
            dirty, mode = set(), "heights"
        elif fast_ok and touched is not None and self._token is not None and units_token == self._token + 1:
            dirty = self._hinted(index, in_scope, touched)
            mode = "hinted" if dirty is not None else "diff"
        if dirty is None:
            dirty = self._diff(_records(_scoped(index, in_scope)))
            mode = "diff" if self._by_ref is not None else "dup"
        elif before is not None:
            self._cross_check(index, in_scope, before, dirty, mode)
        self._remember(index, units_token)

        for field_, snapshot in zip(heights, self._heights, strict=True):
            changed_tiles = field_.array != snapshot
            if not changed_tiles.any():
                continue
            ys, xs = np.nonzero(changed_tiles)
            if field_.corners:
                h, w = field_.array.shape[0] - 1, field_.array.shape[1] - 1
                touched_tiles = {
                    (tx, ty)
                    for cx, cy in zip(xs.tolist(), ys.tolist(), strict=True)
                    for ty in (cy - 1, cy)
                    for tx in (cx - 1, cx)
                    if 0 <= tx < w and 0 <= ty < h
                }
            else:
                touched_tiles = set(zip(xs.tolist(), ys.tolist(), strict=True))
            for tile in touched_tiles:
                for order in index.by_tile.get(tile, ()):
                    entry = index.entries[order]
                    if in_scope is None or in_scope(entry):
                        dirty.add((entry.own_x // tiles, entry.own_y // tiles))
            np.copyto(snapshot, field_.array)

        plan = OutlinePlan(full=False, mode=mode)
        by_tile, indexed = index.by_tile, index.entries
        for cx, cy in dirty:
            bucket = []
            for ty in range(cy * tiles, cy * tiles + tiles):
                for tx in range(cx * tiles, cx * tiles + tiles):
                    for order in by_tile.get((tx, ty), ()):
                        entry = indexed[order]
                        if entry.own_x == tx and entry.own_y == ty and (in_scope is None or in_scope(entry)):
                            bucket.append(entry)
            if bucket:
                # Index order, as a full plan lists them: subpath order changes a few stroked pixels.
                bucket.sort(key=_ORDER)
                plan.dirty[(cx, cy)] = bucket
            else:
                plan.emptied.add((cx, cy))
        return plan

    def _remember(self, index, units_token) -> None:
        self._index, self._token = index, units_token

    def _store(self, records: list[tuple]) -> None:
        """Keeps a pass's records: by reference_id, or as a set when one repeats."""
        by_ref = {record[1]: record for record in records}
        if len(by_ref) == len(records):
            self._by_ref, self._set, self._dups = by_ref, set(), set()
            return
        current = set(records)
        self._by_ref, self._set = None, current
        self._dups = set()
        if len(current) != len(records):
            self._dups = {record for record, count in Counter(records).items() if count > 1}

    def _old_set(self) -> set:
        return self._set if self._by_ref is None else set(self._by_ref.values())

    def _diff(self, records: list[tuple]) -> set:
        """Modes "diff" and "dup": the chunks of every record that differs from the last pass's."""
        tiles = CHUNK_TILES
        old_by_ref, old_dups = self._by_ref, self._dups
        old_set = None if old_by_ref is not None else self._set
        self._store(records)
        if old_by_ref is not None and self._by_ref is not None:
            changed = {record for _ref, record in old_by_ref.items() ^ self._by_ref.items()}
        else:
            if old_set is None:
                old_set = set(old_by_ref.values())
            changed = old_set ^ self._old_set()
            changed |= old_dups | self._dups
        return {(record[5] // tiles, record[6] // tiles) for record in changed}

    def _hinted(self, index, in_scope, touched) -> set | None:
        """Mode "hinted": diffs only the touched units' records. None when a
        touched reference_id is live under two players, which only a full pass sorts out."""
        tiles = CHUNK_TILES
        by_ref, by_key = self._by_ref, index.by_key
        players: dict = {}
        for hint in touched:
            ref = hint.unit.reference_id
            group = players.setdefault(ref, set())
            group.add(hint.player_id)
            if hint.old_player_id is not None:
                group.add(hint.old_player_id)
        updates = []
        for ref, group in players.items():
            old = by_ref.get(ref)
            if old is not None:
                group.add(old[0])
            found = [
                entry
                for p in group
                if (entry := by_key.get((p, ref))) is not None and (in_scope is None or in_scope(entry))
            ]
            if len(found) > 1:
                return None
            new = _RECORD(found[0]) if found else None
            if new != old:
                updates.append((ref, old, new))
        dirty = set()
        for ref, old, new in updates:
            if old is not None:
                dirty.add((old[5] // tiles, old[6] // tiles))
            if new is None:
                del by_ref[ref]
            else:
                by_ref[ref] = new
                dirty.add((new[5] // tiles, new[6] // tiles))
        return dirty

    def _cross_check(self, index, in_scope, before: dict, dirty: set, mode: str) -> None:
        """CROSS_CHECK: a fast plan must dirty every chunk the full diff would, and keep the same records."""
        tiles = CHUNK_TILES
        records = _records(_scoped(index, in_scope))
        fresh = {record[1]: record for record in records}
        if len(fresh) != len(records):
            raise AssertionError(f"outline_chunks: mode {mode!r} planned over a repeated reference_id")
        expected = {(r[5] // tiles, r[6] // tiles) for _ref, r in before.items() ^ fresh.items()}
        missed = expected - dirty
        if missed:
            raise AssertionError(f"outline_chunks: mode {mode!r} missed chunks {sorted(missed)}")
        if fresh != self._by_ref:
            raise AssertionError(f"outline_chunks: mode {mode!r} left records that differ from a full pass")
