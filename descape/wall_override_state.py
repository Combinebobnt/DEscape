"""The wall overrides (`render_units.wall_variant_rotation_overrides()`) kept
current by UnitEditModel's deltas rather than re-walked on every unit edit.

`render_units` serves a `WallOverrideState` while it is current: its `key`
equals `(unit_gen, map_width, map_height, game_dataset.generation())` and
`is_live()` holds. Any other move of that key (a mutator that passes no wall
delta, a whole-list restore(), import_units(), a script's hand bump, a resize,
a data switch, a dropped model) leaves it stale, and the next read builds a
fresh one. So an unwired writer costs a rebuild, never a wrong shape.

The state records each unit's contribution by identity: the connector tiles
it covers, and for an eligible wall its low-corner tile and stored rotation.
A delta drops a unit's recorded contribution and adds its current one, so it
needs no pre-mutation values, and only the walls within one tile of a
connector tile whose cover count crossed zero get their shape recomputed
(every wall when the file's radian verdict flips). Each wall's
`(player_id, i)` is resolved on read, through the build's own walk until the
first delta, then through the last mutating model's `_locate_many()`, as
`own_tile_index.OwnTileIndex` does.

`view()` hands out one dict and never mutates it: a delta that changed no
shape and moved no key keeps it, any other drops it and the next read builds a
new one. `viewer_unit_move._ghost_rotation_override()` caches on that object.

A new unit-field or membership writer in UnitEditModel passes a wall delta to
`_bump_unit_gen()` or passes none and leaves this to rebuild. It never stamps
the state without the delta.

The stored rotation is read owner-free: every eligible const is
`rotation_is_variant()` under every game, so `render_units.stored_rotation()`
never zeroes one (pinned by tests/test_wall_override_state.py); tables where
that fails, such as a data mod's, keep `render_units`' memo path
(`_walls_owner_free()`).

Pure, no Qt. Main thread only: the state mutates in place, and no worker job
reads it.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable

from descape import unit_sprites


class WallOverrideState:
    """id(unit) -> contribution, connector cover counts, and the drawn shapes."""

    __slots__ = (
        "__weakref__",
        "_connectors",
        "_contrib",
        "_eligible",
        "_locate_ref",
        "_nonliteral",
        "_positions",
        "_scenario_ref",
        "_shapes",
        "_tile_count",
        "_tile_h",
        "_tile_w",
        "_view",
        "_walls_at",
        "key",
    )

    def __init__(self, scenario, key, connectors: frozenset, eligible: frozenset, tile_w: int, tile_h: int):
        self._connectors = connectors
        self._eligible = eligible
        self._tile_w, self._tile_h = tile_w, tile_h
        self._contrib: dict[int, tuple] = {}  # id -> (unit, connector tiles, low corner, rotation or None)
        # Connector tile -> how many connectors cover it; a key leaves the dict at 0 (neighbour_mask tests `in`).
        self._tile_count: dict[tuple[int, int], int] = {}
        self._walls_at: dict[tuple[int, int], set[int]] = {}
        # Every eligible wall whose rotation is not a literal index, on or off the map.
        self._nonliteral = 0
        self._shapes: dict[int, float] = {}
        # id(wall) -> (player_id, i) from the build's walk; dropped at the first stamp.
        self._positions: dict[int, tuple[int, int]] | None = {}
        self._locate_ref: weakref.WeakMethod | None = None
        self._scenario_ref = weakref.ref(scenario) if key is not None else None
        self._view: dict[tuple[int, int], float] | None = None
        self.key = key

    @classmethod
    def build(cls, scenario, key) -> WallOverrideState:
        """One pass over every unit list. The const sets are read once here and
        kept, so every later delta tests the sets this build used. The
        connector set is read through the module attribute at call time, which
        tools/scan_wall_rotation.py's `_connector_set()` swap relies on."""
        mm = scenario.map_manager
        state = cls(
            scenario,
            key,
            unit_sprites.wall_connector_consts(),
            frozenset(unit_sprites.wall_family_consts()),
            mm.map_width,
            mm.map_height,
        )
        connectors, eligible, positions = state._connectors, state._eligible, state._positions
        for player_id, units in enumerate(scenario.unit_manager.units):
            for i, unit in enumerate(units):
                c = unit.unit_const
                if c in connectors or c in eligible:
                    state._add_contrib(unit, None)
                    if c in eligible:
                        positions[id(unit)] = (player_id, i)
        radian = state.radian
        for wall_ids in state._walls_at.values():
            for uid in wall_ids:
                state._reshape(uid, radian)
        return state

    # -- reads -----------------------------------------------------------------

    @property
    def radian(self) -> bool:
        """unit_sprites.file_is_radian() over every eligible wall."""
        return self._nonliteral > 0

    def is_live(self) -> bool:
        """False once the model whose locator this state reads has been collected."""
        return self._positions is not None or (self._locate_ref is not None and self._locate_ref() is not None)

    def stamp(self, key, locate_many: Callable) -> None:
        """Marks the state current at `key` and reads positions through
        `locate_many` (a model's bound `_locate_many`,
        `own_tile_index.locate_many()`) from now on. Only a mutator that applied
        its wall delta, or that changed nothing this state records, may call this."""
        held = self._locate_ref() if self._locate_ref is not None else None
        if held != locate_many:
            self._locate_ref = weakref.WeakMethod(locate_many)
        self._positions = None
        self.key = key

    def view(self) -> dict[tuple[int, int], float]:
        """{(player_id, i): drawn shape}, the shape the uncached walk returns.
        The same object until a delta changes a shape or moves a key."""
        if self._view is not None:
            return self._view
        shapes = self._shapes
        if self._positions is None:
            locate_many = self._locate_ref() if self._locate_ref is not None else None
            scenario = self._scenario_ref() if self._scenario_ref is not None else None
            if locate_many is None or scenario is None:
                raise RuntimeError("wall override state read after its model or scenario was collected")
            contrib = self._contrib
            slots = locate_many([contrib[uid][0] for uid in shapes], scenario.unit_manager.units)
            wheres = [None if slot is None else slot[:2] for slot in slots]
        else:
            positions = self._positions
            wheres = [positions.get(uid) for uid in shapes]
        if None in wheres:
            unit = self._contrib[list(shapes)[wheres.index(None)]][0]
            raise RuntimeError(
                f"wall override state drift: reference_id {getattr(unit, 'reference_id', '?')} is not where its locator says"
            )
        view = dict(zip(wheres, shapes.values(), strict=True))
        self._view = view
        return view

    # -- deltas, applied by UnitEditModel after its mutation --------------------

    def touched(self, units: Iterable) -> None:
        """`units`' position, const or rotation may have been written."""
        units = list({id(u): u for u in units}.values())
        self._apply(units, units, keys_moved=False)

    def added(self, units: Iterable) -> None:
        """`units` were appended to the unit lists: no existing key moves."""
        self._apply((), list(units), keys_moved=False)

    def removed(self, units: Iterable) -> None:
        """`units` left the unit lists; every later unit in a list shifts down."""
        self._apply(list({id(u): u for u in units}.values()), (), keys_moved=True)

    def keys_moved(self) -> None:
        """Units changed list or position without changing what they contribute."""
        self._view = None

    def _apply(self, dropped: Iterable, current: Iterable, keys_moved: bool) -> None:
        radian_before = self.radian
        crossed: set[tuple[int, int]] = set()
        affected: set[int] = set()
        changed = False
        dropped_ids = [id(unit) for unit in dropped if self._drop_contrib(unit, crossed)]
        for unit in current:
            if self._add_contrib(unit, crossed):
                affected.add(id(unit))
        radian = self.radian
        if radian != radian_before:
            affected = {uid for wall_ids in self._walls_at.values() for uid in wall_ids}
        else:
            walls_at = self._walls_at
            for tx, ty in crossed:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        near = walls_at.get((tx + dx, ty + dy))
                        if near:
                            affected.update(near)
        for uid in affected:
            changed |= self._reshape(uid, radian)
        # A dropped wall keeps its old shape until here, so a touch that redraws it the same changes nothing.
        for uid in dropped_ids:
            entry = self._contrib.get(uid)
            if (entry is None or entry[2] is None) and self._shapes.pop(uid, None) is not None:
                changed = True
        if changed or keys_moved:
            self._view = None

    def _add_contrib(self, unit, crossed: set | None) -> bool:
        """Records `unit`'s current contribution; True when it is an on-map wall."""
        c = unit.unit_const
        is_wall = c in self._eligible
        if not is_wall and c not in self._connectors:
            return False
        from descape.render_units import unit_occupied_tiles, unit_tile_bounds

        w, h = self._tile_w, self._tile_h
        tiles = ()
        if c in self._connectors:
            tiles = tuple(unit_occupied_tiles(unit, w, h) or ())
            counts = self._tile_count
            for tile in tiles:
                n = counts.get(tile, 0)
                counts[tile] = n + 1
                if n == 0 and crossed is not None:
                    crossed.add(tile)
        corner = rotation = None
        if is_wall:
            rotation = float(unit.rotation)
            if not unit_sprites.is_literal_variant_index(rotation, 5):
                self._nonliteral += 1
            bounds = unit_tile_bounds(unit, w, h)
            if bounds is not None:
                corner = (bounds[0], bounds[2])
                self._walls_at.setdefault(corner, set()).add(id(unit))
        self._contrib[id(unit)] = (unit, tiles, corner, rotation)
        return corner is not None

    def _drop_contrib(self, unit, crossed: set) -> bool:
        """Forgets `unit`'s recorded contribution, its drawn shape aside; True when it had one."""
        entry = self._contrib.pop(id(unit), None)
        if entry is None:
            return False
        _, tiles, corner, rotation = entry
        counts = self._tile_count
        for tile in tiles:
            n = counts[tile] - 1
            if n:
                counts[tile] = n
            else:
                del counts[tile]
                crossed.add(tile)
        if rotation is not None and not unit_sprites.is_literal_variant_index(rotation, 5):
            self._nonliteral -= 1
        if corner is not None:
            bucket = self._walls_at[corner]
            bucket.discard(id(unit))
            if not bucket:
                del self._walls_at[corner]
        return id(unit) in self._shapes

    def _reshape(self, uid: int, radian: bool) -> bool:
        """Recomputes one recorded wall's drawn shape; True when it changed."""
        entry = self._contrib.get(uid)
        if entry is None or entry[2] is None:
            return False
        (tx, ty), rotation = entry[2], entry[3]
        mask8 = unit_sprites.neighbour_mask(tx, ty, self._tile_count, diagonals=True)
        drawn = unit_sprites.wall_drawn_shape(mask8, unit_sprites.variant_index(rotation, 5), radian)
        old = self._shapes.get(uid)
        if drawn is None:
            if old is None:
                return False
            del self._shapes[uid]
            return True
        drawn = float(drawn)
        if old == drawn:
            return False
        self._shapes[uid] = drawn
        return True


def noop(_state: WallOverrideState) -> None:
    """The wall delta of a mutator that writes nothing the state records."""


def check(scenario) -> WallOverrideState | None:
    """Raises RuntimeError naming the first differing key when the memoized
    state, if current, differs from the uncached walk. Returns that state, or
    None when there is none current to check. The tests' oracle; never called on
    a hot path."""
    from descape import render_units

    state = render_units.live_wall_override_state(scenario)
    if state is None:
        return None
    fresh, radian = render_units._wall_overrides_and_verdict_uncached(scenario)
    live = state.view()
    if state.radian != radian:
        raise RuntimeError(f"wall override state verdict radian={state.radian}, the walk says {radian}")
    for key in sorted(live.keys() | fresh.keys()):
        if live.get(key) != fresh.get(key):
            raise RuntimeError(f"wall override state differs from the walk at {key}: {live.get(key)} vs {fresh.get(key)}")
    return state
