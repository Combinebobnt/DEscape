"""A file in another game's id space shown through an id map (TASK-515.08).

An Age of Empires 1.15 file stores AoE1 object ids, most of which name other
objects in Return of Rome, and so does an Age of Empires: Definitive Edition
.aoescn file (TASK-516), whose own ids past AoE1's have rows of their own. While
Return of Rome's data shows one, the live
document's unit consts follow ROR.id_maps' table
(tools/gen_aoe1_ror_id_map.py), so every reader of `unit_const` (render, the
units panel, Find, pick, filters) sees the object the file means. Under the
file's own game's data they are the stored ids again.

This is one of AGENTS.md's exceptions to "a placed unit's unit_const never
changes": apply() and restore() raise outside a locked, view-only legacy
document, and sync() is called only by batch_api._activate() and the
viewer's game-data hook (plus a dev-only review pack tool that never saves).
Nothing is written: such a document's save is
refused, and its units would be written from their original bytes anyway.

AoE1 varies a tree's or rock's look by const and stores rotation 0, where
Return of Rome varies it by a variant index in `rotation`, so a mapped forest
would draw one variant throughout. drawn_variant_overrides() spreads those
units over their live const's variants (TASK-515.10), judged by the id space's
own game's art (AoE1's for an .aoescn file too; AoE:DE's own trees store a
variant index already). It is draw-only, read by
render_units' override seam like the wall shapes, except the *Copy from an
id-mapped document* exception (TASK-766): copy_view() copies the drawn variant
as a mapped block's rotation. It is not part of the const exception above.

The terrain half (TASK-769) is draw-only too. AoE:DE's own terrain ids 23-37
(and AoE1's 21) name other terrains in Return of Rome, so while a map with a
`terrains` section is applied, drawn_terrain_ids() gives the renderer, the
minimap and the readouts a lookup from the stored id to the drawn one. Live
tiles keep their stored ids: the write path packs `tile.terrain_id`, so a
mapped live tile would turn an unedited save into a terrain edit. A copied
block's tiles do go through the rows (copy_view()), so a paste into a Return of
Rome document writes what the map showed.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

import numpy as np

from descape import game_dataset, games, legacy_write, scenario_format, terrain_palette, unit_kind, unit_variant

# The table row key (`how`) of a row that matched nothing better than the object's class.
FALLBACK = "fallback"
# A terrain row's keys (tools/gen_aoe1_ror_id_map.py).
TERRAIN_HOWS = ("hand", "same", "name")
# Return of Rome terrains a hand or name terrain row never draws: farms, foundations, construction, pastures.
EXCLUDED_TERRAIN_TARGETS = frozenset({7, 8, 27, 29, 30, 31, 36, 63, 64, 65, 66, 67, *range(117, 122)})
# A stored terrain id is a byte.
TERRAIN_LOOKUP_SIZE = 256
# Each id space's own game, whose art says which stored ids draw one frame.
_SPACE_GAMES = {scenario_format.IDS_AOE1: games.AOE1}


class Table:
    """One id map: stored id -> shown id, plus which ids only fell back to their
    class, and stored terrain id -> drawn terrain id (empty without a section)."""

    def __init__(self, path: Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = data["units"]
        self.path = Path(path)
        self.ids = {int(k): int(row["ror"]) for k, row in rows.items()}
        self.fallbacks = frozenset(int(k) for k, row in rows.items() if row["how"] == FALLBACK)
        self.terrains = {int(k): int(row["ror"]) for k, row in data.get("terrains", {}).items()}


@functools.lru_cache(maxsize=4)
def table(path: Path) -> Table:
    return Table(path)


@functools.lru_cache(maxsize=4)
def _terrain_lookup(path: Path) -> np.ndarray | None:
    terrains = table(path).terrains
    if not terrains:
        return None
    lookup = np.arange(TERRAIN_LOOKUP_SIZE, dtype=np.int64)
    for stored, drawn in terrains.items():
        lookup[stored] = drawn
    lookup.setflags(write=False)
    return lookup


def drawn_terrain_ids(loaded) -> np.ndarray | None:
    """The applied map's terrain lookup (stored id -> drawn id, identity off its
    rows) while one with a terrains section is applied, else None. Draw-only."""
    path = getattr(loaded, "id_map", None)
    return None if path is None else _terrain_lookup(path)


def drawn_terrain(drawn: np.ndarray | None, ids: np.ndarray) -> np.ndarray:
    """`ids` (int64) as `drawn` draws them; an id outside the lookup stays as is."""
    if drawn is None:
        return ids
    inside = (ids >= 0) & (ids < drawn.size)
    return np.where(inside, drawn[np.where(inside, ids, 0)], ids)


def drawn_terrain_id(drawn: np.ndarray | None, terrain_id: int) -> int:
    """One stored terrain id as `drawn` draws it."""
    return int(drawn[terrain_id]) if drawn is not None and 0 <= terrain_id < drawn.size else terrain_id


def _check(loaded) -> None:
    fmt = getattr(loaded, "source_format", None)
    if not (
        legacy_write.is_legacy(loaded)
        and not legacy_write.allowed(loaded)
        and not scenario_format.converts(fmt)
        and scenario_format.id_space(fmt) is not None
    ):
        raise ValueError("an id map applies only to a view-only legacy document in another game's id space")


def sync(loaded, game) -> bool:
    """Makes `loaded`'s live consts follow `game`'s id map for its id space, or
    the stored ids when `game` has none. True when a const changed. A document
    outside every id space (AoE2:DE's, a converted one) is left alone."""
    space = scenario_format.id_space(getattr(loaded, "source_format", None))
    if space is None and getattr(loaded, "stored_ids", None) is None:
        return False
    path = game.id_map(space)
    return apply(loaded, table(path)) if path is not None else restore(loaded)


def apply(loaded, mapping: Table) -> bool:
    """Sets every live unit's const from `mapping`, keeping the stored ones on
    the first call. An id with no row stays as stored. Bumps unit_gen only on a change."""
    _check(loaded)
    if loaded.stored_ids is None:
        loaded.stored_ids = [[u.unit_const for u in units] for units in loaded.unit_manager.units]
    changed = _set(loaded, lambda stored: mapping.ids.get(stored, stored))
    loaded.id_map = mapping.path
    return changed


def restore(loaded) -> bool:
    """Puts the stored consts back. Bumps unit_gen only on a change."""
    _check(loaded)
    if loaded.stored_ids is None:
        return False
    changed = _set(loaded, lambda stored: stored)
    loaded.id_map = None
    return changed


def _set(loaded, shown) -> bool:
    changed = False
    for units, stored in zip(loaded.unit_manager.units, loaded.stored_ids, strict=True):
        for unit, const in zip(units, stored, strict=True):
            want = shown(const)
            if unit.unit_const != want:
                unit.unit_const = want
                changed = True
    if changed:
        loaded.unit_gen += 1
    return changed


def stored_id(loaded, player_id: int, unit) -> int | None:
    """The const the file stores for `unit` (player `player_id`'s, matched by
    identity) while a map shows it, else None."""
    if loaded is None or getattr(loaded, "id_map", None) is None:
        return None
    for index, live in enumerate(loaded.unit_manager.units[player_id]):
        if live is unit:
            return loaded.stored_ids[player_id][index]
    return None


def stored_text(loaded, pairs) -> str | None:
    """The Unit ID card's note on the ids the file stores for `pairs` ((player_id,
    unit) each) while a map shows them: one shared id, or "mixed"; None with no map."""
    stored = {stored_id(loaded, player_id, unit) for player_id, unit in pairs}
    stored.discard(None)
    if not stored:
        return None
    name = source_name(loaded)
    return f"stored {name} id {next(iter(stored))}" if len(stored) == 1 else f"stored {name} ids mixed"


def source_name(loaded) -> str:
    """The game whose ids the file stores, by its format: an .aoescn file's own game
    is Return of Rome, whose data shows it, so the game's name would hide the map."""
    return loaded.source_format.display_name


@functools.lru_cache(maxsize=4)
def _one_frame_ids(dataset: str) -> frozenset[int]:
    """The consts whose art in `dataset`'s unit_graphic_map.json is one frame with no variants."""
    data = json.loads(game_dataset.table_path("unit_graphic_map.json", dataset=dataset).read_text(encoding="utf-8"))["graphics"]
    return frozenset(int(k) for k, g in data.items() if g.get("angle_count") == 1 and "variant_count" not in g)


def _mix(n: int) -> int:
    """A splitmix64 finalizer: neighbouring reference ids land on unrelated values."""
    n = (n + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    n = ((n ^ (n >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    n = ((n ^ (n >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return n ^ (n >> 31)


def drawn_variant_overrides(loaded) -> dict[tuple[int, int], float]:
    """Per-(player_id, index) drawn variant for each unit the applied map moved
    from a one-frame stored id onto a cyclable tree or eye-candy const, while it
    stores rotation 0. Keyed like render_units' wall overrides; {} with no map."""
    if getattr(loaded, "id_map", None) is None:
        return {}
    one_frame = _one_frame_ids(_SPACE_GAMES[scenario_format.id_space(loaded.source_format)].id)
    kinds = terrain_palette.TREE_UNIT_IDS | unit_kind.eye_candy_consts()
    overrides: dict[tuple[int, int], float] = {}
    for player_id, (units, stored) in enumerate(zip(loaded.unit_manager.units, loaded.stored_ids, strict=True)):
        for i, (unit, own) in enumerate(zip(units, stored, strict=True)):
            const = unit.unit_const
            if const == own or own not in one_frame or float(unit.rotation) != 0.0:
                continue
            if const not in kinds or not unit_variant.is_cyclable(const):
                continue
            overrides[(player_id, i)] = float(_mix(int(unit.reference_id)) % unit_variant.variant_count_for(const))
    return overrides


@dataclasses.dataclass(frozen=True)
class CopyView:
    """What a copy out of a mapped document writes instead of the stored values
    (TASK-766): `terrain` stored id -> the map's id; the rest keyed by id(unit),
    live only while the document's units are. `rotation`/`frame` are the drawn
    variant, `status` the status a copy takes."""

    terrain: dict[int, int]
    no_row: frozenset[int]
    fallback: frozenset[int]
    rotation: dict[int, float]
    frame: dict[int, int]
    status: dict[int, int]

    def counts(self, units) -> tuple[int, int]:
        """(units of `units` left out for having no row, units shown as the nearest kind)."""
        keys = [id(u) for u in units]
        return sum(1 for k in keys if k in self.no_row), sum(1 for k in keys if k in self.fallback)


# GAIA status 7 (trees, decor in AoE:DE and AoE1 files) copies as 2: AoE2:DE stores 7 on no GAIA tree or decor (TASK-766).
COPIED_STATUS = {7: 2}


def copy_view(loaded) -> CopyView | None:
    """The CopyView of `loaded` while a map shows it, None when none is applied.
    Raises ValueError outside a view-only legacy document in another game's id
    space, as apply() does. One of AGENTS.md's exceptions to "verbatim": the
    drawn variant is copied as the unit's rotation (and frame, where it follows)."""
    _check(loaded)
    if getattr(loaded, "id_map", None) is None:
        return None
    mapping = table(loaded.id_map)
    spread = drawn_variant_overrides(loaded)
    no_row, fallback, status = set(), set(), {}
    rotation: dict[int, float] = {}
    frame: dict[int, int] = {}
    for player_id, (units, stored) in enumerate(zip(loaded.unit_manager.units, loaded.stored_ids, strict=True)):
        for i, (unit, own) in enumerate(zip(units, stored, strict=True)):
            key = id(unit)
            if own not in mapping.ids:
                no_row.add(key)
            elif own in mapping.fallbacks:
                fallback.add(key)
            if (variant := spread.get((player_id, i))) is not None:
                rotation[key] = variant
                if unit_variant.frame_follows_variant(unit.unit_const):
                    frame[key] = int(variant)
            if player_id == 0 and unit.status in COPIED_STATUS:
                status[key] = COPIED_STATUS[unit.status]
    return CopyView(dict(mapping.terrains), frozenset(no_row), frozenset(fallback), rotation, frame, status)


def match_counts(loaded) -> tuple[int, int]:
    """(units the applied map shows only as the nearest kind, units it has no row
    for and leaves at their stored id); (0, 0) with no map applied."""
    if getattr(loaded, "id_map", None) is None:
        return 0, 0
    mapping = table(loaded.id_map)
    stored = [c for units in loaded.stored_ids for c in units]
    return sum(1 for c in stored if c in mapping.fallbacks), sum(1 for c in stored if c not in mapping.ids)
