"""One sprite walk's constants (TASK-031.24): per-player team, colour and art, per-const flags, and
the walk's piece-list memo. Built when a walk starts and dropped when it returns, so it adds no
invalidation rule: everything it holds is a memo invariant or already in SpriteMemo's key."""

from __future__ import annotations

from collections.abc import Callable

from descape import unit_sprites
from descape.render_units import player_art_for

ConstRecord = tuple  # (span, own_point, overlay, is_tree, is_hero, is_wall, is_draped)


def pieces_are_seeded(unit_const: int, art) -> bool:
    """Whether any piece `unit_const` draws under `art` reads sprite_pieces_for()'s seed: only a
    composite's `"seeded"` piece does (unit_sprites._dispatched_frame()). The entry's own flag is
    checked too, though no single-graphic path passes the seed on."""
    entry = unit_sprites._entry_for_art(unit_const, art)
    if entry is None:
        return False
    return bool(entry.get("seeded")) or any(piece.get("seeded") for piece in entry.get("pieces") or ())


class WalkContext:
    """The per-walk constants _resolve_unit_sprite() and _sprite_memo_key() read instead of
    re-deriving them per unit. `const_record` builds one const's ConstRecord (render_sprites
    owns the helpers it calls)."""

    __slots__ = ("_pieces", "_record_for", "_records", "_seeded", "arts", "flag_hosts", "player_colors", "team_indices")

    def __init__(self, scenario, flag_hosts: frozenset[int], const_record: Callable[[int], ConstRecord]):
        self.team_indices = scenario.team_indices
        self.player_colors = scenario.player_colors
        self.arts = [player_art_for(scenario, p) for p in range(len(scenario.unit_manager.units))]
        self.flag_hosts = flag_hosts
        self._record_for = const_record
        self._records: dict[int, ConstRecord] = {}
        self._pieces: dict[tuple, list] = {}
        self._seeded: dict[tuple, bool] = {}

    def const(self, unit_const: int) -> ConstRecord:
        record = self._records.get(unit_const)
        if record is None:
            record = self._records[unit_const] = self._record_for(unit_const)
        return record

    def pieces(
        self, unit_const: int, rotation: float, team_index: int, half_w: int, tree_scale: float,
        seed: int | None, hero_glow: bool, art, alpha: float,
    ) -> list:
        """sprite_pieces_for()'s result, once per distinct argument tuple. The seed is keyed only
        for seeded art: elsewhere it never reaches the output, and keying it would never hit.
        Callers treat the list as read-only."""
        seeded = self._seeded.get((unit_const, art))
        if seeded is None:
            seeded = self._seeded[(unit_const, art)] = pieces_are_seeded(unit_const, art)
        key = (unit_const, rotation, team_index, half_w, tree_scale, seed if seeded else None, hero_glow, art, alpha)
        hit = self._pieces.get(key)
        if hit is None:
            hit = self._pieces[key] = unit_sprites.sprite_pieces_for(
                unit_const, rotation, team_index, half_w, tree_scale, seed,
                hero_glow=hero_glow, art=art, alpha=alpha,
            )
        return hit
