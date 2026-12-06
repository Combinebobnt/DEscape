"""Warm generated iso editor markers without making the level walk wait."""

from __future__ import annotations

import weakref
from concurrent.futures import ThreadPoolExecutor

from descape import asset_source, game_dataset, iso_geometry, terrain_palette, unit_kind, unit_sprites

# The GUI may join the texture or sprite prefetch pools. Never queue this work there.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="marker-prime")


def marker_keys(scenario, half_ws):
    """Snapshot the generated marker_for() arguments on the GUI thread."""
    invisible = unit_kind.invisible_consts()
    markers = set()
    for player, units in enumerate(scenario.unit_manager.units):
        for const in {unit.unit_const for unit in units} & invisible:
            category = unit_kind.invisible_category(const)
            # Revealers alone read install art. A racing LRU fill must never
            # restore pixels from the old install after its caches were cleared.
            if category is not None and category != "revealer":
                markers.add((category, scenario.team_indices[player], terrain_palette.tile_span(const, (1, 1))))
    return tuple((category, team, half_w, span) for half_w in sorted(set(half_ws))
                 for category, team, span in sorted(markers))


def _generation() -> tuple[int, int]:
    return asset_source.install_generation(), game_dataset.generation()


def _prime(keys, generation) -> None:
    for key in keys:
        if _generation() != generation:
            break
        unit_sprites.marker_for(*key)


class MarkerPrimer:
    """One window's current ladder. The worker owns keys, not the map or cache."""

    def __init__(self) -> None:
        self._signature = None
        self._request = None
        self._future = None

    def queue(self, cache, scenario) -> None:
        half_ws = tuple(iso_geometry.half_dims(cache.mip_tile_px(mip))[0] for mip in cache.mip_levels())
        if len(half_ws) <= 1:
            return
        generation = _generation()
        signature = (weakref.ref(cache), half_ws, generation, scenario.unit_gen, scenario.team_indices)
        if signature == self._signature:
            return
        self._signature = signature
        keys = marker_keys(scenario, half_ws)
        request = (keys, generation)
        if request == self._request:
            return  # A move or other edit that leaves the keys alone needs no new job.
        self._request = request
        if self._future is not None:
            self._future.cancel()  # Drop superseded work that hasn't started. Never join.
        self._future = _pool.submit(_prime, keys, generation) if keys else None
