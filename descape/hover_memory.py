"""The last map tile the pointer rested on, kept once it leaves the map (TASK-726).

A menu pick moves the pointer off the map, crossing tiles on the way to the menu
bar; only a tile held for `settle_s` counts, so a crossed one never replaces it."""

from __future__ import annotations

import time

SETTLE_S = 0.25


class HoverMemory:
    def __init__(self, settle_s: float = SETTLE_S, clock=time.monotonic) -> None:
        self.settle_s = settle_s
        self.clock = clock
        self.last: tuple[int, int] | None = None
        self._tile: tuple[int, int] | None = None
        self._since = 0.0

    def move(self, tile: tuple[int, int] | None) -> None:
        if tile == self._tile:
            return
        now = self.clock()
        if self._tile is not None and now - self._since >= self.settle_s:
            self.last = self._tile
        self._tile, self._since = tile, now

    def clear(self) -> None:
        self.last = self._tile = None
