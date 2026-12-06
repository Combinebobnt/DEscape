"""Smaller base tiles for selected quick-suite render oracles, not lower graphics quality."""

from collections.abc import Set as AbstractSet

from testkit.render_family import set_render_global

HALF_TILE_MARK = "half_tile_px"
DEFAULT_TILE_MARK = "default_tile_px"
DEFAULT_TILE_OPTION = "--default-tile-px"


def use_half_tile_px(markers: AbstractSet[str], *, default_tile_px: bool) -> bool:
    return not default_tile_px and HALF_TILE_MARK in markers and markers.isdisjoint({DEFAULT_TILE_MARK, "slow", "corpus"})


def set_half_tile_px(monkeypatch) -> None:
    set_render_global(monkeypatch, "SMALL_MAP_TILE_PIXELS", 32)
