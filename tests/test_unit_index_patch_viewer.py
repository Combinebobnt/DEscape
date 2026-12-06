"""TASK-764: a single Delete or Cut, and the undo and redo of a unit edit in
Units mode, patch the pick index in place instead of rebuilding it, and the
patched index answers as a fresh build_index() of the edited scenario does."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt
from test_terrain_units_viewer import _splice_any_batch
from test_unit_clipboard_viewer import _paste_at
from test_unit_index_splice import assert_rank_equivalent
from unit_edit_viewer_helpers import (
    _PLACE_CONST,
    _REF_ARCHER_P1,
    _REF_WALL,
    _close,
    _hide_garrisoned,
    _no_install_env,  # noqa: F401 (an autouse fixture)
    _select,
    _window,
)

from descape import unit_pick

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_BUILD = unit_pick.build_index


@pytest.fixture
def builds(monkeypatch) -> list[int]:
    """Counts build_index() calls; the real function still runs. The fixture
    holds too few units for Flat's undo to splice, so the cost ratio is off."""
    _splice_any_batch(monkeypatch)
    calls: list[int] = []

    def counting(*args, **kwargs):
        calls.append(1)
        return _BUILD(*args, **kwargs)

    monkeypatch.setattr(unit_pick, "build_index", counting)
    return calls


def _assert_fresh(window) -> None:
    assert_rank_equivalent(window.map_view._unit_index, _BUILD(window.scenario, window._unit_filter))


def _key_of(window, reference_id: int) -> tuple[int, int]:
    return next(
        (p, u.reference_id)
        for p, units in enumerate(window.scenario.unit_manager.units)
        for u in units
        if u.reference_id == reference_id
    )


def test_a_single_delete_and_its_undo_and_redo_patch_the_index(builds) -> None:
    window = _window()
    try:
        (entry,) = _select(window, _REF_ARCHER_P1)
        key = unit_pick.unit_key(entry.player_id, entry.unit)
        order = entry.order
        window.map_view._update_unit_hover(entry)
        builds.clear()

        window.on_unit_delete(Qt.NoModifier)
        assert builds == []
        assert key not in window.map_view._unit_index.by_key
        assert window.map_view._unit_hover_key is None
        assert key not in window._selection
        _assert_fresh(window)

        window.undo()
        assert builds == []
        assert window.map_view._unit_index.by_key[key].order == order, "the undo did not reuse the slot"
        _assert_fresh(window)

        window.redo()
        assert builds == []
        _assert_fresh(window)
    finally:
        _close(window)


def test_a_wall_delete_patches_the_index(builds) -> None:
    window = _window()
    try:
        _select(window, _REF_WALL)
        builds.clear()
        window.on_unit_delete(Qt.NoModifier)
        assert builds == []
        _assert_fresh(window)
        window.undo()
        assert builds == []
        _assert_fresh(window)
    finally:
        _close(window)


def test_the_tile_under_a_deleted_unit_picks_as_a_fresh_build_does() -> None:
    window = _window()
    try:
        (entry,) = _select(window, _REF_ARCHER_P1)
        tx, ty = entry.own_x, entry.own_y
        window.on_unit_delete(Qt.NoModifier)
        mm = window.scenario.map_manager
        tile_px = window.map_view._tile_pixels
        fresh = _BUILD(window.scenario, window._unit_filter)
        for sx in range(tx * tile_px, (tx + 1) * tile_px, max(1, tile_px // 4)):
            for sy in range(ty * tile_px, (ty + 1) * tile_px, max(1, tile_px // 4)):
                args = (sx, sy, tile_px, mm.map_width, mm.map_height)
                got = unit_pick.pick_unit(window.map_view._unit_index, "flat", *args)
                want = unit_pick.pick_unit(fresh, "flat", *args)
                assert (got and unit_pick.unit_key(got.player_id, got.unit)) == (
                    want and unit_pick.unit_key(want.player_id, want.unit)
                )
    finally:
        _close(window)


def test_an_undone_nudge_patches_and_drops_the_hover(builds) -> None:
    window = _window()
    try:
        (entry,) = _select(window, _REF_ARCHER_P1)
        assert window.on_unit_nudge(1, 0, Qt.NoModifier)
        moved = window.map_view._unit_index.by_key[unit_pick.unit_key(entry.player_id, entry.unit)]
        window.map_view._update_unit_hover(moved)
        builds.clear()
        window.undo()
        assert builds == []
        assert window.map_view._unit_hover_key is None
        _assert_fresh(window)
    finally:
        _close(window)


def test_an_undone_place_patches_the_index(builds) -> None:
    window = _window()
    try:
        placed_before = sum(len(units) for units in window.scenario.unit_manager.units)
        window.units_panel.select_object(_PLACE_CONST)
        window.on_unit_place(window.map_view._tile_polygon(40, 40).boundingRect().center(), None)
        assert sum(len(units) for units in window.scenario.unit_manager.units) == placed_before + 1
        builds.clear()
        window.undo()
        assert builds == []
        _assert_fresh(window)
        window.redo()
        assert builds == []
        _assert_fresh(window)
    finally:
        _close(window)


def test_a_cut_then_same_document_paste_ranks_the_pasted_unit_last() -> None:
    window = _window()
    try:
        _select(window, _REF_ARCHER_P1)
        window.cut_units()
        (pasted,) = _paste_at(window, (60, 70))
        assert pasted.reference_id == _REF_ARCHER_P1
        index = window.map_view._unit_index
        player = _key_of(window, _REF_ARCHER_P1)[0]
        mine = sorted((e for e in index.live() if e.player_id == player), key=lambda e: e.rank)
        assert mine[-1].unit is pasted
        _assert_fresh(window)
    finally:
        _close(window)


def test_an_undo_after_a_filter_toggle_still_matches(builds) -> None:
    window = _window()
    try:
        _select(window, _REF_ARCHER_P1)
        window.on_unit_delete(Qt.NoModifier)
        _hide_garrisoned(window)
        assert not window.map_view._unit_index.freed
        builds.clear()
        window.undo()
        assert builds == []
        _assert_fresh(window)
    finally:
        _close(window)


def test_a_delete_past_the_tombstone_cap_rebuilds_and_drops_the_eyedrop_cycle(builds) -> None:
    window = _window()
    try:
        _select(window, _REF_ARCHER_P1)
        window.map_view._eyedrop_cycle = object()
        window.map_view._unit_index.tombstones = 1024
        builds.clear()
        window.on_unit_delete(Qt.NoModifier)
        assert builds == [1]
        assert window.map_view._eyedrop_cycle is None
        _assert_fresh(window)
    finally:
        _close(window)


def test_a_patched_delete_drops_the_eyedrop_cycle(builds) -> None:
    window = _window()
    try:
        _select(window, _REF_ARCHER_P1)
        window.map_view._eyedrop_cycle = object()
        builds.clear()
        window.on_unit_delete(Qt.NoModifier)
        assert builds == []
        assert window.map_view._eyedrop_cycle is None
    finally:
        _close(window)
