"""Each turn, flip and move of a just-pasted region is its own undo step
(TASK-748), through a real offscreen ViewerWindow: undo takes back one step
and leaves the paste live where it was, redo walks forward the same way, and
the render matches a fresh one after each.

Built on tests/test_region_rotate.py's helpers (the blank template, the Select
tool, Copy then Paste) and tests/test_region_paste_render.py's Stepped
elevation paste. Every ViewerWindow() here must call edit_history.mark_saved()
before close().
"""

from __future__ import annotations

import numpy as np
import pytest
from test_region_move import _drag_region, _paint
from test_region_paste_render import _canvas, _seeded_window
from test_region_paste_render import _fresh as _fresh_stepped
from test_region_paste_render import _paste as _paste_seeded
from test_region_rotate import _close, _paste, _setup, _tiles, _units
from test_region_select import _select_window
from test_tool_edit_rollback import arm, assert_next_edit_works, assert_rolled_back, snapshot

from descape import region_clipboard, region_transform

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_LABELS = ["Paste Region", "Rotate Pasted Region ↻", "Flip Pasted Region West ↔ North", "Move Pasted Region"]


def _state(window) -> tuple:
    """The document near the paste, the selection, and the armed paste's placement (None when lapsed)."""
    armed = window._paste_move
    placement = None if armed is None else (armed.anchor, armed.element, armed.pivot2)
    return _tiles(window), _units(window), window._region, placement


def _four_steps(window) -> list[tuple]:
    """Paste, ↻, flip West ↔ North, then a drag of (+3, +2): the state after each."""
    _paste(window)
    seen = [_state(window)]
    window.rotate_cw_action.trigger()
    seen.append(_state(window))
    window.flip_horizontal_action.trigger()
    seen.append(_state(window))
    anchor = window._paste_move.anchor
    _drag_region(window, (anchor[0] + 1, anchor[1] + 1), (anchor[0] + 4, anchor[1] + 3))
    seen.append(_state(window))
    return seen


def _armed_selected(window) -> bool:
    state = window._paste_move
    return (
        state is not None
        and window._paste_armed()
        and window._region == window._pasted_region(state.block, *state.anchor)
        and window.map_view._region_movable
    )


def test_paste_turn_flip_move_are_four_records_each_undone_and_redone_alone():
    window = _select_window()
    try:
        _setup(window)
        base = _state(window)
        depth = len(window.edit_history.records)
        seen = _four_steps(window)
        assert [r.label for r in window.edit_history.records[depth:]] == _LABELS
        assert len({str(s) for s in seen}) == 4, "each step changed the document"
        for k in (2, 1, 0):
            window.undo()
            assert _state(window) == seen[k], f"undo to step {k}"
            assert _armed_selected(window), f"step {k} is not armed with its placement selected"
        window.undo()
        assert _state(window)[:2] == base[:2]
        assert window._paste_move is None
        for k in range(4):
            window.redo()
            assert _state(window) == seen[k], f"redo to step {k}"
            assert _armed_selected(window)
        window.on_region_transform(region_transform.ROTATE_CCW)
        assert window.edit_history.peek_undo().label == "Rotate Pasted Region ↺", "a redone step is live again"
    finally:
        _close(window)


def test_a_turn_after_an_undo_drops_the_redo_tail():
    window = _select_window()
    try:
        _setup(window)
        depth = len(window.edit_history.records)
        _paste(window)
        window.rotate_cw_action.trigger()
        window.flip_horizontal_action.trigger()
        window.undo()
        window.rotate_ccw_action.trigger()
        assert [r.label for r in window.edit_history.records[depth:]] == [
            "Paste Region", "Rotate Pasted Region ↻", "Rotate Pasted Region ↺",
        ]
        assert not window.edit_history.can_redo
        assert window._paste_move.element == "id"
    finally:
        _close(window)


def test_four_quarter_turns_then_three_undos_equal_the_paste_and_one_turn():
    window = _select_window()
    try:
        _setup(window)
        _paste(window)
        window.rotate_cw_action.trigger()
        once = _state(window)
        for _ in range(3):
            window.rotate_cw_action.trigger()
        for _ in range(3):
            window.undo()
        assert _state(window) == once
    finally:
        _close(window)


def test_a_save_after_a_turn_then_a_flip_then_its_undo_reads_clean():
    window = _select_window()
    try:
        _setup(window)
        _paste(window)
        window.rotate_cw_action.trigger()
        window.edit_history.mark_saved()
        window.flip_horizontal_action.trigger()
        assert window.edit_history.is_dirty
        window.undo()
        assert not window.edit_history.is_dirty
        assert _armed_selected(window)
    finally:
        _close(window)


def test_another_edit_after_a_turn_then_its_undo_leaves_the_paste_lapsed():
    window = _select_window()
    try:
        _setup(window, units=False)
        _paste(window)
        window.rotate_cw_action.trigger()
        _paint(window, 80, 80, 81, 81, 15)
        assert window._paste_move is None
        window.undo()
        assert window.edit_history.peek_undo().label == "Rotate Pasted Region ↻"
        assert window._paste_move is None
        window.undo()
        assert window._paste_move is None, "the chain was dropped with the other edit"
    finally:
        _close(window)


def test_a_history_jump_onto_a_step_rearms_it():
    window = _select_window()
    try:
        _setup(window)
        depth = len(window.edit_history.records)
        seen = _four_steps(window)
        window._on_history_jump(depth + 2)  # back over the move and the flip, onto the turn
        assert _state(window) == seen[1]
        assert _armed_selected(window)
        window._on_history_jump(depth)  # before the paste
        assert window._paste_move is None
        window._on_history_jump(depth + 4)
        assert _state(window) == seen[3]
        assert _armed_selected(window)
    finally:
        _close(window)


def test_a_flip_that_lands_the_same_block_writes_nothing_and_keeps_its_element():
    window = _select_window()
    try:
        _setup(window, size=(1, 1), units=False)
        _paste(window)
        depth = len(window.edit_history.records)
        window.flip_horizontal_action.trigger()
        assert len(window.edit_history.records) == depth
        assert window.status_log.toPlainText().splitlines()[-1].endswith("(no change)")
        assert window._paste_move.element == region_transform.FLIP_WEST_NORTH
        assert _armed_selected(window)
    finally:
        _close(window)


def test_a_flip_that_clipping_lands_the_same_discards_its_repaste_uncounted():
    """A 2x2 block of rows [A, A], [B, C] pasted on the map's last corner tile
    lands only its A; flipped West ↔ North (x mirrored) it is a different
    block that lands the same A, so the re-paste is discarded unapplied
    (EditHistory.discard_top()) and a running recording counts nothing."""
    window = _select_window()
    try:
        _setup(window, size=(2, 2), units=False)
        mm = window.scenario.map_manager
        _paste(window, at=(mm.map_width - 1, mm.map_height - 1))
        records = list(window.edit_history.records)
        before = _tiles(window, mm.map_width - 4, mm.map_height - 4, mm.map_width, mm.map_height)
        window._macro_recorder.start(window.edit_history, "aoe2", False, (mm.map_width, mm.map_height))
        try:
            window.flip_horizontal_action.trigger()
            assert window._paste_move.block != window._paste_move.source, "the flip did not change the block"
            assert window.edit_history.records == records
            assert _tiles(window, mm.map_width - 4, mm.map_height - 4, mm.map_width, mm.map_height) == before
            assert window.status_log.toPlainText().splitlines()[-1].endswith("(no change)")
            assert window._paste_move.element == region_transform.FLIP_WEST_NORTH and _armed_selected(window)
            assert window._macro_recorder.peek().unrecorded == ()
        finally:
            window._macro_recorder.stop()
        window.flip_horizontal_action.trigger()
        assert window._paste_move.element == "id"
    finally:
        _close(window)


# -- a raising re-paste: the document and history as before the step (TASK-503's shape) --


@pytest.mark.parametrize("half", ["units", "tiles", "compose"])
def test_a_step_whose_repaste_raises_after_a_turn_puts_the_turn_back_armed(half, monkeypatch) -> None:
    """After a turn the armed record is the step's, not the paste's. A raise
    in the unit half rolls its own writes back; one in the tile half has
    already pushed a partial tile record, and one composing the step record
    finds the whole re-paste on top: either is undone and dropped."""
    from descape import edit_history

    window = _seeded_window(83)
    try:
        _paste_seeded(window)
        window.on_region_transform(region_transform.ROTATE_CW)
        state = window._paste_move
        assert state is not None and state.record is not state.whole
        if half == "units":
            calls = arm(monkeypatch, window.unit_edits, "add", on_call=2)
        elif half == "tiles":
            calls = arm(monkeypatch, region_clipboard, "paste_terrain", through=True)
        else:
            calls = arm(monkeypatch, edit_history, "compose_from_base")
        then = snapshot(window)
        _canvas(window)
        with pytest.raises(RuntimeError, match="armed"):
            window.on_region_move(3, 0)
        assert calls[0] >= 1
        assert_rolled_back(window, then)
        assert window._paste_move is state
        assert window._region == window._pasted_region(state.block, *state.anchor)
        window.on_region_move(3, 0)  # the armed method raises once only, never monkeypatch.undo()
        assert window.edit_history.peek_undo().label == "Move Pasted Region", "the paste stays live after the raise"
        assert_next_edit_works(window)
    finally:
        window.edit_history.mark_saved()
        window.close()


# -- the render after each undo and redo -------------------------------------------


def _fresh_flat(window) -> np.ndarray:
    from descape.render_cache import FlatChunkCache

    cache = window._cache
    fresh = FlatChunkCache(
        window.scenario, cache.tile_px, sprites=cache.sprites_enabled, unit_filter=cache.unit_filter,
        layers=cache.layers,
    )
    fresh.set_grid(cache.grid)
    canvas_w, canvas_h = fresh.canvas_dims(0)
    return fresh.render_rect(0, 0, canvas_w, canvas_h, mip=0)


@pytest.mark.parametrize("style", ["Stepped", "Flat"])
def test_each_step_undo_and_redo_matches_a_fresh_render(style) -> None:
    from descape.render_cache import FlatChunkCache

    window = _seeded_window(83)
    try:
        if style == "Flat":
            window.iso_action.setChecked(False)
            window.terrain_style_combo.setCurrentText("Flat")
            assert isinstance(window._cache, FlatChunkCache)
        fresh = _fresh_flat if style == "Flat" else _fresh_stepped
        _canvas(window)
        _paste_seeded(window)
        window.on_region_transform(region_transform.ROTATE_CW)
        window.on_region_transform(region_transform.FLIP_WEST_SOUTH)
        window.on_region_move(5, 2)
        moves = [("undo", window.undo)] * 4 + [("redo", window.redo)] * 4
        for k, (name, act) in enumerate(moves):
            _canvas(window)  # resident before the move, so a stale chunk shows rather than redrawing fresh
            act()
            assert np.array_equal(_canvas(window), fresh(window)), f"{name} {k}: differs from a fresh render"
    finally:
        window.edit_history.mark_saved()
        window.close()


def test_a_move_onto_tiles_that_already_match_is_a_step_and_the_next_move_starts_from_nothing():
    """A tile-only block of A dragged back onto the A it was copied from
    changes nothing there, yet the paste left its old place: the step is the
    pure reverse of the paste and arms with no whole, so the next move skips
    the rewind and its step is the new placement alone."""
    from descape.render_cache import FlatChunkCache

    window = _select_window()
    try:
        window.iso_action.setChecked(False)
        assert isinstance(window._cache, FlatChunkCache)
        _paint(window, 10, 10, 12, 12, 2)
        window.on_region_selected((10, 10, 12, 12))
        window.copy_region()
        depth = len(window.edit_history.records)

        def grid():
            return _tiles(window, 5, 5, 30, 30)

        base = grid()
        window.on_hover((20, 20))
        window.paste_region()
        seen = [((20, 20), grid())]
        _canvas(window)
        _drag_region(window, (20, 20), (10, 10))
        assert window._paste_move.whole is None and window._paste_move.anchor == (10, 10)
        assert grid() == base, "the paste left (20, 20) and (10, 10) already held its tiles"
        seen.append(((10, 10), grid()))
        assert np.array_equal(_canvas(window), _fresh_flat(window)), "the first move differs from a fresh render"
        _drag_region(window, (10, 10), (14, 16))
        assert window._paste_move.anchor == (14, 16) and window._paste_move.whole is not None
        seen.append(((14, 16), grid()))
        assert np.array_equal(_canvas(window), _fresh_flat(window)), "the second move differs from a fresh render"
        assert [r.label for r in window.edit_history.records[depth:]] == ["Paste Region"] + ["Move Pasted Region"] * 2
        assert seen[2][1] != base and seen[0][1] != base

        for anchor, expected in reversed(seen[:-1]):
            _canvas(window)
            window.undo()
            assert grid() == expected and window._paste_move.anchor == anchor and _armed_selected(window)
            assert np.array_equal(_canvas(window), _fresh_flat(window)), f"undo to {anchor}"
        window.undo()
        assert grid() == base and window._paste_move is None
        for anchor, expected in seen:
            _canvas(window)
            window.redo()
            assert grid() == expected and window._paste_move.anchor == anchor and _armed_selected(window)
            assert np.array_equal(_canvas(window), _fresh_flat(window)), f"redo to {anchor}"
    finally:
        _close(window)


@pytest.mark.parametrize("lapse", ["deselect", "select_all", "drag_select", "copy", "clipboard_activate"])
def test_a_users_lapse_before_an_undo_keeps_the_paste_lapsed(lapse):
    """Only an undo or redo within the chain re-arms: once the user's own
    gesture lapsed the paste, undoing its turn leaves it lapsed and the
    selection as that gesture left it."""
    window = _select_window()
    try:
        _setup(window, units=False)
        window.copy_region()  # a second clipboard entry, so the first can be activated
        first = window._clipboard_history.entries[0].entry_id
        _paste(window)
        window.rotate_cw_action.trigger()
        if lapse == "deselect":
            window.deselect()
        elif lapse == "select_all":
            window.select_all()
        elif lapse == "drag_select":
            _drag_region(window, (80, 80), (82, 82))
        elif lapse == "copy":
            window.copy_region()
        else:
            window._on_clipboard_activate(first)
        assert window._paste_move is None
        region = window._region
        window.undo()
        assert window.edit_history.peek_undo().label == "Paste Region"
        assert window._paste_move is None, "an undo re-armed a paste the user had lapsed"
        assert window._region == region
    finally:
        _close(window)


def test_a_rewind_that_raises_repaints_what_it_restored(monkeypatch) -> None:
    """The rewind calls the paste record's own undo, which raises plainly
    (never HistoryMoveFailed), here after restoring its tiles and units, so
    the canvas is refreshed wholesale and the paste lapses."""
    window = _seeded_window(83)
    try:
        _paste_seeded(window)
        calls = arm(monkeypatch, window._paste_move.whole, "undo", through=True)
        _canvas(window)
        with pytest.raises(RuntimeError, match="armed"):
            window.on_region_move(3, 0)
        assert calls == [1]
        assert window._paste_move is None and not window._paste_chain
        assert np.array_equal(_canvas(window), _fresh_stepped(window)), "stale pixels after a raising rewind"
    finally:
        window.edit_history.mark_saved()
        window.close()
