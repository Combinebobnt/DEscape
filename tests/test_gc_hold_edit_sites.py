"""The GUI edit transactions that hold gen 2 (gc_hold.editing(), TASK-610),
through a real offscreen ViewerWindow: each spy records whether an edit scope
was open at an early (planning or first mutation) and a late (refresh)
phase of the handler, not just at the history push. After the handler the
scope is closed and the idle collect armed, so nothing pins the hold.

Built on tests/test_region_rotate.py's helpers. Every window here must call
edit_history.mark_saved() before close() (_close).
"""

from __future__ import annotations

import pytest
from test_region_rotate import _close, _paste, _setup
from test_region_select import _select_window

from descape import gc_hold
from testkit.viewer_family import set_viewer_global, viewer_global

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _spy(obj, name: str, seen: list, tag: str, monkeypatch) -> None:
    real = getattr(obj, name)

    def spied(*a, **k):
        seen.append((tag, gc_hold._edit_depth > 0 and gc_hold.is_engaged()))
        return real(*a, **k)

    monkeypatch.setattr(obj, name, spied)


def _closed_and_armed() -> None:
    assert gc_hold._edit_depth == 0, "a scope was left open"
    assert gc_hold._last_edit is not None, "the exit did not stamp a completion"
    assert gc_hold._timer is not None and gc_hold._timer.isActive(), "nothing will release the hold"


@pytest.fixture
def window(monkeypatch):
    if not gc_hold._edit_supported():
        pytest.skip("edit hold not enabled on this interpreter")
    window = _select_window()
    _setup(window)
    gc_hold.reset()
    yield window
    gc_hold.reset()
    _close(window)


def test_paste_region_holds_from_the_write_through_the_selection_refresh(window, monkeypatch) -> None:
    seen: list = []
    _spy(window.edit_history, "begin_stroke", seen, "first write", monkeypatch)
    _spy(window, "on_region_selected", seen, "refresh", monkeypatch)
    _paste(window)
    assert seen and all(held for _tag, held in seen), seen
    assert {tag for tag, _ in seen} == {"first write", "refresh"}
    _closed_and_armed()


@pytest.mark.parametrize("action", ["undo", "redo"])
def test_undo_and_redo_hold_from_the_move_through_the_refresh(window, monkeypatch, action) -> None:
    _paste(window)
    if action == "redo":
        window.undo()
    gc_hold.reset()
    seen: list = []
    _spy(window.edit_history, action, seen, "move", monkeypatch)
    _spy(window, "_refresh_after_history_move", seen, "refresh", monkeypatch)
    _spy(window.map_view, "refresh_cliff_ghost", seen, "ghost", monkeypatch)
    getattr(window, action)()
    assert [tag for tag, _ in seen] == ["move", "refresh", "ghost"]
    assert all(held for _tag, held in seen), seen
    _closed_and_armed()


def test_a_history_jump_holds_through_its_refresh(window, monkeypatch) -> None:
    _paste(window)
    gc_hold.reset()
    seen: list = []
    _spy(window, "_refresh_after_history_move", seen, "refresh", monkeypatch)
    _spy(window.map_view, "refresh_cliff_ghost", seen, "ghost", monkeypatch)
    window._on_history_jump(window.edit_history.cursor - 1)
    assert [tag for tag, _ in seen] == ["refresh", "ghost"]
    assert all(held for _tag, held in seen), seen
    _closed_and_armed()


def test_a_pasted_regions_turn_holds_from_planning(window, monkeypatch) -> None:
    _paste(window)
    gc_hold.reset()
    seen: list = []
    _spy(window, "_paste_block_at", seen, "write", monkeypatch)
    _spy(window, "_lift_step", seen, "lift", monkeypatch)
    window.rotate_cw_action.trigger()
    assert seen and all(held for _tag, held in seen), seen
    _closed_and_armed()


def test_fill_holds_its_preflight_and_its_write_but_not_the_confirm(window, monkeypatch) -> None:
    from PyQt5.QtCore import Qt

    seen: list = []
    real_fill = viewer_global("fill_indices")
    set_viewer_global(monkeypatch, "fill_indices", lambda *a: (seen.append(("preflight", gc_hold._edit_depth > 0)), real_fill(*a))[1])
    _spy(window.edit_history, "begin_stroke", seen, "write", monkeypatch)
    # The dialog's dwell is outside every scope: the idle collect may run while it waits.
    monkeypatch.setattr(window, "_confirm_large", lambda *a: (seen.append(("confirm", gc_hold._edit_depth)), True)[1])
    set_viewer_global(monkeypatch, "TERRAIN_UNIT_CONFIRM_THRESHOLD", 0)
    monkeypatch.setattr(window, "_terrain_unit_boxes", lambda: (True, False))
    window._on_fill(60, 60, Qt.NoModifier)
    assert seen == [("preflight", True), ("confirm", 0), ("write", True)], seen
    _closed_and_armed()


def test_a_refused_paste_does_not_pin_the_hold(window) -> None:
    window.scenario, scenario = None, window.scenario
    try:
        window.paste_region()
    finally:
        window.scenario = scenario
    assert gc_hold._edit_depth == 0
    if gc_hold.is_engaged():
        assert gc_hold._timer.isActive(), "a refusal engaged a hold nothing will release"


def test_a_stroke_release_enters_the_scope_before_resuming_gc(window, monkeypatch) -> None:
    mv = window.map_view
    seen: list = []
    _spy(mv, "resume_stroke_gc", seen, "resume", monkeypatch)
    _spy(mv, "_on_stroke_end", seen, "stroke end", monkeypatch)
    mv._pause_gc_for_stroke()
    mv._stroke_active = True
    mv._end_stroke()
    assert [tag for tag, _ in seen] == ["resume", "stroke end"]
    assert all(held for _tag, held in seen), seen
    _closed_and_armed()


@pytest.mark.parametrize("fails", [False, True])
def test_a_script_run_holds_through_its_refresh_and_rollback(window, monkeypatch, fails) -> None:
    from descape import script_menu, scripting

    monkeypatch.setattr(script_menu, "show_error", lambda *a: None)
    seen: list = []
    _spy(window, "_refresh_after_history_move", seen, "refresh", monkeypatch)

    def body(editor):
        seen.append(("body", gc_hold._edit_depth > 0))
        tile = editor.tile(0, 0)
        tile.terrain_id = 2 if tile.terrain_id != 2 else 3
        if fails:
            raise RuntimeError("script error")

    run_fn = lambda run: scripting.call(body, run, title="t", label="Script t")  # noqa: E731
    outcome = window.run_code("t", "Script t", run_fn)
    assert outcome.ok != fails
    assert ("body", True) in seen and ("refresh", True) in seen, seen
    _closed_and_armed()


def test_a_macro_replay_stays_held_after_a_first_parse_reset(monkeypatch) -> None:
    """A step that first-parses triggers resets the hold mid-run: the next
    steps still run inside a (fresh) scope."""
    from test_macro_viewer import _macro, _quiet, _record

    from tests.conftest import close_window, terrain_edit_window

    if not gc_hold._edit_supported():
        pytest.skip("edit hold not enabled on this interpreter")
    recorder = terrain_edit_window()
    replay = terrain_edit_window()
    try:
        _quiet(recorder)
        _quiet(replay)
        recording = _record(recorder)
        seen: list = []
        real = replay._macro_run_step

        def step(ready, where):
            seen.append(gc_hold._edit_depth > 0 and gc_hold.is_engaged())
            if len(seen) == 1:  # what _run_first_trigger_parse() does around its parse
                gc_hold.reset(keep_edit=True)
                gc_hold.reengage_edit()
            return real(ready, where)

        monkeypatch.setattr(replay, "_macro_run_step", step)
        assert replay.run_macro(_macro(recording)).applied
        assert len(seen) == 5 and all(seen), seen
        _closed_and_armed()
    finally:
        gc_hold.reset()
        close_window(recorder)
        close_window(replay)
