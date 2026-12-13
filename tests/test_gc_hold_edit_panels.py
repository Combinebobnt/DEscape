"""The unit, Find and panel edit callbacks that hold gen 2 (gc_hold.editing(),
TASK-610) from their planning, not only inside the _unit_edit/_trigger_edit
seams, through a real offscreen ViewerWindow. A dialog's dwell (a warning, a
modal picker) stays outside the scope, and a first trigger parse (a gc_hold
reset) comes before the scope that follows it.
"""

from __future__ import annotations

import pytest
from test_find_dialog import _REF_ARCHER_P1, _REF_HOUSE, _owner, _window
from test_gc_hold_edit_sites import _closed_and_armed, _spy
from test_macro_mirror import VALUES, _drive, _set, _state, windows  # noqa: F401 (windows is a fixture)
from test_region_rotate import _close
from test_trigger_edit_contract import TRIGGER_FIXTURE, _name_spec

from descape import gc_hold

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


@pytest.fixture(autouse=True)
def _edit_hold():
    if not gc_hold._edit_supported():
        pytest.skip("edit hold not enabled on this interpreter")
    gc_hold.reset()
    yield
    gc_hold.reset()


@pytest.fixture
def units():
    window, boxes = _window()
    window._ensure_unit_edits()  # the lazy build's own warm is not what these pin
    gc_hold.reset()
    yield window, boxes
    _close(window)


def test_finds_reassign_holds_from_its_planning(units, monkeypatch) -> None:
    window, _boxes = units
    seen: list = []
    _spy(window, "_find_entries", seen, "plan", monkeypatch)
    _spy(window, "_unit_edit", seen, "write", monkeypatch)
    window._find_reassign_keys([(1, _REF_HOUSE)], 3)
    assert _owner(window, _REF_HOUSE) == 3
    assert [tag for tag, _ in seen][:2] == ["plan", "write"] and all(held for _t, held in seen), seen
    _closed_and_armed()


def test_finds_delete_holds_its_preflight(units, monkeypatch) -> None:
    window, _boxes = units
    seen: list = []
    _spy(window, "_delete_preflight", seen, "preflight", monkeypatch)
    _spy(window, "_report_delete", seen, "report", monkeypatch)
    assert window._find_delete_keys([(1, _REF_ARCHER_P1)])[0] == 1
    assert seen == [("preflight", True), ("report", True)], seen
    _closed_and_armed()


def test_a_text_replace_pattern_error_warns_outside_the_scope(monkeypatch) -> None:
    from descape import find_triggers

    window, boxes = _window()
    try:
        window.load_scenario(TRIGGER_FIXTURE)
        gc_hold.reset()
        depth_at_warn: list = []
        boxes_warn = boxes.warn
        window._warn = lambda *a: (depth_at_warn.append(gc_hold._edit_depth), boxes_warn(*a))

        def bad(*_a, **_k):
            assert gc_hold._edit_depth > 0, "planning ran outside the scope"
            raise find_triggers.FindPatternError("bad group")

        monkeypatch.setattr(find_triggers, "plan_text_replace", bad)
        assert window._find_text_replace([], "a", False, False, "b") == {}
        assert depth_at_warn == [0] and boxes.warned[-1] == ("Replace text", "bad group")
        _closed_and_armed()
    finally:
        _close(window)


def test_a_panel_field_after_the_first_parse_still_holds_its_write(monkeypatch) -> None:
    """set_trigger_field()'s first _ensure_trigger_edits() parses (a reset):
    the write that follows is still inside a scope."""
    window = conftest.shown_window()
    try:
        window.load_scenario(TRIGGER_FIXTURE)
        assert window.trigger_edits is None
        seen: list = []
        real_hold = window.map_view.hold_preframes

        def hold_preframes(on):
            if not on:  # the parse's finally, before its repoll can start a warm that engages a hold
                seen.append(("parsed", gc_hold._edit_depth > 0 and gc_hold.is_engaged()))
            return real_hold(on)

        monkeypatch.setattr(window.map_view, "hold_preframes", hold_preframes)
        _spy(window, "_trigger_edit", seen, "write", monkeypatch)
        window.set_trigger_field(0, _name_spec(), "Renamed")
        assert seen == [("parsed", True), ("write", True)], seen
        _closed_and_armed()
    finally:
        _close(window)


def test_a_first_selection_transform_holds_its_lift_capture(monkeypatch) -> None:
    from test_macro_selection import _TRACK, PAIR, _select
    from test_macro_selection import _window as _selection_window

    from descape import region_transform

    window = _selection_window()
    _TRACK.remove(window)  # closed here; left in, that module's next teardown closes it again
    try:
        _select(window, PAIR)
        window.reset_tool_options_to({**window.tool_option_values(), "free_placement": True})
        gc_hold.reset()
        seen: list = []
        _spy(window, "_units_lift", seen, "lift", monkeypatch)
        _spy(window, "_lift_step", seen, "step", monkeypatch)
        window.on_selection_transform(region_transform.ROTATE_CW)
        assert seen == [("lift", True), ("step", True)], seen
        _closed_and_armed()
    finally:
        _close(window)


def test_mirrors_buttons_still_click_and_hold_their_edit(windows, monkeypatch) -> None:  # noqa: F811
    """Through the real clicked(bool) signal: a scope decorator on a slot made
    PyQt pass `checked` into a wrapper that cannot drop it (a TypeError)."""
    window = windows()
    start = _state(window)
    seen: list = []
    _spy(window, "on_mirror", seen, "mirror", monkeypatch)

    def preview_then_apply(dialog):
        _set(dialog, VALUES)
        dialog.preview_button.click()
        seen.append(("previewed", _state(window) != start))
        dialog.apply_button.click()

    _drive(monkeypatch, preview_then_apply)
    window._show_mirror_dialog()
    assert seen == [("mirror", True), ("previewed", True)], seen
    assert _state(window) != start
    _closed_and_armed()


def test_a_structural_trigger_edit_holds_from_its_planning(monkeypatch) -> None:
    window = conftest.shown_window()
    try:
        window.load_scenario(TRIGGER_FIXTURE)
        window._ensure_trigger_edits()
        gc_hold.reset()
        n = len(window.trigger_edits.manager().triggers)
        seen: list = []
        _spy(window, "_ensure_trigger_edits", seen, "model", monkeypatch)
        _spy(window, "_trigger_edit", seen, "write", monkeypatch)
        window.trigger_structural_edit("copy", [0])
        assert len(window.trigger_edits.manager().triggers) == n + 1
        assert seen and seen[0][0] == "model" and all(held for _t, held in seen), seen
        _closed_and_armed()
    finally:
        _close(window)
