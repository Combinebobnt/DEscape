"""The Cliff tool's Facing option (GH #44 tester suggestion): the Tool Options
combo, the Rotate actions and the wheel's rotate bindings that flip it, a
flip in the middle of a drag, and macro recording of all of it. The chain
rules themselves are tests/test_cliff_chain.py's."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt
from test_cliff_tool_viewer import _DEFAULT_CLIFF, _close, _last_status, _select_piece, _window
from test_macro_units import _macro
from test_macro_units import _window as _units_window
from test_region_rotate import _setup
from test_wheel_bindings import _bind, _paste_window, _wheel_xy

from descape import cliff_catalog, region_transform

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_ROTATE_ACTIONS = ("rotate_cw_action", "rotate_ccw_action", "rotate_cw_coarse_action", "rotate_ccw_coarse_action")
_THIN_EAST = 266  # the default family's 3x1 s3: the low ridge an east run lays back-facing


def _cliff_window():
    window = _window()
    _select_piece(window, _DEFAULT_CLIFF)
    window.cliff_action.setChecked(True)
    assert window._current_tool == "cliff"
    return window


def _facing(window) -> str:
    return window.cliff_facing_combo.currentData()


def _drag(window, tiles, between=None) -> None:
    """Press, move through `tiles`, release; `between(i)` runs before move i."""
    window.on_edit_stroke_start()
    for i, (x, y) in enumerate(tiles):
        if between is not None:
            between(i)
        window.on_edit_stroke_tiles([(x, y)], Qt.NoModifier)
    window.on_edit_stroke_end()


def _placed(window, count):
    return [u.unit_const for u in window.scenario.unit_manager.units[0][-count:]]


_EAST = [(x, 60) for x in range(60, 73)]


@pytest.mark.parametrize("name", _ROTATE_ACTIONS)
def test_each_rotate_action_flips_the_facing_under_the_cliff_tool(name):
    window = _cliff_window()
    try:
        action = getattr(window, name)
        assert action.isEnabled()
        assert not any(a.isVisible() for a in window._rotate_toolbar_actions), "the toolbar pair stays Units-only"
        assert _facing(window) == "front"
        action.trigger()
        assert _facing(window) == "back"
        assert _last_status(window) == "Cliff: next run back-facing"
        action.trigger()
        assert _facing(window) == "front"
        assert _last_status(window) == "Cliff: next run front-facing"
    finally:
        _close(window)


def test_the_rotate_actions_are_off_under_another_terrain_tool():
    window = _window()
    try:
        window.draw_action.setChecked(True)
        assert not any(getattr(window, name).isEnabled() for name in _ROTATE_ACTIONS)
    finally:
        _close(window)


def test_a_drag_after_a_flip_lays_the_thin_ridge():
    window = _cliff_window()
    try:
        _drag(window, _EAST)
        front = len(window.edit_history.records)
        assert set(_placed(window, 3)) == {_DEFAULT_CLIFF}
        window.rotate_cw_action.trigger()
        _drag(window, [(x, 80) for x, _ in _EAST])
        assert len(window.edit_history.records) == front + 1
        assert set(_placed(window, 3)) == {_THIN_EAST}
    finally:
        _close(window)


@pytest.mark.parametrize("how", ["action", "combo"])
def test_a_flip_mid_drag_re_lays_the_live_run_and_the_release_lays_it(how):
    """The ghost redraws at the flip, before the next move, and the release lays what it shows."""
    window = _cliff_window()
    try:
        shown = []
        real = window._show_cliff_run
        window._show_cliff_run = lambda stroke, *args: shown.append({n.unit_const for n in stroke.nodes()}) or real(
            stroke, *args
        )

        def flip(i):
            if i != 6:
                return
            shown.clear()
            if how == "action":
                window.rotate_ccw_action.trigger()
            else:
                window.cliff_facing_combo.setCurrentIndex(1)
            assert shown == [{_THIN_EAST}], "the ghost re-lays at the flip, before the next move"

        _drag(window, _EAST, between=flip)
        assert set(_placed(window, 3)) == {_THIN_EAST}
    finally:
        _close(window)


def test_an_armed_paste_turns_before_the_facing_flips():
    window = _paste_window(tool="cliff")
    try:
        element = window._paste_move.element
        window.rotate_cw_action.trigger()
        assert window._paste_move.element != element
        assert _facing(window) == "front"
    finally:
        _close(window)


def test_a_committed_region_does_not_turn_under_the_cliff_tool():
    from test_region_select import _select_window

    window = _select_window()
    try:
        _setup(window)
        region = window._region
        assert region is not None and window._region_rotate_target()
        window.cliff_action.setChecked(True)
        records = len(window.edit_history.records)
        window.rotate_cw_action.trigger()
        assert _facing(window) == "back"
        assert window._region == region
        assert len(window.edit_history.records) == records
    finally:
        _close(window)


@pytest.mark.parametrize("binding", ["rotate", "rotate_selection", "tool", "tool_selection"])
def test_each_rotate_capable_wheel_binding_flips_once_per_gesture(binding):
    window = _cliff_window()
    try:
        view = window.map_view
        _bind(window, plain=binding)
        for _ in range(3):
            assert _wheel_xy(view, (0, 120)).isAccepted()
        assert _facing(window) == "back", "a three-notch flick is one flip"
        view._cliff_wheel_t = float("-inf")  # a pause: the next notch is a new gesture
        _wheel_xy(view, (0, -120))
        assert _facing(window) == "front"
    finally:
        _close(window)


def test_the_wheel_turns_an_armed_paste_before_it_flips_the_facing():
    window = _paste_window(tool="cliff")
    try:
        _bind(window, plain="rotate")
        element = window._paste_move.element
        _wheel_xy(window.map_view, (0, 120))
        assert window._paste_move.element != element
        assert _facing(window) == "front"
    finally:
        _close(window)


def test_the_facing_combo_shows_only_on_the_cliff_row():
    window = conftest.shown_terrain_window()
    try:
        window.cliff_action.setChecked(True)
        assert window.cliff_facing_param_action.isVisible() and window.cliff_facing_combo.isEnabled()
        window.draw_action.setChecked(True)
        assert not window.cliff_facing_param_action.isVisible()
        assert not window.cliff_facing_combo.isEnabled()
    finally:
        _close(window)


@pytest.mark.parametrize("width", [1200, 1024])
def test_the_facing_combo_is_on_screen_in_the_default_and_a_narrow_window(width):
    """The Tool Options row is a fixed toolbar across the window, so its width is what
    can push the combo into the overflow menu; the widget itself must be showing."""
    window = conftest.shown_terrain_window(width=width)
    try:
        window.cliff_action.setChecked(True)
        from PyQt5.QtWidgets import QApplication

        QApplication.processEvents()
        combo = window.cliff_facing_combo
        assert combo.isVisible() and combo.width() >= combo.minimumSizeHint().width()
    finally:
        _close(window)


def test_a_sub_notch_wheel_event_does_not_flip():
    window = _cliff_window()
    try:
        _bind(window, plain="rotate")
        _wheel_xy(window.map_view, (0, 8))
        assert _facing(window) == "front"
        _wheel_xy(window.map_view, (0, 120))
        assert _facing(window) == "back"
    finally:
        _close(window)


# -- macros ------------------------------------------------------------------


_RUN = [[(60, 60)], [(63, 60)], [(66, 60)], [(69, 60)], [(72, 60)]]
# One move event carrying several tiles, whose walk tall and thin pieces step differently.
_WOBBLE = [[(60, 60)], [(62, 63), (63, 62), (61, 60), (59, 58)]]


def _record_cliff(window, between=None, run=_RUN):
    from test_macro_units import _mode, _tool

    window.start_macro_recording()
    _mode(window, "terrain")
    _tool(window, "cliff")
    _select_piece(window, _DEFAULT_CLIFF)
    window.on_edit_stroke_start()
    for i, tiles in enumerate(run):
        if between is not None:
            between(window, i)
        window.on_edit_stroke_tiles(tiles, Qt.NoModifier)
    if between is not None:
        between(window, len(run))
    window.on_edit_stroke_end()
    return window.stop_macro_recording()


def _cliffs(window):
    consts = set(cliff_catalog.suffixes())
    return sorted(
        (u.unit_const, round(float(u.x), 3), round(float(u.y), 3), round(float(u.rotation), 4))
        for u in window.scenario.unit_manager.units[0]
        if u.unit_const in consts
    )


def _replay(recording, facing, element=None):
    replay = _units_window()
    try:
        replay.reset_tool_options_to({**replay.tool_option_values(), "cliff_facing": facing})
        outcome = replay.run_macro(_macro(recording), element=element)
        assert outcome.applied, outcome.message
        assert replay.tool_option_values()["cliff_facing"] == facing, "a run puts the user's pick back"
        return _cliffs(replay)
    finally:
        conftest.close_window(replay)


def _flip_at(index):
    def between(window, i):
        if i == index:
            window.rotate_cw_action.trigger()

    return between


@pytest.mark.parametrize(
    ("label", "between"),
    [("back from the press", _flip_at(0)), ("flipped mid-drag", _flip_at(3)), ("flipped after the last move", _flip_at(5))],
)
def test_a_cliff_stroke_replays_to_the_units_the_hand_drag_laid(label, between):
    window = _units_window()
    try:
        if label == "back from the press":
            window.reset_tool_options_to({**window.tool_option_values(), "cliff_facing": "back"})
            between = None
        recording = _record_cliff(window, between)
        hand = _cliffs(window)
        assert _THIN_EAST in {c for c, *_ in hand}
    finally:
        conftest.close_window(window)
    assert _replay(recording, "front") == hand, label


def test_a_flip_after_a_many_tile_last_move_replays_after_that_move():
    """The flip is the release's: the last move's walk replays under the facing it had."""
    window = _units_window()
    try:
        recording = _record_cliff(window, _flip_at(len(_WOBBLE)), run=_WOBBLE)
        hand = _cliffs(window)
    finally:
        conftest.close_window(window)
    assert recording.steps[-1].data["release_options"] == {"cliff_facing": "back"}
    assert _replay(recording, "front") == hand


def test_an_old_cliff_step_with_no_facing_replays_front():
    window = _units_window()
    try:
        recording = _record_cliff(window)
        hand = _cliffs(window)
    finally:
        conftest.close_window(window)
    for step in recording.steps:
        step.data.get("options", {}).pop("cliff_facing", None)
    assert "cliff_facing" not in recording.steps[-1].data["options"]
    assert _replay(recording, "back") == hand


@pytest.mark.parametrize("element", [region_transform.ROTATE_CW, region_transform.FLIP_WEST_NORTH])
def test_a_turned_run_keeps_back(element):
    window = _units_window()
    try:
        window.reset_tool_options_to({**window.tool_option_values(), "cliff_facing": "back"})
        recording = _record_cliff(window)
    finally:
        conftest.close_window(window)
    turned = _replay(recording, "front", element=element)
    assert turned and {c for c, *_ in turned} <= {_THIN_EAST, cliff_catalog.piece_for_suffix(_DEFAULT_CLIFF, 2)}
    assert _DEFAULT_CLIFF not in {c for c, *_ in turned}
