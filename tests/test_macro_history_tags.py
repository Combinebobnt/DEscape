"""Hand edits made with no recording running carry the steps a recording of the
same gestures notes (TASK-733), and a macro run's row carries the steps it ran."""

from __future__ import annotations

import pytest
import test_macro_fields as tfields
import test_macro_find as tfind
import test_macro_mirror as tmirror
import test_macro_scatter as tscatter
import test_macro_selection as tsel
import test_macro_transform as tturn
import test_macro_units as tunits
import test_macro_viewer as tview
import test_shape_tools_viewer as tshape
from PyQt5.QtCore import Qt

from descape import asset_source, debug_log, macro, macro_steps, region_transform
from descape.macro_provenance import extract

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


@pytest.fixture(autouse=True)
def _no_install_env(monkeypatch):
    monkeypatch.delenv("AOE2DE_INSTALL_PATH", raising=False)
    asset_source.clear_install_caches()


@pytest.fixture
def opened():
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    made = []

    def make(path):
        window = conftest._raise_on_warn(ViewerWindow())
        window._confirm = lambda title, text, choices=(), actions=(): {}
        window.load_scenario(path)
        assert window.scenario is not None
        made.append(window)
        return window

    try:
        yield make
    finally:
        for window in made:
            conftest.close_window(window)


def _unrecorded(window, monkeypatch):
    """The gesture script's Record Macro presses do nothing: the edits are made by hand."""
    monkeypatch.setattr(window, "start_macro_recording", lambda: True)
    monkeypatch.setattr(window, "stop_macro_recording", lambda: None)


def _history(window):
    history = window.edit_history
    return extract(history.records, range(1, len(history.records) + 1), history.cursor)


def _edits(steps):
    return [s for s in steps if s.kind not in macro_steps.SELECTION_KINDS]


def _strokes_and_shape(window):
    """test_macro_viewer's gestures, its rectangle painting Water so it pushes a record: a
    no-op is still a recorded step but leaves no History row to save."""
    window.start_macro_recording()
    tview._tool(window, "draw")
    window.terrain_panel.set_terrain(tview.WATER)
    window.brush_size_spin.setValue(3)
    tview._stroke(window, [(20, 20), (21, 20), (22, 21)])
    tview._tool(window, "elevation")
    window.brush_size_spin.setValue(1)
    tview._stroke(window, [(30, 30), (31, 30)])
    tview._stroke(window, [(30, 30)], Qt.ShiftModifier)
    tview._tool(window, "draw_rect")
    window.on_shape_commit([(x, y) for x in range(24, 27) for y in range(24, 26)], span=(24, 24, 26, 25), shift=False)
    return window.stop_macro_recording()


def _latched_shapes(window):
    """A spaced House rectangle and a Villager line, as test_macro_units drives them."""
    tunits._mode(window, "units")
    assert window.units_panel.select_owner(tunits.P1) and window.units_panel.pick_object(tunits.HOUSE)
    window.start_macro_recording()
    tunits._tool(window, "unit_shape")
    tunits._shape_options(window, unit_shape_kind="rectangle", unit_shape_filled=False, unit_shape_spacing=1, unit_shape_random=False)
    tunits._shape_drag(window, (40, 40, 52, 50))
    tunits._tool(window, "unit_line")
    assert window.units_panel.pick_object(tunits.VILLAGER)
    tunits._shape_options(window, unit_shape_spacing=0)
    tunits._shape_drag(window, (40, 60, 46, 60))
    return window.stop_macro_recording()


def _selected_units(window):
    window.start_macro_recording()
    tsel._select(window, tsel.TREES)
    window.on_unit_variant(steps=1)
    tsel._select(window, tsel.PAIR)
    window.on_unit_rotate_coarse(1)
    window.on_unit_nudge(1, 0, Qt.ShiftModifier)
    window.on_rotate_handle(1)
    window.on_selection_transform(region_transform.ROTATE_CW)
    window.on_selection_transform(region_transform.FLIP_WEST_NORTH)
    window.on_unit_delete(Qt.NoModifier)
    return window.stop_macro_recording()


_CASES = {
    "strokes_and_shape": (lambda _opened: _own(conftest.terrain_edit_window(), tview._quiet), _strokes_and_shape),
    "unit_tools": (lambda _opened: _own(tunits._window()), tunits._record),
    "turns": (
        lambda opened: opened(tturn.FIXTURE_PATH),
        lambda w: tturn._record(w, (region_transform.ROTATE_CW,), (region_transform.ROTATE_CW, region_transform.FLIP_WEST_NORTH)),
    ),
    "find": (lambda opened: opened(tfind.FIXTURE_PATH), lambda w: tfind._record(w, tfind._owner_to_2, consts=(tfind._ARCHER,))),
    "find_replace": (
        lambda opened: opened(tfind.FIXTURE_PATH),
        lambda w: tfind._record(w, tfind._replace_with_villager, consts=(tfind._ARCHER,)),
    ),
    "find_delete": (
        lambda opened: opened(tfind.FIXTURE_PATH),
        lambda w: tfind._record(w, lambda tab: tab.delete_button.click(), consts=(tfind._ARCHER,)),
    ),
    "latched_shapes": (lambda _opened: _own(tunits._window()), _latched_shapes),
    "fields": (lambda opened: opened(tfields.FIXTURE_PATH), lambda w: tfields._record(w, tfields._every_family)),
    "selected_units": (lambda opened: opened(tsel.FIXTURE_PATH), _selected_units),
}


def _own(window, prepare=None):
    """A window made by another module's factory, closed after the test."""
    _TRACK.append(window)
    if prepare is not None:
        prepare(window)
    return window


_TRACK: list = []


@pytest.fixture(autouse=True)
def _close_tracked():
    yield
    while _TRACK:
        conftest.close_window(_TRACK.pop())


@pytest.mark.parametrize("case", sorted(_CASES))
def test_hand_edits_carry_the_steps_a_recording_notes(opened, monkeypatch, case) -> None:
    make, script = _CASES[case]
    recorded = script(make(opened))
    assert recorded.steps
    hand = make(opened)
    _unrecorded(hand, monkeypatch)
    script(hand)
    got = _history(hand)
    assert got.refusal == ""
    assert _edits(got.steps) == _edits(recorded.steps)


def test_mirror_and_scatter_carry_their_steps(opened, monkeypatch) -> None:
    recorded = tmirror._record(opened(tmirror.FIXTURE_PATH), monkeypatch, tmirror._preview_change_apply)
    hand = opened(tmirror.FIXTURE_PATH)
    _unrecorded(hand, monkeypatch)
    tmirror._record(hand, monkeypatch, tmirror._preview_change_apply)
    assert _edits(_history(hand).steps) == _edits(recorded.steps)

    recorded = tscatter._record_scatter(opened(tscatter.FIXTURE_PATH), monkeypatch)
    hand = opened(tscatter.FIXTURE_PATH)
    _unrecorded(hand, monkeypatch)
    tscatter._record_scatter(hand, monkeypatch)
    got = _history(hand).steps
    assert _edits(got) == _edits(recorded.steps)
    assert [s.kind for s in got] == ["region", "scatter"] and got[0].data["region"] == tscatter.REGION


def test_a_non_square_region_turned_twice_in_one_lift_keeps_its_original_region(opened) -> None:
    window = opened(tturn.FIXTURE_PATH)
    window._on_region_gesture(tturn.REGION)
    window.on_selection_transform(region_transform.ROTATE_CW)
    window.on_selection_transform(region_transform.ROTATE_CW)
    assert window._apply_lift_key()
    steps = _history(window).steps
    assert [s.kind for s in steps] == ["region", "transform"]
    assert steps[0].data["region"] == tturn.REGION and steps[1].data["element"] == "r2"


def test_a_scatter_after_select_all_runs_at_an_offset_without_overhang(opened, monkeypatch) -> None:
    window = opened(tscatter.FIXTURE_PATH)
    window.select_all()
    assert window.units_panel.select_owner(0) and window.units_panel.pick_object(tscatter.OAK)
    tscatter._answer(monkeypatch, tscatter._oaks)
    window.scatter_units_in_region()
    got = _history(window)
    assert [s.kind for s in got.steps] == ["select_all", "scatter"]
    mac = macro.Macro("m", "Scatter", macro.ANCHOR_CURSOR, got.game, got.legacy, got.map_size, got.steps)
    replay = opened(tscatter.FIXTURE_PATH)
    outcome = replay.run_macro(mac, anchor_tile=(30, 40))
    assert outcome.applied, outcome.message


def _forest_and_rect(window) -> None:
    window.terrain_panel.set_terrain(tshape._FOREST_OAK)
    window.paint_trees_check.setChecked(True)
    window.start_macro_recording()
    tshape._drag(window.map_view, (4, 4), (12, 8))
    window._on_tool_selected("draw_rect")
    window.paint_trees_check.setChecked(False)
    window.terrain_panel.set_terrain(tshape._TERRAIN)
    tshape._drag(window.map_view, (6, 10), (9, 12))


def _shape_window():
    return _own(tshape._shape_window("draw_line"))


def test_a_macro_run_at_an_offset_extracts_to_the_shifted_macro(monkeypatch) -> None:
    from PyQt5.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    window = _shape_window()
    _forest_and_rect(window)
    recording = window.stop_macro_recording()
    assert [s.kind for s in recording.steps] == ["shape", "shape"]
    mac = macro.Macro("m", "Forest", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps)
    run = _shape_window()
    outcome = run.run_macro(mac, anchor_tile=(20, 15))
    assert outcome.applied, outcome.message
    # The folded run's row holds a composite (the forest line's trees): its leaves carry the tags.
    got = _history(run)
    (dx, dy) = (20 - 4, 15 - 4)
    assert got.steps == macro.shifted(mac, dx, dy).steps
    again = _shape_window()
    saved = macro.Macro("s", "Saved", macro.ANCHOR_CURSOR, got.game, got.legacy, got.map_size, got.steps)
    assert again.run_macro(saved, anchor_tile=(20, 15)).applied
    assert tview._tiles(again) == tview._tiles(run)


def test_a_macro_run_recorded_on_another_map_size_leaves_its_row_unsaveable(monkeypatch) -> None:
    """Its shapes clipped against the recorded map, in that map's frame: no tag could replay them here."""
    from PyQt5.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    window = _shape_window()
    _forest_and_rect(window)
    recording = window.stop_macro_recording()
    width, height = recording.map_size
    mac = macro.Macro("m", "Forest", macro.ANCHOR_CURSOR, recording.game, recording.legacy, (width + 16, height + 16), recording.steps)
    run = _shape_window()
    outcome = run.run_macro(mac, anchor_tile=(20, 15))
    assert outcome.applied, outcome.message
    got = _history(run)
    assert got.steps == () and got.unsaveable == (('Macro "Forest"', 1),)


@pytest.mark.parametrize("tool", ["draw", "unit_brush", "unit_brush_event"])
def test_a_capture_that_raises_leaves_the_edit_alone_and_warns_nothing(monkeypatch, tool) -> None:
    if tool == "draw":
        window = _own(conftest.terrain_edit_window(), tview._quiet)
        tview._tool(window, "draw")
    else:
        window = _own(tunits._window())
        tunits._mode(window, "units")
        tunits._tool(window, "unit_brush")
        assert window.units_panel.select_owner(tunits.P1) and window.units_panel.pick_object(tunits.VILLAGER)

    def boom():
        raise RuntimeError("capture")

    levels = []
    log = window._log_status
    monkeypatch.setattr(window, "_log_status", lambda text, level=debug_log.INFO, **k: (levels.append(level), log(text, level=level, **k)))
    # The per-event read sits outside _close_stroke_on_error for the unit tools.
    monkeypatch.setattr(window, "_macro_add_stroke_event" if tool == "unit_brush_event" else "_macro_tool_fields", lambda *a: boom())
    before = len(window.edit_history.records)
    tunits._stroke(window, [[(40, 40)], [(42, 40)]], button=Qt.LeftButton)
    assert len(window.edit_history.records) == before + 1
    assert window.edit_history.records[-1].provenance is None
    assert debug_log.WARNING not in levels
