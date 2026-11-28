"""Macro recording's Mirror Map (GH #321, Stage 4): the dialog's values as applied,
noted once the dialog is accepted, re-planned on the map a run lands on. A
preview the dialog took back, or a cancelled dialog, is no step."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt5.QtWidgets import QDialog

from descape import macro, macro_dialogs, macro_steps, mirror_dialog, mirror_tools

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
# Mirror West <-> North from its East slice, with units: the fixture's units sit in the West corner.
VALUES = {
    "mode_id": 3,
    "slice": 1,
    "terrain": True,
    "elevation": True,
    "units": True,
    "overlaps": mirror_tools.OVERLAPS_SKIP,
    "ownership_steps": 0,
}


@pytest.fixture(autouse=True)
def _no_install_env(monkeypatch):
    from descape import asset_source

    monkeypatch.delenv("AOE2DE_INSTALL_PATH", raising=False)
    asset_source.clear_install_caches()


@pytest.fixture
def windows():
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    made = []

    def make():
        window = conftest._raise_on_warn(ViewerWindow())
        window.load_scenario(FIXTURE_PATH)
        assert window.scenario is not None
        mm = window.scenario.map_manager
        # An asymmetric patch in the East slice, so the mirror changes the West half.
        for x, y in ((100, 10), (101, 10), (102, 10), (100, 11)):
            mm.terrain[y * mm.map_width + x].terrain_id = 1
        made.append(window)
        return window

    try:
        yield make
    finally:
        for window in made:
            conftest.close_window(window)


def _state(window):
    tiles = [(t.terrain_id, t.elevation) for t in window.scenario.map_manager.terrain]
    units = sorted(
        (pid, u.unit_const, round(float(u.x), 3), round(float(u.y), 3))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for u in units
    )
    return tiles, units


def _macro(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Mirror", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


def _set(dialog, values):
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData(values["mode_id"]))
    dialog.slice_combo.setCurrentIndex(dialog.slice_combo.findData(values["slice"]))
    dialog.terrain_checkbox.setChecked(values["terrain"])
    dialog.elevation_checkbox.setChecked(values["elevation"])
    dialog.units_checkbox.setChecked(values["units"])
    dialog.overlaps_combo.setCurrentIndex(dialog.overlaps_combo.findData(values["overlaps"]))
    dialog.ownership_checkbox.setChecked(values["ownership_steps"] > 0)
    dialog.ownership_spin.setValue(max(1, values["ownership_steps"]))


def _drive(monkeypatch, script):
    """MirrorDialog.exec_() runs `script(dialog)` instead of the modal loop."""

    def exec_(dialog):
        script(dialog)
        if dialog.result() != QDialog.Accepted:
            dialog.done(QDialog.Rejected)
        return dialog.result()

    monkeypatch.setattr(mirror_dialog.MirrorDialog, "exec_", exec_)


def _record(window, monkeypatch, script):
    _drive(monkeypatch, script)
    window.start_macro_recording()
    window._show_mirror_dialog()
    return window.stop_macro_recording()


def _preview_change_apply(dialog):
    """A preview under other values, taken back by an option change, then Apply."""
    _set(dialog, {**VALUES, "units": False, "slice": 0})
    dialog._on_preview()
    _set(dialog, VALUES)
    dialog._on_apply()


def test_an_applied_mirror_is_one_step_of_its_values_and_replays_alike(windows, monkeypatch):
    window, replay = windows(), windows()
    start = _state(replay)
    recording = _record(window, monkeypatch, _preview_change_apply)
    assert [(s.kind, dict(s.data)) for s in recording.steps] == [("mirror", VALUES)]
    assert not recording.unrecorded
    assert _state(window) != start
    outcome = replay.run_macro(_macro(recording, macro.ANCHOR_CURSOR))  # map-wide: no hover needed
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window)
    assert [r.label for r in replay.edit_history.records][-1] == 'Macro "Mirror"'
    replay.undo()
    assert _state(replay) == start


def test_a_kept_preview_records_and_a_cancelled_dialog_does_not(windows, monkeypatch):
    window = windows()

    def preview_then_apply(dialog):
        _set(dialog, VALUES)
        dialog._on_preview()
        dialog._on_apply()

    recording = _record(window, monkeypatch, preview_then_apply)
    assert [s.kind for s in recording.steps] == ["mirror"]

    other = windows()
    start = _state(other)

    def preview_then_cancel(dialog):
        _set(dialog, VALUES)
        dialog._on_preview()
        dialog.reject()

    recording = _record(other, monkeypatch, preview_then_cancel)
    assert recording.steps == () and not recording.unrecorded
    assert _state(other) == start


def test_an_accepted_mirror_that_pushed_nothing_is_no_step(windows, monkeypatch):
    """An already symmetric map: noting it would pin the step to the record before."""
    window = windows()
    apply = lambda dialog: (_set(dialog, VALUES), dialog._on_apply())  # noqa: E731
    assert [s.kind for s in _record(window, monkeypatch, apply).steps] == ["mirror"]
    count = len(window.edit_history.records)
    recording = _record(window, monkeypatch, apply)
    assert len(window.edit_history.records) == count
    assert recording.steps == () and not recording.unrecorded


def test_a_read_only_untick_records_what_was_applied(windows, monkeypatch):
    window = windows()
    monkeypatch.setattr(window, "_ensure_unit_edits", lambda: None)
    recording = _record(window, monkeypatch, lambda dialog: (_set(dialog, VALUES), dialog._on_apply()))
    assert recording.steps[0].data["units"] is False


def test_refused_before_any_step(windows, monkeypatch):
    replay = windows()
    start = _state(replay)
    for values, reason in (
        ({**VALUES, "mode_id": 99}, "symmetry 99 is not one this program has"),
        ({**VALUES, "slice": 2}, "has no source slice 3"),
    ):
        mac = macro.Macro("m", "Mirror", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), (macro.MacroStep("mirror", values),))
        outcome = replay.run_macro(mac)
        assert outcome.refused and reason in outcome.message and "refused at" not in outcome.message, outcome.message
    mac = macro.Macro("m", "Mirror", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), (macro.MacroStep("mirror", VALUES),))
    replay.mirror_action.setEnabled(False)
    outcome = replay.run_macro(mac)
    assert outcome.refused and "Mirror Map is not available" in outcome.message, outcome.message
    assert "refused at" not in outcome.message
    replay._update_tool_enabled()
    monkeypatch.setattr(replay, "_ensure_unit_edits", lambda: None)
    outcome = replay.run_macro(mac)
    assert outcome.refused and "a step changes units" in outcome.message, outcome.message
    assert _state(replay) == start and not replay.edit_history.records


def test_a_mirror_the_map_refuses_stops_the_run(windows, monkeypatch):
    """on_mirror()'s own refusals (an elevation seam, a blocked unit plan) return None."""
    replay = windows()
    start = _state(replay)
    steps = (macro.MacroStep("select_all", {}), macro.MacroStep("mirror", VALUES))
    monkeypatch.setattr(replay, "on_mirror", lambda plan, unit_plan=None: None)
    outcome = replay.run_macro(macro.Macro("m", "Mirror", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), steps))
    assert outcome.refused and "step 2" in outcome.message.lower(), outcome.message
    assert _state(replay) == start


def test_format_matches_the_dialog_and_reads_out():
    assert macro_steps.MIRROR_OVERLAPS == (
        mirror_tools.OVERLAPS_REFUSE,
        mirror_tools.OVERLAPS_SKIP,
        mirror_tools.OVERLAPS_PLACE,
    )
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    window = ViewerWindow()
    try:
        window.load_scenario(FIXTURE_PATH)
        dialog = mirror_dialog.MirrorDialog(window)
        assert dialog.ownership_spin.maximum() == macro_steps.MIRROR_OWNERSHIP_MAX
        assert set(dialog.step_values()) == {"mode_id", "slice", "ownership_steps", "overlaps", *macro_steps.MIRROR_PARTS}
        dialog.close()
    finally:
        conftest.close_window(window)
    for bad in ({"mode_id": -1}, {"slice": True}, {"units": 1}, {"overlaps": "merge"}, {"ownership_steps": 9}):
        assert macro_steps.shape_problem("mirror", {**VALUES, **bad})
    assert macro_steps.shape_problem("mirror", VALUES) is None
    line = macro_steps.describe("mirror", {**VALUES, "ownership_steps": 2}, pick_name=macro_dialogs.pick_name)
    assert line == "Mirror Map: Mirror West ↔ North, from East, Terrain, Elevation, Units, ownership rotated by 2"
