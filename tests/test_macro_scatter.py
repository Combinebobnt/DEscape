"""Macro recording's Scatter Units in Region (GH #321, Stage 4): a place-mode scatter
over the Select region records its settings, never the tiles or the rolls, and replays
on the region committed when it runs; one around the selected units, or moving them,
is not recorded."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt5.QtWidgets import QDialog

from descape import macro, macro_steps, scatter_dialog, settings, unit_pick
from descape.scatter_dialog import ScatterDialog

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
OAK, VILLAGER = 349, 83
REGION = (40, 40, 52, 50)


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
        made.append(window)
        return window

    try:
        yield make
    finally:
        for window in made:
            conftest.close_window(window)


def _units(window):
    return sorted(
        (pid, u.unit_const, round(float(u.x), 3), round(float(u.y), 3), round(float(u.rotation), 4))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for u in units
    )


def _answer(monkeypatch, configure):
    def fake_exec(dialog):
        configure(dialog)
        return QDialog.Accepted

    monkeypatch.setattr(ScatterDialog, "exec_", fake_exec)


def _oaks(dialog):
    dialog.count_spin.setValue(6)
    dialog.range_check.setChecked(True)
    dialog.count_hi_spin.setValue(9)
    dialog.seed_spin.setValue(4242)
    dialog.random_check.setChecked(False)
    dialog.spacing_spin.setValue(1)


def _macro(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Scatter", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


def _record_scatter(window, monkeypatch, configure=_oaks):
    window.start_macro_recording()
    window._on_region_gesture(REGION)
    assert window.units_panel.select_owner(0) and window.units_panel.pick_object(OAK)
    _answer(monkeypatch, configure)
    window.scatter_units_in_region()
    return window.stop_macro_recording()


def test_a_replayed_scatter_equals_the_dialog_driven_one_as_one_undo(windows, monkeypatch):
    window, replay = windows(), windows()
    before = _units(replay)
    recording = _record_scatter(window, monkeypatch)
    assert [s.kind for s in recording.steps] == ["region", "scatter"] and not recording.unrecorded
    step = recording.steps[1].data
    assert step["picks"] == {"object_id": OAK, "owner": 0} and step["count"] == (6, 9) and step["seed"] == 4242
    assert "tiles" not in step
    # Another pick and owner in the replay window, which the run puts back.
    assert replay.units_panel.select_owner(2) and replay.units_panel.pick_object(VILLAGER)
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _units(replay) == _units(window)
    assert replay.units_panel.pending_pick() == VILLAGER and replay.units_panel.owner_id() == 2
    replay.undo()
    assert _units(replay) == before


def test_a_cursor_run_scatters_in_the_shifted_region(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record_scatter(window, monkeypatch)
    before = set(_units(replay))
    outcome = replay.run_macro(_macro(recording, macro.ANCHOR_CURSOR), anchor_tile=(70, 20))
    assert outcome.applied, outcome.message
    added = set(_units(replay)) - before
    assert 6 <= len(added) <= 9
    x0, y0 = 70, 20
    x1, y1 = x0 + REGION[2] - REGION[0], y0 + REGION[3] - REGION[1]
    assert all(x0 <= x < x1 and y0 <= y < y1 for _pid, _const, x, y, _r in added), added


def test_a_scatter_alone_runs_on_the_users_region_and_refuses_with_none(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record_scatter(window, monkeypatch)
    alone = _macro(recording)
    alone = macro.Macro("m", "Scatter", alone.anchor, alone.game, alone.legacy, alone.map_size, alone.steps[1:])
    replay.on_region_selected(None)
    before = _units(replay)
    outcome = replay.run_macro(alone)
    assert outcome.refused and "none is selected" in outcome.message
    assert _units(replay) == before and not replay.edit_history.can_undo
    replay.on_region_selected((80, 80, 90, 88))
    outcome = replay.run_macro(alone)
    assert outcome.applied, outcome.message
    added = set(_units(replay)) - set(before)
    assert added and all(80 <= x < 90 and 80 <= y < 88 for *_rest, x, y, _r in added)


def test_random_each_time_records_no_seed_and_a_terrain_restrict_its_terrain(windows, monkeypatch):
    window = windows()

    def configure(dialog):
        _oaks(dialog)
        dialog.random_check.setChecked(True)
        dialog.terrain_radio.setChecked(True)
        dialog.avoid_check.setChecked(False)

    recording = _record_scatter(window, monkeypatch, configure)
    step = recording.steps[1].data
    terrain = window.scenario.map_manager.terrain[REGION[1] * window.scenario.map_manager.map_width + REGION[0]].terrain_id
    assert step["seed"] is None and step["restrict"] == "terrain" and step["picks"]["terrain_id"] == terrain
    assert step["avoid"] is False


def test_a_scatter_around_selected_units_or_moving_them_is_not_recorded(windows, monkeypatch):
    window = windows()
    window.mode_combo.setCurrentText(settings.MODE_LABELS["units"])
    assert window.units_panel.select_owner(0) and window.units_panel.pick_object(OAK)
    keys = [unit_pick.unit_key(1, unit) for unit in window.scenario.unit_manager.units[1][:2]]
    assert keys
    window._selection = list(keys)
    window._refresh_selection_view()
    window.start_macro_recording()

    def around(dialog):
        assert not dialog.region_radio.isEnabled() and dialog.units_radio.isChecked()
        dialog.place_radio.setChecked(True)
        _oaks(dialog)

    _answer(monkeypatch, around)
    window.scatter_units_in_region()

    def move(dialog):
        dialog.move_radio.setChecked(True)

    _answer(monkeypatch, move)
    window.scatter_units_in_region()
    recording = window.stop_macro_recording()
    assert recording.steps == ()
    assert dict(recording.unrecorded) == {"Scatter units": 1, "Scatter selected units": 1}


def test_the_dry_pass_refuses_an_object_this_game_data_does_not_list(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record_scatter(window, monkeypatch)
    steps = list(recording.steps)
    steps[1] = macro.MacroStep("scatter", {**steps[1].data, "picks": {"object_id": 987654, "owner": 0}})
    bad = macro.Macro("m", "Scatter", macro.ANCHOR_RECORDED, recording.game, recording.legacy, recording.map_size, tuple(steps))
    assert macro_steps.holds_data_id(bad.steps)
    # The menu row's check, which runs no step.
    assert "object id 987654" in replay.macro_refusal(bad)
    before = _units(replay)
    outcome = replay.run_macro(bad)
    assert outcome.refused and "object id 987654" in outcome.message and _units(replay) == before


def test_a_scatter_on_read_only_units_refuses_up_front(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record_scatter(window, monkeypatch)
    monkeypatch.setattr(type(replay), "_ensure_unit_edits", lambda self: None)
    outcome = replay.run_macro(_macro(recording))
    assert outcome.refused and "changes units" in outcome.message, outcome.message
    assert replay._region is None and not replay.edit_history.can_undo


GOOD = {
    "picks": {"object_id": OAK, "owner": 0},
    "restrict": "any",
    "count": 5,
    "density_percent": None,
    "seed": 1,
    "jitter": 0.2,
    "min_spacing": 0,
    "avoid": True,
    "random_rotation": False,
}


@pytest.mark.parametrize(
    "change",
    [
        {"count": 5, "density_percent": 10},
        {"count": None, "density_percent": None},
        {"count": [9, 3]},
        {"count": 0},
        {"density_percent": 101, "count": None},
        {"jitter": 0.6},
        {"jitter": True},
        {"seed": -1},
        {"min_spacing": 65},
        {"restrict": "lava"},
        {"restrict": "terrain"},
        {"avoid": 1},
        {"picks": {"owner": 0}},
        {"picks": {"object_id": OAK, "owner": 9}},
    ],
)
def test_a_malformed_scatter_step_is_refused_at_load(change):
    assert macro_steps.shape_problem("scatter", GOOD) is None
    assert macro_steps.shape_problem("scatter", {**GOOD, **change})


def test_the_step_bounds_are_the_dialogs():
    conftest.ensure_qapp()
    assert macro_steps.SCATTER_SEED_MAX == scatter_dialog.MAX_SEED
    assert macro_steps.SCATTER_JITTER_MAX == scatter_dialog.MAX_JITTER_UI
    restricts = (scatter_dialog.RESTRICT_ANY, scatter_dialog.RESTRICT_WATER, scatter_dialog.RESTRICT_TERRAIN)
    assert restricts == macro_steps.SCATTER_RESTRICTS


def test_a_scatter_step_line_names_the_amount_object_and_owner():
    line = macro_steps.describe("scatter", {**GOOD, "count": [3, 8]}, None, lambda k, v: f"{k}={v}")
    assert line == f"Scatter Units in Region: 3 to 8, object_id={OAK}, owner=0"
    line = macro_steps.describe("scatter", {**GOOD, "count": None, "density_percent": 15}, None, lambda k, v: None)
    assert line == "Scatter Units in Region: 15% of the eligible tiles"
