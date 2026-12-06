"""Macro recording's Flip and Rotate Group on the committed region (GH #321, Stage 4):
one step per lift, holding the lift's composed element, replayed as one lift on the
region committed when it runs. A Units-mode lift is not recorded."""

from __future__ import annotations

from pathlib import Path

import pytest

from descape import macro, macro_steps, mirror_tools, region_transform, settings, unit_pick
from descape.viewer_macros import _transform_paths

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
# Holds the fixture's Player 1 house, archer and villager, and the painted L below.
REGION = (8, 7, 16, 14)
CW, CCW, FLIP_WN, FLIP_WS = (
    region_transform.ROTATE_CW,
    region_transform.ROTATE_CCW,
    region_transform.FLIP_WEST_NORTH,
    region_transform.FLIP_WEST_SOUTH,
)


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
        # An asymmetric L of another terrain, so every turn and flip reads differently.
        for x, y in ((9, 8), (10, 8), (11, 8), (9, 9), (9, 10)):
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
        (pid, u.unit_const, round(float(u.x), 3), round(float(u.y), 3), round(float(u.rotation), 4))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for u in units
    )
    return tiles, units


def _macro(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Turn", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


def _record(window, *lifts):
    """A Select drag, then each lift's steps, Enter after each."""
    window.start_macro_recording()
    window._on_region_gesture(REGION)
    for steps in lifts:
        for step in steps:
            window.on_selection_transform(step)
        assert window._apply_lift_key()
    return window.stop_macro_recording()


def test_a_lift_is_one_step_of_its_composed_element_and_replays_alike(windows):
    window, replay = windows(), windows()
    start = _state(replay)
    recording = _record(window, (CW, CW, FLIP_WN))
    element = mirror_tools.compose(FLIP_WN, mirror_tools.compose(CW, CW))
    assert [(s.kind, s.data.get("element")) for s in recording.steps] == [("region", None), ("transform", element)]
    assert not recording.unrecorded
    assert _state(window) != start
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window) and replay._lift is None
    replay.undo()
    assert _state(replay) == start


def test_two_lifts_are_two_steps_and_do_not_compose_on_replay(windows):
    window, replay = windows(), windows()
    recording = _record(window, (CW,), (FLIP_WS,))
    assert [s.data.get("element") for s in recording.steps[1:]] == [CW, FLIP_WS]
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window)


def test_an_undone_lift_or_one_back_where_it_started_is_no_step(windows):
    window = windows()
    window.start_macro_recording()
    window._on_region_gesture(REGION)
    window.on_selection_transform(CW)
    window.undo()
    window.on_selection_transform(FLIP_WN)
    window.on_selection_transform(FLIP_WN)
    assert window._apply_lift_key()
    recording = window.stop_macro_recording()
    assert [s.kind for s in recording.steps] == ["region"] and not recording.unrecorded


def test_a_units_lift_is_one_selected_units_step(windows):
    window = windows()
    window.mode_combo.setCurrentText(settings.MODE_LABELS["units"])
    window._selection = [unit_pick.unit_key(1, unit) for unit in window.scenario.unit_manager.units[1][:2]]
    window._refresh_selection_view()
    window.start_macro_recording()
    window.on_selection_transform(CW)
    window.on_selection_transform(CW)
    assert window._apply_lift_key()
    recording = window.stop_macro_recording()
    assert [(s.kind, s.data["op"], s.data["args"]) for s in recording.steps] == [
        (macro_steps.UNITS, "transform", {"element": mirror_tools.compose(CW, CW)})
    ]
    assert not recording.unrecorded


def test_a_lift_never_applied_with_enter_is_still_its_step(windows):
    """Noted at every lift step, so a lift that lapses or is still live when the recording stops counts."""
    window, replay = windows(), windows()
    window.start_macro_recording()
    window._on_region_gesture(REGION)
    window.on_selection_transform(CCW)
    window.on_selection_transform(FLIP_WS)
    recording = window.stop_macro_recording()
    element = mirror_tools.compose(FLIP_WS, CCW)
    assert [(s.kind, s.data.get("element")) for s in recording.steps] == [("region", None), ("transform", element)]
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window)


def test_a_turn_alone_runs_on_the_users_region_shifted_by_nothing(windows):
    window, replay = windows(), windows()
    recording = _record(window, (CW,))
    alone = macro.Macro("m", "Turn", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps[1:])
    replay.on_region_selected(None)
    outcome = replay.run_macro(alone, anchor_tile=(50, 50))
    assert outcome.refused and "none is selected" in outcome.message
    replay.on_region_selected(REGION)
    outcome = replay.run_macro(alone, anchor_tile=(50, 50))
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window)


def test_the_dry_pass_names_the_region_gate(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record(window, (CW,))
    monkeypatch.setattr(type(replay), "_region_write_refusal", lambda self, verb: f"{verb}: a reason")
    assert "a reason" in replay.macro_refusal(_macro(recording))


def test_a_turn_on_read_only_units_refuses_up_front(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record(window, (CW,))
    monkeypatch.setattr(type(replay), "_ensure_unit_edits", lambda self: None)
    outcome = replay.run_macro(_macro(recording))
    assert outcome.refused and "changes units" in outcome.message, outcome.message


def test_every_element_has_shortest_paths_that_compose_to_it():
    assert set(macro_steps.TRANSFORM_ELEMENTS) == set(mirror_tools.TRANSFORMS) - {"id"}
    for element in macro_steps.TRANSFORM_ELEMENTS:
        paths = _transform_paths(element)
        assert len(set(paths)) == len(paths) and len({len(path) for path in paths}) == 1, (element, paths)
        for path in paths:
            reached = "id"
            for step in path:
                reached = mirror_tools.compose(step, reached)
            assert reached == element and len(path) <= 2, (element, path)
    # A half turn has a rotate-only path and a flip-only one, so a refused quarter turn has a way round.
    assert {frozenset(path) <= {CW, CCW} for path in _transform_paths(mirror_tools.compose(CW, CW))} == {True, False}


def _refuse_elements(monkeypatch, window, refused):
    """The replay window's lift refuses a step whose composed element is in `refused`."""
    planned = []
    plan_in_place = region_transform.plan_in_place

    def spy(first_units, element, *args, **kwargs):
        planned.append(element)
        return plan_in_place(first_units, element, *args, **kwargs)

    monkeypatch.setattr(region_transform, "plan_in_place", spy)
    lift_refusal = type(window)._lift_refusal

    def refusal(self, state, plan, verb):
        return f"{verb}: refused here" if planned[-1] in refused else lift_refusal(self, state, plan, verb)

    monkeypatch.setattr(type(window), "_lift_refusal", refusal)
    return planned


def test_a_refused_composed_element_after_an_applied_move_refuses_the_step(windows, monkeypatch):
    """The first quarter turn of a half turn fits, the half turn does not: never a quarter turn kept."""
    window, replay = windows(), windows()
    recording = _record(window, (CW, CW))
    start = _state(replay)
    half = mirror_tools.compose(CW, CW)
    planned = _refuse_elements(monkeypatch, replay, {half})
    outcome = replay.run_macro(_macro(recording))
    assert outcome.refused and "nothing changed" in outcome.message, outcome.message
    assert CW in planned or CCW in planned
    assert _state(replay) == start and not replay.edit_history.can_undo


def test_a_refused_first_move_tries_another_shortest_path(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record(window, (CW, CW))
    _refuse_elements(monkeypatch, replay, {CW, CCW})
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window) and replay._lift is None


def test_a_transform_step_needs_a_known_element():
    assert macro_steps.shape_problem("transform", {"element": "r2"}) is None
    assert macro_steps.shape_problem("transform", {"element": "id"})
    assert macro_steps.describe("transform", {"element": "r3"}) == "Turn region: a quarter turn counterclockwise"
