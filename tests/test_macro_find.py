"""Macro recording's Find and Replace (GH #321, Stage 4): an Objects-tab Delete,
Replace or Change owner that acts on every object its search found is one step
holding the search and the action; replay searches again on the map it runs on.
A hand-picked subset, or a Replace that retargets trigger effects, is not recorded."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt5.QtCore import Qt

from descape import find_objects, macro, macro_dialogs, macro_steps

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
_ARCHER, _VILLAGER, _HOUSE, _BARRACKS = 4, 83, 70, 12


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
        window._confirm = lambda title, text, choices=(), actions=(): {}
        window.load_scenario(FIXTURE_PATH)
        assert window.scenario is not None
        made.append(window)
        return window

    try:
        yield make
    finally:
        for window in made:
            conftest.close_window(window)


def _state(window):
    return sorted(
        (pid, u.reference_id, u.unit_const, round(float(u.x), 3), round(float(u.y), 3))
        for pid, units in enumerate(window.scenario.unit_manager.units)
        for u in units
    )


def _macro(recording, anchor=macro.ANCHOR_RECORDED):
    return macro.Macro("m", "Find", anchor, recording.game, recording.legacy, recording.map_size, recording.steps)


def _search(window, consts=(), area=None):
    """The Objects tab searching for `consts`, every hit checked."""
    window._show_find_dialog()
    tab = window._find_dialog.objects_tab
    for const in consts:
        tab.add_type_const(const)
    if area is not None:
        tab.area_combo.setCurrentIndex(2)
        for spin, value in zip(tab.area_spins, area, strict=True):
            spin.setValue(value)
    tab.run_find()
    return tab


def _record(window, act, consts=(), area=None):
    window.start_macro_recording()
    act(_search(window, consts, area))
    return window.stop_macro_recording()


def _owner_to_2(tab):
    tab.owner_combo.setCurrentIndex(tab.owner_combo.findData(2))
    tab.owner_apply.click()


def _replace_with_villager(tab):
    tab.replace_edit.set_value(_VILLAGER)
    tab.replace_button.click()


@pytest.mark.parametrize(
    ("act", "action", "pick"),
    [
        (_owner_to_2, "owner", {"owner": 2}),
        (_replace_with_villager, "replace", {"replace_id": _VILLAGER}),
        (lambda tab: tab.delete_button.click(), "delete", {}),
    ],
)
def test_an_action_on_every_hit_is_one_step_and_replays_alike(windows, act, action, pick):
    window, replay = windows(), windows()
    start = _state(replay)
    recording = _record(window, act, consts=(_ARCHER,))
    assert [s.kind for s in recording.steps] == ["find"] and not recording.unrecorded
    data = recording.steps[0].data
    assert data["action"] == action and data["picks"] == {"type_ids": (_ARCHER,), **pick}
    assert _state(window) != start
    outcome = replay.run_macro(_macro(recording))
    assert outcome.applied, outcome.message
    assert _state(replay) == _state(window)
    if action == "owner":
        # Every hit already Player 2's: nothing blocked, so a no-op, never a refusal.
        again = replay.run_macro(_macro(recording))
        assert not again.refused and "changed nothing" in again.message, again.message
    replay.undo()
    assert _state(replay) == start


def test_a_hand_picked_subset_is_not_recorded(windows):
    window = windows()

    def delete_one(tab):
        tab.tree.topLevelItem(0).setCheckState(0, Qt.Unchecked)
        tab.delete_button.click()

    recording = _record(window, delete_one, consts=(_ARCHER,))
    assert recording.steps == ()
    assert recording.unrecorded


def test_a_replace_that_retargets_triggers_or_an_op_that_pushed_nothing_is_not_a_step(windows, monkeypatch):
    window = windows()
    tab = _search(window, consts=(_ARCHER,))
    keys = [row.key for row in tab.rows]
    real = window._replace_units
    # The trigger half stubbed out: what matters is that follow writes were chosen.
    monkeypatch.setattr(window, "_replace_units", lambda entries, const, writes, model: real(entries, const, (), None))
    window.start_macro_recording()
    replaced, _refused = window._find_replace_keys(keys, _VILLAGER, follow_writes=["retarget"])
    assert replaced == 2
    window._macro_begin()
    recording = window.stop_macro_recording()
    assert recording.steps == () and recording.unrecorded

    other = windows()
    monkeypatch.setattr(other, "_ensure_unit_edits", lambda: None)
    recording = _record(other, lambda tab: tab.delete_button.click(), consts=(_ARCHER,))
    assert recording.steps == ()


def test_the_area_moves_with_the_anchor(windows):
    window, replay = windows(), windows()
    start = _state(replay)
    recording = _record(window, lambda tab: tab.delete_button.click(), area=(10, 10, 12, 11))
    assert recording.steps[0].data["area"] == (10, 10, 12, 11)
    # Landed on the archer's (20, 20) tile: the house there is gone, Player 2's archer instead.
    outcome = replay.run_macro(_macro(recording, macro.ANCHOR_CURSOR), anchor_tile=(20, 20))
    assert outcome.applied, outcome.message
    gone = {ref for _p, ref, *_rest in start} - {ref for _p, ref, *_rest in _state(replay)}
    assert gone == {300, 301}
    outcome = replay.run_macro(_macro(recording, macro.ANCHOR_CURSOR), anchor_tile=(60, 60))
    assert not outcome.applied and not outcome.refused and "changed nothing" in outcome.message, outcome.message


def test_refused_before_any_step_and_mid_run(windows, monkeypatch):
    replay = windows()
    start = _state(replay)
    base = {
        "text": "",
        **dict.fromkeys(macro_steps.FIND_FLAGS, False),
        "players": None,
        "categories": None,
        "kinds": None,
        "area": None,
        "action": "replace",
        "picks": {"type_ids": [_HOUSE], "replace_id": _BARRACKS},
    }

    def run(**changes):
        step = macro.MacroStep("find", {**base, **changes})
        return replay.run_macro(macro.Macro("m", "Find", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), (step,)))

    for changes, reason in (
        ({"text": "(", "regex": True}, "not a valid pattern"),
        ({"picks": {"type_ids": None, "replace_id": 999999}}, "object id 999999 is not one"),
    ):
        outcome = run(**changes)
        assert outcome.refused and reason in outcome.message and "refused at" not in outcome.message, outcome.message
    # The house holds a villager a Barracks cannot.
    outcome = run()
    assert outcome.refused and "every object it finds refuses" in outcome.message, outcome.message
    monkeypatch.setattr(replay, "_ensure_unit_edits", lambda: None)
    outcome = run(action="delete")
    assert outcome.refused and "a step changes units" in outcome.message, outcome.message
    assert _state(replay) == start and not replay.edit_history.records


def test_a_blocked_hit_warns_in_the_log_and_an_action_every_hit_blocks_refuses(windows, monkeypatch):
    """The house holds villager 203; Change owner finds it without the house. A delete a garrison
    reference blocks (stubbed: the cascade leaves none here) warns. No dialog mid-run, and an
    action that pushed nothing refuses the step, as Replace's does."""
    replay = windows()
    preflight = replay._delete_preflight

    def blocked(model, entries, carried=None):
        entries, removable, cascaded = preflight(model, entries, carried)
        return entries, [e for e in removable if int(e.unit.reference_id) != 203], cascaded

    monkeypatch.setattr(replay, "_delete_preflight", blocked)
    start = _state(replay)
    lines, real = [], replay._log_status
    monkeypatch.setattr(replay, "_log_status", lambda message, **kwargs: (lines.append(message), real(message, **kwargs)))

    def run(action, players, **pick):
        data = {
            "text": "",
            **dict.fromkeys(macro_steps.FIND_FLAGS, False),
            "include_garrisoned": True,
            "players": players,
            "categories": None,
            "kinds": None,
            "area": None,
            "action": action,
            "picks": {"type_ids": [_VILLAGER], **pick},
        }
        mac = macro.Macro("m", "Find", macro.ANCHOR_RECORDED, "aoe2", False, (120, 120), (macro.MacroStep("find", data),))
        return replay.run_macro(mac)

    for action, pick in (("delete", {}), ("owner", {"owner": 2})):
        outcome = run(action, [1], **pick)
        assert outcome.refused and "did not apply it" in outcome.message, (action, outcome.message)
        assert _state(replay) == start
    # Every hit already the object a Replace makes: nothing refused that matters, so a no-op.
    outcome = run("replace", [2], replace_id=_VILLAGER)
    assert not outcome.refused and "changed nothing" in outcome.message, outcome.message
    assert any(line.startswith("Cannot delete unit") for line in lines), lines
    assert any("refused (garrisoned in a host" in line for line in lines), lines
    # Villager 301 goes, 203 stays: applied, the warning logged, never shown.
    outcome = run("delete", None)
    assert outcome.applied, outcome.message
    assert {ref for _p, ref, *_rest in start} - {ref for _p, ref, *_rest in _state(replay)} == {301}
    assert any(line.startswith("Some units not deleted") for line in lines), lines


def test_format_matches_find_objects_and_reads_out():
    assert macro_steps.FIND_CATEGORIES == find_objects.CATEGORIES
    assert macro_steps.FIND_KINDS == find_objects.KINDS
    criteria = find_objects.FindCriteria(text="x", players=frozenset({2, 1}), consts=frozenset({_ARCHER}), area=(1, 2, 5, 6))
    fields = macro_steps.find_fields(criteria)
    assert set(fields) - {"text", "players", "categories", "kinds", "area", "picks"} == set(macro_steps.FIND_FLAGS)
    data = {**fields, "action": "owner", "picks": {**fields["picks"], "owner": 2}}
    assert macro_steps.shape_problem("find", data) is None
    for bad in ({"action": "move"}, {"players": [9]}, {"kinds": []}, {"area": [5, 5, 5, 6]}, {"regex": 1}):
        assert macro_steps.shape_problem("find", {**data, **bad})
    assert macro_steps.shifted("find", data, 3, 4)["area"] == [4, 6, 8, 10]
    assert list(macro_steps.points("find", data)) == [(1, 2), (4, 5)]
    assert macro_steps.holds_data_id([macro.MacroStep("find", data)])
    line = macro_steps.describe("find", data, pick_name=macro_dialogs.pick_name)
    archer = macro_dialogs.pick_name("object_id", _ARCHER)
    assert line == f'Find and Replace: give to Player 2 every object named "x"; {archer}; owned by Player 1, Player 2; in (1, 2) to (4, 5)'
