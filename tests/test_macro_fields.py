"""Macro recording's field edits (GH #321, Stage 4): one `field` step per field a
panel edit pushes (Map Options, Players, Diplomacy, Disabled Objects, Point of
View, Messages), replayed through the panel's own entry so its refresh runs. A
field already holding the value is a no-op; a field the file does not take
refuses before any step."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from descape import ai_scripts, macro, macro_steps, option_fields, player_fields
from descape.players_panel import STORED_PERSONALITY

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_blank_120x120.aoe2scenario"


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

    def make(path=FIXTURE_PATH):
        window = conftest._raise_on_warn(ViewerWindow())
        window.load_scenario(path)
        assert window.scenario is not None
        made.append(window)
        return window

    try:
        yield make
    finally:
        for window in made:
            conftest.close_window(window)


def _macro(recording):
    return macro.Macro("m", "Fields", macro.ANCHOR_CURSOR, recording.game, recording.legacy, recording.map_size, recording.steps)


def _option_spec(window, field_id):
    return next(s for s in option_fields.specs_for(window.scenario) if s.field_id == field_id)


def _player_spec(window, name, player_id):
    return next(s for s in player_fields.specs_for_player(window.scenario, player_id) if s.field_id == name)


def _record(window, edit):
    window.start_macro_recording()
    edit(window)
    return window.stop_macro_recording()


def _every_family(window):
    """One edit from each panel family, the composites included."""
    flag = _option_spec(window, "lock_teams")
    window.set_option_field(flag, 1 - option_fields.current_value(window.scenario, flag))
    window.set_player_field(_player_spec(window, "food", 2), 2, 4321)
    window.set_player_count(5)
    window.set_diplomacy_field("stance:1:2", 3)
    window.set_disabled_ids({("techs", 1): [5, 6], ("units", 3): [4]})
    window.centre_player_view(3)
    window.set_message_field("history", "Once upon a time")


def _fields(window):
    model = window.option_edits
    ids = ("lock_teams", "player:food:2", "player_count", "stance:1:2", "disabled:techs:1", "disabled:units:3")
    values = {i: macro_steps.field_value(model.current_value(i)) for i in ids}
    values.update(window.message_edits.pending_values() if window.message_edits else {})
    values["pov"] = window._player_view(3)
    return values


def test_each_panel_edit_is_a_field_step_and_a_run_replays_all_as_one_undo(windows):
    window, replay = windows(), windows()
    recording = _record(window, _every_family)
    kinds = [(s.kind, s.data["domain"], s.data["field"]) for s in recording.steps]
    assert [k[0] for k in kinds] == ["field"] * 9, kinds
    assert [k[2] for k in kinds] == [
        "lock_teams", "player:food:2", "player_count", "stance:1:2", "disabled:techs:1", "disabled:units:3",
        "player:initial_view_x:3", "player:initial_view_y:3", "history",
    ]
    assert kinds[-1][1] == "messages"
    assert recording.unrecorded == ()
    # The format keeps a list a list, and every step reads back.
    mac = macro.Macro.from_json_ready(json.loads(json.dumps(_macro(recording).to_json_ready())), "m")
    replay._ensure_option_edits()
    before = _fields(replay)
    outcome = replay.run_macro(mac)
    assert outcome.applied and not outcome.refused, outcome.message
    assert _fields(replay) == _fields(window)
    assert _fields(replay) != before
    replay.undo()
    assert _fields(replay) == before
    assert not replay.option_edits.has_edits


def test_a_replay_goes_through_the_panel_entry(windows, monkeypatch):
    """Not a bare model.set_value(): the entry's own refresh (diplomacy, markers, Swap's gate) runs too."""
    window, replay = windows(), windows()
    recording = _record(window, lambda w: w.set_player_count(3))
    called, entry = [], replay.set_player_count
    monkeypatch.setattr(replay, "set_player_count", lambda value: (called.append(value), entry(value)))
    assert replay.run_macro(_macro(recording)).applied
    assert called == [3]


def test_a_field_already_holding_the_value_is_a_no_op_not_a_refusal(windows):
    window = windows()
    recording = _record(window, lambda w: w.set_player_field(_player_spec(w, "food", 2), 2, 4321))
    outcome = window.run_macro(_macro(recording))
    assert not outcome.refused, outcome.message
    assert outcome.message.endswith("ran, but changed nothing")


def test_exec_order_is_a_trigger_edit_and_not_recorded(windows):
    window = windows(FIXTURE_PATH.with_name("triggers_120x120.aoe2scenario"))
    window.mode_combo.setCurrentText("Map Options")  # parses the triggers the row lives in
    assert window._exec_order_writable()
    spec = _option_spec(window, "legacy_exec_order")
    recording = _record(window, lambda w: (w.set_option_field(spec, 1), w.set_player_count(4)))
    assert [s.data["field"] for s in recording.steps] == ["player_count"]
    assert recording.unrecorded and recording.unrecorded[0][1] == 1
    # Written by hand, it refuses before the run, though the row is editable here.
    step = macro.MacroStep("field", {"domain": "options", "field": "legacy_exec_order", "value": 0, "label": ""})
    assert window.macro_refusal(macro.Macro("m", "Exec", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (step,)))


def test_a_field_this_file_does_not_take_refuses_before_any_step(windows):
    window = windows()
    steps = (
        macro.MacroStep("field", {"domain": "options", "field": "player:food:2", "value": 7, "label": ""}),
        macro.MacroStep("field", {"domain": "options", "field": "legacy_exec_order", "value": 1, "label": "Exec"}),
    )
    mac = macro.Macro("m", "Bad", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), steps)
    outcome = window.run_macro(mac)
    assert outcome.refused and "step 2" in outcome.message.lower(), outcome.message
    assert not window.edit_history.can_undo
    for bad in ("player:nope:2", "stance:x", "disabled:gold:1", "personality:9", "player_count_x"):
        step = macro.MacroStep("field", {"domain": "options", "field": bad, "value": 1, "label": ""})
        refusal = window.macro_refusal(macro.Macro("m", "Bad", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (step,)))
        assert refusal, bad
    step = macro.MacroStep("field", {"domain": "messages", "field": "lore", "value": "x", "label": ""})
    assert window.macro_refusal(macro.Macro("m", "Bad", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (step,)))


def test_a_personality_step_holds_the_pick_and_replays_through_it(windows):
    window, replay = windows(), windows()
    recording = _record(window, lambda w: w._apply_personality(3, ai_scripts.KEY_NONE))
    (step,) = recording.steps
    assert step.data["field"] == player_fields.personality_field_id(3)
    assert step.data["value"] == ai_scripts.KEY_NONE
    assert replay.run_macro(_macro(recording)).applied
    assert replay.option_edits.current_personality(3).stored_name == "NoneAi"
    again = replay.run_macro(_macro(recording))
    assert not again.refused and not again.applied, again.message
    # Back to the file's own: the pick, not the key it resolves to, so a run restores that map's own.
    recording = _record(window, lambda w: w._apply_personality(3, STORED_PERSONALITY))
    assert [s.data["value"] for s in recording.steps] == [STORED_PERSONALITY]
    assert replay.run_macro(_macro(recording)).applied
    assert not replay.option_edits.has_edits


def test_a_refused_field_mid_run_rolls_the_run_back(windows, monkeypatch):
    window, replay = windows(), windows()
    recording = _record(window, lambda w: (w.set_player_count(4), w.set_message_field("history", "x")))
    monkeypatch.setattr(replay, "set_message_field", lambda *_a: None)
    outcome = replay.run_macro(_macro(recording))
    assert outcome.refused and not replay.edit_history.can_undo, outcome.message
    assert replay.option_edits.current_value("player_count") != 4


def test_a_point_of_view_records_both_axes_and_moves_the_marker_on_replay(windows, monkeypatch):
    """Y already at the value: still a step, so a run lands on the same tile on a map whose Y differs."""
    window, replay = windows(), windows()
    y = window._player_view(3)[1] if window._player_view(3) else 7
    window._write_player_view(3, 4, y, "Set P3 Point of View")
    recording = _record(window, lambda w: w._write_player_view(3, 10, y, "Set P3 Point of View"))
    assert [s.data["field"] for s in recording.steps] == ["player:initial_view_x:3", "player:initial_view_y:3"]
    replay._write_player_view(3, 5, y + 5, "Set P3 Point of View")
    markers, refresh = [], replay._refresh_camera_markers
    monkeypatch.setattr(replay, "_refresh_camera_markers", lambda: (markers.append(1), refresh()))
    assert replay.run_macro(_macro(recording)).applied
    assert replay._player_view(3) == (10, y) and markers


def test_a_point_of_view_off_this_map_or_an_unknown_personality_refuses_before_any_step(windows):
    window = windows()
    width = window.scenario.map_manager.map_width
    for field, value, reason in (
        ("player:initial_view_x:3", width, "off this map"),
        ("player:initial_view_y:3", -2, "off this map"),
        (player_fields.personality_field_id(3), "no_such_ai", "not in the AI folders"),
    ):
        step = macro.MacroStep("field", {"domain": "options", "field": field, "value": value, "label": ""})
        refusal = window.macro_refusal(macro.Macro("m", "Bad", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (step,)))
        assert reason in refusal, (field, refusal)
    step = macro.MacroStep("field", {"domain": "options", "field": "player:initial_view_x:3", "value": width - 1, "label": ""})
    assert not window.macro_refusal(macro.Macro("m", "Ok", macro.ANCHOR_CURSOR, "aoe2", False, (120, 120), (step,)))


def test_a_run_in_the_fields_own_mode_refreshes_its_panel(windows):
    window, replay = windows(), windows()
    def edit(w):
        w.set_message_field("history", "Once upon a time")
        w.set_player_field(_player_spec(w, "food", 2), 2, 4321)

    recording = _record(window, edit)
    replay.mode_combo.setCurrentText("Messages")
    assert replay.run_macro(_macro(recording)).applied
    assert replay.messages_panel.widget_for("history").toPlainText() == "Once upon a time"
    replay.undo()
    replay.mode_combo.setCurrentText("Players")
    assert replay.players_panel.select_player(2)
    assert replay.players_panel.current_values()["food"] != 4321
    assert replay.run_macro(_macro(recording)).applied
    assert replay.players_panel.current_values()["food"] == 4321


def test_field_steps_name_game_data_and_check_their_shape():
    options = macro.MacroStep("field", {"domain": "options", "field": "lock_teams", "value": 1, "label": ""})
    text = macro.MacroStep("field", {"domain": "messages", "field": "history", "value": "x", "label": ""})
    string_id = macro.MacroStep("field", {"domain": "messages", "field": "history_id", "value": 5, "label": ""})
    assert macro_steps.holds_data_id([options]) and macro_steps.holds_data_id([string_id])
    assert not macro_steps.holds_data_id([text])
    good = {"domain": "options", "field": "lock_teams", "value": [1, 2], "label": "Set"}
    assert macro_steps.shape_problem("field", good) is None
    for bad in ({"domain": "units"}, {"field": ""}, {"value": True}, {"value": 1.5}, {"value": [1, "a"]}, {"label": 3}):
        assert macro_steps.shape_problem("field", {**good, **bad}), bad
    assert macro_steps.describe("field", {**good, "label": "Set P1 disabled techs"}) == "Set P1 disabled techs (2 ids)"
