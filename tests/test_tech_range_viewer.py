"""The Inspector's "Range with technologies" line in the viewer (GH #49
slice 3): which selection shows it, and that it follows unsaved civ and
Disables edits, their undo, and the triggers once read, without re-walking
them per selection."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from AoE2ScenarioParser.datasets.object_support import Civilization

from descape import civ_availability, player_fields, tech_range
from descape.command_buttons import TECH
from descape.scenario_io import BLANK_TEMPLATE_PATH, parse_triggers

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

CASTLE = 82
HOUSE = 70
FLETCHING, CRENELLATIONS = 199, 11


@dataclass
class SyntheticUnit:
    x: float
    y: float
    unit_const: int
    reference_id: int
    rotation: float = 0.0
    z: float = 0.0
    garrisoned_in_id: int = -1


@pytest.fixture()
def window():
    """The blank template (P1 random civ, Dark Age start) with two P1 Castles, a House and a GAIA Castle, in Units mode."""
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    win = ViewerWindow()
    win.load_scenario(BLANK_TEMPLATE_PATH)
    units = win.scenario.unit_manager.units
    units[1].append(SyntheticUnit(x=20.0, y=20.0, unit_const=CASTLE, reference_id=201))
    units[1].append(SyntheticUnit(x=90.0, y=20.0, unit_const=CASTLE, reference_id=202))
    units[1].append(SyntheticUnit(x=40.0, y=40.0, unit_const=HOUSE, reference_id=203))
    units[0].append(SyntheticUnit(x=60.0, y=60.0, unit_const=CASTLE, reference_id=204))
    win.mode_combo.setCurrentText("Units")
    yield win
    win.edit_history.mark_saved()
    win.close()


def select(win, *reference_ids: int) -> None:
    from descape import unit_pick

    entries = [e for e in win.map_view._unit_index.entries if e.unit.reference_id in reference_ids]
    win._selection = [unit_pick.unit_key(e.player_id, e.unit) for e in entries]
    win._refresh_selection_view()


def line(win) -> str:
    label = win.units_panel.tech_range_label
    return label.text() if not label.isHidden() else ""


def set_civ(win, token: str) -> None:
    model = win._ensure_option_edits()
    field_id = player_fields.player_field_id("civilization", 1)
    with win._option_edit(model, field_id, "Set civilization") as m:
        m.set_value(field_id, token)


def test_one_castle_shows_the_line_and_its_tooltip(window):
    select(window, 201)
    assert line(window) == "Range with technologies: depends on civilization", "P1 is random in the template"
    tooltip = window.units_panel.tech_range_label.toolTip()
    assert tech_range.RANDOM_CIV in tooltip and tech_range.TRIGGERS_UNREAD in tooltip


@pytest.mark.parametrize("reference_ids", [(201, 202), (203,), (204,)], ids=["two-castles", "house", "gaia-castle"])
def test_any_other_selection_hides_the_line(window, reference_ids):
    select(window, 201)
    select(window, *reference_ids)
    assert line(window) == ""


def test_an_unsaved_civ_edit_and_its_undo_move_the_line(window):
    select(window, 201)
    set_civ(window, Civilization.TEUTONS.value)
    window._refresh_selection_view()  # what the switch back to Units runs after a Players mode edit
    assert line(window) == "Range with technologies: up to 13"
    window.undo()
    assert line(window) == "Range with technologies: depends on civilization"
    window.redo()
    assert line(window) == "Range with technologies: up to 13"


def test_an_unsaved_start_age_edit_moves_the_line(window):
    set_civ(window, Civilization.BRITONS.value)
    model = window._ensure_option_edits()
    field_id = player_fields.player_field_id("starting_age", 1)
    with window._option_edit(model, field_id, "Set starting age") as m:
        m.set_value(field_id, 4)
    select(window, 201)
    assert line(window) == "Range with technologies: up to 11 (9 at start)", "a Castle start has Fletching"


def test_a_disabled_objects_change_in_units_mode_moves_the_line(window):
    set_civ(window, Civilization.TEUTONS.value)
    select(window, 201)
    window.set_disabled_ids({("techs", 1): (FLETCHING,)})
    assert line(window) == "Range with technologies: up to 12"
    window.undo()
    assert line(window) == "Range with technologies: up to 13"


def test_triggers_are_walked_once_per_player_until_a_trigger_edit(window, monkeypatch):
    calls = []

    def fake(manager, loaded, player):
        calls.append(player)
        return civ_availability.Overrides(enabled=frozenset({(CRENELLATIONS, TECH)}))

    monkeypatch.setattr(civ_availability, "file_overrides", fake)
    set_civ(window, Civilization.BRITONS.value)
    select(window, 201)
    assert calls == [] and line(window) == "Range with technologies: up to 11", "unparsed: never forced"
    parse_triggers(window.scenario)
    select(window, 202)
    assert calls == [1], "a first parse after the first selection is picked up"
    assert line(window) == "Range with technologies: up to 14", "a trigger researching Crenellations counts"
    assert tech_range.TRIGGERS_UNREAD not in window.units_panel.tech_range_label.toolTip()
    select(window, 201)
    assert calls == [1], "a second selection reuses the walk"
    window._find_triggers_bumped()
    select(window, 202)
    assert calls == [1, 1], "a trigger edit walks again"


def test_a_trigger_edit_refreshes_a_kept_selections_line(window, monkeypatch):
    enabled = [frozenset({(CRENELLATIONS, TECH)})]
    monkeypatch.setattr(civ_availability, "file_overrides", lambda *_args: civ_availability.Overrides(enabled=enabled[0]))
    set_civ(window, Civilization.BRITONS.value)
    parse_triggers(window.scenario)
    select(window, 201)
    assert line(window) == "Range with technologies: up to 14"
    enabled[0] = frozenset()
    window._find_triggers_bumped()  # what a trigger edit or its undo runs (viewer_history, viewer_triggers)
    window._invalidate_trigger_ranges()
    assert line(window) == "Range with technologies: up to 11", "no reselect needed"


def test_triggers_with_no_vocabulary_read_as_unreadable(window, monkeypatch):
    from descape import library_compat

    monkeypatch.setattr(library_compat, "vocabulary_is_available", lambda _version: False)
    select(window, 201)
    tooltip = window.units_panel.tech_range_label.toolTip()
    assert tech_range.TRIGGERS_UNREADABLE in tooltip and tech_range.TRIGGERS_UNREAD not in tooltip
