"""descape.tech_range: the technologies that change a building's maximum
range, on the committed AoE2 tables (GH #49 slice 3). Default tier, no
QApplication. Names come from object_catalog.tech_name(), whose text depends
on whether an install is configured, so expected text is built from it."""

from __future__ import annotations

import pytest

from descape import object_catalog, tech_range, trigger_range
from descape.civ_availability import Overrides
from descape.command_buttons import TECH
from descape.tech_range import Change

CASTLE = 82
WATCH_TOWER = 79
TOWN_CENTER = 109
DOCK = 45
HARBOR = 1189
FORTIFIED_CHURCH = 1806
VILLAGER = 83
MONASTERY = 104
PACKED_TOWN_CENTER = 444
DONJON = 1665

CRENELLATIONS, FLETCHING, BODKIN, BRACER = 11, 199, 200, 201
EUPSEONG = 486
THALASSOCRACY = 624
THALASSOCRACY_FLETCHING = 669
FORTIFIED_CHURCH_FLETCHING = 943
DEFENSIVE_SATRAPY = 1197
FORTIFIED_CHURCH_GEORGIANS = 930
FEUDAL_AGE = 101
SIEGE_ENGINEERS = 377

TEUTONS, BRITONS, KOREANS, MALAY, GEORGIANS, ACHAEMENIDS, SICILIANS = 4, 1, 18, 29, 45, 46, 54


def ranges(const: int, civ: int | None, **kwargs) -> tech_range.TechRanges:
    return tech_range.tech_ranges(const, tech_range.base_range(const), civ=civ, **kwargs)


def techs(result: tech_range.TechRanges) -> list[int]:
    return [row.change.tech for row in result.rows]


def tech_set(*ids: int) -> frozenset:
    return frozenset((id_, TECH) for id_ in ids)


def test_a_teuton_castle_reaches_13_with_crenellations():
    result = ranges(CASTLE, TEUTONS)
    assert result.base == 8
    assert techs(result) == [CRENELLATIONS, FLETCHING, BODKIN], "no Bracer in the Teuton tree"
    assert result.total == 13
    line, tooltip = tech_range.describe(result, triggers=None)
    assert line == "Range with technologies: up to 13"
    assert f"+3 {object_catalog.tech_name(CRENELLATIONS)} (Imperial Age)" in tooltip.splitlines()
    assert f"+1 {object_catalog.tech_name(FLETCHING)} (Feudal Age)" in tooltip.splitlines()


def test_a_briton_castle_reaches_11():
    result = ranges(CASTLE, BRITONS)
    assert techs(result) == [FLETCHING, BODKIN, BRACER] and result.total == 11


def test_a_korean_watch_tower_gets_eupseong():
    result = ranges(WATCH_TOWER, KOREANS)
    assert EUPSEONG in techs(result) and result.total == 8 + 3 + 2


def test_a_listed_fletching_drops_itself_and_every_combo_needing_it():
    listed = Overrides(listed=tech_set(FLETCHING))
    assert FLETCHING not in techs(ranges(CASTLE, BRITONS, overrides=listed))
    harbor = techs(ranges(HARBOR, MALAY, overrides=listed))
    assert THALASSOCRACY_FLETCHING not in harbor and len(harbor) == 2, "the Bodkin and Bracer combos stay"
    church = ranges(FORTIFIED_CHURCH, GEORGIANS, overrides=listed)
    assert FORTIFIED_CHURCH_FLETCHING not in techs(church)


def test_a_trigger_enabling_thalassocracy_does_not_rescue_a_listed_fletchings_combo():
    overrides = Overrides(enabled=tech_set(THALASSOCRACY), listed=tech_set(FLETCHING))
    assert THALASSOCRACY_FLETCHING not in techs(ranges(HARBOR, MALAY, overrides=overrides))


def test_a_trigger_researching_crenellations_adds_it_for_another_civ():
    result = ranges(CASTLE, BRITONS, overrides=Overrides(enabled=tech_set(CRENELLATIONS)))
    assert CRENELLATIONS in techs(result) and result.total == 14


def test_a_castle_start_has_fletching_but_not_bodkin():
    result = ranges(CASTLE, BRITONS, start_age=4)
    at_start = {row.change.tech: row.at_start for row in result.rows}
    assert at_start == {FLETCHING: True, BODKIN: False, BRACER: False}
    assert result.at_start_total == 9
    line, tooltip = tech_range.describe(result, triggers=None)
    assert line == "Range with technologies: up to 11 (9 at start)"
    assert f"+1 {object_catalog.tech_name(FLETCHING)} (Feudal Age) (researched at start)" in tooltip


def test_an_unset_civ_lists_every_civs_techs_with_no_total():
    castle = ranges(CASTLE, None)
    assert CRENELLATIONS in techs(castle) and castle.total is None
    assert EUPSEONG in techs(ranges(WATCH_TOWER, None))
    line, tooltip = tech_range.describe(castle, triggers=None, civ_name=lambda civ: f"civ{civ}")
    assert line == "Range with technologies: depends on civilization"
    assert f"{object_catalog.tech_name(CRENELLATIONS)} (Imperial Age) [civ{TEUTONS}]" in tooltip
    bracer = next(line for line in tooltip.splitlines() if object_catalog.tech_name(BRACER) in line)
    assert bracer.startswith(f"+1 {object_catalog.tech_name(BRACER)} (Imperial Age) [not ")
    assert f"civ{TEUTONS}," in bracer and f"civ{BRITONS}," not in bracer, "the shorter side is named"
    assert tech_range.RANDOM_CIV in tooltip


def test_a_georgian_fortified_church_gets_two_from_one_combo():
    result = ranges(FORTIFIED_CHURCH, GEORGIANS)
    combo = next(row for row in result.rows if row.change.tech == FORTIFIED_CHURCH_FLETCHING)
    assert combo.change.add == 2 and combo.kind == tech_range.COMBO
    _line, tooltip = tech_range.describe(result, triggers=None)
    name, after = object_catalog.tech_name(FORTIFIED_CHURCH_FLETCHING), object_catalog.tech_name(FLETCHING)
    assert f"+2 {name} (once {after} is researched)" in tooltip.splitlines()


def test_an_upgrade_is_listed_but_not_in_the_total():
    result = ranges(TOWN_CENTER, ACHAEMENIDS)
    assert [row.change.becomes for row in result.rows] == [2276]
    assert result.total == result.base == 6
    line, tooltip = tech_range.describe(result, triggers=None)
    assert line == "Range with technologies: see tooltip"
    assert f"{object_catalog.tech_name(DEFENSIVE_SATRAPY)}: becomes {object_catalog.display_name(2276)}, range 7" in tooltip


def test_a_malay_dock_lists_the_harbor_upgrade_and_no_combo():
    result = ranges(DOCK, MALAY)
    assert techs(result) == [THALASSOCRACY] and result.rows[0].change.becomes == HARBOR


def test_a_georgian_monastery_lists_only_its_fortified_church_upgrade_at_start():
    result = ranges(MONASTERY, GEORGIANS, start_age=2)
    assert techs(result) == [FORTIFIED_CHURCH_GEORGIANS], "no combo +1 on a Monastery every Georgian has upgraded"
    row = result.rows[0]
    assert row.change.becomes == FORTIFIED_CHURCH and row.kind == tech_range.CIV_BONUS and row.at_start


def test_a_change_that_cancels_out_gives_no_row():
    # Siege Engineers: +1 to the class, -1 to the Packed Town Center itself.
    assert SIEGE_ENGINEERS not in techs(ranges(PACKED_TOWN_CENTER, BRITONS))
    assert tech_range.describe(ranges(PACKED_TOWN_CENTER, BRITONS), triggers=None) == ("", "")


def test_an_age_tech_row_names_no_age_clause():
    _line, tooltip = tech_range.describe(ranges(DONJON, SICILIANS), triggers=None)
    assert f"+8 {object_catalog.tech_name(FEUDAL_AGE)}" in tooltip.splitlines()


def test_a_tech_a_trigger_only_disables_is_left_out():
    off = ranges(CASTLE, BRITONS, overrides=Overrides(disabled=tech_set(FLETCHING)))
    assert FLETCHING not in techs(off) and off.total == 10
    church = ranges(FORTIFIED_CHURCH, GEORGIANS, overrides=Overrides(disabled=tech_set(FLETCHING)))
    assert FORTIFIED_CHURCH_FLETCHING not in techs(church), "nor a combo after it"
    both = Overrides(enabled=tech_set(FLETCHING), disabled=tech_set(FLETCHING))
    assert FLETCHING in techs(ranges(CASTLE, BRITONS, overrides=both)), "a trigger enabling it later wins"


def test_a_tech_every_civ_has_names_no_civ_tag(monkeypatch):
    monkeypatch.setattr(tech_range, "_every_civ", lambda: frozenset({1, 2}))
    assert tech_range._civs_text((1, 2), str) == ""


def test_a_trigger_note_shows_until_triggers_are_read():
    _line, unread = tech_range.describe(ranges(CASTLE, BRITONS), triggers=trigger_range.UNREAD)
    _line, read = tech_range.describe(ranges(CASTLE, BRITONS), triggers=None)
    _line, unreadable = tech_range.describe(ranges(CASTLE, BRITONS), triggers=trigger_range.UNREADABLE)
    assert tech_range.TRIGGERS_UNREAD in unread and tech_range.TRIGGERS_UNREAD not in read
    assert tech_range.TRIGGERS_UNREADABLE in unreadable and tech_range.TRIGGERS_UNREADABLE not in read


def test_no_rows_or_no_table_key_hides_the_line(monkeypatch):
    assert tech_range.describe(ranges(VILLAGER, BRITONS), triggers=None) == ("", "")
    monkeypatch.setattr(tech_range, "_inverted", lambda: ({}, {}, {}))
    assert tech_range.describe(ranges(CASTLE, TEUTONS), triggers=None) == ("", "")


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ([Change(1, add=1), Change(2, add=2)], 11),
        ([Change(1, set_to=4), Change(2, add=1)], 5),
        ([Change(1, add=2), Change(2, multiply=0.5)], 5),
        ([Change(1, set_to=4), Change(2, set_to=6)], 6),
        ([Change(1, add=-20)], 0),
        ([Change(1, becomes=5), Change(2, add=1)], 9),
    ],
    ids=["adds", "set-then-add", "add-then-multiply", "last-set-wins", "clamped", "upgrade-skipped"],
)
def test_total_applies_sets_then_adds_then_multiplies(changes, expected):
    assert tech_range.total(8, changes) == expected
