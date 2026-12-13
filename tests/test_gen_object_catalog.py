"""GH #372: tools/gen_object_catalog.py's sparse `civ_icons` and `civ_string_ids` keys, and GH
#49's tech range keys, from stand-ins shaped like genieutils' objects. Install-free, except the corpus
test at the end, which checks the committed pairs against a real install."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from descape import asset_source, object_catalog

TOOLS = Path(__file__).resolve().parent.parent / "tools"


@pytest.fixture()
def gen(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("gen_object_catalog")


def unit(icon: int, enabled: bool = True, string_id: int = 5000, **fields) -> NS:
    return NS(**{
        "name": "MONKX", "language_dll_name": string_id, "class_": 18, "type": 70, "hide_in_editor": 0,
        "icon_id": icon, "creatable": None, "standing_graphic": (10, -1), "resource_storages": (),
        "obstruction_type": 0, "combat_level": 0, "terrain_restriction": 0, "clearance_size": (0, 0),
        "placement_side_terrain": (), "enabled": enabled, "collision_size_x": 0.0, "collision_size_y": 0.0,
        "speed": None, "interaction_mode": 0, **fields,
    })


def test_the_map_edge_keys_are_present_only_when_they_add_something(gen):
    """GH #152: a Lion's collision differs from its clearance, a Villager's does not."""
    lion = unit(1, clearance_size=(0.5, 0.5), collision_size_x=0.25, collision_size_y=0.25, speed=0.7, interaction_mode=4)
    villager = unit(2, clearance_size=(0.2, 0.2), collision_size_x=0.2, collision_size_y=0.2, speed=0.8)
    hawk = unit(3, collision_size_x=0.1, collision_size_y=0.1, speed=0.0)
    entries = gen._object_entries([lion, villager, hawk], frozenset())
    assert (entries["0"]["collision"], entries["0"]["speed"], entries["0"]["interaction"]) == ([0.25, 0.25], 0.7, 4)
    assert "collision" not in entries["1"] and "interaction" not in entries["1"]
    assert entries["2"]["collision"] == [0.1, 0.1], "compared with no clearance as 0"
    assert "speed" not in entries["2"], "speed 0 is left out"


def civs(*lists) -> list[NS]:
    return [NS(units=units) for units in lists]


def test_only_a_civ_whose_icon_differs_gets_an_override(gen):
    gaia = [unit(33), unit(17)]
    table = civs(gaia, [unit(33), unit(17)], [unit(218, enabled=False), unit(17)], [unit(292), unit(613)])
    entries = gen._object_entries(gaia, frozenset(), table)
    assert entries["0"]["civ_icons"] == {"2": 218, "3": 292}, "a disabled copy counts"
    assert entries["1"]["civ_icons"] == {"3": 613}
    assert entries["0"]["icon"] == 33, "GAIA's icon stays the row's own"


def test_no_override_leaves_the_key_out(gen):
    gaia = [unit(33)]
    entries = gen._object_entries(gaia, frozenset(), civs(gaia, [unit(33)]))
    assert "civ_icons" not in entries["0"]
    assert "civ_icons" not in gen._object_entries(gaia, frozenset())["0"], "no civs passed"


def test_a_missing_or_short_civ_copy_is_skipped(gen):
    gaia = [unit(33), unit(17)]
    entries = gen._object_entries(gaia, frozenset(), civs(gaia, [None, unit(18)], [unit(34)]))
    assert entries["0"]["civ_icons"] == {"2": 34}
    assert entries["1"]["civ_icons"] == {"1": 18}, "civ 2's list stops before const 1"


def test_an_override_of_minus_one_is_kept(gen):
    gaia = [unit(33)]
    entries = gen._object_entries(gaia, frozenset(), civs(gaia, [unit(-1)]))
    assert entries["0"]["civ_icons"] == {"1": -1}


def test_only_a_civ_whose_name_id_differs_gets_a_civ_string_id(gen):
    gaia = [unit(33, string_id=5083), unit(17, string_id=5084)]
    table = civs(
        gaia,
        [unit(33, string_id=5083), unit(17, string_id=5084)],
        [unit(33, enabled=False, string_id=405052), unit(17, string_id=5084)],
        [unit(33, string_id=405052)],
    )
    entries = gen._object_entries(gaia, frozenset(), table)
    assert entries["0"]["civ_string_ids"] == {"2": 405052, "3": 405052}, "a disabled copy counts"
    assert "civ_string_ids" not in entries["1"], "civ 3's list stops before const 1, the rest are equal"
    assert entries["0"]["string_id"] == 5083, "GAIA's id stays the row's own"
    assert "civ_icons" not in entries["0"], "a name difference is no icon difference"


def test_no_civ_name_difference_leaves_the_key_out(gen):
    gaia = [unit(33)]
    assert "civ_string_ids" not in gen._object_entries(gaia, frozenset(), civs(gaia, [unit(33)], [unit(40)]))["0"]
    assert "civ_string_ids" not in gen._object_entries(gaia, frozenset())["0"], "no civs passed"


# -- GH #49 slice 3: the tech range keys --------------------------------------


def cmd(type_: int, a: int, b: int, c: int, d: float) -> NS:
    return NS(type=type_, a=a, b=b, c=c, d=d)


def ranged(max_range: float | None) -> NS:
    return NS(type_50=None if max_range is None else NS(max_range=max_range))


def tech(effect_id: int, required=(), count: int = 0, located: bool = True) -> NS:
    return NS(
        effect_id=effect_id,
        required_techs=list(required),
        required_tech_count=count,
        research_locations=[NS(location_id=82 if located else -1)],
    )


def dat(techs: list, effects: list, units: list) -> NS:
    return NS(techs=techs, effects=[NS(effect_commands=commands) for commands in effects], civs=[NS(units=units)])


@pytest.fixture()
def strict(gen):
    gen._game_root.set_lenient(False)
    yield gen._game_root
    gen._game_root.set_lenient(False)
    gen._game_root.WARNINGS.clear()


def run_ranges(gen, data, availability) -> dict[str, dict]:
    techs = {str(i): {} for i in range(len(data.techs))}
    gen._add_ranges(techs, data, availability)
    return techs


def test_range_commands_bake_sets_adds_and_multiplies_of_attribute_12_only(gen, strict):
    commands = [
        cmd(4, -1, 52, 12, 1.0),
        cmd(4, 82, -1, 12, 3.0),
        cmd(201, 82, -1, 12, 1.0),
        cmd(4, 82, -1, 9, 1.0),
        cmd(4, 73, -1, 12, 0.0),
        cmd(0, 79, -1, 12, 9.0),
        cmd(5, 79, -1, 12, 1.5),
    ]
    assert gen._range_commands(commands, 1) == [[4, -1, 52, 1], [4, 82, -1, 3], [0, 79, -1, 9], [5, 79, -1, 1.5]]


@pytest.mark.parametrize("team_type", [10, 14, 15])
def test_a_team_range_command_is_refused(gen, strict, team_type):
    with pytest.raises(SystemExit, match="team's max range"):
        gen._range_commands([cmd(team_type, 82, -1, 12, 1.0)], 7)
    strict.set_lenient(True)
    assert gen._range_commands([cmd(team_type, 82, -1, 12, 1.0), cmd(4, 82, -1, 12, 1.0)], 7) == [[4, 82, -1, 1]]
    assert [w["kind"] for w in strict.WARNINGS] == ["tech_range"]


def test_only_an_upgrade_that_changes_max_range_is_baked(gen):
    units = [ranged(6), ranged(7), ranged(8), ranged(8), None, ranged(None)]
    commands = [cmd(3, 0, 1, -1, 0), cmd(3, 2, 3, -1, 0), cmd(3, 0, 4, -1, 0), cmd(3, 0, 5, -1, 0), cmd(3, 0, 1, -1, 0)]
    assert gen._range_upgrades(commands, units) == [[0, 1]]


def test_a_combo_gets_after_and_drops_commands_on_consts_its_after_tech_upgrades_away(gen, strict):
    # 0 Fletching-like, 1 an upgrade of Dock 0 into Harbor 1, 2 the combo of both.
    data = dat(
        [tech(0), tech(1), tech(2, required=(0, 1), count=2, located=False)],
        [[cmd(4, 2, -1, 12, 1.0)], [cmd(3, 0, 1, -1, 0)], [cmd(4, 0, -1, 12, 1.0), cmd(4, 1, -1, 12, 1.0)]],
        [ranged(6), ranged(7), ranged(8)],
    )
    techs = run_ranges(gen, data, {1: ({0, 1, 2}, set()), 2: ({0}, set())})
    assert techs["2"] == {"range": [[4, 1, -1, 1]], "after": [0, 1]}
    assert techs["1"] == {"range_upgrades": [[0, 1]]} and "after" not in techs["0"]
    gen._add_civs(techs, ("research", "range", "range_upgrades"), {1: ({0, 1, 2}, set()), 2: ({0}, set())}, lambda s: s[0])
    assert techs["2"]["civs"] == [1], "civs comes from the fixed point, as for a researchable tech"


def test_after_leaves_out_a_requirement_the_civ_reaches_without_research(gen, strict):
    """943's shape: 2 of {Fletching 0, a civ's auto tech 1}; the civ reaches 1, so it needs only 0."""
    data = dat(
        [tech(0), tech(1, located=False), tech(2, required=(0, 1), count=2, located=False)],
        [[], [], [cmd(4, 5, -1, 12, 1.0)]],
        [],
    )
    assert run_ranges(gen, data, {1: ({0, 1, 2}, set())})["2"] == {"range": [[4, 5, -1, 1]], "after": [0]}


def test_a_combo_drops_a_const_every_reaching_civ_upgrades_away_through_its_auto_techs(gen, strict):
    """943's shape: 2 of {Fletching 0, auto 1, auto 2}; civ 1 reaches 1, civ 2 reaches 2,
    both turn Monastery 0 into Church 1; auto 2 alone also turns 2 into 3."""
    data = dat(
        [tech(0), tech(1, located=False), tech(2, located=False), tech(3, required=(0, 1, 2), count=2, located=False)],
        [[], [cmd(3, 0, 1, -1, 0)], [cmd(3, 0, 1, -1, 0), cmd(3, 2, 3, -1, 0)], [cmd(4, c, -1, 12, 1.0) for c in (0, 1, 2)]],
        [ranged(0), ranged(4), ranged(5), ranged(6)],
    )
    techs = run_ranges(gen, data, {1: ({0, 1, 3}, set()), 2: ({0, 2, 3}, set())})
    assert techs["3"] == {"range": [[4, 1, -1, 1], [4, 2, -1, 1]], "after": [0]}, "const 2 is gone for civ 2 only"
    assert techs["1"] == {"range_upgrades": [[0, 1]], "after": []}, "an auto tech is a civ bonus had at start"


def test_a_combo_needing_one_of_two_researchable_techs_is_refused(gen, strict):
    data = dat(
        [tech(0), tech(1), tech(2, required=(0, 1), count=1, located=False)],
        [[], [], [cmd(4, 5, -1, 12, 1.0)]],
        [],
    )
    with pytest.raises(SystemExit, match="Tech 2 fires after some"):
        run_ranges(gen, data, {1: ({0, 2}, set())})
    strict.set_lenient(True)
    assert run_ranges(gen, data, {1: ({0, 2}, set())})["2"] == {}, "lenient: the tech is left out"
    assert [w["kind"] for w in strict.WARNINGS] == ["tech_range"]


def test_committed_tables_carry_the_measured_range_rows() -> None:
    techs = object_catalog.dat_techs()
    assert [4, -1, 52, 1] in techs[199]["range"] and [4, 82, -1, 1] in techs[199]["range"], "Fletching: towers, Castle"
    assert [c for c in techs[943]["range"] if c[1] == 1806] == [[4, 1806, -1, 1]] * 2 and techs[943]["after"] == [199]
    monasteries = {104, 30, 31, 32}  # 930 and 941 turn every one into a Fortified Church
    assert not any(c[1] in monasteries for t in (943, 944, 945) for c in techs[t]["range"])
    assert techs[930]["after"] == [] and techs[941]["after"] == []
    assert techs[669]["range"] == [[4, 1189, -1, 1]] and techs[669]["civs"] == [29], "only the Harbor"
    assert techs[1197]["range_upgrades"] == [[109, 2276]]
    aoc = json.loads((Path(object_catalog.__file__).parent / "aoc" / "object_catalog.json").read_text())["techs"]
    assert aoc["452"]["range"] and aoc["452"]["after"] == [102], "the Age of Kings Korean tower bonus"


@pytest.mark.corpus
def test_every_committed_civ_icon_resolves_to_a_file_the_install_ships() -> None:
    """Needs AOE2DE_INSTALL_PATH. Each committed civ_icons pair goes through
    portrait_for() (icon_for() plus the building flag) to unit_icon_path(), the
    portrait's own lookup; every pair that finds no file is listed. A -1 pair
    means "no portrait" by design (icon_for() returns None) and is skipped."""
    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible: set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    pairs = [
        (int(const), int(civ), icon)
        for const, row in object_catalog._dat_table()["objects"].items()
        for civ, icon in row.get("civ_icons", {}).items()
        if icon >= 0
    ]
    assert len(pairs) > 500, f"only {len(pairs)} civ_icons pairs; is the committed catalog complete?"
    missing = []
    for const, civ, icon in pairs:
        found, building = object_catalog.portrait_for(const, civ)
        path = asset_source.unit_icon_path(found, building)
        if found != icon or path is None or not path.is_file():
            missing.append((const, civ, icon, found, building))
    assert not missing, f"{len(missing)} of {len(pairs)} pairs ship no file (const, civ, icon, looked up, building): {missing}"
