"""TASK-515.08: an Age of Empires 1.15 file shown with Return of Rome data has its
live consts mapped by descape/id_maps/aoe1_to_ror.json, and put back under other
data. The third exception to "a placed unit's unit_const never changes"
(AGENTS.md): its guard and its scope. No third-party bytes: the 1.15 file is
test_aoe1_format.py's packed one, with units the table moves."""

from __future__ import annotations

import copy
import json

import pytest
import test_aoe1_format

from descape import (
    batch_api,
    game_dataset,
    games,
    id_map,
    legacy_convert,
    legacy_write,
    prefabs,
    scenario_format,
    scenario_io,
    settings,
    terrain_palette,
    unit_kind,
)
from descape.region_clipboard import RegionBlock
from descape.scenario_write import build_patched

from conftest import blank_window, close_window, legacy_loaded

# GAIA: two AoE1 trees that Return of Rome numbers as other objects, an id with no row, and two
# palms the table shows as one RoR const. Player 1: Gazelle (AoE1 65, RoR 22).
_UNITS = ([(121, 1.5, 2.5), (142, 2.5, 2.5), (9999, 0.5, 0.5), (150, 0.5, 1.5), (151, 1.5, 0.5)], [(65, 3.25, 0.75)])
_STORED = [121, 142, 9999, 150, 151, 65]
_KEYS = {"hand", "unit", "forest", "name", "name-nonum", "same-id", id_map.FALLBACK}


def _raw(monkeypatch) -> bytes:
    monkeypatch.setattr(test_aoe1_format, "_UNITS", _UNITS)
    return test_aoe1_format._raw()


@pytest.fixture
def aoe1(monkeypatch):
    return scenario_io.load_map_and_units_from_bytes(_raw(monkeypatch), "tiny.scx")


def _consts(loaded) -> list[int]:
    return [u.unit_const for units in loaded.unit_manager.units for u in units]


def _rows() -> dict[int, dict]:
    path = games.ROR.id_map(scenario_format.IDS_AOE1)
    return {int(k): row for k, row in json.loads(path.read_text(encoding="utf-8"))["units"].items()}


def _mapped() -> list[int]:
    rows = _rows()
    return [rows[c]["ror"] if c in rows else c for c in _STORED]


def _catalog(game) -> dict[int, dict]:
    path = game.tables_dir / "object_catalog.json"
    return {int(k): v for k, v in json.loads(path.read_text(encoding="utf-8"))["objects"].items()}


def test_sync_maps_under_return_of_rome_and_restores_under_age_of_empires(aoe1):
    rows = _rows()
    mapped = _mapped()
    assert mapped[:2] != _STORED[:2] and mapped[-1] == 22, "the fixture's ids are ones the table moves"
    assert rows[150]["ror"] == rows[151]["ror"], "two stored ids shown as one const"
    gen = aoe1.unit_gen
    assert id_map.sync(aoe1, games.ROR)
    assert _consts(aoe1) == mapped and aoe1.unit_gen == gen + 1
    assert not id_map.sync(aoe1, games.ROR), "a repeat is a no-op"
    assert aoe1.unit_gen == gen + 1
    assert id_map.sync(aoe1, games.AOE1)
    assert _consts(aoe1) == _STORED and aoe1.unit_gen == gen + 2
    assert aoe1.id_map is None and id_map.stored_id(aoe1, 0, aoe1.unit_manager.units[0][0]) is None
    assert id_map.sync(aoe1, games.ROR) and _consts(aoe1) == mapped
    assert id_map.sync(aoe1, games.AOE2) and _consts(aoe1) == _STORED, "a game with no table restores too"


def test_an_id_with_no_row_stays_and_is_counted(aoe1):
    rows = _rows()
    assert 9999 not in rows
    id_map.sync(aoe1, games.ROR)
    assert aoe1.unit_manager.units[0][2].unit_const == 9999
    fallbacks = sum(1 for c in _STORED if c in rows and rows[c]["how"] == id_map.FALLBACK)
    assert id_map.match_counts(aoe1) == (fallbacks, 1), "a no-row id is counted apart from the nearest kind"


def test_stored_id_reads_the_files_const_by_unit(aoe1):
    id_map.sync(aoe1, games.ROR)
    gazelle = aoe1.unit_manager.units[1][0]
    assert id_map.stored_id(aoe1, 1, gazelle) == 65 and gazelle.unit_const == 22
    assert id_map.stored_id(aoe1, 0, gazelle) is None, "matched by identity within the player"
    assert id_map.stored_id(None, 1, gazelle) is None


def test_a_mapped_document_saves_its_stored_bytes(aoe1):
    """Nothing is written from the mapped consts: units come from the original bytes."""
    id_map.sync(aoe1, games.ROR)
    patched = build_patched(aoe1)
    assert (patched.header, patched.body) == (aoe1.header_bytes, aoe1.decompressed_body)


def test_the_guard_raises_outside_a_view_only_document_in_an_id_space(aoe1):
    de = scenario_io.load_map_and_units(scenario_io.BLANK_TEMPLATE_PATH)
    table = id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1))
    for call in (lambda: id_map.apply(de, table), lambda: id_map.restore(de)):
        with pytest.raises(ValueError, match="view-only legacy document"):
            call()
    before = _consts(de)
    assert not id_map.sync(de, games.ROR) and not id_map.sync(de, games.AOE1)
    assert _consts(de) == before and de.stored_ids is None
    with legacy_write._allow_for_oracle(aoe1.source_format.data_version), pytest.raises(ValueError, match="view-only legacy document"):
        id_map.apply(aoe1, table)
    assert _consts(aoe1) == _STORED


def _row_class(k: int, row: dict, aoe1: dict[int, dict]) -> int:
    """An AoE1 id's class from the 1997 catalog; an AoE:DE-only id's from its row (TASK-516)."""
    return row["class"] if row.get("from") == "aoede" else aoe1[k]["class"]


def test_the_table_covers_the_catalog_and_names_real_objects():
    rows, aoe1, ror = _rows(), _catalog(games.AOE1), _catalog(games.ROR)
    assert set(aoe1) <= set(rows), "every AoE1 catalog id has a row"
    bad = [(k, r) for k, r in rows.items() if r["ror"] not in ror or r["how"] not in _KEYS]
    assert not bad
    # AoE:DE's own rows sit past the 1997 catalog, never over an AoE1 id.
    assert all((k in aoe1) != (r.get("from") == "aoede") for k, r in rows.items())
    # RoR moved many units to other classes; only the unit key (both sources agreeing) or a hand row may cross.
    crossed = [k for k, r in rows.items() if _row_class(k, r, aoe1) != ror[r["ror"]]["class"] and r["how"] not in {"hand", "unit"}]
    assert not crossed


def test_class_11_rows_never_draw_a_live_object():
    """AoE1's corpses, missiles and smoke (class 11) never take the same-id key, whose RoR rows there
    are seagulls and dragons; an unmatched non-corpse falls back to an object with no graphic."""
    rows, aoe1, ror = _rows(), _catalog(games.AOE1), _catalog(games.ROR)
    effects = {k: r for k, r in rows.items() if k in aoe1 and aoe1[k]["class"] == 11}
    assert effects and not [k for k, r in effects.items() if r["how"] == "same-id"]
    loose = [k for k, r in effects.items() if r["how"] == id_map.FALLBACK and not aoe1[k]["code"].lower().startswith("dead")]
    assert loose and all(ror[effects[k]["ror"]].get("no_graphic") for k in loose)


def test_batch_api_load_maps_and_other_legacy_documents_are_left_alone(tmp_path, monkeypatch):
    path = tmp_path / "tiny.scx"
    path.write_bytes(_raw(monkeypatch))
    loaded = batch_api.load(path)
    assert game_dataset.game() is games.ROR and _consts(loaded) == _mapped()
    aoc = legacy_loaded(game="scn-aoc")
    table = id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1))
    with pytest.raises(ValueError, match="view-only legacy document"):
        id_map.apply(aoc, table)
    before = _consts(aoc)
    assert not id_map.sync(aoc, games.ROR) and _consts(aoc) == before and aoc.stored_ids is None
    converted = scenario_io.load_map_and_units_from_bytes(legacy_convert.convert(aoc)[0], "c.aoe2scenario")
    before = _consts(converted)
    assert not id_map.sync(converted, games.ROR) and _consts(converted) == before and converted.stored_ids is None


def test_each_id_map_file_ships():
    for game in games.GAMES:
        for space, _name in game.id_maps:
            assert game.id_map(space).is_file(), (game.id, space)
    assert games.ROR.id_map(scenario_format.IDS_AOE1).parent == games.ID_MAPS_DIR
    assert games.AOE1.id_map(scenario_format.IDS_AOE1) is None and games.ROR.id_map(None) is None


def test_a_mapped_block_is_refused_as_a_prefab(tmp_path):
    block = RegionBlock(width=1, height=1, terrain_ids=(0,), elevations=(0,), layers=(0,), units=(), mapped=True)
    with pytest.raises(prefabs.PrefabRefused, match="matched by a table"):
        prefabs.save_block(block, "trees", folder=tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_viewer_maps_on_load_shows_the_stored_id_and_restores_on_a_switch(aoe1, tmp_path, monkeypatch):
    from descape import viewer_game_root
    from descape.unit_pick import UnitEntry, unit_key

    path = tmp_path / "tiny.scx"
    path.write_bytes(_raw(monkeypatch))
    window = blank_window(load=False)
    try:
        window.load_scenario(path)
        shown = window.scenario
        assert _consts(shown) != _STORED and shown.id_map is not None
        assert any("matched to Return of Rome's by a table" in line for line in viewer_game_root.status_lines(window))
        gazelle = shown.unit_manager.units[1][0]
        window.units_panel.show_unit(UnitEntry(1, gazelle, 3, 0, 0))
        assert window.units_panel.selection_card.const_label.text() == "22 (stored Age of Empires id 65)"
        palms = shown.unit_manager.units[0][3:5]
        window._select_unit_keys([unit_key(0, unit) for unit in palms])
        label = window.units_panel.selection_card.const_label
        assert label.text() == f"{palms[0].unit_const} (stored Age of Empires ids mixed)", "a group with one shown const"
        window._select_unit_keys([unit_key(1, gazelle)])
        assert label.text() == "22 (stored Age of Empires id 65)"

        lines = []
        monkeypatch.setattr(window, "_log_status", lambda text, **_kw: lines.append(text))
        monkeypatch.setattr(window, "_ask_prefab_name", lambda _default: pytest.fail("asked for a name it would refuse"))
        window._region = (0, 0, test_aoe1_format._MAP, test_aoe1_format._MAP)
        window.copy_region()
        assert window._clipboard_history.active_block.mapped
        assert window.copy_units() and window._clipboard_history.active_block.mapped
        window._save_entry_as_prefab()
        assert lines[-1].startswith("Save as Prefab refused:")

        from descape.unit_model import UnitEditModel

        model = window.unit_edits = UnitEditModel(window.scenario)  # as the idle prebuild leaves it
        settings.set_game_data(games.AOE2.id)
        window.apply_game_data()
        assert _consts(window.scenario) == _STORED and window.scenario.id_map is None
        assert window.unit_edits is model
        model._check_states(range(9))  # its kept states follow the swapped consts
        assert not any("by a table" in line for line in viewer_game_root.status_lines(window))
        assert label.text() == "65", "the card is re-shown after the switch"
        window._save_entry_as_prefab()
        assert lines[-1].startswith("Save as Prefab refused:"), "a block copied while mapped stays refused"
    finally:
        close_window(window)


# TASK-515.10: a 6x4 palm grove in placement order, then one unit per exclusion (see _EXCLUDED),
# last a palm whose stored rotation the test sets to 2.0.
_GROVE = [(121, 0.5 + x * 0.5, 0.5 + y * 0.5) for y in range(4) for x in range(6)]
_EXCLUDED = {115: "multi-frame AoE1 art", 244: "shown as a farm", 59: "same-id forage", 164: "cactus, not eye candy",
             349: "a same-id row the test's table adds", 393: "no AoE1 graphic entry"}
_SPREAD_UNITS = ([*_GROVE, *((c, 3.5, 3.5) for c in _EXCLUDED), (121, 0.5, 3.5)], [])


@pytest.fixture
def grove(monkeypatch):
    monkeypatch.setattr(test_aoe1_format, "_UNITS", _SPREAD_UNITS)
    loaded = scenario_io.load_map_and_units_from_bytes(test_aoe1_format._raw(), "tiny.scx")
    loaded.unit_manager.units[0][-1].rotation = 2.0
    return loaded


def test_a_mapped_grove_draws_a_spread_of_variants_and_only_the_one_look_objects(grove):
    from descape import unit_variant

    n = len(_GROVE)
    table = copy.copy(id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1)))
    table.ids = {**table.ids, 349: 349}
    with game_dataset.activated(games.ROR.id):
        id_map.apply(grove, table)
        kinds = terrain_palette.TREE_UNIT_IDS | unit_kind.eye_candy_consts()
        assert {349, table.ids[393]} <= kinds, "the same-id and no-entry units would be spread but for their clause"
        palm = grove.unit_manager.units[0][0].unit_const
        count = unit_variant.variant_count_for(palm)
        spread = id_map.drawn_variant_overrides(grove)
        assert set(spread) == {(0, i) for i in range(n)}, "every grove palm and nothing else"
        assert all(v.is_integer() and 0 <= v < count for v in spread.values())
        assert len(set(spread.values())) >= n // 2, "the mix spreads a row-major grove (18 of 24 today)"
        assert id_map.drawn_variant_overrides(grove) == spread
    id_map.sync(grove, games.AOE1)
    assert id_map.drawn_variant_overrides(grove) == {}


def test_the_spread_reaches_the_render_overrides_and_a_switch_drops_it(grove, monkeypatch):
    from descape import render_units

    with game_dataset.activated(games.ROR.id):
        id_map.sync(grove, games.ROR)
        spread = id_map.drawn_variant_overrides(grove)
        drawn = render_units.wall_variant_rotation_overrides(grove)
        assert spread and spread.items() <= drawn.items()
        # A regression guard, not independent evidence: no unit is edited, so the bytes are stored ones.
        patched = build_patched(grove)
        assert (patched.header, patched.body) == (grove.header_bytes, grove.decompressed_body), "save stays stored bytes"
        id_map.sync(grove, games.AOE1)
        assert not set(spread) & set(render_units.wall_variant_rotation_overrides(grove)), "unit_gen drops the memo"
        # The control: without the merge the grove draws its stored 0 throughout.
        monkeypatch.setattr(id_map, "drawn_variant_overrides", lambda _loaded: {})
        id_map.sync(grove, games.ROR)
        off = render_units.wall_variant_rotation_overrides(grove)
        units = grove.unit_manager.units[0]
        assert {off.get((0, i), float(units[i].rotation)) for i in range(len(_GROVE))} == {0.0}


# The shown consts the spread reaches over the whole table: the trees, plus the rock, skeleton and crack.
_SPREAD_SHOWN = {349, 350, 351, 411, 1250, 1717, 2583, 623, 710, 241}


def _spread_rows() -> dict[int, int]:
    """stored -> shown for every table row the spread selects (Decision 1 of the TASK-515.10 plan)."""
    graphics = json.loads((games.AOE1.tables_dir / "unit_graphic_map.json").read_text(encoding="utf-8"))["graphics"]
    one = {int(k) for k, g in graphics.items() if g.get("angle_count") == 1 and "variant_count" not in g}
    from descape import unit_variant

    kinds = terrain_palette.TREE_UNIT_IDS | unit_kind.eye_candy_consts()
    return {
        k: r["ror"] for k, r in _rows().items()
        if k != r["ror"] and k in one and r["ror"] in kinds and unit_variant.is_cyclable(r["ror"])
    }


def test_the_spread_reaches_the_trees_rock_skeleton_and_crack_over_the_whole_table():
    with game_dataset.activated(games.ROR.id):
        assert set(_spread_rows().values()) == _SPREAD_SHOWN


@pytest.mark.corpus
def test_each_spread_const_draws_a_distinct_frame_per_variant():
    """The legacy tree precedent covers only trees under AoE2 data: under Return of Rome's own art,
    variant k of every shown const the spread reaches (rocks and decals too) draws its own frame."""
    from descape import asset_source, unit_sprites, unit_variant

    with game_dataset.activated(games.ROR.id):
        if asset_source.get_install_path() is None:
            pytest.skip("no Return of Rome install visible: set AOE2DE_INSTALL_PATH to the AoE2:DE one")
        bad = []
        for const in sorted(_SPREAD_SHOWN):
            count = unit_variant.variant_count_for(const)
            entry = unit_sprites.graphic_map()[const]
            if unit_sprites.sld_frame_count(entry["file_name"]) != count * int(entry["frame_count"]):
                bad.append((const, "frame count"))
            draws = [unit_sprites.sprite_for(const, float(k), 0, 32) for k in range(count)]
            if None in draws or len({d.rgba.tobytes() for d in draws}) != count:
                bad.append((const, "draws"))
        assert not bad
