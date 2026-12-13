"""TASK-766: a region or units copied from a document an id map shows (an AoE:DE .aoescn, an
Age of Empires 1.15 file) paste into a Return of Rome document. The copy takes the map's
terrain rows and shown consts, drops units with no row, copies the drawn variant (AGENTS.md's
"Copy from an id-mapped document" exception), and every pasted wall re-derives its shape.
No third-party bytes: the files are test_aoede_format.py's and test_aoe1_format.py's packed ones."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import test_aoe1_format
import test_aoede_format

from descape import (
    batch_api,
    game_dataset,
    games,
    id_map,
    region_clipboard,
    region_transform,
    scenario_format,
    scenario_io,
    unit_variant,
    wall_run,
)
from descape.id_map import CopyView

import conftest

_WALL = 72
_RADIAN = 2.0944  # an AoE:DE wall's stored 2*pi/3: neither encoding variant_index() reads
# GAIA: a spread palm, a no-row id, a fallback tree, a three-wall run; player 1: one AoE1 unit.
_GAIA = [(121, 0.5, 0.5, 0.0), (9999, 1.5, 0.5, 0.0), (148, 2.5, 0.5, 0.0)] + [(_WALL, x + 0.5, 2.5, _RADIAN) for x in range(3)]
_UNITS = (_GAIA, [(93, 3.25, 0.75, 1.5)])


def _table():
    return id_map.table(games.ROR.id_map(scenario_format.IDS_AOE1))


@pytest.fixture
def aoescn(tmp_path):
    path = tmp_path / "ford.aoescn"
    path.write_bytes(test_aoede_format._raw(units=_UNITS))
    return path


# copy_view() -------------------------------------------------------------------------------


def test_copy_view_raises_outside_a_mapped_format_and_is_none_with_the_map_restored(aoescn):
    with pytest.raises(ValueError, match="view-only legacy document"):
        id_map.copy_view(scenario_io.load_map_and_units(scenario_io.BLANK_TEMPLATE_PATH))
    loaded = batch_api.load(aoescn)
    assert id_map.copy_view(loaded) is not None
    id_map.sync(loaded, games.AOE1)
    assert id_map.copy_view(loaded) is None


def test_copy_view_gives_the_rows_the_spread_variant_and_the_copied_status(aoescn, monkeypatch):
    loaded = batch_api.load(aoescn)
    gaia = loaded.unit_manager.units[0]
    gaia[0].status = 7
    spread = id_map.drawn_variant_overrides(loaded)
    assert set(spread) == {(0, 0), (0, 2)}, "the palm and the fallback oak spread, the walls do not"
    view = id_map.copy_view(loaded)
    assert view.terrain == _table().terrains and view.terrain[24] == 41
    assert view.no_row == {id(gaia[1])} and view.fallback == {id(gaia[2])}
    assert view.rotation == {id(gaia[0]): spread[(0, 0)], id(gaia[2]): spread[(0, 2)]}
    assert view.status == {id(gaia[0]): 2}
    assert view.frame == {}, "a palm's frame does not follow its variant"
    assert view.counts(gaia) == (1, 1)

    monkeypatch.setattr(unit_variant, "frame_follows_variant", lambda const: const == gaia[0].unit_const)
    assert id_map.copy_view(loaded).frame == {id(gaia[0]): int(spread[(0, 0)])}


def test_a_stored_non_zero_variant_gets_no_override(tmp_path):
    path = tmp_path / "set.aoescn"
    path.write_bytes(test_aoede_format._raw(units=([(121, 0.5, 0.5, 3.0)], [])))
    assert id_map.copy_view(batch_api.load(path)).rotation == {}


def test_a_shown_const_equal_to_a_no_row_stored_id_is_not_left_out(tmp_path, monkeypatch):
    """The palm shows as 351; a unit storing 351 with no row keeps 351 too. Identity, not consts, says which is no-row."""
    shown = _table().ids[121]
    table = copy.copy(_table())
    table.ids = {k: v for k, v in table.ids.items() if k != shown}
    monkeypatch.setattr(id_map, "table", lambda _path: table)
    path = tmp_path / "twin.aoescn"
    path.write_bytes(test_aoede_format._raw(units=([(121, 0.5, 0.5, 0.0), (shown, 1.5, 0.5, 0.0)], [])))
    loaded = batch_api.load(path)
    palm, twin = loaded.unit_manager.units[0]
    assert palm.unit_const == twin.unit_const == shown
    assert id_map.copy_view(loaded).no_row == {id(twin)}


# copy_region() / copy_units() with a view -----------------------------------------------------


def _unit(const, x, y, ref, holder=-1, rotation=0.0, status=2, frame=0):
    return SimpleNamespace(player=0, unit_const=const, x=x, y=y, z=0.0, rotation=rotation, status=status,
                           initial_animation_frame=frame, caption_string_id=-1, caption_string="",
                           reference_id=ref, garrisoned_in_id=holder, capture_flag=-1)


def _scene():
    tiles = [SimpleNamespace(terrain_id=t, elevation=1, layer=-1) for t in (24, 0, 31, 99)]
    holder, gone = _unit(11, 0.5, 0.5, 1), _unit(12, 1.5, 0.5, 2)
    rider, keep = _unit(13, 0.5, 1.5, 3, holder=2), _unit(14, 1.5, 1.5, 4, holder=1)
    mm = SimpleNamespace(terrain=tiles, map_width=2, map_height=2)
    return mm, SimpleNamespace(units=[[holder, gone, rider, keep]]), (holder, gone, rider, keep)


def test_copy_region_with_a_view_translates_tiles_drops_no_row_units_and_overrides():
    mm, um, (holder, gone, _rider, keep) = _scene()
    view = CopyView({24: 41, 31: 11}, frozenset({id(gone)}), frozenset(), {id(holder): 5.0}, {id(holder): 5}, {id(keep): 2})
    keep.status = 7
    block = region_clipboard.copy_region(mm, um, 0, 0, 2, 2, view=view)
    assert block.terrain_ids == (41, 0, 11, 99), "an id off the rows stays as stored"
    assert block.elevations == (1, 1, 1, 1) and block.layers == (-1,) * 4
    assert [u.unit_const for u in block.units] == [11, 13, 14]
    assert [u.garrison_slot for u in block.units] == [-1, -1, 0], "a link to the dropped unit is severed"
    assert (block.units[0].rotation, block.units[0].initial_animation_frame) == (5.0, 5)
    assert block.units[2].status == 2 and block.units[1].status == 2
    assert (block.units[1].rotation, block.units[1].initial_animation_frame) == (0.0, 0), "no override: verbatim"


def test_copy_region_without_a_view_keeps_every_unit_and_stored_tile():
    mm, um, _units = _scene()
    plain = region_clipboard.copy_region(mm, um, 0, 0, 2, 2)
    assert plain.terrain_ids == (24, 0, 31, 99) and [u.unit_const for u in plain.units] == [11, 12, 13, 14]
    assert [u.garrison_slot for u in plain.units] == [-1, -1, 1, 0]


def test_copy_units_with_a_view_leaves_no_row_units_out_and_none_when_all_are():
    _mm, um, (holder, gone, rider, _keep) = _scene()
    view = CopyView({}, frozenset({id(gone), id(rider)}), frozenset(), {}, {}, {})
    block = region_clipboard.copy_units(um, [holder, gone], view=view)
    assert [u.unit_const for u in block.units] == [11, 14], "the no-row rider stays behind, the kept occupant rides"
    assert region_clipboard.copy_units(um, [gone], view=view) is None


def test_the_stamp_of_a_mapped_block_is_the_shown_games_and_not_legacy():
    assert region_clipboard.stamp_fields("aoe1", True, True, "ror") == {"dataset": "ror", "legacy": False, "mapped": True}
    assert region_clipboard.stamp_fields("aoc", True, False, "aoe2") == {"dataset": "aoc", "legacy": True, "mapped": False}


# Walls ------------------------------------------------------------------------------------------


def test_rederive_all_reshapes_a_pasted_wall_whose_decoded_index_already_matches():
    tiles = {(0, 0)}
    derived = wall_run._arriving_shape((0, 0), tiles)
    kwargs = {"pre_tiles": set(), "existing_walls": []}
    assert wall_run.plan_paste(tiles, [(0, (0, 0), float(derived))], **kwargs).shapes == {}
    assert wall_run.plan_paste(tiles, [(0, (0, 0), float(derived))], rederive_all=True, **kwargs).shapes == {0: derived}


# In the window ----------------------------------------------------------------------------------

pytestmark_gui = pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")


@pytest.fixture
def window():
    w = conftest.blank_window(load=False)
    yield w
    conftest.close_window(w)


def _logged(window, monkeypatch) -> list[str]:
    lines: list[str] = []
    monkeypatch.setattr(window, "_log_status", lambda message, **_kw: lines.append(message))
    return lines


def _units(scenario) -> list:
    return [u for units in scenario.unit_manager.units for u in units]


def _paste_into_ror(window, ror_path, at=(5, 5)):
    window.load_scenario(ror_path)
    assert window.game_data_lock_reason() is None
    before = {id(u) for u in _units(window.scenario)}
    window._hover_tile = at
    window.paste_region()
    return [u for u in _units(window.scenario) if id(u) not in before]


def _assert_walls_rederived(units):
    walls = [u for u in units if u.unit_const == _WALL]
    assert len(walls) == 3
    for wall in walls:
        r = float(wall.rotation)
        assert r.is_integer() and 0 <= r <= 4, f"wall stored {r}, not a literal shape"


@pytestmark_gui
def test_a_region_copied_from_an_aoescn_pastes_into_a_return_of_rome_document(window, aoescn, tmp_path, monkeypatch):
    from testkit.ror_fixture import ror_copy

    ror_path = ror_copy(tmp_path)
    window.load_scenario(aoescn)
    src = window.scenario
    assert src.id_map is not None and window._file_is_legacy()
    src.map_manager.terrain[0].terrain_id = 24
    src.unit_manager.units[0][0].status = 7
    spread = id_map.drawn_variant_overrides(src)[(0, 0)]
    lines = _logged(window, monkeypatch)
    window._region = (0, 0, test_aoede_format._MAP, test_aoede_format._MAP)
    window.copy_region()
    block = window._clipboard_history.active_block
    assert (block.dataset, block.legacy, block.mapped) == (games.ROR.id, False, True)
    assert "1 with no Return of Rome match left out, 1 copied as the nearest kind" in lines[-1]

    pasted = _paste_into_ror(window, ror_path)
    mm = window.scenario.map_manager
    assert mm.terrain[5 * mm.map_width + 5].terrain_id == 41, "AoE:DE's Grass Sand 1 lands as the table's row"
    table = _table()
    consts = sorted(u.unit_const for u in pasted)
    assert consts == sorted([table.ids[121], table.ids[148], _WALL, _WALL, _WALL, table.ids[93]])
    palm = next(u for u in pasted if u.unit_const == table.ids[121])
    assert float(palm.rotation) == spread and palm.status == 2
    _assert_walls_rederived(pasted)

    # Turning the armed paste ends in the re-derive too.
    window.on_region_transform(region_transform.ROTATE_CW)
    assert lines[-1].startswith("Rotated pasted region"), lines[-1]
    turned = [u for u in _units(window.scenario) if u.unit_const == _WALL]
    _assert_walls_rederived(turned)
    tiles = {(int(u.x), int(u.y)) for u in turned}
    assert {float(u.rotation) for u in turned} == {float(wall_run._arriving_shape(t, tiles)) for t in tiles}, "neighbour shapes"

    # Refused on an AoE2 document by game, and on a second mapped document by its lock.
    lines.clear()
    window.load_scenario(scenario_io.BLANK_TEMPLATE_PATH)
    window._hover_tile = (5, 5)
    window.paste_region()
    assert any(line.startswith("Paste refused: Copied with Return of Rome") for line in lines)
    window.load_scenario(aoescn)
    lines.clear()
    window.paste_region()
    assert any(line.startswith("Paste refused:") for line in lines)
    assert not window.edit_history.is_dirty


@pytestmark_gui
def test_copy_units_from_an_aoescn_pastes_and_an_all_no_row_selection_says_why(window, aoescn, tmp_path, monkeypatch):
    from descape.unit_pick import UnitEntry
    from testkit.ror_fixture import ror_copy

    ror_path = ror_copy(tmp_path)
    window.load_scenario(aoescn)
    gaia = window.scenario.unit_manager.units[0]
    lines = _logged(window, monkeypatch)
    assert not window.copy_units([UnitEntry(0, gaia[1], 1, 0, 0)])
    assert lines[-1] == "Nothing copied; 1 with no Return of Rome match left out"
    assert window.copy_units([UnitEntry(0, u, i, 0, 0) for i, u in enumerate(gaia)])
    assert window._clipboard_history.active_block.dataset == games.ROR.id
    assert "1 with no Return of Rome match left out, 1 copied as the nearest kind" in lines[-1]
    pasted = _paste_into_ror(window, ror_path)
    assert len(pasted) == 5
    _assert_walls_rederived(pasted)


def _aoe1_path(tmp_path, monkeypatch):
    units = ([(c, x, y) for c, x, y, _r in _GAIA], [(4, 3.25, 0.75)])
    monkeypatch.setattr(test_aoe1_format, "_UNITS", units)
    path = tmp_path / "tiny.scx"
    path.write_bytes(test_aoe1_format._raw())
    return path


@pytestmark_gui
def test_a_1_15_region_pastes_into_return_of_rome(window, tmp_path, monkeypatch):
    from testkit.ror_fixture import ror_copy

    ror_path = ror_copy(tmp_path)
    window.load_scenario(_aoe1_path(tmp_path, monkeypatch))
    assert window.scenario.id_map is not None
    window._region = (0, 0, test_aoe1_format._MAP, test_aoe1_format._MAP)
    window.copy_region()
    assert window._clipboard_history.active_block.dataset == games.ROR.id
    pasted = _paste_into_ror(window, ror_path)
    assert len(pasted) == 6
    _assert_walls_rederived(pasted)


@pytestmark_gui
def test_a_1_15_file_under_its_own_install_with_return_of_rome_picked_by_hand_pastes(window, tmp_path, monkeypatch):
    """The one case where the stamp's game changes: the file's own game is configured (Age of
    Empires), Return of Rome is picked by hand, so the map shows it and the copy is Return of Rome's."""
    from test_aoe1_content import make_aoe1

    from descape import aoe1_content, asset_source
    from testkit.ror_fixture import ror_copy

    ror_path = ror_copy(tmp_path)
    monkeypatch.setenv(aoe1_content.INSTALL_ENV, str(make_aoe1(tmp_path / "Age of Empires")))
    asset_source.clear_install_caches(None)
    try:
        window.load_scenario(_aoe1_path(tmp_path, monkeypatch))
        assert window._file_game_dataset() == games.AOE1.id and window.scenario.id_map is None
        window.set_game_data(game_dataset.ROR)
        assert window.scenario.id_map is not None
        window._region = (0, 0, test_aoe1_format._MAP, test_aoe1_format._MAP)
        window.copy_region()
        assert window._clipboard_history.active_block.dataset == games.ROR.id
        pasted = _paste_into_ror(window, ror_path)
        assert len(pasted) == 6
    finally:
        monkeypatch.delenv(aoe1_content.INSTALL_ENV)
        asset_source.clear_install_caches(None)


def test_the_test_radian_is_neither_wall_encoding():
    assert not float(_RADIAN).is_integer() and not math.isclose(_RADIAN % (2 * math.pi / 5), 0, abs_tol=1e-3)
