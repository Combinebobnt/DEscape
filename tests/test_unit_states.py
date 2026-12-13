"""UnitEditModel's maintained state list (TASK-031.23): `_states` holds each
tracked unit's unit_state(), kept by every writer, so a whole-list capture
copies it instead of recomputing it and consecutive records share tuples.

The claims: every mutator leaves `_states` exact; a field written outside
the setters fails loudly at the next save or undo; the two rollback paths
survive such a write; consecutive captures share their tuples; a signed zero
round-trips through undo and redo."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from descape import library_compat, unit_model, unit_sprites
from descape.edit_history import EditHistory
from descape.scenario_io import load_map_and_units
from descape.scenario_write import write_scenario
from descape.terrain_units import UnitAddSpec
from descape.unit_model import UnitEditModel, unit_state

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIXTURE_PATH = FIXTURES / "units_120x120.aoe2scenario"

_REF_TREE_OAK = 100
_REF_WALL = 102
_REF_ARCHER_P1 = 201
_REF_VILLAGER_P1 = 203
_REF_VILLAGER_P2 = 301


def _open() -> tuple:
    loaded = load_map_and_units(FIXTURE_PATH)
    return loaded, UnitEditModel(loaded), EditHistory()


def _unit(loaded, reference_id: int):
    return next(u for u in loaded.unit_manager.get_all_units() if u.reference_id == reference_id)


def _assert_exact(model) -> None:
    model._check_states(range(9))
    flag, caption = model.supports_capture_flag, model.supports_caption
    assert model._states == [[unit_state(u, flag, caption) for u in tracked] for tracked in model._tracked]


def _faked(loaded, model, unit_const: int, x: float, y: float):
    """The fixture's wall re-pointed at a const it does not hold, then the
    model told, as a caller that writes fields directly must."""
    wall = _unit(loaded, _REF_WALL)
    wall.unit_const, wall.x, wall.y = unit_const, x, y
    model.resync_states()
    return wall


def _set_unit_const(loaded, model, history):
    model.set_unit_const(_faked(loaded, model, 64, 10.0, 5.5), 659)


def _set_cliff_frame(loaded, model, history):
    model.set_cliff_frame(_faked(loaded, model, min(unit_sprites.cliff_consts()), 7.5, 5.5), 3)


def _remove_many_by_rewrite(loaded, model, history, monkeypatch):
    monkeypatch.setattr(unit_model, "_REMOVE_BY_INDEX_MAX", 0)
    model.remove_many([_unit(loaded, _REF_TREE_OAK), _unit(loaded, _REF_VILLAGER_P2)])


def _whole_list_undo(loaded, model, history):
    model.begin_unit_edit([1, 2])
    model.reassign(_unit(loaded, _REF_ARCHER_P1), 2)
    model.commit_unit_edit("Reassign", history)
    history.undo([], None, None, model)


def _field_delta_undo(loaded, model, history):
    model.begin_unit_edit([1], fields_only=True)
    model.set_position(_unit(loaded, _REF_VILLAGER_P1), 40.5, 40.5, 1.0)
    model.commit_unit_edit("Move", history)
    history.undo([], None, None, model)


def _settle_unchanged(loaded, model, history):
    villager = _unit(loaded, _REF_VILLAGER_P1)
    x, y, z = villager.x, villager.y, villager.z
    model.begin_unit_edit([1])
    model.set_position(villager, 40.5, 40.5, 1.0)
    model.set_position(villager, x, y, z)
    model.settle_unchanged(model.commit_unit_edit("Move and back", history, push=False))


def _rollback_unit_edit(loaded, model, history):
    model.begin_unit_edit([0])
    model.set_position(_unit(loaded, _REF_TREE_OAK), 30.5, 30.5, 0.0)
    model.rollback_unit_edit()


def _rollback_to(loaded, model, history):
    lists = [tuple(units) for units in loaded.unit_manager.units]
    model.begin_unit_edit(range(9))
    model.add(player=0, unit_const=349, x=1.5, y=1.5)
    model.rollback_to(lists)


_MUTATORS = {
    "set_position": lambda ld, m, h: m.set_position(_unit(ld, _REF_VILLAGER_P1), 50.5, 51.5, 2.0),
    "set_status": lambda ld, m, h: m.set_status(_unit(ld, _REF_ARCHER_P1), 0),
    "set_rotation": lambda ld, m, h: m.set_rotation(_unit(ld, _REF_ARCHER_P1), 1.5),
    "set_variant": lambda ld, m, h: m.set_variant(_unit(ld, _REF_TREE_OAK), 8.0),
    "set_wall_variant": lambda ld, m, h: m.set_wall_variant(_unit(ld, _REF_WALL), 3),
    "set_cliff_frame": _set_cliff_frame,
    "set_unit_const": _set_unit_const,
    "replace_type": lambda ld, m, h: m.replace_type(_unit(ld, _REF_ARCHER_P1), 5, map_w=120, map_h=120),
    "set_garrisoned_in": lambda ld, m, h: m.set_garrisoned_in(_unit(ld, _REF_VILLAGER_P1), -1),
    "add": lambda ld, m, h: m.add(player=0, unit_const=83, x=1.5, y=1.5),
    "add_many": lambda ld, m, h: m.add_many(
        0, [UnitAddSpec(x=1.5, y=1.5, unit_const=349, rotation=0.0, initial_animation_frame=0)]
    ),
    "remove": lambda ld, m, h: m.remove(_unit(ld, _REF_TREE_OAK)),
    "remove_many_by_index": lambda ld, m, h: m.remove_many([_unit(ld, _REF_TREE_OAK), _unit(ld, _REF_VILLAGER_P2)]),
    "reassign": lambda ld, m, h: m.reassign(_unit(ld, _REF_WALL), 1),
    "swap_players": lambda ld, m, h: m.swap_players(1, 2),
    "whole_list_undo": _whole_list_undo,
    "field_delta_undo": _field_delta_undo,
    "settle_unchanged": _settle_unchanged,
    "rollback_unit_edit": _rollback_unit_edit,
    "rollback_to": _rollback_to,
}


@pytest.mark.parametrize("name", [*_MUTATORS, "remove_many_by_rewrite"])
def test_every_mutator_keeps_states_exact(name, monkeypatch) -> None:
    loaded, model, history = _open()
    if name == "remove_many_by_rewrite":
        _remove_many_by_rewrite(loaded, model, history, monkeypatch)
    else:
        _MUTATORS[name](loaded, model, history)
    _assert_exact(model)
    model.serialize()


def test_import_units_keeps_states_exact() -> None:
    loaded = load_map_and_units(FIXTURES / "blank_120x120_v158.aoe2scenario")
    model = UnitEditModel(loaded)
    lists = [[] for _ in range(9)]
    lists[0] = [{"unit_const": 349, "x": 1.5, "y": 1.5, "reference_id": 0}]
    lists[1] = [{"unit_const": 83, "x": 2.5, "y": 2.5, "reference_id": 1}]
    model.import_units(lists, 2)
    _assert_exact(model)


def test_a_direct_field_write_fails_the_next_save_naming_states() -> None:
    loaded, model, _history = _open()
    _unit(loaded, _REF_VILLAGER_P1).x = 44.5
    with pytest.raises(RuntimeError, match=r"_states drift: player 1 unit 203 x"):
        model.serialize()


def test_a_direct_field_write_fails_the_undo_of_a_record_on_its_player() -> None:
    loaded, model, history = _open()
    villager = _unit(loaded, _REF_VILLAGER_P1)
    model.begin_unit_edit([1])
    model.set_position(villager, 40.5, 40.5, 1.0)
    model.commit_unit_edit("Move", history)
    villager.status = 0
    with pytest.raises(RuntimeError, match="_states drift"):
        history.undo([], None, None, model)


def test_a_direct_field_write_fails_a_field_delta_undo_of_that_unit() -> None:
    loaded, model, history = _open()
    villager = _unit(loaded, _REF_VILLAGER_P1)
    model.begin_unit_edit([1], fields_only=True)
    model.set_position(villager, 40.5, 40.5, 1.0)
    model.commit_unit_edit("Move", history)
    villager.y = 3.5
    with pytest.raises(RuntimeError, match="_states drift"):
        history.undo([], None, None, model)


def test_rollback_unit_edit_survives_a_direct_write() -> None:
    loaded, model, _history = _open()
    oak = _unit(loaded, _REF_TREE_OAK)
    before = unit_state(oak, False)
    model.begin_unit_edit([0])
    model.set_position(oak, 30.5, 30.5, 0.0)
    oak.status = 0
    model.rollback_unit_edit()
    assert unit_state(oak, False) == before
    _assert_exact(model)
    model.serialize()


def test_rollback_to_survives_a_direct_write() -> None:
    loaded, model, _history = _open()
    oak = _unit(loaded, _REF_TREE_OAK)
    before = unit_state(oak, False)
    lists = [tuple(units) for units in loaded.unit_manager.units]
    model.begin_unit_edit(range(9))
    model.set_position(oak, 30.5, 30.5, 0.0)
    oak.rotation = 12.0
    model.rollback_to(lists)
    assert unit_state(oak, False) == before
    _assert_exact(model)


def test_consecutive_gaia_records_share_every_tuple() -> None:
    _loaded, model, history = _open()
    for x in (30.5, 31.5):
        model.begin_unit_edit([0])
        model.add(player=0, unit_const=349, x=x, y=30.5)
        model.commit_unit_edit("Add tree", history)
    first, second = history.records
    after1, before2 = first.after.players[0], second.before.players[0]
    assert before2.units is after1.units
    assert before2.blobs is after1.blobs
    assert before2.states is after1.states


def test_a_move_shares_every_state_but_the_moved_units() -> None:
    loaded, model, history = _open()
    villager = _unit(loaded, _REF_VILLAGER_P1)
    model.begin_unit_edit([1])
    model.set_position(villager, 40.5, 40.5, 1.0)
    record = model.commit_unit_edit("Move", history)
    then, now = record.before.players[1], record.after.players[1]
    moved = next(i for i, u in enumerate(now.units) if u is villager)
    for i in range(len(now.units)):
        assert (then.states[i] is now.states[i]) == (i != moved)


def test_a_signed_zero_round_trips_through_undo_and_redo(tmp_path: Path) -> None:
    """`0.0 == -0.0`, so a state shared or compared by value would lose the
    sign; the kept tuples hold the unit's own objects."""
    loaded, model, history = _open()
    oak = _unit(loaded, _REF_TREE_OAK)
    assert math.copysign(1, oak.z) == 1
    model.begin_unit_edit([0])
    model.set_position(oak, oak.x, oak.y, -0.0)
    model.commit_unit_edit("Move", history)
    direct = tmp_path / "direct.aoe2scenario"
    write_scenario(loaded, direct, units=model)

    history.undo([], None, None, model)
    history.redo([], None, None, model)
    assert math.copysign(1, oak.z) == -1
    again = tmp_path / "again.aoe2scenario"
    write_scenario(loaded, again, units=model)
    assert again.read_bytes() == direct.read_bytes()


def test_an_edit_undo_and_save_pass_after_another_document_loads(tmp_path: Path) -> None:
    """Loading a second document can poison this one's capture-flag reads; a
    None flag then matches whatever the kept state holds."""
    loaded = load_map_and_units(FIXTURES / "real_blank_120x120_v159.aoe2scenario")
    model, history = UnitEditModel(loaded), EditHistory()
    model.begin_unit_edit([0])
    unit = model.add(player=0, unit_const=349, x=3.5, y=3.5, capture_flag=1)
    model.commit_unit_edit("Add tree", history)
    load_map_and_units(FIXTURE_PATH)  # a 1.58 file: poisons capture_flag

    model.begin_unit_edit([0])
    model.set_position(unit, 4.5, 4.5, 0.0)
    model.commit_unit_edit("Move", history)
    history.undo([], None, None, model)
    library_compat.depoison()
    write_scenario(loaded, tmp_path / "out.aoe2scenario", units=model)
    assert (unit.x, unit.y) == (3.5, 3.5)


def test_a_write_while_poisoned_keeps_the_held_capture_flag_for_undo() -> None:
    """A setter that ran while another document poisoned the class reads the
    flag as None; the kept state carries the real one, so a later flag edit
    still undoes to it."""
    loaded = load_map_and_units(FIXTURES / "real_blank_120x120_v159.aoe2scenario")
    model, history = UnitEditModel(loaded), EditHistory()
    unit = model.add(player=0, unit_const=349, x=3.5, y=3.5, capture_flag=1)
    load_map_and_units(FIXTURE_PATH)  # a 1.58 file: poisons capture_flag
    model.set_position(unit, 4.5, 4.5, 0.0)
    library_compat.depoison()
    model.begin_unit_edit([0], fields_only=True)
    model.set_capture_flag(unit, 2)
    model.commit_unit_edit("Capture flag", history)
    history.undo([], None, None, model)
    assert unit.capture_flag == 1


def test_a_model_built_while_poisoned_still_undoes_a_capture_flag() -> None:
    loaded = load_map_and_units(FIXTURES / "v159_units_triggers.aoe2scenario")
    load_map_and_units(FIXTURE_PATH)  # poisons capture_flag before the model is built
    model, history = UnitEditModel(loaded), EditHistory()
    unit = next(u for units in loaded.unit_manager.units for u in units)
    stored = unit.capture_flag
    model.begin_unit_edit([0], fields_only=True)
    model.set_capture_flag(unit, 5 if stored != 5 else 4)
    model.commit_unit_edit("Capture flag", history)
    history.undo([], None, None, model)
    assert unit.capture_flag == stored
