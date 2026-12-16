"""The wall overrides (descape/wall_override_state.py) stay current through
UnitEditModel's deltas instead of being re-walked after every unit edit.

Each wired mutator must leave the SAME state object current (spliced, not
rebuilt) and equal to the uncached walk (wall_override_state.check()); an
unwired key move (whole-list restore(), import_units(), a hand bump, a data
switch, a resize, a dropped model) must give a new one.
"""

from __future__ import annotations

import contextlib
import gc
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from descape import game_dataset, games, id_map, legacy_import, render_units, unit_model, unit_sprites, wall_override_state
from descape.edit_history import EditHistory
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.terrain_units import UnitAddSpec
from descape.unit_model import _REMOVE_BY_INDEX_MAX, UnitEditModel

UNITS_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "units_120x120.aoe2scenario"
MAP = 120
ARCHER, HOUSE, CASTLE, OAK, STONE_WALL, PALISADE = 4, 70, 82, 349, 117, 72
GATE_NE, GATE_E = 64, 659  # GATE_E is a diagonal gate: a sparse six-tile footprint
RADIAN_1 = 2 * math.pi / 5
RUN = [(30 + k, 30) for k in range(5)]


def _scene(rotation_of_lone=0.0):
    """A straight P1 stone-wall run, a corner, a lone wall, a GAIA wall, a gate
    beside a short run, and archers standing on wall tiles."""
    loaded = load_map_and_units(BLANK_TEMPLATE_PATH)
    model = UnitEditModel(loaded)
    named = {"run": [model.add(1, STONE_WALL, tx + 0.5, ty + 0.5) for tx, ty in RUN]}
    named["corner"] = [model.add(2, STONE_WALL, tx + 0.5, ty + 0.5) for tx, ty in ((40, 40), (41, 40), (41, 41))]
    named["lone"] = model.add(1, STONE_WALL, 50.5, 50.5, rotation=rotation_of_lone)
    named["gaia"] = model.add(0, PALISADE, 20.5, 20.5)
    named["short"] = [model.add(1, STONE_WALL, tx + 0.5, 60.5) for tx in (60, 61)]
    named["gate"] = model.add(1, GATE_NE, 66.0, 60.5)
    named["house"] = model.add(2, HOUSE, 80.0, 80.0)
    named["archers"] = [model.add(k % 3, ARCHER, tx + 0.5, ty + 0.5) for k, (tx, ty) in enumerate(RUN)]
    return loaded, model, named


def _current(loaded) -> wall_override_state.WallOverrideState:
    render_units.wall_variant_rotation_overrides(loaded)
    state = render_units.live_wall_override_state(loaded)
    assert state is not None
    assert wall_override_state.check(loaded) is state
    return state


def _spliced(loaded, state) -> None:
    render_units.wall_variant_rotation_overrides(loaded)
    assert render_units.live_wall_override_state(loaded) is state, "rebuilt instead of spliced"
    assert wall_override_state.check(loaded) is state


def _key(loaded, unit):
    return next((p, i) for p, units in enumerate(loaded.unit_manager.units) for i, u in enumerate(units) if u is unit)


def _bulk_specs(n: int) -> list[UnitAddSpec]:
    return [UnitAddSpec(5.5 + (k % 7), 90.5 + (k % 5), STONE_WALL if k % 3 == 0 else OAK, 0.0, 0) for k in range(n)]


MUTATIONS = {
    "set_position_wall": lambda loaded, m, n: m.set_position(n["run"][2], 32.5, 33.5, 0.0),
    "set_position_archer": lambda loaded, m, n: m.set_position(n["archers"][0], 31.5, 30.5, 0.0),
    "set_rotation": lambda loaded, m, n: m.set_rotation(n["archers"][1], 1.0),
    "set_variant": lambda loaded, m, n: m.set_variant(m.add(0, OAK, 5.5, 5.5), 3.0),
    "set_wall_variant": lambda loaded, m, n: m.set_wall_variant(n["lone"], 2),
    "set_cliff_frame": lambda loaded, m, n: m.set_cliff_frame(m.add(0, min(unit_sprites.cliff_consts()), 9.5, 9.5), 3),
    "set_unit_const": lambda loaded, m, n: m.set_unit_const(n["gate"], GATE_E),
    "replace_type": lambda loaded, m, n: m.replace_type(n["house"], CASTLE, map_w=MAP, map_h=MAP),
    "set_status": lambda loaded, m, n: m.set_status(n["run"][0], 1),
    "set_capture_flag": lambda loaded, m, n: m.set_capture_flag(n["run"][0], 1),
    "set_garrisoned_in": lambda loaded, m, n: m.set_garrisoned_in(n["archers"][1], n["house"].reference_id),
    "reassign": lambda loaded, m, n: m.reassign(n["run"][0], 0),
    "swap_players": lambda loaded, m, n: m.swap_players(1, 2),
    "add": lambda loaded, m, n: m.add(1, STONE_WALL, 35.5, 30.5),
    "add_many": lambda loaded, m, n: m.add_many(0, _bulk_specs(6)),
    "remove": lambda loaded, m, n: m.remove(n["run"][1]),
    "remove_many": lambda loaded, m, n: m.remove_many([n["run"][3], n["corner"][0], n["archers"][2]]),
}


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_each_wired_mutator_splices_the_same_state(name):
    loaded, model, named = _scene()
    state = _current(loaded)
    MUTATIONS[name](loaded, model, named)
    _spliced(loaded, state)


def test_a_non_wall_nudge_keeps_the_view_and_a_wall_nudge_reshapes_its_neighbours():
    loaded, model, named = _scene()
    _current(loaded)
    first = render_units.wall_variant_rotation_overrides(loaded)
    model.set_position(named["archers"][0], 70.5, 70.5, 0.0)
    assert render_units.wall_variant_rotation_overrides(loaded) is first
    left, right = _key(loaded, named["run"][1]), _key(loaded, named["run"][3])
    assert left not in first and right not in first  # interior: 2 neighbours, stored index kept
    model.set_position(named["run"][2], 32.5, 45.5, 0.0)
    second = render_units.wall_variant_rotation_overrides(loaded)
    assert second is not first
    assert second[left] == second[right] == float(unit_sprites.WALL_TOWER)
    assert wall_override_state.check(loaded) is not None


def test_a_gate_moved_beside_a_run_end_reshapes_it():
    loaded, model, named = _scene()
    state = _current(loaded)
    end = _key(loaded, named["short"][1])
    assert end in state.view()  # one neighbour: drawn as the tower
    # The gate's footprint reaches (62, 60) from x=64.0.
    assert (62, 60) in render_units.occupied_tiles_for(GATE_NE, 64.0, 60.5, MAP, MAP)
    model.set_position(named["gate"], 64.0, 60.5, 0.0)
    _spliced(loaded, state)
    assert end not in state.view()


def test_removing_a_unit_ahead_of_a_wall_shifts_its_key():
    loaded, model, named = _scene()
    state = _current(loaded)
    lone = named["lone"]
    old_key = _key(loaded, lone)
    assert old_key in state.view()
    model.remove(named["run"][0])
    _spliced(loaded, state)
    new_key = _key(loaded, lone)
    assert new_key == (old_key[0], old_key[1] - 1)
    assert new_key in state.view()


def test_reassign_and_swap_keep_the_state_equal_to_the_walk():
    loaded, model, named = _scene()
    state = _current(loaded)
    model.reassign(named["gaia"], 1)
    _spliced(loaded, state)
    model.reassign(named["lone"], 0)
    _spliced(loaded, state)
    model.swap_players(1, 2)
    _spliced(loaded, state)
    assert _key(loaded, named["run"][0])[0] == 2


def test_a_radian_flip_reshapes_every_wall_and_flips_back():
    loaded, model, named = _scene(rotation_of_lone=RADIAN_1)
    state = _current(loaded)
    assert state.radian
    radian_view = state.view()
    model.set_wall_variant(named["lone"], 2)
    _spliced(loaded, state)
    assert not state.radian
    assert state.view() != radian_view
    model.add(2, STONE_WALL, 90.5, 90.5, rotation=3 * RADIAN_1)
    _spliced(loaded, state)
    assert state.radian


def test_a_field_delta_undo_and_redo_splice():
    loaded, model, named = _scene()
    wall = named["run"][2]
    model.begin_unit_edit([1], fields_only=True)
    model.set_position(wall, 32.5, 45.5, 0.0)
    record = model.commit_unit_edit("move", EditHistory(), push=False)
    state = _current(loaded)
    moved_view = state.view()
    model.restore(record.before)
    _spliced(loaded, state)
    assert state.view() is not moved_view
    model.restore(record.after)
    _spliced(loaded, state)
    assert state.view() == moved_view


def test_a_whole_list_restore_rebuilds_and_matches():
    loaded, model, named = _scene()
    model.begin_unit_edit([1])
    model.remove(named["run"][0])
    record = model.commit_unit_edit("edit", EditHistory(), push=False)
    state = _current(loaded)
    model.restore(record.before)
    assert render_units.live_wall_override_state(loaded) is None
    assert _current(loaded) is not state


def test_import_units_rebuilds():
    loaded = load_map_and_units(BLANK_TEMPLATE_PATH)
    model = UnitEditModel(loaded)
    state = _current(loaded)
    walls = [{"unit_const": STONE_WALL, "x": 10.5 + k, "y": 10.5, "reference_id": 100 + k} for k in range(3)]
    model.import_units([[], walls, *[[] for _ in range(7)]], next_unit_id=200)
    rebuilt = _current(loaded)
    assert rebuilt is not state and len(rebuilt.view()) == 2


def test_a_hand_bump_a_data_switch_and_a_resize_each_rebuild(monkeypatch):
    loaded, _model, _named = _scene()
    state = _current(loaded)
    loaded.unit_manager.units[4].append(unit_model.new_unit(loaded._scenario.uuid, 4, STONE_WALL, 77.5, 77.5, 10**6))
    loaded.unit_gen += 1
    hand = _current(loaded)
    assert hand is not state and (4, 0) in hand.view()
    real = game_dataset.generation()
    monkeypatch.setattr(game_dataset, "generation", lambda: real + 1)
    switched = _current(loaded)
    assert switched is not hand
    monkeypatch.setattr(type(loaded.map_manager), "map_width", property(lambda _mm: MAP - 1))
    assert _current(loaded) is not switched


def test_a_legacy_tree_document_keeps_the_memo_path(monkeypatch):
    loaded, _model, _named = _scene()
    monkeypatch.setattr(legacy_import, "remaps_trees", lambda _s: True)
    render_units.wall_variant_rotation_overrides(loaded)
    assert loaded not in render_units._WALL_STATE_MEMO
    assert loaded in render_units._WALL_OVERRIDES_MEMO


def test_a_legacy_document_whose_trees_draw_as_stored_takes_the_state_path(monkeypatch):
    # A measured band under a game whose art holds the stored variants: walls only, spliced.
    loaded, _model, _named = _scene()
    monkeypatch.setattr(legacy_import, "applies", lambda _s: True)
    monkeypatch.setattr(legacy_import, "remaps_trees", lambda _s: False)
    overrides = render_units.wall_variant_rotation_overrides(loaded)
    assert loaded in render_units._WALL_STATE_MEMO
    assert overrides == render_units._wall_variant_rotation_overrides_uncached(loaded)


def test_forced_tree_remap_reaches_the_drawn_overrides(monkeypatch):
    # The HD review pack forces remaps_trees() alone; applies() stays False for its files.
    loaded, _model, _named = _scene()
    monkeypatch.setattr(legacy_import, "remaps_trees", lambda _s: True)
    monkeypatch.setattr(legacy_import, "drawn_rotation_overrides", lambda _s: {(0, 99): 1.0})
    assert render_units.wall_variant_rotation_overrides(loaded)[(0, 99)] == 1.0


def test_an_id_mapped_document_keeps_the_memo_path(monkeypatch):
    loaded, _model, _named = _scene()
    monkeypatch.setattr(loaded, "id_map", object(), raising=False)
    monkeypatch.setattr(id_map, "drawn_variant_overrides", lambda _s: {(0, 99): 1.0})
    overrides = render_units.wall_variant_rotation_overrides(loaded)
    assert loaded not in render_units._WALL_STATE_MEMO
    assert overrides[(0, 99)] == 1.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_random_edit_sequence_stays_equal_to_the_walk(seed):
    rng = random.Random(seed)
    loaded, model, named = _scene(rotation_of_lone=RADIAN_1 if seed == 3 else 0.0)
    state = _current(loaded)
    history = EditHistory()
    consts = [STONE_WALL, STONE_WALL, STONE_WALL, PALISADE, GATE_NE, GATE_E, ARCHER, OAK]

    def units():
        return [u for us in loaded.unit_manager.units for u in us]

    def walls():
        return [u for u in units() if u.unit_const in (STONE_WALL, PALISADE)] or units()

    def gates():
        return [u for u in units() if u.unit_const in (GATE_NE, GATE_E)]

    def spot():
        # Mostly around the run, sometimes on the map edge or off the map.
        r = rng.random()
        if r < 0.05:
            return MAP + 3.5, rng.randrange(MAP) + 0.5
        if r < 0.12:
            return 0.5, rng.randrange(MAP) + 0.5
        return 26 + rng.randrange(14) + 0.5, 26 + rng.randrange(10) + 0.5

    def rot():
        return rng.choice([0.0, 1.0, 2.0, RADIAN_1, 2 * RADIAN_1]) if seed == 3 else rng.choice([0.0, 1.0, 2.0])

    def field_edit():
        model.begin_unit_edit([1], fields_only=True)
        for _ in range(rng.randrange(1, 4)):
            model.set_position(rng.choice(walls()), *spot(), 0.0)
        wall = rng.choice(walls())
        if wall.unit_const in (STONE_WALL, PALISADE):
            model.set_wall_variant(wall, rng.randrange(5))
        record = model.commit_unit_edit("fields", history, push=False)
        if rng.random() < 0.7:
            model.restore(record.before)
            wall_override_state.check(loaded)
            if rng.random() < 0.5:
                model.restore(record.after)

    def flip_gate():
        gate = rng.choice(gates() or [named["gate"]])
        if gate.unit_const == GATE_NE:
            model.set_unit_const(gate, GATE_E)
        elif gate.unit_const == GATE_E:
            model.set_unit_const(gate, GATE_NE)

    steps = [
        lambda: model.set_position(rng.choice(walls()), *spot(), 0.0),
        lambda: model.set_position(rng.choice(walls()), *spot(), 0.0),
        lambda: model.set_position(rng.choice(units()), *spot(), 0.0),
        lambda: model.add(rng.randrange(9), rng.choice(consts), *spot(), rotation=rot()),
        lambda: model.add_many(0, [UnitAddSpec(*spot(), STONE_WALL, rot(), 0) for _ in range(rng.randrange(1, 4))]),
        lambda: model.remove(rng.choice(units())),
        lambda: model.remove_many(rng.sample(units(), min(3, len(units())))),
        lambda: model.reassign(rng.choice(walls()), rng.randrange(9)),
        lambda: model.swap_players(1 + rng.randrange(4), 5 + rng.randrange(4)),
        lambda: model.swap_players(0, 1 + rng.randrange(8)),
        lambda: model.replace_type(rng.choice(walls()), rng.choice([HOUSE, PALISADE, STONE_WALL]), map_w=MAP, map_h=MAP),
        lambda: model.set_wall_variant(rng.choice(walls()), rng.randrange(5)),
        lambda: model.set_status(rng.choice(units()), 1),
        flip_gate,
        field_edit,
    ]
    spliced = 0
    for step in range(300):
        if len(units()) < 8:
            model.add(1, STONE_WALL, *spot())
        before = render_units.wall_variant_rotation_overrides(loaded)
        kept = dict(before)
        # A refused edit (a wall variant on a non-wall, a refused replace) changes nothing.
        with contextlib.suppress(ValueError):
            rng.choice(steps)()
        after = render_units.wall_variant_rotation_overrides(loaded)
        # The same object must still mean the same answer, and a handed-out dict is never mutated.
        assert before == kept
        if after is before:
            assert after == render_units._wall_overrides_and_verdict_uncached(loaded)[0], f"step {step}"
        live = wall_override_state.check(loaded)
        if live is None:
            state = _current(loaded)
        else:
            spliced += live is state
            assert live is state, f"step {step}: a new state without a rebuild"
    assert spliced > 200, f"vacuous: only {spliced} spliced steps"


def test_the_oracle_catches_a_direct_x_write_under_a_stamped_gen():
    loaded, model, named = _scene()
    _current(loaded)
    named["run"][2].x += 10.0  # behind the model's back, so no delta
    model.set_status(named["archers"][0], 1)  # stamps the state current
    with pytest.raises(RuntimeError, match="differs from the walk"):
        wall_override_state.check(loaded)


def test_a_duck_typed_scenario_computes_fresh_and_is_never_memoized():
    wall = SimpleNamespace(x=5.5, y=5.5, unit_const=STONE_WALL, rotation=0.0)
    scenario = SimpleNamespace(
        map_manager=SimpleNamespace(map_width=10, map_height=10),
        unit_manager=SimpleNamespace(units=[[], [wall], *[[] for _ in range(7)]]),
    )
    assert render_units.wall_variant_rotation_overrides(scenario) == {(1, 0): float(unit_sprites.WALL_TOWER)}
    assert scenario not in render_units._WALL_STATE_MEMO
    assert render_units.live_wall_override_state(scenario) is None


def test_a_connector_leaving_its_tile_alone_reshapes_the_diagonal_wall_and_a_shared_tile_does_not():
    loaded, model, named = _scene()
    lone = named["lone"]
    west = model.add(1, STONE_WALL, 49.5, 50.5)
    a, b = model.add(1, STONE_WALL, 51.5, 51.5), model.add(2, STONE_WALL, 51.5, 51.5)
    state = _current(loaded)
    assert _key(loaded, lone) not in state.view()  # west plus the diagonal: two neighbours
    model.set_position(a, 70.5, 20.5, 0.0)
    _spliced(loaded, state)
    assert _key(loaded, lone) not in state.view()  # b still covers the tile
    model.set_position(b, 70.5, 25.5, 0.0)
    _spliced(loaded, state)
    assert state.view()[_key(loaded, lone)] == float(unit_sprites.WALL_TOWER)
    assert _key(loaded, west) in state.view()


def test_an_off_map_radian_wall_keeps_the_file_radian_and_can_come_back():
    loaded, model, _named = _scene()
    stray = model.add(1, STONE_WALL, MAP + 5.5, 10.5, rotation=RADIAN_1)
    state = _current(loaded)
    assert state.radian
    model.set_position(stray, 31.5, 31.5, 0.0)
    _spliced(loaded, state)
    assert state.radian and _key(loaded, stray) in state.view()


def test_a_diagonal_gate_beside_a_run_and_a_connector_clipped_at_the_edge():
    loaded, model, named = _scene()
    state = _current(loaded)
    model.add(1, GATE_E, 36.0, 30.5)
    _spliced(loaded, state)
    model.add(1, GATE_NE, 0.0, 40.5)
    model.add(1, STONE_WALL, 0.5, 41.5)
    _spliced(loaded, state)
    model.set_unit_const(named["gate"], GATE_E)
    _spliced(loaded, state)


def test_remove_many_over_the_by_index_cap_splices():
    loaded, model, named = _scene()
    bulk = model.add_many(0, _bulk_specs(_REMOVE_BY_INDEX_MAX + 20))
    state = _current(loaded)
    stray = unit_model.new_unit(loaded._scenario.uuid, 0, STONE_WALL, 1.5, 1.5, 10**6)
    model.remove_many([*bulk, named["run"][0], bulk[0], stray])
    _spliced(loaded, state)


def test_a_field_rollback_after_a_direct_wall_write_rebuilds():
    """A rollback may follow a direct write to a wall its snapshot never named,
    so it leaves the state to rebuild rather than stamping it current."""
    loaded, model, named = _scene()
    state = _current(loaded)
    model.begin_unit_edit([1], fields_only=True)
    model.set_position(named["archers"][0], 70.5, 70.5, 0.0)
    named["run"][2].x, named["run"][2].y = 32.5, 45.5
    model.rollback_unit_edit()
    assert _current(loaded) is not state


def test_a_dropped_model_leaves_the_state_stale_not_raising():
    loaded, model, named = _scene()
    state = _current(loaded)
    model.set_position(named["run"][2], 32.5, 45.5, 0.0)
    _spliced(loaded, state)
    del model, named
    gc.collect()
    assert not state.is_live()
    assert _current(loaded) is not state


def test_two_models_taking_turns_and_one_left_behind():
    """Both models built before any edit (one built after an add() refuses), on
    the units fixture, whose one wall is a GAIA stone wall."""
    loaded = load_map_and_units(UNITS_FIXTURE)
    first, second = UnitEditModel(loaded), UnitEditModel(loaded)
    units = [u for us in loaded.unit_manager.units for u in us]
    moved = next(u for u in units if u.unit_const == STONE_WALL)
    state = _current(loaded)
    for step in range(10):
        model = (first, second)[step % 2]
        model.set_position(units[step % len(units)], 7.5 + (step % 3), 6.5, 0.0)
        _spliced(loaded, state)
    assert _key(loaded, moved) in state.view(), "vacuous: the moved wall draws no override to resolve"
    # The first model's reassign leaves the second one's lists stale.
    first.reassign(moved, 8)
    _spliced(loaded, state)
    second.set_status(moved, 1)
    # The kept view was resolved through the first model, so it is still right ...
    assert wall_override_state.check(loaded) is state
    # ... but one resolved through the stale second model raises rather than answer.
    state.keys_moved()
    with pytest.raises(RuntimeError, match="drift"):
        state.view()


def test_a_stamped_view_through_a_cleared_pos_rebuilds_once_and_answers_the_walk(monkeypatch):
    """A `_pos` miss falls back to _locate()'s rebuild, and every later wall
    reads the rebuilt map rather than missing again wall by wall."""
    loaded, model, named = _scene()
    state = _current(loaded)
    counts = dict.fromkeys(("_locate", "_rebuild_pos"), 0)
    for name in counts:
        original = getattr(UnitEditModel, name)

        def counting(self, *args, _name=name, _original=original):
            counts[_name] += 1
            return _original(self, *args)

        monkeypatch.setattr(UnitEditModel, name, counting)
    model.set_position(named["run"][2], 32.5, 45.5, 0.0)
    _spliced(loaded, state)
    model._pos.clear()
    state.keys_moved()  # drops the kept view, so the next one resolves every wall again
    counts.update(dict.fromkeys(counts, 0))
    view = state.view()
    assert counts == {"_locate": 1, "_rebuild_pos": 1}
    assert len(view) > 1, "vacuous: one wall cannot show a second miss"
    assert view == render_units._wall_overrides_and_verdict_uncached(loaded)[0]


@pytest.mark.parametrize("game", [g.id for g in games.GAMES])
def test_every_wall_rotation_is_owner_independent_in_every_game(game):
    with game_dataset.activated(game):
        consts = unit_sprites.wall_family_consts()
        assert consts or game == games.AOE1.id  # Age of Empires has no wall family
        assert all(unit_sprites.rotation_is_variant(c) for c in consts)
        for c in consts:
            unit = SimpleNamespace(unit_const=c, rotation=7.0)
            assert render_units.stored_rotation(0, unit) == render_units.stored_rotation(1, unit) == 7.0
