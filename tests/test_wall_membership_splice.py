"""A wall or connector add or remove splices on Stepped/Sloped (TASK-031.44):
the cache takes `const:add`/`const:remove` to the membership component splice,
and the viewer's wall paths (a wall run, a gate over walls, a 2+ or reshaping
Delete, the Eraser, Paste) hand it their adds, removals and reshaped walls."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from test_invalidate_units_splice import (  # noqa: F401 -- run_wall_install is a pytest fixture
    GATE_CONST,
    MILL_CONST,
    RUN_WALL_CONST,
    RUN_WALL_INTEGER,
    RUN_WALL_RADIAN,
    UNITS_FIXTURE_PATH,
    Unit,
    _add_splice,
    _apply_batch,
    _assert_spliced_like_a_fresh_cache,
    _call_counts,
    _make_convert_cache,
    _occupied,
    _oracle,
    _own_tile,
    _place,
    _remove_splice,
    _scenario,
    _shapes,
    _variant,
    _walls,
    run_wall_install,
)
from test_terrain_units_viewer import _splice_any_batch
from test_unit_index_splice import assert_rank_equivalent

from descape import render_cache_splice, render_units, unit_pick, wall_run
from descape.render_cache import FlatChunkCache, IsoChunkCache
from descape.render_cache_splice import UnitSplice
from descape.unit_filter import UnitFilter

import conftest

STYLES = ["stepped", "sloped"]
ISO_CACHE_STYLES = (*STYLES, "flat")  # the styles an IsoChunkCache draws


def _rotation(encoding: str) -> float:
    return RUN_WALL_RADIAN if encoding == "radian" else RUN_WALL_INTEGER


def _insert_splice(scenario, player_id: int, index: int, unit) -> UnitSplice:
    """An undo's restore(): `unit` back at `index`, mid-list."""
    scenario.unit_manager.units[player_id].insert(index, unit)
    scenario.unit_gen += 1
    return UnitSplice(player_id, index, unit, None, _own_tile(unit), (), _occupied(scenario, unit))


def _index_of(scenario, player_id: int, unit) -> int:
    return next(i for i, u in enumerate(scenario.unit_manager.units[player_id]) if u is unit)


def _splices_and_checks(style, cache, scenario, sprites, counts, batch, clause: str) -> list[UnitSplice]:
    """`batch` refused per batch as `clause`, planned as a component, applied
    with no gen bump and every level equal to a fresh cache's."""
    assert render_cache_splice._batch_splice_refusal(cache.units_by_tile, batch) == clause
    plan, why = render_cache_splice._splice_plan_or_refusal(scenario, cache.units_by_tile, cache.unit_filter, batch)
    assert plan is not None, f"the {clause} batch went wholesale: {why}"
    gen = cache._source_gen
    counts.update(building_bboxes=0, sprites=0)
    _apply_batch(cache, batch)
    assert cache._source_gen == gen, "the batch bumped _source_gen, so it went wholesale"
    _assert_spliced_like_a_fresh_cache(style, cache, scenario, sprites, counts)
    return plan


# --- Step 1: the cache --------------------------------------------------------


def _case_add_end(scenario, rotation):
    _walls(scenario, [(1, (x, 40)) for x in (38, 39, 40, 41)], rotation)
    return [_place(scenario, 1, RUN_WALL_CONST, 42.5, 40.5)], []


def _case_add_side(scenario, rotation):
    _walls(scenario, [(1, (x, 40)) for x in (38, 39, 40, 41)], rotation)
    return [_place(scenario, 1, RUN_WALL_CONST, 40.5, 41.5)], []


def _case_gate_between(scenario, rotation):
    _walls(scenario, [(1, (x, 40)) for x in (30, 31, 32, 33, 38, 39, 40, 41)], rotation)
    gate = _place(scenario, 1, GATE_CONST, 36.0, 40.5)
    assert {(33 + k, 40) for k in range(1, 5)} == set(_occupied(scenario, gate)), "the gate does not fill the gap"
    return [gate], []


def _case_remove_middle(scenario, rotation):
    run = _walls(scenario, [(1, (x, 40)) for x in (38, 39, 40, 41, 42)], rotation)
    return [], [run[2]]


CASES = {"add_end": _case_add_end, "add_side": _case_add_side, "gate": _case_gate_between, "remove": _case_remove_middle}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("encoding", ["radian", "integer"])
@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.quick_keep(style="stepped", sprites=True, encoding="radian")
@pytest.mark.quick_keep(style="sloped", sprites=False, encoding="integer")
def test_a_wall_add_or_remove_splices_with_its_reshaped_neighbours(
    style, sprites, encoding, case, run_wall_install, monkeypatch,  # noqa: F811
):
    """Each edit, its undo (a removal, or a mid-list restore) and its redo
    splice, every level equal to a fresh cache's. An add is spliced after the
    unit lands; a removal's footprint is read before it goes. The neighbours
    reshape through _connector_neighbours() alone: no rewrite splice here."""
    scenario = _scenario()
    added, removed = CASES[case](scenario, _rotation(encoding))
    units = scenario.unit_manager.units[1]
    for u in added:
        units.remove(u)  # the pre-edit document
    _place(scenario, 1, MILL_CONST, 80.0, 80.0)  # a later unit of the same player, so a restore is mid-list
    cache = _make_convert_cache(style, scenario, sprites)
    counts = _call_counts(monkeypatch)
    if added:
        for u in added:
            scenario.unit_manager.units[1].append(u)
        scenario.unit_gen += 1
        edit = [_add_splice(scenario, 1, u) for u in added]
        clause = "const:add"
    else:
        positions = {id(u): _index_of(scenario, 1, u) for u in removed}
        edit = [_remove_splice(scenario, 1, u) for u in removed]
        clause = "const:remove"
    _splices_and_checks(style, cache, scenario, sprites, counts, edit, clause)

    if added:
        undo = [_remove_splice(scenario, 1, u) for u in added]
        _splices_and_checks(style, cache, scenario, sprites, counts, undo, "const:remove")
        for u in added:
            scenario.unit_manager.units[1].append(u)
        scenario.unit_gen += 1
        _splices_and_checks(style, cache, scenario, sprites, counts, [_add_splice(scenario, 1, u) for u in added], "const:add")
    else:
        undo = [_insert_splice(scenario, 1, positions[id(u)], u) for u in removed]
        _splices_and_checks(style, cache, scenario, sprites, counts, undo, "const:add")
        _splices_and_checks(style, cache, scenario, sprites, counts, [_remove_splice(scenario, 1, u) for u in removed], "const:remove")


@pytest.mark.parametrize("sprites", [False, True])
@pytest.mark.parametrize("style", STYLES)
def test_a_removal_ahead_of_a_reshaped_wall_splices_it_at_its_post_edit_index(
    style, sprites, run_wall_install, monkeypatch,  # noqa: F811
):
    """A player-1 unit ahead of the run in its list goes in the same batch as a
    wall added at the run's end: every run wall's override key shifts down by
    one, and the reshaped end resolves at its post-edit index."""
    scenario = _scenario()
    ahead = _place(scenario, 1, MILL_CONST, 80.0, 80.0)
    run = _walls(scenario, [(1, (x, 40)) for x in (38, 39, 40, 41)], RUN_WALL_RADIAN)
    cache = _make_convert_cache(style, scenario, sprites)
    counts = _call_counts(monkeypatch)
    assert _shapes(scenario, [run[-1]]) == [2]
    removal = _remove_splice(scenario, 1, ahead)
    new = _place(scenario, 1, RUN_WALL_CONST, 42.5, 40.5)
    new.rotation = _variant(1)
    plan = _splices_and_checks(style, cache, scenario, sprites, counts, [removal, _add_splice(scenario, 1, new)], "const:add")
    assert _shapes(scenario, [run[-1], new]) == [0, 2]
    end = next(s for s in plan if s.unit is run[-1])
    assert end.index == _index_of(scenario, 1, run[-1]) == 3, "the re-anchored end is not at its post-edit index"


@pytest.mark.parametrize("style", STYLES)
def test_an_add_spliced_at_a_stale_index_fails_parity(style, run_wall_install, monkeypatch):  # noqa: F811
    """Control for the index cases above: the added end wall's derived shape (2)
    differs from its stored one (1), so a splice keyed past the list's end
    resolves the stored frame and the render differs from a fresh one."""
    scenario = _scenario()
    _walls(scenario, [(1, (x, 40)) for x in (38, 39, 40, 41)], RUN_WALL_RADIAN)
    cache = _make_convert_cache(style, scenario, sprites=True)
    new = _place(scenario, 1, RUN_WALL_CONST, 42.5, 40.5)
    new.rotation = _variant(1)
    good = _add_splice(scenario, 1, new)
    stale = UnitSplice(1, good.index + 1, new, None, good.new_own_tile, (), good.new_tiles)
    _apply_batch(cache, [stale])
    canvas_w, canvas_h = cache.canvas_dims(0)
    got = cache.render_rect(0, 0, canvas_w, canvas_h, mip=0)
    assert not np.array_equal(got, _oracle(style, scenario, sprites=True)[:canvas_h, :canvas_w])


def test_const_other_is_final_and_wins_over_an_add_in_the_same_batch(run_wall_install):  # noqa: F811
    """`const:other` (a wall whose owner changed as it moved) is scanned for
    over the whole batch, so a batch also holding an add is traced as the
    final refusal it is, and neither the plan nor the component takes it."""
    scenario = _scenario()
    _wall, other = _walls(scenario, [(1, (40, 40)), (1, (60, 60))], RUN_WALL_RADIAN)
    cache = _make_convert_cache("stepped", scenario, False)
    added = _place(scenario, 1, RUN_WALL_CONST, 41.5, 40.5)
    old_own, old_tiles = _own_tile(other), _occupied(scenario, other)
    scenario.unit_manager.units[1].remove(other)
    scenario.unit_manager.units[2].append(other)
    other.x += 1
    moved = UnitSplice(2, len(scenario.unit_manager.units[2]) - 1, other, old_own, _own_tile(other), old_tiles,
                       _occupied(scenario, other), old_player_id=1)
    batch = [_add_splice(scenario, 1, added), moved]
    assert render_cache_splice._const_refusal(batch) == "const:other"
    assert render_cache_splice._splice_plan_or_refusal(scenario, cache.units_by_tile, cache.unit_filter, batch) == (
        None, "const:other",
    )
    assert render_cache_splice._membership_component_splices(scenario, cache.units_by_tile, cache.unit_filter, batch) == (
        None, "const",
    )


# --- The rewrite-coverage invariant ---------------------------------------------


def _neighbour_ids(scenario, batch: list[UnitSplice]) -> set[int]:
    own_index = render_units.unit_own_tile_index(scenario)
    found = render_cache_splice._connector_neighbours(
        scenario, UnitFilter(), own_index, batch, {id(s.unit) for s in batch}
    )
    return {id(u) for _p, _i, u, _own, _occ in found}


def _scene(scenario):
    mm = scenario.map_manager
    return wall_run.wall_scene(scenario, mm.map_width, mm.map_height)


def _runs(scenario) -> list[Unit]:
    """Two radian runs with a gap, an L corner and a lone wall: every planner
    below has a neighbour to reshape."""
    tiles = [(x, 40) for x in (30, 31, 32, 33, 38, 39, 40, 41)] + [(41, 41), (41, 42)] + [(50, 50)]
    return _walls(scenario, [(1, t) for t in tiles], RUN_WALL_RADIAN)


def _batch_for_tiles(scenario, tiles, removed=()) -> list[UnitSplice]:
    """Add splices for walls standing on `tiles` (not placed: only their tiles
    matter to the neighbour scan) plus removal splices for `removed`."""
    adds = [UnitSplice(1, -1, Unit(x + 0.5, y + 0.5, RUN_WALL_CONST, player=1), None, (x, y), (), ((x, y),))
            for x, y in tiles]
    gone = [UnitSplice(1, -1, u, _own_tile(u), None, _occupied(scenario, u), ()) for u in removed]
    return gone + adds


def test_every_planned_rewrite_is_a_connector_neighbour_of_its_batch(run_wall_install):  # noqa: F811
    """The neighbour scan reaches every wall the wall planners rewrite, so the
    rewrite splices the viewer now passes are a second line, not the only one."""
    scenario = _scenario()
    runs = _runs(scenario)
    existing_tiles, existing_walls = _scene(scenario)

    run_tiles = [(42, 40), (43, 40), (44, 40), (34, 40)]
    plan = wall_run.plan_wall_run(run_tiles, unit_const=RUN_WALL_CONST, existing_tiles=existing_tiles,
                                  existing_walls=existing_walls)
    assert plan.rewrites, "the wall run reshapes nothing"
    reach = _neighbour_ids(scenario, _batch_for_tiles(scenario, [(int(n.x), int(n.y)) for n in plan.nodes]))
    assert {id(u) for _p, u, _v in plan.rewrites} <= reach, "a wall run rewrite is outside the neighbour scan"

    gate_tiles = [(34, 40), (35, 40), (36, 40), (37, 40)]
    gate_plan = wall_run.plan_gate_over_walls(gate_tiles, existing_tiles=existing_tiles, existing_walls=existing_walls)
    assert gate_plan.rewrites, "the gate reshapes nothing"
    gate = Unit(36.0, 40.5, GATE_CONST, player=1)
    batch = [UnitSplice(1, -1, gate, (36, 40), None, (), tuple(gate_tiles))]
    batch += _batch_for_tiles(scenario, [], [u for _p, u in gate_plan.removals])
    assert {id(u) for _p, u, _v in gate_plan.rewrites} <= _neighbour_ids(scenario, batch)

    gone = [runs[6], runs[8]]  # (40, 40) and the corner's (41, 41)
    for u in runs:
        u.rotation = 0.0  # every wall stored as a run piece, so the new ends differ from it
    for u in gone:
        scenario.unit_manager.units[1].remove(u)
    scenario.unit_gen += 1
    tiles, walls = _scene(scenario)
    rewrites = wall_run.plan_removal_rewrites({_own_tile(u) for u in gone}, existing_tiles=tiles, existing_walls=walls)
    assert rewrites, "the removal reshapes nothing"
    assert {id(u) for _p, u, _v in rewrites} <= _neighbour_ids(scenario, _batch_for_tiles(scenario, [], gone))


def test_every_paste_rewrite_is_a_connector_neighbour_of_its_batch(run_wall_install):  # noqa: F811
    """Paste's wall plan (TASK-585) likewise."""
    scenario = _scenario()
    _runs(scenario)
    mm = scenario.map_manager
    pasted = [(42, 40), (43, 40), (34, 40)]
    targets = [
        SimpleNamespace(slot=k, unit=Unit(0.5, 0.5, RUN_WALL_CONST, RUN_WALL_RADIAN, player=1), x=x + 0.5, y=y + 0.5)
        for k, (x, y) in enumerate(pasted)
    ]
    plan = wall_run.scenario_paste_plan(scenario, mm.map_width, mm.map_height, targets)
    assert plan is not None and plan.rewrites, "the paste reshapes nothing"
    reach = _neighbour_ids(scenario, _batch_for_tiles(scenario, pasted))
    assert {id(u) for _p, u, _v in plan.rewrites} <= reach


# --- Step 2: the viewer's wall paths ---------------------------------------------


def _window(style: str):
    from descape.viewer import ViewerWindow

    conftest.ensure_qapp()
    window = ViewerWindow()
    window.load_scenario(UNITS_FIXTURE_PATH)
    window.terrain_style_combo.setCurrentText("Flat" if style.startswith("flat") else style.capitalize())
    window.iso_action.setChecked(not style.startswith("flat2d"))  # "flat": Flat + Isometric, the Stepped cache
    window.show_garrisoned_action.setChecked(True)  # the fixture's garrisoned villager, as the oracle draws it
    window.mode_combo.setCurrentText("Units")
    window.units_panel.select_owner(1)
    return window


def _run(window, xs=range(38, 43), y: int = 40) -> dict:
    model = window._ensure_unit_edits()
    with window._unit_edit(model, "Add walls", [1]):
        return {x: model.add(1, RUN_WALL_CONST, x + 0.5, y + 0.5, rotation=RUN_WALL_RADIAN) for x in xs}


def _spy(window, monkeypatch) -> list:
    calls = []
    real = window._after_unit_mutation

    def spy(changed=None, **kw):
        calls.append((changed, kw.get("batch", False)))
        return real(changed, **kw)

    monkeypatch.setattr(window, "_after_unit_mutation", spy)
    return calls


def _canvas(window) -> np.ndarray:
    canvas_w, canvas_h = window._cache.canvas_dims(0)
    return window._cache.render_rect(0, 0, canvas_w, canvas_h, mip=0).copy()


def _assert_fresh(window, style, what: str, index_current: bool = True, counts=None) -> np.ndarray:
    got = _canvas(window)
    canvas_h, canvas_w = got.shape[:2]
    cache = window._cache
    kwargs = {"sprites": cache.sprites_enabled, "unit_filter": cache.unit_filter, "layers": cache.layers}
    if style in STYLES:
        want = _oracle(style, window.scenario, sprites=True)[:canvas_h, :canvas_w]
    elif isinstance(cache, IsoChunkCache):  # Flat + Isometric: a fresh Stepped cache on the window's zeroed elevations
        saved = None if counts is None else dict(counts)  # the oracle's own first build isn't the window's
        fresh = IsoChunkCache(window.scenario, window._iso_elevations, window._iso_proj, cache.tile_px, **kwargs)
        want = fresh.render_rect(0, 0, canvas_w, canvas_h, mip=0)
        if saved is not None:
            counts.update(saved)
    else:
        assert isinstance(cache, FlatChunkCache), type(cache)
        want = FlatChunkCache(window.scenario, cache.tile_px, **kwargs).render_rect(0, 0, canvas_w, canvas_h, mip=0)
    assert np.array_equal(got, want), what
    index = window.map_view._unit_index
    if index is not None and index_current:  # the pick index the edit patched (or rebuilt) picks like a fresh one
        assert_rank_equivalent(index, unit_pick.build_index(window.scenario, window._unit_filter))
    return got


def _select(window, units) -> None:
    window._selection = [(1, u.reference_id) for u in units]
    window._refresh_selection_view()


def _wall_click(window, row):
    window._commit_wall_run([(43, 40)], RUN_WALL_CONST, owner=1, rules=False)


def _wall_drag(window, row):
    window._commit_wall_run([(43 + k, 40) for k in range(6)], RUN_WALL_CONST, owner=1, rules=False)


def _wall_outline(window, row):
    # Unit Shape's wall branch commits through _commit_wall_run(), as Place Unit's drag does.
    ring = [(x, 41) for x in range(42, 47)] + [(46, y) for y in range(42, 45)] + [(x, 44) for x in range(42, 46)]
    window._commit_wall_run([*ring, (42, 43), (42, 42)], RUN_WALL_CONST, owner=1, rules=False)


def _gate_over(window, row):
    window.unrestricted_check.setChecked(True)
    window._place_unit_at(41.0, 40.5, GATE_CONST)


def _gate_free(window, row):
    window.unrestricted_check.setChecked(True)
    window._place_unit_at(60.0, 60.5, GATE_CONST)


def _delete_one(window, row):
    from PyQt5.QtCore import Qt

    _select(window, [row[40]])
    window.on_unit_delete(Qt.NoModifier)


def _delete_three(window, row):
    from PyQt5.QtCore import Qt

    _select(window, [row[39], row[40], row[42]])
    window.on_unit_delete(Qt.NoModifier)


def _erase(window, row, check=lambda what: None):
    window.eraser_action.setChecked(True)
    window.brush_size_spin.setValue(1)
    for name, action in window.eraser_target_actions.items():
        action.setChecked(name == "buildings")
    window.on_edit_stroke_start()
    window.on_edit_stroke_tiles([(40, 40)], 0)
    window._erase_refresh_timer.stop()
    window._flush_erase_refresh()
    check("after the flush")  # the removal spliced inside the mutate-now window
    window.on_edit_stroke_end()


def _paste_units(window, row):
    # Units-only Paste (Units mode): a copy of the run's end lands beside it and reshapes it.
    _select(window, [row[42]])
    assert window.copy_units()
    window.on_hover((43, 40))
    window.paste_region()


# (action, unit count change, batch): every one but gate_free reshapes a run wall.
EDITS = {
    "wall_click": (_wall_click, 1, False),
    "wall_drag": (_wall_drag, 6, True),
    "wall_outline": (_wall_outline, 14, True),
    "gate_over_walls": (_gate_over, -3, False),
    "gate_free": (_gate_free, 1, False),
    "delete_one": (_delete_one, -1, False),
    "delete_three": (_delete_three, -3, True),
    "eraser": (_erase, -1, True),
    "paste_units": (_paste_units, 1, True),
}


@pytest.mark.gui
@pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")
@pytest.mark.parametrize("edit", sorted(EDITS))
@pytest.mark.parametrize("style", [*STYLES, "flat", "flat2d", "flat2d_spliced"])
@pytest.mark.quick_keep(style="stepped")
@pytest.mark.quick_keep(style="flat2d_spliced")
def test_a_viewer_wall_edit_splices_and_its_undo_and_redo_match_a_fresh_render(style, edit, run_wall_install, monkeypatch):  # noqa: F811
    """Each wall path hands _after_unit_mutation() splices on Stepped/Sloped
    (batch for the multi-unit ones) with no wholesale source walk, and the
    canvas equals a fresh render after the edit, its undo and its redo. `flat`
    is Flat + Isometric, the Stepped cache on zeroed elevations, and takes the
    same splice asserts. 2D Flat keeps its own choice (`flat2d`) and its row splice
    (`flat2d_spliced`, the cost ratio pinned off) must match a fresh Flat cache."""
    action, delta, batch = EDITS[edit]
    if style == "flat2d_spliced":
        _splice_any_batch(monkeypatch)
    window = _window(style)
    try:
        row = _run(window)
        before = _canvas(window)
        count = sum(len(us) for us in window.scenario.unit_manager.units)
        calls = _spy(window, monkeypatch)
        counts = _call_counts(monkeypatch)

        if edit == "eraser":
            # Mid-stroke the pick index waits for the release, on every style.
            action(window, row, lambda what: _assert_fresh(window, style, what, index_current=False, counts=counts))
        else:
            action(window, row)

        assert sum(len(us) for us in window.scenario.unit_manager.units) == count + delta
        if style in ISO_CACHE_STYLES:
            spliced = [c for c in calls if c[0]]
            assert spliced, f"no spliced refresh: {calls}"
            assert all(c[0] is not None for c in calls), f"a refresh went wholesale: {calls}"
            assert spliced[-1][1] == batch, f"batch {spliced[-1][1]}, expected {batch}"
            assert counts["building_bboxes"] == 0, "the edit rebuilt the unit sources wholesale"
        after = _assert_fresh(window, style, "after the edit", counts=counts)
        assert not np.array_equal(after, before), "the edit changed nothing on the canvas"
        window.undo()
        assert np.array_equal(_assert_fresh(window, style, "after undo", counts=counts), before), "undo"
        window.redo()
        assert np.array_equal(_assert_fresh(window, style, "after redo", counts=counts), after), "redo"
        if style in ISO_CACHE_STYLES:
            assert counts["building_bboxes"] == 0, "the undo or redo rebuilt the unit sources wholesale"
    finally:
        window.edit_history.mark_saved()
        window.close()
