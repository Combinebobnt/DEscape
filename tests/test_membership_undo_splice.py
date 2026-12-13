"""TASK-739: undo and redo of a unit record that adds or removes units anywhere
in any player's list take the scoped splice through
ViewerWindow._membership_diff()'s ordered shape, top-down Flat included, and
Flat also takes the tail shape (Place, Paste Region, a wall run). On Stepped
and Sloped a non-GAIA wall add or remove splices too since TASK-031.44 lifted
the gate. Every repaint is compared with a fresh render.

The Flat window checks use tests/test_flat_unit_splice_viewer.py's sprite
fixture and its three resident levels; the cost ratio is pinned off
(_splice_any_batch), since the blank template holds too few units for any
batch to pass it.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_flat_unit_splice_viewer import (
    HERO,
    PALISADE,
    _assert_fresh,
    _count_paths,
    _palisade_run,
    _pin_view,
    _setup_units,
    _spy_refreshes,
    _warm,
)
from test_flat_unit_splice_viewer import _window as _flat_window
from test_region_paste_render import MARK_CONST, _snap, _wall_window
from test_terrain_units_viewer import (
    _assert_ref_index_current,
    _canvas,
    _fresh,
    _prime_ref_index,
    _splice_any_batch,
    _spy,
    _styled_window,
)
from test_unit_edit_sprite_bbox import art  # noqa: F401 -- pytest fixture, imported for its name

# Autouse there, so registered here by its import: MapView.leaveEvent reads the synthetic held button (TASK-406).
from test_wall_run_viewer import _hold_the_synthetic_button  # noqa: F401

from testkit.render_family import set_render_cache_global

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _close(window) -> None:
    window.edit_history.mark_saved()
    window.close()


def _rotated(snap, index: int, field: int = 3, value: float = 2.0):
    states = list(snap.states)
    states[index] = (*states[index][:field], value, *states[index][field + 1 :])
    return _snap(snap.units, states)


# --- T1: the diff alone -------------------------------------------------------


def test_the_ordered_diff_takes_mid_list_changes_in_any_players() -> None:
    window, units = _wall_window()
    try:
        v0, v1, v2, wall = units
        extra = window.scenario.unit_manager.units[2][0]
        full, short = _snap(units), _snap([v0, v2, wall])

        removals, arriving = window._ordered_membership_diff({1: full}, {1: short})
        assert arriving == [] and [(s.player_id, s.index, s.unit) for s in removals] == [(1, 1, v1)]
        assert removals[0].new_own_tile is None
        removals, arriving = window._ordered_membership_diff({1: short}, {1: full})
        assert removals == [] and arriving == [(1, 1, v1)]

        removals, arriving = window._ordered_membership_diff({1: full, 2: _snap([extra])}, {1: short, 2: _snap([])})
        assert arriving == [] and {(s.player_id, id(s.unit)) for s in removals} == {(1, id(v1)), (2, id(extra))}
    finally:
        _close(window)


def test_a_rewrite_after_an_insertion_carries_its_post_move_index() -> None:
    """The wall sits at 2 before the move and 3 after it: Flat's row splice
    and Stepped's in-place check read the restored list."""
    window, units = _wall_window()
    try:
        v0, v1, v2, wall = units
        now, then = {1: _snap([v0, v2, wall])}, {1: _rotated(_snap(units), 3)}
        assert window._tail_membership_diff(now, then) is None, "the tail diff took a mid-list insertion"
        splices, arriving = window._ordered_membership_diff(now, then)
        assert arriving == [(1, 1, v1)]
        (stay,) = splices
        assert (stay.player_id, stay.index, stay.unit) == (1, 3, wall)
        assert stay.old_own_tile == stay.new_own_tile and stay.old_tiles == stay.new_tiles != ()
    finally:
        _close(window)


@pytest.mark.parametrize(
    "case", ["villager_rotation", "wall_position", "reorder", "convert"]
)
def test_the_ordered_diff_refuses(case) -> None:
    window, units = _wall_window()
    try:
        v0, v1, v2, wall = units
        extra = window.scenario.unit_manager.units[2][0]
        now = {1: _snap(units), 2: _snap([extra])}
        then = {
            "villager_rotation": {1: _rotated(_snap(units), 0), 2: _snap([extra])},
            "wall_position": {1: _rotated(_snap(units), 3, field=0), 2: _snap([extra])},
            "reorder": {1: _snap([v1, v0, v2, wall]), 2: _snap([extra])},
            "convert": {1: _snap([v0, v2, wall]), 2: _snap([extra, v1])},
        }[case]
        assert window._ordered_membership_diff(now, then) is None
    finally:
        _close(window)


@pytest.mark.parametrize("style", ["Flat", "Stepped"])
def test_flats_cap_counts_the_rewrites(style, monkeypatch) -> None:
    """One arrival plus one rewrite is two splices: past a cap of 1 on Flat
    only (Stepped/Sloped leave the cap to the cache)."""
    window, units = _wall_window()
    try:
        window.iso_action.setChecked(style != "Flat")
        window.terrain_style_combo.setCurrentText(style)
        assert window._render_style == style.lower()
        set_render_cache_global(monkeypatch, "UNIT_SPLICE_MAX_UNITS", 1)
        v0, _v1, v2, wall = units
        diff = window._ordered_membership_diff({1: _snap([v0, v2, wall])}, {1: _rotated(_snap(units), 3)})
        assert (diff is None) is (style == "Flat")
        set_render_cache_global(monkeypatch, "UNIT_SPLICE_MAX_UNITS", 2)
        assert window._ordered_membership_diff({1: _snap([v0, v2, wall])}, {1: _rotated(_snap(units), 3)})
    finally:
        _close(window)


# --- T2: Flat through the window ----------------------------------------------


def _undo_redo_spliced(window, refreshes, counts, what: str) -> None:
    """Undo then redo: each hands _after_unit_mutation() splices, walks no rows
    and leaves every level like a fresh cache."""
    for step, act in (("undo", window.undo), ("redo", window.redo)):
        _warm(window)
        del refreshes[:]
        counts["rows"] = 0
        act()
        assert len(refreshes) == 1 and refreshes[0], f"{what} {step}: went whole canvas: {refreshes}"
        assert counts["rows"] == 0, f"{what} {step}: walked the rows wholesale"
        _assert_fresh(window, f"{what} {step}")


def _select_units(window, picks) -> None:
    window._selection = [(player, unit.reference_id) for player, unit in picks]
    window._refresh_selection_view()


def _flat_delete(window, picks, monkeypatch, what: str) -> None:
    from PyQt5.QtCore import Qt

    _pin_view(window, monkeypatch, 0)
    _select_units(window, picks)
    _warm(window)
    refreshes = _spy_refreshes(window, monkeypatch)
    counts = _count_paths(window, monkeypatch)
    window.on_unit_delete(Qt.NoModifier)
    assert all(not any(u is unit for u in window.scenario.unit_manager.units[p]) for p, unit in picks)
    _assert_fresh(window, what)
    _undo_redo_spliced(window, refreshes, counts, what)


@pytest.mark.parametrize("case", ["plain", "two_players", "wall"])
def test_flat_undo_and_redo_of_a_player_delete_splice(case, art, monkeypatch) -> None:  # noqa: F811
    _splice_any_batch(monkeypatch)
    window = _flat_window()
    try:
        units = _setup_units(window)  # P1 hero, hero, villager, hero; P2 hero
        if case == "plain":
            picks = [(1, units[1])]
        elif case == "two_players":
            picks = [(1, units[1]), (2, units[4])]
        else:
            model = window._ensure_unit_edits()
            with window._unit_edit(model, "Setup", [1]):
                wall = model.add(1, PALISADE, 18.5, 26.5, rotation=2.0)
                model.add(1, HERO, 22.5, 26.5)
            picks = [(1, wall)]
        _flat_delete(window, picks, monkeypatch, case)
        if case == "wall":
            window.undo()
            assert window.scenario.unit_manager.units[1][-2] is picks[0][1], "the restore is not mid-list"
    finally:
        conftest.close_window(window)


def test_flat_undo_and_redo_of_a_reshaping_wall_delete_splice(art, monkeypatch) -> None:  # noqa: F811
    """GH #340: the undo restores the mid-run wall mid-list and rewrites both
    neighbours back to mid-run (rotation-only rewrites at post-move indices)."""
    _splice_any_batch(monkeypatch)
    window = _flat_window()
    try:
        _setup_units(window)
        row = _palisade_run(window, range(18, 23))
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [1]):
            model.add(1, HERO, 40.5, 26.5)  # so the restore is mid-list
        from PyQt5.QtCore import Qt

        _pin_view(window, monkeypatch, 0)
        _select_units(window, [(1, row[20])])
        _warm(window)
        refreshes = _spy_refreshes(window, monkeypatch)
        counts = _count_paths(window, monkeypatch)
        window.on_unit_delete(Qt.NoModifier)
        assert (row[19].rotation, row[21].rotation) == (2.0, 2.0), "the Delete did not rewrite the neighbours"
        _assert_fresh(window, "reshaping wall Delete")
        for step, act in (("undo", window.undo), ("redo", window.redo)):
            _warm(window)
            del refreshes[:]
            counts["rows"] = 0
            act()
            assert len(refreshes) == 1 and refreshes[0], f"{step}: went whole canvas: {refreshes}"
            assert counts["rows"] == 0, f"{step}: walked the rows wholesale"
            p1 = window.scenario.unit_manager.units[1]
            stays = {(s.index, id(s.unit)) for s in refreshes[0] if s.old_own_tile == s.new_own_tile is not None}
            assert stays == {(p1.index(row[19]), id(row[19])), (p1.index(row[21]), id(row[21]))}, step
            _assert_fresh(window, f"reshaping wall Delete {step}")
        window.undo()
        assert (row[19].rotation, row[21].rotation) == (0.0, 0.0), "the undo did not restore the neighbours"
    finally:
        conftest.close_window(window)


def test_flat_undo_and_redo_of_a_reshaping_wall_run_splice(monkeypatch) -> None:
    """test_wall_run_viewer's TASK-031.97 fixture, in its default Flat: the
    second run reshapes the first one's end, a tail record with a rewrite."""
    from test_wall_run_viewer import PLAYER, _drag
    from test_wall_run_viewer import _close as _wall_close
    from test_wall_run_viewer import _window as _wall_run_window

    _splice_any_batch(monkeypatch)
    window = _wall_run_window()
    try:
        assert window._render_style == "flat"
        baseline = (_canvas(window) != _fresh(window, "Flat")).any(axis=2)
        _drag(window.map_view, (50, 50), (52, 50))
        end = window.scenario.unit_manager.units[PLAYER][-1]
        _drag(window.map_view, (53, 50), (55, 50))
        assert end.rotation == 0.0, "the second run did not reshape the first one's end"
        runs = (_canvas(window) != _fresh(window, "Flat")).any(axis=2) ^ baseline
        assert not runs.any(), "the runs left stale pixels before any undo"
        tp = window._cache.mip_tile_px(0)
        assert not baseline[50 * tp : 51 * tp, 50 * tp : 56 * tp].any(), "the load-time mismatch overlaps the runs"
        calls = _spy(window, monkeypatch)
        for step, act in (("undo", window.undo), ("redo", window.redo)):
            _canvas(window)
            act()
            changed = calls["changed"][-1]
            assert changed and any(s.unit is end and s.new_own_tile is not None for s in changed), step
            assert np.array_equal((_canvas(window) != _fresh(window, "Flat")).any(axis=2), baseline), step
    finally:
        _wall_close(window)


def test_flat_undo_and_redo_of_a_reshaping_paste_splice(monkeypatch) -> None:
    """A Paste Region of units, terrain and elevation whose pasted wall
    reshapes one beside its landing tile: a composite with a tile child and a
    rewrite, through Flat's tiles-first branch."""
    from test_region_paste_render import _paste, _seeded_window

    _splice_any_batch(monkeypatch)
    window = _seeded_window(MARK_CONST, block="wall_reshape")
    try:
        window.iso_action.setChecked(False)
        window.terrain_style_combo.setCurrentText("Flat")
        assert window._render_style == "flat"
        before = _canvas(window)
        _paste(window)
        after = _canvas(window)
        assert not np.array_equal(after, before)
        assert np.array_equal(after, _fresh(window, "Flat"))
        calls = _spy(window, monkeypatch)
        for step, act, expected in (("undo", window.undo, before), ("redo", window.redo, after)):
            _canvas(window)
            act()
            changed = calls["changed"][-1]
            assert changed, f"{step}: went whole canvas"
            assert any(s.old_own_tile is not None and s.new_own_tile is not None for s in changed), step
            assert np.array_equal(_canvas(window), _fresh(window, "Flat")), step
            assert np.array_equal(_canvas(window), expected), step
    finally:
        _close(window)


# --- T3: Stepped and Sloped ---------------------------------------------------


@pytest.mark.parametrize("case", ["plain", "two_players", "wall", "reshaping"])
@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_stepped_and_sloped_splice_a_player_delete_walls_included(style, case, monkeypatch) -> None:
    """A mid-list Delete's undo and redo splice, a wall's and a reshaping one's
    too since TASK-031.44 lifted TASK-739's gate (the tail shape still refuses them)."""
    from PyQt5.QtCore import Qt

    _splice_any_batch(monkeypatch)
    window = _styled_window(style)
    try:
        window.mode_combo.setCurrentText("Units")
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [1, 2]):
            heroes = [model.add(1, MARK_CONST, 20.5 + 3 * i, 20.5) for i in range(3)]
            other = wall = model.add(2, MARK_CONST, 30.5, 24.5)
            if case == "wall":
                wall = model.add(1, PALISADE, 20.5, 30.5, rotation=2.0)
            elif case == "reshaping":
                run = [model.add(1, PALISADE, x + 0.5, 30.5, rotation=0.0 if 18 < x < 22 else 2.0) for x in range(18, 23)]
                wall = run[2]
            model.add(1, MARK_CONST, 40.5, 40.5)  # every removal is mid-list
        picks = {"plain": [(1, heroes[1])], "two_players": [(1, heroes[1]), (2, other)]}.get(case, [(1, wall)])
        window._selection = [(p, u.reference_id) for p, u in picks]
        window._refresh_selection_view()
        window.on_unit_delete(Qt.NoModifier)
        assert np.array_equal(_canvas(window), _fresh(window, style))
        record = window.edit_history.peek_undo()
        calls = _spy(window, monkeypatch)
        for step, act, undo in (("undo", window.undo, True), ("redo", window.redo, False)):
            if case in ("wall", "reshaping"):
                unit_record = record if not hasattr(record, "children") else record.children[0]
                now, then = (unit_record.after, unit_record.before) if undo else (unit_record.before, unit_record.after)
                assert window._tail_membership_diff(now.players, then.players) is None, step
            _canvas(window)
            act()
            changed = calls["changed"][-1]
            assert changed and {id(u) for _p, u in picks} <= {id(s.unit) for s in changed}, f"{step}: took {changed}"
            if case in ("plain", "two_players"):
                assert len(changed) == len(picks), f"{step}: took {changed}"
            assert calls["wholesale"] == 0, f"{step}: the cache rebuilt its sources wholesale"
            assert np.array_equal(_canvas(window), _fresh(window, style)), step
    finally:
        _close(window)


def test_the_gate_leaves_a_gaia_wall_restore_spliced(monkeypatch) -> None:
    """Today's GAIA rule took a GAIA wall's mid-list restore; the gate keeps it."""
    _splice_any_batch(monkeypatch)
    window = _styled_window("Stepped")
    try:
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Setup", [0]):
            wall = model.add(0, PALISADE, 20.5, 30.5, rotation=2.0)
            model.add(0, MARK_CONST, 40.5, 40.5)
        with window._unit_edit(model, "Delete", [0]):
            model.remove(wall)
        assert window._membership_diff(window.edit_history.peek_undo(), undo=True) is not None
    finally:
        _close(window)


@pytest.mark.parametrize("style", ["Stepped", "Sloped"])
def test_a_mirror_map_with_elevation_splices_a_mid_list_player_removal(style, monkeypatch) -> None:
    """The sources-first branch (elevation under the unit images) with a player
    unit removed ahead of others in its list: undo puts it back mid-list, and
    both steps hand the cache a splice list, not the wholesale None."""
    from descape.mirror_tools import plan_mirror, plan_mirror_units

    _splice_any_batch(monkeypatch)
    window = _styled_window(style)
    try:
        window._on_tool_selected("set_level")
        window.elevation_level_spin.setValue(1)
        for y in range(10, 13):
            for x in range(10, 13):
                window.on_edit_stroke_start()
                window.on_edit_stroke_tile(x, y, 0)
                window.on_edit_stroke_end()
        mm = window.scenario.map_manager
        w = mm.map_width
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Add", [1]):
            doomed = model.add(1, MARK_CONST, w - 20.5, w - 30.5)
            model.add(1, MARK_CONST, 11.5, 11.5)
            model.add(1, MARK_CONST, 14.5, 20.5)
        plan = plan_mirror(mm, 1, 0, do_terrain=True, do_elevation=True)
        assert not plan.elevation_violations
        assert int(doomed.y) * w + int(doomed.x) not in plan.source_indices
        unit_plan = plan_mirror_units(
            mm, 1, 0, window.scenario.unit_manager.units, plan.source_indices,
            referencing=window.unit_edits.referencing,
        )
        assert any(u is doomed for u in unit_plan.removals)
        assert window.on_mirror(plan, unit_plan)
        _prime_ref_index(window)
        given = []
        real_units = window._cache.invalidate_units
        monkeypatch.setattr(
            window._cache, "invalidate_units", lambda changed=None, **k: (given.append(changed), real_units(changed, **k))[1]
        )
        for step, act in (("undo", window.undo), ("redo", window.redo)):
            _canvas(window)
            del given[:]
            act()
            assert given and given[0], f"{step}: the sources-first call took the wholesale path: {given}"
            assert any(s.unit is doomed for s in given[0]), f"{step}: no splice for the mid-list unit"
            assert np.array_equal(_canvas(window), _fresh(window, style)), step
            _assert_ref_index_current(window, step)
            p1 = window.scenario.unit_manager.units[1]
            assert any(u is doomed for u in p1) is (step == "undo"), step
            if step == "undo":
                at = next(i for i, u in enumerate(p1) if u is doomed)
                assert at < len(p1) - 1, "the undo did not put the unit back mid-list"
    finally:
        _close(window)


# --- T5: a real radian-wall file, real sprites --------------------------------

ELCID = "C2_ElCid_coop_1_v0_16.aoe2scenario"
CORPUS_LEVELS = (-1, 0, 1)
PAD = 3  # tiles around the edit: a reshaped neighbour sits one tile out
WHOLE_LEVEL = 1  # also compared whole: a row re-key error lands on distant rows


def _corpus_rects(cache, tile) -> list:
    mm_w, mm_h = cache.scenario.map_manager.map_width, cache.scenario.map_manager.map_height
    x, y = tile
    x0, y0, x1, y1 = max(0, x - PAD), max(0, y - PAD), min(mm_w, x + PAD + 1), min(mm_h, y + PAD + 1)
    rects = [(mip, tuple(v * cache.mip_tile_px(mip) for v in (x0, y0, x1, y1))) for mip in CORPUS_LEVELS]
    return [*rects, (WHOLE_LEVEL, (0, 0, *cache.canvas_dims(WHOLE_LEVEL)))]


def _corpus_check(window, tile, tag: str) -> None:
    from descape.render_cache import FlatChunkCache

    cache = window._cache
    fresh = FlatChunkCache(
        window.scenario, cache.tile_px, sprites=True, unit_filter=cache.unit_filter, layers=cache.layers
    )
    fresh.set_grid(cache.grid)
    for mip, rect in _corpus_rects(cache, tile):
        assert np.array_equal(cache.render_rect(*rect, mip=mip), fresh.render_rect(*rect, mip=mip)), f"{tag}: mip {mip} {rect}"


@pytest.mark.corpus
@pytest.mark.parametrize("kind", ["plain", "reshaping_wall"])
def test_corpus_flat_delete_undo_and_redo_splice(kind, monkeypatch) -> None:
    from PyQt5.QtCore import Qt
    from test_convert_splice_corpus import EXAMPLES

    from descape import asset_source, render_cache_splice, unit_sprites, wall_run
    from descape.render_cache import FlatChunkCache
    from descape.viewer import ViewerWindow

    if asset_source.get_install_path() is None:
        pytest.skip("no AoE2:DE install visible -- set AOE2DE_INSTALL_PATH (conftest hides config.yaml)")
    path = EXAMPLES / ELCID
    if not path.exists():
        pytest.skip(f"{ELCID} is not in examples/")
    conftest.ensure_qapp()
    window = ViewerWindow()
    try:
        window.load_scenario(path)
        window.iso_action.setChecked(False)
        window.terrain_style_combo.setCurrentText("Flat")
        window.mode_combo.setCurrentText("Units")
        window.show_sprites_action.setChecked(True)
        assert isinstance(window._cache, FlatChunkCache) and window._cache.sprites_enabled
        scenario = window.scenario
        mm = scenario.map_manager
        units = scenario.unit_manager.units
        if kind == "plain":
            picks = [
                (p, u) for p in range(1, len(units)) for u in units[p][:-1]
                if render_cache_splice._const_splice_eligible(u)
            ]
        else:
            picks = [
                (p, u) for p in range(1, len(units)) for u in units[p][:-1]
                if unit_sprites.rotation_variant_eligible(u.unit_const)
                and len(wall_run.scenario_removal_rewrites(scenario, mm.map_width, mm.map_height, [u])) == 2
            ]
        assert picks, f"{ELCID} has no {kind} unit mid-list"
        player, unit = picks[len(picks) // 2]
        tile = (int(unit.x), int(unit.y))
        refreshes = _spy_refreshes(window, monkeypatch)
        window._selection = [(player, unit.reference_id)]
        window._refresh_selection_view()
        for step, act in (("delete", lambda: window.on_unit_delete(Qt.NoModifier)), ("undo", window.undo),
                          ("redo", window.redo)):
            for mip, rect in _corpus_rects(window._cache, tile):
                window._cache.render_rect(*rect, mip=mip)
            del refreshes[:]
            act()
            assert len(refreshes) == 1 and refreshes[0], f"{kind} {step}: went whole canvas: {refreshes}"
            _corpus_check(window, tile, f"{kind} {step}")
        assert any(u is unit for u in units[player]) is False
    finally:
        _close(window)
