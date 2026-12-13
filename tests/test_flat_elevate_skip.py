"""Elevate and Set Elevation skip their live repaint in Flat (GH #78's "Elevate
lags even in Flat").

Flat draws no elevation cue in either of its render paths: top-down
(FlatChunkCache) has no elevation term at all, and Flat + Isometric View
(an IsoChunkCache on an all-zero array) never reads tile.elevation. So a
stroke that writes only elevation recomposites pixels that come out
byte-identical, and ViewerWindow._apply_stroke_dirty skips _apply_dirty for
those tools there. The first test pins the invariant that skip rests on, so a
future Flat elevation cue fails here instead of leaving stale pixels behind.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_sprite_edit_bbox import CONST, Unit, sprite_install  # noqa: F401 -- fixture

from descape import iso_geometry, render_bbox, render_iso, render_paint
from descape.brush import BRUSH_SHAPE_SQUARE, brush_tiles
from descape.elevation_tools import set_tiles_elevation
from descape.render_cache import FlatChunkCache, IsoChunkCache
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

RAISE_AT = (60, 60)
LOWER_AT = (65, 57)
BRUSH = 3
# Tiles around the edits the rendered windows cover: the brush, its propagation, and margin.
WINDOW_RADIUS = 10


def _spread_scenario():
    """The blank template on a real multi-level elevation spread, with a
    sprite-bearing unit on each footprint about to be edited."""
    scenario = load_map_and_units(str(BLANK_TEMPLATE_PATH))
    for tile in scenario.map_manager.terrain:
        tile.elevation = 1 + (tile.x // 3 + tile.y // 5) % 4
    for x, y in (RAISE_AT, LOWER_AT):
        scenario.unit_manager.units[1].append(Unit(x + 0.5, y + 0.5, CONST))
    return scenario


def _edit(scenario) -> None:
    """Raise one brush footprint and lower another, the way Elevate does."""
    mm = scenario.map_manager
    for (cx, cy), delta in ((RAISE_AT, 1), (LOWER_AT, -1)):
        footprint = brush_tiles(cx, cy, BRUSH, BRUSH_SHAPE_SQUARE, mm.map_width, mm.map_height)
        set_tiles_elevation(mm, [(x, y, mm.get_tile(x, y).elevation + delta) for x, y in footprint])


def _iso_window(proj, canvas_dims):
    ex, ey = RAISE_AT
    pad_l, pad_u, pad_r, pad_d = render_bbox._sprite_reach_px(proj)
    bounds = [
        iso_geometry.tile_screen_bounds_swept(x, y, proj)
        for x in range(ex - WINDOW_RADIUS, ex + WINDOW_RADIUS + 1)
        for y in range(ey - WINDOW_RADIUS, ey + WINDOW_RADIUS + 1)
    ]
    cw, ch = canvas_dims
    return (
        max(0, min(b[0] for b in bounds) - pad_l),
        max(0, min(b[1] for b in bounds) - pad_u),
        min(cw, max(b[2] for b in bounds) + pad_r),
        min(ch, max(b[3] for b in bounds) + pad_d),
    )


def _render(style: str, scenario) -> np.ndarray:
    """A fresh cache for `style`, built as ViewerWindow._render_current builds
    it, rendered over a fixed window around the edits."""
    mm = scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    if style == "flat":
        cache = FlatChunkCache(scenario, tile_px, sprites=True)
        ex, ey = RAISE_AT
        r = WINDOW_RADIUS
        return cache.render_rect((ex - r) * tile_px, (ey - r) * tile_px, (ex + r + 1) * tile_px, (ey + r + 1) * tile_px).copy()
    elevations, proj = render_iso.elevations_and_proj(scenario)
    if style == "flat-iso":
        elevations = np.zeros_like(elevations)
    cache = IsoChunkCache(scenario, elevations, proj, tile_px, sprites=True)
    assert cache._level(0).sprites.skip_ids, "fixture assumption: the units must resolve real sprites"
    return cache.render_rect(*_iso_window(proj, cache.canvas_dims(0))).copy()


@pytest.mark.usefixtures("sprite_install")
def test_an_elevation_edit_changes_no_flat_pixel() -> None:
    """The invariant the skip rests on, for both Flat render paths, with the
    same edit in Stepped as the non-vacuity control."""
    scenario = _spread_scenario()
    mm = scenario.map_manager
    assert len({t.elevation for t in mm.terrain}) == 4, "fixture assumption: a real elevation spread"
    before_elev = [t.elevation for t in mm.terrain]
    before = {style: _render(style, scenario) for style in ("stepped", "flat", "flat-iso")}

    _edit(scenario)
    changed = sum(a != t.elevation for a, t in zip(before_elev, mm.terrain, strict=True))
    assert changed >= 2 * BRUSH * BRUSH, "fixture assumption: both footprints must really change elevation"

    after = {style: _render(style, scenario) for style in ("stepped", "flat", "flat-iso")}
    assert not np.array_equal(before["stepped"], after["stepped"]), (
        "non-vacuity: the same edit must change Stepped's pixels in this window"
    )
    assert np.array_equal(before["flat"], after["flat"]), "top-down Flat drew an elevation change"
    assert np.array_equal(before["flat-iso"], after["flat-iso"]), "Flat + Isometric View drew an elevation change"


def _window(style: str, tool: str):
    """A Terrain-mode blank window on `tool`, in `style` ("flat-iso", "flat" or
    "stepped"). Isometric View is set before the style switch, as
    tests/test_brush_stroke.py's _shown_flat() explains."""
    window = conftest.terrain_edit_window()
    window._on_tool_selected(tool)
    window.paint_trees_check.setChecked(False)
    window.paint_eye_candy_check.setChecked(False)
    window.brush_size_spin.setValue(BRUSH)
    window.elevation_level_spin.setValue(4)
    if style != "stepped":
        window.iso_action.setChecked(style == "flat-iso")
        window.terrain_style_combo.setCurrentText("Flat")
    assert window._current_tool == tool, f"fixture assumption: {tool} must stay selected in {style}"
    expected_cache = FlatChunkCache if style == "flat" else IsoChunkCache
    assert isinstance(window._cache, expected_cache), f"fixture assumption: {style} builds {expected_cache.__name__}"
    return window


def _spy(window, name: str) -> list:
    calls: list = []
    original = getattr(window, name)

    def recording(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    setattr(window, name, recording)
    return calls


def _drag(window) -> None:
    window.on_edit_stroke_start()
    for k in range(4):
        window.on_edit_stroke_tiles([(40 + 2 * k, 40), (41 + 2 * k, 40)], 0)
    window.on_edit_stroke_end()


@pytest.mark.parametrize("tool", ["elevation", "set_level"])
@pytest.mark.parametrize("style", ["flat-iso", "flat", "stepped"])
def test_an_elevation_stroke_skips_the_repaint_only_in_flat(style, tool) -> None:
    window = _window(style, tool)
    try:
        mm = window.scenario.map_manager
        start = [t.elevation for t in mm.terrain]
        apply_calls = _spy(window, "_apply_dirty")
        cancel_calls = _spy(window, "_cancel_warms")
        rearm_calls = _spy(window, "_start_level_warm")
        try:
            _drag(window)
        finally:
            del window._apply_dirty, window._cancel_warms, window._start_level_warm

        after = [t.elevation for t in mm.terrain]
        assert after != start, "the stroke must really change elevation"
        if style == "stepped":
            assert apply_calls, "control: Stepped draws elevation, so its stroke must repaint"
            return
        assert apply_calls == [], f"the {tool} stroke in {style} repainted, but no Flat pixel can change"
        assert cancel_calls and len(rearm_calls) == len(cancel_calls), "the skip must still cancel and re-arm the warms"
        if style == "flat-iso":
            assert np.all(window._iso_elevations == 0), "Flat + Isometric View's array must stay all zero"
        else:
            assert window._iso_elevations is None

        assert len(window.edit_history.records) == 1, "the stroke must still commit one undo record"
        window.undo()
        assert [t.elevation for t in mm.terrain] == start, "undo must restore the stroke-start elevations"
        if style == "flat-iso":
            assert np.all(window._iso_elevations == 0)
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("style", ["flat-iso", "flat"])
def test_switching_to_stepped_after_a_flat_elevate_shows_the_real_heights(style) -> None:
    """The skipped repaint leaves nothing stale: Stepped rebuilds from the
    scenario, and an undo there clears the raise again."""
    window = _window(style, "elevation")
    try:
        mm = window.scenario.map_manager
        _drag(window)
        window.terrain_style_combo.setCurrentText("Stepped")
        real, _ = render_iso.elevations_and_proj(window.scenario)
        assert real.any(), "fixture assumption: the Flat stroke must have raised something"
        assert np.array_equal(window._iso_elevations, real), "Stepped must show the heights the Flat stroke wrote"

        window.undo()
        assert all(t.elevation == 0 for t in mm.terrain)
        assert not window._iso_elevations.any(), "undo in Stepped must clear the raise from the render array"
    finally:
        conftest.close_window(window)


# History moves: Undo, Redo and the History window's jump drop the tiles whose records changed only
# their elevation from the Flat repaint (ViewerWindow._refresh_after_history_move's elevation_only).

_REPAINTS = ("patch", "patch_rects", "patch_sources", "invalidate_region")


def _spy_repaints(window, monkeypatch) -> list:
    """Every cache repaint or eviction, and _refresh_wholesale(), recorded by name."""
    calls: list = []
    for name in _REPAINTS:
        inner = getattr(window._cache, name, None)
        if inner is not None:
            monkeypatch.setattr(
                window._cache, name, lambda *a, _n=name, _f=inner, **k: (calls.append(_n), _f(*a, **k))[1]
            )
    inner_wholesale = window._refresh_wholesale
    monkeypatch.setattr(
        window, "_refresh_wholesale", lambda *a, **k: (calls.append("wholesale"), inner_wholesale(*a, **k))[1]
    )
    return calls


def _mp_spy(window, name: str, monkeypatch, events: list | None = None, tag: str | None = None) -> list:
    """Records each call's args (and `tag` into `events`); undone by monkeypatch whatever fails."""
    calls: list = []
    inner = getattr(window, name)

    def recording(*args, **kwargs):
        calls.append(args)
        if events is not None:
            events.append(tag)
        return inner(*args, **kwargs)

    monkeypatch.setattr(window, name, recording)
    return calls


def _full_canvas(cache) -> np.ndarray:
    canvas_w, canvas_h = cache.canvas_dims(0)
    return cache.render_rect(0, 0, canvas_w, canvas_h, mip=0).copy()


def _assert_matches_fresh(window, step: str) -> None:
    """The pixel oracle: the window's mip-0 canvas, every chunk left resident
    before the move, equals a fresh cache's over the current scenario."""
    mm = window.scenario.map_manager
    tile_px = render_paint.tile_pixels_for_map(mm.map_width, mm.map_height)
    kwargs = {"unit_filter": window._unit_filter, "sprites": window._sprites_enabled, "layers": window._layers}
    if isinstance(window._cache, FlatChunkCache):
        fresh = FlatChunkCache(window.scenario, tile_px, **kwargs)
    else:
        elevations, proj = render_iso.elevations_and_proj(window.scenario)
        if window._terrain_style == "flat":
            elevations = np.zeros_like(elevations)
        fresh = IsoChunkCache(window.scenario, elevations, proj, tile_px, **kwargs)
    assert np.array_equal(_full_canvas(window._cache), _full_canvas(fresh)), f"{step}: a resident chunk is stale"


def _set_level_stroke(window, tiles, level: int) -> None:
    window._on_tool_selected("set_level")
    window.elevation_level_spin.setValue(level)
    window.on_edit_stroke_start()
    window.on_edit_stroke_tiles(tiles, 0)
    window.on_edit_stroke_end()


@pytest.mark.parametrize("style", ["flat-iso", "flat"])
def test_elevation_only_undo_and_redo_repaint_nothing_in_flat(style, monkeypatch) -> None:
    window = _window(style, "set_level")
    try:
        mm = window.scenario.map_manager
        _drag(window)
        raised = [t.elevation for t in mm.terrain]
        assert any(raised), "fixture assumption: the stroke must raise something"
        _full_canvas(window._cache)
        calls = _spy_repaints(window, monkeypatch)
        rearm_calls = _spy(window, "_start_level_warm")
        for step, act, expected in (("undo", window.undo, [0] * len(raised)), ("redo", window.redo, raised)):
            del calls[:], rearm_calls[:]
            act()
            assert [t.elevation for t in mm.terrain] == expected, f"{step} must move the elevations"
            assert calls == [], f"{step} repainted {calls}, but no Flat pixel can change"
            assert rearm_calls, f"{step} must still re-arm the warms"
            if style == "flat-iso":
                assert np.all(window._iso_elevations == 0), "Flat + Isometric View's array must stay all zero"
            _assert_matches_fresh(window, step)
    finally:
        conftest.close_window(window)


def test_elevation_only_undo_still_repaints_in_stepped(monkeypatch) -> None:
    """Control: Stepped draws elevation, so the same undo must patch."""
    window = _window("stepped", "set_level")
    try:
        _drag(window)
        calls = _spy_repaints(window, monkeypatch)
        window.undo()
        assert calls, "Stepped's elevation-only undo must repaint"
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("style", ["flat-iso", "flat"])
def test_a_mixed_record_patches_only_its_painted_tiles(style, monkeypatch) -> None:
    """One record that paints some tiles and only raises others: undo and redo
    hand _apply_dirty() the painted tiles alone, and no pixel is left stale."""
    from descape.edit_history import TileDiffRecord, tile_state

    window = _window(style, "set_level")
    try:
        mm = window.scenario.map_manager
        painted = [mm.map_width * 30 + x for x in range(30, 36)]
        raised = [mm.map_width * 50 + x for x in range(50, 56)]
        new_terrain = next(i for i in (10, 13, 1) if i != mm.terrain[painted[0]].terrain_id)
        changes = []
        for i in painted + raised:
            tile = mm.terrain[i]
            old = tile_state(tile)
            if i in painted:
                tile.terrain_id = new_terrain
            else:
                tile.elevation = 1
            changes.append((i, old, tile_state(tile)))
        window._apply_dirty(painted + raised)
        window.edit_history.push_tile_record(TileDiffRecord("Mixed", changes))
        _full_canvas(window._cache)
        dirty_calls = _mp_spy(window, "_apply_dirty", monkeypatch)
        for step, act in (("undo", window.undo), ("redo", window.redo)):
            del dirty_calls[:]
            act()
            assert [sorted(c[0]) for c in dirty_calls] == [sorted(painted)], f"{step}: {dirty_calls}"
            _assert_matches_fresh(window, step)
    finally:
        conftest.close_window(window)


@pytest.mark.usefixtures("sprite_install")
def test_a_flat_iso_mirror_with_units_and_elevation_repaints_through_its_unit_step(monkeypatch) -> None:
    """Mirror Map's unit + elevation composite in Flat + Isometric View: E is
    empty in Flat (_elevation_changed_tiles()), so it takes the tiles-first
    A4 branch, whose tile set the filter empties. The unit step then repaints
    its own bbox alone, and leaves no stale pixel."""
    from descape.mirror_tools import plan_mirror, plan_mirror_units

    window = _window("flat-iso", "set_level")
    try:
        for y in range(10, 13):
            _set_level_stroke(window, [(x, y) for x in range(10, 13)], 1)
        model = window._ensure_unit_edits()
        with window._unit_edit(model, "Add", [1]):
            model.add(1, CONST, 11.5, 11.5)
        mm = window.scenario.map_manager
        plan = plan_mirror(mm, 1, 0, do_terrain=True, do_elevation=True)
        assert not plan.elevation_violations
        unit_plan = plan_mirror_units(
            mm, 1, 0, window.scenario.unit_manager.units, plan.source_indices,
            referencing=window.unit_edits.referencing,
        )
        assert window.on_mirror(plan, unit_plan)
        events: list = []
        real_units = window._cache.invalidate_units
        monkeypatch.setattr(
            window._cache, "invalidate_units", lambda *a, **k: (events.append("units"), real_units(*a, **k))[1]
        )
        dirty_calls = _mp_spy(window, "_apply_dirty", monkeypatch, events, "tiles")
        real_patch = window._cache.patch
        monkeypatch.setattr(window._cache, "patch", lambda *a, **k: (events.append("patch"), real_patch(*a, **k))[1])
        for step, act in (("undo", window.undo), ("redo", window.redo)):
            _full_canvas(window._cache)
            del events[:], dirty_calls[:]
            act()
            # An emptied tile step first (the blank map's mirror changes no terrain), then the unit step's repaint.
            assert events[:2] == ["tiles", "units"] and "patch" not in events[:2], f"{step}: {events}"
            assert [list(c[0]) for c in dirty_calls] == [[]], f"{step}: {dirty_calls}"
            assert np.all(window._iso_elevations == 0)
            _assert_matches_fresh(window, step)
    finally:
        conftest.close_window(window)


@pytest.mark.parametrize("style", ["flat-iso", "flat"])
def test_a_history_jump_drops_only_elevation_only_tiles(style, monkeypatch) -> None:
    window = _window(style, "set_level")
    try:
        _set_level_stroke(window, [(20, 20), (21, 20)], 2)
        _set_level_stroke(window, [(70, 70), (71, 70)], 3)
        _full_canvas(window._cache)
        calls = _spy_repaints(window, monkeypatch)
        window._history_jump(0)
        assert all(t.elevation == 0 for t in window.scenario.map_manager.terrain)
        assert calls == [], f"a jump over two elevation-only records repainted {calls}"
        _assert_matches_fresh(window, "jump back")
        window._history_jump(2)
        assert calls == [], f"the jump forward repainted {calls}"

        # A Draw then a Set Elevation of the same tiles: the painted tiles must patch.
        window._on_tool_selected("draw")
        window.terrain_panel.set_terrain(10)
        window.on_edit_stroke_start()
        window.on_edit_stroke_tiles([(40, 40)], 0)
        window.on_edit_stroke_end()
        painted = {i for i, _o, _n in window.edit_history.records[-1].changes}
        _set_level_stroke(window, [(40, 40)], 1)
        _full_canvas(window._cache)
        dirty_calls = _mp_spy(window, "_apply_dirty", monkeypatch)
        window._history_jump(2)
        assert dirty_calls and painted <= set(dirty_calls[0][0]), f"the painted tiles must patch: {dirty_calls}"
        _assert_matches_fresh(window, "jump over paint and elevate")
    finally:
        conftest.close_window(window)
