"""View > Range Rings > Selected Auras / All Auras (GH #39 part 2) on a live
window: the outlines' items, size, owner groups, pen and teardown."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from descape.scenario_io import BLANK_TEMPLATE_PATH

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_CAO_CAO = 1954  # a 10-tile circle
_RICHARD = 160  # visible aura, but Combat Ability leaves it off: draws none
_CARAVANSERAI = 1754  # 4x4 building, an 8-tile square aura
_STRATEGOS = 2104  # two circles, 6 and 8
_CASTLE = 82
_FORTIFIED_OUTPOST = 2415  # 1x1 building: a 4.5 range ring and a 10.5 aura circle


@dataclass
class SyntheticUnit:
    x: float
    y: float
    unit_const: int
    reference_id: int
    rotation: float = 0.0
    z: float = 0.0
    garrisoned_in_id: int = -1


def _window(*units, mode: str = "View"):
    """Blank template in Flat with `units` as (player_id, x, y, unit_const)."""
    conftest.ensure_qapp()
    from descape.viewer import ViewerWindow

    window = ViewerWindow()
    window.load_scenario(BLANK_TEMPLATE_PATH)
    assert window.scenario is not None, "blank template failed to load"
    for ref, (player_id, x, y, unit_const) in enumerate(units, start=500):
        window.scenario.unit_manager.units[player_id].append(
            SyntheticUnit(x=x, y=y, unit_const=unit_const, reference_id=ref)
        )
    window.iso_action.setChecked(False)
    window.terrain_style_combo.setCurrentText("Flat")
    window.mode_combo.setCurrentText(mode)
    return window


def _close(window) -> None:
    window.edit_history.mark_saved()
    window.close()


def _select(window, *consts) -> None:
    mv = window.map_view
    mv.set_unit_selection([e for e in mv._unit_index.entries if e.unit.unit_const in consts])


def _widths(item) -> list[float]:
    return sorted(p.boundingRect().width() for p in item.path().toSubpathPolygons())


def test_aura_toggles_default_off_and_round_trip_through_the_file(monkeypatch) -> None:
    from descape import settings

    assert settings.get_range_rings_selected_auras() is False
    assert settings.get_range_rings_auras() is False
    settings.set_range_rings_selected_auras(True)
    settings.set_range_rings_auras(True)
    monkeypatch.setattr(settings, "_range_rings_selected_auras", None)
    monkeypatch.setattr(settings, "_range_rings_auras", None)
    assert settings.get_range_rings_selected_auras() is True
    assert settings.get_range_rings_auras() is True


def test_selected_auras_outline_a_selected_hero_but_not_an_aura_off_one() -> None:
    from descape import settings

    window = _window((1, 20.5, 20.5, _CAO_CAO), (1, 70.5, 70.5, _RICHARD), mode="Units")
    try:
        mv = window.map_view
        window.range_rings_selected_auras_action.setChecked(True)
        assert settings.get_range_rings_selected_auras() is True
        _select(window, _CAO_CAO)
        assert list(mv._aura_ring_items) == [None]
        item = mv._aura_ring_items[None]
        assert item.pen().color().name() == settings.get_overlay_color("range_aura")
        assert _widths(item) == pytest.approx([2 * 10.0 * mv._tile_pixels], abs=1.0)
        assert mv._range_ring_items == {}, "a hero has no range ring"

        _select(window, _RICHARD)
        assert mv._aura_ring_items == {}

        _select(window, _CAO_CAO)
        window.range_rings_selected_auras_action.setChecked(False)
        assert mv._aura_ring_items == {}
        assert item.scene() is None
    finally:
        _close(window)


def test_all_auras_draw_outside_units_mode_with_the_caravanserai_square() -> None:
    window = _window((1, 20.5, 20.5, _CAO_CAO), (1, 70.0, 70.0, _CARAVANSERAI), (1, 40.5, 90.5, _RICHARD))
    try:
        mv = window.map_view
        window.range_rings_auras_action.setChecked(True)
        assert window.mode == "view", "the toggle must not need Units mode"
        tp = mv._tile_pixels
        polygons = list(mv._aura_layer_items[None].path().toSubpathPolygons())
        assert len(polygons) == 2, "Richard's aura is off in the .dat and draws none"
        boxes = sorted((p.boundingRect().width(), p.boundingRect().height(), p.size()) for p in polygons)
        assert boxes[0][:2] == pytest.approx((20 * tp, 20 * tp), abs=1.0)
        assert boxes[1][:2] == pytest.approx((20 * tp, 20 * tp), abs=1.0)
        # The square is four corners (closed, so maybe five points); the circle is sampled.
        assert sorted(b[2] for b in boxes)[0] <= 5

        window.range_rings_auras_action.setChecked(False)
        assert mv._aura_layer_items == {}
    finally:
        _close(window)


def test_a_moved_unit_moves_its_aura_outline() -> None:
    window = _window((1, 20.5, 20.5, _CAO_CAO))
    try:
        mv = window.map_view
        window.range_rings_auras_action.setChecked(True)
        before = mv._aura_layer_items[None].path().boundingRect().center()
        (entry,) = mv._unit_index.entries
        entry.unit.x += 10.0
        mv.refresh_after_index_patch()
        after = mv._aura_layer_items[None].path().boundingRect().center()
        assert after.x() - before.x() == pytest.approx(10 * mv._tile_pixels, abs=1.0)
    finally:
        _close(window)


def test_colour_by_owner_splits_auras_by_player() -> None:
    window = _window((1, 20.5, 20.5, _CAO_CAO), (2, 70.5, 70.5, _CAO_CAO))
    try:
        mv = window.map_view
        window.range_rings_auras_action.setChecked(True)
        assert list(mv._aura_layer_items) == [None]
        window.range_rings_by_owner_action.setChecked(True)
        keys = list(mv._aura_layer_items)
        assert len(keys) == 2 and None not in keys
        for key in keys:
            pen = mv._aura_layer_items[key].pen()
            assert pen.color().getRgb()[:3] == tuple(key[:3])
            assert pen.widthF() == 0
    finally:
        _close(window)


def test_the_aura_ring_colour_repens_the_configured_items() -> None:
    from descape import settings

    window = _window((1, 20.5, 20.5, _STRATEGOS), mode="Units")
    try:
        mv = window.map_view
        window.range_rings_auras_action.setChecked(True)
        window.range_rings_selected_auras_action.setChecked(True)
        _select(window, _STRATEGOS)
        assert _widths(mv._aura_ring_items[None]) == pytest.approx(
            [2 * 6.0 * mv._tile_pixels, 2 * 8.0 * mv._tile_pixels], abs=1.0
        )
        settings.set_overlay_color("range_aura", "#123456")
        mv.apply_overlay_colors()
        assert mv._aura_ring_items[None].pen().color().name() == "#123456"
        assert mv._aura_layer_items[None].pen().color().name() == "#123456"
    finally:
        _close(window)


def test_range_rings_and_auras_keep_their_own_items_and_pens() -> None:
    from descape import settings

    window = _window((1, 20.0, 20.0, _CASTLE), (1, 70.0, 70.0, _CARAVANSERAI))
    try:
        mv = window.map_view
        window.range_rings_buildings_action.setChecked(True)
        window.range_rings_auras_action.setChecked(True)
        ring_paths = mv._ring_layer_items[None].path().toSubpathPolygons()
        aura_paths = mv._aura_layer_items[None].path().toSubpathPolygons()
        assert len(aura_paths) == 1, "only the Caravanserai has an aura"
        assert mv._ring_layer_items[None].pen().color().name() == settings.get_overlay_color("range_ring")
        assert mv._aura_layer_items[None].pen().color().name() == settings.get_overlay_color("range_aura")
        assert len(ring_paths) == 1, "the Castle's ring alone: no aura leaked into the ring layer"
        window.range_rings_auras_action.setChecked(False)
        assert mv._aura_layer_items == {}
        assert list(mv._ring_layer_items) == [None]
    finally:
        _close(window)


def test_a_unit_with_a_ring_and_an_aura_draws_one_of_each() -> None:
    window = _window((1, 20.5, 20.5, _FORTIFIED_OUTPOST))
    try:
        mv = window.map_view
        window.range_rings_buildings_action.setChecked(True)
        window.range_rings_auras_action.setChecked(True)
        tp = mv._tile_pixels
        assert _widths(mv._ring_layer_items[None]) == pytest.approx([2 * 4.5 * tp], abs=1.0)
        assert _widths(mv._aura_layer_items[None]) == pytest.approx([2 * 10.5 * tp], abs=1.0)
    finally:
        _close(window)
