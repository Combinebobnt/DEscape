"""GH #162: a map at the New Map floor (scenario_new.MIN_MAP_TILES) opens and
draws in every terrain style at both zoom limits, on a shown window."""

from __future__ import annotations

import pytest

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def test_a_floor_sized_map_draws_in_every_style_at_both_zoom_limits(tmp_path) -> None:
    from PyQt5.QtWidgets import QApplication

    from descape.scenario_new import MIN_MAP_TILES, blank_scenario_bytes

    path = tmp_path / f"blank_{MIN_MAP_TILES}.aoe2scenario"
    path.write_bytes(blank_scenario_bytes(MIN_MAP_TILES, elevation=2))
    window = conftest.shown_window()
    try:
        window.load_scenario(path)
        assert window.scenario is not None
        mm = window.scenario.map_manager
        assert (mm.map_width, mm.map_height) == (MIN_MAP_TILES, MIN_MAP_TILES)
        combo = window.terrain_style_combo
        view = window.map_view
        assert combo.count() >= 3
        for index in range(combo.count()):
            combo.setCurrentIndex(index)
            QApplication.processEvents()
            for scale in (view._min_linear_scale, view._max_linear_scale):
                assert scale is not None
                view.resetTransform()
                view.scale(scale, scale)
                QApplication.processEvents()
                assert not view.viewport().grab().isNull()
    finally:
        window.close()
