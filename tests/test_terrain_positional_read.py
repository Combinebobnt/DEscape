"""render_paint's two elevation helpers read the terrain list by position
(TASK-791): terrain[i] is the tile at (i % w, i // w), so no tile's lazy
xy has to be computed. The per-tile loop they replaced is kept here as the
oracle.
"""

from __future__ import annotations

import numpy as np
import pytest
from AoE2ScenarioParser.objects.data_objects import terrain_tile

from descape import render_paint
from descape.scenario_io import BLANK_TEMPLATE_PATH, load_map_and_units
from descape.scenario_resize import Anchor, resize_scenario
from testkit.fakes import FakeScenario, SyntheticTile
from tests.conftest import TEST_MAP_PATH


def _per_tile_oracle(scenario):
    mm = scenario.map_manager
    elevations = np.zeros((mm.map_height, mm.map_width), dtype=np.int64)
    grid = [[None] * mm.map_width for _ in range(mm.map_height)]
    for tile in mm.terrain:
        elevations[tile.y, tile.x] = tile.elevation
        grid[tile.y][tile.x] = tile
    return grid, elevations


def _resized_test_map():
    return resize_scenario(load_map_and_units(TEST_MAP_PATH), 200, 200, Anchor.BOTTOM_RIGHT).loaded


@pytest.mark.test_map
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: load_map_and_units(BLANK_TEMPLATE_PATH), id="blank"),
        pytest.param(lambda: load_map_and_units(TEST_MAP_PATH), id="map240"),
        pytest.param(_resized_test_map, id="resized200"),
    ],
)
def test_positional_read_matches_the_per_tile_loop(build) -> None:
    scenario = build()
    grid, want = _per_tile_oracle(scenario)
    w, h, _px, elevations = render_paint._dims_and_elevations(scenario)
    assert (w, h) == (scenario.map_manager.map_width, scenario.map_manager.map_height)
    np.testing.assert_array_equal(elevations, want)
    tile_grid, elevations2 = render_paint._terrain_grid_and_elevations(scenario)
    np.testing.assert_array_equal(elevations2, want)
    assert all(a is b for row_a, row_b in zip(tile_grid, grid, strict=True) for a, b in zip(row_a, row_b, strict=True))


def _fake(w: int, h: int, extra: int = 0) -> FakeScenario:
    tiles = [SyntheticTile(i % w, i // w, elevation=(i % w) * 10 + i // w) for i in range(w * h + extra)]
    return FakeScenario(w, h, tiles, [[]])


def test_non_square_orientation_is_y_then_x() -> None:
    scenario = _fake(5, 3)
    _w, _h, _px, elevations = render_paint._dims_and_elevations(scenario)
    tile_grid, elevations2 = render_paint._terrain_grid_and_elevations(scenario)
    assert elevations.shape == elevations2.shape == (3, 5) and len(tile_grid) == 3
    for y in range(3):
        for x in range(5):
            assert elevations[y, x] == elevations2[y, x] == x * 10 + y
            assert (tile_grid[y][x].x, tile_grid[y][x].y) == (x, y)


@pytest.mark.parametrize("extra", [-1, 1])
@pytest.mark.parametrize("second", [False, True], ids=["dims", "grid"])
def test_a_terrain_list_of_the_wrong_length_raises(second, extra) -> None:
    helper = render_paint._terrain_grid_and_elevations if second else render_paint._dims_and_elevations
    with pytest.raises(ValueError, match="tiles"):
        helper(_fake(4, 4, extra))


def test_each_call_returns_a_fresh_array() -> None:
    scenario = _fake(3, 3)
    a = render_paint._dims_and_elevations(scenario)[3]
    b = render_paint._dims_and_elevations(scenario)[3]
    assert a is not b and not np.shares_memory(a, b)


@pytest.mark.test_map
def test_no_tile_coordinates_are_computed(monkeypatch) -> None:
    scenario = load_map_and_units(TEST_MAP_PATH)
    calls = []
    real = terrain_tile.i_to_xy
    monkeypatch.setattr(terrain_tile, "i_to_xy", lambda *a: calls.append(a) or real(*a))
    render_paint._dims_and_elevations(scenario)
    render_paint._terrain_grid_and_elevations(scenario)
    assert calls == []
    assert scenario.map_manager.terrain[5].y == 0 and len(calls) == 1, "the spy itself sees a first touch"
