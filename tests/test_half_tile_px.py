"""Pin the marker rules and the fixture's effect on the real tile-size selector."""

import pytest

from descape.render_paint import tile_pixels_for_map
from testkit.tile_px import DEFAULT_TILE_OPTION, use_half_tile_px

pytestmark = pytest.mark.half_tile_px


@pytest.mark.parametrize(("markers", "default", "expected"), [
    ({"half_tile_px"}, False, True),
    ({"half_tile_px", "gui"}, False, True),
    ({"half_tile_px", "default_tile_px"}, False, False),
    ({"half_tile_px", "slow"}, False, False),
    ({"half_tile_px", "corpus"}, False, False),
    ({"half_tile_px"}, True, False),
    ({"gui"}, False, False),
])
def test_tile_size_policy(markers, default, expected):
    assert use_half_tile_px(markers, default_tile_px=default) == expected


def test_opted_in_tile_size(request):
    assert tile_pixels_for_map(120, 120) == (64 if request.config.getoption(DEFAULT_TILE_OPTION) else 32)


@pytest.mark.default_tile_px(reason="exercise the per-test override")
def test_opted_out_tile_size():
    assert tile_pixels_for_map(120, 120) == 64
