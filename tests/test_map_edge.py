"""descape/map_edge.py: the game's measured map-edge rule (GH #152).

The expected points are AoE2:DE's own read back of the gh152 probe files
(map_edge's docstring), not tuning values: each probe kind lands where the
game put it, or stays.
"""

from __future__ import annotations

import pytest

from descape import map_edge

W = H = 120
_VILLAGER, _KNIGHT, _RAM, _LION, _HAWK, _GOLD_MINE = 83, 38, 1258, 1029, 96, 66
_RELIC, _FLAG_A, _OAK, _WATCH_TOWER, _STUMP, _BARRACKS, _WONDER, _MOUNTAIN = 285, 600, 349, 79, 809, 12, 276, 744


@pytest.mark.parametrize(
    ("const", "x", "landed"),
    [
        (_VILLAGER, 0.0, 0.21),
        (_VILLAGER, 0.2, 0.21),
        (_VILLAGER, -0.5, 0.21),
        (_KNIGHT, 0.1, 0.26),
        (_RAM, 0.4, 0.46),
        (_LION, 0.1, 0.26),
        (_HAWK, 0.05, 0.11),
        (_GOLD_MINE, 0.45, 0.5),
    ],
)
def test_a_measured_kind_inside_its_band_lands_where_the_game_put_it(const, x, landed) -> None:
    assert map_edge.landing(const, x, 50.5, W, H) == (landed, 50.5)
    assert map_edge.landing(const, 50.5, W - x, W, H) == pytest.approx((50.5, W - landed)), "the far edge mirrors it"


@pytest.mark.parametrize(("const", "x"), [(_VILLAGER, 0.5), (_LION, 0.45), (_GOLD_MINE, 0.5), (_VILLAGER, 0.21)])
def test_a_measured_kind_outside_its_band_stays(const, x) -> None:
    """The Lion at 0.45 is inside its clearance (0.5) but outside its collision (0.25)."""
    assert map_edge.landing(const, x, 50.5, W, H) is None


@pytest.mark.parametrize("const", [_RELIC, _FLAG_A, _OAK, _WATCH_TOWER, _STUMP, _BARRACKS, _WONDER, _MOUNTAIN])
def test_a_kind_the_game_never_moved_stays_even_on_the_edge_line(const) -> None:
    assert map_edge.landing(const, 0.0, 50.5, W, H) is None
    assert map_edge.landing(const, 50.5, H - 0.001, W, H) is None


def test_a_corner_unit_moves_on_both_axes() -> None:
    assert map_edge.landing(_VILLAGER, 0.0, 0.0, W, H) == (0.21, 0.21)
    assert map_edge.landing(_VILLAGER, W - 0.001, H - 0.001, W, H) == pytest.approx((W - 0.21, H - 0.21))


def test_a_float32_round_trip_of_the_landing_point_stays() -> None:
    """The game stores 0.21 as float32, which reads back as 0.20999999..."""
    assert map_edge.landing(_VILLAGER, 0.20999999344348907, 50.5, W, H) is None


def test_each_axis_clamps_to_its_own_size_on_a_non_square_map() -> None:
    assert map_edge.landing(_VILLAGER, 119.99, 79.99, 120, 80) == pytest.approx((119.79, 79.79))


@pytest.mark.parametrize("const", [896, 53, 331])
def test_an_unprobed_mover_that_is_not_type_70_stays(const) -> None:
    """A particle waterfall, a Perch and a packed Trebuchet have speed above 0 but no probe."""
    assert map_edge.landing(const, 0.0, 50.5, W, H) is None


def test_an_unknown_const_stays() -> None:
    assert map_edge.landing(999_999, 0.0, 50.5, W, H) is None


def test_an_unmeasured_game_has_no_rule(monkeypatch) -> None:
    monkeypatch.setitem(map_edge._RULE, "aoe2", None)
    assert not map_edge.available()
    assert map_edge.landing(_VILLAGER, 0.0, 50.5, W, H) is None
