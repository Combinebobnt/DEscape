"""A shape drag's committed tile set, pinned by goldens captured from
`MapView._shape_tiles(preview=False)` before it moved into a Qt-free helper
(a macro's replay rebuilds a shape from its stored span, so the two must agree).

`tests/fixtures/shape_committed_goldens.json` was written by this file's
`_write_goldens()` from the MapView path; never regenerate it from the helper.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PyQt5.QtCore import Qt

from descape import shape_tools, unit_shape
from descape.map_view import MapView
from descape.place_rotation import PlaceRotation

GOLDENS = Path(__file__).parent / "fixtures" / "shape_committed_goldens.json"
MAP_W, MAP_H = 30, 24
_SPANS = ((4, 5, 12, 9), (12, 9, 4, 5), (3, 17, 14, 6), (7, 7, 7, 7), (0, 0, 29, 23), (25, 2, 21, 20))
_BRUSHES = ((1, "square", 1), (3, "circle", 1), (4, "square_outline", 2))
_LATCHES = (
    ("wall", 1, 1, 0, "line", False),
    ("wall", 1, 1, 0, "rectangle", False),
    ("units", 2, 2, 1, "rectangle", True),
    ("units", 3, 1, 0, "ellipse", False),
    ("units", 1, 1, 2, "triangle", True),
    ("units", 2, 3, 0, "line", False),
)


def _cases() -> list[dict]:
    cases = []
    for span in _SPANS:
        for shift in (False, True):
            for size, bshape, thick in _BRUSHES:
                for shape, filled in (("line", False), ("rect", False), ("rect", True)):
                    cases.append({"shape": shape, "span": span, "shift": shift, "brush": [size, bshape, thick], "filled": filled})
            cases.append({"shape": "wall", "span": span, "shift": shift, "brush": [1, "square", 1], "filled": False})
            for latch in _LATCHES:
                shape = "unit_line" if latch[4] == "line" else "unit_shape"
                plain = {"shape": shape, "span": span, "shift": shift, "brush": [1, "square", 1], "filled": False}
                cases.append({**plain, "latch": list(latch)})
    return cases


def _latch(spec) -> unit_shape.ShapeLatch:
    branch, w, h, spacing, kind, filled = spec
    return unit_shape.ShapeLatch(branch, (1,), 1, w, h, spacing, kind, filled, False, False, PlaceRotation())


class _Stub:
    """Just the state `_shape_tiles(preview=False)` reads, with MapView's own methods."""

    SHAPE_PREVIEW_TILE_LIMIT = MapView.SHAPE_PREVIEW_TILE_LIMIT
    _shape_tiles = MapView._shape_tiles
    _shape_span = MapView._shape_span

    def __init__(self, case: dict):
        ax, ay, ex, ey = case["span"]
        self._shape_anchor, self._shape_end = (ax, ay), (ex, ey)
        self._shape_modifiers = Qt.ShiftModifier if case["shift"] else Qt.NoModifier
        self._drag_shape = case["shape"]
        self._map_width, self._map_height = MAP_W, MAP_H
        self._brush_size, self._brush_shape, self._brush_thickness = case["brush"]
        self._rect_filled = case["filled"]
        self._drag_blocked = frozenset()
        self._shape_latch = _latch(case["latch"]) if "latch" in case else None


def _mapview_tiles(case: dict) -> list[list[int]]:
    return [list(tile) for tile in _Stub(case)._shape_tiles(preview=False)]


def _write_goldens() -> None:
    cases = _cases()
    GOLDENS.write_text(json.dumps([dict(case, tiles=_mapview_tiles(case)) for case in cases], separators=(",", ":")) + "\n")


def _goldens() -> list[dict]:
    return json.loads(GOLDENS.read_text())


def test_the_goldens_cover_every_case() -> None:
    assert [{k: v for k, v in g.items() if k != "tiles"} for g in _goldens()] == json.loads(json.dumps(_cases()))


def _helper_tiles(case: dict) -> list[list[int]]:
    stub = _Stub(case)
    size, bshape, thick = case["brush"]
    tiles = shape_tools.committed_tiles(
        case["shape"],
        stub._shape_span(),
        MAP_W,
        MAP_H,
        brush_size=size,
        brush_shape=bshape,
        brush_thickness=thick,
        rect_filled=case["filled"],
        latch=stub._shape_latch,
        shift=case["shift"],
    )
    return [list(tile) for tile in tiles]


@pytest.mark.parametrize("path", [_mapview_tiles, _helper_tiles], ids=["mapview", "committed_tiles"])
@pytest.mark.parametrize("shape", sorted(shape_tools.DRAG_SHAPES))
def test_the_committed_tiles_match_the_goldens(shape: str, path) -> None:
    bad = [g for g in _goldens() if g["shape"] == shape and path(g) != g["tiles"]]
    assert not bad, f"{len(bad)} cases differ, first: {bad[0]}"


def test_an_unknown_shape_is_refused() -> None:
    with pytest.raises(ValueError):
        shape_tools.committed_tiles("circle", (0, 0, 3, 3), MAP_W, MAP_H)
