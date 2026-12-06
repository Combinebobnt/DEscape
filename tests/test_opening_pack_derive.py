"""TASK-031.79: a cold reduced paint that reads every real chunk of its level
derives the level's unit pack once, source-wise, before the first chunk
prepare, instead of per reduced chunk through candidate ensure() calls."""

from __future__ import annotations

import pytest
from test_coarse_reduce import (  # noqa: F401 -- fixtures
    TILING_BLOCK_PX,
    QRectF_,
    _assert_same,
    _make,
    _render,
    _residual_scale,
    _scenario,
    _stale_after,
    canvas_scene,
    env,
)
from test_native_composite import native_kernel, synthetic_textures  # noqa: F401 -- fixtures
from test_pooled_render_rect import WORKERS, pool  # noqa: F401 -- a fixture
from test_sprite_edit_bbox import Unit, sprite_install  # noqa: F401 -- a fixture

from descape import composite_backend, native_composite
from descape.render_cache_base import _ChunkCacheBase

from test_unit_sprites import CONST

pytestmark = pytest.mark.gui


@pytest.fixture
def native(native_kernel):  # noqa: F811
    with composite_backend.use_backend("native"):
        yield


def _spy(monkeypatch) -> list:
    """Records, in order, dense gathers ("dense"), tilewise writes of occupied
    tiles ("tiles", n) and chunk prepares ("prepare")."""
    events: list = []
    real_tiles, real_rows = native_composite.UnitPack._write_tiles, native_composite.UnitPack._write_rows
    real_prepare = _ChunkCacheBase.prepare_chunk_job
    inside = [False]

    def write_tiles(self, tiles):
        tiles = list(tiles)
        if tiles:
            events.append(("tiles", len(tiles)))
        inside[0] = True
        try:
            return real_tiles(self, tiles)
        finally:
            inside[0] = False

    def write_rows(self, ts, *a):
        if not inside[0] and len(ts):
            events.append(("dense", len(ts)))
        return real_rows(self, ts, *a)

    def prepare(self, *a, **k):
        events.append(("prepare",))
        return real_prepare(self, *a, **k)

    monkeypatch.setattr(native_composite.UnitPack, "_write_tiles", write_tiles)
    monkeypatch.setattr(native_composite.UnitPack, "_write_rows", write_rows)
    monkeypatch.setattr(_ChunkCacheBase, "prepare_chunk_job", prepare)
    return events


def _dense_scenario():
    """_scenario() plus a sprite-less unit (a mark) every other tile, enough
    occupied tiles that the lazy paint's first batch takes the tilewise
    candidate path as the corpus does, and a few more big sprites across chunk edges."""
    scenario = _scenario()
    units = scenario.unit_manager.units[1]
    for y in range(2, 118, 2):
        for x in range(2, 118, 2):
            units.append(Unit(x + 0.5, y + 0.5, CONST + 1))
    for x, y in ((16, 16), (31, 64), (95, 40), (100, 100)):
        units.append(Unit(x + 0.5, y + 0.5, CONST))
    return scenario


def _cache(style, scenario, executor, sprites=True, pooled=True):
    # Small chunks: the coarsest level spans many, and one reduced chunk's rect holds fewer tiles than are pending.
    cache = _make(style, scenario, chunk_px=128)
    if sprites:
        cache.set_sprites_enabled(True)
    if pooled:
        cache.set_chunk_executor(executor, WORKERS)
    return cache


def _paint(canvas_scene, cache, residual=0.3, rect=None):  # noqa: F811
    """A whole-scene render, or with `rect`, one paint() whose exposedRect is
    `rect` (scene.render() exposes the item's whole bounding rect)."""
    from PyQt5.QtGui import QImage, QPainter, QTransform
    from PyQt5.QtWidgets import QStyleOptionGraphicsItem

    scene, item = canvas_scene(cache)
    zoom = _residual_scale(residual, cache.mip_levels()[0])
    if rect is None:
        return _render(scene, QRectF_(0, 0, *cache.canvas_dims(0)), zoom), item
    image = QImage(round(rect.width() * zoom) + 1, round(rect.height() * zoom) + 1, QImage.Format_RGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setTransform(QTransform.fromScale(zoom, zoom).translate(-rect.left(), -rect.top()))
    option = QStyleOptionGraphicsItem()
    option.exposedRect = rect
    item.paint(painter, option, None)
    painter.end()
    return None, item


@pytest.fixture
def small_blocks(monkeypatch):
    from descape.viewer_canvas import MapCanvasItem

    monkeypatch.setattr(MapCanvasItem, "PAINT_BLOCK_PX", TILING_BLOCK_PX)


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("residual", [0.3, 0.2])
def test_a_cold_full_reduced_paint_derives_once_before_any_prepare(
    env, native, pool, canvas_scene, small_blocks, monkeypatch, style, residual  # noqa: F811
):
    scenario = _dense_scenario()
    lazy = _cache(style, scenario, pool)
    real = type(lazy).derive_opening_pack
    monkeypatch.setattr(type(lazy), "derive_opening_pack", lambda self, mip: None if self is lazy else real(self, mip))
    events = _spy(monkeypatch)
    want, item = _paint(canvas_scene, lazy, residual)
    assert item._last_reduction >= 1
    writes = [e[0] for e in events if e[0] != "prepare"]
    assert writes[0] == "tiles", f"the lazy paint's first pack work was {writes[:3]}, not the tilewise route"
    assert sum(1 for e in events if e[0] == "prepare") > 1, "the paint must fetch several chunks"

    events.clear()
    cache = _cache(style, scenario, pool)
    got, item = _paint(canvas_scene, cache, residual)
    assert item._last_reduction >= 1
    kinds = [e[0] for e in events]
    assert kinds[0] == "dense", f"first pack work was {events[:3]}"
    assert kinds.count("dense") == 1
    assert "tiles" not in kinds, f"tilewise writes after the opening derive: {events}"
    mip = cache.mip_levels()[0]
    assert not cache._levels[mip].unit_pack.pending().size
    _assert_same(got, want, f"{style} opening paint")


@pytest.mark.parametrize("style", ["stepped", "sloped"])
def test_a_warm_repaint_does_not_derive_again(env, native, pool, canvas_scene, small_blocks, monkeypatch, style):  # noqa: F811
    cache = _cache(style, _dense_scenario(), pool)
    _paint(canvas_scene, cache)
    events = _spy(monkeypatch)
    _paint(canvas_scene, cache)
    mip = cache.mip_levels()[0]
    assert not cache.opening_pack_cold(mip)
    assert not [e for e in events if e[0] != "prepare"]


@pytest.mark.parametrize(
    "case", ["crop", "k0", "sprites_off", "serial", "flat", "pack_exists", "after_crop"]
)
def test_the_opening_derive_skips_outside_its_scope(env, native, pool, canvas_scene, small_blocks, monkeypatch, case):  # noqa: F811
    scenario = _dense_scenario()
    style = "flat" if case == "flat" else "stepped"
    cache = _cache(style, scenario, pool, sprites=case != "sprites_off", pooled=case != "serial")
    mip = cache.mip_levels()[0]
    if case == "pack_exists":
        lvl = cache._level(mip)
        cache._native_units(lvl, mip)
    if case == "after_crop":
        _paint(canvas_scene, cache, rect=QRectF_(0, 0, 200, 200))
    calls = []
    real = type(cache).derive_opening_pack

    def derive(self, m):
        calls.append(self.opening_pack_cold(m))
        return real(self, m)

    monkeypatch.setattr(type(cache), "derive_opening_pack", derive)
    rect = QRectF_(0, 0, 200, 200) if case == "crop" else None
    _img, item = _paint(canvas_scene, cache, residual=0.8 if case == "k0" else 0.3, rect=rect)
    assert (item._last_reduction == 0) == (case == "k0")
    assert not any(calls), f"{case}: derived ({calls})"
    if case in ("sprites_off", "serial", "flat"):
        assert not cache.opening_pack_cold(mip)


def test_a_rejected_paint_builds_no_level_or_pack(env, native, pool, canvas_scene, small_blocks, monkeypatch):  # noqa: F811
    """The cold check itself never resolves a level or a pack."""
    cache = _cache("stepped", _dense_scenario(), pool)
    mip = cache.mip_levels()[0]
    built = []
    monkeypatch.setattr(type(cache), "_level", lambda self, m: built.append(m))
    assert cache.opening_pack_cold(mip)
    assert built == [] and cache._levels[mip].unit_pack is None


@pytest.mark.parametrize("style", ["stepped", "sloped"])
@pytest.mark.parametrize("op", ["invalidate_units+patch", "patch"])
def test_edits_after_the_opening_derive_stay_coherent(env, native, pool, canvas_scene, small_blocks, style, op):  # noqa: F811
    """A unit or terrain edit after the opening paint matches a fresh cache at every k."""
    scenario = _dense_scenario()
    cache = _cache(style, scenario, pool)
    _paint(canvas_scene, cache)
    assert cache._levels[cache.mip_levels()[0]].unit_pack is not None
    assert _stale_after(style, op, cache=cache, scenario=scenario) == []
