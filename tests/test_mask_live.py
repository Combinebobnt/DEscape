"""Live callers of the off-thread layer mask queue (TASK-031.94 step 3):
the terrain_mask_at() seam and the consumers that park on MaskPending."""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image
from test_farm_terrain import fake_farm  # noqa: F401 -- a fixture
from test_native_composite import synthetic_textures  # noqa: F401 -- a fixture
from test_sprite_edit_bbox import sprite_install  # noqa: F401 -- a fixture
from test_terrain_blend_render import _cache, _scenario, _stitched, backend, blend_install  # noqa: F401

from descape import asset_source, mask_queue, terrain_blend
from descape.mask_queue import MaskPending, MaskQueue


class _HeldExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        self.jobs.append((fn, args))

    def run_all(self):
        while self.jobs:
            fn, args = self.jobs.pop(0)
            fn(*args)

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def _mask_file(path, seed=0):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (512, 512), dtype=np.uint8), "L").save(path)
    return path


@pytest.fixture
def live_queue(tmp_path, monkeypatch):
    """An installed queue on a held executor, masks a.png/b.png on disk, and a spy that fails any synchronous load."""
    files = {name: _mask_file(tmp_path / name, seed=i) for i, name in enumerate(("a.png", "b.png"))}
    monkeypatch.setattr(asset_source, "terrain_mask_candidates", lambda name: (files.get(name, tmp_path / name),))
    executor = _HeldExecutor()
    queue = MaskQueue(deliver=lambda fn: fn(), executor_factory=lambda: executor)
    queue.executor = executor
    sync_loads = []

    def sync(name, size):
        sync_loads.append((name, size))
        return mask_queue.load_mask(files.get(name), size)

    monkeypatch.setattr(asset_source, "_sized_terrain_mask", sync)
    queue.sync_loads = sync_loads
    queue.files = files
    mask_queue.install(queue)
    yield queue
    mask_queue.install(None)


def test_outside_live_the_seam_loads_synchronously(live_queue):
    mask = asset_source.terrain_mask_at("a.png", 320)
    assert mask.shape == (320, 320) and live_queue.sync_loads == [("a.png", 320)]
    assert not live_queue.executor.jobs


def test_inside_live_a_cold_mask_is_pending_then_served_from_the_queue(live_queue):
    woke = []
    with mask_queue.live(holder="chunk", waiter=woke.append), pytest.raises(MaskPending) as pending:
        asset_source.terrain_mask_at("a.png", 1920)
    assert pending.value.key == ("a.png", 1920) and not live_queue.sync_loads
    live_queue.executor.run_all()
    assert woke == [("a.png", 1920)]
    with mask_queue.live(holder="chunk"):
        mask = asset_source.terrain_mask_at("a.png", 1920)
    reference = mask_queue.load_mask(live_queue.files["a.png"], 1920)
    assert np.array_equal(mask, reference) and not live_queue.sync_loads
    assert ("a.png", 1920) in live_queue._pinned_by and asset_source.terrain_mask_loaded("a.png", 1920)
    live_queue.release("chunk")
    assert ("a.png", 1920) not in live_queue._pinned_by


def test_inside_live_a_missing_file_serves_the_stand_in(live_queue, monkeypatch):
    stand_in = np.zeros((4, 4), dtype=np.uint8)
    monkeypatch.setattr(asset_source, "get_terrain_mask_array", lambda name: stand_in)
    with mask_queue.live(), pytest.raises(MaskPending):
        asset_source.terrain_mask_at("gone.png", 320)
    live_queue.executor.run_all()
    with mask_queue.live():
        assert asset_source.terrain_mask_at("gone.png", 320) is stand_in
    assert not live_queue.sync_loads


def test_the_scope_does_not_reach_another_thread_or_survive_its_block(live_queue):
    with mask_queue.live(), ThreadPoolExecutor(1) as pool:
        mask = pool.submit(asset_source.terrain_mask_at, "b.png", 160).result()
        assert threading.current_thread() is threading.main_thread()
    assert mask.shape == (160, 160) and live_queue.sync_loads == [("b.png", 160)]
    assert asset_source.terrain_mask_at("a.png", 160).shape == (160, 160)  # scope ended: synchronous again
    assert live_queue.sync_loads[-1] == ("a.png", 160)


class _MaskChunkCache:
    """margin_warm's cache duck type: get_chunk(), or with `jobs` prepare_chunk_job(), reads the layer masks in `needs`."""

    def __init__(self, needs, jobs=False):
        self.needs = needs  # {(cx, cy): [(name, size), ...]}
        self.built = []
        self.prepared = []
        if jobs:
            self.prepare_chunk_job = self._prepare

    def is_level_resident(self, mip):
        return True

    def chunks_ready(self, mip, chunks):
        return True

    def pack_cold(self, mip):
        return False

    def level_warmed(self, mip):
        return True

    def _read(self, cx, cy):
        return [asset_source.terrain_mask_at(*key) for key in self.needs.get((cx, cy), ())]

    def get_chunk(self, mip, cx, cy):
        self._read(cx, cy)
        self.built.append((cx, cy))

    def _prepare(self, mip, cx, cy):
        self._read(cx, cy)
        self.prepared.append((cx, cy))
        # Declines after its reads (None): the tick builds it synchronously.


def _warmer(monkeypatch, cache, chunks):
    from descape import margin_warm

    warmer = margin_warm.MarginWarmer()
    scheduled = []
    monkeypatch.setattr(warmer, "_schedule", lambda: scheduled.append(1))
    monkeypatch.setattr(warmer, "_stop_timer", lambda: None)
    drained = []
    warmer.start(cache, 0, chunks, on_drained=lambda: drained.append(1))
    warmer.scheduled, warmer.drained = scheduled, drained
    return warmer


def _drain(warmer):
    while warmer._queue:
        warmer.tick()


@pytest.mark.parametrize("jobs", [False, True])
def test_a_warm_chunk_parks_on_a_cold_mask_and_returns_to_the_front_on_publication(live_queue, monkeypatch, jobs):
    from descape import margin_warm

    import conftest

    conftest.ensure_qapp()
    monkeypatch.setattr(margin_warm, "BUDGET_MS", 1000)
    monkeypatch.setattr(margin_warm, "WORKERS", 2 if jobs else 0)
    cache = _MaskChunkCache({(0, 0): [("a.png", 1920)]}, jobs=jobs)
    warmer = _warmer(monkeypatch, cache, [(0, 0), (1, 0), (2, 0)])
    _drain(warmer)
    assert cache.prepared == ([(1, 0), (2, 0)] if jobs else [])
    assert cache.built == [(1, 0), (2, 0)] and not live_queue.sync_loads
    assert warmer.is_active and not warmer.drained, "a parked chunk is owed, not drained"
    scheduled = len(warmer.scheduled)
    live_queue.executor.run_all()
    assert warmer._queue == [(0, 0)] and len(warmer.scheduled) == scheduled + 1
    _drain(warmer)
    assert cache.built[-1] == (0, 0) and warmer.drained == [1] and not warmer.is_active
    assert not live_queue._pinned_by, "a finished chunk keeps no pin"


def test_a_parked_chunk_keeps_its_ready_masks_pinned_until_it_finishes(live_queue, monkeypatch):
    with mask_queue.live():
        with pytest.raises(MaskPending):
            asset_source.terrain_mask_at("a.png", 640)
        live_queue.executor.run_all()
    cache = _MaskChunkCache({(0, 0): [("a.png", 640), ("b.png", 640)]})
    warmer = _warmer(monkeypatch, cache, [(0, 0)])
    _drain(warmer)
    assert ("a.png", 640) in live_queue._pinned_by and warmer._parked == [((0, 0), ("b.png", 640))]
    live_queue.executor.run_all()
    _drain(warmer)
    assert cache.built == [(0, 0)] and not live_queue._pinned_by and warmer.drained == [1]


def test_cancel_unparks_unpins_and_detaches(live_queue, monkeypatch):
    with mask_queue.live():
        with pytest.raises(MaskPending):
            asset_source.terrain_mask_at("a.png", 640)
        live_queue.executor.run_all()
    cache = _MaskChunkCache({(0, 0): [("a.png", 640), ("b.png", 640)]})
    warmer = _warmer(monkeypatch, cache, [(0, 0)])
    _drain(warmer)
    warmer.cancel()
    assert not warmer.is_active and not live_queue._pinned_by and not live_queue.owed()
    live_queue.executor.run_all()
    assert not warmer._queue and cache.built == [], "a late publication re-queued a cancelled chunk"


def test_a_mask_that_failed_for_good_drops_the_chunk_instead_of_parking(live_queue, monkeypatch):
    live_queue._failed.add(("a.png", 640))
    cache = _MaskChunkCache({(0, 0): [("a.png", 640)]})
    warmer = _warmer(monkeypatch, cache, [(0, 0), (1, 0)])
    _drain(warmer)
    assert cache.built == [(1, 0)] and not warmer.is_active and warmer.drained == [1]


@pytest.fixture
def blend_queue(blend_install, monkeypatch):  # noqa: F811
    """blend_install's stand-in layer mask behind an installed queue on a held executor; any synchronous file load is recorded."""
    executor = _HeldExecutor()
    queue = MaskQueue(deliver=lambda fn: fn(), executor_factory=lambda: executor)
    queue.executor, queue.sync_loads = executor, []

    def sync(name, size):  # blend_install has no mask file: the stand-in serves either route
        queue.sync_loads.append((name, size))

    sync.cache_clear = lambda: None
    monkeypatch.setattr(asset_source, "_sized_terrain_mask", sync)
    mask_queue.install(queue)
    yield queue
    mask_queue.install(None)


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.quick_keep(backend="numpy", pooled=False)
@pytest.mark.quick_keep(backend="native", pooled=True)
def test_a_live_render_rect_owes_its_masked_chunks_then_matches_a_synchronous_render(blend_queue, backend, pooled):  # noqa: F811
    if pooled and backend != "native":
        pytest.skip("only the native backend pools")
    scenario = _scenario("stepped")
    reference = _stitched(_cache("stepped", scenario, sprites=pooled))  # outside live(): synchronous
    terrain_blend.clear_caches()  # its composed blocks would skip the mask read
    blend_queue.sync_loads.clear()
    cache = _cache("stepped", scenario, sprites=pooled)
    with ThreadPoolExecutor(2) as pool:
        if pooled:
            cache.set_chunk_executor(pool, 2)
            assert cache.pools_chunks()
        with mask_queue.live("paint"), pytest.raises(MaskPending):
            _stitched(cache)
        assert 0 < len(cache._cache) < len(_chunk_keys(cache)), "every chunk or none needed the layer mask -- vacuous"
        blend_queue.executor.run_all()
        with mask_queue.live("paint"):
            got = _stitched(cache)
    assert np.array_equal(got, reference) and not blend_queue.sync_loads


def _paint(item, w, h, live=True, exposed=None):
    from PyQt5.QtCore import QRectF
    from PyQt5.QtGui import QImage, QPainter
    from PyQt5.QtWidgets import QStyleOptionGraphicsItem, QWidget

    image = QImage(w, h, QImage.Format_RGB888)
    image.fill(0)
    option = QStyleOptionGraphicsItem()
    option.exposedRect = exposed or QRectF(0, 0, w, h)
    widget = QWidget() if live else None
    if widget is not None:
        widget.resize(w, h)  # its viewport is the whole canvas: no owed core is out of view
    painter = QPainter(image)
    try:
        item.paint(painter, option, widget)
    finally:
        painter.end()
    ptr = image.constBits()
    ptr.setsize(image.sizeInBytes())
    return np.frombuffer(ptr, np.uint8).reshape(h, image.bytesPerLine())[:, : 3 * w].reshape(h, w, 3).copy()


def test_a_live_paint_leaves_owed_cores_to_the_background_and_repaints_them_on_publication(blend_queue, monkeypatch):
    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    scenario = _scenario("stepped")
    reference = _stitched(_cache("stepped", scenario))
    terrain_blend.clear_caches()
    blend_queue.sync_loads.clear()
    cache = _cache("stepped", scenario)
    monkeypatch.setattr(MapCanvasItem, "PAINT_BLOCK_PX", cache.chunk_px)
    item = MapCanvasItem(cache)
    updates = []
    monkeypatch.setattr(item, "update", lambda *rect: updates.append(rect))
    w, h = cache.canvas_dims(0)
    first = _paint(item, w, h)
    owed = [core for core, _key in item._mask_owed.entries()]
    assert 0 < item.mask_owed() < len(_chunk_keys(cache)), "every block or none owed a mask -- vacuous"
    drawn = np.ones((h, w), dtype=bool)
    for core in owed:
        x0, y0 = int(core.left()), int(core.top())
        drawn[y0 : y0 + int(core.height()), x0 : x0 + int(core.width())] = False
        assert not first[y0 : y0 + int(core.height()), x0 : x0 + int(core.width())].any(), "an owed core drew pixels"
    assert np.array_equal(first[drawn], reference[drawn]), "a complete block differs from the synchronous render"
    blend_queue.executor.run_all()
    assert sorted((r[0].left(), r[0].top()) for r in updates) == sorted((c.left(), c.top()) for c in owed)
    second = _paint(item, w, h)
    assert item.mask_owed() == 0 and np.array_equal(second, reference) and not blend_queue.sync_loads
    assert ("paint", id(item)) not in blend_queue._pins, "a complete paint keeps its pins"


def test_an_owed_core_draws_a_fully_cached_other_level_clipped_to_it(blend_queue, monkeypatch):
    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    scenario = _scenario("stepped")
    reference = _stitched(_cache("stepped", scenario))
    cache = _cache("stepped", scenario)
    cache.max_bytes = cache.max_chunks = None  # the level-0 composites must not evict the fallback level
    coarser = [level for level in cache.mip_levels() if level < 0]  # higher mips are finer
    assert coarser, "no coarser level to fall back to -- vacuous"
    _stitched(cache, coarser[-1])  # outside live(): the whole level cached synchronously
    assert cache.is_level_resident(coarser[-1])
    terrain_blend.clear_caches()
    monkeypatch.setattr(MapCanvasItem, "PAINT_BLOCK_PX", cache.chunk_px)
    item = MapCanvasItem(cache)
    w, h = cache.canvas_dims(0)
    blend_queue.sync_loads.clear()
    image = _paint(item, w, h)
    owed = [core for core, _key in item._mask_owed.entries()]
    assert owed and not blend_queue.sync_loads
    checked = 0
    for core in owed:
        span = (slice(int(core.top()), int(core.bottom())), slice(int(core.left()), int(core.right())))
        if reference[span].any():  # a core over the iso map's empty corner is owed through its pad alone
            assert image[span].any(), f"owed core {core} drew no fallback"
            checked += 1
    assert checked, "no owed core over the map -- vacuous"


def test_a_capture_paint_stays_synchronous_and_exact(blend_queue):
    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    scenario = _scenario("stepped")
    reference = _stitched(_cache("stepped", scenario))
    terrain_blend.clear_caches()
    blend_queue.sync_loads.clear()
    cache = _cache("stepped", scenario)
    item = MapCanvasItem(cache)
    w, h = cache.canvas_dims(0)
    assert np.array_equal(_paint(item, w, h, live=False), reference)
    assert item.mask_owed() == 0 and not blend_queue.executor.jobs and blend_queue.sync_loads


def test_release_masks_detaches_the_item(blend_queue):
    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    cache = _cache("stepped", _scenario("stepped"))
    item = MapCanvasItem(cache)
    w, h = cache.canvas_dims(0)
    _paint(item, w, h)
    assert item.mask_owed() and blend_queue.owed()
    item.release_masks()
    assert not item.mask_owed() and not blend_queue.owed() and not blend_queue._pins


def _chunk_keys(cache, mip=0):
    cw, ch = cache.canvas_dims(mip)
    p = cache.chunk_px
    return [(mip, cx, cy) for cy in range(-(-ch // p)) for cx in range(-(-cw // p))]


def test_without_an_installed_queue_live_changes_nothing(live_queue):
    mask_queue.install(None)
    with mask_queue.live(holder="x"):
        assert asset_source.terrain_mask_at("a.png", 160).shape == (160, 160)
    assert live_queue.sync_loads == [("a.png", 160)]


def _fail_loads(monkeypatch):
    def boom(path, size):
        raise RuntimeError("worker died")

    monkeypatch.setattr(mask_queue, "load_mask", boom)


def test_a_chunk_parked_before_its_mask_fails_for_good_is_woken_and_dropped(live_queue, monkeypatch):
    cache = _MaskChunkCache({(0, 0): [("a.png", 640)]})
    warmer = _warmer(monkeypatch, cache, [(0, 0), (1, 0)])
    _drain(warmer)
    assert warmer._parked and warmer.is_active
    _fail_loads(monkeypatch)
    live_queue.executor.run_all()  # the retry fails too
    assert live_queue.failed(("a.png", 640)) and warmer._queue == [(0, 0)], "the final failure woke nobody"
    _drain(warmer)
    assert cache.built == [(1, 0)] and not warmer.is_active and warmer.drained == [1]
    assert not live_queue.owed(), "the dropped chunk's waiter stayed registered"


def test_reset_wakes_a_parked_chunk_which_then_loads_from_the_new_sources(live_queue, monkeypatch):
    cache = _MaskChunkCache({(0, 0): [("a.png", 640)]})
    warmer = _warmer(monkeypatch, cache, [(0, 0)])
    _drain(warmer)
    live_queue.reset()  # an art change: the running request's result is stale
    assert warmer._queue == [(0, 0)], "reset stranded a parked chunk"
    live_queue.executor.run_all()  # the stale result publishes nothing
    _drain(warmer)  # parks again, on a fresh request
    live_queue.executor.run_all()
    _drain(warmer)
    assert cache.built == [(0, 0)] and not warmer.is_active and not live_queue.sync_loads


def test_owed_cores_keep_each_exposure_and_pay_only_what_a_paint_covers():
    from PyQt5.QtCore import QRectF

    from descape.canvas_mask_owed import OwedCores

    owed = OwedCores()
    left, right = QRectF(0, 0, 50, 100), QRectF(50, 0, 50, 100)
    owed.owe((0, 0, 0, 0), left, ("a", 1))
    owed.owe((0, 0, 0, 0), right, ("b", 1))
    assert len(owed) == 2 and owed.cores_for(("b", 1)) == [right]
    owed.paid((0, 0, 0, 0), QRectF(0, 0, 60, 100))
    assert owed.entries() == [(right, ("b", 1))], "a paint paid a core it did not cover"
    owed.owe((0, 0, 0, 0), QRectF(0, 0, 100, 100), ("a", 1))
    assert len(owed) == 1, "a covering exposure kept the core it replaced"
    owed.owe((-1, 0, 0, 0), left, ("a", 1))
    owed.prune(0, 0, QRectF(0, 0, 10, 10))
    assert len(owed) == 1, "another level's entry survived the prune"
    owed.prune(0, 0, QRectF(200, 200, 10, 10))
    assert not owed, "an entry out of view survived"
    owed.owe((0, 1, 0, 0), left, ("a", 1))
    owed.prune(0, 0, None)
    assert not owed, "an entry at another reduction survived"
    owed.owe((0, 0, 0, 0), left, ("a", 1))
    owed.paid_within(0, QRectF(0, 0, 100, 100))
    assert not owed
    # Panned half out of view: Qt then exposes only the visible half, which must pay the entry.
    owed.owe((0, 0, 0, 0), left, ("a", 1))
    owed.prune(0, 0, QRectF(25, -10, 200, 200))
    owed.paid((0, 0, 0, 0), QRectF(25, 0, 25, 100))
    assert not owed, "a partly visible core stayed owed after its visible part drew"


def test_two_partial_exposures_of_one_block_both_repaint(blend_queue, monkeypatch):
    from PyQt5.QtCore import QRectF

    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    cache = _cache("stepped", _scenario("stepped"))
    w = h = MapCanvasItem.PAINT_BLOCK_PX  # the first real paint block, exposed in two halves
    assert min(cache.canvas_dims(0)) >= w, "the canvas is smaller than one block -- vacuous"
    terrain_blend.clear_caches()
    item = MapCanvasItem(cache)
    updates = []
    monkeypatch.setattr(item, "update", lambda *rect: updates.append(rect[0]))
    top, bottom = QRectF(0, 0, w, h // 2), QRectF(0, h // 2, w, h - h // 2)
    _paint(item, w, h, exposed=top)
    _paint(item, w, h, exposed=bottom)
    assert sorted(c.top() for c, _k in item._mask_owed.entries()) == [0, h // 2], "one exposure overwrote the other"
    blend_queue.executor.run_all()
    assert sorted(r.top() for r in updates) == [0, h // 2]
    _paint(item, w, h, exposed=top)
    assert [c.top() for c, _k in item._mask_owed.entries()] == [h // 2], "the top paint paid the bottom core"
    _paint(item, w, h, exposed=bottom)
    assert not item.mask_owed() and ("paint", id(item)) not in blend_queue._pins and not blend_queue.owed()


def test_an_out_of_view_owed_core_is_dropped_and_its_pins_released(blend_queue, monkeypatch):
    from PyQt5.QtCore import QRectF

    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    cache = _cache("stepped", _scenario("stepped"))
    terrain_blend.clear_caches()
    monkeypatch.setattr(MapCanvasItem, "PAINT_BLOCK_PX", cache.chunk_px)
    item = MapCanvasItem(cache)
    w, h = cache.canvas_dims(0)
    _paint(item, w, h)
    assert item.mask_owed()
    clean = next(  # a chunk no owed core touches, so the next paint owes nothing new
        QRectF(cx * cache.chunk_px, cy * cache.chunk_px, 1, 1) for _m, cx, cy in _chunk_keys(cache)
        if not any(c.intersects(QRectF(cx * cache.chunk_px, cy * cache.chunk_px, 1, 1)) for c, _k in item._mask_owed.entries()))
    monkeypatch.setattr("descape.viewer_canvas.visible_scene_rect", lambda painter, widget: clean)
    _paint(item, w, h, exposed=clean)
    assert not item.mask_owed() and not blend_queue._pins and not blend_queue.owed()


def test_a_live_reduced_rect_owes_its_masked_chunks_then_matches(blend_queue):
    cache = _cache("stepped", _scenario("stepped"))
    mip = min(cache.mip_levels())
    w, h = cache.reduced_dims(mip, 1)
    reference = cache.render_reduced_rect(0, 0, w, h, mip, 1)
    terrain_blend.clear_caches()
    blend_queue.sync_loads.clear()
    cache = _cache("stepped", _scenario("stepped"))
    with mask_queue.live("paint"), pytest.raises(MaskPending):
        cache.render_reduced_rect(0, 0, w, h, mip, 1)
    assert not cache._reduced or all(e.pixels.size for e in cache._reduced.values())
    blend_queue.executor.run_all()
    with mask_queue.live("paint"):
        got = cache.render_reduced_rect(0, 0, w, h, mip, 1)
    assert np.array_equal(got, reference) and not blend_queue.sync_loads


def test_a_placeholder_source_level_owes_its_cores_and_fallbacks_stay_inside_them(blend_queue, monkeypatch):
    from descape.viewer_canvas import MapCanvasItem

    import conftest

    conftest.ensure_qapp()
    scenario = _scenario("stepped")
    cache = _cache("stepped", scenario)
    cache.max_bytes = cache.max_chunks = None
    coarser = sorted(level for level in cache.mip_levels() if level < 0)
    assert len(coarser) >= 2, "no level below the placeholder source -- vacuous"
    _stitched(cache, coarser[0])  # the fallback level, cached synchronously
    terrain_blend.clear_caches()
    blend_queue.sync_loads.clear()
    monkeypatch.setattr(MapCanvasItem, "PAINT_BLOCK_PX", cache.chunk_px)
    item = MapCanvasItem(cache)
    source = coarser[1]
    monkeypatch.setattr(item, "_level_to_draw", lambda mip, rect, live, scale: source)
    fallback = item._core_fallback
    clips = []

    def spy(device, mip, core):
        for draw in fallback(device, mip, core):
            clips.append((draw.clip, core))
            yield draw

    monkeypatch.setattr(item, "_core_fallback", spy)
    w, h = cache.canvas_dims(0)
    _paint(item, w, h)
    assert item.mask_owed() and item._last_drawn_mip == source and not blend_queue.sync_loads
    assert clips, "no fallback drew -- vacuous"
    for clip, core in clips:
        assert core.contains(clip) or clip == core, f"a fallback clip {clip} leaves its core {core}"


@pytest.mark.test_map
def test_map_view_releases_canvas_masks_before_clearing_its_scene(blend_queue, monkeypatch):
    import conftest

    window = conftest.stepped_window(conftest.TEST_MAP_PATH)
    try:
        view = window.map_view
        events = []
        monkeypatch.setattr(view._canvas_item, "release_masks", lambda: events.append("release"))
        scene = view.scene()
        real_clear = scene.clear
        monkeypatch.setattr(scene, "clear", lambda: (events.append("clear"), real_clear()))
        view.clear_image()
        assert events[:2] == ["release", "clear"]
    finally:
        window.edit_history.mark_saved()
        window.close()
