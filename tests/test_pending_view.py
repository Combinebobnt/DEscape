"""The pending level's provisional view, wired (TASK-031.108 Steps 4-5): the
[native, view, walk] chain, the view job's preempt for a grown view (B8), the
load entry compositing before residency (B3) under a spy that fails on any
build of the pending level, refine waiting for residency (B6), and the drops
on a re-anchor away or a mutation (B5). The byte identity of the layer itself
is tests/test_provisional_layer.py's; the closure's is test_provisional_closure.py's.

LevelWarmer's half runs on fake jobs; the viewer's on real offscreen windows
over the units fixture, with MAX_UNIT_SHARE lifted (its 8 units would trip
B7's skip) and one step per level-warm tick, so a test can stop mid-walk.
Five revert controls run in the suite: the busy-skip, its check of the
entry's view, view_ready()'s pending-only rule, the re-anchor drop and
_prepare_rect()'s routing (the pooled entry's no-build)."""

from __future__ import annotations

import pytest
import test_placeholder_paint as P
from test_level_warm import UNITS_FIXTURE

from descape import level_warm, perf_trace
from descape.render_cache_common import LevelWarmJob
from descape.render_cache_provisional import _inside
from descape.viewer_canvas import MapCanvasItem
from descape.viewer_load_warm import _ViewerLoadWarmMixin
from testkit.render_family import set_render_cache_global
from testkit.viewer_family import set_viewer_global

import conftest

# The units fixture's 192 px level: its view at this scale is chunks (0, 0, 2, 3) of a wider canvas.
LEVEL = 3
SCALE = 2.6


# --- LevelWarmer: the chain, preempt() and cancel() (fake jobs) ----------------------------------


class _Jobs:
    """Jobs of `steps` steps logging (kind, mip, step): a walk per level, a
    before_level prime, and view jobs made by hand."""

    def __init__(self, steps: int = 3) -> None:
        self.steps = steps
        self.log: list[tuple[str, int, int]] = []

    def job(self, kind: str, mip: int) -> LevelWarmJob:
        def gen():
            for step in range(self.steps):
                self.log.append((kind, mip, step))
                yield

        return LevelWarmJob(gen=gen(), install=lambda _payload: True, kind=kind)

    def level_warm_job(self, mip: int):
        return self.job("walk", mip)

    def native_prime_job(self, mip: int, after_level_warm: bool = False, before_level: bool = False):
        return self.job("native", mip) if before_level else None

    def pack_warm_job(self, mip: int, after_level_warm: bool = False, slice_tiles=None):
        return self.job("pack", mip) if self.packs else None

    packs = False


@pytest.fixture
def one_step(monkeypatch):
    monkeypatch.setattr(level_warm, "BUDGET_MS", 0)
    monkeypatch.setattr(level_warm, "INPUT_BUDGET_MS", 0)


def _kinds(warmer) -> list[str]:
    return [entry[1].kind for entry in warmer._queue]


def _tick_until(warmer, condition, limit: int = 100_000) -> None:
    for _ in range(limit):
        if condition():
            return
        if not warmer.tick() and not condition():
            raise AssertionError("the warm drained without meeting the condition")
    raise AssertionError("the condition never held")


def _stepped_walk(warmer) -> bool:
    return warmer._job is not None and warmer._job.kind == "walk" and not warmer._job_fresh


def test_the_view_chain_is_prime_view_walk_and_the_view_and_walk_notify(one_step) -> None:
    jobs = _Jobs()
    warmer = level_warm.LevelWarmer()
    done = []
    notifying = warmer.start(
        jobs, [2], view_job=(2, jobs.job("view", 2)), on_job_done=lambda mip: done.append((mip, warmer.notifying))
    )
    assert notifying == {2}
    assert [(entry[1].kind, entry[2]) for entry in warmer._queue] == [("native", False), ("view", True), ("walk", True)]
    warmer.run_to_completion()
    assert [kind for kind, _mip, step in jobs.log if step == 0] == ["native", "view", "walk"]
    assert done == [(2, "view"), (2, "walk")] and warmer.notifying is None


@pytest.mark.parametrize("skip", [False, True])
def test_the_view_chain_keeps_the_pack_unless_skipped(skip, one_step) -> None:
    """PENDING_CHAIN_PACK's A arm (an empty pack_skip) keeps the pack derive
    behind the walk, and the last job notifies in the walk's place."""
    jobs = _Jobs()
    jobs.packs = True
    warmer = level_warm.LevelWarmer()
    warmer.start(jobs, [2], view_job=(2, jobs.job("view", 2)), pack_skip=(2,) if skip else ())
    expected = [("native", False), ("view", True), ("walk", True)] if skip else [
        ("native", False), ("view", True), ("walk", False), ("pack", True)]
    assert [(entry[1].kind, entry[2]) for entry in warmer._queue] == expected


def test_a_preempt_before_the_first_tick_stays_behind_the_prime(one_step) -> None:
    jobs = _Jobs()
    warmer = level_warm.LevelWarmer()
    warmer.start(jobs, [2], view_job=(2, jobs.job("view", 2)))
    grown = jobs.job("view", 2)
    assert warmer._job is None and warmer.preempt(2, grown)
    assert _kinds(warmer) == ["native", "view", "walk"] and warmer._queue[1][1] is grown


def test_a_preempted_walk_resumes_where_it_was(one_step) -> None:
    """B8: the walk goes back behind the view job with its generator, spent ms
    and stepped state, so it never restarts and its next step is not `setup`."""
    jobs = _Jobs()
    warmer = level_warm.LevelWarmer()
    warmer.start(jobs, [2], view_job=(2, jobs.job("view", 2)))
    _tick_until(warmer, lambda: _stepped_walk(warmer))
    walk, spent = warmer._job, warmer._job_spent_ms
    grown = jobs.job("view", 2)
    assert warmer.preempt(2, grown)
    assert warmer._job is None and _kinds(warmer) == ["view", "walk"]
    assert warmer._queue[0][1] is grown
    assert warmer._queue[1][1] is walk and warmer._queue[1][3] == spent and warmer._queue[1][4] is False
    _tick_until(warmer, lambda: warmer._job is None and _kinds(warmer) == ["walk"])
    assert warmer._start_next_job()
    assert warmer._job is walk and warmer._job_fresh is False and warmer._job_spent_ms == spent
    warmer.run_to_completion()
    assert [step for kind, _mip, step in jobs.log if kind == "walk"] == [0, 1, 2]


@pytest.mark.parametrize("in_flight", ["native", "view"])
def test_a_preempt_behind_the_prime_or_a_view_job_replaces_the_queued_view(in_flight, one_step) -> None:
    jobs = _Jobs()
    warmer = level_warm.LevelWarmer()
    warmer.start(jobs, [2], view_job=(2, jobs.job("view", 2)))
    _tick_until(warmer, lambda: warmer._job is not None and warmer._job.kind == in_flight and not warmer._job_fresh)
    current = warmer._job
    grown = jobs.job("view", 2)
    assert warmer.preempt(2, grown)
    assert warmer._job is current
    assert _kinds(warmer) == ["view", "walk"] and warmer._queue[0][1] is grown


def test_a_preempt_from_a_notify_queues_at_the_head_and_none_without_a_warm(one_step) -> None:
    jobs = _Jobs()
    warmer = level_warm.LevelWarmer()
    assert not warmer.preempt(2, jobs.job("view", 2)), "a preempt with no warm started queued something"
    seen = []

    def done(mip: int) -> None:
        if warmer.notifying == "view" and not seen:
            assert warmer.preempt(mip, jobs.job("view", mip))
            seen.append(_kinds(warmer))

    warmer.start(jobs, [2], view_job=(2, jobs.job("view", 2)), on_job_done=done)
    warmer.run_to_completion()
    assert seen == [["view", "walk"]]
    assert [kind for kind, _mip, step in jobs.log if step == 0] == ["native", "view", "view", "walk"]


def test_cancel_logs_the_parked_walks_spent_ms(one_step, monkeypatch) -> None:
    drops = []
    monkeypatch.setattr(perf_trace, "level_event", lambda kind, mip, ms, split=None, **_kw: drops.append((kind, mip, split)))
    jobs = _Jobs()
    warmer = level_warm.LevelWarmer()
    warmer.start(jobs, [2], view_job=(2, jobs.job("view", 2)))
    _tick_until(warmer, lambda: _stepped_walk(warmer))
    spent = warmer._job_spent_ms
    warmer.preempt(2, jobs.job("view", 2))
    warmer.cancel()
    assert drops == [("drop-walk", 2, {"spent": spent})]


# --- the viewer: real windows ----------------------------------------------------------------------


@pytest.fixture
def window(monkeypatch, one_step):
    set_render_cache_global(monkeypatch, "MAX_UNIT_SHARE", 1.0)
    win = P._window(path=UNITS_FIXTURE)
    yield win
    P._hold_warms(win)
    conftest.close_window(win)


def _cross(window) -> int:
    """Zooms onto LEVEL and lets the placeholder's re-anchor run; returns it."""
    cache = window._cache
    assert not cache.is_level_resident(LEVEL), f"level {LEVEL} already built -- vacuous"
    P._set_device_scale(window, SCALE)
    assert window.map_view.viewport_chunk_target()[0] == LEVEL
    P._grab(window)
    P._pump()
    assert window.map_view._canvas_item.pending_mip() == LEVEL
    return LEVEL


def _chain(window, mip: int) -> list[str]:
    warmer = window._level_warmer
    jobs = ([warmer._job] if warmer._job is not None and warmer._job_mip == mip else []) + [
        job for m, job, *_ in warmer._queue if m == mip
    ]
    # The prime is None on the numpy backend; its place is LevelWarmer's (tested above).
    return [job.kind for job in jobs if job.kind != "native"]


def _no_build(cache, mip: int, monkeypatch) -> list:
    """Fails any _level() build of `mip` while it is not resident; returns the builds tried."""
    real, built = cache._level, []

    def level(m):
        if m == mip and not cache.is_level_resident(m):
            built.append(m)
            raise AssertionError(f"built pending level {m}")
        return real(m)

    monkeypatch.setattr(cache, "_level", level)
    return built


def _provisional(window, mip: int) -> None:
    _tick_until(window._level_warmer, lambda: window._cache.provisional_view(mip) is not None)


def _level_keys(cache, mip: int) -> list:
    return [key for key in cache._cache if key[0] == mip]


def _count_prepares(cache, monkeypatch, unrouted: bool) -> list:
    """Counts _prepare_rect() calls; `unrouted` is the revert control, its level read bypassing B4's routing."""
    real, calls = cache._prepare_rect, []

    def prepare(mip, *args, **kwargs):
        calls.append(mip)
        if not unrouted:
            return real(mip, *args, **kwargs)
        cache._level_for_rect = lambda m, rect: cache._level(m)
        try:
            return real(mip, *args, **kwargs)
        finally:
            del cache._level_for_rect

    monkeypatch.setattr(cache, "_prepare_rect", prepare)
    return calls


@pytest.mark.gui
@pytest.mark.parametrize("revert", [False, True])
def test_the_pooled_entry_prepares_from_the_provisional_state(window, monkeypatch, revert) -> None:
    """The entry's pooled path (prepare on this thread, composite on a worker)
    builds no pending level; with _prepare_rect() unrouted it does. The tick's
    blanket handler swallows the spy's raise, so the spy's record decides."""
    cache = window._cache
    level = _cross(window)
    prepares = _count_prepares(cache, monkeypatch, unrouted=revert)
    built = _no_build(cache, level, monkeypatch)
    _provisional(window, level)
    window._level_warmer.cancel()  # the walk never lands: the entry composites at a non-resident level throughout
    entry = window._load_warmer
    assert entry.mip == level and entry._pooled(), "no pooled entry -- vacuous"
    for _ in range(500):
        if not entry.is_active:
            break
        entry.tick()
        P._pump()
    assert not entry.is_active and level in prepares and not cache.is_level_resident(level)
    assert bool(built) is revert, "the revert control did not bite" if revert else f"built pending level {built}"


@pytest.mark.gui
@pytest.mark.parametrize("repaint", [True, False])
def test_the_pending_entry_composites_before_residency_and_refine_waits_for_it(window, monkeypatch, repaint) -> None:
    set_viewer_global(monkeypatch, "PENDING_READY_REPAINT", repaint)
    cache, item = window._cache, window.map_view._canvas_item
    level = _cross(window)
    assert _chain(window, level) == ["view", "walk"]
    _no_build(cache, level, monkeypatch)
    _provisional(window, level)
    assert window._load_warmer.mip == level, "the view job's notify did not start the entry"
    updates = []
    monkeypatch.setattr(item, "update", lambda: updates.append(item.pending_mip()))
    window._maybe_refine()
    assert not updates
    window._load_warmer.run_to_completion()
    assert updates == ([level] if repaint else [])
    window._maybe_refine()
    assert len(updates) == int(repaint)
    view = P._view_chunks(window, level)
    size = cache.chunk_px
    assert cache.missing_chunks(level, view[0] * size, view[1] * size, (view[2] + 1) * size, (view[3] + 1) * size) == 0
    rng = window._pending_view_range[1]
    assert all(_inside(rng, (cx, cy, cx, cy)) for _m, cx, cy in _level_keys(cache, level)), "a chunk outside the range"
    assert not cache.is_level_resident(level) and item.pending_mip() == level, "refined before residency"
    P._grab(window)
    assert item._last_drawn_mip == level and item.pending_mip() == level, "the ready view was not drawn for real"
    P._drain(window, until=lambda: item.pending_mip() is None)
    assert cache.is_level_resident(level) and item._settled_mip == level
    assert updates == ([level, None] if repaint else [None])


def _plain_notify(self) -> None:
    """LevelWarmer._notify_job_done without `notifying`: the busy-skip's revert control."""
    if self._job_notify and self._on_job_done is not None:
        self._on_job_done(self._job_mip)


@pytest.mark.gui
@pytest.mark.parametrize("revert", [False, True])
def test_the_walks_notify_never_cancels_the_running_entry(window, monkeypatch, revert) -> None:
    if revert:
        monkeypatch.setattr(level_warm.LevelWarmer, "_notify_job_done", _plain_notify)
    cache, item = window._cache, window.map_view._canvas_item
    level = _cross(window)
    _provisional(window, level)
    entry = window._load_warmer
    assert entry.mip == level and entry.is_active
    token = entry._token
    window._level_warmer.run_to_completion()
    assert cache.is_level_resident(level)
    kept = entry._token == token and entry.mip == level
    assert kept is not revert, "the walk's notify restarted the entry" if not revert else "the revert control did not bite"
    if not revert:
        entry.run_to_completion()
        assert item.pending_mip() is None, "refine did not follow the entry's drain"


@pytest.mark.gui
def test_a_re_arm_over_a_ready_range_queues_the_entry_and_the_primes_notify_keeps_it(window) -> None:
    """A re-arm whose range is already ready gets no view job, so Stage A's
    [walk, native] chain: its entry is queued at once, and the last notify
    (the prime's, not the walk's) must not cancel it either."""
    cache = window._cache
    level = _cross(window)
    _provisional(window, level)
    window._load_warmer.cancel()
    window._last_viewport_chunk_target = None
    window._on_viewport_changed()
    assert cache.chunks_ready(level, window._pending_view_range[1]) and "view" not in _chain(window, level)
    entry = window._load_warmer
    assert entry.is_active and entry.mip == level, "a ready range's entry waited for a notify"
    token = entry._token
    window._level_warmer.run_to_completion()
    assert cache.is_level_resident(level) and entry._token == token, "a non-view notify restarted the entry"


class _AlwaysEqual:
    __hash__ = None

    def __eq__(self, other) -> bool:
        return True


@pytest.mark.gui
@pytest.mark.parametrize("revert", [False, True])
def test_an_entry_for_an_older_view_is_replaced_at_the_walks_notify(window, monkeypatch, revert) -> None:
    """A pan past the range that gets no view job (B7's skip) leaves the old
    view's entry running; the walk's notify must replace it, or nothing warms
    the new view and the placeholder waits for the stuck-watchdog."""
    if revert:  # the busy-skip ignoring which view the running entry is for
        monkeypatch.setattr(_ViewerLoadWarmMixin, "_pending_entry_view",
                            property(lambda self: _AlwaysEqual(), lambda self, value: None), raising=False)
    cache = window._cache
    level = _cross(window)
    _provisional(window, level)
    assert window._load_warmer.mip == level and window._load_warmer.is_active
    monkeypatch.setattr(cache, "view_warm_job", lambda mip, chunks: None)
    hbar = window.map_view.horizontalScrollBar()
    window.map_view.stop_viewport_poll()
    hbar.setValue(hbar.maximum() // 2)
    P._pump()
    window._on_viewport_changed()
    view = P._view_chunks(window, level)
    assert not _inside(window._pending_view_range[1], view), "the pan stayed inside the range -- vacuous"
    assert window._load_warmer.mip == level and window._load_warmer.is_active, "the old entry stopped -- vacuous"
    window._level_warmer.run_to_completion()
    assert cache.is_level_resident(level)
    window._load_warmer.run_to_completion()
    size = cache.chunk_px
    missing = cache.missing_chunks(level, view[0] * size, view[1] * size, (view[2] + 1) * size, (view[3] + 1) * size)
    assert (missing == 0) is not revert, "the revert control did not bite" if revert else f"{missing} view chunks never warmed"


def _any_mip_view_ready(self, mip, scene_rect, device_scale=0.0) -> bool:
    chunks = self.view_chunks(mip, scene_rect, device_scale)
    return self._cache.chunks_ready(mip, chunks) and self._view_missing(mip, scene_rect, device_scale) == 0


@pytest.mark.gui
@pytest.mark.parametrize("revert", [False, True])
def test_a_roll_back_onto_a_provisional_level_leaves_it_pending(window, monkeypatch, revert) -> None:
    """B3: view_ready() reads the provisional range for the pending level only.
    A roll P to P-2 and back, before any re-anchor, finds P not pending: it
    must not settle a level that is not resident."""
    if revert:
        monkeypatch.setattr(MapCanvasItem, "view_ready", _any_mip_view_ready)
    cache, item = window._cache, window.map_view._canvas_item
    level = _cross(window)
    _provisional(window, level)
    window._load_warmer.run_to_completion()
    window.map_view.stop_viewport_poll()
    P._set_device_scale(window, SCALE / 4)
    P._grab(window)
    window._placeholder_pending_timer.stop()
    assert item.pending_mip() not in (None, level), "the roll did not move the pending level -- vacuous"
    P._set_device_scale(window, SCALE)
    P._grab(window)
    settled = item._settled_mip == level
    assert settled is revert, "the revert control did not bite" if revert else "settled a non-resident level"
    if not revert:
        assert item.pending_mip() == level and not cache.is_level_resident(level)


@pytest.mark.gui
@pytest.mark.parametrize("revert", [False, True])
def test_a_re_anchor_away_evicts_and_cancels_the_entry_there(window, monkeypatch, revert) -> None:
    cache = window._cache
    level = _cross(window)
    _provisional(window, level)
    assert window._load_warmer.mip == level
    window._load_warmer.tick()
    assert _level_keys(cache, level) or window._load_warmer._in_flight, "the entry composited nothing -- vacuous"
    if revert:
        monkeypatch.setattr(window, "_leave_pending_view", lambda anchor: None)
    P._set_device_scale(window, SCALE / 4)
    # The re-anchor itself, before a pump lets the entry drain on its own timer.
    window.map_view.stop_viewport_poll()
    assert window._load_warmer.is_active and window._load_warmer.mip == level, "the entry drained -- vacuous"
    window._on_viewport_changed()
    running = window._load_warmer.is_active and window._load_warmer.mip == level
    assert revert or not running, "the old level's entry kept running"
    P._grab(window)
    P._pump()
    assert window.map_view._canvas_item.pending_mip() != level
    if window._load_warmer.mip == level:
        window._load_warmer.run_to_completion()
    P._pump()
    stale = [] if cache.is_level_resident(level) else _level_keys(cache, level)
    clean = not stale and not cache.has_provisional(level)
    assert clean is not revert, "the revert control did not bite" if revert else f"the old level kept {stale}"


@pytest.mark.gui
def test_a_pan_off_the_range_preempts_one_view_job_and_the_walk_resumes(window, monkeypatch) -> None:
    cache, item = window._cache, window.map_view._canvas_item
    warmer = window._level_warmer
    level = _cross(window)
    _tick_until(warmer, lambda: _stepped_walk(warmer))
    assert cache.provisional_view(level) is not None
    old = window._pending_view_range[1]
    walk, spent = warmer._job, warmer._job_spent_ms
    _no_build(cache, level, monkeypatch)
    hbar = window.map_view.horizontalScrollBar()
    window.map_view.stop_viewport_poll()
    hbar.setValue(hbar.maximum() // 2)
    P._pump()
    window._on_viewport_changed()
    view = P._view_chunks(window, level)
    assert not _inside(old, view), "the pan stayed inside the range -- vacuous"
    assert warmer._job is None and _kinds(warmer)[:2] == ["view", "walk"] and warmer._queue[1][1] is walk
    assert _inside(window._pending_view_range[1], view)
    queued = warmer._queue[0][1]
    preempts, real_preempt = [], warmer.preempt
    monkeypatch.setattr(warmer, "preempt", lambda mip, job: preempts.append(mip) or real_preempt(mip, job))
    window._queue_load_warm(level)  # the same crossing again: no second view job
    assert not preempts and warmer._queue[0][1] is queued
    P._grab(window)
    assert item._last_drawn_mip != level and item.pending_mip() == level, "the off-range view was not a placeholder"
    _tick_until(warmer, lambda: warmer._job is walk)
    assert warmer._job_spent_ms >= spent and cache.chunks_ready(level, view)


@pytest.mark.gui
def test_a_mutation_drops_the_state_and_its_chunks_without_building(window, monkeypatch) -> None:
    cache = window._cache
    level = _cross(window)
    _provisional(window, level)
    window._load_warmer.run_to_completion()
    assert _level_keys(cache, level), "the entry composited nothing -- vacuous"
    _no_build(cache, level, monkeypatch)
    # Any tile: the edit's cancel drops every provisional state before it patches.
    P._elevate(window, (60, 60))
    assert cache.provisional_view(level) is None and not _level_keys(cache, level)
    _provisional(window, level)  # the re-armed warm's view job, on the edited source
    window._load_warmer.run_to_completion()
    assert _level_keys(cache, level), "the re-armed entry composited nothing -- vacuous"
    window._cancel_warms()
    assert not cache.has_provisional(level) and not _level_keys(cache, level)


@pytest.mark.gui
def test_a_refused_load_entry_does_not_stall_the_queue(window) -> None:
    cache = window._cache
    level = _cross(window)
    window._level_warmer.cancel()
    window._load_warmer.cancel()
    resident = next(m for m in cache.mip_levels() if cache.is_level_resident(m))
    target = window.map_view.viewport_chunk_target_at(resident)
    from descape import margin_warm

    for key in _level_keys(cache, resident):
        cache._cache_bytes -= cache._cache.pop(key).nbytes
    chunks = margin_warm.load_warm_chunks(cache, resident, *target)
    assert chunks, "nothing to warm at the resident level -- vacuous"
    assert not cache.chunks_ready(level, (0, 0, 0, 0)), "chunk (0, 0) is ready -- the entry would not be refused"
    window._load_warm_queue = [(level, [(0, 0)]), (resident, chunks)]
    window._pump_load_warm()
    assert window._load_warmer.mip == resident


# --- Step 6's render check: the provisional frame is the settled frame ------------------------------


class _EveryConst(dict):
    """A graphic_map() drawing every const with one entry."""

    def __init__(self, entry: dict) -> None:
        super().__init__()
        self.entry = entry

    def __contains__(self, const) -> bool:
        return True

    def __getitem__(self, const):
        return self.entry

    def get(self, const, default=None):
        return self.entry


@pytest.fixture
def drawn_window(monkeypatch, one_step, tmp_path):
    """`window` under a tmp install drawing every const with one synthetic
    sprite four tiles wide (test_unit_sprites' build_sld), so the frame holds
    sprite pixels reaching across tiles."""
    from descape import asset_source, unit_sprites

    from test_unit_sprites import FILE_NAME, build_sld

    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    (graphics / f"{FILE_NAME}.sld").write_bytes(build_sld(4, canvas=4 * unit_sprites.NATIVE_TILE_W))
    entry = {"graphic_id": 1, "file_name": FILE_NAME, "angle_count": 4, "mirroring_mode": 6, "frame_count": 1}
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: _EveryConst(entry))
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    set_render_cache_global(monkeypatch, "MAX_UNIT_SHARE", 1.0)
    win = P._window(path=UNITS_FIXTURE)
    yield win
    P._hold_warms(win)
    conftest.close_window(win)
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


@pytest.mark.gui
@pytest.mark.parametrize("revert", [None, "all", "one"])
def test_the_provisional_frame_equals_the_settled_frame(drawn_window, monkeypatch, revert) -> None:
    """Step 6's render check as an assertion: the view drawn from provisional
    chunks while the level is pending equals the full level's, pixel for
    pixel. The full install keeps the provisional chunks (B5), so the
    reference evicts them and recomposites from the full level; without that
    the comparison is self-equal. Reverts: the state's sprites dropped, or one
    anchor's (the per-tile identity is test_provisional_layer.py's)."""
    import numpy as np

    window = drawn_window
    cache, item = window._cache, window.map_view._canvas_item
    level = LEVEL
    assert not cache.is_level_resident(level)
    P._set_device_scale(window, SCALE)
    centre = max(cache.units_by_tile, key=lambda tile: len(cache.units_by_tile[tile]))
    window.map_view.center_on_tile(*centre)
    P._grab(window)
    P._pump()
    assert item.pending_mip() == level
    built = _no_build(cache, level, monkeypatch)
    _provisional(window, level)
    view = cache.provisional_view(level)
    assert view.sprites.by_anchor and not _level_keys(cache, level), "no sprite in range, or chunks already in -- vacuous"
    if revert == "all":
        view.sprites.by_anchor.clear()
    elif revert == "one":
        del view.sprites.by_anchor[min(view.sprites.by_anchor, key=lambda t: abs(t[0] - centre[0]) + abs(t[1] - centre[1]))]
    view.unit_pack = None  # rebuilt lazily from the sprites as left
    window._load_warmer.run_to_completion()
    provisional = P._grab(window)
    assert item._last_drawn_mip == level and item.pending_mip() == level and not cache.is_level_resident(level)
    if window._margin_warmer.is_active and window._margin_warmer.mip == level:
        window._margin_warmer.run_to_completion()  # the ring's ready chunks (B3)
    chunks = {key: cache._cache[key].tobytes() for key in _level_keys(cache, level)}
    assert not built and not cache.is_level_resident(level)
    P._drain(window, until=lambda: item.pending_mip() is None)
    assert item._settled_mip == level
    cache._evict_mip_chunks(level)
    item.update()
    P._grab(window)
    P._drain(window)
    settled = P._grab(window)
    assert item._last_drawn_mip == level and _level_keys(cache, level)
    differ = int(np.any(provisional != settled, axis=-1).sum())
    assert (differ == 0) is (revert is None), f"{differ} px differ" if revert is None else "the revert control did not bite"
    if revert is None:  # every provisional chunk, whole, is the full level's (here the view's: no ring chunk lands)
        stale = [key for key, data in chunks.items() if cache.get_chunk(*key).tobytes() != data]
        assert not stale, f"provisional chunks differ from the full level's: {stale}"


@pytest.mark.gui
def test_the_centre_entry_is_marked_while_it_runs_and_cleared_on_drain_re_anchor_and_cancel(window) -> None:
    """TASK-674 D2a: _pending_centre_mip() names the pending level only while its centre entry runs."""
    level = _cross(window)
    _provisional(window, level)
    assert window._load_warmer.mip == level and window._pending_centre_mip() == level
    centre = window._load_warmer.owed_chunks()
    view = P._view_chunks(window, level)
    assert centre and all(_inside(view, (cx, cy, cx, cy)) for cx, cy in centre), "not the centre entry -- vacuous"
    window._load_warmer.run_to_completion()  # its drain pumps the ring entry
    assert window._pending_centre_mip() is None and window._pending_centre_running is None

    window._cancel_warms()
    assert window._pending_centre_running is None and window._pending_centre_chunks is None


@pytest.mark.gui
def test_a_re_anchor_away_clears_the_centre_mark(window) -> None:
    level = _cross(window)
    _provisional(window, level)
    assert window._pending_centre_mip() == level
    P._set_device_scale(window, SCALE / 4)
    window.map_view.stop_viewport_poll()
    window._on_viewport_changed()
    assert window._pending_centre_running != level and window._pending_centre_mip() != level
