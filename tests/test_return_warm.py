"""Return entries (TASK-031.104 R1): a load warm dropped at a level below the
anchor's coarser neighbour is stashed, and resumes before the reach once every
other warm is idle, cut to the uncached chunks of the level's landing view and
to the chunk LRU's room. The windows are test_reach_warm's settled Stepped
window at level 2 (scale 1.98) or 3 (3.96) of the fixture's -2..3 ladder.
"""

from __future__ import annotations

import pytest
from test_native_composite import native_backend, native_kernel  # noqa: F401 -- fixtures
from test_placeholder_paint import _drain
from test_reach_warm import _evict, _range, _settled

from descape import level_warm, perf_trace, viewer_load_warm
from testkit.viewer_family import set_viewer_global

import conftest

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("native_backend")]


@pytest.fixture(autouse=True)
def _r1_only(monkeypatch):
    # The R1 tests pin exact start lists; the TASK-031.111 tests below turn the landing extension on.
    set_viewer_global(monkeypatch, "RETURN_LANDING", False)


def _idle(scale: float = 1.98):
    window = _settled(anchor="centre", at=(0.5, 0.5), scale=scale)
    _drain(window)
    for mip in (0, -1, -2):
        # A level the roll passed through on the way in is resident; get_chunk() builds it.
        window._cache.get_chunk(mip, 0, 0)
        assert window._cache.is_level_resident(mip)
    assert window._return_warm == {} and window._return_running is None
    return window


def _cold(window, mip: int, *, outside: bool = False) -> list[tuple[int, int]]:
    """Uncached chunks at `mip` inside its landing view (or wholly outside it), evicted here."""
    view = window.map_view
    rng = view.viewport_reach_target(mip)
    assert rng is not None, f"vacuous: level {mip} has no landing view"
    if outside:
        cx1 = rng[2] + 3
        chunks = [(cx1, cy) for cy in range(rng[1], rng[3] + 1)]
    else:
        chunks = _range(rng)[:6]
    _evict(window._cache, mip, chunks)
    assert not any(window._cache.has_chunk(mip, *chunk) for chunk in chunks)
    return chunks


def _cached(window, mip: int, n: int) -> list[tuple[int, int]]:
    """The last `n` chunks of `mip`'s landing view, cached here."""
    chunks = _range(window.map_view.viewport_reach_target(mip))[-n:]
    for chunk in chunks:
        window._cache.get_chunk(mip, *chunk)
    return chunks


def _busy(window, mip: int, chunks) -> None:
    window._load_warmer.start(window._cache, mip, chunks)
    assert window._load_warmer.is_active and window._load_warmer.mip == mip, "vacuous: the entry did not start"


def _events(monkeypatch) -> list:
    events: list = []
    monkeypatch.setattr(perf_trace, "level_event", lambda kind, mip, ms, tiles=None, **k: events.append((kind, mip, tiles)))
    return events


def _hold_returns(window, monkeypatch) -> None:
    monkeypatch.setattr(window, "_start_return", lambda: None)


def _spy_starts(window, monkeypatch) -> list:
    starts = []
    real = window._load_warmer.start

    def spy(cache, mip, chunks, *, on_drained=None, **kwargs):
        kind = "return" if on_drained == window._on_return_drained else "reach" if on_drained == window._on_reach_drained else "load"
        starts.append((kind, mip, list(chunks)))
        return real(cache, mip, chunks, on_drained=on_drained, **kwargs)

    monkeypatch.setattr(window._load_warmer, "start", spy)
    return starts


# --- T1: a pending level's cancel ----------------------------------------------------------------------


def test_a_pending_cancel_stashes_a_return_levels_owed_chunks(monkeypatch) -> None:
    window = _idle()
    try:
        _hold_returns(window, monkeypatch)
        events = _events(monkeypatch)
        chunks = _cold(window, 0)
        _busy(window, 0, chunks)
        owed = window._load_warmer.owed_chunks()
        window._queue_pending_load_warm(2)
        assert window._return_warm == {0: owed}
        assert ("return-stash", 0, len(owed)) in events
    finally:
        conftest.close_window(window)


def test_a_pending_cancel_requeues_a_neighbour_and_never_stashes_one(monkeypatch) -> None:
    window = _idle()
    try:
        _hold_returns(window, monkeypatch)
        assert window._warm_set == [1, 3]
        _busy(window, 1, [(0, 0)])
        window._queue_pending_load_warm(2)
        assert window._return_warm == {}
        # Out of the warm set, level 1 is still the anchor's coarser neighbour, whatever level is pending.
        monkeypatch.setattr(window, "_warm_set", [])
        _busy(window, 1, [(0, 0)])
        window._queue_pending_load_warm(3)
        assert window._return_warm == {}
    finally:
        conftest.close_window(window)


# --- T2: a re-anchor's queue reset ---------------------------------------------------------------------


def test_a_re_anchor_stashes_a_dropped_return_level_entry_only(monkeypatch) -> None:
    window = _idle()
    try:
        _hold_returns(window, monkeypatch)
        monkeypatch.setattr(window, "_pump_load_warm", lambda: None)
        zero, one, three = [(0, 0), (1, 0)], [(2, 0)], [(3, 0)]
        window._load_warm_queue = [(0, zero), (1, one), (3, three)]
        window._start_level_warm()
        assert window._return_warm == {0: zero}
    finally:
        conftest.close_window(window)


def test_a_re_anchor_never_stashes_a_level_that_is_not_resident(monkeypatch) -> None:
    # A pending level's provisional entries (TASK-031.108) die with its state: no stash could start.
    window = _idle()
    try:
        _hold_returns(window, monkeypatch)
        monkeypatch.setattr(window, "_pump_load_warm", lambda: None)
        real = window._cache.is_level_resident
        monkeypatch.setattr(window._cache, "is_level_resident", lambda mip: mip != 0 and real(mip))
        events = _events(monkeypatch)
        zero, below = [(0, 0), (1, 0)], [(2, 0)]
        window._load_warm_queue = [(0, zero), (-1, below)]
        window._start_level_warm()
        assert window._return_warm == {-1: below}
        assert not [e for e in events if e[0] == "return-stash" and e[1] == 0]
    finally:
        conftest.close_window(window)


# --- T3: the resume ------------------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.98, 3.96])
def test_the_nearest_return_level_starts_before_the_reach_cut_to_its_landing_view(monkeypatch, scale) -> None:
    window = _idle(scale)
    try:
        anchor = window.map_view.viewport_chunk_target()[0]
        assert window._is_return_level(0) and window._is_return_level(-1)
        window._queue_reach()
        _drain(window, until=lambda: not window._load_warmer.is_active)
        window._load_warmer.cancel()
        window._reach_running = None
        window._reach_queue = list(window._reach_keys)
        assert window._reach_queue, "vacuous: no reach armed"
        inside, outside = _cold(window, 0), _cold(window, 0, outside=True)
        cached = _cached(window, 0, 1)
        window._return_warm = {0: [*outside, cached[0], *inside], -1: _cold(window, -1)}
        starts = _spy_starts(window, monkeypatch)
        window._pump_load_warm()
        assert starts[0] == ("return", 0, inside), f"anchor {anchor}"
        assert window._return_running == 0 and window._reach_running is None
        assert list(window._return_warm) == [-1]
    finally:
        conftest.close_window(window)


def test_a_cached_or_panned_away_stash_is_dropped_and_the_reach_starts(monkeypatch) -> None:
    window = _idle()
    try:
        window._queue_reach()
        _drain(window, until=lambda: not window._load_warmer.is_active)
        window._reach_queue = list(window._reach_keys)
        window._reach_running = None
        assert window._reach_queue, "vacuous: no reach armed"
        for mip, rng in window._reach_queue:
            _evict(window._cache, mip, _range(rng))
        cached = _cached(window, 0, 3)
        window._return_warm = {0: cached[:3], -1: _cold(window, -1, outside=True)}
        starts = _spy_starts(window, monkeypatch)
        window._pump_load_warm()
        assert window._return_warm == {} and window._return_running is None
        assert starts and starts[0][0] == "reach"
    finally:
        conftest.close_window(window)


# --- T4: the gate and the wake-ups ---------------------------------------------------------------------


def test_a_pending_level_or_a_busy_level_or_margin_warmer_holds_a_return_entry(monkeypatch) -> None:
    window = _idle()
    try:
        cache = window._cache
        window.set_reach_warm_allowed(False)
        chunks = _cold(window, 0)
        window._return_warm = {0: list(chunks)}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(window, "_pending_level", lambda: 2)
            window._pump_load_warm()
            assert window._return_running is None and 0 in window._return_warm
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(level_warm.LevelWarmer, "is_active", property(lambda self: True))
            window._pump_load_warm()
            assert window._return_running is None
        assert window._reach_queue == [], "vacuous: a queued reach would pump without the return wake-up"
        window._on_level_drained()
        assert window._return_running == 0, "the level warmer's drain did not start it"

        window._load_warmer.cancel()
        window._return_running = None
        window._return_warm = {0: list(chunks)}
        ring = _cold(window, 2)
        window._margin_warmer.start(cache, 2, ring, on_drained=window._on_margin_drained)
        assert window._margin_warmer.is_active
        window._pump_load_warm()
        assert window._return_running is None
        window._margin_warmer.run_to_completion()
        assert window._return_running == 0, "the margin warmer's drain did not start it"
    finally:
        conftest.close_window(window)


# --- T5: preempt and drain -----------------------------------------------------------------------------


def _running_return(window):
    window._return_warm = {0: _cold(window, 0)}
    window._pump_load_warm()
    assert window._return_running == 0, "vacuous: no return entry started"


def test_a_neighbour_entry_preempts_a_running_return_entry_back_into_the_stash(monkeypatch) -> None:
    window = _idle()
    try:
        _running_return(window)
        owed = window._load_warmer.owed_chunks()
        cache = window._cache
        _evict(cache, 1, [(k[1], k[2]) for k in list(cache._cache) if k[0] == 1])
        window._queue_load_warm(1)
        assert window._load_warmer.mip == 1 and window._return_running is None
        assert window._return_warm == {0: owed}
    finally:
        conftest.close_window(window)


def test_a_pending_cancel_restashes_a_running_return_entry(monkeypatch) -> None:
    window = _idle()
    try:
        _running_return(window)
        owed = window._load_warmer.owed_chunks()
        _hold_returns(window, monkeypatch)
        window._queue_pending_load_warm(2)
        assert window._return_running is None and window._return_warm == {0: owed}
    finally:
        conftest.close_window(window)


def test_a_drained_return_entry_clears_its_running_mark() -> None:
    window = _idle()
    try:
        _running_return(window)
        chunks = window._load_warmer.owed_chunks()
        window._load_warmer.run_to_completion()
        assert window._return_running is None
        assert all(window._cache.has_chunk(0, *chunk) for chunk in chunks)
        assert window._return_spent > 0
    finally:
        conftest.close_window(window)


# --- T6: lifetime and budget ---------------------------------------------------------------------------


def test_the_anchor_and_its_neighbours_leave_the_stash_and_cancel_warms_clears_it(monkeypatch) -> None:
    window = _idle()
    try:
        _hold_returns(window, monkeypatch)
        window._return_warm = {mip: [(0, 0)] for mip in (-1, 0, 1, 2, 3)}
        window._start_level_warm()
        assert sorted(window._return_warm) == [-1, 0]
        window._return_running, window._return_spent = 0, 5
        window._cancel_warms()
        assert (window._return_warm, window._return_running, window._return_spent) == ({}, None, 0)
    finally:
        conftest.close_window(window)


def test_a_non_resident_or_over_budget_return_level_is_dropped(monkeypatch) -> None:
    window = _idle()
    try:
        cache = window._cache
        zero, minus = _cold(window, 0), _cold(window, -1)
        real_resident = cache.is_level_resident
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cache, "is_level_resident", lambda mip: mip != 0 and real_resident(mip))
            window._return_warm = {0: zero, -1: minus}
            window._pump_load_warm()
            assert window._return_running == -1 and window._return_warm == {}
        window._load_warmer.cancel()
        window._return_running, window._return_spent = None, 0

        view = window.map_view.viewport_chunk_target()
        used = window._patch_footprint(view[0], *view[1:]) + window._coarser_patch_footprint(view[0])
        monkeypatch.setattr(window, "_chunk_budget", lambda: used)
        window._return_warm = {0: zero}
        window._pump_load_warm()
        assert window._return_running is None and window._return_warm == {}
    finally:
        conftest.close_window(window)


def test_the_reach_budget_counts_a_return_entrys_footprint(monkeypatch) -> None:
    window = _idle()
    try:
        budget = {"n": 0}
        monkeypatch.setattr(window, "_chunk_budget", lambda: budget["n"])
        for n in range(4000):
            budget["n"] = n
            if window._reach_entries():
                break
        else:
            pytest.fail("vacuous: the reach never fit")
        fitted = window._reach_entries()
        window._return_spent = 1
        assert len(window._reach_entries()) < len(fitted), "the D5 sum ignored the return footprint"
    finally:
        conftest.close_window(window)


def _corners(window, mip: int) -> list[tuple[int, int]]:
    """Two far chunks of `mip`'s grid, evicted here."""
    cache = window._cache
    w, h = cache.canvas_dims(mip)
    chunks = [(0, 0), ((w - 1) // cache.chunk_px, (h - 1) // cache.chunk_px)]
    _evict(cache, mip, chunks)
    return chunks


def test_the_coarsest_level_keeps_every_uncached_chunk_and_adds_no_footprint() -> None:
    window = _idle()
    try:
        coarsest = window._cache.mip_levels()[0]
        assert window.map_view.viewport_reach_target(coarsest) is None, "vacuous: the coarsest level has a landing view"
        chunks = _corners(window, coarsest)
        window._return_warm = {coarsest: list(chunks)}
        window._pump_load_warm()
        assert window._return_running == coarsest and window._load_warmer.owed_chunks() == chunks
        assert window._return_spent == 0
    finally:
        conftest.close_window(window)


def test_return_footprints_add_up_since_the_re_anchor() -> None:
    window = _idle()
    try:
        _running_return(window)
        first = window._return_spent
        window._load_warmer.run_to_completion()
        window._return_warm = {-1: _cold(window, -1)}
        window._pump_load_warm()
        assert window._return_running == -1 and window._return_spent > first > 0
    finally:
        conftest.close_window(window)


def test_a_return_start_re_arms_the_reach_with_its_footprint(monkeypatch) -> None:
    window = _idle()
    try:
        budget = {"n": 0}
        monkeypatch.setattr(window, "_chunk_budget", lambda: budget["n"])
        for n in range(4000):
            budget["n"] = n
            if len(window._reach_entries()) == 2:
                break
        else:
            pytest.fail("vacuous: the reach never fit whole")
        fitted = window._reach_entries()
        window._reach_queue, window._reach_keys = list(fitted), tuple(fitted)
        _running_return(window)
        assert len(window._reach_queue) < len(fitted) and window._reach_keys == tuple(window._reach_queue)
    finally:
        conftest.close_window(window)


def test_a_re_anchor_or_a_ring_preempts_a_running_return_entry(monkeypatch) -> None:
    window = _idle()
    try:
        held = {"on": False}
        real = window._start_return
        monkeypatch.setattr(window, "_start_return", lambda: None if held["on"] else real())
        _running_return(window)
        owed = window._load_warmer.owed_chunks()
        held["on"] = True
        window._start_level_warm()
        assert window._return_running is None and window._return_warm == {0: owed}

        held["on"] = False
        window._level_warmer.cancel()
        window._load_warm_queue = []
        window._pump_load_warm()
        assert window._return_running == 0, "vacuous: no return entry restarted"
        target = window.map_view.viewport_chunk_target()
        _evict(window._cache, target[0], [(cx, cy) for cx in range(target[1] - 1, target[3] + 2)
                                          for cy in range(target[2] - 1, target[4] + 2)])
        window._last_viewport_chunk_target = target
        held["on"] = True
        window._on_viewport_changed()
        assert window._margin_warmer.is_active, "vacuous: no ring started"
        assert window._return_running is None and 0 in window._return_warm
    finally:
        conftest.close_window(window)


def test_a_preempted_entry_at_a_level_no_longer_returned_to_is_not_restashed(monkeypatch) -> None:
    window = _idle()
    try:
        _running_return(window)
        view = window.map_view.viewport_chunk_target()
        monkeypatch.setattr(window.map_view, "viewport_chunk_target", lambda: (1, *view[1:]))
        window._preempt_return()
        assert window._return_running is None and window._return_warm == {}
    finally:
        conftest.close_window(window)


def test_a_stash_that_adds_nothing_is_not_counted(monkeypatch) -> None:
    window = _idle()
    try:
        events = _events(monkeypatch)
        before = viewer_load_warm.return_stashes
        window._stash_return(0, [(0, 0), (1, 0)])
        window._stash_return(0, [(1, 0), (0, 0)])
        window._stash_return(0, [(2, 0), (1, 0)])
        assert viewer_load_warm.return_stashes == before + 2
        assert [e for e in events if e[0] == "return-stash"] == [("return-stash", 0, 2), ("return-stash", 0, 1)]
        assert window._return_warm == {0: [(0, 0), (1, 0), (2, 0)]}
    finally:
        conftest.close_window(window)


# --- T7: the switch ------------------------------------------------------------------------------------


def test_return_warm_off_stashes_nothing(monkeypatch) -> None:
    set_viewer_global(monkeypatch, "RETURN_WARM", False)
    window = _idle()
    try:
        _hold_returns(window, monkeypatch)
        before = viewer_load_warm.return_stashes
        _busy(window, 0, _cold(window, 0))
        window._queue_pending_load_warm(2)
        window._load_warm_queue = [(0, [(0, 0)])]
        monkeypatch.setattr(window, "_pump_load_warm", lambda: None)
        window._start_level_warm()
        assert window._return_warm == {} and viewer_load_warm.return_stashes == before
    finally:
        conftest.close_window(window)


# --- T8: the landing extension (TASK-031.111 L1) -------------------------------------------------------


def _landing_setup(window):
    """A level 0 stash of its landing view's first chunks, plus its last three evicted: (stash, rng, extension)."""
    rng = window.map_view.viewport_reach_target(0)
    stash = _cold(window, 0)
    tail = _range(rng)[-3:]
    _evict(window._cache, 0, tail)
    added = [chunk for chunk in window._reach_chunks(0, rng) if chunk not in set(stash)]
    assert set(tail) <= set(added), "vacuous: the evicted tail is not in the extension"
    return stash, rng, added


def _box_footprint(window, mip: int, chunks) -> int:
    xs, ys = [cx for cx, _cy in chunks], [cy for _cx, cy in chunks]
    return window._patch_footprint(mip, min(xs), min(ys), max(xs), max(ys))


def test_a_return_entry_extends_its_stash_to_its_landing_view(monkeypatch) -> None:
    set_viewer_global(monkeypatch, "RETURN_LANDING", True)
    window = _idle()
    try:
        stash, rng, added = _landing_setup(window)
        before = viewer_load_warm.return_landing_chunks
        window._return_warm = {0: list(stash)}
        starts = _spy_starts(window, monkeypatch)
        window._pump_load_warm()
        assert starts[0] == ("return", 0, stash + added)
        assert set(added) <= set(_range(rng)), "the extension left the landing view"
        assert viewer_load_warm.return_landing_chunks == before + len(added)
        assert window._return_spent == _box_footprint(window, 0, stash + added)
    finally:
        conftest.close_window(window)


def test_landing_off_starts_the_cut_stash_alone(monkeypatch) -> None:
    window = _idle()
    try:
        stash, _rng, _added = _landing_setup(window)
        before = viewer_load_warm.return_landing_chunks
        window._return_warm = {0: list(stash)}
        starts = _spy_starts(window, monkeypatch)
        window._pump_load_warm()
        assert starts[0] == ("return", 0, stash)
        assert viewer_load_warm.return_landing_chunks == before
    finally:
        conftest.close_window(window)


def test_an_extension_over_budget_falls_back_to_the_stash_then_drops(monkeypatch) -> None:
    set_viewer_global(monkeypatch, "RETURN_LANDING", True)
    window = _idle()
    try:
        stash, _rng, added = _landing_setup(window)
        alone, whole = _box_footprint(window, 0, stash), _box_footprint(window, 0, stash + added)
        assert whole > alone, "vacuous: the extension does not grow the footprint"
        view = window.map_view.viewport_chunk_target()
        used = window._patch_footprint(view[0], *view[1:]) + window._coarser_patch_footprint(view[0])
        budget = {"n": used + whole - 1}
        monkeypatch.setattr(window, "_chunk_budget", lambda: budget["n"])
        before = viewer_load_warm.return_landing_chunks
        window._return_warm = {0: list(stash)}
        starts = _spy_starts(window, monkeypatch)
        window._pump_load_warm()
        assert starts[0] == ("return", 0, stash) and window._return_spent == alone
        assert viewer_load_warm.return_landing_chunks == before

        window._load_warmer.cancel()
        window._return_running, window._return_spent = None, 0
        budget["n"] = used + alone - 1
        minus = _cold(window, -1)
        assert _box_footprint(window, -1, minus) < alone, "vacuous: level -1 would not fit either"
        window._return_warm = {0: list(stash), -1: minus}
        window._pump_load_warm()
        assert window._return_running == -1 and window._return_warm == {}
    finally:
        conftest.close_window(window)


def test_an_empty_cut_is_dropped_whatever_its_landing_view_owes(monkeypatch) -> None:
    set_viewer_global(monkeypatch, "RETURN_LANDING", True)
    window = _idle()
    try:
        _landing_setup(window)
        cached = _cached(window, 0, 2)
        window._return_warm = {0: cached}
        window._pump_load_warm()
        assert window._return_running is None and window._return_warm == {}
    finally:
        conftest.close_window(window)


def test_the_coarsest_level_gets_no_landing_extension(monkeypatch) -> None:
    set_viewer_global(monkeypatch, "RETURN_LANDING", True)
    window = _idle()
    try:
        coarsest = window._cache.mip_levels()[0]
        chunks = _corners(window, coarsest)
        before = viewer_load_warm.return_landing_chunks
        window._return_warm = {coarsest: list(chunks)}
        window._pump_load_warm()
        assert window._return_running == coarsest and window._load_warmer.owed_chunks() == chunks
        assert viewer_load_warm.return_landing_chunks == before
    finally:
        conftest.close_window(window)


def test_a_preempted_extended_entry_restarts_with_each_chunk_once(monkeypatch) -> None:
    set_viewer_global(monkeypatch, "RETURN_LANDING", True)
    window = _idle()
    try:
        stash, _rng, added = _landing_setup(window)
        window._return_warm = {0: list(stash)}
        window._pump_load_warm()
        owed = window._load_warmer.owed_chunks()
        assert set(added) <= set(owed), "vacuous: the extension did not start"
        window._preempt_return()
        assert window._return_warm == {0: owed}
        starts = _spy_starts(window, monkeypatch)
        window._start_return()
        restarted = starts[0][2]
        assert len(restarted) == len(set(restarted)) and set(restarted) == set(owed)
    finally:
        conftest.close_window(window)

