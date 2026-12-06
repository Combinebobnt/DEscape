"""mask_queue: the off-thread layer mask loader and its byte-capped queue (TASK-031.94)."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from descape import asset_source, mask_queue
from descape.mask_queue import MISSING, PENDING, READY, MaskQueue


class _HeldExecutor:
    """Keeps each submitted job until the test runs it, so a request can be held mid-flight."""

    def __init__(self):
        self.jobs = []
        self.shut = False

    def submit(self, fn, *args):
        if self.shut:
            raise RuntimeError("cannot schedule new futures after shutdown")
        self.jobs.append((fn, args))

    def run_all(self):
        while self.jobs:
            fn, args = self.jobs.pop(0)
            fn(*args)

    def shutdown(self, wait=True, cancel_futures=False):
        self.shut, self.waited = True, wait


class _Rejecting:
    def submit(self, fn, *args):
        raise RuntimeError("rejected")

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def _mask_file(path, mode="L", seed=0):
    rng = np.random.default_rng(seed)
    if mode == "L":
        img = Image.fromarray(rng.integers(0, 256, (512, 512), dtype=np.uint8), "L")
    else:
        img = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8), "RGB")
    img.save(path)
    return path


def _queue(executors, cap=mask_queue.DEFAULT_CAP_BYTES):
    """A queue whose executors come from `executors` in turn, publishing inline."""
    made = iter(executors)
    return MaskQueue(deliver=lambda fn: fn(), cap_bytes=cap, executor_factory=lambda: next(made))


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_load_mask_matches_an_rgb_resize_and_is_read_only(tmp_path, mode):
    path = _mask_file(tmp_path / "m.png", mode)
    for size in (160, 512, 1920):
        got = mask_queue.load_mask(path, size)
        with Image.open(path) as img:
            want = np.array(img.convert("RGB").resize((size, size)))[..., 0]
        assert got.dtype == np.uint8 and got.flags.c_contiguous and not got.flags.writeable
        assert np.array_equal(got, want), size


def test_resolve_follows_resource_path_precedence(tmp_path):
    own, last = tmp_path / "ror" / "m.png", tmp_path / "base" / "m.png"
    last.parent.mkdir()
    _mask_file(last)
    assert mask_queue.resolve((own, last)) == last
    own.parent.mkdir()
    _mask_file(own)
    assert mask_queue.resolve((own, last)) == own
    assert mask_queue.resolve(()) is None
    assert mask_queue.resolve((tmp_path / "nope.png",)) is None


def test_candidates_resolve_to_the_synchronous_loaders_file(tmp_path, monkeypatch):
    masks = tmp_path / asset_source.TERRAIN_MASK_SUBPATH
    masks.mkdir(parents=True)
    _mask_file(masks / "a.png", "RGB")
    monkeypatch.setattr(asset_source, "get_install_path", lambda: tmp_path)
    asset_source._sized_terrain_mask.cache_clear()
    candidates = asset_source.terrain_mask_candidates("a.png")
    assert mask_queue.resolve(candidates) == masks / "a.png"
    executor = _HeldExecutor()
    queue = _queue([executor])
    assert queue.lookup(("a.png", 1920), candidates)[0] == PENDING
    executor.run_all()
    state, arr = queue.lookup(("a.png", 1920), candidates)
    assert state == READY and np.array_equal(arr, asset_source._sized_terrain_mask("a.png", 1920))
    assert asset_source.terrain_mask_candidates("") == ()


def test_missing_and_corrupt_files_are_terminal(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not a png")
    executor = _HeldExecutor()
    queue = _queue([executor])
    for name in ("gone.png", "bad.png"):
        key = (name, 320)
        assert queue.lookup(key, (tmp_path / name,))[0] == PENDING
        executor.run_all()
        assert queue.lookup(key, (tmp_path / name,)) == (MISSING, None)
    assert queue.counts["decodes"] == 2 and not executor.jobs


def test_one_decode_per_key_and_demand_promotes_speculation(tmp_path):
    paths = {n: (_mask_file(tmp_path / n, seed=i),) for i, n in enumerate(("a.png", "b.png", "c.png"))}
    executor = _HeldExecutor()
    queue = _queue([executor])
    woke = []
    queue.speculate([(("a.png", 160), paths["a.png"]), (("b.png", 160), paths["b.png"]), (("c.png", 160), paths["c.png"])])
    assert len(executor.jobs) == 1  # a runs; b, c queued speculatively
    for _ in range(2):
        assert queue.lookup(("c.png", 160), paths["c.png"], waiter=woke.append)[0] == PENDING
    assert [r.key[0] for r in queue._queue] == ["c.png", "b.png"]
    executor.run_all()  # a
    executor.run_all()  # c, promoted ahead of b
    assert woke == [("c.png", 160)]  # one registration per waiter, however often it asks
    executor.run_all()
    assert queue.counts["decodes"] == 3
    assert queue.lookup(("a.png", 160), paths["a.png"])[0] == READY


def test_a_rejecting_executor_retries_once_then_stays_unresolved(tmp_path, caplog):
    path = (_mask_file(tmp_path / "a.png"),)
    good = _HeldExecutor()
    queue = _queue([_Rejecting(), good])
    assert queue.lookup(("a.png", 640), path)[0] == PENDING
    good.run_all()
    assert queue.lookup(("a.png", 640), path)[0] == READY and queue.counts["retries"] == 1

    queue = _queue([_Rejecting(), _Rejecting()])
    woke = []
    with caplog.at_level("WARNING", logger="descape.mask_queue"):
        assert queue.lookup(("a.png", 640), path, waiter=woke.append)[0] == PENDING
        # Never MISSING: a valid file must not settle as an unlayered tile, and nothing resubmits.
        assert queue.lookup(("a.png", 640), path)[0] == PENDING
    # Woken once, so a parked chunk sees failed() and drops instead of waiting for good.
    assert queue.counts["failures"] == 1 and woke == [("a.png", 640)] and queue.owed() == 0
    assert sum("failed to load twice" in r.message for r in caplog.records) == 1
    assert queue.lookup(("a.png", 640), path, waiter=woke.append)[0] == PENDING and queue.owed() == 1
    queue.reset()  # the sources are rebuilt: a waiting canvas is woken to retry
    assert queue.owed() == 0 and woke == [("a.png", 640)] * 2


def test_eviction_then_a_cold_rerequest_decodes_again(tmp_path):
    paths = [(_mask_file(tmp_path / f"{i}.png", seed=i),) for i in range(3)]
    executor = _HeldExecutor()
    queue = _queue([executor], cap=2 * 320 * 320)
    for i, path in enumerate(paths):
        queue.lookup((f"{i}.png", 320), path)
        executor.run_all()
        assert queue.lookup((f"{i}.png", 320), path)[0] == READY  # consumed: no longer protected
    assert queue.ready_bytes <= queue.cap_bytes and queue.counts["evictions"] == 1
    assert queue.lookup(("0.png", 320), paths[0])[0] == PENDING
    executor.run_all()
    assert queue.lookup(("0.png", 320), paths[0])[0] == READY and queue.counts["decodes"] == 4


def test_a_completion_after_reset_is_never_published(tmp_path):
    path = (_mask_file(tmp_path / "a.png"),)
    executor = _HeldExecutor()
    queue = _queue([executor])
    woke = []
    queue.lookup(("a.png", 960), path, waiter=woke.append)
    queue.reset()  # art changed while the worker held the old request
    assert woke == [("a.png", 960)], "reset left its waiter parked for good"
    executor.run_all()
    assert len(woke) == 1 and queue.ready_bytes == 0 and queue.counts["decodes"] == 0
    assert queue.lookup(("a.png", 960), path)[0] == PENDING  # requested afresh
    executor.run_all()
    assert queue.lookup(("a.png", 960), path)[0] == READY


def test_detached_waiters_are_not_called(tmp_path):
    path = (_mask_file(tmp_path / "a.png"),)
    executor = _HeldExecutor()
    queue = _queue([executor])
    woke = []
    queue.lookup(("a.png", 160), path, waiter=woke.append)
    queue.detach(woke.append)
    executor.run_all()
    assert not woke and queue.owed() == 0


def test_pins_hold_a_working_set_over_the_cap_without_decode_cycling(tmp_path):
    side = 320
    keys = [(f"{i}.png", side) for i in range(4)]
    paths = {k: (_mask_file(tmp_path / k[0], seed=i),) for i, k in enumerate(keys)}
    executor = _HeldExecutor()
    queue = _queue([executor], cap=2 * side * side)

    def attempt(holder, needed):
        # One chunk attempt: pin what is ready, ask for the rest, as a live caller would.
        states = [queue.lookup(k, paths[k], holder=holder, waiter=lambda _k: None)[0] for k in needed]
        return all(s == READY for s in states)

    chunk, rival = ("chunk", 1), ("chunk", 2)
    # The chunk needs three masks against a two-mask cap, and a rival competes for a fourth.
    for _ in range(6):
        if attempt(chunk, keys[:3]):
            break
        attempt(rival, keys[3:])
        executor.run_all()
    else:
        pytest.fail("the chunk never got all three masks")
    assert queue.counts["decodes"] == 4  # each key once: no evict and re-decode of a pinned dependency
    assert queue.ready_bytes > queue.cap_bytes  # only the active pins exceed retention
    queue.release(chunk)
    queue.release(rival)
    assert queue.ready_bytes <= queue.cap_bytes and not queue._pinned_by


def test_speculation_waits_under_pressure_and_demand_does_not(tmp_path):
    side = 320
    paths = [(_mask_file(tmp_path / f"{i}.png", seed=i),) for i in range(3)]
    executor = _HeldExecutor()
    queue = _queue([executor], cap=side * side)
    queue.lookup(("0.png", side), paths[0], holder="h")
    executor.run_all()
    queue.lookup(("0.png", side), paths[0], holder="h")  # pinned, cap full
    queue.speculate([(("1.png", side), paths[1])])
    assert not executor.jobs and queue._running is None
    assert queue.lookup(("2.png", side), paths[2])[0] == PENDING
    executor.run_all()
    assert queue.lookup(("2.png", side), paths[2])[0] == READY
    queue.release("h")
    executor.run_all()
    # Speculation only fills free room: it never evicts a finished result to make some.
    assert queue.counts["decodes"] == 2 and [r.key[0] for r in queue._queue] == ["1.png"]
    assert queue.ready_bytes <= queue.cap_bytes


def test_the_worker_computes_and_the_gui_thread_publishes(tmp_path):
    path = (_mask_file(tmp_path / "a.png"),)
    posted, loaders, publishers = [], [], []
    real_load = mask_queue.load_mask

    def spy(p, size):
        loaders.append(threading.current_thread())
        return real_load(p, size)

    pool = ThreadPoolExecutor(max_workers=1)
    queue = MaskQueue(deliver=posted.append, executor_factory=lambda: pool)
    try:
        mask_queue.load_mask = spy
        queue.lookup(("a.png", 1920), path, waiter=lambda k: publishers.append(threading.current_thread()))
        deadline = time.monotonic() + 10
        while not posted and time.monotonic() < deadline:
            time.sleep(0.01)
        assert posted and queue.lookup(("a.png", 1920), path)[0] == PENDING  # not published until delivered
        posted.pop()()
    finally:
        mask_queue.load_mask = real_load
        pool.shutdown()
    assert loaders and loaders[0] is not threading.current_thread()
    assert publishers == [threading.current_thread()]
    assert queue.lookup(("a.png", 1920), path)[0] == READY


def test_shutdown_drops_queued_work_without_waiting(tmp_path):
    paths = [(_mask_file(tmp_path / f"{i}.png", seed=i),) for i in range(2)]
    executor = _HeldExecutor()
    queue = _queue([executor])
    queue.lookup(("0.png", 160), paths[0])
    queue.lookup(("1.png", 160), paths[1])
    queue.shutdown()
    assert executor.shut and not executor.waited and not queue._queue
    executor.run_all()  # the running job finishing late publishes nothing
    assert queue.ready_bytes == 0 and queue.lookup(("1.png", 160), paths[1])[0] == PENDING
    assert not executor.jobs  # closed: nothing new starts


def test_clear_install_caches_resets_the_installed_queue(tmp_path):
    executor = _HeldExecutor()
    queue = _queue([executor])
    mask_queue.install(queue)
    try:
        before = queue.generation
        asset_source.clear_install_caches()
        assert queue.generation == before + 1
    finally:
        mask_queue.install(None)


def test_a_rejection_retries_through_a_queued_delivery(tmp_path):
    path = (_mask_file(tmp_path / "a.png"),)
    posted, good = [], _HeldExecutor()
    made = iter([_Rejecting(), good])
    queue = MaskQueue(deliver=posted.append, executor_factory=lambda: next(made))
    assert queue.lookup(("a.png", 320), path)[0] == PENDING
    while posted or good.jobs:
        if posted:
            posted.pop(0)()  # runs after the except block that scheduled it has unwound
        good.run_all()
    assert queue.lookup(("a.png", 320), path)[0] == READY and queue.counts["retries"] == 1


def test_a_lookup_between_reset_and_the_stale_result_is_served(tmp_path):
    path = (_mask_file(tmp_path / "a.png"),)
    executor = _HeldExecutor()
    queue = _queue([executor])
    woke = []
    queue.lookup(("a.png", 160), path)
    queue.reset()
    assert queue.lookup(("a.png", 160), path, waiter=woke.append)[0] == PENDING
    executor.run_all()  # the stale run, then the fresh one it frees the slot for
    assert woke == [("a.png", 160)] and queue.lookup(("a.png", 160), path)[0] == READY
    assert queue.counts["decodes"] == 1


def test_a_demand_joining_a_running_speculation_is_protected(tmp_path):
    side = 160
    spec, other = (_mask_file(tmp_path / "s.png"),), (_mask_file(tmp_path / "d.png", seed=1),)
    executor = _HeldExecutor()
    queue = _queue([executor], cap=side * side)
    queue.speculate([(("s.png", side), spec)])
    queue.lookup(("d.png", side), other)
    assert queue.lookup(("s.png", side), spec)[0] == PENDING  # joins the running request
    executor.run_all()
    assert queue.counts["evictions"] == 0
    assert queue.lookup(("s.png", side), spec)[0] == READY and queue.lookup(("d.png", side), other)[0] == READY


def test_a_worker_exception_retries_once(tmp_path, monkeypatch):
    path = (_mask_file(tmp_path / "a.png"),)
    real, calls = mask_queue.load_mask, []

    def flaky(p, size):
        calls.append(size)
        if len(calls) == 1:
            raise MemoryError("transient")
        return real(p, size)

    monkeypatch.setattr(mask_queue, "load_mask", flaky)
    executor = _HeldExecutor()
    queue = _queue([executor, _HeldExecutor()])
    queue.lookup(("a.png", 160), path)
    executor.run_all()
    queue._executor.run_all()
    assert queue.lookup(("a.png", 160), path)[0] == READY and queue.counts["retries"] == 1


def test_a_raising_waiter_does_not_strand_the_rest(tmp_path):
    paths = [(_mask_file(tmp_path / f"{i}.png", seed=i),) for i in range(2)]
    executor = _HeldExecutor()
    queue = _queue([executor])
    woke = []

    def bad(_key):
        raise ValueError("consumer bug")

    queue.lookup(("0.png", 160), paths[0], waiter=bad)
    queue.lookup(("0.png", 160), paths[0], waiter=woke.append)
    queue.lookup(("1.png", 160), paths[1], waiter=woke.append)
    executor.run_all()
    assert woke == [("0.png", 160), ("1.png", 160)]


def test_candidates_follow_a_multi_root_stack(tmp_path, monkeypatch):
    from descape import game_dataset

    ror, base = tmp_path / "ror", tmp_path / "base"

    class _Stack:
        def roots(self, install):
            return (ror, base)

    monkeypatch.setattr(asset_source, "get_install_path", lambda: tmp_path)
    monkeypatch.setattr(game_dataset, "_stack", _Stack())
    for root in (base, ror):
        (root / asset_source.TERRAIN_MASK_SUBPATH).mkdir(parents=True)
        _mask_file(root / asset_source.TERRAIN_MASK_SUBPATH / "a.png")
        sub = f"{asset_source.TERRAIN_MASK_SUBPATH}/a.png"
        assert mask_queue.resolve(asset_source.terrain_mask_candidates("a.png")) == game_dataset.resource_path(sub)
    assert mask_queue.resolve(asset_source.terrain_mask_candidates("a.png")) == ror / asset_source.TERRAIN_MASK_SUBPATH / "a.png"


def test_install_hooks_reset_and_stop_the_queue_and_a_tables_switch_keeps_it(tmp_path):
    from descape import game_dataset

    executor = _HeldExecutor()
    queue = _queue([executor])
    mask_queue.install(queue)
    try:
        asset_source.clear_install_caches(game_dataset.DATA_MOD_SWITCH)
        assert queue.generation == 0
        asset_source.shutdown_prefetch_pool()
        assert queue._closed
    finally:
        mask_queue.install(None)
