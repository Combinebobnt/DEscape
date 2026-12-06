"""Terrain layer masks loaded off the GUI thread (TASK-031.94).

A layer mask is a 512 px file resized up to its texture's side, 1920 px at
the finest level: 10-16 ms of decode and resize. asset_source's synchronous
terrain_mask_at() stays the reference (captures, batch, tests); this module
is the interactive viewer's route to the same bytes. A request snapshots the
file's candidate paths and size on the GUI thread; one worker resolves,
opens and resizes it; the result is published back through `deliver` (a
queued GUI call in the app) and kept in a byte-capped LRU. A lookup that
finds no result yet returns PENDING, never waits.

No Qt here: the viewer passes `deliver`, tests pass an inline one.
"""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

log = logging.getLogger(__name__)

# 26 masks x the default ladder's six texture sides (160..1920) is 168.2 MiB raw; retention, not an allocation.
DEFAULT_CAP_BYTES = 192 * 2**20

READY, MISSING, PENDING = "ready", "missing", "pending"
# Published demand results kept from eviction until looked up; past this many the oldest loses it (an abandoned consumer).
FRESH_LIMIT = 8

Key = tuple[str, int]  # (mask name, texture side)


class MaskPending(Exception):
    """A live caller's mask is still loading: the enclosing attempt defers, installing nothing."""

    def __init__(self, key: Key):
        super().__init__(key)
        self.key = key


# The viewer's queue, None until it installs one; asset_source's cache clear resets it, its pool shutdown stops it.
_installed: MaskQueue | None = None
# (queue, holder, waiter) while an interactive viewer operation runs (live()); per thread and context.
_live: ContextVar[tuple | None] = ContextVar("descape_live_masks", default=None)


def install(queue: MaskQueue | None) -> None:
    global _installed
    _installed = queue


def installed() -> MaskQueue | None:
    return _installed


@contextmanager
def live(holder: Hashable = None, waiter: Callable[[Key], None] | None = None):
    """Scopes asset_source.terrain_mask_at() to the installed queue for one
    interactive viewer operation (a paint block, a warm chunk, an edit
    slice): a mask not loaded yet raises MaskPending instead of loading on
    this thread. Ready masks stay pinned to `holder` until
    installed().release(holder); `waiter(key)` runs on publication. Without
    a queue installed nothing changes. Captures, batch and tests stay
    outside it, so they keep the synchronous load. Worker threads start
    with an empty context, so a kernel never sees it."""
    queue = _installed
    if queue is None:
        yield
        return
    token = _live.set((queue, holder, waiter))
    try:
        yield
    finally:
        _live.reset(token)


def live_lookup(key: Key, candidates: Callable[[], Sequence[Path]]):
    """(False, None) outside live(): the caller loads synchronously. Inside,
    (True, array or None for no file), or raises MaskPending."""
    scope = _live.get()
    if scope is None:
        return False, None
    queue, holder, waiter = scope
    state, mask = queue.lookup(key, candidates, holder, waiter)
    if state == PENDING:
        raise MaskPending(key)
    return True, mask


def resolve(candidates: Sequence[Path]) -> Path | None:
    """game_dataset.resource_path_in()'s precedence over a snapshot of its
    root chain: the first own root's copy that exists, else the last root's
    path, if it is a file."""
    if not candidates:
        return None
    *own, last = candidates
    for path in own:
        if path.exists():
            return path if path.is_file() else None
    return last if last.is_file() else None


def load_mask(path: Path | None, size: int):
    """The file's red channel resized to (size, size), a read-only contiguous
    uint8 array, or None for no file or an unreadable one. The files mix L
    and RGB modes, so they go through RGB first; only the red band is
    resized, byte-identical to resizing RGB (TASK-031.26)."""
    if path is None:
        return None
    import numpy as np
    from PIL import Image

    try:
        with Image.open(path) as img:
            red = img.convert("RGB").getchannel("R")
            if red.size != (size, size):
                red = red.resize((size, size))
            arr = np.ascontiguousarray(np.array(red))
    except (OSError, ValueError):
        return None
    arr.flags.writeable = False
    return arr


class _Request:
    __slots__ = ("attempts", "candidates", "demand", "generation", "key")

    def __init__(self, key: Key, candidates: tuple[Path, ...], demand: bool):
        self.key, self.candidates, self.demand, self.attempts = key, candidates, demand, 0
        self.generation = -1  # set at submission


class MaskQueue:
    """One worker, a demand-first request queue and a byte-capped result LRU.

    Every method runs on the GUI thread; the worker only computes and hands
    its result to `deliver`. At most one request runs, so at most one result
    awaits publication, and a queued request is cancelled by dropping it.

    Results are pinned by holder (a chunk attempt's hashable token) from the
    lookup that returned them until release(holder): a chunk that needs
    several masks keeps the ones it has while it waits for the rest, so
    competing work cannot evict and re-decode them. Eviction takes only
    unpinned, consumed results. A demand result nobody has looked up since
    publication is protected until a lookup takes it; past FRESH_LIMIT such
    results the oldest loses that protection (an abandoned consumer).
    """

    def __init__(self, deliver: Callable[[Callable[[], None]], None], cap_bytes: int = DEFAULT_CAP_BYTES,
                 executor_factory: Callable[[], object] | None = None):
        self._deliver = deliver
        self.cap_bytes = cap_bytes
        self._executor_factory = executor_factory or (
            lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="mask-load"))
        self._executor = None
        self.generation = 0
        self._ready: OrderedDict[Key, object] = OrderedDict()
        self.ready_bytes = 0
        self._missing: set[Key] = set()
        self._failed: set[Key] = set()
        self._queue: deque[_Request] = deque()
        self._running: _Request | None = None
        self._waiters: dict[Key, list[Callable[[Key], None]]] = {}
        self._pins: dict[Hashable, set[Key]] = {}
        self._pinned_by: dict[Key, set[Hashable]] = {}
        self._fresh: OrderedDict[Key, None] = OrderedDict()
        self._closed = False
        self._warned = False
        self.counts = {"decodes": 0, "evictions": 0, "retries": 0, "failures": 0}

    # -- lookups ------------------------------------------------------------

    def lookup(self, key: Key, candidates: Sequence[Path] | Callable[[], Sequence[Path]], holder: Hashable = None,
               waiter: Callable[[Key], None] | None = None):
        """(READY, array), (MISSING, None) or (PENDING, None) for a demand.
        READY pins the result to `holder`. PENDING queues the request (or
        promotes a queued speculative one) and registers `waiter`, called
        with the key on publication, in the same step, so a completion
        between the check and the registration cannot be missed.
        `candidates` may be a callable, run only when a request is queued."""
        if key in self._ready:
            self._ready.move_to_end(key)
            self._fresh.pop(key, None)
            if holder is not None:
                self._pins.setdefault(holder, set()).add(key)
                self._pinned_by.setdefault(key, set()).add(holder)
            return READY, self._ready[key]
        if key in self._missing:
            return MISSING, None
        if waiter is not None:
            waiters = self._waiters.setdefault(key, [])
            if waiter not in waiters:  # a consumer retrying each tick is still woken once
                waiters.append(waiter)
        if key not in self._failed:
            self._enqueue(key, candidates, demand=True)
        return PENDING, None

    def speculate(self, requests: Sequence[tuple[Key, Sequence[Path] | Callable[[], Sequence[Path]]]]) -> int:
        """Queues each key not ready, missing, failed or already queued,
        behind every demand, in the given order (anchor size first). Returns
        how many it queued. Speculative work does not start while the ready
        bytes plus its size would pass the cap. A callable `candidates` runs
        only for a key it queues: the viewer offers its seed on every prefetch."""
        known = {r.key for r in self._queue}
        if self._running is not None and self._running.generation == self.generation:
            known.add(self._running.key)
        queued = 0
        for key, candidates in requests:
            if key in self._ready or key in self._missing or key in self._failed or key in known:
                continue
            self._queue.append(_Request(key, tuple(candidates() if callable(candidates) else candidates), demand=False))
            known.add(key)
            queued += 1
        if queued:
            self._pump()
        return queued

    def detach(self, waiter: Callable[[Key], None], key: Key | None = None) -> None:
        """Drops `waiter` from every key it waits on (an obsolete view or
        warm), or from `key` alone (a chunk dropped on it)."""
        for waited in [key] if key is not None else list(self._waiters):
            kept = [w for w in self._waiters.get(waited, ()) if w != waiter]
            if kept:
                self._waiters[waited] = kept
            else:
                self._waiters.pop(waited, None)
        self._trim()

    def release(self, holder: Hashable) -> None:
        """Unpins everything `holder` obtained: its chunk finished, failed, mutated or was cancelled."""
        for key in self._pins.pop(holder, ()):
            holders = self._pinned_by.get(key)
            if holders is not None:
                holders.discard(holder)
                if not holders:
                    del self._pinned_by[key]
        self._trim()
        self._pump()

    def failed(self, key: Key) -> bool:
        """Whether `key` failed to load twice: owed, but no request runs for it until reset()."""
        return key in self._failed

    def owed(self) -> int:
        """Keys a lookup is waiting on (queued, running or failed, with waiters)."""
        return len(self._waiters)

    # -- lifecycle ----------------------------------------------------------

    def reset(self) -> None:
        """Art or data changed: drops every queued request, result, pin and
        waiter, and moves the generation on, so a running request's result is
        never published. The waiters are woken through `deliver`, so a
        parked consumer retries against the new sources instead of waiting
        on a result that will never come."""
        waiting = list(self._waiters.items())
        self.generation += 1
        self._queue.clear()
        self._ready.clear()
        self.ready_bytes = 0
        self._missing.clear()
        self._failed.clear()
        self._waiters.clear()
        self._pins.clear()
        self._pinned_by.clear()
        self._fresh.clear()
        self._warned = False
        if waiting and not self._closed:
            self._deliver(lambda: self._wake_all(waiting))

    def shutdown(self) -> None:
        """App exit: drops the queue and stops the worker without waiting on it."""
        self._closed = True
        self.reset()
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    # -- internals ----------------------------------------------------------

    def _running_now(self, key: Key) -> _Request | None:
        # A request running from before a reset() still holds the slot but serves nobody.
        running = self._running
        if running is not None and running.key == key and running.generation == self.generation:
            return running
        return None

    def _enqueue(self, key: Key, candidates, demand: bool) -> None:
        running = self._running_now(key)
        if running is not None:
            running.demand = running.demand or demand  # its result is then protected until looked up
            return
        for request in self._queue:
            if request.key == key:
                if demand and not request.demand:
                    self._queue.remove(request)
                    request.demand = True
                    self._insert_demand(request)
                break
        else:
            self._insert_demand(_Request(key, tuple(candidates() if callable(candidates) else candidates), demand))
        self._pump()

    def _insert_demand(self, request: _Request) -> None:
        # Behind earlier demands, ahead of every speculative request.
        if not request.demand:
            self._queue.append(request)
            return
        index = next((i for i, r in enumerate(self._queue) if not r.demand), len(self._queue))
        self._queue.insert(index, request)

    def _next(self) -> _Request | None:
        if not self._queue:
            return None
        head = self._queue[0]
        if head.demand:
            return self._queue.popleft()
        if self.ready_bytes + head.key[1] * head.key[1] > self.cap_bytes:
            return None  # speculation suspended under pressure; a release or eviction pumps again
        return self._queue.popleft()

    def _pump(self) -> None:
        if self._closed or self._running is not None:
            return
        request = self._next()
        if request is None:
            return
        self._running = request
        self._submit(request)

    def _submit(self, request: _Request) -> None:
        generation = request.generation = self.generation
        try:
            if self._executor is None:
                self._executor = self._executor_factory()
            self._executor.submit(self._work, request, generation)
        except Exception as exc:  # noqa: BLE001 - a shut-down or rejecting executor: not a missing file
            self._executor = None
            # Bound now: the except block unbinds exc before a queued delivery runs.
            self._deliver(lambda error=exc: self._failed_attempt(request, generation, error))

    def _work(self, request: _Request, generation: int) -> None:
        # Worker thread: compute only, then hand the result to the GUI thread.
        try:
            result, error = load_mask(resolve(request.candidates), request.key[1]), None
        except Exception as exc:  # noqa: BLE001 - retried once on the GUI side
            result, error = None, exc
        if error is None:
            self._deliver(lambda: self._publish(request, generation, result))
        else:
            self._deliver(lambda: self._failed_attempt(request, generation, error))

    def _drop_stale(self, request: _Request) -> None:
        # reset() keeps a running request as the worker's one slot until its result comes back.
        if self._running is request:
            self._running = None
            self._pump()

    def _failed_attempt(self, request: _Request, generation: int, exc: BaseException) -> None:
        if generation != self.generation or self._running is not request:
            self._drop_stale(request)
            return
        self._running = None
        request.attempts += 1
        if request.attempts < 2 and not self._closed:
            self.counts["retries"] += 1
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
            if request.demand:
                self._queue.appendleft(request)
            else:
                self._insert_demand(request)  # a speculative retry stays behind every demand
        elif not request.demand:
            self.counts["failures"] += 1  # dropped: a later demand asks afresh
        else:
            self.counts["failures"] += 1
            self._failed.add(request.key)
            if not self._warned:
                self._warned = True
                log.warning("layer mask %s at %d px failed to load twice: %s", *request.key, exc)
            # Woken so a parked consumer sees failed() and drops its chunk; a canvas stays owed until reset().
            self._wake(request.key, self._waiters.pop(request.key, ()))
        self._pump()

    def _publish(self, request: _Request, generation: int, result) -> None:
        if generation != self.generation or self._running is not request:
            self._drop_stale(request)  # an art change or reset since: the result is from old sources
            return
        self._running = None
        key = request.key
        self.counts["decodes"] += 1
        if result is None:
            self._missing.add(key)
        else:
            self._ready[key] = result
            self.ready_bytes += result.nbytes
            if request.demand:
                self._fresh[key] = None
                while len(self._fresh) > FRESH_LIMIT:
                    self._fresh.popitem(last=False)
            self._trim()
        try:
            self._wake(key, self._waiters.pop(key, ()))
        finally:
            self._pump()

    @classmethod
    def _wake_all(cls, waiting) -> None:
        for key, waiters in waiting:
            cls._wake(key, waiters)

    @staticmethod
    def _wake(key: Key, waiters) -> None:
        for waiter in waiters:
            try:
                waiter(key)
            except Exception:  # one consumer's error must not strand the others
                log.exception("layer mask waiter for %s at %d px raised", *key)

    def _trim(self) -> None:
        if self.ready_bytes <= self.cap_bytes:
            return
        for key in list(self._ready):
            if self.ready_bytes <= self.cap_bytes:
                break
            if key in self._pinned_by or key in self._fresh:
                continue
            self.ready_bytes -= self._ready.pop(key).nbytes
            self.counts["evictions"] += 1
