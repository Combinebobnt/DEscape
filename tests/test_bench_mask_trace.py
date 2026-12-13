"""tools/bench_mask_trace.py, bench_gui_zoom's layer mask recorder (TASK-031.94):
a synchronous GUI load counts only on a cache miss, a live lookup records its
outcome and consumer, a queued completion is timed whole and an injected slow
one is flagged, and the forced cold probe fails setup when nothing demanded a
1920 px mask in a margin chunk."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_mask_queue import _HeldExecutor, _mask_file

from descape import asset_source, mask_queue
from descape.mask_queue import MaskQueue
from tools import bench_gui_zoom as bz
from tools import bench_mask_trace

# A tool's own test: full suite only (tests/TEST_STRATEGY.md, Admission).
pytestmark = pytest.mark.slow


@pytest.fixture
def rec():
    real_sized, real_lookup = asset_source._sized_terrain_mask, mask_queue.live_lookup
    rec = bz._Recorder(mask_inject_ms=0.0)
    rec.masks.install(rec._wrap)
    yield rec
    rec.restore()
    assert asset_source._sized_terrain_mask is real_sized
    assert mask_queue.live_lookup is real_lookup


def test_gui_load_counts_misses_only(rec, monkeypatch):
    calls = []

    def fake(name, size):
        calls.append((name, size))
        return

    import functools

    cached = functools.lru_cache(maxsize=4)(fake)
    # The trace wrapped the real lru function; rewrap a fake one the same way.
    monkeypatch.setattr(asset_source, "_sized_terrain_mask", rec.masks._sized(cached))
    rec._chunk_active = SimpleNamespace(mip=3, cx=4, cy=5, start=1.0)
    asset_source._sized_terrain_mask("a.png", 1920)
    asset_source._sized_terrain_mask("a.png", 1920)
    data = rec.masks.data()
    assert data["gui_load"]["count"] == 1
    assert data["gui_loads"][0]["chunk"] == {"mip": 3, "cx": 4, "cy": 5, "t": 1.0}
    assert data["gui_load_by_size"]["1920"]["count"] == 1


def test_lookup_outcome_consumer_and_timed_completion(rec, tmp_path):
    held = _HeldExecutor()
    posted = []
    queue = MaskQueue(deliver=posted.append, executor_factory=lambda: held)
    rec.masks.inject_ms = 5.0
    rec.masks.attach(queue)
    path = _mask_file(tmp_path / "m.png")
    mask_queue.install(queue)
    try:
        with mask_queue.live((1, 2, 3, 4)), pytest.raises(mask_queue.MaskPending):
            mask_queue.live_lookup(("m.png", 160), lambda: (path,))
        held.run_all()
        for fn in posted:
            fn()
        with mask_queue.live("canvas"):
            live, mask = mask_queue.live_lookup(("m.png", 160), lambda: (path,))
        assert live and mask is not None
        with mask_queue.live():
            mask_queue.live_lookup(("m.png", 160), lambda: (path,))
    finally:
        mask_queue.install(None)
    data = rec.masks.data()
    assert {k: d["count"] for k, d in data["lookup_by"].items()} == {"warm:pending": 1, "paint:ready": 1, "edit:ready": 1}
    assert [r["consumer"] for r in data["lookups"]] == ["warm"], "only a park (or a slow lookup) keeps a row"
    (done,) = data["completions"]
    assert done["kind"] == "publish" and done["injected"]
    assert data["completion"]["over_atom"] == 1  # the flag the injected control must raise
    assert any("MASK GUI ATOM" in ln and "(injected)" in ln for ln in rec.masks.lines(data))


def test_cold_probe_fails_unexercised(rec):
    rec.masks.gui_loads.append({"t": 1.0, "ms": 9.0, "name": "m", "size": bench_mask_trace.PROBE_SIZE,
                                "chunk": {"mip": 3}})
    rec.masks.probe = {"t": 0.0, "queue": False}
    assert rec.masks.probe_check() is None, "without a queue a GUI load is the cold path"
    rec.masks.probe = {"t": 0.0, "queue": True}
    assert "not exercised" in rec.masks.probe_check(), "with a queue a GUI load is a regression, not the probe"
    rec.masks.lookups.append({"t": 1.0, "ms": 0.1, "name": "m", "size": bench_mask_trace.PROBE_SIZE,
                              "outcome": "ready", "consumer": "warm", "chunk": {"mip": 3}})
    assert rec.masks.probe_check() is not None  # a ready lookup was not cold
    rec.masks.lookups.append(dict(rec.masks.lookups[0], outcome="pending"))
    assert rec.masks.probe_check() is None


def test_owed_spans_run_from_the_first_owed_core_to_none(rec):
    from PyQt5.QtCore import QRectF

    from descape.canvas_mask_owed import OwedCores

    owed = OwedCores()
    owed.owe((0, 0, 0, 0), QRectF(0, 0, 10, 10), ("a", 1))
    owed.owe((0, 0, 1, 0), QRectF(10, 0, 10, 10), ("a", 1))
    owed.paid((0, 0, 0, 0), QRectF(0, 0, 10, 10))
    assert rec.masks.data()["owed_open"] == 1
    owed.prune(0, 0, QRectF(100, 100, 5, 5))
    data = rec.masks.data()
    (span,) = data["owed_spans"]
    assert span["max"] == 2 and span["ms"] is not None and data["owed_open"] == 0
