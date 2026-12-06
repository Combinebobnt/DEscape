"""tests/conftest.py's window reaper (testkit/window_reaper.py): a window a
test leaves open is deleted before the next test, one a live wider fixture
holds survives, and deletion never runs closeEvent()."""

from __future__ import annotations

import gc
import weakref

import pytest

from testkit import window_reaper

import conftest

# One worker, file order: each check reads what the test before it left.
pytestmark = [
    pytest.mark.gui,
    pytest.mark.xdist_group("window_reaper"),
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_held: dict = {}


def _window():
    from descape.viewer import ViewerWindow

    conftest.ensure_qapp()
    return ViewerWindow()


def _deleted(window) -> bool:
    from PyQt5 import sip

    return sip.isdeleted(window)


def _loaded_window():
    window = conftest.blank_window()
    window._cancel_warms()  # don't let a load timer reach a deleted MapView
    return window


def test_a_test_leaves_a_window_open() -> None:
    _held["leaked"] = _window()


def test_the_left_window_is_deleted_before_the_next_test() -> None:
    assert "leaked" in _held, "needs the test above to run first"
    assert _deleted(_held.pop("leaked"))


@pytest.fixture(scope="class")
def kept():
    window = _window()
    _held["kept"] = window
    yield window


class TestAClassFixturesWindow:
    def test_it_is_built(self, kept) -> None:
        assert not _deleted(kept)

    def test_it_survives_a_sibling_that_never_requests_it(self) -> None:
        assert not _deleted(_held["kept"])

    def test_it_survives_into_a_later_test_that_requests_it(self, kept) -> None:
        assert not _deleted(kept)


def test_it_is_deleted_once_its_class_ends() -> None:
    assert "kept" in _held, "needs the class above to run first"
    assert _deleted(_held.pop("kept"))


def test_reaping_deletes_without_running_close_event(monkeypatch) -> None:
    from descape.viewer import ViewerWindow

    closed = []
    monkeypatch.setattr(ViewerWindow, "closeEvent", lambda self, event: closed.append(self))
    window = _window()
    assert window_reaper.reap(set()) >= 1
    assert _deleted(window)
    assert closed == []


def test_reaping_drops_render_buffers_without_a_collection(monkeypatch) -> None:
    import numpy as np

    from descape.render_cache_common import ChunkJob

    window = _loaded_window()
    cache = window._cache
    cache.render_reduced_rect(0, 0, 1, 1, mip=0, k=1)
    chunk = weakref.ref(cache._cache[(0, 0, 0)])
    reduced = weakref.ref(cache._reduced[(0, 1, 0, 0)].pixels)
    assert chunk() is not None and reduced() is not None
    assert cache._cache_bytes > 0 and cache._reduced_bytes > 0
    job = ChunkJob((0, 0, 0), cache._mutation_epoch, None, np.zeros((1, 1, 3), dtype=np.uint8), ())

    def unexpected_collect(*args, **kwargs):
        pytest.fail("reap must release the buffers without a collection")

    enabled = gc.isenabled()
    gc.disable()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(gc, "collect", unexpected_collect)
            window_reaper.reap(window_reaper.protected_ids())
    finally:
        if enabled:
            gc.enable()

    assert _deleted(window)
    assert chunk() is None and reduced() is None
    assert not cache._cache and not cache._reduced and not cache._chunk_stamp
    assert cache._cache_bytes == cache._reduced_bytes == 0
    assert not cache.install_chunk(job, painted=True), "an old render job repopulated the reaped cache"


@pytest.mark.parametrize("protect_cache", [False, True], ids=["window", "cache"])
def test_reaping_preserves_protected_render_buffers(protect_cache) -> None:
    window = _loaded_window()
    cache = window._cache
    chunk = weakref.ref(cache.get_chunk(0, 0, 0))
    assert chunk() is not None
    protected = window_reaper.protected_ids()

    window_reaper.reap(protected | {id(cache if protect_cache else window)})

    assert _deleted(window) == protect_cache
    assert chunk() is not None and cache._cache[(0, 0, 0)] is chunk()
    if not protect_cache:
        window_reaper.reap(protected)
        assert _deleted(window)
