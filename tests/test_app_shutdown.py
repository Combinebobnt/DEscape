"""app_shutdown.shutdown(): after it, PyQt's exit cleanup finds no window
object to delete (TASK-031.100). That cleanup deletes every Python-owned
parentless QObject while walking sip's wrapper map, and a delete that frees a
wrapper the walk still holds segfaulted bench children after their report."""

from __future__ import annotations

import gc
import sys
import weakref

import pytest
from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QObject
from PyQt5.QtWidgets import QApplication

from descape import app_shutdown, asset_source, catalog_thumbs, margin_warm, sprite_prefetch, system_theme

import conftest


def _python_owned_parentless() -> list:
    gc.unfreeze()  # get_objects() skips frozen objects, and the harness freezes at every periodic collect
    app = QCoreApplication.instance()
    return [
        o for o in gc.get_objects()
        if isinstance(o, QObject) and o is not app and not sip.isdeleted(o) and sip.ispyowned(o) and o.parent() is None
    ]


@pytest.mark.test_map
def test_shutdown_leaves_the_exit_cleanup_only_module_held_objects(monkeypatch):
    # Restored after: shutdown sets both for good.
    monkeypatch.setattr(catalog_thumbs, "_shut_down", False)
    monkeypatch.setattr(system_theme, "_shut_down", False)
    before = _python_owned_parentless()
    window = conftest.shown_window()
    window.load_scenario(conftest.TEST_MAP_PATH)
    assert window.scenario is not None
    for _ in range(20):
        QApplication.processEvents()
    warmers = (window._level_warmer, window._margin_warmer, window._load_warmer)
    timers = [weakref.ref(w._timer) for w in warmers if w._timer is not None]
    assert timers, "no warm timer started: the test no longer covers the warmers' parentless QTimers"
    del warmers
    window.close()

    app_shutdown.shutdown(window)

    assert sip.isdeleted(window)
    assert all(t() is None or sip.isdeleted(t()) for t in timers)
    assert gc.garbage == []
    modules = {id(vars(m)) for m in list(sys.modules.values()) if m is not None}
    new = [o for o in _python_owned_parentless() if not any(o is b for b in before)]
    held_elsewhere = [type(o).__qualname__ for o in new if not any(id(r) in modules for r in gc.get_referrers(o))]
    assert held_elsewhere == []
    assert margin_warm._executor is None and sprite_prefetch._executor is None
    assert asset_source._prefetch_executor is None and catalog_thumbs._pool is None and system_theme._pool is None
