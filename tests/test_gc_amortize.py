"""testkit/gc_amortize.py: the viewer's collect, freeze and unfreeze are
stubbed unless a test is marked real_gc_freeze, the session baseline stays
frozen, a reaped or fixture-held window's document dies at the periodic
step rather than being frozen alive, the full step frees frozen cycles, and
data-mod tables do not outlive their test."""

from __future__ import annotations

import gc
import weakref

import pytest

from testkit import data_mod_fixture, gc_amortize, window_reaper

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


def _load_with_spies() -> dict:
    """A blank_window() load with gc.collect, gc.freeze and gc_hold.reset counted.
    Its own MonkeyPatch: undo() on the test's would drop the autouse settings isolation."""
    from descape import gc_hold
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    calls = {"collect": 0, "freeze": 0, "reset": 0}

    def counting(name, real):
        def spy(*args, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)

        return spy

    window = conftest.blank_window(load=False)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gc, "collect", counting("collect", gc.collect))
            mp.setattr(gc, "freeze", counting("freeze", gc.freeze))
            mp.setattr(gc_hold, "reset", counting("reset", gc_hold.reset))
            window._load_gc_collect_s = None
            window.load_scenario(BLANK_TEMPLATE_PATH)
        calls["timed"] = window._load_gc_collect_s is not None
    finally:
        gc.unfreeze()
        conftest.close_window(window)
    return calls


def test_a_load_runs_the_method_but_not_its_collect_or_freeze() -> None:
    calls = _load_with_spies()
    assert calls["timed"] and calls["reset"] >= 1, f"the method body did not run: {calls}"
    assert calls["collect"] == 0 and calls["freeze"] == 0, f"the load collected or froze: {calls}"


@pytest.mark.real_gc_freeze
def test_a_real_gc_freeze_test_gets_the_real_collect_and_freeze() -> None:
    calls = _load_with_spies()
    assert calls["timed"] and calls["collect"] >= 1 and calls["freeze"] >= 1, calls


def test_a_reaped_window_document_dies_at_the_periodic_collect() -> None:
    from descape import scenario_io

    window = conftest.blank_window()
    document = weakref.ref(window.scenario)
    scenario_io.set_first_parse_runner(None)  # the last window built owns it until teardown
    window._cancel_warms()  # a load warm finishing after the reap would still reach the window
    del window
    from PyQt5.QtCore import QCoreApplication, QEvent
    from PyQt5.QtWidgets import QApplication

    assert window_reaper.reap(window_reaper.protected_ids()) == 1
    # PyQt deleteLater()s a deleted sender's slot proxies, which hold its lambdas: the next test's events would.
    QApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()  # what after_test() runs every COLLECT_EVERY tests
    assert document() is None, "the reaped window's document survived a full collection"


def _not_a_full_step(monkeypatch) -> None:
    monkeypatch.setitem(gc_amortize._state, "steps", 0)
    monkeypatch.setitem(gc_amortize._state, "full_next", False)


def test_a_window_reaped_right_before_a_periodic_step_dies_at_that_step(monkeypatch) -> None:
    """The step freezes what survives, so a reaped window still reachable through Qt's
    pending slot proxies would stay frozen until the next full step."""
    from descape import scenario_io

    _not_a_full_step(monkeypatch)
    window = conftest.blank_window()
    document = weakref.ref(window.scenario)
    scenario_io.set_first_parse_runner(None)
    window._cancel_warms()
    del window
    assert window_reaper.reap(window_reaper.protected_ids()) == 1
    assert gc_amortize.periodic_step() is False, "vacuous: a full step"
    assert document() is None, "the reaped window's document was frozen alive"


_FIXTURE_DOCUMENT: list = []


@pytest.fixture
def _held_window():
    window = conftest.blank_window()
    yield window
    conftest.close_window(window)


@pytest.mark.xdist_group("gc_amortize_fixture_window")
def test_a_function_fixture_window_is_not_frozen_alive_part_1(_held_window) -> None:
    """With part 2: the step this test's end runs must come after pytest drops its fixture values."""
    from descape import scenario_io

    scenario_io.set_first_parse_runner(None)
    _held_window._cancel_warms()
    _FIXTURE_DOCUMENT.append(weakref.ref(_held_window.scenario))
    gc_amortize._state.update(tests=gc_amortize.COLLECT_EVERY - 1, steps=0, full_next=False)


@pytest.mark.xdist_group("gc_amortize_fixture_window")
def test_a_function_fixture_window_is_not_frozen_alive_part_2() -> None:
    if not _FIXTURE_DOCUMENT:
        pytest.skip("part 1 did not run first on this worker")
    assert _FIXTURE_DOCUMENT.pop()() is None, "the fixture's window was frozen alive at the step"


def test_the_baseline_stays_frozen_across_a_load() -> None:
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    calls = []
    window = conftest.blank_window(load=False)
    gc.freeze()
    before = gc.get_freeze_count()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gc, "unfreeze", lambda: calls.append("unfreeze"))
        mp.setattr(gc, "freeze", lambda: calls.append("freeze"))
        try:
            window.load_scenario(BLANK_TEMPLATE_PATH)
        finally:
            conftest.close_window(window)
    assert calls == [], f"the load or close reached the real gc: {calls}"
    # Frozen objects still die by refcount, so the count only roughly holds; an unfreeze would zero it.
    assert gc.get_freeze_count() > before * 0.9


@pytest.mark.real_gc_freeze
def test_a_real_gc_freeze_test_really_unfreezes_and_the_next_step_is_full(monkeypatch) -> None:
    from descape.scenario_io import BLANK_TEMPLATE_PATH

    unfreezes = []
    real = gc.unfreeze
    window = conftest.blank_window(load=False)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gc, "unfreeze", lambda: unfreezes.append(1) or real())
            window.load_scenario(BLANK_TEMPLATE_PATH)
    finally:
        conftest.close_window(window)
    assert unfreezes, "the load's real gc.unfreeze() did not run"
    monkeypatch.setitem(gc_amortize._state, "steps", 0)
    assert gc_amortize.periodic_step() is True, "the step after a real_gc_freeze test was not full"


class _Cycle:
    def __init__(self) -> None:
        self.me = self


def test_the_full_step_frees_a_cycle_frozen_while_alive(monkeypatch) -> None:
    _not_a_full_step(monkeypatch)
    cycle = _Cycle()
    ref = weakref.ref(cycle)
    gc.freeze()
    del cycle
    assert gc_amortize.periodic_step() is False
    assert ref() is not None, "vacuous: a frozen cycle was collected"
    monkeypatch.setitem(gc_amortize._state, "steps", gc_amortize.FULL_EVERY - 1)
    assert gc_amortize.periodic_step() is True
    assert ref() is None, "the full step left a frozen cycle alive"


def test_data_mod_tables_are_dropped_and_the_base_game_kept(tmp_path) -> None:
    from descape import game_dataset, object_catalog

    object_catalog._dat_table()
    game_dataset.set_data_mod(data_mod_fixture.mod_tables(tmp_path))
    try:
        object_catalog._dat_table()
    finally:
        game_dataset.set_data_mod(None)

    def keys() -> list:
        return [key for per_dataset in game_dataset._caches for key in per_dataset]

    assert any(isinstance(key, tuple) for key in keys()), "vacuous: no data-mod entry was cached"
    assert gc_amortize.drop_data_mod_caches() >= 1
    assert not any(isinstance(key, tuple) for key in keys()), "a data-mod entry survived"
    assert game_dataset.AOE2 in keys(), "the base game's entries were dropped too"
