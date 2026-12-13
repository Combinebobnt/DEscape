"""The edit scope (gc_hold.editing(), TASK-610): a GUI edit transaction holds
gen 2 for its length, its outer exit stamps the completion time and arms the
idle collect without restarting an armed timer, and neither the idle fire nor
a warm's overdue tick collects inside a scope, even past the hard bound. A
document reset makes an open scope's exit stale.

The fakes are test_gc_hold's (collector, count2, hold clock), never undone
mid-test.
"""

from __future__ import annotations

import gc
import time
import weakref

import pytest
from test_gc_hold import ODD, _hold_mouse, _idle_armed, _LevelCache

from descape import gc_hold, level_warm

import conftest

pytestmark = pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")


@pytest.fixture(autouse=True)
def _clean_hold(monkeypatch):
    gc_hold.reset()
    original = gc.get_threshold()
    monkeypatch.setattr(gc_hold, "_drivers", weakref.WeakSet())
    monkeypatch.setattr(gc_hold, "_edit_supported", lambda: True)
    yield
    gc_hold.reset()
    gc.set_threshold(*original)


@pytest.fixture(autouse=True)
def collects(monkeypatch) -> list:
    seen: list = []
    monkeypatch.setattr(gc_hold, "_collect", lambda: seen.append(gc.get_threshold()))
    return seen


@pytest.fixture(autouse=True)
def count2(monkeypatch) -> dict:
    state = {"value": 1 << 20}
    monkeypatch.setattr(gc_hold, "_count", lambda: (0, 0, state["value"]))
    return state


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> dict:
    now = {"t": 1000.0}
    monkeypatch.setattr(gc_hold, "_now", lambda: now["t"])
    return now


@pytest.fixture
def qapp():
    conftest.ensure_qapp()


@pytest.fixture
def starts(qapp, monkeypatch) -> list:
    """Every idle-timer start(), once the timer exists."""
    gc_hold.note_input()
    gc_hold.reset()
    seen: list = []
    real_start = gc_hold._timer.start
    monkeypatch.setattr(gc_hold._timer, "start", lambda *a: (seen.append(a), real_start(*a)))
    return seen


def test_an_edit_holds_threshold2_only_and_never_collects_on_entry_or_exit(qapp, collects) -> None:
    gc.set_threshold(*ODD)
    enabled = gc.isenabled()
    with gc_hold.editing():
        assert gc.get_threshold() == (ODD[0], ODD[1], gc_hold.HELD_THRESHOLD2)
        assert gc.isenabled() == enabled
    assert collects == []
    assert gc_hold.is_engaged(), "the exit released the hold instead of leaving it to the idle collect"
    assert _idle_armed(), "an edit with no warm engaged a hold nothing will release"


def test_nested_scopes_share_one_hold_and_only_the_outer_exit_stamps(qapp, clock) -> None:
    with gc_hold.editing():
        since = gc_hold._since
        clock["t"] += 1
        with gc_hold.editing():
            pass
        assert gc_hold._edit_depth == 1
        assert gc_hold._last_edit is None, "the inner exit stamped a completion"
        clock["t"] += 1
    assert gc_hold._since == since
    assert gc_hold._last_edit == clock["t"]
    assert gc_hold._edit_depth == 0


def test_a_raising_edit_still_unwinds_and_arms(qapp, clock) -> None:
    with pytest.raises(RuntimeError), gc_hold.editing(), gc_hold.editing():
        raise RuntimeError("boom")
    assert gc_hold._edit_depth == 0
    assert gc_hold._last_edit == clock["t"]
    assert _idle_armed()


def test_without_a_qapplication_an_edit_leaves_everything_alone(collects, monkeypatch) -> None:
    from PyQt5.QtWidgets import QApplication

    monkeypatch.setattr(QApplication, "instance", staticmethod(lambda: None))
    gc.set_threshold(*ODD)
    with gc_hold.editing():
        assert gc.get_threshold() == ODD
    assert not gc_hold.is_engaged()
    assert gc_hold._last_edit is None and gc_hold._edit_depth == 0


def test_an_unverified_collector_leaves_everything_alone(qapp, monkeypatch) -> None:
    monkeypatch.setattr(gc_hold, "_edit_supported", lambda: False)
    gc.set_threshold(*ODD)
    with gc_hold.editing():
        assert gc.get_threshold() == ODD
    assert not gc_hold.is_engaged()


def test_an_armed_timer_is_neither_stopped_on_entry_nor_restarted_on_exit(qapp, starts) -> None:
    gc_hold.note_input()
    assert len(starts) == 1 and _idle_armed()
    for _ in range(3):
        with gc_hold.editing():
            assert _idle_armed(), "entry stopped the armed idle timer"
    assert len(starts) == 1, "an exit restarted the armed timer, so repeated edits push its deadline out"


def test_a_warm_started_and_drained_after_an_edit_keeps_the_armed_timer(qapp, starts) -> None:
    with gc_hold.editing():
        pass
    assert len(starts) == 1
    warmer = level_warm.LevelWarmer()
    warmer.start(_LevelCache(), [0])
    assert _idle_armed(), "the warm's engage() stopped the edit's timer"
    warmer.run_to_completion()
    assert len(starts) == 1, "the warm's drain restarted the edit's timer"


def test_quiet_is_measured_from_the_exit_not_the_entry(qapp, collects, clock) -> None:
    gc.set_threshold(*ODD)
    with gc_hold.editing():
        clock["t"] += 10.0  # a long edit
    clock["t"] += gc_hold.INPUT_QUIET_S - 0.1
    gc_hold._on_idle()
    assert collects == [], "collected while the edit was still recent"
    assert _idle_armed()
    clock["t"] += 0.2
    gc_hold._on_idle()
    assert len(collects) == 1
    assert gc.get_threshold() == ODD
    assert gc_hold._last_edit is None


def test_neither_the_idle_fire_nor_overdue_collects_inside_an_edit(qapp, collects, clock) -> None:
    with gc_hold.editing():
        clock["t"] = gc_hold._since + gc_hold.HOLD_HARD_MAX_S + 1
        gc_hold._on_idle()  # a nested event loop's timer turn
        assert collects == [], "collected inside an edit past the hard bound"
        assert _idle_armed()
        assert not gc_hold.overdue()
    assert gc_hold.overdue(), "the first warm tick after the scope unwinds does not pay the hard bound"


def test_a_warm_tick_inside_an_edit_past_the_hard_bound_does_not_collect(qapp, collects, clock) -> None:
    warmer = level_warm.LevelWarmer()
    warmer.start(_LevelCache(steps=50), [0])
    try:
        with gc_hold.editing():
            clock["t"] = gc_hold._since + gc_hold.HOLD_HARD_MAX_S + 1
            warmer.tick()
            assert collects == []
        warmer.tick()
        assert len(collects) == 1, "the tick after the edit did not service the overdue hold"
        assert gc_hold.is_engaged(), "the overdue tick did not resume the hold for the active warm"
    finally:
        warmer.cancel()


@pytest.mark.parametrize(("value", "due"), [(0, False), (ODD[2], False), (ODD[2] + 1, True)])
def test_the_release_after_an_edit_collects_only_when_due(qapp, collects, count2, clock, value, due) -> None:
    gc.set_threshold(*ODD)
    count2["value"] = value
    with gc_hold.editing():
        pass
    clock["t"] += gc_hold.INPUT_QUIET_S + 0.1
    gc_hold._on_idle()
    assert len(collects) == (1 if due else 0)
    if due:
        assert collects[0] == (ODD[0], ODD[1], gc_hold.HELD_THRESHOLD2), "restored before collecting"
    assert gc.get_threshold() == ODD


def test_a_reset_makes_an_open_scopes_exit_stale(qapp, clock) -> None:
    gc.set_threshold(*ODD)
    old = gc_hold.editing()
    old.__enter__()
    gc_hold.reset()  # a document boundary inside the edit
    assert gc.get_threshold() == ODD
    with gc_hold.editing():
        since = gc_hold._since
        old.__exit__(None, None, None)  # the stale exit, still on the stack
        assert gc_hold._edit_depth == 1, "the stale exit closed the fresh scope"
        assert gc_hold._last_edit is None
    assert gc_hold._since == since
    assert gc_hold._last_edit == clock["t"]
    assert gc_hold._edit_depth == 0


def test_a_stale_exit_after_the_reset_leaves_no_hold_or_timer(qapp) -> None:
    gc.set_threshold(*ODD)
    old = gc_hold.editing()
    old.__enter__()
    gc_hold.reset()
    old.__exit__(None, None, None)
    assert not gc_hold.is_engaged()
    assert not _idle_armed()
    assert gc.get_threshold() == ODD


def test_a_first_parse_reset_keeps_the_open_scope_and_reengages_after(qapp, collects, clock) -> None:
    """reset(keep_edit=True), the first trigger parse: the threshold is back
    for the parse, then the same scope holds again and its own exit arms."""
    gc.set_threshold(*ODD)
    with gc_hold.editing():
        gc_hold.reset(keep_edit=True)
        assert gc.get_threshold() == ODD and not gc_hold.is_engaged()
        assert gc_hold._edit_depth == 1
        gc_hold.reengage_edit()
        assert gc.get_threshold() == (ODD[0], ODD[1], gc_hold.HELD_THRESHOLD2)
    assert gc_hold._edit_depth == 0 and gc_hold._last_edit == clock["t"]
    assert _idle_armed() and collects == []


def test_a_keep_edit_reset_outside_a_scope_is_a_plain_reset(qapp) -> None:
    gc.set_threshold(*ODD)
    epoch = gc_hold._epoch
    gc_hold.reset(keep_edit=True)
    gc_hold.reengage_edit()
    assert gc_hold._epoch == epoch + 1 and not gc_hold.is_engaged()
    assert gc.get_threshold() == ODD


def test_the_idle_fire_waits_out_a_gc_pause(qapp, collects, clock, monkeypatch) -> None:
    with gc_hold.editing():
        pass
    clock["t"] += gc_hold.INPUT_QUIET_S + 0.1
    with gc_hold.paused():
        gc_hold._on_idle()
        assert collects == [], "the deferred collect ran inside a deliberate gc pause"
        assert not gc_hold.overdue()
    assert _idle_armed()
    gc_hold._on_idle()
    assert len(collects) == 1


def test_a_held_button_after_an_edit_still_defers(qapp, collects, clock, monkeypatch) -> None:
    with gc_hold.editing():
        pass
    clock["t"] += gc_hold.INPUT_QUIET_S + 0.1
    held = _hold_mouse(monkeypatch)
    gc_hold._on_idle()
    assert collects == []
    held["value"] = False
    gc_hold._on_idle()
    assert len(collects) == 1


def test_a_sustained_burst_is_serviced_once_at_the_hard_bound(qapp, collects, clock, monkeypatch) -> None:
    """A real Qt timer and event loop: edits closer than QUIET_MS, no warm and
    no manual _on_idle(). Past the hard bound the overdue collect runs between
    two edits, once, and the hold resumes for the burst."""
    from PyQt5.QtWidgets import QApplication

    monkeypatch.setattr(gc_hold, "QUIET_MS", 20)
    monkeypatch.setattr(gc_hold, "_timer", None)
    inside: list = []
    real_collect = gc_hold._collect
    monkeypatch.setattr(gc_hold, "_collect", lambda: (inside.append(gc_hold._edit_depth), real_collect()))
    try:
        with gc_hold.editing():
            pass
        bound = gc_hold._since + gc_hold.HOLD_HARD_MAX_S
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline and clock["t"] < bound + 30:
            with gc_hold.editing():
                clock["t"] += 1.0
            end = time.perf_counter() + 0.005  # under QUIET_MS between edits
            while time.perf_counter() < end:
                QApplication.processEvents()
        assert clock["t"] >= bound + 30, "vacuous: the burst did not pass the hard bound"
        assert len(collects) == 1, f"{len(collects)} collects in a burst that crossed the hard bound once"
        assert inside == [0], "the overdue collect ran inside an edit"
        assert gc_hold.is_engaged(), "the burst continued with gen 2 unheld"
    finally:
        gc_hold.reset()
