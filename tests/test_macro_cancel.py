"""Cancelling a long macro run (TASK-730): the progress dialog past the delay,
Cancel between steps taking the run back, and the event pump guards
(descape/macro_progress.py, descape/viewer_macros.py)."""

from __future__ import annotations

import pytest
from PyQt5.QtGui import QCloseEvent

from descape import debug_log, macro_progress
from descape.edit_history import HistoryMoveFailed
from descape.macro_progress import MacroProgress
from tests.conftest import close_window, terrain_edit_window
from tests.test_macro_viewer import _macro, _quiet, _stroke, _tiles, _tool, recorded  # noqa: F401


def _replay_window():
    window = terrain_edit_window()
    _quiet(window)
    return window


def _spy_steps(monkeypatch, window, after=None):
    """Counts _macro_run_step calls; `after(window, count)` runs once each step returns."""
    calls = []
    original = type(window)._macro_run_step

    def run_step(self, ready, where):
        reason = original(self, ready, where)
        calls.append(where)
        if after is not None:
            after(self, len(calls))
        return reason

    monkeypatch.setattr(type(window), "_macro_run_step", run_step)
    return calls


def _log_lines(monkeypatch, window):
    lines = []
    original = window._log_status

    def log(text, *args, level=debug_log.INFO, **kwargs):
        lines.append((text, level))
        return original(text, *args, level=level, **kwargs)

    monkeypatch.setattr(window, "_log_status", log)
    return lines


def test_a_short_run_shows_nothing_and_never_pumps(recorded, monkeypatch) -> None:  # noqa: F811
    _window, _before, recording = recorded
    monkeypatch.setattr(macro_progress, "MACRO_PROGRESS_DELAY_S", 3600.0)
    replay = _replay_window()
    try:
        seen = []
        _spy_steps(
            monkeypatch,
            replay,
            lambda w, _n: seen.append((w._macro_progress.shown, w._macro_progress.pumps, w._first_parse_running)),
        )
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied and not outcome.cancelled, outcome.message
        assert seen and all(entry == (False, 0, False) for entry in seen)
        assert replay._macro_progress is None
    finally:
        close_window(replay)


@pytest.mark.parametrize("had_redo", [False, True], ids=["plain", "redo-cleared"])
def test_cancel_mid_run_takes_the_whole_run_back(recorded, monkeypatch, had_redo) -> None:  # noqa: F811
    _window, before, recording = recorded
    monkeypatch.setattr(macro_progress, "MACRO_PROGRESS_DELAY_S", 0.0)
    replay = _replay_window()
    try:
        if had_redo:
            _tool(replay, "draw")
            _stroke(replay, [(60, 60)])
            replay.undo()
        replay.on_region_selected((5, 5, 8, 8))
        top, records = replay.edit_history.top_serial, len(replay.edit_history.records)
        lines = _log_lines(monkeypatch, replay)

        def cancel_after_two(window, count):
            if count == 2:
                window._macro_progress.request_cancel()

        calls = _spy_steps(monkeypatch, replay, cancel_after_two)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.cancelled and not outcome.applied and not outcome.refused
        assert len(calls) == 2
        assert _tiles(replay) == before
        # The undone record a redo would bring back is dropped with the redo.
        assert replay.edit_history.top_serial == top and len(replay.edit_history.records) == records - had_redo
        assert not replay.edit_history.can_redo
        assert replay._region == (5, 5, 8, 8)
        cleared = " (the redo history was cleared)" if had_redo else ""
        assert outcome.message == f'Macro "Test": cancelled after step 2 of 5, nothing changed{cleared}'
        assert lines[-1] == (outcome.message, debug_log.INFO)
        assert replay._macro_progress is None and not replay._replaying
    finally:
        close_window(replay)


def test_a_cancel_during_the_last_step_is_too_late(recorded, monkeypatch) -> None:  # noqa: F811
    _window, _before, recording = recorded
    monkeypatch.setattr(macro_progress, "MACRO_PROGRESS_DELAY_S", 0.0)
    replay = _replay_window()
    try:

        def cancel_in_last(window, count):
            if count == len(recording.steps):
                window._macro_progress.request_cancel()

        _spy_steps(monkeypatch, replay, cancel_in_last)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied and not outcome.cancelled, outcome.message
        assert outcome.message.endswith("5 steps applied")
    finally:
        close_window(replay)


class _OwedPrebuild:
    """An idle prebuild that was pending when the run began."""

    is_active = True

    def cancel(self):
        self.is_active = False


def test_the_guards_hold_once_the_dialog_shows(recorded, monkeypatch) -> None:  # noqa: F811
    window, _before, recording = recorded
    hand_edited = _tiles(window)
    monkeypatch.setattr(macro_progress, "MACRO_PROGRESS_DELAY_S", 0.0)
    replay = _replay_window()
    try:
        in_steps, in_pump, warming, rescheduled = [], [], [], []
        replay._unit_model_prebuild = _OwedPrebuild()
        monkeypatch.setattr(replay, "_schedule_unit_model_prebuild", lambda: rescheduled.append(1))
        warmers = (replay._level_warmer, replay._margin_warmer, replay._load_warmer)

        class _App:
            @staticmethod
            def processEvents():
                in_pump.append(replay._busy)

        monkeypatch.setattr(macro_progress, "QApplication", _App)

        def look(window, count):
            # Step 1 ends before the first show; every later step runs under the guards.
            in_steps.append((count, window._macro_progress.shown, window._first_parse_running, window._busy, window._replaying))
            if count > 1:
                warming.append(any(w.is_active for w in warmers))
                assert not rescheduled

        _spy_steps(monkeypatch, replay, look)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.applied, outcome.message
        assert in_steps[0] == (1, False, False, False, True)
        assert all(entry[1:] == (True, True, False, True) for entry in in_steps[1:])
        assert in_pump and all(in_pump)
        assert warming and not any(warming)
        assert not replay._first_parse_running and not replay._busy
        assert rescheduled == [1]
        # The dialog changes nothing about what the run paints.
        assert _tiles(replay) == hand_edited
    finally:
        close_window(replay)


def test_a_cancel_whose_take_back_fails_is_reported_as_refused(recorded, monkeypatch) -> None:  # noqa: F811
    _window, _before, recording = recorded
    monkeypatch.setattr(macro_progress, "MACRO_PROGRESS_DELAY_S", 0.0)
    replay = _replay_window()
    try:

        def fail(*_args, **_kwargs):
            raise HistoryMoveFailed("forced", frozenset(), [], 1, 2)

        def cancel_after_two(window, count):
            if count == 2:
                window._macro_progress.request_cancel()
                monkeypatch.setattr(window, "_move_history", fail)

        lines = _log_lines(monkeypatch, replay)
        _spy_steps(monkeypatch, replay, cancel_after_two)
        outcome = replay.run_macro(_macro(recording))
        assert outcome.cancelled and outcome.refused and outcome.applied
        assert outcome.message.endswith("and undoing the run stopped part way (forced)")
        assert lines[-1] == (outcome.message, debug_log.WARNING)
    finally:
        close_window(replay)


def test_closing_the_window_mid_run_is_refused_and_asks_to_cancel() -> None:
    window = terrain_edit_window()
    try:
        progress = MacroProgress(window, "Macro", 3)
        window._replaying, window._macro_progress = True, progress
        event = QCloseEvent()
        window.closeEvent(event)
        assert not event.isAccepted() and progress.cancel_requested
    finally:
        window._replaying, window._macro_progress = False, None
        close_window(window)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_the_dialog_shows_after_the_delay_and_repaints_at_most_every_refresh(qapp) -> None:
    clock, shown = _Clock(), []
    progress = MacroProgress(None, 'Macro "T"', 5, delay_s=1.0, clock=clock, on_first_show=lambda: shown.append(1))
    try:
        clock.now = 0.5
        assert progress.after_step(1, "Draw") is False
        assert not progress.shown and progress.pumps == 0 and not shown
        clock.now = 1.0
        progress.after_step(2, "Elevation")
        dialog = progress.dialog
        assert progress.shown and shown == [1] and progress.pumps == 1
        assert dialog.windowTitle() == 'Macro "T"' and dialog.maximum() == 5 and dialog.value() == 2
        assert dialog.labelText() == "Step 3 of 5: Elevation"
        clock.now += macro_progress.PROGRESS_REFRESH_S / 2
        progress.after_step(3, "Draw")
        assert progress.pumps == 1 and dialog.value() == 2
        clock.now += macro_progress.PROGRESS_REFRESH_S
        progress.after_step(3, "Draw")
        assert progress.pumps == 2 and dialog.value() == 3
    finally:
        progress.close()


@pytest.mark.parametrize("how", ["escape", "close"])
def test_escape_and_close_cancel_and_the_dialog_stays(qapp, how) -> None:
    clock = _Clock()
    progress = MacroProgress(None, "Macro", 5, delay_s=0.0, clock=clock)
    try:
        assert progress.after_step(1, "Draw") is False
        dialog = progress.dialog
        if how == "escape":
            dialog.reject()
        else:
            event = QCloseEvent()
            dialog.closeEvent(event)
            assert not event.isAccepted()
        assert dialog.isVisible() and dialog.labelText() == "Cancelling..."
        clock.now += 1.0
        assert progress.after_step(2, "Draw") is True
        assert dialog.labelText() == "Cancelling..."
    finally:
        progress.close()
