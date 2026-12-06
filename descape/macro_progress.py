"""A macro run's progress dialog and its Cancel (TASK-730).

A run shorter than MACRO_PROGRESS_DELAY_S never sees any of this: no dialog,
no event pump, no guards. Past the delay, after the next step, the dialog
shows (script_menu.RunDialog, application-modal, so no click or key reaches
the window or a floating dock) and is repainted between steps. Cancel is only
read between steps; the run then takes itself back (viewer_macros.py).

Every repaint pumps events, so it runs inside the window's `pump_guard`,
which holds `_busy` for the pump alone: the replayed handlers return early on
`_busy`, so a run cannot hold it across its steps.
"""

from __future__ import annotations

import contextlib
import time

from PyQt5.QtWidgets import QApplication

from descape.script_menu import PROGRESS_REFRESH_S, RunDialog

# How long a run goes before its progress dialog shows, in seconds.
MACRO_PROGRESS_DELAY_S = 0.5


class MacroProgress:
    """One run's dialog, made after the first step that ends past `delay_s`
    with steps still to go. `on_first_show()` runs just before it is made,
    since the modal dialog's first `setValue()` already pumps events."""

    def __init__(
        self,
        window,
        title: str,
        total: int,
        *,
        delay_s: float | None = None,
        clock=time.perf_counter,
        on_first_show=None,
        pump_guard=contextlib.nullcontext,
    ):
        self._window = window
        self._title = title
        self._total = max(1, int(total))
        # Read at construction, so a test can set the module's delay.
        self._delay_s = MACRO_PROGRESS_DELAY_S if delay_s is None else delay_s
        self._clock = clock
        self._on_first_show = on_first_show
        self._pump_guard = pump_guard
        self._start = clock()
        self._last = None
        self._cancel = False
        self.dialog: RunDialog | None = None
        self.pumps = 0

    @property
    def shown(self) -> bool:
        return self.dialog is not None

    @property
    def cancel_requested(self) -> bool:
        return self._cancel or (self.dialog is not None and self.dialog.cancel_requested)

    def request_cancel(self) -> None:
        """Cancel without the button: a test, or the window's close (viewer_macros.py)."""
        self._cancel = True
        if self.dialog is not None:
            self.dialog.request_cancel()

    def after_step(self, done: int, next_label: str) -> bool:
        """Called after step `done` of the run when another follows; True once Cancel was requested."""
        now = self._clock()
        if self.dialog is None and done < self._total and now - self._start >= self._delay_s:
            if self._on_first_show is not None:
                self._on_first_show()
            self._make_dialog()
            self._last = None
        if self.dialog is not None and (self._last is None or now - self._last >= PROGRESS_REFRESH_S):
            self._last = now
            self._repaint(done, next_label)
        return self.cancel_requested

    def _make_dialog(self) -> None:
        dialog = RunDialog(self._window, self._title)
        dialog.setMaximum(self._total)
        self.dialog = dialog
        if self._cancel:
            dialog.request_cancel()

    def _repaint(self, done: int, next_label: str) -> None:
        dialog = self.dialog
        with self._pump_guard():
            if not dialog.cancel_requested:
                dialog.setLabelText(f"Step {done + 1} of {self._total}: {next_label}")
            dialog.setValue(min(max(0, int(done)), self._total))
            dialog.show()
            self.pumps += 1
            QApplication.processEvents()

    def close(self) -> None:
        if self.dialog is not None:
            self.dialog.hide()
            self.dialog.deleteLater()
            self.dialog = None


__all__ = ["MACRO_PROGRESS_DELAY_S", "MacroProgress"]
