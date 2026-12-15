"""The Trigger Details row under a Script Call body: a Check Script button and
its result (map_analysis_xs.check_entry()), cleared when the text changes."""

from __future__ import annotations

from collections.abc import Callable

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QScrollArea, QToolButton, QVBoxLayout, QWidget


class ScriptCheckRow(QWidget):
    """`on_check()` commits the typed text and returns the result text."""

    def __init__(self, on_check: Callable[[], str], parent=None):
        super().__init__(parent)
        self._on_check = on_check
        # A QToolButton, as ButtonGrid's: a QPushButton row leaves the form's layout one event cycle unsettled.
        self.button = QToolButton()
        self.button.setText("Check Script")
        self.button.setToolTip("Check this script for errors, together with every other script in the scenario")
        self.button.clicked.connect(self._check)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result.hide()
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.button)
        top.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.result)

    def _check(self) -> None:
        self.show_result(self._on_check())

    def show_result(self, text: str) -> None:
        self.result.setText(text)
        self.result.setVisible(bool(text))
        if text:
            # Deferred: the label has its wrapped geometry only once the form's layout settles.
            QTimer.singleShot(0, self._reveal_result)

    def _reveal_result(self) -> None:
        area = self.parentWidget()
        while area is not None and not isinstance(area, QScrollArea):
            area = area.parentWidget()
        if area is not None and self.result.isVisible():
            area.ensureWidgetVisible(self.result, 0, 0)

    def clear(self) -> None:
        self.show_result("")
