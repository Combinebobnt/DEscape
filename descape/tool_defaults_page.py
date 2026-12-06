"""Settings > Tools: what each Tool Options control starts at (daubED's model).

One row per descape/tool_options.py option, grouped by its GROUPS entry: a
label, a control and a Default button. An edit stores the default
(settings.set_tool_option_defaults()), puts it on the toolbar row at once
(ViewerWindow.apply_tool_option_default()) and logs a status line.

The dialog is modal and rebuilt on every open, so the page reads the store
at construction, and again in _refresh(). It fills its controls with their
signals blocked and only then connects them, so opening and closing the
dialog writes nothing. Settings' Cancel puts back the defaults and the
toolbar row from when it opened or was last applied, and its Reset does
what Reset All to Defaults does (GH #191).

A stored id this session's game data can't show (a wall const or Cliff family
another dataset has) gets one extra entry, "Unavailable (<value>)": the value
shows, is kept, and Default still clears it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from descape import debug_log, settings, tool_option_controls, tool_options

if TYPE_CHECKING:
    from descape.viewer import ViewerWindow


class ToolDefaultsPage(QWidget):
    def __init__(self, window: ViewerWindow):
        super().__init__()
        self._window = window
        self._rows = tool_option_controls.OptionRows(window, settings.get_tool_option_defaults(), self._edited)
        self.labels: dict[str, QLabel] = {}
        self.controls = self._rows.controls
        self.default_buttons: dict[str, QPushButton] = {}
        # (group id, header label, [option names]) in tab order, for tests and the H pass.
        self.sections: list[tuple[str, QLabel, list[str]]] = []

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Each launch starts the Tool Options row at these values. A change on the toolbar "
            "lasts until DEscape closes."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        buttons = QHBoxLayout()
        self.load_from_toolbar_button = QPushButton("Load From Toolbar")
        self.load_from_toolbar_button.setToolTip("Make every control's current toolbar value its default")
        buttons.addWidget(self.load_from_toolbar_button)
        self.reset_all_button = QPushButton("Reset All to Defaults")
        buttons.addWidget(self.reset_all_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        rows = QWidget()
        grid = QGridLayout(rows)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(0, 1)
        row = 0
        for group_id, title in tool_options.GROUPS:
            names = [spec.name for spec in tool_options.OPTIONS if spec.group == group_id]
            if row:
                divider = QFrame()
                divider.setFrameShape(QFrame.HLine)
                divider.setFrameShadow(QFrame.Sunken)
                grid.addWidget(divider, row, 0, 1, 3)
                row += 1
            header = QLabel(f"<b>{title}</b>")
            grid.addWidget(header, row, 0, 1, 3)
            row += 1
            self.sections.append((group_id, header, names))
            if group_id == "brush":
                shared = ", ".join(tool.label for tool in settings.TOOLS if tool.supports_brush)
                note = QLabel(f"<small>Shared by {shared}.</small>")
                note.setWordWrap(True)
                grid.addWidget(note, row, 0, 1, 3)
                row += 1
            for name in names:
                label = QLabel(tool_options.option(name).label)
                label.setWordWrap(True)
                self.labels[name] = label
                grid.addWidget(label, row, 0)
                control = self._rows.make(name)
                grid.addWidget(control, row, 1, Qt.AlignLeft)
                default_button = QPushButton("Default")
                default_button.setToolTip(f"Back to DEscape's own default: {self._shown(name, tool_options.default(name))}")
                self.default_buttons[name] = default_button
                grid.addWidget(default_button, row, 2)
                row += 1
        layout.addWidget(rows)

        closing = QLabel("Target always starts on Terrain.")
        closing.setWordWrap(True)
        layout.addWidget(closing)
        layout.addStretch(1)

        for name in self.controls:
            self._rows.show(name, self._values[name])
        for name in self.controls:
            self._rows.connect(name)
            self.default_buttons[name].clicked.connect(lambda _checked=False, n=name: self._reset_one(n))
        self.load_from_toolbar_button.clicked.connect(self._load_from_toolbar)
        self.reset_all_button.clicked.connect(self._reset_all)

    # -- edits ------------------------------------------------------------

    @property
    def _values(self) -> dict:
        return self._rows.values

    def _shown(self, name: str, value) -> str:
        return self._rows.shown(name, value)

    def _edited(self, name: str, value) -> None:
        self._store(name, tool_option_controls.dependents(name, value))

    def _store(self, name: str, values: dict) -> None:
        try:
            settings.set_tool_option_defaults(values)
        except ValueError as e:
            self._window._log_status(f"Tool default not saved: {e}", level=debug_log.WARNING)
            return
        self._values.update(values)
        if len(values) == 1:
            self._window.apply_tool_option_default(name, values[name])
        else:
            self._window.reset_tool_options_to(values)
        for other in values:
            if other != name or tool_options.option(name).kind == tool_options.SET:
                self._rows.show(other, self._values[other])
        self._window._log_status(f"{tool_options.option(name).label} default: {self._shown(name, values[name])}")

    def _reset_one(self, name: str) -> None:
        """Default: the schema default onto the control and through the edit path, so it prunes the entry."""
        value = tool_options.default(name)
        self._values[name] = value
        self._rows.show(name, value)
        self._edited(name, value)

    def _load_from_toolbar(self) -> None:
        try:
            settings.set_tool_option_defaults(self._window.tool_option_values())
        except ValueError as e:  # read() is canonical, so not expected
            self._window._log_status(f"Tool defaults not loaded: {e}", level=debug_log.ERROR)
            return
        self._refresh()
        self._window._log_status("Tool defaults loaded from the toolbar")

    def _reset_all(self) -> None:
        settings.reset_tool_option_defaults()
        self._window.reset_tool_options_to(tool_options.defaults())
        self._refresh()
        self._window._log_status("All tool defaults reset")

    def _refresh(self) -> None:
        self._rows.values = settings.get_tool_option_defaults()
        for name in self.controls:
            self._rows.show(name, self._values[name])
