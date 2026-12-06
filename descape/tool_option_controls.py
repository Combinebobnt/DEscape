"""One control per Tool Options row, as Settings > Tools and a macro step's
Edit Values build them: BOOL a check box, INT a spin box with the toolbar row's
suffix, SET a popup of checkable entries, CHOICE and ID a combo of the row's
`tool_option_bindings` entries.

`OptionRows` holds the values its controls show (`values`, a dict the owner
may read) and calls `on_edit(name, value)` for a user's change; showing a value
never calls it. A stored id this session's game data can't show gets one extra
entry, "Unavailable (<value>)": the value shows and is kept. `dependents()`
is the cliff rows' cascade: a new family clears the piece and frame, a new piece
the frame.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QAction, QCheckBox, QSpinBox, QToolButton, QWidget

from descape import cliff_catalog, tool_option_bindings, tool_options
from descape.spin_boxes import keep_cursor_before_suffix
from descape.viewer_common import FocusWheelComboBox, KeepOpenMenu

if TYPE_CHECKING:
    from descape.viewer import ViewerWindow

# Combos are this many characters wide and the set buttons' text is elided to it, so the labels take the slack (TASK-498).
CONTROL_CHARS = 14


class FocusWheelSpinBox(QSpinBox):
    """FocusWheelComboBox's rule for a spin box: the wheel scrolls the page until the box has focus."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event) -> None:  # Qt override
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


def unavailable(value: object) -> str:
    return f"Unavailable ({value})"


class SetButton(QToolButton):
    """Shows its list elided to the combos' text width, re-elided on a font change; the tooltip has it whole."""

    def __init__(self) -> None:
        super().__init__()
        self._full = ""

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def _elide(self) -> None:
        metrics = self.fontMetrics()
        self.setText(metrics.elidedText(self._full, Qt.ElideRight, metrics.horizontalAdvance("X") * CONTROL_CHARS))

    def changeEvent(self, event) -> None:  # Qt override
        super().changeEvent(event)
        if event.type() == QEvent.FontChange:
            self._elide()


def dependents(name: str, value) -> dict:
    """The rows a user's edit of `name` sets: itself, plus the cliff rows it resets."""
    if name == "cliff_family":
        # The row's family handler resets the piece but not the frame, so both go explicitly.
        return {"cliff_family": value, "cliff_piece": None, "cliff_frame": 0}
    if name == "cliff_piece":
        return {"cliff_piece": value, "cliff_frame": 0}
    return {name: value}


class OptionRows:
    """The controls for some Tool Options rows over `values`, read through `window`'s toolbar bindings."""

    def __init__(self, window: ViewerWindow, values: dict, on_edit: Callable[[str, object], None]):
        self.window = window
        self.values = values
        self.on_edit = on_edit
        self.controls: dict[str, QWidget] = {}
        self._set_actions: dict[str, dict[object, QAction]] = {}

    def make(self, name: str) -> QWidget:
        """`name`'s control, kept in `controls`; not yet showing a value or connected."""
        self.controls[name] = control = self._build(name)
        return control

    def _build(self, name: str) -> QWidget:
        spec = tool_options.option(name)
        if spec.kind == tool_options.BOOL:
            return QCheckBox()
        if spec.kind == tool_options.INT:
            spin = FocusWheelSpinBox()
            spin.setSuffix(self.suffix(name))
            keep_cursor_before_suffix(spin)
            spin.setRange(spec.minimum, spec.maximum if spec.maximum is not None else spec.minimum)
            return spin
        if spec.kind == tool_options.SET:
            button = SetButton()
            button.setPopupMode(QToolButton.InstantPopup)
            menu = KeepOpenMenu(button)
            self._set_actions[name] = {}
            for label, member in self.entries(name):
                action = QAction(label, button, checkable=True)
                menu.addAction(action)
                self._set_actions[name][member] = action
            button.setMenu(menu)
            return button
        combo = FocusWheelComboBox()
        combo.setSizeAdjustPolicy(FocusWheelComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(CONTROL_CHARS)
        # A long entry is cut in the closed box; the tooltip shows it whole.
        combo.currentIndexChanged.connect(lambda _index, box=combo: box.setToolTip(box.currentText()))
        return combo

    def suffix(self, name: str) -> str:
        return self.window.tool_option_bindings[name].widgets[0].suffix()

    def entries(self, name: str) -> list[tuple[str, object]]:
        return self.window.tool_option_bindings[name].entries(self.values)

    def connect(self, name: str) -> None:
        """A user's change on `name`'s control calls `on_edit(name, value)`."""
        spec = tool_options.option(name)
        control = self.controls[name]
        if spec.kind == tool_options.BOOL:
            control.toggled.connect(lambda checked, n=name: self.on_edit(n, checked))
        elif spec.kind == tool_options.INT:
            control.valueChanged.connect(lambda value, n=name: self.on_edit(n, value))
        elif spec.kind == tool_options.SET:
            for action in self._set_actions[name].values():
                action.toggled.connect(lambda _checked, n=name: self.on_edit(n, self.ticked(n)))
        else:
            control.currentIndexChanged.connect(lambda index, n=name, box=control: self.on_edit(n, box.itemData(index)))

    def ticked(self, name: str) -> list:
        return [member for member, action in self._set_actions[name].items() if action.isChecked()]

    def show(self, name: str, value) -> None:
        """`value` on `name`'s control, signals blocked: displaying is never an edit."""
        spec = tool_options.option(name)
        control = self.controls[name]
        if spec.kind == tool_options.SET:
            for member, action in self._set_actions[name].items():
                action.blockSignals(True)
                action.setChecked(member in value)
                action.blockSignals(False)
            control.set_full_text(self.shown(name, value))
            return
        control.blockSignals(True)
        try:
            if spec.kind == tool_options.BOOL:
                control.setChecked(value)
            elif spec.kind == tool_options.INT:
                if name == "cliff_frame":
                    control.setMaximum(self.frame_max())
                control.setValue(value)
            else:
                control.clear()
                for label, data in self.entries(name):
                    control.addItem(label, data)
                index = tool_option_bindings.find_data(control, value)
                # None with no entries is an unavailable family's "first piece": the list stays empty.
                if index < 0 and value is not None:
                    control.addItem(unavailable(value), value)
                    index = control.count() - 1
                control.setCurrentIndex(index)
                control.setToolTip(control.currentText())
        finally:
            control.blockSignals(False)

    def frame_max(self) -> int:
        const = tool_option_bindings.cliff_piece_const(self.window, self.values.get("cliff_family"), self.values.get("cliff_piece"))
        return max(0, cliff_catalog.frame_count(const) - 1) if const is not None else 0

    def shown(self, name: str, value) -> str:
        """`value` in words, for a status line and the set buttons."""
        spec = tool_options.option(name)
        if spec.kind == tool_options.BOOL:
            return "on" if value else "off"
        if spec.kind == tool_options.INT:
            return f"{value}{self.suffix(name)}"
        labels = {repr(data): label for label, data in self.entries(name)}
        if spec.kind == tool_options.SET:
            return ", ".join(labels.get(repr(member), str(member)) for member in value) or "none"
        return labels.get(repr(value), unavailable(value))
