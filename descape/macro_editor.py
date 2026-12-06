"""Manage Macros' Edit Steps: a modal editor over a draft of one saved macro's steps.

Move Up, Move Down, Duplicate, Remove, Edit Values
(`macro_step_values.py`) and Add Call (`macro_call_dialog.py`, a step that
runs another saved macro) change the draft; Save writes it to
the macro's own file (same stem, so the current macro, its Macros row and
anything pointing at it keep working) and Cancel or Escape drops it. The
draft holds the loaded step objects, so an untouched step saves exactly as it
was read, a row its file omits included. Positions, title, anchor and map size
are not edited here.

A step this build cannot run is kept: listed with its "[cannot run: …]" mark,
movable, removable and saved back unchanged. Nothing here goes through a
recorded handler, so editing is allowed while a recording runs.
"""

from __future__ import annotations

import dataclasses

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
)

from descape import macro, macro_call_dialog, macro_step_values, macro_steps, macro_store
from descape.macro_dialogs import step_line

EMPTY_TIP = "A macro needs at least one step. Delete it from Manage Macros instead."
UNCHANGED_TIP = "Nothing has changed yet"


class MacroEditorDialog(QDialog):
    """Edit Macro: the draft's steps, the list edits, Save and Cancel. `saved` is the written macro after Save."""

    def __init__(self, parent, window, mac: macro.Macro):
        super().__init__(parent)
        self.window_ = window
        self.mac = mac
        self.draft: list[macro.MacroStep] = list(mac.steps)
        self.saved: macro.Macro | None = None
        # Read once: a call step's line and Add Call's list name these.
        self.macros, failures = macro_store.load_all()
        self.resolve = macro_store.resolver(self.macros, failures)
        self.setWindowTitle(f'Edit Macro "{mac.title}"')
        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        self.step_list = QListWidget()
        self.step_list.setMinimumSize(360, 200)
        self.step_list.currentRowChanged.connect(lambda _row: self._sync())
        body.addWidget(self.step_list, 1)
        side = QVBoxLayout()
        self.up_button = self._button(side, "Move &Up", "Run the selected step one place earlier", lambda: self._move(-1))
        self.down_button = self._button(side, "Move Do&wn", "Run the selected step one place later", lambda: self._move(1))
        self.duplicate_button = self._button(
            side, "D&uplicate", "Repeat the selected step right after itself, at the same tiles", self._duplicate
        )
        self.remove_button = self._button(side, "&Remove", "Take the selected step out of the macro", self._remove)
        self.values_button = self._button(
            side, "Edit &Values…", "Change the selected tool step's terrain, Target, Owner and Tool Options", self._edit_values
        )
        self.call_button = self._button(
            side, "Add &Call…", "Add a step at the end that runs another saved macro", self._add_call
        )
        side.addStretch(1)
        body.addLayout(side)
        layout.addLayout(body, 1)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setVisible(False)
        layout.addWidget(self.status_label)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.Save)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._fill(0)

    def _button(self, column: QVBoxLayout, text: str, tip: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setAutoDefault(False)
        button.clicked.connect(slot)
        column.addWidget(button)
        return button

    def _fill(self, select: int) -> None:
        self.status_label.setVisible(False)
        self.step_list.blockSignals(True)
        self.step_list.clear()
        self.step_list.addItems([step_line(index, step, self.resolve) for index, step in enumerate(self.draft)])
        self.step_list.setCurrentRow(min(select, len(self.draft) - 1))
        self.step_list.blockSignals(False)
        self._sync()

    def _sync(self) -> None:
        row = self.step_list.currentRow()
        picked = 0 <= row < len(self.draft)
        self.up_button.setEnabled(picked and row > 0)
        self.down_button.setEnabled(picked and row < len(self.draft) - 1)
        self.duplicate_button.setEnabled(picked)
        self.remove_button.setEnabled(picked)
        call = picked and self.draft[row].kind == macro_steps.CALL
        offered = call or (picked and macro_step_values.editable(row, self.draft[row]))
        self.values_button.setEnabled(offered)
        self.values_button.setToolTip(
            "Change which macro the selected step runs and where it lands" if call
            else "Change the selected tool step's terrain, Target, Owner and Tool Options" if offered
            else "Only a tool step this version can run, or a call, has values to edit here; re-record any other step"
        )
        others = any(m.name != self.mac.name for m in self.macros)
        self.call_button.setEnabled(others)
        self.call_button.setToolTip(
            "Add a step at the end that runs another saved macro" if others else macro_call_dialog.NO_CALLEE_TIP
        )
        empty, unchanged = not self.draft, tuple(self.draft) == self.mac.steps
        self.save_button.setEnabled(not empty and not unchanged)
        self.save_button.setToolTip(EMPTY_TIP if empty else UNCHANGED_TIP if unchanged else "Write these steps to the macro")

    def _move(self, by: int) -> None:
        row = self.step_list.currentRow()
        to = row + by
        if 0 <= row < len(self.draft) and 0 <= to < len(self.draft):
            self.draft[row], self.draft[to] = self.draft[to], self.draft[row]
            self._fill(to)

    def _duplicate(self) -> None:
        row = self.step_list.currentRow()
        if 0 <= row < len(self.draft):
            self.draft.insert(row + 1, self.draft[row])
            self._fill(row + 1)

    def _remove(self) -> None:
        row = self.step_list.currentRow()
        if 0 <= row < len(self.draft):
            del self.draft[row]
            self._fill(row)

    def _edit_values(self) -> None:
        row = self.step_list.currentRow()
        if not (0 <= row < len(self.draft)):
            return
        step = self.draft[row]
        if step.kind == macro_steps.CALL:
            edited = macro_call_dialog.edit_call(self, self.mac, self.draft, self.macros, self.resolve, step)
        elif macro_step_values.editable(row, step):
            edited = macro_step_values.edit_values(self, self.window_, self.mac, row, step)
        else:
            return
        if edited is not None:
            self.draft[row] = edited
            self._fill(row)

    def _add_call(self) -> None:
        added = macro_call_dialog.edit_call(self, self.mac, self.draft, self.macros, self.resolve)
        if added is not None:
            self.draft.append(added)
            self._fill(len(self.draft) - 1)

    def _save(self) -> None:
        if not self.save_button.isEnabled():
            return
        try:
            edited = dataclasses.replace(self.mac, steps=tuple(self.draft))
            macro_store.save(edited)
        except (macro.MacroError, macro_store.MacroStoreError) as e:
            self.status_label.setText(f"The macro was not saved: {e}")
            self.status_label.setVisible(True)
            return
        self.saved = edited
        self.accept()


def edit_steps(parent, window, mac: macro.Macro) -> macro.Macro | None:
    """Opens the editor on `mac`; the saved macro, or None when it was cancelled."""
    dialog = MacroEditorDialog(parent, window, mac)
    try:
        dialog.exec_()
        return dialog.saved
    finally:
        dialog.deleteLater()
