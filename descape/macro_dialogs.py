"""Tools > Macros' dialogs: the save prompt a stopped recording shows, and
Manage Macros (rename, edit steps, delete, anchor, run; the step editor is `macro_editor.py`).

The save prompt offers the first free "Macro N", and a blank title keeps it.
A title another macro has asks Yes/No to replace it, as Save as Prefab does,
and Replace writes into that macro's file. Recording nothing saves nothing
and shows no prompt.

The manager is modal, so nothing goes stale behind it. Each macro's steps are
listed with what a run would do to a stored option the build has moved on
from: "(default)" for a row it lacks, "(ignored)" for one this build dropped,
"(clamped)" for a value outside the row's range. Files that do not load are
listed at the bottom.

Kept out of the viewer family: this module is Qt, but owns no window state
beyond the current macro (`window._macro_current`) and the "any macro saved"
flag the Run action's gate reads (`window._macro_any`).
"""

from __future__ import annotations

import dataclasses

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from descape import (
    macro,
    macro_keybinds,
    macro_steps,
    macro_store,
    mirror_tools,
    object_catalog,
    place_random,
    store_names,
    terrain_target,
    tool_options,
)
from descape.terrain_palette import name_for_terrain_id
from descape.viewer_common import _TOOL_LABELS

ANCHOR_CHOICES = (
    ("At the hovered tile", macro.ANCHOR_CURSOR),
    ("Where it was recorded", macro.ANCHOR_RECORDED),
)
_TARGET_NAMES = {terrain_target.LAYER: "Layer", terrain_target.CLEAR: "Clear layer"}
_PREVIEW_NAME = "recording"


def pick_name(key: str, value) -> str | None:
    """A step's pick for a reader: the terrain's or object's name, a Target other than Terrain, the Owner."""
    if key == "terrain_id" and isinstance(value, int):
        return name_for_terrain_id(value)
    if key == "target":
        return _TARGET_NAMES.get(value)
    if key == "object_id" and isinstance(value, int):
        random = place_random.RANDOM_PICKS.get(value)
        return random.label if random else object_catalog.name_for(object_catalog.objects(), value) or f"object {value}"
    if key == "owner" and isinstance(value, int):
        return "GAIA" if value == 0 else f"Player {value}"
    if key == "mirror_mode":
        mode = mirror_tools.MODE_BY_ID.get(value)
        return mode.label if mode else None
    if key == "mirror_slice":
        mode = mirror_tools.MODE_BY_ID.get(value[0])
        return mode.slice_labels[value[1]] if mode and value[1] < len(mode.slice_labels) else None
    return None


def step_lines(mac: macro.Macro, resolve=None) -> list[str]:
    """One line per step, marked with what a run does to a stored option this
    build reads differently. A call step names the macro `resolve` finds for it."""
    return [step_line(index, step, resolve) for index, step in enumerate(mac.steps)]


def step_line(index: int, step: macro.MacroStep, resolve=None) -> str:
    """Step `index`'s line, marked "[cannot run: …]" when it refuses on its own, else with its option marks.
    A call step's line names its macro's current title (`macro_store.resolver()`), or says it is not saved or unreadable."""
    if step.kind == macro_steps.CALL:
        found = resolve(step.data["macro"]) if resolve is not None else None
        if isinstance(found, str):
            return f'{index + 1}. Run macro file "{step.data["macro"]}"  [cannot run: it cannot be read: {found}]'
        title = found.title if found is not None else None
        return macro.step_text(index, step, _TOOL_LABELS.get, lambda key, _value: title if key == "macro" else None)
    line = macro.step_text(index, step, _TOOL_LABELS.get, pick_name)
    ready, reason = macro.prepare_step(index, step, macro_steps.option_names_for, _TOOL_LABELS.get)
    if ready is None:
        return f"{line}  [cannot run: {reason}]"
    marks = [
        *(f"{_option_label(name)} (default)" for name in ready.defaulted),
        *(f"{_option_label(name)} (ignored)" for name in ready.ignored),
        *(f"{_option_label(name)} (clamped)" for name in ready.clamped),
    ]
    return f"{line}  [{', '.join(marks)}]" if marks else line


def where_text(window, mac: macro.Macro, resolve) -> str:
    """`macro.anchor_text()` over `mac`'s expanded extent; a call that does not resolve counts as no tiles."""
    expanded, _reason = window.macro_expansion(mac, resolve)
    return macro.anchor_text(expanded.extent() if expanded is not None else macro.extent(mac), mac.anchor)


def _option_label(name: str) -> str:
    spec = tool_options.BY_NAME.get(name)
    return spec.label if spec is not None else name


def _anchor_combo(anchor: str) -> QComboBox:
    combo = QComboBox()
    for label, value in ANCHOR_CHOICES:
        combo.addItem(label, value)
    combo.setCurrentIndex(combo.findData(anchor))
    combo.setToolTip("Where Run Macro Here lands the macro: its low corner on the hovered tile, or where it was recorded")
    return combo


HISTORY = "history"


class SaveMacroDialog(QDialog):
    """Title, anchor, the steps and what was not recorded; Save, Discard and, when
    the recording can go on (a quit, or Record Macro's own stop), Cancel. Steps
    taken from the History window (`source` HISTORY) lose nothing unsaved, so
    Cancel stands in for Discard and Escape needs no confirm."""

    SAVE, DISCARD, CANCEL, ESCAPED = "save", "discard", "cancel", "escaped"

    def __init__(
        self,
        parent,
        recording,
        default_title: str,
        cancellable: bool,
        typed: str | None = None,
        anchor: str = macro.ANCHOR_CURSOR,
        source: str = "recording",
    ):
        super().__init__(parent)
        history = source == HISTORY
        self.setWindowTitle("Save Steps as Macro" if history else "Save Macro")
        # Escape or the close button: Cancel when there is one, else a confirmed Discard.
        self.choice = self.CANCEL if cancellable or history else self.ESCAPED
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Title:"))
        self.title_edit = QLineEdit(default_title if typed is None else typed)
        self.title_edit.setPlaceholderText(default_title)
        self.title_edit.selectAll()
        row.addWidget(self.title_edit, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Run it:"))
        self.anchor_combo = _anchor_combo(anchor)
        row.addWidget(self.anchor_combo, 1)
        layout.addLayout(row)
        preview = macro.Macro(
            _PREVIEW_NAME, default_title, macro.ANCHOR_CURSOR, recording.game, recording.legacy,
            recording.map_size, recording.steps,
        )
        self.step_list = QListWidget()
        self.step_list.addItems(macro.describe_steps(preview, _TOOL_LABELS.get, pick_name))
        self.step_list.setMinimumSize(360, 120)
        layout.addWidget(self.step_list, 1)
        self.unrecorded_label = QLabel(recording.unrecorded_text("Not saved" if history else "Not recorded"))
        self.unrecorded_label.setWordWrap(True)
        self.unrecorded_label.setVisible(bool(recording.unrecorded))
        layout.addWidget(self.unrecorded_label)
        buttons = QDialogButtonBox()
        save = buttons.addButton("&Save", QDialogButtonBox.AcceptRole)
        save.setDefault(True)
        if not history:
            buttons.addButton("&Discard", QDialogButtonBox.DestructiveRole).clicked.connect(lambda: self._finish(self.DISCARD))
        if cancellable or history:
            buttons.addButton(QDialogButtonBox.Cancel).clicked.connect(lambda: self._finish(self.CANCEL))
        buttons.accepted.connect(lambda: self._finish(self.SAVE))
        layout.addWidget(buttons)
        self.title_edit.setFocus()

    def _finish(self, choice: str) -> None:
        self.choice = choice
        if choice == self.SAVE:
            self.accept()
        else:
            self.reject()

    def ask(self) -> str:
        self.exec_()
        return self.choice

    def title(self) -> str:
        return self.title_edit.text().strip() or self.title_edit.placeholderText()

    def anchor(self) -> str:
        return self.anchor_combo.currentData()


def prompt_save(window, recording, cancellable: bool = False, source: str = "recording") -> bool:
    """Offers to save a stopped (or, when `cancellable`, a still-running) recording,
    or (`source` HISTORY) steps taken from the History window.
    False only when a `cancellable` or History prompt was cancelled."""
    if not recording.steps and source == HISTORY:
        window._log_status("Save as Macro: none of the selected edits can be saved as macro steps")
        return False
    if not recording.steps:
        missed = f" {recording.unrecorded_text()}" if recording.unrecorded else ""
        window._log_status(f"Macro recording stopped with no steps; nothing saved.{missed}")
        return True
    macros, _failures = macro_store.load_all()
    default = macro_store.default_title([m.title for m in macros])
    typed, anchor = None, macro.ANCHOR_CURSOR
    while True:
        dialog = SaveMacroDialog(window, recording, default, cancellable, typed, anchor, source)
        choice = dialog.ask()
        # Asked again after a refusal or a declined discard: what the user typed and picked stays.
        typed, anchor = dialog.title_edit.text(), dialog.anchor()
        if choice == SaveMacroDialog.ESCAPED:
            count = len(recording.steps)
            text = f"Discard the recorded macro ({count} step{'' if count == 1 else 's'})?"
            buttons = QMessageBox.Discard | QMessageBox.No
            if QMessageBox.question(window, "Save Macro", text, buttons, QMessageBox.No) != QMessageBox.Discard:
                continue
            choice = SaveMacroDialog.DISCARD
        if choice != SaveMacroDialog.SAVE:
            if choice == SaveMacroDialog.DISCARD:
                window._log_status("Macro recording discarded")
            return choice == SaveMacroDialog.DISCARD
        title, anchor = dialog.title(), dialog.anchor()
        problem = store_names.name_problem(title, macro.NOUN)
        if problem:
            QMessageBox.warning(window, "Save Macro", problem)
            continue
        owner = macro_store.find_by_title(title, macros)
        if owner is not None:
            text = f'A macro named "{owner.title}" already exists. Replace it?'
            if QMessageBox.question(window, "Replace Macro", text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                continue
            name = owner.name
        else:
            name = macro_store.new_name(title)
        try:
            saved = macro.Macro(name, title, anchor, recording.game, recording.legacy, recording.map_size, recording.steps)
            macro_store.save(saved)
        except (macro.MacroError, macro_store.MacroStoreError) as e:
            QMessageBox.warning(window, "Save Macro", f"The macro was not saved: {e}")
            continue
        set_current(window, saved.name)
        _sync_keybinds(window)
        count = len(saved.steps)
        if source == HISTORY:
            window._log_status(f'Saved macro "{saved.title}" from {count} history step{"" if count == 1 else "s"}')
        else:
            window._log_status(f'Saved macro "{saved.title}" ({count} step{"" if count == 1 else "s"})')
        return True


def set_current(window, name: str | None) -> None:
    """Run Macro Here's macro for the rest of the session; None falls back to the newest file."""
    window._macro_current = name
    window._macro_any = name is not None or bool(macro_store.existing_names())
    window._update_tool_enabled()


def _sync_keybinds(window) -> None:
    from descape import macro_menu  # imports this module

    macro_menu.sync_keybinds(window)


class ManageMacrosDialog(QDialog):
    """Every saved macro: its steps, its anchor, Rename, Delete and the two runs."""

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        self.run_request: tuple[macro.Macro, bool] | None = None
        self.setWindowTitle("Manage Macros")
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        self.macro_list = QListWidget()
        self.macro_list.setMinimumWidth(180)
        self.macro_list.currentRowChanged.connect(self._picked)
        self.macro_list.itemDoubleClicked.connect(lambda _item: self._edit_steps())
        left.addWidget(self.macro_list, 1)
        self.failure_label = QLabel()
        self.failure_label.setWordWrap(True)
        self.failure_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        left.addWidget(self.failure_label)
        layout.addLayout(left, 1)
        right = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("Run it:"))
        self.anchor_combo = _anchor_combo(macro.ANCHOR_CURSOR)
        self.anchor_combo.activated.connect(self._anchor_changed)
        row.addWidget(self.anchor_combo, 1)
        right.addLayout(row)
        self.where_label = QLabel()
        right.addWidget(self.where_label)
        self.step_list = QListWidget()
        self.step_list.setMinimumSize(360, 200)
        right.addWidget(self.step_list, 1)
        buttons = QHBoxLayout()
        self.rename_button = self._button(buttons, "&Rename…", "Give the selected macro a new title", self._rename)
        self.edit_button = self._button(
            buttons, "&Edit Steps…", "Reorder, repeat or remove the selected macro's steps", self._edit_steps
        )
        self.delete_button = self._button(buttons, "&Delete…", "Delete the selected macro's file", self._delete)
        buttons.addStretch(1)
        self.run_here_button = self._button(
            buttons, "Run &Here", "Close and run it at the hovered tile (or the selected region's corner)", lambda: self._run(False)
        )
        self.run_recorded_button = self._button(
            buttons, "Run Where Re&corded", "Close and run it at the tiles it was recorded on", lambda: self._run(True)
        )
        self._button(buttons, "Close", "Close this window", self.reject)
        right.addLayout(buttons)
        layout.addLayout(right, 2)
        self.macros: list[macro.Macro] = []
        self.reload(window._macro_current)

    def _button(self, row: QHBoxLayout, text: str, tip: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setAutoDefault(False)
        button.clicked.connect(slot)
        row.addWidget(button)
        return button

    def reload(self, select: str | None = None) -> None:
        self.macros, failures = macro_store.load_all()
        self.resolve = macro_store.resolver(self.macros, failures)
        self.macros.sort(key=lambda m: macro_store.title_key(m.title))
        self.macro_list.blockSignals(True)
        self.macro_list.clear()
        for mac in self.macros:
            item = QListWidgetItem(mac.title)
            item.setData(Qt.UserRole, mac.name)
            self.macro_list.addItem(item)
        names = [m.name for m in self.macros]
        self.macro_list.setCurrentRow(names.index(select) if select in names else 0 if names else -1)
        self.macro_list.blockSignals(False)
        self._show_selected()
        lines = [f"Could not read {f.name}: {f.reason}" for f in failures]
        if not self.macros:
            lines.insert(0, "No macros saved yet: Tools > Record Macro starts one.")
        self.failure_label.setText("\n".join(lines))
        self.failure_label.setVisible(bool(lines))

    def selected(self) -> macro.Macro | None:
        row = self.macro_list.currentRow()
        return self.macros[row] if 0 <= row < len(self.macros) else None

    def _show_selected(self, _row: int = -1) -> None:
        mac = self.selected()
        widgets = (self.anchor_combo, self.rename_button, self.edit_button, self.delete_button)
        for widget in (*widgets, self.run_here_button, self.run_recorded_button):
            widget.setEnabled(mac is not None)
        self.step_list.clear()
        if mac is None:
            self.where_label.clear()
            return
        self.anchor_combo.setCurrentIndex(self.anchor_combo.findData(mac.anchor))
        w, h = mac.map_size
        self.where_label.setText(f"{where_text(self.window_, mac, self.resolve)}. Recorded on a {w}x{h} map.")
        self.step_list.addItems(step_lines(mac, self.resolve))

    def _picked(self, _row: int) -> None:
        """A user's pick makes the macro current; a reload's own selection does not, so the newest-file fallback holds."""
        self._show_selected()
        if (mac := self.selected()) is not None:
            self.window_._macro_current = mac.name

    def _anchor_changed(self, _index: int) -> None:
        mac = self.selected()
        if mac is None or self.anchor_combo.currentData() == mac.anchor:
            return
        try:
            macro_store.save(dataclasses.replace(mac, anchor=self.anchor_combo.currentData()))
        except macro_store.MacroStoreError as e:
            QMessageBox.warning(self, "Manage Macros", f"The anchor was not changed: {e}")
        self.reload(mac.name)

    def _rename(self) -> None:
        mac = self.selected()
        if mac is None:
            return
        title, ok = QInputDialog.getText(self, "Rename Macro", "New title:", text=mac.title)
        if not ok or not title.strip() or title.strip() == mac.title:
            return
        try:
            macro_store.rename(mac.name, title)
        except macro_store.MacroTitleTaken:
            QMessageBox.warning(self, "Rename Macro", f'Another macro is already named "{title.strip()}".')
        except (macro.MacroError, macro_store.MacroStoreError) as e:
            QMessageBox.warning(self, "Rename Macro", f"The macro was not renamed: {e}")
        self.reload(mac.name)

    def _edit_steps(self) -> None:
        from descape import macro_editor

        mac = self.selected()
        if mac is None:
            return
        saved = macro_editor.edit_steps(self, self.window_, mac)
        if saved is not None:
            self.reload(saved.name)
            self.window_._log_status(f'Saved macro "{saved.title}" ({len(saved.steps)} step{"" if len(saved.steps) == 1 else "s"})')

    def _delete(self) -> None:
        mac = self.selected()
        if mac is None:
            return
        text = f'Delete the macro "{mac.title}"? This removes its file.'
        callers = macro_store.callers(mac.name, self.macros)
        if callers:
            names = ", ".join(caller.title for caller in callers)
            count = "1 macro calls" if len(callers) == 1 else f"{len(callers)} macros call"
            them = "it" if len(callers) == 1 else "they"
            text = (
                f'Delete the macro "{mac.title}"? {count} it ({names}); '
                f"{them} will refuse to run until that step is removed."
            )
        if QMessageBox.question(self, "Delete Macro", text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            macro_store.delete(mac.name)
        except macro_store.MacroStoreError as e:
            QMessageBox.warning(self, "Delete Macro", str(e))
            return
        macro_keybinds.forget(mac.name)
        if self.window_._macro_current == mac.name:
            self.window_._macro_current = None
        self.reload()
        self.window_._log_status(f'Deleted macro "{mac.title}"')

    def _run(self, where_recorded: bool) -> None:
        mac = self.selected()
        if mac is not None:
            self.window_._macro_current = mac.name
            self.run_request = (mac, where_recorded)
            self.accept()


def manage(window) -> None:
    """Tools > Manage Macros…: the modal manager, then the run it asked for, if any."""
    dialog = ManageMacrosDialog(window)
    try:
        dialog.exec_()
        request = dialog.run_request
    finally:
        set_current(window, window._macro_current)
        dialog.deleteLater()
    _sync_keybinds(window)  # a rename or delete changes the Keybinds rows
    if request is not None:
        mac, where_recorded = request
        if where_recorded:
            mac = dataclasses.replace(mac, anchor=macro.ANCHOR_RECORDED)
        window.run_macro(mac)
