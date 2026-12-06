"""Edit Macro's Add Call… and a call step's Edit Values: which saved macro a
call step runs, and the tile its extent's low corner lands on (`at`).

Every other loaded macro is listed by title. One the call could not run is
greyed with the reason: it calls the edited macro back (a cycle), or its own
calls do not expand (a missing or unreadable file, too deep, too many steps).
`at` is bounded to the edited macro's recorded map; landing past the map a run
targets is the run's own refusal.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from descape import macro, macro_steps, macro_store
from descape.viewer_common import _TOOL_LABELS, fit_combo_to_items

NO_CALLEE_TIP = "Save another macro first: a call runs a saved macro"


def call_step(stem: str, at: tuple[int, int]) -> macro.MacroStep:
    return macro.MacroStep(macro_steps.CALL, {"macro": stem, "at": list(at)})


def callee_refusal(mac: macro.Macro, callee: macro.Macro, resolve) -> str:
    """Why a call from `mac` to `callee` could not run, or "": a probe macro under
    `mac`'s own stem holding only that call, so a callee reaching `mac` is a cycle."""
    probe = macro.Macro(mac.name, mac.title, mac.anchor, mac.game, mac.legacy, mac.map_size, (call_step(callee.name, (0, 0)),))
    _expanded, reason = macro.expand(probe, resolve, _TOOL_LABELS.get)
    return reason


def _expanded_corner(mac: macro.Macro | None, resolve) -> tuple[int, int] | None:
    if mac is None:
        return None
    expanded, _reason = macro.expand(mac, resolve, _TOOL_LABELS.get)
    box = expanded.extent() if expanded is not None else macro.extent(mac)
    return None if box is None else (box[0], box[1])


def default_at(mac: macro.Macro, draft: list[macro.MacroStep], callee: macro.Macro, resolve) -> tuple[int, int]:
    """The callee's own recorded corner when it runs where recorded, else the
    edited draft's extent low corner (so a hill, then its cliffs, overlays), else (0, 0)."""
    corner = _expanded_corner(callee, resolve) if callee.anchor == macro.ANCHOR_RECORDED else None
    if corner is None and draft:
        corner = _expanded_corner(macro.Macro(mac.name, mac.title, mac.anchor, mac.game, mac.legacy, mac.map_size, tuple(draft)), resolve)
    corner = corner or (0, 0)
    width, height = mac.map_size
    return min(corner[0], width - 1), min(corner[1], height - 1)


class CallDialog(QDialog):
    """Add Call (`step` None) or a call step's Edit Values. `result_step` is the call step after OK, else None."""

    def __init__(self, parent, mac: macro.Macro, draft: list[macro.MacroStep], macros, resolve, step: macro.MacroStep | None = None):
        super().__init__(parent)
        self.mac, self.draft, self.resolve, self.step = mac, draft, resolve, step
        self.result_step: macro.MacroStep | None = None
        self.callees = sorted((m for m in macros if m.name != mac.name), key=lambda m: macro_store.title_key(m.title))
        self.setWindowTitle("Add Call" if step is None else "Edit Values: Run macro")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.callee_combo = QComboBox()
        model = self.callee_combo.model()
        for callee in self.callees:
            self.callee_combo.addItem(callee.title, callee.name)
            reason = callee_refusal(mac, callee, resolve)
            if reason:
                item = model.item(self.callee_combo.count() - 1)
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                item.setToolTip(f"Cannot be called: {reason}")
        current = step.data["macro"] if step is not None else None
        if current is not None and self.callee_combo.findData(current) < 0:
            state = "cannot be read" if isinstance(resolve(current), str) else "not saved"
            self.callee_combo.addItem(f"{current} ({state})", current)
            item = model.item(self.callee_combo.count() - 1)
            item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
        fit_combo_to_items(self.callee_combo)
        form.addRow("Macro:", self.callee_combo)
        row = QHBoxLayout()
        width, height = mac.map_size
        self.x_spin, self.y_spin = QSpinBox(), QSpinBox()
        # A stored `at` past the recorded map (a hand-edited file) stays in range, so an idle OK cannot move it.
        stored = step.data["at"] if step is not None else (0, 0)
        self.x_spin.setRange(0, max(width - 1, stored[0]))
        self.y_spin.setRange(0, max(height - 1, stored[1]))
        for label, spin in (("x", self.x_spin), ("y", self.y_spin)):
            row.addWidget(QLabel(label))
            row.addWidget(spin, 1)
        at_tip = "The tile the called macro's low corner lands on, on this macro's recorded map; it moves with this macro's anchor"
        at_label = QLabel("Lands at:")
        at_label.setToolTip(at_tip)
        self.x_spin.setToolTip(at_tip)
        self.y_spin.setToolTip(at_tip)
        form.addRow(at_label, row)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._ok)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        if step is not None:
            self.callee_combo.setCurrentIndex(self.callee_combo.findData(current))
            self.x_spin.setValue(step.data["at"][0])
            self.y_spin.setValue(step.data["at"][1])
        else:
            first = next((i for i in range(self.callee_combo.count()) if model.item(i).isEnabled()), -1)
            self.callee_combo.setCurrentIndex(first)
            self._place_default()
            self.callee_combo.currentIndexChanged.connect(lambda _i: self._place_default())
        self.callee_combo.currentIndexChanged.connect(lambda _i: self._sync())
        self._sync()

    def _picked(self) -> macro.Macro | None:
        name = self.callee_combo.currentData()
        return next((m for m in self.callees if m.name == name), None)

    def _place_default(self) -> None:
        callee = self._picked()
        if callee is not None:
            x, y = default_at(self.mac, self.draft, callee, self.resolve)
            self.x_spin.setValue(x)
            self.y_spin.setValue(y)

    def _sync(self) -> None:
        index = self.callee_combo.currentIndex()
        usable = index >= 0 and self.callee_combo.model().item(index).isEnabled()
        ok = self.buttons.button(QDialogButtonBox.Ok)
        ok.setEnabled(usable)
        ok.setToolTip("" if usable else NO_CALLEE_TIP if not self.callees else "Pick a macro this one can call")

    def chosen_step(self) -> macro.MacroStep | None:
        """The call step as set, or None when it is the step being edited, unchanged."""
        made = call_step(self.callee_combo.currentData(), (self.x_spin.value(), self.y_spin.value()))
        return None if made == self.step else made

    def _ok(self) -> None:
        if self.buttons.button(QDialogButtonBox.Ok).isEnabled():
            self.result_step = self.chosen_step()
            self.accept()


def edit_call(parent, mac: macro.Macro, draft, macros, resolve, step: macro.MacroStep | None = None) -> macro.MacroStep | None:
    """Add Call (`step` None) or Edit Values on call `step`; the new step, or None when cancelled or unchanged."""
    dialog = CallDialog(parent, mac, draft, macros, resolve, step)
    try:
        dialog.exec_()
        return dialog.result_step
    finally:
        dialog.deleteLater()
