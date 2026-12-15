"""Edit Macro's Edit Values: a tool step's stored inputs, never a computed result.

Editable: every Tool Options row the step's tool reads, starting from the
values a run would use (`macro.prepare_step()`), with Settings > Tools'
controls (`tool_option_controls.OptionRows`); the terrain pick and Target; the
Owner. OK stores the full resolved options with only the rows the user changed
replaced, plus any key this build ignores as it was, so a clamped value the
user never touched stays as the run resolves it. The window's own Tool Options
row and picks are never touched.

Read-only, with the reason in the tooltip: the object and its facing, the
Filters view, a row a stroke's events change mid-stroke, a place step's
Off-grid and Free placement (its stored point already used them), and, when
the macro was recorded with other game data than this window shows or the open
file holds, the terrain pick and every id row (`ID_ROWS`), whose combo entries
come from this game data.
"""

from __future__ import annotations

from PyQt5.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QGridLayout, QLabel, QVBoxLayout

from descape import game_dataset, games, macro, macro_steps, macro_unit_steps, terrain_catalog, terrain_target, tool_options
from descape.macro_dialogs import _option_label, pick_name
from descape.tool_option_controls import OptionRows, dependents, unavailable
from descape.viewer_common import _TOOL_LABELS

ID_ROWS = ("beach_terrain", "last_wall", "cliff_family", "cliff_piece")
MID_STROKE = "changes during the stroke, so it is kept as recorded"
PLACED = "the recorded point already used this, so it is kept as recorded"
NOT_EDITABLE = "kept as recorded: re-record the step to change it"
_CLIFF_CHAIN = ("cliff_family", "cliff_piece", "cliff_frame")


def editable(index: int, step: macro.MacroStep) -> bool:
    """Whether Edit Values is offered: a tool step this build can run, or another step with Tool Options rows."""
    known = macro_steps.STEP_KINDS.get(step.kind)
    if known is None or not (known.tool_step or known.option_names is not None):
        return False
    if step.kind == macro_steps.UNITS and step.data.get("op") not in macro_unit_steps.RUNNABLE:
        return False
    ready, _reason = macro.prepare_step(index, step, macro_steps.option_names_for, _TOOL_LABELS.get)
    return ready is not None and (known.tool_step or bool(ready.options))


def id_refusal(window, mac: macro.Macro) -> str:
    """Why `mac`'s ids may not be picked from this window's entries, or ""."""
    if mac.game not in games.ids():
        return f"it was recorded on a game this version does not know ({mac.game!r})"
    legacy = window._file_is_legacy()
    shown = window._shown_game_dataset()
    places = [shown] if window.scenario is None else [shown, window._file_game_dataset()]
    for here in dict.fromkeys(places):
        if game_dataset.cross_game_refusal(mac.game, mac.legacy, here, legacy, "Recorded", "edited"):
            return (
                f"Recorded with {_data_name(mac.game, mac.legacy)}; these entries come from "
                f"{_data_name(here, legacy)}, where the same ids may be other things, so this stays as recorded"
            )
    return ""


def _data_name(game: str, legacy: bool) -> str:
    return f"{games.get(game).display_name} game data" + (" for an older-format (.scn/.scx/.scx2) file" if legacy else "")


def _same(a, b) -> bool:
    """Equal as stored: a SET control reads a list where the resolved value is a tuple."""
    return (tuple(a) if isinstance(a, list) else a) == (tuple(b) if isinstance(b, list) else b)


def _locked_rows(step: macro.MacroStep, ready, id_reason: str) -> dict[str, str]:
    locked = {}
    for event in (*ready.event_options, ready.data.get("release_options") or {}):
        for name in event:
            locked[name] = MID_STROKE
    if step.kind == "place":
        locked.update(off_grid=PLACED, free_placement=PLACED)
    if id_reason:
        locked.update({name: id_reason for name in ID_ROWS if name in ready.options})
    # A cliff row's cascade resets the rows after it, so a locked later row locks the ones before.
    for later, earlier in ((2, 1), (1, 0)):
        if _CLIFF_CHAIN[later] in locked and _CLIFF_CHAIN[earlier] in ready.options:
            locked.setdefault(_CLIFF_CHAIN[earlier], locked[_CLIFF_CHAIN[later]])
    if "cliff_piece" in locked and "cliff_frame" in ready.options:
        locked.setdefault("cliff_frame", locked["cliff_piece"])
    return {name: reason for name, reason in locked.items() if name in ready.options}


class StepValuesDialog(QDialog):
    """Edit Values for draft step `index`; `result_step` is the edited step after OK, else None."""

    def __init__(self, parent, window, mac: macro.Macro, index: int, step: macro.MacroStep):
        super().__init__(parent)
        ready, reason = macro.prepare_step(index, step, macro_steps.option_names_for, _TOOL_LABELS.get)
        if ready is None:
            raise ValueError(reason)
        self.step, self.ready = step, ready
        self.result_step: macro.MacroStep | None = None
        self.changed: set[str] = set()
        id_reason = id_refusal(window, mac)
        self.locked = _locked_rows(step, ready, id_reason)
        self.setWindowTitle(f"Edit Values: {macro.step_label(index, step, _TOOL_LABELS.get)}")
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        layout.addLayout(grid)
        self.labels: dict[str, QLabel] = {}
        picks = step.data.get("picks", {})
        self.pick_combos: dict[str, QComboBox] = {}
        row = 0
        if "terrain_id" in picks:
            row = self._pick_row(grid, row, "terrain_id", "Terrain", self._terrain_entries(picks["terrain_id"]), id_reason)
        if "target" in picks:
            targets = [(pick_name("target", t) or "Terrain", t) for t in terrain_target.TARGETS]
            row = self._pick_row(grid, row, "target", "Target", targets, "")
        if "owner" in picks:
            owners = [(pick_name("owner", p), p) for p in range(macro_steps.OWNER_MAX + 1)]
            row = self._pick_row(grid, row, "owner", "Owner", owners, "")
        self.rows = OptionRows(window, dict(ready.options), self._edited)
        for name in ready.options:
            label = QLabel(_option_label(name))
            self.labels[name] = label
            grid.addWidget(label, row, 0)
            control = self.rows.make(name)
            grid.addWidget(control, row, 1)
            self.rows.show(name, self.rows.values[name])
            self.rows.connect(name)
            if name in self.locked:
                control.setEnabled(False)
                control.setToolTip(self.locked[name])
                label.setToolTip(self.locked[name])
            row += 1
        for text in self._kept_lines(picks):
            note = QLabel(text)
            note.setEnabled(False)
            note.setToolTip(NOT_EDITABLE)
            grid.addWidget(note, row, 0, 1, 2)
            row += 1
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _pick_row(self, grid: QGridLayout, row: int, key: str, text: str, entries, locked: str) -> int:
        label = QLabel(text)
        combo = QComboBox()
        for name, value in entries:
            combo.addItem(name, value)
        value = self.step.data["picks"][key]
        index = next((i for i in range(combo.count()) if combo.itemData(i) == value), -1)
        if index < 0:
            combo.addItem(unavailable(value), value)
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        if locked:
            combo.setEnabled(False)
            combo.setToolTip(locked)
            label.setToolTip(locked)
        self.labels[key] = label
        self.pick_combos[key] = combo
        grid.addWidget(label, row, 0)
        grid.addWidget(combo, row, 1)
        return row + 1

    @staticmethod
    def _terrain_entries(current) -> list[tuple[str, int]]:
        shown = [entry.id for entry in terrain_catalog.terrains() if not entry.hidden or entry.id == current]
        named = [(pick_name("terrain_id", terrain_id) or str(terrain_id), terrain_id) for terrain_id in shown]
        return sorted(named, key=lambda pair: pair[0].casefold())

    def _kept_lines(self, picks) -> list[str]:
        lines = []
        if self.step.kind == macro_steps.UNITS:
            lines.append("Units: kept as recorded")
        if "object_id" in picks:
            lines.append(f"Object: {pick_name('object_id', picks['object_id'])} (kept as recorded)")
        if "place_rotation" in picks:
            lines.append("Facing: kept as recorded")
        if "unit_filter" in picks:
            lines.append("Filters view: kept as recorded")
        return lines

    def _edited(self, name: str, value) -> None:
        updates = dependents(name, value)
        self.rows.values.update(updates)
        self.changed.update(updates)
        for other in updates:
            if other != name or tool_options.option(name).kind == tool_options.SET:
                self.rows.show(other, self.rows.values[other])

    def edited_step(self) -> macro.MacroStep | None:
        """The step with the user's changes, or None when nothing changed."""
        data = self.step.data
        picks = dict(data.get("picks", {}))
        for key, combo in self.pick_combos.items():
            picks[key] = combo.currentData()
        # A row changed and changed back is not an edit, so it cannot rewrite the step.
        changed = {name for name in self.changed if not _same(self.rows.values[name], self.ready.options[name])}
        if not changed and picks == data.get("picks", {}):
            return None
        options = dict(self.ready.options)
        options.update({name: self.rows.values[name] for name in changed})
        raw = data.get("options", {})
        # An ignored key may live only in a stroke's events, which keep it themselves.
        options.update({name: raw[name] for name in self.ready.ignored if name in raw})
        return macro.MacroStep(self.step.kind, {**data, "options": options, "picks": picks})

    def _ok(self) -> None:
        self.result_step = self.edited_step()
        self.accept()


def edit_values(parent, window, mac: macro.Macro, index: int, step: macro.MacroStep) -> macro.MacroStep | None:
    """Edit Values on draft step `index`; the edited step, or None when cancelled or unchanged."""
    dialog = StepValuesDialog(parent, window, mac, index, step)
    try:
        dialog.exec_()
        return dialog.result_step
    finally:
        dialog.deleteLater()
