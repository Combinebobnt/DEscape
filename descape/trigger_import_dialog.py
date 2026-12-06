"""GH #318's picker: which of a source file's triggers to import.

A checkable tree of trigger_import.SourceRow, sections as parents (checking a
header checks its section). A header imports with its section only when it is
fully checked. Import hands the checked list indices to `try_import`, which
returns a refusal or "" once the import is done; a refusal shows in the
status line and keeps the dialog open so the selection can be narrowed."""

from __future__ import annotations

from collections.abc import Callable

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
    QVBoxLayout,
)

from descape import trigger_import

UNNAMED = "(unnamed trigger)"


class TriggerImportDialog(QDialog):
    def __init__(self, source: trigger_import.ImportSource, try_import: Callable[[list[int]], str], parent=None) -> None:
        super().__init__(parent)
        self._source = source
        self._try_import = try_import
        self.setWindowTitle(f"Import Triggers from {source.path.name}")
        self.setMinimumSize(420, 360)
        layout = QVBoxLayout(self)
        self.filter_box = QLineEdit(self)
        self.filter_box.setPlaceholderText("Filter by name")
        self.filter_box.setClearButtonEnabled(True)
        self.filter_box.textChanged.connect(self._apply_filter)
        layout.addWidget(self.filter_box)
        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(["Trigger", "Conditions", "Effects"])
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for column in (1, 2):
            self.tree.header().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self._items: dict[int, QTreeWidgetItem] = {}
        self._fill()
        self.tree.itemChanged.connect(lambda *_: self._sync_import_button())
        layout.addWidget(self.tree, 1)
        picks = QHBoxLayout()
        for text, tip, slot in (
            ("Select All", "Check every trigger shown", lambda: self._check_shown(True)),
            ("Select None", "Uncheck every trigger shown", lambda: self._check_shown(False)),
            ("Select Linked", "Also check every trigger the checked ones activate, deactivate or test", self.select_linked),
        ):
            button = QPushButton(text, self)
            button.setToolTip(tip)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            picks.addWidget(button)
        picks.addStretch(1)
        layout.addLayout(picks)
        self.status = QLabel("", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.import_button = QPushButton("Import", self)
        self.import_button.setDefault(True)
        self.import_button.clicked.connect(self._on_import)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self._sync_import_button()

    def _fill(self) -> None:
        self.tree.blockSignals(True)
        grey = self.palette().color(QPalette.Disabled, QPalette.Text)
        for row in self._source.rows:
            parent = self._items.get(row.section) if row.section is not None else None
            item = QTreeWidgetItem([row.name or UNNAMED, str(row.conditions), str(row.effects)])
            item.setData(0, Qt.UserRole, row.index)
            flags = item.flags() | Qt.ItemIsUserCheckable
            item.setFlags(flags | Qt.ItemIsAutoTristate if row.divider else flags)
            item.setCheckState(0, Qt.Unchecked)
            for column in (1, 2):
                item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)
            if not row.enabled:
                item.setToolTip(0, "Disabled in the source file")
                for column in range(3):
                    item.setForeground(column, grey)
            if parent is not None:
                parent.addChild(item)
            else:
                self.tree.addTopLevelItem(item)
            self._items[row.index] = item
        self.tree.expandAll()
        self.tree.blockSignals(False)

    def checked_indices(self) -> list[int]:
        """Checked triggers' list indices, in display order. A header counts only when fully checked."""
        return [row.index for row in self._source.rows if self._items[row.index].checkState(0) == Qt.Checked]

    def set_checked(self, indices) -> None:
        """Check exactly `indices`. A header with members follows them, so naming it alone checks nothing."""
        wanted = set(indices)
        for index, item in self._items.items():
            if item.childCount() == 0:
                item.setCheckState(0, Qt.Checked if index in wanted else Qt.Unchecked)

    def _check_shown(self, on: bool) -> None:
        state = Qt.Checked if on else Qt.Unchecked
        iterator = QTreeWidgetItemIterator(self.tree)
        while (item := iterator.value()) is not None:
            if not item.isHidden() and item.childCount() == 0:
                item.setCheckState(0, state)
            iterator += 1

    def select_linked(self) -> None:
        picked = self.checked_indices()
        if not picked:
            self.status.setText("Check a trigger first: Select Linked adds the triggers it activates, deactivates or tests.")
            return
        linked = trigger_import.linked_closure(self._source, picked)
        self.set_checked(linked)
        added = len(linked - set(picked))  # not a header the closure filled
        self.status.setText(f"Added {added} linked trigger{'s' if added != 1 else ''}." if added else "No other triggers are linked.")

    def _apply_filter(self, text: str) -> None:
        """Rows whose name holds `text`; a matching section header shows its whole section."""
        needle = text.strip().casefold()

        def matches(item) -> bool:
            return not needle or needle in item.text(0).casefold()

        for item in self._items.values():
            if item.parent() is not None:
                continue
            children = [item.child(i) for i in range(item.childCount())]
            for child in children:
                child.setHidden(not (matches(item) or matches(child)))
            item.setHidden(not (matches(item) or any(not child.isHidden() for child in children)))

    def _sync_import_button(self) -> None:
        self.import_button.setEnabled(bool(self.checked_indices()))

    def _on_import(self) -> None:
        indices = self.checked_indices()
        if not indices:
            return
        reason = self._try_import(indices)
        if reason:
            self.status.setText(f"Cannot import these triggers: {reason}")
            return
        self.accept()
