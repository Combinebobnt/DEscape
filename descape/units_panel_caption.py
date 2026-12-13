"""UnitsPanel's per-file field rows: the CHOICE rows, the read-only TEXT gates and the Caption row."""

from __future__ import annotations

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QLineEdit

from descape import (
    unit_caption,
    unit_fields,
)
from descape.unit_card import _MIXED_TEXT
from descape.unit_model import capture_flag_of
from descape.unit_snapshot import _caption_or_none

# GH #186: how a CHOICE row reads its raw value. getattr and capture_flag_of
# because a test fake has neither field and a pre-1.59 unit has no capture flag.
_CHOICE_READERS = {
    "status": lambda unit: getattr(unit, "status", 2),
    "capture_flag": capture_flag_of,
}
# A stored value the row has no label for: shown, selected, never rewritten.
_OTHER_CHOICE = "Other ({value})"
# UnitFieldSpec.requires_codec_field -> why the row is disabled in a file without it.
_CODEC_FIELD_TOOLTIPS = {
    "garrisoned_in_id": "This scenario's format stores no garrison: Age of Empires (1997) units are never inside another.",
    "capture_flag": (
        "Capture Flag needs a scenario saved by the September 2026 game update (version 1.59). "
        "File > Convert to Version 1.59 upgrades a 1.58 one."
    ),
    "caption_string": "Captions need a scenario saved by AoE2:DE version 1.55 or later.",
}
_CAPTION_BREAK_TOOLTIP = "This caption has line breaks, which this one-line box cannot edit: it is kept as stored."
_GROUP_CAPTION_BREAK_TOOLTIP = "A selected unit's caption has line breaks, which this one-line box cannot edit: they are kept as stored."
_LONG_CAPTION_TOOLTIP = "This caption is longer than this box can hold: it is kept as stored."
_UNREADABLE_CAPTION_TOOLTIP = "This caption cannot be read right now: reopen the scenario to edit it."
# How a line break shows in the read-only box.
_BREAK_GLYPH = " \u21b5 "


class _UnitsPanelFieldRowsMixin:
    """UnitsPanel's rows whose content depends on the loaded file or the selection's values."""

    def _strip_choice_extras(self, spec: unit_fields.UnitFieldSpec) -> None:
        """Takes a CHOICE combo back to its spec's own items: drops a leading
        "(mixed)" and a trailing "Other (N)". Caller holds the populating guard."""
        combo = self.unit_field_editors[spec.field_id]
        if combo.count() and combo.itemData(0) is None:
            combo.removeItem(0)
        while combo.count() > len(spec.choices):
            combo.removeItem(combo.count() - 1)

    def _apply_text_gates(self) -> None:
        """Disables each read-only TEXT row whose field the loaded file does not store, with why."""
        for spec in unit_fields.FIELDS:
            gate = spec.requires_codec_field
            if spec.kind != unit_fields.TEXT or gate is None:
                continue
            supported = self._codec_field_supported(gate)
            for widget in (self.unit_field_captions[spec.field_id], self.unit_field_labels[spec.field_id]):
                widget.setEnabled(supported)
                widget.setToolTip("" if supported else _CODEC_FIELD_TOOLTIPS[gate])

    def _apply_choice_fields(self, units) -> None:
        """Populates each CHOICE row (GH #186) for the selected unit(s): the
        shared raw value's label, "Other (N)" for a shared value the spec has
        no label for, or "(mixed)", repeated as the combo's tooltip. A row
        whose field the loaded file does not store is disabled on "Default"
        with a tooltip saying why.

        Only ever called with the populating guard already held, like
        _apply_conditional_fields: every step here emits currentIndexChanged.
        """
        for spec in unit_fields.FIELDS:
            if spec.kind != unit_fields.CHOICE:
                continue
            combo = self.unit_field_editors[spec.field_id]
            self._strip_choice_extras(spec)
            gate = spec.requires_codec_field
            supported = gate is None or self._codec_field_supported(gate)
            combo.setEnabled(supported)
            self.unit_field_captions[spec.field_id].setToolTip("" if supported else _CODEC_FIELD_TOOLTIPS[gate])
            if not supported:
                # The first choice is the field's default, the only value such a file can hold.
                combo.setCurrentIndex(0)
                combo.setToolTip(_CODEC_FIELD_TOOLTIPS[gate])
                continue
            values = {_CHOICE_READERS[spec.field_id](unit) for unit in units}
            if len(values) > 1:
                combo.insertItem(0, _MIXED_TEXT, None)
                index = 0
            else:
                value = next(iter(values))
                index = combo.findData(value)
                if index < 0:
                    combo.addItem(_OTHER_CHOICE.format(value=value), value)
                    index = combo.count() - 1
            combo.setCurrentIndex(index)
            # The closed combo cuts the longest label at MIN_USEFUL_WIDTH, so the full one is on hover.
            combo.setToolTip(combo.currentText())

    # -- Caption (GH #283) -------------------------------------------------------

    def _build_caption_row(self, spec: unit_fields.UnitFieldSpec) -> QLineEdit:
        """The one-line Caption box. It commits on editingFinished, and only a
        typed change: tabbing through or leaving a "(mixed)" box records nothing."""
        edit = QLineEdit()
        edit.editingFinished.connect(lambda s=spec: self._caption_committed(s))
        self.unit_caption_edit = edit
        self._caption_spec = spec
        # ((player, reference_id), unit) for each unit the box was filled for: a late
        # commit applies to those very units, not to the selection or document open by then.
        self._caption_keys: tuple = ()
        return edit

    def _caption_committed(self, spec: unit_fields.UnitFieldSpec) -> None:
        edit = self.unit_caption_edit
        if self._populating or edit.isReadOnly() or not edit.isModified() or not self._caption_keys:
            return
        edit.setModified(False)
        self._field_changed(spec, (self._caption_keys, edit.text()))

    def _flush_caption(self) -> None:
        """A typed, uncommitted caption about to be overwritten by a populate
        (a map click changed the selection first) is committed afterwards, to
        the units it was typed for."""
        edit = self.unit_caption_edit
        if edit.isReadOnly() or not edit.isModified() or not self._caption_keys:
            return
        edit.setModified(False)
        pending = (self._caption_keys, edit.text())
        spec = self._caption_spec
        QTimer.singleShot(0, lambda: self._on_unit_field(spec, pending))

    def _apply_caption_field(self, entries) -> None:
        """Fills the Caption box for the selected unit(s): the shared caption,
        or an empty box with a "(mixed)" placeholder. Read-only, with a tooltip,
        where a caption holds a line break, and disabled in a file with no
        caption field. Called with the populating guard held; None clears it."""
        edit = self.unit_caption_edit
        self._flush_caption()
        gate = self._caption_spec.requires_codec_field
        supported = entries is not None and self._codec_field_supported(gate)
        edit.setEnabled(supported)
        edit.setReadOnly(False)
        edit.setPlaceholderText("")
        edit.setText("")
        tooltip = "" if supported or entries is None else _CODEC_FIELD_TOOLTIPS[gate]
        self.unit_field_captions["caption_string"].setToolTip(tooltip)
        self._caption_keys = ()
        if not supported:
            edit.setToolTip(tooltip)
            return
        stored = [_caption_or_none(entry.unit) for entry in entries]
        texts = {text or "" for text in stored}
        if None in stored:
            # Unreadable here (a later load poisoned Unit): never let a commit write over it.
            edit.setReadOnly(True)
            edit.setToolTip(_UNREADABLE_CAPTION_TOOLTIP)
        elif any(unit_caption.has_line_break(text) for text in texts):
            edit.setReadOnly(True)
            edit.setToolTip(_CAPTION_BREAK_TOOLTIP if len(entries) == 1 else _GROUP_CAPTION_BREAK_TOOLTIP)
        elif any(len(text) > edit.maxLength() for text in texts):
            edit.setReadOnly(True)
            edit.setToolTip(_LONG_CAPTION_TOOLTIP)
        else:
            edit.setToolTip("")
        if len(texts) == 1:
            text = next(iter(texts))
            edit.setText(text.replace("\r\n", _BREAK_GLYPH).replace("\r", _BREAK_GLYPH).replace("\n", _BREAK_GLYPH))
            edit.setCursorPosition(0)
        else:
            edit.setPlaceholderText(_MIXED_TEXT)
        edit.setModified(False)
        self._caption_keys = tuple(((entry.player_id, entry.unit.reference_id), entry.unit) for entry in entries)
