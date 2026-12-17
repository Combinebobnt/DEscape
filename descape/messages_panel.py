"""MessagesPanel: the Messages mode left page -- six scrollable text boxes
for the scenario's Instructions/Hints/Victory/Loss/History/Scouts prose.

Dumb by design, exactly as MapOptionsPanel is: it never imports
MessagesEditModel and never touches EditHistory. It reports "the user set
field X to raw value V" through the callback it is constructed with, and the
window decides what that means.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from descape import legacy_write, scenario_compat
from descape.messages_fields import (
    MESSAGE_FIELDS,
    STRING_ID_UNSET,
    has_string_id,
    normalize_for_display,
    present_fields,
    raw_payloads,
    stored_text,
)
from descape.text_edits import ProseTextEdit
from descape.viewer_common import FontScaledWidth


class MessageTextEdit(ProseTextEdit):
    """A Messages prose box: the trigger prose editor, free to grow."""

    FIXED_HEIGHT = False


class MessagesPanel(QWidget):
    """Instructions/Hints/Victory/Loss/History/Scouts, one QGroupBox each.

    Values are raw: a text field's value is the display string (already
    normalized for a lone `\\r`/`\\n` -- see descape/messages_fields.py), an
    id field's value is the raw string-table id (STRING_ID_UNSET if unset).
    """

    # Scales with the app font (FontScaledWidth, GH #142).
    MIN_USEFUL_WIDTH = FontScaledWidth(300)

    _NO_DOCUMENT = "No map open."
    _READ_ONLY_NOTE = "Read-only for this file: nothing here can be written back."
    _SET_ID_WARNING = (
        "The game shows language-file string #{id} for this field, not the "
        "text below."
    )
    _CLEAR_ID_LABEL = "Use my text (clear string ID)"

    def __init__(self, on_message_field=None):
        super().__init__()
        self._on_message_field = on_message_field or (lambda *args: None)
        self._fields = MESSAGE_FIELDS  # the shown document's present_fields()
        # GH #139: a box's stored height in lines by key, and its store (None resets). Assigned by the window.
        self.text_box_lines = lambda key: None
        self.on_text_box_lines = lambda key, lines: None

        self._loaded = None
        self._values: dict[str, str | int] = {}
        self._editable = False
        self._read_only_reasons: dict[str, str] = {}
        self._widgets: dict[str, QWidget] = {}
        self._warning_labels: dict[str, QLabel] = {}
        self._clear_id_buttons: dict[str, QPushButton] = {}
        self._populating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.status = QLabel(self._NO_DOCUMENT)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        layout.addWidget(self.area, stretch=1)
        self._rebuild_host()

    def _rebuild_host(self) -> None:
        self.host = QWidget()
        self.host_layout = QVBoxLayout(self.host)
        self.host_layout.setContentsMargins(6, 6, 6, 6)
        self.area.setWidget(self.host)
        self._widgets = {}
        self._warning_labels = {}
        self._clear_id_buttons = {}

    # -- document state ---------------------------------------------------

    def clear_document(self) -> None:
        self._populating = True
        try:
            self._loaded = None
            self._values = {}
            self._editable = False
            self._read_only_reasons = {}
            self._rebuild_host()
            self.status.setText(self._NO_DOCUMENT)
            self.status.setToolTip("")
        finally:
            self._populating = False

    def show_scenario(
        self,
        loaded,
        values: Mapping[str, str | int] | None = None,
        editable: bool = True,
        read_only_reasons: Mapping[str, str] | None = None,
        notes: Sequence[str] = (),
    ) -> None:
        """Populate from `loaded`'s Messages section, one group box per field.

        `values` overrides individual fields' values by field_id (a text
        field id or its "<id>_id" counterpart) -- the window passes it
        whenever there are pending edits, the same reason
        MapOptionsPanel.show_scenario()'s own `values` override exists: a
        splice write never mutates the retriever it will replace, so a
        repopulate that skipped this would silently reset the form to the
        file's values while the model still held the edits.

        `editable` is a single flag, not per-field like MapOptionsPanel's --
        Messages mode has one write gate (messages_write_supported), not a
        per-row one.
        """
        if loaded is None:
            self.clear_document()
            return

        self._populating = True
        try:
            self._loaded = loaded
            retriever_map = loaded._scenario.sections["Messages"].retriever_map
            self._values = {}
            self._fields = present_fields(retriever_map)
            # TASK-520's codec, over verified spans only: an unverified legacy file shows the library's text.
            legacy = legacy_write.is_legacy(loaded) and loaded.messages_write_supported
            payloads = raw_payloads(loaded) if legacy else None
            for spec in self._fields:
                text = stored_text(loaded, spec, payloads) if legacy else retriever_map[spec.retriever].data
                display, _token = normalize_for_display(text) if isinstance(text, str) else (str(text), None)
                self._values[spec.field_id] = display
                if has_string_id(spec, retriever_map):
                    self._values[f"{spec.field_id}_id"] = retriever_map[spec.id_retriever].data
            if values:
                self._values.update({k: v for k, v in values.items() if k in self._values})
            self._editable = editable
            self._read_only_reasons = dict(read_only_reasons or {})
            self._rebuild_host()
            self._build_groups()
            text, tooltip = self._status_text(loaded, notes)
            self.status.setText(text)
            self.status.setToolTip(tooltip)
        finally:
            self._populating = False

    def _status_text(self, loaded, notes: Sequence[str]) -> tuple[str, str]:
        set_ids = sum(
            1
            for spec in self._fields
            if self._values.get(f"{spec.field_id}_id", STRING_ID_UNSET) != STRING_ID_UNSET
        )
        summary = [f"{len(self._fields)} fields — scenario {scenario_compat.display_version(loaded)}"]
        detail = list(notes)
        if not self._editable:
            summary.append("read-only")
            detail.insert(0, self._read_only_reasons.get("*", self._READ_ONLY_NOTE))
        if set_ids:
            summary.append(f"{set_ids} using a language-file string")
        return ", ".join(summary) + ".", " ".join(detail)

    # -- building the form --------------------------------------------------

    def _build_groups(self) -> None:
        for spec in self._fields:
            box = QGroupBox(spec.label)
            box_layout = QVBoxLayout(box)

            string_id = self._values.get(f"{spec.field_id}_id", STRING_ID_UNSET)
            if string_id != STRING_ID_UNSET:
                warning = QLabel(self._SET_ID_WARNING.format(id=string_id))
                warning.setWordWrap(True)
                box_layout.addWidget(warning)
                clear_button = QPushButton(self._CLEAR_ID_LABEL)
                clear_button.setEnabled(self._editable and f"{spec.field_id}_id" not in self._read_only_reasons)
                clear_button.clicked.connect(lambda _=False, s=spec: self._clear_string_id(s))
                # Stacked under the warning so the row fits the 300 px floor (GH #142).
                box_layout.addWidget(clear_button, alignment=Qt.AlignLeft)
                self._warning_labels[spec.field_id] = warning
                self._clear_id_buttons[spec.field_id] = clear_button

            editor = MessageTextEdit(str(self._values.get(spec.field_id, "")))
            editor.setEnabled(self._editable)
            tip = self._read_only_reasons.get(spec.field_id, "")
            if tip:
                editor.setToolTip(tip)
            editor.editingFinished.connect(lambda s=spec, e=editor: self._changed(s, e.toPlainText()))
            key = f"messages.{spec.field_id}"
            stored = self.text_box_lines(key)
            if stored is not None:
                editor.set_visible_lines(stored)
            editor.linesCommitted.connect(lambda lines, k=key: self.on_text_box_lines(k, lines))
            editor.linesReset.connect(lambda k=key: self.on_text_box_lines(k, None))
            box_layout.addWidget(editor)

            self._widgets[spec.field_id] = editor
            self.host_layout.addWidget(box)
        self.host_layout.addStretch(1)

    # -- reporting an edit ----------------------------------------------------

    def _changed(self, spec, value: str) -> None:
        """The one place a widget signal becomes a reported edit -- same two
        guards as MapOptionsPanel._changed(): `_populating` covers a
        programmatic populate, and the equality check stops a re-emit of the
        already-current value (e.g. tabbing through the form) from recording
        a phantom undo step."""
        if self._populating or not self._editable:
            return
        if self._values.get(spec.field_id) == value:
            return
        self._values[spec.field_id] = value
        self._on_message_field(spec.field_id, value)

    def _clear_string_id(self, spec) -> None:
        if self._populating or not self._editable:
            return
        id_field = f"{spec.field_id}_id"
        if self._values.get(id_field) == STRING_ID_UNSET:
            return
        self._values[id_field] = STRING_ID_UNSET
        self._on_message_field(id_field, STRING_ID_UNSET)

    def reset_text_box_heights(self) -> None:
        """GH #188: every box back to its default height. Reports nothing; the window clears the stored heights."""
        for widget in self._widgets.values():
            if isinstance(widget, MessageTextEdit):
                widget.set_visible_lines(widget.VISIBLE_LINES)

    # -- read access, for the window and for tests ---------------------------

    def current_values(self) -> dict[str, str | int]:
        return dict(self._values)

    def widget_for(self, field_id: str) -> QWidget | None:
        if field_id in self._widgets:
            return self._widgets[field_id]
        if field_id.endswith("_id"):
            return self._clear_id_buttons.get(field_id[: -len("_id")])
        return None
