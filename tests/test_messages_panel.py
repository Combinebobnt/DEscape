"""Coverage for MessagesPanel, standalone -- no ViewerWindow needed.

Unlike MapOptionsPanel/TriggerPanel's own tests, this one never builds a full
offscreen ViewerWindow: MessagesPanel takes a LoadedScenario directly and has
no splitter/mode-combo geometry to assert on, so a bare QApplication plus the
panel is enough. Messages mode is already wired into viewer.py; an
in-window test analogous to test_diplomacy_panel.py's has not been added yet.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "descape" / "templates" / "blank_120x120.aoe2scenario"
F7_YORK_PATH = Path(__file__).resolve().parent.parent / "examples" / "F7_3_York (865).aoe2scenario"


def _panel(loaded=None, **kwargs):
    from descape.messages_panel import MessagesPanel

    conftest.ensure_qapp()
    panel = MessagesPanel()
    if loaded is not None:
        panel.show_scenario(loaded, **kwargs)
    return panel


def _loaded(path=FIXTURE_PATH):
    from descape.scenario_io import load_map_and_units

    return load_map_and_units(path)


def test_clear_document_shows_no_document_status() -> None:
    panel = _panel()
    assert panel.status.text() == panel._NO_DOCUMENT


def test_show_scenario_builds_a_widget_per_field() -> None:
    from descape.messages_fields import MESSAGE_FIELDS

    panel = _panel(_loaded(), editable=True)
    for spec in MESSAGE_FIELDS:
        widget = panel.widget_for(spec.field_id)
        assert widget is not None
        assert widget.toPlainText() == panel.current_values()[spec.field_id]


def test_browsing_every_field_reports_no_edit() -> None:
    """Same load-bearing shape as MapOptionsPanel's own
    test_browsing_every_row_reports_no_edit: focusing and leaving a field
    with its own current text (editingFinished fires on focus-out whether or
    not the text changed) must not fire the callback -- a phantom record
    would dirty a document nothing was ever done to."""
    from descape.messages_fields import MESSAGE_FIELDS

    calls = []
    panel = _panel(_loaded(), editable=True)
    panel._on_message_field = lambda *args: calls.append(args)
    for spec in MESSAGE_FIELDS:
        widget = panel.widget_for(spec.field_id)
        widget.setPlainText(widget.toPlainText())
        widget.editingFinished.emit()
    assert calls == []


def test_typing_does_not_fire_the_callback_until_focus_is_lost() -> None:
    """The bug this guards against: QPlainTextEdit's only built-in signal is
    textChanged, which fires per keystroke -- wiring the callback straight to
    it would push one undo record (and one status-log line) per character
    typed. MessageTextEdit's editingFinished is the fix; this pins that
    setPlainText() alone (textChanged's trigger) does nothing on its own."""
    calls = []
    panel = _panel(_loaded(), editable=True)
    panel._on_message_field = lambda *args: calls.append(args)
    widget = panel.widget_for("hints")
    widget.setPlainText("a brand new hint")
    assert calls == []


def test_editing_a_field_reports_exactly_one_edit() -> None:
    calls = []
    panel = _panel(_loaded(), editable=True)
    panel._on_message_field = lambda *args: calls.append(args)
    widget = panel.widget_for("hints")
    widget.setPlainText("a brand new hint")
    widget.editingFinished.emit()
    assert calls == [("hints", "a brand new hint")]
    assert panel.current_values()["hints"] == "a brand new hint"


def test_an_editor_can_grow_and_a_popup_focus_out_reports_no_edit() -> None:
    """A Messages box takes a minimum height, not the trigger form's pinned
    band, and a context menu opening over it is not the user leaving it."""
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QFocusEvent

    calls = []
    panel = _panel(_loaded(), editable=True)
    panel._on_message_field = lambda *args: calls.append(args)
    widget = panel.widget_for("hints")
    assert widget.maximumHeight() != widget.minimumHeight()
    widget.setPlainText("a brand new hint")
    widget.focusOutEvent(QFocusEvent(QEvent.FocusOut, Qt.PopupFocusReason))
    assert calls == []


def test_read_only_disables_every_editor() -> None:
    panel = _panel(_loaded(), editable=False)
    from descape.messages_fields import MESSAGE_FIELDS

    for spec in MESSAGE_FIELDS:
        assert not panel.widget_for(spec.field_id).isEnabled()


def test_values_override_shows_pending_edits() -> None:
    panel = _panel(_loaded(), editable=True, values={"hints": "pending text"})
    assert panel.widget_for("hints").toPlainText() == "pending text"


def test_clear_document_after_a_scenario_resets_status() -> None:
    panel = _panel(_loaded(), editable=True)
    panel.show_scenario(None)
    assert panel.status.text() == panel._NO_DOCUMENT
    assert panel.widget_for("hints") is None


# -- set string id warning row (corpus-only: no shipped fixture has one) ----


def _requires_york():
    if not F7_YORK_PATH.exists():
        pytest.skip("examples/ corpus not present")
    return _loaded(F7_YORK_PATH)


def _check_set_string_id_shows_a_warning_and_clear_button(loaded) -> None:
    panel = _panel(loaded, editable=True)
    assert panel.widget_for("hints_id") is not None  # the clear button
    assert "hints" in panel._warning_labels


def _check_clearing_a_string_id_reports_the_id_field_edit(loaded) -> None:
    calls = []
    panel = _panel(loaded, editable=True)
    panel._on_message_field = lambda *args: calls.append(args)
    from descape.messages_fields import STRING_ID_UNSET

    panel.widget_for("hints_id").click()
    assert calls == [("hints_id", STRING_ID_UNSET)]


@pytest.mark.corpus
def test_set_string_id_shows_a_warning_and_clear_button() -> None:
    _check_set_string_id_shows_a_warning_and_clear_button(_requires_york())


@pytest.mark.corpus
def test_clearing_a_string_id_reports_the_id_field_edit() -> None:
    _check_clearing_a_string_id_reports_the_id_field_edit(_requires_york())


@pytest.mark.test_map
def test_set_string_id_shows_a_warning_and_clear_button_on_the_test_map() -> None:
    _check_set_string_id_shows_a_warning_and_clear_button(_test_map())


@pytest.mark.test_map
def test_clearing_a_string_id_reports_the_id_field_edit_on_the_test_map() -> None:
    _check_clearing_a_string_id_reports_the_id_field_edit(_test_map())


def _test_map():
    from descape.messages_fields import STRING_ID_UNSET
    from descape.messages_model import MessagesEditModel

    loaded = _loaded(conftest.TEST_MAP_PATH)
    assert MessagesEditModel(loaded).current_value("hints_id") != STRING_ID_UNSET, "the map's hints string id is unset"
    return loaded


@pytest.mark.corpus
def test_no_set_id_shows_no_warning_row() -> None:
    panel = _panel(_loaded(), editable=True)
    assert panel.widget_for("hints_id") is None
    assert "hints" not in panel._warning_labels


# -- GH #139: the height grip -------------------------------------------------


def test_a_stored_height_is_applied_per_field_and_a_drag_reports_once() -> None:
    from PyQt5.QtWidgets import QApplication
    from test_text_edits import _drag

    from descape.messages_panel import MessagesPanel

    conftest.ensure_qapp()
    panel = MessagesPanel()
    stored = {"messages.hints": 10}
    reported = []
    panel.text_box_lines = stored.get
    panel.on_text_box_lines = lambda key, lines: reported.append((key, lines))
    panel.resize(340, 900)
    panel.show_scenario(_loaded(), editable=True)
    panel.show()
    QApplication.processEvents()
    hints = panel.widget_for("hints")
    assert hints.visible_lines() == 10
    assert panel.widget_for("victory").visible_lines() == hints.VISIBLE_LINES

    _drag(hints.grip(), 2)
    assert reported == [("messages.hints", 12)]
    panel.close()


def test_reset_returns_every_box_to_its_default_and_reports_nothing() -> None:
    """GH #188: the window clears the stored heights itself, once."""
    from PyQt5.QtWidgets import QApplication

    from descape.messages_panel import MessagesPanel, MessageTextEdit

    conftest.ensure_qapp()
    panel = MessagesPanel()
    reported = []
    panel.text_box_lines = {"messages.hints": 10, "messages.victory": 14}.get
    panel.on_text_box_lines = lambda key, lines: reported.append((key, lines))
    panel.resize(340, 900)
    panel.show_scenario(_loaded(), editable=True)
    panel.show()
    QApplication.processEvents()
    assert panel.widget_for("victory").visible_lines() == 14

    panel.reset_text_box_heights()
    boxes = [w for w in panel._widgets.values() if isinstance(w, MessageTextEdit)]
    assert boxes and all(box.visible_lines() == MessageTextEdit.VISIBLE_LINES for box in boxes)
    assert reported == []
    panel.close()


@pytest.mark.parametrize("pane", [900, 2400], ids=["pane short", "pane with room"])
@pytest.mark.parametrize("lines", [-3, -4, 5], ids=["shorter", "to MIN_LINES", "taller"])
def test_a_messages_box_follows_its_grip_both_ways(lines: int, pane: int) -> None:
    """A Messages box only takes a minimum height, so its layout has to
    follow the band down as well as up, or a drag shorter does nothing. With
    room to spare a box would otherwise sit at QPlainTextEdit's own size hint,
    or at its minimumSizeHint, which a layout expands the size hint to."""
    from PyQt5.QtWidgets import QApplication
    from test_text_edits import _drag

    panel = _panel(_loaded(), editable=True)
    panel.resize(340, pane)
    panel.show()
    QApplication.processEvents()
    hints = panel.widget_for("hints")
    before = hints.height()
    _drag(hints.grip(), lines)
    # Box, group box, host and scroll area each re-lay out in a later pass.
    for _ in range(5):
        QApplication.processEvents()
    assert hints.visible_lines() == hints.VISIBLE_LINES + lines
    assert hints.height() - before == lines * hints.fontMetrics().lineSpacing()
    panel.close()


@pytest.mark.parametrize("size", [(1000, 600), (2560, 1440)], ids=["small window", "maximised-size window"])
def test_each_messages_box_follows_its_grip_both_ways_in_the_window(size: tuple[int, int]) -> None:
    """TASK-165 step 4: Messages mode of a shown window, small and at a
    maximised screen's size. Pass conditions, for each of the six boxes in turn:
    - dragged 4 lines down it shows 10 lines and is 4 line heights taller;
    - dragged 6 lines back up it shows 4 lines and is 2 line heights shorter
      than it started;
    - after each drag every box sits inside its own group frame, and no two
      frames overlap."""
    from itertools import pairwise

    from PyQt5.QtWidgets import QApplication
    from test_text_edits import _drag

    from descape.messages_fields import MESSAGE_FIELDS

    def settle() -> None:
        for _ in range(5):
            QApplication.processEvents()

    def assert_frames_apart() -> None:
        frames = [panel.widget_for(spec.field_id).parentWidget() for spec in MESSAGE_FIELDS]
        for spec, frame in zip(MESSAGE_FIELDS, frames, strict=True):
            box = panel.widget_for(spec.field_id)
            assert frame.rect().contains(box.geometry()), (spec.field_id, frame.rect(), box.geometry())
        for upper, lower in pairwise(frames):
            assert upper.geometry().bottom() < lower.geometry().top(), (upper.title(), lower.title())

    window = conftest.shown_window(*size)
    try:
        window.load_scenario(FIXTURE_PATH)
        window.mode_combo.setCurrentText("Messages")
        settle()
        assert (window.width(), window.height()) == size
        panel = window.messages_panel
        assert len(MESSAGE_FIELDS) == 6
        for spec in MESSAGE_FIELDS:
            box = panel.widget_for(spec.field_id)
            line = box.fontMetrics().lineSpacing()
            start = box.height()
            assert box.visible_lines() == box.VISIBLE_LINES == 6

            _drag(box.grip(), 4)
            settle()
            assert box.visible_lines() == 10, spec.field_id
            assert box.height() - start == 4 * line, spec.field_id
            assert_frames_apart()

            _drag(box.grip(), -6)
            settle()
            assert box.visible_lines() == 4, spec.field_id
            assert box.height() - start == -2 * line, spec.field_id
            assert_frames_apart()
    finally:
        conftest.close_window(window)
