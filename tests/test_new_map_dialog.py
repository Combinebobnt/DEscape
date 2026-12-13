"""descape/new_map_dialog.py: File > New Map…'s dialog (GH #243) on its own,
offscreen. Creating the map and saving the choice is test_new_map.py's job.
"""

from __future__ import annotations

import pytest

from descape import terrain_catalog
from descape.scenario_new import STANDARD_MAP_SIZE_NAMES, STANDARD_MAP_SIZES

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

_BEACH = 2


@pytest.fixture
def dialog_for():
    conftest.ensure_qapp()
    from descape.new_map_dialog import NewMapDialog

    dialogs = []

    def make(initial=None):
        dialog = NewMapDialog(None, initial)
        dialogs.append(dialog)
        return dialog

    yield make
    for dialog in dialogs:
        dialog.deleteLater()


def test_size_rows_are_the_presets_in_order_then_custom(dialog_for) -> None:
    dialog = dialog_for()
    combo = dialog.size_picker.combo
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels == [f"{STANDARD_MAP_SIZE_NAMES[t]} ({t}×{t})" for t in STANDARD_MAP_SIZES] + ["Custom"]
    assert labels[0] == "Tiny (120×120)"
    assert labels[-2] == "Ludicrous (480×480)"


def test_the_size_spin_stays_enabled_and_follows_the_combo(dialog_for) -> None:
    dialog = dialog_for()
    picker = dialog.size_picker
    assert not dialog.is_custom
    assert picker.spin.isEnabled()
    picker.spin.setValue(300)
    assert dialog.is_custom and dialog.tiles == 300
    picker.combo.setCurrentIndex(1)
    assert dialog.tiles == 144 and picker.spin.value() == 144


def test_the_size_spin_shows_the_size_range(dialog_for) -> None:
    from descape.scenario_new import MAX_MAP_TILES, MIN_MAP_TILES

    spin = dialog_for().size_picker.spin
    assert (spin.minimum(), spin.maximum()) == (MIN_MAP_TILES, MAX_MAP_TILES)
    assert f"{MIN_MAP_TILES}-{MAX_MAP_TILES}" in spin.toolTip()


def test_both_games_are_listed_and_pickable(dialog_for) -> None:
    from descape.game_dataset import AOE2, ROR

    dialog = dialog_for()
    combo = dialog.game_data_combo
    assert [combo.itemData(i) for i in range(combo.count())] == [AOE2, ROR]
    assert [combo.itemText(i) for i in range(combo.count())] == ["Age of Empires II", "Return of Rome"]
    assert all(combo.model().item(i).isEnabled() for i in range(combo.count()))
    assert combo.currentData() == AOE2
    combo.setCurrentIndex(combo.findData(ROR))
    dialog.accept()
    assert dialog.choice.game_data == ROR


def test_an_initial_return_of_rome_choice_is_kept(dialog_for) -> None:
    from descape.game_dataset import ROR
    from descape.new_map_dialog import NewMapChoice

    assert dialog_for(NewMapChoice(game_data=ROR)).current_choice().game_data == ROR


def test_terrain_list_is_the_visible_catalog_by_name(dialog_for) -> None:
    dialog = dialog_for()
    combo = dialog.terrain_combo
    ids = [combo.itemData(i) for i in range(combo.count())]
    visible = [e for e in terrain_catalog.terrains() if not e.hidden]
    assert sorted(ids) == sorted(e.id for e in visible)
    names = [combo.itemText(i) for i in range(combo.count())]
    assert names == sorted(names)
    assert combo.currentData() == 0


def test_choice_matches_the_widgets_after_accept(dialog_for) -> None:
    from descape.game_dataset import AOE2
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for()
    assert dialog.choice is None
    dialog.size_picker.combo.setCurrentIndex(dialog.size_picker.combo.findData(144))
    dialog.terrain_combo.setCurrentIndex(dialog.terrain_combo.findData(_BEACH))
    dialog.elevation_spin.setValue(3)
    dialog.accept()
    assert dialog.choice == NewMapChoice(tiles=144, game_data=AOE2, terrain_id=_BEACH, elevation=3)


def test_elevation_spin_spans_the_elevation_tool_range(dialog_for) -> None:
    from descape import iso_geometry

    spin = dialog_for().elevation_spin
    assert (spin.minimum(), spin.maximum()) == (iso_geometry.MIN_ELEVATION, iso_geometry.MAX_ELEVATION)


def test_elevation_tooltip_says_the_game_editor_shows_it_one_higher(dialog_for) -> None:
    assert "one higher" in dialog_for().elevation_spin.toolTip()


def test_an_initial_custom_size_selects_custom(dialog_for) -> None:
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for(NewMapChoice(tiles=300, terrain_id=_BEACH, elevation=5))
    assert dialog.is_custom
    assert dialog.size_picker.spin.value() == 300
    assert dialog.current_choice() == NewMapChoice(tiles=300, terrain_id=_BEACH, elevation=5)


def test_an_initial_preset_selects_that_preset(dialog_for) -> None:
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for(NewMapChoice(tiles=240))
    assert not dialog.is_custom
    assert dialog.size_picker.combo.currentText() == "Giant (240×240)"


def test_bad_initial_values_fall_back_to_the_defaults(dialog_for) -> None:
    from descape.new_map_dialog import NewMapChoice

    hidden = next(e.id for e in terrain_catalog.terrains() if e.hidden)
    for initial in (
        NewMapChoice(tiles=5, game_data="aok", terrain_id=hidden, elevation=40),
        NewMapChoice(tiles=9999, game_data="aok", terrain_id=999, elevation=-1),
    ):
        assert dialog_for(initial).current_choice() == NewMapChoice()


def _main_window(width=760, height=540):
    """A QMainWindow with a menu, a shortcut action and a button, inside the
    offscreen platform's 800x600 screen."""
    from PyQt5.QtWidgets import QAction, QApplication, QMainWindow, QPushButton

    conftest.ensure_qapp()
    window = QMainWindow()
    window.setGeometry(20, 20, width, height)
    menu = window.menuBar().addMenu("&File")
    window.fired = []
    window.save_action = QAction("Save", window)
    window.save_action.setShortcut("Ctrl+S")
    window.save_action.triggered.connect(lambda: window.fired.append("save"))
    menu.addAction(window.save_action)
    # Window shortcuts ViewerWindow also has: a single-key tool key, Esc and Return.
    for name, key in (("tool", "S"), ("escape", "Esc"), ("return", "Return")):
        action = QAction(name, window)
        action.setShortcut(key)
        action.triggered.connect(lambda _checked=False, name=name: window.fired.append(name))
        window.addAction(action)
    window.button = QPushButton("behind")
    window.button.clicked.connect(lambda: window.fired.append("click"))
    window.setCentralWidget(window.button)
    window.show()
    QApplication.setActiveWindow(window)
    QApplication.processEvents()
    assert window.isActiveWindow()
    return window


def _run_in(window, dialog, check):
    """exec_in with `check(dialog, modal)` run once the panel is up; check returns the button to press."""
    from PyQt5.QtCore import QTimer

    from descape.new_map_dialog import InWindowModal

    seen = {}

    def step():
        finish = "reject"
        try:
            modal = next(w for w in window.findChildren(InWindowModal) if w.isVisible())
            seen["modal"] = modal
            finish = check(dialog, modal)
        except Exception as e:  # noqa: BLE001 -- re-raised after the loop, where pytest sees it
            seen["error"] = e
        if dialog.isVisible():
            (dialog.accept if finish == "accept" else dialog.reject)()

    def give_up():
        # done() emits finished even when hidden, so this always ends the loop.
        seen.setdefault("error", AssertionError("exec_in still open after 5 s"))
        dialog.reject()

    QTimer.singleShot(0, step)
    # Owned by the dialog and stopped after, so it cannot fire into a later test.
    guard = QTimer(dialog)
    guard.setSingleShot(True)
    guard.timeout.connect(give_up)
    guard.start(5000)
    result = dialog.exec_in(window)
    guard.stop()
    if "error" in seen:
        raise seen["error"]
    return result, seen


def test_the_panel_is_centered_over_the_whole_window_and_follows_a_resize() -> None:
    from PyQt5.QtWidgets import QApplication, QDialog

    from descape.new_map_dialog import NewMapDialog

    window = _main_window()
    dialog = NewMapDialog(window)

    def check(dialog, modal):
        assert modal.geometry() == window.rect()
        assert not dialog.isWindow()
        offset = dialog.geometry().center() - window.rect().center()
        assert abs(offset.x()) <= 1 and abs(offset.y()) <= 1
        window.resize(700, 500)
        QApplication.processEvents()
        QApplication.processEvents()
        assert modal.geometry() == window.rect()
        offset = dialog.geometry().center() - window.rect().center()
        assert abs(offset.x()) <= 1 and abs(offset.y()) <= 1
        return "accept"

    try:
        result, seen = _run_in(window, dialog, check)
        assert result == QDialog.Accepted
        assert dialog.choice is not None
        assert not seen["modal"].isVisible()
    finally:
        window.close()


def test_the_panel_is_fixed_at_its_contents_size() -> None:
    """No resizing: the panel is exactly as big as every row needs (and at
    least MIN_PANEL_SIZE), re-fitted once the terrain icons have loaded."""
    from PyQt5.QtWidgets import QApplication, QFormLayout, QSizeGrip

    from descape.new_map_dialog import MIN_PANEL_SIZE, NewMapDialog

    window = _main_window()
    dialog = NewMapDialog(window)

    def check(dialog, modal):
        assert dialog.findChild(QSizeGrip) is None
        for _ in range(dialog.terrain_combo.count() + 1):
            if not dialog._pending_swatches:
                break
            QApplication.processEvents()
        assert not dialog._pending_swatches
        fitted = dialog.sizeHint().expandedTo(MIN_PANEL_SIZE)
        assert dialog.minimumSize() == dialog.maximumSize() == fitted
        dialog.resize(10, 10)
        QApplication.processEvents()
        assert dialog.size() == fitted
        form = dialog.findChild(QFormLayout)
        for row in range(form.rowCount()):
            for role in (QFormLayout.LabelRole, QFormLayout.FieldRole):
                widget = form.itemAt(row, role).widget()
                assert widget.isVisible()
                assert widget.width() >= widget.minimumSizeHint().width(), widget
        combo = dialog.terrain_combo
        widest = max(combo.fontMetrics().horizontalAdvance(combo.itemText(i)) for i in range(combo.count()))
        assert combo.width() >= widest
        return "reject"

    try:
        _run_in(window, dialog, check)
    finally:
        window.close()


def test_a_size_warning_refits_the_panel_and_leaves_create_enabled() -> None:
    """GH #162: the off-preset warning grows the fixed panel to fit it, and shrinks it back."""
    from PyQt5.QtWidgets import QApplication, QDialogButtonBox

    from descape.new_map_dialog import MIN_PANEL_SIZE, NewMapDialog

    window = _main_window()
    dialog = NewMapDialog(window)

    def check(dialog, modal):
        label = dialog.size_picker.warning_label
        create = dialog.buttons.button(QDialogButtonBox.Ok)
        assert not label.isVisible()
        plain = dialog.height()
        dialog.size_picker.set_tiles(20)
        QApplication.processEvents()
        assert label.isVisible() and create.isEnabled()
        assert dialog.height() > plain
        assert dialog.size() == dialog.sizeHint().expandedTo(MIN_PANEL_SIZE)
        assert label.height() >= label.heightForWidth(label.width())
        dialog.size_picker.set_tiles(144)
        QApplication.processEvents()
        assert not label.isVisible() and dialog.height() == plain
        return "reject"

    try:
        _run_in(window, dialog, check)
    finally:
        window.close()


def test_set_initial_reshows_a_choice_and_clears_the_last_one(dialog_for) -> None:
    from descape.game_dataset import ROR
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for()
    dialog.accept()
    assert dialog.choice is not None
    dialog.set_initial(NewMapChoice(tiles=300, game_data=ROR, terrain_id=_BEACH, elevation=6))
    assert dialog.choice is None
    assert dialog.current_choice() == NewMapChoice(tiles=300, game_data=ROR, terrain_id=_BEACH, elevation=6)
    assert not dialog.terrain_combo.itemIcon(dialog.terrain_combo.currentIndex()).isNull()


def test_the_window_behind_the_panel_takes_no_shortcut_click_or_close() -> None:
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QDialog

    from descape.new_map_dialog import NewMapDialog

    window = _main_window()
    QTest.keyClick(window.button, Qt.Key_S, Qt.ControlModifier)
    assert window.fired == ["save"]  # the shortcut does fire with no panel open
    window.fired.clear()
    dialog = NewMapDialog(window)
    file_menu = window.menuBar().actions()[0]

    def check(dialog, modal):
        assert not file_menu.isEnabled()
        QTest.keyClick(dialog.size_picker.combo, Qt.Key_S, Qt.ControlModifier)
        behind = window.button.geometry().topLeft() + QPoint(5, 5)  # on the button, outside the panel
        assert not dialog.geometry().contains(behind)
        assert window.childAt(behind) is modal
        QTest.mouseClick(modal, Qt.LeftButton, pos=behind)
        assert window.close() is False
        QApplication.processEvents()
        assert window.fired == []
        assert window.isVisible()
        return "reject"

    try:
        result, seen = _run_in(window, dialog, check)
        assert result == QDialog.Rejected
        assert dialog.choice is None
        assert file_menu.isEnabled()
        assert not seen["modal"].isVisible()
        QTest.keyClick(window.button, Qt.Key_S, Qt.ControlModifier)
        assert window.fired == ["save"]  # the filter is gone again
    finally:
        window.close()


def test_plain_keys_reach_the_panel_over_window_shortcuts() -> None:
    """S is a single-key window shortcut (a tool key in DEscape), Esc and
    Return are too: inside the panel they type ahead and cancel or create
    instead of firing the window's actions."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QDialog

    from descape.new_map_dialog import NewMapDialog

    window = _main_window()
    dialog = NewMapDialog(window)

    def check(dialog, modal):
        dialog.size_picker.combo.setCurrentIndex(0)
        QTest.keyClick(dialog.size_picker.combo, Qt.Key_S)
        assert dialog.size_picker.combo.currentText() == "Small (144×144)"
        assert window.fired == []
        return "reject"

    try:
        _run_in(window, dialog, check)
        for key, expected in ((Qt.Key_Escape, QDialog.Rejected), (Qt.Key_Return, QDialog.Accepted)):

            def press(dialog, modal, key=key):
                QTest.keyClick(dialog.focusWidget(), key)
                return "accept" if dialog.result() == QDialog.Accepted else "reject"

            result, _seen = _run_in(window, dialog, press)
            assert result == expected
        assert window.fired == []
    finally:
        window.close()


@pytest.mark.parametrize(("typed", "creates"), [("15", False), ("168", True)])
def test_enter_in_the_size_box_creates_only_a_valid_size(typed, creates) -> None:
    """TASK-620: Enter on a size under the minimum used to create at the last
    valid size, which Qt put back silently; now it does nothing."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QDialog, QDialogButtonBox

    from descape.new_map_dialog import NewMapDialog

    window = _main_window()
    dialog = NewMapDialog(window)

    def press(dialog, modal):
        spin = dialog.size_picker.spin
        spin.setFocus(Qt.TabFocusReason)
        spin.selectAll()
        QTest.keyClicks(spin.lineEdit(), typed)
        assert dialog.buttons.button(QDialogButtonBox.Ok).isEnabled() is creates
        QTest.keyClick(spin.lineEdit(), Qt.Key_Return)
        assert dialog.isVisible() is not creates
        return "reject"

    try:
        result, seen = _run_in(window, dialog, press)
        assert "error" not in seen, seen.get("error")
        assert result == (QDialog.Accepted if creates else QDialog.Rejected)
        assert (dialog.choice.tiles == 168) if creates else dialog.choice is None
    finally:
        window.close()


def test_focus_goes_back_where_it_was() -> None:
    from PyQt5.QtWidgets import QApplication

    from descape.new_map_dialog import NewMapDialog

    window = _main_window()
    window.button.setFocus()
    dialog = NewMapDialog(window)

    def check(dialog, modal):
        assert dialog.isAncestorOf(QApplication.focusWidget())
        return "reject"

    try:
        _run_in(window, dialog, check)
        assert QApplication.focusWidget() is window.button
    finally:
        window.close()


def test_other_windows_and_drops_are_blocked_while_open() -> None:
    from PyQt5.QtCore import QMimeData, QPoint, Qt
    from PyQt5.QtGui import QDragEnterEvent
    from PyQt5.QtWidgets import QApplication, QWidget

    from descape.new_map_dialog import NewMapDialog

    window = _main_window()
    other = QWidget()
    other.setGeometry(30, 30, 200, 100)
    other.show()
    dialog = NewMapDialog(window)
    entered = []
    window.dragEnterEvent = entered.append
    window.setAcceptDrops(True)

    def check(dialog, modal):
        assert not other.isEnabled()
        mime = QMimeData()
        mime.setText("x")
        event = QDragEnterEvent(QPoint(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(window, event)
        assert entered == []
        assert not event.isAccepted()
        return "reject"

    try:
        _run_in(window, dialog, check)
        assert other.isEnabled()
    finally:
        other.close()
        window.close()


def test_the_same_panel_opens_twice_after_the_backdrop_is_deleted() -> None:
    from PyQt5.QtCore import QCoreApplication, QEvent
    from PyQt5.QtWidgets import QDialog

    from descape.new_map_dialog import InWindowModal, NewMapDialog

    window = _main_window()
    dialog = NewMapDialog(window)
    try:
        for finish in ("reject", "accept"):
            result, _seen = _run_in(window, dialog, lambda dialog, modal, finish=finish: finish)
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            assert window.findChildren(InWindowModal) == []
            assert dialog.parentWidget() is window
            assert not dialog.isVisible()
        assert result == QDialog.Accepted
    finally:
        window.close()


def test_only_the_shown_terrain_swatch_is_decoded_before_the_dialog_shows(monkeypatch) -> None:
    """The rest fill in a few per tick after show, so opening the dialog
    never waits on ~112 .dds decodes."""
    from PyQt5.QtCore import QRect

    from descape import terrain_browser

    decoded = []
    real = terrain_browser.swatch_pixmap
    monkeypatch.setattr(terrain_browser, "swatch_pixmap", lambda tid, *a: decoded.append(tid) or real(tid, *a))

    conftest.ensure_qapp()
    from PyQt5.QtWidgets import QApplication

    from descape.new_map_dialog import NewMapDialog

    dialog = NewMapDialog(None)
    try:
        combo = dialog.terrain_combo
        assert decoded == [combo.currentData()]
        assert not combo.itemIcon(combo.currentIndex()).isNull()
        assert sum(not combo.itemIcon(i).isNull() for i in range(combo.count())) == 1
        dialog.setGeometry(QRect(40, 30, 500, 240))
        dialog.show()
        for _ in range(combo.count()):
            QApplication.processEvents()
            if not dialog._pending_swatches:
                break
        assert all(not combo.itemIcon(i).isNull() for i in range(combo.count()))
        assert sorted(decoded) == sorted(combo.itemData(i) for i in range(combo.count()))
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize(
    ("forced", "picked", "warns"),
    [("auto", "ror", False), ("aoe2", "aoe2", False), ("aoe2", "ror", True), ("ror", "aoe2", True), ("ror", "ror", False)],
)
def test_game_data_note_warns_only_when_the_new_map_would_open_read_only(dialog_for, forced, picked, warns) -> None:
    """GH #67's lock: a forced Settings > Advanced > Game data shows the other game's map read-only."""
    from descape import settings

    settings.set_game_data(forced)
    dialog = dialog_for()
    dialog.game_data_combo.setCurrentIndex(dialog.game_data_combo.findData(picked))
    assert dialog.game_data_note.isHidden() is not warns
    assert bool(dialog.game_data_note.text()) is warns
    if warns:
        assert "opens read-only" in dialog.game_data_note.text()


_GRASS_1, _FOREST_OAK, _GRASS_2 = 0, 10, 12


def _set_terrain(dialog, terrain_id) -> None:
    dialog.terrain_combo.setCurrentIndex(dialog.terrain_combo.findData(terrain_id))


def test_the_plant_row_follows_what_the_terrain_can_place(dialog_for) -> None:
    """Trees only where the terrain has a tree, Eye candy only where it has
    doodads; a disabled box keeps its tick, and the choice carries it."""
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for(NewMapChoice(trees=True, eye_candy=True))
    for terrain_id, trees, eye_candy in (
        (_GRASS_1, False, True),
        (_FOREST_OAK, True, False),
        (_BEACH, False, False),
        (_GRASS_2, False, True),
    ):
        _set_terrain(dialog, terrain_id)
        assert (dialog.trees_check.isEnabled(), dialog.eye_candy_check.isEnabled()) == (trees, eye_candy), terrain_id
        assert dialog.trees_check.isChecked() and dialog.eye_candy_check.isChecked()
    choice = dialog.current_choice()
    assert (choice.trees, choice.eye_candy) == (True, True)


def test_the_plant_row_reads_the_picked_games_tables(dialog_for, monkeypatch) -> None:
    """Read under the picked game (both shipped tables agree on which terrains
    have trees, so a stand-in tells them apart), and AoE2 is active after."""
    from descape import game_dataset, terrain_units
    from descape.game_dataset import AOE2, ROR

    monkeypatch.setattr(terrain_units, "is_tree_terrain", lambda terrain_id: game_dataset.active() == game_dataset.ROR)
    dialog = dialog_for()
    assert not dialog.trees_check.isEnabled()
    dialog.game_data_combo.setCurrentIndex(dialog.game_data_combo.findData(ROR))
    assert dialog.trees_check.isEnabled()
    assert game_dataset.active() == AOE2
    dialog.game_data_combo.setCurrentIndex(dialog.game_data_combo.findData(AOE2))
    assert not dialog.trees_check.isEnabled()


def test_the_plant_boxes_persist_through_set_initial_and_the_choice(dialog_for) -> None:
    from descape import settings
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for()
    assert dialog.trees_check.isChecked() is settings.NEW_MAP_DEFAULT_TREES
    assert dialog.eye_candy_check.isChecked() is settings.NEW_MAP_DEFAULT_EYE_CANDY
    for trees, eye_candy in ((False, True), (True, False)):
        initial = NewMapChoice(terrain_id=_FOREST_OAK, trees=trees, eye_candy=eye_candy)
        dialog.set_initial(initial)
        assert dialog.current_choice() == initial
    dialog.trees_check.setChecked(False)
    dialog.accept()
    assert dialog.choice == NewMapChoice(terrain_id=_FOREST_OAK, trees=False, eye_candy=False)
    dialog.set_initial(NewMapChoice(trees="yes", eye_candy=None))
    assert (dialog.trees_check.isChecked(), dialog.eye_candy_check.isChecked()) == (
        settings.NEW_MAP_DEFAULT_TREES,
        settings.NEW_MAP_DEFAULT_EYE_CANDY,
    )


def test_game_data_note_follows_a_setting_changed_between_opens(dialog_for) -> None:
    """The panel is reused, so set_initial() re-reads the setting."""
    from descape import settings
    from descape.new_map_dialog import NewMapChoice

    dialog = dialog_for(NewMapChoice(game_data="ror"))
    assert dialog.game_data_note.isHidden()
    settings.set_game_data("aoe2")
    dialog.set_initial(NewMapChoice(game_data="ror"))
    assert not dialog.game_data_note.isHidden()
