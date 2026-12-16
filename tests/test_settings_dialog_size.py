"""TASK-210: the Settings dialog fits a 768 px screen.

Appearance grew past it (minimumSizeHint height 927 under the pinned test font
once the Trigger status group landed), so that tab scrolls vertically. The
scroll area must not trade that for a sideways scroll: at the dialog's own
default size every row still fits the viewport's width.
"""

from __future__ import annotations

import itertools

import pytest

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

# A 768 px screen less a title bar and a taskbar.
MAX_MIN_HEIGHT = 700


def _tab(dialog, title: str):
    from PyQt5.QtWidgets import QTabWidget

    tabs = dialog.findChild(QTabWidget)
    index = next(i for i in range(tabs.count()) if tabs.tabText(i) == title)
    return tabs, index


def test_the_dialog_minimum_height_fits_a_768_px_screen() -> None:
    dialog, window = conftest.dialog_and_window()
    try:
        assert dialog.minimumSizeHint().height() < MAX_MIN_HEIGHT
        assert dialog.height() < MAX_MIN_HEIGHT
    finally:
        dialog.close()
        conftest.close_window(window)


@pytest.fixture
def font_baseline():
    """tests/test_ui_font.py's baseline: restore the session-wide app font and
    viewer_dialogs._DEFAULT_FONT, or a bumped font poisons every later test."""
    conftest.ensure_qapp()
    from PyQt5.QtWidgets import QApplication

    from descape import gc_hold, viewer_dialogs

    app = QApplication.instance()
    saved_font = app.font()
    saved_default = viewer_dialogs._DEFAULT_FONT
    viewer_dialogs._DEFAULT_FONT = None
    yield
    viewer_dialogs._DEFAULT_FONT = saved_default
    with gc_hold.paused():
        app.setFont(saved_font)


def _pump() -> None:
    from PyQt5.QtWidgets import QApplication

    for _ in range(4):
        QApplication.processEvents()


def _assert_no_sideways_scroll(scroll) -> None:
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QWidget

    content, viewport = scroll.widget(), scroll.viewport()
    assert scroll.horizontalScrollBar().maximum() == 0
    assert content.width() <= viewport.width()
    right_edges = [
        child.mapTo(content, QPoint(child.width(), 0)).x()
        for child in content.findChildren(QWidget)
        if child.isVisibleTo(content)
    ]
    assert right_edges and max(right_edges) <= viewport.width()


def _shown_appearance(dialog):
    from PyQt5.QtWidgets import QScrollArea

    tabs, index = _tab(dialog, "Appearance")
    scroll = tabs.widget(index)
    assert isinstance(scroll, QScrollArea)
    dialog.show()
    tabs.setCurrentIndex(index)
    _pump()
    return scroll


def test_appearance_scrolls_vertically_but_never_sideways() -> None:
    dialog, window = conftest.dialog_and_window()
    try:
        scroll = _shown_appearance(dialog)
        _assert_no_sideways_scroll(scroll)
        # The tab really is taller than its viewport, so the scroll is doing work.
        assert scroll.verticalScrollBar().maximum() > 0
    finally:
        dialog.close()
        conftest.close_window(window)


def test_keybinds_never_scrolls_sideways() -> None:
    """The Mouse Wheel rows' dropdowns hold long action names and a wrapped
    note; neither may widen the rows past the dialog's default width."""
    from PyQt5.QtWidgets import QScrollArea

    dialog, window = conftest.dialog_and_window()
    try:
        tabs, index = _tab(dialog, "Keybinds")
        dialog.show()
        tabs.setCurrentIndex(index)
        _pump()
        scroll = tabs.widget(index).findChild(QScrollArea)
        assert scroll is not None and dialog._wheel_note.isVisibleTo(scroll.widget())
        _assert_no_sideways_scroll(scroll)
        assert scroll.verticalScrollBar().maximum() > 0
    finally:
        dialog.close()
        conftest.close_window(window)


def test_tools_scrolls_vertically_but_never_sideways() -> None:
    """TASK-272: one row per tool option outgrows the dialog's height, never its width."""
    from PyQt5.QtWidgets import QScrollArea

    dialog, window = conftest.dialog_and_window()
    try:
        tabs, index = _tab(dialog, "Tools")
        scroll = tabs.widget(index)
        assert isinstance(scroll, QScrollArea)
        dialog.show()
        tabs.setCurrentIndex(index)
        _pump()
        _assert_no_sideways_scroll(scroll)
        assert scroll.verticalScrollBar().maximum() > 0
        assert dialog.height() < MAX_MIN_HEIGHT
    finally:
        dialog.close()
        conftest.close_window(window)


def test_game_and_mods_never_scroll_sideways(monkeypatch, tmp_path) -> None:
    """GH #244: long scanned paths (Game, TASK-778) and mod titles (Mods) scroll inside
    their own lists, never widening either page past the dialog's default width."""
    from PyQt5.QtWidgets import QScrollArea

    from descape import content_roots, mod_graphics

    long_path = tmp_path.joinpath(*(["a_rather_long_folder_name"] * 12))
    root = content_roots.ContentRoot(content_roots.KIND_PROFILE, "Profile 0", long_path, profile_id="0")
    monkeypatch.setattr(content_roots, "content_roots", lambda: [root])
    title = "A cosmetic mod with a very long workshop title " * 6
    mod = mod_graphics.ModArt("subscribed//1_Long", title, 1, 3, 0, 0, False)
    monkeypatch.setattr(mod_graphics, "mods_with_art", lambda: [mod])
    dialog, window = conftest.dialog_and_window()
    try:
        assert dialog.mod_art_list.item(0).text() == title
        dialog.show()
        for title_, view in (("Game", dialog.profile_roots_list), ("Mods", dialog.mod_art_list)):
            tabs, index = _tab(dialog, title_)
            tabs.setCurrentIndex(index)
            _pump()
            scroll = tabs.widget(index)
            assert isinstance(scroll, QScrollArea)
            assert view.horizontalScrollBar().maximum() > 0, "the long row scrolls inside its list"
            _assert_no_sideways_scroll(scroll)
    finally:
        dialog.close()
        conftest.close_window(window)


def test_a_live_ui_font_bump_widens_the_dialog_not_the_page(font_baseline) -> None:
    """The UI font spin lives on this very tab, and a bigger font widens the
    page; the dialog must grow with it rather than scroll sideways."""
    dialog, window = conftest.dialog_and_window()
    try:
        scroll = _shown_appearance(dialog)
        width_before = dialog.width()
        conftest.bump_ui_font_to_max(dialog)
        assert dialog.width() > width_before
        _assert_no_sideways_scroll(scroll)
    finally:
        dialog.accept()  # shown and changed, so a close would ask about the unapplied font (GH #191)
        conftest.close_window(window)


def _clipped_wrapped_labels(dialog, index: int) -> list[str]:
    """Each visible word-wrapped label on tab `index` shorter than its own text needs."""
    from PyQt5.QtWidgets import QLabel, QTabWidget

    tabs = dialog.findChild(QTabWidget)
    tabs.setCurrentIndex(index)
    _pump()
    page = tabs.widget(index)
    return [
        f"{tabs.tabText(index)}: {label.text()[:40]!r} {label.height()} px, needs {label.heightForWidth(label.width())}"
        for label in page.findChildren(QLabel)
        if label.wordWrap() and label.text() and label.isVisibleTo(page)
        and label.height() < label.heightForWidth(label.width())
    ]


def _all_clipped_wrapped_labels(dialog) -> list[str]:
    from PyQt5.QtWidgets import QTabWidget

    return [line for i in range(dialog.findChild(QTabWidget).count()) for line in _clipped_wrapped_labels(dialog, i)]


def test_no_wrapped_label_clips_at_the_minimum_width() -> None:
    """GH #405: at the dialog's narrowest, a wrapped label gets the lines its text needs."""
    dialog, window = conftest.dialog_and_window()
    try:
        # Saving's worst case: a long autosave folder status wraps to several lines.
        dialog.autosave_dir_status_label.setText("A long autosave folder status message. " * 5)
        dialog.show()
        dialog.resize(dialog.minimumSizeHint().width(), 640)
        _pump()
        assert _all_clipped_wrapped_labels(dialog) == []
    finally:
        dialog.close()
        conftest.close_window(window)


def _overlapping_items(dialog, index: int) -> list[str]:
    """Consecutive visible items of a scrolled tab's page layout that overlap: stale geometry (TASK-823)."""
    from PyQt5.QtWidgets import QTabWidget, QVBoxLayout

    from descape.settings_dialog import _VerticalScrollArea

    tabs = dialog.findChild(QTabWidget)
    tabs.setCurrentIndex(index)
    _pump()
    scroll = tabs.widget(index)
    if not isinstance(scroll, _VerticalScrollArea) or not isinstance(scroll.widget().layout(), QVBoxLayout):
        return []
    layout = scroll.widget().layout()
    items = [layout.itemAt(i) for i in range(layout.count())]
    shown = [
        item for item in items
        if not item.isEmpty() and item.geometry().height() > 0
        and (item.widget() is None or item.widget().isVisibleTo(scroll.widget()))
    ]
    return [
        f"{tabs.tabText(index)}: item {a.geometry()} overlaps {b.geometry()}"
        for a, b in itertools.pairwise(shown)
        if a.geometry().bottom() >= b.geometry().top()
    ]


def _fullest_game_page(monkeypatch, tmp_path) -> None:
    """The Game page as an install with a profile shows it: a profile, 3 scanned roots, 19 disabled mods."""
    from descape import content_roots

    roots = [
        content_roots.ContentRoot(content_roots.KIND_PROFILE, f"Profile {i}", tmp_path / str(i), profile_id=str(i))
        for i in range(3)
    ]
    monkeypatch.setattr(content_roots, "profile_path", lambda *a, **k: tmp_path)
    monkeypatch.setattr(content_roots, "skipped_mods", lambda _p: [("subscribed", f"mod_{i}") for i in range(19)])
    monkeypatch.setattr(content_roots, "content_roots", lambda *a, **k: roots)


def test_a_live_ui_font_bump_refits_the_fixed_height_lists(font_baseline, monkeypatch, tmp_path) -> None:
    """TASK-823: Game's scanned-folders list and Mods' art list keep showing their row count after a live bump."""
    _fullest_game_page(monkeypatch, tmp_path)
    dialog, window = conftest.dialog_and_window()
    try:
        _shown_appearance(dialog)
        before = dialog.profile_roots_list.height()
        conftest.bump_ui_font_to_max(dialog)
        for view in (dialog.profile_roots_list, getattr(dialog, "mod_art_list", None)):
            if view is None:
                continue
            row = view.sizeHintForRow(0) if view.count() else view.fontMetrics().height()
            bar = view.horizontalScrollBar().sizeHint().height()
            assert view.height() == row * dialog._PROFILE_LIST_ROWS + bar + 2 * view.frameWidth()
        assert dialog.profile_roots_list.height() > before
    finally:
        dialog.accept()  # shown and changed, so a close would ask about the unapplied font (GH #191)
        conftest.close_window(window)


def test_no_wrapped_label_clips_at_the_largest_ui_font(font_baseline, monkeypatch, tmp_path) -> None:
    """GH #405: the largest UI font neither clips a wrapped label nor grows the dialog off a 768 px screen.
    The font is bumped from Appearance, then Game opened: that order left Game's layout stale (TASK-823)."""
    from PyQt5.QtWidgets import QScrollArea

    _fullest_game_page(monkeypatch, tmp_path)
    dialog, window = conftest.dialog_and_window()
    try:
        _shown_appearance(dialog)
        conftest.bump_ui_font_to_max(dialog)
        tabs, game = _tab(dialog, "Game")
        assert _overlapping_items(dialog, game) == []
        assert tabs.widget(game).verticalScrollBar().maximum() > 0, "Game must outgrow its viewport to test the clip"
        assert _all_clipped_wrapped_labels(dialog) == []
        assert [line for i in range(tabs.count()) for line in _overlapping_items(dialog, i)] == []
        assert dialog.height() < MAX_MIN_HEIGHT
        tabs, index = _tab(dialog, "Advanced")
        scroll = tabs.widget(index)
        assert isinstance(scroll, QScrollArea)
        tabs.setCurrentIndex(index)
        _pump()
        _assert_no_sideways_scroll(scroll)
    finally:
        dialog.accept()  # shown and changed, so a close would ask about the unapplied font (GH #191)
        conftest.close_window(window)
