"""The status bar's notice when no AoE2:DE install path is set (TASK-778)."""

from __future__ import annotations

import pytest

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]


@pytest.fixture
def no_install(monkeypatch):
    from descape import asset_source

    conftest.hide_install(monkeypatch)
    asset_source.set_install_path_override(None)
    yield
    asset_source.clear_install_caches()


def test_the_notice_shows_with_no_install_and_dismiss_hides_it(no_install) -> None:
    window = conftest.blank_window(load=False)
    try:
        notice = window.install_notice
        assert notice.isVisibleTo(window)
        assert notice.text().startswith('<a href="settings">')  # links first, so a cut keeps them
        notice.linkActivated.emit("dismiss")
        assert not notice.isVisibleTo(window)
    finally:
        conftest.close_window(window)


def test_no_notice_with_an_install(fake_install) -> None:
    window = conftest.blank_window(load=False)
    try:
        assert not window.install_notice.isVisibleTo(window)
    finally:
        conftest.close_window(window)


def test_the_link_opens_settings_on_the_game_tab_and_an_install_hides_it(no_install, monkeypatch, tmp_path) -> None:
    from descape import asset_source
    from descape.settings_dialog import SettingsDialog

    shown: list[str] = []

    def fake_exec(dialog) -> int:
        shown.append(dialog._tabs.tabText(dialog._tabs.currentIndex()))
        asset_source.set_install_path_override(tmp_path)  # as a Load on the Game tab would
        return 0

    monkeypatch.setattr(SettingsDialog, "exec_", fake_exec)
    window = conftest.blank_window(load=False)
    try:
        window.install_notice.linkActivated.emit("settings")
        assert shown == ["Game"]
        assert not window.install_notice.isVisibleTo(window)
        # Once per session: clearing the install again leaves it hidden.
        asset_source.set_install_path_override(None)
        window._show_settings()
        assert not window.install_notice.isVisibleTo(window)
    finally:
        asset_source.set_install_path_override(None)
        conftest.close_window(window)


def test_a_narrow_window_squeezes_only_the_notice(no_install) -> None:
    """The permanent Mode, Tool and Zoom labels keep their width at 800 px; the notice takes what is left."""
    from PyQt5.QtWidgets import QApplication

    window = conftest.shown_window(800, 600)
    try:
        QApplication.processEvents()
        assert window.install_notice.isVisible()
        mode = window.mode_status_label
        assert mode.width() >= mode.sizeHint().width()
    finally:
        conftest.close_window(window)
