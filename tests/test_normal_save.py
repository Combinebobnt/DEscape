"""File > Save (in-place, as opposed to Save As -- see tests/test_new_map.py
for that one). ViewerWindow.save() writes back to the currently-open file's
own path with no dialog, except on an untitled document, where there is no
path yet to write back to and it must fall through to save_as() instead --
mirroring the "no in-place Save" comment write_scenario() itself never
enforced, only the viewer's old menu wiring did.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from descape.scenario_io import load_map_and_units

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

BLANK_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "golden_blank_120x120.aoe2scenario"


def _window():
    return conftest.blank_window(load=False)


def _close(window) -> None:
    window.edit_history.mark_saved()
    window.close()


def test_save_writes_back_to_the_open_path_with_no_dialog(tmp_path, monkeypatch) -> None:
    target = tmp_path / "mymap.aoe2scenario"
    shutil.copyfile(BLANK_FIXTURE, target)

    from PyQt5.QtWidgets import QFileDialog

    def _unexpected_dialog(*args, **kwargs):
        raise AssertionError("save() on a titled document must not open Save As's dialog")

    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(_unexpected_dialog)
    )

    window = _window()
    try:
        window.load_scenario(target)
        assert window.save_action.isEnabled()

        # A real edit, not a zero-edit save: write_scenario()'s own no-op
        # short circuit means a genuine zero-edit save of this fixture would
        # not touch the file at all, so the mtime check below needs an
        # actual change to prove save() wrote back to the open path.
        tiles = window.scenario.map_manager.terrain
        new_terrain = 15 if tiles[0].terrain_id == 2 else 2
        window.edit_history.apply("paint", tiles, lambda: setattr(tiles[0], "terrain_id", new_terrain))

        before_mtime = target.stat().st_mtime_ns
        window.save()

        assert window.scenario.path == target
        assert window._untitled is False
        assert not window.edit_history.is_dirty
        assert target.stat().st_mtime_ns != before_mtime  # actually rewrote the file

        reloaded = load_map_and_units(target)
        assert reloaded.map_manager.map_width == reloaded.map_manager.map_height == 120
    finally:
        _close(window)


def test_save_as_on_an_already_open_file_retargets_it(tmp_path, monkeypatch) -> None:
    """Save As on a normally-opened (non-untitled) document must adopt the
    new path too, not just the untitled case test_new_map.py covers -- the
    usual editor convention: after Save As, the window is editing the file
    it just wrote, not the one it was opened from."""
    original = tmp_path / "original.aoe2scenario"
    shutil.copyfile(BLANK_FIXTURE, original)
    dest = tmp_path / "renamed.aoe2scenario"

    from PyQt5.QtWidgets import QFileDialog

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(dest), "")),
    )

    window = _window()
    try:
        window.load_scenario(original)
        original_mtime = original.stat().st_mtime_ns

        window.save_as()

        assert dest.is_file()
        assert window.scenario.path == dest
        assert window._untitled is False

        # A follow-up in-place Save must now write back to the new path, not
        # silently re-target the file the window was originally opened from.
        window.save()
        assert dest.stat().st_mtime_ns != original_mtime  # dest actually rewritten
        assert original.stat().st_mtime_ns == original_mtime  # original untouched
    finally:
        _close(window)


def test_save_on_untitled_document_falls_through_to_save_as(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "newmap.aoe2scenario"

    from PyQt5.QtWidgets import QFileDialog

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(dest), "")),
    )

    window = _window()
    try:
        window.new_map()
        assert window._untitled is True

        window.save()

        assert dest.is_file()
        assert window._untitled is False
        assert window.scenario.path == dest
    finally:
        _close(window)


def test_save_as_adds_the_suffix_and_refuses_an_older_formats_name(tmp_path, monkeypatch) -> None:
    """A typed name with no scenario suffix gets .aoe2scenario (asking before it replaces
    that file); an older game's .scx name is refused and the file there is untouched."""
    from PyQt5.QtWidgets import QFileDialog, QMessageBox

    typed, asked, blocked = [], [], []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(typed[-1]), "")))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[2]) or answer[0]))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: blocked.append(a[2])))
    answer = [QMessageBox.No]

    window = _window()
    try:
        window.new_map()
        typed.append(tmp_path / "Battle v1.5")
        window.save_as()
        first = tmp_path / "Battle v1.5.aoe2scenario"
        assert window.scenario.path == first and first.is_file() and asked == []

        typed.append(tmp_path / "Battle v1.5")  # that file exists now: No keeps it, Yes replaces it
        first.write_bytes(b"kept")
        window.save_as()
        assert asked == [f"{first} already exists. Replace it?"] and first.read_bytes() == b"kept"
        answer[0] = QMessageBox.Yes
        window.save_as()
        assert first.read_bytes() != b"kept"

        older = tmp_path / "old.scx"
        older.write_bytes(b"an older game's scenario")
        typed.append(older)
        window.save_as()
        assert len(blocked) == 1 and ".aoe2scenario" in blocked[0]
        assert older.read_bytes() == b"an older game's scenario" and window.scenario.path == first
    finally:
        _close(window)
