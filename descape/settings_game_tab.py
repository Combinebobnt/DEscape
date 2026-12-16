"""Settings > Game: the AoE2:DE install path and profile folder (TASK-778).

Both apply on their own buttons, so the tab owns no config.yaml key and its
Reset is greyed: it is not one of settings_snapshot.TABS.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from descape import asset_source, content_roots, debug_log, game_dataset, terrain_catalog
from descape.viewer_common import _sync_hi_res, status_color
from descape.viewer_dialogs import set_label_ink

if TYPE_CHECKING:
    from descape.viewer import ViewerWindow

GAME_TAB = "Game"
# Install-status text with no install, shared with the status bar's startup notice.
NO_INSTALL_STATUS = "No install path set: terrain draws as flat colours and units as marks."


class _GameTabMixin:
    """SettingsDialog's Game tab."""

    _window: ViewerWindow
    _tabs: QTabWidget

    def _build_game_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._add_install_section(layout)
        self._add_section_divider(layout)
        self._add_profile_section(layout)
        layout.addStretch(1)
        return tab

    def select_tab(self, title: str) -> None:
        """Shows the tab titled `title`, if there is one."""
        for index in range(self._tabs.count()):
            if self._tabs.tabText(index) == title:
                self._tabs.setCurrentIndex(index)
                return

    def _add_install_section(self, layout: QVBoxLayout) -> None:
        """The AoE2:DE install row, first on the Game tab: recommended, since terrain, art and data read from it."""
        install_label = QLabel(
            "AoE2DE install path (recommended): terrain textures, unit sprites, data mods and the game's AIs "
            "are read from it."
        )
        install_label.setWordWrap(True)
        layout.addWidget(install_label)

        install_row = QHBoxLayout()
        self.install_path_edit = QLineEdit()
        existing_install = asset_source.get_de_install_path()
        if existing_install is not None:
            self.install_path_edit.setText(str(existing_install))
        install_row.addWidget(self.install_path_edit, stretch=1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self.browse_install_path)
        install_row.addWidget(browse_btn)
        layout.addLayout(install_row)

        install_buttons = QHBoxLayout()
        load_install_btn = QPushButton("Load")
        load_install_btn.clicked.connect(self.load_install_path)
        install_buttons.addWidget(load_install_btn, stretch=1)
        # TASK-101: Load refuses an empty field, so this is the one way back to no install.
        self.install_clear_button = QPushButton("Clear")
        self.install_clear_button.setToolTip("Forget the install path set here; terrain goes back to flat colors.")
        self.install_clear_button.clicked.connect(self.clear_install_path)
        self.install_clear_button.setEnabled(existing_install is not None)
        install_buttons.addWidget(self.install_clear_button)
        layout.addLayout(install_buttons)

        self.install_status_label = QLabel("")
        self.install_status_label.setWordWrap(True)
        layout.addWidget(self.install_status_label)

        # Reflects whatever's actually configured right now (dialog-open
        # time), not just the outcome of the last "Load" click in this
        # session -- e.g. a path set via AOE2DE_INSTALL_PATH or a prior
        # session's config.yaml would otherwise leave this blank forever.
        if existing_install is not None:
            ok, message = asset_source.validate_install_path(existing_install)
            self._set_install_status(message, ok=ok)
        else:
            self._set_install_status(NO_INSTALL_STATUS, ok=False)

    def browse_install_path(self) -> None:
        start_dir = self.install_path_edit.text().strip() or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "Select AoE2DE install folder", start_dir)
        if path:
            self.install_path_edit.setText(path)

    def load_install_path(self) -> None:
        text = self.install_path_edit.text().strip()
        if not text:
            self._set_install_status("Enter or browse to an AoE2DE install path first.", ok=False)
            return

        ok, message = asset_source.validate_install_path(Path(text))
        if not ok:
            self._set_install_status(message, ok=False)
            self._window._log_status(f"Install path rejected ({text}): {message}", level=debug_log.WARNING)
            return

        path = Path(text)
        asset_source.set_install_path_override(path)
        asset_source.save_install_path_to_config(path)
        self._set_install_status(message, ok=True)
        self._window._log_status(f"Install path set to {path}: {message}{_sync_hi_res()}")
        self._after_install_change()

    def clear_install_path(self) -> None:
        """Drops the override and the saved path, so the art caches clear with it."""
        asset_source.save_install_path_to_config(None)
        asset_source.set_install_path_override(None)
        remaining = asset_source.get_de_install_path()  # only AOE2DE_INSTALL_PATH can still set one
        if remaining is None:
            self.install_path_edit.clear()
            self._set_install_status(NO_INSTALL_STATUS, ok=False)
            self._window._log_status(f"Install path cleared{_sync_hi_res()}")
        else:
            self.install_path_edit.setText(str(remaining))
            self._set_install_status(f"Saved path cleared; AOE2DE_INSTALL_PATH still sets {remaining}.", ok=True)
            self._window._log_status(f"Install path cleared; AOE2DE_INSTALL_PATH still sets {remaining}{_sync_hi_res()}")
        self._after_install_change()

    def _after_install_change(self) -> None:
        self.install_clear_button.setEnabled(asset_source.get_de_install_path() is not None)
        self._update_x2_art_label()
        terrain_catalog.install_changed()  # GH #271: a data mod's terrains and names follow the install's strings
        self._window.refresh_map()
        if game_dataset.data_mod() is not None:
            self._window.terrain_panel.reload_catalog()  # fresh rows, so fresh swatches too
        else:
            # The long-lived picker keeps its old swatches otherwise (see refresh_swatches()).
            self._window.terrain_panel.view.refresh_swatches()
        # The pending pick is sticky, so its card would otherwise wait for the next pick (TASK-337).
        self._window.units_panel.refresh_thumbnails()
        self._window.invalidate_ai_choices()  # GH #126: Personality lists this install's AIs
        self._refresh_profile_section()  # auto-detect derives the profile from the install
        self._window.data_mod_menu.install_changed()  # GH #58: its tables were read against the old install

    def _set_install_status(self, message: str, ok: bool) -> None:
        self._install_status_ok = ok
        set_label_ink(self.install_status_label, status_color(ok, on_tab_page=True))
        self.install_status_label.setText(message)

    def _add_profile_section(self, layout: QVBoxLayout) -> None:
        """The AoE2:DE profile folder row (GH #126), same shape as the install
        row, plus a read-only list of every folder content_roots scans."""
        profile_label = QLabel(
            "AoE2DE profile folder (usually found from the install): adds your own scenarios, custom AIs "
            "and your mods' art."
        )
        profile_label.setWordWrap(True)
        layout.addWidget(profile_label)

        profile_row = QHBoxLayout()
        self.profile_path_edit = QLineEdit()
        profile_row.addWidget(self.profile_path_edit, stretch=1)
        self.profile_browse_button = QPushButton("Browse…")
        self.profile_browse_button.clicked.connect(self.browse_profile_path)
        profile_row.addWidget(self.profile_browse_button)
        layout.addLayout(profile_row)

        button_row = QHBoxLayout()
        self.profile_load_button = QPushButton("Load")
        self.profile_load_button.clicked.connect(self.load_profile_path)
        button_row.addWidget(self.profile_load_button)
        self.profile_auto_button = QPushButton("Use auto-detect")
        self.profile_auto_button.setToolTip("Forget the folder set here and find it from the install again.")
        self.profile_auto_button.clicked.connect(self.use_auto_profile_path)
        button_row.addWidget(self.profile_auto_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        self.profile_status_label = QLabel("")
        self.profile_status_label.setWordWrap(True)
        layout.addWidget(self.profile_status_label)

        layout.addWidget(QLabel("Folders scanned for content:"))
        self.profile_roots_list = QListWidget()
        self.profile_roots_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.profile_roots_list.setFocusPolicy(Qt.NoFocus)
        # Long paths scroll sideways inside the list instead of widening the dialog.
        self.profile_roots_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.profile_roots_list.setWordWrap(False)
        layout.addWidget(self.profile_roots_list)
        self.profile_skipped_label = QLabel("")
        self.profile_skipped_label.setWordWrap(True)
        layout.addWidget(self.profile_skipped_label)

        self._refresh_profile_section(refill_field=True)

    def _fit_profile_list_height(self) -> None:
        self._fit_list_height(self.profile_roots_list)

    def _refresh_profile_section(self, *, refill_field: bool = False) -> None:
        """Status line, field state and scanned list from the live lookups.
        The field is only overwritten on open, or when nothing explicit is set."""
        source, raw = content_roots.profile_source()
        profile = content_roots.profile_path()
        from_env = source in (content_roots.SOURCE_ENV, content_roots.SOURCE_ENV_INVALID)
        if refill_field or from_env or source in (content_roots.SOURCE_AUTO, content_roots.SOURCE_NONE):
            shown = raw if raw is not None else (str(profile) if profile is not None else "")
            self.profile_path_edit.setText(shown)
        for widget in (self.profile_path_edit, self.profile_browse_button, self.profile_load_button):
            widget.setEnabled(not from_env)
        # Only a config.yaml setting has anything to forget.
        self.profile_auto_button.setEnabled(source in (content_roots.SOURCE_CONFIG, content_roots.SOURCE_CONFIG_INVALID))

        env = content_roots.PROFILE_ENV_VAR
        if source == content_roots.SOURCE_ENV:
            self._set_profile_status(f"Set by {env}, which overrides this field.", ok=True)
        elif source == content_roots.SOURCE_ENV_INVALID:
            self._set_profile_status(f"{env} points at {raw}, which is not a folder, so no profile is scanned.", ok=False)
        elif source == content_roots.SOURCE_CONFIG:
            self._set_profile_status("From config.yaml.", ok=True)
        elif source == content_roots.SOURCE_CONFIG_INVALID:
            self._set_profile_status(f"config.yaml points at {raw}, which is not a folder, so no profile is scanned.", ok=False)
        elif source == content_roots.SOURCE_AUTO:
            where = "your user folder" if sys.platform == "win32" else "the install"
            self._set_profile_status(f"Auto-detected from {where}.", ok=True)
        else:
            self._set_profile_status("No profile folder found: only the install's own content is offered.", ok=False)

        self.profile_roots_list.clear()
        for root in content_roots.content_roots():
            item = QListWidgetItem(f"{root.label}: {root.path}")
            item.setToolTip(str(root.path))
            self.profile_roots_list.addItem(item)
        if self.profile_roots_list.count() == 0:
            self.profile_roots_list.addItem("Nothing yet: set the install path above.")
        skipped = content_roots.skipped_mods(profile) if profile is not None else []
        # Every profile id's disabled mods, art or not; the Mod art list shows the active id's art mods.
        if len(skipped) == 1:
            note = (
                "1 mod disabled in the game's mod list is skipped; if it is in the profile the game last used "
                "and ships art, it is listed on the Mods tab, off until ticked."
            )
        elif skipped:
            note = (
                f"{len(skipped)} mods disabled in the game's mod list are skipped; any in the profile the game "
                "last used that ship art are listed on the Mods tab, off until ticked."
            )
        else:
            note = ""
        self.profile_skipped_label.setText(note)
        self.profile_skipped_label.setVisible(bool(skipped))
        self._fit_profile_list_height()
        # Built after this section on open; refreshed with it on every later profile or install change.
        if hasattr(self, "mod_art_list"):
            self._refresh_mod_art_list()

    def browse_profile_path(self) -> None:
        start_dir = self.profile_path_edit.text().strip() or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "Select AoE2DE profile folder", start_dir)
        if path:
            self.profile_path_edit.setText(path)

    def load_profile_path(self) -> None:
        text = self.profile_path_edit.text().strip()
        if not text:
            self._set_profile_status("Enter or browse to a profile folder first.", ok=False)
            return
        path = Path(text)
        if not path.is_dir() or not content_roots.has_profile_ids(path):
            message = (
                f"{text} is not a profile folder: it holds no numeric per-account folder "
                "(the one named 0 or after your Steam ID). Nothing saved."
            )
            self._set_profile_status(message, ok=False)
            self._window._log_status(f"Profile folder rejected ({text})", level=debug_log.WARNING)
            return
        asset_source.save_profile_path_to_config(path)
        self._window._apply_mod_art_change(f"Profile folder set to {path}", rescan=True)
        self._refresh_profile_section(refill_field=True)
        self._window.invalidate_ai_choices()  # Personality rescans the new folder's AIs

    def use_auto_profile_path(self) -> None:
        asset_source.save_profile_path_to_config(None)
        self._window._apply_mod_art_change("Profile folder: auto-detect", rescan=True)
        self._refresh_profile_section(refill_field=True)
        self._window.invalidate_ai_choices()

    def _set_profile_status(self, message: str, ok: bool) -> None:
        self._profile_status_ok = ok
        set_label_ink(self.profile_status_label, status_color(ok, on_tab_page=True))
        self.profile_status_label.setText(message)
