"""ViewerWindow's Help > Find Command side: the rows, the run and the focus return.

The rows come from the live menu bar, not a registry: many menu items (Open
Recent, the Macros, Scripts and Addons rows, Saved Views) are built at
runtime. `palette_entries()` emits each walked menu's `aboutToShow` first, the
refresh those menus already run when opened, then adds the window's keyed
actions that sit in no menu (mode switches, toolbar tools, player selection,
filters, trigger moves, Tool Value). The data mod menu is skipped whole: its
refresh scans every mod folder, and switching data mod belongs in its menu.

A command's id is its Settings > Keybinds id where it has one (a macro,
script or addon row carries it in `QAction.data()`), `recent:<path>` for an
Open Recent row, else `menu:<path>/<label>`. Recents (`command_recents`)
store ids; one that no longer resolves is not shown.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5 import sip
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAction, QApplication, QMenu

from descape import command_recents, command_refusal, command_search, debug_log, dynamic_keybinds, settings

FIND_COMMAND_ID = "help_find_command"
_ROW_ID_PREFIXES = (settings.MACRO_ROW_PREFIX, dynamic_keybinds.SCRIPT_PREFIX, dynamic_keybinds.ADDON_PREFIX)
_SKIPPED_MENUS = frozenset({"data_mod_menu"})
DRAG_REFUSAL = "Find Command: finish the drag first"


def _title(text: str) -> str:
    """A menu title or label as shown: mnemonic `&` dropped (`&&` kept as one), no trailing ellipsis."""
    plain = text.replace("&&", "\0").replace("&", "").replace("\0", "&").split("\t", 1)[0]
    return plain.removesuffix("…").removesuffix("...").strip()


class _ViewerPaletteMixin:
    def _show_find_command(self) -> None:
        """Help > Find Command. Refused mid-drag: the popup grabs the mouse, so the map would never see the release."""
        if QApplication.mouseButtons() != Qt.NoButton or self._stroke_in_progress():
            self._log_status(DRAG_REFUSAL)
            return
        from descape.command_palette import CommandPalette

        focus = QApplication.focusWidget()
        focus = focus if self._owns_widget(focus) else None
        host = focus.window() if focus is not None and focus.window() is not self else self
        if self._command_palette is None:
            self._command_palette = CommandPalette(self)
        self._command_palette.open(focus, host)

    def _walk_menu(self, menu: QMenu, path: tuple[str, ...], rows: list) -> None:
        if menu.objectName() in _SKIPPED_MENUS:
            return
        menu.aboutToShow.emit()
        path = (*path, _title(menu.title()))
        for action in menu.actions():
            if action.isSeparator() or not command_refusal.is_command(action):
                continue
            if action.menu() is not None:
                self._walk_menu(action.menu(), path, rows)
            else:
                rows.append((action, path, menu))

    def _palette_rows(self) -> list[tuple[str, QAction, str, str]]:
        """(id, action, label, path) for every listed command, menu order then the keyed extras."""
        keyed_ids = {action: action_id for action_id, action in self._keybind_actions.items()}
        found: list[tuple[QAction, tuple[str, ...], QMenu]] = []
        for top in self.menuBar().actions():
            if top.menu() is not None:
                self._walk_menu(top.menu(), (), found)
        rows, seen = [], set()
        for action, path, menu in found:
            data = action.data()
            if action in keyed_ids:
                command_id = keyed_ids[action]
            elif isinstance(data, str) and data.startswith(_ROW_ID_PREFIXES):
                command_id = data
            elif menu is self.recent_menu and isinstance(data, str):
                command_id = f"recent:{data}"
            else:
                command_id = f"menu:{'/'.join(path)}/{_title(action.text())}"
            if command_id in seen or command_id == FIND_COMMAND_ID:
                if command_id in seen:
                    debug_log.log(f"Find Command: two menu rows share the id {command_id}; listing the first")
                continue
            seen.add(command_id)
            where = " > ".join(path)
            if command_id.startswith("recent:"):
                where += f" ({Path(data).parent})"  # two files with one name stay told apart
            rows.append((command_id, action, _title(action.text()), where))
        for command_id, action in self._keybind_actions.items():
            if command_id in seen or command_id == FIND_COMMAND_ID or command_id in self.map_view.PAN_DIRECTIONS:
                continue
            seen.add(command_id)
            if command_id.startswith("tool_"):
                path = "Toolbar"
            else:
                section = command_id.split("_", 1)[0]
                path = settings.KEYBIND_SECTION_TITLES.get(section, section.title())
                tag = settings.keybind_mode_tag(command_id).strip(" ()")
                if tag and tag != path:
                    path = f"{path} ({tag})"
            rows.append((command_id, action, _title(settings.get_action_label(command_id)), path))
        return rows

    def _palette_enabled(self, command_id: str, action: QAction) -> bool:
        """A mode-scoped key's action stays enabled out of its mode; the palette greys it there."""
        return action.isEnabled() and settings.keybind_live_in(command_id, self.mode)

    def palette_entries(self) -> list[command_search.Entry]:
        """Every row Find Command can show, rebuilt on each open."""
        self._palette_actions = {}
        entries = []
        for command_id, action, label, path in self._palette_rows():
            self._palette_actions[command_id] = action
            key = settings.get_keybind(command_id) if not command_id.startswith(("menu:", "recent:")) else ""
            enabled = self._palette_enabled(command_id, action)
            entries.append(
                command_search.Entry(
                    id=command_id,
                    label=label,
                    path=path,
                    keys=(QKeySequence(key).toString(QKeySequence.NativeText),) if key else (),
                    tip=action.toolTip() if enabled else "",
                    keywords=command_search.KEYWORDS.get(command_id, ()),
                    enabled=enabled,
                    reason="" if enabled else command_refusal.reason(self, action, command_id),
                    checked=action.isChecked() if action.isCheckable() else None,
                )
            )
        return entries

    def recent_palette_commands(self) -> list[str]:
        return command_recents.get()

    def _palette_action(self, command_id: str) -> QAction | None:
        action = self._palette_actions.get(command_id)
        return None if action is None or sip.isdeleted(action) else action

    def run_palette_command(self, command_id: str) -> bool:
        """Runs a command as a menu click would, one event-loop turn later, after the popup has gone
        and focus is back; checked then, since trigger() on a disabled action still emits triggered.
        False only when the command is gone."""
        if self._palette_action(command_id) is None:
            return False

        def fire() -> None:
            live = self._palette_action(command_id)
            if live is None:
                self._log_status("Find Command: that command is no longer available", level=debug_log.WARNING)
                return
            if not self._palette_enabled(command_id, live):
                self._log_status(f"Find Command: {command_refusal.reason(self, live, command_id)}")
                return
            try:
                live.trigger()
            except RuntimeError:  # deleted between the check and the call
                self._log_status("Find Command: that command is no longer available", level=debug_log.WARNING)
                return
            command_recents.note(command_id)

        QTimer.singleShot(0, fire)
        return True

    def restore_palette_focus(self, widget) -> None:
        """Focus back where it was when Find Command opened, in its own window; else the map."""
        if QApplication.activeWindow() is None:
            return  # dismissed by a click into another application: leave activation there
        if widget is None or sip.isdeleted(widget) or not widget.isVisible():
            self._focus_map_view()
            return
        widget.window().activateWindow()
        widget.setFocus(Qt.OtherFocusReason)
