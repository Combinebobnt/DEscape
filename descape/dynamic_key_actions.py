"""The window side of the dynamic Settings > Keybinds rows (macros, scripts,
addon commands): one hidden QAction per live row, so its key works before
its submenu ever opens. Qt, but owns no window state: each caller passes the
dict it keeps its group's actions in.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PyQt5.QtWidgets import QAction

from descape import debug_log


def sync(window, actions: dict[str, QAction], live: dict[str, tuple[str, Callable[[], None]]],
         messages: Iterable[str], cleared: Iterable[str]) -> None:
    """Makes `actions` match `live` (id -> (label, run)), logs the clash
    messages, and re-applies the keys of the live rows and of the ids a clash
    cleared."""
    for message in messages:
        window._log_status(message, level=debug_log.WARNING)
    keyed = getattr(window, "_keybind_actions", None)  # absent before _build_keybind_actions()
    for action_id in [a for a in actions if a not in live]:
        action = actions.pop(action_id)
        window.removeAction(action)
        action.deleteLater()
        if keyed is not None:
            keyed.pop(action_id, None)
    for action_id, (label, run) in live.items():
        action = actions.get(action_id)
        if action is None:
            action = QAction(window)
            window.addAction(action)
            actions[action_id] = action
        else:
            action.triggered.disconnect()
        # Reconnected each time: a script's or command's runner may change with its file.
        action.triggered.connect(lambda _checked=False, run=run: run())
        action.setText(label)
        if keyed is not None:
            keyed[action_id] = action
    if keyed is not None:
        for action_id in [*live, *cleared]:
            window.apply_keybind(action_id)


__all__ = ["sync"]
