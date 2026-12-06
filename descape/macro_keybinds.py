"""A Settings > Keybinds row per saved macro: `macro_run_<stem>`, unbound by
default, in the Macros section after Manage Macros.

Qt-free. `sync()` hands the rows to `dynamic_keybinds.sync()`, which settles a
stored macro key that another live row also holds: a macro's key is always a
deliberate choice, so it takes the key from rows sitting on their default
key, and loses it to a customized row, a script or addon row, or a macro earlier in title order.
The window side (one hidden QAction per row) is `macro_menu.sync_keybinds()`.
"""

from __future__ import annotations

from collections.abc import Iterable

from descape import dynamic_keybinds, macro, macro_store, settings

PREFIX = settings.MACRO_ROW_PREFIX


def action_id(stem: str) -> str:
    return PREFIX + stem


def label(title: str) -> str:
    return f"Run Macro: {title}"


def rows(macros: Iterable[macro.Macro]) -> list[tuple[str, str, str]]:
    ordered = sorted(macros, key=lambda m: macro_store.title_key(m.title))
    return [(action_id(m.name), label(m.title), "") for m in ordered]


def sync(macros: Iterable[macro.Macro]) -> tuple[list[str], list[str]]:
    """Sets the rows, then settles each clash (`dynamic_keybinds.sync()`).
    Returns (status messages, the ids whose key was cleared), which the caller re-applies."""
    return dynamic_keybinds.sync(PREFIX, rows(macros), "Macro")


def forget(stem: str) -> None:
    """In-app delete: drops the stored key, so a new macro with the same stem starts unbound."""
    settings.drop_keybind(action_id(stem))
