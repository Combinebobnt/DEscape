"""Settings > Keybinds rows that come and go with files: one per script
(`script_run_<stem>`, section Scripts) and per addon command
(`addon_run_<name>`, section Addons), unbound by default, plus the clash
settling the per-macro rows (`macro_keybinds.py`) share.

Qt-free. `sync()` hands a group's rows to `settings.set_dynamic_rows()` and
settles each stored key that another live row also holds. A dynamic row's key
is always a deliberate choice, so it takes the key from built-in rows sitting
on their default, and loses it to a customized built-in, to a live row of
another dynamic group, or to an earlier row of its own group. A binding whose
script or command is absent this launch is parked: kept in config.yaml with
no row, so no walk reports or clears it, and settled like any other once its
row returns. The window side (one hidden QAction per row) is
`dynamic_key_actions.sync()`.
"""

from __future__ import annotations

from collections.abc import Iterable

from descape import settings

SCRIPT_PREFIX = "script_run_"
ADDON_PREFIX = "addon_run_"


def script_rows(entries) -> list[tuple[str, str, str]]:
    """One row per `scripting.ScriptEntry`, in the folder's order."""
    return [(SCRIPT_PREFIX + entry.name, f"Run Script: {entry.title}", "") for entry in entries]


def addon_rows(commands) -> list[tuple[str, str, str]]:
    """One row per `addon_api.AddonCommand`, in registration order."""
    return [(ADDON_PREFIX + command.name, f"Addon: {command.title}", "") for command in commands]


def sync(prefix: str, rows: Iterable[tuple[str, str, str]], noun: str) -> tuple[list[str], list[str]]:
    """Sets the group's rows, then settles each clash, in row order. `noun`
    starts each message ("Macro", "Script"). Returns (status messages, the
    ids whose key was cleared), which the caller re-applies."""
    rows = list(rows)
    settings.set_dynamic_rows(prefix, rows)
    titles = {row_id: label.split(": ", 1)[-1] for row_id, label, _default in rows}
    messages: list[str] = []
    cleared: list[str] = []
    synced: set[str] = set()
    for row_id, _label, _default in rows:
        key = settings.get_keybind(row_id)
        conflicts = settings.keybind_conflicts(key, row_id)
        # A row later in this group loses to this one when its turn comes.
        later = [h for h in conflicts if h.startswith(prefix) and h not in synced]
        hits = [h for h in conflicts if h not in later]
        synced.add(row_id)
        if not hits:
            continue
        title = titles[row_id]
        kept = [h for h in hits if settings.is_dynamic_row(h) or settings.get_keybind(h) != settings.get_default_keybind(h)]
        if not kept:
            settings.set_keybind(row_id, key)  # clears every holder, a later row of this group too
            cleared.extend(conflicts)
            messages.append(f'{noun} "{title}" took {key} from {_names(hits)}')
            messages += [f'{noun} "{titles[h]}": {key} is {title}\'s, so its key was cleared' for h in later]
        else:
            settings.set_keybind(row_id, "")
            messages.append(f'{noun} "{title}": {key} is {_names(kept)}\'s, so its key was cleared')
    return messages, cleared


def _names(action_ids: list[str]) -> str:
    return ", ".join(settings.get_action_label(a) for a in action_ids)


__all__ = ["ADDON_PREFIX", "SCRIPT_PREFIX", "addon_rows", "script_rows", "sync"]
