"""Help > Find Command's recent picks: the command ids last run from it,
newest first, kept in config.yaml as `recent_commands`.

Read and written through `settings._load_config()` / `_save_config()`, as
`settings_snapshot.py` does. An id is a Settings > Keybinds id or the
palette's own `menu:` / `recent:` form (`viewer_palette.py`); one that
no longer resolves is simply not shown.
"""

from __future__ import annotations

from descape import settings

KEY = "recent_commands"
LIMIT = 8


def get() -> list[str]:
    """The ids, newest first; an unknown or malformed value reads as none."""
    value = settings._load_config().get(KEY)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item][:LIMIT]


def note(command_id: str) -> None:
    """Moves `command_id` to the front, keeping `LIMIT`."""
    config = settings._load_config()
    config[KEY] = [command_id, *(item for item in get() if item != command_id)][:LIMIT]
    settings._save_config(config)


__all__ = ["KEY", "LIMIT", "get", "note"]
