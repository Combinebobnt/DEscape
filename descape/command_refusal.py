"""Help > Find Command's greyed rows: why a disabled command cannot run now.

A command that cannot run is still listed, greyed, with a reason under it,
since one that vanished would be the one the user is hunting for. `reason()`
is asked only for a disabled action and walks a chain, first hit wins:

1. no map open;
2. a macro run or another edit in progress;
3. the gate already wrote the reason into the action's tooltip (marked with
   `tip_explains()` where the gate is built);
4. the document is read-only (its game's data, a compatibility document, a
   pre-DE band's families), for a tool or Save: a lock greys a tool in its
   own mode too, so it is the reason that outlasts a mode switch;
5. the command belongs to another mode, then the lock for the remaining
   write commands (never for one that only reads or changes the view);
6. the file failed its load-time checks;
7. it needs a square map;
8. it has nothing to act on (`_TARGET_REASONS`);
9. the fallback, which `tests/test_command_palette.py` keeps unreached.

Two markers, both QAction dynamic properties set where the menus build their
rows: `tip_explains()` for a gate whose disabled tooltip is its reason, and
`not_a_command()` for a placeholder or summary row ("(No macros)") that the
palette must skip.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt5.QtWidgets import QAction

from descape import legacy_write, settings

_TIP_EXPLAINS = "descapeTipExplains"
_NOT_A_COMMAND = "descapeNotACommand"
_UNAVAILABLE = " (unavailable: "

NO_MAP = "Open a map first"
REPLAYING = "Wait for the macro run to finish"
BUSY = "Another edit is still running"
LOAD_CHECKS = "This file failed its load-time checks, so it cannot be edited or saved."
SQUARE = "Needs a square map"
FALLBACK = "Not available right now"
NO_MACRO = "No macro saved yet: Record Macro records one"
SELECT_UNITS = "Select units first"

# The read-only family a write command is checked under (rule 4); every other id takes the plain lock.
_TERRAIN_IDS = frozenset(
    f"tool_{t}" for t in ("draw", "spray", "fill", "draw_line", "draw_rect", "replace_brush", "clone", "text")
)
_ELEVATION_IDS = frozenset({"tool_elevation", "tool_set_level"})
_SAVE_IDS = frozenset({"file_save", "file_save_as"})
# Commands that only read or change the view: a lock never greys them, so it is never their reason.
_READ_PREFIXES = ("view_", "savedview_", "help_", "elevation_", "filter_", "player_select_", "mode_", "adjust_")
_READ_IDS = frozenset({"edit_copy", "edit_deselect", "edit_select_all", "tool_pan", "tool_ruler", "analysis_run", "file_close"})
# Rule 7: commands whose gate adds the square-map requirement.
_SQUARE_IDS = frozenset({"tool_elevation", "tool_set_level", "map_mirror", "map_resize"})


def tip_explains(action: QAction) -> QAction:
    """Marks `action` as one whose disabled tooltip is the reason it is off."""
    action.setProperty(_TIP_EXPLAINS, True)
    return action


def not_a_command(action: QAction) -> QAction:
    """Marks a placeholder or summary menu row the palette never lists."""
    action.setProperty(_NOT_A_COMMAND, True)
    return action


def is_command(action: QAction) -> bool:
    return not action.property(_NOT_A_COMMAND)


def _tip_reason(action: QAction) -> str:
    tip = action.toolTip()
    if _UNAVAILABLE in tip and tip.endswith(")"):
        return tip[tip.index(_UNAVAILABLE) + len(_UNAVAILABLE):-1]
    return tip


def _select_units(window) -> str:
    return SELECT_UNITS if window.mode == "units" else "Works in Units mode only"


def _clipboard(window) -> str:
    if window.mode == "triggers":
        return "Nothing on the clipboard to paste, or this file's triggers cannot be edited"
    return "Nothing on the clipboard to paste"


def _cut(window) -> str:
    if window.mode == "triggers":
        return "Select triggers first"
    return SELECT_UNITS if window.mode == "units" else "Works in Triggers or Units mode"


def _copy(window) -> str:
    return "Select triggers first" if window.mode == "triggers" else "Select a region or units first"


_TARGET_REASONS: dict[str, Callable[..., str]] = {
    "edit_undo": lambda w: "Nothing to undo",
    "edit_redo": lambda w: "Nothing to redo",
    "edit_cut": _cut,
    "edit_copy": _copy,
    "edit_save_prefab": lambda w: "Copy a region or units first",
    "edit_paste": _clipboard,
    "unit_variant_prev": _select_units,
    "unit_variant_next": _select_units,
    "unit_variant_random": _select_units,
    "unit_select_stack": _select_units,
    **dict.fromkeys(
        ("unit_rotate_ccw", "unit_rotate_cw", "unit_rotate_ccw_coarse", "unit_rotate_cw_coarse"),
        lambda w: "Select units or paste a region first",
    ),
    **dict.fromkeys(
        ("edit_flip_horizontal", "edit_flip_vertical", "edit_rotate_group_ccw", "edit_rotate_group_cw"),
        lambda w: "Select a region or units first",
    ),
    **{f"macro_orient_{e}": (lambda w: NO_MACRO) for e in ("id", "r", "r2", "r3", "mx", "my", "d", "a")},
    "edit_select_all": lambda w: "No triggers to select",
    "edit_deselect": lambda w: "Nothing is selected",
    "view_isometric": lambda w: "Works in Elevation View Flat only",
    "view_trigger_detail_dock": lambda w: "Works in Triggers mode only",
    "view_objectives_dock": lambda w: "Works in Triggers mode only",
    "adjust_increment": lambda w: "The current tool has no size or level to change",
    "adjust_decrement": lambda w: "The current tool has no size or level to change",
    "variable_add": lambda w: "Works in Trigger Variables, with a name typed",
    "variable_rename": lambda w: "Works in Trigger Variables, with a variable selected",
    "variable_remove": lambda w: "Works in Trigger Variables, with a variable selected",
    "map_swap_players": lambda w: "Needs at least two players: raise Number of Players in Players mode",
    "map_disables": lambda w: "This file's Disabled Objects could not be verified, so they cannot be edited",
}


def _mode_reason(window, action: QAction, command_id: str) -> str:
    if command_id.startswith("tool_"):
        tool = next((t for t in settings.TOOLS if f"tool_{t.tool_id}" == command_id), None)
        if tool is not None and not action.isVisible():
            names = [settings.MODE_LABELS[m] for m in tool.modes]
            article = "An" if names[0][0] in "AEIOU" else "A"
            return f"{article} {' or '.join(names)} mode tool: switch to {names[0]} mode first"
    modes = settings.keybind_modes(command_id)
    if modes and not settings.keybind_live_in(command_id, window.mode):
        names = [text for mode, text in settings.MODE_LABELS.items() if mode in modes]
        return f"Works in {' or '.join(names)} mode only"
    return ""


def _lock_reason(window, command_id: str) -> str | None:
    if command_id in _READ_IDS or command_id.startswith(_READ_PREFIXES):
        return None  # reads: a lock is never why they are off
    if command_id in _TERRAIN_IDS:
        return window.terrain_lock_reason(legacy_write.TERRAIN)
    if command_id in _ELEVATION_IDS:
        return window.terrain_lock_reason(legacy_write.ELEVATION)
    if command_id in _SAVE_IDS:
        return window.terrain_lock_reason(legacy_write.ANY)
    return window.game_data_lock_reason()


def reason(window, action: QAction, command_id: str) -> str:
    """Why the disabled `action` cannot run now; never empty."""
    if window.scenario is None and command_id != "edit_save_prefab":  # a prefab saves from the clipboard
        return NO_MAP
    if window._replaying:
        return REPLAYING
    if window._busy:
        return BUSY
    if action.property(_TIP_EXPLAINS) and (tip := _tip_reason(action)):
        return tip
    # A write tool on a locked document stays greyed in its own mode, so its lock comes first.
    lock = _lock_reason(window, command_id) if window.scenario is not None else None
    if lock and (command_id.startswith("tool_") or command_id in _SAVE_IDS):
        return lock
    if mode := _mode_reason(window, action, command_id):
        return mode
    if lock:
        return lock
    if window.scenario is None:
        return _TARGET_REASONS["edit_save_prefab"](window)
    if not window.scenario.terrain_write_supported:
        return LOAD_CHECKS
    if command_id in _SQUARE_IDS and not window.scenario.map_is_square:
        return SQUARE
    target = _TARGET_REASONS.get(command_id)
    return target(window) if target is not None else FALLBACK


__all__ = ["FALLBACK", "NO_MAP", "is_command", "not_a_command", "reason", "tip_explains"]
