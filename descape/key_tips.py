"""Tooltips that name a control's bound key as `Label (Key): tip`.

A control outside a menu that runs a keybound command follows that command's
QAction: the key shown is the action's live shortcut, which apply_keybind()
clears outside the action's modes (GH #267), so a mode switch, a rebind and a
settings import all refresh the tip through QAction.changed.
"""

from __future__ import annotations

from PyQt5.QtCore import QObject, QSignalBlocker, Qt
from PyQt5.QtGui import QKeySequence

from descape import settings
from descape.terrain_style import TERRAIN_STYLES, label_for

_LABEL = "keyTipLabel"
_BASE = "keyTipBase"
_FOLLOWER = "_key_tip_follower"


def compose(label: str, key: str, tip: str) -> str:
    """`Label (Key): tip`, or the bare tip when no key is bound."""
    return f"{label} ({key}): {tip}" if key else tip


def native(action) -> str:
    """The action's live shortcuts in the platform's own text, joined by " / "."""
    return " / ".join(
        s.toString(QKeySequence.NativeText) for s in action.shortcuts() if not s.isEmpty()
    )


def _keys(actions) -> str:
    return " / ".join(k for k in (native(a) for a in actions) if k)


class _Follower(QObject):
    """Recomposes one target's tip. Parented to the target (or the combo), so
    PyQt drops its connections when that is destroyed: the actions outlive a
    per-open dialog."""

    def __init__(self, parent, apply, actions):
        super().__init__(parent)
        self._apply = apply
        self._actions = actions
        for action in actions:
            action.changed.connect(self.refresh)

    def refresh(self) -> None:
        self._apply(_keys(self._actions))


def follow(target, label: str, *actions) -> None:
    """Make `target` (a QWidget or QAction) show `label` and its actions' live
    key in its tooltip. Its current tooltip becomes the base tip; later
    rewrites go through set_tip()."""
    target.setProperty(_LABEL, label)
    target.setProperty(_BASE, target.toolTip())

    def apply(key: str) -> None:
        text = compose(target.property(_LABEL), key, target.property(_BASE))
        if target.toolTip() != text:
            target.setToolTip(text)

    follower = _Follower(target, apply, list(actions))
    follower.setObjectName(_FOLLOWER)
    follower.refresh()


def base(target) -> str:
    """The tip without its key: what follow() or set_tip() stored, else the tooltip."""
    stored = target.property(_BASE)
    return stored if stored is not None else target.toolTip()


def set_tip(target, tip: str) -> None:
    """Replace a followed target's base tip and recompose; on any other target,
    just set the tip."""
    if target.property(_LABEL) is None:
        target.setToolTip(tip)
        return
    follower = target.findChild(_Follower, _FOLLOWER, Qt.FindDirectChildrenOnly)
    if follower is None:
        raise RuntimeError(f"followed {target!r} lost its key-tip follower")
    target.setProperty(_BASE, tip)
    follower.refresh()


def follow_item(combo, index: int, label: str, action, tip: str, bare: str | None = None) -> None:
    """follow() for one combo row, through its Qt.ToolTipRole. `bare` is the
    keyless tip when it differs from `tip`."""

    def apply(key: str) -> None:
        text = compose(label, key, tip) if key else (tip if bare is None else bare)
        if combo.itemData(index, Qt.ToolTipRole) == text:
            return
        # Qt 5 emits currentTextChanged for any data change on the current row.
        with QSignalBlocker(combo):
            combo.setItemData(index, text, Qt.ToolTipRole)

    _Follower(combo, apply, [action]).refresh()


def wire_window(window) -> None:
    """Every control in the main window that runs a keybound command outside a
    menu. Run once, after the window's keybind actions hold their keys."""
    follow(window.rotate_ccw_toolbar_action, "Rotate ↺", window.rotate_ccw_action)
    follow(window.rotate_cw_toolbar_action, "Rotate ↻", window.rotate_cw_action)
    for index, (mode_id, text) in enumerate(settings.MODE_LABELS.items()):
        follow_item(
            window.mode_combo, index, settings.get_action_label(f"mode_{mode_id}"),
            getattr(window, f"mode_{mode_id}_action"), f"Switch to {text} mode",
        )
    combo = window.terrain_style_combo
    for index, style in enumerate(TERRAIN_STYLES):
        label = label_for(style)
        row_tip = combo.itemData(index, Qt.ToolTipRole)
        follow_item(
            combo, index, label, window.elevation_actions[f"elevation_{style}"],
            row_tip.removeprefix(f"{label}: "), bare=row_tip,
        )
    follow(window.wall_pick_button, "Last-Used Wall", window.wall_pick_action)
    window.brush_size_spin.setToolTip("Brush size in tiles")
    follow(window.brush_size_spin, "Brush size", window.tool_value_inc_action, window.tool_value_dec_action)

    panel = window.trigger_panel
    up, down = window.trigger_move_actions["trigger_move_up"], window.trigger_move_actions["trigger_move_down"]
    for button in (panel.trigger_move_up_button, panel.entry_move_up_button):
        follow(button, "Move Up", up)
    for button in (panel.trigger_move_down_button, panel.entry_move_down_button):
        follow(button, "Move Down", down)
    follow(panel.variables_button, "Trigger Variables", panel.variables_action)
    follow(panel.trigger_clipboard_copy_button, "Copy", window.copy_action)
    follow(panel.trigger_paste_button, "Paste", window.paste_action)

    units = window.units_panel
    follow(units.garrison_cut_button, "Cut", window.cut_action)
    follow(units.garrison_copy_button, "Copy", window.copy_action)
    follow(units.garrison_paste_button, "Paste", window.paste_action)


def follow_variable_buttons(dialog, actions) -> None:
    """The Variables dialog's Add/Rename/Remove, when built with the panel's actions."""
    for op, label in (("add", "Add"), ("rename", "Rename"), ("remove", "Remove")):
        action = actions.get(f"variable_{op}")
        if action is not None:
            follow(getattr(dialog, f"{op}_button"), label, action)
