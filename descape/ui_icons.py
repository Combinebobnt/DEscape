"""Names to QIcons, and which icon each tool, menu command, submenu header and toolbar or panel button gets.

`apply_icons(window)` is the one place icons are set; it runs once at the end of
`ViewerWindow.__init__` and again after each palette change, so a theme switch
re-inks everything. Checkable toggles get no icon: under Fusion a menu icon
replaces the checkmark.
"""

from __future__ import annotations

from functools import lru_cache

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QIcon, QImage, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QHeaderView,
    QMainWindow,
    QMenu,
    QStyle,
    QStyleOption,
    QStyleOptionHeader,
    QStyleOptionMenuItem,
    QStyleOptionToolBar,
    QStyleOptionToolButton,
    QToolBar,
    QToolButton,
    QWidget,
)

from descape import icon_art, saved_views, settings, themes

# 16 is the menus', 24 the toolbar's; 32 covers a 2x menu.
RENDERED_SIZES = (16, 24, 32)
RENDERED_RATIOS = (1.0, 2.0)

TOOL_ICONS: dict[str, str] = {tool.tool_id: f"tool-{tool.tool_id}" for tool in settings.TOOLS}

# settings.REBINDABLE_ACTIONS id -> icon, reached through ViewerWindow._keybind_actions.
ACTION_ICONS: dict[str, str] = {
    "file_new": "file-new",
    "file_new_default": "file-new",
    "file_open": "file-open",
    "file_browse_scenarios": "file-open",
    "file_close": "file-close",
    "file_save": "file-save",
    "file_save_as": "file-save-as",
    "file_convert": "file-convert",
    "file_convert_legacy": "file-convert",
    "file_import_triggers": "edit-paste",
    "file_recover_autosave": "file-recover",
    "file_exit": "file-exit",
    "edit_undo": "edit-undo",
    "edit_redo": "edit-redo",
    "edit_cut": "edit-cut",
    "edit_copy": "edit-copy",
    "edit_paste": "edit-paste",
    "edit_clipboard_history": "edit-clipboard-history",
    "edit_save_prefab": "edit-save-prefab",
    "edit_prefabs": "edit-prefabs",
    "edit_history": "edit-history",
    "edit_select_all": "select-all",
    "edit_deselect": "select-none",
    "edit_scatter_units": "edit-scatter",
    "edit_find_replace": "edit-find",
    "edit_flip_horizontal": "flip-horizontal",
    "edit_flip_vertical": "flip-vertical",
    "edit_rotate_group_ccw": "rotate-group-ccw",
    "edit_rotate_group_cw": "rotate-group-cw",
    "edit_settings": "settings",
    "unit_rotate_ccw": "rotate-ccw",
    "unit_rotate_cw": "rotate-cw",
    "unit_rotate_ccw_coarse": "rotate-ccw-quarter",
    "unit_rotate_cw_coarse": "rotate-cw-quarter",
    "unit_variant_prev": "variant-prev",
    "unit_variant_next": "variant-next",
    "unit_variant_random": "variant-random",
    "unit_select_stack": "select-stack",
    "unit_favorites": "unit-favorites",
    "map_resize": "map-resize",
    "map_mirror": "map-mirror",
    "map_disables": "map-disables",
    "map_swap_players": "map-swap-players",
    "analysis_run": "map-analysis",
    "macro_run": "macro-run",
    "macro_manage": "macro-manage",
    "script_open_folder": "file-open",
    "addon_open_folder": "file-open",
    "view_zoom_native": "view-zoom-native",
    "view_reset_layout": "view-reset-layout",
    **{f"savedview_go_{n}": "view-saved-go" for n in saved_views.SLOTS},
    **{f"savedview_save_{n}": "view-saved-save" for n in saved_views.SLOTS},
    "savedview_clear": "view-saved-clear",
    "help_find_command": "command-find",  # Edit's magnifier in another lens colour
    "help_guide": "help-guide",
    "help_keys": "help-keys",
    "help_web_guide": "help-web-guide",
    "help_release_notes": "help-release-notes",
    "help_report_bug": "help-report-bug",
    "help_github": "help-github",
    "help_about": "help-about",
    "help_debug_log": "help-debug-log",
    "filter_all_players": "filter-all-players",
    "filter_no_players": "filter-no-players",
    "filter_show_all": "filter-show-all",
    "filter_hide_all": "filter-hide-all",
}

# ViewerWindow attribute -> icon, for what has no rebindable row: the toolbar's own
# Rotate pair (separate QActions from the menu's) and the two popup buttons.
WINDOW_ICONS: dict[str, str] = {
    "rotate_ccw_toolbar_action": "rotate-ccw",
    "rotate_cw_toolbar_action": "rotate-cw",
    "filters_button": "filters",
    "more_tools_button": "more-tools",
}
# Open Recent's Clear entry is rebuilt with the menu, so it reads this name itself.
CLEAR_RECENT_ICON = "file-clear-recent"

# Submenu objectName -> icon for its header: a family's own icon where its rows share one.
# Rotate Selection takes the quarter turn's amber, since the blue arc would sit under Find's blue.
SUBMENU_ICONS: dict[str, str] = {
    "recent_menu": "file-recent",
    "data_mod_menu": "file-data-mod",
    "rotate_menu": "rotate-cw-quarter",
    "variant_menu": "variant-next",
    "flip_menu": "flip-horizontal",
    "saved_views_menu": "view-saved-go",
    "save_view_menu": "view-saved-save",
    "macros_menu": "macro-run",
    "scripts_menu": "tools-scripts",
    "addons_menu": "tools-addons",
}

# TriggerPanel attribute -> icon, for its reorder buttons; the Details pane's pair shares the trigger row's.
PANEL_BUTTON_ICONS: dict[str, str] = {
    "trigger_move_up_button": "move-up",
    "trigger_move_down_button": "move-down",
    "section_up_button": "section-up",
    "section_down_button": "section-down",
    "entry_move_up_button": "move-up",
    "entry_move_down_button": "move-down",
}

# The faces below are drawn by the live style into a tile, never assumed from palette roles.
_TILE = 32


def _style_option(option: QStyleOption, widget: QWidget) -> QStyleOption:
    # initFrom() works on C++-created widgets, whose protected initStyleOption() PyQt can't reach.
    option.initFrom(widget)
    if option.palette.currentColorGroup() == QPalette.Disabled:
        option.palette.setCurrentColorGroup(QPalette.Active if widget.isActiveWindow() else QPalette.Inactive)
    return option


def _sample(fill: QColor, draw, x: int = _TILE // 2, y: int = _TILE // 2) -> QColor:
    tile = QImage(_TILE, _TILE, QImage.Format_RGB32)
    tile.fill(fill)
    painter = QPainter(tile)
    try:
        draw(painter)
    finally:
        painter.end()
    return tile.pixelColor(x, y)


def menu_faces(menu: QMenu) -> tuple[QColor, QColor]:
    """The icon cell of a plain menu row and of the highlighted one (Fusion requests Active there)."""
    style = menu.style()
    option = _style_option(QStyleOptionMenuItem(), menu)
    size = style.pixelMetric(QStyle.PM_SmallIconSize, option, menu)
    option.rect = option.menuRect = QRect(0, 0, size * 4, size + 8)
    option.menuItemType = QStyleOptionMenuItem.Normal
    option.maxIconWidth = size
    # A transparent icon reserves the icon cell without inking the sample.
    blank = QPixmap(size, size)
    blank.fill(Qt.transparent)
    option.icon = QIcon(blank)
    # Fusion centres the icon in a leading column after its fixed item margin.
    x = option.maxIconWidth // 2 + 6
    if option.direction == Qt.RightToLeft:
        x = option.rect.right() - x
    enabled = option.state | QStyle.State_Enabled
    faces = []
    for selected in (False, True):
        option.state = enabled | QStyle.State_Selected if selected else enabled

        def draw(painter, option=option):
            painter.translate(-x, -option.rect.center().y())
            style.drawPrimitive(QStyle.PE_PanelMenu, option, painter, menu)
            style.drawControl(QStyle.CE_MenuItem, option, painter, menu)

        faces.append(_sample(option.palette.base().color(), draw, 0, 0))
    return faces[0], faces[1]


def _toolbar_face(toolbar: QToolBar) -> QColor:
    """The middle of the toolbar's own panel, which Fusion shades along its height."""
    option = _style_option(QStyleOptionToolBar(), toolbar)
    owner = toolbar.parentWidget()
    option.toolBarArea = owner.toolBarArea(toolbar) if isinstance(owner, QMainWindow) else Qt.TopToolBarArea
    option.positionOfLine = option.positionWithinLine = QStyleOptionToolBar.OnlyOne
    height = max(toolbar.height(), 1) if toolbar.isVisible() else _TILE
    option.rect = QRect(0, 0, _TILE, min(height, _TILE))

    def draw(painter):
        toolbar.style().drawControl(QStyle.CE_ToolBar, option, painter, toolbar)

    return _sample(option.palette.window().color(), draw, _TILE // 2, option.rect.height() // 2)


def _button_faces(widget: QWidget, auto_raise: bool, rest: QColor) -> tuple[QColor, QColor, QColor, QColor]:
    option = _style_option(QStyleOptionToolButton(), widget)
    option.rect = QRect(0, 0, _TILE, _TILE)
    base = QStyle.State_Enabled | (QStyle.State_AutoRaise if auto_raise else QStyle.State_Raised)
    faces = []
    for extra in (
        QStyle.State_MouseOver | QStyle.State_Raised,
        QStyle.State_On | QStyle.State_Sunken,
        QStyle.State_On | QStyle.State_Sunken | QStyle.State_MouseOver,
    ):
        option.state = base | extra

        def draw(painter, option=option):
            widget.style().drawPrimitive(QStyle.PE_PanelButtonTool, option, painter, widget)

        faces.append(_sample(rest, draw))
    return (rest, *faces)


def toolbar_faces(toolbar: QToolBar) -> tuple[QColor, QColor, QColor, QColor]:
    """An autoRaise toolbar button's face at rest, hovered, checked, and checked and hovered."""
    return _button_faces(toolbar, True, _toolbar_face(toolbar))


def tool_button_faces(button: QToolButton) -> tuple[QColor, QColor, QColor, QColor]:
    """A QToolButton's faces in toolbar_faces()' order; one not autoRaise shows its raised bevel at rest."""
    if button.autoRaise():
        parent = button.parentWidget()
        rest = _toolbar_face(parent) if isinstance(parent, QToolBar) else button.palette().color(QPalette.Window)
        return _button_faces(button, True, rest)
    option = _style_option(QStyleOptionToolButton(), button)
    option.rect = QRect(0, 0, _TILE, _TILE)
    option.state = QStyle.State_Enabled | QStyle.State_Raised

    def draw(painter):
        button.style().drawPrimitive(QStyle.PE_PanelButtonTool, option, painter, button)

    return _button_faces(button, False, _sample(button.palette().color(QPalette.Window), draw))


def header_face(header: QHeaderView) -> QColor:
    """A header section's face, where a header item's icon sits."""
    option = _style_option(QStyleOptionHeader(), header)
    option.rect = QRect(0, 0, _TILE * 2, _TILE)
    option.state |= QStyle.State_Enabled | QStyle.State_Raised
    option.orientation = header.orientation()

    def draw(painter):
        header.style().drawControl(QStyle.CE_HeaderSection, option, painter, header)

    return _sample(option.palette.window().color(), draw)

# The contrast an icon's ink and lip must reach on its face: a button or header face, and both menu
# rows, whose wider menu lip over 16 px edges needs the headroom (16 px panel icons pass --edges at 3.0).
TOOL_FLOOR = 3.0
MENU_FLOOR = 4.5

_NORMAL_OFF = (QIcon.Normal, QIcon.Off)
_ACTIVE_OFF = (QIcon.Active, QIcon.Off)
# Faces in toolbar_faces()' order: rest, hover (Active), checked (On), checked and hovered.
_TOOL_STATES = (_NORMAL_OFF, _ACTIVE_OFF, (QIcon.Normal, QIcon.On), (QIcon.Active, QIcon.On))


def _resolved(ink: QColor, face: QColor, floor: float) -> int:
    """The ink where it clears `floor` on the face, else black or white, whichever contrasts more."""
    if themes.contrast_ratio(ink.name(), face.name()) >= floor:
        return ink.rgba()
    return max((QColor(Qt.black), QColor(Qt.white)), key=lambda c: themes.contrast_ratio(c.name(), face.name())).rgba()


@lru_cache(maxsize=1024)
def _built(name: str, entries: tuple[tuple[int, int, int, bool], ...], backdrops: tuple[int, ...]) -> QIcon:
    """Keyed by value: (mode, state, ink and lip colour, menu art) per entry, plus the backdrops the accents adapt to.

    A palette that changes and changes back reuses its icons, and a changed window colour under
    an unchanged ink still misses, so no cache clear can be forgotten."""
    colours = tuple(QColor.fromRgba(b) for b in backdrops)
    painted: dict[tuple[int, bool, int, float], QPixmap] = {}
    built = QIcon()
    for mode, state, colour, menu in entries:
        for size in RENDERED_SIZES:
            for ratio in RENDERED_RATIOS:
                key = (colour, menu, size, ratio)
                if key not in painted:
                    ink = QColor.fromRgba(colour)
                    painted[key] = icon_art.paint_icon(name, size, ink, ratio, colours, rim=ink, menu=menu)
                built.addPixmap(painted[key], mode, state)
    # Disabled is left to Qt, which derives it from Normal.
    return built


def _icon(name: str, faces, states, floor: float, menu: bool) -> QIcon:
    if name not in icon_art.ICON_SHAPES:
        raise KeyError(f"{name!r} has no artwork in icon_art.ICON_SHAPES")
    ink = icon_art.ink_colour()
    entries = tuple((mode, state, _resolved(ink, face, floor), menu) for (mode, state), face in zip(states, faces, strict=True))
    return _built(name, entries, tuple(b.rgba() for b in icon_art.backdrop_colours()))


def menu_icon(name: str, faces: tuple[QColor, QColor]) -> QIcon:
    """A menu row's icon: Normal on the menu face, Active on the highlighted row (menu_faces())."""
    return _icon(name, faces, (_NORMAL_OFF, _ACTIVE_OFF), MENU_FLOOR, True)


def toolbar_icon(name: str, faces: tuple[QColor, QColor, QColor, QColor]) -> QIcon:
    """A toolbar button's icon at rest, hovered, checked, and checked and hovered (toolbar_faces())."""
    return _icon(name, faces, _TOOL_STATES, TOOL_FLOOR, False)


def panel_tool_icon(name: str, faces: tuple[QColor, QColor, QColor, QColor]) -> QIcon:
    """A raised checkable QToolButton's icon (tool_button_faces()): it asks for Normal, Off or On."""
    return _icon(name, (faces[0], faces[2]), (_NORMAL_OFF, _TOOL_STATES[2]), TOOL_FLOOR, False)


def header_icon(name: str, face: QColor) -> QIcon:
    """A header section's icon (header_face())."""
    return _icon(name, (face,), (_NORMAL_OFF,), TOOL_FLOOR, False)


def icon(name: str) -> QIcon:
    """A menu icon on the faces Fusion's palette implies, for a caller with no menu to sample."""
    app = QApplication.instance()
    palette = app.palette() if app is not None else QPalette()
    return menu_icon(name, (QColor(palette.color(QPalette.Base)).lighter(108), QColor(palette.color(QPalette.Highlight))))


def window_menu_faces(window) -> tuple[QColor, QColor]:
    """The faces of the window's own menus; every menu it opens shares their style and palette."""
    return menu_faces(window.recent_menu)


def apply_icons(window) -> None:
    """Every tool, menu command and toolbar button icon. Raises on a table entry the window
    lacks, so a renamed action fails here rather than losing its icon."""
    menu_states = window_menu_faces(window)
    bar_states = toolbar_faces(window.main_toolbar)
    for tool_id, name in TOOL_ICONS.items():
        action = getattr(window, f"{tool_id}_action")
        action.setIcon(toolbar_icon(name, bar_states))
        # Tools are checkable, so More Tools' menu keeps its radio mark rather than the icon.
        action.setIconVisibleInMenu(False)
    for action_id, name in ACTION_ICONS.items():
        try:
            action = window._keybind_actions[action_id]
        except KeyError:
            raise KeyError(f"ui_icons.ACTION_ICONS names {action_id!r}, which has no action") from None
        action.setIcon(menu_icon(name, menu_states))
    for attr, name in WINDOW_ICONS.items():
        getattr(window, attr).setIcon(toolbar_icon(name, bar_states))
    for object_name, name in SUBMENU_ICONS.items():
        menu = window.findChild(QMenu, object_name)
        if menu is None:
            raise KeyError(f"ui_icons.SUBMENU_ICONS names {object_name!r}, which no window menu has")
        menu.menuAction().setIcon(menu_icon(name, menu_states))
    for attr, name in PANEL_BUTTON_ICONS.items():
        button = getattr(window.trigger_panel, attr)
        button.setIcon(panel_tool_icon(name, tool_button_faces(button)))
    if window.clear_recent_action is not None:
        window.clear_recent_action.setIcon(menu_icon(CLEAR_RECENT_ICON, menu_states))
    # The More Tools button wears the active tool's icon while that tool is in its menu.
    window._update_more_tools_button()
    # Built per populate, so an open form's are in no table here.
    window.trigger_panel.refresh_pick_icons()
