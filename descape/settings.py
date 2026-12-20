"""General app settings -- not game-resource loading (see asset_source.py for
that), but still persisted to the same config.yaml (OS-standard per-user
location, not repo-relative), under their own keys.

Simpler than asset_source.py's install-path handling on purpose: no env-var
tier, no cross-process override concept -- just an in-memory value loaded
once and written straight through to disk on change.
"""

from __future__ import annotations

import base64
import contextlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from descape import (
    asset_source,
    debug_log,
    edge_ticks,
    games,
    grid_overlay,
    iso_geometry,
    saved_views,
    terrain_style,
    themes,
    tool_options,
    trigger_organize,
    view_layers,
)
from descape.asset_source import CONFIG_PATH
from descape.themes import normalize_hex as _normalize_hex

_zoom_centered_on_cursor: bool | None = None


def _load_config() -> dict:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        return yaml.safe_load(asset_source.read_config_text(CONFIG_PATH)) or {}
    except (yaml.YAMLError, OSError):
        return {}


def _is_int(value) -> bool:
    # Exact: a YAML `true` or `3.0` must not pass an int getter's gate (TASK-497).
    return type(value) is int


def _save_config(config: dict) -> None:
    # Looks up this module's own CONFIG_PATH at call time, not import time,
    # so a test's monkeypatch of settings.CONFIG_PATH (constraint: it's a
    # bind-by-value import, so there are two module attributes to patch)
    # still takes effect.
    asset_source.write_config_file(CONFIG_PATH, config)
    for listener in _SAVE_LISTENERS.copy():  # a listener may remove itself
        try:
            listener(config)
        except Exception as e:  # noqa: BLE001 -- a stale listener must never break a save
            debug_log.error(f"Settings save listener failed: {e!r}")


# GH #191: called with the dict just written, after every save (Settings' Apply button). CAPS, so not a memo.
_SAVE_LISTENERS: list[Callable[[dict], None]] = []


def add_save_listener(listener: Callable[[dict], None]) -> None:
    _SAVE_LISTENERS.append(listener)


def remove_save_listener(listener: Callable[[dict], None]) -> None:
    with contextlib.suppress(ValueError):
        _SAVE_LISTENERS.remove(listener)


# Settings > Appearance's graphics-quality slider -- render.
# tile_pixels_for_map() scales its base tile_px by 2**(quality -
# GRAPHICS_QUALITY_DEFAULT), so each stage away from Default is a power-of-
# two step (halving/doubling), matching what the old boolean "potato mode"
# already did for its one stage (quality 2 here reproduces it exactly).
GRAPHICS_QUALITY_LABELS: dict[int, str] = {1: "Potatest", 2: "Potato", 3: "Default", 4: "Enhanced"}
GRAPHICS_QUALITY_DEFAULT = 3
GRAPHICS_QUALITY_MIN = min(GRAPHICS_QUALITY_LABELS)
GRAPHICS_QUALITY_MAX = max(GRAPHICS_QUALITY_LABELS)

_graphics_quality: int | None = None


def get_graphics_quality() -> int:
    """1-4 graphics quality stage (see GRAPHICS_QUALITY_LABELS), falling
    back to GRAPHICS_QUALITY_DEFAULT if never set or malformed. Migrates
    the legacy boolean "potato_mode" key on first read if "graphics_quality"
    itself isn't present in config.yaml (True -> 2/"Potato", the equivalent
    halved resolution; False/missing -> the default)."""
    global _graphics_quality
    if _graphics_quality is None:
        config = _load_config()
        raw = config.get("graphics_quality")
        if raw is None and "potato_mode" in config:
            raw = 2 if config.get("potato_mode") else GRAPHICS_QUALITY_DEFAULT
        _graphics_quality = raw if _is_int(raw) and raw in GRAPHICS_QUALITY_LABELS else GRAPHICS_QUALITY_DEFAULT
    return _graphics_quality


def set_graphics_quality(value: int) -> None:
    if value not in GRAPHICS_QUALITY_LABELS:
        raise ValueError(f"graphics_quality must be one of {sorted(GRAPHICS_QUALITY_LABELS)}, got {value!r}")
    global _graphics_quality
    _graphics_quality = value
    config = _load_config()
    config["graphics_quality"] = value
    config.pop("potato_mode", None)  # fully migrated once set through the new control
    _save_config(config)


# Held-key pan speed, in VIEWPORT px/s -- matching middle-drag's pixel deltas,
# so a fixed speed covers proportionally fewer tiles the further you zoom in.
PAN_SPEED_MIN = 200
PAN_SPEED_MAX = 2000
PAN_SPEED_DEFAULT = 700

_pan_speed: int | None = None


def get_pan_speed() -> int:
    """Viewport px/s for the view_pan_* held-key pan, clamped into
    [PAN_SPEED_MIN, PAN_SPEED_MAX] and falling back to PAN_SPEED_DEFAULT if
    never set or malformed."""
    global _pan_speed
    if _pan_speed is None:
        raw = _load_config().get("pan_speed")
        value = raw if _is_int(raw) else PAN_SPEED_DEFAULT
        _pan_speed = max(PAN_SPEED_MIN, min(PAN_SPEED_MAX, value))
    return _pan_speed


def set_pan_speed(value: int) -> None:
    global _pan_speed
    _pan_speed = max(PAN_SPEED_MIN, min(PAN_SPEED_MAX, int(value)))
    config = _load_config()
    config["pan_speed"] = _pan_speed
    _save_config(config)


# View > Layers > Translucent Walls' opacity, Settings > Appearance (GH #35).
# The bounds live in view_layers, which stays a leaf.
_wall_opacity_pct: int | None = None


def get_wall_opacity_pct() -> int:
    """Translucent Walls' opacity in percent, clamped into
    [WALL_OPACITY_MIN_PCT, WALL_OPACITY_MAX_PCT] and falling back to
    WALL_OPACITY_DEFAULT_PCT if never set or malformed."""
    global _wall_opacity_pct
    if _wall_opacity_pct is None:
        raw = _load_config().get("wall_opacity_pct")
        value = raw if _is_int(raw) else view_layers.WALL_OPACITY_DEFAULT_PCT
        _wall_opacity_pct = max(view_layers.WALL_OPACITY_MIN_PCT, min(view_layers.WALL_OPACITY_MAX_PCT, value))
    return _wall_opacity_pct


def set_wall_opacity_pct(value: int) -> None:
    global _wall_opacity_pct
    _wall_opacity_pct = max(view_layers.WALL_OPACITY_MIN_PCT, min(view_layers.WALL_OPACITY_MAX_PCT, int(value)))
    config = _load_config()
    config["wall_opacity_pct"] = _wall_opacity_pct
    _save_config(config)


# App-chrome theme, Settings > Appearance: a themes.THEME_CHOICES id plus per-role
# overrides. See viewer_dialogs.apply_theme() for what it does and doesn't
# affect. Replaces the old `dark_mode` bool, migrated on read below.
_theme: str | None = None
_theme_colors: dict[str, str] | None = None


def get_theme() -> str:
    """The active theme id (a preset or System). If `theme` is absent, reads the legacy
    `dark_mode` bool once (true -> dark, else light), the potato_mode shape;
    an unknown id falls back to themes.THEME_DEFAULT (System)."""
    global _theme
    if _theme is None:
        config = _load_config()
        raw = config.get("theme")
        if raw is None and "dark_mode" in config:
            raw = "dark" if config.get("dark_mode") else "light"
        _theme = raw if isinstance(raw, str) and raw in themes.THEME_CHOICES else themes.THEME_DEFAULT
    return _theme


def set_theme(preset_id: str) -> None:
    """Switching preset clears every override. Raises ValueError, writing
    nothing, on an unknown id."""
    if preset_id not in themes.THEME_CHOICES:
        raise ValueError(f"theme must be one of {list(themes.THEME_CHOICES)}, got {preset_id!r}")
    global _theme, _theme_colors
    _theme = preset_id
    _theme_colors = {}
    config = _load_config()
    config["theme"] = preset_id
    config["theme_colors"] = {}
    config.pop("dark_mode", None)  # fully migrated once set through the new control
    _save_config(config)


def _load_theme_colors() -> dict[str, str]:
    global _theme_colors
    if _theme_colors is None:
        persisted = _load_config().get("theme_colors", {})
        _theme_colors = {}
        if isinstance(persisted, dict):
            for role_id, value in persisted.items():
                if role_id not in themes.ROLE_IDS:
                    continue
                # malformed -- this role follows the preset, others unaffected
                with contextlib.suppress(ValueError):
                    _theme_colors[role_id] = _normalize_hex(value)
    return _theme_colors


def get_theme_colors() -> dict[str, str]:
    """A copy of the per-role overrides, {role_id: "#rrggbb"}; none under System,
    whatever config.yaml holds (an override is relative to one preset)."""
    return {} if get_theme() == themes.SYSTEM_THEME else dict(_load_theme_colors())


def _save_theme_colors(colors: dict[str, str]) -> None:
    config = _load_config()
    config["theme_colors"] = dict(colors)
    _save_config(config)


def set_theme_color(role_id: str, value: str) -> None:
    """Raises ValueError, writing nothing, on an unknown role, malformed hex or the System theme."""
    if get_theme() == themes.SYSTEM_THEME:
        raise ValueError("the System theme takes no chrome colour overrides")
    if role_id not in themes.ROLE_IDS:
        raise ValueError(f"unknown theme role {role_id!r}")
    normalized = _normalize_hex(value)
    colors = _load_theme_colors()
    colors[role_id] = normalized
    _save_theme_colors(colors)


def clear_theme_color(role_id: str) -> None:
    colors = _load_theme_colors()
    if colors.pop(role_id, None) is not None:
        _save_theme_colors(colors)


def get_zoom_centered_on_cursor() -> bool:
    """Whether mouse-wheel zoom is anchored under the cursor (True, the
    default) or at the view's center (False). See
    MapView.set_zoom_anchor_mode for how this is applied."""
    global _zoom_centered_on_cursor
    if _zoom_centered_on_cursor is None:
        _zoom_centered_on_cursor = bool(_load_config().get("zoom_centered_on_cursor", True))
    return _zoom_centered_on_cursor


def set_zoom_centered_on_cursor(enabled: bool) -> None:
    global _zoom_centered_on_cursor
    _zoom_centered_on_cursor = enabled
    config = _load_config()
    config["zoom_centered_on_cursor"] = enabled
    _save_config(config)


_trigger_rename_double_click: bool | None = None


def get_trigger_rename_double_click() -> bool:
    """Whether double-clicking a trigger in the Triggers panel renames it in
    place (True, the default; GH #279). The right-click Rename is unaffected."""
    global _trigger_rename_double_click
    if _trigger_rename_double_click is None:
        raw = _load_config().get("trigger_rename_double_click", True)
        _trigger_rename_double_click = raw if isinstance(raw, bool) else True
    return _trigger_rename_double_click


def set_trigger_rename_double_click(enabled: bool) -> None:
    global _trigger_rename_double_click
    _trigger_rename_double_click = bool(enabled)
    config = _load_config()
    config["trigger_rename_double_click"] = bool(enabled)
    _save_config(config)


# Settings > Appearance: warm the neighbouring zoom levels' sprite layers
# after a file opens, so the first zoom doesn't pay a cold sprite build
# inside a paint. Default ON, unlike the other expensive toggles here (Show
# sprites, Enhanced quality): those spend their cost up front and block the
# window, this one spends it in idle time a slice at a time and never blocks
# (see descape/level_warm.py).
_preload_zoom_levels: bool | None = None


def get_preload_zoom_levels() -> bool:
    """Whether a file open queues a background warm of the neighbouring mip
    levels -- level_warm.LevelWarmer. On by default."""
    global _preload_zoom_levels
    if _preload_zoom_levels is None:
        _preload_zoom_levels = bool(_load_config().get("preload_zoom_levels", True))
    return _preload_zoom_levels


def set_preload_zoom_levels(enabled: bool) -> None:
    global _preload_zoom_levels
    _preload_zoom_levels = enabled
    config = _load_config()
    config["preload_zoom_levels"] = enabled
    _save_config(config)


# Settings > General, Linux only: run under XWayland (QT_QPA_PLATFORM=xcb) on
# a Wayland session. Read in viewer.main() before the QApplication exists, so
# it takes effect next launch (descape/qt_platform.py). Default off.
_xwayland_on_wayland: bool | None = None


def get_xwayland_on_wayland() -> bool:
    """Whether a Linux Wayland session with XWayland launches under xcb.
    Off by default."""
    global _xwayland_on_wayland
    if _xwayland_on_wayland is None:
        _xwayland_on_wayland = bool(_load_config().get("xwayland_on_wayland", False))
    return _xwayland_on_wayland


def set_xwayland_on_wayland(enabled: bool) -> None:
    global _xwayland_on_wayland
    _xwayland_on_wayland = enabled
    config = _load_config()
    config["xwayland_on_wayland"] = enabled
    _save_config(config)


# Settings > Tools: what each Tool Options control starts at (descape/tool_options.py
# has the schema). The memo holds the user's overrides only; the config key
# `tool_options` holds the same, pruned of every value equal to its schema default.
_tool_option_overrides: dict[str, object] | None = None
# Top-level keys the row once wrote through on every toolbar tick, read once as the
# user's default when `tool_options` has no entry for them, and dropped on the next write.
_LEGACY_TOOL_OPTION_KEYS: tuple[tuple[str, str], ...] = (
    ("paint_trees", "paint_trees"),
    ("paint_eye_candy", "paint_eye_candy"),
    ("trigger_area_edit", "area_edit"),
    ("trigger_area_tile_borders", "area_tile_borders"),
)


def _load_tool_option_overrides() -> dict[str, object]:
    """A non-mapping reads as empty; each entry is checked alone, so a bad one is skipped and never raises."""
    global _tool_option_overrides
    if _tool_option_overrides is None:
        config = _load_config()
        raw = config.get("tool_options")
        if not isinstance(raw, dict):
            raw = {}
        overrides: dict[str, object] = {}
        for name, value in raw.items():
            if name in tool_options.BY_NAME:
                with contextlib.suppress(ValueError):
                    overrides[name] = tool_options.normalize(name, value, lenient=True)
        for legacy_key, name in _LEGACY_TOOL_OPTION_KEYS:
            # bool(), as the old getters read it: the potato_mode shape.
            if name not in raw and legacy_key in config:
                overrides[name] = bool(config[legacy_key])
        _tool_option_overrides = overrides
    return _tool_option_overrides


def _write_tool_option_overrides(overrides: dict[str, object]) -> None:
    global _tool_option_overrides
    pruned = tool_options.prune_to_overrides(overrides)
    _tool_option_overrides = dict(pruned)
    config = _load_config()
    if pruned:
        config["tool_options"] = pruned
    else:
        config.pop("tool_options", None)
    for legacy_key, _name in _LEGACY_TOOL_OPTION_KEYS:
        config.pop(legacy_key, None)  # folded into the memo by now
    _save_config(config)


def get_tool_option_default(name: str):
    """The user's default for `name`, else its schema default. ValueError on an unknown name."""
    tool_options.option(name)
    overrides = _load_tool_option_overrides()
    if name in overrides:
        value = overrides[name]
        return list(value) if isinstance(value, list) else value
    return tool_options.default(name)


def get_tool_option_defaults() -> dict[str, object]:
    """Every option's user default, schema defaults overlaid with the overrides, in schema order."""
    return {spec.name: get_tool_option_default(spec.name) for spec in tool_options.OPTIONS}


def set_tool_option_default(name: str, value) -> None:
    """Raises ValueError, writing nothing, on an unknown name or an illegal value."""
    set_tool_option_defaults({name: value})


def set_tool_option_defaults(values: dict) -> None:
    """Several defaults in one write; names not in `values` keep theirs. Every
    value is checked before the file is touched: ValueError writes nothing."""
    canonical = {name: tool_options.normalize(name, value) for name, value in values.items()}
    overrides = dict(_load_tool_option_overrides())
    overrides.update(canonical)
    _write_tool_option_overrides(overrides)


def reset_tool_option_defaults() -> None:
    _write_tool_option_overrides({})


# The toolbar's Elevation View, one of terrain_style.TERRAIN_STYLES. Persisted as a
# view preference by user decision (GH #182), unlike Show sprites and the unit filter.
TERRAIN_STYLE_DEFAULT = "stepped"
_terrain_style: str | None = None


def get_terrain_style() -> str:
    global _terrain_style
    if _terrain_style is None:
        value = _load_config().get("terrain_style", TERRAIN_STYLE_DEFAULT)
        _terrain_style = value if value in terrain_style.TERRAIN_STYLES else TERRAIN_STYLE_DEFAULT
    return _terrain_style


def set_terrain_style(style: str) -> None:
    """Raises ValueError, writing nothing, on a token not in TERRAIN_STYLES."""
    global _terrain_style
    if style not in terrain_style.TERRAIN_STYLES:
        raise ValueError(f"unknown terrain style {style!r}")
    _terrain_style = style
    config = _load_config()
    config["terrain_style"] = style
    _save_config(config)


# View > Layers rows, layer_id -> bool. Persisted by user decision (GH #182), unlike
# Show sprites and the unit filter: a layer left hidden comes back hidden.
_view_layers: dict[str, bool] | None = None
_DEFAULT_VIEW_LAYERS: dict[str, bool] = {spec.layer_id: spec.default for spec in view_layers.LAYERS}


def _load_view_layers() -> dict[str, bool]:
    global _view_layers
    if _view_layers is None:
        persisted = _load_config().get("view_layers", {})
        _view_layers = dict(_DEFAULT_VIEW_LAYERS)
        if isinstance(persisted, dict):
            for layer_id, value in persisted.items():
                # Unknown ids are ignored; a non-bool keeps only its own row's default.
                if layer_id in _DEFAULT_VIEW_LAYERS and isinstance(value, bool):
                    _view_layers[layer_id] = value
    return _view_layers


def get_view_layers() -> view_layers.LayerState:
    return view_layers.LayerState(**_load_view_layers(), wall_opacity_pct=get_wall_opacity_pct())


def set_view_layer(layer_id: str, on: bool) -> None:
    """Raises ValueError, writing nothing, on an id not in view_layers.LAYERS."""
    if layer_id not in _DEFAULT_VIEW_LAYERS:
        raise ValueError(f"unknown view layer {layer_id!r}")
    layers = _load_view_layers()
    layers[layer_id] = bool(on)
    config = _load_config()
    config["view_layers"] = dict(layers)
    _save_config(config)


# Mod art opt-outs from Settings > Mods (TASK-378): mod-status.json Path strings
# ("subscribed//<folder>") whose art the Mod Art layer skips. A mod that is gone stays listed.
_mod_art_excluded: frozenset[str] | None = None


def get_mod_art_excluded() -> frozenset[str]:
    global _mod_art_excluded
    if _mod_art_excluded is None:
        raw = _load_config().get("mod_art_excluded", [])
        _mod_art_excluded = frozenset(str(p) for p in raw if isinstance(p, str)) if isinstance(raw, list) else frozenset()
    return _mod_art_excluded


def set_mod_art_excluded(status_paths) -> None:
    global _mod_art_excluded
    _mod_art_excluded = frozenset(str(p) for p in status_paths)
    config = _load_config()
    config["mod_art_excluded"] = sorted(_mod_art_excluded)
    _save_config(config)


# Mod art opt-ins from Settings > Mods (GH #264): Path strings of mods the game's mod list
# disables whose art the Mod Art layer draws anyway. A mod that is gone stays listed.
_mod_art_included: frozenset[str] | None = None


def get_mod_art_included() -> frozenset[str]:
    global _mod_art_included
    if _mod_art_included is None:
        raw = _load_config().get("mod_art_included", [])
        _mod_art_included = frozenset(str(p) for p in raw if isinstance(p, str)) if isinstance(raw, list) else frozenset()
    return _mod_art_included


def set_mod_art_included(status_paths) -> None:
    global _mod_art_included
    _mod_art_included = frozenset(str(p) for p in status_paths)
    config = _load_config()
    config["mod_art_included"] = sorted(_mod_art_included)
    _save_config(config)


# GH #265, Settings > Mods: hide the objects a data mod did not change from the
# Units catalog (off), and end a mod-only object's name in "(data mod)" (on).
_data_mod_hide_unchanged: bool | None = None
_data_mod_label_shown: bool | None = None


def get_data_mod_hide_unchanged() -> bool:
    global _data_mod_hide_unchanged
    if _data_mod_hide_unchanged is None:
        _data_mod_hide_unchanged = bool(_load_config().get("data_mod_hide_unchanged", False))
    return _data_mod_hide_unchanged


def set_data_mod_hide_unchanged(enabled: bool) -> None:
    global _data_mod_hide_unchanged
    _data_mod_hide_unchanged = enabled
    config = _load_config()
    config["data_mod_hide_unchanged"] = enabled
    _save_config(config)


def get_data_mod_label_shown() -> bool:
    global _data_mod_label_shown
    if _data_mod_label_shown is None:
        _data_mod_label_shown = bool(_load_config().get("data_mod_label_shown", True))
    return _data_mod_label_shown


def set_data_mod_label_shown(enabled: bool) -> None:
    global _data_mod_label_shown
    _data_mod_label_shown = enabled
    config = _load_config()
    config["data_mod_label_shown"] = enabled
    _save_config(config)


# GH #271, Settings > Mods: list a data mod's own terrains in one Terrain panel group (off).
_data_mod_terrain_group: bool | None = None


def get_data_mod_terrain_group() -> bool:
    global _data_mod_terrain_group
    if _data_mod_terrain_group is None:
        _data_mod_terrain_group = bool(_load_config().get("data_mod_terrain_group", False))
    return _data_mod_terrain_group


def set_data_mod_terrain_group(enabled: bool) -> None:
    global _data_mod_terrain_group
    _data_mod_terrain_group = enabled
    config = _load_config()
    config["data_mod_terrain_group"] = enabled
    _save_config(config)


# View > Distance Ticks: the ruler strip of tick marks drawn in the void
# just outside the map's own border, with two persisted halves (whether it
# is drawn at all, and how many tiles apart the minor ticks sit). Unlike
# the unit filter and Show sprites (deliberately per-session), this one is
# persisted because it is passive chrome that never changes what the map
# itself shows.
_distance_ticks: bool | None = None


def get_distance_ticks() -> bool:
    """Whether the map-edge distance ruler is drawn. Off by default, so a
    first run looks exactly as it did before the feature existed."""
    global _distance_ticks
    if _distance_ticks is None:
        _distance_ticks = bool(_load_config().get("distance_ticks", False))
    return _distance_ticks


def set_distance_ticks(enabled: bool) -> None:
    global _distance_ticks
    _distance_ticks = enabled
    config = _load_config()
    config["distance_ticks"] = enabled
    _save_config(config)


_distance_tick_interval: int | None = None


def get_distance_tick_interval() -> int:
    """Tiles between adjacent minor ticks, always one of
    edge_ticks.TICK_INTERVALS. Gates on membership rather than clamping into
    a range, the same shape get_graphics_quality uses: an off-list value is
    nonsense rather than a near miss, so it falls back to the default."""
    global _distance_tick_interval
    if _distance_tick_interval is None:
        raw = _load_config().get("distance_tick_interval")
        _distance_tick_interval = (
            raw if _is_int(raw) and raw in edge_ticks.TICK_INTERVALS else edge_ticks.TICK_INTERVAL_DEFAULT
        )
    return _distance_tick_interval


def set_distance_tick_interval(value: int) -> None:
    if value not in edge_ticks.TICK_INTERVALS:
        raise ValueError(
            f"distance_tick_interval must be one of {list(edge_ticks.TICK_INTERVALS)}, got {value!r}"
        )
    global _distance_tick_interval
    _distance_tick_interval = value
    config = _load_config()
    config["distance_tick_interval"] = value
    _save_config(config)


# View > Show Stacked-Unit Badges: the count badge over every spot where a
# unit is hidden under another. Persisted like Distance Ticks (passive
# chrome), but on by default: a hidden unit is otherwise unreachable.
_stack_badges: bool | None = None


def get_stack_badges() -> bool:
    global _stack_badges
    if _stack_badges is None:
        _stack_badges = bool(_load_config().get("stack_badges", True))
    return _stack_badges


def set_stack_badges(enabled: bool) -> None:
    global _stack_badges
    _stack_badges = enabled
    config = _load_config()
    config["stack_badges"] = enabled
    _save_config(config)


# GH #100: where each stack badge sits on its tile, Settings > Appearance.
# Tucked positions sit inside the tile against the named edge (iso) or corner (square).
STACK_BADGE_POSITIONS: list[tuple[str, str]] = [
    ("bottom_right", "Bottom-right"),
    ("bottom_left", "Bottom-left"),
    ("top_right", "Top-right"),
    ("top_left", "Top-left"),
    ("above", "Above the tile (original)"),
]
STACK_BADGE_POSITION_DEFAULT = "bottom_right"
_STACK_BADGE_POSITION_IDS = tuple(pid for pid, _label in STACK_BADGE_POSITIONS)
_stack_badge_position: str | None = None


def get_stack_badge_position() -> str:
    """One of STACK_BADGE_POSITIONS' ids; an off-list config value falls back
    to the default (get_distance_tick_interval's membership-gated shape)."""
    global _stack_badge_position
    if _stack_badge_position is None:
        raw = _load_config().get("stack_badge_position")
        _stack_badge_position = raw if raw in _STACK_BADGE_POSITION_IDS else STACK_BADGE_POSITION_DEFAULT
    return _stack_badge_position


def set_stack_badge_position(position: str) -> None:
    if position not in _STACK_BADGE_POSITION_IDS:
        raise ValueError(f"stack_badge_position must be one of {list(_STACK_BADGE_POSITION_IDS)}, got {position!r}")
    global _stack_badge_position
    _stack_badge_position = position
    config = _load_config()
    config["stack_badge_position"] = position
    _save_config(config)


# GH #161: the Terrain-mode picker as a list or a grid of swatches, switched in
# the panel itself. A layout choice, so not part of a theme file.
TERRAIN_PICKER_MODES: list[tuple[str, str]] = [("list", "List"), ("grid", "Grid")]
TERRAIN_PICKER_MODE_DEFAULT = "list"
_TERRAIN_PICKER_MODE_IDS = tuple(mid for mid, _label in TERRAIN_PICKER_MODES)
_terrain_picker_mode: str | None = None


def get_terrain_picker_mode() -> str:
    """One of TERRAIN_PICKER_MODES' ids; an off-list value falls back to the default."""
    global _terrain_picker_mode
    if _terrain_picker_mode is None:
        raw = _load_config().get("terrain_picker_mode")
        _terrain_picker_mode = raw if raw in _TERRAIN_PICKER_MODE_IDS else TERRAIN_PICKER_MODE_DEFAULT
    return _terrain_picker_mode


def set_terrain_picker_mode(mode: str) -> None:
    if mode not in _TERRAIN_PICKER_MODE_IDS:
        raise ValueError(f"terrain_picker_mode must be one of {list(_TERRAIN_PICKER_MODE_IDS)}, got {mode!r}")
    global _terrain_picker_mode
    _terrain_picker_mode = mode
    config = _load_config()
    config["terrain_picker_mode"] = mode
    _save_config(config)


# GH #67: which game's data draws every opened scenario, Settings > Advanced. "auto"
# follows the file's own header; a game's id shows it in that game's data, read-only
# when it is another game's file.
GAME_DATA_DEFAULT = "auto"
_game_data: str | None = None


def game_data_choices() -> list[tuple[str, str]]:
    """(id, label) rows: auto, then one per registered game. Read per call, never frozen at import."""
    return [(GAME_DATA_DEFAULT, "Auto: the file's own game"), *((game.id, game.display_name) for game in games.GAMES)]


def _game_data_ids() -> tuple[str, ...]:
    return tuple(cid for cid, _label in game_data_choices())


def get_game_data() -> str:
    """One of game_data_choices()' ids; an off-list value falls back to the default."""
    global _game_data
    if _game_data is None:
        raw = _load_config().get("game_data")
        _game_data = raw if raw in _game_data_ids() else GAME_DATA_DEFAULT
    return _game_data


def set_game_data(choice: str) -> None:
    if choice not in _game_data_ids():
        raise ValueError(f"game_data must be one of {list(_game_data_ids())}, got {choice!r}")
    global _game_data
    _game_data = choice
    config = _load_config()
    config["game_data"] = choice
    _save_config(config)


# GH #32: whether the Units catalog lists GAIA-only objects while the owner is a player,
# Settings > Advanced. Either way placement gives them to GAIA and no owner change gives them away.
GAIA_ONLY_CATALOG_MODES = ("hide", "keep")
GAIA_ONLY_CATALOG_MODE_DEFAULT = "hide"
_gaia_only_catalog_mode: str | None = None


def get_gaia_only_catalog_mode() -> str:
    """One of GAIA_ONLY_CATALOG_MODES; an off-list value falls back to the default."""
    global _gaia_only_catalog_mode
    if _gaia_only_catalog_mode is None:
        value = _load_config().get("gaia_only_catalog_mode", GAIA_ONLY_CATALOG_MODE_DEFAULT)
        _gaia_only_catalog_mode = value if value in GAIA_ONLY_CATALOG_MODES else GAIA_ONLY_CATALOG_MODE_DEFAULT
    return _gaia_only_catalog_mode


def set_gaia_only_catalog_mode(mode: str) -> None:
    """Raises ValueError, writing nothing, on a mode not in GAIA_ONLY_CATALOG_MODES."""
    global _gaia_only_catalog_mode
    if mode not in GAIA_ONLY_CATALOG_MODES:
        raise ValueError(f"unknown GAIA-only catalog mode {mode!r}")
    _gaia_only_catalog_mode = mode
    config = _load_config()
    config["gaia_only_catalog_mode"] = mode
    _save_config(config)


# GH #161: the terrain grid's swatch size, Settings > Appearance. 64 is the
# ceiling: swatches decode at 64 px, so anything larger would upscale.
TERRAIN_GRID_SWATCH_SIZES: tuple[int, ...] = (32, 48, 64)
TERRAIN_GRID_SWATCH_PX_DEFAULT = 48
_terrain_grid_swatch_px: int | None = None


def get_terrain_grid_swatch_px() -> int:
    """One of TERRAIN_GRID_SWATCH_SIZES; an off-list value falls back to the default."""
    global _terrain_grid_swatch_px
    if _terrain_grid_swatch_px is None:
        raw = _load_config().get("terrain_grid_swatch_px")
        valid = isinstance(raw, int) and not isinstance(raw, bool) and raw in TERRAIN_GRID_SWATCH_SIZES
        _terrain_grid_swatch_px = raw if valid else TERRAIN_GRID_SWATCH_PX_DEFAULT
    return _terrain_grid_swatch_px


def set_terrain_grid_swatch_px(px: int) -> None:
    if isinstance(px, bool) or px not in TERRAIN_GRID_SWATCH_SIZES:
        raise ValueError(f"terrain_grid_swatch_px must be one of {list(TERRAIN_GRID_SWATCH_SIZES)}, got {px!r}")
    global _terrain_grid_swatch_px
    _terrain_grid_swatch_px = px
    config = _load_config()
    config["terrain_grid_swatch_px"] = px
    _save_config(config)


# View > Colour Selection by Owner: the Units-mode selection outline takes each
# owner's player colour (GAIA keeps unit_select). Persisted, on by default.
_selection_by_owner: bool | None = None


def get_selection_by_owner() -> bool:
    global _selection_by_owner
    if _selection_by_owner is None:
        _selection_by_owner = bool(_load_config().get("selection_by_owner", True))
    return _selection_by_owner


def set_selection_by_owner(enabled: bool) -> None:
    global _selection_by_owner
    _selection_by_owner = enabled
    config = _load_config()
    config["selection_by_owner"] = enabled
    _save_config(config)


# View > Grid and its two Settings > Appearance sliders. Persisted like
# Distance Ticks: a grid adds and hides nothing, so it is passive chrome, and
# a tuned slider that reset every launch would just be broken.
_grid_overlay: bool | None = None
_grid_follow_elevation: bool | None = None

# View > Footprint Outlines: an outline around every unit footprint in scope,
# persisted for the same passive-chrome reason as the two above.
_footprint_outlines: bool | None = None
_footprint_scope: str | None = None
# GH #143: one ring per footprint instead of per tile, and each outline in its owner's colour.
_footprint_merged: bool | None = None
_footprint_by_owner: bool | None = None
# View > Range Rings (GH #49): a circle around each selected building showing
# its attack range. Persisted for the same passive-chrome reason, but OFF by
# default -- it draws over the sprites, so it is opt-in rather than ambient.
_range_rings: bool | None = None
# GH #156: each ring in its owner's player colour. Off by default, like GH #143's.
_range_rings_by_owner: bool | None = None
# GH #153 / #155: always-on rings that follow the unit index, not the selection. Off by default.
_range_rings_revealers: bool | None = None
_range_rings_buildings: bool | None = None
# Rings on selected map revealers, beside Selected Buildings (_range_rings). Off by default.
_range_rings_selected_revealers: bool | None = None
# GH #39 part 2: aura outlines on the selection and on every aura unit. Off by default.
_range_rings_selected_auras: bool | None = None
_range_rings_auras: bool | None = None
# GH #49 slice 2: a dashed ring per trigger that changes a selected building's
# range. ON by default: it draws only once Selected Buildings is on anyway.
_range_rings_triggers: bool | None = None
# View > Player Cameras (GH #22): a camera glyph on each player's stored
# starting view tile. Off by default for the same opt-in reason as the rings
# above -- it draws over the map rather than beside it.
_camera_markers: bool | None = None
# View > Trigger Overlay (GH #41): the selected trigger's areas, locations and
# patrol runs on the map. ON by default, unlike the two above: it draws nothing
# until a trigger is selected in the Triggers panel, so it costs nothing idle.
_trigger_overlay: bool | None = None
# View > Show Trigger-Created Units (GH #167): ON by default for the same
# reason, independent of the overlay.
_trigger_ghosts: bool | None = None
# View > Show Instruction on Map (TASK-550): ON by default for the same reason,
# and it applies in Triggers mode only.
_instruction_overlay: bool | None = None
# GH #391: the Objectives dock's preview place (OBJECTIVES_PREVIEW_PLACES) and its At game start set.
_objectives_preview: str | None = None
_objectives_at_start: bool | None = None
_objectives_variables: str | None = None
_objectives_columns: bytes | None = None
_grid_blend: int | None = None
_grid_thickness: int | None = None
_grid_major_every: int | None = None


def get_grid_overlay() -> bool:
    global _grid_overlay
    if _grid_overlay is None:
        _grid_overlay = bool(_load_config().get("grid_overlay", False))
    return _grid_overlay


def set_grid_overlay(enabled: bool) -> None:
    global _grid_overlay
    _grid_overlay = enabled
    config = _load_config()
    config["grid_overlay"] = enabled
    _save_config(config)


def get_grid_follow_elevation() -> bool:
    """Whether the grid drapes over the terrain instead of lying on the
    elevation-0 ground plane. On by default: draping is the more obviously
    correct rendering, and the flat lattice stays available because the Ruler
    and the Distance Ticks are both anchored at elevation 0."""
    global _grid_follow_elevation
    if _grid_follow_elevation is None:
        _grid_follow_elevation = bool(_load_config().get("grid_follow_elevation", True))
    return _grid_follow_elevation


def set_grid_follow_elevation(enabled: bool) -> None:
    global _grid_follow_elevation
    _grid_follow_elevation = enabled
    config = _load_config()
    config["grid_follow_elevation"] = enabled
    _save_config(config)


def get_footprint_outlines() -> bool:
    global _footprint_outlines
    if _footprint_outlines is None:
        _footprint_outlines = bool(_load_config().get("footprint_outlines", False))
    return _footprint_outlines


def set_footprint_outlines(enabled: bool) -> None:
    global _footprint_outlines
    _footprint_outlines = enabled
    config = _load_config()
    config["footprint_outlines"] = enabled
    _save_config(config)


def get_footprint_scope() -> str:
    """Which units carry an outline, always one of
    unit_pick.FOOTPRINT_SCOPES. Membership-gated like
    get_distance_tick_interval: an off-list value is nonsense, not a near
    miss, so it falls back to the default."""
    from descape import unit_pick  # deferred: unit_pick -> render -> settings

    global _footprint_scope
    if _footprint_scope is None:
        raw = _load_config().get("footprint_scope")
        _footprint_scope = (
            raw if raw in unit_pick.FOOTPRINT_SCOPES else unit_pick.FOOTPRINT_SCOPE_DEFAULT
        )
    return _footprint_scope


def set_footprint_scope(value: str) -> None:
    from descape import unit_pick  # deferred: unit_pick -> render -> settings

    if value not in unit_pick.FOOTPRINT_SCOPES:
        raise ValueError(
            f"footprint_scope must be one of {list(unit_pick.FOOTPRINT_SCOPES)}, got {value!r}"
        )
    global _footprint_scope
    _footprint_scope = value
    config = _load_config()
    config["footprint_scope"] = value
    _save_config(config)


def get_footprint_merged() -> bool:
    global _footprint_merged
    if _footprint_merged is None:
        _footprint_merged = bool(_load_config().get("footprint_merged", False))
    return _footprint_merged


def set_footprint_merged(enabled: bool) -> None:
    global _footprint_merged
    _footprint_merged = enabled
    config = _load_config()
    config["footprint_merged"] = enabled
    _save_config(config)


def get_footprint_by_owner() -> bool:
    global _footprint_by_owner
    if _footprint_by_owner is None:
        _footprint_by_owner = bool(_load_config().get("footprint_by_owner", False))
    return _footprint_by_owner


def set_footprint_by_owner(enabled: bool) -> None:
    global _footprint_by_owner
    _footprint_by_owner = enabled
    config = _load_config()
    config["footprint_by_owner"] = enabled
    _save_config(config)


def get_range_rings() -> bool:
    global _range_rings
    if _range_rings is None:
        _range_rings = bool(_load_config().get("range_rings", False))
    return _range_rings


def set_range_rings(enabled: bool) -> None:
    global _range_rings
    _range_rings = enabled
    config = _load_config()
    config["range_rings"] = enabled
    _save_config(config)


def get_range_rings_by_owner() -> bool:
    global _range_rings_by_owner
    if _range_rings_by_owner is None:
        _range_rings_by_owner = bool(_load_config().get("range_rings_by_owner", False))
    return _range_rings_by_owner


def set_range_rings_by_owner(enabled: bool) -> None:
    global _range_rings_by_owner
    _range_rings_by_owner = enabled
    config = _load_config()
    config["range_rings_by_owner"] = enabled
    _save_config(config)


def get_range_rings_revealers() -> bool:
    global _range_rings_revealers
    if _range_rings_revealers is None:
        _range_rings_revealers = bool(_load_config().get("range_rings_revealers", False))
    return _range_rings_revealers


def set_range_rings_revealers(enabled: bool) -> None:
    global _range_rings_revealers
    _range_rings_revealers = enabled
    config = _load_config()
    config["range_rings_revealers"] = enabled
    _save_config(config)


def get_range_rings_buildings() -> bool:
    global _range_rings_buildings
    if _range_rings_buildings is None:
        _range_rings_buildings = bool(_load_config().get("range_rings_buildings", False))
    return _range_rings_buildings


def set_range_rings_buildings(enabled: bool) -> None:
    global _range_rings_buildings
    _range_rings_buildings = enabled
    config = _load_config()
    config["range_rings_buildings"] = enabled
    _save_config(config)


def get_range_rings_selected_revealers() -> bool:
    global _range_rings_selected_revealers
    if _range_rings_selected_revealers is None:
        _range_rings_selected_revealers = bool(_load_config().get("range_rings_selected_revealers", False))
    return _range_rings_selected_revealers


def set_range_rings_selected_revealers(enabled: bool) -> None:
    global _range_rings_selected_revealers
    _range_rings_selected_revealers = enabled
    config = _load_config()
    config["range_rings_selected_revealers"] = enabled
    _save_config(config)


def get_range_rings_selected_auras() -> bool:
    global _range_rings_selected_auras
    if _range_rings_selected_auras is None:
        _range_rings_selected_auras = bool(_load_config().get("range_rings_selected_auras", False))
    return _range_rings_selected_auras


def set_range_rings_selected_auras(enabled: bool) -> None:
    global _range_rings_selected_auras
    _range_rings_selected_auras = enabled
    config = _load_config()
    config["range_rings_selected_auras"] = enabled
    _save_config(config)


def get_range_rings_auras() -> bool:
    global _range_rings_auras
    if _range_rings_auras is None:
        _range_rings_auras = bool(_load_config().get("range_rings_auras", False))
    return _range_rings_auras


def set_range_rings_auras(enabled: bool) -> None:
    global _range_rings_auras
    _range_rings_auras = enabled
    config = _load_config()
    config["range_rings_auras"] = enabled
    _save_config(config)


def get_range_rings_triggers() -> bool:
    global _range_rings_triggers
    if _range_rings_triggers is None:
        _range_rings_triggers = bool(_load_config().get("range_rings_triggers", True))
    return _range_rings_triggers


def set_range_rings_triggers(enabled: bool) -> None:
    global _range_rings_triggers
    _range_rings_triggers = enabled
    config = _load_config()
    config["range_rings_triggers"] = enabled
    _save_config(config)


def get_camera_markers() -> bool:
    global _camera_markers
    if _camera_markers is None:
        _camera_markers = bool(_load_config().get("camera_markers", False))
    return _camera_markers


def set_camera_markers(enabled: bool) -> None:
    global _camera_markers
    _camera_markers = enabled
    config = _load_config()
    config["camera_markers"] = enabled
    _save_config(config)


def get_trigger_overlay() -> bool:
    global _trigger_overlay
    if _trigger_overlay is None:
        _trigger_overlay = bool(_load_config().get("trigger_overlay", True))
    return _trigger_overlay


def set_trigger_overlay(enabled: bool) -> None:
    global _trigger_overlay
    _trigger_overlay = enabled
    config = _load_config()
    config["trigger_overlay"] = enabled
    _save_config(config)


def get_trigger_ghosts() -> bool:
    global _trigger_ghosts
    if _trigger_ghosts is None:
        _trigger_ghosts = bool(_load_config().get("trigger_ghosts", True))
    return _trigger_ghosts


def set_trigger_ghosts(enabled: bool) -> None:
    global _trigger_ghosts
    _trigger_ghosts = enabled
    config = _load_config()
    config["trigger_ghosts"] = enabled
    _save_config(config)


def get_instruction_overlay() -> bool:
    global _instruction_overlay
    if _instruction_overlay is None:
        _instruction_overlay = bool(_load_config().get("instruction_overlay", True))
    return _instruction_overlay


def set_instruction_overlay(enabled: bool) -> None:
    global _instruction_overlay
    _instruction_overlay = enabled
    config = _load_config()
    config["instruction_overlay"] = enabled
    _save_config(config)


OBJECTIVES_PREVIEW_PLACES = ("dock", "map", "off")


def get_objectives_preview() -> str:
    """Where the Objectives dock draws its game-style box: "dock", "map" or "off"."""
    global _objectives_preview
    if _objectives_preview is None:
        value = _load_config().get("objectives_preview", "dock")
        _objectives_preview = value if value in OBJECTIVES_PREVIEW_PLACES else "dock"
    return _objectives_preview


def set_objectives_preview(place: str) -> None:
    global _objectives_preview
    _objectives_preview = place if place in OBJECTIVES_PREVIEW_PLACES else "dock"
    config = _load_config()
    config["objectives_preview"] = _objectives_preview
    _save_config(config)


def get_objectives_at_start() -> bool:
    global _objectives_at_start
    if _objectives_at_start is None:
        _objectives_at_start = bool(_load_config().get("objectives_at_start", False))
    return _objectives_at_start


def set_objectives_at_start(at_start: bool) -> None:
    global _objectives_at_start
    _objectives_at_start = bool(at_start)
    config = _load_config()
    config["objectives_at_start"] = _objectives_at_start
    _save_config(config)


OBJECTIVES_VARIABLE_MODES = ("name", "value", "both")


def get_objectives_variables() -> str:
    """How the Objectives preview shows a variable tag: "name", "value" or "both"."""
    global _objectives_variables
    if _objectives_variables is None:
        value = _load_config().get("objectives_variables", "name")
        _objectives_variables = value if value in OBJECTIVES_VARIABLE_MODES else "name"
    return _objectives_variables


def get_objectives_columns() -> bytes | None:
    """The Objectives list's saved column order and widths (QHeaderView state), or None."""
    global _objectives_columns
    if _objectives_columns is None:
        raw = _load_config().get("objectives_columns")
        if isinstance(raw, str):
            with contextlib.suppress(ValueError):
                _objectives_columns = base64.b64decode(raw.encode("ascii"), validate=True) or None
    return _objectives_columns


def set_objectives_columns(state: bytes) -> None:
    global _objectives_columns
    _objectives_columns = bytes(state)
    config = _load_config()
    config["objectives_columns"] = base64.b64encode(_objectives_columns).decode("ascii")
    _save_config(config)


def set_objectives_variables(mode: str) -> None:
    global _objectives_variables
    _objectives_variables = mode if mode in OBJECTIVES_VARIABLE_MODES else "name"
    config = _load_config()
    config["objectives_variables"] = _objectives_variables
    _save_config(config)


def get_grid_blend() -> int:
    """Always within grid_overlay's blend range; an out-of-range integer
    clamps, anything else falls back to the default. A config predating this
    slider carries the retired `grid_lightness` key instead, which is read
    once through blend_for_lightness() rather than being ignored; it is never
    written back, so the first slider drag retires it."""
    global _grid_blend
    if _grid_blend is None:
        config = _load_config()
        raw = config.get("grid_blend")
        legacy = config.get("grid_lightness")
        if isinstance(raw, int) and not isinstance(raw, bool):
            _grid_blend = grid_overlay.clamp_blend(raw)
        elif isinstance(legacy, int) and not isinstance(legacy, bool):
            # A grey past 0..240 maps past the blend range anyway; clamped first so a huge one can't overflow.
            lightness = max(0, min(2 * grid_overlay.LEGACY_LIGHTNESS_MID, legacy))
            _grid_blend = grid_overlay.blend_for_lightness(lightness)
        else:
            _grid_blend = grid_overlay.BLEND_DEFAULT
    return _grid_blend


def set_grid_blend(value: int) -> None:
    global _grid_blend
    _grid_blend = grid_overlay.clamp_blend(value)
    config = _load_config()
    config["grid_blend"] = _grid_blend
    config.pop("grid_lightness", None)  # migrated above; drop the dead key
    _save_config(config)


def get_grid_thickness() -> int:
    """Always one of grid_overlay.THICKNESS_STOPS. Canvas pixels at the
    composited mip for the baked grid (~0.5-1x on screen), device pixels for
    the Follow Terrain Elevation off overlay."""
    global _grid_thickness
    if _grid_thickness is None:
        raw = _load_config().get("grid_thickness")
        valid = isinstance(raw, int) and not isinstance(raw, bool)
        _grid_thickness = grid_overlay.snap_thickness(raw) if valid else grid_overlay.THICKNESS_DEFAULT
    return _grid_thickness


def set_grid_thickness(value: int) -> None:
    global _grid_thickness
    _grid_thickness = grid_overlay.snap_thickness(value)
    config = _load_config()
    config["grid_thickness"] = _grid_thickness
    _save_config(config)


def get_grid_major_every() -> int:
    """Always one of grid_overlay.MAJOR_EVERY_STOPS: how many tiles apart the
    stronger grid lines are. Anything else in the config reads as the
    default, unsnapped."""
    global _grid_major_every
    if _grid_major_every is None:
        raw = _load_config().get("grid_major_every")
        valid = grid_overlay.valid_major_every(raw)
        _grid_major_every = raw if valid else grid_overlay.MAJOR_EVERY_DEFAULT
    return _grid_major_every


def set_grid_major_every(value: int) -> None:
    global _grid_major_every
    if not grid_overlay.valid_major_every(value):
        raise ValueError(f"grid_major_every must be one of {grid_overlay.MAJOR_EVERY_STOPS}, got {value!r}")
    _grid_major_every = value
    config = _load_config()
    config["grid_major_every"] = value
    _save_config(config)


# Stepped rendering mode's elev_step, as a percent of half_h -- see
# iso_geometry.canvas_size_and_origin's elev_step_pct param and
# ELEV_STEP_DEFAULT_PCT's own comment for why headroom above the default is
# offered here (unlike the old divisor-based control this replaces).
ELEV_STEP_PCT_MIN = 25
ELEV_STEP_PCT_MAX = 200

# The control is a stop space, not a continuous range: every off-stop value
# enumerates a shallower mip ladder than the nearest stop would, so the
# slider's value space IS the stop index and every entry point snaps.
ELEV_STEP_PCT_STEP = 25
ELEV_STEP_PCT_STOPS = tuple(range(ELEV_STEP_PCT_MIN, ELEV_STEP_PCT_MAX + 1, ELEV_STEP_PCT_STEP))

_elev_step_pct: int | None = None
_sloped_elev_step_pct: int | None = None


def snap_elev_step_pct(value: int) -> int:
    """Nearest legal stop to `value`, clamped into range first. No tie-break
    rule is needed: a stop midpoint is never an integer at STEP=25."""
    value = max(ELEV_STEP_PCT_MIN, min(ELEV_STEP_PCT_MAX, value))
    return min(ELEV_STEP_PCT_STOPS, key=lambda stop: abs(stop - value))


def elev_step_index(pct: int) -> int:
    """1-based stop index for a pct, for driving the slider's value space.
    Snaps first, so an off-stop caller gets the nearest stop rather than a
    ValueError out of the lookup."""
    return ELEV_STEP_PCT_STOPS.index(snap_elev_step_pct(pct)) + 1


def elev_step_pct_for_index(index: int) -> int:
    """Inverse of elev_step_index() -- the pct a slider position means."""
    return ELEV_STEP_PCT_STOPS[index - 1]


def get_elev_step_pct() -> int:
    """Current Stepped-mode elev_step, as a percent of half_h, always one of
    ELEV_STEP_PCT_STOPS. Falls back to iso_geometry.ELEV_STEP_DEFAULT_PCT if
    never set, above ELEV_STEP_PCT_MAX, or malformed; an in-range off-stop
    value (including one written below today's MIN by an older build) snaps
    to its nearest stop instead. Migrates the legacy "elev_step_divisor" key
    (this control's previous divisor-based form) on first read if
    "elev_step_pct" itself isn't present."""
    global _elev_step_pct
    if _elev_step_pct is None:
        config = _load_config()
        raw = config.get("elev_step_pct")
        if raw is None:
            legacy_divisor = config.get("elev_step_divisor")
            if isinstance(legacy_divisor, int) and legacy_divisor > 0:
                raw = 100 // legacy_divisor
        _elev_step_pct = _snapped_or_default(raw, iso_geometry.ELEV_STEP_DEFAULT_PCT)
    return _elev_step_pct


def _snapped_or_default(raw, default: int) -> int:
    # Gates on 1 <= raw <= MAX rather than snapping bare, so a nonsense
    # value still falls back to the default instead of snapping to MAX.
    if isinstance(raw, int) and 1 <= raw <= ELEV_STEP_PCT_MAX:
        return snap_elev_step_pct(raw)
    return default


def set_elev_step_pct(value: int) -> None:
    # Snaps rather than only clamping -- a programmatic caller would
    # otherwise persist an off-stop value and silently shrink the mip set.
    global _elev_step_pct
    value = snap_elev_step_pct(value)
    _elev_step_pct = value
    config = _load_config()
    config["elev_step_pct"] = value
    config.pop("elev_step_divisor", None)  # fully migrated once set through the new control
    _save_config(config)


def get_sloped_elev_step_pct() -> int:
    """Sloped mode's own elev_step stop (GH #288), read like get_elev_step_pct() but
    with no legacy key and iso_geometry.SLOPED_ELEV_STEP_DEFAULT_PCT as its default."""
    global _sloped_elev_step_pct
    if _sloped_elev_step_pct is None:
        raw = _load_config().get("sloped_elev_step_pct")
        _sloped_elev_step_pct = _snapped_or_default(raw, iso_geometry.SLOPED_ELEV_STEP_DEFAULT_PCT)
    return _sloped_elev_step_pct


def set_sloped_elev_step_pct(value: int) -> None:
    global _sloped_elev_step_pct
    _sloped_elev_step_pct = snap_elev_step_pct(value)
    config = _load_config()
    config["sloped_elev_step_pct"] = _sloped_elev_step_pct
    _save_config(config)


# Settings > Appearance's per-element tool overlay colors -- the edit
# highlight, Pan, Units, Ruler and Select-tool cues that used to be hardcoded
# MapView class constants (map_view.py). RGB only: unit_select_fill/
# region_fill's alpha, ruler_label_outline's alpha, and the edit highlight's
# pulse opacity are tuned legibility/pulse behaviour, not theme, so they stay
# hardcoded beside the configurable RGB below. Three groups also carry a
# user opacity multiplier on top of those fixed alphas: OVERLAY_OPACITIES
# below (GH #129). Stored as "#rrggbb" strings --
# this module is Qt-free, and STATUS_OK_COLOR (viewer_common.py) is already a
# hex-string precedent. One row per named constant even where two rows share
# a default (unit_select/unit_select_fill, region_fill/region_ants): each is
# a genuinely separate paint call and must stay independently overridable.
OVERLAY_COLORS: list[tuple[str, str, str]] = [
    ("highlight_outline", "Brush outline", "#ffd700"),
    ("highlight_fill", "Brush fill", "#ffd700"),
    ("pan_highlight", "Pan hover outline", "#000000"),
    ("unit_hover", "Unit hover outline", "#ffffff"),
    ("unit_select", "Selection outline", "#50aaff"),
    ("unit_select_fill", "Selection fill", "#50aaff"),
    ("unit_stack", "Stacked-unit badge text", "#ffd24a"),
    ("unit_stack_background", "Stacked-unit badge background", "#000000"),
    ("unit_ghost_refused", "Refused placement", "#ff3c3c"),
    # TASK-549: Place Unit pointed at a host that takes the object.
    ("unit_ghost_garrison", "Garrison placement", "#ffd23c"),
    ("footprint_outline", "Footprint outlines", "#c8c8c8"),
    # View > Layers > Fish Outlines (TASK-499).
    ("fish_outline", "Fish outlines", "#3cc8ff"),
    ("range_ring", "Range ring", "#404040"),
    # View > Range Rings > Selected Auras / All Auras (GH #39), the Hero Glow gold.
    ("range_aura", "Aura ring", "#ffcd32"),
    ("ruler_line", "Line and endpoints", "#ff8228"),
    ("ruler_label", "Label text", "#ffbe6e"),
    ("ruler_label_outline", "Label outline", "#000000"),
    ("region_fill", "Fill", "#3ce6c8"),
    ("region_outline", "Outline", "#141414"),
    ("region_ants", "Marching ants", "#3ce6c8"),
    ("mirror_overlay", "Map mirroring preview", "#50dcff"),
    ("analysis_marker", "Map Analysis markers", "#ff3c3c"),
    ("trigger_area_outline", "Area outline", "#7ce650"),
    ("trigger_area_fill", "Area fill", "#7ce650"),
    ("trigger_run", "Location and patrol run", "#b4f078"),
    ("trigger_unit_ref", "Referenced unit", "#3cd28c"),
]
# OVERLAY_COLORS id prefix (before the first "_") -> section header text,
# mirroring KEYBIND_SECTION_TITLES. Here, Qt-free, for theme_file's summary too.
OVERLAY_SECTION_TITLES: dict[str, str] = {
    "highlight": "Terrain brush",
    "pan": "Pan",
    "unit": "Units",
    "ruler": "Ruler",
    "region": "Select tool",
    "mirror": "Map mirroring",
    "footprint": "Footprint outlines",
    "fish": "Fish outlines",
    "range": "Range rings",
    "analysis": "Map Analysis",
    "trigger": "Trigger overlay",
}
_DEFAULT_OVERLAY_COLORS: dict[str, str] = {cid: default for cid, _label, default in OVERLAY_COLORS}
_OVERLAY_COLOR_LABELS: dict[str, str] = {cid: label for cid, label, _default in OVERLAY_COLORS}
_overlay_colors: dict[str, str] | None = None


def get_overlay_color_label(color_id: str) -> str:
    return _OVERLAY_COLOR_LABELS.get(color_id, color_id)


def _load_overlay_colors() -> dict[str, str]:
    global _overlay_colors
    if _overlay_colors is None:
        persisted = _load_config().get("overlay_colors", {})
        _overlay_colors = dict(_DEFAULT_OVERLAY_COLORS)
        for color_id, value in persisted.items() if isinstance(persisted, dict) else ():
            if color_id not in _DEFAULT_OVERLAY_COLORS:
                continue
            # malformed -- this id keeps its default, others unaffected
            with contextlib.suppress(ValueError):
                _overlay_colors[color_id] = _normalize_hex(value)
    return _overlay_colors


def get_overlay_color(color_id: str) -> str:
    return _load_overlay_colors().get(color_id, _DEFAULT_OVERLAY_COLORS.get(color_id, "#000000"))


def get_default_overlay_color(color_id: str) -> str:
    return _DEFAULT_OVERLAY_COLORS.get(color_id, "#000000")


def set_overlay_color(color_id: str, value: str) -> None:
    """Raises ValueError (writing nothing) on a malformed value -- validated
    before _load_config() so a bad call never touches the file."""
    normalized = _normalize_hex(value)
    colors = _load_overlay_colors()
    colors[color_id] = normalized
    config = _load_config()
    config["overlay_colors"] = colors
    _save_config(config)


# GH #129: a whole-group opacity multiplier (QGraphicsItem.setOpacity) for
# three overlay groups, on top of their fixed colour alphas. 100 is today's
# look; the floor keeps a selection from vanishing and reading as a bug.
# Terrain brush is deliberately not a group (decision, 2026-09-26).
OVERLAY_OPACITY_MIN = 10
OVERLAY_OPACITY_MAX = 100
OVERLAY_OPACITIES: list[tuple[str, str, int]] = [
    ("unit_select", "Selection opacity", OVERLAY_OPACITY_MAX),
    ("region", "Opacity", OVERLAY_OPACITY_MAX),
    ("trigger_area", "Area opacity", OVERLAY_OPACITY_MAX),
]
_DEFAULT_OVERLAY_OPACITY: dict[str, int] = {gid: default for gid, _label, default in OVERLAY_OPACITIES}
# Group -> the OVERLAY_SECTION_TITLES section its slider closes.
OVERLAY_OPACITY_SECTIONS: dict[str, str] = {"unit_select": "unit", "region": "region", "trigger_area": "trigger"}
_overlay_opacity: dict[str, int] | None = None


def get_overlay_opacity_label(group_id: str) -> str:
    """The group's section title (the slider rows' own labels are ambiguous out of context)."""
    section = OVERLAY_OPACITY_SECTIONS.get(group_id)
    return OVERLAY_SECTION_TITLES[section] if section is not None else group_id


def _valid_overlay_opacity(value) -> bool:
    # bool is an int subclass; a YAML `true` is not a percentage.
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and OVERLAY_OPACITY_MIN <= value <= OVERLAY_OPACITY_MAX
    )


def _load_overlay_opacity() -> dict[str, int]:
    global _overlay_opacity
    if _overlay_opacity is None:
        persisted = _load_config().get("overlay_opacity", {})
        _overlay_opacity = dict(_DEFAULT_OVERLAY_OPACITY)
        if isinstance(persisted, dict):
            for group_id, value in persisted.items():
                # Unknown ids are ignored; a malformed value keeps only its own default.
                if group_id in _DEFAULT_OVERLAY_OPACITY and _valid_overlay_opacity(value):
                    _overlay_opacity[group_id] = value
    return _overlay_opacity


def get_overlay_opacity(group_id: str) -> int:
    """Percent, OVERLAY_OPACITY_MIN-MAX, for one OVERLAY_OPACITIES group."""
    return _load_overlay_opacity().get(group_id, _DEFAULT_OVERLAY_OPACITY.get(group_id, OVERLAY_OPACITY_MAX))


def get_default_overlay_opacity(group_id: str) -> int:
    return _DEFAULT_OVERLAY_OPACITY.get(group_id, OVERLAY_OPACITY_MAX)


def set_overlay_opacity(group_id: str, pct: int) -> None:
    """Raises ValueError, writing nothing, on an unknown group or a value
    that isn't an int in range: checked before _load_config()."""
    if group_id not in _DEFAULT_OVERLAY_OPACITY:
        raise ValueError(f"unknown overlay opacity group {group_id!r}")
    if not _valid_overlay_opacity(pct):
        raise ValueError(f"overlay opacity must be an int {OVERLAY_OPACITY_MIN}-{OVERLAY_OPACITY_MAX}, got {pct!r}")
    opacity = _load_overlay_opacity()
    opacity[group_id] = pct
    config = _load_config()
    config["overlay_opacity"] = dict(opacity)
    _save_config(config)


# GH #166: the Triggers panel's status marker, Settings > Appearance > Trigger
# status. Apart from OVERLAY_COLORS because apply_overlay_colors() only reaches
# the map view. The defaults are viewer_common.STATUS_OK_COLOR / STATUS_ERROR_COLOR.
TRIGGER_STATUS_COLORS: list[tuple[str, str, str]] = [
    ("ok", "Complete", "#4caf50"),
    ("problem", "Something missing", "#e05252"),
]
_DEFAULT_TRIGGER_STATUS_COLORS: dict[str, str] = {sid: default for sid, _label, default in TRIGGER_STATUS_COLORS}
_TRIGGER_STATUS_COLOR_LABELS: dict[str, str] = {sid: label for sid, label, _default in TRIGGER_STATUS_COLORS}
_trigger_status_colors: dict[str, str] | None = None

TRIGGER_STATUS_MARKERS: list[tuple[str, str]] = [
    ("color", "Colour"),
    ("icon", "Tick and cross icons"),
    ("both", "Colour and icons"),
    ("off", "Off"),
]
TRIGGER_STATUS_MARKER_DEFAULT = "color"
_TRIGGER_STATUS_MARKER_IDS = tuple(mid for mid, _label in TRIGGER_STATUS_MARKERS)
_trigger_status_marker: str | None = None
_trigger_status_color_ok_rows: bool | None = None
_trigger_status_color_sections: bool | None = None
# GH #230: the button grid's "Show all triggers' changes" checkbox.
_button_grid_all_triggers: bool | None = None
_debug_log_colors: bool | None = None


def get_trigger_status_color_label(status_id: str) -> str:
    return _TRIGGER_STATUS_COLOR_LABELS.get(status_id, status_id)


def _load_trigger_status_colors() -> dict[str, str]:
    global _trigger_status_colors
    if _trigger_status_colors is None:
        persisted = _load_config().get("trigger_status_colors", {})
        _trigger_status_colors = dict(_DEFAULT_TRIGGER_STATUS_COLORS)
        if isinstance(persisted, dict):
            for status_id, value in persisted.items():
                if status_id not in _DEFAULT_TRIGGER_STATUS_COLORS:
                    continue
                # malformed: this id keeps its default, the other is unaffected
                with contextlib.suppress(ValueError):
                    _trigger_status_colors[status_id] = _normalize_hex(value)
    return _trigger_status_colors


def get_trigger_status_color(status_id: str) -> str:
    """"#rrggbb" for "ok" or "problem"."""
    return _load_trigger_status_colors().get(status_id, _DEFAULT_TRIGGER_STATUS_COLORS.get(status_id, "#000000"))


def get_default_trigger_status_color(status_id: str) -> str:
    return _DEFAULT_TRIGGER_STATUS_COLORS.get(status_id, "#000000")


def set_trigger_status_color(status_id: str, value: str) -> None:
    """Raises ValueError, writing nothing, on an unknown id or a malformed value."""
    if status_id not in _DEFAULT_TRIGGER_STATUS_COLORS:
        raise ValueError(f"unknown trigger status colour {status_id!r}")
    normalized = _normalize_hex(value)
    colors = _load_trigger_status_colors()
    colors[status_id] = normalized
    config = _load_config()
    config["trigger_status_colors"] = dict(colors)
    _save_config(config)


def get_trigger_status_marker() -> str:
    """One of TRIGGER_STATUS_MARKERS' ids; anything else reads as the default."""
    global _trigger_status_marker
    if _trigger_status_marker is None:
        raw = _load_config().get("trigger_status_marker")
        _trigger_status_marker = raw if raw in _TRIGGER_STATUS_MARKER_IDS else TRIGGER_STATUS_MARKER_DEFAULT
    return _trigger_status_marker


def set_trigger_status_marker(marker: str) -> None:
    if marker not in _TRIGGER_STATUS_MARKER_IDS:
        raise ValueError(f"trigger_status_marker must be one of {list(_TRIGGER_STATUS_MARKER_IDS)}, got {marker!r}")
    global _trigger_status_marker
    _trigger_status_marker = marker
    config = _load_config()
    config["trigger_status_marker"] = marker
    _save_config(config)


TOOLBAR_STYLES: list[tuple[str, str]] = [
    ("icons", "Icons only"),
    ("icons_text", "Icons and text"),
    ("text", "Text only"),
]
TOOLBAR_STYLE_DEFAULT = "icons_text"
_TOOLBAR_STYLE_IDS = tuple(sid for sid, _label in TOOLBAR_STYLES)
_toolbar_style: str | None = None


def get_toolbar_style() -> str:
    """One of TOOLBAR_STYLES' ids; anything else reads as the default."""
    global _toolbar_style
    if _toolbar_style is None:
        raw = _load_config().get("toolbar_style")
        _toolbar_style = raw if raw in _TOOLBAR_STYLE_IDS else TOOLBAR_STYLE_DEFAULT
    return _toolbar_style


def set_toolbar_style(style: str) -> None:
    if style not in _TOOLBAR_STYLE_IDS:
        raise ValueError(f"toolbar_style must be one of {list(_TOOLBAR_STYLE_IDS)}, got {style!r}")
    global _toolbar_style
    _toolbar_style = style
    config = _load_config()
    config["toolbar_style"] = style
    _save_config(config)


def get_trigger_status_color_ok_rows() -> bool:
    """Whether rows that pass are marked too (colour and tick); off leaves only problems marked."""
    global _trigger_status_color_ok_rows
    if _trigger_status_color_ok_rows is None:
        raw = _load_config().get("trigger_status_color_ok_rows", True)
        _trigger_status_color_ok_rows = raw if isinstance(raw, bool) else True
    return _trigger_status_color_ok_rows


def set_trigger_status_color_ok_rows(enabled: bool) -> None:
    global _trigger_status_color_ok_rows
    _trigger_status_color_ok_rows = bool(enabled)
    config = _load_config()
    config["trigger_status_color_ok_rows"] = bool(enabled)
    _save_config(config)


def get_trigger_status_color_sections() -> bool:
    """Whether section divider rows take the status colour too; their icon shows either way (TASK-317)."""
    global _trigger_status_color_sections
    if _trigger_status_color_sections is None:
        raw = _load_config().get("trigger_status_color_sections", False)
        _trigger_status_color_sections = raw if isinstance(raw, bool) else False
    return _trigger_status_color_sections


def set_trigger_status_color_sections(enabled: bool) -> None:
    global _trigger_status_color_sections
    _trigger_status_color_sections = bool(enabled)
    config = _load_config()
    config["trigger_status_color_sections"] = bool(enabled)
    _save_config(config)


def get_debug_log_colors() -> bool:
    """Whether Help > Debug Log colours warnings and errors by level."""
    global _debug_log_colors
    if _debug_log_colors is None:
        raw = _load_config().get("debug_log_colors", True)
        _debug_log_colors = raw if isinstance(raw, bool) else True
    return _debug_log_colors


def set_debug_log_colors(enabled: bool) -> None:
    global _debug_log_colors
    _debug_log_colors = bool(enabled)
    config = _load_config()
    config["debug_log_colors"] = bool(enabled)
    _save_config(config)


def get_button_grid_all_triggers() -> bool:
    """Whether the trigger editor's button grid also applies every other
    train and research location effect for the same player (GH #230)."""
    global _button_grid_all_triggers
    if _button_grid_all_triggers is None:
        raw = _load_config().get("button_grid_all_triggers", False)
        _button_grid_all_triggers = raw if isinstance(raw, bool) else False
    return _button_grid_all_triggers


def set_button_grid_all_triggers(enabled: bool) -> None:
    global _button_grid_all_triggers
    _button_grid_all_triggers = bool(enabled)
    config = _load_config()
    config["button_grid_all_triggers"] = bool(enabled)
    _save_config(config)


# GH #388: the Triggers panel's Detail column, Settings > Appearance. One dict key, checked per option.
TRIGGER_DETAILS_DEFAULTS: dict[str, object] = {
    "mode": "readable",
    "sentence_style": "short",
    "player_text": "number",
    "player_colour": "box",
    "show_off_flags": False,
    "show_ids": False,
    "text_cap": 40,
    "link_coords": True,
    "link_objects": True,
    "link_triggers": True,
    "show_unit_ids": True,
    "show_hp": False,
    "text_tags": "colour",
    "unit_id_limit": 0,
    "selected_with_area": "objects",
}
TRIGGER_DETAILS_CHOICES: dict[str, tuple[str, ...]] = {
    "mode": ("readable", "raw"),
    "sentence_style": ("short", "full"),
    "player_text": ("number", "full", "name"),
    "selected_with_area": ("objects", "area", "objects_first", "area_first"),
    "player_colour": ("off", "box", "text", "both"),
    "text_tags": ("colour", "raw"),
}
TRIGGER_DETAILS_TEXT_CAP_MAX = 999
TRIGGER_DETAILS_UNIT_ID_LIMIT_MAX = 20
_TRIGGER_DETAILS_INT_MAX = {"text_cap": TRIGGER_DETAILS_TEXT_CAP_MAX, "unit_id_limit": TRIGGER_DETAILS_UNIT_ID_LIMIT_MAX}
_trigger_details: dict | None = None


def _valid_trigger_detail(key: str, value) -> bool:
    if key in TRIGGER_DETAILS_CHOICES:
        return value in TRIGGER_DETAILS_CHOICES[key]
    if isinstance(TRIGGER_DETAILS_DEFAULTS[key], bool):
        return isinstance(value, bool)
    return _is_int(value) and 0 <= value <= _TRIGGER_DETAILS_INT_MAX[key]


def get_trigger_details() -> dict:
    """Every TRIGGER_DETAILS_DEFAULTS key; a missing or malformed stored option reads as its default."""
    global _trigger_details
    if _trigger_details is None:
        raw = _load_config().get("trigger_details")
        raw = raw if isinstance(raw, dict) else {}
        _trigger_details = {
            key: raw[key] if key in raw and _valid_trigger_detail(key, raw[key]) else default
            for key, default in TRIGGER_DETAILS_DEFAULTS.items()
        }
    return dict(_trigger_details)


def set_trigger_details(values: dict) -> None:
    """Merges `values` over the stored options. Raises ValueError, writing nothing, on an unknown key or a bad value."""
    for key, value in values.items():
        if key not in TRIGGER_DETAILS_DEFAULTS or not _valid_trigger_detail(key, value):
            raise ValueError(f"bad trigger_details option {key!r}: {value!r}")
    global _trigger_details
    _trigger_details = {**get_trigger_details(), **values}
    config = _load_config()
    config["trigger_details"] = dict(_trigger_details)
    _save_config(config)


# Settings > General > Trigger section headers; parse and dump live on DividerRule.
_trigger_section_headers: trigger_organize.DividerRule | None = None


def get_trigger_section_headers() -> trigger_organize.DividerRule:
    global _trigger_section_headers
    if _trigger_section_headers is None:
        raw = _load_config().get("trigger_section_headers")
        _trigger_section_headers = trigger_organize.DividerRule.from_config(raw)
    return _trigger_section_headers


def set_trigger_section_headers(rule: trigger_organize.DividerRule) -> None:
    """Raises ValueError, writing nothing, on a rule DividerRule.error() refuses."""
    err = rule.error()
    if err:
        raise ValueError(err)
    global _trigger_section_headers
    _trigger_section_headers = rule
    config = _load_config()
    config["trigger_section_headers"] = rule.to_config()
    _save_config(config)


# The Ruler's on-map measurement label, Settings > Appearance -- previously
# MapView.RULER_LABEL_FONT_PX, a hardcoded constant hand-bumped once already
# after in-app feedback (2026-08-26) and likely to be re-litigated again.
RULER_LABEL_FONT_PX_DEFAULT = 18
RULER_LABEL_FONT_PX_MIN = 8
RULER_LABEL_FONT_PX_MAX = 32

_ruler_label_font_px: int | None = None


def get_ruler_label_font_px() -> int:
    """Pixel size of the Ruler's on-map label. Falls back to
    RULER_LABEL_FONT_PX_DEFAULT if never set or out of range -- the same
    membership-gated shape get_distance_tick_interval uses, generalized from
    a fixed set of legal values to a range."""
    global _ruler_label_font_px
    if _ruler_label_font_px is None:
        raw = _load_config().get("ruler_label_font_px")
        if isinstance(raw, int) and RULER_LABEL_FONT_PX_MIN <= raw <= RULER_LABEL_FONT_PX_MAX:
            _ruler_label_font_px = raw
        else:
            _ruler_label_font_px = RULER_LABEL_FONT_PX_DEFAULT
    return _ruler_label_font_px


def set_ruler_label_font_px(value: int) -> None:
    if not RULER_LABEL_FONT_PX_MIN <= value <= RULER_LABEL_FONT_PX_MAX:
        raise ValueError(
            f"ruler_label_font_px must be {RULER_LABEL_FONT_PX_MIN}-{RULER_LABEL_FONT_PX_MAX}, got {value!r}"
        )
    global _ruler_label_font_px
    _ruler_label_font_px = value
    config = _load_config()
    config["ruler_label_font_px"] = value
    _save_config(config)


# The map-edge distance ruler's major-tick numbers, Settings > Appearance --
# previously edge_ticks.LABEL_FONT_PX, a hardcoded constant. MIN/MAX are
# 8-24, narrower than the Ruler label's 8-32: edge_ticks.label_box_px's
# multiply-before-divide exactness is only verified across 8-24, and the
# label box is sized "with room to spare" for a fixed 3-digit label rather
# than free-floating text, which leaves less slack than the Ruler's.
DISTANCE_TICK_FONT_PX_DEFAULT = 12
DISTANCE_TICK_FONT_PX_MIN = 8
DISTANCE_TICK_FONT_PX_MAX = 24

_distance_tick_font_px: int | None = None


def get_distance_tick_font_px() -> int:
    """Pixel size of the distance ruler's major-tick numbers. Falls back to
    DISTANCE_TICK_FONT_PX_DEFAULT if never set or out of range -- same shape
    as get_ruler_label_font_px."""
    global _distance_tick_font_px
    if _distance_tick_font_px is None:
        raw = _load_config().get("distance_tick_font_px")
        if isinstance(raw, int) and DISTANCE_TICK_FONT_PX_MIN <= raw <= DISTANCE_TICK_FONT_PX_MAX:
            _distance_tick_font_px = raw
        else:
            _distance_tick_font_px = DISTANCE_TICK_FONT_PX_DEFAULT
    return _distance_tick_font_px


def set_distance_tick_font_px(value: int) -> None:
    if not DISTANCE_TICK_FONT_PX_MIN <= value <= DISTANCE_TICK_FONT_PX_MAX:
        raise ValueError(
            f"distance_tick_font_px must be {DISTANCE_TICK_FONT_PX_MIN}-{DISTANCE_TICK_FONT_PX_MAX}, got {value!r}"
        )
    global _distance_tick_font_px
    _distance_tick_font_px = value
    config = _load_config()
    config["distance_tick_font_px"] = value
    _save_config(config)


# Settings > Appearance: the distance ruler clipped where raised terrain overhangs the map border.
_distance_ticks_behind_terrain: bool | None = None


def get_distance_ticks_behind_terrain() -> bool:
    """Whether the distance ruler is drawn behind elevated terrain. Off by
    default, which draws it over everything as before the option existed."""
    global _distance_ticks_behind_terrain
    if _distance_ticks_behind_terrain is None:
        _distance_ticks_behind_terrain = bool(_load_config().get("distance_ticks_behind_terrain", False))
    return _distance_ticks_behind_terrain


def set_distance_ticks_behind_terrain(enabled: bool) -> None:
    global _distance_ticks_behind_terrain
    _distance_ticks_behind_terrain = enabled
    config = _load_config()
    config["distance_ticks_behind_terrain"] = enabled
    _save_config(config)


# DEscape's own UI font, Settings > Appearance -- app chrome only, the way
# the theme is. This module stays Qt-free, so there is no QFont or family
# validation here: the getters hand back raw values and
# viewer_dialogs.apply_ui_font() owns the fallback.
UI_FONT_SIZE_MIN = 7
UI_FONT_SIZE_MAX = 20

_ui_font_family: str | None = None
_ui_font_size: int | None = None


def get_ui_font_family() -> str:
    """Persisted UI font family, or "" for "let Qt use the platform
    default". get_log_height's shape, not get_window_size's: there is no
    hardcoded default family to quote, and "" is the unset *value* rather
    than the not-loaded sentinel, so no collision."""
    global _ui_font_family
    if _ui_font_family is None:
        raw = _load_config().get("ui_font_family")
        _ui_font_family = raw if isinstance(raw, str) else ""
    return _ui_font_family


def set_ui_font_family(family: str) -> None:
    global _ui_font_family
    _ui_font_family = family
    config = _load_config()
    config["ui_font_family"] = family
    _save_config(config)


def get_ui_font_size() -> int | None:
    """Persisted UI font point size, or None for the platform default.
    None is the honest return here, exactly as get_log_height documents --
    the default is whatever Qt picked, not a number this file knows. An
    out-of-range or malformed value falls back to None, the way
    get_window_size rejects a below-minimum stored size. Inherits
    get_log_height's quirk that the sentinel and the unset value are both
    None, so config is re-read while unset."""
    global _ui_font_size
    if _ui_font_size is None:
        raw = _load_config().get("ui_font_size")
        if isinstance(raw, int) and not isinstance(raw, bool) and UI_FONT_SIZE_MIN <= raw <= UI_FONT_SIZE_MAX:
            _ui_font_size = raw
    return _ui_font_size


def set_ui_font_size(size: int | None) -> None:
    global _ui_font_size
    if size is not None and not UI_FONT_SIZE_MIN <= size <= UI_FONT_SIZE_MAX:
        raise ValueError(f"ui_font_size must be {UI_FONT_SIZE_MIN}-{UI_FONT_SIZE_MAX} or None, got {size!r}")
    _ui_font_size = size
    config = _load_config()
    config["ui_font_size"] = size
    _save_config(config)


def apply_appearance_values(values: dict) -> None:
    """A validated theme-file import (theme_file.parse_theme_file()'s
    ImportPlan.values): one config read, every key set, one save, memo globals
    updated, so an import is never half-applied and never ~30 YAML round
    trips. Keys absent from `values` are left alone; overlay colours and opacities
    and trigger status colours merge."""
    global _theme, _theme_colors, _ui_font_family, _ui_font_size, _overlay_colors, _overlay_opacity
    global _ruler_label_font_px, _distance_tick_font_px, _stack_badge_position, _grid_blend, _grid_thickness
    global _trigger_status_colors, _trigger_status_marker, _trigger_status_color_ok_rows, _trigger_status_color_sections
    global _favorite_star_style
    merged_overlay = dict(_load_overlay_colors()) if "overlay_colors" in values else None
    merged_opacity = dict(_load_overlay_opacity()) if "overlay_opacity" in values else None
    merged_status = dict(_load_trigger_status_colors()) if "trigger_status_colors" in values else None
    config = _load_config()
    if "theme" in values:
        _theme = values["theme"]["preset"]
        _theme_colors = {} if _theme == themes.SYSTEM_THEME else dict(values["theme"]["colors"])
        config["theme"] = _theme
        config["theme_colors"] = dict(_theme_colors)
        config.pop("dark_mode", None)
    if "ui_font_family" in values:
        _ui_font_family = values["ui_font_family"]
        config["ui_font_family"] = _ui_font_family
    if "ui_font_size" in values:
        _ui_font_size = values["ui_font_size"]
        config["ui_font_size"] = _ui_font_size
    if merged_overlay is not None:
        merged_overlay.update(values["overlay_colors"])
        _overlay_colors = merged_overlay
        config["overlay_colors"] = dict(merged_overlay)
    if merged_opacity is not None:
        merged_opacity.update(values["overlay_opacity"])
        _overlay_opacity = merged_opacity
        config["overlay_opacity"] = dict(merged_opacity)
    if "ruler_label_font_px" in values:
        _ruler_label_font_px = values["ruler_label_font_px"]
        config["ruler_label_font_px"] = _ruler_label_font_px
    if "distance_tick_font_px" in values:
        _distance_tick_font_px = values["distance_tick_font_px"]
        config["distance_tick_font_px"] = _distance_tick_font_px
    if "stack_badge_position" in values:
        _stack_badge_position = values["stack_badge_position"]
        config["stack_badge_position"] = _stack_badge_position
    if "grid_blend" in values:
        _grid_blend = values["grid_blend"]
        config["grid_blend"] = _grid_blend
        config.pop("grid_lightness", None)
    if "grid_thickness" in values:
        _grid_thickness = values["grid_thickness"]
        config["grid_thickness"] = _grid_thickness
    if "favorite_star_style" in values:
        _favorite_star_style = values["favorite_star_style"]
        config["favorite_star_style"] = _favorite_star_style
    if merged_status is not None:
        merged_status.update(values["trigger_status_colors"])
        _trigger_status_colors = merged_status
        config["trigger_status_colors"] = dict(merged_status)
    if "trigger_status_marker" in values:
        _trigger_status_marker = values["trigger_status_marker"]
        config["trigger_status_marker"] = _trigger_status_marker
    if "trigger_status_color_ok_rows" in values:
        _trigger_status_color_ok_rows = values["trigger_status_color_ok_rows"]
        config["trigger_status_color_ok_rows"] = _trigger_status_color_ok_rows
    if "trigger_status_color_sections" in values:
        _trigger_status_color_sections = values["trigger_status_color_sections"]
        config["trigger_status_color_sections"] = _trigger_status_color_sections
    _save_config(config)


DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 720
# Also passed directly to ViewerWindow.setMinimumSize() -- one shared
# constant rather than two hardcoded 800/600 pairs that could drift apart.
MIN_WINDOW_WIDTH = 800
MIN_WINDOW_HEIGHT = 600

_window_size: tuple[int, int] | None = None


def get_window_size() -> tuple[int, int]:
    """Last persisted main-window (width, height), or the DEFAULT_WINDOW_*
    constants if never saved or the stored value is missing/malformed/below
    ViewerWindow's minimum size -- never hands back something that would
    open off-usable-size."""
    global _window_size
    if _window_size is None:
        raw = _load_config().get("window_size")
        width, height = DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            try:
                raw_width, raw_height = int(raw[0]), int(raw[1])
                if raw_width >= MIN_WINDOW_WIDTH and raw_height >= MIN_WINDOW_HEIGHT:
                    width, height = raw_width, raw_height
            except (TypeError, ValueError):
                pass
        _window_size = (width, height)
    return _window_size


def set_window_size(width: int, height: int) -> None:
    global _window_size
    _window_size = (width, height)
    config = _load_config()
    config["window_size"] = [width, height]
    _save_config(config)


# GH #64: QMainWindow.saveState()'s blob, the panel and log docks and the toolbars. Base64 in YAML.
_window_state: bytes | None = None


def get_window_state() -> bytes | None:
    """The last saved dock and toolbar arrangement, or None if never saved or
    the stored value is not base64 text. None means "build the default layout"."""
    global _window_state
    if _window_state is None:
        raw = _load_config().get("window_state")
        if isinstance(raw, str):
            # binascii.Error and UnicodeEncodeError are both ValueErrors.
            with contextlib.suppress(ValueError):
                _window_state = base64.b64decode(raw.encode("ascii"), validate=True) or None
    return _window_state


def set_window_state(state: bytes) -> None:
    """Also drops the splitter layout's two seed keys, so a later unreadable state falls back to
    the default layout rather than to a pre-GH #64 width."""
    global _window_state, _split_sizes, _log_height
    _window_state = bytes(state)
    _split_sizes = _log_height = None
    config = _load_config()
    config["window_state"] = base64.b64encode(_window_state).decode("ascii")
    config.pop("split_sizes", None)
    config.pop("log_height", None)
    _save_config(config)


# The editor panel's floor width, docked or floating, and the map's.
MIN_SPLIT_PANE = 120

_split_sizes: tuple[int, int] | None = None


def get_split_sizes() -> tuple[int, int] | None:
    """The (panel, map) widths the splitter layout before GH #64 persisted, or
    None if never saved or malformed. Read only to seed the panel dock's width
    the first time a window opens without a saved window_state."""
    global _split_sizes
    if _split_sizes is None:
        raw = _load_config().get("split_sizes")
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            try:
                left, right = int(raw[0]), int(raw[1])
                if left >= MIN_SPLIT_PANE and right >= MIN_SPLIT_PANE:
                    _split_sizes = (left, right)
            except (TypeError, ValueError):
                pass
    return _split_sizes


# GH #68: how the Units panel's catalog lists objects. Category and class filter do not persist.
UNITS_CATALOG_MODES = ("icons", "names", "grid")
UNITS_CATALOG_MODE_DEFAULT = "icons"
_units_catalog_mode: str | None = None


def get_units_catalog_mode() -> str:
    global _units_catalog_mode
    if _units_catalog_mode is None:
        value = _load_config().get("units_catalog_mode", UNITS_CATALOG_MODE_DEFAULT)
        _units_catalog_mode = value if value in UNITS_CATALOG_MODES else UNITS_CATALOG_MODE_DEFAULT
    return _units_catalog_mode


def set_units_catalog_mode(mode: str) -> None:
    """Raises ValueError, writing nothing, on a mode not in UNITS_CATALOG_MODES."""
    global _units_catalog_mode
    if mode not in UNITS_CATALOG_MODES:
        raise ValueError(f"unknown units catalog mode {mode!r}")
    _units_catalog_mode = mode
    config = _load_config()
    config["units_catalog_mode"] = mode
    _save_config(config)


# GH #273: Browse's own view of the catalog. Off the Units key: the sidebar reads its mode once.
BROWSE_CATALOG_MODE_DEFAULT = "icons"
_browse_catalog_mode: str | None = None


def get_browse_catalog_mode() -> str:
    global _browse_catalog_mode
    if _browse_catalog_mode is None:
        value = _load_config().get("browse_catalog_mode", BROWSE_CATALOG_MODE_DEFAULT)
        _browse_catalog_mode = value if value in UNITS_CATALOG_MODES else BROWSE_CATALOG_MODE_DEFAULT
    return _browse_catalog_mode


def set_browse_catalog_mode(mode: str) -> None:
    """Raises ValueError, writing nothing, on a mode not in UNITS_CATALOG_MODES."""
    global _browse_catalog_mode
    if mode not in UNITS_CATALOG_MODES:
        raise ValueError(f"unknown browse catalog mode {mode!r}")
    _browse_catalog_mode = mode
    config = _load_config()
    config["browse_catalog_mode"] = mode
    _save_config(config)


# GH #195: the Units catalog's favorites, a list of object ids per game id (the same id is another
# object in another game). Callers pass the game id; this module names none.
_UNIT_FAVORITE_ID_MIN = -99  # place_random's pseudo ids are small negatives
_UNIT_FAVORITE_ID_MAX = 32767  # an object id is 16-bit; Qt's int signals wrap a larger one into another
_unit_favorites: dict[str, list[int]] | None = None


def _is_favorite_id(value) -> bool:
    return _is_int(value) and _UNIT_FAVORITE_ID_MIN <= value <= _UNIT_FAVORITE_ID_MAX


def _favorite_ids(raw) -> list[int]:
    """`raw`'s valid ids in order, duplicates dropped; a malformed entry drops only itself."""
    if not isinstance(raw, list):
        return []
    ids: list[int] = []
    for value in raw:
        if _is_favorite_id(value) and value not in ids:
            ids.append(value)
    return ids


def _load_unit_favorites() -> dict[str, list[int]]:
    global _unit_favorites
    if _unit_favorites is None:
        persisted = _load_config().get("units_favorites", {})
        _unit_favorites = {}
        if isinstance(persisted, dict):
            for game_id, raw in persisted.items():
                ids = _favorite_ids(raw)
                if isinstance(game_id, str) and ids:
                    _unit_favorites[game_id] = ids
    return _unit_favorites


def get_unit_favorites(game_id: str) -> list[int]:
    """`game_id`'s favorite object ids in the user's order (a copy); [] when none."""
    return list(_load_unit_favorites().get(game_id, []))


def set_unit_favorites(game_id: str, ids) -> None:
    """Stores `game_id`'s favorites in order; invalid ids and repeats are dropped. An empty
    list drops the game's entry, and the key once no game has one."""
    stored = _load_unit_favorites()
    cleaned = _favorite_ids(list(ids))
    if cleaned:
        stored[game_id] = cleaned
    elif stored.pop(game_id, None) is None:
        return
    config = _load_config()
    if stored:
        config["units_favorites"] = {key: list(value) for key, value in stored.items()}
    else:
        config.pop("units_favorites", None)
    _save_config(config)


# GH #195: the Favorite Objects window's own Icons / Names / Grid view.
UNITS_FAVORITES_MODE_DEFAULT = "icons"
_units_favorites_mode: str | None = None


def get_units_favorites_mode() -> str:
    global _units_favorites_mode
    if _units_favorites_mode is None:
        value = _load_config().get("units_favorites_mode", UNITS_FAVORITES_MODE_DEFAULT)
        _units_favorites_mode = value if value in UNITS_CATALOG_MODES else UNITS_FAVORITES_MODE_DEFAULT
    return _units_favorites_mode


def set_units_favorites_mode(mode: str) -> None:
    """Raises ValueError, writing nothing, on a mode not in UNITS_CATALOG_MODES."""
    global _units_favorites_mode
    if mode not in UNITS_CATALOG_MODES:
        raise ValueError(f"unknown favorites view mode {mode!r}")
    _units_favorites_mode = mode
    config = _load_config()
    config["units_favorites_mode"] = mode
    _save_config(config)


# GH #195: the favorites star's look, Settings > Appearance (a theme file carries it).
FAVORITE_STAR_STYLES: list[tuple[str, str]] = [("gold", "Gold"), ("mono", "Black and white")]
FAVORITE_STAR_STYLE_DEFAULT = "gold"
_FAVORITE_STAR_STYLE_IDS = tuple(sid for sid, _label in FAVORITE_STAR_STYLES)
_favorite_star_style: str | None = None


def get_favorite_star_style() -> str:
    """One of FAVORITE_STAR_STYLES' ids; an off-list value falls back to the default."""
    global _favorite_star_style
    if _favorite_star_style is None:
        raw = _load_config().get("favorite_star_style")
        _favorite_star_style = raw if raw in _FAVORITE_STAR_STYLE_IDS else FAVORITE_STAR_STYLE_DEFAULT
    return _favorite_star_style


def set_favorite_star_style(style: str) -> None:
    """Raises ValueError, writing nothing, on a style not in FAVORITE_STAR_STYLES."""
    global _favorite_star_style
    if style not in _FAVORITE_STAR_STYLE_IDS:
        raise ValueError(f"favorite_star_style must be one of {list(_FAVORITE_STAR_STYLE_IDS)}, got {style!r}")
    _favorite_star_style = style
    config = _load_config()
    config["favorite_star_style"] = style
    _save_config(config)


# GH #387: how Trigger Details lays out docked above or below the map, Settings > Appearance (no theme file).
TRIGGER_DETAILS_BOTTOM_LAYOUTS: list[tuple[str, str]] = [("game", "Game layout"), ("compact", "Compact columns")]
TRIGGER_DETAILS_BOTTOM_LAYOUT_DEFAULT = "game"
_TRIGGER_DETAILS_BOTTOM_LAYOUT_IDS = tuple(lid for lid, _label in TRIGGER_DETAILS_BOTTOM_LAYOUTS)
_trigger_details_bottom_layout: str | None = None


def get_trigger_details_bottom_layout() -> str:
    """One of TRIGGER_DETAILS_BOTTOM_LAYOUTS' ids; an off-list value falls back to the default."""
    global _trigger_details_bottom_layout
    if _trigger_details_bottom_layout is None:
        raw = _load_config().get("trigger_details_bottom_layout")
        valid = raw in _TRIGGER_DETAILS_BOTTOM_LAYOUT_IDS
        _trigger_details_bottom_layout = raw if valid else TRIGGER_DETAILS_BOTTOM_LAYOUT_DEFAULT
    return _trigger_details_bottom_layout


def set_trigger_details_bottom_layout(layout: str) -> None:
    """Raises ValueError, writing nothing, on a layout not in TRIGGER_DETAILS_BOTTOM_LAYOUTS."""
    global _trigger_details_bottom_layout
    if layout not in _TRIGGER_DETAILS_BOTTOM_LAYOUT_IDS:
        raise ValueError(
            f"trigger_details_bottom_layout must be one of {list(_TRIGGER_DETAILS_BOTTOM_LAYOUT_IDS)}, got {layout!r}"
        )
    _trigger_details_bottom_layout = layout
    config = _load_config()
    config["trigger_details_bottom_layout"] = layout
    _save_config(config)

# GH #195: what a right-click on a Units catalog row does, Settings > Advanced.
UNITS_CATALOG_RIGHT_CLICKS: list[tuple[str, str]] = [
    ("menu", "Opens a menu to add or remove it"),
    ("toggle", "Adds or removes the star at once"),
]
UNITS_CATALOG_RIGHT_CLICK_DEFAULT = "menu"
_UNITS_CATALOG_RIGHT_CLICK_IDS = tuple(cid for cid, _label in UNITS_CATALOG_RIGHT_CLICKS)
_units_catalog_right_click: str | None = None


def get_units_catalog_right_click() -> str:
    """One of UNITS_CATALOG_RIGHT_CLICKS' ids; an off-list value falls back to the default."""
    global _units_catalog_right_click
    if _units_catalog_right_click is None:
        raw = _load_config().get("units_catalog_right_click")
        _units_catalog_right_click = raw if raw in _UNITS_CATALOG_RIGHT_CLICK_IDS else UNITS_CATALOG_RIGHT_CLICK_DEFAULT
    return _units_catalog_right_click


def set_units_catalog_right_click(mode: str) -> None:
    """Raises ValueError, writing nothing, on a mode not in UNITS_CATALOG_RIGHT_CLICKS."""
    global _units_catalog_right_click
    if mode not in _UNITS_CATALOG_RIGHT_CLICK_IDS:
        raise ValueError(f"units_catalog_right_click must be one of {list(_UNITS_CATALOG_RIGHT_CLICK_IDS)}, got {mode!r}")
    _units_catalog_right_click = mode
    config = _load_config()
    config["units_catalog_right_click"] = mode
    _save_config(config)


# The status log's and the map's floor heights. Their own constants rather
# than reusing MIN_SPLIT_PANE, which is a width -- one name for both axes
# would lie.
MIN_LOG_PANE = 48
MIN_MAP_PANE = 120

_log_height: int | None = None


def get_log_height() -> int | None:
    """The status log's height the splitter layout before GH #64 persisted, or
    None if never saved or malformed. Read only to seed the log dock's height
    the first time a window opens without a saved window_state."""
    global _log_height
    if _log_height is None:
        raw = _load_config().get("log_height")
        try:
            value = int(raw)
        except (TypeError, ValueError):
            pass
        else:
            if value >= MIN_LOG_PANE:
                _log_height = value
    return _log_height


# GH #139: a multi-line text box's dragged height, in lines, per field key
# ("trigger.<spec name>", "messages.<field id>"). Same range as text_edits.MIN_LINES/MAX_LINES.
TEXT_BOX_LINES_MIN = 2
TEXT_BOX_LINES_MAX = 40
_text_box_lines: dict[str, int] | None = None


def _is_line_count(value) -> bool:
    # bool is an int subclass; a YAML `true` is not a line count.
    return isinstance(value, int) and not isinstance(value, bool)


def _clamp_text_box_lines(lines: int) -> int:
    return max(TEXT_BOX_LINES_MIN, min(TEXT_BOX_LINES_MAX, lines))


def _load_text_box_lines() -> dict[str, int]:
    global _text_box_lines
    if _text_box_lines is None:
        persisted = _load_config().get("text_box_lines", {})
        _text_box_lines = {}
        if isinstance(persisted, dict):
            for key, value in persisted.items():
                # A malformed entry drops only itself; out of range clamps.
                if isinstance(key, str) and _is_line_count(value):
                    _text_box_lines[key] = _clamp_text_box_lines(value)
    return _text_box_lines


def get_text_box_lines(key: str) -> int | None:
    """The stored line count for one text box, or None when it has never
    been dragged (or was reset), so the box keeps its built-in default."""
    return _load_text_box_lines().get(key)


def set_text_box_lines(key: str, lines: int | None) -> None:
    """Store a box's line count, clamped; None deletes the key (the grip's
    double-click reset). Raises ValueError, writing nothing, on a non-int."""
    if lines is not None and not _is_line_count(lines):
        raise ValueError(f"text box lines must be an int or None, got {lines!r}")
    stored = _load_text_box_lines()
    if lines is None:
        if key not in stored:
            return
        del stored[key]
    else:
        stored[key] = _clamp_text_box_lines(lines)
    _save_text_box_lines(stored)


def _save_text_box_lines(stored: dict[str, int]) -> None:
    config = _load_config()
    if stored:
        config["text_box_lines"] = dict(stored)
    else:
        config.pop("text_box_lines", None)
    _save_config(config)


def clear_text_box_lines(prefix: str) -> None:
    """GH #188: delete every stored count whose key starts with `prefix`, in one save; no match writes nothing."""
    stored = _load_text_box_lines()
    matched = [key for key in stored if key.startswith(prefix)]
    for key in matched:
        del stored[key]
    if matched:
        _save_text_box_lines(stored)


# File > Open Recent. Most-recently-opened first; capped (Settings > General)
# so the submenu and the config file can't grow forever.
RECENT_FILES_MIN, RECENT_FILES_MAX, RECENT_FILES_DEFAULT = 1, 50, 10

_recent_files: list[str] | None = None
_max_recent_files: int | None = None


def get_max_recent_files() -> int:
    global _max_recent_files
    if _max_recent_files is None:
        raw = _load_config().get("max_recent_files")
        value = raw if _is_int(raw) else RECENT_FILES_DEFAULT
        _max_recent_files = max(RECENT_FILES_MIN, min(RECENT_FILES_MAX, value))
    return _max_recent_files


def set_max_recent_files(value: int) -> None:
    """Lowering it shortens get_recent_files() at once; the stored list is trimmed at the next open, so Cancel loses nothing."""
    global _max_recent_files
    _max_recent_files = max(RECENT_FILES_MIN, min(RECENT_FILES_MAX, int(value)))
    config = _load_config()
    config["max_recent_files"] = _max_recent_files
    _save_config(config)


def get_recent_files() -> list[str]:
    """Up to get_max_recent_files() most-recently-opened scenario paths, most
    recent first. Empty if none yet. Existence isn't checked here -- the
    menu that renders this list filters missing files itself, so this stays
    a pure read of what was persisted."""
    global _recent_files
    if _recent_files is None:
        raw = _load_config().get("recent_files", [])
        if isinstance(raw, list):
            _recent_files = [p for p in raw if isinstance(p, str)][:RECENT_FILES_MAX]
        else:
            _recent_files = []
    return _recent_files[: get_max_recent_files()]


def add_recent_file(path: Path) -> None:
    """Moves path to the front of the recent-files list, deduplicating
    against any existing entry for the same path and capping at
    get_max_recent_files()."""
    global _recent_files
    resolved = str(path)
    files = [p for p in get_recent_files() if p != resolved]
    files.insert(0, resolved)
    _recent_files = files[: get_max_recent_files()]
    config = _load_config()
    config["recent_files"] = _recent_files
    _save_config(config)


def clear_recent_files() -> None:
    global _recent_files
    _recent_files = []
    config = _load_config()
    config["recent_files"] = []
    _save_config(config)


# Consent to run code: the (resolved path, sha256 of the bytes) pairs the user
# agreed to, scripts and addons kept apart. With one shared set, agreeing to
# run a file as a script would also import it at every startup when both
# folders are the same one.
NO_ADDONS_FLAG = "--no-addons"
ENV_NO_ADDONS = "DESCAPE_NO_ADDONS"
_confirmed_scripts: set[tuple[str, str]] | None = None
_confirmed_addons: set[tuple[str, str]] | None = None


def _consent_pairs(raw) -> set[tuple[str, str]]:
    """Anything that is not a {path, digest} pair of strings is dropped, not
    repaired: dropping one only asks again, keeping a malformed one could run
    a file nobody was asked about."""
    pairs: set[tuple[str, str]] = set()
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                path, digest = item.get("path"), item.get("digest")
                if isinstance(path, str) and isinstance(digest, str) and path and digest:
                    pairs.add((path, digest))
    return pairs


def _with_consent(pairs: set[tuple[str, str]], path, digest: str) -> set[tuple[str, str]]:
    """One digest per path: the bytes agreed to replace the ones before, so the list stays bounded."""
    path = str(path)
    return {pair for pair in pairs if pair[0] != path} | {(path, digest)}


def _consent_rows(pairs: set[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"path": path, "digest": digest} for path, digest in sorted(pairs)]


def get_confirmed_scripts() -> set[tuple[str, str]]:
    """The (path, digest) pairs the user agreed to run as scripts. A copy."""
    global _confirmed_scripts
    if _confirmed_scripts is None:
        _confirmed_scripts = _consent_pairs(_load_config().get("confirmed_scripts", []))
    return set(_confirmed_scripts)


def add_confirmed_script(path, digest: str) -> None:
    """Records consent to run the script at `path` (resolved by the caller) while its bytes hash to `digest`."""
    global _confirmed_scripts
    _confirmed_scripts = _with_consent(get_confirmed_scripts(), path, digest)
    config = _load_config()
    config["confirmed_scripts"] = _consent_rows(_confirmed_scripts)
    _save_config(config)


def get_confirmed_addons() -> set[tuple[str, str]]:
    """The (path, digest) pairs the user agreed to load as addons. A copy."""
    global _confirmed_addons
    if _confirmed_addons is None:
        _confirmed_addons = _consent_pairs(_load_config().get("confirmed_addons", []))
    return set(_confirmed_addons)


def add_confirmed_addon(path, digest: str) -> None:
    """add_confirmed_script()'s counterpart for an addon file or package."""
    global _confirmed_addons
    _confirmed_addons = _with_consent(get_confirmed_addons(), path, digest)
    config = _load_config()
    config["confirmed_addons"] = _consent_rows(_confirmed_addons)
    _save_config(config)


def addons_disabled_by(argv=None, env=None) -> str:
    """The switch that turns addons off (and greys out scripts) for this
    session, or "": NO_ADDONS_FLAG in `argv`, else ENV_NO_ADDONS set to a
    true value. The name is what diagnostics report."""
    if argv is not None and NO_ADDONS_FLAG in argv:
        return NO_ADDONS_FLAG
    environ = os.environ if env is None else env
    if str(environ.get(ENV_NO_ADDONS, "")).strip().lower() in ("1", "true", "yes", "on"):
        return ENV_NO_ADDONS
    return ""


# GH #58: File > Data Mod's choice per saved scenario, keyed by its resolved path.
# A value is a data_mods.identity() dict; no key means the install's own data.
DATA_MOD_IDENTITY_FIELDS = ("status_path", "title", "workshop_id")
_data_mod_by_scenario: dict[str, dict] | None = None


def _scenario_key(path: Path) -> str:
    # Imported here: scenario_io loads the scenario parser, which settings otherwise never needs.
    from descape.scenario_io import resolve_detecting_loops

    try:
        return str(resolve_detecting_loops(path))
    except (OSError, RuntimeError):  # a symlink loop: key on the path as given, as autosave.doc_key() does
        return str(Path(path).absolute())


def clean_data_mod_identity(raw) -> dict | None:
    """A stored data mod identity with only its known string fields, or None
    when it has no status_path (a hand-edited or malformed config or autosave row)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("status_path"), str) or not raw["status_path"]:
        return None
    return {field: raw[field] if isinstance(raw.get(field), str) else None for field in DATA_MOD_IDENTITY_FIELDS}


def _load_data_mod_by_scenario() -> dict[str, dict]:
    global _data_mod_by_scenario
    if _data_mod_by_scenario is None:
        raw = _load_config().get("data_mod_by_scenario", {})
        _data_mod_by_scenario = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                identity = clean_data_mod_identity(value)
                if isinstance(key, str) and identity is not None:
                    _data_mod_by_scenario[key] = identity
    return _data_mod_by_scenario


def get_data_mod_for(path: Path) -> dict | None:
    """The data mod remembered for the scenario at `path` (a copy), or None for the install's data."""
    identity = _load_data_mod_by_scenario().get(_scenario_key(path))
    return None if identity is None else dict(identity)


def set_data_mod_for(path: Path, identity: dict | None) -> None:
    """Remembers `identity` for the scenario at `path`; None forgets it. Raises
    ValueError, writing nothing, on an identity without a status_path."""
    stored = _load_data_mod_by_scenario()
    key = _scenario_key(path)
    if identity is None:
        if key not in stored:
            return
        del stored[key]
    else:
        clean = clean_data_mod_identity(identity)
        if clean is None:
            raise ValueError(f"a data mod identity needs a status_path, got {identity!r}")
        if stored.get(key) == clean:
            return
        stored[key] = clean
    config = _load_config()
    if stored:
        config["data_mod_by_scenario"] = {key: dict(value) for key, value in stored.items()}
    else:
        config.pop("data_mod_by_scenario", None)
    _save_config(config)


# TASK-270: View > Saved Views per scenario file, keyed as above, most recently saved first.
MAX_SAVED_VIEW_SCENARIOS = 50
_saved_views: list | None = None


def get_saved_views(path: Path) -> dict[int, saved_views.SavedView]:
    """The saved camera views of the scenario at `path` (a copy), slot -> SavedView."""
    global _saved_views
    if _saved_views is None:
        _saved_views = saved_views.clean_store(_load_config().get("saved_views"), MAX_SAVED_VIEW_SCENARIOS)
    key = _scenario_key(path)
    return next((dict(views) for k, views in _saved_views if k == key), {})


def set_saved_views(path: Path, views: dict[int, saved_views.SavedView]) -> None:
    """Stores `views` for `path` first in the list, capped; empty views forget it. Writes only on a change."""
    global _saved_views
    get_saved_views(path)
    updated = saved_views.with_views(_saved_views, _scenario_key(path), views, MAX_SAVED_VIEW_SCENARIOS)
    if updated == _saved_views:
        return
    _saved_views = updated
    config = _load_config()
    config["saved_views"] = saved_views.store_rows(updated)
    _save_config(config)


# File > New Map…'s last choices (GH #243), written by its dialog on OK, not
# by Settings. Game data is a game id (GH #67).
NEW_MAP_DEFAULT_TERRAIN_ID = 0
NEW_MAP_DEFAULT_ELEVATION = 0
# The Terrain tool's own defaults. Off for eye candy: Grass 1, the default terrain, carries some.
NEW_MAP_DEFAULT_TREES = True
NEW_MAP_DEFAULT_EYE_CANDY = False

_new_map: dict | None = None


def new_map_game_data() -> tuple[str, ...]:
    """The games File > New Map offers, in registry order: those with a blank template."""
    return tuple(game.id for game in games.GAMES if game.blank_template is not None)


def _int_or_none(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _clean_new_map(raw) -> dict:
    # Imported here: scenario_new loads the scenario parser, which settings otherwise never needs.
    from descape.scenario_io import BLANK_TEMPLATE_TILES
    from descape.scenario_new import MAX_MAP_TILES, MIN_MAP_TILES

    raw = raw if isinstance(raw, dict) else {}
    tiles = _int_or_none(raw.get("tiles"))
    terrain_id = _int_or_none(raw.get("terrain_id"))
    elevation = _int_or_none(raw.get("elevation"))
    game_data = raw.get("game_data")
    trees, eye_candy = raw.get("trees"), raw.get("eye_candy")
    offered = new_map_game_data()
    return {
        "tiles": BLANK_TEMPLATE_TILES if tiles is None else max(MIN_MAP_TILES, min(MAX_MAP_TILES, tiles)),
        "game_data": game_data if game_data in offered else offered[0],
        "terrain_id": terrain_id if terrain_id is not None and 0 <= terrain_id <= 255 else NEW_MAP_DEFAULT_TERRAIN_ID,
        "elevation": (
            NEW_MAP_DEFAULT_ELEVATION
            if elevation is None
            else max(iso_geometry.MIN_ELEVATION, min(iso_geometry.MAX_ELEVATION, elevation))
        ),
        "trees": trees if isinstance(trees, bool) else NEW_MAP_DEFAULT_TREES,
        "eye_candy": eye_candy if isinstance(eye_candy, bool) else NEW_MAP_DEFAULT_EYE_CANDY,
    }


def get_new_map_choice() -> dict:
    """File > New Map…'s last choices as {tiles, game_data, terrain_id,
    elevation, trees, eye_candy}. Each field falls back on its own: tiles
    and elevation are clamped into range, an unknown game_data, a terrain
    id outside 0..255 or a non-bool trees or eye_candy takes the default
    (a choice saved before those two existed takes theirs). Whether the
    terrain id is in the catalog is the dialog's check, not this one."""
    global _new_map
    if _new_map is None:
        _new_map = _clean_new_map(_load_config().get("new_map"))
    return dict(_new_map)


def set_new_map_choice(choice: dict) -> None:
    global _new_map
    _new_map = _clean_new_map(choice)
    config = _load_config()
    config["new_map"] = dict(_new_map)
    _save_config(config)


@dataclass(frozen=True)
class ToolDef:
    """One entry per toolbar Tool (Pan, Draw, Elevate, Set Elevation, and
    whatever comes next) -- the single place a new tool gets registered.
    REBINDABLE_ACTIONS below (and so the Keybinds settings tab) is generated
    from this list, not hand-duplicated, specifically so a new tool can't be
    added here without also getting a keybind row -- and viewer_common.py's
    per-tool dicts (EDIT_TOOLS/_TOOL_LABELS/_STROKE_LABELS) are generated
    from it too, so those can't silently drift out of sync with this list
    either. Adding a tool still needs its own QAction/toolbar wiring in
    viewer.py (that part is inherently bespoke -- each tool's enable
    condition differs), but ViewerWindow._build_keybind_actions() looks up
    that QAction by `f"{tool_id}_action"` via getattr with no default, so a
    tool listed here without that wiring fails loudly at construction
    (AttributeError) instead of silently missing its shortcut."""

    tool_id: str  # matches self.<tool_id>_action in viewer.py, e.g. "draw"
    label: str  # display label, e.g. "Draw", "Elevate"
    is_edit_tool: bool = True  # False for "pan" -- doesn't mutate scenario data, no undo record
    stroke_label: str = ""  # EditHistory record label; only meaningful when is_edit_tool
    default_key: str = ""  # keybind default -- "" (unbound until set) is a fine default
    # True for one-shot click tools (Paint Can) that must not run the
    # drag-stroke path -- one edit per press, never re-fired per
    # drag-entered tile. Routed by viewer_common.py's CLICK_TOOLS and
    # MapView.on_click_edit instead of the on_stroke_start/tile/end trio.
    click_only: bool = False
    # Toolbar param widget this tool reads, if any: "" | "terrain" | "level".
    # Drives which of the two tool-param widgets viewer_tool_state.py shows/hides for
    # the active tool -- see _TOOL_PARAM in viewer_common.py.
    param_widget: str = ""
    # Whether this tool's stroke applies across a brush footprint (size +
    # shape) instead of always exactly one tile. A separate bool rather than
    # folding into param_widget: brush is orthogonal to a tool's "primary
    # value" param -- Draw wants terrain type AND brush, Set Elevation
    # wants level AND brush, Elevate wants brush with no param_widget at all
    # -- so param_widget's existing single-valued "" | "terrain" | "level"
    # semantics stay exactly as they are. Paint Can is click_only and never
    # sets this: one flood fill per click has no brush to speak of.
    supports_brush: bool = False
    # "" | "line" | "rect" | "unit_line" | "unit_shape" -- press-drag-preview-commit-once tools, the third
    # routing shape after the plain drag stroke and click_only. A stroke
    # cannot un-paint, so a rubber band that shrinks back toward its anchor
    # needs the whole edit deferred to release; see viewer_common.SHAPE_TOOLS
    # and MapView's own shape branches. MapView also has a "wall" shape, but
    # no ToolDef names it: Place Unit reaches it when a wall const is picked
    # in the Units catalog (GH #98, MapView.set_place_shape_query). It defers
    # for a second reason on top of that one: a wall's shape is derived from
    # its neighbours, which aren't known until the path ends.
    drag_shape: str = ""
    # Whether this tool offers the Off-grid (non-snapped) placement checkbox --
    # D2's toggle, off-grid placement's Stage 3. Orthogonal to param_widget for
    # exactly the reason supports_brush is: param_widget is single-valued
    # ("" | "terrain" | "level" | ...), and Place Unit already spends it on
    # nothing while needing this. This field only says which tool grows the
    # checkbox: the row holds the session value, Settings > Tools the default
    # (tool_options.OPTIONS), as for every Tool Options control.
    supports_off_grid: bool = False
    # Whether this tool offers "Free placement" (GH #176), which lifts the
    # terrain and object rules in placement_rules.py. Default from Settings > Tools, as above.
    supports_unrestricted: bool = False
    # Whether this tool offers "Walls skip occupied tiles" (GH #124), for the
    # tools that commit wall runs. Default from Settings > Tools, as above.
    supports_skip_occupied: bool = False
    # Whether this tool offers "Moving a gate updates walls" (GH #194), in
    # Units mode only: the tool that drags units. Default from Settings > Tools, as above.
    supports_gate_walls: bool = False
    # Whether this tool offers Place Unit's "Random facing/variant" (TASK-367),
    # a fresh roll per click. Default from Settings > Tools, as above.
    supports_place_random: bool = False
    # Which mode(s) this tool's toolbar button shows in; empty means every
    # mode. Drives viewer_common.tool_applicable() and
    # ViewerWindow._update_tool_enabled()'s per-mode visibility loop --
    # mode-inapplicable tools hide outright rather than just greying out.
    # Deliberately separate from enablement (has_map / write_ok /
    # elevation_ok, still driving setEnabled): a Terrain tool on a
    # non-square map should stay greyed and visible, not vanish.
    # Widening it needs a _migrate_elevate_off_r-style migration: the load reconciler silently clears a binding it makes collide.
    modes: tuple[str, ...] = ()


TOOLS: list[ToolDef] = [
    ToolDef("pan", "Pan", is_edit_tool=False, default_key="M"),
    ToolDef(
        "draw", "Draw", stroke_label="Paint terrain", default_key="D",
        param_widget="terrain", supports_brush=True, modes=("terrain",),
    ),
    ToolDef("spray", "Spray Can", stroke_label="Spray terrain", param_widget="terrain", supports_brush=True, modes=("terrain",)),
    ToolDef(
        "fill", "Paint Can", stroke_label="Fill terrain", default_key="P",
        click_only=True, param_widget="terrain", modes=("terrain",),
    ),
    ToolDef("elevation", "Elevate", stroke_label="Elevate", default_key="E", supports_brush=True, modes=("terrain",)),
    ToolDef(
        "set_level", "Set Elevation", stroke_label="Set elevation", default_key="L",
        param_widget="level", supports_brush=True, modes=("terrain",),
    ),
    # Draw Line / Draw Rectangle: terrain only, one undo record per drag,
    # committed at release rather than per entered tile (drag_shape's own
    # comment says why). Placed here so the Terrain block stays contiguous
    # -- _build_keybinds_tab only compares against the previous row, so a
    # gap would emit a second "Terrain" header. Both ship unbound: every
    # bare letter is taken, and a duplicate QKeySequence silently kills
    # BOTH actions (see _migrate_elevate_off_r).
    ToolDef(
        "draw_line", "Draw Line", stroke_label="Draw line", default_key="",
        param_widget="terrain", supports_brush=True, drag_shape="line",
        modes=("terrain",),
    ),
    # supports_brush=True, but only honoured in Outline mode -- in Filled
    # mode a brush would dilate the rectangle past its own previewed
    # bounds, so the brush params hide there. viewer_common.brush_applicable()
    # is the single place that carve-out lives.
    ToolDef(
        "draw_rect", "Draw Rectangle", stroke_label="Draw rectangle", default_key="",
        param_widget="terrain", supports_brush=True, drag_shape="rect",
        modes=("terrain",),
    ),
    # Draw's stroke, writing only over tiles matching the press tile (GH #296,
    # descape/terrain_replace.py). Beside the shapes to keep the Terrain block contiguous; unbound.
    ToolDef(
        "replace_brush", "Replace Brush", stroke_label="Replace terrain", default_key="",
        param_widget="terrain", supports_brush=True, modes=("terrain",),
    ),
    # Ctrl+click sets a source, a drag copies its terrain and elevation (GH #285, descape/clone_stamp.py). Unbound.
    ToolDef("clone", "Clone Stamp", stroke_label="Clone Stamp", param_widget="clone", supports_brush=True, modes=("terrain",)),
    # A click writes the Tool Options row's wording in the picked terrain (GH #297, descape/terrain_text.py). Unbound.
    ToolDef("text", "Text", stroke_label="Write text", click_only=True, param_widget="terrain", modes=("terrain",)),
    # Track B Stage 1+2 of the 2026-09-05 cliffs plan. Terrain-mode, like the
    # four tools above. Shipped click_only for Stage 1 (one cliff per click),
    # then widened to a drag stroke for Stage 2's auto-connecting chain -- a
    # press-release without moving is still a one-node stroke, so the Stage 1
    # gesture is unchanged. supports_brush stays False: a cliff's footprint
    # span comes from its unit_const, and the chain steps on that span's own
    # lattice, so there is no brush size to apply. Unbound by default: every
    # short letter is already spoken for, same reasoning as Place Unit/Convert.
    ToolDef(
        "cliff", "Cliff", stroke_label="Place cliff", default_key="",
        param_widget="cliff", modes=("terrain",),
    ),
    # One Select in two modes, dispatched on mode like the Eraser: in Terrain
    # it drags a tile rectangle for Copy/Paste Region (Phase 2.8), in Units it
    # picks units by click, Ctrl/Shift click and marquee (TASK-252). One
    # action, so one key and one Keybinds row serve both modes, and that key
    # conflicts with a Terrain-only or a Units-only holder (keybind_modes()).
    # is_edit_tool=False like Eyedropper/Ruler: the gesture
    # is neither a stroke nor a click, so MapView routes it on its own.
    ToolDef("select", "Select", is_edit_tool=False, default_key="S", modes=("terrain", "units")),
    # Drags the unit under the cursor, or the whole selection when that unit
    # is in it (GH #47). Not an edit tool: on_unit_move records the undo step.
    # Off-grid, Free placement and gate walls apply to a drag, so they show here.
    ToolDef(
        "move", "Move", is_edit_tool=False, default_key="V", modes=("units",),
        supports_off_grid=True, supports_unrestricted=True, supports_gate_walls=True,
    ),
    # Pick a tile's terrain + elevation into the terrain picker and Level param
    # instead of hunting for them. Reads only -- is_edit_tool=False, no
    # undo record -- and click_only since a drag has no meaning for a pick.
    # In Units mode it picks a placed unit into the Units catalog instead (type,
    # owner, facing or variant), on a MapView press branch of its own, and with
    # Switch back after a pick on it returns to the previous tool (TASK-287). After
    # Select and Move so those two overflow last in Units mode.
    ToolDef(
        "eyedropper", "Eyedropper", is_edit_tool=False, default_key="I",
        click_only=True, modes=("terrain", "units"),
    ),
    # Measures, never mutates, so is_edit_tool=False puts it alongside Pan
    # rather than the edit tools. It took "R" from Elevate, which moved to the
    # "E" freed by the old mode_edit -> mode_terrain rename; see
    # _migrate_elevate_off_r for what that costs an existing config.
    ToolDef("ruler", "Ruler", is_edit_tool=False, default_key="R"),
    # Phase 3.5b's b1.4, Units-mode only. Originally gated only via setEnabled
    # (ViewerWindow._update_tool_enabled's own "unit_editable"), which greyed
    # it out but left it VISIBLE in every other mode -- switched to the same
    # modes=("units",) hide-not-grey treatment Convert already uses below,
    # per a later request that it hide outside Units mode like the four
    # Terrain tools already hide outside Terrain. Ships unbound: every letter
    # M/D/P/E/L/R plus every mode letter is already taken, and
    # view_distance_ticks already sets the precedent for a control shipping
    # with no default key rather than running a collision audit
    # (settings._migrate_elevate_off_r's own docstring spells out what a
    # shared QKeySequence does -- fires NEITHER action, silently).
    ToolDef(
        "place_unit", "Place Unit", stroke_label="Place unit", default_key="",
        click_only=True, modes=("units",), supports_off_grid=True,
        supports_unrestricted=True, supports_skip_occupied=True, supports_place_random=True,
    ),
    # GH #170: Place Unit's object, owner, rules and rotation over a brush, one
    # undo record per drag on Convert's stroke shape (descape/unit_brush.py).
    # Unbound: a duplicate QKeySequence silently kills BOTH actions.
    ToolDef(
        "unit_brush", "Unit Brush", stroke_label="Paint units", default_key="",
        param_widget="unit_brush", supports_brush=True, supports_off_grid=True,
        supports_unrestricted=True, modes=("units",),
    ),
    # GH #365: a line and a shape (Rectangle, Ellipse, Triangle, Right
    # Triangle) of the catalog pick, one undo record per drag, in place of the
    # old Wall Rectangle and Wall Circle (their keybinds: _MERGED_KEYBINDS). A
    # wall pick commits as a wall run; anything else as a lattice of units
    # (descape/unit_shape.py). Two ToolDefs like Draw Line / Draw Rectangle.
    # Off-grid stays off: a shape is a lattice. Unbound for the reason above.
    ToolDef(
        "unit_line", "Unit Line", stroke_label="Draw unit line", default_key="",
        drag_shape="unit_line", param_widget="unit_shape", modes=("units",),
        supports_unrestricted=True, supports_skip_occupied=True,
    ),
    ToolDef(
        "unit_shape", "Unit Shape", stroke_label="Draw unit shape", default_key="",
        drag_shape="unit_shape", param_widget="unit_shape", modes=("units",),
        supports_unrestricted=True, supports_skip_occupied=True,
    ),
    # Phase 3.5b's b2.5 (D3): a brush, not a click-once tool, so it reuses
    # the generic stroke mechanism (begin/tile/end) every brush tool already
    # has -- one undo record per drag, mirroring Draw/Elevate. Units-mode
    # only, unbound by default for the same reason Place Unit is: every
    # short letter key is already spoken for.
    ToolDef(
        "convert", "Convert", stroke_label="Convert units", default_key="",
        param_widget="convert", supports_brush=True, modes=("units",),
    ),
    # GH #184: a brush in both Terrain and Units mode, one undo record per
    # drag, built on Convert's stroke shape. "X" was free in every default.
    ToolDef(
        "eraser", "Eraser", stroke_label="Erase", default_key="X",
        param_widget="eraser", supports_brush=True, modes=("terrain", "units"),
    ),
    # The Wall Run tool (2026-09-19 wall-runs plan) was folded into Place
    # Unit by GH #98: picking a wall const makes Place Unit drag a run. Its
    # saved keybind is dropped on load, see _RETIRED_KEYBINDS.
    #
    # GH #59, Triggers mode only: each click stamps the brush footprint and
    # appends one copy of the current Create Object effect per covered tile,
    # as one undo record. click_only because a drag stroke would emit per
    # entered tile; supports_brush for the size/shape widgets and the hover
    # footprint. Unbound: a duplicate QKeySequence silently kills BOTH actions.
    ToolDef(
        "create_objects", "Create Objects", stroke_label="Create objects",
        default_key="", click_only=True, supports_brush=True, modes=("triggers",),
    ),
]

# (action_id, display label, default key sequence string) -- the one source
# of truth for what's rebindable, consumed by both viewer_menus.py (to build the
# actual QAction shortcuts) and the Keybinds settings tab (to build its
# rows). The tool_* entries are generated from TOOLS above, not hand-listed,
# so every tool automatically gets a row here. No Qt dependency here on
# purpose, matching this whole module's split from viewer.py -- QKeySequence
# strings are plain text (e.g. "Ctrl+P"), no need to import Qt just to store
# them.
REBINDABLE_ACTIONS: list[tuple[str, str, str]] = [
    ("file_new", "New Map…", "Ctrl+N"),
    # The quick "default size" New action: a 120x120 Grass 1 map at elevation
    # 0 with no dialog, distinct from file_new above which opens File > New
    # Map…'s dialog. In no menu since GH #243, so only this keybind reaches
    # it. Ships unbound like view_distance_ticks below.
    ("file_new_default", "New Map (Default Size)", ""),
    ("file_open", "Open Map", "Ctrl+O"),
    ("file_browse_scenarios", "Browse Game Scenarios…", ""),
    ("file_close", "Close Map", "Ctrl+W"),
    ("file_save", "Save", "Ctrl+S"),
    ("file_save_as", "Save As", "Ctrl+Shift+S"),
    ("file_convert", "Convert to Version 1.59…", ""),
    ("file_convert_legacy", "Convert to .aoe2scenario…", ""),
    ("file_import_triggers", "Import Triggers from Scenario…", ""),
    # Autosave's recovery dialog opener. Unbound, like edit_settings below.
    ("file_recover_autosave", "Recover from Autosave…", ""),
    ("file_exit", "Exit", "Ctrl+Q"),
    ("edit_undo", "Undo", "Ctrl+Z"),
    ("edit_redo", "Redo", "Ctrl+Y"),
    # v2.7 copy/paste: "Ctrl+C"/"Ctrl+V" rather than a bare
    # letter like every tool above. Every Edit-menu action in this list uses
    # a literal string default -- not a QKeySequence.<Standard> enum -- for
    # the reason given on ToolDef's default_key and the module docstring:
    # this module is deliberately Qt-free, and a first-run macOS user seeing
    # "Ctrl+N" instead of "Cmd+N" as the displayed (not matched) default is
    # an accepted tradeoff.
    # "Copy"/"Paste", not "... Region": the actions dispatch on mode, and in
    # Triggers mode they copy and paste triggers (GH #27).
    # GH #137, GH #192: Cut takes triggers, conditions, effects and Units
    # mode's selected units (no Cut Region).
    ("edit_cut", "Cut", "Ctrl+X"),
    ("edit_copy", "Copy", "Ctrl+C"),
    ("edit_paste", "Paste", "Ctrl+V"),
    # Phase 2.8: the Select tool's whole-map-select / clear-selection pair.
    # Not Ctrl+D -- mode_diplomacy already owns it (see that entry below) --
    # and the collision would fail test_settings.py's default-tier check.
    ("edit_select_all", "Select All", "Ctrl+A"),
    ("edit_deselect", "Deselect", "Ctrl+Shift+A"),
    # Unbound by default, like edit_settings below: both are dialog openers,
    # and the clipboard history is reached by menu rather than by reflex.
    ("edit_clipboard_history", "Clipboard History…", ""),
    # TASK-269's prefab pair: the active entry saved for good, and the Prefabs tab. Unbound openers.
    ("edit_save_prefab", "Save as Prefab…", ""),
    ("edit_prefabs", "Prefabs…", ""),
    # GH #30's edit-history window. Unbound for the same reason as the dialog
    # openers either side of it, and kept inside the contiguous edit_* run so
    # _build_keybinds_tab emits no second "Edit" header.
    ("edit_history", "History…", ""),
    # Scatter Units in Region. Unbound for the same reason as the two
    # dialog openers either side of it, and kept inside the contiguous
    # edit_* run so _build_keybinds_tab emits no second "Edit" header.
    ("edit_scatter_units", "Scatter Units in Region…", ""),
    # GH #144, unbound like the openers around it and inside the edit_* run.
    ("edit_find_replace", "Find and Replace…", ""),
    # GH #197's Flip Selection pair, unbound like Scatter and Find, inside the edit_* run.
    ("edit_flip_horizontal", "Flip West ↔ North", ""),
    ("edit_flip_vertical", "Flip West ↔ South", ""),
    # TASK-256's Rotate Group pair, unbound like the Flip pair and inside the edit_* run.
    ("edit_rotate_group_ccw", "Rotate Group Anticlockwise (Quarter Turn)", ""),
    ("edit_rotate_group_cw", "Rotate Group Clockwise (Quarter Turn)", ""),
    ("edit_settings", "Settings…", ""),
    # Map mirroring (Stage 1: terrain + elevation). Unbound like
    # view_distance_ticks below -- no default suggested, just user-bindable.
    # Kept here (between Edit and View) to match the menu bar's own
    # File -> Edit -> Map -> View order.
    # Map > Resize Map…, unbound. Was file_resize until it moved from the File menu;
    # _load_keybinds() migrates a saved binding.
    ("map_resize", "Resize Map…", ""),
    ("map_mirror", "Mirror Map…", ""),
    # GH #57's Disabled Objects dialog, a dialog opener so unbound. Was edit_disables until it
    # moved to the Map menu; _load_keybinds() migrates a saved binding.
    ("map_disables", "Disabled Objects…", ""),
    # GH #185's Swap Players dialog, an unbound dialog opener like map_disables, global like it.
    ("map_swap_players", "Swap Players…", ""),
    # Moved off Ctrl+I when mode_view claimed it below -- see that entry.
    ("view_isometric", "Isometric View", "Ctrl+Shift+I"),
    # Ships unbound, which needs no collision audit (a duplicate binding
    # silently kills both actions) and leaves the
    # obvious "R" mnemonic free for the separately backlogged Ruler tool.
    # Kept adjacent to view_isometric so _build_keybinds_tab does not emit a
    # second "View" header.
    ("view_distance_ticks", "Distance Ticks", ""),
    # Ships unbound, same reasoning as view_distance_ticks above (TASK-599).
    ("view_zoom_native", "Zoom to Native Sprite Size", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_show_sprites", "Show Sprites", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_stack_badges", "Stacked-Unit Badges", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_grid_overlay", "Grid Overlay", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_grid_follow", "Grid Follows Elevation", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_footprint_outlines", "Footprint Outlines", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_footprint_merged", "Footprint Outlines: Merge Tiles", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_footprint_by_owner", "Footprint Outlines: Colour by Owner", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_selection_owner_colour", "Colour Selection by Owner", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings", "Range Rings: Selected Buildings", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_by_owner", "Range Rings: Colour by Owner", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_triggers", "Range Rings: Trigger Changes", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_buildings", "Range Rings: All Buildings", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_revealers", "Range Rings: All Map Revealers", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_selected_revealers", "Range Rings: Selected Map Revealers", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_selected_auras", "Range Rings: Selected Auras", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_range_rings_auras", "Range Rings: All Auras", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_player_cameras", "Player Cameras", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_trigger_overlay", "Trigger Overlay", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_trigger_ghosts", "Trigger-Created Units", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_instruction_overlay", "Instruction on Map", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("view_objectives_overlay", "Objectives on Map", ""),
    # GH #64's View > Panels. Ship unbound, same reasoning as view_distance_ticks above.
    ("view_panel_dock", "Editor Panel", ""),
    ("view_log_dock", "Status Log", ""),
    ("view_minimap_dock", "Minimap", ""),
    ("view_trigger_detail_dock", "Trigger Details", ""),
    ("view_objectives_dock", "Objectives", ""),
    ("view_reset_layout", "Reset Layout", ""),
] + [
    # View > Layers, generated from the registry the way the tool_* rows
    # below are generated from TOOLS, so the table stays single-source.
    # Spliced HERE, still inside the contiguous view_* run, or
    # _build_keybinds_tab emits a second "View" header. All ship unbound,
    # same reasoning as view_distance_ticks above.
    (f"view_layer_{spec.layer_id}", spec.keybind_label, "")
    for spec in view_layers.LAYERS
] + [
    # Held-key smooth pan. Kept contiguous with the view_* rows above so
    # _build_keybinds_tab does not emit a second "View" header.
    #
    # These four are the only REBINDABLE_ACTIONS rows whose key never reaches
    # a QAction: a shortcut consumes the press and never reports the release,
    # which a hold timer needs, so apply_keybind routes them to MapView's own
    # key handlers instead (see its pan branch).
    #
    # The arrow defaults are shared with Units mode's fixed nudge keys, which
    # win whenever the nudge applies -- see MapView.keyPressEvent.
    ("view_pan_up", "Pan Up", "Up"),
    ("view_pan_down", "Pan Down", "Down"),
    ("view_pan_left", "Pan Left", "Left"),
    ("view_pan_right", "Pan Right", "Right"),
] + [
    # TASK-270's View > Saved Views, right after the view_* run. All unbound: the digits are taken.
    *((f"savedview_go_{n}", f"Go to View {n}", "") for n in saved_views.SLOTS),
    *((f"savedview_save_{n}", f"Save View as {n}", "") for n in saved_views.SLOTS),
    ("savedview_clear", "Clear Saved Views", ""),
] + [
    (f"elevation_{style}", f"{terrain_style.label_for(style)} Elevation View", "")
    for style in terrain_style.TERRAIN_STYLES
] + [
    # Tools > Map Analysis. "analysis_", not "tools_": the Keybinds tab
    # titles a section by prefix and "tool" already means the toolbar tools.
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("analysis_run", "Map Analysis", ""),
    # Tools' macro rows (TASK-261), in menu order; ship unbound.
    ("macro_record", "Record Macro", ""),
    ("macro_run", "Run Macro Here", ""),
    # Tools > Macro Orientation's entries (TASK-729): "macro_orient_", never macro_run_'s per-macro rows.
    ("macro_orient_id", "Macro Orientation: As Recorded", ""),
    ("macro_orient_r", "Macro Orientation: Quarter Turn Clockwise", ""),
    ("macro_orient_r2", "Macro Orientation: Half Turn", ""),
    ("macro_orient_r3", "Macro Orientation: Quarter Turn Counterclockwise", ""),
    ("macro_orient_mx", "Macro Orientation: Flipped West to North", ""),
    ("macro_orient_my", "Macro Orientation: Flipped West to South", ""),
    ("macro_orient_d", "Macro Orientation: Flipped on One Diagonal", ""),
    ("macro_orient_a", "Macro Orientation: Flipped on the Other Diagonal", ""),
    ("macro_manage", "Manage Macros", ""),
    # Tools > Scripts. "script_", not "tools_", for analysis_run's reason; ships unbound.
    ("script_open_folder", "Open Scripts Folder", ""),
    # Tools > Addons, likewise.
    ("addon_open_folder", "Open Addons Folder", ""),
    # GH #160's guide items and web links, in menu order, kept inside the contiguous help_*
    # run so _build_keybinds_tab emits no second "Help" header. F1 is the guide's alone;
    # a config that already binds F1 elsewhere keeps it (_reconcile_load_time_collisions).
    ("help_find_command", "Find Command…", "Ctrl+Shift+P"),
    ("help_guide", "DEscape Guide", "F1"),
    ("help_keys", "Keyboard and Mouse", ""),
    ("help_web_guide", "AoE2 Scenario Editor Guide", ""),
    ("help_release_notes", "Release Notes", ""),
    ("help_report_bug", "Report a Bug", ""),
    ("help_github", "DEscape on GitHub", ""),
    ("help_about", "About", ""),
    ("help_debug_log", "Debug Log", ""),
    # Ships unbound, same reasoning as view_distance_ticks above.
    ("help_perf_trace", "Perf Trace", ""),
    # All eight mode_* entries use Ctrl+<letter> for a consistent mode-switch
    # group, distinct from every tool's bare-letter shortcut. mode_view takes
    # Ctrl+I (not the more obvious Ctrl+V, which edit_paste already owns) --
    # that in turn pushed view_isometric off Ctrl+I onto Ctrl+Shift+I above.
    # mode_terrain takes Ctrl+E rather than Ctrl+T since mode_triggers
    # already established Ctrl+T first. Kept contiguous because
    # _build_keybinds_tab only compares against the previous row, so a
    # non-contiguous prefix would emit a second "Modes" header.
    ("mode_view", "View Mode", "Ctrl+I"),
    ("mode_terrain", "Terrain Mode", "Ctrl+E"),
    ("mode_units", "Units Mode", "Ctrl+U"),
    ("mode_triggers", "Triggers Mode", "Ctrl+T"),
    ("mode_map_options", "Map Options Mode", "Ctrl+M"),
    ("mode_players", "Players Mode", "Ctrl+P"),
    ("mode_diplomacy", "Diplomacy Mode", "Ctrl+D"),
    # Ctrl+M is mode_map_options' -- same "M already taken" collision
    # view_isometric hit against mode_view above, resolved the same way
    # (Shift added, mnemonic letter kept) rather than picking an unrelated
    # free letter.
    ("mode_messages", "Messages Mode", "Ctrl+Shift+M"),
    # The Filters popup's toggles (_build_filters_button). The other kind toggles ship
    # unbound, same reasoning as view_distance_ticks above -- these are
    # per-session, not-persisted toggles, and no default was requested for them.
    # GH #207 requested Ctrl+digit for the owner toggles: GAIA has no player
    # checkbox, so Ctrl+0 goes on Show GAIA.
    ("filter_show_gaia", "Show GAIA", "Ctrl+0"),
    ("filter_show_trees", "Show Trees", ""),
    ("filter_show_walls", "Show Walls", ""),
    ("filter_show_buildings", "Show Buildings", ""),
    ("filter_show_eye_candy", "Show Eye Candy", ""),
    ("filter_show_obstacles", "Show Obstacles", ""),
    ("filter_show_invisible", "Show Invisible Objects", ""),
    ("filter_show_garrisoned", "Show Garrisoned Units", ""),
    ("filter_show_inactive", "Show Inactive Units", ""),
] + [
    # range(1, 9) rather than unit_filter.MAX_PLAYER_ID, as with player_select_ below.
    (f"filter_player_{pid}", f"Show Player {pid}", f"Ctrl+{pid}")
    for pid in range(1, 9)
] + [
    ("filter_all_players", "All Players", ""),
    ("filter_no_players", "No Players", ""),
    ("filter_show_all", "Show All (Filters)", ""),
    ("filter_hide_all", "Hide All (Filters)", ""),
    # Units-mode Rotate (phase 3.5b's b3) -- turns the selection by whole
    # stored frames, on the consts whose rotation is genuinely an angle.
    #
    # FOUR rows, not two plus a Shift modifier: a QAction's shortcut IS the
    # key combination, so unlike the arrow-key nudge (which reads a live
    # `modifiers` off MapView's key event) there is nothing here for a
    # modifier to be read from. The coarse pair therefore needs its own
    # bindings.
    #
    # "," / "." for the fine step, following the same "an established
    # convention beats an invented one" reasoning that picked "]"/"[" for
    # adjust_increment below -- and both are free, unlike every bare letter.
    # "<" / ">" rather than "Shift+,"/"Shift+." for the coarse pair: those
    # ARE the shifted keys on the layouts this ships to, and naming the
    # produced character is what Qt matches most reliably across layouts.
    # Kept contiguous so _build_keybinds_tab emits one "Units" header.
    ("unit_rotate_ccw", "Rotate Unit Anticlockwise", ","),
    ("unit_rotate_cw", "Rotate Unit Clockwise", "."),
    ("unit_rotate_ccw_coarse", "Rotate Unit Anticlockwise (Quarter Turn)", "<"),
    ("unit_rotate_cw_coarse", "Rotate Unit Clockwise (Quarter Turn)", ">"),
    # Cycle Variant (trees, doodads, scenery). "[" / "]" belong to
    # adjust_*; "\\" was rejected because QKeySequence("\\").toString() is
    # empty, i.e. a silently dead shortcut.
    ("unit_variant_prev", "Cycle Unit Variant Backward", ";"),
    ("unit_variant_next", "Cycle Unit Variant Forward", "'"),
    ("unit_variant_random", "Randomize Unit Variant", "-"),
    # GH #75: widen the selection to whole stacks. Ctrl+K ("stacK"): free, and a
    # modifier combo keeps it clear of the bare-letter tool keys.
    ("unit_select_stack", "Select Whole Stack", "Ctrl+K"),
    # GH #125's wall button. Unbound: a duplicate key sequence silently disables both actions.
    ("unit_wall_pick", "Pick Last-Used Wall", ""),
    # GH #195: the Favorite Objects window. Unbound, like the other window openers.
    ("unit_favorites", "Open Favorite Objects", ""),
    # GH #211: move the selected triggers, or the selected conditions and effects when their
    # list has the focus. Live in those two lists only (Alt+Down opens a focused dropdown).
    # The tagged label stays within the Keybinds tab's three-line cap (test_settings_dialog_width.py).
    ("trigger_move_up", "Move Trigger/Condition/Effect Up", "Alt+Up"),
    ("trigger_move_down", "Move Trigger/Condition/Effect Down", "Alt+Down"),
    ("trigger_move_up_far", "Move Trigger/Condition/Effect Up 5", "Alt+Shift+Up"),
    ("trigger_move_down_far", "Move Trigger/Condition/Effect Down 5", "Alt+Shift+Down"),
    ("trigger_move_top", "Move Trigger/Condition/Effect to Top", "Alt+Home"),
    ("trigger_move_bottom", "Move Trigger/Condition/Effect to Bottom", "Alt+End"),
    ("trigger_variables", "Trigger Variables", ""),
    ("variable_add", "Add Variable", ""),
    ("variable_rename", "Rename Variable", ""),
    ("variable_remove", "Remove Variable", ""),
] + [
    # Per-mode player selection: sets the active mode's own player selector
    # (Units' place/convert owner, Players panel, Diplomacy panel) -- see
    # ViewerWindow._select_player(). range(9) rather than
    # unit_filter.MAX_PLAYER_ID on purpose: importing it would still drag
    # this widely-imported config module onto terrain_palette, which parses
    # two JSON files at import time, even though the constant itself no
    # longer lives on the Qt-heavy viewer.py. A test cross-checks the count
    # instead.
    (f"player_select_{pid}", f"Select {'GAIA' if pid == 0 else f'Player {pid}'}", str(pid))
    for pid in range(9)
] + [(f"tool_{t.tool_id}", f"{t.label} Tool", t.default_key) for t in TOOLS] + [
    # The active tool's own "primary value" -- today that's only Set
    # Elevation's Level spinbox (elevation_level_spin), gated the same way
    # its toolbar spinbox is (viewer_tool_state.py's _update_tool_enabled). "]"/"["
    # rather than a bare letter for the same reason edit_copy/paste picked
    # a non-letter binding: an established convention (brush-size style
    # inc/dec) to follow instead of inventing one.
    ("adjust_increment", "Increase Tool Value", "]"),
    ("adjust_decrement", "Decrease Tool Value", "["),
]
# action_id prefix (before the first "_") -> section header text, for the
# Keybinds tab and the guide's Keyboard and Mouse page. An unlisted future
# prefix still gets a section of its own, titled from the raw prefix.
KEYBIND_SECTION_TITLES: dict[str, str] = {
    "file": "File",
    "edit": "Edit",  # renamed from "Copy/Paste" -- now covers the whole Edit menu
    "map": "Map",
    "analysis": "Analysis",
    "macro": "Macros",
    "script": "Scripts",
    "addon": "Addons",
    "view": "View",
    "savedview": "Saved Views",
    "elevation": "Elevation View",
    "help": "Help",
    "mode": "Modes",
    "filter": "Filters",
    "player": "Player Selection",
    "unit": "Units",
    "trigger": "Triggers",
    "variable": "Trigger Variables",
    "tool": "Tools",
    "adjust": "Tool Value",
}
_DEFAULT_KEYBINDS: dict[str, str] = {action_id: default for action_id, _, default in REBINDABLE_ACTIONS}
_ACTION_LABELS: dict[str, str] = {action_id: label for action_id, label, _ in REBINDABLE_ACTIONS}

# Mode id -> the mode combo's text, in combo order: the one list of modes
# (viewer_toolbar.py builds mode_combo from its values).
MODE_LABELS: dict[str, str] = {
    "view": "View",
    "terrain": "Terrain",
    "units": "Units",
    "triggers": "Triggers",
    "map_options": "Map Options",
    "players": "Players",
    "diplomacy": "Diplomacy",
    "messages": "Messages",
}


def modes_include(modes: tuple[str, ...] | frozenset[str], mode: str) -> bool:
    """Whether a set of mode ids covers `mode`. Empty means every mode."""
    return not modes or mode in modes


# GH #267: the non-tool keybinds that act in some modes only, so their key may
# go on a command of another mode. Each one's own enable gate already kills it
# outside these. Tool rows take ToolDef.modes instead (_TOOL_KEYBIND_MODES).
# unit_rotate_* stay global: they also turn a pasted or committed region.
# Widening a scope needs a _migrate_elevate_off_r-style migration: the load reconciler silently clears a binding it makes collide.
_SCOPED_KEYBINDS: dict[str, frozenset[str]] = {
    "unit_variant_prev": frozenset({"units"}),
    "unit_variant_next": frozenset({"units"}),
    "unit_variant_random": frozenset({"units"}),
    "unit_select_stack": frozenset({"units"}),
    "unit_wall_pick": frozenset({"units"}),
    "unit_favorites": frozenset({"units"}),
    "trigger_move_up": frozenset({"triggers"}),
    "trigger_move_down": frozenset({"triggers"}),
    "trigger_move_up_far": frozenset({"triggers"}),
    "trigger_move_down_far": frozenset({"triggers"}),
    "trigger_move_top": frozenset({"triggers"}),
    "trigger_move_bottom": frozenset({"triggers"}),
    "trigger_variables": frozenset({"triggers"}),
}
# variable_* stay global in mode metadata: their dialog can outlive a mode switch.
_TOOL_KEYBIND_MODES: dict[str, frozenset[str]] = {f"tool_{t.tool_id}": frozenset(t.modes) for t in TOOLS}


def keybind_modes(action_id: str) -> frozenset[str]:
    """The modes where action_id's key is live. Empty means every mode
    (global), which is also what an id no row declares gets."""
    if action_id in _TOOL_KEYBIND_MODES:
        return _TOOL_KEYBIND_MODES[action_id]
    return _SCOPED_KEYBINDS.get(action_id, frozenset())


def keybind_live_in(action_id: str, mode: str) -> bool:
    return modes_include(keybind_modes(action_id), mode)


def keybind_scopes_overlap(a: str, b: str) -> bool:
    """Whether actions a and b are live in a common mode, so one key on both
    would fire neither there. A global action overlaps everything."""
    modes_a, modes_b = keybind_modes(a), keybind_modes(b)
    return not modes_a or not modes_b or not modes_a.isdisjoint(modes_b)


def keybind_mode_tag(action_id: str) -> str:
    """The bracketed modes appended to action_id's label wherever it is shown,
    e.g. " (Terrain, Units)" in MODE_LABELS order, or "" for a global action."""
    modes = keybind_modes(action_id)
    if not modes:
        return ""
    return f" ({', '.join(text for mode, text in MODE_LABELS.items() if mode in modes)})"


def keybind_display_label(action_id: str) -> str:
    return get_action_label(action_id) + keybind_mode_tag(action_id)


_keybinds: dict[str, str] | None = None  # None = not loaded from disk yet


def _migrate_elevate_off_r(keybinds: dict[str, str], persisted: dict) -> None:
    """Elevate's default moved from "R" to "E" when the Ruler tool claimed R.
    A config written before that change still pins tool_elevation: R, and
    config beats defaults, so without this both actions would end up sharing R.
    Two QActions on one window sharing a sequence make Qt treat every press as
    an ambiguous shortcut overload and fire NEITHER, with the only diagnostic
    on a stderr a GUI user never sees.

    Translates on read and never writes from a getter, the same shape
    get_graphics_quality's potato_mode migration uses: the corrected value
    persists on its own the next time set_keybind rewrites the whole dict.

    The "tool_ruler not in persisted" guard is what makes this one-shot, and
    it needs no schema-version key: a config written before the Ruler existed
    cannot name it, and set_keybind always writes every action, so any config
    written since does. Without that guard, a user who later assigned R to
    Elevate on purpose would have it silently undone on every single launch.

    Accepted limitation: someone who deliberately chose R for Elevate before
    the change is indistinguishable from someone who never touched it, and
    gets moved to E too."""
    if "tool_ruler" not in persisted and persisted.get("tool_elevation") == "R":
        keybinds["tool_elevation"] = "E"


def _migrate_show_gaia_ctrl_0(keybinds: dict[str, str], persisted: dict) -> None:
    """GH #207 gave Show GAIA the default Ctrl+0, beside the new Ctrl+1..8
    player toggles. A config written before that pins filter_show_gaia: ''
    (set_keybind writes every action), which would leave Ctrl+0 alone unbound.
    One-shot by the same guard shape as _migrate_elevate_off_r: such a config
    cannot name filter_player_1. Also rewrites the `persisted` copy, so
    _reconcile_load_time_collisions does not treat the '' as a deliberate
    choice and clear a user's own Ctrl+0 elsewhere. Same accepted limitation:
    a deliberately cleared Show GAIA gets Ctrl+0 too."""
    if "filter_player_1" not in persisted and persisted.get("filter_show_gaia") == "":
        keybinds["filter_show_gaia"] = persisted["filter_show_gaia"] = _DEFAULT_KEYBINDS["filter_show_gaia"]


def _reconcile_load_time_collisions(keybinds: dict[str, str], persisted: dict) -> None:
    """General counterpart to _migrate_elevate_off_r: a code update can add or
    move a DEFAULT keybind that collides with an unrelated action's persisted
    binding, and unlike an in-app assignment (set_keybind's own auto-clear +
    warn) there is no user action to catch this at -- it would otherwise be
    silent from the very next launch. Same Qt failure mode as everywhere else
    keybind collisions are discussed: two QActions sharing a sequence fire
    NEITHER, not "last one wins".

    Priority: a persisted value that differs from _DEFAULT_KEYBINDS wins over
    one that doesn't -- "config beats defaults", the same principle
    _migrate_elevate_off_r's own docstring names, generalized. Checked against
    _DEFAULT_KEYBINDS rather than mere presence in `persisted`: set_keybind()
    persists the WHOLE dict, so anyone who has ever touched a single keybind
    has every action pinned in their config, most of them equal to the
    default -- presence alone can't distinguish a deliberate choice from an
    incidental one.

    Only a collision counts (GH #267): the same sequence on two actions whose
    scopes overlap (keybind_scopes_overlap()). Place Unit and Set Elevation
    may share one; Select, live in both their modes, may share it with neither.

    Iterates REBINDABLE_ACTIONS's declared order, both for which action
    claims a sequence first and as the tie-break when priority is equal (two
    customized values colliding, or two defaults colliding; the latter
    should never happen for real, see test_default_keybinds_are_pairwise_
    conflict_free, but this stays deterministic either way). Each action is
    checked against every claim it collides with, and the claims stay
    pairwise collision-free, so the non-transitive case (Set Elevation and
    Place Unit on one key, then Select on it too) resolves the same way every
    load: an action that beats all its colliding holders clears them all,
    else it is the one cleared.

    Silent, no warning surface -- matches _migrate_elevate_off_r's own
    precedent, and unlike set_keybind()'s assign-time case there is no
    Settings dialog open yet to show one in."""

    def is_customized(action_id: str) -> bool:
        return action_id in persisted and persisted[action_id] != _DEFAULT_KEYBINDS.get(action_id, "")

    claimed: list[tuple[str, str]] = []  # (action_id, sequence) currently held, pairwise collision-free
    for action_id, _label, _default in REBINDABLE_ACTIONS:
        seq = keybinds.get(action_id, "")
        if not seq:
            continue
        holders = [h for h, s in claimed if s == seq and keybind_scopes_overlap(action_id, h)]
        if not holders:
            claimed.append((action_id, seq))
        elif is_customized(action_id) and not any(is_customized(h) for h in holders):
            for holder in holders:
                keybinds[holder] = ""
            claimed = [(h, s) for h, s in claimed if h not in holders]
            claimed.append((action_id, seq))
        else:
            keybinds[action_id] = ""


# Action ids of removed tools and renamed actions, which a config written before the removal
# still names: dropped on load, so set_keybind()'s whole-dict write does not carry them on.
_RETIRED_KEYBINDS: tuple[str, ...] = (
    "tool_wall_run", "edit_disables", "file_resize", "tool_wall_rect", "tool_wall_circle",
)

# Renamed action ids, old -> new. A saved old binding carries over unless the new id is saved too.
_RENAMED_KEYBINDS: dict[str, str] = {"edit_disables": "map_disables", "file_resize": "map_resize"}

# Several old ids folded into one (GH #365: Wall Rectangle and Wall Circle into Unit Shape).
# set_keybind() saves every id, so an old one is often saved empty: the first non-empty one carries over.
_MERGED_KEYBINDS: dict[str, tuple[str, ...]] = {"tool_unit_shape": ("tool_wall_rect", "tool_wall_circle")}


def carry_renamed_keybinds(entries: dict) -> None:
    """Carries renamed and merged old ids' saved bindings onto their new ids, in place,
    unless the new id is saved itself. Shared with settings_file._entries()."""
    for old, new in _RENAMED_KEYBINDS.items():
        if old in entries and new not in entries:
            entries[new] = entries[old]
    for new, olds in _MERGED_KEYBINDS.items():
        if new not in entries:
            carried = next((entries[old] for old in olds if entries.get(old)), None)
            if carried is not None:
                entries[new] = carried


def _load_keybinds() -> dict[str, str]:
    global _keybinds
    if _keybinds is None:
        # A copy: the rename must not write into the config dict, and the reconcilers read it.
        # A non-mapping reads as empty; an entry that isn't text to text drops alone (TASK-497).
        raw = _load_config().get("keybinds", {})
        raw = raw if isinstance(raw, dict) else {}
        persisted = {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}
        carry_renamed_keybinds(persisted)
        _keybinds = dict(_DEFAULT_KEYBINDS)
        _keybinds.update(persisted)
        for action_id in _RETIRED_KEYBINDS:
            _keybinds.pop(action_id, None)
        _migrate_elevate_off_r(_keybinds, persisted)
        _migrate_show_gaia_ctrl_0(_keybinds, persisted)
        _reconcile_load_time_collisions(_keybinds, persisted)
    return _keybinds


def get_keybind(action_id: str) -> str:
    """Current key sequence string for action_id (e.g. "Ctrl+P"), or "" if
    explicitly cleared. Not the same as "unset" -- every action in
    REBINDABLE_ACTIONS always has an entry, defaulted from
    _DEFAULT_KEYBINDS the first time this loads."""
    return _load_keybinds().get(action_id, "")


def get_default_keybind(action_id: str) -> str:
    return _DEFAULT_KEYBINDS.get(action_id, "")


def get_action_label(action_id: str) -> str:
    if action_id in _ACTION_LABELS:
        return _ACTION_LABELS[action_id]
    rows = (row for group in (_dynamic_rows or {}).values() for row in group)
    return next((label for aid, label, _ in rows if aid == action_id), action_id)


# Rows that come and go with files: one per saved macro (macro_keybinds.py), script and addon
# command (dynamic_keybinds.py). Each group is spliced after its anchor row by keybind_rows().
MACRO_ROW_PREFIX = "macro_run_"
DYNAMIC_ROW_ANCHORS: dict[str, str] = {
    MACRO_ROW_PREFIX: "macro_manage", "script_run_": "script_open_folder", "addon_run_": "addon_open_folder",
}
_dynamic_rows: dict[str, tuple[tuple[str, str, str], ...]] | None = None


def set_dynamic_rows(prefix: str, rows) -> None:
    global _dynamic_rows
    _dynamic_rows = {**(_dynamic_rows or {}), prefix: tuple(rows)}


def is_dynamic_row(action_id: str) -> bool:
    return action_id.startswith(tuple(DYNAMIC_ROW_ANCHORS))


def keybind_rows() -> list[tuple[str, str, str]]:
    """REBINDABLE_ACTIONS plus the live dynamic rows, each group in its own section's run.
    A parked binding (saved, its file gone this launch) has no row, so no walk sees it."""
    rows = list(REBINDABLE_ACTIONS)
    for prefix, anchor in DYNAMIC_ROW_ANCHORS.items():
        if group := (_dynamic_rows or {}).get(prefix):
            at = next(i for i, row in enumerate(rows) if row[0] == anchor) + 1
            rows[at:at] = group
    return rows


def drop_keybind(action_id: str) -> None:
    keybinds = _load_keybinds()
    if keybinds.pop(action_id, None) is not None:
        config = _load_config()
        config["keybinds"] = keybinds
        _save_config(config)


def set_keybind(action_id: str, key_sequence: str) -> list[str]:
    """Persists key_sequence for action_id. Two QActions sharing a sequence
    make Qt fire neither on press, so every other action bound to
    key_sequence whose scope overlaps action_id's (keybind_scopes_overlap())
    is auto-cleared here rather than left to silently break both. An action
    of a disjoint mode keeps it (GH #267). Returns the auto-cleared
    action_ids in declared order, empty when there was no collision: exactly
    keybind_conflicts(key_sequence, action_id), so an id this build has no
    row for (another build's config) keeps its key.

    An empty key_sequence is exempt from the check in both directions --
    several actions ship unbound on purpose, so two actions both being ""
    is not a collision.
    """
    keybinds = _load_keybinds()
    cleared = keybind_conflicts(key_sequence, action_id)
    for other_id in cleared:
        keybinds[other_id] = ""
    keybinds[action_id] = key_sequence
    config = _load_config()
    config["keybinds"] = keybinds
    _save_config(config)
    return cleared


def keybind_conflicts(key_sequence: str, action_id: str) -> list[str]:
    """What set_keybind(action_id, key_sequence) would clear, without writing:
    the actions holding key_sequence in a scope overlapping action_id's, in
    keybind_rows() order. Empty sequences never collide."""
    if not key_sequence:
        return []
    keybinds = _load_keybinds()
    return [
        other_id
        for other_id, _label, _default in keybind_rows()
        if other_id != action_id
        and keybinds.get(other_id, "") == key_sequence
        and keybind_scopes_overlap(action_id, other_id)
    ]


def keybind_holder(key_sequence: str, exclude: str = "") -> str | None:
    """action_id currently bound to key_sequence, ignoring `exclude`, or None.
    Empty sequences never collide -- several actions ship unbound on purpose."""
    if not key_sequence:
        return None
    keybinds = _load_keybinds()
    for action_id, _label, _default in keybind_rows():
        if action_id != exclude and keybinds.get(action_id, "") == key_sequence:
            return action_id
    return None


# The mouse wheel over the map (Settings > Keybinds): one action per modifier
# slot, matched on the exact modifier set. A registry of its own rather than
# REBINDABLE_ACTIONS rows, since a wheel is not a key sequence. Two slots may
# share an action, so there is no collision rule here.
WHEEL_SLOTS: tuple[str, ...] = ("plain", "ctrl", "shift", "alt")
WHEEL_SLOT_LABELS: dict[str, str] = {
    "plain": "Wheel",
    "ctrl": "Ctrl + Wheel",
    "shift": "Shift + Wheel",
    "alt": "Alt + Wheel",
}
# Dropdown order. "tool" is whichever of rotate and brush_size applies; the
# "_selection" pair also turn the Units-mode selection when nothing ahead of
# it applies (GH #356). A tool action with nothing to act on does nothing
# (see MapView._wheel_action).
WHEEL_ACTIONS: tuple[str, ...] = (
    "zoom",
    "tool",
    "tool_selection",
    "brush_size",
    "rotate",
    "rotate_selection",
    "pan_vertical",
    "pan_horizontal",
    "none",
)
WHEEL_ACTION_LABELS: dict[str, str] = {
    "zoom": "Zoom",
    "tool": "Brush size or rotate preview",
    "tool_selection": "Brush size, rotate preview or selection",
    "brush_size": "Brush size",
    "rotate": "Rotate preview",
    "rotate_selection": "Rotate preview or selection",
    "pan_vertical": "Pan up / down",
    "pan_horizontal": "Pan left / right",
    "none": "Nothing",
}
# Each dropdown item's tooltip: where the action applies (GH #245).
WHEEL_ACTION_HINTS: dict[str, str] = {
    "zoom": "Zooms the map in or out.",
    "tool": (
        "Whichever applies: turns a unit you're dragging with Move or Place Unit's preview, steps the "
        "size in tools with a Brush size box (the Unit Brush's included, so it resizes rather than "
        "turns there), turns a just-pasted region, or flips the Cliff tool's Facing. Does nothing anywhere else."
    ),
    "tool_selection": (
        "Whichever applies: turns a unit you're dragging with Move or Place Unit's preview, steps the "
        "size in tools with a Brush size box (the Unit Brush's included), turns a just-pasted region, "
        "flips the Cliff tool's Facing, or turns the selected units in Units mode, as the Rotate keys do. "
        "Never turns a selected region in place. Does nothing anywhere else."
    ),
    "brush_size": "Steps the size in tools with a Brush size box. Does nothing anywhere else.",
    "rotate": (
        "Turns a unit you're dragging with Move, Place Unit's or the Unit Brush's preview or a "
        "just-pasted region, even in a tool with a Brush size box, or flips the Cliff tool's Facing. "
        "Does nothing anywhere else."
    ),
    "rotate_selection": (
        "Turns a unit you're dragging with Move, Place Unit's or the Unit Brush's preview, a "
        "just-pasted region, or the selected units in Units mode, as the Rotate keys do, or flips the "
        "Cliff tool's Facing. Never turns a selected region in place. Does nothing anywhere else."
    ),
    "pan_vertical": "Scrolls the map up or down.",
    "pan_horizontal": "Scrolls the map left or right.",
    "none": "The wheel does nothing with this modifier.",
}
DEFAULT_WHEEL_BINDINGS: dict[str, str] = {"plain": "zoom", "ctrl": "tool", "shift": "zoom", "alt": "zoom"}

_wheel_bindings: dict[str, str] | None = None


def _load_wheel_bindings() -> dict[str, str]:
    global _wheel_bindings
    if _wheel_bindings is None:
        persisted = _load_config().get("wheel_bindings", {})
        _wheel_bindings = dict(DEFAULT_WHEEL_BINDINGS)
        if isinstance(persisted, dict):
            for slot, action in persisted.items():
                # Unknown slots are ignored; an unknown action keeps only its own slot's default.
                if slot in DEFAULT_WHEEL_BINDINGS and isinstance(action, str) and action in WHEEL_ACTIONS:
                    _wheel_bindings[slot] = action
    return _wheel_bindings


def get_wheel_bindings() -> dict[str, str]:
    """A copy, slot -> action, with every WHEEL_SLOTS slot present."""
    return dict(_load_wheel_bindings())


def set_wheel_binding(slot: str, action: str) -> None:
    """Raises ValueError, writing nothing, on an unknown slot or action.

    The file holds overrides only: a slot set back to its default loses its
    key and an empty mapping is dropped, so a later default change still
    reaches a user who never moved that slot."""
    if slot not in DEFAULT_WHEEL_BINDINGS:
        raise ValueError(f"unknown wheel slot {slot!r}")
    if action not in WHEEL_ACTIONS:
        raise ValueError(f"unknown wheel action {action!r}")
    bindings = _load_wheel_bindings()
    bindings[slot] = action
    overrides = {s: bindings[s] for s in WHEEL_SLOTS if bindings[s] != DEFAULT_WHEEL_BINDINGS[s]}
    config = _load_config()
    if overrides:
        config["wheel_bindings"] = overrides
    else:
        config.pop("wheel_bindings", None)
    _save_config(config)


# -- Settings > Saving ------------------------------------------------------
#
# Autosave writes its own rotating slot, never the user's real file, which is
# what makes default-on safe here in a way it would not be for the main write
# path: a bug can cost a recovery snapshot, never a scenario.

AUTOSAVE_INTERVAL_CHOICES = (1, 2, 5, 10, 15, 30)
AUTOSAVE_INTERVAL_DEFAULT = 5
AUTOSAVE_RETENTION_CHOICES = (1, 2, 3, 5, 10)
AUTOSAVE_RETENTION_DEFAULT = 3
AUTOSAVE_LOCATION_CHOICES = ("central", "sidecar")
AUTOSAVE_LOCATION_DEFAULT = "central"

_autosave_enabled: bool | None = None
_autosave_interval_min: int | None = None
_autosave_retention: int | None = None
_autosave_location: str | None = None
# GH #127: "" means autosave.autosave_dir(), the default folder.
_autosave_dir: str | None = None
_backups_enabled: bool | None = None
# The saved autosave_dir that _autosave_dir read as "", and why; ("", "") if none was refused.
_autosave_dir_refused: tuple[str, str] | None = None


def get_autosave_enabled() -> bool:
    global _autosave_enabled
    if _autosave_enabled is None:
        _autosave_enabled = bool(_load_config().get("autosave_enabled", True))
    return _autosave_enabled


def set_autosave_enabled(enabled: bool) -> None:
    global _autosave_enabled
    _autosave_enabled = enabled
    config = _load_config()
    config["autosave_enabled"] = enabled
    _save_config(config)


def get_autosave_interval_min() -> int:
    """Minutes between autosave ticks, always one of
    AUTOSAVE_INTERVAL_CHOICES. Membership-gated like get_graphics_quality:
    an off-list value is nonsense rather than a near miss, so it falls back
    to the default on read while the setter refuses it outright."""
    global _autosave_interval_min
    if _autosave_interval_min is None:
        raw = _load_config().get("autosave_interval_min")
        _autosave_interval_min = raw if _is_int(raw) and raw in AUTOSAVE_INTERVAL_CHOICES else AUTOSAVE_INTERVAL_DEFAULT
    return _autosave_interval_min


def set_autosave_interval_min(value: int) -> None:
    if value not in AUTOSAVE_INTERVAL_CHOICES:
        raise ValueError(
            f"autosave_interval_min must be one of {list(AUTOSAVE_INTERVAL_CHOICES)}, got {value!r}"
        )
    global _autosave_interval_min
    _autosave_interval_min = value
    config = _load_config()
    config["autosave_interval_min"] = value
    _save_config(config)


def get_autosave_retention() -> int:
    """How many slots to keep per document, always one of
    AUTOSAVE_RETENTION_CHOICES -- same membership gate as the interval."""
    global _autosave_retention
    if _autosave_retention is None:
        raw = _load_config().get("autosave_retention")
        _autosave_retention = raw if _is_int(raw) and raw in AUTOSAVE_RETENTION_CHOICES else AUTOSAVE_RETENTION_DEFAULT
    return _autosave_retention


def set_autosave_retention(value: int) -> None:
    if value not in AUTOSAVE_RETENTION_CHOICES:
        raise ValueError(
            f"autosave_retention must be one of {list(AUTOSAVE_RETENTION_CHOICES)}, got {value!r}"
        )
    global _autosave_retention
    _autosave_retention = value
    config = _load_config()
    config["autosave_retention"] = value
    _save_config(config)


def get_autosave_location() -> str:
    """"central" (the autosave folder: get_autosave_dir(), by default beside
    config.yaml) or "sidecar" (beside the source file). Sidecar falls back to
    that same folder per document where it cannot be served; see
    descape/autosave.py's slot_path()."""
    global _autosave_location
    if _autosave_location is None:
        raw = _load_config().get("autosave_location")
        _autosave_location = raw if raw in AUTOSAVE_LOCATION_CHOICES else AUTOSAVE_LOCATION_DEFAULT
    return _autosave_location


def set_autosave_location(value: str) -> None:
    if value not in AUTOSAVE_LOCATION_CHOICES:
        raise ValueError(
            f"autosave_location must be one of {list(AUTOSAVE_LOCATION_CHOICES)}, got {value!r}"
        )
    global _autosave_location
    _autosave_location = value
    config = _load_config()
    config["autosave_location"] = value
    _save_config(config)


def _is_default_autosave_dir(value: str) -> bool:
    # Imported here, not at module level: autosave pulls scenario_io and the parser.
    from descape import autosave
    from descape.scenario_io import resolve_detecting_loops

    try:
        return resolve_detecting_loops(value) == autosave.autosave_dir().resolve()
    except (OSError, RuntimeError):  # a symlink loop raises on every Python version
        return False


def get_autosave_dir() -> str:
    """The configured folder for central slots (GH #127), or "" for the
    default. A persisted value that isn't an absolute path autosave allows
    reads as "" rather than raising, and so does the default folder spelled
    out. Existence is the tick's question (autosave.central_dir()), so an
    unplugged drive keeps its setting."""
    global _autosave_dir
    if _autosave_dir is None:
        _autosave_dir = _read_autosave_dir()[0]
    return _autosave_dir


def get_autosave_dir_refusal() -> tuple[str, str] | None:
    """(saved value as text, reason) when get_autosave_dir() read a saved
    folder as "" because autosave refuses it, else None. Lets the first
    autosave after a restart say why it fell back to the default folder."""
    global _autosave_dir_refused
    if _autosave_dir_refused is None:
        _autosave_dir_refused = _read_autosave_dir()[1]
    return _autosave_dir_refused if _autosave_dir_refused[1] else None


def _read_autosave_dir() -> tuple[str, tuple[str, str]]:
    """The config's autosave_dir as get_autosave_dir() serves it, and the
    (value, reason) pair for a refused one, ("", "") otherwise."""
    from descape import autosave

    raw = _load_config().get("autosave_dir")
    if raw is None or raw == "":
        return "", ("", "")
    if not isinstance(raw, str):  # never into Path()
        return "", (str(raw), f"the saved value is not a folder path ({type(raw).__name__})")
    reason = autosave.autosave_dir_refusal(Path(raw))
    if reason is not None:
        return "", (raw, reason)
    if _is_default_autosave_dir(raw):
        return "", ("", "")
    return raw, ("", "")


def set_autosave_dir(value: str) -> None:
    """"" resets to the default. Raises ValueError with the refusal reason,
    writing nothing, for a folder autosave refuses. The default folder itself
    is stored as ""."""
    from descape import autosave

    if value:
        reason = autosave.autosave_dir_refusal(Path(value))
        if reason is not None:
            raise ValueError(f"{value} can't hold autosaves: {reason}")
        if _is_default_autosave_dir(value):
            value = ""
    global _autosave_dir, _autosave_dir_refused
    _autosave_dir = value
    _autosave_dir_refused = ("", "")
    config = _load_config()
    config["autosave_dir"] = value
    _save_config(config)


def get_backups_enabled() -> bool:
    """The switch for the .bak/.orig pair a real save writes -- GUI only,
    never batch_api, which keeps its own explicit default."""
    global _backups_enabled
    if _backups_enabled is None:
        _backups_enabled = bool(_load_config().get("backups_enabled", True))
    return _backups_enabled


def set_backups_enabled(enabled: bool) -> None:
    global _backups_enabled
    _backups_enabled = enabled
    config = _load_config()
    config["backups_enabled"] = enabled
    _save_config(config)
