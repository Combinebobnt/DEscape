#!/usr/bin/env python3
"""Regenerates config.example.yaml from descape/settings.py,
descape/asset_source.py and descape/content_roots.py, so the example file can't silently drift out of
sync with the real config schema the way it had (missing dark_mode/
window_size, missing 16 of 22 keybind entries, one dead tool_pencil key
left over from before the tools list was restructured -- none of that
caught until someone happened to compare them by hand).

    python3 tools/gen_config_example.py          # write config.example.yaml
    python3 tools/gen_config_example.py --check  # exit 1 if it's stale

tests/test_config_example.py runs the --check equivalent as part of the
default pytest tier, so a settings.py change that isn't matched here fails
the normal test run, not just a hand pass.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from descape import (
    asset_source,
    content_roots,
    edge_ticks,
    game_launch,
    games,
    grid_overlay,
    iso_geometry,
    scenario_io,
    scenario_new,
    settings,
    settings_file,
    terrain_style,
    themes,
    tool_options,
    unit_pick,
    view_layers,
)

OUT_PATH = ROOT / "config.example.yaml"

_QUALITY_LABELS = ", ".join(f"{n}={label}" for n, label in sorted(settings.GRAPHICS_QUALITY_LABELS.items()))
_AUTOSAVE_INTERVALS = ", ".join(str(n) for n in settings.AUTOSAVE_INTERVAL_CHOICES)
_AUTOSAVE_RETENTIONS = ", ".join(str(n) for n in settings.AUTOSAVE_RETENTION_CHOICES)

_ELEV_STEP_STOP_COUNT = len(settings.ELEV_STEP_PCT_STOPS)

_TICK_INTERVALS = " or ".join(str(n) for n in edge_ticks.TICK_INTERVALS)
_FOOTPRINT_SCOPES = " or ".join(unit_pick.FOOTPRINT_SCOPES)
_STACK_BADGE_POSITIONS = ", ".join(pid for pid, _label in settings.STACK_BADGE_POSITIONS)
_TERRAIN_PICKER_MODE_IDS = " or ".join(mid for mid, _label in settings.TERRAIN_PICKER_MODES)
_GAME_DATA_IDS = " or ".join(cid for cid, _label in settings.game_data_choices())
_FIRST_GAME_ID = games.ids()[0]
_FAVORITE_STAR_STYLES = " or ".join(sid for sid, _label in settings.FAVORITE_STAR_STYLES)
_UNITS_CATALOG_RIGHT_CLICKS = " or ".join(cid for cid, _label in settings.UNITS_CATALOG_RIGHT_CLICKS)
_TERRAIN_GRID_SWATCH_SIZES = ", ".join(str(px) for px in settings.TERRAIN_GRID_SWATCH_SIZES)
_TRIGGER_STATUS_MARKERS = ", ".join(mid for mid, _label in settings.TRIGGER_STATUS_MARKERS)
_TERRAIN_STYLES = ", ".join(terrain_style.TERRAIN_STYLES)
_NEW_MAP_GAME_DATA = " or ".join(settings.new_map_game_data())
_NEW_MAP_TILES = f"{scenario_new.MIN_MAP_TILES}-{scenario_new.MAX_MAP_TILES}"
_NEW_MAP_ELEVATIONS = f"{iso_geometry.MIN_ELEVATION}-{iso_geometry.MAX_ELEVATION}"
_UNITS_CATALOG_MODES = ", ".join(settings.UNITS_CATALOG_MODES)
_GAIA_ONLY_CATALOG_MODES = " or ".join(settings.GAIA_ONLY_CATALOG_MODES)
_VIEW_LAYER_LABELS = textwrap.fill(
    ", ".join(f"{spec.layer_id} ({spec.label.replace('&', '')})" for spec in view_layers.LAYERS),
    width=76,
    subsequent_indent="# ",
)
_THEME_PRESETS = textwrap.fill(", ".join(themes.THEME_CHOICES), width=76, subsequent_indent="# ")
_THEME_ROLES = textwrap.fill(", ".join(themes.ROLE_IDS), width=76, subsequent_indent="# ")
_WHEEL_SLOTS = ", ".join(settings.WHEEL_SLOTS)
_WHEEL_ACTIONS = ", ".join(settings.WHEEL_ACTIONS)
_WHEEL_DEFAULTS = ", ".join(f"{slot} {settings.DEFAULT_WHEEL_BINDINGS[slot]}" for slot in settings.WHEEL_SLOTS)


def _tool_option_line(spec: tool_options.ToolOption) -> str:
    shown = yaml.safe_dump(spec.default, default_flow_style=True).splitlines()[0]
    if spec.kind == tool_options.BOOL:
        legal = "true or false"
    elif spec.kind == tool_options.INT:
        legal = f"{spec.minimum}-{spec.maximum}" if spec.maximum is not None else f"{spec.minimum} or more"
    elif spec.kind == tool_options.CHOICE:
        legal = ", ".join(spec.choices)
    elif spec.kind == tool_options.SET:
        legal = "a list of " + ", ".join(str(member) for member in spec.members)
    else:
        legal = spec.note
    return textwrap.fill(
        f"{spec.name} (default {shown}): {legal}", width=76, initial_indent="#   ", subsequent_indent="#     "
    )


_TOOL_OPTION_LINES = "\n".join(_tool_option_line(spec) for spec in tool_options.OPTIONS)


def render() -> str:
    keybinds_yaml = yaml.safe_dump(
        {action_id: default for action_id, _label, default in settings.REBINDABLE_ACTIONS},
        default_flow_style=False,
        sort_keys=False,
    )
    keybinds_block = "\n".join(f"  {line}" for line in keybinds_yaml.splitlines())

    overlay_colors_yaml = yaml.safe_dump(
        {color_id: default for color_id, _label, default in settings.OVERLAY_COLORS},
        default_flow_style=False,
        sort_keys=False,
    )
    overlay_colors_block = "\n".join(f"  {line}" for line in overlay_colors_yaml.splitlines())

    overlay_opacity_yaml = yaml.safe_dump(
        {group_id: default for group_id, _label, default in settings.OVERLAY_OPACITIES},
        default_flow_style=False,
        sort_keys=False,
    )
    overlay_opacity_block = "\n".join(f"  {line}" for line in overlay_opacity_yaml.splitlines())

    trigger_status_colors_yaml = yaml.safe_dump(
        {status_id: default for status_id, _label, default in settings.TRIGGER_STATUS_COLORS},
        default_flow_style=False,
        sort_keys=False,
    )
    trigger_status_colors_block = "\n".join(f"  {line}" for line in trigger_status_colors_yaml.splitlines())

    trigger_details_yaml = yaml.safe_dump(dict(settings.TRIGGER_DETAILS_DEFAULTS), default_flow_style=False, sort_keys=False)
    trigger_details_block = "\n".join(f"  {line}" for line in trigger_details_yaml.splitlines())

    view_layers_yaml = yaml.safe_dump(
        {spec.layer_id: spec.default for spec in view_layers.LAYERS},
        default_flow_style=False,
        sort_keys=False,
    )
    view_layers_block = "\n".join(f"  {line}" for line in view_layers_yaml.splitlines())

    return f"""\
# Example config.yaml -- copy this file to config.yaml in your OS's
# DEscape config directory and edit (Linux: $XDG_CONFIG_HOME/DEscape/ or
# ~/.config/DEscape/; macOS: ~/Library/Application Support/DEscape/;
# Windows: %APPDATA%\\DEscape\\). Every key below is optional; an omitted
# key falls back to the default noted in its comment. Generated by
# tools/gen_config_example.py
# from descape/settings.py and descape/asset_source.py -- run that script
# after changing either, rather than hand-editing this file (also gated by
# tests/test_config_example.py, so a mismatch fails the default test tier).

# Path to your AoE2:DE install (steamapps/common/AoE2DE or similar).
# Enables real per-tile terrain textures instead of averaged flat colors.
# Also settable via the AOE2DE_INSTALL_PATH env var or the viewer's own
# Load button -- see asset_source.py's module docstring for priority order.
# No default: falls back to flat colors if unset everywhere.
aoe2de_install: /path/to/steamapps/common/AoE2DE

# Path to your AoE2:DE profile folder, the one holding numeric per-account
# folders with resources/ and mods/ inside. Only read, never written, and
# optional: without it only the install's own content is offered. Also
# settable from the profile folder row in Settings > Game, or via the
# AOE2DE_PROFILE_PATH env var (checked first, overrides both). Default:
# detected, as %USERPROFILE%\\Games\\Age of Empires 2 DE on Windows, or on
# Linux as the Proton prefix beside aoe2de_install's Steam library
# (steamapps/compatdata/{content_roots.AOE2DE_STEAM_APP_ID}/pfx/drive_c/users/steamuser/Games/...).
# See content_roots.py's module docstring.
# aoe2de_profile: /path/to/Games/Age of Empires 2 DE

# What Tools > Launch in AoE2:DE passes the game after Steam's app id, split
# like a shell command line. Default: "{' '.join(game_launch.DEFAULT_LAUNCH_ARGS)}" (boot into the
# scenario editor). See game_launch.py.
# aoe2de_launch_args: EDITOR

# Path to your Age of Kings / The Conquerors install, the folder holding
# Data/ and language.dll. Optional: with it, 1999 .scn/.scx files show with
# that game's own data, view-only. Also settable from Settings >
# Advanced, or via the AOC_INSTALL_PATH env var (checked first). No default.
# aoc_install: /path/to/Age of Empires II

# Path to your Age of Empires II: HD Edition install, the Age2HD folder
# holding resources/. Optional: with it, HD Edition .scx files show with that
# game's own data, view-only. Also settable from Settings > Advanced, or via
# the HD_INSTALL_PATH env var (checked first). No default.
# hd_install: /path/to/steamapps/common/Age2HD

# Path to your Age of Empires install with Rise of Rome, the folder holding
# language.dll, data/ and data2/. Optional: with it, Settings > Advanced >
# Game data can show Age of Empires .scn/.scx files with that game's own
# data, view-only. Also settable from Settings > Advanced, or via the
# AOE1_INSTALL_PATH env var (checked first). No default.
# aoe1_install: /path/to/Age of Empires

# Language folder under the install's resources/ (e.g. de, fr, es) that
# trigger reference pickers resolve real object/tech display names from --
# see object_catalog.py's resolve_name(). Only takes effect with
# aoe2de_install also set; falls back to the ALL-CAPS library name otherwise.
# Default: "{asset_source.DEFAULT_LANGUAGE}".
language: {asset_source.DEFAULT_LANGUAGE}

# 1-4 ({_QUALITY_LABELS}), see settings.GRAPHICS_QUALITY_LABELS.
# Default: {settings.GRAPHICS_QUALITY_DEFAULT}.
graphics_quality: {settings.GRAPHICS_QUALITY_DEFAULT}

# Stepped elevation height, percent of half_h. Only the {_ELEV_STEP_STOP_COUNT} stops
# {settings.ELEV_STEP_PCT_MIN}-{settings.ELEV_STEP_PCT_MAX} in steps of {settings.ELEV_STEP_PCT_STEP} are legal; anything else snaps to the
# nearest one on read, see settings.ELEV_STEP_PCT_STOPS.
# Default: {iso_geometry.ELEV_STEP_DEFAULT_PCT}.
elev_step_pct: {iso_geometry.ELEV_STEP_DEFAULT_PCT}

# Sloped elevation height, its own setting: the same stops, snapped the same
# way. {iso_geometry.SLOPED_ELEV_STEP_DEFAULT_PCT} matches the game's own height.
# Default: {iso_geometry.SLOPED_ELEV_STEP_DEFAULT_PCT}.
sloped_elev_step_pct: {iso_geometry.SLOPED_ELEV_STEP_DEFAULT_PCT}

# Held-key pan speed for the Pan Up/Down/Left/Right keybinds, in viewport
# pixels per second, Settings > Appearance. Measured in screen pixels like
# the middle-drag pan, so a fixed speed covers fewer tiles the further you
# zoom in. Clamped to {settings.PAN_SPEED_MIN}-{settings.PAN_SPEED_MAX} on read.
# Default: {settings.PAN_SPEED_DEFAULT}.
pan_speed: {settings.PAN_SPEED_DEFAULT}

# Opacity of walls and gates in percent while View > Layers > Translucent
# Walls is on, Settings > Appearance. Clamped to {view_layers.WALL_OPACITY_MIN_PCT}-{view_layers.WALL_OPACITY_MAX_PCT} on read.
# Default: {view_layers.WALL_OPACITY_DEFAULT_PCT}.
wall_opacity_pct: {view_layers.WALL_OPACITY_DEFAULT_PCT}

# Anchor mouse-wheel zoom under the cursor (true) or the view center
# (false). Default: true.
zoom_centered_on_cursor: true

# Which trigger names head a section in the Triggers panel, Settings > General
# > Trigger section headers. "--- Name ---" always does. Each toggle keeps one
# more built-in shape (------, ----- Name, ~Name~); prefixes adds up to 8
# case-sensitive starting tokens of your own (">>" makes ">> Setup" a header).
# The scenario file is never changed. Default: every toggle true, no prefixes.
trigger_section_headers:
  bare_rule: true
  leading_rule: true
  tilde_wrap: true
  prefixes: []

# Double-click a trigger in the Triggers panel to rename it in place,
# Settings > General. Off, right-click > Rename still does. Default: true.
trigger_rename_double_click: true

# What the mouse wheel does over the map, per modifier held, Settings >
# Keybinds. Slots: {_WHEEL_SLOTS}.
# Actions: {_WHEEL_ACTIONS}.
# "tool" steps the brush size or turns Place Unit's preview, whichever
# applies, and the "_selection" choices also turn the selected units in Units
# mode. A tool action with nothing to act on does nothing; any other modifier
# combination zooms. Only slots moved off their default are stored, and an
# unknown slot or action is ignored.
# Defaults: {_WHEEL_DEFAULTS}.
# The value below is only an example.
# wheel_bindings:
#   plain: tool
#   ctrl: zoom

# App-chrome theme preset, Settings > Appearance. One of:
# {_THEME_PRESETS}.
# `{themes.SYSTEM_THEME}` follows the OS light/dark setting: {themes.SYSTEM_PRESETS["light"]} when
# light, {themes.SYSTEM_PRESETS["dark"]} when dark; it takes no theme_colors.
# An unknown id falls back to the default. A config with no `theme` but the
# retired `dark_mode: true` reads as dark. Default: {themes.THEME_DEFAULT}.
theme: {themes.THEME_DEFAULT}

# Per-role chrome colour overrides on top of the preset, "#rrggbb", Settings >
# Appearance > Chrome colours. Roles:
# {_THEME_ROLES}.
# An unknown role or malformed value is ignored. Switching preset clears them.
theme_colors: {{}}

# After a file opens, warm the neighbouring zoom levels' unit sprites in
# idle time so the first zoom doesn't stutter, Settings > Appearance.
# Costs a few seconds of background work per open and some memory; never
# blocks the window. Default: true.
preload_zoom_levels: true

# The toolbar's Elevation View, remembered between launches. One of
# {_TERRAIN_STYLES}. Anything else falls back to the default on read, see
# terrain_style.TERRAIN_STYLES. Default: {settings.TERRAIN_STYLE_DEFAULT}.
terrain_style: {settings.TERRAIN_STYLE_DEFAULT}

# View > Layers, each row on (true) or off (false), remembered between
# launches. Rows:
# {_VIEW_LAYER_LABELS}.
# An unknown row or a non-true/false value keeps that row's default, shown here.
view_layers:
{view_layers_block}

# What each control on the Tool Options row starts at, set from Settings >
# Tools. Holds only the values that differ from the default: a later version
# that changes a default still reaches you. A change on the toolbar lasts
# until DEscape closes and is never written here. An unknown name or an
# illegal value is ignored. Each option, its default and its legal values:
{_TOOL_OPTION_LINES}
tool_options: {{}}

# Mods whose art View > Layers > Mod Art skips, Settings > Mods > Mod art,
# as the game's mods/mod-status.json Path strings. A listed mod that is no
# longer installed stays listed, so it stays off if resubscribed.
# Default: [] (every enabled mod's art draws). The value below is only an example.
# mod_art_excluded:
#   - subscribed//12345_Example Mod

# Mods the game's own mod list disables whose art View > Layers > Mod Art
# draws anyway, ticked in Settings > Mods > Mod art, as the game's
# mods/mod-status.json Path strings. A ticked mod draws at its place in the
# game's mod order; the game's mod list is never changed. A listed mod that
# is no longer installed stays listed.
# Default: [] (no disabled mod's art draws). The value below is only an example.
# mod_art_included:
#   - subscribed//67890_Example Disabled Mod

# With a data mod in effect (File > Data Mod), hide from the Units catalog every
# object the mod did not change (new, repurposed, renamed, other art or stats
# stay listed), Settings > Mods. Default: false.
data_mod_hide_unchanged: false

# End the name of an object only the data mod has in "(data mod)", in the
# catalog and the pickers, Settings > Mods. Default: true.
data_mod_label_shown: true

# List the data mod's own terrains (new, or changed from the game's) in one
# "Mod terrains" group at the top of the Terrain panel instead of in their
# categories, Settings > Mods. Default: false.
data_mod_terrain_group: false

# Ruler-style distance ticks in the void just outside the map border,
# View > Distance Ticks. Default: false.
distance_ticks: false

# Tiles between adjacent minor ticks. Only {_TICK_INTERVALS} are legal; anything
# else falls back to the default on read, see edge_ticks.TICK_INTERVALS.
# Every {edge_ticks.MAJORS_PER_MINOR}th minor is a major and carries a tile number.
# Default: {edge_ticks.TICK_INTERVAL_DEFAULT}.
distance_tick_interval: {edge_ticks.TICK_INTERVAL_DEFAULT}

# In Units mode, a count badge over every spot where a unit is hidden under
# another, View > Show Stacked-Unit Badges. Default: true.
stack_badges: true

# Where each stacked-unit badge sits on its tile, Settings > Appearance.
# One of {_STACK_BADGE_POSITIONS}.
# Anything else falls back to the default on read. The four corners tuck the
# badge inside the tile; above is the original look.
# Default: {settings.STACK_BADGE_POSITION_DEFAULT}.
stack_badge_position: {settings.STACK_BADGE_POSITION_DEFAULT}

# How the Units catalog and the Favorite Objects window draw a favorite's star,
# Settings > Appearance: {_FAVORITE_STAR_STYLES}. gold is outlined so it reads on
# light themes; mono is white on dark themes, black on light. Anything else falls back to
# the default on read. Default: {settings.FAVORITE_STAR_STYLE_DEFAULT}.
favorite_star_style: {settings.FAVORITE_STAR_STYLE_DEFAULT}

# How Terrain mode's picker shows terrains, switched by the List/Grid buttons
# beside its filter box: {_TERRAIN_PICKER_MODE_IDS}. Anything else falls back to the
# default on read. Default: {settings.TERRAIN_PICKER_MODE_DEFAULT}.
terrain_picker_mode: {settings.TERRAIN_PICKER_MODE_DEFAULT}

# Which game's data draws every opened scenario, Settings > Advanced (GH #67):
# {_GAME_DATA_IDS}. auto follows the file's own game; a game id shows every
# file in that game's data, read-only when it is another game's file.
# Anything else falls back to the default on read. Default: {settings.GAME_DATA_DEFAULT}.
game_data: {settings.GAME_DATA_DEFAULT}

# Whether the Units catalog lists GAIA-only objects (wild animals, resources,
# trees) while its Owner is a player, Settings > Advanced (GH #32):
# {_GAIA_ONLY_CATALOG_MODES}. hide lists them only for GAIA; keep lists them for
# every owner. Either way a placement gives them to GAIA and no owner change
# gives them to a player. Anything else falls back to the default on read.
# Default: {settings.GAIA_ONLY_CATALOG_MODE_DEFAULT}.
gaia_only_catalog_mode: {settings.GAIA_ONLY_CATALOG_MODE_DEFAULT}

# What a right-click on a Units catalog row does, Settings > Advanced:
# {_UNITS_CATALOG_RIGHT_CLICKS}. toggle adds or removes the star at once; menu
# opens Add to Favorites or Remove from Favorites. The Favorite Objects
# window keeps its menu either way. Anything else falls back to the default
# on read. Default: {settings.UNITS_CATALOG_RIGHT_CLICK_DEFAULT}.
units_catalog_right_click: {settings.UNITS_CATALOG_RIGHT_CLICK_DEFAULT}

# The terrain grid's swatch size in px, Settings > Appearance: {_TERRAIN_GRID_SWATCH_SIZES}.
# Anything else falls back to the default on read. Default: {settings.TERRAIN_GRID_SWATCH_PX_DEFAULT}.
terrain_grid_swatch_px: {settings.TERRAIN_GRID_SWATCH_PX_DEFAULT}

# How Trigger Details lays out docked above or below the map, Settings >
# Appearance: game (each field where the game's trigger editor puts it) or
# compact (the form's rows in columns). Docked at a side or floating it is one
# column either way. Default: {settings.TRIGGER_DETAILS_BOTTOM_LAYOUT_DEFAULT}.
trigger_details_bottom_layout: {settings.TRIGGER_DETAILS_BOTTOM_LAYOUT_DEFAULT}

# In Units mode, outline each selected unit in its owner's player colour (GAIA
# keeps unit_select), View > Colour Selection by Owner. Default: true.
selection_by_owner: true

# A line on every tile boundary, View > Grid. Default: false.
grid_overlay: false

# Whether the grid drapes over the terrain rather than lying on the flat
# elevation-0 ground plane, View > Grid > Follow Terrain Elevation. No effect
# in Flat. Default: true.
grid_follow_elevation: true

# A circle around each selected building showing its attack range, View >
# Range Rings > Selected Buildings. Buildings only, and only ones with a
# range. Default: false.
range_rings: false

# A dashed ring for each trigger that changes a selected building's range,
# one per trigger, as if that trigger fired once, View > Range Rings > Trigger
# Changes. Draws only with Selected Buildings on, and only once the triggers
# have been read (Triggers mode). Default: true.
range_rings_triggers: true

# Each ring in its owner's player colour, View > Range Rings > Colour by
# Owner. Applies to every ring layer. GAIA keeps the overlay_colors
# range_ring and range_aura colours. Default: false.
range_rings_by_owner: false

# A circle around every building that has a range, selected or not, in every
# mode, View > Range Rings > All Buildings. Siege units are not included.
# Default: false.
range_rings_buildings: false

# A circle around each selected map revealer showing the area it reveals
# (its line of sight), View > Range Rings > Selected Map Revealers.
# Default: false.
range_rings_selected_revealers: false

# A circle around every map revealer showing the area it reveals (its line of
# sight), in every mode, View > Range Rings > All Map Revealers. Hidden while
# Show Invisible Objects is off. Default: false.
range_rings_revealers: false

# An outline around each selected hero or other aura unit showing the area its
# aura reaches, View > Range Rings > Selected Auras. Only the auras the game
# shows; no technology or trigger effects. Default: false.
range_rings_selected_auras: false

# An outline around every placed aura unit, selected or not, in every mode,
# View > Range Rings > All Auras. Default: false.
range_rings_auras: false

# A camera glyph on each player's stored starting view tile, View > Player
# Cameras. Default: false.
camera_markers: false

# The selected trigger's areas, locations and patrol runs drawn on the map,
# View > Trigger Overlay. Draws nothing until a trigger is selected in the
# Triggers panel. Default: true.
trigger_overlay: true

# The units the selected trigger's Create Object and Place Foundation effects
# would create, drawn see-through on their tiles, View > Show Trigger-Created
# Units. Independent of the overlay. Default: true.
trigger_ghosts: true

# The selected Display Instructions effect's message drawn over the map in
# Triggers mode, View > Show Instruction on Map. Default: true.
instruction_overlay: true

# Where the Objectives panel draws its game-style box (GH #391): dock, map
# (over the map's top-right corner in Triggers mode, View > Show Objectives on
# Map) or off. Default: dock.
objectives_preview: dock

# The Objectives preview shows only triggers enabled at game start, not every
# objective. Default: false.
objectives_at_start: false

# How the Objectives preview shows a <name> tag naming a trigger variable:
# name (as typed, as the game draws it), value (0, its value at game start) or
# both. Default: name.
objectives_variables: name

# An outline around every unit footprint in scope, View > Footprint Outlines.
# Default: false.
footprint_outlines: false

# Which units carry one: {_FOOTPRINT_SCOPES}. Anything else falls back to the
# default on read. Default: {unit_pick.FOOTPRINT_SCOPE_DEFAULT}.
footprint_scope: {unit_pick.FOOTPRINT_SCOPE_DEFAULT}

# One outline around each multi-tile footprint instead of one per tile,
# View > Footprint Outlines > Merge tiles. A diagonal gate, and a draped
# Sloped farm over multi-level steps, keep one per tile. Default: false.
footprint_merged: false

# Each outline in its owner's player colour, View > Footprint Outlines >
# Colour by Owner. GAIA keeps the overlay_colors footprint_outline colour.
# Default: false.
footprint_by_owner: false

# How strongly the grid lines blend into the terrain, Settings > Appearance:
# {grid_overlay.BLEND_MIN} is solid black lines, 0 is invisible, {grid_overlay.BLEND_MAX} is solid white ones.
# Out-of-range values clamp. Default: {grid_overlay.BLEND_DEFAULT}.
grid_blend: {grid_overlay.BLEND_DEFAULT}

# Grid line width, Settings > Appearance: map pixels at the current zoom
# level's detail, so roughly half to all of that on screen (screen pixels
# with Follow Terrain Elevation off in Stepped or Sloped). Snaps to the
# nearest of {list(grid_overlay.THICKNESS_STOPS)}. Default: {grid_overlay.THICKNESS_DEFAULT}.
grid_thickness: {grid_overlay.THICKNESS_DEFAULT}

# How many tiles apart the stronger grid lines are, View > Grid. One of
# {list(grid_overlay.MAJOR_EVERY_STOPS)}; anything else reads as the default.
# Default: {grid_overlay.MAJOR_EVERY_DEFAULT}.
grid_major_every: {grid_overlay.MAJOR_EVERY_DEFAULT}

# Main window size in pixels, [width, height]. Persisted automatically on
# resize -- not something you normally set by hand.
# Default: [{settings.DEFAULT_WINDOW_WIDTH}, {settings.DEFAULT_WINDOW_HEIGHT}].
window_size: [{settings.DEFAULT_WINDOW_WIDTH}, {settings.DEFAULT_WINDOW_HEIGHT}]

# Where the editor panel, the status log and the toolbars are, docked or
# floating: Qt's own saved layout, written when the window closes. Not
# hand-editable; View > Panels > Reset Layout restores the default.
# Omitted entirely until first saved.
# window_state: <base64>

# The Objectives list's column order and widths (GH #391): Qt's own saved
# header state, written when a column is dragged or resized. Not
# hand-editable; delete the key to get the default columns back.
# objectives_columns: <base64>

# Width in pixels of the editor panel and the map view, [panel, map], as
# versions before the panels could float saved it. Read only to size the
# panel the first time the window opens with no window_state above; removed
# once window_state is saved.
# split_sizes: [340, 900]

# How the Units panel's object list shows objects, set by the view dropdown
# above it: icons (icon and name rows), names (text rows) or grid (icons only).
# One of {_UNITS_CATALOG_MODES}. Default: {settings.UNITS_CATALOG_MODE_DEFAULT}.
units_catalog_mode: {settings.UNITS_CATALOG_MODE_DEFAULT}

# The same three views for Browse, the object dialog behind a field's "...",
# set by the same dropdown in that dialog. Kept apart from the Units panel's.
# One of {_UNITS_CATALOG_MODES}. Default: {settings.BROWSE_CATALOG_MODE_DEFAULT}.
browse_catalog_mode: {settings.BROWSE_CATALOG_MODE_DEFAULT}

# The same three views for the Favorite Objects window (Edit > Favorite
# Objects...), set by the dropdown in that window.
# One of {_UNITS_CATALOG_MODES}. Default: {settings.UNITS_FAVORITES_MODE_DEFAULT}.
units_favorites_mode: {settings.UNITS_FAVORITES_MODE_DEFAULT}

# The Units panel's favorites, in your order: object ids per game, since the
# same id is another object in another game. Added and removed by
# right-clicking an object in the catalog. Omitted until you add one; the ids
# below are only an example.
# units_favorites:
#   {_FIRST_GAME_ID}: [83, 4, -1]

# Height in pixels of the status log, as versions before the panels could
# float saved it. Read and removed the same way as split_sizes above; with
# neither saved, the log starts four text lines tall. The value below is
# only an example.
# log_height: 120

# Height in text lines of each multi-line text box you have dragged taller or
# shorter by its bottom edge (trigger form and Messages mode), keyed
# "trigger.<field>" or "messages.<field>". Persisted automatically when you
# release the drag; a double-click on the edge resets the box and removes its
# key. Clamped to {settings.TEXT_BOX_LINES_MIN}-{settings.TEXT_BOX_LINES_MAX}. Omitted entirely until first saved; until then
# every box is six lines tall. The value below is only an example.
# text_box_lines:
#   trigger.description: 12
#   messages.hints: 10

# File > Open Recent, most-recently-opened first. Persisted automatically
# on every open -- not something you normally set by hand. Capped at
# max_recent_files entries; omitted entirely until first saved. The value below is
# only an example.
# recent_files:
#   - /path/to/recent_scenario.aoe2scenario

# How many entries File > Open Recent keeps, Settings > General. Clamped to
# {settings.RECENT_FILES_MIN}-{settings.RECENT_FILES_MAX} on read. Default: {settings.RECENT_FILES_DEFAULT}.
max_recent_files: {settings.RECENT_FILES_DEFAULT}

# The scripts and addons you have agreed to run: each file's full path and the
# sha256 of the bytes you agreed to. Written when you answer Yes to "Run
# script?" or "Run addon?" -- not something you normally set by hand. A file
# whose bytes change is asked about again. Omitted entirely until first
# saved. The values below are only examples.
# confirmed_scripts:
#   - path: /path/to/scripts/example.py
#     digest: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08
# confirmed_addons:
#   - path: /path/to/addons/example.py
#     digest: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08

# File > Data Mod's choice per saved scenario, keyed by the scenario's full
# path. Written when you pick a data mod with a saved scenario open, or Save
# As -- not something you normally set by hand. A scenario with no entry
# opens with the game's own data. status_path is the mod's mod-status.json
# Path; workshop_id is the fallback when the mod moves folder. Omitted
# entirely until first saved. The value below is only an example.
# data_mod_by_scenario:
#   /path/to/scenario.aoe2scenario:
#     status_path: subscribed//12345_Example Mod
#     title: Example Mod
#     workshop_id: '12345'

# File > New Map…'s last choices, saved automatically when you press Create in
# that dialog -- not something you normally set by hand. Omitted entirely
# until first saved; until then the dialog opens at the values below.
# tiles is clamped to {_NEW_MAP_TILES} and elevation to {_NEW_MAP_ELEVATIONS}; game_data is
# {_NEW_MAP_GAME_DATA}; terrain_id is a terrain id (0 is Grass 1); trees and
# eye_candy are the Trees and Eye candy boxes, true or false.
# new_map:
#   tiles: {scenario_io.BLANK_TEMPLATE_TILES}
#   game_data: {settings.new_map_game_data()[0]}
#   terrain_id: {settings.NEW_MAP_DEFAULT_TERRAIN_ID}
#   elevation: {settings.NEW_MAP_DEFAULT_ELEVATION}
#   trees: {str(settings.NEW_MAP_DEFAULT_TREES).lower()}
#   eye_candy: {str(settings.NEW_MAP_DEFAULT_EYE_CANDY).lower()}

# The id of the last settings import (Settings > General's Import settings…),
# written when an import applies at startup; not something you set. It stays
# on this machine and lets the next launch tell an import it already applied
# from one still to apply. Omitted entirely until an import applies.
# The value below is only an example.
# {settings_file.IMPORT_APPLIED_KEY}: 0123456789abcdef

# Every rebindable action (Settings > Keybinds), shown here at its default
# -- see settings.REBINDABLE_ACTIONS for the full id/label/default list.
# Omit an entry to leave that action at its default; "" means unbound.
keybinds:
{keybinds_block}

# Pixel size of the Ruler's on-map measurement label, Settings > Appearance.
# Only {settings.RULER_LABEL_FONT_PX_MIN}-{settings.RULER_LABEL_FONT_PX_MAX} are legal; anything else falls back to the default.
# Default: {settings.RULER_LABEL_FONT_PX_DEFAULT}.
ruler_label_font_px: {settings.RULER_LABEL_FONT_PX_DEFAULT}

# Pixel size of the map-edge distance ruler's major-tick numbers, Settings >
# Appearance. Only {settings.DISTANCE_TICK_FONT_PX_MIN}-{settings.DISTANCE_TICK_FONT_PX_MAX} are
# legal; anything else falls back to the default.
# Default: {settings.DISTANCE_TICK_FONT_PX_DEFAULT}.
distance_tick_font_px: {settings.DISTANCE_TICK_FONT_PX_DEFAULT}

# Settings > Appearance > Draw distance ticks behind elevated terrain: in
# Stepped and Sloped, the map-edge distance ruler is hidden where raised
# terrain covers the map border instead of drawing over it. Default: false.
distance_ticks_behind_terrain: false

# DEscape's own UI font, Settings > Appearance -- app chrome only (menus,
# dialogs, panels, the status log); the map view's overlay text keeps its
# own fixed sizes. "" means the platform default family.
ui_font_family: ""

# Point size for the same, {settings.UI_FONT_SIZE_MIN}-{settings.UI_FONT_SIZE_MAX}; anything else (or null) means
# the platform default size.
ui_font_size: null

# Every tool overlay color (Settings > Appearance), shown here at its
# default -- see settings.OVERLAY_COLORS for the full id/label/default list.
# RGB only, as "#rrggbb"; omit an entry to leave that element at its default.
overlay_colors:
{overlay_colors_block}

# Opacity of three overlay groups (Settings > Appearance), in percent: the
# Units selection (and its marquee), a selected map region, and the trigger
# overlay's areas. A multiplier on the whole group, on top of its colours;
# {settings.OVERLAY_OPACITY_MAX} is the original look. Only
# {settings.OVERLAY_OPACITY_MIN}-{settings.OVERLAY_OPACITY_MAX} are legal; anything else falls back to that
# group's default ({settings.OVERLAY_OPACITY_MAX}).
overlay_opacity:
{overlay_opacity_block}

# How the Triggers panel marks each trigger, condition and effect whose
# required fields are all set and whose references resolve (ok), or that is
# missing something (problem), Settings > Appearance > Trigger status. That is
# a completeness check, not a promise the trigger works in game. One of
# {_TRIGGER_STATUS_MARKERS}; anything else falls back to the default.
# Default: {settings.TRIGGER_STATUS_MARKER_DEFAULT}.
trigger_status_marker: {settings.TRIGGER_STATUS_MARKER_DEFAULT}

# Whether rows that pass are marked too. false leaves only problems marked:
# a row that passes gets no colour and no tick, in every marker mode.
# Default: true.
trigger_status_color_ok_rows: true

# Whether section divider rows take the status colour too. Their tick, cross
# or dash (a section with no conditions or effects) shows either way, in the
# marker modes that show icons. Default: false.
trigger_status_color_sections: false

# The trigger editor's button grid (under the button slot of Change Train
# Location, Add Train Location and Change Research Location): whether its
# "Show all triggers' changes" box is ticked, so the grid also applies every
# other such effect for the same player. Default: false.
button_grid_all_triggers: false

# The two marker colours, as "#rrggbb"; omit one to leave it at its default.
trigger_status_colors:
{trigger_status_colors_block}

# The Triggers panel's condition and effect Details, Settings > Appearance >
# Condition and effect details: readable sentences or the raw fields, their
# style, and how players, flags, ids, long text and links read. A missing or
# malformed option reads as its default, shown here.
trigger_details:
{trigger_details_block}

# Settings > Saving. Autosave writes its own rotating recovery slot on a
# timer, never the file you have open, and never clears the unsaved-changes
# marker -- File > Recover from Autosave... is how you open one back up.
# Default: true.
autosave_enabled: true

# Minutes between autosave ticks. Only {_AUTOSAVE_INTERVALS} are legal;
# anything else falls back to the default. Default: {settings.AUTOSAVE_INTERVAL_DEFAULT}.
autosave_interval_min: {settings.AUTOSAVE_INTERVAL_DEFAULT}

# How many autosave slots to keep per document before the oldest is deleted.
# Only {_AUTOSAVE_RETENTIONS} are legal; anything else falls back to the
# default. Default: {settings.AUTOSAVE_RETENTION_DEFAULT}.
autosave_retention: {settings.AUTOSAVE_RETENTION_DEFAULT}

# Where autosave slots go: "central" (the autosave folder, autosave_dir
# below) or "sidecar" (beside the scenario itself). Sidecar falls back to
# the autosave folder for any document it cannot serve: an untitled one, a
# mods/subscribed/ path, one in the game's own profile folder, or a
# shipped template. Default: "{settings.AUTOSAVE_LOCATION_DEFAULT}".
autosave_location: {settings.AUTOSAVE_LOCATION_DEFAULT}

# The autosave folder, as an absolute path. "" means the default, an
# autosave/ folder beside this config file, which also always holds the
# autosave index. A subscribed-mods (mods/subscribed/) path or a relative
# one is ignored.
# If the folder is missing when an autosave runs, that slot goes to the
# default folder instead; the folder is never created. Switching folders
# leaves existing autosaves where they are, still listed in Recover.
# Default: "".
autosave_dir: ""

# Whether a real save also writes the .bak (previous contents) and .orig
# (one-time pristine snapshot) pair beside the file. Default: true.
backups_enabled: true
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Validate without writing any files")
    args = parser.parse_args()

    current = render()
    if args.check:
        on_disk = OUT_PATH.read_text(encoding="utf-8") if OUT_PATH.is_file() else None
        if on_disk != current:
            print(f"{OUT_PATH} is stale -- run tools/gen_config_example.py to regenerate", file=sys.stderr)
            return 1
        print(f"{OUT_PATH} is up to date")
        return 0

    OUT_PATH.write_text(current, encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
