"""Qt-free theme files, Settings > Appearance > Export theme... / Import theme...

A theme file is YAML carrying the look-only Appearance settings: the chrome
theme (preset + per-role overrides), the UI font, the tool overlay colours
and the three overlay opacities (GH #129), the ruler and distance-tick label
sizes, the stacked-unit badge position, the favorites star's style (GH #195),
the grid's blend and thickness, and the Triggers panel's status marker, its
two colours and its two toggles (TASK-211). Machine, performance and feel settings
(graphics quality, preloading, elevation height, wall opacity, pan speed) never travel.

Import validates rather than trusts. A file that isn't a theme file at all is
refused whole; anything else is checked key by key, and a bad key is reported
and skipped, never clamped or guessed at. A partial file changes only the keys
it carries.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from descape import grid_overlay, settings, themes, yaml_file_io
from descape.yaml_file_io import is_int as _is_int
from descape.yaml_file_io import short as _short

FORMAT_ID = "descape-theme"
FORMAT_VERSION = 1
FILE_SUFFIX = ".descape-theme.yaml"
MAX_FILE_BYTES = 256 * 1024
# settings_file.FORMAT_ID, spelled out: settings_file imports this module.
_SETTINGS_FORMAT_ID = "descape-settings"

# Range-checked, never clamped: an out-of-range value is a problem, not a fix-up.
_INT_RANGES: dict[str, tuple[int, int]] = {
    "ruler_label_font_px": (settings.RULER_LABEL_FONT_PX_MIN, settings.RULER_LABEL_FONT_PX_MAX),
    "distance_tick_font_px": (settings.DISTANCE_TICK_FONT_PX_MIN, settings.DISTANCE_TICK_FONT_PX_MAX),
    "grid_blend": (grid_overlay.BLEND_MIN, grid_overlay.BLEND_MAX),
}
_STACK_BADGE_IDS = tuple(pid for pid, _label in settings.STACK_BADGE_POSITIONS)
_FAVORITE_STAR_IDS = tuple(sid for sid, _label in settings.FAVORITE_STAR_STYLES)
_OVERLAY_IDS = tuple(cid for cid, _label, _default in settings.OVERLAY_COLORS)
_OPACITY_IDS = tuple(gid for gid, _label, _default in settings.OVERLAY_OPACITIES)
_TRIGGER_STATUS_IDS = tuple(sid for sid, _label, _default in settings.TRIGGER_STATUS_COLORS)
_TRIGGER_STATUS_MARKER_IDS = tuple(mid for mid, _label in settings.TRIGGER_STATUS_MARKERS)
# Each key's import-summary label, as the Trigger status group labels its control.
_TRIGGER_STATUS_TOGGLES: dict[str, str] = {
    "trigger_status_color_ok_rows": "Mark triggers that pass",
    "trigger_status_color_sections": "Colour section rows",
}


class ThemeWriteBlockedError(ValueError):
    """The export target is in a subscribed-mods (mods/subscribed/) folder, is
    config.yaml or a file kept beside it, or cannot be resolved; nothing was written."""


class ThemeFileRefused(ValueError):
    """The file is not a theme file this version can read; nothing applies."""


_FORMAT = yaml_file_io.YamlFormat(
    FORMAT_ID,
    FORMAT_VERSION,
    MAX_FILE_BYTES,
    "theme",
    ThemeFileRefused,
    other_formats={_SETTINGS_FORMAT_ID: "It is a settings file: use Import settings… in Settings > General."},
)


@dataclass
class ImportPlan:
    """`values` is what apply_appearance_values() takes: only keys that passed
    validation, already normalized. `problems` were skipped; `notes` apply
    anyway but deserve a mention."""

    values: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def build_document() -> dict:
    """The current look settings, read through the settings getters."""
    return {
        "format": FORMAT_ID,
        "version": FORMAT_VERSION,
        "theme": {"preset": settings.get_theme(), "colors": settings.get_theme_colors()},
        "ui_font": {"family": settings.get_ui_font_family(), "size": settings.get_ui_font_size()},
        "overlay_colors": {cid: settings.get_overlay_color(cid) for cid in _OVERLAY_IDS},
        "overlay_opacity": {gid: settings.get_overlay_opacity(gid) for gid in _OPACITY_IDS},
        "ruler_label_font_px": settings.get_ruler_label_font_px(),
        "distance_tick_font_px": settings.get_distance_tick_font_px(),
        "stack_badge_position": settings.get_stack_badge_position(),
        "favorite_star_style": settings.get_favorite_star_style(),
        "grid_blend": settings.get_grid_blend(),
        "grid_thickness": settings.get_grid_thickness(),
        "trigger_status_marker": settings.get_trigger_status_marker(),
        "trigger_status_colors": {sid: settings.get_trigger_status_color(sid) for sid in _TRIGGER_STATUS_IDS},
        "trigger_status_color_ok_rows": settings.get_trigger_status_color_ok_rows(),
        "trigger_status_color_sections": settings.get_trigger_status_color_sections(),
    }


def write_theme_file(path: Path | str, doc: dict) -> None:
    """Refuses a mods/subscribed/ path, as written or resolved, an
    unresolvable one, or config.yaml or a file kept beside it
    (settings_file.config_files()), and writes nothing. Otherwise writes
    through a temp file in the target directory and os.replace(), so an
    existing file is never truncated in place."""
    from descape import settings_file  # settings_file imports this module

    yaml_file_io.write_export(
        path, doc, what="a theme", blocked=ThemeWriteBlockedError, protected=settings_file.config_files()
    )


def _parse_colors(raw, known: Collection[str], what: str, plan: ImportPlan) -> dict[str, str] | None:
    if not isinstance(raw, dict):
        plan.problems.append(f"{what}: expected a mapping of id to '#rrggbb', got {type(raw).__name__}")
        return None
    colors: dict[str, str] = {}
    for key, value in raw.items():
        if key not in known:
            plan.problems.append(f"{what}: unknown id {_short(key)}")
            continue
        try:
            colors[key] = themes.normalize_hex(value)
        except ValueError:
            plan.problems.append(f"{what}.{key}: {_short(value)} is not a '#rrggbb' colour")
    return colors


def _parse_opacities(raw, plan: ImportPlan) -> None:
    # The setter's own checks (settings._valid_overlay_opacity()), one message per kind.
    if not isinstance(raw, dict):
        plan.problems.append(f"overlay_opacity: expected a mapping of id to percent, got {type(raw).__name__}")
        return
    lo, hi = settings.OVERLAY_OPACITY_MIN, settings.OVERLAY_OPACITY_MAX
    opacity: dict[str, int] = {}
    for key, value in raw.items():
        if key not in _OPACITY_IDS:
            plan.problems.append(f"overlay_opacity: unknown id {_short(key)}")
        elif not _is_int(value):
            plan.problems.append(f"overlay_opacity.{key}: expected a whole number, got {type(value).__name__}")
        elif not lo <= value <= hi:
            plan.problems.append(f"overlay_opacity.{key}: {_short(value)} is outside {lo}-{hi}")
        else:
            opacity[key] = value
    if opacity:
        plan.values["overlay_opacity"] = opacity


def _parse_theme(raw, plan: ImportPlan) -> None:
    if not isinstance(raw, dict):
        plan.problems.append(f"theme: expected a mapping, got {type(raw).__name__}; theme skipped")
        return
    for key in raw:
        if key not in ("preset", "colors"):
            plan.problems.append(f"theme: unknown key {_short(key)}")
    preset = raw.get("preset")
    if not isinstance(preset, str) or preset not in themes.THEME_CHOICES:
        plan.problems.append(f"theme.preset: unknown preset {_short(preset)}; theme skipped")
        return
    if preset == themes.SYSTEM_THEME and raw.get("colors"):
        plan.problems.append("theme.colors: ignored with the System theme")
        plan.values["theme"] = {"preset": preset, "colors": {}}
        return
    colors = _parse_colors(raw.get("colors", {}), themes.ROLE_IDS, "theme.colors", plan)
    plan.values["theme"] = {"preset": preset, "colors": colors or {}}


def _parse_ui_font(raw, plan: ImportPlan, installed_families: Collection[str] | None) -> None:
    if not isinstance(raw, dict):
        plan.problems.append(f"ui_font: expected a mapping, got {type(raw).__name__}")
        return
    for key in raw:
        if key not in ("family", "size"):
            plan.problems.append(f"ui_font: unknown key {_short(key)}")
    if "family" in raw:
        family = raw["family"]
        if not isinstance(family, str):
            plan.problems.append(f"ui_font.family: expected text, got {type(family).__name__}")
        else:
            plan.values["ui_font_family"] = family
            if family and installed_families is not None and family not in installed_families:
                plan.notes.append(f"UI font {_short(family)} is not installed here; the platform default is used until it is")
    if "size" in raw:
        size = raw["size"]
        lo, hi = settings.UI_FONT_SIZE_MIN, settings.UI_FONT_SIZE_MAX
        if size is None or (_is_int(size) and lo <= size <= hi):
            plan.values["ui_font_size"] = size
        elif _is_int(size):
            plan.problems.append(f"ui_font.size: {_short(size)} is outside {lo}-{hi}")
        else:
            plan.problems.append(f"ui_font.size: expected a whole number or null, got {type(size).__name__}")


def _parse_int(key: str, value, plan: ImportPlan) -> None:
    if not _is_int(value):
        plan.problems.append(f"{key}: expected a whole number, got {type(value).__name__}")
        return
    if key == "grid_thickness":
        if value not in grid_overlay.THICKNESS_STOPS:
            stops = ", ".join(str(s) for s in grid_overlay.THICKNESS_STOPS)
            plan.problems.append(f"grid_thickness: {_short(value)} is not one of {stops}")
            return
    else:
        lo, hi = _INT_RANGES[key]
        if not lo <= value <= hi:
            plan.problems.append(f"{key}: {_short(value)} is outside {lo}-{hi}")
            return
    plan.values[key] = value


def parse_theme_file(path: Path | str, installed_families: Collection[str] | None = None) -> ImportPlan:
    """Raises ThemeFileRefused for a file that can't be a theme file at all.
    `installed_families`, when given, turns an uninstalled font family into a
    note; the family is still applied."""
    root = yaml_file_io.read_root(Path(path), _FORMAT)
    plan = ImportPlan()
    for key, raw in root.items():
        if key in ("format", "version"):
            continue
        if key == "theme":
            _parse_theme(raw, plan)
        elif key == "ui_font":
            _parse_ui_font(raw, plan, installed_families)
        elif key == "overlay_colors":
            colors = _parse_colors(raw, _OVERLAY_IDS, "overlay_colors", plan)
            if colors:
                plan.values["overlay_colors"] = colors
        elif key == "overlay_opacity":
            _parse_opacities(raw, plan)
        elif key == "stack_badge_position":
            if isinstance(raw, str) and raw in _STACK_BADGE_IDS:
                plan.values[key] = raw
            else:
                plan.problems.append(f"stack_badge_position: {_short(raw)} is not one of {', '.join(_STACK_BADGE_IDS)}")
        elif key == "favorite_star_style":
            if isinstance(raw, str) and raw in _FAVORITE_STAR_IDS:
                plan.values[key] = raw
            else:
                plan.problems.append(f"favorite_star_style: {_short(raw)} is not one of {', '.join(_FAVORITE_STAR_IDS)}")
        elif key in ("ruler_label_font_px", "distance_tick_font_px", "grid_blend", "grid_thickness"):
            _parse_int(key, raw, plan)
        elif key == "trigger_status_colors":
            colors = _parse_colors(raw, _TRIGGER_STATUS_IDS, "trigger_status_colors", plan)
            if colors:
                plan.values[key] = colors
        elif key == "trigger_status_marker":
            if isinstance(raw, str) and raw in _TRIGGER_STATUS_MARKER_IDS:
                plan.values[key] = raw
            else:
                plan.problems.append(f"{key}: {_short(raw)} is not one of {', '.join(_TRIGGER_STATUS_MARKER_IDS)}")
        elif key in _TRIGGER_STATUS_TOGGLES:
            if isinstance(raw, bool):
                plan.values[key] = raw
            else:
                plan.problems.append(f"{key}: expected true or false, got {type(raw).__name__}")
        else:
            plan.problems.append(f"unknown key {_short(key)}")
    return plan


def describe_changes(values: dict) -> list[str]:
    """One line per setting the plan would actually change, against the
    current settings."""
    lines: list[str] = []
    theme = values.get("theme")
    if theme is not None:
        current_preset, current_colors = settings.get_theme(), settings.get_theme_colors()
        if theme["preset"] != current_preset:
            lines.append(f"Theme: {themes.theme_label(current_preset)} -> {themes.theme_label(theme['preset'])}")
        if theme["colors"] != current_colors:
            shown = ", ".join(f"{themes.role_label(r)} {h}" for r, h in theme["colors"].items()) or "none"
            lines.append(f"Chrome colour overrides: {shown}")
    if "ui_font_family" in values and values["ui_font_family"] != settings.get_ui_font_family():
        lines.append(f"UI font: {values['ui_font_family'] or 'platform default'}")
    if "ui_font_size" in values and values["ui_font_size"] != settings.get_ui_font_size():
        size = values["ui_font_size"]
        lines.append(f"UI font size: {f'{size} pt' if size is not None else 'platform default'}")
    for color_id, hex_str in values.get("overlay_colors", {}).items():
        current = settings.get_overlay_color(color_id)
        if hex_str != current:
            lines.append(f"Overlay colour {settings.get_overlay_color_label(color_id)}: {current} -> {hex_str}")
    for group_id, pct in values.get("overlay_opacity", {}).items():
        current = settings.get_overlay_opacity(group_id)
        if pct != current:
            lines.append(f"Overlay opacity {settings.get_overlay_opacity_label(group_id)}: {current}% -> {pct}%")
    getters = {
        "ruler_label_font_px": ("Ruler label size", settings.get_ruler_label_font_px, " px"),
        "distance_tick_font_px": ("Distance ticks label size", settings.get_distance_tick_font_px, " px"),
        "stack_badge_position": ("Stacked-unit badge position", settings.get_stack_badge_position, ""),
        "grid_blend": ("Grid line blend", settings.get_grid_blend, ""),
        "grid_thickness": ("Grid thickness", settings.get_grid_thickness, " px"),
    }
    for key, (label, getter, unit) in getters.items():
        if key in values and values[key] != getter():
            lines.append(f"{label}: {getter()}{unit} -> {values[key]}{unit}")
    star = values.get("favorite_star_style")
    if star is not None and star != settings.get_favorite_star_style():
        styles = dict(settings.FAVORITE_STAR_STYLES)
        lines.append(f"Favorite star: {styles[settings.get_favorite_star_style()]} -> {styles[star]}")
    marker = values.get("trigger_status_marker")
    if marker is not None and marker != settings.get_trigger_status_marker():
        labels = dict(settings.TRIGGER_STATUS_MARKERS)
        lines.append(f"Trigger status: {labels[settings.get_trigger_status_marker()]} -> {labels[marker]}")
    toggle_getters = {
        "trigger_status_color_ok_rows": settings.get_trigger_status_color_ok_rows,
        "trigger_status_color_sections": settings.get_trigger_status_color_sections,
    }
    for key, label in _TRIGGER_STATUS_TOGGLES.items():
        if key in values and values[key] != toggle_getters[key]():
            lines.append(f"{label}: {'on' if values[key] else 'off'}")
    for status_id, hex_str in values.get("trigger_status_colors", {}).items():
        current = settings.get_trigger_status_color(status_id)
        if hex_str != current:
            lines.append(f"Trigger status colour {settings.get_trigger_status_color_label(status_id)}: {current} -> {hex_str}")
    return lines


def format_import_summary(plan: ImportPlan) -> str:
    """The import dialog's body: what changes, then what was skipped and why."""
    changes = describe_changes(plan.values)
    parts = ["Will change:", *(f"  {line}" for line in changes)] if changes else ["Nothing in this file differs from the current settings."]
    if plan.problems:
        parts += ["", "Skipped (not applied):", *(f"  {p}" for p in plan.problems)]
    if plan.notes:
        parts += ["", "Notes:", *(f"  {n}" for n in plan.notes)]
    return "\n".join(parts)
