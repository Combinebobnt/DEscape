#!/usr/bin/env python3
"""Sheets of the drawn icon set on the faces Qt paints, and a measure of how well each icon's outline reads.

Every surface that carries an icon (the main toolbar, the menus, the trigger
panel's eyedropper and reorder buttons, the objectives header) is drawn per theme preset on the
face the running style paints there, in each icon mode that surface asks for:
a toolbar button at rest, hovered, checked, and checked and hovered; a menu row
plain and highlighted. The faces come from `ui_icons`' samplers, so the sheet
shows what the program paints and cannot drift from it.

`--edges out.csv` measures each icon's outline on each of those faces. The
outline is the union of the icon's opaque parts (`INK_SOFT` left out), traced
as connected contours and sampled every quarter pixel. A sample passes when,
within one pixel either side along the normal (stopping at the next part's
edge), some pixel of the icon as drawn reaches 3:1 against the face. A contour
passes at 90% of its samples. Results are reported per contour, never pooled,
since one lost edge is what makes an icon unreadable. Each row also counts the
failing samples on a part under one pixel across (`thin`: an arrow's tip), and
gives the face and its `ceiling`, the best contrast black or white reaches on
it: on a face near 4.5:1 an antialiased edge pixel cannot reach 3:1 unless the
lip covers most of it.

`--clashes` lists neighbouring rows in the window's menus whose icons' dominant
accents (most painted at 16 px) are the same accent or two that read alike, and
exits 1 if there are any. `--menus` draws each menu with neighbouring icon rows, whole,
per preset, into `OUT/menus/`.

Usage:
    python3 tools/icon_sheet.py [--out DIR] [--zoom N] [--presets ID ...] [--edges out.csv]
                                [--menus] [--clashes] [NAME ...]

Writes one `<preset>.png` per preset into `--out` (default `build/icon_sheet/`),
plus a `<preset>@<N>x.png` copy scaled without smoothing when `--zoom` is over 1.
The 1:1 sheet is the one that says whether an icon reads.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Contrast a sample must reach against its face, and the share of samples a contour needs.
EDGE_CONTRAST = 3.0
CONTOUR_PASS = 0.9
# Sample spacing along a contour and the reach either side of it, in device pixels.
SAMPLE_STEP = 0.25
REACH = 1.0
# Supersampling of the part mask that decides where the next part's edge is.
MASK_SCALE = 8
# A part under THIN device pixels across behind a sample is a sub-pixel feature, walked in THIN_STEP.
THIN = 1.0
THIN_STEP = 0.125
# Neighbouring menu icons are told apart by their dominant accent at MENU_SIZE: one holding more than
# DOMINANT_SHARE of the accent coverage (menu icons hold 0.54 or less, or 0.60 or more). Two accents
# under CONFUSABLE apart (CIE76) read as one: Tan and Amber are 19.8, Teal and Grey 25.3, the next 34.8.
MENU_SIZE = 16
DOMINANT_SHARE = 0.57
CONFUSABLE = 30.0
# Neighbours that keep one accent on purpose: a mirrored pair is one command in two directions,
# and Random Variant shares its tree with Next Variant.
MENU_SIBLINGS = frozenset(
    frozenset(pair)
    for pair in (
        ("rotate-ccw", "rotate-cw"),
        ("rotate-ccw-quarter", "rotate-cw-quarter"),
        ("rotate-group-ccw", "rotate-group-cw"),
        ("flip-horizontal", "flip-vertical"),
        ("variant-prev", "variant-next"),
        ("variant-next", "variant-random"),
    )
)

PAD = 4
LABEL_WIDTH = 150


@dataclass(frozen=True)
class Surface:
    name: str
    size: int
    names: tuple[str, ...]
    # (mode label, QIcon.Mode, QIcon.State, index into the sampled faces)
    modes: tuple[tuple[str, int, int, int], ...]


def surfaces() -> tuple[Surface, ...]:
    from PyQt5.QtGui import QIcon

    from descape import settings, ui_icons
    from descape.objectives_panel import PREVIEW_ICON

    toolbar = tuple(dict.fromkeys([ui_icons.TOOL_ICONS[t.tool_id] for t in settings.TOOLS] + list(ui_icons.WINDOW_ICONS.values())))
    menu = tuple(dict.fromkeys([*ui_icons.ACTION_ICONS.values(), ui_icons.CLEAR_RECENT_ICON, *ui_icons.SUBMENU_ICONS.values()]))
    normal, active, off, on = QIcon.Normal, QIcon.Active, QIcon.Off, QIcon.On
    return (
        Surface(
            "toolbar",
            24,
            toolbar,
            (("rest", normal, off, 0), ("hover", active, off, 1), ("checked", normal, on, 2), ("checked_hover", active, on, 3)),
        ),
        Surface("menu", 16, menu, (("plain", normal, off, 0), ("highlight", active, off, 1))),
        Surface("panel", 16, (ui_icons.TOOL_ICONS["eyedropper"],), (("rest", normal, off, 0), ("checked", normal, on, 2))),
        Surface("panel_button", 16, tuple(dict.fromkeys(ui_icons.PANEL_BUTTON_ICONS.values())), (("rest", normal, off, 0),)),
        Surface("header", 16, (PREVIEW_ICON,), (("plain", normal, off, 0),)),
    )


class Stand:
    """Parentless widgets of each kind an icon sits on, to sample their faces under the current theme."""

    def __init__(self) -> None:
        from PyQt5.QtWidgets import QMainWindow, QMenu, QToolButton, QTreeWidget

        self.window = QMainWindow()
        self.toolbar = self.window.addToolBar("Tools")
        self.toolbar.addAction("x")
        self.window.setCentralWidget(QTreeWidget())
        self.window.resize(200, 120)
        self.window.show()
        self.menu = QMenu()
        self.button = QToolButton()
        self.button.setCheckable(True)

    def faces(self, surface: str):
        from descape import ui_icons

        if surface == "toolbar":
            return ui_icons.toolbar_faces(self.toolbar)
        if surface == "menu":
            return ui_icons.menu_faces(self.menu)
        if surface in ("panel", "panel_button"):
            return ui_icons.tool_button_faces(self.button)
        return (ui_icons.header_face(self.window.centralWidget().header()),)

    def close(self) -> None:
        self.window.close()
        self.window.deleteLater()


_PROVIDERS = {
    "toolbar": "toolbar_icon",
    "menu": "menu_icon",
    "panel": "panel_tool_icon",
    "panel_button": "panel_tool_icon",
    "header": "header_icon",
}


def surface_icon(surface: str, name: str, faces):
    """The QIcon that surface installs for `name`."""
    from descape import ui_icons

    provider = getattr(ui_icons, _PROVIDERS[surface])
    return provider(name, faces[0]) if surface == "header" else provider(name, faces)


def composite(icon, size: int, mode: int, state: int, face):
    """The icon's pixmap for that mode and state, drawn over the face, at 1:1."""
    from PyQt5.QtCore import QSize
    from PyQt5.QtGui import QImage, QPainter

    image = QImage(size, size, QImage.Format_RGB32)
    image.fill(face)
    painter = QPainter(image)
    try:
        painter.drawPixmap(0, 0, icon.pixmap(QSize(size, size), mode, state))
    finally:
        painter.end()
    return image


def _luminance(image):
    import numpy as np

    width, height = image.width(), image.height()
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    pixels = np.frombuffer(bits, np.uint8).reshape(height, image.bytesPerLine())[:, : width * 4].reshape(height, width, 4)
    # Format_RGB32 is BGRA in memory on little-endian machines.
    rgb = pixels[..., 2::-1].astype(np.float64) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def _mask(path, size: int):
    import numpy as np
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QImage, QPainter

    side = size * MASK_SCALE
    image = QImage(side, side, QImage.Format_Alpha8)
    image.fill(0)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.scale(side / 24.0, side / 24.0)
        painter.fillPath(path, Qt.white)
    finally:
        painter.end()
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bits, np.uint8).reshape(side, image.bytesPerLine())[:, :side] >= 128


def _contour_samples(polygon):
    """Points every SAMPLE_STEP along a closed polygon, each with its edge's unit normal."""
    import numpy as np

    corners = np.array([(p.x(), p.y()) for p in polygon], dtype=np.float64)
    if len(corners) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    if not np.allclose(corners[0], corners[-1]):
        corners = np.vstack([corners, corners[:1]])
    points, normals = [], []
    for start, end in pairwise(corners):
        delta = end - start
        length = float(np.hypot(*delta))
        if length < 1e-9:
            continue
        count = max(1, int(length / SAMPLE_STEP))
        t = np.arange(count) / count
        points.append(start + t[:, None] * delta)
        normals.append(np.repeat([[-delta[1] / length, delta[0] / length]], count, axis=0))
    if not points:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.vstack(points), np.vstack(normals)


def _thin(points, normals, in_part):
    """Per sample, whether the part behind it is under THIN device pixels across along its normal:
    an arrow's tip or a hairline, too narrow for any pixel of it to show full colour."""
    import numpy as np

    probe = THIN_STEP / 2
    inward = np.where(in_part(points + probe * normals)[:, None], 1.0, -1.0)
    steps = np.arange(1, int(THIN / THIN_STEP) + 1) * THIN_STEP
    walk = points[:, None, :] + inward[:, :, None] * steps[None, :, None] * normals[:, None, :]
    return ~in_part(walk).all(axis=1)


def contour_scores(path, image, face_luminance: float, size: int) -> list[dict]:
    """Per connected contour of `path` (grid units): samples passing, failing samples on a feature under
    THIN px across, the total, and the contour's size in device pixels."""
    import numpy as np
    from PyQt5.QtGui import QTransform

    luminance = _luminance(image)
    mask = _mask(path, size)
    side = mask.shape[0]
    scale = size / 24.0
    steps = np.arange(1, int(REACH / SAMPLE_STEP) + 1) * SAMPLE_STEP

    def read(points):
        x, y = np.floor(points[..., 0]).astype(int), np.floor(points[..., 1]).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < size) & (y < size)
        values = np.where(inside, luminance[np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)], face_luminance)
        hi, lo = np.maximum(values, face_luminance), np.minimum(values, face_luminance)
        return np.where(inside, (hi + 0.05) / (lo + 0.05), 1.0)

    def in_part(points):
        x = np.floor(points[..., 0] * MASK_SCALE).astype(int)
        y = np.floor(points[..., 1] * MASK_SCALE).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < side) & (y < side)
        return inside & mask[np.clip(y, 0, side - 1), np.clip(x, 0, side - 1)]

    scores = []
    for polygon in path.toSubpathPolygons(QTransform.fromScale(scale, scale)):
        points, normals = _contour_samples(polygon)
        if not len(points):
            continue
        best = read(points)
        for sign in (1.0, -1.0):
            reach = points[:, None, :] + sign * steps[None, :, None] * normals[:, None, :]
            parts = in_part(reach)
            # Stop where the walk crosses into the next part, or out of this one.
            same = np.logical_and.accumulate(parts == parts[:, :1], axis=1)
            best = np.maximum(best, np.where(same, read(reach), 1.0).max(axis=1))
        failing = best < EDGE_CONTRAST
        bounds = polygon.boundingRect()
        scores.append(
            {
                "passing": int((~failing).sum()),
                "thin": int((failing & _thin(points, normals, in_part)).sum()),
                "samples": len(best),
                "width": round(bounds.width(), 2),
                "height": round(bounds.height(), 2),
            }
        )
    return scores


def measure(names, presets, out: Path) -> list[dict]:
    """Every contour of every icon on every surface face, written as CSV rows."""
    from PyQt5.QtWidgets import QApplication

    from descape import icon_art, themes
    from descape.viewer_dialogs import apply_theme

    app = QApplication.instance()
    rows = []
    for preset in presets:
        apply_theme(app, preset, {})
        QApplication.processEvents()
        stand = Stand()
        try:
            for surface in surfaces():
                faces = stand.faces(surface.name)
                for name in (n for n in surface.names if not names or n in names):
                    icon = surface_icon(surface.name, name, faces)
                    path = icon_art.structure_path(icon_art.ICON_SHAPES[name])
                    for label, mode, state, index in surface.modes:
                        face = faces[index]
                        image = composite(icon, surface.size, mode, state, face)
                        face_luminance = themes.relative_luminance(face.name())
                        ceiling = max(themes.contrast_ratio(face.name(), pole) for pole in ("#000000", "#ffffff"))
                        for number, score in enumerate(contour_scores(path, image, face_luminance, surface.size)):
                            percent = 100 * score["passing"] / score["samples"]
                            rows.append(
                                {
                                    "preset": preset,
                                    "surface": surface.name,
                                    "mode": label,
                                    "size": surface.size,
                                    "name": name,
                                    "contour": number,
                                    **score,
                                    "percent": round(percent, 1),
                                    "face": face.name(),
                                    "ceiling": round(ceiling, 2),
                                    "pass": percent >= 100 * CONTOUR_PASS,
                                }
                            )
        finally:
            stand.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["preset"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summary(rows) -> str:
    totals: dict[tuple[str, str], list[int]] = {}
    for row in rows:
        entry = totals.setdefault((row["surface"], row["mode"]), [0, 0])
        entry[0] += row["pass"]
        entry[1] += 1
    return "\n".join(f"{surface:8} {mode:14} {ok:5}/{total:<5} contours at the floor" for (surface, mode), (ok, total) in totals.items())


def render_sheet(preset: str, names, zoom: int, out: Path) -> Path:
    """One image for `preset`: a row per surface and mode, each icon at 1:1 on that face."""
    from PyQt5.QtCore import QSize, Qt
    from PyQt5.QtGui import QColor, QImage, QPainter, QPalette
    from PyQt5.QtWidgets import QApplication

    from descape import themes
    from descape.viewer_dialogs import apply_theme

    app = QApplication.instance()
    apply_theme(app, preset, {})
    QApplication.processEvents()
    stand = Stand()
    try:
        rows = []
        for surface in surfaces():
            faces = stand.faces(surface.name)
            chosen = [n for n in surface.names if not names or n in names]
            if not chosen:
                continue
            icons = [surface_icon(surface.name, n, faces) for n in chosen]
            for label, mode, state, index in surface.modes:
                rows.append((f"{surface.name} {label}", surface.size, faces[index], icons, mode, state))
        cell = 24 + PAD
        width = LABEL_WIDTH + cell * max((len(r[3]) for r in rows), default=1) + PAD
        title = 20
        sheet = QImage(width, title + len(rows) * (cell + PAD), QImage.Format_RGB32)
        palette = app.palette()
        sheet.fill(palette.color(QPalette.Window))
        painter = QPainter(sheet)
        try:
            painter.setPen(palette.color(QPalette.WindowText))
            painter.drawText(PAD, 15, f"{themes.preset_label(preset)} ({preset})")
            for number, (label, size, face, icons, mode, state) in enumerate(rows):
                y = title + number * (cell + PAD)
                painter.setPen(palette.color(QPalette.WindowText))
                painter.drawText(PAD, y + cell // 2 + 5, label)
                painter.fillRect(LABEL_WIDTH, y, cell * len(icons) + PAD, cell, QColor(face))
                for column, icon in enumerate(icons):
                    offset = (cell - size) // 2
                    x = LABEL_WIDTH + PAD // 2 + column * cell + offset
                    painter.drawPixmap(x, y + offset, icon.pixmap(QSize(size, size), mode, state))
        finally:
            painter.end()
    finally:
        stand.close()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{preset}.png"
    if not sheet.save(str(target)):
        raise OSError(f"could not write {target}")
    if zoom > 1:
        zoomed = sheet.scaled(sheet.width() * zoom, sheet.height() * zoom, Qt.IgnoreAspectRatio, Qt.FastTransformation)
        zoomed.save(str(out / f"{preset}@{zoom}x.png"))
    return target


def _lab(colour) -> tuple[float, float, float]:
    """CIELAB (D65) of an sRGB QColor."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in colour.getRgbF()[:3]]
    x = (0.4124 * linear[0] + 0.3576 * linear[1] + 0.1805 * linear[2]) / 0.95047
    y = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    z = (0.0193 * linear[0] + 0.1192 * linear[1] + 0.9505 * linear[2]) / 1.08883
    fx, fy, fz = (t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z))
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def accent_distance(a, b) -> float:
    """CIE76 delta E between two colours."""
    return math.dist(_lab(a), _lab(b))


def accent_coverage(name: str, size: int = MENU_SIZE) -> dict[int, float]:
    """Accent rgb -> pixels of that accent in the icon drawn flat at `size`, weighted by coverage, later parts on top."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QColor, QImage, QPainter

    from descape import icon_art

    flat = tuple((kind.removeprefix("lit-"), paint, points) for kind, paint, points in icon_art.ICON_SHAPES[name])
    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.scale(size / icon_art.GRID, size / icon_art.GRID)
        icon_art._draw(painter, flat, QColor(Qt.black), {})
    finally:
        painter.end()
    accents = [accent.getRgb()[:3] for accent in icon_art.ACCENTS]
    coverage: dict[int, float] = {}
    for y in range(size):
        for x in range(size):
            pixel = image.pixelColor(x, y)
            rgb = pixel.getRgb()[:3]
            # An edge over transparency keeps its accent's rgb within rounding; one blended into ink does not count.
            match = next((a for a in accents if max(abs(c - d) for c, d in zip(a, rgb, strict=True)) <= 3), None)
            if match is not None and pixel.alpha():
                key = QColor(*match).rgb()
                coverage[key] = coverage.get(key, 0.0) + pixel.alphaF()
    return coverage


def dominant_accent(name: str):
    """The accent holding more than DOMINANT_SHARE of the icon's accent coverage at menu size, else None:
    an icon of several equal colours has no one colour to be mistaken by."""
    from PyQt5.QtGui import QColor

    coverage = accent_coverage(name)
    if not coverage:
        return None
    top = max(coverage, key=coverage.get)
    return QColor(top) if coverage[top] > DOMINANT_SHARE * sum(coverage.values()) else None


def action_key(action) -> int:
    """The QAction's C++ address: a submenu's menuAction() gets a fresh Python wrapper per call, so id() differs."""
    from PyQt5 import sip

    return sip.unwrapinstance(action)


def menu_icon_names(window) -> dict[int, str]:
    """action_key(action) -> the icon name `ui_icons` installs on it, for every menu row that has one."""
    from PyQt5.QtWidgets import QMenu

    from descape import ui_icons

    names = {action_key(window._keybind_actions[action_id]): name for action_id, name in ui_icons.ACTION_ICONS.items()}
    if window.clear_recent_action is not None:
        names[action_key(window.clear_recent_action)] = ui_icons.CLEAR_RECENT_ICON
    for object_name, name in ui_icons.SUBMENU_ICONS.items():
        names[action_key(window.findChild(QMenu, object_name).menuAction())] = name
    return names


def window_menus(window) -> list[tuple[str, object]]:
    """(path, menu) for every menu bar menu, its submenus and the Filters popup, each populated as on opening."""
    found = []
    pending = [(top.text().replace("&", ""), top.menu()) for top in window.menuBar().actions() if top.menu() is not None]
    pending.append(("Filters", window.filters_button.menu()))
    while pending:
        path, menu = pending.pop(0)
        menu.aboutToShow.emit()
        found.append((path, menu))
        pending += [
            (f"{path} > {action.text().replace('&', '')}", action.menu())
            for action in menu.actions()
            if action.menu() is not None
        ]
    return found


def menu_runs(window) -> list[tuple[str, list[str]]]:
    """(menu path, icon names) for each run of neighbouring icon rows. A separator keeps a run
    going, since the rows still sit together; a row with no icon ends it."""
    names = menu_icon_names(window)
    runs = []
    for path, menu in window_menus(window):
        run: list[str] = []
        for action in menu.actions():
            if action.isSeparator() or not action.isVisible():
                continue
            name = names.get(action_key(action))
            if name is None:
                if len(run) > 1:
                    runs.append((path, run))
                run = []
            else:
                run.append(name)
        if len(run) > 1:
            runs.append((path, run))
    return runs


def menu_clashes(window) -> list[str]:
    """Neighbouring menu rows whose dominant accents read as one colour, a sibling pair or the same icon aside."""
    clashes = []
    for path, run in menu_runs(window):
        for above, below in pairwise(run):
            if above == below or frozenset((above, below)) in MENU_SIBLINGS:
                continue
            first, second = dominant_accent(above), dominant_accent(below)
            if first is not None and second is not None and accent_distance(first, second) < CONFUSABLE:
                clashes.append(f"{path}: {above} ({first.name()}) above {below} ({second.name()})")
    return clashes


@contextmanager
def viewer_window():
    """A ViewerWindow with no document, closed without its save prompt."""
    from descape.viewer import ViewerWindow

    window = ViewerWindow()
    try:
        yield window
    finally:
        window._macro_recorder.stop()
        window.edit_history.mark_saved()
        window.close()
        window.deleteLater()


def render_menus(preset: str, out: Path) -> list[Path]:
    """Each window menu with neighbouring icon rows, drawn as a sheet under `preset`: every row in
    order, each icon in its Normal mode on the sampled menu face, at 1:1. One PNG per menu."""
    from PyQt5.QtCore import QSize, Qt
    from PyQt5.QtGui import QFontMetrics, QIcon, QImage, QPainter, QPalette
    from PyQt5.QtWidgets import QApplication

    from descape import ui_icons
    from descape.viewer_dialogs import apply_theme

    app = QApplication.instance()
    apply_theme(app, preset, {})
    QApplication.processEvents()
    written = []
    with viewer_window() as window:
        names = menu_icon_names(window)
        with_icons = {path for path, _ in menu_runs(window)}
        face = ui_icons.window_menu_faces(window)[0]
        palette = app.palette()
        metrics = QFontMetrics(app.font())
        row = max(MENU_SIZE + PAD, metrics.height() + 2)
        out.mkdir(parents=True, exist_ok=True)
        for path, menu in window_menus(window):
            if path not in with_icons:
                continue
            actions = [a for a in menu.actions() if a.isVisible()]
            labels = [a.text().replace("&", "") for a in actions]
            width = 2 * PAD + MENU_SIZE + PAD + max(metrics.horizontalAdvance(t) for t in labels)
            sheet = QImage(width, PAD + row * len(actions) + PAD, QImage.Format_RGB32)
            sheet.fill(face)
            painter = QPainter(sheet)
            try:
                for number, (action, label) in enumerate(zip(actions, labels, strict=True)):
                    y = PAD + number * row
                    painter.setPen(palette.color(QPalette.Text))
                    if action.isSeparator():
                        painter.drawLine(PAD, y + row // 2, width - PAD, y + row // 2)
                        continue
                    name = names.get(action_key(action))
                    if name is not None:
                        icon = ui_icons.menu_icon(name, ui_icons.window_menu_faces(window))
                        pixmap = icon.pixmap(QSize(MENU_SIZE, MENU_SIZE), QIcon.Normal, QIcon.Off)
                        painter.drawPixmap(PAD, y + (row - MENU_SIZE) // 2, pixmap)
                    text_x = 2 * PAD + MENU_SIZE
                    painter.drawText(text_x, y, width - text_x, row, Qt.AlignVCenter | Qt.AlignLeft, label)
            finally:
                painter.end()
            target = out / f"{preset}-{path.replace(' > ', '-').replace(' ', '_')}.png"
            if not sheet.save(str(target)):
                raise OSError(f"could not write {target}")
            written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="icons to show (default: every icon a surface installs)")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "icon_sheet")
    parser.add_argument("--zoom", type=int, default=1, help="integer upscale factor for an extra copy of each sheet")
    parser.add_argument("--presets", nargs="+", help="theme preset ids (default: every preset)")
    parser.add_argument("--edges", type=Path, help="measure every contour and write the rows to this CSV")
    parser.add_argument("--no-sheets", action="store_true", help="skip the sheets, for an --edges run alone")
    parser.add_argument("--menus", action="store_true", help="also draw each menu with neighbouring icons, per preset, into OUT/menus")
    parser.add_argument("--clashes", action="store_true", help="list neighbouring menu icons whose dominant accents read alike")
    args = parser.parse_args(argv)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from descape import icon_art, themes
    from testkit.settings_isolation import isolate_settings

    isolate_settings(Path(tempfile.mkdtemp(prefix="icon_sheet_")))
    app = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841
    unknown = [n for n in args.names if n not in icon_art.ICON_SHAPES]
    if unknown:
        parser.error(f"no such icon: {', '.join(unknown)}")
    presets = args.presets or list(themes.PRESETS)
    bad = [p for p in presets if p not in themes.PRESETS]
    if bad:
        parser.error(f"no such preset: {', '.join(bad)}")
    if args.zoom < 1:
        parser.error("--zoom must be 1 or more")
    if not args.no_sheets:
        for preset in presets:
            print(f"Wrote {render_sheet(preset, set(args.names), args.zoom, args.out)}")
    if args.edges:
        rows = measure(set(args.names), presets, args.edges)
        print(summary(rows))
        print(f"Wrote {args.edges} ({len(rows)} contours)")
    if args.menus:
        for preset in presets:
            for target in render_menus(preset, args.out / "menus"):
                print(f"Wrote {target}")
    if args.clashes:
        with viewer_window() as window:
            clashes = menu_clashes(window)
        print("\n".join(clashes) or "No neighbouring menu icons share an accent.")
        return 1 if clashes else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
