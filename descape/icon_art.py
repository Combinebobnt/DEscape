"""The drawn icon set: every toolbar and menu icon as data on a 24x24 grid, plus one painter.

Each icon is a tuple of primitives, scaled to whatever size is asked for, so the
set ships no image files and follows the theme. A `Role.INK` part takes the
palette's `ButtonText`, the colour tool buttons and menus draw their text in.

The accents are named hues rather than fixed colours. No single mid-tone clears
3:1 on both the Wood presets' window (relative luminance about 0.39) and the
dark presets' (0.06 or less), so `adapted_accent()` blends each one toward black
or white until it clears 3:1 on the backdrops it is drawn over, in the same 5%
steps `themes.legible()` takes.

That adapted accent is the base of a shaded face: every accent fill, and every
accent line 3 wide or more, is lit along x+y from a highlight near its upper left
to a darker foot (`_lit_brush()`). A tool icon's accents are more saturated first.
Behind the art, a lip in a colour the caller resolves against the face Qt paints
rings the accents' merged silhouette. At 16 px that lip is over a pixel wide,
so a gap between an accent and its ink that carries the drawing is drawn two
pixels wide to stay open. Ink and soft ink stay flat.

Antialiasing is on here, unlike the map renderers: an icon is chrome, and a
24 px glyph with hard edges reads as broken.

A new or changed icon is checked with `tools/icon_sheet.py --edges`, which
measures every outline on every face it is shown on, and a menu icon with
`--clashes`, which flags a neighbouring row whose main colour reads the same.
"""

from __future__ import annotations

import colorsys
import math
from enum import Enum, auto
from functools import cache

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt5.QtWidgets import QApplication

from descape import themes

GRID = 24.0
# Alpha of `Role.INK_SOFT`, out of 255.
SOFT_ALPHA = 102
# The contrast an accent must reach on every backdrop it is drawn over.
ACCENT_CONTRAST = 3.0
# The ink's floor: Wood's own ButtonText is only 5.4:1, which left the outlines soft (user, 2026-10-17).
INK_CONTRAST = 8.0
# The lit face: the base at 0, a highlight LIGHT_MIX of the way to white at LIGHT_STOP,
# the base again at BASE_STOP, then darker(SHADE_DARKER) at the foot.
LIGHT_STOP = 0.23
LIGHT_MIX = 0.68
BASE_STOP = 0.52
SHADE_DARKER = 185
# The lip's pen in grid units: RIM on the toolbar, RIM_MENU at menu size. It is always opaque:
# daubED's tempered lip left lit accent edges under 3:1 on the light presets.
RIM = 1.8
RIM_MENU = 2.3
# Share of an accent's remaining HSL saturation a tool icon adds.
TOOL_SATURATION = 0.6


class Role(Enum):
    INK = auto()
    INK_SOFT = auto()


TAN = QColor("#a97b4c")
BLUE = QColor("#4687c8")
GREEN = QColor("#3c954a")
RED = QColor("#dc594d")
VIOLET = QColor("#a669d2")
TEAL = QColor("#3c8f97")
AMBER = QColor("#9e8028")
GREY = QColor("#848484")
PINK = QColor("#c66394")

# Every literal colour the artwork may use; a test refuses any other.
ACCENTS = (TAN, BLUE, GREEN, RED, VIOLET, TEAL, AMBER, GREY, PINK)

# (kind, paint, points), paint a Role or one of ACCENTS:
#   "poly" (x1, y1, x2, y2, ...), "rect" (x, y, w, h), "ellipse" (x, y, w, h),
#   "ring" (x, y, w, h, width) unfilled, "line" (x1, y1, x2, y2, width) round-capped.
Shape = tuple[str, "Role | QColor", tuple[float, ...]]


def ink_colour() -> QColor:
    """The palette's ButtonText, deepened to INK_CONTRAST where it is weaker (the mid-tone Wood presets)."""
    app = QApplication.instance()
    if app is None:
        return QColor(Qt.black)
    palette = app.palette()
    return adapted_colour(QColor(palette.color(QPalette.ButtonText)), backdrops_of(palette), INK_CONTRAST)


def backdrops_of(palette: QPalette) -> tuple[QColor, ...]:
    """What an icon sits on: the toolbar's Window, Button behind a checked tool, and the menu panel."""
    # Fusion paints a QMenu panel in Base.lighter(108), measured on a shown menu (PyQt 5.15, offscreen).
    menu = QColor(palette.color(QPalette.Base)).lighter(108)
    return (QColor(palette.color(QPalette.Window)), QColor(palette.color(QPalette.Button)), menu)


def backdrop_colours() -> tuple[QColor, ...]:
    app = QApplication.instance()
    if app is None:
        return ()
    return backdrops_of(app.palette())


def adapted_colour(colour: QColor, backdrops: tuple[QColor, ...], floor: float) -> QColor:
    """`colour` unchanged when it clears `floor` on every backdrop, else the first 5% blend
    toward black or white (whichever contrasts more with them) that does, or that pole."""
    if not backdrops:
        return QColor(colour)
    hexes = [b.name() for b in backdrops]

    def worst(candidate: str) -> float:
        return min(themes.contrast_ratio(candidate, b) for b in hexes)

    if worst(colour.name()) >= floor:
        return QColor(colour)
    pole = max(("#000000", "#ffffff"), key=worst)
    for step in range(1, 20):
        shade = themes.blend(colour.name(), pole, step / 20)
        if worst(shade) >= floor:
            return QColor(shade)
    return QColor(pole)


def adapted_accent(accent: QColor, backdrops: tuple[QColor, ...]) -> QColor:
    return adapted_colour(accent, backdrops, ACCENT_CONTRAST)


def _resolve(paint: Role | QColor, ink: QColor, accents: dict[int, QColor]) -> QColor:
    if paint is Role.INK:
        return QColor(ink)
    if paint is Role.INK_SOFT:
        soft = QColor(ink)
        soft.setAlpha(SOFT_ALPHA)
        return soft
    return QColor(accents.get(paint.rgb(), paint))


def _tool_accent(colour: QColor) -> QColor:
    """A tool's accent: TOOL_SATURATION of the remaining HSL saturation added, hue and lightness kept."""
    hue, light, saturation = colorsys.rgb_to_hls(*colour.getRgbF()[:3])
    return QColor.fromRgbF(*colorsys.hls_to_rgb(hue, light, saturation + TOOL_SATURATION * (1 - saturation)))


def _lit_brush(colour: QColor, kind: str, points: tuple[float, ...]) -> QBrush:
    """The face shaded along x+y across its own extent: a highlight near the upper left, a darker foot."""
    # Projected onto the light axis: a diagonal handle is much thinner across than its bounding box.
    if kind == "poly":
        stops = [x + y for x, y in zip(points[::2], points[1::2], strict=True)]
        start, end = min(stops), max(stops)
    elif kind == "line":
        x1, y1, x2, y2, width = points
        cap = width / math.sqrt(2)
        start, end = min(x1 + y1, x2 + y2) - cap, max(x1 + y1, x2 + y2) + cap
    else:
        x, y, w, h = points[:4]
        centre = x + y + (w + h) / 2
        span = math.hypot(w, h) if kind in ("ellipse", "ring") else w + h
        start, end = centre - span / 2, centre + span / 2
    light = QColor(*(round(c + (255 - c) * LIGHT_MIX) for c in colour.getRgb()[:3]), colour.alpha())
    gradient = QLinearGradient(start / 2, start / 2, end / 2, end / 2)
    gradient.setColorAt(0, colour)
    gradient.setColorAt(LIGHT_STOP, light)
    gradient.setColorAt(BASE_STOP, colour)
    gradient.setColorAt(1, colour.darker(SHADE_DARKER))
    return QBrush(gradient)


def _draw(painter: QPainter, shapes: tuple[Shape, ...], ink: QColor, accents: dict[int, QColor]) -> None:
    for primitive, paint, points in shapes:
        colour = _resolve(paint, ink, accents)
        lit = primitive.startswith("lit-")
        kind = primitive.removeprefix("lit-")
        if kind in ("line", "ring"):
            *geometry, width = points
            pen = QPen(_lit_brush(colour, kind, points) if lit else QBrush(colour), width)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            if kind == "line":
                x1, y1, x2, y2 = geometry
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            else:
                painter.drawEllipse(QRectF(*geometry))
            continue
        painter.setPen(Qt.NoPen)
        painter.setBrush(_lit_brush(colour, kind, points) if lit else QBrush(colour))
        if kind == "rect":
            painter.drawRect(QRectF(*points))
        elif kind == "ellipse":
            painter.drawEllipse(QRectF(*points))
        elif kind == "poly":
            painter.drawPolygon(QPolygonF([QPointF(points[i], points[i + 1]) for i in range(0, len(points), 2)]))
        else:
            raise ValueError(
                f"{kind!r} is not a known icon primitive; use one of 'poly', 'rect', 'ellipse', 'ring' or 'line'"
            )


def part_path(kind: str, points: tuple[float, ...]) -> QPainterPath:
    """One primitive's filled area on the grid; a line or ring is widened to its round-capped pen."""
    kind = kind.removeprefix("lit-")
    path = QPainterPath()
    if kind == "poly":
        path.addPolygon(QPolygonF([QPointF(x, y) for x, y in zip(points[::2], points[1::2], strict=True)]))
        path.closeSubpath()
    elif kind == "rect":
        path.addRect(QRectF(*points))
    elif kind == "ellipse":
        path.addEllipse(QRectF(*points))
    else:
        *geometry, width = points
        if kind == "ring":
            path.addEllipse(QRectF(*geometry))
        else:
            path.moveTo(geometry[0], geometry[1])
            path.lineTo(geometry[2], geometry[3])
        stroker = QPainterPathStroker()
        stroker.setWidth(width)
        stroker.setCapStyle(Qt.RoundCap)
        stroker.setJoinStyle(Qt.RoundJoin)
        path = stroker.createStroke(path)
    return path


def structure_path(shapes: tuple[Shape, ...]) -> QPainterPath:
    """The union of every opaque part, `INK_SOFT` left out: the outline an icon is read by."""
    outline = QPainterPath()
    for kind, paint, points in shapes:
        if paint is not Role.INK_SOFT:
            outline = outline.united(part_path(kind, points))
    return outline


def colour_silhouette(shapes: tuple[Shape, ...]) -> QPainterPath:
    """The accent parts merged before stroking, so touching faces get no seam in their lip."""
    outline = QPainterPath()
    for kind, paint, points in shapes:
        if not isinstance(paint, Role):
            outline = outline.united(part_path(kind, points))
    return outline


@cache
def _named_silhouette(name: str) -> QPainterPath:
    # One grid-space path serves every colour, mode and size.
    return colour_silhouette(ICON_SHAPES[name])


def paint_shapes(
    shapes: tuple[Shape, ...],
    size: int,
    ink: QColor,
    dpr: float = 1.0,
    backdrops: tuple[QColor, ...] = (),
    *,
    rim: QColor | None = None,
    menu: bool = False,
    tool: bool = False,
    outline: QPainterPath | None = None,
    lip=None,
) -> QPixmap:
    """`shapes` from the 24x24 grid on a transparent `size` px pixmap, accents adapted to `backdrops`.

    `rim` paints a lip of that colour around the accent silhouette, behind the art, `RIM_MENU` wide
    when `menu`, else `RIM`. `tool` saturates the accents first. `outline` and `lip`
    (width -> lip path) are a named icon's cached geometry."""
    accents = {
        accent.rgb(): adapted_accent(_tool_accent(accent) if tool and accent != GREY else accent, backdrops)
        for accent in ACCENTS
    }
    pixmap = QPixmap(round(size * dpr), round(size * dpr))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    # Qt already scales a painter by its pixmap's devicePixelRatio; scaling by it again clips a 2x icon.
    painter.scale(size / GRID, size / GRID)
    try:
        if rim is not None:
            if outline is None:
                outline = colour_silhouette(shapes)
            if not outline.isEmpty():
                width = _lip_width(round(size * dpr), menu)
                painter.fillPath(lip(width) if lip is not None else lip_path(outline, width), rim)
        _draw(painter, shapes, ink, accents)
    finally:
        painter.end()
    return pixmap


def lip_path(outline: QPainterPath, width: float) -> QPainterPath:
    """The lip around `outline`: a round-joined stroke `width` wide, half of it outside."""
    stroker = QPainterPathStroker()
    stroker.setWidth(width)
    stroker.setCapStyle(Qt.RoundCap)
    stroker.setJoinStyle(Qt.RoundJoin)
    return stroker.createStroke(outline)


@cache
def _named_lip(name: str, width: float) -> QPainterPath:
    return lip_path(_named_silhouette(name), width)


def _lip_width(physical: int, menu: bool) -> float:
    # Under a grid unit per pixel at 16 px, a thinner lip falls between pixel centres. An accent
    # at the grid's edge keeps the full width; the pixmap clips that side.
    return max(RIM, (RIM_MENU if menu else RIM) * GRID / physical)


def paint_icon(
    name: str,
    size: int,
    ink: QColor,
    dpr: float = 1.0,
    backdrops: tuple[QColor, ...] = (),
    *,
    rim: QColor | None = None,
    menu: bool = False,
) -> QPixmap:
    """The named icon; a `tool-*` one with saturated accents."""
    try:
        shapes = ICON_SHAPES[name]
    except KeyError:
        raise KeyError(f"{name!r} has no artwork in icon_art.ICON_SHAPES") from None
    tool = name.startswith("tool-")
    return paint_shapes(
        shapes,
        size,
        ink,
        dpr,
        backdrops,
        rim=rim,
        menu=menu,
        tool=tool,
        outline=_named_silhouette(name) if rim is not None else None,
        lip=(lambda width: _named_lip(name, width)) if rim is not None else None,
    )


# The rotate arcs: half-annuli with an ink head, the CCW one the CW one mirrored.
_ARC_CW = (
    3.14, 14.56, 3.31, 10.67, 5.11, 7.21, 8.2, 4.84, 12, 4, 15.8, 4.84, 18.89, 7.21, 20.69, 10.67,
    17.8, 11.45, 16.6, 9.14, 14.54, 7.56, 12, 7, 9.46, 7.56, 7.4, 9.14, 6.2, 11.45, 6.09, 14.04,
)
_HEAD_CW = (20.41, 15.41, 22.72, 10.13, 15.77, 11.99)
_ARC_CCW = (
    20.86, 14.56, 20.69, 10.67, 18.89, 7.21, 15.8, 4.84, 12, 4, 8.2, 4.84, 5.11, 7.21, 3.31, 10.67,
    6.2, 11.45, 7.4, 9.14, 9.46, 7.56, 12, 7, 14.54, 7.56, 16.6, 9.14, 17.8, 11.45, 17.91, 14.04,
)
_HEAD_CCW = (3.59, 15.41, 1.28, 10.13, 8.23, 11.99)
_UNDO_ARC = (
    3.5, 13.5, 4.64, 9.25, 7.75, 6.14, 12, 5, 16.25, 6.14, 19.36, 9.25, 20.5, 13.5, 17.5, 13.5,
    16.76, 10.75, 14.75, 8.74, 12, 8, 9.25, 8.74, 7.24, 10.75, 6.5, 13.5,
)
_PAGE = (4.5, 1.5, 13.5, 1.5, 19.5, 7.5, 19.5, 22.5, 4.5, 22.5)
_PAGE_FOLD = (13.5, 1.5, 19.5, 7.5, 13.5, 7.5)
_BOOKMARK = (3, 2, 13, 2, 13, 21, 8, 16.5, 3, 21)
# The dashed selection frame shared by Deselect and Scatter, one 16 px pixel wide on pixel edges.
_FRAME_DASHES = (
    (1.5, 1.5, 4.5, 1.5), (9, 1.5, 6, 1.5), (18, 1.5, 4.5, 1.5),
    (1.5, 21, 4.5, 1.5), (9, 21, 6, 1.5), (18, 21, 4.5, 1.5),
    (1.5, 1.5, 1.5, 4.5), (1.5, 9, 1.5, 6), (1.5, 18, 1.5, 4.5),
    (21, 1.5, 1.5, 4.5), (21, 9, 1.5, 6), (21, 18, 1.5, 4.5),
)
_EYE = (2, 12, 7, 6.5, 12, 5, 17, 6.5, 22, 12, 17, 17.5, 12, 19, 7, 17.5)
_TREE = (("ellipse", GREEN, (4, 1, 12, 11)), ("rect", TAN, (8.5, 11, 3, 6)))


def _frame(paint: Role) -> tuple[Shape, ...]:
    return tuple(("rect", paint, dash) for dash in _FRAME_DASHES)


def _figure(paint: Role | QColor, x: float, y: float, scale: float = 1.0, neck: float | None = None) -> tuple[Shape, ...]:
    """A person: head over a trapezoid body, its top-left at (x, y), 10 x 18 at scale 1.

    `neck` is the gap under the head in grid units, 1.5 * scale by default; a 16 px menu
    figure keeps it at 1.5, a whole pixel, so the menu lip cannot fill it."""
    s = scale
    top = y + 6 * s + (1.5 * s if neck is None else neck)
    bottom = top + 10.5 * s
    return (
        ("ellipse", paint, (x + 2 * s, y, 6 * s, 6 * s)),
        ("poly", paint, (x, bottom, x + 1.5 * s, top, x + 8.5 * s, top, x + 10 * s, bottom)),
    )


ICON_SHAPES: dict[str, tuple[Shape, ...]] = {
    # --- tools: settings.TOOLS order, shown icon-only on the toolbar ---
    # A hand, the wrist cuffed in ink.
    "tool-pan": (
        ("line", TAN, (8, 12, 8, 5.5, 3.0)),
        ("line", TAN, (11.5, 11, 11.5, 3.5, 3.0)),
        ("line", TAN, (15, 11, 15, 4.5, 3.0)),
        ("line", TAN, (18.5, 12.5, 18.5, 7, 3.0)),
        ("line", TAN, (7, 15.5, 3.8, 11.8, 3.2)),
        ("poly", TAN, (6.4, 11, 20.1, 11, 20.1, 15, 17, 20.5, 9, 20.5, 6.4, 16)),
        ("rect", Role.INK, (8.5, 20, 9, 2.8)),
    ),
    # A brush over a terrain tile.
    "tool-draw": (
        ("poly", GREEN, (12, 13, 21.5, 17.5, 12, 22, 2.5, 17.5)),
        ("line", TAN, (20.5, 2, 14, 8.5, 3.0)),
        ("line", GREY, (14, 8.5, 12, 10.5, 4.2)),
        ("poly", Role.INK, (13.2, 11.3, 11.2, 9.3, 8, 15)),
    ),
    # A spray can, its nozzle puffing a cloud of terrain dots.
    "tool-spray": (
        ("rect", GREY, (12, 9, 9, 13)),
        ("ellipse", GREY, (12, 6.5, 9, 5)),
        ("rect", GREEN, (12, 13.5, 9, 3.5)),
        ("rect", Role.INK, (15, 3.5, 3.5, 4)),
        ("rect", Role.INK, (12.5, 4.2, 3, 1.8)),
        ("ellipse", GREEN, (1.5, 1.5, 2.6, 2.6)),
        ("ellipse", GREEN, (6.5, 2.5, 2.6, 2.6)),
        ("ellipse", GREEN, (2.5, 6.5, 2.6, 2.6)),
        ("ellipse", GREEN, (7.5, 7, 2.2, 2.2)),
        ("ellipse", GREEN, (2, 11.5, 2.2, 2.2)),
        ("ellipse", GREEN, (6, 11, 2, 2)),
    ),
    # A paint bucket, painted back to front so the paint runs out of it.
    "tool-fill": (
        ("ellipse", GREEN, (3, 18.3, 18, 4.4)),
        ("poly", GREEN, (15, 5.5, 17.5, 5.5, 18.6, 12.5, 16.1, 12.5)),
        ("ellipse", GREEN, (15.6, 11, 3.6, 4.6)),
        ("line", Role.INK, (4.5, 5.5, 10, 1.2, 1.5)),
        ("line", Role.INK, (10, 1.2, 15.5, 5.5, 1.5)),
        ("ellipse", GREY, (3.6, 2.8, 12.8, 3.2)),
        ("poly", BLUE, (4, 4.4, 16, 4.4, 14, 17.5, 6, 17.5)),
        ("ellipse", GREEN, (5, 3.4, 10, 2.0)),
    ),
    # A hill with an arrow up.
    "tool-elevation": (
        ("poly", GREEN, (2, 21, 8, 13, 12, 16, 16.5, 9.5, 22, 21)),
        ("line", Role.INK, (6, 10.5, 6, 4, 2.2)),
        ("poly", Role.INK, (6, 1.5, 9.8, 6, 2.2, 6)),
    ),
    # A flat-topped hill cut by a level line.
    "tool-set_level": (
        ("poly", GREEN, (2, 21, 7.5, 12, 16.5, 12, 22, 21)),
        ("line", Role.INK, (4.5, 12, 19.5, 12, 1.8)),
        ("poly", AMBER, (1, 8.5, 5, 12, 1, 15.5)),
        ("poly", AMBER, (23, 8.5, 19, 12, 23, 15.5)),
    ),
    # A polyline: two ends and a bend.
    "tool-draw_line": (
        ("line", Role.INK, (4.5, 19, 11, 6, 1.8)),
        ("line", Role.INK, (11, 6, 19.5, 12.5, 1.8)),
        ("ellipse", BLUE, (2, 16.5, 5, 5)),
        ("ellipse", BLUE, (17, 10, 5, 5)),
        ("ellipse", RED, (8.5, 3.5, 5, 5)),
    ),
    # A rectangle of terrain with its drag handle.
    "tool-draw_rect": (
        ("rect", GREEN, (4.5, 6.5, 15, 11)),
        ("rect", Role.INK, (3, 5, 18, 1.6)),
        ("rect", Role.INK, (3, 17.4, 18, 1.6)),
        ("rect", Role.INK, (3, 6.6, 1.6, 10.8)),
        ("rect", Role.INK, (19.4, 6.6, 1.6, 10.8)),
        ("ellipse", BLUE, (17, 15.5, 6, 6)),
    ),
    # A rubber stamp over the tile it just printed.
    "tool-clone": (
        ("poly", GREEN, (12, 17.5, 21.5, 20.5, 12, 23.5, 2.5, 20.5)),
        ("ellipse", TAN, (8.5, 1, 7, 5.5)),
        ("rect", TAN, (10.5, 5.5, 3, 4.5)),
        ("rect", GREY, (5, 10, 14, 4.5)),
        ("rect", Role.INK, (4, 14.5, 16, 2.5)),
    ),
    # A serif T standing on a strip of green ground.
    "tool-text": (
        ("poly", GREEN, (12, 15, 22, 19, 12, 23, 2, 19)),
        ("rect", Role.INK, (4, 2, 16, 3)),
        ("rect", Role.INK, (10.5, 2, 3, 15)),
        ("rect", Role.INK, (7.5, 15, 9, 2)),
        ("rect", Role.INK, (4, 2, 2, 5)),
        ("rect", Role.INK, (18, 2, 2, 5)),
    ),
    # Draw's brush over a tile split between two terrains: one replaced by the other.
    "tool-replace_brush": (
        ("poly", TAN, (12, 13, 12, 22, 2.5, 17.5)),
        ("poly", GREEN, (12, 13, 21.5, 17.5, 12, 22)),
        ("line", Role.INK, (12, 13, 12, 22, 1.2)),
        ("line", TAN, (20.5, 2, 14, 8.5, 3.0)),
        ("line", GREY, (14, 8.5, 12, 10.5, 4.2)),
        ("poly", Role.INK, (13.2, 11.3, 11.2, 9.3, 8, 15)),
    ),
    # A grassy ridge over a jagged rock face.
    "tool-cliff": (
        ("poly", TAN, (2, 8, 12, 12, 22, 8, 22, 15, 18.5, 20, 15, 16.5, 11, 21, 6.5, 16.5, 2, 19)),
        ("poly", GREEN, (2, 8, 12, 3.5, 22, 8, 12, 12)),
        ("line", Role.INK, (2, 8, 12, 12, 1.5)),
        ("line", Role.INK, (12, 12, 22, 8, 1.5)),
    ),
    # A dashed marquee.
    "tool-select": (
        ("rect", Role.INK_SOFT, (4, 5, 16, 14)),
        ("line", Role.INK, (4, 5, 8, 5, 1.6)),
        ("line", Role.INK, (11, 5, 15, 5, 1.6)),
        ("line", Role.INK, (18, 5, 20, 5, 1.6)),
        ("line", Role.INK, (4, 19, 6, 19, 1.6)),
        ("line", Role.INK, (9, 19, 13, 19, 1.6)),
        ("line", Role.INK, (16, 19, 20, 19, 1.6)),
        ("line", Role.INK, (4, 5, 4, 8, 1.6)),
        ("line", Role.INK, (4, 11, 4, 15, 1.6)),
        ("line", Role.INK, (20, 5, 20, 9, 1.6)),
        ("line", Role.INK, (20, 12, 20, 16, 1.6)),
    ),
    # A four-way arrow.
    "tool-move": (
        (
            "poly",
            Role.INK,
            (
                12, 2, 16, 6, 13.5, 6, 13.5, 10.5, 18, 10.5, 18, 8, 22, 12, 18, 16, 18, 13.5, 13.5, 13.5,
                13.5, 18, 16, 18, 12, 22, 8, 18, 10.5, 18, 10.5, 13.5, 6, 13.5, 6, 16, 2, 12, 6, 8, 6, 10.5,
                10.5, 10.5, 10.5, 6, 8, 6,
            ),
        ),
        ("rect", BLUE, (10.5, 10.5, 3, 3)),
    ),
    "tool-eyedropper": (
        ("poly", GREY, (19.27, 7.27, 10.27, 16.27, 7.73, 13.73, 16.73, 4.73)),
        ("ellipse", BLUE, (16.5, 1.5, 6.5, 6.5)),
        ("poly", Role.INK, (10.27, 16.27, 7.73, 13.73, 6, 18)),
        ("ellipse", RED, (2, 18, 4.5, 4.5)),
    ),
    # A diagonal ruler, ticks along its upper edge.
    "tool-ruler": (
        ("poly", AMBER, (2, 16, 16, 2, 22, 8, 8, 22)),
        ("line", Role.INK, (4.8, 13.2, 7.3, 15.7, 1.3)),
        ("line", Role.INK, (7.6, 10.4, 9.2, 12, 1.3)),
        ("line", Role.INK, (10.4, 7.6, 12.9, 10.1, 1.3)),
        ("line", Role.INK, (13.2, 4.8, 14.8, 6.4, 1.3)),
    ),
    # A figure and a plus.
    "tool-place_unit": (
        *_figure(BLUE, 2, 3),
        ("line", Role.INK, (18, 9.5, 18, 18.5, 2.4)),
        ("line", Role.INK, (13.5, 14, 22.5, 14, 2.4)),
    ),
    # GH #170: a figure over a dotted brush footprint.
    "tool-unit_brush": (
        *_figure(BLUE, 8.25, 0.5, 0.75),
        *(("ellipse", Role.INK, (x, y, 3, 3)) for y in (15.5, 20) for x in (2, 7.5, 13, 18.5)),
    ),
    # GH #365: a row of units along a diagonal guide line.
    "tool-unit_line": (
        ("line", Role.INK, (3.5, 20.5, 20.5, 3.5, 1.1)),
        *(("rect", BLUE, (x, 19 - x, 5, 5)) for x in (1, 7, 13, 18.5)),
    ),
    # GH #365: units standing in a triangle, the Shape combo's newest member.
    "tool-unit_shape": (
        ("poly", GREY, (12, 4, 21, 20, 3, 20)),
        *(("line", Role.INK, edge) for edge in ((12, 4, 21, 20, 1.1), (21, 20, 3, 20, 1.1), (3, 20, 12, 4, 1.1))),
        *(("rect", BLUE, (x, y, 4, 4)) for x, y in ((10, 2), (1, 18), (19, 18), (6, 10), (14, 10), (10, 18))),
    ),
    # A blue figure, an arrow, a red figure: the owner changes.
    "tool-convert": (
        *_figure(BLUE, 1.5, 1, 0.7),
        *_figure(RED, 15.5, 1, 0.7),
        ("line", Role.INK, (3, 19.5, 17, 19.5, 2.0)),
        ("poly", Role.INK, (22, 19.5, 17, 16, 17, 23)),
    ),
    # A figure struck by a trigger's spark.
    "tool-create_objects": (
        *_figure(Role.INK, 2, 3),
        ("poly", AMBER, (17.5, 1.5, 13, 12, 17, 12, 14, 22.5, 22.5, 8.5, 18.5, 8.5, 21.5, 1.5)),
    ),
    "tool-eraser": (
        ("poly", PINK, (19.47, 8.47, 10.47, 17.47, 5.53, 12.53, 14.53, 3.53)),
        ("poly", GREY, (14.97, 12.97, 10.47, 17.47, 5.53, 12.53, 10.03, 8.03)),
        ("line", Role.INK_SOFT, (4, 21, 14, 21, 1.6)),
    ),
    # --- toolbar buttons that are not tools ---
    "filters": (
        ("poly", Role.INK, (2, 3, 22, 3, 14, 12, 14, 20, 10, 22, 10, 12)),
        ("poly", TEAL, (2, 3, 22, 3, 19.3, 6, 4.7, 6)),
    ),
    # A toolbox.
    "more-tools": (
        ("line", Role.INK, (8, 10, 8, 5.5, 1.8)),
        ("line", Role.INK, (8, 5.5, 16, 5.5, 1.8)),
        ("line", Role.INK, (16, 5.5, 16, 10, 1.8)),
        ("rect", TAN, (2, 10, 20, 11)),
        ("rect", GREY, (10, 13, 4, 3.5)),
    ),
    # --- File ---
    "file-new": (
        ("poly", Role.INK_SOFT, _PAGE),
        ("poly", Role.INK, _PAGE_FOLD),
        ("line", GREEN, (12, 11, 12, 19, 2.2)),
        ("line", GREEN, (8, 15, 16, 15, 2.2)),
    ),
    "file-open": (
        ("poly", AMBER, (2, 5, 9, 5, 11, 8, 21, 8, 21, 20, 2, 20)),
        ("poly", TAN, (2, 20, 5.5, 11, 23, 11, 19.5, 20)),
        ("line", Role.INK_SOFT, (2, 20.8, 20, 20.8, 1.6)),
    ),
    "file-close": (
        ("poly", Role.INK_SOFT, _PAGE),
        ("poly", Role.INK, _PAGE_FOLD),
        ("line", RED, (8.5, 11.5, 15.5, 18.5, 2.6)),
        ("line", RED, (15.5, 11.5, 8.5, 18.5, 2.6)),
    ),
    "file-save": (
        ("rect", BLUE, (3, 3, 18, 18)),
        ("rect", GREY, (8, 3, 8, 6)),
        ("rect", Role.INK_SOFT, (6, 13, 12, 8)),
    ),
    # Violet, not Save's blue: the two sit together in File (tools/icon_sheet.py --clashes).
    "file-save-as": (
        ("rect", VIOLET, (2, 3, 15, 15)),
        ("rect", GREY, (6, 3, 7, 5)),
        ("rect", Role.INK_SOFT, (4, 11, 11, 7)),
        ("poly", AMBER, (16, 16, 21, 11, 23, 13, 18, 18)),
        ("poly", Role.INK, (16, 16, 18, 18, 14.8, 19.2)),
    ),
    # A page with an up arrow: upgraded to the newer format.
    "file-convert": (
        ("poly", Role.INK_SOFT, _PAGE),
        ("poly", Role.INK, _PAGE_FOLD),
        ("poly", GREEN, (12, 9, 17, 14, 14, 14, 14, 20, 10, 20, 10, 14, 7, 14)),
    ),
    # A page with a clock on it: the automatic copies.
    "file-recover": (
        ("poly", Role.INK_SOFT, _PAGE),
        ("poly", Role.INK, _PAGE_FOLD),
        ("ellipse", BLUE, (7, 10, 10, 10)),
        ("line", Role.INK, (12, 15, 12, 11.8, 1.5)),
        ("line", Role.INK, (12, 15, 14.6, 16.4, 1.5)),
    ),
    # A list of lines struck out.
    "file-clear-recent": (
        ("line", Role.INK_SOFT, (3, 5, 15, 5, 2.0)),
        ("line", Role.INK_SOFT, (3, 10, 15, 10, 2.0)),
        ("line", Role.INK_SOFT, (3, 15, 11, 15, 2.0)),
        ("line", Role.INK, (3, 20, 9, 20, 2.0)),
        ("line", RED, (13.5, 13.5, 21, 21, 2.8)),
        ("line", RED, (21, 13.5, 13.5, 21, 2.8)),
    ),
    # Open Recent's header: Clear Recent Files' list with a clock, ink lines on 16 px pixel rows.
    "file-recent": (
        ("rect", Role.INK_SOFT, (1.5, 4.5, 10.5, 1.5)),
        ("rect", Role.INK_SOFT, (1.5, 9, 10.5, 1.5)),
        ("rect", Role.INK, (1.5, 13.5, 6, 1.5)),
        ("ellipse", TEAL, (12, 12, 10.5, 10.5)),
        ("line", Role.INK, (17.25, 17.25, 17.25, 14, 1.5)),
        ("line", Role.INK, (17.25, 17.25, 19.75, 18.75, 1.5)),
    ),
    # Data Mod's header: a drum of stacked data, its bands on 16 px pixel rows.
    "file-data-mod": (
        ("rect", VIOLET, (4.5, 4.5, 15, 13.5)),
        ("ellipse", VIOLET, (4.5, 15, 15, 6)),
        ("ellipse", VIOLET, (4.5, 1.5, 15, 6)),
        ("ring", Role.INK, (4.5, 1.5, 15, 6, 1.5)),
        ("rect", Role.INK, (4.5, 10.5, 15, 1.5)),
        ("rect", Role.INK, (4.5, 15, 15, 1.5)),
    ),
    # An open door and an arrow out of it.
    "file-exit": (
        ("rect", Role.INK_SOFT, (3, 2, 11, 20)),
        ("poly", TAN, (3, 2, 10.5, 4.5, 10.5, 22.5, 3, 22)),
        ("ellipse", Role.INK, (7.5, 12, 1.8, 1.8)),
        ("line", RED, (12.5, 12, 19, 12, 2.2)),
        ("poly", RED, (23, 12, 18.5, 7.8, 18.5, 16.2)),
    ),
    # --- Edit ---
    "edit-undo": (("poly", Role.INK, _UNDO_ARC), ("poly", BLUE, (5, 19.5, 1.5, 13.5, 8.5, 13.5))),
    "edit-redo": (("poly", Role.INK, _UNDO_ARC), ("poly", GREEN, (19, 19.5, 15.5, 13.5, 22.5, 13.5))),
    "edit-cut": (
        ("line", Role.INK, (8.5, 15, 16, 2.5, 2.0)),
        ("line", Role.INK, (15.5, 15, 8, 2.5, 2.0)),
        ("ring", RED, (3.5, 15, 6, 6, 2.0)),
        ("ring", RED, (14.5, 15, 6, 6, 2.0)),
    ),
    "edit-copy": (
        ("rect", Role.INK_SOFT, (3, 2, 12, 15)),
        ("poly", BLUE, (9, 7, 17, 7, 21, 11, 21, 22, 9, 22)),
        ("poly", Role.INK, (17, 7, 21, 11, 17, 11)),
    ),
    "edit-paste": (
        ("rect", TAN, (4.5, 4.5, 15, 18)),
        ("rect", GREY, (7.5, 1.5, 9, 4.5)),
        ("rect", Role.INK_SOFT, (7.5, 9, 9, 10.5)),
    ),
    # A clipboard with earlier sheets stacked behind it, pink between Paste's and Save as Prefab's tan.
    "edit-clipboard-history": (
        ("rect", Role.INK_SOFT, (9, 1.5, 13.5, 16.5)),
        ("rect", Role.INK, (6, 3, 13.5, 16.5)),
        ("rect", PINK, (3, 6, 13.5, 16.5)),
        ("rect", GREY, (6, 4.5, 7.5, 3)),
        ("rect", Role.INK_SOFT, (6, 10.5, 7.5, 9)),
    ),
    # A clipboard with a pin through it.
    "edit-save-prefab": (
        ("rect", TAN, (3, 4, 14, 18.5)),
        ("rect", GREY, (6, 2, 8, 4.5)),
        ("rect", Role.INK_SOFT, (6, 9, 8, 10)),
        ("line", Role.INK, (15, 14, 21.5, 20.5, 2.0)),
        ("ellipse", RED, (11.5, 8.5, 7.5, 7.5)),
    ),
    # A drawer with sheets standing in it, pink below Save as Prefab's tan.
    "edit-prefabs": (
        ("rect", Role.INK_SOFT, (5, 2.5, 9, 11)),
        ("rect", Role.INK, (10, 4.5, 9, 9)),
        ("rect", PINK, (2, 11, 20, 11)),
        ("line", Role.INK, (9, 16.5, 15, 16.5, 2.0)),
    ),
    # A clock with a backward arrow.
    "edit-history": (
        ("ring", Role.INK, (3.5, 3.5, 17, 17, 2.0)),
        ("line", Role.INK, (12, 12, 12, 7, 2.0)),
        ("line", Role.INK, (12, 12, 15.5, 14.5, 2.0)),
        ("poly", BLUE, (0.8, 5.5, 7.5, 5.5, 2.8, 11)),
        ("ellipse", BLUE, (10.5, 10.5, 3, 3)),
    ),
    # Corner handles and dashes on 16 px pixel rows, each gap two pixels: wider than the menu lip.
    "select-all": (
        ("rect", Role.INK, (9, 3, 6, 1.5)),
        ("rect", Role.INK, (9, 19.5, 6, 1.5)),
        ("rect", Role.INK, (3, 9, 1.5, 6)),
        ("rect", Role.INK, (19.5, 9, 1.5, 6)),
        ("rect", BLUE, (1.5, 1.5, 4.5, 4.5)),
        ("rect", BLUE, (18, 1.5, 4.5, 4.5)),
        ("rect", BLUE, (1.5, 18, 4.5, 4.5)),
        ("rect", BLUE, (18, 18, 4.5, 4.5)),
    ),
    "select-none": (*_frame(Role.INK_SOFT), ("line", RED, (4, 20.5, 20, 3.5, 2.4))),
    # Coloured units strewn across a selection.
    "edit-scatter": (
        *_frame(Role.INK),
        ("ellipse", BLUE, (6, 7.5, 4.5, 4.5)),
        ("ellipse", GREEN, (13.5, 6, 4.5, 4.5)),
        ("ellipse", RED, (7.5, 13.5, 4.5, 4.5)),
        ("ellipse", AMBER, (13.5, 12, 4.5, 4.5)),
    ),
    # A magnifier with a blue lens.
    "edit-find": (
        ("ellipse", BLUE, (4.5, 4.5, 10, 10)),
        ("ring", Role.INK, (3.5, 3.5, 12, 12, 2.2)),
        ("line", Role.INK, (14.5, 14.5, 21, 21, 2.8)),
    ),
    # Find Command's magnifier: violet, so it parts from the blue guide book under it in Help.
    "command-find": (
        ("ellipse", VIOLET, (4.5, 4.5, 10, 10)),
        ("ring", Role.INK, (3.5, 3.5, 12, 12, 2.2)),
        ("line", Role.INK, (14.5, 14.5, 21, 21, 2.8)),
    ),
    # Fine turns carry a square, quarter turns a square already turned.
    "rotate-ccw": (("poly", Role.INK, _ARC_CCW), ("poly", Role.INK, _HEAD_CCW), ("rect", BLUE, (9, 9, 6, 6))),
    "rotate-cw": (("poly", Role.INK, _ARC_CW), ("poly", Role.INK, _HEAD_CW), ("rect", BLUE, (9, 9, 6, 6))),
    "rotate-ccw-quarter": (
        ("poly", Role.INK, _ARC_CCW),
        ("poly", Role.INK, _HEAD_CCW),
        ("poly", AMBER, (12, 9, 16, 13, 12, 17, 8, 13)),
    ),
    "rotate-cw-quarter": (
        ("poly", Role.INK, _ARC_CW),
        ("poly", Role.INK, _HEAD_CW),
        ("poly", AMBER, (12, 9, 16, 13, 12, 17, 8, 13)),
    ),
    # Rotate Group: the turn over three units that move as one.
    "rotate-group-ccw": (
        ("poly", Role.INK, _ARC_CCW),
        ("poly", Role.INK, _HEAD_CCW),
        ("rect", BLUE, (6, 10.5, 4.5, 4.5)),
        ("rect", GREEN, (13.5, 10.5, 4.5, 4.5)),
        ("rect", AMBER, (9, 16.5, 4.5, 4.5)),
    ),
    "rotate-group-cw": (
        ("poly", Role.INK, _ARC_CW),
        ("poly", Role.INK, _HEAD_CW),
        ("rect", BLUE, (6, 10.5, 4.5, 4.5)),
        ("rect", GREEN, (13.5, 10.5, 4.5, 4.5)),
        ("rect", AMBER, (10.5, 16.5, 4.5, 4.5)),
    ),
    # A tree and which way through its variants.
    "variant-prev": (
        *_TREE,
        ("line", Role.INK, (7, 20.5, 19, 20.5, 2.0)),
        ("poly", Role.INK, (2.5, 20.5, 7, 17, 7, 24)),
    ),
    "variant-next": (
        *_TREE,
        ("line", Role.INK, (2, 20.5, 14, 20.5, 2.0)),
        ("poly", Role.INK, (18.5, 20.5, 14, 17, 14, 24)),
    ),
    "variant-random": (
        *_TREE,
        ("rect", AMBER, (13.5, 13.5, 7.5, 7.5)),
        ("ellipse", Role.INK, (14.55, 14.55, 2.1, 2.1)),
        ("ellipse", Role.INK, (16.2, 16.2, 2.1, 2.1)),
        ("ellipse", Role.INK, (17.85, 17.85, 2.1, 2.1)),
    ),
    # Flip West <-> North and West <-> South: a mirror line along a tile axis
    # as Stepped draws it (down-right, up-right), a shape either side.
    "flip-horizontal": (
        ("line", Role.INK_SOFT, (2, 2, 4.5, 4.5, 1.6)),
        ("line", Role.INK_SOFT, (8, 8, 10, 10, 1.6)),
        ("line", Role.INK_SOFT, (14, 14, 16, 16, 1.6)),
        ("line", Role.INK_SOFT, (19.5, 19.5, 22, 22, 1.6)),
        ("poly", Role.INK, (15.5, 1.5, 22.5, 8.5, 14, 10)),
        ("poly", BLUE, (1.5, 15, 9, 22.5, 10, 14)),
    ),
    "flip-vertical": (
        ("line", Role.INK_SOFT, (2, 22, 4.5, 19.5, 1.6)),
        ("line", Role.INK_SOFT, (8, 16, 10, 14, 1.6)),
        ("line", Role.INK_SOFT, (14, 10, 16, 8, 1.6)),
        ("line", Role.INK_SOFT, (19.5, 4.5, 22, 2, 1.6)),
        ("poly", Role.INK, (8.5, 1.5, 1.5, 8.5, 10, 10)),
        ("poly", BLUE, (22.5, 15, 15, 22.5, 14, 14)),
    ),
    # Three tiles stacked one on another.
    "select-stack": (
        ("poly", BLUE, (12, 13.5, 21, 17.5, 12, 21.5, 3, 17.5)),
        ("poly", TEAL, (12, 8.5, 21, 12.5, 12, 16.5, 3, 12.5)),
        ("poly", Role.INK, (12, 3.5, 21, 7.5, 12, 11.5, 3, 7.5)),
    ),
    # Three sliders.
    "settings": (
        ("rect", Role.INK, (3, 4.5, 18, 1.5)),
        ("rect", Role.INK, (3, 10.5, 18, 1.5)),
        ("rect", Role.INK, (3, 16.5, 18, 1.5)),
        ("ellipse", BLUE, (13, 2.25, 6, 6)),
        ("ellipse", AMBER, (4.5, 8.25, 6, 6)),
        ("ellipse", GREEN, (10, 14.25, 6, 6)),
    ),
    # --- Map ---
    "map-resize": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 20.4, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 3.6, 1.6, 16.8)),
        ("rect", Role.INK_SOFT, (20.4, 3.6, 1.6, 16.8)),
        ("rect", BLUE, (5, 11, 8, 8)),
        ("line", Role.INK, (11.5, 12.5, 16.5, 7.5, 2.0)),
        ("poly", Role.INK, (19.5, 4.5, 18.3, 9.66, 14.34, 5.7)),
    ),
    # A stroke and its reflection across the axis.
    "map-mirror": (
        ("line", Role.INK_SOFT, (12, 2, 12, 4.5, 1.6)),
        ("line", Role.INK_SOFT, (12, 8, 12, 10, 1.6)),
        ("line", Role.INK_SOFT, (12, 14, 12, 16, 1.6)),
        ("line", Role.INK_SOFT, (12, 19.5, 12, 22, 1.6)),
        ("line", Role.INK, (9.5, 4.5, 6, 3.5, 2.2)),
        ("line", Role.INK, (6, 3.5, 3.8, 6.5, 2.2)),
        ("line", Role.INK, (3.8, 6.5, 5, 10.5, 2.2)),
        ("line", Role.INK, (5, 10.5, 8, 13.5, 2.2)),
        ("line", Role.INK, (8, 13.5, 9, 17.5, 2.2)),
        ("line", Role.INK, (9, 17.5, 6.5, 20.5, 2.2)),
        ("line", Role.INK, (6.5, 20.5, 3.5, 19.5, 2.2)),
        ("line", TEAL, (14.5, 4.5, 18, 3.5, 2.2)),
        ("line", TEAL, (18, 3.5, 20.2, 6.5, 2.2)),
        ("line", TEAL, (20.2, 6.5, 19, 10.5, 2.2)),
        ("line", TEAL, (19, 10.5, 16, 13.5, 2.2)),
        ("line", TEAL, (16, 13.5, 15, 17.5, 2.2)),
        ("line", TEAL, (15, 17.5, 17.5, 20.5, 2.2)),
        ("line", TEAL, (17.5, 20.5, 20.5, 19.5, 2.2)),
    ),
    # A building under a no-entry sign.
    "map-disables": (
        ("poly", Role.INK, (7, 12, 12, 7, 17, 12, 17, 17, 7, 17)),
        ("ring", RED, (3, 3, 18, 18, 2.7)),
        ("line", RED, (6.2, 17.8, 17.8, 6.2, 3.0)),
    ),
    # Two players under a pair of opposed arrows.
    "map-swap-players": (
        ("line", Role.INK, (4, 3.5, 16, 3.5, 1.8)),
        ("poly", Role.INK, (20, 3.5, 15.5, 0.8, 15.5, 6.2)),
        ("line", Role.INK, (8, 8.5, 20, 8.5, 1.8)),
        ("poly", Role.INK, (4, 8.5, 8.5, 5.8, 8.5, 11.2)),
        *_figure(BLUE, 2.5, 10.8, 0.6, neck=1.5),
        *_figure(RED, 15.5, 10.8, 0.6, neck=1.5),
    ),
    # A map tile under a magnifier.
    "map-analysis": (
        ("poly", GREEN, (10, 2, 19, 7, 10, 12, 1, 7)),
        ("ring", Role.INK, (8.5, 8.5, 10, 10, 2.0)),
        ("line", Role.INK, (17, 17, 22, 22, 2.6)),
    ),
    # A list of recorded steps with a play mark.
    "macro-run": (
        ("rect", Role.INK, (1.5, 4.5, 10.5, 1.5)),
        ("rect", Role.INK, (1.5, 9, 10.5, 1.5)),
        ("rect", Role.INK, (1.5, 13.5, 7.5, 1.5)),
        ("poly", RED, (12.5, 10.5, 22, 16, 12.5, 21.5)),
    ),
    # A list of recorded steps beside a pencil, tan under the Macros header's red.
    "macro-manage": (
        ("rect", Role.INK, (1.5, 4.5, 12, 1.5)),
        ("rect", Role.INK, (1.5, 9, 12, 1.5)),
        ("rect", Role.INK, (1.5, 13.5, 7.5, 1.5)),
        ("line", TAN, (12, 22, 21, 13, 3.0)),
        ("line", Role.INK, (20, 12, 22.5, 9.5, 2.0)),
    ),
    # Scripts' header: a page with a prompt on it.
    "tools-scripts": (
        ("poly", Role.INK_SOFT, _PAGE),
        ("poly", Role.INK, _PAGE_FOLD),
        ("poly", GREEN, (6, 10.5, 9, 10.5, 13.5, 15, 9, 19.5, 6, 19.5, 10.5, 15)),
        ("rect", Role.INK, (12, 18, 4.5, 1.5)),
    ),
    # Addons' header: a puzzle piece and a plus.
    "tools-addons": (
        ("rect", AMBER, (3, 9, 12, 12)),
        ("ellipse", AMBER, (6, 4.5, 6, 6)),
        ("ellipse", AMBER, (13.5, 12, 6, 6)),
        ("rect", Role.INK, (18, 1.5, 1.5, 7.5)),
        ("rect", Role.INK, (15, 4.5, 7.5, 1.5)),
    ),
    # --- View ---
    # A magnifier reading 1:1.
    "view-zoom-native": (
        ("ring", Role.INK, (2, 2, 15, 15, 2.0)),
        ("line", Role.INK, (15, 15, 21.5, 21.5, 2.6)),
        ("line", BLUE, (6.3, 6.5, 6.3, 12.5, 1.8)),
        ("ellipse", BLUE, (8.8, 7, 1.6, 1.6)),
        ("ellipse", BLUE, (8.8, 10.4, 1.6, 1.6)),
        ("line", BLUE, (12.7, 6.5, 12.7, 12.5, 1.8)),
    ),
    # A window with its panel column on the left and the log strip under the map.
    "view-reset-layout": (
        ("rect", Role.INK, (1.5, 3, 21, 1.5)),
        ("rect", Role.INK, (1.5, 19.5, 21, 1.5)),
        ("rect", Role.INK, (1.5, 4.5, 1.5, 15)),
        ("rect", Role.INK, (21, 4.5, 1.5, 15)),
        ("rect", BLUE, (4.5, 6, 4.5, 12)),
        ("rect", Role.INK_SOFT, (10.5, 15, 9, 3)),
    ),
    # View > Saved Views (TASK-270): a bookmark, and an arrow to it, a plus or a cross.
    # Go is teal: blue under Zoom to Native and over Save View read as one.
    "view-saved-go": (
        ("poly", TEAL, _BOOKMARK),
        ("line", Role.INK, (12.5, 12, 19, 12, 2.4)),
        ("poly", Role.INK, (17, 7.5, 22.5, 12, 17, 16.5)),
    ),
    "view-saved-save": (
        ("poly", BLUE, _BOOKMARK),
        ("line", Role.INK, (18, 8, 18, 18, 2.4)),
        ("line", Role.INK, (13, 13, 23, 13, 2.4)),
    ),
    "view-saved-clear": (
        ("poly", Role.INK_SOFT, _BOOKMARK),
        ("line", RED, (13.5, 13.5, 21, 21, 2.8)),
        ("line", RED, (21, 13.5, 13.5, 21, 2.8)),
    ),
    # --- Help ---
    "help-about": (
        ("ellipse", BLUE, (2, 2, 20, 20)),
        ("ellipse", Role.INK, (10.6, 5.5, 2.8, 2.8)),
        ("line", Role.INK, (12, 10.5, 12, 17.5, 2.8)),
    ),
    # A log page with a bug on it.
    "help-debug-log": (
        ("rect", Role.INK_SOFT, (3, 2, 15, 20)),
        ("rect", Role.INK, (6, 4.5, 9, 1.5)),
        ("rect", Role.INK, (6, 9, 6, 1.5)),
        ("rect", Role.INK, (6, 13.5, 4.5, 1.5)),
        ("ellipse", RED, (12.5, 11.75, 9, 10)),
        ("ellipse", Role.INK, (15.3, 9.45, 3.4, 3.4)),
        ("line", Role.INK, (17, 12.25, 17, 21.25, 1.2)),
    ),
    # An open book.
    "help-guide": (
        ("poly", BLUE, (2, 5, 11, 7, 11, 20, 2, 18)),
        ("poly", BLUE, (22, 5, 13, 7, 13, 20, 22, 18)),
        ("line", Role.INK, (12, 6.5, 12, 21, 1.6)),
        ("line", Role.INK, (4.5, 10, 9, 11, 1.2)),
        ("line", Role.INK, (15, 11, 19.5, 10, 1.2)),
    ),
    # A keyboard beside a mouse.
    "help-keys": (
        ("rect", Role.INK_SOFT, (1.5, 7.5, 15, 10.5)),
        ("rect", Role.INK, (3, 9, 3, 3)),
        ("rect", Role.INK, (7.5, 9, 3, 3)),
        ("rect", Role.INK, (12, 9, 3, 3)),
        ("rect", Role.INK, (4.5, 13.5, 9, 1.5)),
        ("ellipse", TEAL, (16.5, 7.5, 6, 10.5)),
        ("line", Role.INK, (19.5, 8, 19.5, 11.5, 1.2)),
    ),
    # A globe.
    "help-web-guide": (
        ("ellipse", GREEN, (2, 2, 20, 20)),
        ("ring", Role.INK, (7.5, 2.5, 9, 19, 1.4)),
        ("line", Role.INK, (2.5, 12, 21.5, 12, 1.4)),
        ("line", Role.INK, (12, 2.5, 12, 21.5, 1.4)),
    ),
    # A gold star over list rows: the Favorite Objects window (GH #195).
    "unit-favorites": (
        ("poly", AMBER, (10, 1, 7.9, 6.6, 1.9, 6.9, 6.6, 10.6, 5, 16.4, 10, 13.1, 15, 16.4, 13.4, 10.6, 18.1, 6.9, 12.1, 6.6)),
        ("rect", Role.INK, (3, 18, 18, 1.5)),
        ("rect", Role.INK, (3, 21, 12, 1.5)),
    ),
    # A page with a star.
    "help-release-notes": (
        ("rect", Role.INK_SOFT, (4, 2, 15, 20)),
        ("rect", Role.INK, (7, 13.5, 9, 1.5)),
        ("rect", Role.INK, (7, 18, 6, 1.5)),
        ("poly", AMBER, (11.5, 3, 13, 7, 17, 7, 14, 9.5, 15, 13, 11.5, 10.8, 8, 13, 9, 9.5, 6, 7, 10, 7)),
    ),
    # A bug beside a plus.
    "help-report-bug": (
        ("ellipse", RED, (3, 6, 11, 14)),
        ("ellipse", Role.INK, (6.5, 2.5, 4, 4)),
        ("line", Role.INK, (8.5, 7, 8.5, 20, 1.2)),
        ("line", Role.INK, (1, 10, 4, 11, 1.2)),
        ("line", Role.INK, (1, 17, 4, 16, 1.2)),
        ("line", Role.INK, (16, 13, 23, 13, 2.2)),
        ("line", Role.INK, (19.5, 9.5, 19.5, 16.5, 2.2)),
    ),
    # A branching history: two commits joined to a third.
    "help-github": (
        ("line", Role.INK, (7, 5, 7, 19, 1.8)),
        ("line", Role.INK, (17, 7, 7, 14, 1.8)),
        ("ellipse", VIOLET, (4, 2, 6, 6)),
        ("ellipse", VIOLET, (4, 16, 6, 6)),
        ("ellipse", VIOLET, (14, 4, 6, 6)),
    ),
    # --- the Filters popup's bulk commands ---
    "filter-all-players": (
        *_figure(BLUE, 2, 6, 0.6, neck=1.5),
        *_figure(RED, 9, 6, 0.6, neck=1.5),
        *_figure(GREEN, 16, 6, 0.6, neck=1.5),
        ("rect", Role.INK, (1.5, 19.5, 21, 1.5)),
    ),
    "filter-no-players": (
        *_figure(Role.INK_SOFT, 2, 6, 0.6, neck=1.5),
        *_figure(Role.INK_SOFT, 9, 6, 0.6, neck=1.5),
        *_figure(Role.INK_SOFT, 16, 6, 0.6, neck=1.5),
        ("line", RED, (3, 21, 21, 3, 2.7)),
    ),
    "filter-show-all": (
        ("poly", Role.INK_SOFT, _EYE),
        ("ellipse", BLUE, (8, 8, 8, 8)),
        ("ellipse", Role.INK, (10.5, 10.5, 3, 3)),
    ),
    "filter-hide-all": (
        ("poly", Role.INK_SOFT, _EYE),
        ("ellipse", GREY, (8, 8, 8, 8)),
        ("line", RED, (4, 20, 20, 4, 2.4)),
    ),
    # --- the trigger panel's reorder buttons: ink, as the text they replace ---
    "move-up": (("poly", Role.INK, (12, 4.5, 21, 18, 3, 18)),),
    "move-down": (("poly", Role.INK, (12, 19.5, 21, 6, 3, 6)),),
    "section-up": (
        ("poly", Role.INK, (12, 1.5, 19.5, 10.5, 4.5, 10.5)),
        ("poly", Role.INK, (12, 12, 19.5, 21, 4.5, 21)),
    ),
    "section-down": (
        ("poly", Role.INK, (12, 22.5, 19.5, 13.5, 4.5, 13.5)),
        ("poly", Role.INK, (12, 12, 19.5, 3, 4.5, 3)),
    ),
}


def _light_accents(shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
    """Every accent face lit, and an accent line at width 3 or more (a handle); ink and hairlines stay flat."""
    lit = []
    for kind, paint, points in shapes:
        face = kind in ("poly", "rect", "ellipse") or (kind == "line" and points[-1] >= 3)
        lit.append((f"lit-{kind}" if face and not isinstance(paint, Role) else kind, paint, points))
    return tuple(lit)


ICON_SHAPES = {name: _light_accents(shapes) for name, shapes in ICON_SHAPES.items()}
