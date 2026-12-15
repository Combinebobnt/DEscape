"""TASK-798: tools/icon_sheet.py's edge measure and menu accent rule, and ui_icons' face samplers it and the providers read.

The measure must be able to fail: a square that only differs a little from its face fails,
and the same square ringed in a colour at 3:1 passes. Pixel reads are PyQt 5.15, Fusion, offscreen QPA.
"""

from __future__ import annotations

import pytest

import conftest

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable"),
]

FACE = "#c7a07d"
# 1.3:1 on FACE: a face colour the eye barely separates.
NEAR = "#a8835f"
# Over 3:1 on FACE.
RING = "#2a1a0c"


def _fixture(ring: bool):
    from PyQt5.QtCore import QRectF
    from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen

    conftest.ensure_qapp()
    path = QPainterPath()
    path.addRect(QRectF(6, 6, 12, 12))
    image = QImage(24, 24, QImage.Format_RGB32)
    image.fill(QColor(FACE))
    painter = QPainter(image)
    if ring:
        painter.setPen(QPen(QColor(RING), 1.0))
        painter.drawRect(QRectF(5.5, 5.5, 13, 13))
    painter.fillRect(QRectF(6, 6, 12, 12), QColor(NEAR))
    painter.end()
    return path, image


def _scores(ring: bool):
    from descape import themes
    from tools import icon_sheet

    path, image = _fixture(ring)
    return icon_sheet.contour_scores(path, image, themes.relative_luminance(FACE), 24)


def test_a_square_close_to_its_face_fails_the_edge_floor():
    from descape import themes

    assert themes.contrast_ratio(NEAR, FACE) < 3
    (score,) = _scores(ring=False)
    assert score["passing"] == 0, score


def test_the_same_square_ringed_at_three_to_one_passes():
    from descape import themes
    from tools import icon_sheet

    assert themes.contrast_ratio(RING, FACE) >= 3
    (score,) = _scores(ring=True)
    assert score["passing"] / score["samples"] >= icon_sheet.CONTOUR_PASS, score
    assert (score["width"], score["height"]) == (12, 12)


def test_thin_counts_only_failing_samples_on_a_sub_pixel_part():
    """A failing 12 px square is no sub-pixel feature; a failing half-pixel sliver is, all along its edge."""
    from PyQt5.QtCore import QRectF
    from PyQt5.QtGui import QColor, QImage, QPainterPath

    from descape import themes
    from tools import icon_sheet

    (square,) = _scores(ring=False)
    # A corner sample's inward probe can leave the part; a corner is all a square may count.
    assert square["thin"] <= 0.02 * square["samples"], square
    path = QPainterPath()
    path.addRect(QRectF(6, 12, 12, 0.5))
    image = QImage(24, 24, QImage.Format_RGB32)
    image.fill(QColor(FACE))
    (sliver,) = icon_sheet.contour_scores(path, image, themes.relative_luminance(FACE), 24)
    assert sliver["passing"] == 0, sliver
    # Its two ends walk along its length, so only the long sides count.
    assert sliver["thin"] >= 0.9 * sliver["samples"], sliver


def test_the_walk_stops_at_the_next_part():
    """A dark neighbour inside the 1 px reach belongs to the next part: it must not rescue this edge.

    The square's edge sits mid-pixel (6.5) and the neighbour starts half a pixel off (6.0), so the
    walk reaches the neighbour's own pixel (5) only after crossing into it."""
    from PyQt5.QtCore import QRect, QRectF
    from PyQt5.QtGui import QColor, QImage, QPainterPath

    from descape import themes
    from tools import icon_sheet

    conftest.ensure_qapp()
    neighbours = (QRect(3, 3, 3, 18), QRect(18, 3, 3, 18), QRect(6, 3, 12, 3), QRect(6, 18, 12, 3))
    path = QPainterPath()
    path.addRect(QRectF(6.5, 6.5, 11, 11))
    image = QImage(24, 24, QImage.Format_RGB32)
    image.fill(QColor(FACE))
    for x in range(6, 18):
        for y in range(6, 18):
            image.setPixelColor(x, y, QColor(NEAR))
    for rect in neighbours:
        path.addRect(QRectF(rect))
        for x in range(rect.left(), rect.right() + 1):
            for y in range(rect.top(), rect.bottom() + 1):
                image.setPixelColor(x, y, QColor(RING))
    scores = icon_sheet.contour_scores(path, image, themes.relative_luminance(FACE), 24)
    (square,) = [s for s in scores if (s["width"], s["height"]) == (11, 11)]
    assert square["passing"] == 0, square


def test_the_menu_samplers_read_fusions_faces():
    from PyQt5.QtGui import QColor, QPalette
    from PyQt5.QtWidgets import QMenu

    from descape import ui_icons
    from descape.viewer_dialogs import apply_theme

    with conftest.restoring_app_theme() as app:
        apply_theme(app, "editor_parchment_red", {})
        menu = QMenu()
        plain, highlighted = ui_icons.menu_faces(menu)
        palette = app.palette()
        # icon_art.backdrops_of() assumes this menu face; the sampler checks the assumption.
        assert plain.rgb() == QColor(palette.color(QPalette.Base)).lighter(108).rgb()
        assert highlighted.rgb() == palette.color(QPalette.Highlight).rgb()


def test_the_tool_button_samplers_tell_the_states_apart():
    from PyQt5.QtWidgets import QToolButton

    from descape import ui_icons
    from descape.viewer_dialogs import apply_theme

    with conftest.restoring_app_theme() as app:
        apply_theme(app, "editor_parchment_red", {})
        window = conftest.shown_window()
        try:
            rest, hover, checked, _checked_hover = ui_icons.toolbar_faces(window.main_toolbar)
            assert len({rest.rgb(), hover.rgb(), checked.rgb()}) == 3
            # The sampled checked face is the one the shown toolbar paints under the checked tool.
            toolbar = window.main_toolbar
            current = toolbar.widgetForAction(getattr(window, f"{window._current_tool}_action"))
            shot = toolbar.grab().toImage()
            centre = current.geometry().center()
            assert shot.pixelColor(centre.x(), current.geometry().top() + 3).rgb() == checked.rgb()
            raised = QToolButton()
            raised.setCheckable(True)
            bevel = ui_icons.tool_button_faces(raised)
            assert bevel[0].rgb() != rest.rgb() and bevel[2].rgb() != bevel[0].rgb()
        finally:
            conftest.close_window(window)


def test_neighbouring_menu_icons_differ_in_their_main_colour():
    """Two neighbouring menu rows never share a dominant accent, or two that read alike."""
    from tools import icon_sheet

    window = conftest.blank_window(load=False)
    try:
        assert icon_sheet.menu_runs(window), "no menu has neighbouring icon rows: the walk found nothing"
        assert icon_sheet.menu_clashes(window) == []
    finally:
        conftest.close_window(window)


def test_two_accents_that_read_alike_clash_too(monkeypatch):
    """Tan under Amber is no repeat of one accent, but reads as one: the rule must still flag it."""
    from descape import icon_art
    from tools import icon_sheet

    assert icon_sheet.accent_distance(icon_art.TAN, icon_art.AMBER) < icon_sheet.CONFUSABLE
    # The window installs its icons before the patch, so no cached icon keeps the fake art.
    window = conftest.blank_window(load=False)
    try:
        monkeypatch.setitem(icon_art.ICON_SHAPES, "file-save", (("rect", icon_art.AMBER, (3, 3, 18, 18)),))
        monkeypatch.setitem(icon_art.ICON_SHAPES, "file-save-as", (("rect", icon_art.TAN, (2, 3, 15, 15)),))
        assert [c for c in icon_sheet.menu_clashes(window) if "file-save-as" in c]
    finally:
        conftest.close_window(window)


def test_an_icon_of_several_equal_colours_has_no_dominant_accent(monkeypatch):
    from descape import icon_art
    from tools import icon_sheet

    monkeypatch.setitem(icon_art.ICON_SHAPES, "x-even", (("rect", icon_art.BLUE, (2, 2, 8, 8)), ("rect", icon_art.RED, (14, 14, 8, 8))))
    monkeypatch.setitem(icon_art.ICON_SHAPES, "x-blue", (("rect", icon_art.BLUE, (2, 2, 16, 16)), ("rect", icon_art.RED, (18, 18, 4, 4))))
    assert icon_sheet.dominant_accent("x-even") is None
    assert icon_sheet.dominant_accent("x-blue").rgb() == icon_art.BLUE.rgb()
