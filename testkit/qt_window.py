"""One QApplication bootstrap and one stepped-window builder, shared.

Two copies of the Qt bootstrap and four of the stepped-window builder each
carried their own forks of the same setup (tests/conftest.py,
tests/test_lazy_viewport.py, tests/test_mip_viewer.py,
tools/gen_seam_eyeball.py). Unlike qt_capture.py's five capture bodies these
were not byte-identical, so the merge needed a contract first.

Three of the differences are real and became parameters: `show` (one caller
measures a paint cycle it triggers itself and must not be shown), `size`, and
load-failure policy (skip in tests, exit in a tool).

Three were measured to be no-ops and dropped. `terrain_style_combo.
setCurrentText("Stepped")` is a same-text set on a combo _build_toolbar
already populated before connect(), and on_terrain_style_changed() early-
returns on a matching style, so it emitted nothing either way. One
processEvents() versus two unified upward on two: going 2 to 1 risks
flakiness a green run would not catch, going 1 to 2 only settles more.
QApplication(["pytest"]) versus QApplication(sys.argv[:1]) unified on a fixed
literal, so Qt can never consume a flag out of a real command line.

Three empirical facts the deleted copies carried, load-bearing here:

An unassigned `QApplication(...)` is collected by PyQt5, and the next
`ViewerWindow()` then aborts the interpreter with a Fatal Python error
rather than raising. That is why _QAPP below is a module global and not a
local.

`show()` must be called on the TOP-LEVEL window, never on `map_view`
directly. Showing a child widget alone never triggers a real paint cycle,
offscreen platform or not (confirmed empirically by
tests/test_lazy_viewport.py's own `_show_and_settle`).

Settings are pinned by assigning the settings MODULE GLOBALS, never through
`settings.set_elev_step_pct()` / `set_graphics_quality()`. Outside pytest
there is no `_isolated_settings` autouse fixture redirecting CONFIG_PATH, so
the real setters write straight through to the developer's own config.yaml.
That happened once already, to an ad-hoc debug snippet.

pytest is deliberately not imported at module level (qt_capture.py's
precedent: every third-party import here is lazy, inside a function), so a
refused scenario surfaces as ScenarioLoadError and each caller translates it
into `pytest.skip` or `SystemExit` itself.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

PYQT5_AVAILABLE = importlib.util.find_spec("PyQt5") is not None

_QAPP = None


class ScenarioLoadError(RuntimeError):
    """A scenario path that ViewerWindow.load_scenario() refused."""


def ensure_qapp() -> None:
    """Construct the process's one QApplication, once, before any
    ViewerWindow(). See the module docstring for why the reference is held
    in a global.

    QT_QPA_PLATFORM is set here rather than relying on any verify_*.py
    module-level side effect, since this runs before those are imported and
    QApplication() aborts immediately if it reaches for a display that does
    not exist. The argv is a fixed literal rather than `sys.argv[:1]`: Qt
    reads argv only for its own -style/-platform flags, the platform is set
    above anyway, and a literal stops Qt consuming a flag out of a real
    pytest or tool command line.
    """
    global _QAPP
    if not PYQT5_AVAILABLE or _QAPP is not None:
        return
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # Hard-set, not setdefault: a developer's HiDPI shell must not leak in.
    os.environ["QT_FONT_DPI"] = str(_qt_font_dpi(_test_dpi()))
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["descape"])
    _pin_bundled_font(app)
    _QAPP = app


# Only the DPI sweep (tests/test_font_dpi_sweep.py) sets this.
FONT_DPI_OVERRIDE_ENV = "DESCAPE_TEST_FONT_DPI"
DEFAULT_FONT_DPI = 96
BUNDLED_FONT = Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf"
# The local offscreen default before the pin, so existing layout numbers hold.
PINNED_POINT_SIZE = 12


def _test_dpi() -> int:
    return int(os.environ.get(FONT_DPI_OVERRIDE_ENV, DEFAULT_FONT_DPI))


def _qt_font_dpi(dpi: int) -> int:
    """QT_FONT_DPI for a test DPI. Qt's styles scale their metrics by the font
    DPI over 72 on macOS and over 96 elsewhere (qstylehelper.cpp), so macOS
    gets 3/4 of it: at 96 that is a real Mac's 72, where Fusion matches Linux."""
    return dpi * 3 // 4 if sys.platform == "darwin" else dpi


class FontPinError(RuntimeError):
    """The bundled test font could not be loaded or did not take effect."""


def _pin_bundled_font(app) -> None:
    """Make the app font the bundled DejaVu Sans at a fixed size, so text
    metrics no longer depend on the machine's fontconfig. CI's resolved
    family was ~4% wider than local, which clipped Global Victory by 24 px.
    Raises rather than falling back: a silent fallback is the exact failure
    this pin exists to remove."""
    from PyQt5.QtGui import QFont, QFontDatabase, QFontInfo

    font_id = QFontDatabase.addApplicationFont(str(BUNDLED_FONT))
    if font_id < 0:
        raise FontPinError(f"could not load the bundled test font {BUNDLED_FONT}")
    family = QFontDatabase.applicationFontFamilies(font_id)[0]
    font = QFont(family)
    # The pixel size PINNED_POINT_SIZE has at the test DPI, whatever QT_FONT_DPI macOS was given.
    font.setPointSizeF(PINNED_POINT_SIZE * _test_dpi() / _qt_font_dpi(_test_dpi()))
    app.setFont(font)
    resolved = QFontInfo(app.font()).family()
    if resolved != family:
        raise FontPinError(f"app font resolved to {resolved!r}, not the bundled {family!r}")


def show_and_settle(window, size: int | None = None) -> None:
    """Resize (if `size` is given), show the top-level window, and pump the
    event loop until the initial fitInView-on-open paint has happened.

    Pumps TWICE. The four merged copies split 2/2 on this and the plan
    unified upward: going 2 to 1 is a real risk that surfaces as flakiness
    rather than a deterministic failure, so a green run would not clear it,
    while going 1 to 2 only settles more.
    """
    from PyQt5.QtWidgets import QApplication

    if size is not None:
        window.resize(size, size)
    window.show()
    QApplication.processEvents()
    QApplication.processEvents()


def set_panel_width(window, width: int) -> None:
    """Drag the docked editor panel to `width` px (GH #64) and let the layout
    settle. Like the splitter it replaced, resizeDocks() clamps to the panel's
    floor and to the map's MIN_SPLIT_PANE."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    window.resizeDocks([window.panel_dock], [width], Qt.Horizontal)
    QApplication.processEvents()


def panel_width(window) -> int:
    """The editor panel's width; docked, the dock has no frame, so it is the page's too,
    unless the panel scrolls (a short column, TASK-750): then the bar takes its width from it."""
    return window.panel_dock.width()


_SETTLE_PASSES = 20


def settled_horizontal_scroll(area) -> str | None:
    """Pump `area` until its horizontal bar settles. None when it settles hidden with
    nothing to scroll; otherwise a plain-str report (a str so pytest never truncates it).

    Settled: on two consecutive `QTest.qWait(10)` passes the bar's visibility matches
    `maximum() > minimum()` and the range is unchanged. A column resize reaches it in two
    deferred hops, each a turn or more late:
    - QTreeView.columnResized() resets the range only from a 0 ms timer's updateGeometries()
      (the View table's _InfoTree.fit_columns() calls it itself);
    - rangeChanged reaches QAbstractScrollArea's show/hide slot through a queued connection.
    """
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QTreeView

    bar = area.horizontalScrollBar()
    previous = None
    settled_at = None
    for attempt in range(1, _SETTLE_PASSES + 1):
        QTest.qWait(10)
        state = (bar.isVisible(), bar.minimum(), bar.maximum())
        if state[0] == (state[2] > state[1]):
            if state == previous:
                settled_at = attempt
                break
            previous = state
        else:
            previous = None
    if settled_at is not None and not bar.isVisible() and bar.maximum() == 0:
        return None
    viewport = area.viewport()
    parts = [
        f"settled after {settled_at} passes" if settled_at is not None else f"not settled after {_SETTLE_PASSES}",
        f"viewport {viewport.width()}x{viewport.height()}",
        f"bar min {bar.minimum()} max {bar.maximum()} visible {bar.isVisible()}",
        f"vertical bar visible {area.verticalScrollBar().isVisible()}",
    ]
    if isinstance(area, QTreeView):
        header = area.header()
        widths = [header.sectionSize(c) for c in range(header.count()) if not header.isSectionHidden(c)]
        parts.append(f"header length {header.length()}, visible columns {widths}")
    return "; ".join(parts)


def stepped_window(
    path,
    *,
    elev_step_pct: int | None = None,
    graphics_quality: int | None = None,
    show: bool = True,
    size: int | None = None,
    placeholders: bool = False,
):
    """A real ViewerWindow with `path` loaded in Stepped mode, offscreen.

    `placeholders=True` opts the window in to placeholder paints across a
    level change before the load (TASK-031.25); every other window measures
    the real level, as the app did before it.

    elev_step_pct/graphics_quality, if given, are pinned via the settings
    module globals before ViewerWindow() is constructed (__init__ reads
    settings.get_window_size(), and _render_current() reads both of these).
    See the module docstring for why not the real setters.

    Raises ScenarioLoadError, after closing the window, if load_scenario()
    left `window.scenario` None.

    `show=False` returns the window unshown and unpumped, for a caller that
    must measure a paint cycle it triggers itself.

    Elevation View and View > Layers persist (GH #182), and so do the Tool
    Options row's Settings > Tools defaults, so all three are pinned to their
    defaults here: a caller without settings isolation would otherwise inherit
    the developer's last saved style, layers and tool defaults.

    Does NOT call terrain_style_combo.setCurrentText("Stepped"). Terrain
    Style is pinned to "stepped" above (ViewerWindow._terrain_style), and
    _build_toolbar sets the combo before connect(), so a later same-text set
    emits nothing; on_terrain_style_changed() also early-returns whenever
    the requested style matches the current one. Two of the merged copies
    did this and were asserting the default, not exercising a real switch. A
    caller that genuinely needs to drive a style change should go through
    "Flat" first.

    Caller must call window.edit_history.mark_saved() before window.close()
    (tests/conftest.py's close_window() does exactly that). See
    tools/verify_iso_viewer_pick.py's own finally block: closeEvent() calls
    _confirm_discard_changes(), which pops a modal QMessageBox on a dirty
    document and blocks forever offscreen with nothing to click it.
    """
    ensure_qapp()
    import descape.settings as settings_module
    from descape.viewer import ViewerWindow

    if elev_step_pct is not None:
        settings_module._elev_step_pct = elev_step_pct
    if graphics_quality is not None:
        settings_module._graphics_quality = graphics_quality
    settings_module._terrain_style = settings_module.TERRAIN_STYLE_DEFAULT
    settings_module._view_layers = dict(settings_module._DEFAULT_VIEW_LAYERS)
    settings_module._tool_option_overrides = {}  # Tool Options start at schema defaults

    window = ViewerWindow()
    if placeholders:
        window.set_placeholders_allowed(True)
    window.load_scenario(path)
    if window.scenario is None:
        window.close()
        raise ScenarioLoadError(f"{os.path.basename(str(path))} failed to load")
    if show:
        show_and_settle(window, size)
    return window
