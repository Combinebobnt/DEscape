"""Shared harness for the pytest migration of tools/verify_*.py.

Phase 1 scaffolding (see the migration plan): imports each verify_*.py
module and lets tests/test_legacy_adapter.py turn every check_* function
into an individually-named pytest test, with zero edits to the scripts
themselves. Module loading happens lazily, inside each test's own body
(via load_verify_module), not at collection time -- verify_iso_viewer_pick.py
and verify_copy_paste.py import PyQt5 at module level, and a collection-time
import failure there would take the whole session down instead of just the
gui-tier tests that actually need it.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from testkit import gate_budget, gc_amortize, qt_capture, qt_window, settings_isolation, tile_px, window_reaper, xdist_crash

# Helper modules the split test files import: rewritten like test files, so their asserts report values.
pytest.register_assert_rewrite("trigger_panel_helpers", "unit_edit_viewer_helpers")

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"

# TASK-509: at (2, 2) on blank the propagation alone leaves (5, 1) = 2 beside (6, 0) = 0;
# the repair raises (6, 0), its only write. Rows, y ascending.
ILLEGAL_STEP_HILL = (
    (4, 3, 2, 2, 2),
    (4, 3, 2, 1, 1),
    (4, 3, 2, 1, 0),
    (4, 3, 2, 1, 1),
    (4, 3, 2, 2, 2),
)
ILLEGAL_STEP_HILL_ANCHOR = (2, 2)
ILLEGAL_STEP_HILL_REPAIRED_TILE = (6, 0)


def illegal_step_hill_targets(ax: int, ay: int) -> list[tuple[int, int, int]]:
    return [(ax + x, ay + y, e) for y, row in enumerate(ILLEGAL_STEP_HILL) for x, e in enumerate(row)]


# Every pre-rendered zoom frame hit re-checks itself against a fresh render (TASK-031.71);
# _no_stale_preframe below fails the test that served a stale one. Set before descape imports.
os.environ.setdefault("DESCAPE_PREFRAME_CHECK", "1")

# Re-exported so the 85 existing `conftest.ensure_qapp()` call sites across
# 30 files, and test_lazy_viewport.py's `conftest.PYQT5_AVAILABLE`
# pytestmark, keep working unchanged; same posture as the
# scene_rect_to_array re-export below. The implementation now lives in
# testkit/ so tools/ scripts, which can't import conftest, can share it.
PYQT5_AVAILABLE = qt_window.PYQT5_AVAILABLE
ensure_qapp = qt_window.ensure_qapp


def differing_ranges(before: bytes, after: bytes) -> list[tuple[int, int]]:
    """Maximal [start, end) spans where two equal-length buffers differ.

    Promoted here rather than copied a fifth time -- test_trigger_write_path.py,
    test_options_write_path.py, test_diplomacy_write_path.py, and
    test_player_options_write_path.py each already hold their own private
    copy; new locality tests should import this one instead."""
    assert len(before) == len(after)
    ranges: list[tuple[int, int]] = []
    start = None
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if a != b and start is None:
            start = i
        elif a == b and start is not None:
            ranges.append((start, i))
            start = None
    if start is not None:
        ranges.append((start, len(before)))
    return ranges


def every_vocabulary_version() -> list[str]:
    """library_compat.vocabulary_versions() plus each pre-DE "legacy-X" key: what a sweep over every vocabulary loops."""
    from descape import library_compat

    legacy = sorted(
        library_compat.LEGACY_VOCABULARY_PREFIX + d.name[1:]
        for d in library_compat.LEGACY_VERSIONS_DIR.glob("v*")
        if library_compat.vocabulary_is_available(library_compat.LEGACY_VOCABULARY_PREFIX + d.name[1:])
    )
    return [*library_compat.vocabulary_versions(), *legacy]


def legacy_loaded(path: Path | None = None, game: str = "scn-aoc"):
    """A DE fixture loaded, then marked as a header-2 file of `game`'s band
    (a scenario_format label), as a real legacy load sets it; player_art is re-read under that format."""
    from descape import scenario_io
    from descape.scenario_format import AOC, AOK, HD, UP, ScenarioFormat

    loaded = scenario_io.load_map_and_units(path or scenario_io.BLANK_TEMPLATE_PATH)
    data = {AOK: "1.20", AOC: "1.22", UP: "1.23", HD: "1.26"}[game]
    loaded.source_format, loaded.structure_source = ScenarioFormat("1.21", 2, data, game, True), "legacy"
    loaded.player_art = scenario_io._player_art_or_none(loaded)
    return loaded


@functools.cache
def symlinks_supported() -> bool:
    """False for a Windows user without the symlink privilege (unelevated, no
    Developer Mode). CI runners can create them, so a skip there is a finding."""
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "target"
        target.write_bytes(b"")
        try:
            (Path(d) / "link").symlink_to(target)
        except (OSError, NotImplementedError):
            return False
    return True


requires_symlinks = pytest.mark.skipif(not symlinks_supported(), reason="this OS user cannot create symlinks")


def symlink_loop(tmp_path: Path) -> Path:
    """loop-a -> loop-b -> loop-a, returning loop-a."""
    a, b = tmp_path / "loop-a", tmp_path / "loop-b"
    a.symlink_to(b)
    b.symlink_to(a)
    return a


def resolve_like_py313(monkeypatch) -> None:
    """Python 3.13+'s non-strict Path.resolve() on a loop: no raise, and a ".."
    applied as text. Lets a loop-refusal test pin the stat check on CI's 3.11."""
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: Path(os.path.normpath(self.absolute())))


# -- GH #148: a fake install with portraits and stat icons, for the unit cards --

_UNIT_RED = (200, 10, 10, 255)
_BUILDING_GREEN = (10, 200, 10, 255)
_STAT_ICON_FILES = ("hp", "damage", "armor", "range-armor", "range")


def _fake_install(tmp_path):
    """Archer's unit portrait (017), a Castle portrait in buildings/ (007) and,
    as a trap, a unit portrait 007 too; plus the five stat icons at 66 px."""
    from PIL import Image

    ingame = tmp_path / "AoE2DE" / "widgetui" / "textures" / "ingame"
    for folder in ("units", "buildings", "staticons"):
        (ingame / folder).mkdir(parents=True)
    Image.new("RGBA", (32, 32), _UNIT_RED).save(ingame / "units" / "017_50730.DDS", format="DDS")
    Image.new("RGBA", (32, 32), _UNIT_RED).save(ingame / "units" / "007_50730.DDS", format="DDS")
    Image.new("RGBA", (32, 32), _BUILDING_GREEN).save(ingame / "buildings" / "007_castle.DDS", format="DDS")
    for name in _STAT_ICON_FILES:
        Image.new("RGBA", (66, 66), (30, 60, 90, 255)).save(ingame / "staticons" / f"{name}.png")
    return tmp_path / "AoE2DE"


class ManualExecutor:
    """A catalog_thumbs.ThumbLoader executor that holds each submitted decode until the test runs it."""

    def __init__(self):
        self.submitted: list[tuple] = []

    def submit(self, fn, *args):
        from concurrent.futures import Future

        future = Future()
        self.submitted.append((fn, args, future))
        return future

    def run(self, index: int) -> None:
        fn, args, future = self.submitted[index]
        future.set_result(fn(*args))

    def icons(self) -> list[int]:
        return [args[2] for _fn, args, _future in self.submitted]


def settle_thumbs(loader, timeout: float = 5.0) -> None:
    """Pumps events until a catalog_thumbs.ThumbLoader has answered everything
    asked of it: portraits decode on a worker thread (GH #68)."""
    import time

    from PyQt5.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    QApplication.processEvents()
    while not loader.idle():
        assert time.monotonic() < deadline, "the thumbnail loader never went idle"
        time.sleep(0.002)
        QApplication.processEvents()
    QApplication.processEvents()


def hide_install(monkeypatch) -> None:
    """A texture stand-in (a patched get_terrain_texture_array) serves only a terrain with no real file,
    so a test serving one hides AOE2DE_INSTALL_PATH, which outranks the config.yaml this file hides."""
    from descape import asset_source

    monkeypatch.delenv("AOE2DE_INSTALL_PATH", raising=False)
    asset_source.clear_install_caches()


@pytest.fixture
def fake_install(tmp_path):
    from descape import asset_source

    asset_source.set_install_path_override(_fake_install(tmp_path))
    yield
    asset_source.set_install_path_override(None)


@pytest.fixture
def one_elev_step(monkeypatch):
    """Stepped and Sloped at one stop, Stepped's default, for a test that compares Sloped against
    Stepped's geometry: each style has its own setting since GH #288, so two defaults give two canvases."""
    from descape import iso_geometry, settings

    monkeypatch.setattr(settings, "_elev_step_pct", iso_geometry.ELEV_STEP_DEFAULT_PCT)
    monkeypatch.setattr(settings, "_sloped_elev_step_pct", iso_geometry.ELEV_STEP_DEFAULT_PCT)


# GH #372: the Archer's own portrait for one civ, a blue one beside GAIA's red 017.
CIV_PORTRAIT_CIV = 46
CIV_PORTRAIT_ICON = 613
CIV_PORTRAIT_BLUE = (10, 10, 200, 255)


@pytest.fixture()
def archer_civ_portrait(fake_install, monkeypatch):
    """The fake install plus a portrait 613 that the Archer (4) shows for civ 46 only."""
    from PIL import Image

    from descape import asset_source, object_catalog

    units = asset_source.get_install_path() / "widgetui" / "textures" / "ingame" / "units"
    Image.new("RGBA", (32, 32), CIV_PORTRAIT_BLUE).save(units / f"{CIV_PORTRAIT_ICON}_50730.DDS", format="DDS")
    asset_source.clear_install_caches()
    real = object_catalog._dat_entry

    def entry(section, id_):
        row = real(section, id_)
        if section == "objects" and id_ == 4:
            row = {**row, "civ_icons": {str(CIV_PORTRAIT_CIV): CIV_PORTRAIT_ICON}}
        return row

    monkeypatch.setattr(object_catalog, "_dat_entry", entry)
    return CIV_PORTRAIT_CIV


# The committed table names the Archer (4) for each antiquity civ by one string id, the Bowman.
ATHENIANS, BOWMAN_STRING = 47, 405052


@pytest.fixture()
def athenian_bowman(monkeypatch):
    """The install string the committed Athenian Archer id names, with no install: "Bowman"."""
    from descape import asset_source

    real = asset_source.resource_string
    monkeypatch.setattr(asset_source, "resource_string", lambda key, lang=None: "Bowman" if key == BOWMAN_STRING else real(key, lang))
    return ATHENIANS


# Re-exported so the many existing `conftest.scene_rect_to_array(...)` call
# sites keep working; the implementation now lives in testkit/ so tools/
# scripts, which can't import conftest, can share it. See that module for
# why the 1:1 and zoom-parametrized captures stay separate functions.
scene_rect_to_array = qt_capture.scene_rect_to_array


@pytest.fixture
def rotating_install(tmp_path, monkeypatch):
    """A synthetic install where a turn is visible: the male and female
    villager (83, 293) store one differently coloured frame per facing, the
    oak (349) one per variant, and each stone gate orientation (64 and its
    siblings) its own colour. Warms _wall_consts first: patching graphic_map
    before a hover would cache an empty wall set for the xdist worker."""
    from descape import asset_source, unit_sprites, viewer_unit_place
    from descape.gate_orientation import orientation_siblings

    from test_unit_sprites import build_sld

    viewer_unit_place._wall_consts.cache_clear()
    assert viewer_unit_place._wall_consts(), "the real wall set must be cached before the patch"
    graphics = tmp_path / unit_sprites.GRAPHICS_SUBPATH
    graphics.mkdir(parents=True)
    table: dict[int, dict] = {}

    def add(const, frames, colour_base=0, **extra):
        name = f"t_rotate_{const}_x1"
        # No team-colour mask: it would paint over the per-frame colour that tells frames apart.
        art = build_sld(frames, canvas=16, colour_base=colour_base, playercolor=False)
        (graphics / f"{name}.sld").write_bytes(art)
        table[const] = {"graphic_id": const, "file_name": name, "angle_count": frames,
                        "mirroring_mode": 0, "frame_count": 1, **extra}

    add(83, 16)
    add(293, 16, colour_base=11)
    add(349, 42, colour_base=3, rotation_is_variant=True)
    for i, const in enumerate(orientation_siblings(64)):
        add(const, 1, colour_base=5 * i + 1)
    monkeypatch.setattr(unit_sprites, "graphic_map", lambda: table)
    asset_source.set_install_path_override(tmp_path)
    unit_sprites.clear_caches()
    yield tmp_path
    asset_source.set_install_path_override(None)
    unit_sprites.clear_caches()


class UnexpectedWarning(AssertionError):
    """A window factory's _warn: the real QMessageBox blocks forever offscreen (TASK-077)."""


def _raise_on_warn(window):
    def warn(title: str, text: str) -> None:
        raise UnexpectedWarning(f"{title}: {text}")

    # Tests that expect a warning replace window._warn with their own recorder.
    window._warn = warn
    return window


def stepped_window(
    path,
    *,
    elev_step_pct: int | None = None,
    graphics_quality: int | None = None,
    show: bool = True,
    size: int | None = None,
    placeholders: bool = False,
):
    """A real, shown ViewerWindow with `path` loaded in Stepped mode,
    offscreen -- the setup every gui-tier seam test needs, factored out
    because tests/test_seam_line.py's own module docstring names this
    exact gap ("nothing in this file mechanically guards" the geometry
    <-> render link) as the reason that file couldn't close it alone.

    The implementation is testkit.qt_window.stepped_window(); this is the
    pytest edge that turns its ScenarioLoadError into a skip. See that
    module for the settings-module-globals rule, the Stepped-combo no-op,
    and the mark_saved()-before-close() requirement."""
    try:
        window = qt_window.stepped_window(
            path,
            elev_step_pct=elev_step_pct,
            graphics_quality=graphics_quality,
            show=show,
            size=size,
            placeholders=placeholders,
        )
    except qt_window.ScenarioLoadError as exc:
        pytest.skip(str(exc))
    return _raise_on_warn(window)


def shown_window(width: int = 1200, height: int = 800):
    """An empty, shown ViewerWindow (1200x800 unless told otherwise) -- no
    scenario loaded. For tests that drive the window's own chrome (menus,
    undo stack, panels) and open a document themselves, or not at all.
    show() + processEvents() matters for anything reading a splitter or
    other geometry: on an unshown window those assertions test Qt's layout
    fallback, not the code under test."""
    from PyQt5.QtWidgets import QApplication

    from descape.viewer import ViewerWindow

    ensure_qapp()
    window = _raise_on_warn(ViewerWindow())
    window.resize(width, height)
    window.show()
    QApplication.processEvents()
    return window


def blank_window(load: bool = True):
    """A ViewerWindow with the blank template loaded, never shown. Pass
    load=False for the same window with no document, which is how the
    has-a-map gating on toolbar and menu actions gets tested."""
    from descape.scenario_io import BLANK_TEMPLATE_PATH
    from descape.viewer import ViewerWindow

    ensure_qapp()
    window = _raise_on_warn(ViewerWindow())
    if load:
        window.load_scenario(BLANK_TEMPLATE_PATH)
        assert window.scenario is not None, "blank template failed to load"
    return window


def terrain_edit_window():
    """blank_window() switched into Terrain mode -- the starting point for
    every paint/fill/param test."""
    window = blank_window()
    window.mode_combo.setCurrentText("Terrain")
    return window


def shown_terrain_window(width: int = 1200, height: int = 800):
    """terrain_edit_window(), but shown and processed -- what
    tests/test_toolbar_overflow.py needs and no existing fixture gives it.
    shown_window() has no map (View mode, nothing to paint), and
    terrain_edit_window() is built on blank_window(), documented as never
    shown -- geometry/sizeHint()-driven assertions on an unshown window test
    Qt's layout fallback, not real behaviour. resize() + processEvents()
    twice: once for the show to settle, once for the resize to take."""
    from PyQt5.QtWidgets import QApplication

    window = terrain_edit_window()
    window.show()
    QApplication.processEvents()
    window.resize(width, height)
    QApplication.processEvents()
    return window


def dialog_and_window():
    """An empty ViewerWindow (never shown) and a SettingsDialog built on it."""
    from descape.settings_dialog import SettingsDialog
    from descape.viewer import ViewerWindow

    ensure_qapp()
    window = _raise_on_warn(ViewerWindow())
    return SettingsDialog(window), window


def bump_ui_font_to_max(dialog) -> None:
    """A live Appearance > UI font size change to the maximum, applied now rather than on its timer."""
    from PyQt5.QtWidgets import QApplication

    from descape import settings

    dialog.ui_font_size_spin.setValue(settings.UI_FONT_SIZE_MAX)
    dialog._ui_font_apply_timer.stop()
    dialog._apply_ui_font()
    for _ in range(4):
        QApplication.processEvents()


def choose_display_mode(view, mode: str) -> None:
    """A user's pick in a catalog's display dropdown (GH #195): `activated`, as choosing an item emits."""
    combo = view.display_combo
    index = combo.findData(mode)
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def display_mode_enabled(view, mode: str) -> bool:
    combo = view.display_combo
    return combo.model().item(combo.findData(mode)).isEnabled()


def close_window(window) -> None:
    """Close without the dirty-document modal. Same requirement
    stepped_window() documents: closeEvent() -> _confirm_discard_changes()
    pops a QMessageBox that blocks forever offscreen, and that prompt commits
    a focused field first, so this commits it before mark_saved(). A live
    macro recording is dropped too: its save prompt would block the same way."""
    window._macro_recorder.stop()
    window._commit_focused_field()
    window.edit_history.mark_saved()
    window.close()


def menu_items(menu, path: str):
    """(path, action) for every non-separator action under `menu`, submenus included."""
    for action in menu.actions():
        if action.isSeparator():
            continue
        where = f"{path} > {action.text()}"
        yield where, action
        if action.menu() is not None:
            yield from menu_items(action.menu(), where)


@contextlib.contextmanager
def restoring_app_theme():
    """Yields the shared QApplication, then puts back all that viewer_dialogs.
    apply_theme() changes on it: style, app palette, the QPushButton class
    palette and the cached _LIGHT_PALETTE (cleared here, so the test captures
    its own). A theme left applied recolours every later test's widgets on
    that worker.

    Qt has no call that removes a class palette, so the one saved at setup
    (the app palette itself when none was set) is set back explicitly, after
    the app palette: an app palette equal to the live one clears nothing."""
    from PyQt5.QtGui import QPalette
    from PyQt5.QtWidgets import QApplication

    from descape import gc_hold, viewer_dialogs

    ensure_qapp()
    app = QApplication.instance()
    saved_palette = QPalette(app.palette())
    saved_class_palette = QPalette(QApplication.palette("QPushButton"))
    saved_style = app.style().objectName()
    saved_light = viewer_dialogs._LIGHT_PALETTE
    viewer_dialogs._LIGHT_PALETTE = None
    try:
        yield app
    finally:
        viewer_dialogs._LIGHT_PALETTE = saved_light
        # Under apply_theme()'s gc pause: a gc in a changeEvent here can delete a widget mid-broadcast too.
        with gc_hold.paused():
            app.setStyle(saved_style)
            app.setPalette(saved_palette)
            app.setPalette(saved_class_palette, "QPushButton")


def viewport_pos(map_view, tile_x: int, tile_y: int):
    """Viewport-space centre of tile (x, y), for synthesizing mouse events
    in Flat mode. Stepped/Sloped need the projection, not _tile_pixels --
    see tests/test_ruler_viewer.py's own style-aware version."""
    from PyQt5.QtCore import QPointF

    tile_px = map_view._tile_pixels
    scene_pt = QPointF((tile_x + 0.5) * tile_px, (tile_y + 0.5) * tile_px)
    return QPointF(map_view.mapFromScene(scene_pt))


def polygon_viewport_pos(map_view, tile_x: int, tile_y: int):
    """Viewport-space centre of tile (x, y)'s real footprint polygon, so it is
    correct in every terrain style. A different function from viewport_pos()
    above, which is tile-pixel arithmetic and Flat-only."""
    from PyQt5.QtCore import QPointF

    polygon = map_view._tile_polygon(tile_x, tile_y)
    assert polygon is not None, f"no footprint for ({tile_x}, {tile_y})"
    return QPointF(map_view.mapFromScene(polygon.boundingRect().center()))


def mouse_event(kind, pos, button, buttons):
    """A synthetic QMouseEvent with no keyboard modifiers, for driving
    MapView's own handlers directly. Promoted here from four byte-identical
    private copies (test_region_select.py, test_fill_tool.py,
    test_brush_stroke.py, test_ruler_viewer.py); the 2026-08-28 sweep that
    promoted viewport_pos() above scoped only two of those files and left
    this one behind. Callers that need modifiers construct their own.

    Not paired with viewport_pos() above, and neither is polygon_viewport_pos():
    those are position helpers, this only builds the event."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QMouseEvent

    return QMouseEvent(kind, pos, button, buttons, Qt.NoModifier)


_FONT_REFERENCE_TEXT = "Global Victory: Standard"


def pytest_configure(config) -> None:
    """Fires the font/DPI pin at session start, ahead of any fixture. Not left
    to pytest_report_header: `--no-header` skips that hook."""
    xdist_crash.fail_fast_on_worker_crash(config)
    from descape import outline_chunks

    # Every fast outline plan is checked against a full diff (TASK-031.78).
    outline_chunks.CROSS_CHECK = True
    if PYQT5_AVAILABLE:
        ensure_qapp()
    # A CI runner can create symlinks, so requires_symlinks skipping there would hide hard-rule guards.
    if os.environ.get("GITHUB_ACTIONS") == "true" and not symlinks_supported():
        raise pytest.UsageError("this CI runner cannot create symlinks; requires_symlinks would skip hard-rule tests")


def pytest_report_header(config) -> list[str]:
    """Record the tile-size mode and resolved test font metrics in the run header."""
    mode = "default for all tests" if config.getoption(tile_px.DEFAULT_TILE_OPTION) else "32 px for opted-in quick tests only"
    header = [f"base tile pixels: {mode}"]
    if not PYQT5_AVAILABLE:
        return header
    from PyQt5.QtGui import QFontInfo, QFontMetrics
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    info = QFontInfo(app.font())
    dpi = app.primaryScreen().logicalDotsPerInch()
    advance = QFontMetrics(app.font()).horizontalAdvance(_FONT_REFERENCE_TEXT)
    header.append(
        f"test font: {info.family()} {info.pointSize()}pt, logical DPI {dpi:g}, "
        f"{_FONT_REFERENCE_TEXT!r} = {advance} px"
    )
    return header


def pytest_addoption(parser):
    parser.addoption(
        "--scenario-dir",
        action="store",
        default=None,
        help="Directory of .aoe2scenario files for the corpus tier (default: "
        "examples/ next to this repo). verify_copy_paste.py originally kept "
        "this overridable so it still runs from a worktree with no examples/ "
        "of its own; this option carries that forward for the whole suite.",
    )
    parser.addoption(
        "--data-mod-dir",
        action="store",
        default=None,
        help="A data mod's folder (Galactic Battlegrounds Test - Data) for "
        "tests/test_data_mod_side_corpus.py, which skips without it.",
    )
    parser.addoption(
        "--aoe1-dir",
        action="store",
        default=None,
        help="An Age of Empires (1997) + Rise of Rome install for the corpus items of "
        "tests/test_aoe1_corpus.py (its scenario/ and campaign/ folders), test_dat37.py "
        "and test_classic_game_root.py (its .dat files), which skip without it.",
    )
    parser.addoption(
        "--aoede-dir",
        action="store",
        default=None,
        help="An Age of Empires: Definitive Edition install root for the corpus items of "
        "tests/test_dat45.py (its Data/empires.dat), tests/test_slp_de.py and tests/test_aoede_art.py "
        "(its Assets/SLP and Assets/Palettes) and tests/test_aoede_tables.py (every generator's "
        "aoede tables), which skip without it.",
    )
    parser.addoption(
        "--corpus-full",
        action="store_true",
        default=False,
        help="Run the corpus/slow items against every file in the scenario "
        "dir instead of the CORPUS_SUBSET_NAMES subset (the default, for "
        "scoped runs with -k). run_full_tests passes it.",
    )
    parser.addoption(
        tile_px.DEFAULT_TILE_OPTION,
        action="store_true",
        help="Use default base tile pixels even for opted-in quick render oracles. run_full_tests passes it.",
    )


@pytest.fixture(autouse=True)
def _quick_render_tile_px(request, monkeypatch):
    markers = {mark.name for mark in request.node.iter_markers()}
    if tile_px.use_half_tile_px(markers, default_tile_px=request.config.getoption(tile_px.DEFAULT_TILE_OPTION)):
        tile_px.set_half_tile_px(monkeypatch)


# A small cross-section of real map-size bands from examples/ (120/144/
# 168/200/220/240/480 -- see README.md's "File > New Map" section for the
# full confirmed-size list), including the 480x480 outlier that dominates
# full-corpus runtime the most (O(pixels) render comparisons). This is the
# scope of a bare `-m corpus` run (no flag needed), the corpus subset for
# scoped runs -- pass --corpus-full for the complete corpus. Deliberately
# small and hand-picked, not "first N files sorted", so it stays a real cross-section rather than an arbitrary
# prefix if examples/ gains or loses files. Update by hand if that
# cross-section stops feeling representative -- there's no formula
# generating this list. It also carries one old scenario version: the 1.37
# file is the only one corpus-wide that the Number of Players gate refuses,
# which test_verify_player_count_block_across_the_corpus needs.
CORPUS_SUBSET_NAMES = frozenset(
    {
        "0_June_Event_Scenario.aoe2scenario",  # 200x200, scenario 1.37
        "2_Joan_coop_1_v0_13.aoe2scenario",  # 144x144
        "C2_ElCid_coop_1_v0_16.aoe2scenario",  # 120x120
        "F7_2_Dos Pilas (648).aoe2scenario",  # 480x480, the stress outlier
    }
)


# tools/gen_test_map.py's output: the quick suite's (`test_map`) `scenario_path`
# param of every per-file test that no longer carries `corpus` (pytest_generate_tests).
TEST_MAP_PATH = ROOT / "tests" / "fixtures" / "test_map_240x240.aoe2scenario"
# The same map opened and saved once in the AoE2:DE 1.59 editor; never regenerated.
TEST_MAP_RESAVE_PATH = ROOT / "tests" / "fixtures" / "test_map_game_resave.aoe2scenario"
# The test map exactly as the game re-saved it into TEST_MAP_RESAVE_PATH (commit
# ff8f9c96's generator output), frozen for the structure-inference backtests.
TEST_MAP_RESAVE_SOURCE_PATH = ROOT / "tests" / "fixtures" / "test_map_resave_source.aoe2scenario"


def _scenario_dir(config: pytest.Config) -> Path:
    override = config.getoption("--scenario-dir")
    return Path(override) if override else ROOT / "examples"


def _corpus_files(config: pytest.Config) -> list[Path]:
    files = sorted(_scenario_dir(config).glob("*.aoe2scenario"))
    if not config.getoption("--corpus-full"):
        files = [f for f in files if f.name in CORPUS_SUBSET_NAMES]
    return files


def _corpus_description(config: pytest.Config) -> str:
    """Human-readable source description for skip messages -- distinguishes
    "the scenario dir itself is empty" from "the corpus subset filter left
    nothing, because none of CORPUS_SUBSET_NAMES exist here", which look
    identical from _corpus_files() alone."""
    base = str(_scenario_dir(config))
    if not config.getoption("--corpus-full"):
        return f"{base} (corpus subset: looking for {sorted(CORPUS_SUBSET_NAMES)} -- pass --corpus-full for the complete corpus)"
    return base


def require_reference_corpus(config: pytest.Config) -> None:
    """Skips a check whose counts or thresholds were measured on this repo's
    examples/ corpus, when --scenario-dir points at other scenarios that
    cannot be expected to meet them."""
    if _scenario_dir(config).resolve() != (ROOT / "examples").resolve():
        pytest.skip(f"counts measured on examples/; --scenario-dir is {_scenario_dir(config)}")


@pytest.fixture
def corpus_files(request: pytest.FixtureRequest) -> list[Path]:
    """The 'files' family: checks that take the whole corpus at once."""
    files = _corpus_files(request.config)
    if not files:
        pytest.skip(f"no .aoe2scenario files in {_corpus_description(request.config)}")
    return files


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """The 'path'/'path_tmp' families: parametrizes any test that declares a
    `scenario_path` argument, one instance per real corpus file. A missing
    corpus produces one explicitly-skipped instance rather than silently
    collecting zero tests, so an empty examples/ still shows up as a named
    skip instead of just vanishing from the run.

    A test that still carries `corpus` (function, class or module mark) gets
    only that. Any other test runs first on the generated test map (id
    `map240`) and its game resave (id `test_map_game_resave`), both marked
    `test_map`, then on each corpus file with `corpus` on that param alone,
    so the quick suite runs the map items and `-m corpus` runs the files
    as before."""
    if "scenario_path" not in metafunc.fixturenames:
        return
    files = _corpus_files(metafunc.config)
    reason = f"no .aoe2scenario files in {_corpus_description(metafunc.config)}"
    if metafunc.definition.get_closest_marker("corpus"):
        if not files:
            metafunc.parametrize(
                "scenario_path", [pytest.param(None, marks=pytest.mark.skip(reason=reason), id="no-corpus")]
            )
            return
        metafunc.parametrize("scenario_path", files, ids=[f.name for f in files])
        return
    params = [
        pytest.param(TEST_MAP_PATH, marks=pytest.mark.test_map, id="map240"),
        pytest.param(TEST_MAP_RESAVE_PATH, marks=pytest.mark.test_map, id="test_map_game_resave"),
    ]
    if files:
        params += [pytest.param(f, marks=pytest.mark.corpus, id=f.name) for f in files]
    else:
        params.append(pytest.param(None, marks=[pytest.mark.corpus, pytest.mark.skip(reason=reason)], id="no-corpus"))
    metafunc.parametrize("scenario_path", params)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items) -> None:
    """Marks `test_map` on any item parametrized with a test map file (a
    tests/fixtures/ glob, say), before -m deselects, so `-m test_map`
    selects it like the map items pytest_generate_tests makes."""
    names = {TEST_MAP_PATH.name, TEST_MAP_RESAVE_PATH.name, TEST_MAP_RESAVE_SOURCE_PATH.name}
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec and any(isinstance(v, Path) and v.name in names for v in callspec.params.values()):
            item.add_marker(pytest.mark.test_map)
    _thin_to_quick_keeps(items, whole=_collected_whole(config))


def _collected_whole(config) -> bool:
    """False when node ids or --lf narrowed collection before this hook, so a keep may legitimately match nothing."""
    if config is None:
        return True
    return not config.getoption("lf", False) and not any("::" in str(a) for a in config.args)


def _thin_to_quick_keeps(items, whole: bool = True) -> None:
    """Marks `slow` every param combination of a `quick_keep`-marked test that
    no `quick_keep(**params)` names (tests/README.md, "Thinned to the full
    suite"). A key the test has no param for is a usage error, and so, on a
    whole collection, is a keep that matches none of its test's combinations."""
    hits: dict[tuple[str, int], int] = {}
    for item in items:
        keeps = [m.kwargs for m in item.iter_markers("quick_keep")]
        callspec = getattr(item, "callspec", None)
        if not keeps or callspec is None:
            continue
        function_id = item.nodeid.split("[", 1)[0]
        kept = False
        for index, keep in enumerate(keeps):
            unknown = set(keep) - set(callspec.params)
            if unknown:
                raise pytest.UsageError(f"{item.nodeid}: quick_keep names no param {sorted(unknown)}")
            hit = all(callspec.params[k] == v for k, v in keep.items())
            hits[function_id, index] = hits.get((function_id, index), 0) + hit
            kept = kept or hit
        if not kept:
            item.add_marker(pytest.mark.slow)
    dead = [f"{function_id} keep #{index + 1}" for (function_id, index), n in hits.items() if not n]
    if whole and dead:
        raise pytest.UsageError(f"quick_keep matches none of its test's params: {', '.join(dead)}")


_MODULE_CACHE: dict[str, object] = {}


def load_verify_module(name: str):
    """Imports tools/<name>.py by file path -- tools/ has no __init__.py, so
    this isn't a package import, matching how each script already resolves
    its own sibling imports via sys.path.insert(0, ROOT) at module level.

    Skips (doesn't error) if the file is already gone: Ordering step 8
    deletes verify scripts one at a time as each clears its own Commit B,
    before step 9 deletes this adapter -- during that window a script this
    adapter still has manifest/test entries for may no longer exist on
    disk. A clean, named skip (surfaced by pytest_terminal_summary below)
    is the point, not a FileNotFoundError spray across every one of that
    script's parametrized instances."""
    if name in _MODULE_CACHE:
        return _MODULE_CACHE[name]
    path = TOOLS_DIR / f"{name}.py"
    if not path.is_file():
        pytest.skip(f"{path.name} has already been migrated and deleted -- see migration_manifest.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered in sys.modules before exec: dataclasses' own machinery
    # (SyntheticTile/SyntheticUnit etc. in these scripts) looks up
    # sys.modules[cls.__module__] and crashes on a module that was never
    # registered there.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[name] = module
    return module


@pytest.fixture(autouse=True)
def _temp_files_in_tmp_path(tmp_path):
    """TASK-606: tempfile, and every subprocess through the inherited TMPDIR, writes under the
    test's own tmp_path, which pytest removes once the test passes (pytest.ini), never the shared TMPDIR.
    Its own MonkeyPatch, so a test's monkeypatch.undo() can't drop it mid-test."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TMPDIR", str(tmp_path))
        mp.setattr(tempfile, "tempdir", None)
        yield


@pytest.fixture(autouse=True)
def _no_perf_trace_hooks_left():
    """A traced ViewerWindow installs perf_trace's gc hook and the stall
    watchdog; neither may outlive the test that turned them on."""
    yield
    from descape import perf_trace

    perf_trace.set_gc_hook(False)
    if "descape.viewer_canvas" in sys.modules:
        sys.modules["descape.viewer_canvas"].set_stall_watchdog(False)


@pytest.fixture(autouse=True)
def _no_unapplied_settings_prompt(request, monkeypatch):
    refuse_unapplied_settings_prompt(request.node, monkeypatch)


def refuse_unapplied_settings_prompt(node, monkeypatch) -> None:
    """GH #191: Settings' unapplied-changes prompt is modal and would block forever offscreen,
    so a test that closes a dirty dialog through reject() (Esc, the title-bar X) fails at once
    instead. A test that wants the prompt patches SettingsDialog._ask_unapplied, which shadows this;
    the real one is the patch's __wrapped__. Only a gui test, or one after the module loaded,
    is patched, so a Qt-free test never imports the dialog. So a test that dirties a SettingsDialog
    must carry the gui mark, or it can be the first in its worker and get the real modal prompt."""
    loaded = "descape.settings_dialog_apply" in sys.modules
    if PYQT5_AVAILABLE and (loaded or node.get_closest_marker("gui") is not None):
        from descape.settings_dialog_apply import _SettingsDialogApplyMixin

        def refuse(_dialog):
            raise AssertionError("Settings asked about unapplied changes: patch SettingsDialog._ask_unapplied")

        refuse.__wrapped__ = vars(_SettingsDialogApplyMixin)["_ask_unapplied"]
        monkeypatch.setattr(_SettingsDialogApplyMixin, "_ask_unapplied", refuse)


@pytest.fixture(autouse=True)
def _aoe2_dataset(tmp_path):
    """GH #67: every test starts and ends with the AoE2 game data active, and no data mod (GH #58).
    TASK-486: likewise the built-in trigger section-header rule. Takes tmp_path so its teardown,
    which may reload a data mod's tables from the test's tmp_path, runs before pytest removes it."""
    from descape import game_dataset, trigger_organize

    game_dataset.set_active(game_dataset.AOE2)
    game_dataset.set_data_mod(None)
    trigger_organize.set_divider_rule(trigger_organize.DEFAULT_DIVIDER_RULE)
    yield
    game_dataset.set_active(game_dataset.AOE2)
    game_dataset.set_data_mod(None)
    trigger_organize.set_divider_rule(trigger_organize.DEFAULT_DIVIDER_RULE)
    if "descape.player_fields" in sys.modules:
        # GH #263: grows for the process by design, so one test's mod tokens must not reach the next.
        sys.modules["descape.player_fields"]._SESSION_MOD_TOKENS.clear()


@pytest.fixture(autouse=True)
def _no_stubbed_graphic_map_caches_left():
    """Many tests stub unit_sprites.graphic_map; a window built under one caches
    cliff_catalog.families() from the fake table (every cliff its own one-piece
    family) for the rest of the xdist worker. Dropped after every test (~5 ms to refill),
    with suffixes(), which is built from it: a warm suffixes() left families() cold (TASK-709).
    Likewise object_orientation's groups, which lose the DE bridge pieces when
    bridge_piece_frames.covers() reads a stub (~40 ms to refill, only when next used).
    Those are cleared on both sides: this teardown runs before monkeypatch undoes the stub."""
    _clear_orientation_groups()
    yield
    if "descape.cliff_catalog" in sys.modules:
        sys.modules["descape.cliff_catalog"].families.cache_clear()
        sys.modules["descape.cliff_catalog"].suffixes.cache_clear()
    _clear_orientation_groups()


def _clear_orientation_groups() -> None:
    if "descape.object_orientation" in sys.modules:
        orientation = sys.modules["descape.object_orientation"]
        for cached in (orientation.groups, orientation._group_by_const, orientation._unturned_wooden):
            cached.cache_clear()


@pytest.fixture(autouse=True)
def _no_mask_queue_left():
    """TASK-031.94: an installed layer mask queue turns every later live paint in the worker
    asynchronous (fallback pixels for a cold mask). Fails the test that left one, after removing it."""
    yield
    module = sys.modules.get("descape.mask_queue")
    if module is None or module.installed() is None:
        return
    module.installed().shutdown()
    module.install(None)
    pytest.fail("a layer mask queue was left installed: mask_queue.install(None) when done")


@pytest.fixture(autouse=True)
def _no_first_parse_runner_left():
    """TASK-357: the last ViewerWindow built owns scenario_io's first-parse runner until it
    closes, so a window a test never closed would run a later test's Qt-free parse (dialog, freeze)."""
    yield
    if "descape.scenario_io" in sys.modules:
        sys.modules["descape.scenario_io"].set_first_parse_runner(None)


@pytest.fixture(autouse=True)
def _no_stale_preframe():
    """Fails a test in which a pre-rendered zoom frame hit differed from a
    render of the live paint (zoom_preframe.check_hit(): an edit changed
    pixels without re-stamping a chunk, or the key left out a paint input)."""
    yield
    module = sys.modules.get("descape.zoom_preframe")
    if module is None or not module.check_failures:
        return
    failures, module.check_failures[:] = list(module.check_failures), []
    pytest.fail("; ".join(failures))


@pytest.fixture(autouse=True)
def _no_gc_hold_left():
    """A warm started under the shared QApplication engages descape.gc_hold;
    its raised threshold2 would otherwise stop full collections for the rest
    of the worker's session."""
    yield
    if "descape.gc_hold" in sys.modules:
        sys.modules["descape.gc_hold"].reset()
    # A wheel test's input stamp would put a later tick-counting test on the input budget (TASK-031.80).
    if "descape.level_warm" in sys.modules:
        sys.modules["descape.level_warm"]._last_input = None


@pytest.fixture(autouse=True)
def _no_mouse_button_left_held():
    """QApplication.mouseButtons() is process-global, and every warm tick backs
    off while it reads a held button (_IdleTimerDriver._held_backoff). On Qt
    5.15 QTest.mouseDClick() sets the button and sends no closing release, so
    one double-click test stalled every later warm on its xdist worker
    (TASK-005). Fails the test that left a button held, after releasing it.

    Reads QGuiApplication's, which no test monkeypatches (several patch
    QApplication.mouseButtons and may not have undone it yet here)."""
    yield
    widgets = sys.modules.get("PyQt5.QtWidgets")
    if widgets is None or widgets.QApplication.instance() is None:
        return
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QGuiApplication
    from PyQt5.QtTest import QTest

    held = int(QGuiApplication.mouseButtons())
    if not held:
        return
    sink = widgets.QWidget()
    for bit in range(held.bit_length()):
        if held & (1 << bit):
            QTest.mouseRelease(sink, Qt.MouseButton(1 << bit))
    pytest.fail(f"left mouse button(s) {held:#x} held: send the release QTest.mouseDClick() omits")


@pytest.fixture(autouse=True)
def _release_latched_modifiers():
    """A QTest click carrying a modifier leaves QApplication.keyboardModifiers()
    reporting it for the rest of the process, so a later test's ExtendedSelection
    setCurrentItem() acts as a Ctrl- or Shift-click (TASK-403 W1, TASK-406).
    Releases whatever the test left held."""
    yield
    widgets = sys.modules.get("PyQt5.QtWidgets")
    if widgets is None or widgets.QApplication.instance() is None:
        return
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    held = widgets.QApplication.keyboardModifiers()
    if held == Qt.NoModifier:
        return
    sink = widgets.QWidget()
    for modifier, key in (
        (Qt.ControlModifier, Qt.Key_Control),
        (Qt.ShiftModifier, Qt.Key_Shift),
        (Qt.AltModifier, Qt.Key_Alt),
        (Qt.MetaModifier, Qt.Key_Meta),
    ):
        if held & modifier:
            QTest.keyRelease(sink, key)
    sink.deleteLater()
    assert widgets.QApplication.keyboardModifiers() == Qt.NoModifier


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own throwaway config.yaml, never the developer's
    real one. settings.py does `from descape.asset_source import CONFIG_PATH`
    -- a bind-by-value import -- so this must patch descape.settings.CONFIG_PATH
    directly; patching asset_source's has no effect on it. Confirmed live,
    not just from reading: ViewerWindow.closeEvent() unconditionally calls
    settings.set_window_size() on every window close, which without this
    redirect writes straight through to the real config.yaml on every
    gui-tier test (caught after Phase 1's first two corpus runs already did
    this -- harmless only because the offscreen window's size happened to
    match what was last saved). Autouse, so every existing and future test
    gets this for free without declaring it.

    The reset list is testkit.settings_isolation.MEMOIZED_GLOBALS, shared with
    the tools/ capture scripts; monkeypatch here rather than its
    isolate_settings(), so every value is restored after the test."""
    import descape.asset_source as asset_source_module
    import descape.settings as settings_module

    fake_config_path = tmp_path / "config.yaml"
    # asset_source.py owns the original CONFIG_PATH and writes it too (its
    # own save_install_path_to_config) -- patched here as well so nothing in
    # this suite can ever reach the real file, even though nothing currently
    # exercises that particular call path.
    monkeypatch.setattr(asset_source_module, "CONFIG_PATH", fake_config_path)
    monkeypatch.setattr(settings_module, "CONFIG_PATH", fake_config_path)
    for name in settings_isolation.MEMOIZED_GLOBALS:
        monkeypatch.setattr(settings_module, name, None)
    # GH #191: a SettingsDialog a test never closed must not hear a later test's saves.
    monkeypatch.setattr(settings_module, "_SAVE_LISTENERS", [])
    # Settings > Game lists content_roots(), so a developer's AOE2DE_PROFILE_PATH must not reach it (GH #126).
    # setenv first so teardown restores "unset" even after testkit.isolate_settings() sets it (TASK-378).
    monkeypatch.setenv("AOE2DE_PROFILE_PATH", "")
    monkeypatch.delenv("AOE2DE_PROFILE_PATH", raising=False)
    # Windows auto-detects the profile from %USERPROFILE%\Games, not from the hidden install (TASK-409).
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "userprofile"))
    # TASK-261: macros land beside the redirected config.yaml, never in a developer's DESCAPE_MACRO_PATH.
    monkeypatch.delenv("DESCAPE_MACRO_PATH", raising=False)
    # TASK-260.04: a window reads the scripts folder for its Keybinds rows, never a developer's own.
    monkeypatch.setenv("DESCAPE_SCRIPT_PATH", str(tmp_path / "scripts"))
    # GH #58: a data mod's derived tables never reach the developer's real cache folder.
    from descape import dat_cache

    monkeypatch.setattr(dat_cache, "CACHE_ROOT", tmp_path / "dat_tables_cache")
    # TASK-784: the runnable xs-check copy lands in the test's folder, and a developer's own build is never used.
    from descape import xs_check

    monkeypatch.setattr(xs_check, "CACHE_ROOT", tmp_path / "xs_check_cache")
    monkeypatch.delenv(xs_check.ENV_PATH, raising=False)
    xs_check._copied.clear()
    # TASK-430, TASK-431, TASK-515, TASK-688: nor the 1999 game's, HD Edition's, Age of Empires' and AoE:DE's derived roots, and a
    # developer's AOC_INSTALL_PATH, HD_INSTALL_PATH or AOE1_INSTALL_PATH configures nothing here (regen_game_data reads them).
    from descape import aoe1_content, aoede_content, hd_content, legacy_content

    for recipe, folder in (
        (legacy_content, "game_roots_cache"), (hd_content, "hd_roots_cache"), (aoe1_content, "aoe1_roots_cache"),
        (aoede_content, "aoede_roots_cache"),
    ):
        monkeypatch.setattr(recipe, "CACHE_ROOT", tmp_path / folder)
        monkeypatch.delenv(recipe.INSTALL_ENV, raising=False)
        recipe.forget_failures()
    # Mod art (TASK-378) is module state the viewer switches on; every test starts with it off.
    from descape import mod_graphics

    mod_graphics.reset()
    # So is x2 art (GH #241): a window at Enhanced turns it on. And box-filtered shrinking (GH #254), at Default.
    from descape import unit_sprites

    unit_sprites.set_hi_res(False)
    unit_sprites.set_smooth_shrink(False)
    unit_sprites.set_background_reach(False)  # GH #272: a window walks it in a thread
    # A window turns it on, and with AOE2DE_INSTALL_PATH set the profile autodetects to this
    # machine's own mods; only a test that names a profile in AOE2DE_PROFILE_PATH gets any.
    real_roots = mod_graphics._candidate_roots
    monkeypatch.setattr(
        mod_graphics, "_candidate_roots", lambda: real_roots() if os.environ.get("AOE2DE_PROFILE_PATH") else []
    )
    # Map Analysis's XS check reads a named script from the profile, which the test map names.
    from descape import xs_unit

    real_xs_roots = xs_unit._roots
    monkeypatch.setattr(
        xs_unit, "_roots", lambda: real_xs_roots() if os.environ.get("AOE2DE_PROFILE_PATH") else []
    )
    # pytest-qt processes events after this fixture's teardown, so a live warm tick can cache the
    # real config's install between tests; clear it here, not only on teardown.
    asset_source_module.clear_install_caches()
    # The average colour is derived from get_terrain_texture_array(), which many
    # tests fake: a cached average must not outlive the fake that produced it.
    average = asset_source_module.get_terrain_average_color  # held: a test may monkeypatch the name
    average.cache_clear()
    yield
    average.cache_clear()


@pytest.fixture(autouse=True)
def opened_urls(monkeypatch):
    """No test may launch a real browser (GH #160's Help links). Records every
    QDesktopServices.openUrl() call instead: .urls holds the URL strings, .result
    is what the call returns (True by default; set False for "no browser").
    Autouse, so a test that never asks for it is covered too. Never call
    monkeypatch.undo() in a test: it would drop this patch."""
    recorder = SimpleNamespace(urls=[], result=True)
    if PYQT5_AVAILABLE:
        from PyQt5.QtGui import QDesktopServices

        def record(url) -> bool:
            recorder.urls.append(url.toString())
            return recorder.result

        monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(record))
    return recorder


@pytest.fixture(autouse=True)
def system_theme_fake(monkeypatch):
    """No test reads the host's light/dark setting (GH #189): detect() answers
    .result (light by default), the poll timer never starts, and each test gets
    a fresh watcher and applier. Tests of detect() itself import it at module
    level, before this patch, and inject fakes."""
    fake = SimpleNamespace(result=("light", "test fake"), calls=0)
    if not PYQT5_AVAILABLE:
        yield fake
        return
    from descape import system_theme, viewer_dialogs

    def detect(*_args, **_kwargs):
        fake.calls += 1
        return fake.result

    monkeypatch.setattr(system_theme, "detect", detect)
    monkeypatch.setattr(system_theme, "POLL_TIMER", False)
    monkeypatch.setattr(system_theme, "_watcher", None)
    monkeypatch.setattr(viewer_dialogs, "_applier", None)
    yield fake
    for watcher in list(system_theme._watchers.values()):
        watcher.stop()


def run_check(fn, *args) -> None:
    """Adapts a verify_*.py check's (ok, detail) return into a pytest
    outcome: ok is None -> skip, ok is False -> fail, ok is True -> pass. An
    exception from fn propagates as a normal pytest error -- the same
    severity the original scripts' own try/except-to-FAIL already gave it,
    so nothing needs to catch and reformat it here."""
    ok, detail = fn(*args)
    if ok is None:
        pytest.skip(detail)
    if not ok:
        pytest.fail(detail)


def pytest_collection_finish(session) -> None:
    """Freezes the collected session so periodic collections skip it (testkit/gc_amortize.py)."""
    gc_amortize.freeze_baseline()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item) -> None:
    """Stubs the viewer's collect, freeze and unfreeze unless the test is marked real_gc_freeze (testkit/gc_amortize.py)."""
    gc_amortize.begin_test(
        item.get_closest_marker("real_gc_freeze") is not None,
        gui=PYQT5_AVAILABLE and item.get_closest_marker("gui") is not None,
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Deletes the ViewerWindows a test left alive, after its own finalizers
    (testkit/window_reaper.py has why)."""
    yield
    window_reaper.reap(window_reaper.protected_ids())


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """gc_amortize's periodic collect, once pytest has dropped the test's fixture values:
    from teardown, a window a function fixture held would be frozen alive."""
    yield
    gc_amortize.after_test()


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    yield
    window_reaper.fixture_set_up(fixturedef)


def pytest_fixture_post_finalizer(fixturedef, request) -> None:
    window_reaper.fixture_finalized(fixturedef)


# Under xdist the controller never collects, so each worker reports its deselected count back through workeroutput.
_WORKER_DESELECTED: list[int] = []
_SESSION_START: list[float] = []


def pytest_sessionstart(session) -> None:
    _SESSION_START.append(time.monotonic())


def pytest_deselected(items) -> None:
    if items and hasattr(items[0].config, "workeroutput"):
        output = items[0].config.workeroutput
        output["deselected"] = output.get("deselected", 0) + len(items)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    _WORKER_DESELECTED.append(getattr(node, "workeroutput", {}).get("deselected", 0))


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """'Silent skips must not read as green' (see the Tiers section this
    implements): one line naming how much of the run was deselected or
    skipped, so an empty examples/ or a default `-m` run doesn't look
    indistinguishable from full coverage. A plain quick-suite run past its
    time budget also gets a `budget:` warning (testkit/gate_budget.py)."""
    # Every worker collects and deselects the same full set, so take one count, not the sum.
    deselected = len(terminalreporter.stats.get("deselected", [])) or max(_WORKER_DESELECTED, default=0)
    skipped = len(terminalreporter.stats.get("skipped", []))
    if deselected or skipped:
        terminalreporter.write_line(
            f"tiers: {deselected} deselected (by -m/-k; run_full_tests selects every item), "
            f"{skipped} skipped this run (see reasons above; not the same as passing)"
        )
    if _SESSION_START and gate_budget.is_gate_run(config):
        wall = time.monotonic() - _SESSION_START[0]
        line = gate_budget.warning(wall, gate_budget.summed_item_seconds(terminalreporter.stats), gate_budget.load_average())
        if line:
            terminalreporter.write_line(line, yellow=True)
