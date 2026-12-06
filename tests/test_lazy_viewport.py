"""Phase B-C's own verify script was never written (the plan called for
tools/verify_lazy_viewport.py). This is that check, written natively
against tests/README.md's now-stated convention ("New tools/verify_*.py
scripts are not the convention going forward") instead.

B-C replaced Stepped mode's single monolithic QPixmap with MapCanvasItem
(descape/viewer.py), a QGraphicsItem whose paint() composites only the
descape.render_cache.IsoChunkCache chunks its own exposedRect actually needs.
ItemUsesExtendedStyleOption is the flag that makes that lazy at all --
without it Qt always reports the item's FULL boundingRect as "exposed",
which silently degrades back to full-canvas cost with none of the
memory/latency upside a chunk cache exists for (see MapCanvasItem's own
docstring). tools/verify_iso_chunks.py proves the chunk cache is correct
in isolation; nothing before this file drove it through an actual Qt paint
cycle to prove the flag does its job on real geometry.

IMPORTANT, found while writing this: QGraphicsScene.render() -- the
technique tools/verify_iso_viewer_pick.py's own _scene_rect_to_array()
uses to grab pixels -- does NOT narrow option.exposedRect to the requested
source rect; it always hands every item its full boundingRect (confirmed
against a minimal reproduction, independent of this project's code). That
makes it fine for the byte-identity check below (check 3), but useless for
checks 1/2, which need a REAL QGraphicsView paint cycle -- checked here by
actually showing the view (offscreen platform), zooming in past fit (past
that point the whole map genuinely no longer fits in the viewport, unlike
right after the app's own fitInView-on-open, where near-full compositing
is correct, not a bug -- see IsoChunkCache's own docstring), and panning
via the scrollbars, exactly the technique descape/viewer.py's own
wheelEvent/mouseMoveEvent use (self.scale(...), horizontalScrollBar().
setValue(...)), each followed by QApplication.processEvents() the way
ViewerWindow._render_current's own wait-cursor comment explains Qt event
delivery requires.

Checks, per real example file that supports elevation editing (mirroring
tools/verify_iso_viewer_pick.py's own gate -- terrain_write_supported and
map_is_square; a fixture-tier trio also runs by default against the shipped
blank template descape/templates/blank_120x120.aoe2scenario, which satisfies
both):

1. exposedRect smaller than boundingRect -- once zoomed in past fit, a real
   paint cycle hands MapCanvasItem.paint() an option.exposedRect that is a
   strict, substantially smaller subset of its own boundingRect(), not the
   whole thing.
2. Panning composites proportionally to the viewport, not the map --
   zooming in and panning through the scrollbars touches only a fraction of
   the chunk grid, not every chunk on the map. It counts the chunks of
   whichever level and reduction paint drew, each against that level's own
   grid. On the biggest maps 6x past fit still lands in the coarsest level's
   reduced path (TASK-031.70), whose hits never reach get_chunk(), so
   render_reduced_rect() is spied too.
3. Byte identity -- a scene render over a fixed rect matches the
   corresponding crop of an independent full render_terrain_iso() call.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from descape.render_iso import render_terrain_iso
from descape.scenario_io import BLANK_TEMPLATE_PATH as FIXTURE_PATH
from testkit import qt_capture

import conftest

# PyQt5/descape.viewer are NOT imported at module level -- both pull in
# PyQt5, and an ImportError here would fail collection for every test in the
# suite, not just this module's, if PyQt5 is missing (see tests/conftest.py's
# own docstring on why verify_iso_viewer_pick.py/verify_copy_paste.py's real
# imports stay lazy, inside each check, for the same reason). pytestmark
# below skips this whole module up front when that's the case; the imports
# happen for real only once collection has already decided to run it.
# descape.scenario_io itself doesn't import PyQt5, so importing FIXTURE_PATH
# from it above is safe at module level.
pytestmark = pytest.mark.skipif(not conftest.PYQT5_AVAILABLE, reason="PyQt5 not importable")

# Sub-rect used by check 3 -- interior, well clear of the canvas edge, and
# small relative to any real map (smallest corpus file and the fixture are
# both 120x120 tiles) so it stays inside bounds regardless of tile_px.
PROBE_ORIGIN = (64, 64)
PROBE_SIZE = 96

# Zoom applied beyond fit-to-view before checks 1/2 start recording --
# mirrors the ~6x fit the B-C measurement pass itself used. At fit-to-view
# the ENTIRE map is visible,
# so near-full compositing there is correct, not a bug; only past this point
# does part of the canvas genuinely fall outside the viewport.
ZOOM_FACTOR = 6.0

# Scrollbar steps (in view pixels) for the scripted "pan" in checks 1/2.
PAN_STEPS = 4
PAN_STEP_PX = 150


# Item-agnostic (QGraphicsScene.render(), not reading a specific item's
# pixmap), so it exercises the real paint dispatch MapCanvasItem.paint() is
# fed through. Only used by check 3 here -- see the module docstring for why
# this specific API can't exercise checks 1/2.
_scene_rect_to_array = qt_capture.scene_rect_to_array


def _zoom_and_pan(map_view) -> None:
    """Zooms in by ZOOM_FACTOR the same way wheelEvent does (self.scale(...)),
    then walks the scrollbars PAN_STEPS times the same way a middle-drag pan
    does (horizontalScrollBar()/verticalScrollBar().setValue()), each step
    followed by processEvents() so Qt actually delivers the resulting paint
    event before the next step. Call this only on a window conftest.
    stepped_window() already showed and settled."""
    from PyQt5.QtWidgets import QApplication

    map_view.scale(ZOOM_FACTOR, ZOOM_FACTOR)
    QApplication.processEvents()

    hbar, vbar = map_view.horizontalScrollBar(), map_view.verticalScrollBar()
    for _ in range(PAN_STEPS):
        hbar.setValue(hbar.value() + PAN_STEP_PX)
        vbar.setValue(vbar.value() + PAN_STEP_PX // 2)
        QApplication.processEvents()


def _check_exposed_rect_smaller(path: Path) -> tuple[bool, str]:
    window = conftest.stepped_window(path, size=300)
    try:
        item = window.map_view._canvas_item
        if item is None:
            return False, "Stepped mode produced no MapCanvasItem"
        bounding = item.boundingRect()
        bounding_area = bounding.width() * bounding.height()

        exposed = []
        original_paint = item.paint

        def spy_paint(painter, option, widget=None):
            exposed.append((option.exposedRect.width(), option.exposedRect.height()))
            original_paint(painter, option, widget)

        # Installed only now, after stepped_window() has shown and settled:
        # the fit-to-view state legitimately exposes the whole canvas (the
        # entire map IS on screen then; see IsoChunkCache's own docstring on
        # why that's correct, not a bug), so a spy installed before that
        # would have the fit paint polluting a "zoomed in past fit"
        # measurement.
        item.paint = spy_paint
        _zoom_and_pan(window.map_view)

        if not exposed:
            return False, "MapCanvasItem.paint() was never called across the zoom+pan sequence"
        max_area = max(w * h for w, h in exposed)
        # Not just "< bounding_area": a near-full exposedRect at 6x zoom
        # would still technically be "smaller" while indicating the flag
        # isn't working. Require it well under 1/4 of the full canvas.
        if max_area >= bounding_area / 4:
            return False, (
                f"largest exposedRect ({max_area:.0f}px^2) is not substantially smaller than "
                f"boundingRect ({bounding_area:.0f}px^2) after {ZOOM_FACTOR}x zoom -- "
                f"ItemUsesExtendedStyleOption isn't doing its job"
            )
        return True, (
            f"OK ({len(exposed)} paint call(s), largest exposedRect {max_area:.0f}px^2 vs "
            f"full {bounding_area:.0f}px^2)"
        )
    finally:
        window.edit_history.mark_saved()
        window.close()


def _check_panning_proportional(path: Path) -> tuple[bool, str]:
    window = conftest.stepped_window(path, size=300)
    try:
        item = window.map_view._canvas_item
        if item is None:
            return False, "Stepped mode produced no MapCanvasItem"
        cache = item._cache  # descape.render_cache.IsoChunkCache
        chunk_px = cache.chunk_px

        def grid_chunks(mip, k):
            w, h = cache.reduced_dims(mip, k) if k else cache.canvas_dims(mip)
            return math.ceil(w / chunk_px) * math.ceil(h / chunk_px)

        # A past-fit zoom paints the coarsest level on every corpus file, so that is the grid to size-check.
        coarsest_chunks = grid_chunks(cache.mip_levels()[0], 0)
        if coarsest_chunks < 4:
            return None, f"{path.name}: canvas too small ({coarsest_chunks} chunks) for a meaningful pan probe"

        # Chunk keys per (mip, k): real chunks at k=0, reduced ones (TASK-031.70) at k>=1.
        requested: dict[tuple[int, int], set] = {}
        painted_levels = set()
        original_get_chunk = cache.get_chunk
        original_install = cache.install_chunk
        original_reduced = cache.render_reduced_rect
        original_blocks = item._level_blocks

        def spy_get_chunk(mip, cx, cy):
            requested.setdefault((mip, 0), set()).add((cx, cy))
            return original_get_chunk(mip, cx, cy)

        # A pooled paint's misses (TASK-031.64) land through install_chunk(), never get_chunk().
        def spy_install(job, painted):
            landed = original_install(job, painted)
            if landed:
                mip, cx, cy = job.key
                requested.setdefault((mip, 0), set()).add((cx, cy))
            return landed

        # A reduced hit never reaches get_chunk()/install_chunk(), so key the reduced chunks its own loop walks.
        # Outermost call only: building a k>=2 reduction reads k-1 through this same method.
        depth = [0]

        def spy_reduced(x0, y0, x1, y1, mip, k):
            rw, rh = cache.reduced_dims(mip, k)
            rx0, ry0, rx1, ry1 = max(0, x0), max(0, y0), min(rw, x1), min(rh, y1)
            if not depth[0] and rx1 > rx0 and ry1 > ry0:
                keys = requested.setdefault((mip, k), set())
                for cy in range(ry0 // chunk_px, (ry1 - 1) // chunk_px + 1):
                    for cx in range(rx0 // chunk_px, (rx1 - 1) // chunk_px + 1):
                        keys.add((cx, cy))
            depth[0] += 1
            try:
                return original_reduced(x0, y0, x1, y1, mip, k)
            finally:
                depth[0] -= 1

        # Records a level only once it yields a block, i.e. once paint really fetched at it.
        def spy_blocks(device, mip, rect, k, **kwargs):
            for draw in original_blocks(device, mip, rect, k, **kwargs):
                painted_levels.add((mip, k))
                yield draw

        # Installed only now, for the same reason _check_exposed_rect_
        # smaller's paint spy is: the fit-to-view paint stepped_window()
        # already settled would otherwise count as pan traffic.
        cache.get_chunk = spy_get_chunk
        cache.install_chunk = spy_install
        cache.render_reduced_rect = spy_reduced
        item._level_blocks = spy_blocks
        _zoom_and_pan(window.map_view)

        # Before the empty check, so a fetch path that bypasses the spies names its level.
        unseen = sorted(level for level in painted_levels if not requested.get(level))
        if unseen:
            named = ", ".join(f"mip {mip} k={k}" for mip, k in unseen)
            return False, f"paint fetched blocks at {named} but no chunk spy saw a fetch there: a path bypasses the spies"
        if not requested:
            return False, "zoom+pan sequence never requested a single chunk"
        for (mip, k), keys in sorted(requested.items()):
            total = grid_chunks(mip, k)
            if len(keys) >= total:
                return False, (
                    f"zoom+pan sequence touched all {len(keys)}/{total} chunks of mip {mip} k={k}: "
                    f"looks like a full-canvas composite, not a lazy one"
                )
        touched = ", ".join(
            f"mip {mip} k={k}: {len(keys)}/{grid_chunks(mip, k)}" for (mip, k), keys in sorted(requested.items())
        )
        return True, f"OK ({touched} chunks touched by zoom+{PAN_STEPS}-step pan)"
    finally:
        window.edit_history.mark_saved()
        window.close()


def _check_matches_full_render(path: Path) -> tuple[bool, str]:
    from PyQt5.QtCore import QRectF

    # show=False preserves what this check has always done: it is the one
    # caller that never showed its window. MEASURED, and not what you would
    # guess: forcing show=True here does NOT turn the comparison red, on the
    # fixture or on any corpus file. That is consistent with this module's own
    # docstring, since QGraphicsScene.render() over a fixed scene rect is
    # view-independent. So `show` is a one-way requirement, load-bearing only
    # in the show=True direction that tests/test_mip_viewer.py's paint-cycle
    # checks need. Kept at False anyway: zero behavioural change, and a show()
    # here is pure cost.
    window = conftest.stepped_window(path, show=False)
    try:
        # The full renderer returns raw terrain; the viewer grades it at paint time.
        window.layer_actions["colour_mood"].setChecked(False)
        item = window.map_view._canvas_item
        if item is None:
            return False, "Stepped mode produced no MapCanvasItem"
        bounding = item.boundingRect()
        x0, y0 = PROBE_ORIGIN
        probe = QRectF(x0, y0, PROBE_SIZE, PROBE_SIZE).intersected(bounding)
        if probe.isEmpty():
            return None, f"{path.name}: probe rect falls outside a canvas this small"

        got = _scene_rect_to_array(window.map_view.scene(), probe)
        full = render_terrain_iso(window.scenario)
        px0, py0 = int(probe.left()), int(probe.top())
        px1, py1 = px0 + got.shape[1], py0 + got.shape[0]
        expected = full[py0:py1, px0:px1]

        if got.shape != expected.shape:
            return False, f"crop shape mismatch: scene render {got.shape} vs full-render crop {expected.shape}"
        if not np.array_equal(got, expected):
            diff = int(np.count_nonzero(np.any(got != expected, axis=2)))
            return False, f"{diff}/{got.shape[0] * got.shape[1]} pixels differ from an independent full render"
        return True, "OK (scene render byte-identical to the full-render crop)"
    finally:
        window.edit_history.mark_saved()
        window.close()


@pytest.mark.gui
def test_exposed_rect_smaller_than_bounding() -> None:
    conftest.run_check(_check_exposed_rect_smaller, FIXTURE_PATH)


@pytest.mark.gui
def test_panning_proportional_to_viewport() -> None:
    conftest.run_check(_check_panning_proportional, FIXTURE_PATH)


@pytest.mark.gui
def test_scene_render_matches_full_render() -> None:
    conftest.run_check(_check_matches_full_render, FIXTURE_PATH)


@pytest.mark.gui
def test_exposed_rect_smaller_than_bounding_corpus(scenario_path) -> None:
    conftest.run_check(_check_exposed_rect_smaller, scenario_path)


@pytest.mark.gui
def test_panning_proportional_to_viewport_corpus(scenario_path) -> None:
    conftest.run_check(_check_panning_proportional, scenario_path)


@pytest.mark.gui
def test_scene_render_matches_full_render_corpus(scenario_path) -> None:
    conftest.run_check(_check_matches_full_render, scenario_path)


def _check_key_pan_repaints_edge_ticks_every_step(path: Path) -> tuple[bool, str]:
    """EdgeTickItem has a documented on-scroll smear failure mode
    (viewer_canvas.py's _apply_geometry: prepareGeometryChange() after the
    assignment leaves a STALE Qt scene-index entry rather than failing
    cleanly), and a held-key pan exercises it far harder than the old
    one-jump-per-keypress arrow scroll did -- ~60 small scrolls a second
    instead of one per press.

    A stale scene index shows up as the item simply not being handed a paint
    call for a region it owns, so the paint spy this module already uses is
    the right instrument. A pixel comparison is NOT: QWidget.grab()
    re-renders from scratch rather than reading the backing store, so it
    cannot see a smear at all -- measured, not assumed.

    Drives the scrollbars through MapView._scroll_by at the step size a
    700 px/s pan actually emits at 16 ms, rather than one big jump.
    """
    from PyQt5.QtWidgets import QApplication

    window = conftest.stepped_window(path, size=300)
    try:
        view = window.map_view
        window.distance_ticks_action.setChecked(True)
        QApplication.processEvents()
        item = view._edge_tick_item
        if item is None:
            return False, "distance ticks enabled but MapView built no EdgeTickItem"
        view.scale(ZOOM_FACTOR, ZOOM_FACTOR)
        QApplication.processEvents()

        exposed: list[float] = []
        original_paint = item.paint

        def spy_paint(painter, option, widget=None):
            exposed.append(option.exposedRect.width() * option.exposedRect.height())
            original_paint(painter, option, widget)

        item.paint = spy_paint
        # 11 px is one tick of a PAN_SPEED_DEFAULT hold at PAN_TICK_MS.
        steps, per_step = 20, 11
        missed = 0
        for _ in range(steps):
            before = len(exposed)
            view._scroll_by(per_step, per_step // 2)
            QApplication.processEvents()
            if len(exposed) == before:
                missed += 1
        if missed:
            return False, (
                f"EdgeTickItem was not repainted on {missed}/{steps} scroll steps -- a stale "
                "scene-index entry is exactly what smears ticks across a held-key pan"
            )
        if not any(area > 0 for area in exposed):
            return False, "EdgeTickItem painted, but every exposedRect was empty -- check is vacuous"
        return True, f"OK (repainted on all {steps} steps, largest exposedRect {max(exposed):.0f}px^2)"
    finally:
        window.edit_history.mark_saved()
        window.close()


@pytest.mark.gui
def test_key_pan_repaints_edge_ticks_every_step() -> None:
    conftest.run_check(_check_key_pan_repaints_edge_ticks_every_step, FIXTURE_PATH)
