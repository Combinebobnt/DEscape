"""The QGraphicsItems the map scene is drawn from, plus the QTransform
readers they and MapView size themselves by.

MapCanvasItem paints the composited map; EdgeTickItem paints the
distance-tick strip outside its border. Both are driven by MapView
(descape.map_view and its mixin modules), which import this module one way."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import cache
from typing import ClassVar

import numpy as np
from PyQt5.QtCore import QCoreApplication, QLineF, QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTransform,
)
from PyQt5.QtWidgets import (
    QGraphicsItem,
)

from descape import (
    colour_mood,
    edge_ticks,
    ghost_sprite,
    grid_overlay,
    iso_geometry,
    mask_queue,
    perf_trace,
    thread_stats,
    zoom_preframe,
)
from descape.canvas_mask_owed import OwedCores, visible_scene_rect
from descape.render_cache import (
    FlatChunkCache,
    IsoChunkCache,
    SlopedChunkCache,
)

# Quiet time after the last repaint before Perf Trace logs a `perf view` line.
PERF_VIEW_IDLE_MS = 1000
_perf_view_timer: QTimer | None = None


def _restart_perf_view_timer() -> None:
    # Created lazily (a QTimer needs the QApplication) and app-lifetime, so no
    # window teardown can leave perf_trace holding a deleted timer.
    global _perf_view_timer
    if QCoreApplication.instance() is None:
        return
    if _perf_view_timer is None:
        _perf_view_timer = QTimer()
        _perf_view_timer.setSingleShot(True)
        _perf_view_timer.setInterval(PERF_VIEW_IDLE_MS)
        _perf_view_timer.timeout.connect(perf_trace.flush_idle)
    _perf_view_timer.start()


perf_trace.set_idle_scheduler(_restart_perf_view_timer)

# Perf Trace's stall watchdog: a heartbeat that fires more than
# STALL_THRESHOLD_MS late means the event loop was blocked that long.
STALL_HEARTBEAT_MS = 50
STALL_THRESHOLD_MS = 150
_stall_timer: QTimer | None = None
_stall_last = 0.0
_stall_sample: thread_stats.ThreadSample | None = None


def _stall_beat() -> None:
    global _stall_last, _stall_sample
    if not perf_trace.is_enabled():
        _stall_sample = None
        return
    current = thread_stats.sample()
    now = current.wall
    late_ms = (now - _stall_last) * 1000 - STALL_HEARTBEAT_MS
    _stall_last = now
    stats = thread_stats.delta(_stall_sample, current) if _stall_sample is not None else None
    _stall_sample = current
    if late_ms > STALL_THRESHOLD_MS:
        perf_trace.stall(late_ms, stats)


def set_stall_watchdog(on: bool) -> None:
    """Runs the heartbeat only while Perf Trace is on; wired to its toggle."""
    global _stall_timer, _stall_last, _stall_sample
    if QCoreApplication.instance() is None:
        return
    if not on:
        _stall_sample = None
        if _stall_timer is not None:
            _stall_timer.stop()
        return
    if _stall_timer is None:
        _stall_timer = QTimer()
        _stall_timer.setTimerType(Qt.PreciseTimer)
        _stall_timer.setInterval(STALL_HEARTBEAT_MS)
        _stall_timer.timeout.connect(_stall_beat)
    # Seeded here, so the first beat after a start isn't read as a stall.
    _stall_sample = thread_stats.sample() if perf_trace.is_enabled() else None
    _stall_last = _stall_sample.wall if _stall_sample is not None else time.perf_counter()
    _stall_timer.start()


@cache
def _overlay_base_font() -> QFont:
    return QFontDatabase.systemFont(QFontDatabase.GeneralFont)


def map_overlay_font(px: int) -> QFont:
    """A font for map-overlay text (ruler readout, distance-tick numbers,
    stacked-unit badges), deliberately NOT following the app chrome font
    the way viewer_dialogs.apply_ui_font() sets it.

    Same carve-out rationale apply_theme()'s docstring gives for colors:
    this text sits on game data and is sized in device pixels against fixed
    boxes, so scaling it with chrome would break the LOD ladder and the
    label boxes it is measured against. systemFont(GeneralFont) is the base
    rather than a bare QFont() because a bare one inherits whatever
    app.setFont() was last called with at construction time -- stale, not
    fixed -- and rather than a hardcoded family because this stays portable.
    The system font is read once per process and copied per call."""
    font = QFont(_overlay_base_font())
    font.setPixelSize(px)
    return font


def _max_axis_scale(transform) -> float:
    """The largest singular value of `transform`'s 2x2 linear part -- i.e.
    the greatest factor by which it stretches ANY direction, which is the
    scale a mip level has to keep up with. Phase B-D-c's LOD metric.

    Deliberately NOT QStyleOptionGraphicsItem.levelOfDetailFromTransform():
    measured on Flat's own scale(1, 0.5) + rotate(-45) at 2x zoom, that
    returns 1.5811 where the true max stretch is 2.0 -- under the
    floor(log2(...)) rule this project used until 2026-08-28, that was 0
    vs 1, a different level, one octave of blur along Flat's stretched
    axis. Both numbers are reproduced as an oracle in
    tests/test_mip_viewer.py, alongside a second transform that still
    straddles a level boundary under the current ceil(log2(...)) rule (this
    specific 2x-zoom one no longer does: both readings now land on level 1).

    Qt's m12/m21 naming can't silently transpose this: singular values are
    invariant under transpose, so the metric is identical either way (also
    pinned in that test file)."""
    a, b = transform.m11(), transform.m21()
    c, d = transform.m12(), transform.m22()
    half_sum_sq = (a * a + b * b + c * c + d * d) / 2.0
    det = a * d - b * c
    # max(0, ...) only guards float error at the equal-singular-value
    # (pure uniform scale/rotation) case, where the discriminant is 0.
    disc = math.sqrt(max(0.0, half_sum_sq * half_sum_sq - det * det))
    return math.sqrt(half_sum_sq + disc)


# Smallest residual (device pixels per level pixel, per axis) the RGB32 blit is used at.
RGB32_BLIT_MIN_RESIDUAL = 0.5


def _rgb32_blit_ok(device: QTransform, scale: float) -> bool:
    """Whether a smooth scaled drawImage() of an RGB888 block at `scale` scene
    units per level pixel, under the painter device transform `device`, may
    take an RGB32 copy of the block instead: 3x faster in Qt's raster engine
    and, measured on Qt 5.15.14, byte-identical exactly when this holds.

    Two conditions. The transform must be axis-aligned (no rotation, shear or
    projection; Flat's isometric view fails this and differs by up to 14),
    and the residual must be at least 0.5 on both axes, in DEVICE pixels, so
    the device pixel ratio is part of it. Below 0.5 on x the two sources
    differ by up to 14 (consistent with Qt's 32-bit bilinear fetch taking a
    separate downscale branch there); above 1 (magnification) they match.
    Mirroring is allowed: measured identical, and the abs() covers it. y is
    held to the same bound too, though a y-only minification measured
    identical.

    Level 0's point overload drawImage(x, y, qimg) uses this gate too
    (measured identical on the same rule, TASK-031.68), except under a
    non-scaling device transform, which paint() never asks about."""
    if device.type() > QTransform.TxScale:
        return False
    return min(abs(device.m11()), abs(device.m22())) * scale >= RGB32_BLIT_MIN_RESIDUAL


# Most box_reduce2() halvings paint() applies past the coarsest level (8x: a fit residual down to ~0.13).
MAX_REDUCTIONS = 3

# Missing-chunk cap for a kept source or when no fully cached source is available.
PLACEHOLDER_MAX_MISSING = 2


def reduction_for(coarsest_octave: int, max_axis_scale: float) -> int:
    """How many times paint() box-reduces the coarsest level (TASK-031.70):
    mip_for_scale()'s ceil(log2(scale)) rule continued below the clamp, so
    the reduced residual lands back in (0.5, 1] where the RGB32 gate already
    holds. coarsest_octave is log2 of the coarsest level's tile_px over the
    reference's (MapCanvasItem.reduction_at()), not its index. 0 wherever
    the coarsest level's own residual is already in that band, and at a
    scale <= 0 (the same guard mip_for_scale() has)."""
    if max_axis_scale <= 0:
        return 0
    return max(0, min(MAX_REDUCTIONS, coarsest_octave - math.ceil(math.log2(max_axis_scale))))


def level_rect_for(cache, mip: int, scene_rect: QRectF, k: int = 0) -> tuple[int, int, int, int] | None:
    """The LEVEL-`mip`-pixel chunk-cache rect a scene-space rect covers --
    MapCanvasItem.paint()'s own arithmetic (floor the low edge, ceil the
    high edge, clamp to canvas_dims(mip)), extracted so
    MapView.viewport_chunk_target() (2026-09-07 plan's A2.3) doesn't grow a
    second copy that can silently drift from what a real paint selects.
    Floor/ceil, not round: the level rect must fully cover scene_rect,
    matching paint()'s own "whole pixels only" discipline -- a gap at the
    edge would leave a real caller's request under-covered.

    `descape.render_cache_mip._ChunkCacheMipMixin._bbox_to_level()` is deliberately
    NOT reused here even though it does a similar floor/ceil conversion: it
    takes an integer REFERENCE-pixel bbox, where both of this function's
    callers start from a float scene-space QRectF, and mixing the two
    integer-vs-float conventions in one function would be more confusing
    than the small amount of shared arithmetic is worth.

    None for a degenerate or empty rect once clamped to canvas bounds --
    both callers already treat that as "nothing to do" and return early.

    k > 0: the same in level `mip` box-reduced k times (reduced_dims())."""
    scale = cache.mip_scale(mip) * (1 << k)
    x0, y0 = math.floor(scene_rect.left() / scale), math.floor(scene_rect.top() / scale)
    x1, y1 = math.ceil(scene_rect.right() / scale), math.ceil(scene_rect.bottom() / scale)
    canvas_w, canvas_h = cache.reduced_dims(mip, k) if k else cache.canvas_dims(mip)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(x1, canvas_w), min(y1, canvas_h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def paint_colour_grade(painter: QPainter, rect: QRectF, grade: colour_mood.MoodGrade) -> None:
    """Paints `grade` (colour_mood.apply() is the oracle) over what `rect`
    already holds: a Multiply fill when a channel needs one, then a SourceOver
    tint. No ColorDodge: it and Multiply blend per pixel, SourceOver has a SIMD path."""
    painter.save()
    if min(grade.multiply) < 1.0:
        painter.setCompositionMode(QPainter.CompositionMode_Multiply)
        painter.fillRect(rect, QColor.fromRgbF(*grade.multiply))
    if grade.tint_alpha > 0.0:
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        painter.fillRect(rect, QColor.fromRgbF(*grade.tint, grade.tint_alpha))
    painter.restore()


class _BlockDraw:
    """One block MapCanvasItem blits: the converted QImage, the array its
    pixels may still live in, and the drawImage() overload with its
    arguments (the point overload at level 0, else target and source rects),
    clipped to `clip` (the block's unpadded core in scene units) when set."""

    __slots__ = ("_hold", "clip", "convert_ms", "height", "k", "point", "qimg", "render_ms", "source", "target", "width")

    def __init__(self, qimg: QImage, hold, *, point=None, target=None, source=None, clip: QRectF | None = None) -> None:
        self.qimg = qimg
        # An unconverted QImage wraps this array's memory without owning it.
        self._hold = hold
        self.point = point
        self.target = target
        self.source = source
        self.clip = clip
        self.render_ms = self.convert_ms = 0.0
        self.k = 0
        self.width, self.height = qimg.width(), qimg.height()

    @property
    def format(self) -> QImage.Format:
        return self.qimg.format()

    def _draw(self, painter: QPainter) -> None:
        if self.point is not None:
            painter.drawImage(self.point[0], self.point[1], self.qimg)
        else:
            painter.drawImage(self.target, self.qimg, self.source)

    def __call__(self, painter: QPainter) -> None:
        if self.clip is None:
            self._draw(painter)
            return
        # IntersectClip keeps a caller's clip, such as a pre-rendered frame's strip (TASK-031.75).
        painter.save()
        painter.setClipRect(self.clip, Qt.IntersectClip)
        self._draw(painter)
        painter.restore()


class MapCanvasItem(QGraphicsItem):
    """Qt-side wrapper around a descape.render chunk cache -- Phase B-C of
    Track B, replacing a mode's single monolithic
    QPixmap/array (the whole canvas rendered up front, ~1-2s and hundreds of
    MB for this project's bigger real maps) with a QGraphicsItem whose
    paint() composites only the chunks its own exposedRect actually needs,
    via the Qt-free chunk cache built in Phase B-B. Introduced Stepped-only
    (IsoChunkCache); Phase B-E gives Flat mode the same treatment
    (FlatChunkCache) via this SAME class, unchanged -- its paint() has
    nothing style-specific in it (both caches expose the same canvas_dims()/
    render_rect() contract, see descape.render_cache_base._ChunkCacheBase), only which
    cache MapView.set_source() constructs differs.

    ItemUsesExtendedStyleOption is the load-bearing flag here: without it
    Qt always reports the item's FULL boundingRect as "exposed" regardless
    of what's actually visible, which would make paint() composite every
    chunk on every repaint -- silently degrading back to full-canvas cost
    with none of the memory/latency upside a chunk cache exists for. See
    tests/test_lazy_viewport.py for this specifically (option.exposedRect
    must come back smaller than boundingRect() under a real Qt paint
    cycle, not just in principle)."""

    # Phase B-E: painting a padded superset per block, tiled at PAINT_BLOCK_PX,
    # rather than one drawImage() over the whole exposedRect -- see paint()'s
    # own comment for why. Both apply identically to Stepped and Flat (this
    # class has nothing style-specific in it -- see the class docstring), and
    # land AFTER Flat was wired to this class (Phase B-E's earlier steps) so a
    # later human-reported Stepped visual artifact still bisects to either
    # Phase B-C or this specific change, not ambiguously to "B-E" as a whole.
    #
    # PAINT_PAD_PX: under Flat's rotated view transform (scale(1,0.5) then
    # rotate(-45), see MapView.set_isometric()), option.exposedRect is the
    # axis-aligned bbox of a ROTATED region, so drawImage()'s destination
    # rect is sampled by QPainter.SmoothPixmapTransform under that rotation
    # -- texels just outside a bare exposedRect-sized block don't exist,
    # which can show as a 1px seam at block edges. Compositing a small
    # padded superset instead gives the filter real neighbor pixels on both
    # sides. Under an identity/axis-aligned transform (Stepped, or Flat
    # unrotated) this padding is a no-op superset -- correctness is
    # unaffected either way, only clipped to canvas bounds like the
    # unpadded block always was.
    #
    # Phase B-D-d note: 2px was justified above partly
    # by "residual magnification in [1, 2) means bilinear reaches at most 1
    # source texel past a block edge", which mip-down's clamp at the coarsest
    # level makes no longer universally true -- below that level the residual
    # is a MINIFICATION. Measured across residuals 0.3/0.5/0.8/0.95 (see
    # tests/test_mip_viewer.py's minifying-band A/B), tiled and single-draw
    # renders still come back byte-identical, so 2px stands unchanged for the
    # minifying band too: bilinear samples a 2x2 texel neighbourhood whatever
    # the ratio, so its reach past a block edge is set by the filter, not by
    # the scale factor.
    #
    # 2026-08-28: mip_for_scale's rule flipped from floor(log2(scale)) to
    # ceil, so the UNCLAMPED band is now (0.5, 1.0] rather than [1, 2) --
    # entirely inside the residuals already measured above, so this filter-
    # reach argument (not the old [1,2) one) was always the real reason 2px
    # is enough, and no value here needs to change.
    #
    # TASK-031.70: past the coarsest level paint() now blits that level
    # box-reduced (reduction_for()), so the residual is back in (0.5, 1] there
    # too, and the minifying band above is reached only past MAX_REDUCTIONS or
    # with level 0 as the coarsest level. Both sizes then count reduced pixels.
    # Since TASK-031.75 each block is clipped to its core, so the pads no
    # longer overwrite a neighbour. A tiled paint still differs from one draw
    # by each block's span rounding (up to 6 measured), so the B-D-d
    # paragraph's "byte-identical" holds on the blank fixture only.
    #
    # PAINT_BLOCK_PX: at fit-to-view (the whole map exposed at once, e.g.
    # right after opening a file), a single render_rect() call over the
    # entire exposedRect would allocate one full-canvas-sized stitched
    # scratch array (675 MiB on this project's biggest real map) ON TOP OF
    # the persistent warm cache -- a real transient memory regression
    # against the old single-buffer approach this phase is supposed to
    # avoid reintroducing. Tiling a large exposedRect into PAINT_BLOCK_PX
    # sub-blocks (each independently padded and drawn) bounds that scratch
    # to a small, fixed size regardless of how much of the canvas is
    # exposed at once.
    PAINT_PAD_PX = 2
    PAINT_BLOCK_PX = 2048

    def __init__(
        self,
        cache: IsoChunkCache | FlatChunkCache | SlopedChunkCache,
        *,
        placeholders: bool = False,
        on_placeholder: Callable[[int], None] | None = None,
    ):
        super().__init__()
        self._cache = cache
        # Scene space is pinned to the REFERENCE level permanently (plan
        # decision D2), so boundingRect never follows the selected mip --
        # that's what leaves _pick_tile/_pos_on_map/the overscroll scene
        # rect/set_isometric/wheelEvent untouched by this whole track.
        canvas_w, canvas_h = cache.canvas_dims()
        self._bounding_rect = QRectF(0, 0, canvas_w, canvas_h)
        # Write-only, for tests/debugging to see what paint() selected.
        # paint() never reads it back: selection stays a pure function of
        # the painter transform (see _select_mip). It records the LAST
        # paint only, so a reader treating it as "the level this render
        # chose" has to have driven exactly one paint (Phase B-D-d's tests
        # do, via a single scene.render() -- worth keeping in mind before
        # reusing it after a repaint that Qt may have split).
        self._last_mip = 0
        # Write-only like _last_mip: the box reductions the last paint applied (reduction_for()).
        self._last_reduction = 0
        # Write-only like _last_mip: the QImage format of the last block drawn.
        self._last_blit_format: QImage.Format | None = None
        # Cleared once, on this item's first paint only -- one new
        # MapCanvasItem is built per MapView.set_source(), so this is
        # exactly "first paint of the current canvas item" with no
        # plumbing back to the load path that constructed it.
        self._first_paint_pending = True
        # Optional (elapsed_seconds, mip) callback, called on EVERY paint
        # while installed. Plain attribute: a QGraphicsItem is not a QObject.
        self._on_paint_timed: Callable[[float, int], None] | None = None
        # Placeholder paints (TASK-031.25, see paint()): live paints across a level change only.
        self._placeholders = placeholders
        # The last level a live paint drew for real outside a wait, and the level waited on.
        self._settled_mip: int | None = None
        self._pending_mip: int | None = None
        # The source level the paint that set the pending level drew from (_kept_source()).
        self._pending_source: int | None = None
        # Write-only like _last_mip: the level the last paint actually drew (a placeholder's F).
        self._last_drawn_mip: int | None = None
        # Called with the level once per new pending level, from inside paint().
        self.on_placeholder = on_placeholder
        # Pre-rendered frames for the next zoom notch (TASK-031.71), and write-only like
        # _last_mip: the last live paint's use of them (_blit_preframe()).
        self._preframes: list = []
        # Frames a hit consumed, freed by drop_preframes() at the next settle (TASK-031.76).
        self._spent_preframes: list = []
        self._last_preframe: str | None = None
        # The map's colour mood (MapView.set_colour_grade()), painted over every draw; None paints nothing.
        self.grade: colour_mood.MoodGrade | None = None
        # Live cores a cold layer mask kept from drawing (TASK-031.94), until a paint draws them.
        self._mask_owed = OwedCores()
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)

    def _select_mip(self, painter: QPainter) -> int:
        """The mip level to paint from, as a pure function of `painter`'s
        transform -- no hysteresis, no stored state. Same view state must
        always yield the same pixels, or every scene-render byte-identity
        check in this track becomes history-dependent.

        Reads deviceTransform(), not worldTransform(): measured, at
        QT_SCALE_FACTOR=2 the device transform's m11 is 6.0 where world's
        is 3.0, so selecting from device gets HiDPI right for free. The
        blit itself stays in logical coordinates, so DPR never enters the
        destination-rect math.

        The rule itself (clamp(ceil(log2(scale)), coarsest, finest), plus
        the degenerate scale <= 0 guard) lives on the cache as
        mip_for_scale() and is deliberately not restated here -- Phase
        B-D-c carried a local copy only because it clamped the floor at the
        reference level; Phase B-D-d, which extends selection below the
        reference, has nothing left to add to the cache's own rule.

        ceil(log2(scale)) is derived, not tuned (2026-08-28: was floor,
        see git history for the [1, 2)-residual rule this replaced): one
        level-L pixel covers mip_scale(L) * scale device pixels, and
        requiring that be <= 1 (never magnify) is exactly L >= log2(scale).
        Residual magnification then lands in (0.5, 1.0] whenever the
        derived level is actually available -- below the coarsest
        enumerated level the clamp binds instead and the residual becomes
        a minification, bounded only by how far MapView's zoom-out floor
        lets the view go; above the finest enumerated level the clamp
        binds the other way and the residual becomes a magnification,
        bounded only by how far MapView's zoom-in ceiling lets the view go
        (see _capture_zoom_baseline for both)."""
        return self._cache.mip_for_scale(_max_axis_scale(painter.deviceTransform()))

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        first_paint = self._first_paint_pending
        self._first_paint_pending = False
        # Read once into a local: the viewer drops the callback as soon as it
        # reports, and the finally below must see what this paint started with.
        on_paint_timed = self._on_paint_timed
        paint_t0 = time.perf_counter() if on_paint_timed is not None else 0.0
        # DESCAPE_STALL_DUMP (bench): a paint over 150 ms writes its stack. Not the first, slow every load.
        armed = not first_paint and perf_trace.is_enabled() and zoom_preframe.arm_stall_dump(
            0.15, f"# paint {time.strftime('%H:%M:%S')} last mip {self._last_mip}")
        try:
            with perf_trace.phase("repaint"):
                rect = option.exposedRect.intersected(self._bounding_rect)
                if rect.isEmpty():
                    return
                mip = self._select_mip(painter)
                self._last_mip = mip
                perf_trace.view_mip(mip)
                # widget is None for QGraphicsScene.render() (captures): those never take a placeholder.
                drawn = self._level_to_draw(mip, rect, widget is not None, _max_axis_scale(painter.deviceTransform()))
                self._last_drawn_mip = drawn
                live = widget is not None
                visible = visible_scene_rect(painter, widget) if live else None
                blitted = live and drawn == mip and self._blit_preframe(painter, rect, widget, mip)
                if blitted:
                    self._mask_owed.prune(mip, self._last_reduction, visible)
                    self._mask_owed.paid_within(mip, rect)  # a frame only renders over fully cached chunks
                    self._settle_masks()
                else:
                    self._draw_level(painter, drawn, rect, live=live, visible=visible)
                if self.grade is not None:
                    with perf_trace.repaint_phase("grade"):
                        paint_colour_grade(painter, rect, self.grade)
        finally:
            # Every paint, not just the first, and including the early
            # return above: whoever installed the callback is summing them.
            if armed:
                zoom_preframe.cancel_stall_dump()
            if on_paint_timed is not None:
                on_paint_timed(time.perf_counter() - paint_t0, self._last_mip)
            if first_paint:
                perf_trace.first_paint_done()

    def _blit_preframe(self, painter: QPainter, rect: QRectF, widget, mip: int) -> bool:
        """Copies a pre-rendered frame (TASK-031.71) 1:1 instead of drawing the
        level, when one was rendered under exactly this paint's key and the
        level's chunks under it are unchanged; True if it did. A hit consumes
        every frame, since the view has moved, kept until the next settle
        frees them. _last_preframe records the
        outcome for the zoom bench: `hit`, or `miss <reason>`."""
        if not self._preframes:
            self._last_preframe = "miss none"
            return False
        device, hints, dpr = painter.deviceTransform(), painter.renderHints(), widget.devicePixelRatioF()
        offset = zoom_preframe.viewport_offset(widget)
        key = zoom_preframe.paint_key(device, rect, widget.size(), offset, hints, dpr, self._bounding_rect)
        frame = next((f for f in self._preframes if f.key == key and f.mip == mip), None)
        if frame is None:
            self._last_preframe = "miss key"
            return False
        if not self._cache.paints_without_build(mip) or not self._cache.stamps_current(frame.stamps):
            self._last_preframe = "miss stale"
            return False
        # A freed multi-MB image can go back to the OS inside the paint (1-2 ms, TASK-031.76).
        self._spent_preframes += self._preframes
        self._preframes = []
        with perf_trace.repaint_phase("blit"):
            zoom_preframe.blit_frame(painter, frame)
        self._last_reduction = frame.reduction
        self._last_blit_format = frame.blit_format
        self._last_preframe = "hit"
        if zoom_preframe.CHECK:
            viewport_device = zoom_preframe.viewport_device_rect(widget, widget.size())
            zoom_preframe.check_hit(self, frame, device, rect, viewport_device, hints, dpr)
        return True

    def add_preframe(self, frame) -> None:
        """Stores a finished frame for a later paint; at most one per key."""
        self._preframes = [f for f in self._preframes if f.key != frame.key] + [frame]

    def drop_preframes(self) -> None:
        self._preframes = []
        self._spent_preframes = []

    def _draw_level(self, painter: QPainter, mip: int, rect: QRectF, live: bool = False,
                    visible: QRectF | None = None) -> None:
        """Blits level `mip` over the scene rect `rect` (already clipped to
        boundingRect()), whatever level the paint selected: the selected one,
        or a placeholder's source level (TASK-031.25). Its own reduction k,
        scale and RGB32 gate are `mip`'s, so a placeholder from level 0 keeps
        the point overload and one from the coarsest level its k. `live`: a
        viewport paint, whose cold layer masks load off the GUI thread;
        `visible` its viewport's scene rect, past which owed cores are dropped."""
        device = painter.deviceTransform()
        k = self.reduction_at(mip, _max_axis_scale(device))
        self._last_reduction = k
        if k and self._cache.opening_pack_cold(mip) and self._covers_level(mip, rect, _max_axis_scale(device)):
            self._cache.derive_opening_pack(mip)
        if live:
            self._mask_owed.prune(mip, k, visible)
        for draw in self._level_blocks(device, mip, rect, k, live=live):
            with perf_trace.repaint_phase("blit"):
                draw(painter)
                self._last_blit_format = draw.format
        if live:
            self._settle_masks()

    def _mask_holder(self) -> tuple:
        return ("paint", id(self))

    def _settle_masks(self) -> None:
        # Nothing owed: the paint's pins and waits go, so mask_queue can evict and owed() drops.
        if not self._mask_owed:
            self.release_masks()

    def _on_mask_ready(self, key: tuple[str, int]) -> None:
        """mask_queue waiter: repaints the cores waiting on `key`, settled view or not, without new input."""
        for core in self._mask_owed.cores_for(key):
            self.update(core)

    def mask_owed(self) -> int:
        """Visible live cores of the last drawn level still waiting on a layer mask: such a frame is not sharp."""
        return len(self._mask_owed)

    def release_masks(self) -> None:
        """Drops this item's owed cores, mask pins and waits: it is leaving the scene, or owes nothing."""
        self._mask_owed.clear()
        queue = mask_queue.installed()
        if queue is not None:
            queue.release(self._mask_holder())
            queue.detach(self._on_mask_ready)

    def _core_fallback(self, device: QTransform, mip: int, core: QRectF):
        """Draws for a block owed a mask: the nearest other resident level
        whose chunks under `core` are all cached, clipped to it, or nothing
        (the scene background). Never composes, so never builds a cold level."""
        scale = _max_axis_scale(device)
        levels = sorted(
            (abs(level - mip), level > mip, level)
            for level in self._cache.mip_levels()
            if level != mip and level <= mip + 1 and self._cache.is_level_resident(level)
        )
        for _distance, _finer, level in levels:
            if self._view_missing(level, core, scale) == 0:
                for draw in self._level_blocks(device, level, core, self.reduction_at(level, scale), live=True, fallback=False):
                    draw.clip = core if draw.clip is None else draw.clip.intersected(core)
                    yield draw
                return

    def _level_blocks(self, device: QTransform, mip: int, rect: QRectF, k: int, live: bool = False, fallback: bool = True):
        """Yields one _BlockDraw per block _draw_level() blits for level `mip`
        reduced k times over `rect` under the painter device transform
        `device`: the block fetched (render_rect() or render_reduced_rect())
        and converted, with its destination. A generator, so a paint holds one
        block's scratch at a time; a pre-rendered frame (TASK-031.71) lists
        them once and draws them strip by strip. `live` fetches inside
        mask_queue.live(): a block owed a layer mask draws _core_fallback()
        instead (with `fallback`) and is recorded until a paint completes it."""
        # Everything below tiles and pads in LEVEL pixels, deriving each
        # destination rect in scene units by multiplying back by `scale`.
        # Doing it the other way (tiling in scene units) would round block
        # edges independently per block, so adjacent blocks' destination
        # rects could fail to abut -- a block's edge is the same integer
        # times the same `scale` as its neighbour's, so this way they always
        # do (exact at a power of two, not at the native tier's 2/3: TASK-599).
        # Past the coarsest non-zero level, blit its box-reduced copy k times smaller (TASK-031.70);
        # "level pixels" below then means reduced-k pixels.
        scale = self._cache.mip_scale(mip) * (1 << k)
        level_rect = level_rect_for(self._cache, mip, rect, k)
        if level_rect is None:
            return
        x0, y0, x1, y1 = level_rect
        canvas_w, canvas_h = self._cache.reduced_dims(mip, k) if k else self._cache.canvas_dims(mip)
        # A non-scaling device transform keeps level 0's point overload on RGB888 (no gate).
        to_rgb32 = (scale != 1.0 or device.type() > QTransform.TxTranslate) and _rgb32_blit_ok(device, scale)

        # Tile [x0,x1)x[y0,y1) into PAINT_BLOCK_PX-aligned sub-blocks (grid
        # anchored at the canvas origin, not at x0/y0, so repeated partial
        # exposures of the same region always request the same block
        # boundaries -- irrelevant to correctness, since each block is
        # independently correct, but keeps cache chunk-fetch patterns
        # stable across paint calls). Each block draws only its core: the pad stays in the source
        # so the filter sees real neighbours there, as Qt clamps at toAlignedRect(sr) (TASK-031.75).
        block_x0 = (x0 // self.PAINT_BLOCK_PX) * self.PAINT_BLOCK_PX
        block_y0 = (y0 // self.PAINT_BLOCK_PX) * self.PAINT_BLOCK_PX
        for by in range(block_y0, y1, self.PAINT_BLOCK_PX):
            for bx in range(block_x0, x1, self.PAINT_BLOCK_PX):
                cx0, cy0 = max(bx, x0), max(by, y0)
                cx1 = min(bx + self.PAINT_BLOCK_PX, x1)
                cy1 = min(by + self.PAINT_BLOCK_PX, y1)
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                px0 = max(0, cx0 - self.PAINT_PAD_PX)
                py0 = max(0, cy0 - self.PAINT_PAD_PX)
                px1 = min(canvas_w, cx1 + self.PAINT_PAD_PX)
                py1 = min(canvas_h, cy1 + self.PAINT_PAD_PX)
                render_start = time.perf_counter()
                core = QRectF(cx0 * scale, cy0 * scale, (cx1 - cx0) * scale, (cy1 - cy0) * scale)
                try:
                    with mask_queue.live(self._mask_holder(), self._on_mask_ready) if live else nullcontext():
                        if k:
                            block = self._cache.render_reduced_rect(px0, py0, px1, py1, mip, k)
                        else:
                            block = self._cache.render_rect(px0, py0, px1, py1, mip=mip)
                except mask_queue.MaskPending as pending:
                    if fallback:
                        self._mask_owed.owe((mip, k, bx, by), core, pending.key)
                        yield from self._core_fallback(device, mip, core)
                    continue
                if live and fallback:
                    self._mask_owed.paid((mip, k, bx, by), core)
                convert_start = time.perf_counter()
                if block.size == 0:
                    continue
                with perf_trace.repaint_phase("blit"):
                    h, w = block.shape[:2]
                    contiguous = np.ascontiguousarray(block)
                    qimg = QImage(contiguous.data, w, h, 3 * w, QImage.Format_RGB888)
                    if to_rgb32:
                        qimg = qimg.convertToFormat(QImage.Format_RGB32)
                    convert_end = time.perf_counter()
                    if scale == 1.0:
                        # Level 0 always keeps the point overload (not bit-identical to the scaled
                        # path); at a non-scaling transform its RGB888 source too, for the 1:1 bars.
                        draw = _BlockDraw(qimg, contiguous, point=(px0, py0), clip=core)
                    elif k:
                        # The reduced canvas overhangs boundingRect by under a reduced pixel: trim the
                        # source fractionally, so the mapping (and the pixels inside) stay unchanged.
                        sw = min(float(w), self._bounding_rect.width() / scale - px0)
                        sh = min(float(h), self._bounding_rect.height() / scale - py0)
                        draw = _BlockDraw(
                            qimg,
                            contiguous,
                            target=QRectF(px0 * scale, py0 * scale, sw * scale, sh * scale),
                            source=QRectF(0, 0, sw, sh),
                            clip=core,
                        )
                    else:
                        draw = _BlockDraw(
                            qimg,
                            contiguous,
                            target=QRectF(px0 * scale, py0 * scale, w * scale, h * scale),
                            source=QRectF(0, 0, w, h),
                            clip=core,
                        )
                draw.render_ms = (convert_start - render_start) * 1000
                draw.convert_ms = (convert_end - convert_start) * 1000
                draw.k = k
                yield draw

    def frame_plan(self, device: QTransform, rect: QRectF) -> tuple[int, int, tuple[int, int, int, int]] | None:
        """(mip, k, level_rect) a live paint of scene rect `rect` under the
        painter device transform `device` would blit for real, or None where
        it would draw a placeholder or build anything (TASK-031.71: a
        pre-rendered frame never composites a chunk or builds a level)."""
        rect = rect.intersected(self._bounding_rect)
        if rect.isEmpty():
            return None
        scale = _max_axis_scale(device)
        mip = self._cache.mip_for_scale(scale)
        if not self._cache.paints_without_build(mip) or self._view_missing(mip, rect, scale):
            return None
        k = self.reduction_at(mip, scale)
        level_rect = level_rect_for(self._cache, mip, rect, k)
        return None if level_rect is None else (mip, k, level_rect)

    def frame_stamps(self, mip: int, rect: QRectF, device_scale: float) -> tuple | None:
        """The cache's chunk_stamps() over every real chunk a paint of `rect` at
        `mip` reads (view_chunks()), or None if one is uncached."""
        chunks = self.view_chunks(mip, rect.intersected(self._bounding_rect), device_scale)
        return None if chunks is None else self._cache.chunk_stamps(mip, *chunks)

    def reduction_at(self, mip: int, max_axis_scale: float) -> int:
        """The box reductions paint() applies to level `mip` at a device
        scale: reduction_for() at the coarsest non-zero level, else 0."""
        if mip != self._cache.mip_levels()[0] or mip == 0:
            return 0
        # The coarse side is power-of-two below the reference, so this ratio is an exact octave.
        octave = round(-math.log2(self._cache.mip_scale(mip)))
        return reduction_for(octave, max_axis_scale)

    def _level_to_draw(self, mip: int, rect: QRectF, live: bool, device_scale: float) -> int:
        """The level a paint that selected `mip` draws, moving the settled and
        pending state (TASK-031.25 D1, D2, D4, D5). Branch numbers are the
        plan's Step 2."""
        if not live or not self._placeholders:
            return mip  # 1: captures and placeholders off, state untouched
        if mip == self._settled_mip:
            self._pending_mip = self._pending_source = None  # 2: a zoom back to the settled level ends the wait
            return mip
        if self.view_ready(mip, rect, device_scale):
            if mip != self._pending_mip:
                self._settle(mip)  # 3: a pending level settles only through refine() (D2)
            return mip
        cache = self._cache
        if cache.is_level_resident(mip) or cache.level_warmable(mip):
            source = self._kept_source(mip, rect, device_scale)
            missing_counts = None
            if source is None:
                if perf_trace.is_enabled():
                    missing_counts = {}
                    source = self._placeholder_source(mip, rect, device_scale, missing_counts=missing_counts)
                else:
                    source = self._placeholder_source(mip, rect, device_scale)
            if source is not None:  # 4
                if mip != self._pending_mip:
                    self._pending_mip = mip
                    self._pending_source = source
                    if self.on_placeholder is not None:
                        self.on_placeholder(mip)
                perf_trace.level_event(f"placeholder<{source}", mip, 0.0, split=missing_counts)
                return source
        if mip != self._pending_mip:
            self._settle(mip)  # 5: builds here, as without placeholders
        return mip

    def _kept_source(self, mip: int, rect: QRectF, device_scale: float) -> int | None:
        """The source level the paint that made `mip` pending chose (its full
        repaint), while it stays resident and within PLACEHOLDER_MAX_MISSING
        for `rect`: a hover-sized partial paint then draws the level the rest
        of the frame shows, not a nearer one D4 would rank first for its rect."""
        source = self._pending_source
        if mip != self._pending_mip or source is None or not self._cache.is_level_resident(source):
            return None
        return source if self._view_missing(source, rect, device_scale) <= PLACEHOLDER_MAX_MISSING else None

    def _settle(self, mip: int) -> None:
        self._settled_mip = mip
        self._pending_mip = None
        self._pending_source = None

    def set_placeholders(self, on: bool) -> None:
        """Turns placeholder paints on or off. Off settles a pending level;
        on takes the level last selected as settled, since paints made while
        off never moved the state."""
        if not on:
            self.force_settle()
        elif not self._placeholders:
            self._settled_mip = self._last_mip
        self._placeholders = on

    def pending_mip(self) -> int | None:
        return self._pending_mip

    def pending_source(self) -> int | None:
        return self._pending_source

    def refine(self, mip: int) -> None:
        """Settles `mip` if it is the pending level and repaints: the viewer
        calls this once the view's chunks at it are cached (D2)."""
        if mip != self._pending_mip:
            return
        self._settle(mip)
        self.update()

    def force_settle(self) -> None:
        """Settles the pending level, if any, and repaints; the next paint
        draws it for real and builds it if it must (the watchdog's way out)."""
        if self._pending_mip is None:
            return
        self._settle(self._pending_mip)
        self.update()

    def view_chunks(self, mip: int, scene_rect: QRectF, device_scale: float = 0.0) -> tuple[int, int, int, int] | None:
        """(cx0, cy0, cx1, cy1), the inclusive LEVEL-`mip` chunk range a paint
        of `scene_rect` reads at `mip`: level_rect_for() padded by
        PAINT_PAD_PX as each block pads, and at a reduced coarsest level
        (device_scale, reduction_at()) every real chunk under the reduced
        chunks it touches. None for an empty rect. The paint's readiness
        test, the viewer's refine check and the pending warm's range (D3)."""
        cache = self._cache
        k = self.reduction_at(mip, device_scale)
        level_rect = level_rect_for(cache, mip, scene_rect, k)
        if level_rect is None:
            return None
        x0, y0, x1, y1 = level_rect
        pad = self.PAINT_PAD_PX
        canvas_w, canvas_h = cache.reduced_dims(mip, k) if k else cache.canvas_dims(mip)
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(canvas_w, x1 + pad), min(canvas_h, y1 + pad)
        cx0, cy0, cx1, cy1 = cache.chunk_index_range(mip, x0, y0, x1, y1)
        if k:
            level_w, level_h = cache.canvas_dims(mip)
            max_cx, max_cy = (level_w - 1) // cache.chunk_px, (level_h - 1) // cache.chunk_px
            cx0, cy0 = cx0 << k, cy0 << k
            cx1, cy1 = min(((cx1 + 1) << k) - 1, max_cx), min(((cy1 + 1) << k) - 1, max_cy)
        return cx0, cy0, cx1, cy1

    def _covers_level(self, mip: int, scene_rect: QRectF, device_scale: float) -> bool:
        """Whether a paint of `scene_rect` at `mip` reads every real chunk of the level."""
        chunks = self.view_chunks(mip, scene_rect, device_scale)
        if chunks is None:
            return False
        level_w, level_h = self._cache.canvas_dims(mip)
        size = self._cache.chunk_px
        return chunks == (0, 0, (level_w - 1) // size, (level_h - 1) // size)

    def _view_missing(self, mip: int, scene_rect: QRectF, device_scale: float) -> int:
        """Uncached chunks in view_chunks(mip, scene_rect)."""
        chunks = self.view_chunks(mip, scene_rect, device_scale)
        if chunks is None:
            return 0
        cx0, cy0, cx1, cy1 = chunks
        size = self._cache.chunk_px
        return self._cache.missing_chunks(mip, cx0 * size, cy0 * size, (cx1 + 1) * size, (cy1 + 1) * size)

    def view_ready(self, mip: int, scene_rect: QRectF, device_scale: float = 0.0) -> bool:
        """Whether a paint builds nothing: view_chunks() cached at a resident or (pending only) provisionally ready level."""
        chunks = self.view_chunks(mip, scene_rect, device_scale) if mip == self._pending_mip else None
        return self._cache.chunks_ready(mip, chunks) and self._view_missing(mip, scene_rect, device_scale) == 0

    def _placeholder_source(
        self, mip: int, scene_rect: QRectF, device_scale: float, *, missing_counts: dict[str, float] | None = None,
    ) -> int | None:
        """D4's fallback level for a paint of `scene_rect` at `mip`, or None.
        Candidates are the other resident levels, coarser ones at any
        distance and finer ones at distance 1 only; nearest first, coarser on
        a tie. Take the first fully cached level so this paint needn't compose
        chunks. If none is fully cached, take the first within the cap, else
        the coarser candidate with the fewest missing chunks."""
        cache = self._cache
        candidates = []
        for level in cache.mip_levels():
            if level == mip or (level > mip + 1) or not cache.is_level_resident(level):
                continue
            candidates.append((abs(level - mip), level > mip, level))
        candidates.sort()
        fewest: tuple[int, int] | None = None
        cached = within_cap = None
        for _distance, finer, level in candidates:
            missing = self._view_missing(level, scene_rect, device_scale)
            if missing_counts is not None:
                missing_counts[f"missing {level}"] = float(missing)
            if missing == 0 and cached is None:
                if missing_counts is None:
                    return level
                cached = level
            if missing <= PLACEHOLDER_MAX_MISSING and within_cap is None:
                within_cap = level
            if not finer and (fewest is None or missing < fewest[0]):
                fewest = (missing, level)
        if cached is not None:
            return cached
        if within_cap is not None:
            return within_cap
        return None if fewest is None else fewest[1]

    def invalidate_region(self, bbox: tuple[int, int, int, int]) -> None:
        """Schedules a Qt repaint for exactly the given canvas-pixel bbox --
        the Qt-side half of an edit's redraw. Does NOT touch self._cache
        itself (the caller must already have called cache.patch(bbox) --
        see ViewerWindow._apply_dirty); this is purely "please repaint this
        area," so the next paint() call pulls the already-patched pixels.

        Distinct from IsoChunkCache.invalidate_region() (Phase B-B): that
        one evicts cache entries to force a real recomposite; this one
        never touches the cache at all, just Qt's own dirty-region
        tracking. Same name, different class, different layer.

        Also drops any pre-rendered zoom frame: their chunk stamps already
        void them after the cache's patch, this is the second net."""
        x0, y0, x1, y1 = bbox
        self._preframes = []
        self.update(QRectF(x0, y0, x1 - x0, y1 - y0))

    def refresh_canvas_dims(self) -> None:
        """Re-reads canvas_dims() from self._cache and grows boundingRect if
        it changed -- Track P3-g6. SlopedChunkCache.canvas_dims() can now
        change AFTER construction (sprites toggled on at a low
        elev_step_pct stop widens it, see that method's own docstring),
        which nothing before this needed: every other cache's canvas_dims()
        answer is fixed for the cache's whole lifetime, and this class's
        own __init__ only ever read it once on that assumption.

        prepareGeometryChange() MUST precede the assignment -- see
        EdgeTickItem._apply_geometry's own comment for the failure mode if
        reversed (a stale Qt scene-index entry, not a clean failure)."""
        canvas_w, canvas_h = self._cache.canvas_dims()
        rect = QRectF(0, 0, canvas_w, canvas_h)
        if rect == self._bounding_rect:
            return
        self.prepareGeometryChange()
        self._bounding_rect = rect


def _mapped_delta(transform: QTransform, dx: float, dy: float) -> tuple[float, float]:
    """`(dx, dy)` through `transform`'s 2x2 linear part only, dropping the
    translation. A direction is not a point: mapping one with
    QTransform.map() would add the translation and give a vector that
    changes whenever the view scrolls.

    Sits beside _max_axis_scale above, which reads a scale off a QTransform
    the same way."""
    return (
        dx * transform.m11() + dy * transform.m21(),
        dx * transform.m12() + dy * transform.m22(),
    )


class TickPaintStats:
    """What the LAST paint() actually drew. Write-only, the same convention
    MapCanvasItem._last_mip already uses: paint() never reads it back, so
    nothing here can make rendering history-dependent.

    It records ONE paint, so a reader treating it as "what this render
    chose" has to have driven exactly one paint, and Qt may split a repaint
    into several. Its purpose is letting the tests assert device tick length
    and the LOD ladder as numbers rather than by measuring pixels.

    A plain class rather than a dataclass only because viewer.py already
    binds `field` as a loop variable, so dataclasses.field cannot be
    imported here without shadowing it."""

    def __init__(self) -> None:
        self.spacing_px: dict[str, float] = {}
        self.lod: dict[str, edge_ticks.TickLod] = {}
        self.ticks_drawn = 0
        self.labels_drawn = 0
        self.axis_labels_drawn = 0
        self.minor_len_px = 0.0
        self.major_len_px = 0.0
        self.overhang_clipped = False


class EdgeTickItem(QGraphicsItem):
    """The ruler strip of distance ticks just outside the map's own border,
    View > Distance Ticks. Anchors come from the Qt-free descape.edge_ticks;
    everything visual is decided here.

    **self._runs is built once per (dims, interval) and never inside
    paint().** That is load-bearing, not an optimisation: the padded
    bounding rect spans the viewport, so Qt treats this item as exposed on
    essentially every repaint, including every invalidate_region during a
    drag-paint stroke, and a 480x480 at interval 4 is 484 ticks. Do not
    "simplify" the rebuild back into paint(). paint() culls that fixed run
    list against option.exposedRect and batches the survivors per pen, which
    is what keeps a small repaint cheap. The same rule holds for
    self._overhang, the terrain holes Settings > Appearance's "behind
    elevated terrain" clips out (edge_ticks.terrain_overhang()).

    Marks are drawn in DEVICE space, under a reset transform, so a tick is a
    fixed pixel length and a label stays upright and readable at any zoom.
    Scene-space drawing would be sheared and rotated by Flat's
    scale(1, 0.5) + rotate(-45), and sub-pixel at fit-to-view on a 480x480.

    Colours deliberately ignore the chrome theme (settings.get_theme): MapView paints its
    scene background unconditionally to OUTSIDE_MAP_COLOR, so there is no
    light variant of the surface these sit on. Gold is not used either, since
    that's the edit highlight's default color ("live and about to paint"),
    now user-settable via settings.OVERLAY_COLORS."""

    # Majors match the existing map-extent outline; minors are dimmer so the
    # two ranks read apart by brightness as well as by length.
    MAJOR_PEN = QPen(QColor(200, 200, 200), 0)
    MINOR_PEN = QPen(QColor(140, 140, 140), 0)
    LABEL_COLOR = QColor(200, 200, 200)

    # Device-pixel slack added on top of edge_ticks.device_reach_px() before
    # culling: cosmetic pen width plus antialiasing spill.
    CULL_MARGIN_PX = 2.0

    def __init__(
        self,
        map_w: int,
        map_h: int,
        interval: int,
        map_rect: QRectF,
        proj: iso_geometry.IsoProjection | None = None,
        tile_px: int | None = None,
    ) -> None:
        super().__init__()
        self._map_w = map_w
        self._map_h = map_h
        self._interval = interval
        self._proj = proj
        self._tile_px = tile_px
        self._map_rect = QRectF(map_rect)
        self._pad = 0.0
        self._runs: tuple[edge_ticks.EdgeRun, ...] = ()
        self._base_rect = QRectF(map_rect)
        self._bounding_rect = QRectF(map_rect)
        self._font = map_overlay_font(edge_ticks.LABEL_FONT_PX)
        self._overhang: tuple[QPolygonF, ...] = ()
        self._overhang_rects: tuple[QRectF, ...] = ()
        self._behind_terrain = False
        self.stats = TickPaintStats()
        # Same flag, same reason as MapCanvasItem: without it Qt reports the
        # whole boundingRect as exposed and paint()'s cull can never fire.
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self._rebuild()

    def _rebuild(self) -> None:
        self._runs = edge_ticks.edge_runs(
            self._map_w, self._map_h, self._interval, proj=self._proj, tile_px=self._tile_px
        )
        # Unioned with the anchor extent rather than taken as the map rect
        # alone: on a map whose minimum elevation is above 0 the elevation-0
        # anchors sit slightly below canvas_h. The union costs one pass over
        # already-built anchors and removes the question entirely.
        xs = [x for run in self._runs for x, _y in run.anchors]
        ys = [y for run in self._runs for _x, y in run.anchors]
        anchors_rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        self._base_rect = self._map_rect.united(anchors_rect)
        self._apply_geometry()

    def _apply_geometry(self) -> None:
        rect = self._base_rect.adjusted(-self._pad, -self._pad, self._pad, self._pad)
        if rect == self._bounding_rect:
            return
        # prepareGeometryChange() MUST precede the assignment. Reversed, Qt
        # keeps the stale index entry and the symptom is intermittent
        # leftover tick fragments after a scroll, not a clean failure.
        self.prepareGeometryChange()
        self._bounding_rect = rect

    def set_interval(self, interval: int) -> None:
        if interval == self._interval:
            return
        self._interval = interval
        self._rebuild()
        self.update()

    def set_label_font_px(self, font_px: int) -> None:
        """Rebuilds the label font. Does NOT recompute the pad itself --
        the pad depends on both font_px and the view's min scale, and
        MapView.apply_distance_tick_font() already knows the latter via
        _repad_edge_ticks(), so it calls that right after this rather than
        this item duplicating that floor/current-scale min() logic."""
        if font_px == self._font.pixelSize():
            return
        self._font = map_overlay_font(font_px)
        self.update()

    def set_min_view_scale(self, scale: float | None) -> None:
        """Re-pads the bounding rect for the SMALLEST scale the view can
        reach. A constant device tick length means the scene-unit overhang
        grows without bound as the view zooms out, so the pad cannot be a
        fixed fraction of the map: at the coarsest mip on a narrow viewport
        the real overhang exceeds MapView.OVERSCROLL_FRACTION outright."""
        if scale is None or scale <= 0:
            return
        pad = edge_ticks.scene_pad(scale, self._font.pixelSize())
        if pad == self._pad:
            return
        self._pad = pad
        self._apply_geometry()

    def set_overhang(self, polys) -> None:
        """The scene-space terrain overhang paint() clips out while behind-terrain is on."""
        self._overhang = tuple(polys)
        self._overhang_rects = tuple(poly.boundingRect() for poly in self._overhang)
        self.update()

    def set_behind_terrain(self, on: bool) -> None:
        if on == self._behind_terrain:
            return
        self._behind_terrain = on
        self.update()

    def _overhang_clip(self, option) -> QPainterPath | None:
        """The item rect with each exposed overhang polygon as a hole, or None
        to paint unclipped, byte-identical to the option being off."""
        if not self._behind_terrain:
            return None
        rect = getattr(option, "exposedRect", None)
        everything = rect is None or rect.isEmpty()
        holes = [p for p, r in zip(self._overhang, self._overhang_rects, strict=True) if everything or r.intersects(rect)]
        if not holes:
            return None
        clip = QPainterPath()
        clip.setFillRule(Qt.OddEvenFill)
        clip.addRect(self._bounding_rect)
        for poly in holes:
            clip.addPolygon(poly)
            clip.closeSubpath()
        return clip

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        with perf_trace.phase("repaint"):
            # worldTransform(), NOT deviceTransform(): resetTransform() below
            # puts drawing in the painter's logical device coordinates, and
            # worldTransform() maps scene into those same coordinates.
            # deviceTransform() folds in the device pixel ratio, which would
            # halve every tick on a HiDPI screen. MapCanvasItem._select_mip
            # reads deviceTransform() deliberately, for texel density, which is
            # a different question.
            world = painter.worldTransform()
            stats = TickPaintStats()
            self.stats = stats
            exposed = self._exposed_device_rect(world, option)
            clip = self._overhang_clip(option)

            painter.save()
            try:
                if clip is not None:
                    # Set in scene space; QPainter keeps it in device space, so it survives the reset.
                    painter.setClipPath(clip, Qt.IntersectClip)
                    stats.overhang_clipped = True
                painter.resetTransform()
                painter.setFont(self._font)
                for run in self._runs:
                    out_x, out_y = _mapped_delta(world, *run.outward)
                    reach = math.hypot(out_x, out_y)
                    if reach <= 0:
                        continue
                    unit_x, unit_y = out_x / reach, out_y / reach
                    step_x, step_y = _mapped_delta(world, *run.minor_step)
                    spacing = math.hypot(step_x, step_y)
                    lod = edge_ticks.tick_lod(spacing)
                    stats.spacing_px[run.edge] = spacing
                    stats.lod[run.edge] = lod
                    if not lod.draw_edge:
                        continue
                    self._paint_run(painter, world, run, lod, unit_x, unit_y, stats, exposed)
            finally:
                # Restored even on an exception: a leaked identity transform
                # would corrupt whatever paints after this item, and the symptom
                # (stale, misplaced marks) looks exactly like the boundingRect
                # bug above.
                painter.restore()

    def _exposed_device_rect(self, world, option) -> QRectF | None:
        """`option`'s exposed area in DEVICE space, grown by the furthest any
        mark can land from its anchor, or None for "cull nothing".

        None covers both a caller that passes no option at all (the tests'
        direct paint() calls) and an empty exposed rect. Grown by
        edge_ticks.device_reach_px, which is that module's own bound on the
        outermost drawn pixel and so covers a label as well as its tick:
        an anchor outside this rect cannot paint inside the exposed one.
        world.mapRect gives the bounding rect of the mapped quad, which under
        Flat's rotate-and-squash is a superset. Over-covering is free."""
        rect = getattr(option, "exposedRect", None)
        if rect is None or rect.isEmpty():
            return None
        margin = edge_ticks.device_reach_px(self._font.pixelSize()) + self.CULL_MARGIN_PX
        return world.mapRect(QRectF(rect)).adjusted(-margin, -margin, margin, margin)

    def _paint_run(self, painter, world, run, lod, unit_x, unit_y, stats, exposed=None) -> None:
        minors: list[QLineF] = []
        majors: list[QLineF] = []
        labels: list[tuple[QRectF, str]] = []
        for index, (anchor_x, anchor_y) in enumerate(run.anchors):
            major = run.majors[index]
            if not major and not lod.draw_minors:
                continue
            point = world.map(QPointF(anchor_x, anchor_y))
            if exposed is not None and not exposed.contains(point):
                continue
            length = edge_ticks.MAJOR_TICK_PX if major else edge_ticks.MINOR_TICK_PX
            (majors if major else minors).append(
                QLineF(
                    point.x(),
                    point.y(),
                    point.x() + unit_x * length,
                    point.y() + unit_y * length,
                )
            )
            stats.ticks_drawn += 1
            if major:
                stats.major_len_px = length
            else:
                stats.minor_len_px = length
            if not (major and lod.draw_labels):
                continue
            font_px = self._font.pixelSize()
            label_center = edge_ticks.label_center_px(font_px)
            box_w, box_h = edge_ticks.label_box_px(font_px)
            center_x = point.x() + unit_x * label_center
            center_y = point.y() + unit_y * label_center
            box = QRectF(
                center_x - box_w / 2.0,
                center_y - box_h / 2.0,
                box_w,
                box_h,
            )
            labels.append((box, str(run.tiles[index])))
            stats.labels_drawn += 1
        if lod.draw_labels and run.anchors:
            # One letter per edge, at the middle anchor, outboard of the numbers.
            anchor_x, anchor_y = run.anchors[len(run.anchors) // 2]
            point = world.map(QPointF(anchor_x, anchor_y))
            if exposed is None or exposed.contains(point):
                font_px = self._font.pixelSize()
                center = edge_ticks.axis_label_center_px(font_px)
                box_w, box_h = edge_ticks.axis_label_box_px(font_px)
                center_x = point.x() + unit_x * center
                center_y = point.y() + unit_y * center
                box = QRectF(center_x - box_w / 2.0, center_y - box_h / 2.0, box_w, box_h)
                labels.append((box, edge_ticks.axis_letter(run.edge)))
                stats.axis_labels_drawn += 1
        # One drawLines per pen instead of one drawLine per tick. Adjacent
        # ticks are >= 4 device px apart, so grouping cannot share a pixel.
        if minors:
            painter.setPen(self.MINOR_PEN)
            painter.drawLines(minors)
        if majors:
            painter.setPen(self.MAJOR_PEN)
            painter.drawLines(majors)
        if labels:
            painter.setPen(self.LABEL_COLOR)
            for box, text in labels:
                painter.drawText(box, Qt.AlignCenter, text)


class ChunkedPathItem(QGraphicsItem):
    """A QGraphicsPathItem split into one QPainterPath per map chunk, so a
    unit-outline overlay rebuilds only the chunks an edit touched
    (descape.outline_chunks, TASK-031.42), and paint() strokes only the
    chunks the exposed rect meets.

    Stroking the subpaths in several drawPath() calls gives the same pixels as
    one call because the pen is opaque and MapView sets no Antialiasing hint
    (tests/test_footprint_outlines.py pins byte identity). boundingRect() is
    QGraphicsPathItem's rule: the control-point rect, padded by half the pen
    width when it is not 0."""

    # Device-pixel slack on the cull, so a stroke on a chunk rect's edge is never culled.
    CULL_MARGIN_PX = 2.0
    # More changed chunk rects than this in one set_chunks() repaint the whole item instead.
    UPDATE_RECTS_MAX = 32

    def __init__(self, pen: QPen) -> None:
        super().__init__()
        self._pen = QPen(pen)
        self._paths: dict[tuple[int, int], QPainterPath] = {}
        self._rects: dict[tuple[int, int], QRectF] = {}
        self._bounds = QRectF()
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self.setAcceptedMouseButtons(Qt.NoButton)

    def pen(self) -> QPen:
        return QPen(self._pen)

    def setPen(self, pen: QPen) -> None:
        if pen == self._pen:
            return
        width_changed = pen.widthF() != self._pen.widthF()
        self._pen = QPen(pen)
        if width_changed:
            self._rects = {chunk: self._rect_of(path) for chunk, path in self._paths.items()}
            self._set_bounds()
        self.update()

    def _rect_of(self, path: QPainterPath) -> QRectF:
        rect = path.controlPointRect()
        half = self._pen.widthF() / 2.0
        return rect.adjusted(-half, -half, half, half) if half else rect

    def _set_bounds(self) -> None:
        bounds = QRectF()
        for rect in self._rects.values():
            bounds = bounds.united(rect)
        if bounds != self._bounds:
            self.prepareGeometryChange()
            self._bounds = bounds

    def set_chunk(self, chunk: tuple[int, int], path: QPainterPath | None) -> None:
        """Replaces one chunk's path; None or an empty path drops the chunk."""
        self.set_chunks({chunk: path})

    def set_chunks(self, updates: dict[tuple[int, int], QPainterPath | None]) -> None:
        """set_chunk() for many chunks, with one bounds update for the lot."""
        dirty_rects = []
        for chunk, path in updates.items():
            old_rect = self._rects.pop(chunk, None)
            self._paths.pop(chunk, None)
            if old_rect is not None:
                dirty_rects.append(old_rect)
            if path is not None and not path.isEmpty():
                self._paths[chunk] = path
                rect = self._rects[chunk] = self._rect_of(path)
                dirty_rects.append(rect)
        if not dirty_rects:
            return
        self._set_bounds()
        if len(dirty_rects) > self.UPDATE_RECTS_MAX:
            # A rebuild of many chunks: one whole-item update, as QGraphicsPathItem.setPath() does.
            self.update()
            return
        for rect in dirty_rects:
            self.update(rect)

    def clear(self) -> None:
        if not self._paths:
            return
        self.update()
        self._paths.clear()
        self._rects.clear()
        self._set_bounds()

    def chunks(self) -> dict[tuple[int, int], QPainterPath]:
        return dict(self._paths)

    def chunk_count(self) -> int:
        return len(self._paths)

    def path(self) -> QPainterPath:
        """Every chunk's path in one, in chunk order: for tests and the eyeball tools."""
        union = QPainterPath()
        for chunk in sorted(self._paths):
            union.addPath(self._paths[chunk])
        return union

    def boundingRect(self) -> QRectF:
        return QRectF(self._bounds)

    def paint(self, painter, option, widget=None) -> None:
        if not self._paths:
            return
        painter.setPen(self._pen)
        painter.setBrush(Qt.NoBrush)
        cull = None
        exposed = getattr(option, "exposedRect", None)
        if exposed is not None and not exposed.isEmpty():
            transform = painter.worldTransform()
            inverse, invertible = transform.inverted()
            if invertible:
                pad = self.CULL_MARGIN_PX + self._pen.widthF()
                cull = inverse.mapRect(transform.mapRect(exposed).adjusted(-pad, -pad, pad, pad))
        for chunk, path in self._paths.items():
            if cull is None or self._rects[chunk].intersects(cull):
                painter.drawPath(path)


class GridItem(QGraphicsItem):
    """View > Grid's ground-plane lattice: one line per tile boundary over the
    whole map, with a major at the spacing set in View > Grid. Geometry comes from the
    Qt-free descape.grid_overlay.

    Not the usual grid. With Follow Terrain Elevation on (and always in Flat)
    the grid is baked into the chunk composite under the sprites, and this
    item is hidden. It serves only the follow-off elevation-0 lattice in
    Stepped and Sloped, which is not per-tile geometry and so draws over
    sprites, and the Settings > Appearance slider preview, where re-baking
    per tick would evict the whole canvas each time.

    **Lines are prebuilt once per (dims, style) in _rebuild(), never inside
    paint().** Same reason as EdgeTickItem: the bounding rect spans the map,
    so Qt treats this item as exposed on nearly every repaint, including each
    invalidate_region of a drag-paint stroke. paint() is then at most four
    batched drawLines() calls.

    Lines stay in scene space; only the LOD measurement is device-space.
    Cosmetic pens keep the user's thickness in device pixels, and the same
    weight on both axes under Flat's rotate-and-squash."""

    def __init__(
        self,
        map_w: int,
        map_h: int,
        map_rect: QRectF,
        proj: iso_geometry.IsoProjection | None = None,
        tile_px: int | None = None,
        blend: int = grid_overlay.BLEND_DEFAULT,
        thickness: int = grid_overlay.THICKNESS_DEFAULT,
        major_every: int = grid_overlay.MAJOR_EVERY_DEFAULT,
    ) -> None:
        super().__init__()
        self._map_w = map_w
        self._map_h = map_h
        self._proj = proj
        self._tile_px = tile_px
        self._major_every = major_every
        self._map_rect = QRectF(map_rect)
        self._pad = 0.0
        self._axes: tuple[grid_overlay.GridAxis, ...] = ()
        # Per axis: (minor lines, major lines).
        self._batches: list[tuple[tuple[QLineF, ...], tuple[QLineF, ...]]] = []
        self._base_rect = QRectF(map_rect)
        self._bounding_rect = QRectF(map_rect)
        self._minor_pen = QPen()
        self._major_pen = QPen()
        self.paint_count = 0
        self.last_lod: dict[str, grid_overlay.GridLod] = {}
        self.set_appearance(blend, thickness)
        self._rebuild()

    def _rebuild(self) -> None:
        self._axes = grid_overlay.grid_axes(
            self._map_w, self._map_h, proj=self._proj, tile_px=self._tile_px, major_every=self._major_every,
        )
        self._batches = []
        xs: list[int] = []
        ys: list[int] = []
        for axis in self._axes:
            minors: list[QLineF] = []
            majors: list[QLineF] = []
            for ((x0, y0), (x1, y1)), major in zip(axis.lines, axis.majors, strict=True):
                (majors if major else minors).append(QLineF(x0, y0, x1, y1))
                xs += (x0, x1)
                ys += (y0, y1)
            self._batches.append((tuple(minors), tuple(majors)))
        lines_rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        self._base_rect = self._map_rect.united(lines_rect)
        self._apply_geometry()

    def _apply_geometry(self) -> None:
        rect = self._base_rect.adjusted(-self._pad, -self._pad, self._pad, self._pad)
        if rect == self._bounding_rect:
            return
        # prepareGeometryChange() MUST precede the assignment; see EdgeTickItem.
        self.prepareGeometryChange()
        self._bounding_rect = rect

    def set_appearance(self, blend: int, thickness: int) -> None:
        """Rebuilds the two pens only. The pad already covers the thickest
        stop, so no geometry change is needed."""
        minor, major = grid_overlay.grid_colors(blend)
        width = grid_overlay.snap_thickness(thickness)
        self._minor_pen = QPen(QColor(*minor), width)
        self._minor_pen.setCosmetic(True)
        self._major_pen = QPen(QColor(*major), width)
        self._major_pen.setCosmetic(True)
        self.update()

    def set_major_every(self, major_every: int) -> None:
        if major_every == self._major_every:
            return
        self._major_every = major_every
        self._rebuild()
        self.update()

    def major_every(self) -> int:
        return self._major_every

    def pens(self) -> tuple[QPen, QPen]:
        return self._minor_pen, self._major_pen

    def set_min_view_scale(self, scale: float | None) -> None:
        """Pads for the thickest pen's device-space half-width at the
        smallest scale the view can reach, like EdgeTickItem.set_min_view_scale."""
        if scale is None or scale <= 0:
            return
        pad = edge_ticks.PAD_SAFETY * (max(grid_overlay.THICKNESS_STOPS) / 2.0 + 1.0) / scale
        if pad == self._pad:
            return
        self._pad = pad
        self._apply_geometry()

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        self.paint_count += 1
        # A centred blend slider is invisible, so skip the whole pass.
        if not self._minor_pen.color().alpha() and not self._major_pen.color().alpha():
            return
        with perf_trace.phase("grid_repaint"):
            world = painter.worldTransform()
            painter.save()
            try:
                for axis, (minors, majors) in zip(self._axes, self._batches, strict=True):
                    lod = grid_overlay.grid_lod(
                        math.hypot(*_mapped_delta(world, *axis.minor_step)), self._major_every,
                    )
                    self.last_lod[axis.axis] = lod
                    if not lod.draw_grid:
                        continue
                    if lod.draw_minors and minors:
                        painter.setPen(self._minor_pen)
                        painter.drawLines(list(minors))
                    if majors:
                        painter.setPen(self._major_pen)
                        painter.drawLines(list(majors))
            finally:
                painter.restore()


class StackBadgeItem(QGraphicsItem):
    """The stacked-unit count badges, View > Show Stacked-Unit Badges: one
    item for the whole layer, drawing a small count on every tile where
    unit_pick.stack_groups() found a unit hidden under another.

    Each badge is an (anchor, centre) pair of scene points handed in by
    MapView (GH #100: the tile's named edge midpoint or corner, and the tile
    centre), so this item knows nothing about terrain styles. Tucked, the box
    sits inside the tile against its anchor, on the centre's side per axis,
    and on a tile too small for that it stops with its centre on the tile
    centre's line; untucked it sits above the anchor (the original look).
    Drawn in device space like EdgeTickItem, so a badge stays one size at every zoom; the
    whole layer drops out once a tile is too small on screen for a badge to
    say which tile it belongs to."""

    FONT_PX = 11
    PAD_PX = 3.0
    GAP_PX = 2.0
    BACKGROUND_ALPHA = 200
    # Below this many device pixels per tile the badges would pile onto
    # their neighbours' tiles, so none are drawn at all.
    MIN_TILE_DEVICE_PX = 12.0
    # Within this many device pixels an anchor and centre share an axis: the box centres on it.
    AXIS_TIE_PX = 0.5

    def __init__(self, tile_extent: float, color: QColor, background: QColor | None = None) -> None:
        super().__init__()
        self._tile_extent = float(tile_extent)
        self._badges: list[tuple[QPointF, QPointF, str]] = []
        self._bounding_rect = QRectF()
        self._font = map_overlay_font(self.FONT_PX)
        self._font.setBold(True)
        self._pen = QPen(color)
        self._background = QColor(0, 0, 0, self.BACKGROUND_ALPHA)
        if background is not None:
            self.set_background_color(background)
        self._tucked = True
        self.badges_drawn = 0
        # Device-space boxes of the last paint, for tests and the eyeball tool.
        self.drawn_boxes: list[QRectF] = []
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)

    def set_badges(self, badges: list[tuple[QPointF, QPointF, int]]) -> None:
        self.prepareGeometryChange()
        self._badges = [(QPointF(anchor), QPointF(centre), str(count)) for anchor, centre, count in badges]
        if not self._badges:
            self._bounding_rect = QRectF()
        else:
            xs = [p.x() for anchor, centre, _text in self._badges for p in (anchor, centre)]
            ys = [p.y() for anchor, centre, _text in self._badges for p in (anchor, centre)]
            # The badge's device size in scene units is largest at the LOD
            # floor, where one tile is MIN_TILE_DEVICE_PX; 4 tiles covers it.
            pad = 4 * self._tile_extent
            self._bounding_rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)).adjusted(
                -pad, -pad, pad, pad
            )
        self.update()

    def badge_texts(self) -> list[str]:
        return [text for _anchor, _centre, text in self._badges]

    def badge_anchors(self) -> list[tuple[QPointF, QPointF]]:
        return [(QPointF(anchor), QPointF(centre)) for anchor, centre, _text in self._badges]

    def set_placement(self, tucked: bool) -> None:
        self._tucked = bool(tucked)
        self.update()

    def set_color(self, color: QColor) -> None:
        self._pen = QPen(color)
        self.update()

    def set_background_color(self, color: QColor) -> None:
        """RGB from `color`; alpha stays BACKGROUND_ALPHA (legibility, not theme)."""
        self._background = QColor(color.red(), color.green(), color.blue(), self.BACKGROUND_ALPHA)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def _box(self, anchor: QPointF, centre: QPointF, w: float, h: float) -> QRectF:
        if not self._tucked:
            return QRectF(anchor.x() - w / 2.0, anchor.y() - self.GAP_PX - h, w, h)

        def _side(delta: float) -> int:
            return 0 if abs(delta) <= self.AXIS_TIE_PX else (1 if delta > 0 else -1)

        dx = centre.x() - anchor.x()
        dy = centre.y() - anchor.y()
        # Capped at the centre's line, so on a short tile bottom never draws above top (TASK-422).
        cx = anchor.x() + _side(dx) * min(w / 2.0 + self.GAP_PX, abs(dx))
        cy = anchor.y() + _side(dy) * min(h / 2.0 + self.GAP_PX, abs(dy))
        return QRectF(cx - w / 2.0, cy - h / 2.0, w, h)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        self.badges_drawn = 0
        self.drawn_boxes = []
        if not self._badges:
            return
        world = painter.worldTransform()
        tile_dx, tile_dy = _mapped_delta(world, self._tile_extent, 0.0)
        if math.hypot(tile_dx, tile_dy) < self.MIN_TILE_DEVICE_PX:
            return
        exposed = getattr(option, "exposedRect", None)
        exposed_device = None
        if exposed is not None and not exposed.isEmpty():
            margin = self.FONT_PX * 4
            exposed_device = world.mapRect(QRectF(exposed)).adjusted(-margin, -margin, margin, margin)
        painter.save()
        try:
            painter.resetTransform()
            painter.setFont(self._font)
            metrics = painter.fontMetrics()
            for anchor, centre, text in self._badges:
                device = world.map(anchor)
                if exposed_device is not None and not exposed_device.contains(device):
                    continue
                w = metrics.horizontalAdvance(text) + 2 * self.PAD_PX
                h = metrics.height() + self.PAD_PX
                box = self._box(device, world.map(centre), w, h)
                painter.setPen(Qt.NoPen)
                painter.setBrush(self._background)
                painter.drawRoundedRect(box, 3.0, 3.0)
                painter.setPen(self._pen)
                painter.drawText(box, Qt.AlignCenter, text)
                self.badges_drawn += 1
                self.drawn_boxes.append(QRectF(box))
        finally:
            painter.restore()


class AnalysisMarkerItem(QGraphicsItem):
    """Tools > Map Analysis' on-map markers: one item for the whole layer,
    drawing a severity glyph over every tile map_analysis.marker_anchors()
    returned, while the results dialog is open.

    StackBadgeItem's shape (scene-point anchors handed in by MapView, drawn
    in device space so a marker stays one size at every zoom) minus its LOD
    floor: seeing where findings cluster at fit-to-view is the point, so
    markers are drawn at every zoom and allowed to overlap when far out.
    Without that floor the scene-unit overhang grows as the view zooms out,
    so the bounding rect is padded from the smallest reachable scale, the
    way EdgeTickItem.set_min_view_scale() pads the tick strip."""

    FONT_PX = 11
    PAD_PX = 3.0
    GAP_PX = 2.0
    BACKGROUND_ALPHA = 200
    FOCUS_RING_PX = 2.0
    # Furthest a marker box reaches from its anchor, in device pixels: the
    # widest glyph plus count ("!! x200") with padding and the focus ring.
    DEVICE_REACH_PX = 64.0
    GLYPHS: ClassVar[dict[str, str]] = {"error": "!!", "warning": "!", "info": "i"}

    def __init__(self, color: QColor) -> None:
        super().__init__()
        self._markers: list[tuple[QPointF, str, str, int]] = []
        self._focus: QPointF | None = None
        self._pad = 0.0
        self._bounding_rect = QRectF()
        self._font = map_overlay_font(self.FONT_PX)
        self._font.setBold(True)
        self._color = QColor(color)
        self._background = QColor(0, 0, 0, self.BACKGROUND_ALPHA)
        self.markers_drawn = 0
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        # A map-wide layer: it must never swallow a Units-mode click.
        self.setAcceptedMouseButtons(Qt.NoButton)

    def set_markers(self, markers: list[tuple[QPointF, str, int]]) -> None:
        """(scene anchor, severity, finding count) per marked tile."""
        self._markers = [
            (QPointF(point), severity, self._label(severity, count), int(count)) for point, severity, count in markers
        ]
        self._apply_geometry()

    def set_focus(self, point: QPointF | None) -> None:
        """The anchor of the marker to ring, or None."""
        self._focus = None if point is None else QPointF(point)
        self.update()

    def set_min_view_scale(self, scale: float | None) -> None:
        if scale is None or scale <= 0:
            return
        pad = edge_ticks.PAD_SAFETY * self.DEVICE_REACH_PX / scale
        if pad == self._pad:
            return
        self._pad = pad
        self._apply_geometry()

    def set_color(self, color: QColor) -> None:
        self._color = QColor(color)
        self.update()

    def color(self) -> QColor:
        return QColor(self._color)

    def marker_points(self) -> list[tuple[QPointF, str, int]]:
        return [(QPointF(point), severity, count) for point, severity, _label, count in self._markers]

    @classmethod
    def _label(cls, severity: str, count: int) -> str:
        glyph = cls.GLYPHS.get(severity, "?")
        return f"{glyph} x{count}" if count > 1 else glyph

    def _apply_geometry(self) -> None:
        self.prepareGeometryChange()
        if not self._markers:
            self._bounding_rect = QRectF()
        else:
            xs = [p.x() for p, *_rest in self._markers]
            ys = [p.y() for p, *_rest in self._markers]
            pad = self._pad
            self._bounding_rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)).adjusted(
                -pad, -pad, pad, pad
            )
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        self.markers_drawn = 0
        if not self._markers:
            return
        world = painter.worldTransform()
        exposed = getattr(option, "exposedRect", None)
        exposed_device = None
        if exposed is not None and not exposed.isEmpty():
            margin = self.DEVICE_REACH_PX
            exposed_device = world.mapRect(QRectF(exposed)).adjusted(-margin, -margin, margin, margin)
        painter.save()
        try:
            painter.resetTransform()
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setFont(self._font)
            metrics = painter.fontMetrics()
            text_pen = QPen(self._color)
            ring_pen = QPen(self._color, self.FOCUS_RING_PX)
            focused_box = None
            for point, _severity, label, _count in self._markers:
                device = world.map(point)
                if exposed_device is not None and not exposed_device.contains(device):
                    continue
                w = metrics.horizontalAdvance(label) + 2 * self.PAD_PX
                h = metrics.height() + self.PAD_PX
                box = QRectF(device.x() - w / 2.0, device.y() - self.GAP_PX - h, w, h)
                painter.setPen(Qt.NoPen)
                painter.setBrush(self._background)
                painter.drawRoundedRect(box, 3.0, 3.0)
                painter.setPen(text_pen)
                painter.drawText(box, Qt.AlignCenter, label)
                if self._focus is not None and point == self._focus:
                    focused_box = box
                self.markers_drawn += 1
            # Last, so a neighbour drawn later can't cover the ring.
            if focused_box is not None:
                painter.setPen(ring_pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(focused_box.adjusted(-1.0, -1.0, 1.0, 1.0), 4.0, 4.0)
        finally:
            painter.restore()


class UnitGhostItem(QGraphicsItem):
    """The translucent copy of a unit that follows the cursor while it is
    being dragged (the mid-drag move preview).

    A paint()-based item rather than a path/rect one because the ghost has to
    be able to show real sprite art: MapCanvasItem and EdgeTickItem are the
    only two precedents here, and every other overlay in this module draws
    geometry alone.

    **It writes no render-cache pixels or unit layers**, which is the whole design
    (TASK-291: it only reads the painted level's proj and corner_rise).
    Every unit mutation routes through ViewerWindow._after_unit_mutation(),
    whose three steps are whole-canvas (invalidate_units' unvectorized walk
    over every unit, a whole-canvas invalidate_region, and SlopedChunkCache.
    patch()'s wholesale pick-plane clear) -- one to three orders of magnitude
    past a frame. An overlay costs none of that, and leaves the pick planes
    warm so the per-move _pick_tile stays cheap.

    The honest boundary, and the first thing an in-app pass notices: the
    original unit stays drawn at the source tile for the whole drag. Unit
    pixels are baked into composited chunk arrays, so an overlay can draw on
    top of them but cannot erase them."""

    # Translucent enough to read as a preview rather than as the real thing,
    # opaque enough that a sprite's own art is still identifiable.
    GHOST_OPACITY = 0.6
    # TASK-327: how far a refused sprite's RGB moves toward the refusal colour, as the game tints its ghost.
    # TASK-549's garrison look blends toward its own colour by the same amount.
    REFUSED_TINT = 0.6
    # Per-entry looks: untinted is None.
    REFUSED = "refused"
    GARRISON = "garrison"

    def __init__(self) -> None:
        super().__init__()
        # The numpy arrays are held alongside their QImages deliberately:
        # QImage does not own the buffer it is constructed over, so dropping
        # the array would leave the item painting freed memory.
        self._arrays: list[np.ndarray] = []
        self._images: list[tuple[QImage, float, float]] = []
        # (polygon, brush, pen) per mark polygon: a group ghost (GH #75) mixes owners.
        self._marks: list[tuple[QPolygonF, QBrush, QPen]] = []
        # TASK-327: the tinted looks live beside those three, which keep untinted content for every
        # entry. Per mark: refused or not, garrison or not. Per image: (source draw.rgba, look) when
        # tinted, and the tint.
        self._refused_marks: list[bool] = []
        self._garrison_marks: list[bool] = []
        self._tint_sources: list[tuple[np.ndarray, str] | None] = []
        self._tinted: list[QImage | None] = []
        # (id(source), colour rgb) -> (source, tinted copy, QImage over it). The source is held, so its id stays its own.
        self._tint_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, QImage]] = {}
        self._refusal_color = QColor(Qt.red)
        self._garrison_color = QColor(Qt.yellow)
        self._bounding_rect = QRectF()
        # TASK-291: (GhostSprite, look) members and the canvas cache whose level paint() draws, plus
        # mip -> _images_at()'s entries, built on the first paint at that level.
        self._sprites: list = []
        self._cache = None
        self._level_images: dict[int, list] = {}
        self.setOpacity(self.GHOST_OPACITY)

    @property
    def refused(self) -> bool:
        """Whether any part of the ghost is drawn refused."""
        return any(self._refused_marks) or any(t is not None and t[1] == self.REFUSED for t in self._tint_sources)

    @property
    def garrison(self) -> bool:
        """Whether any part of the ghost is drawn in the garrison look (TASK-549)."""
        return any(self._garrison_marks) or any(t is not None and t[1] == self.GARRISON for t in self._tint_sources)

    def set_refusal_color(self, color: QColor) -> None:
        """The overlay colour a refused part is tinted toward (MapView pushes it)."""
        color = QColor(color)
        if color == self._refusal_color:
            return
        self._refusal_color = color
        self._retint()

    def set_garrison_color(self, color: QColor) -> None:
        """The overlay colour a garrison part is tinted toward (MapView pushes it)."""
        color = QColor(color)
        if color == self._garrison_color:
            return
        self._garrison_color = color
        self._retint()

    def _retint(self) -> None:
        self._tint_cache = {}
        self._tinted = [None if t is None else self._tint(*t) for t in self._tint_sources]
        self._level_images = {}
        self.update()

    def set_sprites(self, draws, refused: bool = False, garrison: bool = False, *, sprites=(), cache=None) -> bool:
        """draws: render.unit_sprite_draws_at()'s (draw, px, py) triples, in
        canvas pixels -- which ARE scene coordinates, since scene space is
        pinned to the reference mip (MapCanvasItem's plan decision D2).
        `sprites` are the ghost_sprite.GhostSprite members those draws are the
        level 0 of, drawn at the canvas's level when `cache` is given.

        Returns whether anything is left to show, so the caller can fall back
        to the coloured mark on an empty resolve rather than leaving a stale
        ghost on screen. `refused` wins over `garrison`."""
        look = self.REFUSED if refused else self.GARRISON if garrison else None
        members = [(member, look) for member in sprites]
        if refused:
            return self.set_content((), (), refused_draws=draws, sprites=members, cache=cache)
        if garrison:
            return self.set_content((), (), garrison_draws=draws, sprites=members, cache=cache)
        return self.set_content(draws, (), sprites=members, cache=cache)

    def set_mark(self, polygons, color: tuple[int, int, int], refused: bool = False, garrison: bool = False) -> bool:
        """polygons: unit_pick.unit_polygons()' plain (x, y) point lists, in
        the same canvas/scene pixels as set_sprites(). The coloured-mark
        fallback, for Flat (which has no sprite compositor at all) and for any
        unit whose sprite does not resolve."""
        if refused:
            return self.set_content((), (), refused_marks=[(polygons, color)])
        if garrison:
            return self.set_content((), (), garrison_marks=[(polygons, color)])
        return self.set_content((), [(polygons, color)])

    def set_content(
        self, draws, marks, refused_draws=(), refused_marks=(), garrison_draws=(), garrison_marks=(),
        *, sprites=(), cache=None,
    ) -> bool:
        """Sprite draws and coloured marks together, for a group ghost whose
        members resolve differently. `marks` is a list of (polygons, color).
        The refused_ pair is the same shape, drawn refused (TASK-327), and the
        garrison_ pair in the garrison look (TASK-549).

        `sprites` (TASK-291): the (GhostSprite, look) members whose level-0
        draws make up the three draw lists. With the canvas `cache`, paint()
        draws them at the level the canvas paints, resolved on its first paint
        there; without it, level 0 is drawn at every zoom."""
        self.prepareGeometryChange()
        # The last level images' sources stay tinted: the next content is usually the same members moved.
        live: set[int] = {id(entry[1]) for entries in self._level_images.values() for entry in entries}
        order = (None, self.REFUSED, self.GARRISON)
        self._sprites = sorted(sprites, key=lambda pair: order.index(pair[1]))
        self._cache = cache if self._sprites else None
        self._level_images = {}
        self._arrays = []
        self._images = []
        self._marks = []
        self._refused_marks = []
        self._garrison_marks = []
        self._tint_sources = []
        rect = QRectF()
        for mark_list, look in ((marks, None), (refused_marks, self.REFUSED), (garrison_marks, self.GARRISON)):
            for polygons, color in mark_list:
                qcolor = QColor(*color)
                brush, pen = QBrush(qcolor), QPen(qcolor)
                for points in polygons:
                    polygon = QPolygonF([QPointF(px, py) for px, py in points])
                    self._marks.append((polygon, brush, pen))
                    self._refused_marks.append(look == self.REFUSED)
                    self._garrison_marks.append(look == self.GARRISON)
                    rect = rect.united(polygon.boundingRect())
        for draw_list, look in ((draws, None), (refused_draws, self.REFUSED), (garrison_draws, self.GARRISON)):
            for draw, ax, ay in draw_list:
                rgba = np.ascontiguousarray(draw.rgba)
                h, w = rgba.shape[:2]
                if h == 0 or w == 0:
                    continue
                # The same top-left _clipped_paint_rgba() composites at, and the
                # same RGB channel order the canvas itself is built in -- the
                # first three channels blend straight into an RGB888 canvas.
                x0, y0 = ax - draw.hotspot_x, ay - draw.hotspot_y
                image = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)
                self._arrays.append(rgba)
                self._images.append((image, float(x0), float(y0)))
                self._tint_sources.append(None if look is None else (draw.rgba, look))
                live.add(id(draw.rgba))
                rect = rect.united(QRectF(x0, y0, w, h))
        # Only what this content draws stays cached: a group drag re-sends the same sources every move.
        self._tint_cache = {key: hit for key, hit in self._tint_cache.items() if key[0] in live}
        self._tinted = [None if t is None else self._tint(*t) for t in self._tint_sources]
        if self._cache is not None:
            # Each level rounds its own anchor, hotspot and size; the pad holds every level's rect.
            pad = ghost_sprite.level_pad(self._cache)
            rect = rect.adjusted(-pad, -pad, pad, pad)
        self._bounding_rect = rect
        self.update()
        return bool(self._images or self._marks)

    def _images_at(self, mip: int) -> list:
        """Level `mip`'s (QImage, source rgba, held array, x0, y0, scale) per sprite piece, once per content."""
        hit = self._level_images.get(mip)
        if hit is None:
            hit = self._level_images[mip] = []
            for draw, x0, y0, s, look in ghost_sprite.level_entries(self._sprites, self._cache, mip):
                hold = np.ascontiguousarray(draw.rgba) if look is None else None
                if hold is None:
                    image = self._tint(draw.rgba, look)
                else:
                    image = QImage(hold.data, hold.shape[1], hold.shape[0], 4 * hold.shape[1], QImage.Format_RGBA8888)
                hit.append((image, draw.rgba, hold, x0, y0, s))
        return hit

    def _tint(self, source: np.ndarray, look: str) -> QImage:
        """A copy of `source` with its RGB blended toward `look`'s colour,
        alpha untouched, cached per source and colour. Never written in place:
        np.ascontiguousarray() hands back the sprite cache's own array."""
        color = self._refusal_color if look == self.REFUSED else self._garrison_color
        key = (id(source), color.rgb())
        hit = self._tint_cache.get(key)
        if hit is not None:
            return hit[2]
        rgba = np.array(source, dtype=np.uint8, order="C", copy=True)
        target = np.array([color.red(), color.green(), color.blue()], dtype=np.float32) * np.float32(self.REFUSED_TINT)
        rgb = rgba[..., :3] * np.float32(1.0 - self.REFUSED_TINT) + target
        rgba[..., :3] = np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
        h, w = rgba.shape[:2]
        image = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)
        self._tint_cache[key] = (source, rgba, image)
        return image

    def _hatch_brush(self, painter: QPainter, polygon: QPolygonF) -> QBrush:
        """A cross-hatch in ink that reads on the refusal colour, in device
        pixels: the inverse world transform keeps its 8 px period at every
        zoom, and anchoring it on the mark's device centre puts a hatch pixel
        there, so a 3 px mark at minimum zoom still shows one."""
        world = painter.worldTransform()
        inverse, _invertible = world.inverted()
        centre = world.map(polygon.boundingRect().center())
        brush = QBrush(_contrast_ink(self._refusal_color), Qt.DiagCrossPattern)
        brush.setTransform(QTransform.fromTranslate(math.floor(centre.x()), math.floor(centre.y())) * inverse)
        return brush

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        for (polygon, brush, pen), refused, garrison in zip(
            self._marks, self._refused_marks, self._garrison_marks, strict=True
        ):
            if refused:
                painter.setPen(QPen(self._refusal_color))
                painter.setBrush(QBrush(self._refusal_color))
                painter.drawPolygon(polygon)
                painter.setPen(Qt.NoPen)
                painter.setBrush(self._hatch_brush(painter, polygon))
            elif garrison:
                # TASK-549: filled, never hatched; the hatch stays the refusal cue.
                painter.setPen(QPen(self._garrison_color))
                painter.setBrush(QBrush(self._garrison_color))
            else:
                painter.setPen(pen)
                painter.setBrush(brush)
            painter.drawPolygon(polygon)
        # TASK-291: the canvas's own level rule on the same painter (MapCanvasItem._select_mip()).
        mip = 0 if self._cache is None else self._cache.mip_for_scale(_max_axis_scale(painter.deviceTransform()))
        if mip == 0:
            for (image, x, y), tinted in zip(self._images, self._tinted, strict=True):
                painter.drawImage(QPointF(x, y), image if tinted is None else tinted)
            return
        # The canvas's overloads too (_level_blocks()): the point one at scale 1, else target and source rects.
        for image, _source, _hold, x, y, s in self._images_at(mip):
            if s == 1.0:
                painter.drawImage(QPointF(x, y), image)
            else:
                w, h = image.width(), image.height()
                painter.drawImage(QRectF(x * s, y * s, w * s, h * s), image, QRectF(0, 0, w, h))


class CameraMarkerItem(QGraphicsItem):
    """One player's starting camera (Map.initial_player_views), View >
    Player Cameras: a camera glyph standing on the tile that player's view
    is set to, filled in the player's own colour and carrying its number.

    Device-space like StackBadgeItem, but through
    ItemIgnoresTransformations rather than a resetTransform() in paint():
    this is one item per player rather than one for the whole layer, so the
    flag's own position-anchored device frame is exactly what is wanted --
    the glyph keeps its size and stays upright through zoom, the Flat squash
    and the isometric rotation, with the ruler label as the precedent.

    The anchor (a scene point handed in by MapView, from its own
    _ruler_anchor) is the glyph's BOTTOM CENTRE, so the marker stands on the
    tile at that tile's own elevation rather than hanging over it.
    """

    GLYPH_W_PX = 20.0
    # An emphasised marker (the player selected in Players mode) is drawn
    # larger as well as outlined lighter: size survives a busy map where a
    # one-pixel outline colour change does not.
    EMPHASIS_SCALE = 1.3
    NUMBER_FONT_PX = 9
    INK = QColor(20, 20, 20)
    EMPHASIS_INK = QColor(255, 255, 255)
    INK_WIDTH = 1.0
    EMPHASIS_INK_WIDTH = 2.0

    def __init__(self, player_id: int, color: QColor, tile: tuple[int, int]) -> None:
        super().__init__()
        self.player_id = int(player_id)
        self._color = QColor(color)
        self._tile = (int(tile[0]), int(tile[1]))
        self._emphasised = False
        self._font = map_overlay_font(self.NUMBER_FONT_PX)
        self._font.setBold(True)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        # The marker is chrome, not a target: without this it would swallow
        # a Units-mode click on whatever sits under it.
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setToolTip(f"P{self.player_id} camera view ({self._tile[0]}, {self._tile[1]})")
        self._rebuild()

    # -- state ---------------------------------------------------------

    def set_emphasised(self, emphasised: bool) -> None:
        if emphasised == self._emphasised:
            return
        self._emphasised = emphasised
        self._rebuild()

    def is_emphasised(self) -> bool:
        return self._emphasised

    def tile(self) -> tuple[int, int]:
        return self._tile

    def set_color(self, color: QColor) -> None:
        self._color = QColor(color)
        self.update()

    def _rebuild(self) -> None:
        """The glyph, in device pixels around a bottom-centre origin: a
        camera body with a viewfinder bump and a lens, plus a pin down to
        the anchor point. Rebuilt rather than scaled in paint() so the
        bounding rect follows the emphasis size."""
        self.prepareGeometryChange()
        w = self.GLYPH_W_PX * (self.EMPHASIS_SCALE if self._emphasised else 1.0)
        body_h, pin_h, bump_h = 0.58 * w, 0.34 * w, 0.17 * w
        body_top = -(body_h + pin_h)
        body = QRectF(-w / 2.0, body_top, w, body_h)
        path = QPainterPath()
        path.addRoundedRect(body, 0.12 * w, 0.12 * w)
        path.addRect(QRectF(body.left() + 0.16 * w, body_top - bump_h, 0.28 * w, bump_h + 1.0))
        pin = QPolygonF([
            QPointF(-0.17 * w, body.bottom()),
            QPointF(0.17 * w, body.bottom()),
            QPointF(0.0, 0.0),
        ])
        path.addPolygon(pin)
        path.closeSubpath()
        self._path = path.simplified()
        self._lens = QRectF(0.0, 0.0, 0.34 * w, 0.34 * w)
        self._lens.moveCenter(QPointF(body.center().x() - 0.22 * w, body.center().y()))
        self._number_rect = QRectF(body.center().x() + 0.02 * w, body_top, 0.44 * w, body_h)
        pad = self.EMPHASIS_INK_WIDTH + 1.0
        self._bounding_rect = QRectF(
            body.left(), body_top - bump_h, w, body_h + bump_h + pin_h
        ).adjusted(-pad, -pad, pad, pad)
        self.update()

    # -- painting ------------------------------------------------------

    def boundingRect(self) -> QRectF:
        return self._bounding_rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        ink = self.EMPHASIS_INK if self._emphasised else self.INK
        width = self.EMPHASIS_INK_WIDTH if self._emphasised else self.INK_WIDTH
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(ink, width))
        painter.setBrush(QBrush(self._color))
        painter.drawPath(self._path)
        # The lens reads as a lens only against the body, so it takes the
        # body's outline ink at a fixed hairline width rather than the
        # emphasis one, which at 2 px would fill it in.
        painter.setPen(QPen(ink, self.INK_WIDTH))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(self._lens)
        painter.setPen(QPen(_contrast_ink(self._color)))
        painter.setFont(self._font)
        painter.drawText(self._number_rect, Qt.AlignCenter, str(self.player_id))


def _contrast_ink(color: QColor) -> QColor:
    """Black or white, whichever reads on `color` -- the player number sits
    on the player's own fill, which ranges from near-black to yellow."""
    luma = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
    return QColor(0, 0, 0) if luma > 140 else QColor(255, 255, 255)
