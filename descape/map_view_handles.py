"""MapView's selection handles (TASK-255): the edge and corner handles and
the rotate knob on a Select region, an armed paste or a Units-mode group's
box, their hit test, drags and previews.

The window pushes one selection_handles.HandleSpec (set_selection_handles())
and MapView never infers a handle's target. A drag writes nothing: its
release reports through the region callback (a resize), or the hooks from
set_selection_handle_hooks() (a turn or a spread)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtGui import QBrush, QColor, QPainterPath, QPen
from PyQt5.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem

from descape import group_spread, selection_handles, unit_pick
from descape.selection_handles import KIND_GROUP, KIND_REGION, ZONE_ROTATE
from descape.viewer_common import TOOL_MOVE, TOOL_SELECT

_DASH = [4.0, 3.0]


@dataclass(frozen=True)
class _HandleDrag:
    kind: str  # the spec's kind at the press
    zone: str
    rect: tuple[int, int, int, int]  # the spec's rect at the press
    start: tuple[float, float]  # a resize's fractional map point, or the knob's (start angle, 0)
    centre: tuple[float, float] = (0.0, 0.0)  # the knob's turn centre, viewport pixels
    current: tuple[int, int, int, int] | None = None  # a resize's or spread's rect now
    quarter: int = 0
    turned: tuple[int, int, int, int] | None = None


class _MapViewHandlesMixin:
    """MapView's selection handles (map_view.py's docstring has the split's rules)."""

    _HANDLE_INK = QColor(20, 20, 20)

    def set_selection_handles(self, spec: selection_handles.HandleSpec | None) -> None:
        """The window's word on which selection shows handles. A changed spec drops a live handle drag."""
        if spec == self._handle_spec:
            return
        self._handle_spec = spec
        self._cancel_handle_drag()

    def set_selection_handle_hooks(self, on_rotate, turned_rect, on_spread_preview, on_spread) -> None:
        """on_rotate(q) turns the selection q quarter turns clockwise; turned_rect(q) is
        the rect that turn would give, or None off the map; on_spread_preview(rect) and
        on_spread(rect) preview and commit a group's new box."""
        self._on_handle_rotate = on_rotate
        self._handle_turned_rect = turned_rect
        self._on_spread_preview = on_spread_preview
        self._on_spread = on_spread

    def selection_handle_spec(self) -> selection_handles.HandleSpec | None:
        return self._handle_spec

    def handle_drag_live(self) -> bool:
        return self._handle_drag is not None

    def _handles_allowed(self) -> bool:
        spec = self._handle_spec
        if spec is None or self._unit_picker_active or self._tile_picker_kind is not None:
            return False
        if spec.kind == KIND_GROUP:
            return self._mode == "units" and self._tool in (TOOL_SELECT, TOOL_MOVE)
        return self._mode != "units" and self._tool == TOOL_SELECT

    def _handle_drag_rect(self, kind: str | None = None) -> tuple[int, int, int, int] | None:
        """A live resize's or spread's rect (of `kind` only, when given), which
        _region_render_rect() previews for a region."""
        drag = self._handle_drag
        if drag is None or drag.zone == ZONE_ROTATE or kind not in (None, drag.kind):
            return None
        return drag.current

    # -- items ---------------------------------------------------------------

    def _forget_handle_items(self) -> None:
        """After scene().clear(), which destroyed them."""
        self._handle_items = []
        self._handle_points = {}
        self._handle_knob = None

    def _clear_handle_items(self) -> None:
        scene = self.scene()
        for item in self._handle_items:
            scene.removeItem(item)
        self._forget_handle_items()

    def _clip_to_map(self, rect):
        if rect is None or self._map_width is None or self._map_height is None:
            return None
        x0, y0 = max(rect[0], 0), max(rect[1], 0)
        x1, y1 = min(rect[2], self._map_width), min(rect[3], self._map_height)
        return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None

    def _add_handle_item(self, item: QGraphicsItem, z: float) -> None:
        item.setZValue(z)
        # The camera marker's precedent: presses reach MapView's own handler.
        item.setAcceptedMouseButtons(Qt.NoButton)
        self.scene().addItem(item)
        self._handle_items.append(item)

    def _add_handle_ring(self, rect, pen: QPen) -> QPainterPath:
        path = self._rect_ring_path(rect)
        if not path.isEmpty():
            item = QGraphicsPathItem(path)
            item.setPen(pen)
            self._add_handle_item(item, self.SELECTION_HANDLE_Z - 0.01)
        return path

    def _handle_scene_points(self, rect, zones) -> dict[str, QPointF]:
        """Each zone's handle on the ring: a corner vertex, or an edge's middle."""
        points = {}
        corners = selection_handles.corner_tile_sides(rect)
        for zone in zones:
            if zone in corners:
                tx, ty, side, end = corners[zone]
                edge = self._tile_edge_points(tx, ty, side)
                if edge:
                    points[zone] = edge[end]
                continue
            tx, ty, side, whole = selection_handles.edge_tile_side(rect, zone)
            edge = self._tile_edge_points(tx, ty, side)
            if edge and whole:
                points[zone] = QPointF(*selection_handles.arc_midpoint([(p.x(), p.y()) for p in edge]))
            elif edge:
                points[zone] = edge[0]
        return points

    def _layout_handles(self) -> None:
        """Rebuilds every handle item from the spec and any live handle drag.
        Re-run on a spec push, a region overlay rebuild and every viewport change,
        since the size thresholds and the knob's clamp are in screen pixels."""
        if self.scene() is None:
            return
        self._clear_handle_items()
        spec, drag = self._handle_spec, self._handle_drag
        if not self._handles_allowed() or self._select_anchor is not None or self._move_anchor is not None:
            return
        rect = self._clip_to_map(self._handle_drag_rect() or spec.rect)
        if rect is None:
            return
        ring = QPainterPath()
        if spec.kind == KIND_GROUP:
            pen = QPen(self._unit_select_pen)
            pen.setCosmetic(True)
            pen.setDashPattern(_DASH)
            ring = self._add_handle_ring(rect, pen)
        rotating = drag is not None and drag.zone == ZONE_ROTATE
        turned = self._clip_to_map(drag.turned) if rotating and drag.quarter else None
        if turned is not None:
            pen = QPen(self._HANDLE_INK, 1)
            pen.setCosmetic(True)
            pen.setDashPattern(_DASH)
            self._add_handle_ring(turned, pen)
        (ax, ay), (bx, by) = self._map_axes_on_screen()
        width_px = (rect[2] - rect[0]) * math.hypot(ax, ay)
        height_px = (rect[3] - rect[1]) * math.hypot(bx, by)
        zones = () if rotating else selection_handles.shown_zones(width_px, height_px, spec.resize)
        if drag is not None and not rotating:
            zones = (drag.zone,)  # a live drag shows only the handle it holds
        self._handle_points = self._handle_scene_points(rect, zones)
        half = selection_handles.HANDLE_PX / 2
        for point in self._handle_points.values():
            item = QGraphicsRectItem(-half, -half, selection_handles.HANDLE_PX, selection_handles.HANDLE_PX)
            item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            item.setPos(point)
            item.setPen(QPen(self._HANDLE_INK, 0))
            item.setBrush(QBrush(Qt.white))
            self._add_handle_item(item, self.SELECTION_HANDLE_Z)
        if spec.rotate and (drag is None or rotating) and min(width_px, height_px) >= selection_handles.HIDE_PX:
            self._layout_knob(ring if not ring.isEmpty() else self._rect_ring_path(rect))

    def _layout_knob(self, ring: QPainterPath) -> None:
        if ring.isEmpty():
            return
        bounds = self.mapFromScene(ring.boundingRect()).boundingRect()
        viewport = self.viewport().rect()
        knob = selection_handles.knob_point(
            (bounds.left(), bounds.top(), bounds.right(), bounds.bottom()), (viewport.width(), viewport.height())
        )
        if knob is None:
            return
        self._handle_knob = knob
        r = selection_handles.KNOB_PX / 2
        path = QPainterPath()
        path.addEllipse(QPointF(0, 0), r, r)
        # The stem runs to the ring's top centre, wherever the clamp left the knob.
        stem = ((bounds.left() + bounds.right()) / 2 - knob[0], bounds.top() - knob[1])
        length = math.hypot(*stem)
        if length > r:
            path.moveTo(stem[0] * r / length, stem[1] * r / length)
            path.lineTo(*stem)
        item = QGraphicsPathItem(path)
        item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        item.setPos(self.mapToScene(QPoint(round(knob[0]), round(knob[1]))))
        item.setPen(QPen(self._HANDLE_INK, 0))
        item.setBrush(QBrush(Qt.white))
        self._add_handle_item(item, self.SELECTION_HANDLE_Z)

    # -- hit test, cursor ----------------------------------------------------

    def _handle_hit(self, viewport_pos) -> str | None:
        """The nearest handle zone (or ZONE_ROTATE) under a viewport point, or
        None. Nearest, since a knob clamped into the view can sit on a top handle."""
        if not self._handles_allowed():
            return None
        px, py = viewport_pos.x(), viewport_pos.y()
        targets = [(zone, (p.x(), p.y())) for zone, p in ((z, self.mapFromScene(q)) for z, q in self._handle_points.items())]
        if self._handle_knob is not None:
            targets.append((ZONE_ROTATE, self._handle_knob))
        hits = [(math.hypot(px - x, py - y), zone) for zone, (x, y) in targets]
        hits = [h for h in hits if h[0] <= selection_handles.HIT_RADIUS_PX]
        if not hits:
            return None
        zone = min(hits, key=lambda h: h[0])[1]
        if zone != ZONE_ROTATE and self._on_selected_unit(viewport_pos):
            return None
        return zone

    def _on_selected_unit(self, viewport_pos) -> bool:
        """Whether a group member is under the point while a tile is narrower
        on screen than a handle's reach: a press there drags the group, since
        a corner unit's whole tile then sits inside the handle. Zoomed in, the handle wins."""
        if self._handle_spec.kind != KIND_GROUP:
            return False
        (ax, ay), (bx, by) = self._map_axes_on_screen()
        if min(math.hypot(ax, ay), math.hypot(bx, by)) >= 2 * selection_handles.HIT_RADIUS_PX:
            return False
        entry = self.pick_unit_at(self.mapToScene(viewport_pos))
        return entry is not None and unit_pick.unit_key(entry.player_id, entry.unit) in self._unit_select_keys

    def _handle_cursor(self):
        """The handle's cursor while one is hovered or dragged, else None."""
        drag = self._handle_drag
        zone = drag.zone if drag is not None else self._handle_hover
        # A hover outlives its handle (a tool, spec or document change moves no mouse): only a drawn one counts.
        if zone is None or (drag is None and zone not in self._handle_points and not (zone == ZONE_ROTATE and self._handle_knob)):
            return None
        if zone != ZONE_ROTATE:
            return self._area_zone_cursor(zone)
        if drag is None:
            return Qt.PointingHandCursor
        return Qt.ForbiddenCursor if drag.quarter and drag.turned is None else Qt.ClosedHandCursor

    def _set_handle_hover(self, zone: str | None) -> None:
        if zone != self._handle_hover:
            self._handle_hover = zone
            self._apply_tool_cursor()

    # -- the gesture ---------------------------------------------------------

    def _handle_press(self, event) -> bool:
        """mousePressEvent's clause: a left press on a handle starts its drag, a
        right press cancels a live one. True when the press was taken."""
        if self._handle_drag is not None:
            if event.button() == Qt.RightButton:
                self._cancel_handle_drag()
            return True
        if event.button() != Qt.LeftButton:
            return False
        zone = self._handle_hit(event.pos())
        if zone is None:
            return False
        spec = self._handle_spec
        if zone == ZONE_ROTATE:
            bounds = self.mapFromScene(self._rect_ring_path(spec.rect).boundingRect()).boundingRect()
            centre = (bounds.center().x(), bounds.center().y())
            angle = selection_handles.screen_angle(centre, (event.pos().x(), event.pos().y()))
            self._handle_drag = _HandleDrag(spec.kind, zone, spec.rect, (angle, 0.0), centre)
        else:
            point = self._handle_map_point(event.pos())
            if point is None:
                return False
            self._handle_drag = _HandleDrag(spec.kind, zone, spec.rect, point, current=spec.rect)
        self._apply_tool_cursor()
        return True

    def _handle_map_point(self, viewport_pos) -> tuple[float, float] | None:
        scene = self.mapToScene(viewport_pos)
        return self._pick_map_point(scene) or self.ground_map_point(scene)

    def _handle_mouse_move(self, event) -> bool:
        """mouseMoveEvent's clause: a live drag previews, a button-up move cancels
        it (its release was swallowed), and an idle hover takes the handle cursor."""
        if self._handle_drag is not None and not event.buttons() & Qt.LeftButton:
            self._cancel_handle_drag()
        if self._handle_drag is not None:
            self._update_handle_drag(event.pos())
            return True
        if event.buttons() != Qt.NoButton:
            return False
        zone = self._handle_hit(event.pos())
        self._set_handle_hover(zone)
        if zone is None:
            return False
        self._clear_highlight()
        self._clear_pan_highlight()
        self._clear_unit_hover()
        return True

    def _update_handle_drag(self, viewport_pos) -> None:
        drag = self._handle_drag
        spec = self._handle_spec
        if drag.zone == ZONE_ROTATE:
            angle = selection_handles.screen_angle(drag.centre, (viewport_pos.x(), viewport_pos.y()))
            quarter = selection_handles.quarter_turns(drag.start[0], angle)
            if quarter != drag.quarter:
                turned = self._handle_turned_rect(quarter) if quarter else None
                self._handle_drag = replace(drag, quarter=quarter, turned=turned)
                self._layout_handles()
                self._apply_tool_cursor()
            return
        point = self._handle_map_point(viewport_pos)
        if point is None:
            return
        # Rounded from fractional points: a handle sits on a tile boundary, where an integer pick would flip.
        dx, dy = math.floor(point[0] - drag.start[0] + 0.5), math.floor(point[1] - drag.start[1] + 0.5)
        if drag.kind == KIND_GROUP:
            rect = group_spread.spread_rect(drag.rect, drag.zone, dx, dy, spec.min_size, self._map_width, self._map_height)
        else:
            rect = selection_handles.resized_rect(drag.rect, drag.zone, dx, dy, self._map_width, self._map_height)
        if rect == drag.current:
            return
        self._handle_drag = replace(drag, current=rect)
        if drag.kind == KIND_GROUP:
            self._on_spread_preview(rect)
        else:
            self._update_region_overlay()
        self._layout_handles()

    def _handle_release(self, viewport_pos) -> None:
        """mouseReleaseEvent's clause: the drag is cleared first and its hook called
        after, since on_region_transform() returns while a drag is live."""
        self._update_handle_drag(viewport_pos)
        drag = self._handle_drag
        self._end_handle_drag()
        self._set_handle_hover(self._handle_hit(viewport_pos))
        if drag.zone == ZONE_ROTATE:
            if drag.quarter:
                self._on_handle_rotate(drag.quarter)
        elif drag.current != drag.rect:
            if drag.kind == KIND_REGION:
                self.set_region(drag.current)
                self._on_region_selected(drag.current)
            elif drag.kind == KIND_GROUP:
                self._on_spread(drag.current)

    def _end_handle_drag(self) -> None:
        drag = self._handle_drag
        self._handle_drag = None
        if drag is not None and drag.zone != ZONE_ROTATE:
            if drag.kind == KIND_GROUP:
                self._clear_unit_ghost()
            else:
                self._update_region_overlay()
        self._layout_handles()
        self._apply_tool_cursor()

    def _cancel_handle_drag(self) -> None:
        """Drops a live handle drag with no write and no call (Escape, a right
        press, a swallowed release, Leave, a tool, mode or spec change)."""
        self._end_handle_drag()
